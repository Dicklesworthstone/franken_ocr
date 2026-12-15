//! Determine which scanned image is painted by a page and its nested Forms.

use anyhow::{Context, Result, ensure};
use image::{DynamicImage, GenericImage, GenericImageView, RgbImage};
use lopdf::xobject::PdfImage;
use lopdf::{Dictionary, Document, Object, ObjectId, Stream};

use super::digital::{ContentBudget, MAX_FORMS_DEEP, MAX_STATE_DEPTH, Matrix};

struct Placement(Matrix);

impl Placement {
    fn orient(&self, image: DynamicImage, page_rotation: i64) -> DynamicImage {
        let [a, b, c, d, _, _] = self.0.0;
        // PDF's y axis points up; decoded raster rows run down. Factor the
        // transform into a source reflection and a clockwise quarter turn.
        let tolerance = 1e-6;
        let turn = if b.abs() <= tolerance * a.abs() && c.abs() <= tolerance * d.abs() {
            if a < 0.0 { 180 } else { 0 }
        } else if a.abs() <= tolerance * b.abs() && d.abs() <= tolerance * c.abs() {
            if b > 0.0 { 270 } else { 90 }
        } else {
            return super::apply_rotation(image, page_rotation);
        };
        let image = if a * d - b * c < 0.0 {
            image.flipv()
        } else {
            image
        };
        super::apply_rotation(image, (turn + page_rotation).rem_euclid(360))
    }
}

#[derive(Clone, Copy)]
pub(super) enum RasterMode {
    ScanOnly,
    Page(super::vector::Resolution),
    TextFallback,
}

pub(super) fn render(
    doc: &Document,
    page_id: ObjectId,
    mode: RasterMode,
) -> Result<Option<DynamicImage>> {
    let resolution = match mode {
        RasterMode::ScanOnly => None,
        RasterMode::Page(resolution) => Some(resolution),
        RasterMode::TextFallback => Some(super::vector::Resolution::Ocr),
    };
    let page = doc.get_dictionary(page_id)?;
    // Visible annotations are paint, even when the page is a single scan or
    // has no Contents. Only the explicit scan-extraction API may omit them.
    let has_appearances = resolution.is_some()
        && !super::annotations::appearances(doc, page)?.is_empty();
    // Resource-only legacy pages have no placement matrix.
    let viewport = if page.has(b"Contents") || has_appearances {
        visible_box(doc, page_id)
    } else {
        None
    };
    let mut finder = Finder {
        doc,
        viewport,
        budget: ContentBudget::default(),
        forms: Vec::new(),
        best: None,
        visible_images: 0,
        needs_page_paint: false,
        // Text fallback can read a lone stencil directly at scan resolution.
        // Other paint, clipping and multiple images still need composition.
        composite_stencils: matches!(mode, RasterMode::Page(_)),
        tiles: Some(Vec::new()),
    };
    let mut program = None;
    if let Ok(contents) = page.get(b"Contents") {
        let resources = super::inherited(doc, page_id, b"Resources")
            .map(|r| doc.dereference(r)?.1.as_dict())
            .transpose()?;
        let bytes = finder.budget.page(doc, contents)?;
        let content = finder.walk(&bytes, resources, Matrix::IDENTITY, Some([0; 3]))?;
        program = Some(content);
    } else if has_appearances {
        program = Some(lopdf::content::Content {
            operations: Vec::new(),
        });
    } else {
        // Preserve the resource-only single-scan input accepted by older
        // callers. Never guess among resources or borrow an inherited scan.
        let resources = page
            .get_deref(b"Resources", doc)
            .and_then(Object::as_dict);
        if let Ok(resources) = resources
            && let Ok(objects) = resources.get_deref(b"XObject", doc).and_then(Object::as_dict)
            && objects.len() == 1
            && let Some((_, object)) = objects.iter().next()
        {
            let (id, object) = doc.dereference(object)?;
            let stream = object.as_stream()?;
            if stream.dict.get(b"Subtype")?.as_name()? == b"Image" {
                finder.image(
                    id.context("expected an indirect image")?,
                    stream,
                    Matrix::IDENTITY,
                    Some(resources),
                    Some([0; 3]),
                )?;
            }
        }
    }
    let rotation = super::page_rotation(doc, page_id);
    if let Some(candidates) = finder.tiles
        && !has_appearances
        && (resolution.is_none() || !finder.needs_page_paint)
        && candidates.len() > 1
        && let Some(bounds) = viewport
        && let Some(layout) = TileLayout::new(&candidates, bounds)
    {
        return Ok(Some(super::apply_rotation(layout.render(doc)?, rotation)));
    }
    if let (Some(resolution), Some(content)) = (resolution, program) {
        let drawable = has_appearances
            || content
                .operations
                .iter()
                .any(|op| !matches!(op.operator.as_str(), "q" | "Q" | "BT" | "ET"));
        if drawable
            && (has_appearances
                || finder.best.is_none()
                || finder.visible_images > 1
                || finder.needs_page_paint)
        {
            let bounds = viewport.context("invalid visible vector page bounds")?;
            super::vector::check_page(doc, page)?;
            let image = super::vector::render_page(doc, page_id, &content, bounds, resolution)
                .map_err(anyhow::Error::msg)?;
            return Ok(Some(super::apply_rotation(image, rotation)));
        }
    }
    finder.best.map(|best| best.visible_image(doc, viewport, rotation)).transpose()
}

/// An image and the resource dictionary in effect at its Do instruction.
#[derive(Clone, Copy)]
pub(super) struct PaintImage<'a> {
    pub id: ObjectId,
    pub stream: &'a Stream,
    pub resources: Option<&'a Dictionary>,
}

/// Keep an explicit mask on its own grid: PDF permits a detailed mask on a
/// much coarser colour image, with both covering the same transformed square.
pub(super) struct DecodedImage {
    pub pixels: image::RgbaImage,
    pub interpolate: bool,
    pub mask: Option<OpacityMask>,
}

pub(super) struct OpacityMask {
    pixels: image::GrayImage,
    interpolate: bool,
}

impl OpacityMask {
    pub(super) fn sample(&self, u: f64, v: f64) -> f64 {
        sample_mask(&self.pixels, u, v, self.interpolate)
    }
}

impl<'a> PaintImage<'a> {
    pub(super) fn decode(
        self,
        doc: &'a Document,
        pixels_left: &mut u64,
        fill: [u8; 3],
    ) -> Result<DecodedImage> {
        let dict = &self.stream.dict;
        ensure!(
            !dict.has(b"OC") && !dict.has(b"Alternates") && !dict.has(b"OPI"),
            "unsupported conditional or alternate image"
        );
        let boolean = |key: &[u8]| -> Result<bool> {
            Ok(dict
                .get(key)
                .ok()
                .map(|v| doc.dereference(v)?.1.as_bool())
                .transpose()?
                .unwrap_or(false))
        };
        let has_soft_mask = dict.has(b"SMask") && !dict.get_deref(b"SMask", doc)?.is_null();
        let width = dict.get_deref(b"Width", doc)?.as_i64()?;
        let height = dict.get_deref(b"Height", doc)?.as_i64()?;
        let mut charge = |w: i64, h: i64| -> Result<()> {
            let n = u64::try_from(w)?
                .checked_mul(u64::try_from(h)?)
                .context("image dimensions overflow")?;
            ensure!(
                n > 0 && n <= *pixels_left,
                "composited image source pixel budget exceeded"
            );
            *pixels_left -= n;
            Ok(())
        };
        charge(width, height)?;
        if has_soft_mask {
            let mask = &dict.get_deref(b"SMask", doc)?.as_stream()?.dict;
            charge(
                mask.get_deref(b"Width", doc)?.as_i64()?,
                mask.get_deref(b"Height", doc)?.as_i64()?,
            )?;
        }
        let explicit = if has_soft_mask {
            None
        } else {
            match dict
                .get(b"Mask")
                .ok()
                .map(|mask| doc.dereference(mask))
                .transpose()?
            {
                Some((Some(id), Object::Stream(stream))) => {
                    charge(
                        stream.dict.get_deref(b"Width", doc)?.as_i64()?,
                        stream.dict.get_deref(b"Height", doc)?.as_i64()?,
                    )?;
                    Some((id, stream))
                }
                _ => None,
            }
        };
        let candidate = Candidate {
            id: self.id,
            stream: self.stream,
            resources: self.resources,
            width,
            height,
            area: 0.0,
            ctm: Matrix::IDENTITY,
            stencil_color: Some(fill),
        };
        let mask = explicit
            .map(|(id, stream)| candidate.explicit_mask(doc, id, stream))
            .transpose()?;
        let image = if mask.is_some() {
            candidate.samples(doc)?
        } else {
            candidate.source(doc)?
        };
        ensure!(
            image.dimensions() == (width as u32, height as u32),
            "decoded image dimensions disagree with the PDF"
        );
        Ok(DecodedImage {
            pixels: image.into_rgba8(),
            interpolate: boolean(b"Interpolate")?,
            mask,
        })
    }
}

#[derive(Clone, Copy)]
struct Candidate<'a> {
    id: ObjectId,
    stream: &'a Stream,
    resources: Option<&'a Dictionary>,
    width: i64,
    height: i64,
    area: f64,
    ctm: Matrix,
    stencil_color: Option<[u8; 3]>,
}
impl<'a> Candidate<'a> {
    fn decode(self, doc: &'a Document, rotation: i64) -> Result<DynamicImage> {
        let image = match self.source(doc)? {
            DynamicImage::ImageRgba8(image) => {
                let rgb =
                    RgbImage::from_fn(image.width(), image.height(), |x, y| {
                        let [r, g, b, a] = image.get_pixel(x, y).0;
                        let alpha = u16::from(a);
                        image::Rgb([r, g, b].map(|c| {
                            ((u16::from(c) * alpha + 255 * (255 - alpha) + 127) / 255) as u8
                        }))
                    });
                DynamicImage::ImageRgb8(rgb)
            }
            opaque => opaque,
        };
        Ok(Placement(self.ctm).orient(image, rotation))
    }

    fn source(self, doc: &'a Document) -> Result<DynamicImage> {
        let dict = &self.stream.dict;
        if dict.has(b"ImageMask") && dict.get_deref(b"ImageMask", doc)?.as_bool()? {
            return self.stencil(doc);
        }
        if let Ok(mask) = dict.get(b"SMask") {
            match doc.dereference(mask)? {
                (_, Object::Null) => {}
                (Some(id), Object::Stream(stream)) => return self.with_alpha(doc, id, stream),
                _ => anyhow::bail!("expected an image stream for SMask"),
            }
        }
        // A real SMask overrides Mask. A null SMask is an absent entry and
        // must not silently turn a colour-key image into an opaque scan.
        let Some(mask) = dict.get(b"Mask").ok() else {
            return self.samples(doc);
        };
        match doc.dereference(mask)? {
            (_, Object::Null) => self.samples(doc),
            (_, Object::Array(key)) => {
                ensure!(
                    self.width > 0
                        && self.height > 0
                        && i128::from(self.width) * i128::from(self.height)
                            <= i128::from(MAX_MOSAIC_PIXELS),
                    "colour-key image exceeds pixel limit"
                );
                let space = self.color_space(doc)?;
                let image = self.pdf_image(doc, space)?;
                super::decode_image_xobject(doc, &image, space, Some(key))
                    .map_err(anyhow::Error::msg)
            }
            (Some(id), Object::Stream(stream)) => {
                let mask = self.explicit_mask(doc, id, stream)?;
                let mut image = self.samples(doc)?.into_rgba8();
                ensure!(
                    image.dimensions() == (self.width as u32, self.height as u32),
                    "decoded masked scan disagrees with its PDF dimensions"
                );
                let (w, h) = image.dimensions();
                for (x, y, pixel) in image.enumerate_pixels_mut() {
                    let coverage = mask.sample(
                        (f64::from(x) + 0.5) / f64::from(w),
                        (f64::from(y) + 0.5) / f64::from(h),
                    );
                    pixel[3] = (f64::from(pixel[3]) * coverage / 255.0).round() as u8;
                }
                Ok(DynamicImage::ImageRgba8(image))
            }
            _ => anyhow::bail!("image Mask must be an image stream or colour-key array"),
        }
    }

    fn stencil(self, doc: &'a Document) -> Result<DynamicImage> {
        let [r, g, b] = self
            .stencil_color
            .context("unsupported nonstroking color for image stencil")?;
        let mask = self.stencil_alpha(doc)?;
        let rgba = image::RgbaImage::from_fn(mask.width(), mask.height(), |x, y| {
            image::Rgba([r, g, b, mask.get_pixel(x, y)[0]])
        });
        Ok(DynamicImage::ImageRgba8(rgba))
    }

    fn stencil_alpha(self, doc: &'a Document) -> Result<image::GrayImage> {
        let dict = &self.stream.dict;
        ensure!(
            !dict.has(b"ColorSpace")
                && !dict.has(b"SMask")
                && !dict.has(b"Mask")
                && !dict.has(b"SMaskInData"),
            "stencil images cannot declare a color space or another mask"
        );
        ensure!(
            self.width > 0
                && self.height > 0
                && i128::from(self.width) * i128::from(self.height)
                    <= i128::from(MAX_MOSAIC_PIXELS),
            "stencil image exceeds pixel limit"
        );
        let ranges = super::samples::ranges(doc, dict).map_err(anyhow::Error::msg)?;
        ensure!(
            (!dict.has(b"Decode") && ranges.is_empty())
                || matches!(ranges.as_slice(), [[0.0, 1.0]] | [[1.0, 0.0]]),
            "stencil Decode must be [0 1] or [1 0]"
        );
        // Reuse the one-component, row-padded image codec, including filter
        // chains and CCITT polarity. A decoded zero paints the current color.
        let gray = Object::Name(b"DeviceGray".to_vec());
        let mut image = self.pdf_image(doc, Some(&gray))?;
        ensure!(
            image.bits_per_component.unwrap_or(1) == 1,
            "stencil samples must be one bit"
        );
        ensure!(
            !image.filters.as_ref().is_some_and(|filters| filters
                .iter()
                .any(|f| matches!(f.as_str(), "DCTDecode" | "JPXDecode"))),
            "unsupported continuous-tone codec for image stencil"
        );
        image.bits_per_component = Some(1);
        let decoded = super::decode_image_xobject(doc, &image, Some(&gray), None)
            .map_err(anyhow::Error::msg)?;
        let DynamicImage::ImageLuma8(mut mask) = decoded else {
            anyhow::bail!("stencil decoder did not return grayscale");
        };
        for pixel in mask.pixels_mut() {
            pixel[0] = 255 - pixel[0];
        }
        Ok(mask)
    }

    fn explicit_mask(
        self,
        doc: &'a Document,
        id: ObjectId,
        stream: &'a Stream,
    ) -> Result<OpacityMask> {
        ensure!(
            !self
                .stream
                .dict
                .get(b"ImageMask")
                .ok()
                .map(|v| doc.dereference(v)?.1.as_bool())
                .transpose()?
                .unwrap_or(false),
            "stencil images cannot declare another mask"
        );
        // Embedded JPX opacity needs its own precedence rules. Keep that
        // unsupported combination explicit even when SMask is present as null.
        ensure!(
            !self.stream.dict.has(b"Filter")
                || !self.stream.filters()?.contains(&b"JPXDecode".as_slice()),
            "explicit JPX image masking is unsupported"
        );
        let dict = &stream.dict;
        if let Ok(kind) = dict.get(b"Type") {
            ensure!(
                doc.dereference(kind)?.1.as_name()? == b"XObject",
                "Mask must be an XObject"
            );
        }
        ensure!(
            dict.get_deref(b"Subtype", doc)?.as_name()? == b"Image"
                && dict.get_deref(b"ImageMask", doc)?.as_bool()?,
            "explicit Mask must be an image stencil"
        );
        ensure!(
            !dict.has(b"OC")
                && !dict.has(b"Alternates")
                && !dict.has(b"OPI")
                && !dict.has(b"Matte"),
            "unsupported conditional, alternate or preblended explicit Mask"
        );
        let width = dict.get_deref(b"Width", doc)?.as_i64()?;
        let height = dict.get_deref(b"Height", doc)?.as_i64()?;
        ensure!(
            self.width > 0
                && self.height > 0
                && width > 0
                && height > 0
                && i128::from(self.width) * i128::from(self.height)
                    + i128::from(width) * i128::from(height)
                    <= i128::from(MAX_MOSAIC_PIXELS),
            "explicitly masked image exceeds pixel limit"
        );
        let interpolate = dict
            .get(b"Interpolate")
            .ok()
            .map(|v| doc.dereference(v)?.1.as_bool())
            .transpose()?
            .unwrap_or(false);
        let mask = Self {
            id,
            stream,
            width,
            height,
            ..self
        };
        let pixels = mask.stencil_alpha(doc)?;
        ensure!(
            pixels.dimensions() == (width as u32, height as u32),
            "decoded explicit Mask disagrees with its PDF dimensions"
        );
        Ok(OpacityMask {
            pixels,
            interpolate,
        })
    }

    fn samples(self, doc: &'a Document) -> Result<DynamicImage> {
        let space = self.color_space(doc)?;
        let image = self.pdf_image(doc, space)?;
        super::decode_image_xobject(doc, &image, space, None).map_err(anyhow::Error::msg)
    }

    // Keep opacity in source orientation until the destination is known.
    fn with_alpha(
        self,
        doc: &'a Document,
        id: ObjectId,
        stream: &'a Stream,
    ) -> Result<DynamicImage> {
        let dict = &stream.dict;
        if let Ok(kind) = dict.get(b"Type") {
            ensure!(
                doc.dereference(kind)?.1.as_name()? == b"XObject",
                "SMask must be an XObject"
            );
        }
        ensure!(
            dict.get_deref(b"Subtype", doc)?.as_name()? == b"Image",
            "SMask must be an image"
        );
        ensure!(
            !dict.has(b"Mask")
                && !dict.has(b"SMask")
                && !dict
                    .get(b"ImageMask")
                    .ok()
                    .map(|v| doc.dereference(v)?.1.as_bool())
                    .transpose()?
                    .unwrap_or(false),
            "nested masks and stencils are invalid on an SMask image"
        );
        ensure!(
            !dict.has(b"Matte"),
            "preblended SMask with Matte is unsupported"
        );
        let width = dict.get_deref(b"Width", doc)?.as_i64()?;
        let height = dict.get_deref(b"Height", doc)?.as_i64()?;
        let mask = Self {
            id,
            stream,
            width,
            height,
            ..self
        };
        ensure!(
            mask.color_space(doc)?
                .and_then(|space| space.as_name().ok())
                == Some(b"DeviceGray")
                && matches!(
                    dict.get_deref(b"BitsPerComponent", doc)?.as_i64()?,
                    1 | 2 | 4 | 8 | 16
                ),
            "SMask requires a grayscale image with a supported bit depth"
        );

        // Both decoded images are live during compositing. Bound each before
        // decoding or resampling, using the same pixel budget as a tile canvas.
        for (w, h) in [(self.width, self.height), (width, height)] {
            ensure!(
                w > 0 && h > 0 && i128::from(w) * i128::from(h) <= i128::from(MAX_MOSAIC_PIXELS),
                "masked scan exceeds the {MAX_MOSAIC_PIXELS}-pixel limit or has invalid dimensions"
            );
        }
        let source = self.samples(doc)?;
        let alpha = mask.samples(doc)?;
        let alpha = alpha
            .as_luma8()
            .context("SMask did not decode to grayscale")?;
        let dims = source.dimensions();
        ensure!(
            dims == (self.width as u32, self.height as u32)
                && alpha.dimensions() == (width as u32, height as u32),
            "decoded masked scan disagrees with its PDF dimensions"
        );
        let interpolate = dict
            .get(b"Interpolate")
            .ok()
            .map(|v| doc.dereference(v)?.1.as_bool())
            .transpose()?
            .unwrap_or(false);
        let mut rgba = source.into_rgba8();
        for (x, y, pixel) in rgba.enumerate_pixels_mut() {
            pixel[3] = if dims == alpha.dimensions() {
                alpha.get_pixel(x, y)[0]
            } else {
                mask_sample(alpha, dims, x, y, interpolate)
            };
        }
        Ok(DynamicImage::ImageRgba8(rgba))
    }

    fn visible_image(
        self,
        doc: &'a Document,
        viewport: Option<[f64; 4]>,
        rotation: i64,
    ) -> Result<DynamicImage> {
        if let Some(page) = viewport
            && let Some((bounds, w, h)) = tile_geometry(&self)
        {
            let crop = RasterWindow::visible(bounds, w, h, page);
            if (crop.width, crop.height) != (w, h) {
                let image = self.decode(doc, 0)?;
                ensure!(
                    image.dimensions() == (w, h),
                    "decoded scan disagrees with its PDF dimensions"
                );
                let image = image.crop_imm(crop.x, crop.y, crop.width, crop.height);
                return Ok(super::apply_rotation(image, rotation));
            }
        }
        self.decode(doc, rotation)
    }

    /// A named space is resolved in the resources where the image is painted.
    /// The same XObject can therefore have different palettes in two Forms.
    fn color_space(self, doc: &'a Document) -> Result<Option<&'a Object>> {
        if !self.stream.dict.has(b"ColorSpace") {
            return Ok(None);
        }
        let mut value = self.stream.dict.get_deref(b"ColorSpace", doc)?;
        let mut names = Vec::new();
        while let Object::Name(name) = value {
            if matches!(name.as_slice(), b"DeviceGray" | b"DeviceRGB" | b"DeviceCMYK") {
                break;
            }
            let Some(colors) = self.resources.and_then(|r| r.get_deref(b"ColorSpace", doc).ok())
            else {
                break;
            };
            let colors = colors.as_dict()?;
            if !colors.has(name) {
                break;
            }
            ensure!(
                names.len() < 16 && !names.contains(&name),
                "cyclic or deeply nested image color space"
            );
            names.push(name);
            value = colors.get_deref(name, doc)?;
        }
        Ok(Some(value))
    }

    fn pdf_image(self, doc: &Document, space: Option<&Object>) -> Result<PdfImage<'a>> {
        let stream = self.stream;
        let color_space = space
            .map(|value| {
                let name = match value {
                    Object::Array(items) => items
                        .first()
                        .context("empty image color space")?
                        .as_name()?,
                    other => other.as_name()?,
                };
                Ok::<_, anyhow::Error>(String::from_utf8_lossy(name).into_owned())
            })
            .transpose()?;
        let filters = if stream.dict.has(b"Filter") {
            Some(
                stream
                    .filters()?
                    .iter()
                    .map(|name| String::from_utf8_lossy(name).into_owned())
                    .collect(),
            )
        } else {
            None
        };
        let image = PdfImage {
            id: self.id,
            width: self.width,
            height: self.height,
            bits_per_component: stream
                .dict
                .get(b"BitsPerComponent")
                .ok()
                .map(|v| doc.dereference(v)?.1.as_i64())
                .transpose()?,
            color_space,
            filters,
            content: &stream.content,
            origin_dict: &stream.dict,
        };
        Ok(image)
    }
}

/// Map source pixel centers into mask coordinates without expanding a mask
/// into a second page-sized buffer. Edge samples extend to the image bounds.
fn mask_sample(
    alpha: &image::GrayImage,
    (w, h): (u32, u32),
    x: u32,
    y: u32,
    interpolate: bool,
) -> u8 {
    // Retain the established SMask arithmetic order at nearest-neighbour ties.
    let coordinate = |i: u32, source: u32, mask: u32| {
        (f64::from(i) + 0.5) * f64::from(mask) / f64::from(source) - 0.5
    };
    sample_mask_coordinates(
        alpha,
        coordinate(x, w, alpha.width()),
        coordinate(y, h, alpha.height()),
        interpolate,
    )
    .round() as u8
}

fn sample_mask(alpha: &image::GrayImage, u: f64, v: f64, interpolate: bool) -> f64 {
    sample_mask_coordinates(
        alpha,
        u * f64::from(alpha.width()) - 0.5,
        v * f64::from(alpha.height()) - 0.5,
        interpolate,
    )
}

fn sample_mask_coordinates(alpha: &image::GrayImage, u: f64, v: f64, interpolate: bool) -> f64 {
    let u = u.clamp(0.0, f64::from(alpha.width() - 1));
    let v = v.clamp(0.0, f64::from(alpha.height() - 1));
    if !interpolate {
        return f64::from(alpha.get_pixel(u.round() as u32, v.round() as u32)[0]);
    }
    let x0 = u.floor() as u32;
    let y0 = v.floor() as u32;
    let x1 = (x0 + 1).min(alpha.width() - 1);
    let y1 = (y0 + 1).min(alpha.height() - 1);
    let row = |j| {
        let left = f64::from(alpha.get_pixel(x0, j)[0]);
        left + u.fract() * (f64::from(alpha.get_pixel(x1, j)[0]) - left)
    };
    let top = row(y0);
    top + v.fract() * (row(y1) - top)
}

/// Intersect the inherited crop and media boxes. A mosaic must cover the
/// visible page; two isolated illustrations must not become a synthetic scan.
fn visible_box(doc: &Document, id: ObjectId) -> Option<[f64; 4]> {
    let mut bounds = read_box(doc, super::inherited(doc, id, b"MediaBox")?)?;
    if let Some(crop) = super::inherited(doc, id, b"CropBox") {
        let crop = read_box(doc, crop)?;
        bounds = [
            bounds[0].max(crop[0]),
            bounds[1].max(crop[1]),
            bounds[2].min(crop[2]),
            bounds[3].min(crop[3]),
        ];
    }
    (bounds[2] > bounds[0] && bounds[3] > bounds[1]).then_some(bounds)
}

fn read_box(doc: &Document, object: &Object) -> Option<[f64; 4]> {
    let numbers = doc.dereference(object).ok()?.1.as_array().ok()?;
    let [x0, y0, x1, y1] = numbers.as_slice() else { return None };
    let value = |v: &Object| Some(f64::from(doc.dereference(v).ok()?.1.as_float().ok()?));
    Some([value(x0)?, value(y0)?, value(x1)?, value(y1)?])
}

/// A plain Form clips its paint to its transformed BBox. A quarter turn or
/// reflection keeps the clip rectangular. Other transforms and Forms with
/// special rendering semantics stay on the principal-image path.
fn plain_form_bounds(doc: &Document, stream: &Stream, ctm: Matrix) -> Option<[f64; 4]> {
    if [b"Group".as_slice(), b"OC", b"Ref", b"OPI", b"Subtype2", b"PS"]
        .iter()
        .any(|key| stream.dict.has(key))
    {
        return None;
    }
    let [a, b, c, d, e, f] = ctm.0;
    if !((b == 0.0 && c == 0.0) || (a == 0.0 && d == 0.0)) {
        return None;
    }
    let [x0, y0, x1, y1] = read_box(doc, stream.dict.get(b"BBox").ok()?)?;
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    let (left, right) = (a * x0 + c * y0 + e, a * x1 + c * y1 + e);
    let (bottom, top) = (b * x0 + d * y0 + f, b * x1 + d * y1 + f);
    [left, right, bottom, top].iter().all(|v| v.is_finite()).then_some([
        left.min(right), bottom.min(top), left.max(right), bottom.max(top)
    ])
}

/// Geometry after applying a source tile's quarter turn or reflection.
fn tile_geometry(tile: &Candidate<'_>) -> Option<([f64; 4], u32, u32)> {
    let [a, b, c, d, x, y] = tile.ctm.0;
    let w = u32::try_from(tile.width).ok()?;
    let h = u32::try_from(tile.height).ok()?;
    let (dx, dy, width, height) = if b == 0.0 && c == 0.0 {
        (a, d, w, h)
    } else if a == 0.0 && d == 0.0 {
        (c, b, h, w)
    } else {
        return None;
    };
    Some(([x.min(x + dx), y.min(y + dy), x.max(x + dx), y.max(y + dy)], width, height))
}

/// PDF coordinates are often rounded to a few decimals. Allow an edge to
/// differ by a hundredth of one source pixel, never by a full pixel.
fn pixel_edge(value: f64) -> Option<u32> {
    let rounded = value.round();
    (rounded >= 0.0 && rounded <= f64::from(u32::MAX) && (value - rounded).abs() <= 0.01)
        .then(|| rounded as u32)
}

/// A PDF viewport selects the native samples whose pixel centers it contains.
/// Use the same half-open boundary on both sides of every tile seam.
#[derive(Clone, Copy)]
struct RasterWindow {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
}

impl RasterWindow {
    fn visible(bounds: [f64; 4], w: u32, h: u32, page: [f64; 4]) -> Self {
        let edge = |distance: f64, extent: f64, pixels| {
            ((distance / extent * f64::from(pixels) - 0.5).ceil()
                .clamp(0.0, f64::from(pixels))) as u32
        };
        let x = edge(page[0] - bounds[0], bounds[2] - bounds[0], w);
        let y = edge(bounds[3] - page[3], bounds[3] - bounds[1], h);
        let right = edge(page[2] - bounds[0], bounds[2] - bounds[0], w);
        let bottom = edge(bounds[3] - page[1], bounds[3] - bounds[1], h);
        Self { x, y, width: right - x, height: bottom - y }
    }
}

struct Tile<'a> {
    image: Candidate<'a>,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
}

const MAX_MOSAIC_PIXELS: u64 = 64 * 1024 * 1024;

struct TileLayout<'a> {
    crop: RasterWindow,
    tiles: Vec<Tile<'a>>,
}

impl<'a> TileLayout<'a> {
    fn new(candidates: &[Candidate<'a>], page: [f64; 4]) -> Option<Self> {
        let (first, w, h) = tile_geometry(candidates.first()?)?;
        // Prove coverage on the native grid of the painted images. A CropBox
        // can cut through pixels or a strip boundary while that grid stays complete.
        let mut grid = first;
        for tile in candidates.iter().skip(1) {
            let (bounds, _, _) = tile_geometry(tile)?;
            grid = [grid[0].min(bounds[0]), grid[1].min(bounds[1]),
                    grid[2].max(bounds[2]), grid[3].max(bounds[3])];
        }
        let sx = f64::from(w) / (first[2] - first[0]);
        let sy = f64::from(h) / (first[3] - first[1]);
        // A grid of illustrations that leaves part of the page uncovered
        // remains a principal-image page. Tolerate the same subpixel rounding
        // as pixel_edge at PDF producer boundaries.
        if (grid[0] - page[0]) * sx > 0.01 || (grid[1] - page[1]) * sy > 0.01
            || (page[2] - grid[2]) * sx > 0.01 || (page[3] - grid[3]) * sy > 0.01 {
            return None;
        }
        let width = pixel_edge((grid[2] - grid[0]) * sx)?;
        let height = pixel_edge((grid[3] - grid[1]) * sy)?;
        let crop = RasterWindow::visible(grid, width, height, page);
        if crop.width == 0 || crop.height == 0 {
            return None;
        }
        let mut tiles = Vec::with_capacity(candidates.len());
        for image in candidates {
            let (bounds, w, h) = tile_geometry(image)?;
            let x = pixel_edge((bounds[0] - grid[0]) * sx)?;
            let y = pixel_edge((grid[3] - bounds[3]) * sy)?;
            let right = pixel_edge((bounds[2] - grid[0]) * sx)?;
            let bottom = pixel_edge((grid[3] - bounds[1]) * sy)?;
            if x.checked_add(w)? != right || y.checked_add(h)? != bottom
                || right > width || bottom > height
            {
                return None;
            }
            tiles.push(Tile { image: *image, x, y, width: w, height: h });
        }

        // All tiles lie inside the grid. Equal total area plus disjoint
        // interiors proves exact coverage even when tile seams form T-junctions.
        let area = tiles.iter().try_fold(0u64, |sum, tile| {
            sum.checked_add(u64::from(tile.width) * u64::from(tile.height))
        })?;
        if area != u64::from(width) * u64::from(height) {
            return None;
        }
        // Only compare rectangles sharing an x interval. The finder caps
        // the list at 1024 tiles, independent of the image resolution.
        tiles.sort_unstable_by_key(|tile| tile.x);
        for (i, tile) in tiles.iter().enumerate() {
            let right = tile.x + tile.width;
            let bottom = tile.y + tile.height;
            for other in tiles[i + 1..].iter().take_while(|other| other.x < right) {
                if other.y < bottom && tile.y < other.y + other.height {
                    return None;
                }
            }
        }
        Some(Self { crop, tiles })
    }

    fn render(self, doc: &'a Document) -> Result<DynamicImage> {
        // Pixel data in memory consists of one finite canvas plus the current
        // decoded tile. Refuse an oversized *recognized* mosaic as a whole.
        let crop = self.crop;
        let pixels = u64::from(crop.width) * u64::from(crop.height);
        ensure!(pixels <= MAX_MOSAIC_PIXELS, "tiled scan exceeds {MAX_MOSAIC_PIXELS} pixels");
        let bytes = usize::try_from(pixels * 3)?;
        let mut data = Vec::new();
        data.try_reserve_exact(bytes).context("allocate scan mosaic")?;
        data.resize(bytes, 0);
        let mut page = RgbImage::from_raw(crop.width, crop.height, data).context("scan canvas")?;
        for tile in self.tiles {
            let x = tile.x.max(crop.x);
            let y = tile.y.max(crop.y);
            let right = (tile.x + tile.width).min(crop.x + crop.width);
            let bottom = (tile.y + tile.height).min(crop.y + crop.height);
            if x >= right || y >= bottom {
                continue;
            }
            let image = tile.image.decode(doc, 0)?.into_rgb8();
            ensure!(
                image.dimensions() == (tile.width, tile.height),
                "decoded scan tile disagrees with its PDF dimensions"
            );
            let view = image.view(x - tile.x, y - tile.y, right - x, bottom - y);
            page.copy_from(&*view, x - crop.x, y - crop.y)?;
        }
        Ok(DynamicImage::ImageRgb8(page))
    }
}

struct Finder<'a> {
    doc: &'a Document,
    viewport: Option<[f64; 4]>,
    budget: ContentBudget,
    forms: Vec<ObjectId>,
    best: Option<Candidate<'a>>,
    visible_images: usize,
    needs_page_paint: bool,
    composite_stencils: bool,
    // A page with clipping, transparency or other graphics keeps the principal-image path.
    tiles: Option<Vec<Candidate<'a>>>,
}

impl<'a> Finder<'a> {
    fn image(
        &mut self,
        id: ObjectId,
        stream: &'a Stream,
        ctm: Matrix,
        resources: Option<&'a Dictionary>,
        stencil_color: Option<[u8; 3]>,
    ) -> Result<()> {
        let [a, b, c, d, _, _] = ctm.0;
        let area = (a * d - b * c).abs();
        ensure!(area.is_finite(), "nonfinite image placement");
        if area == 0.0 {
            return Ok(());
        }
        let width = stream.dict.get_deref(b"Width", self.doc)?.as_i64()?;
        let height = stream.dict.get_deref(b"Height", self.doc)?.as_i64()?;
        ensure!(width > 0 && height > 0, "invalid scan dimensions");
        // A PDF image paints the transformed unit square regardless of its
        // native pixel size. Break equal-area ties by source resolution.
        let mut candidate = Candidate {
            id,
            stream,
            resources,
            width,
            height,
            area,
            ctm,
            stencil_color,
        };
        if let Some(page) = self.viewport
            && let Some((bounds, w, h)) = tile_geometry(&candidate)
        {
            let crop = RasterWindow::visible(bounds, w, h, page);
            if crop.width == 0 || crop.height == 0 {
                return Ok(());
            }
            candidate.area = (bounds[2].min(page[2]) - bounds[0].max(page[0]))
                * (bounds[3].min(page[3]) - bounds[1].max(page[1]));
        }
        self.visible_images += 1;
        if tile_geometry(&candidate).is_none()
            || stream.dict.has(b"OC")
            || stream.dict.has(b"Alternates")
            || stream.dict.has(b"OPI")
            || (stream
                .dict
                .get(b"ImageMask")
                .ok()
                .map(|v| self.doc.dereference(v)?.1.as_bool())
                .transpose()?
                .unwrap_or(false)
                && self.composite_stencils)
            || (stream.dict.has(b"Mask")
                && (!stream.dict.has(b"SMask")
                    || stream.dict.get_deref(b"SMask", self.doc)?.is_null()))
        {
            self.needs_page_paint = true;
        }
        if let Some(tiles) = &mut self.tiles {
            if tiles.len() < 1024
                && !stream.dict.has(b"Mask")
                && !stream.dict.has(b"SMask")
                && !stream.dict.has(b"ImageMask")
            {
                tiles.push(candidate);
            } else {
                self.tiles = None;
            }
        }
        if self.best.as_ref().is_none_or(|best| {
            candidate.area > best.area
                || (candidate.area == best.area
                    && i128::from(width) * i128::from(height)
                        > i128::from(best.width) * i128::from(best.height))
        }) {
            self.best = Some(candidate);
        }
        Ok(())
    }

    fn walk(
        &mut self,
        bytes: &[u8],
        resources: Option<&'a Dictionary>,
        mut ctm: Matrix,
        mut fill: Option<[u8; 3]>,
    ) -> Result<lopdf::content::Content> {
        let content = self.budget.operations(bytes)?;
        let mut stack = Vec::new();
        // Text rendering mode and the selected font are part of the graphics
        // state. BT resets the text matrices, not these two parameters.
        let mut invisible = false;
        let mut ordinary_font = false;
        let mut in_text = false;
        for op in &content.operations {
            match op.operator.as_str() {
                "q" => {
                    ensure!(
                        stack.len() < MAX_STATE_DEPTH,
                        "graphics state nesting limit exceeded"
                    );
                    stack.push((ctm, invisible, ordinary_font, fill));
                }
                "Q" => (ctm, invisible, ordinary_font, fill) = stack.pop().context("unmatched Q")?,
                "cm" => ctm = ctm.concat(Matrix::parse(&op.operands)?),
                "Do" => {
                    let [name] = op.operands.as_slice() else {
                        anyhow::bail!("expected an XObject name")
                    };
                    let objects = resources
                        .context("missing PDF resources")?
                        .get_deref(b"XObject", self.doc)?
                        .as_dict()?;
                    let (id, object) = self.doc.dereference(objects.get(name.as_name()?)?)?;
                    let id = id.context("expected an indirect XObject")?;
                    let stream = object.as_stream()?;
                    match stream.dict.get(b"Subtype")?.as_name()? {
                        b"Image" => self.image(id, stream, ctm, resources, fill)?,
                        b"Form" => {
                            self.form(id, stream, resources, ctm, fill)?;
                        }
                        _ => {
                            self.tiles = None;
                            self.needs_page_paint = true;
                        }
                    }
                }
                "BT" => in_text = true,
                "ET" => in_text = false,
                "Tr" => invisible = matches!(op.operands.as_slice(), [Object::Integer(3)]),
                "Tf" => {
                    // Type 3 glyphs can run their own painting program. Only
                    // conventional outline fonts obey the invisible-text shortcut.
                    ordinary_font = match op.operands.as_slice() {
                        [Object::Name(name), _] => resources
                            .and_then(|r| r.get_deref(b"Font", self.doc).ok()?.as_dict().ok())
                            .and_then(|fonts| fonts.get_deref(name, self.doc).ok()?.as_dict().ok())
                            .and_then(|font| font.get_deref(b"Subtype", self.doc).ok()?.as_name().ok())
                            .is_some_and(|kind| matches!(kind, b"Type0" | b"Type1" | b"MMType1" | b"TrueType")),
                        _ => false,
                    };
                }
                "Tj" | "TJ" | "'" | "\"" if in_text && invisible && ordinary_font => {}
                "TL" | "Tm" | "Td" | "TD" | "T*" | "Ts" | "Tz" | "Tw" | "Tc" => {}
                // These parameters affect later path or glyph paint, not the
                // color of an ordinary sampled image.
                "g" | "rg" | "k" => fill = super::vector::device_color(&op.operator, &op.operands).ok(),
                "G" | "RG" | "K" | "w" | "J" | "j" | "d" => {}
                "cs" | "sc" | "scn" => {
                    fill = None;
                    self.tiles = None;
                    self.needs_page_paint = true;
                }
                // OCR layers often wrap the words in tagged-PDF spans. An /OC
                // group, in contrast, controls the visibility of its contents.
                "BMC" | "BDC" if matches!(op.operands.first(), Some(Object::Name(tag)) if tag == b"Span" || tag == b"Artifact") => {}
                "EMC" => {}
                // Visible or clipping text, optional content and other
                // painting programs cannot be composed as a plain scan grid.
                _ => {
                    self.tiles = None;
                    self.needs_page_paint = true;
                }
            }
        }
        Ok(content)
    }

    fn form(
        &mut self,
        id: ObjectId,
        stream: &'a Stream,
        resources: Option<&'a Dictionary>,
        mut ctm: Matrix,
        fill: Option<[u8; 3]>,
    ) -> Result<()> {
        ensure!(!self.forms.contains(&id), "recursive Form XObject");
        ensure!(
            self.forms.len() < MAX_FORMS_DEEP,
            "Form nesting limit exceeded"
        );
        if let Ok(matrix) = stream.dict.get(b"Matrix") {
            ctm = ctm.concat(Matrix::parse(self.doc.dereference(matrix)?.1.as_array()?)?);
        }
        let resources = match stream.dict.get(b"Resources") {
            Ok(value) => Some(self.doc.dereference(value)?.1.as_dict()?),
            Err(_) => resources,
        };
        let bytes = self.budget.read_stream(stream)?;
        let first_image = self.visible_images;
        let first_tile = self.tiles.as_ref().map_or(0, Vec::len);
        self.forms.push(id);
        self.walk(&bytes, resources, ctm, fill)?;
        self.forms.pop();

        // A Form can wrap an entire scan or a single strip. Keep its tiles
        // only when none of their pixels can be clipped by this Form. Every
        // enclosing Form repeats the check, so nested clips still apply.
        let form_bounds = plain_form_bounds(self.doc, stream, ctm);
        let contains = |tile: &Candidate<'_>| {
            form_bounds.is_some_and(|clip| {
                tile_geometry(tile).is_some_and(|(bounds, _, _)| {
                    bounds[0] >= clip[0]
                        && bounds[1] >= clip[1]
                        && bounds[2] <= clip[2]
                        && bounds[3] <= clip[3]
                })
            })
        };
        // A soft-masked single image is not eligible for the tile list, but
        // must still obey a clipping or conditional enclosing Form.
        if self.visible_images > first_image
            && self.visible_images == 1
            && self.best.as_ref().is_some_and(|image| !contains(image))
        {
            self.needs_page_paint = true;
        }
        if let Some(tiles) = &self.tiles
            && !tiles[first_tile..].iter().all(contains)
        {
            self.tiles = None;
            self.needs_page_paint = true;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pdf::PdfPages;
    use lopdf::dictionary;

    fn gray_scan(doc: &mut Document, pixels: &[u8], width: i64) -> ObjectId {
        doc.add_object(
            Stream::new(
                dictionary! {
                    "Type" => "XObject", "Subtype" => "Image", "Width" => width,
                    "Height" => i64::try_from(pixels.len()).unwrap() / width,
                    "ColorSpace" => "DeviceGray", "BitsPerComponent" => 8,
                },
                pixels.to_vec(),
            )
            .with_compression(false),
        )
    }

    fn page_stream(doc: &mut Document, content: &[u8]) -> ObjectId {
        doc.add_object(Stream::new(Dictionary::new(), content.to_vec()))
    }

    // Resources live on the parent and are shared across every source page.
    fn pages(mut doc: Document, resources: Dictionary, contents: Vec<Object>) -> PdfPages {
        let parent = doc.new_object_id();
        let kids: Vec<Object> = contents
            .into_iter()
            .map(|contents| {
                doc.add_object(dictionary! {
                    "Type" => "Page", "Parent" => parent, "Contents" => contents,
                    "MediaBox" => vec![0.into(), 0.into(), 20.into(), 20.into()],
                })
                .into()
            })
            .collect();
        doc.objects.insert(
            parent,
            dictionary! {
                "Type" => "Pages", "Count" => kids.len() as i64,
                "Kids" => kids, "Resources" => resources,
            }
            .into(),
        );
        let root = doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => parent });
        doc.trailer.set("Root", root);
        let mut bytes = Vec::new();
        doc.save_to(&mut bytes).unwrap();
        PdfPages::from_bytes(&bytes).unwrap()
    }

    #[test]
    fn principal_scan_applies_soft_mask_before_reflection() {
        let mut doc = Document::with_version("1.4");
        let image = gray_scan(&mut doc, &[0, 255, 0, 60, 90, 12], 6);
        let alpha = gray_scan(&mut doc, &[0, 127, 255], 3);
        let depth = doc.add_object(Object::Integer(8));
        doc.get_object_mut(alpha)
            .unwrap()
            .as_stream_mut()
            .unwrap()
            .dict
            .set("BitsPerComponent", depth);
        doc.get_object_mut(alpha)
            .unwrap()
            .as_stream_mut()
            .unwrap()
            .dict
            .set("Decode", vec![1.into(), 0.into()]);
        let dict = &mut doc
            .get_object_mut(image)
            .unwrap()
            .as_stream_mut()
            .unwrap()
            .dict;
        dict.set("SMask", alpha);
        dict.set("Mask", vec![0.into(), 255.into()]); // SMask takes precedence.
        // A searchable scan retains the native pixel grid even when soft
        // masking precludes stitching and the hidden font has no outlines.
        let content = page_stream(&mut doc, b"q -20 0 0 20 20 0 cm /Scan Do Q BT /F 9 Tf 3 Tr (hidden OCR) Tj ET");
        let pdf = pages(
            doc,
            dictionary! {
                "XObject" => dictionary! { "Scan" => image },
                "Font" => dictionary! { "F" => dictionary! { "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica" } },
            },
            vec![content.into()],
        );
        // Inverted alpha expands to [255,255,128,128,0,0] before reflection.
        assert_eq!(
            pdf.render(0).unwrap().into_luma8().into_raw(),
            [255, 255, 157, 127, 255, 0]
        );
    }

    #[test]
    fn interpolated_mask_uses_pixel_centers_and_extends_edges() {
        let mask = image::GrayImage::from_vec(2, 2, vec![0, 128, 128, 255]).unwrap();
        assert_eq!(mask_sample(&mask, (3, 3), 0, 0, true), 0);
        assert_eq!(mask_sample(&mask, (3, 3), 2, 2, true), 255);
        assert_eq!(mask_sample(&mask, (3, 3), 1, 1, true), 128);
        assert_eq!(mask_sample(&mask, (3, 3), 1, 1, false), 255);
    }

    #[test]
    fn stencils_respect_polarity_color_row_padding_and_form_scope() {
        let pages =
            PdfPages::from_bytes(include_bytes!("../tests/fixtures/image_stencils.pdf")).unwrap();
        let painted = pages.render(0).unwrap().into_rgb8();
        assert_eq!(painted, pages.render(1).unwrap().into_rgb8());
        for color in [[0, 0, 255], [255, 0, 0], [0, 255, 0]] {
            assert!(painted.pixels().any(|p| p.0 == color));
        }
        // A mask-only scan gives the model native pixels and the inherited
        // nonstroking color, with the transparent cells on white.
        let text = pages
            .extract_text_or_ocr(2, |image| {
                let scan = image.into_rgb8();
                assert_eq!(scan.dimensions(), (3, 2));
                let red = [255, 0, 0];
                let white = [255, 255, 255];
                assert_eq!(
                    scan.pixels().map(|p| p.0).collect::<Vec<_>>(),
                    [red, white, red, white, red, white]
                );
                Ok("stencil".to_owned())
            })
            .unwrap();
        assert_eq!(text, "stencil");
        // Equivalent G4 masks use opposite BlackIs1 and image Decode values.
        for page in [3, 4] {
            assert_eq!(pages.render(page).unwrap(), pages.render(2).unwrap());
            assert_eq!(
                pages.render_scan(page).unwrap(),
                pages.render_scan(2).unwrap()
            );
        }
    }

    #[test]
    fn invalid_stencil_dictionaries_report_the_page() {
        let bytes = include_bytes!("../tests/fixtures/image_stencils.pdf");
        for (key, value, expected) in [
            ("BitsPerComponent", Object::Integer(8), "one bit"),
            (
                "ColorSpace",
                Object::Name(b"DeviceGray".to_vec()),
                "color space",
            ),
            (
                "Decode",
                Object::Array(vec![0.into(), 2.into()]),
                "stencil Decode",
            ),
        ] {
            let mut doc = Document::load_mem(bytes).unwrap();
            doc.get_object_mut((6, 0))
                .unwrap()
                .as_stream_mut()
                .unwrap()
                .dict
                .set(key, value);
            let mut modified = Vec::new();
            doc.save_to(&mut modified).unwrap();
            let error = PdfPages::from_bytes(&modified)
                .unwrap()
                .render(0)
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("PDF page 1") && error.contains(expected),
                "{error}"
            );
        }
    }

    #[test]
    fn fully_transparent_scan_skips_ocr_and_invalid_masks_report_the_page() {
        let mut doc = Document::with_version("1.4");
        let alpha = gray_scan(&mut doc, &[0], 1);
        let image = gray_scan(&mut doc, &[0, 128], 2);
        doc.get_object_mut(image)
            .unwrap()
            .as_stream_mut()
            .unwrap()
            .dict
            .set("SMask", alpha);
        let bad = gray_scan(&mut doc, &[255], 1);
        doc.get_object_mut(bad)
            .unwrap()
            .as_stream_mut()
            .unwrap()
            .dict
            .set("SMask", bad);
        let p1 = page_stream(&mut doc, b"/Scan Do");
        let p2 = page_stream(&mut doc, b"/Bad Do");
        let pdf = pages(
            doc,
            dictionary! { "XObject" => dictionary! { "Scan" => image, "Bad" => bad } },
            vec![p1.into(), p2.into()],
        );
        assert_eq!(
            pdf.extract_text_or_ocr(0, |_| panic!("fully transparent scan"))
                .unwrap(),
            ""
        );
        let error = pdf.render(1).unwrap_err().to_string();
        assert!(
            error.contains("PDF page 2") && error.contains("nested masks"),
            "{error}"
        );
    }

    #[test]
    fn shared_resources_render_each_painted_scan_and_skip_unused_images() {
        let mut doc = Document::with_version("1.5");
        let a = gray_scan(&mut doc, &[1, 2, 3, 4], 2);
        let b = gray_scan(&mut doc, &[41, 42, 43, 44, 45, 46], 3);
        let logo = gray_scan(&mut doc, &[99; 64], 8);
        let resources =
            dictionary! { "XObject" => dictionary! { "A" => a, "B" => b, "Logo" => logo } };
        let p1 = page_stream(
            &mut doc,
            b"q 0 1 -1 0 3 0 cm /Logo Do Q q 20 0 0 20 0 0 cm /A Do Q",
        );
        let p2 = page_stream(&mut doc, b"/B Do");
        let empty = page_stream(&mut doc, b"q Q");
        let pdf = pages(
            doc,
            resources,
            vec![p1.into(), p2.into(), empty.into(), Object::Null],
        );
        assert_eq!(
            pdf.render_scan(0).unwrap().unwrap().into_luma8().as_raw(),
            &[1, 2, 3, 4]
        );
        let painted = pdf.render(0).unwrap().into_luma8();
        assert_eq!(painted.dimensions(), (20, 20));
        assert_eq!([painted[(0, 0)][0], painted[(19, 19)][0]], [1, 4]);
        assert_eq!(
            pdf.render(1).unwrap().into_luma8().as_raw(),
            &[41, 42, 43, 44, 45, 46]
        );
        for idx in [2, 3] {
            assert!(
                pdf.render(idx)
                    .unwrap_err()
                    .to_string()
                    .contains("no image XObject")
            );
        }
    }

    #[test]
    fn form_local_scan_uses_saved_ctm_form_matrix_and_split_contents() {
        let mut doc = Document::with_version("1.5");
        let scan = gray_scan(&mut doc, &[1, 2, 3, 4, 5, 6], 3);
        let shadow = gray_scan(&mut doc, &[99; 16], 4);
        let form = doc.add_object(Stream::new(
            dictionary! {
                "Type" => "XObject", "Subtype" => "Form",
                "BBox" => vec![0.into(), 0.into(), 1.into(), 1.into()],
                "Matrix" => vec![0.into(), 1.into(), (-1).into(), 0.into(), 1.into(), 0.into()],
                "Resources" => dictionary! { "XObject" => dictionary! { "Scan" => scan } },
            },
            b"/Scan Do".to_vec(),
        ));
        let wrapper = doc.add_object(Stream::new(
            dictionary! {
                "Subtype" => "Form", "BBox" => vec![0.into(), 0.into(), 1.into(), 1.into()],
            },
            b"/F Do".to_vec(),
        ));
        let resources = dictionary! { "XObject" => dictionary! { "Scan" => shadow, "F" => form, "Wrap" => wrapper } };
        let a = page_stream(&mut doc, b"q 10 0 0 -10 0 10 cm q 0 1 -1");
        let b = page_stream(&mut doc, b"0 0 0 cm Q /Wrap Do Q");
        let pdf = pages(
            doc,
            resources,
            vec![Object::Array(vec![a.into(), b.into()])],
        );
        let raster = pdf.render(0).unwrap().into_luma8();
        assert_eq!(raster.dimensions(), (2, 3));
        // A 90-degree counterclockwise Form, reflected vertically on the page.
        assert_eq!(raster.as_raw(), &[1, 4, 2, 5, 3, 6]);
    }

    #[test]
    fn nested_form_tiles_respect_transformed_and_ancestor_clips() {
        let mut doc = Document::with_version("1.5");
        let top = gray_scan(&mut doc, &[1, 2], 2);
        let bottom = gray_scan(&mut doc, &[3, 4], 2);
        // Reflect the strip placements in the Form's matrix, then reflect
        // each image back. The resulting page reads left to right as usual.
        let strips = doc.add_object(Stream::new(
            dictionary! {
                "Subtype" => "Form", "BBox" => vec![0.into(), 0.into(), 2.into(), 2.into()],
                "Matrix" => vec![(-1).into(), 0.into(), 0.into(), 1.into(), 2.into(), 0.into()],
                "Resources" => dictionary! { "XObject" => dictionary! { "T" => top, "B" => bottom } },
            },
            b"q -2 0 0 1 2 1 cm /T Do Q q -2 0 0 1 2 0 cm /B Do Q".to_vec(),
        ));
        let mut wrapper = |box_height: i64, group: bool| {
            let mut dict = dictionary! {
                "Subtype" => "Form", "BBox" => vec![0.into(), 0.into(), 2.into(), box_height.into()],
                "Resources" => dictionary! { "XObject" => dictionary! { "Strips" => strips } },
            };
            if group {
                dict.set("Group", dictionary! { "S" => "Transparency" });
            }
            doc.add_object(Stream::new(dict, b"/Strips Do".to_vec()))
        };
        let full = wrapper(2, false);
        let clipped = wrapper(1, false);
        let grouped = wrapper(2, true);
        let resources = dictionary! {
            "XObject" => dictionary! { "Full" => full, "Clipped" => clipped, "Grouped" => grouped }
        };
        let complete_page = page_stream(&mut doc, b"10 0 0 10 0 0 cm /Full Do");
        let clipped_page = page_stream(&mut doc, b"10 0 0 10 0 0 cm /Clipped Do");
        let grouped_page = page_stream(&mut doc, b"10 0 0 10 0 0 cm /Grouped Do");
        let pdf = pages(doc, resources, vec![complete_page.into(), clipped_page.into(), grouped_page.into()]);
        let complete = pdf.render_scan(0).unwrap().unwrap().into_luma8();
        assert_eq!(complete.dimensions(), (2, 2));
        assert_eq!(complete.into_raw(), [1, 2, 3, 4]);
        for page in [1, 2] {
            // Preserve the existing principal-image result on complex Forms.
            assert_eq!(pdf.render_scan(page).unwrap().unwrap().dimensions(), (2, 1));
        }
        let clipped = pdf.render(1).unwrap().into_luma8();
        assert_eq!(
            [
                clipped[(5, 5)][0],
                clipped[(5, 15)][0],
                clipped[(15, 15)][0]
            ],
            [255, 3, 4]
        );
        assert!(pdf.render(2).unwrap_err().to_string().contains("Group"));
    }

    #[test]
    fn adjoining_strips_render_in_page_order_then_rotate_as_one_page() {
        let mut doc = Document::with_version("1.5");
        let top = gray_scan(&mut doc, &[4, 3, 2, 1], 4);
        let bottom = gray_scan(&mut doc, &(5..=16).collect::<Vec<u8>>(), 4);
        let resources = dictionary! { "XObject" => dictionary! { "Top" => top, "Bottom" => bottom } };
        let content = page_stream(&mut doc,
            b"BT /F1 12 Tf ET q 20 0 0 15 0 0 cm /Bottom Do Q q -20 0 0 5 20 15 cm /Top Do Q");
        let mut pdf = pages(doc, resources, vec![content.into()]);
        let page = pdf.render(0).unwrap().into_luma8();
        assert_eq!(page.dimensions(), (4, 4));
        assert_eq!(page.into_raw(), (1..=16).collect::<Vec<u8>>());

        let id = pdf.pages[0];
        pdf.doc.get_object_mut(id).unwrap().as_dict_mut().unwrap().set("Rotate", 90);
        assert_eq!(
            pdf.render(0).unwrap().into_luma8().into_raw(),
            vec![13, 9, 5, 1, 14, 10, 6, 2, 15, 11, 7, 3, 16, 12, 8, 4]
        );
    }

    #[test]
    fn tiled_scan_applies_each_strips_decode_range_before_stitching() {
        let mut doc = Document::with_version("1.5");
        let top = gray_scan(&mut doc, &[255, 0], 2);
        let bottom = gray_scan(&mut doc, &[5, 250], 2);
        let stream = doc.get_object_mut(top).unwrap().as_stream_mut().unwrap();
        stream.dict.set("Decode", Object::Array(vec![1.into(), 0.into()]));
        let resources = dictionary! { "XObject" => dictionary! { "Top" => top, "Bottom" => bottom } };
        let contents = page_stream(
            &mut doc,
            b"q 20 0 0 10 0 0 cm /Bottom Do Q q 20 0 0 10 0 10 cm /Top Do Q",
        );
        let pdf = pages(doc, resources, vec![contents.into()]);
        assert_eq!(pdf.render(0).unwrap().into_luma8().into_raw(), [0, 255, 5, 250]);
    }

    #[test]
    fn staggered_tiles_cover_the_page_without_a_common_row_height() {
        let mut doc = Document::with_version("1.5");
        let left = gray_scan(&mut doc, &[1, 3], 1);
        let top = gray_scan(&mut doc, &[2], 1);
        let bottom = gray_scan(&mut doc, &[4], 1);
        let resources = dictionary! {
            "XObject" => dictionary! { "Left" => left, "Top" => top, "Bottom" => bottom }
        };
        let complete = page_stream(
            &mut doc,
            b"q 10 0 0 10 10 0 cm /Bottom Do Q q 10 0 0 20 0 0 cm /Left Do Q q 10 0 0 10 10 10 cm /Top Do Q",
        );
        // The same total area, but one missing square and one doubly covered.
        let overlap = page_stream(
            &mut doc,
            b"q 10 0 0 10 10 0 cm /Top Do /Bottom Do Q q 10 0 0 20 0 0 cm /Left Do Q",
        );
        let pdf = pages(doc, resources, vec![complete.into(), overlap.into()]);
        let full = pdf.render(0).unwrap().into_luma8();
        assert_eq!(full.dimensions(), (2, 2));
        assert_eq!(full.into_raw(), [1, 2, 3, 4]);
        let composite = pdf.render(1).unwrap().into_luma8();
        assert_eq!(
            [
                composite[(5, 5)][0],
                composite[(15, 5)][0],
                composite[(15, 15)][0]
            ],
            [1, 255, 4]
        );
        let principal = pdf.render_scan(1).unwrap().unwrap().into_luma8();
        assert_eq!(principal.dimensions(), (1, 2));
        assert_eq!(principal.into_raw(), [1, 3]);
    }

    #[test]
    fn grid_requires_every_pixel_to_be_covered_exactly_once() {
        let mut doc = Document::with_version("1.5");
        let a = gray_scan(&mut doc, &[1], 1);
        let b = gray_scan(&mut doc, &[2], 1);
        let resources = dictionary! { "XObject" => dictionary! { "A" => a, "B" => b } };
        let full = page_stream(&mut doc, b"q 10 0 0 10 0 10 cm /A Do Q q 10 0 0 10 0 0 cm /B Do Q q 10 0 0 10 10 0 cm /A Do Q q 10 0 0 10 10 10 cm /B Do Q");
        let overlap = page_stream(&mut doc, b"q 10 0 0 20 0 0 cm /A Do /B Do Q");
        let gap = page_stream(&mut doc, b"q 8 0 0 20 0 0 cm /A Do Q q 8 0 0 20 12 0 cm /B Do Q");
        let clipped = page_stream(&mut doc, b"0 0 10 10 re W n q 10 0 0 20 0 0 cm /A Do Q q 10 0 0 20 10 0 cm /B Do Q");
        let pdf = pages(doc, resources, vec![full.into(), overlap.into(), gap.into(), clipped.into()]);
        assert_eq!(pdf.render(0).unwrap().into_luma8().into_raw(), vec![1, 2, 2, 1]);
        for idx in 1..pdf.len() {
            assert_eq!(pdf.render_scan(idx).unwrap().unwrap().into_luma8().into_raw(), vec![1]);
        }
        let samples = |idx| {
            let page = pdf.render(idx).unwrap().into_luma8();
            [(2, 2), (10, 2), (17, 2), (2, 17)].map(|point| page[point][0])
        };
        assert_eq!(samples(1), [2, 255, 255, 2]);
        assert_eq!(samples(2), [1, 255, 2, 1]);
        assert_eq!(samples(3), [255, 255, 255, 1]);
    }

    #[test]
    fn crop_crossing_strips_preserves_pixels_and_skips_hidden_image() {
        let mut doc = Document::with_version("1.5");
        let top = gray_scan(&mut doc, &(1..=8).collect::<Vec<_>>(), 4);
        let bottom = gray_scan(&mut doc, &(9..=16).collect::<Vec<_>>(), 4);
        // A broken image wholly outside the crop must never be decoded.
        let hidden = doc.add_object(Stream::new(dictionary! {
            "Subtype" => "Image", "Width" => 40, "Height" => 40,
            "ColorSpace" => "DeviceGray", "BitsPerComponent" => 8,
        }, vec![]));
        let resources = dictionary! { "XObject" => dictionary! {
            "Top" => top, "Bottom" => bottom, "Hidden" => hidden
        } };
        let content = page_stream(&mut doc,
            b"q 20 0 0 10 0 0 cm /Bottom Do Q q 20 0 0 10 0 10 cm /Top Do Q q 100 0 0 100 20 0 cm /Hidden Do Q");
        let mut pdf = pages(doc, resources, vec![content.into()]);
        // Inherited CropBox; the edges need not lie exactly on a pixel.
        let id = pdf.pages[0];
        let parent = pdf.doc.get_dictionary(id).unwrap().get(b"Parent").unwrap().as_reference().unwrap();
        pdf.doc.get_object_mut(parent).unwrap().as_dict_mut().unwrap()
            .set("CropBox", vec![4.into(), 5.into(), 16.into(), 15.into()]);
        let page = pdf.render_scan(0).unwrap().unwrap().into_luma8();
        assert_eq!(page.dimensions(), (2, 2));
        assert_eq!(page.into_raw(), [6, 7, 10, 11]);
        pdf.doc.get_object_mut(id).unwrap().as_dict_mut().unwrap().set("Rotate", 90);
        assert_eq!(pdf.render(0).unwrap().into_luma8().into_raw(), [10, 6, 11, 7]);
    }

    #[test]
    fn searchable_scan_keeps_every_strip_under_an_invisible_text_layer() {
        let mut doc = Document::with_version("1.5");
        let top = gray_scan(&mut doc, &[1, 2, 3, 4], 4);
        let bottom = gray_scan(&mut doc, &[5, 6, 7, 8], 4);
        let font = doc.add_object(dictionary! {
            "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica",
        });
        let resources = dictionary! {
            "XObject" => dictionary! { "Top" => top, "Bottom" => bottom },
            "Font" => dictionary! { "F" => font, "Custom" => dictionary! { "Subtype" => "Type3" } },
        };
        let programs = [
            // The mode/font survive BT/ET. q/Q must restore BOTH, even
            // when a nested text object selected a custom font and mode.
            "/Span << /ActualText (words) >> BDC BT /F 10 Tf 3 Tr (one) Tj ET q BT /Custom 8 Tf 7 Tr ET Q BT [(two) -20 (three)] TJ (four) ' 1 2 (five) \" ET EMC",
            "BT /F 10 Tf 3 Tr (hidden) Tj 0 Tr (visible) Tj ET",
            "BT /F 10 Tf 7 Tr (clip) Tj ET",
            "BT /Custom 10 Tf 3 Tr (custom) Tj ET",
            "BT /Unknown 10 Tf 3 Tr (unknown) Tj ET",
            "/OC /Layer BDC BT /F 10 Tf 3 Tr (conditional) Tj ET EMC",
        ];
        let contents = programs.iter().map(|layer| {
            let body = format!(
                "q 20 0 0 10 0 10 cm /Top Do Q {layer} q 20 0 0 10 0 0 cm /Bottom Do Q"
            );
            page_stream(&mut doc, body.as_bytes()).into()
        }).collect();
        let pdf = pages(doc, resources, contents);
        for (page, program) in programs.iter().enumerate() {
            let image = pdf.render_scan(page).unwrap().unwrap().into_luma8();
            if page == 0 {
                assert_eq!(image.dimensions(), (4, 2));
                assert_eq!(image.into_raw(), [1, 2, 3, 4, 5, 6, 7, 8]);
            } else {
                // These pages require arbitrary painting or clipping. Keep
                // the existing principal scan instead of claiming a mosaic.
                assert_eq!(image.into_raw(), [1, 2, 3, 4], "{program}");
            }
        }
    }

    #[test]
    fn principal_scan_crop_is_in_page_space_after_placement() {
        let mut doc = Document::with_version("1.5");
        let scan = gray_scan(&mut doc, &(1..=12).collect::<Vec<_>>(), 4);
        let resources = dictionary! { "XObject" => dictionary! { "Scan" => scan } };
        // A quarter-turned source covers a 15x20 page rectangle. A narrow
        // crop selects the middle column of the oriented 3x4 scan.
        let contents = page_stream(&mut doc, b"q 0 20 -15 0 15 0 cm /Scan Do Q");
        let mut pdf = pages(doc, resources, vec![contents.into()]);
        pdf.doc.get_object_mut(pdf.pages[0]).unwrap().as_dict_mut().unwrap()
            .set("CropBox", vec![5.into(), 0.into(), 10.into(), 20.into()]);
        let raster = pdf.render(0).unwrap().into_luma8();
        assert_eq!(raster.dimensions(), (1, 4));
        assert_eq!(raster.into_raw(), [8, 7, 6, 5]);
    }

    #[test]
    fn image_color_resources_follow_the_page_and_painted_form_scope() {
        let mut doc = Document::with_version("1.5");
        let image = gray_scan(&mut doc, &[0, 1], 2);
        doc.get_object_mut(image).unwrap().as_stream_mut().unwrap()
            .dict.set("ColorSpace", "CS0");
        let palette = |black, white| Object::Array(vec![
            Object::Name(b"Indexed".to_vec()), Object::Name(b"DeviceGray".to_vec()),
            1.into(), Object::String(vec![black, white], lopdf::StringFormat::Hexadecimal),
        ]);
        let light = doc.add_object(palette(240, 200));
        let dark = doc.add_object(palette(5, 30));
        let form = doc.add_object(Stream::new(dictionary! {
            "Subtype" => "Form", "BBox" => vec![0.into(), 0.into(), 1.into(), 1.into()],
            "Resources" => dictionary! {
                "ColorSpace" => dictionary! { "CS0" => dark },
                "XObject" => dictionary! { "Image" => image },
            },
        }, b"/Image Do".to_vec()));
        let resources = dictionary! {
            "ColorSpace" => dictionary! { "CS0" => light },
            "XObject" => dictionary! { "Image" => image, "Form" => form },
        };
        let a = page_stream(&mut doc, b"/Image Do");
        let b = page_stream(&mut doc, b"/Form Do");
        let pdf = pages(doc, resources, vec![a.into(), b.into()]);
        assert_eq!(pdf.render(0).unwrap().into_luma8().into_raw(), [240, 200]);
        assert_eq!(pdf.render(1).unwrap().into_luma8().into_raw(), [5, 30]);
    }

    #[test]
    fn named_icc_profile_and_bad_color_resource_can_share_a_document() {
        let mut doc = Document::with_version("1.5");
        let scan = gray_scan(&mut doc, &[23, 249], 2);
        let bad = gray_scan(&mut doc, &[7], 1);
        for (id, name) in [(scan, "GrayICC"), (bad, "Cycle")] {
            doc.get_object_mut(id).unwrap().as_stream_mut().unwrap().dict.set("ColorSpace", name);
        }
        let profile = doc.add_object(Stream::new(dictionary! { "N" => 1 }, vec![]));
        let resources = dictionary! {
            "ColorSpace" => dictionary! {
                "GrayICC" => vec!["ICCBased".into(), profile.into()],
                "Cycle" => "Other", "Other" => "Cycle",
            },
            "XObject" => dictionary! { "Good" => scan, "Bad" => bad },
        };
        let a = page_stream(&mut doc, b"/Bad Do");
        let b = page_stream(&mut doc, b"/Good Do");
        let pdf = pages(doc, resources, vec![a.into(), b.into()]);
        assert!(pdf.render(0).unwrap_err().to_string().contains("cyclic"));
        assert_eq!(pdf.render(1).unwrap().into_luma8().into_raw(), [23, 249]);
    }

    #[test]
    fn oversized_mosaic_is_refused_before_decoding_tiles() {
        let mut doc = Document::with_version("1.5");
        let tile = doc.add_object(Stream::new(dictionary! {
            "Subtype" => "Image", "Width" => 20000, "Height" => 10000,
            "ColorSpace" => "DeviceGray", "BitsPerComponent" => 8,
        }, Vec::new()));
        let res = dictionary! { "XObject" => dictionary! { "Tile" => tile } };
        let content = page_stream(&mut doc, b"q 20 0 0 10 0 0 cm /Tile Do Q q 20 0 0 10 0 10 cm /Tile Do Q");
        let pdf = pages(doc, res, vec![content.into()]);
        assert!(pdf.render(0).unwrap_err().to_string().contains("tiled scan exceeds"));
    }

    #[test]
    fn recursive_painted_form_is_refused_even_when_an_unused_scan_exists() {
        let mut doc = Document::with_version("1.5");
        let scan = gray_scan(&mut doc, &[7], 1);
        let form = doc.add_object(Stream::new(
            dictionary! { "Subtype" => "Form" },
            b"/F Do".to_vec(),
        ));
        let resources = dictionary! { "XObject" => dictionary! { "F" => form, "Scan" => scan } };
        let body = page_stream(&mut doc, b"/F Do");
        let pdf = pages(doc, resources, vec![body.into()]);
        assert!(
            pdf.render(0)
                .unwrap_err()
                .to_string()
                .contains("recursive Form XObject")
        );
    }
}
