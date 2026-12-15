//! Inverse-map PDF images into the supersampled page, preserving draw order,
//! the current transformation, clip masks, and transparency.

use image::RgbaImage;
use lopdf::Document;

use super::super::scan::{DecodedImage, PaintImage};
use super::{GraphicsState, Point, SupersampledRaster};

pub(super) struct ImageBudget {
    source_pixels: u64,
    device_samples: u64,
}

impl Default for ImageBudget {
    fn default() -> Self {
        Self {
            source_pixels: 1 << 26,
            device_samples: 1 << 28,
        }
    }
}

impl ImageBudget {
    /// Images and function shadings share one cumulative device-work budget.
    pub(super) fn charge_samples(&mut self, samples: u64) -> Result<(), String> {
        self.device_samples = self
            .device_samples
            .checked_sub(samples)
            .ok_or("composited paint sampling budget exceeded")?;
        Ok(())
    }

    pub(super) fn paint<'a>(
        &mut self,
        raster: &mut SupersampledRaster,
        graphics: &GraphicsState,
        doc: &'a Document,
        source: PaintImage<'a>,
    ) -> Result<(), String> {
        let matrix = graphics.ctm;
        let fill = graphics.fill;
        let opacity = graphics.fill_alpha;
        let det = matrix.a * matrix.d - matrix.b * matrix.c;
        if !det.is_finite() {
            return Err("non-finite image placement".into());
        }
        if det == 0.0 || opacity == 0.0 {
            return Ok(());
        }
        let corners = [(0., 0.), (1., 0.), (1., 1.), (0., 1.)]
            .map(|(x, y)| raster.device_point(matrix.point(Point { x, y })));
        if corners.iter().any(|p| !p.x.is_finite() || !p.y.is_finite()) {
            return Err("image placement exceeds page coordinates".into());
        }
        let left = corners
            .iter()
            .map(|p| p.x)
            .fold(f64::INFINITY, f64::min)
            .floor() as u32;
        let top = corners
            .iter()
            .map(|p| p.y)
            .fold(f64::INFINITY, f64::min)
            .floor() as u32;
        let right = (corners
            .iter()
            .map(|p| p.x)
            .fold(f64::NEG_INFINITY, f64::max)
            .ceil() as u32)
            .min(raster.high_width);
        let bottom = (corners
            .iter()
            .map(|p| p.y)
            .fold(f64::NEG_INFINITY, f64::max)
            .ceil() as u32)
            .min(raster.high_height);
        if right <= left || bottom <= top {
            return Ok(());
        }
        self.charge_samples(u64::from(right - left) * u64::from(bottom - top))?;
        // A completely clipped resource needs neither a decoder nor a buffer.
        let mut decoded = None;
        let scale = raster.samples_per_point;
        for y in top..bottom {
            let page_y = raster.bounds[3] - (f64::from(y) + 0.5) / scale - matrix.f;
            for x in left..right {
                let index = y as usize * raster.high_width as usize + x as usize;
                if raster
                    .clip
                    .as_ref()
                    .is_some_and(|clip| !clip.contains(index))
                {
                    continue;
                }
                let page_x = raster.bounds[0] + (f64::from(x) + 0.5) / scale - matrix.e;
                let u = (matrix.d * page_x - matrix.c * page_y) / det;
                let v = (matrix.a * page_y - matrix.b * page_x) / det;
                if !(0.0..1.0).contains(&u) || !(0.0..1.0).contains(&v) {
                    continue;
                }
                let image = match decoded {
                    Some(ref image) => image,
                    None => decoded.insert(
                        source
                            .decode(doc, &mut self.source_pixels, fill)
                            .map_err(|e| format!("image XObject: {e:#}"))?,
                    ),
                };
                let pixel = sample_source(image, u, 1.0 - v);
                if !raster.blended.is_empty() {
                    let [r, g, b, a] = pixel;
                    // Keep interpolated premultiplied color and alpha at the
                    // same precision. Rounding them separately to bytes can
                    // create a nonzero color with zero alpha at faint edges.
                    let color = if a > 0.0 {
                        [r, g, b].map(|c| (c / (a * 255.0)).clamp(0.0, 1.0))
                    } else {
                        [0.0; 3]
                    };
                    raster.composite_blended(
                        index,
                        color,
                        a * opacity / 255.0,
                        graphics.blend_mode,
                    );
                    continue;
                }
                let [r, g, b, a] = pixel.map(|component| component.round() as u32);
                let start = index * raster.channels;
                for (dst, src) in raster.ink[start..start + raster.channels]
                    .iter_mut()
                    .zip([r, g, b])
                {
                    let backdrop = u32::from(255 - *dst);
                    // A graphics-state alpha constant multiplies the image's
                    // own opacity (including SMask and stencil coverage).
                    // Keep the existing integer route exact at ca=1.
                    let value = if opacity == 1.0 {
                        (src + backdrop * (255 - a) + 127) / 255
                    } else {
                        ((f64::from(src) * opacity
                            + f64::from(backdrop) * (255.0 - f64::from(a) * opacity))
                            / 255.0)
                            .round() as u32
                    };
                    *dst = 255 - value.min(255) as u8;
                }
            }
        }
        Ok(())
    }
}

fn sample_source(image: &DecodedImage, u: f64, v: f64) -> [f64; 4] {
    let pixel = sample_precise(&image.pixels, u, v, image.interpolate);
    match &image.mask {
        Some(mask) => {
            let coverage = mask.sample(u, v) / 255.0;
            pixel.map(|value| value * coverage)
        }
        None => pixel,
    }
}

// Interpolate the color times opacity to avoid bleeding the invisible colors
// of neighboring transparent pixels into the paint.
#[cfg(test)]
fn sample(image: &RgbaImage, u: f64, v: f64, interpolate: bool) -> [u32; 4] {
    sample_precise(image, u, v, interpolate).map(|component| component.round() as u32)
}

fn sample_precise(image: &RgbaImage, u: f64, v: f64, interpolate: bool) -> [f64; 4] {
    let fetch = |x: i64, y: i64| {
        let x = x.clamp(0, i64::from(image.width()) - 1) as u32;
        let y = y.clamp(0, i64::from(image.height()) - 1) as u32;
        let [r, g, b, a] = image.get_pixel(x, y).0.map(f64::from);
        [r * a, g * a, b * a, a]
    };
    let x = u * f64::from(image.width());
    let y = v * f64::from(image.height());
    if !interpolate {
        return fetch(x.floor() as i64, y.floor() as i64);
    }
    let (x, y) = (x - 0.5, y - 0.5);
    let (x0, y0) = (x.floor() as i64, y.floor() as i64);
    let (dx, dy) = (x - x.floor(), y - y.floor());
    let (a, b, c, d) = (
        fetch(x0, y0),
        fetch(x0 + 1, y0),
        fetch(x0, y0 + 1),
        fetch(x0 + 1, y0 + 1),
    );
    std::array::from_fn(|i| {
        let top = a[i] * (1.0 - dx) + b[i] * dx;
        let bottom = c[i] * (1.0 - dx) + d[i] * dx;
        top * (1.0 - dy) + bottom * dy
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pdf::PdfPages;
    use lopdf::{Dictionary, Object, Stream, dictionary};

    #[test]
    fn graphics_state_alpha_multiplies_image_soft_mask_at_both_resolutions() {
        for (opacity, expected) in [
            (0.0, [[0, 0, 255], [0, 0, 255], [0, 0, 255]]),
            (0.5, [[0, 0, 255], [64, 0, 191], [128, 0, 128]]),
            (1.0, [[0, 0, 255], [128, 0, 127], [255, 0, 0]]),
        ] {
            let mut doc = Document::with_version("1.4");
            let pages = doc.new_object_id();
            let mask = doc.add_object(Stream::new(
                dictionary! {
                    "Type" => "XObject", "Subtype" => "Image",
                    "Width" => 3, "Height" => 1, "BitsPerComponent" => 8,
                    "ColorSpace" => "DeviceGray",
                },
                vec![0, 128, 255],
            ));
            let image = doc.add_object(Stream::new(
                dictionary! {
                    "Type" => "XObject", "Subtype" => "Image",
                    "Width" => 3, "Height" => 1, "BitsPerComponent" => 8,
                    "ColorSpace" => "DeviceRGB", "SMask" => mask,
                },
                vec![255, 0, 0, 255, 0, 0, 255, 0, 0],
            ));
            let contents = doc.add_object(Stream::new(
                Dictionary::new(),
                b"0 0 1 rg 0 0 3 1 re f /Alpha gs 3 0 0 1 0 0 cm /Im Do".to_vec(),
            ));
            let page = doc.add_object(dictionary! {
                "Type" => "Page", "Parent" => pages,
                "MediaBox" => vec![0.into(), 0.into(), 3.into(), 1.into()],
                "Contents" => contents,
                "Resources" => dictionary! {
                    "XObject" => dictionary! { "Im" => image },
                    "ExtGState" => dictionary! { "Alpha" => dictionary! { "ca" => Object::Real(opacity) } },
                },
            });
            doc.set_object(
                pages,
                dictionary! {
                    "Type" => "Pages", "Kids" => vec![page.into()], "Count" => 1,
                },
            );
            let root = doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages });
            doc.trailer.set("Root", root);
            let mut bytes = Vec::new();
            doc.save_to(&mut bytes).unwrap();
            let pdf = PdfPages::from_bytes(&bytes).unwrap();
            let preview = pdf.render(0).unwrap().into_rgb8();
            assert_eq!(preview.dimensions(), (3, 1));
            for (x, color) in expected.into_iter().enumerate() {
                assert_eq!(preview.get_pixel(x as u32, 0).0, color, "ca={opacity}");
            }
            let ocr = pdf.render_for_ocr(0).unwrap().into_rgb8();
            for (x, color) in [2, 6, 10].into_iter().zip(expected) {
                assert_eq!(ocr.get_pixel(x, 2).0, color, "OCR ca={opacity}");
            }
        }
    }

    #[test]
    fn a_single_blended_image_uses_page_compositing_and_retains_scan_extraction() {
        let mut doc = Document::with_version("1.4");
        let pages = doc.new_object_id();
        let image = doc.add_object(Stream::new(
            dictionary! {
                "Type" => "XObject", "Subtype" => "Image",
                "Width" => 1, "Height" => 1, "BitsPerComponent" => 8,
                "ColorSpace" => "DeviceRGB",
            },
            vec![255, 0, 0],
        ));
        let content = doc.add_object(Stream::new(
            Dictionary::new(),
            b"/Blend gs 8 0 0 4 0 0 cm /Im Do".to_vec(),
        ));
        let page = doc.add_object(dictionary! {
            "Type" => "Page", "Parent" => pages,
            "MediaBox" => vec![0.into(), 0.into(), 8.into(), 4.into()],
            "Contents" => content,
            "Resources" => dictionary! {
                "XObject" => dictionary! { "Im" => image },
                "ExtGState" => dictionary! { "Blend" => dictionary! { "BM" => "Screen", "ca" => 0.5 } },
            },
        });
        doc.set_object(
            pages,
            dictionary! { "Type" => "Pages", "Kids" => vec![page.into()], "Count" => 1 },
        );
        let root = doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages });
        doc.trailer.set("Root", root);
        let mut bytes = Vec::new();
        doc.save_to(&mut bytes).unwrap();
        let pdf = PdfPages::from_bytes(&bytes).unwrap();
        let preview = pdf.render(0).unwrap().into_rgb8();
        assert_eq!(preview.dimensions(), (8, 4));
        let ocr = pdf.render_for_ocr(0).unwrap().into_rgb8();
        assert_eq!(ocr.dimensions(), (34, 17));
        for actual in [preview.get_pixel(3, 2).0, ocr.get_pixel(14, 8).0] {
            // A half-alpha sample falls between two u16 storage values, so
            // flattening can round one level from the ideal [255,128,128].
            for (actual, expected) in actual.into_iter().zip([255, 128, 128]) {
                assert!(actual.abs_diff(expected) <= 1);
            }
        }
        let scan = pdf.render_scan(0).unwrap().unwrap().into_rgb8();
        assert_eq!(scan.dimensions(), (1, 1));
        assert_eq!(scan.get_pixel(0, 0).0, [255, 0, 0]);
    }

    #[test]
    fn interpolated_soft_mask_blends_without_invisible_color_bleeding() {
        let mut doc = Document::with_version("1.4");
        let pages = doc.new_object_id();
        let mask = doc.add_object(Stream::new(
            dictionary! {
                "Type" => "XObject", "Subtype" => "Image",
                "Width" => 2, "Height" => 1, "BitsPerComponent" => 8,
                "ColorSpace" => "DeviceGray", "Interpolate" => true,
            },
            vec![0, 255],
        ));
        let image = doc.add_object(Stream::new(
            dictionary! {
                "Type" => "XObject", "Subtype" => "Image",
                "Width" => 2, "Height" => 1, "BitsPerComponent" => 8,
                "ColorSpace" => "DeviceRGB", "Interpolate" => true, "SMask" => mask,
            },
            vec![255, 0, 0, 0, 0, 255],
        ));
        let content = doc.add_object(Stream::new(
            Dictionary::new(),
            b"0.2 0.6 0.8 rg 0 0 8 4 re f /Blend gs 8 0 0 4 0 0 cm /Im Do".to_vec(),
        ));
        let page = doc.add_object(dictionary! {
            "Type" => "Page", "Parent" => pages,
            "MediaBox" => vec![0.into(), 0.into(), 8.into(), 4.into()],
            "Contents" => content,
            "Resources" => dictionary! {
                "XObject" => dictionary! { "Im" => image },
                "ExtGState" => dictionary! { "Blend" => dictionary! { "BM" => "Screen", "ca" => 0.6 } },
            },
        });
        doc.set_object(
            pages,
            dictionary! { "Type" => "Pages", "Kids" => vec![page.into()], "Count" => 1 },
        );
        let root = doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages });
        doc.trailer.set("Root", root);
        let mut bytes = Vec::new();
        doc.save_to(&mut bytes).unwrap();
        let pdf = PdfPages::from_bytes(&bytes).unwrap();
        for image in [pdf.render(0).unwrap(), pdf.render_for_ocr(0).unwrap()] {
            let image = image.into_rgb8();
            let y = image.height() / 2;
            assert_eq!(image.get_pixel(0, y).0, [51, 153, 204]);
            // Poppler 26.05.0's fully covered interior gives [51,153,234];
            // the ISO equation with ca=.6 gives 234.6, rounded here to 235.
            assert_eq!(image.get_pixel(image.width() - 2, y).0, [51, 153, 235]);
            let mut previous_blue = 204;
            let mut intermediate = 0;
            // The last OCR pixel can straddle the physical page boundary.
            for x in 0..image.width() - 1 {
                let [red, green, blue] = image.get_pixel(x, y).0;
                assert_eq!((red, green), (51, 153), "hidden red leaked at x={x}");
                assert!(blue >= previous_blue && blue <= 235);
                previous_blue = blue;
                intermediate += usize::from(blue > 204 && blue < 235);
            }
            assert!(intermediate >= 3, "the soft edge must remain interpolated");
        }
        // Sub-byte alpha must not be rounded away before unpremultiplication.
        let faint = RgbaImage::from_vec(2, 1, vec![255, 0, 0, 0, 0, 0, 255, 1]).unwrap();
        let precise = sample_precise(&faint, 0.375, 0.5, true);
        assert_eq!(precise, [0.0, 0.0, 63.75, 0.25]);
    }

    #[test]
    fn mixed_image_text_and_vector_match_explicit_paint() {
        // A rotated Form clips a three-color soft mask over blue. The page
        // reuses the Form's image name for a different, reflected image and
        // draws a yellow rule last. Page two paints the same cells as paths.
        let pages =
            PdfPages::from_bytes(include_bytes!("../tests/fixtures/mixed_vector_images.pdf"))
                .unwrap();
        let mixed = pages.render(0).unwrap().into_rgb8();
        let reference = pages.render(1).unwrap().into_rgb8();
        assert_eq!(mixed, reference);
        for color in [
            [0, 0, 255],
            [0, 128, 127],
            [0, 255, 255],
            [255, 255, 0],
            [255, 0, 0],
            [255, 255, 255],
        ] {
            assert!(mixed.pixels().any(|p| p.0 == color), "missing {color:?}");
        }
    }

    #[test]
    fn interpolated_transparent_neighbors_do_not_bleed() {
        let image = RgbaImage::from_vec(2, 1, vec![255, 0, 0, 0, 0, 0, 200, 255]).unwrap();
        assert_eq!(sample(&image, 0.5, 0.5, true), [0, 0, 25500, 128]);
        assert_eq!(sample(&image, 0.0, 0.5, true), [0, 0, 0, 0]);
        assert_eq!(sample(&image, 1.0, 0.5, true), [0, 0, 51000, 255]);
    }
}
