//! Inverse-map PDF images into the supersampled page, preserving draw order,
//! the current transformation, clip masks, and transparency.

use image::RgbaImage;
use lopdf::Document;

use super::super::scan::PaintImage;
use super::{Matrix, Point, SupersampledRaster};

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
    pub(super) fn paint<'a>(
        &mut self,
        raster: &mut SupersampledRaster,
        matrix: Matrix,
        fill: [u8; 3],
        opacity: f64,
        doc: &'a Document,
        source: PaintImage<'a>,
    ) -> Result<(), String> {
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
        self.device_samples = self
            .device_samples
            .checked_sub(u64::from(right - left) * u64::from(bottom - top))
            .ok_or("composited image sampling budget exceeded")?;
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
                let (image, interpolate) = match decoded {
                    Some(ref image) => image,
                    None => decoded.insert(
                        source
                            .decode(doc, &mut self.source_pixels, fill)
                            .map_err(|e| format!("image XObject: {e:#}"))?,
                    ),
                };
                let [r, g, b, a] = sample(image, u, 1.0 - v, *interpolate);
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

// Interpolate the color times opacity to avoid bleeding the invisible colors
// of neighboring transparent pixels into the paint.
fn sample(image: &RgbaImage, u: f64, v: f64, interpolate: bool) -> [u32; 4] {
    let fetch = |x: i64, y: i64| {
        let x = x.clamp(0, i64::from(image.width()) - 1) as u32;
        let y = y.clamp(0, i64::from(image.height()) - 1) as u32;
        let [r, g, b, a] = image.get_pixel(x, y).0.map(u32::from);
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
        let top = f64::from(a[i]) * (1.0 - dx) + f64::from(b[i]) * dx;
        let bottom = f64::from(c[i]) * (1.0 - dx) + f64::from(d[i]) * dx;
        (top * (1.0 - dy) + bottom * dy).round() as u32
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
