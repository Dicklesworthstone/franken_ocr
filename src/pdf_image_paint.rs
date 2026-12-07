//! Inverse-map PDF images into the supersampled page, preserving draw order,
//! the current transformation, clip masks, and transparency.

use image::RgbaImage;
use lopdf::Document;

use super::super::scan::PaintImage;
use super::{Matrix, Point, SUPERSAMPLE, SupersampledRaster};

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
        doc: &'a Document,
        source: PaintImage<'a>,
    ) -> Result<(), String> {
        let det = matrix.a * matrix.d - matrix.b * matrix.c;
        if !det.is_finite() {
            return Err("non-finite image placement".into());
        }
        if det == 0.0 {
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
        let scale = f64::from(SUPERSAMPLE);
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
                    let value = (src + backdrop * (255 - a) + 127) / 255;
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
