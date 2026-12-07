//! Decode the embedded JBIG2 organization used by PDF image XObjects.

use hayro_jbig2::{DecodeSettings, Decoder, Globals, Page};
use lopdf::{Dictionary, Document};

pub(super) fn decode(
    doc: &Document,
    bytes: &[u8],
    params: Option<&Dictionary>,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, String> {
    const MAX_STREAM_BYTES: usize = 64 << 20;
    if bytes.len() > MAX_STREAM_BYTES {
        return Err("encoded JBIG2 page exceeds the stream byte limit".into());
    }
    let settings = DecodeSettings { strict: true };
    let globals = params
        .and_then(|dict| dict.get(b"JBIG2Globals").ok())
        .map(|object| {
            let stream = doc
                .dereference(object)
                .and_then(|(_, object)| object.as_stream())
                .map_err(|e| format!("invalid JBIG2Globals stream: {e}"))?;
            let bytes = super::digital::stream_bytes(stream, MAX_STREAM_BYTES)?;
            Globals::new(&bytes, &settings).map_err(|e| format!("decode JBIG2Globals: {e}"))
        })
        .transpose()?;
    let page = Page::new_embedded(bytes, globals.as_ref(), &settings)
        .map_err(|e| format!("parse embedded JBIG2 page: {e}"))?;
    // Check before decoding the bitmap. The public image path has already
    // applied its pixel limit to the dimensions declared by the PDF.
    if (page.width(), page.height()) != (width, height) {
        return Err(format!(
            "JBIG2 page dimensions {}x{} disagree with PDF image {width}x{height}",
            page.width(),
            page.height()
        ));
    }
    let size = (width.div_ceil(8) as usize)
        .checked_mul(height as usize)
        .ok_or("JBIG2 sample size overflow")?;
    let mut samples = PackedSamples {
        data: Vec::with_capacity(size),
        bit: 0,
    };
    page.decode(&mut samples)
        .map_err(|e| format!("decode embedded JBIG2 page: {e}"))?;
    if samples.data.len() != size {
        return Err("JBIG2 sample count disagrees with image dimensions".into());
    }
    Ok(samples.data)
}

// The codec emits ink flags. PDF uses zero for black, packs high bits first,
// and starts each row on a byte boundary regardless of image width.
struct PackedSamples {
    data: Vec<u8>,
    bit: u8,
}

impl Decoder for PackedSamples {
    fn push_pixel(&mut self, black: bool) {
        if self.bit == 0 {
            self.data.push(0);
        }
        if !black {
            *self.data.last_mut().expect("current output byte") |= 0x80 >> self.bit;
        }
        self.bit = (self.bit + 1) % 8;
    }

    fn push_pixel_chunk(&mut self, black: bool, chunk_count: u32) {
        self.data.resize(
            self.data.len() + chunk_count as usize,
            if black { 0 } else { 255 },
        );
    }

    fn next_line(&mut self) {
        self.bit = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::super::PdfPages;
    use lopdf::{Dictionary, Document, Object};

    const BOOK: &[u8] = include_bytes!("../tests/fixtures/jbig2_book_scans.pdf");

    #[test]
    fn embedded_book_scans_keep_ink_polarity_packed_rows_and_global_patterns() {
        let book = PdfPages::from_bytes(BOOK).unwrap();
        for n in [0, 1, 3, 4] {
            let page = book.render(n).unwrap().into_rgb8();
            assert_eq!(page.dimensions(), (19, 12));
            for (x, y, sample) in page.enumerate_pixels() {
                let ink = y >= 2
                    && (x == 2
                        || x == 7
                        || x == 14
                        || y == 5 && (2..=7).contains(&x)
                        || y == 2 && (12..=16).contains(&x));
                let (dark, light) = match n {
                    0 => ([0; 3], [255; 3]),
                    1 => ([255; 3], [0; 3]),
                    _ => ([255, 0, 0], [0, 255, 255]),
                };
                assert_eq!(
                    sample.0,
                    if ink { dark } else { light },
                    "page {} at {x},{y}",
                    n + 1
                );
            }
        }

        // The third page consists solely of a halftone region that references
        // the shared 4x4 pattern dictionary in a separate compressed stream.
        let page = book.render_scan(2).unwrap().unwrap().into_luma8();
        assert_eq!(page.dimensions(), (20, 12));
        for (x, y, sample) in page.enumerate_pixels() {
            let ink = if (x / 4 + y / 4) % 3 == 0 {
                (x + y) % 2 == 0
            } else {
                x % 4 == y % 4
            };
            assert_eq!(sample[0], if ink { 0 } else { 255 }, "at {x},{y}");
        }
    }

    #[test]
    fn invalid_jbig2_resources_fail_with_page_context() {
        for (key, value, cause) in [
            ("Width", Object::Integer(20), "dimensions"),
            ("BitsPerComponent", Object::Integer(8), "BitsPerComponent"),
            (
                "ColorSpace",
                Object::Name(b"DeviceRGB".to_vec()),
                "single sample",
            ),
            (
                "DecodeParms",
                Object::Dictionary(Dictionary::from_iter([(
                    "JBIG2Globals",
                    Object::Integer(1),
                )])),
                "JBIG2Globals",
            ),
        ] {
            let mut doc = Document::load_mem(BOOK).unwrap();
            doc.get_object_mut((4, 0))
                .unwrap()
                .as_stream_mut()
                .unwrap()
                .dict
                .set(key, value);
            let mut bytes = Vec::new();
            doc.save_to(&mut bytes).unwrap();
            let error = PdfPages::from_bytes(&bytes)
                .unwrap()
                .render(0)
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("PDF page 1") && error.contains(cause),
                "{error}"
            );
        }
    }
}
