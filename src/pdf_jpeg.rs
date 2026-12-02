//! Apply PDF Decode to JPEGs while the required source channels are available.

use image::DynamicImage;
use lopdf::{Document, Object};

/// Compressed JPEGs without a PDF remap retain the image crate's usual color
/// conversion (including CMYK and YCCK). Decode maps are expressed in the
/// image's declared PDF space, which can differ from the decoder's RGB output.
pub(super) fn decode(
    bytes: &[u8],
    doc: &Document,
    space: Option<&Object>,
    color_space: &str,
    ranges: &[[f64; 2]],
    width: u32,
    height: u32,
) -> Result<DynamicImage, String> {
    let ordinary = || {
        image::load_from_memory_with_format(bytes, image::ImageFormat::Jpeg)
            .map_err(|e| format!("JPEG (DCTDecode) decode failed: {e}"))
    };
    if ranges.is_empty() {
        return ordinary();
    }
    if color_space == "ICCBased" {
        if icc_default(doc, space, ranges)? {
            return ordinary();
        }
        return Err("non-default JPEG Decode for an ICCBased color space is unsupported".into());
    }
    if color_space != "DeviceCMYK" || ranges.iter().all(|p| *p == [0.0, 1.0]) {
        return super::samples::map_decoded_image(ordinary()?, color_space, ranges);
    }
    if ranges.len() != 4 {
        return Err("DeviceCMYK JPEG Decode requires four component pairs".into());
    }

    use zune_jpeg::zune_core::{bytestream::ZCursor, colorspace::ColorSpace, options::DecoderOptions};
    let options = DecoderOptions::default()
        .set_strict_mode(false)
        .set_max_width(width as usize)
        .set_max_height(height as usize);
    let mut decoder = zune_jpeg::JpegDecoder::new_with_options(ZCursor::new(bytes), options);
    let jpeg_error = |e| format!("JPEG (DCTDecode) decode failed: {e}");
    decoder.decode_headers().map_err(jpeg_error)?;
    let space = decoder.input_colorspace();
    if !matches!(space, Some(ColorSpace::CMYK | ColorSpace::YCCK))
        || decoder.info().is_none_or(|info| info.components != 4)
        || decoder.dimensions() != Some((width as usize, height as usize))
    {
        return Err("DeviceCMYK JPEG header disagrees with its PDF image".into());
    }
    // zune-jpeg converts CMYK to RGB as encoded C/M/Y times encoded K.
    // Its YCCK path complements the YCbCr-converted channels before that
    // multiplication. Both already account for the full inverted Decode.
    if ranges.iter().all(|p| *p == [1.0, 0.0]) {
        return ordinary();
    }
    if space != Some(ColorSpace::CMYK) {
        return Err("custom YCCK JPEG Decode requires untransformed CMYK components".into());
    }
    // Ask the same JPEG decoder for the four source components and apply
    // the PDF ranges before subtractive color conversion discards K.
    decoder.set_options(decoder.options().jpeg_set_out_colorspace(ColorSpace::CMYK));
    let len = decoder.output_buffer_size().ok_or("JPEG buffer size overflow")?;
    if image::Limits::default().max_alloc.is_some_and(|limit| len as u64 > limit) {
        return Err("CMYK JPEG exceeds the image decoder allocation limit".into());
    }
    let mut data = Vec::new();
    data.try_reserve_exact(len).map_err(|e| format!("allocate CMYK JPEG: {e}"))?;
    data.resize(len, 0);
    decoder.decode_into(&mut data).map_err(jpeg_error)?;
    super::raw_samples_to_image(data, width, height, 8, "DeviceCMYK", ranges)
}

/// ISO 32000-1 table 90 defines the default Decode for ICCBased as the
/// profile stream's Range; each component defaults to [0, 1] when omitted.
fn icc_default(doc: &Document, space: Option<&Object>, ranges: &[[f64; 2]]) -> Result<bool, String> {
    let profile = super::icc::profile(doc, space)?.ok_or("missing ICCBased JPEG profile")?;
    let components = super::icc::components(doc, profile)?;
    if components != ranges.len() {
        return Err("JPEG Decode pair count disagrees with ICC profile N".into());
    }
    Ok(super::icc::ranges(doc, profile, components)?.as_slice() == ranges)
}

#[cfg(test)]
mod tests {
    use crate::pdf::PdfPages;

    #[test]
    fn adobe_cmyk_and_icc_decode_use_the_original_component_space() {
        let pdf = PdfPages::from_bytes(include_bytes!("../tests/fixtures/jpeg_pdf_decode.pdf"))
            .expect("open the scanned pages");
        let rgb = |i| pdf.render(i).expect("decode scanned page").into_rgb8();
        // Three 8-pixel-wide constant MCUs encode white, magenta and black.
        let base = rgb(0);
        let colors = |page: &image::RgbImage| [3, 11, 19].map(|x| page.get_pixel(x, 3).0);
        assert_eq!(colors(&base), [[255; 3], [255, 0, 255], [0; 3]]);
        assert_eq!(rgb(1), base); // full CMYK inversion is already in the JPEG render
        assert_eq!(colors(&rgb(2)), [[0; 3], [0; 3], [255; 3]]); // only K retains its polarity
        assert_eq!(colors(&rgb(3)), [[255; 3], [0; 3], [0; 3]]); // Adobe YCCK
        let ordinary_rgb = rgb(7);
        assert_eq!(rgb(4), ordinary_rgb); // implicit ICC profile Range
        assert_eq!(rgb(5), ordinary_rgb); // explicit non-unit profile Range
        assert!(pdf.render(6).unwrap_err().to_string().contains("non-default"));
    }
}
