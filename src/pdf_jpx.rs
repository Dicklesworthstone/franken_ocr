//! Decode JPEG 2000 scans on their native pixel grid. The PDF image dictionary
//! supplies placement; the codestream supplies bit depth and component samples.

use anyhow::{Context, Result, bail, ensure};
use hayro_jpeg2000::{ColorSpace, DecodeSettings, DecoderContext, Image};
use image::DynamicImage;
use lopdf::{Dictionary, Document, Object};

const MAX_SAMPLES: u64 = 48 * 1024 * 1024;

pub(super) fn decode(
    bytes: &[u8],
    doc: &Document,
    dict: &Dictionary,
    space: Option<&Object>,
    size: (u32, u32),
) -> Result<DynamicImage> {
    check_geometry(bytes, size)?;
    let mode = dict
        .get(b"SMaskInData")
        .ok()
        .map(|v| doc.dereference(v)?.1.as_i64())
        .transpose()?
        .unwrap_or(0);
    ensure!(matches!(mode, 0 | 1), "unsupported JPX SMaskInData {mode}");
    ensure!(
        mode == 0 || !dict.has(b"SMask"),
        "conflicting embedded and external JPX soft masks"
    );
    ensure!(
        !dict.has(b"Mask") || dict.has(b"SMask"),
        "explicit JPX image masking is unsupported"
    );
    ensure!(
        !dict
            .get(b"ImageMask")
            .ok()
            .map(|v| doc.dereference(v)?.1.as_bool())
            .transpose()?
            .unwrap_or(false),
        "JPX stencil image is unsupported"
    );
    let settings = DecodeSettings {
        strict: true,
        ..Default::default()
    };
    let image = Image::new(bytes, &settings).map_err(|e| anyhow::anyhow!("JPX header: {e}"))?;
    ensure!(
        (image.width(), image.height()) == size,
        "JPX dimensions disagree with PDF image"
    );
    ensure!(
        mode == 0 || image.has_alpha(),
        "JPX image lacks the declared opacity channel"
    );
    let channels = usize::from(image.color_space().num_channels());
    let embedded = match image.color_space() {
        ColorSpace::Gray => Some(1),
        ColorSpace::RGB => Some(3),
        ColorSpace::CMYK => Some(4),
        _ => None,
    };
    let profile = super::icc::profile(doc, space).map_err(anyhow::Error::msg)?;
    let expected = if let Some(profile) = profile {
        super::icc::components(doc, profile).map_err(anyhow::Error::msg)?
    } else if let Some(space) = space {
        match space.as_name()? {
            b"DeviceGray" => 1,
            b"DeviceRGB" => 3,
            b"DeviceCMYK" => 4,
            name => bail!(
                "unsupported PDF color space /{} for JPX",
                String::from_utf8_lossy(name)
            ),
        }
    } else {
        embedded.context("unsupported embedded JPEG 2000 color space")?
    };
    ensure!(
        channels == expected,
        "PDF color space disagrees with JPX component count"
    );
    let stride = channels + usize::from(image.has_alpha());
    let pixels = u64::from(size.0) * u64::from(size.1);
    ensure!(
        pixels * stride as u64 <= MAX_SAMPLES,
        "JPX scan exceeds component sample limit"
    );

    let mut ctx = DecoderContext::default();
    let decoded = image
        .decode(&mut ctx)
        .map_err(|e| anyhow::anyhow!("JPX decode: {e}"))?;
    ensure!(
        decoded.components().len() == stride
            && decoded
                .components()
                .iter()
                .all(|c| c.samples().len() as u64 == pixels),
        "unexpected JPX component dimensions"
    );
    let mut samples = decoded.data_u8();
    let mut opacity = Vec::new();
    if image.has_alpha() {
        if mode == 1 {
            opacity.try_reserve_exact(pixels as usize)?;
        }
        for i in 0..pixels as usize {
            let start = i * stride;
            if mode == 1 {
                opacity.push(samples[start + channels]);
            }
            samples.copy_within(start..start + channels, i * channels);
        }
        samples.truncate(pixels as usize * channels);
    }

    let raster = if let Some(profile) = profile {
        super::icc::render(doc, profile, samples, size, 8, &[])
    } else {
        super::device_image(samples, size.0, size.1, channels)
    }
    .map_err(anyhow::Error::msg)?;
    if opacity.is_empty() {
        return Ok(raster);
    }
    let mut rgba = raster.into_rgba8();
    for (pixel, alpha) in rgba.pixels_mut().zip(opacity) {
        pixel[3] = alpha;
    }
    Ok(DynamicImage::ImageRgba8(rgba))
}

// Inspect SIZ before the decoder allocates tile and component storage. Declared
// PDF dimensions alone bound neither tile count nor wavelet working memory.
fn check_geometry(bytes: &[u8], size: (u32, u32)) -> Result<()> {
    ensure!(
        bytes.len() <= 128 * 1024 * 1024,
        "JPX payload exceeds byte limit"
    );
    let stream = if bytes.starts_with(&[0xff, 0x4f]) {
        bytes
    } else {
        let mut boxes = bytes;
        let mut stream = None;
        while !boxes.is_empty() {
            let (tag, payload) = next_box(&mut boxes)?;
            match tag {
                b"jp2c" => ensure!(
                    stream.replace(payload).is_none(),
                    "multiple JPX codestreams"
                ),
                b"jp2h" => {
                    let mut header = payload;
                    while !header.is_empty() {
                        let (tag, data) = next_box(&mut header)?;
                        match tag {
                            b"cmap" | b"pclr" => bail!("palettized JPX scan is unsupported"),
                            b"cdef" => ensure!(data.len() <= 2 + 6 * 5, "too many JPX channels"),
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }
        stream.context("missing JPX codestream")?
    };
    let siz = stream.get(..42).context("truncated JPX SIZ header")?;
    ensure!(
        siz.starts_with(&[0xff, 0x4f, 0xff, 0x51]),
        "invalid JPX codestream signature"
    );
    // ISO/IEC 15444-1 A.5.1: reference-grid extent, image origin, tile extent and tile origin.
    let [x, y, x0, y0, tw, th, tx, ty] = std::array::from_fn(|i| {
        let n = 8 + 4 * i;
        u32::from_be_bytes([siz[n], siz[n + 1], siz[n + 2], siz[n + 3]])
    });
    let components = u16::from_be_bytes([siz[40], siz[41]]);
    ensure!(
        x.checked_sub(x0) == Some(size.0) && y.checked_sub(y0) == Some(size.1),
        "JPX codestream dimensions disagree with PDF image"
    );
    ensure!(
        (1..=5).contains(&components)
            && u64::from(size.0) * u64::from(size.1) <= MAX_SAMPLES / u64::from(components),
        "JPX scan exceeds component sample limit"
    );
    ensure!(
        tw > 0 && th > 0 && tx <= x0 && ty <= y0 && x <= (1 << 20) && y <= (1 << 20),
        "unsupported JPX reference grid"
    );
    let tiles = u64::from((x - tx).div_ceil(tw)) * u64::from((y - ty).div_ceil(th));
    ensure!((1..=4096).contains(&tiles), "JPX scan exceeds tile limit");
    // The codec normalizes components to 8-bit samples for OCR. Admit the
    // common 1–16-bit inputs before any precision-dependent wavelet arithmetic.
    let table_len = 3 * usize::from(components);
    ensure!(
        usize::from(u16::from_be_bytes([siz[4], siz[5]])) == 38 + table_len,
        "invalid JPX SIZ segment length"
    );
    let table = stream
        .get(42..42 + table_len)
        .context("truncated JPX component table")?;
    for component in table.as_chunks::<3>().0 {
        ensure!(
            (component[0] & 0x7f) < 16 && component[1] != 0 && component[2] != 0,
            "unsupported JPX component precision or subsampling"
        );
    }
    Ok(())
}

fn next_box<'a>(input: &mut &'a [u8]) -> Result<(&'a [u8], &'a [u8])> {
    let bytes = *input;
    let header = bytes.get(..8).context("truncated JP2 box header")?;
    let (len, start) = match u32::from_be_bytes(header[..4].try_into()?) {
        0 => (bytes.len(), 8),
        1 => (
            usize::try_from(u64::from_be_bytes(
                bytes
                    .get(8..16)
                    .context("truncated JP2 extended length")?
                    .try_into()?,
            ))?,
            16,
        ),
        n => (usize::try_from(n)?, 8),
    };
    let payload = bytes.get(start..len).context("invalid JP2 box length")?;
    *input = &bytes[len..];
    Ok((&header[4..], payload))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lossless_jp2_and_raw_codestreams_render_at_native_resolution() {
        let pdf =
            super::super::PdfPages::from_bytes(include_bytes!("../tests/fixtures/scan_jpx.pdf"))
                .unwrap();
        // The source PGM/PPM samples are exact at lossless encoding. Page five
        // deliberately carries stale Decode and BitsPerComponent entries.
        assert_eq!(
            pdf.render(0).unwrap().into_luma8().into_raw(),
            [0, 17, 34, 51, 85, 136, 204, 255]
        );
        let colors = [
            255, 0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 64, 96, 128, 153, 170, 187,
            25, 75, 125,
        ];
        for page in [1, 2] {
            let image = pdf.render_scan(page).unwrap().unwrap().into_rgb8();
            assert_eq!(image.dimensions(), (4, 2));
            assert_eq!(image.into_raw(), colors);
        }
        assert_eq!(
            pdf.render(4).unwrap().into_luma8(),
            pdf.render(0).unwrap().into_luma8()
        );
        assert_eq!(pdf.render(5).unwrap().into_rgb8().into_raw(), colors);
        let composited = pdf.render(6).unwrap().into_rgb8();
        assert_eq!(composited.get_pixel(0, 0).0, [255, 255, 255]);
        assert_eq!(composited.get_pixel(1, 0).0, [0, 255, 0]);
        assert_eq!(composited.get_pixel(2, 0).0, [127, 127, 255]);
        assert!(
            pdf.render(7)
                .unwrap_err()
                .to_string()
                .contains("SMaskInData 2")
        );
        // Four raw components with DeviceCMYK use the fourth plane for black.
        assert_eq!(
            pdf.render(8).unwrap().into_rgb8().into_raw(),
            [
                0, 255, 255, 0, 0, 0, 127, 127, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 102, 85, 68, 0, 0, 0,
            ]
        );
        let error = pdf.render(3).unwrap_err().to_string();
        assert!(
            error.contains("PDF page 4") && error.contains("dimensions disagree"),
            "{error}"
        );
    }

    #[test]
    fn embedded_opacity_composites_over_the_painted_page() {
        let bytes = include_bytes!("../tests/fixtures/scan_jpx.pdf");
        let mut doc = Document::load_mem(bytes).unwrap();
        let page = doc.get_pages()[&7];
        let paint = b"1 1 0 rg 0 0 4 2 re f q 4 0 0 2 0 0 cm /I Do Q";
        let contents = doc.add_object(lopdf::Stream::new(Dictionary::new(), paint.to_vec()));
        doc.get_dictionary_mut(page)
            .unwrap()
            .set("Contents", contents);
        let mut bytes = Vec::new();
        doc.save_to(&mut bytes).unwrap();
        let pages = super::super::PdfPages::from_bytes(&bytes).unwrap();
        let raster = pages.render(6).unwrap().into_rgb8();
        assert_eq!(raster.get_pixel(0, 0).0, [255, 255, 0]);
        assert_eq!(raster.get_pixel(1, 0).0, [0, 255, 0]);
        assert_eq!(raster.get_pixel(2, 0).0, [127, 127, 128]);
    }

    #[test]
    fn excessive_component_and_tile_work_is_rejected_from_header() {
        let mut siz = [0; 42];
        siz[..4].copy_from_slice(&[0xff, 0x4f, 0xff, 0x51]);
        siz[8..12].copy_from_slice(&8192u32.to_be_bytes());
        siz[12..16].copy_from_slice(&4096u32.to_be_bytes());
        siz[24..28].copy_from_slice(&1u32.to_be_bytes());
        siz[28..32].copy_from_slice(&1u32.to_be_bytes());
        siz[41] = 3;
        assert!(
            check_geometry(&siz, (8192, 4096))
                .unwrap_err()
                .to_string()
                .contains("sample limit")
        );
        siz[41] = 1;
        assert!(
            check_geometry(&siz, (8192, 4096))
                .unwrap_err()
                .to_string()
                .contains("tile limit")
        );
    }
}
