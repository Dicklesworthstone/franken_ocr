//! PDF image Decode arrays act on stored components before palette lookup or CMYK conversion.

use image::DynamicImage;
use lopdf::{Dictionary, Document, Object};

/// Colour keys name original, unsigned sample values, with one inclusive pair
/// per component. Indexed spaces have one component even for an RGB palette.
pub(super) fn color_key_ranges(
    doc: &Document,
    values: &[Object],
    bits: i64,
    components: usize,
) -> Result<Vec<[u16; 2]>, String> {
    if !matches!(bits, 1 | 2 | 4 | 8 | 16) {
        return Err(format!("unsupported colour-key Mask bit depth {bits}"));
    }
    if !matches!(components, 1 | 3 | 4) || values.len() != components * 2 {
        return Err(format!(
            "colour-key Mask needs {components} component pairs"
        ));
    }
    let maximum = (1i64 << bits) - 1;
    let endpoint = |value: &Object| -> Result<u16, String> {
        let value = doc
            .dereference(value)
            .and_then(|(_, value)| value.as_i64())
            .map_err(|e| format!("colour-key Mask endpoints must be integers: {e}"))?;
        if !(0..=maximum).contains(&value) {
            return Err(format!(
                "colour-key Mask endpoint exceeds {bits}-bit samples"
            ));
        }
        Ok(value as u16)
    };
    values
        .as_chunks::<2>()
        .0
        .iter()
        .map(|[low, high]| {
            let pair = [endpoint(low)?, endpoint(high)?];
            if pair[0] > pair[1] {
                return Err("reversed colour-key Mask range".into());
            }
            Ok(pair)
        })
        .collect()
}

/// Derive opacity without expanding the source samples. Rows are byte-padded,
/// components are MSB-first, and sixteen-bit samples retain both source bytes.
pub(super) fn color_key_alpha(
    data: &[u8],
    width: u32,
    height: u32,
    bits: i64,
    key: &[[u16; 2]],
) -> Result<Vec<u8>, String> {
    if !matches!(bits, 1 | 2 | 4 | 8 | 16) || !matches!(key.len(), 1 | 3 | 4) {
        return Err("invalid colour-key Mask sample layout".into());
    }
    let bits = bits as usize;
    let row_bits = (width as usize)
        .checked_mul(key.len())
        .and_then(|count| count.checked_mul(bits))
        .ok_or("colour-key sample row overflow")?;
    let row_bytes = row_bits.div_ceil(8);
    let required = row_bytes
        .checked_mul(height as usize)
        .ok_or("colour-key sample buffer overflow")?;
    if row_bytes == 0 || data.len() < required {
        return Err("truncated colour-key image samples".into());
    }
    let count = (width as usize)
        .checked_mul(height as usize)
        .ok_or("colour-key opacity size overflow")?;
    let mut alpha = Vec::new();
    alpha
        .try_reserve_exact(count)
        .map_err(|e| format!("allocate colour-key opacity: {e}"))?;
    let maximum = ((1u32 << bits) - 1) as u16;
    for row in data[..required].chunks_exact(row_bytes) {
        for x in 0..width as usize {
            let masked = key.iter().enumerate().all(|(channel, &[low, high])| {
                let bit = (x * key.len() + channel) * bits;
                let sample = if bits == 16 {
                    u16::from_be_bytes([row[bit / 8], row[bit / 8 + 1]])
                } else {
                    u16::from(row[bit / 8] >> (8 - bits - bit % 8)) & maximum
                };
                (low..=high).contains(&sample)
            });
            alpha.push(if masked { 0 } else { 255 });
        }
    }
    Ok(alpha)
}

/// Empty means that the default mapping is in effect.
pub(super) fn ranges(doc: &Document, dict: &Dictionary) -> Result<Vec<[f64; 2]>, String> {
    if !dict.has(b"Decode") {
        return Ok(Vec::new());
    }
    let values = dict
        .get_deref(b"Decode", doc)
        .and_then(Object::as_array)
        .map_err(|e| format!("invalid image Decode array: {e}"))?;
    if !matches!(values.len(), 2 | 6 | 8) {
        return Err("image Decode needs one pair per color component".into());
    }
    let number = |obj: &Object| -> Result<f64, String> {
        let (_, obj) = doc.dereference(obj).map_err(|e| format!("image Decode: {e}"))?;
        match obj {
            Object::Integer(i) => Ok(*i as f64),
            Object::Real(f) if f.is_finite() => Ok(f64::from(*f)),
            _ => Err("image Decode endpoints must be finite numbers".into()),
        }
    };
    values
        .as_chunks::<2>()
        .0
        .iter()
        .map(|[low, high]| Ok([number(low)?, number(high)?]))
        .collect()
}

fn default_mapping(ranges: &[[f64; 2]], channels: usize, high: f64) -> Result<bool, String> {
    if !ranges.is_empty() && ranges.len() != channels {
        return Err(format!("image Decode has {} pairs for {channels} components", ranges.len()));
    }
    Ok(ranges.iter().all(|pair| *pair == [0.0, high]))
}

fn mapped(sample: u16, max_sample: u16, [low, high]: [f64; 2], scale: f64) -> u8 {
    let value = low + f64::from(sample) / f64::from(max_sample) * (high - low);
    (value * scale).round().clamp(0.0, 255.0) as u8
}

/// Apply the small, per-component tables in place. The input contains unpacked
/// samples in pixel order, so row padding never enters the component cycle.
fn map_bytes(bytes: &mut [u8], max_sample: u8, ranges: &[[f64; 2]], scale: f64) {
    let tables: Vec<[u8; 256]> = ranges
        .iter()
        .map(|&pair| std::array::from_fn(|n| mapped(n as u16, u16::from(max_sample), pair, scale)))
        .collect();
    for pixel in bytes.chunks_exact_mut(tables.len()) {
        for (sample, table) in pixel.iter_mut().zip(&tables) {
            *sample = table[usize::from(*sample)];
        }
    }
}

/// Expand device components to 8 bits. PDF row padding is applied after the
/// last component of a row, even for packed RGB and CMYK.
pub(super) fn device_bytes(
    mut data: Vec<u8>,
    width: u32,
    height: u32,
    bits: i64,
    channels: usize,
    ranges: &[[f64; 2]],
) -> Result<Vec<u8>, String> {
    let identity = default_mapping(ranges, channels, 1.0)?;
    let row = (width as usize).checked_mul(channels).ok_or("sample row size overflow")?;
    let count = row.checked_mul(height as usize).ok_or("image sample count overflow")?;
    match bits {
        8 => {
            if data.len() < count {
                return Err("sample count does not match image dimensions".into());
            }
            data.truncate(count);
            if !identity {
                map_bytes(&mut data, u8::MAX, ranges, 255.0);
            }
            Ok(data)
        }
        1 | 2 | 4 => {
            let max_sample = (1u8 << bits) - 1;
            let row = u32::try_from(row).map_err(|_| "sample row too wide")?;
            let mut out = super::unpack_indices(&data, row, height, bits)?;
            if identity {
                let step = 255 / max_sample;
                for v in &mut out {
                    *v *= step;
                }
            } else {
                map_bytes(&mut out, max_sample, ranges, 255.0);
            }
            Ok(out)
        }
        16 => {
            let src = data.as_chunks::<2>().0.get(..count).ok_or("truncated 16-bit image samples")?;
            if identity {
                return Ok(src.iter().map(|bytes| bytes[0]).collect());
            }
            Ok(src.iter().zip(ranges.iter().cycle()).map(|(bytes, &pair)| {
                mapped(u16::from_be_bytes(*bytes), u16::MAX, pair, 255.0)
            }).collect())
        }
        other => Err(format!("unsupported bits-per-component {other}")),
    }
}

/// Indexed Decode ranges are measured in palette entries. The palette lookup
/// clamps the resulting integer to hival as its final step.
pub(super) fn map_indices(indices: &mut [u8], bits: i64, ranges: &[[f64; 2]]) -> Result<(), String> {
    let max_sample = ((1u16 << bits) - 1) as u8; // caller already unpacked 1/2/4/8-bit indices
    if !default_mapping(ranges, 1, f64::from(max_sample))? {
        map_bytes(indices, max_sample, ranges, 1.0);
    }
    Ok(())
}

/// JPEG and fax decoders return expanded samples. Apply Decode only while its
/// original components remain available (a color-converted CMYK JPEG does not
/// retain the four source channels).
pub(super) fn map_decoded_image(
    mut image: DynamicImage,
    color_space: &str,
    ranges: &[[f64; 2]],
) -> Result<DynamicImage, String> {
    if ranges.is_empty() {
        return Ok(image);
    }
    let channels = match color_space {
        "DeviceGray" | "CalGray" => 1,
        "DeviceRGB" | "CalRGB" => 3,
        "DeviceCMYK" => 4,
        other => return Err(format!("image Decode unsupported for color space {other}")),
    };
    if !default_mapping(ranges, channels, 1.0)? {
        match &mut image {
            DynamicImage::ImageLuma8(buf) if channels == 1 => map_bytes(buf, 255, ranges, 255.0),
            DynamicImage::ImageRgb8(buf) if channels == 3 => map_bytes(buf, 255, ranges, 255.0),
            _ => return Err(format!("image Decode requires the original {channels} components")),
        }
    }
    Ok(image)
}
