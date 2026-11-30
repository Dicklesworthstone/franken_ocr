//! Approximate ICCBased scan color with its declared PDF device alternate.
//! No profile bytes or external color-management runtime are needed for this path.

use image::DynamicImage;
use lopdf::{Dictionary, Document, Object};

pub(super) fn profile<'a>(
    doc: &'a Document,
    image_dict: &'a Dictionary,
) -> Result<Option<&'a Dictionary>, String> {
    if !image_dict.has(b"ColorSpace") {
        return Ok(None);
    }
    let color = image_dict.get_deref(b"ColorSpace", doc).map_err(|e| e.to_string())?;
    let Object::Array(items) = color else {
        return Ok(None);
    };
    if items.first().and_then(|item| item.as_name().ok()) != Some(b"ICCBased") {
        return Ok(None);
    }
    let [_, profile] = items.as_slice() else {
        return Err("ICCBased image needs exactly one profile stream".into());
    };
    let stream = doc.dereference(profile)
        .and_then(|(_, obj)| obj.as_stream())
        .map_err(|e| format!("invalid ICCBased profile stream: {e}"))?;
    Ok(Some(&stream.dict))
}

pub(super) fn components(doc: &Document, profile: &Dictionary) -> Result<usize, String> {
    let n = profile.get_deref(b"N", doc)
        .and_then(Object::as_i64)
        .map_err(|e| format!("invalid ICCBased profile N: {e}"))?;
    match n {
        1 | 3 | 4 => Ok(n as usize),
        _ => Err(format!("unsupported ICCBased component count {n}")),
    }
}

/// ISO 32000-1 tables 66 and 90. Image Decode defaults to the profile Range;
/// regardless of Decode, components entering the alternate are clipped to Range.
pub(super) fn ranges(
    doc: &Document,
    profile: &Dictionary,
    components: usize,
) -> Result<Vec<[f64; 2]>, String> {
    if !profile.has(b"Range") {
        return Ok(vec![[0.0, 1.0]; components]);
    }
    let values = profile.get_deref(b"Range", doc)
        .and_then(Object::as_array)
        .map_err(|e| format!("invalid ICCBased Range: {e}"))?;
    if values.len() != components * 2 {
        return Err(format!("ICCBased Range needs {components} pairs"));
    }
    let number = |item: &Object| -> Result<f64, String> {
        match doc.dereference(item).map_err(|e| e.to_string())?.1 {
            Object::Real(f) if f.is_finite() => Ok(f64::from(*f)),
            Object::Integer(n) => Ok(*n as f64),
            _ => Err("invalid ICCBased Range endpoint".into()),
        }
    };
    values.as_chunks::<2>().0.iter().map(|[a, b]| {
        let pair = [number(a)?, number(b)?];
        if pair[0] > pair[1] {
            return Err("reversed ICCBased Range limits".into());
        }
        Ok(pair)
    }).collect()
}

fn check_device_alternate(doc: &Document, profile: &Dictionary, n: usize) -> Result<(), String> {
    // Absent Alternate selects DeviceGray, DeviceRGB or DeviceCMYK by N.
    if !profile.has(b"Alternate") {
        return Ok(());
    }
    let alternative = profile.get_deref(b"Alternate", doc)
        .map_err(|e| format!("invalid ICCBased Alternate: {e}"))?;
    let channels = match alternative.as_name().ok() {
        Some(b"DeviceGray") => 1,
        Some(b"DeviceRGB") => 3,
        Some(b"DeviceCMYK") => 4,
        _ => return Err("unsupported non-device ICCBased Alternate".into()),
    };
    if channels != n {
        return Err(format!("ICCBased Alternate has {channels} components but N is {n}"));
    }
    Ok(())
}

pub(super) fn render(
    doc: &Document,
    profile: &Dictionary,
    samples: Vec<u8>,
    size: (u32, u32),
    bits: i64,
    decode: &[[f64; 2]],
) -> Result<DynamicImage, String> {
    let n = components(doc, profile)?;
    check_device_alternate(doc, profile, n)?;
    let bounds = ranges(doc, profile, n)?;
    let mapping = if decode.is_empty() { bounds.as_slice() } else { decode };
    let (width, height) = size;
    let mut bytes = super::samples::device_bytes(samples, width, height, bits, n, mapping)?;
    if !decode.is_empty() && bounds.iter().any(|pair| *pair != [0.0, 1.0]) {
        // Quantization is monotonic, so clipping the quantized value between
        // quantized bounds gives the same device sample as clipping first.
        let byte = |v: f64| (v * 255.0).round().clamp(0.0, 255.0) as u8;
        let limits: Vec<_> = bounds.iter().map(|&[lo, hi]| (byte(lo), byte(hi))).collect();
        for pixel in bytes.chunks_exact_mut(n) {
            for (sample, &(lo, hi)) in pixel.iter_mut().zip(&limits) {
                *sample = (*sample).clamp(lo, hi);
            }
        }
    }
    super::device_image(bytes, width, height, n)
}
