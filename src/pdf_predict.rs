//! Undo the per-row sample prediction carried by PDF Flate and LZW filters.

use lopdf::{Dictionary, Document, Object};

pub(super) fn integer(
    doc: &Document,
    params: Option<&Dictionary>,
    key: &[u8],
    default: i64,
) -> Result<i64, String> {
    let Some(dict) = params.filter(|p| p.has(key)) else {
        return Ok(default);
    };
    dict.get_deref(key, doc)
        .and_then(Object::as_i64)
        .map_err(|e| format!("invalid image {}: {e}", String::from_utf8_lossy(key)))
}

pub(super) fn undo(
    data: &mut Vec<u8>,
    doc: &Document,
    params: Option<&Dictionary>,
) -> Result<(), String> {
    let predictor = integer(doc, params, b"Predictor", 1)?;
    if predictor == 1 {
        return Ok(());
    }
    let positive = |key: &[u8], fallback| -> Result<usize, String> {
        let n = integer(doc, params, key, fallback)?;
        usize::try_from(n)
            .ok()
            .filter(|v| *v > 0)
            .ok_or_else(|| format!("invalid predictor {} {n}", String::from_utf8_lossy(key)))
    };
    let columns = positive(b"Columns", 1)?;
    let colors = positive(b"Colors", 1)?;
    let bits = positive(b"BitsPerComponent", 8)?;
    if !matches!(bits, 1 | 2 | 4 | 8 | 16) {
        return Err(format!("unsupported predictor BitsPerComponent {bits}"));
    }
    let samples = columns.checked_mul(colors).ok_or("predictor row too wide")?;
    let row_bytes = samples.checked_mul(bits).ok_or("predictor row too wide")?.div_ceil(8);
    match predictor {
        2 => {
            if !data.len().is_multiple_of(row_bytes) {
                return Err("truncated TIFF predictor row".into());
            }
            for row in data.chunks_exact_mut(row_bytes) {
                horizontal(row, samples, colors, bits);
            }
        }
        10..=15 => {
            // A PNG predictor tag occupies one byte even on sub-byte images.
            // Left and upper-left neighbours are bytes, separated by ceil(bpp).
            let bpp = (colors * bits).div_ceil(8);
            png_rows(data, row_bytes, bpp)?;
        }
        other => return Err(format!("unsupported PDF image predictor {other}")),
    }
    Ok(())
}

/// TIFF horizontal differences operate on component samples (including 16-bit
/// carry), restarting for each scanline. Preserve the low padding bits.
fn horizontal(row: &mut [u8], samples: usize, colors: usize, bits: usize) {
    match bits {
        8 => {
            for i in colors..samples {
                row[i] = row[i].wrapping_add(row[i - colors]);
            }
        }
        16 => {
            let words = row.as_chunks_mut::<2>().0;
            for i in colors..samples {
                let value = u16::from_be_bytes(words[i]);
                let left = u16::from_be_bytes(words[i - colors]);
                words[i] = value.wrapping_add(left).to_be_bytes();
            }
        }
        _ => {
            let mask = (1u8 << bits) - 1;
            let position = |index: usize| {
                let bit = index * bits;
                (bit / 8, 8 - bits - bit % 8)
            };
            for i in colors..samples {
                let (a, shift_a) = position(i);
                let (b, shift_b) = position(i - colors);
                let value = ((row[a] >> shift_a) & mask) + ((row[b] >> shift_b) & mask);
                row[a] = (row[a] & !(mask << shift_a)) | ((value & mask) << shift_a);
            }
        }
    }
}

fn paeth(left: u8, up: u8, upper_left: u8) -> u8 {
    let (a, b, c) = (i32::from(left), i32::from(up), i32::from(upper_left));
    let p = a + b - c;
    let (da, db, dc) = ((p - a).abs(), (p - b).abs(), (p - c).abs());
    if da <= db && da <= dc {
        left
    } else if db <= dc {
        up
    } else {
        upper_left
    }
}

fn png_rows(data: &mut Vec<u8>, row_bytes: usize, bpp: usize) -> Result<(), String> {
    let stride = row_bytes.checked_add(1).ok_or("predictor row too wide")?;
    if !data.len().is_multiple_of(stride) {
        return Err("truncated PNG predictor row".into());
    }
    let rows = data.len() / stride;
    for y in 0..rows {
        let dest = y * row_bytes;
        let src = y * stride + 1;
        let tag = data[src - 1];
        if tag == 0 {
            data.copy_within(src..src + row_bytes, dest);
            continue;
        }
        if tag > 4 {
            return Err(format!("invalid PNG predictor tag {tag}"));
        }
        for x in 0..row_bytes {
            let i = dest + x;
            let left = if x >= bpp { data[i - bpp] } else { 0 };
            let up = if y > 0 { data[i - row_bytes] } else { 0 };
            let guess = match tag {
                1 => left,
                2 => up,
                3 => ((u16::from(left) + u16::from(up)) / 2) as u8,
                _ => {
                    let upper_left = if y > 0 && x >= bpp { data[i - row_bytes - bpp] } else { 0 };
                    paeth(left, up, upper_left)
                }
            };
            data[i] = data[src + x].wrapping_add(guess);
        }
    }
    data.truncate(rows * row_bytes);
    Ok(())
}
