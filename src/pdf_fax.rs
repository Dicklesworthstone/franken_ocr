//! Group 3 (T.4) fax rows embedded in PDF. TIFF scanners and fax archives
//! use both one-dimensional Huffman runs and mixed reference-line coding.

use fax::BitReader;
use fax::maps::{Mode, black, mode, white};
use image::DynamicImage;
use lopdf::{Dictionary, Document, Object};

/// The Huffman tables may peek beyond a short final code. Zero-pad lookahead,
/// but only allow consuming bits that actually belong to the stream.
struct Bits<'a> {
    data: &'a [u8],
    at: u64,
}

impl BitReader for Bits<'_> {
    type Error = ();

    fn peek(&self, n: u8) -> Option<u16> {
        let i = (self.at / 8) as usize;
        let hi = u32::from(*self.data.get(i)?);
        let mid = u32::from(*self.data.get(i + 1).unwrap_or(&0));
        let lo = u32::from(*self.data.get(i + 2).unwrap_or(&0));
        let shift = 24 - (self.at % 8) as u8 - n;
        Some((((hi << 16 | mid << 8 | lo) >> shift) & ((1 << n) - 1)) as u16)
    }

    fn consume(&mut self, n: u8) -> Result<(), ()> {
        let next = self.at + u64::from(n);
        if next > self.data.len() as u64 * 8 {
            return Err(());
        }
        self.at = next;
        Ok(())
    }

    fn bits_to_byte_boundary(&self) -> u8 {
        ((8 - self.at % 8) % 8) as u8
    }
}

impl Bits<'_> {
    fn eol(&mut self) -> bool {
        // EOL is at least eleven zero bits followed by one. No run or
        // two-dimensional code begins with eleven zeros.
        if self.peek(11) != Some(0) {
            return false;
        }
        let start = self.at;
        while self.peek(1) == Some(0) {
            self.at += 1;
        }
        if self.at - start >= 11 && self.peek(1) == Some(1) {
            self.at += 1;
            true
        } else {
            self.at = start;
            false
        }
    }

    /// Locate the next marker after a damaged row. Leave it for row_start.
    fn seek_eol(&mut self, start: u64) -> bool {
        self.at = start;
        let mut zeros = 0u64;
        while let Some(bit) = self.peek(1) {
            if bit == 1 && zeros >= 11 {
                self.at -= 11;
                return true;
            }
            zeros = if bit == 0 { zeros + 1 } else { 0 };
            self.at += 1;
        }
        false
    }

    fn row_start(&mut self, required_eol: bool, aligned: bool) -> Result<(), String> {
        // TIFF encoders align the end of EOL with zero fill. PDF encoders
        // can also align the next row before writing its marker or its data.
        if self.eol() {
            return Ok(());
        }
        if aligned {
            let padding = self.bits_to_byte_boundary();
            if padding > 0 {
                if self.peek(padding) != Some(0) {
                    return Err("invalid CCITT byte-alignment padding".into());
                }
                self.consume(padding)
                    .map_err(|()| "truncated CCITT padding")?;
            }
            if self.eol() {
                return Ok(());
            }
        }
        if required_eol {
            return Err("missing CCITT Group 3 end-of-line marker".into());
        }
        Ok(())
    }

    fn run(&mut self, black_run: bool, available: u32) -> Result<u32, String> {
        let mut total = 0;
        loop {
            let n = if black_run {
                black::decode(self)
            } else {
                white::decode(self)
            }
            .ok_or("invalid or truncated CCITT Group 3 run")?;
            total += u32::from(n);
            if total > available {
                return Err("CCITT run exceeds the image width".into());
            }
            if n < 64 {
                return Ok(total);
            }
        }
    }
}

fn one_dimensional(bits: &mut Bits<'_>, edges: &mut Vec<u32>, width: u32) -> Result<(), String> {
    let mut x = 0;
    while x < width {
        let run = bits.run(edges.len() % 2 == 1, width - x)?;
        if run == 0 && !edges.is_empty() {
            return Err("empty interior CCITT run".into());
        }
        x += run;
        if x < width {
            edges.push(x);
        }
    }
    Ok(())
}

fn two_dimensional(
    bits: &mut Bits<'_>,
    edges: &mut Vec<u32>,
    reference: &[u32],
    width: u32,
) -> Result<(), String> {
    let mut x = 0;
    let mut first = true;
    while x < width {
        let black_run = edges.len() % 2 == 1;
        let mut b = reference.partition_point(|&p| p < x || (p == x && !first));
        // In a white run, b1 is the next white-to-black transition (even
        // index); in a black run it is the next black-to-white transition.
        if b % 2 != usize::from(black_run) {
            b += 1;
        }
        match mode::decode(bits).ok_or("invalid or truncated CCITT reference-line code")? {
            Mode::Pass => {
                let next = reference.get(b + 1).copied().unwrap_or(width);
                if next <= x {
                    return Err("invalid CCITT pass position".into());
                }
                x = next;
            }
            Mode::Vertical(delta) => {
                let b1 = reference.get(b).copied().unwrap_or(width);
                let next = b1
                    .checked_add_signed(i32::from(delta))
                    .filter(|&p| p <= width && (p > x || (first && p == 0)))
                    .ok_or("invalid CCITT vertical position")?;
                x = next;
                if x < width {
                    edges.push(x);
                }
            }
            Mode::Horizontal => {
                let run = bits.run(black_run, width - x)?;
                if run == 0 && !first {
                    return Err("empty interior CCITT horizontal run".into());
                }
                x += run;
                if x < width {
                    edges.push(x);
                }
                let run = bits.run(!black_run, width - x)?;
                if x < width && run == 0 {
                    return Err("empty interior CCITT horizontal run".into());
                }
                x += run;
                if x < width {
                    edges.push(x);
                }
            }
            Mode::Extension => return Err("unsupported CCITT uncompressed extension".into()),
            Mode::EOF => return Err("premature CCITT end-of-block".into()),
        }
        first = false;
    }
    Ok(())
}

fn line(
    bits: &mut Bits<'_>,
    edges: &mut Vec<u32>,
    previous: &[u32],
    width: u32,
    mixed: bool,
    first: bool,
) -> Result<(), String> {
    let one_d = if mixed {
        let tag = bits.peek(1).ok_or("missing CCITT line tag")?;
        bits.consume(1).map_err(|()| "truncated CCITT line tag")?;
        tag == 1
    } else {
        true
    };
    if one_d {
        one_dimensional(bits, edges, width)
    } else if first {
        Err("CCITT Group 3 first row must use one-dimensional coding".into())
    } else {
        two_dimensional(bits, edges, previous, width)
    }
}

pub(super) fn group3(
    bytes: &[u8],
    doc: &Document,
    params: Option<&Dictionary>,
    width: u32,
    height: u32,
    mixed: bool,
) -> Result<DynamicImage, String> {
    let integer = |key: &[u8], default| super::predict::integer(doc, params, key, default);
    let flag = |key: &[u8], default| -> Result<bool, String> {
        let Some(dict) = params.filter(|p| p.has(key)) else {
            return Ok(default);
        };
        dict.get_deref(key, doc)
            .and_then(Object::as_bool)
            .map_err(|e| format!("invalid CCITT {}: {e}", String::from_utf8_lossy(key)))
    };
    if integer(b"Columns", 1728)? != i64::from(width) {
        return Err("CCITT Columns does not match image Width".into());
    }
    let rows = integer(b"Rows", 0)?;
    let end_block = flag(b"EndOfBlock", true)?;
    if rows < 0 || (!end_block && rows != 0 && rows < i64::from(height)) {
        return Err("CCITT Rows is shorter than image Height".into());
    }
    let mut remaining_damage = u32::try_from(integer(b"DamagedRowsBeforeError", 0)?)
        .map_err(|_| "invalid CCITT damaged-row allowance")?;
    let mut last_damaged = false;
    let eol = flag(b"EndOfLine", false)?;
    let aligned = flag(b"EncodedByteAlign", false)?;
    let black_is_one = flag(b"BlackIs1", false)?;
    let mut bits = Bits { data: bytes, at: 0 };
    let mut previous = Vec::new();
    let mut edges = Vec::new();
    let mut out = Vec::new();
    // Stop at the XObject extent even if its filter stream has additional
    // rows or a trailing RTC. An early RTC cannot stand in for image pixels.
    for y in 0..height {
        bits.row_start(eol, aligned)?;
        let start = bits.at;
        let decoded = line(&mut bits, &mut edges, &previous, width, mixed, y == 0);
        if let Err(error) = decoded {
            if !eol || remaining_damage == 0 || !bits.seek_eol(start) {
                return Err(error);
            }
            remaining_damage -= 1;
            edges.clear();
            if !last_damaged {
                edges.extend_from_slice(&previous);
            }
            last_damaged = true;
        } else {
            last_damaged = false;
        }
        let mut value = if black_is_one { 0 } else { 255 };
        let mut start = 0;
        for &end in edges.iter().chain(std::iter::once(&width)) {
            out.resize(out.len() + (end - start) as usize, value);
            value = 255 - value;
            start = end;
        }
        std::mem::swap(&mut previous, &mut edges);
        edges.clear();
    }
    super::from_raw_gray(width, height, out)
}

#[cfg(test)]
mod tests {
    use crate::pdf::PdfPages;

    #[test]
    fn renders_real_group3_scans_with_optional_markers_and_mixed_coding() {
        // Five independent libtiff strips of the same image, including fax-3
        // mixed-mode K=2, makeup runs, fill bits, and TIFF CCITT RLE (no EOL).
        let pages =
            PdfPages::from_bytes(include_bytes!("../tests/fixtures/scan_group3_fax.pdf")).unwrap();
        let mut expected = Vec::new();
        for y in 0..9 {
            for x in 0..173 {
                let black = if y < 2 {
                    y == 1
                } else {
                    (8..20 + y).contains(&x)
                        || (31..36 + y).contains(&x)
                        || x == 50 - y
                        || x == 54 + y
                } || (y > 3 && x % 13 < 2);
                expected.push(if black { 0 } else { 255 });
            }
        }
        for page in 0..5 {
            let image = pages
                .render(page)
                .unwrap_or_else(|e| panic!("page {page}: {e}"))
                .into_luma8();
            assert_eq!(image.dimensions(), (173, 9));
            assert_eq!(image.as_raw(), &expected, "page {page}");
        }
        let recovered = pages.render(8).unwrap().into_luma8();
        assert_eq!(
            recovered.as_raw(),
            &[0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255]
        );
        assert!(pages.render(9).is_err()); // One tolerated error for two bad rows.
        let unaligned = pages.render(5).unwrap().into_luma8();
        assert_eq!(unaligned.as_raw(), &[255, 255, 255, 0, 0, 0]);
        assert!(pages.render(6).is_err());
        assert!(
            pages
                .render(7)
                .unwrap_err()
                .to_string()
                .contains("end-of-line")
        );
    }
}
