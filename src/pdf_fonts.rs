//! Decode character codes in PDF text-show operators (ISO 32000-1 §9.10).
use std::cell::OnceCell;
use std::collections::BTreeMap;
use std::sync::Arc;

use lopdf::{Dictionary, Document, Encoding, Object, Stream, content::Content, dictionary};

const MAX_CMAP_BYTES: usize = 4 << 20;
const MAX_CMAP_CHAIN_BYTES: usize = 16 << 20;
const MAX_CMAP_DEPTH: usize = 16;
const MAX_CMAP_RANGES: usize = 65_536;
const MAX_CODESPACE_RANGES: usize = 256;
const MAX_FONT_PROGRAM_BYTES: usize = 16 << 20;
const MAX_STRING_BYTES: usize = 16 << 20;

pub(super) struct TextFont<'a> {
    doc: &'a Document,
    font: &'a Dictionary,
    decoder: OnceCell<Result<Decoder<'a>, String>>,
    simple_fallback: OnceCell<Result<Vec<Option<String>>, String>>,
    widths: Option<FontWidths<'a>>,
}

enum Decoder<'a> {
    Unicode(UnicodeMap),
    Simple(Vec<Option<String>>),
    Named(Encoding<'a>),
}

impl<'a> TextFont<'a> {
    pub(super) fn new(doc: &'a Document, font: &'a Dictionary) -> Self {
        Self {
            doc,
            font,
            decoder: OnceCell::new(),
            simple_fallback: OnceCell::new(),
            widths: FontWidths::load(doc, font),
        }
    }

    fn decoder(doc: &'a Document, font: &'a Dictionary) -> Result<Decoder<'a>, String> {
        if font.has(b"ToUnicode") {
            // ToUnicode describes character codes before their rendering
            // encoding is applied, including for simple Type1/TrueType fonts.
            let stream = font
                .get_deref(b"ToUnicode", doc)
                .and_then(Object::as_stream)
                .map_err(|e| format!("invalid ToUnicode stream: {e}"))?;
            let map = UnicodeMap::from_stream(doc, stream)?;
            if font.get(b"Subtype").and_then(Object::as_name).ok() == Some(b"Type0") {
                return Ok(Decoder::Unicode(map));
            }
            // Simple fonts consume exactly one byte per character. Keep the
            // valid mappings here and consult the rendering encoding only
            // when an actually used code lacks a valid Unicode destination.
            return Ok(Decoder::Simple(
                (0..=255).map(|b| map.decode(&[b]).ok()).collect(),
            ));
        }
        if font.get(b"Subtype").and_then(Object::as_name).ok() == Some(b"Type0") {
            // Identity-H/V glyph CIDs are not Unicode code points.
            return match font
                .get_deref(b"Encoding", doc)
                .and_then(Object::as_name)
                .ok()
            {
                Some(name @ (b"UniGB-UCS2-H" | b"UniGB-UTF16-H")) => {
                    Ok(Decoder::Named(Encoding::SimpleEncoding(name)))
                }
                _ => Err("composite PDF font has no supported Unicode mapping".into()),
            };
        }

        Ok(Decoder::Simple(Self::simple_table(doc, font)?))
    }

    fn simple_table(doc: &Document, font: &Dictionary) -> Result<Vec<Option<String>>, String> {
        let encoding = font
            .get(b"Encoding")
            .ok()
            .map(|object| doc.dereference(object).map(|(_, enc)| enc))
            .transpose()
            .map_err(|e| format!("invalid font Encoding reference: {e}"))?;
        let (base, differences) = match encoding {
            None => (None, None),
            Some(Object::Name(name)) => (Some(name.as_slice()), None),
            Some(Object::Dictionary(dict)) => {
                let base = if dict.has(b"BaseEncoding") {
                    Some(
                        dict.get_deref(b"BaseEncoding", doc)
                            .and_then(Object::as_name)
                            .map_err(|e| format!("invalid BaseEncoding: {e}"))?,
                    )
                } else {
                    None
                };
                let diff = if dict.has(b"Differences") {
                    Some(
                        dict.get_deref(b"Differences", doc)
                            .and_then(Object::as_array)
                            .map_err(|e| format!("invalid font Differences: {e}"))?,
                    )
                } else {
                    None
                };
                (base, diff)
            }
            _ => return Err("invalid simple font Encoding".into()),
        };
        let mut table = match base {
            Some(name) => simple_encoding(doc, name)?,
            None => builtin_encoding(doc, font)?,
        };
        if let Some(items) = differences {
            let mut index = None;
            for item in items {
                match item {
                    Object::Integer(n) if (0..=255).contains(n) => index = Some(*n as usize),
                    Object::Name(name) => {
                        let i = index
                            .filter(|&i| i < 256)
                            .ok_or("invalid code in font Differences")?;
                        table[i] = glyph_text(doc, name);
                        index = Some(i + 1);
                    }
                    _ => return Err("invalid entry in font Differences".into()),
                }
            }
        }
        Ok(table)
    }

    /// The horizontal advance in ems, number of encoded characters, and
    /// occurrences of single-byte code 32 to which PDF word spacing applies.
    pub(super) fn advance(&self, bytes: &[u8]) -> Option<(f64, usize, usize)> {
        self.widths.as_ref()?.advance(bytes)
    }

    pub(super) fn decode(&self, bytes: &[u8]) -> Result<String, String> {
        // Marked content with ActualText only needs glyph advances.
        let decoder = self
            .decoder
            .get_or_init(|| Self::decoder(self.doc, self.font));
        match decoder.as_ref().map_err(Clone::clone)? {
            Decoder::Unicode(map) => map.decode(bytes),
            Decoder::Named(encoding) => encoding.bytes_to_string(bytes).map_err(|e| e.to_string()),
            Decoder::Simple(table) => {
                let mut text = String::new();
                for &byte in bytes {
                    let index = usize::from(byte);
                    let glyph = match table[index].as_deref() {
                        None if self.font.has(b"ToUnicode") => self
                            .simple_fallback
                            .get_or_init(|| Self::simple_table(self.doc, self.font))
                            .as_ref()
                            .map_err(Clone::clone)?[index]
                            .as_deref(),
                        mapped => mapped,
                    }
                    .ok_or_else(|| {
                        format!("font has no Unicode mapping for character code {byte:#04x}")
                    })?;
                    append(&mut text, glyph)?;
                }
                Ok(text)
            }
        }
    }

    /// Decode `bytes` through this font's admitted Unicode mapping without
    /// guessing unmapped glyphs. Returns `(decoded_text, unmapped_glyph_count)`.
    pub(super) fn decode_counted(&self, bytes: &[u8]) -> (String, usize) {
        if bytes.is_empty() {
            return (String::new(), 0);
        }
        let is_type0 = self.font.get(b"Subtype").and_then(Object::as_name).ok() == Some(b"Type0");
        let decoder = self
            .decoder
            .get_or_init(|| Self::decoder(self.doc, self.font));
        let Ok(decoder) = decoder.as_ref() else {
            let unmapped = if is_type0 {
                bytes.len().div_ceil(2)
            } else {
                bytes.len()
            };
            return (String::new(), unmapped.max(1));
        };
        match decoder {
            Decoder::Unicode(map) => map.decode_counted(bytes, is_type0),
            Decoder::Named(encoding) => match encoding.bytes_to_string(bytes) {
                Ok(decoded) => {
                    let mut clean = String::with_capacity(decoded.len());
                    let mut unmapped = 0usize;
                    for ch in decoded.chars() {
                        if ch == '\u{fffd}' || ch == '\0' {
                            unmapped += 1;
                        } else {
                            clean.push(ch);
                        }
                    }
                    (clean, unmapped)
                }
                Err(_) => {
                    let unmapped = if is_type0 {
                        bytes.len().div_ceil(2)
                    } else {
                        bytes.len()
                    };
                    (String::new(), unmapped.max(1))
                }
            },
            Decoder::Simple(table) => {
                let mut text = String::new();
                let mut unmapped = 0usize;
                for &byte in bytes {
                    let index = usize::from(byte);
                    let glyph = match table[index].as_deref() {
                        None if self.font.has(b"ToUnicode") => self
                            .simple_fallback
                            .get_or_init(|| Self::simple_table(self.doc, self.font))
                            .as_ref()
                            .ok()
                            .and_then(|fb| fb[index].as_deref()),
                        mapped => mapped,
                    };
                    match glyph {
                        Some(s) if !s.is_empty() && !s.contains('\u{fffd}') => {
                            if append(&mut text, s).is_err() {
                                unmapped += 1;
                            }
                        }
                        _ => unmapped += 1,
                    }
                }
                (text, unmapped)
            }
        }
    }
}

enum FontWidths<'a> {
    Standard(Vec<Option<f64>>),
    Simple {
        first: usize,
        widths: &'a [Object],
        missing: Option<f64>,
        scale: f64,
    },
    Identity {
        default: f64,
        ranges: BTreeMap<u16, CidWidths<'a>>,
    },
}

enum CidWidths<'a> {
    Array(&'a [Object]),
    Constant { last: u16, width: f64 },
}

impl<'a> FontWidths<'a> {
    fn load(doc: &'a Document, font: &'a Dictionary) -> Option<Self> {
        if font.get(b"Subtype").and_then(Object::as_name).ok() == Some(b"Type0") {
            // For Identity-H the two-byte character code IS the horizontal
            // descendant font's CID. Other composite CMaps can remap CIDs.
            if font.get_deref(b"Encoding", doc).ok()?.as_name().ok()? != b"Identity-H" {
                return None;
            }
            let descendants = font
                .get_deref(b"DescendantFonts", doc)
                .ok()?
                .as_array()
                .ok()?;
            let cid_font = doc
                .dereference(descendants.first()?)
                .ok()?
                .1
                .as_dict()
                .ok()?;
            let default = cid_font
                .get_deref(b"DW", doc)
                .and_then(Object::as_float)
                .map_or(1000., f64::from);
            let mut ranges = BTreeMap::new();
            if cid_font.has(b"W") {
                let mut items = cid_font.get_deref(b"W", doc).ok()?.as_array().ok()?.iter();
                while let Some(first) = items.next() {
                    let first = u16::try_from(first.as_i64().ok()?).ok()?;
                    let (_, entry) = doc.dereference(items.next()?).ok()?;
                    let values = match entry {
                        Object::Array(values) if values.len() <= 65536 - usize::from(first) => {
                            CidWidths::Array(values.as_slice())
                        }
                        Object::Integer(last) => {
                            let last = u16::try_from(*last).ok()?;
                            if last < first {
                                return None;
                            }
                            let width = f64::from(items.next()?.as_float().ok()?);
                            CidWidths::Constant { last, width }
                        }
                        _ => return None,
                    };
                    ranges.insert(first, values);
                }
            }
            return Some(Self::Identity { default, ranges });
        }

        if !font.has(b"Widths")
            && font
                .get_deref(b"Subtype", doc)
                .and_then(Object::as_name)
                .ok()
                == Some(b"Type1")
        {
            return super::vector::standard_font_widths(doc, font).map(Self::Standard);
        }
        let widths = font
            .get_deref(b"Widths", doc)
            .ok()?
            .as_array()
            .ok()?
            .as_slice();
        let first = usize::try_from(font.get(b"FirstChar").ok()?.as_i64().ok()?).ok()?;
        let missing = font
            .get_deref(b"FontDescriptor", doc)
            .and_then(Object::as_dict)
            .and_then(|d| d.get_deref(b"MissingWidth", doc))
            .and_then(Object::as_float)
            .ok()
            .map(f64::from);
        let scale = if font.get(b"Subtype").and_then(Object::as_name).ok() == Some(b"Type3") {
            let m = font.get_deref(b"FontMatrix", doc).ok()?.as_array().ok()?;
            if m.get(1)?.as_float().ok()? != 0. {
                return None;
            }
            f64::from(m.first()?.as_float().ok()?)
        } else {
            0.001
        };
        Some(Self::Simple {
            first,
            widths,
            missing,
            scale,
        })
    }

    fn advance(&self, bytes: &[u8]) -> Option<(f64, usize, usize)> {
        match self {
            Self::Standard(widths) => {
                let units: f64 = bytes
                    .iter()
                    .map(|&code| widths[usize::from(code)])
                    .sum::<Option<_>>()?;
                Some((
                    units / 1000.,
                    bytes.len(),
                    bytes.iter().filter(|&&b| b == 32).count(),
                ))
            }
            Self::Simple {
                first,
                widths,
                missing,
                scale,
            } => {
                let mut total = 0.;
                for &code in bytes {
                    total += usize::from(code)
                        .checked_sub(*first)
                        .and_then(|i| widths.get(i))
                        .and_then(|w| w.as_float().ok())
                        .map(f64::from)
                        .or(*missing)?;
                }
                Some((
                    total * scale,
                    bytes.len(),
                    bytes.iter().filter(|&&b| b == 32).count(),
                ))
            }
            Self::Identity { default, ranges } => {
                if !bytes.len().is_multiple_of(2) {
                    return None;
                }
                let mut total = 0.;
                for &pair in bytes.as_chunks::<2>().0 {
                    let cid = u16::from_be_bytes(pair);
                    let width = match ranges.range(..=cid).next_back() {
                        Some((&start, CidWidths::Array(values))) => values
                            .get(usize::from(cid - start))
                            .and_then(|v| v.as_float().ok())
                            .map(f64::from),
                        Some((_, CidWidths::Constant { last, width })) if cid <= *last => {
                            Some(*width)
                        }
                        _ => None,
                    };
                    total += width.unwrap_or(*default);
                }
                Some((total / 1000., bytes.len() / 2, 0))
            }
        }
    }
}

fn append(text: &mut String, glyph: &str) -> Result<(), String> {
    if glyph.len() > MAX_STRING_BYTES.saturating_sub(text.len()) {
        return Err("decoded PDF text string exceeds the size limit".into());
    }
    text.push_str(glyph);
    Ok(())
}

// The two symbolic standard 14 fonts have built-in encodings (ISO 32000-1
// Annex D.5 and D.6). Each row spans 16 codes, starting at 0x20; U+FFFD
// marks an unassigned slot. The Adobe glyph list includes private-use glyph
// components for stretchable mathematical delimiters in Symbol.
const SYMBOL: &str = concat!(
    " !∀#∃%&∋()∗+,−./",
    "0123456789:;<=>?",
    "≅ΑΒΧ∆ΕΦΓΗΙϑΚΛΜΝΟ",
    "ΠΘΡΣΤΥςΩΞΨΖ[∴]⊥_",
    "αβχδεφγηιϕκλµνο",
    "πθρστυϖωξψζ{|}∼�",
    "����������������",
    "����������������",
    "€ϒ′≤⁄∞ƒ♣♦♥♠↔←↑→↓",
    "°±″≥×∝∂•÷≠≡≈…↵",
    "ℵℑℜ℘⊗⊕∅∩∪⊃⊇⊄⊂⊆∈∉",
    "∠∇∏√⋅¬∧∨⇔⇐⇑⇒⇓",
    "◊〈∑",
    "�〉∫⌠⌡�",
);

const DINGBATS: &str = concat!(
    " ✁✂✃✄☎✆✇✈✉☛☞✌✍✎✏",
    "✐✑✒✓✔✕✖✗✘✙✚✛✜✝✞✟",
    "✠✡✢✣✤✥✦✧★✩✪✫✬✭✮✯",
    "✰✱✲✳✴✵✶✷✸✹✺✻✼✽✾✿",
    "❀❁❂❃❄❅❆❇❈❉❊❋●❍■❏",
    "❐❑❒▲▼◆❖◗❘❙❚❛❜❝❞�",
    "❨❩❪❫❬❭❮❯❰❱❲❳❴❵��",
    "����������������",
    "�❡❢❣❤❥❦❧♣♦♥♠①②③④",
    "⑤⑥⑦⑧⑨⑩❶❷❸❹❺❻❼❽❾❿",
    "➀➁➂➃➄➅➆➇➈➉➊➋➌➍➎➏",
    "➐➑➒➓➔→↔↕➘➙➚➛➜➝➞➟",
    "➠➡➢➣➤➥➦➧➨➩➪➫➬➭➮➯",
    "�➱➲➳➴➵➶➷➸➹➺➻➼➽➾�",
);

fn symbol_encoding(codes: &str) -> Vec<Option<String>> {
    let mut table = vec![None; 256];
    for (slot, c) in table[32..].iter_mut().zip(codes.chars()) {
        if c != char::REPLACEMENT_CHARACTER {
            *slot = Some(c.to_string());
        }
    }
    table
}

/// A simple font without a PDF base encoding uses its built-in encoding.
/// A Type1C program supplies code → glyph ID → PostScript name; converting
/// those names through the same glyph list as Differences recovers subsets
/// whose codes bear no relation to ASCII (ISO 32000-1 §9.6.6).
fn builtin_encoding(doc: &Document, font: &Dictionary) -> Result<Vec<Option<String>>, String> {
    let descriptor = font
        .get_deref(b"FontDescriptor", doc)
        .and_then(Object::as_dict)
        .ok();
    if let Some(program) = descriptor
        .and_then(|d| {
            d.get_deref(b"FontFile3", doc)
                .and_then(Object::as_stream)
                .ok()
        })
        .filter(|s| s.dict.get(b"Subtype").and_then(Object::as_name).ok() == Some(b"Type1C"))
    {
        let bytes = super::digital::stream_bytes(program, MAX_FONT_PROGRAM_BYTES)?;
        let cff =
            ttf_parser::cff::Table::parse(&bytes).ok_or("invalid embedded Type1C font program")?;
        return Ok((0..=255)
            .map(|code| {
                let gid = cff.glyph_index(code)?;
                if gid.0 == 0 || gid.0 >= cff.number_of_glyphs() {
                    return None;
                }
                glyph_text(doc, cff.glyph_name(gid)?.as_bytes())
            })
            .collect());
    }
    match font.get(b"BaseFont").and_then(Object::as_name).ok() {
        Some(b"Symbol") => Ok(symbol_encoding(SYMBOL)),
        Some(b"ZapfDingbats") => Ok(symbol_encoding(DINGBATS)),
        // Other symbolic font programs supply their own glyphs. Explicit
        // Differences can still map individual slots.
        _ if descriptor
            .and_then(|d| d.get(b"Flags").and_then(Object::as_i64).ok())
            .is_some_and(|flags| flags & 4 != 0) =>
        {
            Ok(vec![None; 256])
        }
        _ => simple_encoding(doc, b"StandardEncoding"),
    }
}

fn simple_encoding(doc: &Document, name: &[u8]) -> Result<Vec<Option<String>>, String> {
    if !matches!(
        name,
        b"StandardEncoding"
            | b"WinAnsiEncoding"
            | b"MacRomanEncoding"
            | b"MacExpertEncoding"
            | b"PDFDocEncoding"
    ) {
        return Err(format!(
            "unsupported font encoding /{}",
            String::from_utf8_lossy(name)
        ));
    }
    let font = dictionary! { "Type" => "Font", "Encoding" => Object::Name(name.to_vec()) };
    let encoding = font.get_font_encoding(doc).map_err(|e| e.to_string())?;
    Ok((0..=255)
        .map(|b| {
            encoding
                .bytes_to_string(&[b])
                .ok()
                .filter(|s| !s.is_empty())
        })
        .collect())
}

// Apply Adobe's glyph-name conventions and lopdf's Adobe glyph list. Unknown
// names only make their particular code undecodable.
fn glyph_text(doc: &Document, name: &[u8]) -> Option<String> {
    let name = name.split(|&b| b == b'.').next()?;
    if name.is_empty() || name.len() > 255 {
        return None;
    }
    let mut text = String::new();
    for part in name.split(|&b| b == b'_') {
        if let Some(hex) = part
            .strip_prefix(b"uni")
            .filter(|h| !h.is_empty() && h.len() % 4 == 0 && h.iter().all(u8::is_ascii_hexdigit))
        {
            for word in hex.as_chunks::<4>().0 {
                text.push(char::from_u32(
                    u32::from_str_radix(std::str::from_utf8(word).ok()?, 16).ok()?,
                )?);
            }
        } else if let Some(hex) = part
            .strip_prefix(b"u")
            .filter(|h| (4..=6).contains(&h.len()) && h.iter().all(u8::is_ascii_hexdigit))
        {
            text.push(char::from_u32(
                u32::from_str_radix(std::str::from_utf8(hex).ok()?, 16).ok()?,
            )?);
        } else {
            let enc = dictionary! { "Type" => "Encoding", "Differences" => vec![0.into(), Object::Name(part.to_vec())] };
            let font = dictionary! { "Type" => "Font", "Encoding" => enc };
            // lopdf falls back to StandardEncoding for an unknown glyph.
            let Encoding::Differences(diff) = font.get_font_encoding(doc).ok()? else {
                return None;
            };
            text.push(char::from_u32(u32::from(
                diff.map.get(&0)?.utf16_code_unit(),
            ))?);
        }
    }
    Some(text)
}

#[derive(Default)]
struct UnicodeMap {
    // Disjoint source intervals, indexed by (code width, lower bound). Later
    // mappings override earlier ones without masking the surviving tails.
    // Even a four-byte bfrange never expands into billions of mappings.
    ranges: BTreeMap<(usize, u32), MappedRange>,
    codespaces: Vec<CodeSpace>,
}

#[derive(Clone)]
struct MappedRange {
    hi: u32,
    // Splitting an interval must retain the original destination offset.
    origin: u32,
    destination: Arc<Destination>,
}

#[derive(Clone, Eq, Ord, PartialEq, PartialOrd)]
struct CodeSpace {
    width: usize,
    lo: [u8; 4],
    hi: [u8; 4],
}

impl CodeSpace {
    fn contains(&self, bytes: &[u8]) -> bool {
        bytes.len() == self.width
            && bytes.iter().enumerate().all(|(i, byte)| {
                let index = 4 - self.width + i;
                (self.lo[index]..=self.hi[index]).contains(byte)
            })
    }

    fn overlaps_prefix(&self, other: &Self) -> bool {
        (0..self.width.min(other.width)).all(|i| {
            let a = 4 - self.width + i;
            let b = 4 - other.width + i;
            self.lo[a] <= other.hi[b] && other.lo[b] <= self.hi[a]
        })
    }
}

enum Destination {
    Text(Option<String>),
    Sequence(Vec<u8>),
    Array(Vec<Option<String>>),
}

fn source(obj: &Object) -> Result<(usize, u32), String> {
    let bytes = obj
        .as_str()
        .map_err(|_| "expected hexadecimal CMap character code")?;
    if !(1..=4).contains(&bytes.len()) {
        return Err("invalid CMap source code width".into());
    }
    Ok((
        bytes.len(),
        bytes.iter().fold(0u32, |n, &b| (n << 8) | u32::from(b)),
    ))
}

fn unicode(bytes: &[u8]) -> Result<String, String> {
    if bytes.is_empty() || !bytes.len().is_multiple_of(2) || bytes.len() > 512 {
        return Err("invalid UTF-16BE destination in ToUnicode CMap".into());
    }
    char::decode_utf16(
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(u16::from_be_bytes),
    )
    .collect::<Result<String, _>>()
    .map_err(|e| format!("invalid UTF-16BE in ToUnicode CMap: {e}"))
}

impl UnicodeMap {
    fn from_stream(doc: &Document, stream: &Stream) -> Result<Self, String> {
        let mut remaining = MAX_CMAP_CHAIN_BYTES;
        Self::load(doc, stream, &mut Vec::new(), &mut remaining)?.require_mappings()
    }

    fn load(
        doc: &Document,
        stream: &Stream,
        chain: &mut Vec<*const Stream>,
        remaining: &mut usize,
    ) -> Result<Self, String> {
        let id = std::ptr::from_ref(stream);
        if chain.contains(&id) {
            return Err("recursive ToUnicode UseCMap".into());
        }
        if chain.len() >= MAX_CMAP_DEPTH {
            return Err("ToUnicode UseCMap nesting limit exceeded".into());
        }
        chain.push(id);
        let bytes = super::digital::stream_bytes(stream, (*remaining).min(MAX_CMAP_BYTES))?;
        *remaining -= bytes.len();
        let base = if stream.dict.has(b"UseCMap") {
            let object = stream
                .dict
                .get_deref(b"UseCMap", doc)
                .map_err(|e| format!("invalid ToUnicode UseCMap: {e}"))?;
            let stream = object.as_stream().map_err(|_| {
                "ToUnicode UseCMap must reference an embedded CMap; named external CMaps are unsupported"
                    .to_string()
            })?;
            Some(Self::load(doc, stream, chain, remaining)?)
        } else {
            None
        };
        let result = Self::parse_with_base(&bytes, base);
        chain.pop();
        result
    }

    #[cfg(test)]
    fn parse(bytes: &[u8]) -> Result<Self, String> {
        Self::parse_with_base(bytes, None)?.require_mappings()
    }

    fn parse_with_base(bytes: &[u8], base: Option<Self>) -> Result<Self, String> {
        if bytes.len() > MAX_CMAP_BYTES {
            return Err("ToUnicode CMap exceeds the size limit".into());
        }
        let content =
            Content::decode_strict(bytes).map_err(|e| format!("invalid ToUnicode CMap: {e}"))?;
        let inherited = base.is_some();
        let mut map = base.unwrap_or_default();
        let mut codespaces = Vec::new();
        let mut seen_mapping = false;
        let mut seen_usecmap = false;
        for op in content.operations {
            let stride = match op.operator.as_str() {
                "endbfchar" => 2,
                "endbfrange" => 3,
                "endcodespacerange" => {
                    if !op.operands.len().is_multiple_of(2) {
                        return Err("truncated codespace range in ToUnicode CMap".into());
                    }
                    for row in op.operands.chunks_exact(2) {
                        let (width, lo) = source(&row[0])?;
                        let (end_width, hi) = source(&row[1])?;
                        let lo = lo.to_be_bytes();
                        let hi = hi.to_be_bytes();
                        if width != end_width || lo.iter().zip(hi).any(|(&a, b)| a > b) {
                            return Err("invalid codespace range in ToUnicode CMap".into());
                        }
                        if codespaces.len() >= MAX_CODESPACE_RANGES {
                            return Err("ToUnicode codespace range limit exceeded".into());
                        }
                        codespaces.push(CodeSpace { width, lo, hi });
                    }
                    continue;
                }
                "usecmap" => {
                    if !inherited {
                        return Err("ToUnicode usecmap has no embedded UseCMap resource".into());
                    }
                    if seen_mapping
                        || seen_usecmap
                        || op.operands.len() != 1
                        || op.operands[0].as_name().is_err()
                    {
                        return Err("invalid ToUnicode usecmap operator".into());
                    }
                    seen_usecmap = true;
                    continue;
                }
                _ => continue,
            };
            seen_mapping = true;
            if op.operands.len() % stride != 0 {
                return Err("truncated entry in ToUnicode CMap".into());
            }
            for row in op.operands.chunks_exact(stride) {
                let (width, lo) = source(&row[0])?;
                let (end_width, hi) = if stride == 3 {
                    source(&row[1])?
                } else {
                    (width, lo)
                };
                if width != end_width || lo > hi {
                    return Err("invalid code range in ToUnicode CMap".into());
                }
                let destination = match &row[stride - 1] {
                    Object::String(bytes, _) if lo == hi => Destination::Text(unicode(bytes).ok()),
                    Object::String(bytes, _)
                        if !bytes.is_empty()
                            && bytes.len() <= 512
                            && bytes.len().is_multiple_of(2) =>
                    {
                        Destination::Sequence(bytes.clone())
                    }
                    Object::Array(values) if values.len() as u64 == u64::from(hi - lo) + 1 => {
                        let values = values
                            .iter()
                            .map(|s| {
                                s.as_str()
                                    .map(|bytes| unicode(bytes).ok())
                                    .map_err(|_| "invalid ToUnicode array element")
                            })
                            .collect::<Result<_, _>>()?;
                        Destination::Array(values)
                    }
                    _ => return Err("invalid destination in ToUnicode CMap".into()),
                };
                map.insert(width, lo, hi, destination)?;
            }
        }
        if !codespaces.is_empty() {
            codespaces.sort();
            codespaces.dedup();
            for (i, space) in codespaces.iter().enumerate() {
                if codespaces[..i]
                    .iter()
                    .any(|other| space.overlaps_prefix(other))
                {
                    return Err("overlapping codespace ranges in ToUnicode CMap".into());
                }
            }
            if !map.codespaces.is_empty() && codespaces != map.codespaces {
                return Err("ToUnicode CMap redefines its inherited codespace".into());
            }
            map.codespaces = codespaces;
        }
        Ok(map)
    }

    fn require_mappings(self) -> Result<Self, String> {
        if self.ranges.is_empty() {
            return Err("ToUnicode CMap contains no character mappings".into());
        }
        Ok(self)
    }

    /// Adobe TN 5014 allows overlapping mappings: the last definition wins.
    /// Keep disjoint intervals and share destination arrays when splitting, so
    /// overriding one CID neither drops the old tail nor copies a large map.
    fn insert(
        &mut self,
        width: usize,
        lo: u32,
        hi: u32,
        destination: Destination,
    ) -> Result<(), String> {
        let mut overlaps = Vec::new();
        if let Some((&key, range)) = self.ranges.range((width, 0)..(width, lo)).next_back()
            && range.hi >= lo
        {
            overlaps.push(key);
        }
        overlaps.extend(
            self.ranges
                .range((width, lo)..=(width, hi))
                .map(|(&key, _)| key),
        );
        for key in overlaps {
            if let Some(range) = self.ranges.remove(&key) {
                if key.1 < lo {
                    self.ranges.insert(
                        key,
                        MappedRange {
                            hi: lo - 1,
                            ..range.clone()
                        },
                    );
                }
                if range.hi > hi {
                    self.ranges.insert((width, hi + 1), range);
                }
            }
        }
        self.ranges.insert(
            (width, lo),
            MappedRange {
                hi,
                origin: lo,
                destination: Arc::new(destination),
            },
        );
        if self.ranges.len() > MAX_CMAP_RANGES {
            return Err("ToUnicode mapping range limit exceeded".into());
        }
        Ok(())
    }

    fn mapping(&self, width: usize, code: u32) -> Option<&MappedRange> {
        self.ranges
            .range((width, 0)..=(width, code))
            .next_back()
            .map(|(_, range)| range)
            .filter(|range| code <= range.hi)
    }

    fn decode(&self, mut bytes: &[u8]) -> Result<String, String> {
        let mut text = String::new();
        while !bytes.is_empty() {
            let mut code = 0u32;
            let mut consumed = None;
            for (i, &b) in bytes.iter().take(4).enumerate() {
                code = (code << 8) | u32::from(b);
                let width = i + 1;
                // A mapping for a short prefix does not determine how many
                // bytes the font consumes. Declared codespaces do; their
                // bounds are tested per byte (ISO 32000-1, 9.7.6.2).
                if !self.codespaces.is_empty()
                    && !self.codespaces.iter().any(|s| s.contains(&bytes[..width]))
                {
                    continue;
                }
                let Some(range) = self.mapping(width, code) else {
                    if !self.codespaces.is_empty() {
                        return Err("character code missing from ToUnicode CMap".into());
                    }
                    // Tolerate legacy CMaps omitting codespaces, as before,
                    // but never resynchronize a declared, unmapped code.
                    continue;
                };
                let offset = code - range.origin;
                match range.destination.as_ref() {
                    Destination::Text(value) => append(
                        &mut text,
                        value.as_deref().ok_or("invalid ToUnicode destination")?,
                    )?,
                    Destination::Array(values) => append(
                        &mut text,
                        values[offset as usize]
                            .as_deref()
                            .ok_or("invalid ToUnicode destination")?,
                    )?,
                    Destination::Sequence(start) => {
                        // Increment the big-endian destination byte string.
                        let mut glyph = start.clone();
                        let mut carry = offset;
                        for byte in glyph.iter_mut().rev() {
                            let sum = u32::from(*byte) + (carry & 0xff);
                            *byte = sum as u8;
                            carry = (carry >> 8) + (sum >> 8);
                            if carry == 0 {
                                break;
                            }
                        }
                        if carry != 0 {
                            return Err("ToUnicode destination overflow".into());
                        }
                        append(&mut text, &unicode(&glyph)?)?;
                    }
                }
                consumed = Some(width);
                break;
            }
            let width = consumed.ok_or("character code missing from ToUnicode CMap")?;
            bytes = &bytes[width..];
        }
        Ok(text)
    }

    fn decode_counted(&self, mut bytes: &[u8], is_type0: bool) -> (String, usize) {
        let mut text = String::new();
        let mut unmapped = 0usize;
        while !bytes.is_empty() {
            let mut code = 0u32;
            let mut matched_width = None;
            let mut matched_code = 0u32;
            for (i, &b) in bytes.iter().take(4).enumerate() {
                code = (code << 8) | u32::from(b);
                let width = i + 1;
                if !self.codespaces.is_empty() {
                    if self.codespaces.iter().any(|s| s.contains(&bytes[..width])) {
                        matched_width = Some(width);
                        matched_code = code;
                        break;
                    }
                } else if self.mapping(width, code).is_some() {
                    matched_width = Some(width);
                    matched_code = code;
                    break;
                }
            }
            let Some(width) = matched_width else {
                unmapped += 1;
                let step = if is_type0 && bytes.len() >= 2 { 2 } else { 1 };
                bytes = &bytes[step..];
                continue;
            };
            let decoded = self.mapping(width, matched_code).and_then(|range| {
                let offset = matched_code - range.origin;
                match range.destination.as_ref() {
                    Destination::Text(value) => value.clone(),
                    Destination::Array(values) => values.get(offset as usize).cloned().flatten(),
                    Destination::Sequence(start) => {
                        let mut glyph = start.clone();
                        let mut carry = offset;
                        for byte in glyph.iter_mut().rev() {
                            let sum = u32::from(*byte) + (carry & 0xff);
                            *byte = sum as u8;
                            carry = (carry >> 8) + (sum >> 8);
                            if carry == 0 {
                                break;
                            }
                        }
                        if carry != 0 {
                            return None;
                        }
                        unicode(&glyph).ok()
                    }
                }
            });
            match decoded {
                Some(s) if !s.is_empty() && !s.contains('\u{fffd}') => {
                    if append(&mut text, &s).is_err() {
                        unmapped += 1;
                    }
                }
                _ => unmapped += 1,
            }
            bytes = &bytes[width..];
        }
        (text, unmapped)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lopdf::Stream;

    #[test]
    fn measures_encoded_characters_including_ligatures_and_cid_width_ranges() {
        let mut doc = Document::new();
        let cmap = doc.add_object(Stream::new(
            Dictionary::new(),
            b"1 beginbfchar <0001> <00660069> endbfchar".to_vec(),
        ));
        let cid_font = doc.add_object(dictionary! {
            "DW" => 1000,
            "W" => vec![1.into(), Object::Array(vec![340.into(), 510.into()]), 14.into(), 18.into(), 650.into()],
        });
        let font = dictionary! { "Subtype" => "Type0", "Encoding" => "Identity-H",
        "ToUnicode" => cmap, "DescendantFonts" => vec![Object::Reference(cid_font)] };
        let decoder = TextFont::new(&doc, &font);
        assert_eq!(decoder.decode(&[0, 1]).unwrap(), "fi");
        // Each CID is one character. Even <0020> receives zero word spacing.
        assert_eq!(
            decoder.advance(&[0, 1, 0, 2, 0, 16, 0, 32]),
            Some((2.5, 4, 0))
        );
        assert!(decoder.advance(&[0]).is_none());

        let simple = dictionary! { "Subtype" => "Type1", "FirstChar" => 32,
        "Widths" => vec![250.into(), 500.into()] };
        assert_eq!(
            TextFont::new(&doc, &simple).advance(b"! "),
            Some((0.75, 2, 1))
        );
    }

    #[test]
    fn explicit_unicode_precedes_rendering_encoding() {
        let mut doc = Document::new();
        let cmap = doc.add_object(Stream::new(
            Dictionary::new(),
            b"begincmap
            2 beginbfchar <41> <03A9> <42> <00660069> endbfchar endcmap"
                .to_vec(),
        ));
        let font = dictionary! {
            "Type" => "Font", "Subtype" => "TrueType", "Encoding" => "WinAnsiEncoding", "ToUnicode" => cmap,
        };
        assert_eq!(TextFont::new(&doc, &font).decode(b"AB").unwrap(), "Ωfi");
    }

    #[test]
    fn partial_simple_unicode_map_falls_back_per_code_and_preserves_valid_entries() {
        let mut doc = Document::new();
        let cmap = doc.add_object(Stream::new(
            Dictionary::new(),
            b"3 beginbfchar
            <41> <03A9> <42> <D800> <43> <00660069> endbfchar"
                .to_vec(),
        ));
        let font = dictionary! { "Subtype" => "Type1", "ToUnicode" => cmap,
        "Encoding" => dictionary! { "BaseEncoding" => "WinAnsiEncoding",
            "Differences" => vec![66.into(), "eacute".into(), 88.into(), "UnknownGlyph".into()] } };
        let font = TextFont::new(&doc, &font);
        assert_eq!(font.decode(b"ABCD").unwrap(), "ΩéfiD");
        assert!(font.decode(b"X").is_err());
    }

    #[test]
    fn range_arrays_and_supplementary_characters() {
        let map = UnicodeMap::parse(
            b"2 beginbfrange
            <0100> <0101> <D83DDE00>
            <0200> <0201> [<4E2D> <6587>] endbfrange",
        )
        .unwrap();
        assert_eq!(map.decode(&[1, 1, 2, 1, 2, 0]).unwrap(), "😁文中");
        assert!(map.decode(&[2]).is_err());
        assert!(UnicodeMap::parse(b"1 beginbfrange <02> <00> <0066> endbfrange").is_err());
    }

    #[test]
    fn later_cmap_mappings_override_without_losing_range_tails() {
        let map = UnicodeMap::parse(
            b"1 beginbfrange <0000> <0005> <0041> endbfrange
              1 beginbfchar <0001> <0078> endbfchar",
        )
        .unwrap();
        assert_eq!(map.decode(&[0, 0, 0, 1, 0, 2, 0, 5]).unwrap(), "AxCF");

        // A later broad mapping replaces older entries regardless of their
        // numeric keys; the surviving array tail retains its original offset.
        let map = UnicodeMap::parse(
            b"1 beginbfrange
              <0000> <0005> [<0041> <0042> <0043> <0044> <0045> <0046>] endbfrange
              1 beginbfchar <0001> <0078> endbfchar
              1 beginbfrange <0000> <0003> <0061> endbfrange",
        )
        .unwrap();
        assert_eq!(
            map.decode(&[0, 0, 0, 1, 0, 2, 0, 3, 0, 4, 0, 5]).unwrap(),
            "abcdEF"
        );
    }

    #[test]
    fn four_byte_cmap_overrides_stay_compact_at_integer_boundaries() {
        let map = UnicodeMap::parse(
            b"1 beginbfrange <00000000> <ffffffff> <0000000000000000> endbfrange
              3 beginbfchar
              <00000000> <0041> <80000000> <0042> <ffffffff> <0043> endbfchar",
        )
        .unwrap();
        assert_eq!(map.ranges.len(), 5);
        assert_eq!(
            map.decode(&[0, 0, 0, 0, 0x80, 0, 0, 0, 0xff, 0xff, 0xff, 0xff])
                .unwrap(),
            "ABC"
        );
    }

    #[test]
    fn codespaces_determine_character_width_before_unicode_lookup() {
        let map = UnicodeMap::parse(
            b"1 begincodespacerange <0000> <ffff> endcodespacerange
              3 beginbfchar <00> <0058> <0001> <4e2d> <0002> <6587> endbfchar",
        )
        .unwrap();
        assert_eq!(map.decode(&[0, 1, 0, 2]).unwrap(), "中文");
        assert!(map.decode(&[0, 3, 0, 1]).is_err());
        assert!(map.decode(&[0]).is_err());

        let mixed = UnicodeMap::parse(
            b"2 begincodespacerange <00> <7f> <8100> <81ff> endcodespacerange
              2 beginbfchar <41> <0041> <8101> <03a9> endbfchar",
        )
        .unwrap();
        assert_eq!(mixed.decode(&[0x41, 0x81, 1, 0x41]).unwrap(), "AΩA");
    }

    #[test]
    fn codespace_bounds_are_per_byte_and_malformed_ranges_are_rejected() {
        let map = UnicodeMap::parse(
            b"1 begincodespacerange <8140> <82fe> endcodespacerange
              4 beginbfchar
              <8140> <0041> <82fe> <0042> <81ff> <0058> <8200> <0059> endbfchar",
        )
        .unwrap();
        assert_eq!(map.decode(&[0x81, 0x40, 0x82, 0xfe]).unwrap(), "AB");
        assert!(map.decode(&[0x81, 0xff]).is_err());
        assert!(map.decode(&[0x82, 0]).is_err());
        for invalid in [
            &b"1 begincodespacerange <8140> endcodespacerange"[..],
            &b"1 begincodespacerange <8140> <ff> endcodespacerange"[..],
            &b"1 begincodespacerange <81ff> <8240> endcodespacerange"[..],
        ] {
            assert!(UnicodeMap::parse(invalid).is_err());
        }
        let ambiguous = b"2 begincodespacerange
            <00> <ff> <0000> <ffff> endcodespacerange
            1 beginbfchar <01> <0041> endbfchar";
        assert!(
            UnicodeMap::parse(ambiguous)
                .err()
                .unwrap()
                .contains("overlapping codespace")
        );
    }

    #[test]
    fn embedded_usecmap_inherits_codespace_and_applies_child_overrides() {
        let mut doc = Document::new();
        let base = doc.add_object(Stream::new(
            dictionary! { "CMapName" => "BaseUnicode" },
            b"1 begincodespacerange <0000> <ffff> endcodespacerange
              1 beginbfrange <0000> <0005> <0041> endbfrange"
                .to_vec(),
        ));
        let child = doc.add_object(Stream::new(
            dictionary! { "UseCMap" => base },
            b"/BaseUnicode usecmap
              2 beginbfchar <0001> <00660069> <0003> <d83dde00> endbfchar"
                .to_vec(),
        ));
        let alias = doc.add_object(Stream::new(
            dictionary! { "UseCMap" => child },
            b"begincmap endcmap".to_vec(),
        ));
        let font = dictionary! {
            "Subtype" => "Type0", "Encoding" => "Identity-H", "ToUnicode" => alias,
        };
        assert_eq!(
            TextFont::new(&doc, &font)
                .decode(&[0, 0, 0, 1, 0, 2, 0, 3, 0, 4, 0, 5])
                .unwrap(),
            "AfiC😀EF"
        );

        let conflict = Stream::new(
            dictionary! { "UseCMap" => base },
            b"1 begincodespacerange <00> <ff> endcodespacerange".to_vec(),
        );
        assert!(
            UnicodeMap::from_stream(&doc, &conflict)
                .err()
                .unwrap()
                .contains("redefines")
        );

        // A base can supply only the codespace; the child supplies the text.
        let space = doc.add_object(Stream::new(
            Dictionary::new(),
            b"1 begincodespacerange <00> <ff> endcodespacerange".to_vec(),
        ));
        let child = Stream::new(
            dictionary! { "UseCMap" => space },
            b"1 beginbfchar <01> <0041> endbfchar".to_vec(),
        );
        assert_eq!(
            UnicodeMap::from_stream(&doc, &child)
                .unwrap()
                .decode(&[1])
                .unwrap(),
            "A"
        );
    }

    #[test]
    fn inherited_cmaps_reject_cycles_depth_external_names_and_byte_exhaustion() {
        let mut doc = Document::new();
        let id = doc.new_object_id();
        doc.objects.insert(
            id,
            Object::Stream(Stream::new(
                dictionary! { "UseCMap" => id },
                b"1 beginbfchar <00> <0041> endbfchar".to_vec(),
            )),
        );
        let cyclic = doc.get_object(id).unwrap().as_stream().unwrap();
        assert!(
            UnicodeMap::from_stream(&doc, cyclic)
                .err()
                .unwrap()
                .contains("recursive")
        );

        let mut parent = doc.add_object(Stream::new(
            Dictionary::new(),
            b"1 beginbfchar <00> <0041> endbfchar".to_vec(),
        ));
        for _ in 0..MAX_CMAP_DEPTH {
            parent = doc.add_object(Stream::new(
                dictionary! { "UseCMap" => parent },
                b"begincmap endcmap".to_vec(),
            ));
        }
        assert!(
            UnicodeMap::from_stream(&doc, doc.get_object(parent).unwrap().as_stream().unwrap())
                .err()
                .unwrap()
                .contains("nesting limit")
        );
        let named = Stream::new(dictionary! { "UseCMap" => "Identity-H" }, Vec::new());
        assert!(
            UnicodeMap::from_stream(&doc, &named)
                .err()
                .unwrap()
                .contains("named external")
        );
        assert!(
            UnicodeMap::parse(b"/External usecmap 1 beginbfchar <00> <0041> endbfchar").is_err()
        );
        let bounded = Stream::new(
            Dictionary::new(),
            b"1 beginbfchar <00> <0041> endbfchar".to_vec(),
        );
        let mut remaining = 4;
        assert!(UnicodeMap::load(&doc, &bounded, &mut Vec::new(), &mut remaining).is_err());
    }

    #[test]
    fn custom_type1c_encoding_supplies_base_for_pdf_differences() {
        // Minimal CFF1 program with explicit charset and format-0 Encoding.
        // Source codes 0x73 and 0x0b map to glyphs A and B respectively.
        let program = vec![
            1, 0, 4, 1, // header
            0, 1, 1, 1, 2, b'F', // Name INDEX
            0, 1, 1, 1, 7, // Top DICT INDEX
            164, 15, 169, 16, 173, 17, // charset=25, Encoding=30, CharStrings=34
            0, 0, 0, 0, // empty String and Global Subr INDEXes
            0, 0, 34, 0, 35, // charset SIDs A=34 and B=35
            0, 2, 0x73, 0x0b, // encoding codes for GIDs 1 and 2
            0, 3, 1, 1, 2, 3, 4, 14, 14, 14, // three endchar programs
        ];
        let mut doc = Document::new();
        let file = doc.add_object(Stream::new(dictionary! { "Subtype" => "Type1C" }, program));
        let desc = doc.add_object(dictionary! { "FontFile3" => file, "Flags" => 4 });
        let mut font = dictionary! { "Subtype" => "Type1", "FontDescriptor" => desc };
        assert_eq!(TextFont::new(&doc, &font).decode(b"s\x0b").unwrap(), "AB");
        font.set(
            "Encoding",
            dictionary! { "Differences" => vec![11.into(), "eacute".into()] },
        );
        assert_eq!(TextFont::new(&doc, &font).decode(b"s\x0b").unwrap(), "Aé");
        font.set("Encoding", "WinAnsiEncoding");
        assert_eq!(TextFont::new(&doc, &font).decode(b"s").unwrap(), "s");
    }

    #[test]
    fn differences_with_implicit_type_and_unicode_names() {
        let mut doc = Document::new();
        let encoding = doc.add_object(dictionary! {
            "BaseEncoding" => "WinAnsiEncoding",
            "Differences" => vec![65.into(), "eacute".into(), "uni03A9".into(), "u1F601.alt".into(), "f_i".into(), "UnrecognizedGlyph".into()],
        });
        let font = dictionary! { "Subtype" => "Type1", "Encoding" => encoding };
        let decoder = TextFont::new(&doc, &font);
        assert_eq!(decoder.decode(b"ABCD\x80").unwrap(), "éΩ😁fi€");
        assert!(decoder.decode(b"E").is_err());
    }

    #[test]
    fn handles_standard_symbols_and_refuses_unmapped_cids() {
        let doc = Document::new();
        let cid = dictionary! { "Subtype" => "Type0", "Encoding" => "Identity-H" };
        assert!(TextFont::new(&doc, &cid).decode(&[0, 1]).is_err());
        let font = dictionary! { "Subtype" => "Type1", "BaseFont" => "Symbol" };
        assert_eq!(TextFont::new(&doc, &font).decode(b"p").unwrap(), "π");
        let font = dictionary! { "Subtype" => "Type1", "BaseFont" => "ZapfDingbats" };
        assert_eq!(TextFont::new(&doc, &font).decode(b"3").unwrap(), "✓");
    }
}
