//! Decode character codes in PDF text-show operators (ISO 32000-1 §9.10).
use std::cell::OnceCell;
use std::collections::BTreeMap;

use lopdf::{Dictionary, Document, Encoding, Object, content::Content, dictionary};

const MAX_CMAP_BYTES: usize = 4 << 20;
const MAX_STRING_BYTES: usize = 16 << 20;

pub(super) struct TextFont<'a> {
    doc: &'a Document,
    font: &'a Dictionary,
    decoder: OnceCell<Result<Decoder<'a>, String>>,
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
            if stream.dict.has(b"UseCMap") {
                return Err("inherited ToUnicode CMaps are unsupported".into());
            }
            let bytes = super::digital::stream_bytes(stream, MAX_CMAP_BYTES)?;
            return Ok(Decoder::Unicode(UnicodeMap::parse(&bytes)?));
        }
        let encoding = font
            .get(b"Encoding")
            .ok()
            .map(|object| doc.dereference(object).map(|(_, enc)| enc))
            .transpose()
            .map_err(|e| format!("invalid font Encoding reference: {e}"))?;
        if font.get(b"Subtype").and_then(Object::as_name).ok() == Some(b"Type0") {
            // Identity-H/V glyph CIDs are not Unicode code points.
            return match encoding.and_then(|obj| obj.as_name().ok()) {
                Some(name @ (b"UniGB-UCS2-H" | b"UniGB-UTF16-H")) => {
                    Ok(Decoder::Named(Encoding::SimpleEncoding(name)))
                }
                _ => Err("composite PDF font has no supported Unicode mapping".into()),
            };
        }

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
        let base_font = font.get(b"BaseFont").and_then(Object::as_name).ok();
        let symbolic = font
            .get_deref(b"FontDescriptor", doc)
            .and_then(Object::as_dict)
            .and_then(|d| d.get(b"Flags"))
            .and_then(Object::as_i64)
            .is_ok_and(|flags| flags & 4 != 0);
        let mut table = match (base, base_font) {
            (Some(name), _) => simple_encoding(doc, name)?,
            (None, Some(b"Symbol")) => symbol_encoding(SYMBOL),
            (None, Some(b"ZapfDingbats")) => symbol_encoding(DINGBATS),
            // The embedded symbolic font program supplies its own glyphs.
            // Explicit Differences can still map individual slots.
            (None, _) if symbolic => vec![None; 256],
            _ => simple_encoding(doc, b"StandardEncoding")?,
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
        Ok(Decoder::Simple(table))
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
                    let glyph = table[usize::from(byte)].as_deref().ok_or_else(|| {
                        format!("font has no Unicode mapping for character code {byte:#04x}")
                    })?;
                    append(&mut text, glyph)?;
                }
                Ok(text)
            }
        }
    }
}

enum FontWidths<'a> {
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

struct UnicodeMap {
    // (source-code length, lower bound) => (upper bound, destination).
    // A four-byte bfrange need not allocate billions of reverse mappings.
    ranges: BTreeMap<(usize, u32), (u32, Destination)>,
}

enum Destination {
    Text(String),
    Sequence(Vec<u8>),
    Array(Vec<String>),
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
    fn parse(bytes: &[u8]) -> Result<Self, String> {
        let content =
            Content::decode_strict(bytes).map_err(|e| format!("invalid ToUnicode CMap: {e}"))?;
        let mut ranges = BTreeMap::new();
        for op in content.operations {
            let stride = match op.operator.as_str() {
                "endbfchar" => 2,
                "endbfrange" => 3,
                "usecmap" => return Err("inherited ToUnicode CMaps are unsupported".into()),
                _ => continue,
            };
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
                    Object::String(bytes, _) if lo == hi => Destination::Text(unicode(bytes)?),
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
                                unicode(s.as_str().map_err(|_| "invalid ToUnicode array element")?)
                            })
                            .collect::<Result<_, _>>()?;
                        Destination::Array(values)
                    }
                    _ => return Err("invalid destination in ToUnicode CMap".into()),
                };
                ranges.insert((width, lo), (hi, destination));
            }
        }
        if ranges.is_empty() {
            return Err("ToUnicode CMap contains no character mappings".into());
        }
        Ok(Self { ranges })
    }

    fn decode(&self, mut bytes: &[u8]) -> Result<String, String> {
        let mut text = String::new();
        while !bytes.is_empty() {
            let mut code = 0u32;
            let mut consumed = None;
            for (i, &b) in bytes.iter().take(4).enumerate() {
                code = (code << 8) | u32::from(b);
                let width = i + 1;
                let Some((&(_, lo), (hi, target))) =
                    self.ranges.range((width, 0)..=(width, code)).next_back()
                else {
                    continue;
                };
                if code > *hi {
                    continue;
                }
                let offset = code - lo;
                match target {
                    Destination::Text(value) => append(&mut text, value)?,
                    Destination::Array(values) => append(&mut text, &values[offset as usize])?,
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
