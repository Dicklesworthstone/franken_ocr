//! Raster fonts for PDFs that use the standard fourteen unembedded Type 1 faces.
use super::{
    EmbeddedFont, apply_encoding_differences, parse_simple_widths, require_name,
    win_ansi_glyph_name,
};
use lopdf::{Dictionary, Document, Object};
use std::{borrow::Cow, collections::BTreeMap, sync::OnceLock};
use ttf_parser::{GlyphId, cff};

#[path = "pdf_base_fonts/encodings.rs"]
mod encodings;

// Intrinsic advances depend only on these fourteen immutable programs. A
// multi-page digital document commonly reuses the same face on every page.
struct Face {
    name: &'static [u8],
    bytes: &'static [u8],
    advances: OnceLock<Option<BTreeMap<&'static str, u16>>>,
}

impl Face {
    const fn new(name: &'static [u8], bytes: &'static [u8]) -> Self {
        Self {
            name,
            bytes,
            advances: OnceLock::new(),
        }
    }

    fn advances(&self) -> Option<&BTreeMap<&'static str, u16>> {
        self.advances
            .get_or_init(|| {
                let table = cff::Table::parse(self.bytes)?;
                Some(
                    (0..table.number_of_glyphs())
                        .filter_map(|id| {
                            let glyph = GlyphId(id);
                            Some((table.glyph_name(glyph)?, table.glyph_width(glyph)?))
                        })
                        .collect(),
                )
            })
            .as_ref()
    }
}

static FACES: [Face; 14] = [
    Face::new(b"Courier", include_bytes!("pdf_base_fonts/FoxitFixed.cff")),
    Face::new(
        b"Courier-Bold",
        include_bytes!("pdf_base_fonts/FoxitFixedBold.cff"),
    ),
    Face::new(
        b"Courier-Oblique",
        include_bytes!("pdf_base_fonts/FoxitFixedItalic.cff"),
    ),
    Face::new(
        b"Courier-BoldOblique",
        include_bytes!("pdf_base_fonts/FoxitFixedBoldItalic.cff"),
    ),
    Face::new(b"Helvetica", include_bytes!("pdf_base_fonts/FoxitSans.cff")),
    Face::new(
        b"Helvetica-Bold",
        include_bytes!("pdf_base_fonts/FoxitSansBold.cff"),
    ),
    Face::new(
        b"Helvetica-Oblique",
        include_bytes!("pdf_base_fonts/FoxitSansItalic.cff"),
    ),
    Face::new(
        b"Helvetica-BoldOblique",
        include_bytes!("pdf_base_fonts/FoxitSansBoldItalic.cff"),
    ),
    Face::new(
        b"Times-Roman",
        include_bytes!("pdf_base_fonts/FoxitSerif.cff"),
    ),
    Face::new(
        b"Times-Bold",
        include_bytes!("pdf_base_fonts/FoxitSerifBold.cff"),
    ),
    Face::new(
        b"Times-Italic",
        include_bytes!("pdf_base_fonts/FoxitSerifItalic.cff"),
    ),
    Face::new(
        b"Times-BoldItalic",
        include_bytes!("pdf_base_fonts/FoxitSerifBoldItalic.cff"),
    ),
    Face::new(b"Symbol", include_bytes!("pdf_base_fonts/FoxitSymbol.cff")),
    Face::new(
        b"ZapfDingbats",
        include_bytes!("pdf_base_fonts/FoxitDingbats.cff"),
    ),
];

fn glyph_names(
    doc: &Document,
    font: &Dictionary,
    base_font: &[u8],
) -> Result<Vec<Option<String>>, String> {
    let builtin: &[u8] = match base_font {
        b"Symbol" => b"Symbol",
        b"ZapfDingbats" => b"ZapfDingbats",
        _ => b"StandardEncoding",
    };
    let mut base = builtin;
    let mut differences = &[][..];
    if font.has(b"Encoding") {
        match font
            .get_deref(b"Encoding", doc)
            .map_err(|e| format!("invalid font Encoding: {e}"))?
        {
            Object::Name(name) => base = name,
            Object::Dictionary(dict) => {
                if dict.has(b"Type") {
                    require_name(dict, b"Type", b"Encoding", "font Encoding")?;
                }
                if dict.has(b"BaseEncoding") {
                    base = dict
                        .get_deref(b"BaseEncoding", doc)
                        .and_then(Object::as_name)
                        .map_err(|e| format!("invalid font BaseEncoding: {e}"))?;
                }
                if dict.has(b"Differences") {
                    differences = dict
                        .get_deref(b"Differences", doc)
                        .and_then(Object::as_array)
                        .map_err(|e| format!("invalid font Differences: {e}"))?;
                }
            }
            _ => return Err("font Encoding must be a name or dictionary".into()),
        }
    }
    let mut names: Vec<Option<String>> = if base == b"WinAnsiEncoding" {
        (0..=255)
            .map(|b| win_ansi_glyph_name(b).map(str::to_owned))
            .collect()
    } else {
        let table = match base {
            b"StandardEncoding" => encodings::STANDARD,
            b"MacRomanEncoding" => encodings::MAC_ROMAN,
            b"MacExpertEncoding" => encodings::MAC_EXPERT,
            b"Symbol" if base_font == b"Symbol" => encodings::SYMBOL,
            b"ZapfDingbats" if base_font == b"ZapfDingbats" => encodings::DINGBATS,
            _ => {
                return Err(format!(
                    "unsupported standard font encoding /{}",
                    String::from_utf8_lossy(base)
                ));
            }
        };
        let mut names = vec![None; 32];
        names.extend(
            table
                .split_ascii_whitespace()
                .map(|name| (name != "-").then(|| name.to_owned())),
        );
        names
    };
    apply_encoding_differences(&mut names, differences)?;
    Ok(names)
}

// The substitutes follow the Adobe standard font metrics except for these
// advances. Use the standard metric when the PDF supplies no width of its own.
fn width(font: &[u8], glyph: &str, advances: &BTreeMap<&str, u16>) -> Option<f64> {
    let units = match (font, glyph) {
        (
            b"Helvetica" | b"Helvetica-Bold" | b"Helvetica-Oblique" | b"Helvetica-BoldOblique",
            "Euro",
        ) => 556,
        (b"Times-Roman" | b"Times-Bold" | b"Times-BoldItalic", "Euro") => 500,
        (b"Helvetica", "guillemotleft" | "guillemotright") => 556,
        (b"Helvetica", "guilsinglright") | (b"Helvetica-Oblique", "guilsinglleft") => 333,
        (b"Helvetica-Bold" | b"Helvetica-BoldOblique", "at") => 975,
        (b"Helvetica-Oblique", "at") => 1015,
        (b"Helvetica-BoldOblique", "five") => 556,
        (b"Helvetica-BoldOblique", "oslash") => 611,
        _ => *advances.get(glyph)?,
    };
    Some(f64::from(units))
}

pub(super) fn load(doc: &Document, font: &Dictionary) -> Result<Option<EmbeddedFont>, String> {
    let Ok(name) = font.get_deref(b"BaseFont", doc).and_then(Object::as_name) else {
        return Ok(None);
    };
    let Some(face) = FACES.iter().find(|face| face.name == name) else {
        return Ok(None);
    };
    if font.has(b"FontDescriptor") {
        let descriptor = font
            .get_deref(b"FontDescriptor", doc)
            .and_then(Object::as_dict)
            .map_err(|e| format!("invalid standard font descriptor: {e}"))?;
        if [b"FontFile".as_slice(), b"FontFile2", b"FontFile3"]
            .iter()
            .any(|key| descriptor.has(key))
        {
            return Ok(None);
        }
    }
    let glyph_names = glyph_names(doc, font, name)?;
    let widths = if font.has(b"Widths") || font.has(b"FirstChar") || font.has(b"LastChar") {
        parse_simple_widths(doc, font)?
    } else {
        let advances = face.advances().ok_or("invalid bundled standard font")?;
        glyph_names
            .iter()
            .map(|glyph| glyph.as_deref().and_then(|g| width(name, g, advances)))
            .collect()
    };
    Ok(Some(EmbeddedFont::SimpleType1C {
        bytes: Cow::Borrowed(face.bytes),
        glyph_names,
        widths,
    }))
}
