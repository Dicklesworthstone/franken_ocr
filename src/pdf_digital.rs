//! Extract embedded text one line at a time. Each Form owns its resource
//! namespace. Only fonts used to show a string need a Unicode decoder.

use std::borrow::Cow;
use std::collections::HashMap;
use std::io::Read;

use anyhow::{Context, Result, bail, ensure};
use lopdf::content::Content;
use lopdf::{Dictionary, Document, Object, ObjectId, Stream};

use super::fonts::TextFont;

const PAGE_BYTES: usize = 32 * 1024 * 1024;
const MAX_OPERATIONS: usize = 500_000;
pub(super) const MAX_FORMS_DEEP: usize = 32;
pub(super) const MAX_STATE_DEPTH: usize = 256;

pub(super) fn extract(doc: &Document, page_id: ObjectId) -> Result<String> {
    let page = doc.get_dictionary(page_id)?;
    let Some(contents) = page.get(b"Contents").ok() else {
        return Ok(String::new());
    };
    let resources = super::inherited(doc, page_id, b"Resources")
        .map(|v| doc.dereference(v)?.1.as_dict())
        .transpose()?;
    let mut reader = Reader {
        doc,
        fonts: HashMap::new(),
        forms: Vec::new(),
        budget: ContentBudget::default(),
        output: TextOutput::default(),
    };
    let content = reader.budget.page(doc, contents)?;
    reader.walk(&content, resources, Graphics::default())?;
    reader.output.flush_line()?;
    Ok(reader.output.text)
}

pub(super) struct ContentBudget {
    remaining_bytes: usize,
    remaining_ops: usize,
}

impl Default for ContentBudget {
    fn default() -> Self {
        Self {
            remaining_bytes: PAGE_BYTES,
            remaining_ops: MAX_OPERATIONS,
        }
    }
}

impl ContentBudget {
    pub(super) fn page(&mut self, doc: &Document, contents: &Object) -> Result<Vec<u8>> {
        // A /Contents array is one logical stream. Operands, the graphics stack,
        // font selections and marked-content spans may cross its boundaries.
        Ok(match doc.dereference(contents)?.1 {
            Object::Array(parts) => {
                let mut joined = Vec::new();
                for part in parts {
                    let stream = doc.dereference(part)?.1.as_stream()?;
                    joined.extend(self.read_stream(stream)?);
                    self.remaining_bytes = self
                        .remaining_bytes
                        .checked_sub(1)
                        .context("page content exceeds byte limit")?;
                    joined.push(b'\n');
                }
                joined
            }
            Object::Null => Vec::new(),
            object => self.read_stream(object.as_stream()?)?,
        })
    }

    pub(super) fn read_stream(&mut self, stream: &Stream) -> Result<Vec<u8>> {
        let data = decode_stream(stream, self.remaining_bytes)?;
        self.remaining_bytes -= data.len();
        Ok(data)
    }

    pub(super) fn operations(&mut self, bytes: &[u8]) -> Result<Content> {
        let content = Content::decode_strict(bytes).context("invalid PDF content stream")?;
        self.remaining_ops = self
            .remaining_ops
            .checked_sub(content.operations.len())
            .context("page operation limit exceeded")?;
        Ok(content)
    }
}

/// Decode filters in PDF order. Each intermediate obeys the byte limit,
/// including ASCII85's zero shorthand and compressed LZW/RunLength output.
pub(super) fn stream_bytes(stream: &Stream, limit: usize) -> Result<Vec<u8>, String> {
    decode_stream(stream, limit).map_err(|err| err.to_string())
}

fn decode_stream(stream: &Stream, limit: usize) -> Result<Vec<u8>> {
    ensure!(
        stream.content.len() <= PAGE_BYTES,
        "encoded stream exceeds byte limit"
    );
    let filters = if stream.dict.has(b"Filter") {
        stream.filters()?
    } else {
        Vec::new()
    };
    ensure!(filters.len() <= 8, "too many stream filters");
    let mut bytes = Cow::Borrowed(stream.content.as_slice());
    for (i, filter) in filters.iter().enumerate() {
        let params = stream
            .dict
            .get(b"DecodeParms")
            .ok()
            .and_then(|params| match params {
                Object::Array(items) => items.get(i),
                other => Some(other),
            })
            .filter(|p| !p.is_null())
            .map(Object::as_dict)
            .transpose()?;
        if let Some(params) = params
            && let Ok(predictor) = params.get(b"Predictor")
        {
            ensure!(
                predictor.as_i64()? == 1,
                "unsupported predictor on a PDF text stream"
            );
        }
        bytes = Cow::Owned(match *filter {
            b"LZWDecode" | b"LZW" => {
                let early_change = params
                    .and_then(|p| p.get(b"EarlyChange").ok())
                    .map(Object::as_i64)
                    .transpose()?
                    .unwrap_or(1);
                ensure!(
                    matches!(early_change, 0 | 1),
                    "LZW EarlyChange must be 0 or 1"
                );
                lzw(&bytes, limit, early_change == 1)?
            }
            _ => decode_filter(filter, &bytes, limit)?,
        });
    }
    ensure!(bytes.len() <= limit, "decoded stream exceeds byte limit");
    Ok(bytes.into_owned())
}

/// Decode one byte-stream filter with a cap on its output.
/// LZW needs its DecodeParms and is handled by decode_stream instead.
pub(super) fn decode_filter(filter: &[u8], bytes: &[u8], limit: usize) -> Result<Vec<u8>> {
    Ok(match filter {
        b"FlateDecode" | b"Fl" => {
            let mut out = Vec::new();
            flate2::read::ZlibDecoder::new(bytes)
                .take(limit as u64 + 1)
                .read_to_end(&mut out)?;
            ensure!(out.len() <= limit, "decoded stream exceeds byte limit");
            out
        }
        b"RunLengthDecode" | b"RL" => run_length(bytes, limit)?,
        b"ASCII85Decode" | b"A85" => ascii85(bytes, limit)?,
        b"ASCIIHexDecode" | b"AHx" => {
            let mut out = Vec::new();
            let mut high = None;
            for &b in bytes
                .iter()
                .take_while(|&&b| b != b'>')
                .filter(|b| !b.is_ascii_whitespace())
            {
                let digit = char::from(b)
                    .to_digit(16)
                    .context("invalid ASCIIHex digit")? as u8;
                if let Some(hi) = high.take() {
                    ensure!(out.len() < limit, "decoded stream exceeds byte limit");
                    out.push(hi << 4 | digit);
                } else {
                    high = Some(digit);
                }
            }
            if let Some(hi) = high {
                ensure!(out.len() < limit, "decoded stream exceeds byte limit");
                out.push(hi << 4);
            }
            out
        }
        other => bail!(
            "unsupported PDF stream filter /{}",
            String::from_utf8_lossy(other)
        ),
    })
}

/// PDF LZW (ISO 32000-1 §7.4.4): MSB-first codes, a 9-to-12-bit dictionary,
/// and either the default early width transition or `/EarlyChange 0`.
/// Prefix/suffix storage bounds dictionary memory independently of expansion;
/// every output phrase is checked before appending. Corruption or a missing
/// EOD is an error, never a successfully decoded partial content stream.
pub(super) fn lzw(input: &[u8], limit: usize, early_change: bool) -> Result<Vec<u8>> {
    const CLEAR: usize = 256;
    const END: usize = 257;
    const FIRST: usize = 258;
    const CAPACITY: usize = 4096;

    let mut prefixes = [0u16; CAPACITY];
    let mut suffixes = [0u8; CAPACITY];
    let mut phrase = [0u8; CAPACITY];
    let mut next = FIRST;
    let mut previous = None;
    let mut width = 9;
    let mut pending = 0u32;
    let mut bits = 0;
    let mut input = input.iter().copied();
    let mut out = Vec::new();

    loop {
        while bits < width {
            let byte = input
                .next()
                .context("truncated LZW stream (missing end marker)")?;
            pending = (pending << 8) | u32::from(byte);
            bits += 8;
        }
        bits -= width;
        let code = (pending >> bits) as usize;
        pending &= (1 << bits) - 1;
        match code {
            CLEAR => {
                next = FIRST;
                previous = None;
                width = 9;
                continue;
            }
            END => return Ok(out),
            _ => {}
        }
        ensure!(code <= next, "invalid LZW dictionary code {code}");
        // The only not-yet-defined code allowed is the previous phrase
        // followed by its first byte (the LZW KwKwK case).
        let repeated = code == next;
        let mut cursor = if repeated {
            previous.context("LZW dictionary code without a previous phrase")?
        } else {
            code
        };
        let mut len = 0;
        // Each prefix was an older code when inserted, so this chain strictly
        // decreases to a literal and fits in the fixed dictionary-size buffer.
        while cursor >= FIRST {
            phrase[len] = suffixes[cursor];
            len += 1;
            cursor = usize::from(prefixes[cursor]);
        }
        phrase[len] = cursor as u8;
        len += 1;
        let first = phrase[len - 1];
        ensure!(
            len + usize::from(repeated) <= limit.saturating_sub(out.len()),
            "decoded stream exceeds byte limit"
        );
        out.extend(phrase[..len].iter().rev().copied());
        if repeated {
            out.push(first);
        }
        if let Some(previous) = previous
            && next < CAPACITY
        {
            prefixes[next] = previous as u16;
            suffixes[next] = first;
            next += 1;
            if width < 12 && next + usize::from(early_change) == 1 << width {
                width += 1;
            }
        }
        previous = Some(code);
    }
}

/// PDF RunLength (ISO 32000-1 §7.4.5), including its mandatory 128 EOD byte.
fn run_length(mut input: &[u8], limit: usize) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    while let Some((&length, rest)) = input.split_first() {
        input = rest;
        match length {
            128 => return Ok(out),
            0..=127 => {
                let count = usize::from(length) + 1;
                let (literal, rest) = input
                    .split_at_checked(count)
                    .context("truncated RunLength literal run")?;
                ensure!(
                    count <= limit.saturating_sub(out.len()),
                    "decoded stream exceeds byte limit"
                );
                out.extend_from_slice(literal);
                input = rest;
            }
            _ => {
                let (&byte, rest) = input
                    .split_first()
                    .context("truncated RunLength repeated run")?;
                let count = 257 - usize::from(length);
                ensure!(
                    count <= limit.saturating_sub(out.len()),
                    "decoded stream exceeds byte limit"
                );
                out.resize(out.len() + count, byte);
                input = rest;
            }
        }
    }
    bail!("RunLength stream is missing its end marker")
}

fn ascii85(input: &[u8], limit: usize) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut value = 0u64;
    let mut count = 0;
    let mut chars = input.iter().copied().filter(|b| !b.is_ascii_whitespace());
    while let Some(b) = chars.next() {
        match b {
            b'~' => {
                ensure!(
                    chars.next() == Some(b'>') && chars.next().is_none(),
                    "invalid ASCII85 terminator"
                );
                break;
            }
            b'z' if count == 0 => {
                ensure!(out.len() + 4 <= limit, "decoded stream exceeds byte limit");
                out.extend_from_slice(&[0; 4]);
            }
            b'!'..=b'u' => {
                value = value * 85 + u64::from(b - b'!');
                count += 1;
                if count == 5 {
                    ensure!(out.len() + 4 <= limit, "decoded stream exceeds byte limit");
                    out.extend_from_slice(&u32::try_from(value)?.to_be_bytes());
                    count = 0;
                    value = 0;
                }
            }
            _ => bail!("invalid ASCII85 digit"),
        }
    }
    ensure!(count != 1, "incomplete ASCII85 group");
    if count > 1 {
        for _ in count..5 {
            value = value * 85 + 84;
        }
        ensure!(
            out.len() + count - 1 <= limit,
            "decoded stream exceeds byte limit"
        );
        out.extend_from_slice(&u32::try_from(value)?.to_be_bytes()[..count - 1]);
    }
    Ok(out)
}

#[derive(Clone, Copy)]
pub(super) struct Matrix(pub(super) [f64; 6]);

impl Matrix {
    pub(super) const IDENTITY: Self = Self([1., 0., 0., 1., 0., 0.]);

    pub(super) fn parse(args: &[Object]) -> Result<Self> {
        let [a, b, c, d, e, f] = args else {
            bail!("expected six matrix operands")
        };
        Ok(Self([
            number(a)?,
            number(b)?,
            number(c)?,
            number(d)?,
            number(e)?,
            number(f)?,
        ]))
    }

    pub(super) fn concat(self, rhs: Self) -> Self {
        let [a, b, c, d, e, f] = self.0;
        let [g, h, i, j, k, l] = rhs.0;
        Self([
            a * g + c * h,
            b * g + d * h,
            a * i + c * j,
            b * i + d * j,
            a * k + c * l + e,
            b * k + d * l + f,
        ])
    }

    fn shift(self, x: f64, y: f64) -> Self {
        self.concat(Self([1., 0., 0., 1., x, y]))
    }
}

fn number(value: &Object) -> Result<f64> {
    Ok(f64::from(value.as_float()?))
}

#[derive(Clone, Copy)]
struct Graphics<'a> {
    ctm: Matrix,
    font: Option<&'a Dictionary>,
    size: f64,
    leading: f64,
    scale: f64,
    character_space: f64,
    word_space: f64,
}

impl Default for Graphics<'_> {
    fn default() -> Self {
        Self {
            ctm: Matrix::IDENTITY,
            font: None,
            size: 0.,
            leading: 0.,
            scale: 1.,
            character_space: 0.,
            word_space: 0.,
        }
    }
}

struct Replacement<'a> {
    depth: usize,
    text: String,
    span: Option<(Graphics<'a>, Matrix, Matrix)>,
}

struct Run {
    start: f64,
    end: f64,
    word_gap: f64,
    text: String,
}

#[derive(Default)]
struct TextOutput {
    text: String,
    line: Vec<Run>,
    line_matrix: Option<Matrix>,
    pending_bytes: usize,
}

impl TextOutput {
    fn add(&mut self, text: String, g: Graphics<'_>, start: Matrix, end: Matrix) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        let [a, b, c, d, x, y] = start.0;
        let length = a.hypot(b).max(f64::EPSILON);
        if let Some(Matrix([ax, ay, _, _, ox, oy])) = self.line_matrix {
            let axis_length = ax.hypot(ay).max(f64::EPSILON);
            let perpendicular = (ax * (y - oy) - ay * (x - ox)).abs() / axis_length;
            let parallel = (a * ax + b * ay) / (axis_length * length);
            if parallel < 0.99 || perpendicular > (g.size.abs() * c.hypot(d) * 0.45).max(0.01) {
                self.flush_line()?;
            }
        }
        let [ax, ay, _, _, ox, oy] = self.line_matrix.get_or_insert(start).0;
        let project =
            |x: f64, y: f64| (ax * (x - ox) + ay * (y - oy)) / ax.hypot(ay).max(f64::EPSILON);
        let start_pos = project(x, y);
        let end_pos = project(end.0[4], end.0[5]);
        let word_gap = (g.size.abs() * length * g.scale.abs() * 0.15).max(0.01);
        self.pending_bytes += text.len();
        ensure!(
            self.text.len() + self.pending_bytes <= PAGE_BYTES,
            "page text exceeds byte limit"
        );
        // Join contiguous fragments before sorting. A TJ array commonly uses
        // a separate string per glyph with tiny intervening kerning adjustments.
        if let Some(last) = self.line.last_mut()
            && (start_pos - last.end).abs() < word_gap
        {
            last.text.push_str(&text);
            last.end = end_pos;
        } else {
            ensure!(
                self.line.len() < MAX_OPERATIONS,
                "too many text runs on a line"
            );
            self.line.push(Run {
                start: start_pos,
                end: end_pos,
                word_gap,
                text,
            });
        }
        Ok(())
    }

    fn flush_line(&mut self) -> Result<()> {
        let Some(matrix) = self.line_matrix.take() else {
            return Ok(());
        };
        // Office writers can paint all words in one font before switching back
        // to fill gaps with a second font. Resolve this locally on LTR lines.
        // Rotated, vertical and bidirectional lines keep their content order.
        if matrix.0[0] > matrix.0[1].abs()
            && self.line.windows(2).any(|w| w[0].start > w[1].start)
            && self
                .line
                .iter()
                .all(|r| r.end >= r.start && !r.text.chars().any(is_rtl))
        {
            self.line.sort_by(|a, b| a.start.total_cmp(&b.start));
        }
        let mut previous_end = None;
        for run in self.line.drain(..) {
            if let Some(end) = previous_end {
                if run.start - end > run.word_gap
                    && !self.text.ends_with(char::is_whitespace)
                    && !run.text.starts_with(char::is_whitespace)
                {
                    self.text.push(' ');
                }
            } else if !self.text.is_empty()
                && !self.text.ends_with('\n')
                && !run.text.starts_with('\n')
            {
                self.text.push('\n');
            }
            self.text.push_str(&run.text);
            previous_end = Some(run.end);
        }
        self.pending_bytes = 0;
        ensure!(
            self.text.len() <= PAGE_BYTES,
            "page text exceeds byte limit"
        );
        Ok(())
    }
}

fn is_rtl(c: char) -> bool {
    matches!(u32::from(c), 0x0590..=0x08ff | 0xfb1d..=0xfdff | 0xfe70..=0xfeff
        | 0x10800..=0x10fff | 0x1e800..=0x1eeff | 0x200f | 0x202b | 0x202e | 0x2067)
}

struct Reader<'a> {
    doc: &'a Document,
    // The document is immutable throughout extraction. Dictionary identity
    // shares a decoder across aliases without conflating /F1 in two Forms.
    fonts: HashMap<*const Dictionary, TextFont<'a>>,
    forms: Vec<*const Stream>,
    budget: ContentBudget,
    output: TextOutput,
}

impl<'a> Reader<'a> {
    fn resource(
        &self,
        res: Option<&'a Dictionary>,
        kind: &[u8],
        name: &[u8],
    ) -> Result<&'a Object> {
        res.context("missing PDF resources")?
            .get_deref(kind, self.doc)?
            .as_dict()?
            .get_deref(name, self.doc)
            .with_context(|| {
                format!(
                    "resolve /{} /{}",
                    String::from_utf8_lossy(kind),
                    String::from_utf8_lossy(name)
                )
            })
    }

    fn walk(
        &mut self,
        bytes: &[u8],
        res: Option<&'a Dictionary>,
        mut g: Graphics<'a>,
    ) -> Result<()> {
        let content = self.budget.operations(bytes)?;
        let mut saved = Vec::new();
        let mut line = Matrix::IDENTITY;
        let mut pen = line;
        let mut depth = 0usize;
        let mut replacement: Option<Replacement> = None;
        for op in &content.operations {
            let args = op.operands.as_slice();
            let arg = |index: usize| {
                args.get(index)
                    .with_context(|| format!("missing operand for {}", op.operator))
            };
            match op.operator.as_str() {
                "q" => {
                    ensure!(
                        saved.len() < MAX_STATE_DEPTH,
                        "graphics state nesting limit exceeded"
                    );
                    saved.push(g);
                }
                "Q" => g = saved.pop().context("unmatched Q")?,
                "cm" => g.ctm = g.ctm.concat(Matrix::parse(args)?),
                "BT" => {
                    line = Matrix::IDENTITY;
                    pen = line;
                }
                "Tm" => {
                    line = Matrix::parse(args)?;
                    pen = line;
                }
                "Td" | "TD" => {
                    let y = number(arg(1)?)?;
                    if op.operator == "TD" {
                        g.leading = -y;
                    }
                    line = line.shift(number(arg(0)?)?, y);
                    pen = line;
                }
                "TL" => g.leading = number(arg(0)?)?,
                "Tz" => g.scale = number(arg(0)?)? / 100.,
                "Tc" => g.character_space = number(arg(0)?)?,
                "Tw" => g.word_space = number(arg(0)?)?,
                "Tf" => {
                    g.font = Some(self.resource(res, b"Font", arg(0)?.as_name()?)?.as_dict()?);
                    g.size = number(arg(1)?)?;
                }
                "gs" => {
                    let gs = self
                        .resource(res, b"ExtGState", arg(0)?.as_name()?)?
                        .as_dict()?;
                    if let Ok(font) = gs.get_deref(b"Font", self.doc) {
                        let [font, size] = font.as_array()?.as_slice() else {
                            bail!("invalid graphics state font")
                        };
                        g.font = Some(self.doc.dereference(font)?.1.as_dict()?);
                        g.size = number(size)?;
                    }
                }
                "BDC" | "BMC" => {
                    depth += 1;
                    if op.operator == "BDC" && replacement.is_none() {
                        let details = match arg(1)? {
                            Object::Name(name) => self.resource(res, b"Properties", name)?,
                            details => details,
                        };
                        if let Ok(actual) = details.as_dict()?.get_deref(b"ActualText", self.doc) {
                            let mut text = lopdf::decode_text_string(actual)?;
                            if actual.as_str()?.starts_with(b"\xef\xbb\xbf")
                                && text.starts_with('\u{feff}')
                            {
                                text.drain(..'\u{feff}'.len_utf8());
                            }
                            replacement = Some(Replacement {
                                depth,
                                text,
                                span: None,
                            });
                        }
                    }
                }
                "EMC" => {
                    if replacement.as_ref().is_some_and(|r| r.depth == depth)
                        && let Some(replace) = replacement.take()
                    {
                        let position = g.ctm.concat(pen);
                        let (state, start, end) = replace.span.unwrap_or((g, position, position));
                        self.output.add(replace.text, state, start, end)?;
                    }
                    depth = depth.checked_sub(1).context("unmatched EMC")?;
                }
                "T*" | "'" | "\"" => {
                    line = line.shift(0., -g.leading);
                    pen = line;
                    if op.operator == "\"" {
                        g.word_space = number(arg(0)?)?;
                        g.character_space = number(arg(1)?)?;
                    }
                    if op.operator != "T*" {
                        self.show(
                            arg(if op.operator == "'" { 0 } else { 2 })?,
                            g,
                            &mut pen,
                            &mut replacement,
                        )?;
                    }
                }
                "Tj" => self.show(arg(0)?, g, &mut pen, &mut replacement)?,
                "TJ" => {
                    for part in arg(0)?.as_array()? {
                        if let Object::String(..) = part {
                            self.show(part, g, &mut pen, &mut replacement)?;
                        } else {
                            pen = pen.shift(-number(part)? * g.size * g.scale / 1000., 0.);
                        }
                    }
                }
                "Do" if replacement.is_none() => {
                    let object = self
                        .resource(res, b"XObject", arg(0)?.as_name()?)?
                        .as_stream()?;
                    if object.dict.get(b"Subtype")?.as_name()? == b"Form" {
                        self.form(object, res, g)?;
                    }
                }
                _ => {}
            }
        }
        ensure!(depth == 0, "unterminated marked-content sequence");
        Ok(())
    }

    fn form(
        &mut self,
        object: &'a Stream,
        res: Option<&'a Dictionary>,
        mut g: Graphics<'a>,
    ) -> Result<()> {
        let id = std::ptr::from_ref(object);
        ensure!(!self.forms.contains(&id), "recursive Form XObject");
        ensure!(
            self.forms.len() < MAX_FORMS_DEEP,
            "Form nesting limit exceeded"
        );
        if let Ok(matrix) = object.dict.get_deref(b"Matrix", self.doc) {
            g.ctm = g.ctm.concat(Matrix::parse(matrix.as_array()?)?);
        }
        let form_res = match object.dict.get(b"Resources") {
            Ok(r) => Some(self.doc.dereference(r)?.1.as_dict()?),
            Err(_) => res,
        };
        let content = self.budget.read_stream(object)?;
        self.forms.push(id);
        self.walk(&content, form_res, g)?;
        self.forms.pop();
        Ok(())
    }

    fn show(
        &mut self,
        value: &Object,
        g: Graphics<'a>,
        pen: &mut Matrix,
        replacement: &mut Option<Replacement<'a>>,
    ) -> Result<()> {
        let bytes = value.as_str()?;
        if bytes.is_empty() {
            return Ok(());
        }
        let font = g.font.context("text shown without a selected font")?;
        let count = self.fonts.len();
        let decoder = match self.fonts.entry(std::ptr::from_ref(font)) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::hash_map::Entry::Vacant(entry) => {
                ensure!(count < 256, "page font limit exceeded");
                entry.insert(TextFont::new(self.doc, font))
            }
        };
        let text = if replacement.is_none() {
            decoder
                .decode(bytes)
                .map_err(anyhow::Error::msg)
                .with_context(|| {
                    let name = font
                        .get(b"BaseFont")
                        .and_then(Object::as_name)
                        .unwrap_or(b"(unnamed)");
                    format!("decode font /{}", String::from_utf8_lossy(name))
                })?
        } else {
            String::new()
        };
        // Widths improve whitespace inference for explicitly positioned runs.
        // Adjacent Tj strings remain contiguous even when widths are unavailable.
        let (width, chars, spaces) = decoder.advance(bytes).unwrap_or_else(|| {
            let chars = if replacement.is_some() {
                bytes.len()
            } else {
                text.chars().count()
            };
            (
                chars as f64 * 0.5,
                chars,
                bytes.iter().filter(|&&b| b == b' ').count(),
            )
        });
        let start = g.ctm.concat(*pen);
        *pen = pen.shift(
            g.scale
                * (width * g.size
                    + chars as f64 * g.character_space
                    + spaces as f64 * g.word_space),
            0.,
        );
        let end = g.ctm.concat(*pen);
        if let Some(replace) = replacement {
            replace.span.get_or_insert((g, start, end)).2 = end;
            return Ok(());
        }
        self.output.add(text, g, start, end)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lopdf::dictionary;

    fn font(encoding: &str) -> Dictionary {
        dictionary! { "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica", "Encoding" => encoding }
    }

    /// Pack explicit code/width pairs; this does not implement LZW encoding or
    /// share its dictionary and width-transition logic with the decoder.
    fn pack_lzw_codes(codes: impl IntoIterator<Item = (u16, u8)>) -> Vec<u8> {
        let mut output = Vec::new();
        let mut pending = 0u32;
        let mut bits = 0;
        for (code, width) in codes {
            assert!(u32::from(code) < 1 << width);
            pending = (pending << width) | u32::from(code);
            bits += width;
            while bits >= 8 {
                bits -= 8;
                output.push((pending >> bits) as u8);
                pending &= (1 << bits) - 1;
            }
        }
        if bits > 0 {
            output.push((pending << (8 - bits)) as u8);
        }
        output
    }

    fn run_length_literals(bytes: &[u8]) -> Vec<u8> {
        let mut output = Vec::new();
        for chunk in bytes.chunks(128) {
            output.push((chunk.len() - 1) as u8);
            output.extend_from_slice(chunk);
        }
        output.push(128);
        output
    }

    #[test]
    fn lzw_decodes_adobe_example_and_self_referencing_codes() {
        // Adobe PDF Reference 1.6 §3.3.3, Table 3.6 and its packed bytes:
        // https://opensource.adobe.com/dc-acrobat-sdk-docs/pdfstandards/pdfreference1.6.pdf
        let reference = Stream::new(
            dictionary! { "Filter" => "LZWDecode" },
            vec![0x80, 0x0b, 0x60, 0x50, 0x22, 0x0c, 0x0c, 0x85, 0x01],
        );
        assert_eq!(stream_bytes(&reference, 10).unwrap(), b"-----A---B");
        // Parameter-free image wrapper decoding must not guess EarlyChange.
        assert!(decode_filter(b"LZW", &reference.content, 10).is_err());

        let repeated = Stream::new(
            dictionary! { "Filter" => "LZW" },
            pack_lzw_codes([(256, 9), (65, 9), (258, 9), (259, 9), (257, 9)]),
        );
        assert_eq!(stream_bytes(&repeated, 6).unwrap(), b"AAAAAA");
        assert!(stream_bytes(&repeated, 5).unwrap_err().contains("byte limit"));
        let empty = Stream::new(
            dictionary! { "Filter" => "LZW" },
            pack_lzw_codes([(256, 9), (257, 9)]),
        );
        assert!(stream_bytes(&empty, 0).unwrap().is_empty());
    }

    #[test]
    fn lzw_width_transitions_and_clear_match_the_independent_decoder() {
        // With literal-only input, these are the counts of 9-, 9/10-, and
        // 9/10/11-bit data codes before the next wider code. The oracle below
        // is lopdf/weezl, independent of our bounded dictionary implementation.
        for (early_change, boundaries) in [
            (None, [254, 766, 1790]),
            (Some(0), [255, 767, 1791]),
            (Some(1), [254, 766, 1790]),
        ] {
            let mut codes = vec![(256, 9)];
            let mut expected = Vec::new();
            for i in 0..3839 {
                let width = if i < boundaries[0] {
                    9
                } else if i < boundaries[1] {
                    10
                } else if i < boundaries[2] {
                    11
                } else {
                    12
                };
                let byte = (i % 251) as u8;
                codes.push((u16::from(byte), width));
                expected.push(byte);
            }
            // A full table resets at the current width, without byte alignment.
            codes.extend([(256, 12), (90, 9), (258, 9), (257, 9)]);
            expected.extend_from_slice(b"ZZZ");
            let encoded = pack_lzw_codes(codes);
            let params = early_change.map_or_else(Dictionary::new, |n| {
                dictionary! { "EarlyChange" => n }
            });
            let oracle = Stream::new(
                dictionary! { "Filter" => "LZWDecode", "DecodeParms" => params.clone() },
                encoded.clone(),
            );
            assert_eq!(oracle.decompressed_content().unwrap(), expected);
            assert_eq!(stream_bytes(&oracle, 8192).unwrap(), expected);

            let hex = encoded
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>()
                + ">";
            let chained = Stream::new(
                dictionary! {
                    "Filter" => vec![Object::Name(b"AHx".to_vec()), Object::Name(b"LZW".to_vec())],
                    "DecodeParms" => vec![Object::Null, params.into()],
                },
                hex.into_bytes(),
            );
            assert_eq!(stream_bytes(&chained, 8192).unwrap(), expected);
        }
    }

    #[test]
    fn lzw_refuses_bad_codes_parameters_and_missing_end_markers() {
        for codes in [
            vec![(256, 9), (258, 9), (257, 9)],
            vec![(256, 9), (65, 9), (300, 9), (257, 9)],
            vec![(256, 9), (65, 9), (258, 9), (256, 9), (258, 9)],
            vec![(256, 9), (65, 9)],
            Vec::new(),
        ] {
            let stream = Stream::new(
                dictionary! { "Filter" => "LZWDecode" },
                pack_lzw_codes(codes),
            );
            assert!(stream_bytes(&stream, 1024).is_err());
        }
        for parameter in [Object::Integer(-1), Object::Integer(2), Object::Real(1.)] {
            let stream = Stream::new(
                dictionary! { "Filter" => "LZWDecode", "DecodeParms" => dictionary! { "EarlyChange" => parameter } },
                pack_lzw_codes([(256, 9), (257, 9)]),
            );
            assert!(stream_bytes(&stream, 1024).is_err());
        }
    }

    #[test]
    fn run_length_decodes_extreme_run_lengths_and_literal_end_bytes() {
        let mut encoded = vec![127];
        encoded.extend(0..128);
        encoded.extend([129, b'x', 255, b'y', 0, 128, 128]);
        let mut expected: Vec<u8> = (0..128).collect();
        expected.extend([b'x'; 128]);
        expected.extend([b'y', b'y', 128]);
        let stream = Stream::new(dictionary! { "Filter" => "RunLengthDecode" }, encoded);
        assert_eq!(stream_bytes(&stream, expected.len()).unwrap(), expected);
        assert_eq!(
            decode_filter(b"RL", &stream.content, expected.len()).unwrap(),
            expected
        );
        assert!(stream_bytes(&stream, expected.len() - 1).is_err());
        let empty = Stream::new(dictionary! { "Filter" => "RL" }, vec![128]);
        assert!(stream_bytes(&empty, 0).unwrap().is_empty());
    }

    #[test]
    fn run_length_refuses_truncation_and_limits_intermediate_expansion() {
        for bytes in [vec![], vec![0], vec![2, b'a', b'b'], vec![129], vec![0, b'a']] {
            let stream = Stream::new(dictionary! { "Filter" => "RL" }, bytes);
            assert!(stream_bytes(&stream, 1024).is_err());
        }
        let repeated = Stream::new(dictionary! { "Filter" => "RL" }, vec![129, b'x', 128]);
        assert!(stream_bytes(&repeated, 1).unwrap_err().contains("byte limit"));
        let chain = Stream::new(
            dictionary! {
                "Filter" => vec![Object::Name(b"RunLengthDecode".to_vec()), Object::Name(b"ASCIIHexDecode".to_vec())]
            },
            run_length_literals(b"6162>"),
        );
        assert_eq!(stream_bytes(&chain, 5).unwrap(), b"ab");
        assert!(stream_bytes(&chain, 2).unwrap_err().contains("byte limit"));
    }

    #[test]
    fn compressed_page_form_and_unicode_map_extract_text_without_a_model() {
        let mut doc = Document::new();
        let cmap = doc.add_object(Stream::new(
            dictionary! { "Filter" => "RunLengthDecode" },
            run_length_literals(
                b"begincmap 1 begincodespacerange <00> <ff> endcodespacerange \
                  1 beginbfchar <01> <03a9> endbfchar endcmap",
            ),
        ));
        let mut text_font = font("WinAnsiEncoding");
        text_font.set("ToUnicode", cmap);
        let form = doc.add_object(Stream::new(
            dictionary! {
                "Subtype" => "Form", "Filter" => "RL",
                "Resources" => dictionary! { "Font" => dictionary! { "F" => text_font } },
            },
            run_length_literals(b"BT /F 12 Tf <01> Tj ET"),
        ));
        let mut codes = vec![(256, 9)];
        codes.extend(b"/Stamp Do".iter().map(|&b| (u16::from(b), 9)));
        codes.push((257, 9));
        let body = doc.add_object(Stream::new(
            dictionary! { "Filter" => "LZWDecode" },
            pack_lzw_codes(codes),
        ));
        let page = doc.add_object(dictionary! {
            "Contents" => body, "Resources" => dictionary! { "XObject" => dictionary! { "Stamp" => form } }
        });
        assert_eq!(extract(&doc, page).unwrap(), "Ω");
    }

    #[test]
    fn page_streams_share_state_but_form_resources_are_scoped() {
        let mut doc = Document::new();
        let form = doc.add_object(Stream::new(
            dictionary! {
                "Subtype" => "Form",
                "Resources" => dictionary! { "Font" => dictionary! { "F" => font("MacRomanEncoding") } },
            },
            b"BT /F 12 Tf <80> Tj ET".to_vec(),
        ));
        let res = doc.add_object(dictionary! {
            "Font" => dictionary! { "F" => font("WinAnsiEncoding") },
            "XObject" => dictionary! { "Stamp" => form },
        });
        let parent = doc.add_object(dictionary! { "Resources" => res });
        let first = doc.add_object(Stream::new(
            Dictionary::new(),
            b"BT /F 12 Tf 10 60 Td [(A) -250".to_vec(),
        ));
        let second = doc.add_object(Stream::new(Dictionary::new(),
            b"(B)] TJ 0 -14 TD <80> Tj ET q 1 0 0 1 10 30 cm /Stamp Do Q q 1 0 0 1 10 15 cm /Stamp Do Q BT 10 0 Td <80> Tj ET".to_vec()));
        let page = doc.add_object(
            dictionary! { "Parent" => parent, "Contents" => vec![first.into(), second.into()] },
        );
        assert_eq!(extract(&doc, page).unwrap(), "A B\n€\nÄ\nÄ\n€");
    }

    #[test]
    fn fills_gaps_when_a_writer_groups_words_by_font() {
        let mut doc = Document::new();
        let body = doc.add_object(Stream::new(
            Dictionary::new(),
            br"
            BT /Latin 12 Tf 100 50 Td ( center ) Tj
            1 0 0 1 30 50 Tm /Other 12 Tf [(Left) -9000 (Right)] TJ ET"
                .to_vec(),
        ));
        let page = doc.add_object(dictionary! {
            "Contents" => body, "Resources" => dictionary! {
                "Font" => dictionary! { "Latin" => font("WinAnsiEncoding"), "Other" => font("MacRomanEncoding") }
            }
        });
        assert_eq!(extract(&doc, page).unwrap(), "Left center Right");
    }

    #[test]
    fn positioned_standard_font_runs_use_the_painted_character_widths() {
        let mut doc = Document::new();
        // The visual W is 944 units wide and i is 222. ToUnicode is
        // deliberately unrelated to the glyphs that determine advances.
        let cmap = doc.add_object(Stream::new(Dictionary::new(), br"
            1 begincodespacerange <00> <FF> endcodespacerange
            2 beginbfchar <21> <0061> <22> <0062> endbfchar".to_vec()));
        let encoded = dictionary! {
            "Subtype" => "Type1", "BaseFont" => "Helvetica", "ToUnicode" => cmap,
            "Encoding" => dictionary! { "Differences" => vec![33.into(), Object::Name(b"W".to_vec()), Object::Name(b"i".to_vec())] }
        };
        let declared = dictionary! {
            "Subtype" => "Type1", "BaseFont" => "Helvetica",
            "FirstChar" => 87, "LastChar" => 87, "Widths" => vec![250.into()]
        };
        let content = doc.add_object(Stream::new(Dictionary::new(), br"
            BT /F 12 Tf 1 0 0 1 10 70 Tm (WW) Tj 1 0 0 1 32.656 70 Tm (W) Tj
            1 0 0 1 10 40 Tm (iii) Tj 1 0 0 1 21.992 40 Tm (X) Tj
            /Mapped 12 Tf 1 0 0 1 10 25 Tm <2121> Tj 1 0 0 1 32.656 25 Tm <22> Tj
            /Declared 12 Tf 1 0 0 1 10 10 Tm (WW) Tj 1 0 0 1 20 10 Tm (W) Tj ET".to_vec()));
        let page = doc.add_object(dictionary! {
            "Contents" => content, "Resources" => dictionary! {
                "Font" => dictionary! { "F" => font("WinAnsiEncoding"), "Mapped" => encoded, "Declared" => declared }
            }
        });
        assert_eq!(extract(&doc, page).unwrap(), "WWW\niii X\naab\nWW W");
    }

    #[test]
    fn actual_text_replaces_nested_runs_and_vector_paths_once() {
        let mut doc = Document::new();
        let body = doc.add_object(Stream::new(
            Dictionary::new(),
            br#"
            BT /Hidden 12 Tf 0 40 Td /Span /Alt BDC
              /Span << /ActualText (inner) >> BDC <0001> Tj EMC <0002> Tj
            EMC /F 12 Tf (!) Tj
            0 -15 TD (next) Tj (line) ' 0 0 (last) " ET
            /Span << /ActualText ( diagram) >> BDC 2 2 m 3 3 l S EMC"#
                .to_vec(),
        ));
        let page = doc.add_object(dictionary! {
            "Contents" => body, "Resources" => dictionary! {
                "Font" => dictionary! {
                    "F" => font("WinAnsiEncoding"),
                    "Hidden" => dictionary! { "Subtype" => "Type0", "Encoding" => "Identity-H" }
                },
                "Properties" => dictionary! { "Alt" => dictionary! { "ActualText" => lopdf::text_string("Ω") } }
            }
        });
        assert_eq!(extract(&doc, page).unwrap(), "Ω!\nnext\nline\nlast diagram");
    }

    #[test]
    fn reports_recursive_forms_and_damaged_contents() {
        let mut doc = Document::new();
        let recursive = doc.add_object(Stream::new(
            dictionary! { "Subtype" => "Form" },
            b"/R Do".to_vec(),
        ));
        let body = doc.add_object(Stream::new(Dictionary::new(), b"/R Do".to_vec()));
        let page = doc.add_object(dictionary! { "Resources" => dictionary! { "XObject" => dictionary! { "R" => recursive } }, "Contents" => body });
        assert!(
            extract(&doc, page)
                .unwrap_err()
                .to_string()
                .contains("recursive Form")
        );
        let bad = doc.add_object(dictionary! { "Contents" => Object::Reference((99999, 0)) });
        assert!(extract(&doc, bad).is_err());
    }

    #[test]
    fn bounds_decoding_at_each_filter() {
        let encoded = Stream::new(
            dictionary! { "Filter" => "ASCII85Decode" },
            b"zz~>".to_vec(),
        );
        assert_eq!(stream_bytes(&encoded, 8).unwrap(), [0; 8]);
        assert!(stream_bytes(&encoded, 7).is_err());
        let mut compressed = Stream::new(Dictionary::new(), vec![b'a'; 1024]);
        compressed.compress().unwrap();
        assert!(stream_bytes(&compressed, 32).is_err());
        let hex = Stream::new(
            dictionary! { "Filter" => "ASCIIHexDecode" },
            b"61 62 F>".to_vec(),
        );
        assert_eq!(stream_bytes(&hex, 3).unwrap(), [b'a', b'b', 0xf0]);
    }
}
