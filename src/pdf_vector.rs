//! Bounded vector/text paint engine for the born-digital PDF subset admitted by
//! [`crate::pdf::PdfPages`].
//!
//! The supported dialect is deliberately concrete: deterministic score PDFs
//! emitted by MTDT plus the bounded simple-Type1C subset emitted by LilyPond.
//! It is still a real renderer. Paths are interpreted in content order,
//! embedded TrueType and Type1C programs are outlined through `ttf-parser`,
//! and a fixed supersampled rasterizer produces page pixels without FFI or a
//! helper executable. Unknown paint operators refuse rather than disappearing
//! from the page.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::mem::size_of;
use std::sync::Arc;

#[path = "pdf_base_fonts.rs"]
mod base_fonts;
#[path = "pdf_blend.rs"]
mod blend;
#[path = "pdf_forms.rs"]
mod forms;
#[path = "pdf_image_paint.rs"]
mod image_paint;
#[path = "pdf_shading.rs"]
mod shading;

use image::{DynamicImage, GrayImage, RgbImage};
use lopdf::content::{Content, Operation};
use lopdf::{Dictionary, Document, Object, ObjectId};
use ttf_parser::{Face, GlyphId, OutlineBuilder, cff};

use blend::BlendMode;

#[derive(Clone, Copy)]
pub(super) enum Resolution {
    PagePoints,
    Ocr,
}

impl Resolution {
    // Keep the sampling grid at roughly four samples per point in each
    // direction. The legacy preview averages these into point-sized pixels.
    // At OCR resolution most of this detail can go directly to the model.
    fn sampling(self, width: f64, height: f64) -> (f64, u32) {
        if let Self::Ocr = self {
            for dpi in [300.0, 240.0, 216.0, 144.0, 108.0] {
                let scale = dpi / 72.0;
                let pixels = (width * scale).ceil() * (height * scale).ceil();
                if pixels <= MAX_VECTOR_OUTPUT_PIXELS as f64 {
                    return (scale, if scale >= 3.0 { 1 } else { 2 });
                }
            }
        }
        (1.0, 4)
    }
}
const MAX_VECTOR_OUTPUT_PIXELS: u64 = 1 << 24;
const MAX_VECTOR_WORKING_BYTES: u64 = 1 << 28;
const MAX_VECTOR_PATH_SEGMENTS: usize = 2_000_000;
const MAX_VECTOR_CONTOURS: usize = 200_000;
const MAX_VECTOR_GLYPHS: usize = 1_000_000;
const MAX_VECTOR_FONT_BYTES: usize = 32 * 1024 * 1024;
const MAX_VECTOR_FONT_COUNT: usize = 32;
const MAX_GROUP_SAMPLES: u64 = 1 << 28;
const MAX_TYPE1_GLYPH_NAME_BYTES: usize = 255;
const QUADRATIC_STEPS: usize = 12;
const CUBIC_STEPS: usize = 16;

#[derive(Clone, Copy, Debug)]
struct Matrix {
    a: f64,
    b: f64,
    c: f64,
    d: f64,
    e: f64,
    f: f64,
}

impl Matrix {
    const IDENTITY: Self = Self {
        a: 1.0,
        b: 0.0,
        c: 0.0,
        d: 1.0,
        e: 0.0,
        f: 0.0,
    };

    fn concat(self, rhs: Self) -> Self {
        Self {
            a: self.a * rhs.a + self.c * rhs.b,
            b: self.b * rhs.a + self.d * rhs.b,
            c: self.a * rhs.c + self.c * rhs.d,
            d: self.b * rhs.c + self.d * rhs.d,
            e: self.a * rhs.e + self.c * rhs.f + self.e,
            f: self.b * rhs.e + self.d * rhs.f + self.f,
        }
    }

    fn point(self, point: Point) -> Point {
        Point {
            x: self.a * point.x + self.c * point.y + self.e,
            y: self.b * point.x + self.d * point.y + self.f,
        }
    }

    fn is_finite(self) -> bool {
        [self.a, self.b, self.c, self.d, self.e, self.f]
            .into_iter()
            .all(f64::is_finite)
    }

    fn similarity_scale(self) -> Result<f64, String> {
        let x = self.a.hypot(self.b);
        let y = self.c.hypot(self.d);
        let dot = self.a * self.c + self.b * self.d;
        let tolerance = x.max(y).max(1.0) * 1.0e-9;
        if x <= f64::EPSILON
            || y <= f64::EPSILON
            || (x - y).abs() > tolerance
            || dot.abs() > tolerance * x.max(y)
        {
            return Err(
                "stroke CTM has anisotropic scale or shear outside the admitted vector subset"
                    .to_owned(),
            );
        }
        Ok((x + y) * 0.5)
    }
}

#[derive(Clone, Copy, Debug)]
struct Point {
    x: f64,
    y: f64,
}

impl Point {
    fn lerp(self, rhs: Self, t: f64) -> Self {
        Self {
            x: self.x + (rhs.x - self.x) * t,
            y: self.y + (rhs.y - self.y) * t,
        }
    }
}

#[derive(Clone, Debug, Default)]
struct Contour {
    points: Vec<Point>,
    closed: bool,
}

#[derive(Clone, Debug, Default)]
struct PaintPath {
    contours: Vec<Contour>,
    segment_count: usize,
}

impl PaintPath {
    fn move_to(&mut self, point: Point) -> Result<(), String> {
        if self.contours.len() >= MAX_VECTOR_CONTOURS {
            return Err(format!(
                "vector page exceeds the {MAX_VECTOR_CONTOURS}-contour limit"
            ));
        }
        self.contours.push(Contour {
            points: vec![point],
            closed: false,
        });
        Ok(())
    }

    fn current_point(&self) -> Result<Point, String> {
        self.contours
            .last()
            .and_then(|contour| {
                if contour.closed {
                    contour.points.first()
                } else {
                    contour.points.last()
                }
            })
            .copied()
            .ok_or_else(|| "path operation has no current point".to_owned())
    }

    fn line_to(&mut self, point: Point) -> Result<(), String> {
        if self.contours.last().is_some_and(|contour| contour.closed) {
            // A segment following h starts at the closed subpath's origin.
            // Keep that closed contour intact and start a fresh open one.
            let start = self.current_point()?;
            self.move_to(start)?;
        }
        self.add_segment()?;
        self.contours
            .last_mut()
            .ok_or_else(|| "line operation has no current subpath".to_owned())?
            .points
            .push(point);
        Ok(())
    }

    fn cubic_to(&mut self, c1: Point, c2: Point, end: Point) -> Result<(), String> {
        let start = self.current_point()?;
        for step in 1..=CUBIC_STEPS {
            let t = step as f64 / CUBIC_STEPS as f64;
            let mt = 1.0 - t;
            let point = Point {
                x: mt * mt * mt * start.x
                    + 3.0 * mt * mt * t * c1.x
                    + 3.0 * mt * t * t * c2.x
                    + t * t * t * end.x,
                y: mt * mt * mt * start.y
                    + 3.0 * mt * mt * t * c1.y
                    + 3.0 * mt * t * t * c2.y
                    + t * t * t * end.y,
            };
            self.line_to(point)?;
        }
        Ok(())
    }

    fn quadratic_to(&mut self, control: Point, end: Point) -> Result<(), String> {
        let start = self.current_point()?;
        for step in 1..=QUADRATIC_STEPS {
            let t = step as f64 / QUADRATIC_STEPS as f64;
            let mt = 1.0 - t;
            let point = Point {
                x: mt * mt * start.x + 2.0 * mt * t * control.x + t * t * end.x,
                y: mt * mt * start.y + 2.0 * mt * t * control.y + t * t * end.y,
            };
            self.line_to(point)?;
        }
        Ok(())
    }

    fn close(&mut self) -> Result<(), String> {
        let already_closed = self
            .contours
            .last()
            .ok_or_else(|| "closepath has no current subpath".to_owned())?
            .closed;
        if already_closed {
            return Ok(());
        }
        self.add_segment()?;
        self.contours
            .last_mut()
            .ok_or_else(|| "closepath current subpath disappeared".to_owned())?
            .closed = true;
        Ok(())
    }

    fn add_segment(&mut self) -> Result<(), String> {
        self.segment_count = self
            .segment_count
            .checked_add(1)
            .ok_or_else(|| "vector path segment count overflow".to_owned())?;
        if self.segment_count > MAX_VECTOR_PATH_SEGMENTS {
            return Err(format!(
                "vector page exceeds the {MAX_VECTOR_PATH_SEGMENTS}-segment limit"
            ));
        }
        Ok(())
    }
}

#[derive(Default)]
struct RenderBudget {
    path_segments: usize,
    contours: usize,
    glyphs: usize,
    group_samples: u64,
}

impl RenderBudget {
    fn charge_group(&mut self, width: u32, height: u32) -> Result<(), String> {
        self.group_samples = self
            .group_samples
            .checked_add(u64::from(width) * u64::from(height))
            .ok_or_else(|| "transparency group sample count overflow".to_owned())?;
        if self.group_samples > MAX_GROUP_SAMPLES {
            return Err("transparency group sampling budget exceeded".to_owned());
        }
        Ok(())
    }

    fn charge_path_growth(
        &mut self,
        path: &PaintPath,
        prior_segments: usize,
        prior_contours: usize,
    ) -> Result<(), String> {
        self.charge(
            path.segment_count.saturating_sub(prior_segments),
            path.contours.len().saturating_sub(prior_contours),
        )
    }

    fn charge_complete_path(&mut self, path: &PaintPath) -> Result<(), String> {
        self.charge(path.segment_count, path.contours.len())
    }

    fn charge(&mut self, segments: usize, contours: usize) -> Result<(), String> {
        self.path_segments = self
            .path_segments
            .checked_add(segments)
            .ok_or_else(|| "vector page segment budget overflow".to_owned())?;
        self.contours = self
            .contours
            .checked_add(contours)
            .ok_or_else(|| "vector page contour budget overflow".to_owned())?;
        if self.path_segments > MAX_VECTOR_PATH_SEGMENTS {
            return Err(format!(
                "vector page exceeds the cumulative {MAX_VECTOR_PATH_SEGMENTS}-segment limit"
            ));
        }
        if self.contours > MAX_VECTOR_CONTOURS {
            return Err(format!(
                "vector page exceeds the cumulative {MAX_VECTOR_CONTOURS}-contour limit"
            ));
        }
        Ok(())
    }

    fn charge_glyph(&mut self) -> Result<(), String> {
        self.glyphs = self
            .glyphs
            .checked_add(1)
            .ok_or_else(|| "vector page glyph budget overflow".to_owned())?;
        if self.glyphs > MAX_VECTOR_GLYPHS {
            return Err(format!(
                "vector page exceeds the {MAX_VECTOR_GLYPHS}-glyph limit"
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
struct GraphicsState {
    ctm: Matrix,
    clip: Option<Arc<ClipMask>>,
    fill: [u8; 3],
    stroke: [u8; 3],
    fill_space: DeviceColorSpace,
    stroke_space: DeviceColorSpace,
    fill_alpha: f64,
    stroke_alpha: f64,
    blend_mode: BlendMode,
    text_paint: TextPaint,
    line_width: f64,
    dash: Vec<f64>,
    dash_phase: f64,
    line_cap: LineCap,
    line_join: LineJoin,
    miter_limit: f64,
}

impl Default for GraphicsState {
    fn default() -> Self {
        Self {
            ctm: Matrix::IDENTITY,
            clip: None,
            fill: [0; 3],
            stroke: [0; 3],
            fill_space: DeviceColorSpace::Gray,
            stroke_space: DeviceColorSpace::Gray,
            fill_alpha: 1.0,
            stroke_alpha: 1.0,
            blend_mode: BlendMode::Normal,
            text_paint: TextPaint::Fill,
            line_width: 1.0,
            dash: Vec::new(),
            dash_phase: 0.0,
            line_cap: LineCap::Butt,
            line_join: LineJoin::Miter,
            miter_limit: 10.0,
        }
    }
}

/// ISO 32000-1, 8.6.4 and Table 74. These are the only selected colour
/// spaces admitted by this painter; calibrated, indexed and special spaces
/// need their own converters and must not be treated as device RGB.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DeviceColorSpace {
    Gray,
    Rgb,
    Cmyk,
}

impl DeviceColorSpace {
    fn from_name(name: &[u8]) -> Option<Self> {
        match name {
            b"DeviceGray" => Some(Self::Gray),
            b"DeviceRGB" => Some(Self::Rgb),
            b"DeviceCMYK" => Some(Self::Cmyk),
            _ => None,
        }
    }

    fn from_operator(operator: &str) -> Option<Self> {
        match operator {
            "g" | "G" => Some(Self::Gray),
            "rg" | "RG" => Some(Self::Rgb),
            "k" | "K" => Some(Self::Cmyk),
            _ => None,
        }
    }

    fn name(self) -> &'static [u8] {
        match self {
            Self::Gray => b"DeviceGray",
            Self::Rgb => b"DeviceRGB",
            Self::Cmyk => b"DeviceCMYK",
        }
    }

    fn color(self, operands: &[Object]) -> Result<[u8; 3], String> {
        device_color(
            match self {
                Self::Gray => "g",
                Self::Rgb => "rg",
                Self::Cmyk => "k",
            },
            operands,
        )
    }

    fn check_resource_default(
        self,
        doc: &Document,
        resources: Option<&Dictionary>,
    ) -> Result<(), String> {
        let spaces = resources
            .and_then(|resources| resources.get(b"ColorSpace").ok())
            .map(|value| dereference_dict(doc, value, "colour-space resources"))
            .transpose()?;
        self.check_default(doc, spaces)
    }

    fn check_default(self, doc: &Document, spaces: Option<&Dictionary>) -> Result<(), String> {
        let key: &[u8] = match self {
            Self::Gray => b"DefaultGray",
            Self::Rgb => b"DefaultRGB",
            Self::Cmyk => b"DefaultCMYK",
        };
        let Some(value) = spaces.and_then(|spaces| spaces.get(key).ok()) else {
            return Ok(());
        };
        let value = doc
            .dereference(value)
            .map_err(|error| format!("invalid default colour space: {error}"))?
            .1;
        // Null removes a resource entry. An identity replacement has no
        // conversion to perform; all other defaults need a real converter.
        if matches!(value, Object::Null) || device_space_object(doc, value) == Some(self) {
            Ok(())
        } else {
            Err(format!(
                "unsupported default colour space /{}",
                String::from_utf8_lossy(key)
            ))
        }
    }
}

fn device_space_object(doc: &Document, value: &Object) -> Option<DeviceColorSpace> {
    let value = doc.dereference(value).ok()?.1;
    let value = match value {
        Object::Array(items) if items.len() == 1 => doc.dereference(&items[0]).ok()?.1,
        value => value,
    };
    DeviceColorSpace::from_name(value.as_name().ok()?)
}

/// Resolve a selection while its resource scope is still known. Device names
/// are reserved; other names may alias a supported device space through the
/// current ColorSpace dictionary. Indirections are bounded, including aliases.
fn resolve_device_color_space(
    doc: &Document,
    resources: Option<&Dictionary>,
    name: &[u8],
) -> Result<DeviceColorSpace, String> {
    let spaces = resources
        .and_then(|resources| resources.get(b"ColorSpace").ok())
        .map(|value| dereference_dict(doc, value, "colour-space resources"))
        .transpose()?;
    let mut current = name;
    for _ in 0..16 {
        if let Some(space) = DeviceColorSpace::from_name(current) {
            return Ok(space);
        }
        if current == b"Pattern" {
            return Err("unsupported Pattern colour space".to_owned());
        }
        let value = spaces
            .ok_or_else(|| {
                format!(
                    "missing colour-space resource /{}",
                    String::from_utf8_lossy(current)
                )
            })?
            .get_deref(current, doc)
            .map_err(|error| {
                format!(
                    "invalid colour-space resource /{}: {error}",
                    String::from_utf8_lossy(current)
                )
            })?;
        if let Some(space) = device_space_object(doc, value) {
            return Ok(space);
        }
        if let Object::Name(next) = value {
            current = next;
        } else {
            return Err(format!(
                "unsupported colour-space resource /{}",
                String::from_utf8_lossy(current)
            ));
        }
    }
    Err("cyclic or deeply nested colour-space resource".to_owned())
}

/// Default replacements apply in the resource scope where an object paints,
/// including an initial or inherited device space. Selection alone paints
/// nothing; unused defaults and invisible/clip-only text need no conversion.
fn check_paint_color_spaces(
    doc: &Document,
    resources: Option<&Dictionary>,
    operation: &Operation,
    fill_space: DeviceColorSpace,
    stroke_space: DeviceColorSpace,
    text_paint: TextPaint,
) -> Result<(), String> {
    let nonempty_string =
        |value: &Object| matches!(value, Object::String(bytes, _) if !bytes.is_empty());
    let shows_text = match operation.operator.as_str() {
        "TJ" => matches!(
            operation.operands.as_slice(),
            [Object::Array(items)] if items.iter().any(nonempty_string)
        ),
        "Tj" | "'" => matches!(
            operation.operands.as_slice(),
            [value] if nonempty_string(value)
        ),
        "\"" => matches!(
            operation.operands.as_slice(),
            [_, _, value] if nonempty_string(value)
        ),
        _ => false,
    };
    let (fills, strokes) = match operation.operator.as_str() {
        "S" | "s" => (false, true),
        "f" | "F" | "f*" => (true, false),
        "B" | "B*" | "b" | "b*" => (true, true),
        _ if shows_text => (text_paint.fills(), text_paint.strokes()),
        _ => (false, false),
    };
    if !fills && !strokes {
        return Ok(());
    }
    let spaces = resources
        .and_then(|resources| resources.get(b"ColorSpace").ok())
        .map(|value| dereference_dict(doc, value, "colour-space resources"))
        .transpose()?;
    if fills {
        fill_space.check_default(doc, spaces)?;
    }
    if strokes {
        stroke_space.check_default(doc, spaces)?;
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LineCap {
    Butt,
    Round,
    Square,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LineJoin {
    Miter,
    Round,
    Bevel,
}

#[derive(Clone, Copy)]
struct StrokeParameters<'a> {
    width: f64,
    dash: &'a [f64],
    dash_phase: f64,
    line_cap: LineCap,
    line_join: LineJoin,
    miter_limit: f64,
}

#[derive(Clone, Debug)]
struct TextState {
    matrix: Matrix,
    line_matrix: Matrix,
    font_name: Option<Vec<u8>>,
    font_size: f64,
    leading: f64,
    layout: HorizontalTextLayout,
}

#[derive(Clone, Debug)]
struct PersistentTextState {
    font_name: Option<Vec<u8>>,
    font_size: f64,
    leading: f64,
    layout: HorizontalTextLayout,
}

// Horizontal writing parameters in PDF text space. These persist across BT/ET
// and participate in q/Q, while the text and line matrices do neither.
#[derive(Clone, Copy, Debug)]
struct HorizontalTextLayout {
    char_spacing: f64,
    word_spacing: f64,
    scale: f64,
    rise: f64,
}

impl Default for HorizontalTextLayout {
    fn default() -> Self {
        Self {
            char_spacing: 0.0,
            word_spacing: 0.0,
            scale: 1.0,
            rise: 0.0,
        }
    }
}

impl Default for TextState {
    fn default() -> Self {
        Self {
            matrix: Matrix::IDENTITY,
            line_matrix: Matrix::IDENTITY,
            font_name: None,
            font_size: 0.0,
            leading: 0.0,
            layout: HorizontalTextLayout::default(),
        }
    }
}

impl TextState {
    fn begin_object(&mut self) {
        self.matrix = Matrix::IDENTITY;
        self.line_matrix = Matrix::IDENTITY;
    }

    fn glyph_matrix(&self, ctm: Matrix) -> Matrix {
        ctm.concat(self.matrix).concat(Matrix {
            a: self.layout.scale,
            f: self.layout.rise,
            ..Matrix::IDENTITY
        })
    }

    fn advance_glyph(&mut self, width: f64, single_byte_space: bool) -> Result<(), String> {
        let word_spacing = if single_byte_space {
            self.layout.word_spacing
        } else {
            0.0
        };
        let advance = width * self.font_size / 1000.0 + self.layout.char_spacing + word_spacing;
        advance_text(self, advance)
    }

    fn persistent(&self) -> PersistentTextState {
        PersistentTextState {
            font_name: self.font_name.clone(),
            font_size: self.font_size,
            leading: self.leading,
            layout: self.layout,
        }
    }

    fn restore_persistent(&mut self, saved: PersistentTextState) {
        self.font_name = saved.font_name;
        self.font_size = saved.font_size;
        self.leading = saved.leading;
        self.layout = saved.layout;
    }
}

#[derive(Debug)]
pub(super) struct CidWidths {
    default: f64,
    explicit: BTreeMap<u16, f64>,
}

impl CidWidths {
    pub(super) fn get(&self, cid: u16) -> f64 {
        self.explicit.get(&cid).copied().unwrap_or(self.default)
    }
}

#[derive(Debug)]
enum EmbeddedFont {
    IdentityHTrueType {
        bytes: Vec<u8>,
        glyph_map: Option<Vec<u8>>,
        widths: CidWidths,
    },
    SimpleTrueType {
        bytes: Vec<u8>,
        glyphs: Vec<Option<GlyphId>>,
        widths: Vec<Option<f64>>,
    },
    SimpleType1C {
        bytes: Cow<'static, [u8]>,
        glyph_names: Vec<Option<String>>,
        widths: Vec<Option<f64>>,
    },
}

/// Validated embedded Type1C program and its effective one-byte PDF encoding.
///
/// Selectable-text extraction consumes this same provider-owned loader so it
/// cannot admit a simple font that the renderer would reject.
pub(super) struct SimpleType1CProgram {
    pub(super) bytes: Vec<u8>,
    pub(super) glyph_names: Vec<Option<String>>,
}

struct TextRenderContext<'a> {
    scoped_fonts: &'a BTreeMap<Vec<u8>, &'a Dictionary>,
    graphics: &'a GraphicsState,
    text: &'a mut TextState,
    raster: &'a mut SupersampledRaster,
    budget: &'a mut RenderBudget,
    clip: &'a mut TextClip,
}

#[derive(Clone, Copy, Debug)]
enum TextPaint {
    Fill,
    Stroke,
    FillStroke,
    Invisible,
    FillClip,
    StrokeClip,
    FillStrokeClip,
    Clip,
}

impl TextPaint {
    fn from_operands(operands: &[Object]) -> Result<Self, String> {
        match operands {
            [Object::Integer(0)] => Ok(Self::Fill),
            [Object::Integer(1)] => Ok(Self::Stroke),
            [Object::Integer(2)] => Ok(Self::FillStroke),
            [Object::Integer(3)] => Ok(Self::Invisible),
            [Object::Integer(4)] => Ok(Self::FillClip),
            [Object::Integer(5)] => Ok(Self::StrokeClip),
            [Object::Integer(6)] => Ok(Self::FillStrokeClip),
            [Object::Integer(7)] => Ok(Self::Clip),
            _ => Err("Tr expects one integer rendering mode in 0..=7".to_owned()),
        }
    }

    fn fills(self) -> bool {
        matches!(
            self,
            Self::Fill | Self::FillStroke | Self::FillClip | Self::FillStrokeClip
        )
    }

    fn strokes(self) -> bool {
        matches!(
            self,
            Self::Stroke | Self::FillStroke | Self::StrokeClip | Self::FillStrokeClip
        )
    }

    fn clips(self) -> bool {
        matches!(
            self,
            Self::FillClip | Self::StrokeClip | Self::FillStrokeClip | Self::Clip
        )
    }
}

/// Text clips are a single nonzero path, accumulated until ET (ISO 32000-1,
/// 9.3.6). Keeping the outlines, rather than unioning per-glyph masks, preserves
/// holes and cancellation between oppositely wound glyphs. They are already in
/// page coordinates, so later text matrices cannot move earlier glyphs.
#[derive(Default)]
struct TextClip {
    active: bool,
    path: PaintPath,
    point_count: usize,
    point_bytes: usize,
    available_bytes: usize,
    mask_bytes: usize,
}

impl TextClip {
    fn begin(
        raster: &SupersampledRaster,
        graphics: &GraphicsState,
        stack: &[(GraphicsState, PersistentTextState)],
    ) -> Result<Self, String> {
        // q/Q and path operators are prohibited within BT/ET. The backdrop
        // has already been reserved for any alpha change in this text object,
        // so page/backdrop/live-mask storage stays constant until ET.
        let used = check_clip_memory(raster.working_bytes(), 0, graphics, stack)?;
        Ok(Self {
            active: graphics.text_paint.clips(),
            available_bytes: MAX_VECTOR_WORKING_BYTES as usize - used,
            mask_bytes: raster.clip_words() * size_of::<u64>(),
            ..Self::default()
        })
    }

    fn required_bytes(
        &self,
        point_bytes: usize,
        point_count: usize,
        contour_capacity: usize,
        temporary_headers: usize,
    ) -> Result<usize, String> {
        // Each edge can cross a scanline at most once. Reserve that upper
        // bound plus an equally sized allowance for stable-sort scratch.
        // Device conversion happens in place at ET, without a second path.
        point_count
            .checked_mul(2 * size_of::<(f64, i32)>())
            .and_then(|scratch| scratch.checked_add(point_bytes))
            .and_then(|bytes| {
                contour_capacity
                    .checked_mul(size_of::<Contour>())
                    .and_then(|headers| bytes.checked_add(headers))
            })
            .and_then(|bytes| bytes.checked_add(temporary_headers))
            .and_then(|bytes| bytes.checked_add(self.mask_bytes))
            .ok_or_else(|| "text clipping memory count overflow".to_owned())
    }

    fn check_bytes(&self, bytes: usize) -> Result<(), String> {
        if bytes > self.available_bytes {
            return Err(format!(
                "text clipping needs {bytes} additional bytes but only {} remain within the {MAX_VECTOR_WORKING_BYTES}-byte vector working limit",
                self.available_bytes
            ));
        }
        Ok(())
    }

    fn check_glyph_paint(&self, glyph: &PaintPath, paints: bool) -> Result<(), String> {
        let overflow = || "text clipping memory count overflow".to_owned();
        let mut bytes = self
            .point_bytes
            .checked_add(
                self.path
                    .contours
                    .capacity()
                    .checked_mul(size_of::<Contour>())
                    .ok_or_else(overflow)?,
            )
            .ok_or_else(overflow)?;
        bytes = glyph
            .contours
            .capacity()
            .checked_mul(size_of::<Contour>())
            .and_then(|headers| bytes.checked_add(headers))
            .ok_or_else(overflow)?;
        let mut points = 0usize;
        for contour in &glyph.contours {
            bytes = contour
                .points
                .capacity()
                .checked_mul(size_of::<Point>())
                .and_then(|storage| bytes.checked_add(storage))
                .ok_or_else(overflow)?;
            points = points
                .checked_add(contour.points.len())
                .ok_or_else(overflow)?;
        }
        if paints {
            // Before any painting, account for retained clips plus this glyph
            // and the existing fill converter's transient allocations: up to
            // 2N device points, 2N crossings, and 2N sort scratch entries. Vec
            // growth/minimum capacities and the fixed, <=4-point stroke-join
            // polygon are covered by the per-contour and fixed allowances.
            let scratch = points
                .checked_mul(2 * size_of::<Point>() + 4 * size_of::<(f64, i32)>())
                .and_then(|scratch| {
                    glyph
                        .contours
                        .len()
                        .checked_mul(4 * size_of::<Point>() + 2 * size_of::<Vec<Point>>())
                        .and_then(|headers| scratch.checked_add(headers))
                })
                .and_then(|scratch| scratch.checked_add(1024))
                .ok_or_else(overflow)?;
            bytes = bytes.checked_add(scratch).ok_or_else(overflow)?;
        }
        self.check_bytes(bytes)
    }

    fn append(&mut self, glyph: PaintPath) -> Result<(), String> {
        if glyph.contours.is_empty() {
            return Ok(());
        }
        let contours = self
            .path
            .contours
            .len()
            .checked_add(glyph.contours.len())
            .ok_or_else(|| "text clipping contour count overflow".to_owned())?;
        let segments = self
            .path
            .segment_count
            .checked_add(glyph.segment_count)
            .ok_or_else(|| "text clipping segment count overflow".to_owned())?;
        if contours > MAX_VECTOR_CONTOURS || segments > MAX_VECTOR_PATH_SEGMENTS {
            return Err("text clipping exceeds the vector path complexity limits".to_owned());
        }
        let mut point_count = self.point_count;
        let mut point_bytes = self.point_bytes;
        for contour in &glyph.contours {
            point_count = point_count
                .checked_add(contour.points.len())
                .ok_or_else(|| "text clipping point count overflow".to_owned())?;
            point_bytes = contour
                .points
                .capacity()
                .checked_mul(size_of::<Point>())
                .and_then(|bytes| point_bytes.checked_add(bytes))
                .ok_or_else(|| "text clipping memory count overflow".to_owned())?;
        }
        let old_capacity = self.path.contours.capacity();
        let mut capacity = old_capacity;
        let mut temporary_headers = glyph.contours.capacity() * size_of::<Contour>();
        if contours > old_capacity {
            capacity = contours
                .max(old_capacity.saturating_mul(2))
                .min(MAX_VECTOR_CONTOURS);
            temporary_headers += old_capacity * size_of::<Contour>();
        }
        let mut needed =
            self.required_bytes(point_bytes, point_count, capacity, temporary_headers)?;
        if needed > self.available_bytes && capacity > contours {
            // Do not refuse a valid clip just because geometric Vec growth
            // would reserve unnecessary contour slots near the memory limit.
            capacity = contours;
            needed = self.required_bytes(point_bytes, point_count, capacity, temporary_headers)?;
        }
        self.check_bytes(needed)?;
        if capacity > old_capacity {
            self.path
                .contours
                .try_reserve_exact(capacity - self.path.contours.len())
                .map_err(|_| "cannot allocate bounded text clipping contours".to_owned())?;
            self.check_bytes(self.required_bytes(
                point_bytes,
                point_count,
                self.path.contours.capacity(),
                temporary_headers,
            )?)?;
        }
        self.path.contours.extend(glyph.contours);
        self.path.segment_count = segments;
        self.point_count = point_count;
        self.point_bytes = point_bytes;
        Ok(())
    }

    fn finish(
        &mut self,
        raster: &mut SupersampledRaster,
        graphics: &mut GraphicsState,
    ) -> Result<(), String> {
        let mut clip = std::mem::take(self);
        // No shown outlines (including actual space glyphs) leaves the clip
        // unchanged. A transformed outline with zero area still clips to empty.
        if clip.path.contours.is_empty() {
            return Ok(());
        }
        clip.check_bytes(clip.required_bytes(
            clip.point_bytes,
            clip.point_count,
            clip.path.contours.capacity(),
            0,
        )?)?;
        for contour in &mut clip.path.contours {
            for point in &mut contour.points {
                *point = raster.device_point(*point);
                if !point.x.is_finite() || !point.y.is_finite() {
                    return Err("text clipping transformed to a non-finite point".to_owned());
                }
            }
        }
        let mut crossings = Vec::new();
        crossings
            .try_reserve_exact(clip.point_count)
            .map_err(|_| "cannot allocate bounded text clipping crossings".to_owned())?;
        clip.check_bytes(clip.required_bytes(
            clip.point_bytes,
            crossings.capacity(),
            clip.path.contours.capacity(),
            0,
        )?)?;
        let mask = Arc::new(
            raster.clip_contours(
                clip.path
                    .contours
                    .iter()
                    .map(|contour| contour.points.as_slice()),
                FillRule::NonZero,
                &mut crossings,
            ),
        );
        raster.clip = Some(Arc::clone(&mask));
        graphics.clip = Some(mask);
        Ok(())
    }
}

impl TextRenderContext<'_> {
    fn paint_glyph(&mut self, path: PaintPath) -> Result<(), String> {
        if self.graphics.text_paint.clips() {
            self.clip.check_glyph_paint(
                &path,
                self.graphics.text_paint.fills() || self.graphics.text_paint.strokes(),
            )?;
        }
        if self.graphics.text_paint.fills() {
            self.raster.paint = self.graphics.fill;
            self.raster.paint_alpha = self.graphics.fill_alpha;
            self.raster.paint_blend = self.graphics.blend_mode;
            self.raster.fill(&path, FillRule::NonZero)?;
        }
        if self.graphics.text_paint.strokes() {
            stroke_current_path(self.raster, &path, self.graphics)?;
        }
        if self.graphics.text_paint.clips() {
            // Geometry is independent of alpha and stroke width. The glyph's
            // page budget was charged once by the font outliner already.
            self.clip.append(path)?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum FillRule {
    NonZero,
    EvenOdd,
}

/// Immutable coverage on the same sample grid as the painted page. Saved
/// graphics states share masks; `q` never copies a page-sized allocation.
#[derive(Debug)]
struct ClipMask {
    words: Vec<u64>,
}

impl ClipMask {
    fn contains(&self, sample: usize) -> bool {
        self.words[sample / 64] & (1_u64 << (sample % 64)) != 0
    }

    fn intersect_span(&mut self, start: usize, end: usize, previous: Option<&Self>) {
        if start >= end {
            return;
        }
        for index in start / 64..=(end - 1) / 64 {
            let left = start.saturating_sub(index * 64);
            let right = (end - index * 64).min(64);
            let coverage = (u64::MAX << left) & (u64::MAX >> (64 - right));
            self.words[index] |= coverage & previous.map_or(u64::MAX, |mask| mask.words[index]);
        }
    }
}

/// Original samples for one elementary paint object. A translucent stroke's
/// segments, caps and joins must not composite repeatedly where they overlap.
/// Combined fill/stroke also paints against this one backdrop (ISO 32000-1,
/// 11.7.4.4), and the default TK=true keeps it for the whole BT/ET text object.
/// Capture only touched samples; clear only touched words between objects.
/// Storage is allocated once, bounded together with the page and live clips.
struct PaintBackdrop {
    samples: Vec<u8>,
    blended: Vec<u16>,
    seen: Vec<u64>,
    touched: Vec<usize>,
    active: bool,
}

impl PaintBackdrop {
    fn new(samples: usize, blended: usize, words: usize) -> Self {
        Self {
            samples: vec![0; samples],
            blended: vec![0; blended],
            seen: vec![0; words],
            touched: Vec::with_capacity(words),
            active: false,
        }
    }

    fn bytes(&self) -> usize {
        self.samples.len()
            + self.blended.len() * size_of::<u16>()
            + self.seen.len() * size_of::<u64>()
            + self.touched.capacity() * size_of::<usize>()
    }

    fn begin(&mut self) {
        for word in self.touched.drain(..) {
            self.seen[word] = 0;
        }
        self.active = true;
    }

    fn capture(&mut self, index: usize, offset: usize, current: &[u8]) -> &[u8] {
        if self.first_touch(index) {
            self.samples[offset..offset + current.len()].copy_from_slice(current);
        }
        &self.samples[offset..offset + current.len()]
    }

    fn capture_blended(&mut self, index: usize, offset: usize, current: &[u16]) -> &[u16] {
        if self.first_touch(index) {
            self.blended[offset..offset + current.len()].copy_from_slice(current);
        }
        &self.blended[offset..offset + current.len()]
    }

    fn first_touch(&mut self, index: usize) -> bool {
        let word = index / 64;
        let bit = 1_u64 << (index % 64);
        if self.seen[word] & bit == 0 {
            if self.seen[word] == 0 {
                self.touched.push(word);
            }
            self.seen[word] |= bit;
            true
        } else {
            false
        }
    }
}

struct SupersampledRaster {
    width: u32,
    height: u32,
    high_width: u32,
    high_height: u32,
    bounds: [f64; 4],
    samples_per_point: f64,
    samples_per_pixel: u32,
    channels: usize,
    paint: [u8; 3],
    paint_alpha: f64,
    paint_blend: BlendMode,
    ink: Vec<u8>,
    // Exactly one of ink/blended is allocated. Normal-only pages retain the
    // established byte-exact white-backed route. Non-Normal pages need the
    // page group's real alpha and store premultiplied color followed by alpha.
    blended: Vec<u16>,
    // Parent group buffers remain live during child paint. Include them in
    // every subsequent clip, text and object-backdrop allocation check.
    retained_bytes: usize,
    clip: Option<Arc<ClipMask>>,
    backdrop: Option<PaintBackdrop>,
}

impl SupersampledRaster {
    fn new(bounds: [f64; 4], color: bool, resolution: Resolution) -> Result<Self, String> {
        Self::new_with_blending(bounds, color, resolution, false)
    }

    fn new_with_blending(
        bounds: [f64; 4],
        color: bool,
        resolution: Resolution,
        blending: bool,
    ) -> Result<Self, String> {
        if !bounds.into_iter().all(f64::is_finite)
            || bounds[2] <= bounds[0]
            || bounds[3] <= bounds[1]
        {
            return Err(format!("invalid vector page bounds {bounds:?}"));
        }
        let point_width = bounds[2] - bounds[0];
        let point_height = bounds[3] - bounds[1];
        let (scale, samples_per_pixel) = resolution.sampling(point_width, point_height);
        let width = ceil_dimension(point_width * scale, "width")?;
        let height = ceil_dimension(point_height * scale, "height")?;
        let output_pixels = u64::from(width)
            .checked_mul(u64::from(height))
            .ok_or_else(|| "vector output pixel count overflow".to_owned())?;
        if output_pixels > MAX_VECTOR_OUTPUT_PIXELS {
            return Err(format!(
                "vector page has {output_pixels} output pixels, exceeding the {MAX_VECTOR_OUTPUT_PIXELS}-pixel limit"
            ));
        }
        let high_width = width
            .checked_mul(samples_per_pixel)
            .ok_or_else(|| "vector supersample width overflow".to_owned())?;
        let high_height = height
            .checked_mul(samples_per_pixel)
            .ok_or_else(|| "vector supersample height overflow".to_owned())?;
        let working_pixels = u64::from(high_width)
            .checked_mul(u64::from(high_height))
            .ok_or_else(|| "vector working pixel count overflow".to_owned())?;
        let channels = if color { 3 } else { 1 };
        let bytes_per_sample = if blending {
            (channels + 1) * size_of::<u16>() as u64
        } else {
            channels
        };
        let working_bytes = working_pixels * bytes_per_sample;
        // Blended samples must coexist with their final u8 output during
        // downsampling. Object backdrops and clips are released first.
        let finish_bytes = working_bytes
            + if blending {
                output_pixels * channels
            } else {
                0
            };
        if finish_bytes > MAX_VECTOR_WORKING_BYTES {
            return Err(format!(
                "vector page needs {finish_bytes} raster bytes, exceeding the {MAX_VECTOR_WORKING_BYTES}-byte limit"
            ));
        }
        let allocation = usize::try_from(working_bytes)
            .map_err(|_| "vector working buffer does not fit this host".to_owned())?;
        Ok(Self {
            width,
            height,
            high_width,
            high_height,
            bounds,
            samples_per_point: scale * f64::from(samples_per_pixel),
            samples_per_pixel,
            channels: channels as usize,
            paint: [0; 3],
            paint_alpha: 1.0,
            paint_blend: BlendMode::Normal,
            ink: if blending {
                Vec::new()
            } else {
                vec![0; allocation]
            },
            blended: if blending {
                vec![0; allocation / size_of::<u16>()]
            } else {
                Vec::new()
            },
            retained_bytes: 0,
            clip: None,
            backdrop: None,
        })
    }

    fn working_bytes(&self) -> usize {
        self.retained_bytes
            + self.sample_bytes()
            + self.backdrop.as_ref().map_or(0, PaintBackdrop::bytes)
    }

    fn sample_bytes(&self) -> usize {
        self.ink.len() + self.blended.len() * size_of::<u16>()
    }

    fn isolated_layer(
        &mut self,
        graphics: &GraphicsState,
        stack: &[(GraphicsState, PersistentTextState)],
        budget: &mut RenderBudget,
    ) -> Result<Self, String> {
        if self.blended.is_empty() {
            return Err("transparency group requires an alpha raster".to_owned());
        }
        budget.charge_group(self.high_width, self.high_height)?;
        // A Form invocation is outside every path/text paint object. Its
        // parent's completed-object snapshot can be released before allocating
        // the group's plane; retaining it would double the live memory.
        self.backdrop = None;
        let retained_bytes = self.working_bytes();
        check_clip_memory(retained_bytes, self.sample_bytes(), graphics, stack)?;
        Ok(Self {
            width: self.width,
            height: self.height,
            high_width: self.high_width,
            high_height: self.high_height,
            bounds: self.bounds,
            samples_per_point: self.samples_per_point,
            samples_per_pixel: self.samples_per_pixel,
            channels: self.channels,
            paint: [0; 3],
            paint_alpha: 1.0,
            paint_blend: BlendMode::Normal,
            ink: Vec::new(),
            blended: vec![0; self.blended.len()],
            retained_bytes,
            // All child paint is clipped to the caller and transformed BBox.
            // The parent does not need this extra Arc during final compositing;
            // q/Q restores the caller's original clip after the group ends.
            clip: self.clip.take(),
            backdrop: None,
        })
    }

    fn composite_group(&mut self, child: Self, alpha: f64, mode: BlendMode) {
        let components = self.channels + 1;
        let scale = f64::from(u16::MAX);
        for (index, sample) in child.blended.chunks_exact(components).enumerate() {
            let coverage = f64::from(sample[self.channels]);
            if coverage == 0.0 {
                continue;
            }
            let color = std::array::from_fn(|i| {
                f64::from(sample[if self.channels == 1 { 0 } else { i }]) / coverage
            });
            self.composite_blended(index, color, alpha * coverage / scale, mode);
        }
    }

    fn begin_object(
        &mut self,
        translucent: bool,
        graphics: &GraphicsState,
        stack: &[(GraphicsState, PersistentTextState)],
    ) -> Result<(), String> {
        if !translucent && graphics.blend_mode == BlendMode::Normal {
            self.end_object();
            return Ok(());
        }
        if self.backdrop.is_none() {
            let bytes = self
                .clip_words()
                .checked_mul(size_of::<u64>() + size_of::<usize>())
                .and_then(|masks| masks.checked_add(self.sample_bytes()))
                .ok_or_else(|| "vector paint memory count overflow".to_owned())?;
            check_clip_memory(self.working_bytes(), bytes, graphics, stack)?;
            self.backdrop = Some(PaintBackdrop::new(
                self.ink.len(),
                self.blended.len(),
                self.clip_words(),
            ));
        }
        if let Some(backdrop) = &mut self.backdrop {
            backdrop.begin();
        }
        Ok(())
    }

    fn end_object(&mut self) {
        if let Some(backdrop) = &mut self.backdrop {
            backdrop.active = false;
        }
    }

    fn device_point(&self, point: Point) -> Point {
        Point {
            x: (point.x - self.bounds[0]) * self.samples_per_point,
            y: (self.bounds[3] - point.y) * self.samples_per_point,
        }
    }

    fn fill(&mut self, path: &PaintPath, rule: FillRule) -> Result<(), String> {
        let contours = self.device_contours(path)?;
        visit_fill_spans(
            contours.iter().map(Vec::as_slice),
            self.high_height,
            rule,
            |row, left, right| {
                self.fill_span(row, left, right);
            },
        );
        Ok(())
    }

    fn clip_words(&self) -> usize {
        // `new` already bounded the sample count and checked host addressability.
        (self.high_width as usize * self.high_height as usize).div_ceil(64)
    }

    fn intersect_clip(&self, path: &PaintPath, rule: FillRule) -> Result<ClipMask, String> {
        let contours = self.device_contours(path)?;
        Ok(self.clip_contours(contours.iter().map(Vec::as_slice), rule, &mut Vec::new()))
    }

    fn clip_contours<'a>(
        &self,
        contours: impl Iterator<Item = &'a [Point]> + Clone,
        rule: FillRule,
        crossings: &mut Vec<(f64, i32)>,
    ) -> ClipMask {
        let mut mask = ClipMask {
            words: vec![0; self.clip_words()],
        };
        visit_fill_spans_with_crossings(
            contours,
            self.high_height,
            rule,
            crossings,
            |row, left, right| {
                if let Some((first, end)) = sample_span(left, right, self.high_width) {
                    let base = row as usize * self.high_width as usize;
                    mask.intersect_span(base + first, base + end, self.clip.as_deref());
                }
            },
        );
        mask
    }

    fn stroke(&mut self, path: &PaintPath, parameters: StrokeParameters<'_>) -> Result<(), String> {
        let StrokeParameters {
            width,
            dash,
            dash_phase,
            line_cap,
            line_join,
            miter_limit,
        } = parameters;
        if !width.is_finite() || width < 0.0 {
            return Err(format!("invalid vector stroke width {width}"));
        }
        if dash.iter().any(|value| !value.is_finite() || *value < 0.0) {
            return Err("invalid vector dash array".to_owned());
        }
        if !dash.is_empty() && dash.iter().all(|value| *value == 0.0) {
            return Err("vector dash array cannot contain only zero lengths".to_owned());
        }
        let effective_dash = !dash.is_empty();
        for contour in &path.contours {
            if contour.points.len() < 2 {
                continue;
            }
            let mut pattern = effective_dash
                .then(|| DashCursor::new(dash, dash_phase))
                .transpose()?;
            let edge_count = contour.points.len() - 1;
            for (index, edge) in contour.points.windows(2).enumerate() {
                let caps = if pattern.is_some() {
                    (line_cap, line_cap)
                } else {
                    (
                        if index == 0 && !contour.closed {
                            line_cap
                        } else {
                            LineCap::Butt
                        },
                        if index + 1 == edge_count && !contour.closed {
                            line_cap
                        } else {
                            LineCap::Butt
                        },
                    )
                };
                self.stroke_edge(edge[0], edge[1], width, pattern.as_mut(), caps)?;
            }
            if contour.closed
                && let (Some(first), Some(last)) = (contour.points.first(), contour.points.last())
            {
                let caps = if pattern.is_some() {
                    (line_cap, line_cap)
                } else {
                    (LineCap::Butt, LineCap::Butt)
                };
                self.stroke_edge(*last, *first, width, pattern.as_mut(), caps)?;
            }
            if pattern.is_none() {
                for points in contour.points.windows(3) {
                    self.draw_join(
                        points[0],
                        points[1],
                        points[2],
                        width,
                        line_join,
                        miter_limit,
                    )?;
                }
                if contour.closed && contour.points.len() >= 3 {
                    let last = contour.points.len() - 1;
                    self.draw_join(
                        contour.points[last - 1],
                        contour.points[last],
                        contour.points[0],
                        width,
                        line_join,
                        miter_limit,
                    )?;
                    self.draw_join(
                        contour.points[last],
                        contour.points[0],
                        contour.points[1],
                        width,
                        line_join,
                        miter_limit,
                    )?;
                }
            }
        }
        Ok(())
    }

    fn stroke_edge(
        &mut self,
        start: Point,
        end: Point,
        width: f64,
        mut dash: Option<&mut DashCursor<'_>>,
        caps: (LineCap, LineCap),
    ) -> Result<(), String> {
        let length = (end.x - start.x).hypot(end.y - start.y);
        if length <= f64::EPSILON {
            return Ok(());
        }
        if let Some(cursor) = dash.as_mut() {
            let mut consumed = 0.0;
            while consumed < length {
                let take = cursor.remaining.min(length - consumed);
                if take <= f64::EPSILON {
                    cursor.advance_slot();
                    continue;
                }
                if cursor.ink {
                    let left = start.lerp(end, consumed / length);
                    let right = start.lerp(end, (consumed + take) / length);
                    self.draw_solid_segment(left, right, width, caps)?;
                }
                consumed += take;
                cursor.remaining -= take;
                if cursor.remaining <= f64::EPSILON {
                    cursor.advance_slot();
                }
            }
        } else {
            self.draw_solid_segment(start, end, width, caps)?;
        }
        Ok(())
    }

    fn draw_solid_segment(
        &mut self,
        start: Point,
        end: Point,
        width: f64,
        caps: (LineCap, LineCap),
    ) -> Result<(), String> {
        let mut start = self.device_point(start);
        let mut end = self.device_point(end);
        // A legal subpixel hairline must still contribute coverage. At the
        // fixed 4x grid, a radius below half a sample can fall exactly between
        // sample centers and disappear; the half-sample floor is the bounded
        // coverage analogue of PDF hairline painting.
        let radius = if width == 0.0 {
            f64::from(self.samples_per_pixel) * 0.5
        } else {
            (width * self.samples_per_point * 0.5).max(0.5)
        };
        let segment_dx = end.x - start.x;
        let segment_dy = end.y - start.y;
        let segment_length = segment_dx.hypot(segment_dy);
        if segment_length <= f64::EPSILON {
            return Ok(());
        }
        let unit_x = segment_dx / segment_length;
        let unit_y = segment_dy / segment_length;
        if caps.0 == LineCap::Square {
            start.x -= unit_x * radius;
            start.y -= unit_y * radius;
        }
        if caps.1 == LineCap::Square {
            end.x += unit_x * radius;
            end.y += unit_y * radius;
        }
        let min_x = ((start.x.min(end.x) - radius).floor() as i64).max(0);
        let max_x = ((start.x.max(end.x) + radius).ceil() as i64)
            .min(i64::from(self.high_width).saturating_sub(1));
        let min_y = ((start.y.min(end.y) - radius).floor() as i64).max(0);
        let max_y = ((start.y.max(end.y) + radius).ceil() as i64)
            .min(i64::from(self.high_height).saturating_sub(1));
        if min_x > max_x || min_y > max_y {
            return Ok(());
        }
        let dx = end.x - start.x;
        let dy = end.y - start.y;
        let denom = dx * dx + dy * dy;
        for y in min_y..=max_y {
            for x in min_x..=max_x {
                let px = x as f64 + 0.5;
                let py = y as f64 + 0.5;
                let raw_t = if denom <= f64::EPSILON {
                    0.0
                } else {
                    ((px - start.x) * dx + (py - start.y) * dy) / denom
                };
                if (raw_t < 0.0 && caps.0 != LineCap::Round)
                    || (raw_t > 1.0 && caps.1 != LineCap::Round)
                {
                    continue;
                }
                let t = raw_t.clamp(0.0, 1.0);
                let nearest_x = start.x + t * dx;
                let nearest_y = start.y + t * dy;
                if (px - nearest_x).hypot(py - nearest_y) <= radius {
                    self.mark(x as u32, y as u32)?;
                }
            }
        }
        Ok(())
    }

    fn draw_join(
        &mut self,
        previous: Point,
        vertex: Point,
        next: Point,
        width: f64,
        join: LineJoin,
        miter_limit: f64,
    ) -> Result<(), String> {
        let previous_dx = vertex.x - previous.x;
        let previous_dy = vertex.y - previous.y;
        let next_dx = next.x - vertex.x;
        let next_dy = next.y - vertex.y;
        let previous_length = previous_dx.hypot(previous_dy);
        let next_length = next_dx.hypot(next_dy);
        if previous_length <= f64::EPSILON || next_length <= f64::EPSILON {
            return Ok(());
        }
        let previous_direction = Point {
            x: previous_dx / previous_length,
            y: previous_dy / previous_length,
        };
        let next_direction = Point {
            x: next_dx / next_length,
            y: next_dy / next_length,
        };
        let cross =
            previous_direction.x * next_direction.y - previous_direction.y * next_direction.x;
        if cross.abs() <= f64::EPSILON {
            return Ok(());
        }
        let radius = width * 0.5;
        if join == LineJoin::Round {
            return self.draw_page_disk(vertex, radius);
        }
        let side = if cross > 0.0 { -1.0 } else { 1.0 };
        let previous_outer = Point {
            x: vertex.x - previous_direction.y * radius * side,
            y: vertex.y + previous_direction.x * radius * side,
        };
        let next_outer = Point {
            x: vertex.x - next_direction.y * radius * side,
            y: vertex.y + next_direction.x * radius * side,
        };
        let mut contour = vec![vertex, previous_outer];
        if join == LineJoin::Miter {
            let delta = Point {
                x: next_outer.x - previous_outer.x,
                y: next_outer.y - previous_outer.y,
            };
            let t = (delta.x * next_direction.y - delta.y * next_direction.x) / cross;
            let intersection = Point {
                x: previous_outer.x + previous_direction.x * t,
                y: previous_outer.y + previous_direction.y * t,
            };
            if (intersection.x - vertex.x).hypot(intersection.y - vertex.y) <= radius * miter_limit
            {
                contour.push(intersection);
            }
        }
        contour.push(next_outer);
        self.fill(
            &PaintPath {
                contours: vec![Contour {
                    points: contour,
                    closed: true,
                }],
                segment_count: 0,
            },
            FillRule::NonZero,
        )
    }

    fn draw_page_disk(&mut self, center: Point, radius: f64) -> Result<(), String> {
        let center = self.device_point(center);
        let radius = (radius * self.samples_per_point).max(0.5);
        let min_x = ((center.x - radius).floor() as i64).max(0);
        let max_x =
            ((center.x + radius).ceil() as i64).min(i64::from(self.high_width).saturating_sub(1));
        let min_y = ((center.y - radius).floor() as i64).max(0);
        let max_y =
            ((center.y + radius).ceil() as i64).min(i64::from(self.high_height).saturating_sub(1));
        for y in min_y..=max_y {
            for x in min_x..=max_x {
                let dx = x as f64 + 0.5 - center.x;
                let dy = y as f64 + 0.5 - center.y;
                if dx.hypot(dy) <= radius {
                    self.mark(x as u32, y as u32)?;
                }
            }
        }
        Ok(())
    }

    fn device_contours(&self, path: &PaintPath) -> Result<Vec<Vec<Point>>, String> {
        path.contours
            .iter()
            .map(|contour| {
                contour
                    .points
                    .iter()
                    .map(|point| {
                        let device = self.device_point(*point);
                        if !device.x.is_finite() || !device.y.is_finite() {
                            return Err("vector path transformed to a non-finite point".to_owned());
                        }
                        Ok(device)
                    })
                    .collect()
            })
            .collect()
    }

    fn fill_span(&mut self, row: u32, left: f64, right: f64) {
        if let Some((first, end)) = sample_span(left, right, self.high_width) {
            for x in first..end {
                let _ = self.mark(x as u32, row);
            }
        }
    }

    fn mark(&mut self, x: u32, y: u32) -> Result<(), String> {
        if x >= self.high_width || y >= self.high_height {
            return Ok(());
        }
        let index = u64::from(y)
            .checked_mul(u64::from(self.high_width))
            .and_then(|base| base.checked_add(u64::from(x)))
            .and_then(|value| usize::try_from(value).ok())
            .ok_or_else(|| "vector working-buffer index overflow".to_owned())?;
        if self.clip.as_ref().is_some_and(|mask| !mask.contains(index)) {
            return Ok(());
        }
        if !self.blended.is_empty() {
            self.composite_blended(
                index,
                self.paint.map(|c| f64::from(c) / 255.0),
                self.paint_alpha,
                self.paint_blend,
            );
            return Ok(());
        }
        let offset = index * self.channels;
        let backdrop = self.backdrop.as_mut().filter(|backdrop| backdrop.active);
        let original = backdrop.map(|backdrop| {
            backdrop.capture(index, offset, &self.ink[offset..offset + self.channels])
        });
        for (channel, sample) in self.ink[offset..offset + self.channels]
            .iter_mut()
            .enumerate()
        {
            let source = 255 - self.paint[channel];
            let background = original.map_or(*sample, |samples| samples[channel]);
            *sample = if self.paint_alpha == 1.0 {
                source
            } else if self.paint_alpha == 0.0 {
                background
            } else {
                255 - (f64::from(self.paint[channel]) * self.paint_alpha
                    + f64::from(255 - background) * (1.0 - self.paint_alpha))
                    .round() as u8
            };
        }
        Ok(())
    }

    fn composite_blended(&mut self, index: usize, source: [f64; 3], alpha: f64, mode: BlendMode) {
        let components = self.channels + 1;
        let offset = index * components;
        let current = &mut self.blended[offset..offset + components];
        let original = self
            .backdrop
            .as_mut()
            .filter(|backdrop| backdrop.active)
            .map(|backdrop| backdrop.capture_blended(index, offset, current));
        let result = blend::composite(original.unwrap_or(current), source, alpha, mode);
        current.copy_from_slice(&result[..components]);
    }

    fn finish(mut self) -> Result<DynamicImage, String> {
        self.backdrop = None;
        self.clip = None;
        let channels = self.channels;
        let factor = self.samples_per_pixel;
        let output = if !self.blended.is_empty() {
            let components = channels + 1;
            let denominator = u64::from(u16::MAX) * u64::from(factor * factor);
            let mut output =
                Vec::with_capacity(self.width as usize * self.height as usize * channels);
            for y in 0..self.height {
                for x in 0..self.width {
                    let mut sums = [0_u64; 3];
                    for sy in 0..factor {
                        let row = (y * factor + sy) as usize * self.high_width as usize;
                        let start = (row + (x * factor) as usize) * components;
                        let end = start + factor as usize * components;
                        for sample in self.blended[start..end].chunks_exact(components) {
                            let white = u64::from(u16::MAX - sample[channels]);
                            for (sum, &color) in sums.iter_mut().zip(&sample[..channels]) {
                                *sum += u64::from(color) + white;
                            }
                        }
                    }
                    for sum in &sums[..channels] {
                        output.push(((sum * 255 + denominator / 2) / denominator) as u8);
                    }
                }
            }
            output
        } else if factor == 1 {
            for byte in &mut self.ink {
                *byte = 255 - *byte;
            }
            self.ink
        } else {
            let samples = factor * factor;
            let mut output =
                Vec::with_capacity(self.width as usize * self.height as usize * channels);
            for y in 0..self.height {
                for x in 0..self.width {
                    let mut ink = [0_u32; 3];
                    for sy in 0..factor {
                        // Dimensions and byte count were checked before allocation.
                        let row = (y * factor + sy) as usize * self.high_width as usize;
                        let start = (row + (x * factor) as usize) * channels;
                        let end = start + factor as usize * channels;
                        for pixel in self.ink[start..end].chunks_exact(channels) {
                            for (sum, &value) in ink.iter_mut().zip(pixel) {
                                *sum += u32::from(value);
                            }
                        }
                    }
                    for sum in &ink[..channels] {
                        output.push((255 - (sum + samples / 2) / samples) as u8);
                    }
                }
            }
            output
        };
        if channels == 1 {
            GrayImage::from_raw(self.width, self.height, output).map(DynamicImage::ImageLuma8)
        } else {
            RgbImage::from_raw(self.width, self.height, output).map(DynamicImage::ImageRgb8)
        }
        .ok_or_else(|| "invalid vector raster dimensions".to_owned())
    }
}

/// Shared scan conversion keeps clipping and paint coverage identical, including
/// implicit closing edges and the half-open sample convention at path borders.
fn visit_fill_spans<'a>(
    contours: impl Iterator<Item = &'a [Point]> + Clone,
    height: u32,
    rule: FillRule,
    span: impl FnMut(u32, f64, f64),
) {
    visit_fill_spans_with_crossings(contours, height, rule, &mut Vec::new(), span);
}

fn visit_fill_spans_with_crossings<'a>(
    contours: impl Iterator<Item = &'a [Point]> + Clone,
    height: u32,
    rule: FillRule,
    crossings: &mut Vec<(f64, i32)>,
    mut span: impl FnMut(u32, f64, f64),
) {
    let Some((first_row, last_row)) = contour_row_bounds(contours.clone(), height) else {
        return;
    };
    for row in first_row..=last_row {
        crossings.clear();
        let sample_y = f64::from(row) + 0.5;
        for contour in contours.clone() {
            if contour.len() < 2 {
                continue;
            }
            for edge in contour.windows(2) {
                add_crossing(crossings, edge[0], edge[1], sample_y);
            }
            if let (Some(first), Some(last)) = (contour.first(), contour.last()) {
                add_crossing(crossings, *last, *first, sample_y);
            }
        }
        crossings.sort_by(|left, right| left.0.total_cmp(&right.0));
        match rule {
            FillRule::EvenOdd => {
                let (pairs, _) = crossings.as_chunks::<2>();
                for pair in pairs {
                    span(row, pair[0].0, pair[1].0);
                }
            }
            FillRule::NonZero => {
                let mut winding = 0i32;
                let mut start = None;
                for (x, delta) in crossings.iter() {
                    let was_inside = winding != 0;
                    winding += *delta;
                    let is_inside = winding != 0;
                    if !was_inside && is_inside {
                        start = Some(*x);
                    } else if was_inside
                        && !is_inside
                        && let Some(left) = start.take()
                    {
                        span(row, left, *x);
                    }
                }
            }
        }
    }
}

fn sample_span(left: f64, right: f64, width: u32) -> Option<(usize, usize)> {
    if !left.is_finite() || !right.is_finite() || right <= left {
        return None;
    }
    let first = (left - 0.5).ceil().clamp(0.0, f64::from(width)) as usize;
    let end = (right - 0.5).ceil().clamp(0.0, f64::from(width)) as usize;
    (first < end).then_some((first, end))
}

/// Count distinct *live* masks, including the temporary replacement. Repeated
/// save/restore shares coverage without charging it twice; successive clipping
/// in a long document does not retain masks that are no longer referenced.
fn check_clip_memory(
    ink_bytes: usize,
    new_mask_bytes: usize,
    graphics: &GraphicsState,
    stack: &[(GraphicsState, PersistentTextState)],
) -> Result<usize, String> {
    let mut masks: Vec<&Arc<ClipMask>> = Vec::new();
    let mut bytes = (ink_bytes as u64)
        .checked_add(new_mask_bytes as u64)
        .ok_or_else(|| "vector clipping memory count overflow".to_owned())?;
    for state in std::iter::once(graphics).chain(stack.iter().map(|(state, _)| state)) {
        if let Some(mask) = &state.clip
            && !masks.iter().any(|saved| Arc::ptr_eq(saved, mask))
        {
            bytes = bytes
                .checked_add((mask.words.len() as u64) * 8)
                .ok_or_else(|| "vector clipping memory count overflow".to_owned())?;
            masks.push(mask);
        }
    }
    if bytes > MAX_VECTOR_WORKING_BYTES {
        return Err(format!(
            "vector page, paint backdrop and clipping masks need {bytes} supersampled bytes, exceeding the {MAX_VECTOR_WORKING_BYTES}-byte limit"
        ));
    }
    Ok(bytes as usize)
}

fn finish_path(
    raster: &mut SupersampledRaster,
    graphics: &mut GraphicsState,
    stack: &[(GraphicsState, PersistentTextState)],
    path: &mut PaintPath,
    pending_clip: &mut Option<FillRule>,
) -> Result<(), String> {
    // PDF Reference §4.4.3: W/W* intersects the clip only AFTER the path-ending
    // operator paints. `n` ends the path without painting. The pending path is
    // not part of the saved graphics state; the resulting clip is.
    if let Some(rule) = pending_clip.take() {
        check_clip_memory(
            raster.working_bytes(),
            raster.clip_words() * 8,
            graphics,
            stack,
        )?;
        let clip = Arc::new(raster.intersect_clip(path, rule)?);
        raster.clip = Some(Arc::clone(&clip));
        graphics.clip = Some(clip);
    }
    raster.end_object();
    *path = PaintPath::default();
    Ok(())
}

struct DashCursor<'a> {
    pattern: &'a [f64],
    index: usize,
    remaining: f64,
    ink: bool,
}

impl<'a> DashCursor<'a> {
    fn new(pattern: &'a [f64], phase: f64) -> Result<Self, String> {
        if pattern.is_empty() {
            return Err("internal empty dash cursor".to_owned());
        }
        let period: f64 = pattern.iter().sum();
        if !period.is_finite() || period <= 0.0 || !phase.is_finite() {
            return Err("invalid vector dash period or phase".to_owned());
        }
        let mut cursor = Self {
            pattern,
            index: 0,
            remaining: pattern[0],
            ink: true,
        };
        let mut skip = phase.rem_euclid(period);
        while skip > 0.0 {
            if cursor.remaining <= f64::EPSILON {
                cursor.advance_slot();
                continue;
            }
            let take = skip.min(cursor.remaining);
            skip -= take;
            cursor.remaining -= take;
            if cursor.remaining <= f64::EPSILON {
                cursor.advance_slot();
            }
        }
        Ok(cursor)
    }

    fn advance_slot(&mut self) {
        self.index = (self.index + 1) % self.pattern.len();
        self.remaining = self.pattern[self.index];
        self.ink = self.index.is_multiple_of(2);
    }
}

fn ceil_dimension(value: f64, name: &str) -> Result<u32, String> {
    if !value.is_finite() || value <= 0.0 || value > f64::from(u32::MAX) {
        return Err(format!("invalid vector page {name} {value}"));
    }
    Ok(value.ceil() as u32)
}

fn add_crossing(crossings: &mut Vec<(f64, i32)>, start: Point, end: Point, y: f64) {
    if (start.y <= y && end.y > y) || (end.y <= y && start.y > y) {
        let t = (y - start.y) / (end.y - start.y);
        let x = start.x + t * (end.x - start.x);
        crossings.push((x, if end.y > start.y { 1 } else { -1 }));
    }
}

fn contour_row_bounds<'a>(
    contours: impl Iterator<Item = &'a [Point]>,
    height: u32,
) -> Option<(u32, u32)> {
    let mut minimum = f64::INFINITY;
    let mut maximum = f64::NEG_INFINITY;
    for point in contours.flatten() {
        minimum = minimum.min(point.y);
        maximum = maximum.max(point.y);
    }
    if !minimum.is_finite() || !maximum.is_finite() || maximum < 0.0 || minimum >= f64::from(height)
    {
        return None;
    }
    let first = (minimum.floor() as i64).max(0) as u32;
    let last = (maximum.ceil() as i64)
        .min(i64::from(height).saturating_sub(1))
        .max(0) as u32;
    (first <= last).then_some((first, last))
}

struct GlyphOutline<'a> {
    path: &'a mut PaintPath,
    matrix: Matrix,
    failure: Option<String>,
}

impl GlyphOutline<'_> {
    fn map(&self, x: f32, y: f32) -> Point {
        self.matrix.point(Point {
            x: f64::from(x),
            y: f64::from(y),
        })
    }

    fn record(&mut self, result: Result<(), String>) {
        if self.failure.is_none()
            && let Err(error) = result
        {
            self.failure = Some(error);
        }
    }
}

impl OutlineBuilder for GlyphOutline<'_> {
    fn move_to(&mut self, x: f32, y: f32) {
        let point = self.map(x, y);
        let result = self.path.move_to(point);
        self.record(result);
    }

    fn line_to(&mut self, x: f32, y: f32) {
        let point = self.map(x, y);
        let result = self.path.line_to(point);
        self.record(result);
    }

    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        let control = self.map(x1, y1);
        let end = self.map(x, y);
        let result = self.path.quadratic_to(control, end);
        self.record(result);
    }

    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        let control_1 = self.map(x1, y1);
        let control_2 = self.map(x2, y2);
        let end = self.map(x, y);
        let result = self.path.cubic_to(control_1, control_2, end);
        self.record(result);
    }

    fn close(&mut self) {
        let result = self.path.close();
        self.record(result);
    }
}

/// Validate page-wide painting requirements and annotation visibility/state.
/// Supported normal appearances are composed by the Form expander.
pub(super) fn check_page(doc: &Document, page: &Dictionary) -> anyhow::Result<()> {
    use anyhow::{Context, ensure};
    if page.has(b"UserUnit") {
        ensure!(
            page.get_deref(b"UserUnit", doc)?.as_float()? == 1.0,
            "non-default UserUnit is unsupported for vector pages"
        );
    }
    if page.has(b"Group") {
        let group = page
            .get_deref(b"Group", doc)
            .and_then(Object::as_dict)
            .context("vector page /Group must be a dictionary")?;
        ensure!(
            group.has(b"S"),
            "vector page /Group requires /S /Transparency"
        );
        for (key, value) in group {
            let value = doc
                .dereference(value)
                .with_context(|| {
                    format!(
                        "vector page /Group /{} cannot be resolved",
                        String::from_utf8_lossy(key)
                    )
                })?
                .1;
            let supported = match key.as_slice() {
                b"Type" => value.as_name().ok() == Some(b"Group".as_slice()),
                b"S" => value.as_name().ok() == Some(b"Transparency".as_slice()),
                b"CS" => value.as_name().ok() == Some(b"DeviceRGB".as_slice()),
                b"K" => value.as_bool().ok() == Some(false),
                // A page placed directly on the output medium is effectively
                // isolated; its I flag is ignored (ISO 32000-1, Table 147).
                b"I" => value.as_bool().is_ok(),
                _ => false,
            };
            ensure!(
                supported,
                "vector page /Group /{} has unsupported transparency semantics",
                String::from_utf8_lossy(key)
            );
        }
    }
    super::annotations::appearances(doc, page)?;
    Ok(())
}

/// Render the exact vector/text content dialect emitted by MTDT's score-PDF
/// writer. The caller owns bounded content decoding and page rotation.
pub(super) fn render_page(
    doc: &Document,
    page_id: ObjectId,
    content: &Content<Vec<Operation>>,
    bounds: [f64; 4],
    resolution: Resolution,
) -> Result<DynamicImage, String> {
    let expanded = forms::expand(doc, page_id, &content.operations)?;
    let operations = expanded
        .operations
        .as_deref()
        .unwrap_or(&content.operations);
    let blending = content_uses_blending(doc, page_id, operations, &expanded.states)?
        || !expanded.groups.is_empty();
    let mut function_nodes = 0;
    let shadings = expanded
        .shadings
        .iter()
        .enumerate()
        .map(|(index, source)| {
            source
                .load(doc, &mut function_nodes)
                .map_err(|error| format!("shading resource {index}: {error:#}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    // Expansion validates painting in each Form's current resource scope,
    // including inherited colours. Do not apply the page's defaults again.
    let color_resources = if expanded.operations.is_none() {
        page_resources(doc, page_id)?
    } else {
        None
    };
    // Keep monochrome documents at one byte per supersample. Only device
    // spaces are admitted, so component count suffices for this allocation
    // preflight. Actual interpretation below still checks the selected space.
    let color = !expanded.images.is_empty()
        || shadings.iter().any(shading::Shading::is_color)
        || operations.iter().any(|op| {
            let operator = match op.operator.as_str() {
                "sc" | "SC" | "scn" | "SCN" => match op.operands.len() {
                    3 => "rg",
                    4 => "k",
                    _ => return false,
                },
                "rg" | "RG" | "k" | "K" => op.operator.as_str(),
                _ => return false,
            };
            device_color(operator, &op.operands).is_ok_and(|[r, g, b]| r != g || g != b)
        });
    let mut raster = if blending {
        SupersampledRaster::new_with_blending(bounds, color, resolution, true)?
    } else {
        SupersampledRaster::new(bounds, color, resolution)?
    };
    let mut graphics = GraphicsState::default();
    let mut stack = Vec::<(GraphicsState, PersistentTextState)>::new();
    let mut path = PaintPath::default();
    let mut pending_clip = None;
    let mut text = TextState::default();
    let mut text_clip = TextClip::default();
    let mut in_text = false;
    let mut marked_content_depth = 0usize;
    let mut text_marked_depth = 0usize;
    let mut fonts = BTreeMap::<Vec<u8>, EmbeddedFont>::new();
    let mut budget = RenderBudget::default();
    let mut image_budget = image_paint::ImageBudget::default();
    let mut group_boundaries = expanded.groups.iter().peekable();
    let mut groups = Vec::<(SupersampledRaster, f64, BlendMode)>::new();

    for (operation_index, operation) in operations.iter().enumerate() {
        while let Some((_, boundary)) =
            group_boundaries.next_if(|(index, _)| *index == operation_index)
        {
            match boundary {
                forms::GroupBoundary::Begin => {
                    let child = raster.isolated_layer(&graphics, &stack, &mut budget)?;
                    groups.push((
                        std::mem::replace(&mut raster, child),
                        graphics.fill_alpha,
                        graphics.blend_mode,
                    ));
                    // ISO 32000-1, Table 52 and 11.6.6: these parameters
                    // apply once to the group's result, not to each child.
                    graphics.fill_alpha = 1.0;
                    graphics.stroke_alpha = 1.0;
                    graphics.blend_mode = BlendMode::Normal;
                }
                forms::GroupBoundary::End => {
                    let (mut parent, alpha, mode) =
                        groups.pop().ok_or("unbalanced transparency group end")?;
                    parent.composite_group(raster, alpha, mode);
                    raster = parent;
                }
            }
        }
        if pending_clip.is_some()
            && !matches!(
                operation.operator.as_str(),
                "S" | "s" | "f" | "F" | "f*" | "B" | "B*" | "b" | "b*" | "n"
            )
        {
            return Err(format!(
                "vector content operation {operation_index} ({}) must end the path after W/W*",
                operation.operator
            ));
        }
        validate_operator_context(&operation.operator, in_text).map_err(|error| {
            format!(
                "vector content operation {} ({}) failed: {error}",
                operation_index, operation.operator
            )
        })?;
        let prior_segments = path.segment_count;
        let prior_contours = path.contours.len();
        let result = (|| -> Result<(), String> {
            if expanded.operations.is_none() {
                check_paint_color_spaces(
                    doc,
                    color_resources,
                    operation,
                    graphics.fill_space,
                    graphics.stroke_space,
                    graphics.text_paint,
                )?;
            }
            match operation.operator.as_str() {
                "q" => {
                    require_no_operands(&operation.operands, "q")?;
                    if stack.len() >= 64 {
                        Err("vector graphics-state stack exceeds 64 entries".to_owned())
                    } else {
                        stack.push((graphics.clone(), text.persistent()));
                        Ok(())
                    }
                }
                "Q" => {
                    require_no_operands(&operation.operands, "Q")?;
                    let (saved_graphics, saved_text) = stack
                        .pop()
                        .ok_or_else(|| "unbalanced vector graphics-state restore (Q)".to_owned())?;
                    graphics = saved_graphics;
                    raster.clip = graphics.clip.clone();
                    text.restore_persistent(saved_text);
                    Ok(())
                }
                "cm" => {
                    let matrix = matrix_operands(&operation.operands)?;
                    graphics.ctm = graphics.ctm.concat(matrix);
                    if !graphics.ctm.is_finite() {
                        Err("vector CTM became non-finite".to_owned())
                    } else {
                        Ok(())
                    }
                }
                "w" => {
                    graphics.line_width = one_number(&operation.operands, "w")?;
                    if graphics.line_width < 0.0 {
                        Err(format!("invalid vector line width {}", graphics.line_width))
                    } else {
                        Ok(())
                    }
                }
                "J" => {
                    graphics.line_cap = line_cap_operand(&operation.operands)?;
                    Ok(())
                }
                "j" => {
                    graphics.line_join = line_join_operand(&operation.operands)?;
                    Ok(())
                }
                "M" => {
                    graphics.miter_limit = miter_limit_operand(&operation.operands)?;
                    Ok(())
                }
                "d" => {
                    let (dash, phase) = dash_operands(&operation.operands)?;
                    graphics.dash = dash;
                    graphics.dash_phase = phase;
                    Ok(())
                }
                "m" => path.move_to(
                    graphics
                        .ctm
                        .point(point_operands(&operation.operands, "m")?),
                ),
                "l" => path.line_to(
                    graphics
                        .ctm
                        .point(point_operands(&operation.operands, "l")?),
                ),
                "c" => {
                    let points = cubic_operands(&operation.operands)?;
                    path.cubic_to(
                        graphics.ctm.point(points[0]),
                        graphics.ctm.point(points[1]),
                        graphics.ctm.point(points[2]),
                    )
                }
                "v" | "y" => {
                    if operation.operands.len() != 4 {
                        return Err(format!(
                            "{} expects four numeric operands",
                            operation.operator
                        ));
                    }
                    let first = graphics.ctm.point(point_operands(
                        &operation.operands[..2],
                        &operation.operator,
                    )?);
                    let end = graphics.ctm.point(point_operands(
                        &operation.operands[2..],
                        &operation.operator,
                    )?);
                    let (c1, c2) = if operation.operator == "v" {
                        (path.current_point()?, first)
                    } else {
                        (first, end)
                    };
                    path.cubic_to(c1, c2, end)
                }
                "re" => append_rectangle(&mut path, graphics.ctm, &operation.operands),
                "h" => {
                    require_no_operands(&operation.operands, "h")?;
                    path.close()
                }
                "W" | "W*" => {
                    require_no_operands(&operation.operands, &operation.operator)?;
                    pending_clip = Some(if operation.operator == "W*" {
                        FillRule::EvenOdd
                    } else {
                        FillRule::NonZero
                    });
                    Ok(())
                }
                "S" => {
                    require_no_operands(&operation.operands, "S")?;
                    raster.begin_object(graphics.stroke_alpha < 1.0, &graphics, &stack)?;
                    stroke_current_path(&mut raster, &path, &graphics)?;
                    finish_path(
                        &mut raster,
                        &mut graphics,
                        &stack,
                        &mut path,
                        &mut pending_clip,
                    )
                }
                "s" => {
                    require_no_operands(&operation.operands, "s")?;
                    path.close()?;
                    raster.begin_object(graphics.stroke_alpha < 1.0, &graphics, &stack)?;
                    stroke_current_path(&mut raster, &path, &graphics)?;
                    finish_path(
                        &mut raster,
                        &mut graphics,
                        &stack,
                        &mut path,
                        &mut pending_clip,
                    )
                }
                "f" | "F" | "f*" | "B" | "B*" | "b" | "b*" => {
                    let op = operation.operator.as_str();
                    require_no_operands(&operation.operands, op)?;
                    if op.starts_with('b') {
                        path.close()?;
                    }
                    let rule = if op.ends_with('*') {
                        FillRule::EvenOdd
                    } else {
                        FillRule::NonZero
                    };
                    raster.begin_object(
                        graphics.fill_alpha < 1.0
                            || (op.starts_with(['B', 'b']) && graphics.stroke_alpha < 1.0),
                        &graphics,
                        &stack,
                    )?;
                    raster.paint = graphics.fill;
                    raster.paint_alpha = graphics.fill_alpha;
                    raster.paint_blend = graphics.blend_mode;
                    raster.fill(&path, rule)?;
                    if op.starts_with(['B', 'b']) {
                        stroke_current_path(&mut raster, &path, &graphics)?;
                    }
                    finish_path(
                        &mut raster,
                        &mut graphics,
                        &stack,
                        &mut path,
                        &mut pending_clip,
                    )
                }
                "n" => {
                    require_no_operands(&operation.operands, "n")?;
                    finish_path(
                        &mut raster,
                        &mut graphics,
                        &stack,
                        &mut path,
                        &mut pending_clip,
                    )
                }
                "BT" => {
                    require_no_operands(&operation.operands, "BT")?;
                    text_marked_depth = marked_content_depth;
                    // Alpha and blend mode can change between glyphs. Capture the original
                    // backdrop from the first glyph, even if it is opaque,
                    // whenever this text object will use transparency.
                    let translucent = graphics.fill_alpha < 1.0
                        || graphics.stroke_alpha < 1.0
                        || operations[operation_index + 1..]
                            .iter()
                            .take_while(|op| op.operator != "ET")
                            .any(|op| {
                                if op.operator != "gs" {
                                    return false;
                                }
                                let [Object::Name(name)] = op.operands.as_slice() else {
                                    return false;
                                };
                                let state = expanded
                                    .states
                                    .get(name)
                                    .copied()
                                    .or_else(|| page_ext_gstate(doc, page_id, name).ok());
                                state.is_some_and(|state| {
                                    state.get(b"BM").ok().is_some_and(|value| {
                                        BlendMode::parse(doc, value)
                                            .is_ok_and(|mode| mode != BlendMode::Normal)
                                    }) || [b"ca".as_slice(), b"CA".as_slice()].iter().any(|key| {
                                        state.get(key).ok().is_some_and(|value| {
                                            doc.dereference(value)
                                                .ok()
                                                .and_then(|(_, value)| number(value).ok())
                                                != Some(1.0)
                                        })
                                    })
                                })
                            });
                    raster.begin_object(translucent, &graphics, &stack)?;
                    text_clip = TextClip::begin(&raster, &graphics, &stack)?;
                    in_text = true;
                    text.begin_object();
                    Ok(())
                }
                "ET" => {
                    require_no_operands(&operation.operands, "ET")?;
                    if marked_content_depth != text_marked_depth {
                        return Err(
                            "ET closes a text object with unterminated marked content".to_owned()
                        );
                    }
                    text_clip.finish(&mut raster, &mut graphics)?;
                    in_text = false;
                    raster.end_object();
                    Ok(())
                }
                "BMC" => {
                    validate_marked_content_begin(&operation.operands, "BMC")?;
                    if marked_content_depth >= 64 {
                        Err("marked-content nesting exceeds 64 entries".to_owned())
                    } else {
                        marked_content_depth += 1;
                        Ok(())
                    }
                }
                "BDC" => {
                    validate_marked_content_begin(&operation.operands, "BDC")?;
                    if marked_content_depth >= 64 {
                        Err("marked-content nesting exceeds 64 entries".to_owned())
                    } else {
                        marked_content_depth += 1;
                        Ok(())
                    }
                }
                "EMC" => {
                    require_no_operands(&operation.operands, "EMC")?;
                    if in_text
                        && marked_content_depth > 0
                        && marked_content_depth == text_marked_depth
                    {
                        return Err("EMC crosses a text-object boundary".to_owned());
                    }
                    marked_content_depth = marked_content_depth
                        .checked_sub(1)
                        .ok_or_else(|| "EMC has no matching BMC/BDC".to_owned())?;
                    Ok(())
                }
                "Tf" => set_text_font(&mut text, &operation.operands),
                "Tm" => {
                    let matrix = matrix_operands(&operation.operands)?;
                    text.matrix = matrix;
                    text.line_matrix = matrix;
                    Ok(())
                }
                "Td" | "TD" => {
                    let offset = point_operands(&operation.operands, &operation.operator)?;
                    if operation.operator == "TD" {
                        text.leading = -offset.y;
                    }
                    translate_text_matrix(&mut text, offset)
                }
                "T*" => {
                    require_no_operands(&operation.operands, "T*")?;
                    next_text_line(&mut text)
                }
                "Tc" => {
                    text.layout.char_spacing = one_number(&operation.operands, "Tc")?;
                    Ok(())
                }
                "Tw" => {
                    text.layout.word_spacing = one_number(&operation.operands, "Tw")?;
                    Ok(())
                }
                "Tz" => {
                    text.layout.scale = one_number(&operation.operands, "Tz")? / 100.0;
                    Ok(())
                }
                "Ts" => {
                    text.layout.rise = one_number(&operation.operands, "Ts")?;
                    Ok(())
                }
                "Tr" => {
                    let paint = TextPaint::from_operands(&operation.operands)?;
                    if in_text {
                        if text_clip.active && !paint.clips() {
                            return Err(
                                "text clipping mode cannot change to a non-clipping mode before ET"
                                    .to_owned(),
                            );
                        }
                        text_clip.active |= paint.clips();
                    }
                    graphics.text_paint = paint;
                    Ok(())
                }
                "TL" => set_text_leading(&mut text, &operation.operands),
                "TJ" | "Tj" | "'" | "\"" => {
                    let mut context = TextRenderContext {
                        scoped_fonts: &expanded.fonts,
                        graphics: &graphics,
                        text: &mut text,
                        raster: &mut raster,
                        budget: &mut budget,
                        clip: &mut text_clip,
                    };
                    match operation.operator.as_str() {
                        "TJ" => {
                            render_tj(doc, page_id, &operation.operands, &mut fonts, &mut context)
                        }
                        "Tj" => render_tj_string(
                            doc,
                            page_id,
                            &operation.operands,
                            &mut fonts,
                            &mut context,
                        ),
                        "'" => render_next_line_string(
                            doc,
                            page_id,
                            &operation.operands,
                            &mut fonts,
                            &mut context,
                        ),
                        "\"" => {
                            let [word, character, string] = operation.operands.as_slice() else {
                                return Err("double quote expects word spacing, character spacing and a string".to_owned());
                            };
                            context.text.layout.word_spacing =
                                one_number(std::slice::from_ref(word), "Tw")?;
                            context.text.layout.char_spacing =
                                one_number(std::slice::from_ref(character), "Tc")?;
                            render_next_line_string(
                                doc,
                                page_id,
                                std::slice::from_ref(string),
                                &mut fonts,
                                &mut context,
                            )
                        }
                        _ => unreachable!("outer match restricts text-show operators"),
                    }
                }
                "Do" => {
                    let [Object::Integer(index)] = operation.operands.as_slice() else {
                        return Err("unresolved image XObject".to_owned());
                    };
                    let source = expanded
                        .images
                        .get(*index as usize)
                        .ok_or("invalid image binding")?;
                    if source
                        .stream
                        .dict
                        .get_deref(b"ImageMask", doc)
                        .and_then(Object::as_bool)
                        .ok()
                        == Some(true)
                    {
                        graphics
                            .fill_space
                            .check_resource_default(doc, source.resources)?;
                    }
                    image_budget.paint(&mut raster, &graphics, doc, *source)
                }
                "sh" => {
                    let [Object::Integer(index)] = operation.operands.as_slice() else {
                        return Err("unresolved shading resource".to_owned());
                    };
                    shadings
                        .get(*index as usize)
                        .ok_or("invalid shading binding")?
                        .paint(&mut raster, &graphics, &mut image_budget)
                }
                "gs" => {
                    let [Object::Name(name)] = operation.operands.as_slice() else {
                        return Err("gs expects one graphics-state resource name".to_owned());
                    };
                    let state = match expanded.states.get(name) {
                        Some(state) => *state,
                        None => page_ext_gstate(doc, page_id, name)?,
                    };
                    apply_ext_gstate(doc, state, name, &mut graphics)
                }
                "cs" | "CS" => {
                    let [Object::Name(name)] = operation.operands.as_slice() else {
                        return Err(format!(
                            "{} expects one colour-space name",
                            operation.operator
                        ));
                    };
                    let space = match expanded.color_spaces.get(name) {
                        Some(&space) => space,
                        None => resolve_device_color_space(doc, color_resources, name)?,
                    };
                    // DeviceGray/RGB begin at zero; DeviceCMYK begins at
                    // [0, 0, 0, 1]. All three initial colours are black.
                    if operation.operator == "cs" {
                        graphics.fill_space = space;
                        graphics.fill = [0; 3];
                    } else {
                        graphics.stroke_space = space;
                        graphics.stroke = [0; 3];
                    }
                    Ok(())
                }
                "sc" | "scn" => {
                    graphics.fill = graphics.fill_space.color(&operation.operands)?;
                    Ok(())
                }
                "SC" | "SCN" => {
                    graphics.stroke = graphics.stroke_space.color(&operation.operands)?;
                    Ok(())
                }
                "g" | "rg" | "k" | "G" | "RG" | "K" => {
                    let space = DeviceColorSpace::from_operator(&operation.operator)
                        .ok_or("invalid device colour operator")?;
                    let color = space.color(&operation.operands)?;
                    if matches!(operation.operator.as_str(), "g" | "rg" | "k") {
                        graphics.fill_space = space;
                        graphics.fill = color;
                    } else {
                        graphics.stroke_space = space;
                        graphics.stroke = color;
                    }
                    Ok(())
                }
                other => Err(format!(
                    "PDF operator {other:?} is outside the admitted MTDT vector/text subset"
                )),
            }
        })();
        let result =
            result.and_then(|()| budget.charge_path_growth(&path, prior_segments, prior_contours));
        result.map_err(|error| {
            format!(
                "vector content operation {} ({}) failed: {error}",
                operation_index, operation.operator
            )
        })?;
    }
    if pending_clip.is_some() {
        return Err("unterminated clipping path (W/W* without a path-ending operator)".to_owned());
    }
    if !groups.is_empty() || group_boundaries.next().is_some() {
        return Err("unterminated transparency group".to_owned());
    }
    if !stack.is_empty() {
        return Err("unbalanced vector graphics-state save (q)".to_owned());
    }
    if in_text {
        return Err("unterminated vector text object (BT without ET)".to_owned());
    }
    if marked_content_depth != 0 {
        return Err("unterminated marked content (BMC/BDC without EMC)".to_owned());
    }
    // Let finish release the last page clip and object snapshot before it
    // allocates the output; no graphics-state Arc may keep an old clip live.
    drop(graphics);
    drop(stack);
    drop(path);
    drop(text_clip);
    raster.finish()
}

fn content_uses_blending(
    doc: &Document,
    page_id: ObjectId,
    operations: &[Operation],
    scoped_states: &BTreeMap<Vec<u8>, &Dictionary>,
) -> Result<bool, String> {
    let mut blending = false;
    for (index, operation) in operations.iter().enumerate() {
        if operation.operator != "gs" {
            continue;
        }
        let result = (|| -> Result<(), String> {
            let [Object::Name(name)] = operation.operands.as_slice() else {
                return Err("gs expects one graphics-state resource name".to_owned());
            };
            let state = match scoped_states.get(name) {
                Some(state) => *state,
                None => page_ext_gstate(doc, page_id, name)?,
            };
            if let Ok(value) = state.get(b"BM") {
                let mode = BlendMode::parse(doc, value).map_err(|error| {
                    format!(
                        "ExtGState /{} key /BM: {error}",
                        String::from_utf8_lossy(name)
                    )
                })?;
                blending |= mode != BlendMode::Normal;
            }
            Ok(())
        })();
        result.map_err(|error| format!("vector content operation {index} (gs) failed: {error}"))?;
    }
    Ok(blending)
}

fn validate_operator_context(operator: &str, in_text: bool) -> Result<(), String> {
    let text_body_operator = matches!(
        operator,
        "Tm" | "Td" | "TD" | "T*" | "TJ" | "Tj" | "'" | "\""
    );
    let marked_content_operator = matches!(operator, "BMC" | "BDC" | "EMC");
    if operator == "BT" && in_text {
        return Err("nested BT in vector page".to_owned());
    }
    if operator == "ET" && !in_text {
        return Err("ET outside a text object".to_owned());
    }
    if text_body_operator && !in_text {
        return Err(format!("text operator {operator} appears outside BT/ET"));
    }
    let color = matches!(
        operator,
        "g" | "G" | "rg" | "RG" | "k" | "K" | "cs" | "CS" | "sc" | "SC" | "scn" | "SCN"
    );
    let text_parameter = matches!(operator, "Tf" | "TL" | "Tc" | "Tw" | "Tz" | "Ts" | "Tr");
    let graphics_parameter = matches!(operator, "w" | "J" | "j" | "M" | "d" | "gs");
    if in_text
        && operator != "ET"
        && !text_body_operator
        && !marked_content_operator
        && !text_parameter
        && !graphics_parameter
        && !color
    {
        return Err(format!(
            "operator {operator} is not admitted inside a vector text object"
        ));
    }
    Ok(())
}

fn validate_marked_content_begin(operands: &[Object], operator: &str) -> Result<(), String> {
    if matches!(operands.first(), Some(Object::Name(tag)) if tag == b"OC") {
        return Err("optional marked content is outside the admitted vector subset".to_owned());
    }
    match (operator, operands) {
        ("BMC", [Object::Name(_)]) => Ok(()),
        ("BDC", [Object::Name(_), Object::Dictionary(_)]) => Ok(()),
        ("BMC", _) => Err("BMC expects one name operand".to_owned()),
        ("BDC", _) => Err("BDC expects a name and direct properties dictionary".to_owned()),
        _ => Err(format!(
            "unsupported marked-content begin operator {operator}"
        )),
    }
}

fn stroke_current_path(
    raster: &mut SupersampledRaster,
    path: &PaintPath,
    graphics: &GraphicsState,
) -> Result<(), String> {
    raster.paint = graphics.stroke;
    raster.paint_alpha = graphics.stroke_alpha;
    raster.paint_blend = graphics.blend_mode;
    let (width, dash, dash_phase) = page_space_stroke_parameters(graphics)?;
    raster.stroke(
        path,
        StrokeParameters {
            width,
            dash: &dash,
            dash_phase,
            line_cap: graphics.line_cap,
            line_join: graphics.line_join,
            miter_limit: graphics.miter_limit,
        },
    )
}

fn page_space_stroke_parameters(graphics: &GraphicsState) -> Result<(f64, Vec<f64>, f64), String> {
    let scale = graphics.ctm.similarity_scale()?;
    let width = if graphics.line_width == 0.0 {
        0.0
    } else {
        graphics.line_width * scale
    };
    let dash = graphics
        .dash
        .iter()
        .map(|value| value * scale)
        .collect::<Vec<_>>();
    Ok((width, dash, graphics.dash_phase * scale))
}

fn render_tj(
    doc: &Document,
    page_id: ObjectId,
    operands: &[Object],
    fonts: &mut BTreeMap<Vec<u8>, EmbeddedFont>,
    context: &mut TextRenderContext<'_>,
) -> Result<(), String> {
    let [Object::Array(items)] = operands else {
        return Err("TJ expects one array operand".to_owned());
    };
    for item in items {
        match item {
            Object::String(bytes, _) => {
                render_embedded_font_bytes(doc, page_id, bytes, fonts, context)?;
            }
            Object::Integer(_) | Object::Real(_) => {
                let adjustment = number(item)?;
                advance_text(context.text, -adjustment * context.text.font_size / 1000.0)?;
            }
            _ => return Err("TJ array contains neither a string nor a number".to_owned()),
        }
    }
    Ok(())
}

fn render_tj_string(
    doc: &Document,
    page_id: ObjectId,
    operands: &[Object],
    fonts: &mut BTreeMap<Vec<u8>, EmbeddedFont>,
    context: &mut TextRenderContext<'_>,
) -> Result<(), String> {
    let [Object::String(bytes, _)] = operands else {
        return Err("Tj expects one string operand".to_owned());
    };
    render_embedded_font_bytes(doc, page_id, bytes, fonts, context)
}

fn render_next_line_string(
    doc: &Document,
    page_id: ObjectId,
    operands: &[Object],
    fonts: &mut BTreeMap<Vec<u8>, EmbeddedFont>,
    context: &mut TextRenderContext<'_>,
) -> Result<(), String> {
    next_text_line(context.text)?;
    render_tj_string(doc, page_id, operands, fonts, context)
}

fn render_embedded_font_bytes(
    doc: &Document,
    page_id: ObjectId,
    bytes: &[u8],
    fonts: &mut BTreeMap<Vec<u8>, EmbeddedFont>,
    context: &mut TextRenderContext<'_>,
) -> Result<(), String> {
    let font_name = context
        .text
        .font_name
        .as_ref()
        .ok_or_else(|| "text paint has no selected font".to_owned())?
        .clone();
    if !fonts.contains_key(&font_name) {
        if fonts.len() >= MAX_VECTOR_FONT_COUNT {
            return Err(format!(
                "vector page exceeds the {MAX_VECTOR_FONT_COUNT}-font limit"
            ));
        }
        let font = match context.scoped_fonts.get(&font_name) {
            Some(font) => load_font_dictionary(doc, font)?,
            None => load_embedded_font(doc, page_id, &font_name)?,
        };
        fonts.insert(font_name.clone(), font);
    }
    let font = fonts
        .get(&font_name)
        .ok_or_else(|| "selected vector font disappeared from cache".to_owned())?;
    match font {
        EmbeddedFont::IdentityHTrueType {
            bytes: font_bytes,
            glyph_map,
            widths,
        } => render_identity_h_true_type(bytes, font_bytes, glyph_map.as_deref(), widths, context),
        EmbeddedFont::SimpleTrueType {
            bytes: font_bytes,
            glyphs,
            widths,
        } => {
            let face = Face::parse(font_bytes, 0)
                .map_err(|err| format!("invalid TrueType font: {err:?}"))?;
            for &code in bytes {
                let i = usize::from(code);
                let gid = glyphs[i].ok_or_else(|| {
                    format!("no TrueType glyph mapping for character code {code:#04x}")
                })?;
                let width = widths[i].ok_or_else(|| {
                    format!("no declared PDF width for character code {code:#04x}")
                })?;
                draw_true_type_glyph(&face, gid, width, code == b' ', context)?;
            }
            Ok(())
        }
        EmbeddedFont::SimpleType1C {
            bytes: font_bytes,
            glyph_names,
            widths,
        } => render_simple_type1c(bytes, font_bytes, glyph_names, widths, context),
    }
}

fn render_identity_h_true_type(
    bytes: &[u8],
    font_bytes: &[u8],
    glyph_map: Option<&[u8]>,
    widths: &CidWidths,
    context: &mut TextRenderContext<'_>,
) -> Result<(), String> {
    let (codes, remainder) = bytes.as_chunks::<2>();
    if !remainder.is_empty() {
        return Err(format!(
            "Identity-H text string has odd byte length {}",
            bytes.len()
        ));
    }
    let face = Face::parse(font_bytes, 0)
        .map_err(|error| format!("parse embedded TrueType font: {error:?}"))?;
    for code in codes {
        let cid = u16::from_be_bytes([code[0], code[1]]);
        // A stream maps each two-byte CID to a big-endian glyph ID. Missing
        // entries select glyph zero (.notdef), as in a PDF reader.
        let glyph_id = match glyph_map {
            Some(map) => {
                let offset = usize::from(cid) * 2;
                GlyphId(
                    map.get(offset..offset + 2)
                        .map_or(0, |pair| u16::from_be_bytes([pair[0], pair[1]])),
                )
            }
            None => GlyphId(cid),
        };
        draw_true_type_glyph(&face, glyph_id, widths.get(cid), false, context)?;
    }
    Ok(())
}

fn draw_true_type_glyph(
    face: &Face<'_>,
    glyph_id: GlyphId,
    width: f64,
    single_byte_space: bool,
    context: &mut TextRenderContext<'_>,
) -> Result<(), String> {
    context.budget.charge_glyph()?;
    let units_per_em = f64::from(face.units_per_em());
    if units_per_em <= 0.0 || !context.text.font_size.is_finite() || context.text.font_size <= 0.0 {
        return Err("invalid embedded-font units or text size".to_owned());
    }
    let scale = context.text.font_size / units_per_em;
    let glyph_to_page = context
        .text
        .glyph_matrix(context.graphics.ctm)
        .concat(Matrix {
            a: scale,
            b: 0.0,
            c: 0.0,
            d: scale,
            e: 0.0,
            f: 0.0,
        });
    let mut glyph_path = PaintPath::default();
    let mut builder = GlyphOutline {
        path: &mut glyph_path,
        matrix: glyph_to_page,
        failure: None,
    };
    let outlined = face.outline_glyph(glyph_id, &mut builder).is_some();
    if let Some(error) = builder.failure {
        return Err(format!(
            "glyph {} outline exceeds renderer bounds: {error}",
            glyph_id.0
        ));
    }
    context.budget.charge_complete_path(&glyph_path)?;
    if outlined {
        context.paint_glyph(glyph_path)?;
    }
    context.text.advance_glyph(width, single_byte_space)
}

fn render_simple_type1c(
    bytes: &[u8],
    font_bytes: &[u8],
    glyph_names: &[Option<String>],
    widths: &[Option<f64>],
    context: &mut TextRenderContext<'_>,
) -> Result<(), String> {
    let table = cff::Table::parse(font_bytes)
        .ok_or_else(|| "embedded Type1C font is not a valid bounded CFF table".to_owned())?;
    let matrix = table.matrix();
    let values = [
        matrix.sx, matrix.ky, matrix.kx, matrix.sy, matrix.tx, matrix.ty,
    ];
    if values
        .iter()
        .any(|value| !value.is_finite() || value.abs() > 1_000_000.0)
    {
        return Err("embedded Type1C FontMatrix is non-finite or excessive".to_owned());
    }
    let glyph_to_text = Matrix {
        a: context.text.font_size * f64::from(matrix.sx),
        b: context.text.font_size * f64::from(matrix.ky),
        c: context.text.font_size * f64::from(matrix.kx),
        d: context.text.font_size * f64::from(matrix.sy),
        e: context.text.font_size * f64::from(matrix.tx),
        f: context.text.font_size * f64::from(matrix.ty),
    };
    if !glyph_to_text.is_finite() {
        return Err("embedded Type1C glyph matrix is non-finite".to_owned());
    }
    for code in bytes {
        context.budget.charge_glyph()?;
        let index = usize::from(*code);
        let glyph_name = glyph_names
            .get(index)
            .and_then(Option::as_deref)
            .ok_or_else(|| format!("Type1 character code {code} has no admitted glyph name"))?;
        let glyph_id = table.glyph_index_by_name(glyph_name).ok_or_else(|| {
            format!("Type1 character code {code} names missing CFF glyph /{glyph_name}")
        })?;
        let glyph_to_page = context
            .text
            .glyph_matrix(context.graphics.ctm)
            .concat(glyph_to_text);
        let mut glyph_path = PaintPath::default();
        let mut builder = GlyphOutline {
            path: &mut glyph_path,
            matrix: glyph_to_page,
            failure: None,
        };
        let outline = table.outline(glyph_id, &mut builder);
        if let Some(error) = builder.failure {
            return Err(format!(
                "Type1C glyph /{glyph_name} outline exceeds renderer bounds: {error}"
            ));
        }
        context.budget.charge_complete_path(&glyph_path)?;
        match outline {
            Ok(_) => context.paint_glyph(glyph_path)?,
            Err(ttf_parser::CFFError::ZeroBBox) => {}
            Err(error) => {
                return Err(format!(
                    "outline Type1C glyph /{glyph_name} for code {code}: {error:?}"
                ));
            }
        }
        let width = widths
            .get(index)
            .and_then(|width| *width)
            .ok_or_else(|| format!("Type1 character code {code} has no declared PDF width"))?;
        context.text.advance_glyph(width, *code == b' ')?;
    }
    Ok(())
}

fn advance_text(text: &mut TextState, amount: f64) -> Result<(), String> {
    let amount = amount * text.layout.scale;
    text.matrix.e += text.matrix.a * amount;
    text.matrix.f += text.matrix.b * amount;
    if text.matrix.is_finite() {
        Ok(())
    } else {
        Err("text matrix became non-finite while advancing glyphs".to_owned())
    }
}

fn page_resources(doc: &Document, page_id: ObjectId) -> Result<Option<&Dictionary>, String> {
    super::inherited(doc, page_id, b"Resources")
        .map(|object| dereference_dict(doc, object, "page resources"))
        .transpose()
}

fn load_embedded_font(
    doc: &Document,
    page_id: ObjectId,
    font_name: &[u8],
) -> Result<EmbeddedFont, String> {
    load_font_dictionary(doc, page_font_dictionary(doc, page_id, font_name)?)
}

pub(super) fn page_font_dictionary<'a>(
    doc: &'a Document,
    page_id: ObjectId,
    font_name: &[u8],
) -> Result<&'a Dictionary, String> {
    let missing = || {
        format!(
            "page has no font resource /{}",
            String::from_utf8_lossy(font_name)
        )
    };
    let resources = page_resources(doc, page_id)?.ok_or_else(missing)?;
    let fonts = resources.get(b"Font").map_err(|_| missing())?;
    let fonts = dereference_dict(doc, fonts, "page Font resources")?;
    let font = fonts.get(font_name).map_err(|_| missing())?;
    dereference_dict(doc, font, "page font")
}

/// Nominal widths for text layout when a standard Type 1 font omits /Widths.
/// Use the same glyph-name encoding and metrics as the visual renderer.
pub(super) fn standard_font_widths(doc: &Document, font: &Dictionary) -> Option<Vec<Option<f64>>> {
    match base_fonts::load(doc, font) {
        Ok(Some(EmbeddedFont::SimpleType1C { widths, .. })) => Some(widths),
        _ => None,
    }
}

fn load_font_dictionary(doc: &Document, font: &Dictionary) -> Result<EmbeddedFont, String> {
    let subtype = font
        .get(b"Subtype")
        .and_then(Object::as_name)
        .map_err(|error| format!("font has no valid /Subtype: {error}"))?;
    match subtype {
        b"Type0" => load_identity_h_font(doc, font),
        b"Type1" => match base_fonts::load(doc, font)? {
            Some(font) => Ok(font),
            None => load_simple_type1c_font(doc, font),
        },
        b"TrueType" => load_simple_true_type(doc, font),
        other => Err(format!(
            "font subtype /{} is outside the admitted vector/text subset",
            String::from_utf8_lossy(other)
        )),
    }
}

fn load_identity_h_font(doc: &Document, type0: &Dictionary) -> Result<EmbeddedFont, String> {
    require_name(type0, b"Subtype", b"Type0", "font")?;
    require_name(type0, b"Encoding", b"Identity-H", "Type0 font")?;
    let descendants = type0
        .get(b"DescendantFonts")
        .and_then(Object::as_array)
        .map_err(|error| format!("Type0 /DescendantFonts is invalid: {error}"))?;
    let [descendant] = descendants.as_slice() else {
        return Err(format!(
            "Type0 font must have exactly one descendant, found {}",
            descendants.len()
        ));
    };
    let descendant = dereference_dict(doc, descendant, "CIDFont descendant")?;
    require_name(descendant, b"Subtype", b"CIDFontType2", "descendant font")?;
    let glyph_map = if descendant.has(b"CIDToGIDMap") {
        let map = descendant
            .get_deref(b"CIDToGIDMap", doc)
            .map_err(|e| e.to_string())?;
        match map {
            Object::Name(name) if name == b"Identity" => None,
            Object::Stream(stream) => {
                let bytes = super::digital::stream_bytes(stream, 2 * 65536)
                    .map_err(|e| format!("decode CIDToGIDMap: {e}"))?;
                if bytes.len() % 2 != 0 {
                    return Err("CIDToGIDMap has an incomplete glyph entry".into());
                }
                Some(bytes)
            }
            _ => return Err("invalid CIDFontType2 /CIDToGIDMap".into()),
        }
    } else {
        None
    };
    let widths = parse_cid_widths(doc, descendant)?;
    let descriptor = descendant
        .get_deref(b"FontDescriptor", doc)
        .and_then(Object::as_dict)
        .map_err(|e| format!("invalid CIDFontType2 descriptor: {e}"))?;
    let bytes = true_type_program(doc, descriptor)?;
    Ok(EmbeddedFont::IdentityHTrueType {
        bytes,
        glyph_map,
        widths,
    })
}

fn true_type_program(doc: &Document, descriptor: &Dictionary) -> Result<Vec<u8>, String> {
    let stream = descriptor
        .get_deref(b"FontFile2", doc)
        .and_then(Object::as_stream)
        .map_err(|e| format!("invalid embedded FontFile2: {e}"))?;
    let bytes = super::digital::stream_bytes(stream, MAX_VECTOR_FONT_BYTES)
        .map_err(|e| format!("decode FontFile2: {e}"))?;
    Face::parse(&bytes, 0)
        .map_err(|error| format!("FontFile2 is not a valid bounded TrueType font: {error:?}"))?;
    Ok(bytes)
}

fn load_simple_true_type(doc: &Document, font: &Dictionary) -> Result<EmbeddedFont, String> {
    let descriptor = font
        .get_deref(b"FontDescriptor", doc)
        .and_then(Object::as_dict)
        .map_err(|e| format!("invalid TrueType descriptor: {e}"))?;
    let flags = descriptor
        .get_deref(b"Flags", doc)
        .and_then(Object::as_i64)
        .map_err(|e| format!("invalid TrueType descriptor flags: {e}"))?;
    let bytes = true_type_program(doc, descriptor)?;
    let widths = parse_simple_widths(doc, font)?;
    let face = Face::parse(&bytes, 0).map_err(|e| format!("invalid TrueType font: {e:?}"))?;
    let mut glyphs = vec![None; 256];
    if flags & 4 != 0 {
        if font.has(b"Encoding") || flags & 32 != 0 {
            return Err("symbolic TrueType requires its built-in encoding".into());
        }
        let tables = face
            .tables()
            .cmap
            .ok_or("symbolic TrueType has no cmap")?
            .subtables;
        let windows = tables
            .into_iter()
            .find(|t| t.platform_id == ttf_parser::PlatformId::Windows && t.encoding_id == 0);
        let mac = tables
            .into_iter()
            .find(|t| t.platform_id == ttf_parser::PlatformId::Macintosh && t.encoding_id == 0);
        if windows.is_none() && mac.is_none() {
            return Err(
                "symbolic TrueType requires a Windows symbol or Macintosh Roman cmap".into(),
            );
        }
        for (code, glyph) in (0..=255u32).zip(&mut glyphs) {
            // ISO 32000-1 §9.6.6.4: Windows symbol cmaps may use a
            // private-use high byte, while Macintosh subsets use raw codes.
            *glyph = windows
                .and_then(|t| {
                    [0, 0xf000, 0xf100, 0xf200]
                        .into_iter()
                        .find_map(|base| t.glyph_index(base + code))
                })
                .or_else(|| mac.and_then(|t| t.glyph_index(code)));
        }
    } else {
        let names = parse_simple_type1_encoding(doc, font)?;
        for (i, name) in names.iter().enumerate() {
            if widths[i].is_none() {
                continue;
            }
            if let Some(name) = name {
                // ToUnicode describes extracted text; the painting glyph is
                // selected by the PDF encoding and the embedded font's cmap.
                let unicode = super::selectable::glyph_name_to_unicode(name);
                glyphs[i] = unicode
                    .as_deref()
                    .and_then(|s| {
                        let mut chars = s.chars();
                        let ch = chars.next()?;
                        if chars.next().is_none() {
                            face.glyph_index(ch)
                        } else {
                            None
                        }
                    })
                    .or_else(|| face.glyph_index_by_name(name));
            }
        }
    }
    Ok(EmbeddedFont::SimpleTrueType {
        bytes,
        glyphs,
        widths,
    })
}

pub(super) fn parse_cid_widths(
    doc: &Document,
    descendant: &Dictionary,
) -> Result<CidWidths, String> {
    let default = match descendant.get(b"DW") {
        Ok(value) => number(value)?,
        Err(_) => 1000.0,
    };
    if !default.is_finite() || default < 0.0 {
        return Err(format!(
            "CIDFontType2 /DW {default} is negative or non-finite"
        ));
    }
    let Some(widths_object) = descendant.get(b"W").ok() else {
        return Ok(CidWidths {
            default,
            explicit: BTreeMap::new(),
        });
    };
    let (_, widths_object) = doc
        .dereference(widths_object)
        .map_err(|error| format!("dereference CIDFontType2 /W: {error}"))?;
    let widths = widths_object
        .as_array()
        .map_err(|error| format!("CIDFontType2 /W is not an array: {error}"))?;
    let mut explicit = BTreeMap::new();
    let mut index = 0usize;
    while index < widths.len() {
        let first = cid_integer(&widths[index], "CIDFontType2 /W start CID")?;
        let next = widths
            .get(index + 1)
            .ok_or_else(|| "CIDFontType2 /W ends after a start CID".to_owned())?;
        if let Object::Array(run) = next {
            if run.is_empty() {
                return Err("CIDFontType2 /W contains an empty width run".to_owned());
            }
            for (offset, width) in run.iter().enumerate() {
                let cid = usize::from(first)
                    .checked_add(offset)
                    .and_then(|value| u16::try_from(value).ok())
                    .ok_or_else(|| "CIDFontType2 /W width run exceeds CID 65535".to_owned())?;
                insert_cid_width(&mut explicit, cid, width)?;
            }
            index += 2;
        } else {
            let last = cid_integer(next, "CIDFontType2 /W end CID")?;
            if last < first {
                return Err(format!(
                    "CIDFontType2 /W range {first}..={last} is reversed"
                ));
            }
            let width = widths
                .get(index + 2)
                .ok_or_else(|| "CIDFontType2 /W range has no width".to_owned())?;
            for cid in first..=last {
                insert_cid_width(&mut explicit, cid, width)?;
            }
            index += 3;
        }
    }
    Ok(CidWidths { default, explicit })
}

fn cid_integer(object: &Object, role: &str) -> Result<u16, String> {
    let Object::Integer(value) = object else {
        return Err(format!("{role} is not an integer"));
    };
    u16::try_from(*value).map_err(|_| format!("{role} {value} is outside 0..=65535"))
}

fn insert_cid_width(
    widths: &mut BTreeMap<u16, f64>,
    cid: u16,
    object: &Object,
) -> Result<(), String> {
    let width = number(object)?;
    if !width.is_finite() || width < 0.0 {
        return Err(format!(
            "CIDFontType2 /W width for CID {cid} is negative or non-finite"
        ));
    }
    if widths.insert(cid, width).is_some() {
        return Err(format!("CIDFontType2 /W assigns CID {cid} more than once"));
    }
    Ok(())
}

fn load_simple_type1c_font(doc: &Document, type1: &Dictionary) -> Result<EmbeddedFont, String> {
    let program = load_simple_type1c_program(doc, type1)?;
    let widths = parse_simple_widths(doc, type1)?;
    Ok(EmbeddedFont::SimpleType1C {
        bytes: Cow::Owned(program.bytes),
        glyph_names: program.glyph_names,
        widths,
    })
}

pub(super) fn load_simple_type1c_program(
    doc: &Document,
    type1: &Dictionary,
) -> Result<SimpleType1CProgram, String> {
    require_name(type1, b"Subtype", b"Type1", "font")?;
    let glyph_names = parse_simple_type1_encoding(doc, type1)?;
    let descriptor_object = type1
        .get(b"FontDescriptor")
        .map_err(|error| format!("Type1 font has no /FontDescriptor: {error}"))?;
    let descriptor = dereference_dict(doc, descriptor_object, "Type1 FontDescriptor")?;
    let font_file_object = descriptor
        .get(b"FontFile3")
        .map_err(|error| format!("Type1 FontDescriptor has no /FontFile3: {error}"))?;
    let (_, font_file_object) = doc
        .dereference(font_file_object)
        .map_err(|error| format!("dereference Type1 FontFile3: {error}"))?;
    let stream = font_file_object
        .as_stream()
        .map_err(|error| format!("Type1 FontFile3 is not a stream: {error}"))?;
    require_name(&stream.dict, b"Subtype", b"Type1C", "FontFile3")?;
    if stream.content.len() > MAX_VECTOR_FONT_BYTES {
        return Err(format!(
            "encoded FontFile3 has {} bytes, exceeding the {MAX_VECTOR_FONT_BYTES}-byte limit",
            stream.content.len()
        ));
    }
    let bytes = match stream.dict.get(b"Filter") {
        Err(_) => stream.content.clone(),
        Ok(Object::Name(filter)) if filter == b"FlateDecode" => {
            if stream.dict.has(b"DecodeParms") || stream.dict.has(b"DP") {
                return Err("Type1C FontFile3 FlateDecode parameters are not admitted".to_owned());
            }
            bounded_font_inflate(&stream.content)?
        }
        Ok(Object::Name(filter)) => {
            return Err(format!(
                "Type1C FontFile3 filter /{} is not admitted",
                String::from_utf8_lossy(filter)
            ));
        }
        Ok(_) => return Err("Type1C FontFile3 /Filter is not a name".to_owned()),
    };
    cff::Table::parse(&bytes)
        .ok_or_else(|| "FontFile3 is not a valid bounded Type1C program".to_owned())?;
    Ok(SimpleType1CProgram { bytes, glyph_names })
}

pub(super) fn parse_simple_type1_encoding(
    doc: &Document,
    type1: &Dictionary,
) -> Result<Vec<Option<String>>, String> {
    let encoding_object = type1
        .get(b"Encoding")
        .map_err(|error| format!("Type1 font has no /Encoding: {error}"))?;
    let (_, encoding_object) = doc
        .dereference(encoding_object)
        .map_err(|error| format!("dereference Type1 Encoding: {error}"))?;
    let differences: &[Object] = match encoding_object {
        Object::Name(name) if name == b"WinAnsiEncoding" => &[],
        Object::Name(name) => {
            return Err(format!(
                "Type1 Encoding name /{} is not admitted; expected /WinAnsiEncoding",
                String::from_utf8_lossy(name)
            ));
        }
        Object::Dictionary(encoding) => {
            if encoding.has(b"Type") {
                require_name(encoding, b"Type", b"Encoding", "font Encoding")?;
            }
            require_name(
                encoding,
                b"BaseEncoding",
                b"WinAnsiEncoding",
                "Type1 Encoding",
            )?;
            match encoding.get(b"Differences") {
                Ok(object) => doc
                    .dereference(object)
                    .map_err(|e| e.to_string())?
                    .1
                    .as_array()
                    .map_err(|error| format!("Type1 Encoding /Differences is invalid: {error}"))?
                    .as_slice(),
                Err(_) => &[],
            }
        }
        _ => {
            return Err(
                "Type1 Encoding must be /WinAnsiEncoding or an encoding dictionary".to_owned(),
            );
        }
    };
    let mut glyph_names = vec![None; 256];
    for code in 32u8..=255 {
        if let Some(name) = win_ansi_glyph_name(code) {
            glyph_names[usize::from(code)] = Some(name.to_owned());
        }
    }

    apply_encoding_differences(&mut glyph_names, differences)?;
    Ok(glyph_names)
}

fn apply_encoding_differences(
    glyph_names: &mut [Option<String>],
    differences: &[Object],
) -> Result<(), String> {
    let mut next_code = None::<u16>;
    let mut explicitly_assigned = [false; 256];
    for item in differences {
        match item {
            Object::Integer(code) => {
                let code = u16::try_from(*code).map_err(|_| {
                    format!("Type1 Encoding /Differences code {code} is outside 0..=255")
                })?;
                if code > 255 {
                    return Err(format!(
                        "Type1 Encoding /Differences code {code} is outside 0..=255"
                    ));
                }
                next_code = Some(code);
            }
            Object::Name(name) => {
                let code = next_code.ok_or_else(|| {
                    "Type1 Encoding /Differences has a name before its first code".to_owned()
                })?;
                if code > 255 {
                    return Err(
                        "Type1 Encoding /Differences name sequence exceeds code 255".to_owned()
                    );
                }
                let index = usize::from(code);
                if explicitly_assigned[index] {
                    return Err(format!(
                        "Type1 Encoding /Differences assigns code {code} more than once"
                    ));
                }
                let name = std::str::from_utf8(name).map_err(|_| {
                    format!("Type1 Encoding /Differences code {code} has a non-UTF-8 glyph name")
                })?;
                if name.is_empty() || name.len() > MAX_TYPE1_GLYPH_NAME_BYTES {
                    return Err(format!(
                        "Type1 Encoding /Differences code {code} glyph name has {} bytes; admitted range is 1..={MAX_TYPE1_GLYPH_NAME_BYTES}",
                        name.len()
                    ));
                }
                glyph_names[index] = Some(name.to_owned());
                explicitly_assigned[index] = true;
                next_code = Some(code + 1);
            }
            _ => {
                return Err(
                    "Type1 Encoding /Differences contains neither an integer nor a name".to_owned(),
                );
            }
        }
    }
    Ok(())
}

pub(super) fn win_ansi_glyph_name(code: u8) -> Option<&'static str> {
    const CONTROL: [&str; 33] = [
        "bullet",
        "Euro",
        "bullet",
        "quotesinglbase",
        "florin",
        "quotedblbase",
        "ellipsis",
        "dagger",
        "daggerdbl",
        "circumflex",
        "perthousand",
        "Scaron",
        "guilsinglleft",
        "OE",
        "bullet",
        "Zcaron",
        "bullet",
        "bullet",
        "quoteleft",
        "quoteright",
        "quotedblleft",
        "quotedblright",
        "bullet",
        "endash",
        "emdash",
        "tilde",
        "trademark",
        "scaron",
        "guilsinglright",
        "oe",
        "bullet",
        "zcaron",
        "Ydieresis",
    ];
    const LATIN: [&str; 96] = [
        "space",
        "exclamdown",
        "cent",
        "sterling",
        "currency",
        "yen",
        "brokenbar",
        "section",
        "dieresis",
        "copyright",
        "ordfeminine",
        "guillemotleft",
        "logicalnot",
        "hyphen",
        "registered",
        "macron",
        "degree",
        "plusminus",
        "twosuperior",
        "threesuperior",
        "acute",
        "mu",
        "paragraph",
        "periodcentered",
        "cedilla",
        "onesuperior",
        "ordmasculine",
        "guillemotright",
        "onequarter",
        "onehalf",
        "threequarters",
        "questiondown",
        "Agrave",
        "Aacute",
        "Acircumflex",
        "Atilde",
        "Adieresis",
        "Aring",
        "AE",
        "Ccedilla",
        "Egrave",
        "Eacute",
        "Ecircumflex",
        "Edieresis",
        "Igrave",
        "Iacute",
        "Icircumflex",
        "Idieresis",
        "Eth",
        "Ntilde",
        "Ograve",
        "Oacute",
        "Ocircumflex",
        "Otilde",
        "Odieresis",
        "multiply",
        "Oslash",
        "Ugrave",
        "Uacute",
        "Ucircumflex",
        "Udieresis",
        "Yacute",
        "Thorn",
        "germandbls",
        "agrave",
        "aacute",
        "acircumflex",
        "atilde",
        "adieresis",
        "aring",
        "ae",
        "ccedilla",
        "egrave",
        "eacute",
        "ecircumflex",
        "edieresis",
        "igrave",
        "iacute",
        "icircumflex",
        "idieresis",
        "eth",
        "ntilde",
        "ograve",
        "oacute",
        "ocircumflex",
        "otilde",
        "odieresis",
        "divide",
        "oslash",
        "ugrave",
        "uacute",
        "ucircumflex",
        "udieresis",
        "yacute",
        "thorn",
        "ydieresis",
    ];
    match code {
        32..=126 => Some(win_ansi_ascii_glyph_name(code)),
        127..=159 => Some(CONTROL[usize::from(code - 127)]),
        160..=255 => Some(LATIN[usize::from(code - 160)]),
        _ => None,
    }
}

fn win_ansi_ascii_glyph_name(code: u8) -> &'static str {
    match code {
        b' ' => "space",
        b'!' => "exclam",
        b'\"' => "quotedbl",
        b'#' => "numbersign",
        b'$' => "dollar",
        b'%' => "percent",
        b'&' => "ampersand",
        b'\'' => "quotesingle",
        b'(' => "parenleft",
        b')' => "parenright",
        b'*' => "asterisk",
        b'+' => "plus",
        b',' => "comma",
        b'-' => "hyphen",
        b'.' => "period",
        b'/' => "slash",
        b'0' => "zero",
        b'1' => "one",
        b'2' => "two",
        b'3' => "three",
        b'4' => "four",
        b'5' => "five",
        b'6' => "six",
        b'7' => "seven",
        b'8' => "eight",
        b'9' => "nine",
        b':' => "colon",
        b';' => "semicolon",
        b'<' => "less",
        b'=' => "equal",
        b'>' => "greater",
        b'?' => "question",
        b'@' => "at",
        b'A' => "A",
        b'B' => "B",
        b'C' => "C",
        b'D' => "D",
        b'E' => "E",
        b'F' => "F",
        b'G' => "G",
        b'H' => "H",
        b'I' => "I",
        b'J' => "J",
        b'K' => "K",
        b'L' => "L",
        b'M' => "M",
        b'N' => "N",
        b'O' => "O",
        b'P' => "P",
        b'Q' => "Q",
        b'R' => "R",
        b'S' => "S",
        b'T' => "T",
        b'U' => "U",
        b'V' => "V",
        b'W' => "W",
        b'X' => "X",
        b'Y' => "Y",
        b'Z' => "Z",
        b'[' => "bracketleft",
        b'\\' => "backslash",
        b']' => "bracketright",
        b'^' => "asciicircum",
        b'_' => "underscore",
        b'`' => "grave",
        b'a' => "a",
        b'b' => "b",
        b'c' => "c",
        b'd' => "d",
        b'e' => "e",
        b'f' => "f",
        b'g' => "g",
        b'h' => "h",
        b'i' => "i",
        b'j' => "j",
        b'k' => "k",
        b'l' => "l",
        b'm' => "m",
        b'n' => "n",
        b'o' => "o",
        b'p' => "p",
        b'q' => "q",
        b'r' => "r",
        b's' => "s",
        b't' => "t",
        b'u' => "u",
        b'v' => "v",
        b'w' => "w",
        b'x' => "x",
        b'y' => "y",
        b'z' => "z",
        b'{' => "braceleft",
        b'|' => "bar",
        b'}' => "braceright",
        b'~' => "asciitilde",
        _ => unreachable!("caller only supplies printable ASCII"),
    }
}

pub(super) fn parse_simple_widths(
    doc: &Document,
    font: &Dictionary,
) -> Result<Vec<Option<f64>>, String> {
    let first = font
        .get_deref(b"FirstChar", doc)
        .and_then(Object::as_i64)
        .map_err(|error| format!("simple font /FirstChar is invalid: {error}"))?;
    let last = font
        .get_deref(b"LastChar", doc)
        .and_then(Object::as_i64)
        .map_err(|error| format!("simple font /LastChar is invalid: {error}"))?;
    if !(0..=255).contains(&first) || !(first..=255).contains(&last) {
        return Err(format!(
            "simple font character range {first}..={last} is outside 0..=255 or reversed"
        ));
    }
    let declared = font
        .get_deref(b"Widths", doc)
        .and_then(Object::as_array)
        .map_err(|error| format!("simple font /Widths is invalid: {error}"))?;
    let expected = usize::try_from(last - first + 1)
        .map_err(|_| "simple font width-count overflow".to_owned())?;
    if declared.len() != expected {
        return Err(format!(
            "simple font /Widths has {} entries, expected {expected} for {first}..={last}",
            declared.len()
        ));
    }
    let mut widths = vec![None; 256];
    for (offset, object) in declared.iter().enumerate() {
        let width = number(doc.dereference(object).map_err(|e| e.to_string())?.1)?;
        if !width.is_finite() || width < 0.0 {
            return Err(format!(
                "simple font /Widths entry {offset} is negative or non-finite"
            ));
        }
        let code = usize::try_from(first)
            .ok()
            .and_then(|first| first.checked_add(offset))
            .ok_or_else(|| "simple font width code overflow".to_owned())?;
        widths[code] = Some(width);
    }
    Ok(widths)
}

fn bounded_font_inflate(raw: &[u8]) -> Result<Vec<u8>, String> {
    use std::io::Read;

    let mut bytes = Vec::new();
    flate2::read::ZlibDecoder::new(raw)
        .take((MAX_VECTOR_FONT_BYTES as u64).saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|error| format!("inflate Type1C FontFile3: {error}"))?;
    if bytes.len() > MAX_VECTOR_FONT_BYTES {
        return Err(format!(
            "inflated FontFile3 exceeds the {MAX_VECTOR_FONT_BYTES}-byte limit"
        ));
    }
    Ok(bytes)
}

fn dereference_dict<'a>(
    doc: &'a Document,
    object: &'a Object,
    role: &str,
) -> Result<&'a Dictionary, String> {
    let (_, object) = doc
        .dereference(object)
        .map_err(|error| format!("dereference {role}: {error}"))?;
    object
        .as_dict()
        .map_err(|error| format!("{role} is not a dictionary: {error}"))
}

fn require_name(dict: &Dictionary, key: &[u8], expected: &[u8], role: &str) -> Result<(), String> {
    let actual = dict.get(key).and_then(Object::as_name).map_err(|error| {
        format!(
            "{role} has no valid /{} name: {error}",
            String::from_utf8_lossy(key)
        )
    })?;
    if actual == expected {
        Ok(())
    } else {
        Err(format!(
            "{role} /{} is /{}, expected /{}",
            String::from_utf8_lossy(key),
            String::from_utf8_lossy(actual),
            String::from_utf8_lossy(expected)
        ))
    }
}

fn set_text_font(text: &mut TextState, operands: &[Object]) -> Result<(), String> {
    let [Object::Name(name), size] = operands else {
        return Err("Tf expects a font name and size".to_owned());
    };
    let size = number(size)?;
    if !size.is_finite() || size <= 0.0 {
        return Err(format!("invalid Tf size {size}"));
    }
    text.font_name = Some(name.clone());
    text.font_size = size;
    Ok(())
}

fn translate_text_matrix(text: &mut TextState, point: Point) -> Result<(), String> {
    text.line_matrix = text.line_matrix.concat(Matrix {
        a: 1.0,
        b: 0.0,
        c: 0.0,
        d: 1.0,
        e: point.x,
        f: point.y,
    });
    text.matrix = text.line_matrix;
    if text.line_matrix.is_finite() {
        Ok(())
    } else {
        Err("line translation produced a non-finite text matrix".to_owned())
    }
}

fn set_text_leading(text: &mut TextState, operands: &[Object]) -> Result<(), String> {
    text.leading = one_number(operands, "TL")?;
    Ok(())
}

fn next_text_line(text: &mut TextState) -> Result<(), String> {
    let offset = Point {
        x: 0.0,
        y: -text.leading,
    };
    translate_text_matrix(text, offset)
}

fn line_cap_operand(operands: &[Object]) -> Result<LineCap, String> {
    match one_number(operands, "J")? {
        0.0 => Ok(LineCap::Butt),
        1.0 => Ok(LineCap::Round),
        2.0 => Ok(LineCap::Square),
        value => Err(format!("J line-cap value {value} is outside 0..=2")),
    }
}

fn line_join_operand(operands: &[Object]) -> Result<LineJoin, String> {
    match one_number(operands, "j")? {
        0.0 => Ok(LineJoin::Miter),
        1.0 => Ok(LineJoin::Round),
        2.0 => Ok(LineJoin::Bevel),
        value => Err(format!("j line-join value {value} is outside 0..=2")),
    }
}

fn miter_limit_operand(operands: &[Object]) -> Result<f64, String> {
    let limit = one_number(operands, "M")?;
    if limit < 1.0 {
        return Err(format!("M miter limit {limit} must be at least 1"));
    }
    Ok(limit)
}

fn append_rectangle(path: &mut PaintPath, ctm: Matrix, operands: &[Object]) -> Result<(), String> {
    let [x, y, width, height] = operands else {
        return Err("re expects four numeric operands".to_owned());
    };
    let x = number(x)?;
    let y = number(y)?;
    let width = number(width)?;
    let height = number(height)?;
    let right = x + width;
    let top = y + height;
    if ![x, y, width, height, right, top]
        .into_iter()
        .all(f64::is_finite)
    {
        return Err("re contains a non-finite coordinate or extent".to_owned());
    }
    path.move_to(ctm.point(Point { x, y }))?;
    path.line_to(ctm.point(Point { x: right, y }))?;
    path.line_to(ctm.point(Point { x: right, y: top }))?;
    path.line_to(ctm.point(Point { x, y: top }))?;
    path.close()
}

pub(super) fn apply_lilypond_ext_gstate(
    doc: &Document,
    page_id: ObjectId,
    operands: &[Object],
) -> Result<(), String> {
    let [Object::Name(name)] = operands else {
        return Err("gs expects one graphics-state resource name".to_owned());
    };
    validate_ext_gstate(page_ext_gstate(doc, page_id, name)?, name)
}

fn page_ext_gstate<'a>(
    doc: &'a Document,
    page_id: ObjectId,
    name: &[u8],
) -> Result<&'a Dictionary, String> {
    let state = page_resources(doc, page_id)?
        .map(|resources| find_ext_gstate(doc, resources, name))
        .transpose()?
        .flatten();
    state.ok_or_else(|| {
        format!(
            "page has no ExtGState resource /{}",
            String::from_utf8_lossy(name)
        )
    })
}

/// ISO 32000-1, 8.4.5 (Table 58): entries are optional and cumulative.
/// A producer can set line geometry through `gs` instead of `w/J/j/M/d`.
/// Blend modes operate in the admitted page RGB space (11.6.3). Other transparency
/// and device-dependent operations still refuse rather than silently changing
/// the page's appearance.
fn apply_ext_gstate(
    doc: &Document,
    state: &Dictionary,
    name: &[u8],
    graphics: &mut GraphicsState,
) -> Result<(), String> {
    for (key, value) in state.iter() {
        let result = (|| -> Result<(), String> {
            let value = doc
                .dereference(value)
                .map_err(|error| format!("invalid value: {error}"))?
                .1;
            let operands = std::slice::from_ref(value);
            match key.as_slice() {
                b"Type" if value.as_name().is_ok_and(|name| name == b"ExtGState") => Ok(()),
                b"LW" => {
                    let width = one_number(operands, "LW")?;
                    if width < 0.0 {
                        return Err("line width must be nonnegative".to_owned());
                    }
                    graphics.line_width = width;
                    Ok(())
                }
                b"LC" => {
                    graphics.line_cap = line_cap_operand(operands)?;
                    Ok(())
                }
                b"LJ" => {
                    graphics.line_join = line_join_operand(operands)?;
                    Ok(())
                }
                b"ML" => {
                    graphics.miter_limit = miter_limit_operand(operands)?;
                    Ok(())
                }
                b"D" => {
                    let (dash, phase) = ext_gstate_dash(doc, value)?;
                    graphics.dash = dash;
                    graphics.dash_phase = phase;
                    Ok(())
                }
                b"CA" | b"ca" => {
                    let alpha = one_number(operands, "alpha constant")?;
                    if !(0.0..=1.0).contains(&alpha) {
                        return Err("alpha constant must be in [0, 1]".to_owned());
                    }
                    if key == b"CA" {
                        graphics.stroke_alpha = alpha;
                    } else {
                        graphics.fill_alpha = alpha;
                    }
                    Ok(())
                }
                b"BM" => {
                    graphics.blend_mode = BlendMode::parse(doc, value)?;
                    Ok(())
                }
                b"SMask" if value.as_name().is_ok_and(|name| name == b"None") => Ok(()),
                b"SA" | b"AIS" | b"OP" | b"op" if value.as_bool().is_ok_and(|v| !v) => Ok(()),
                b"TK" if value.as_bool().is_ok_and(|v| v) => Ok(()),
                b"OPM" if value.as_i64().is_ok_and(|v| v == 0) => Ok(()),
                _ => Err("unsupported graphics-state value for the vector renderer".to_owned()),
            }
        })();
        result.map_err(|error| {
            format!(
                "ExtGState /{} key /{}: {error}",
                String::from_utf8_lossy(name),
                String::from_utf8_lossy(key)
            )
        })?;
    }
    Ok(())
}

fn ext_gstate_dash(doc: &Document, value: &Object) -> Result<(Vec<f64>, f64), String> {
    fn resolved<'a>(doc: &'a Document, object: &'a Object) -> Result<&'a Object, String> {
        doc.dereference(object)
            .map(|(_, object)| object)
            .map_err(|error| format!("invalid dash value: {error}"))
    }
    let [pattern, phase] = value
        .as_array()
        .map_err(|error| format!("D expects [dashArray dashPhase]: {error}"))?
        .as_slice()
    else {
        return Err("D expects [dashArray dashPhase]".to_owned());
    };
    let pattern = resolved(doc, pattern)?
        .as_array()
        .map_err(|error| format!("D expects a dash array: {error}"))?;
    if pattern.len() > 64 {
        return Err("dash array exceeds 64 entries".to_owned());
    }
    let pattern = pattern
        .iter()
        .map(|entry| resolved(doc, entry).cloned())
        .collect::<Result<Vec<_>, _>>()?;
    dash_operands(&[Object::Array(pattern), resolved(doc, phase)?.clone()])
}

fn validate_ext_gstate(state: &Dictionary, name: &[u8]) -> Result<(), String> {
    for (key, _) in state.iter() {
        if key != b"Type" && key != b"SA" {
            return Err(format!(
                "ExtGState /{} contains unsupported key /{}",
                String::from_utf8_lossy(name),
                String::from_utf8_lossy(key)
            ));
        }
    }
    require_name(state, b"Type", b"ExtGState", "LilyPond ExtGState")?;
    let stroke_adjustment = state
        .get(b"SA")
        .and_then(Object::as_bool)
        .map_err(|error| format!("LilyPond ExtGState /SA is invalid: {error}"))?;
    if stroke_adjustment {
        return Err("ExtGState stroke adjustment /SA true is not admitted".to_owned());
    }
    Ok(())
}

fn find_ext_gstate<'a>(
    doc: &'a Document,
    resources: &'a Dictionary,
    name: &[u8],
) -> Result<Option<&'a Dictionary>, String> {
    let ext_gstates = match resources.get(b"ExtGState") {
        Ok(object) => dereference_dict(doc, object, "page ExtGState resources")?,
        Err(_) => return Ok(None),
    };
    let state = match ext_gstates.get(name) {
        Ok(object) => dereference_dict(doc, object, "named ExtGState")?,
        Err(_) => return Ok(None),
    };
    Ok(Some(state))
}

/// Device color values use the PDF unit interval. CMYK uses the same
/// uncalibrated subtractive approximation as the raw-image path.
pub(super) fn device_color(operator: &str, operands: &[Object]) -> Result<[u8; 3], String> {
    let component = |value: &Object| {
        let value = number(value)?;
        if value.is_finite() {
            Ok(value.clamp(0.0, 1.0))
        } else {
            Err("colour component is not finite".to_owned())
        }
    };
    let rgb = match (operator, operands) {
        ("g" | "G", [gray]) => [component(gray)?; 3],
        ("rg" | "RG", [r, g, b]) => [component(r)?, component(g)?, component(b)?],
        ("k" | "K", [c, m, y, k]) => {
            let black = component(k)?;
            [component(c)?, component(m)?, component(y)?].map(|ink| (1.0 - ink - black).max(0.0))
        }
        _ => return Err(format!("invalid {operator} color operands")),
    };
    Ok(rgb.map(|value| (255.0 * value).round() as u8))
}

fn number(object: &Object) -> Result<f64, String> {
    match object {
        Object::Integer(value) => Ok(*value as f64),
        Object::Real(value) => Ok(f64::from(*value)),
        _ => Err("PDF operand is not numeric".to_owned()),
    }
}

fn one_number(operands: &[Object], operator: &str) -> Result<f64, String> {
    let [value] = operands else {
        return Err(format!("{operator} expects one numeric operand"));
    };
    let value = number(value)?;
    if value.is_finite() {
        Ok(value)
    } else {
        Err(format!("{operator} operand is not finite"))
    }
}

fn require_no_operands(operands: &[Object], operator: &str) -> Result<(), String> {
    if operands.is_empty() {
        Ok(())
    } else {
        Err(format!("{operator} expects no operands"))
    }
}

fn point_operands(operands: &[Object], operator: &str) -> Result<Point, String> {
    let [x, y] = operands else {
        return Err(format!("{operator} expects two numeric operands"));
    };
    let point = Point {
        x: number(x)?,
        y: number(y)?,
    };
    if point.x.is_finite() && point.y.is_finite() {
        Ok(point)
    } else {
        Err(format!("{operator} point is not finite"))
    }
}

fn cubic_operands(operands: &[Object]) -> Result<[Point; 3], String> {
    let [x1, y1, x2, y2, x3, y3] = operands else {
        return Err("c expects six numeric operands".to_owned());
    };
    let points = [
        Point {
            x: number(x1)?,
            y: number(y1)?,
        },
        Point {
            x: number(x2)?,
            y: number(y2)?,
        },
        Point {
            x: number(x3)?,
            y: number(y3)?,
        },
    ];
    if points
        .iter()
        .all(|point| point.x.is_finite() && point.y.is_finite())
    {
        Ok(points)
    } else {
        Err("c contains a non-finite coordinate".to_owned())
    }
}

fn matrix_operands(operands: &[Object]) -> Result<Matrix, String> {
    let [a, b, c, d, e, f] = operands else {
        return Err("matrix operator expects six numeric operands".to_owned());
    };
    let matrix = Matrix {
        a: number(a)?,
        b: number(b)?,
        c: number(c)?,
        d: number(d)?,
        e: number(e)?,
        f: number(f)?,
    };
    if matrix.is_finite() {
        Ok(matrix)
    } else {
        Err("matrix contains a non-finite value".to_owned())
    }
}

fn dash_operands(operands: &[Object]) -> Result<(Vec<f64>, f64), String> {
    let [Object::Array(pattern), phase] = operands else {
        return Err("d expects an array and phase".to_owned());
    };
    if pattern.len() > 64 {
        return Err("dash array exceeds 64 entries".to_owned());
    }
    let mut pattern = pattern.iter().map(number).collect::<Result<Vec<_>, _>>()?;
    if pattern
        .iter()
        .any(|value| !value.is_finite() || *value < 0.0)
    {
        return Err("dash array has a negative or non-finite entry".to_owned());
    }
    if !pattern.is_empty() && pattern.iter().all(|value| *value == 0.0) {
        return Err("dash array cannot contain only zero lengths".to_owned());
    }
    if pattern.len() % 2 == 1 {
        pattern.extend_from_within(..);
    }
    let phase = number(phase)?;
    if !phase.is_finite() {
        return Err("dash phase is non-finite".to_owned());
    }
    Ok((pattern, phase))
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use lopdf::{Stream, StringFormat, dictionary};

    use super::*;
    use crate::pdf::PdfPages;

    fn render_mtdt_vector_page(
        doc: &Document,
        page_id: ObjectId,
        content: &Content<Vec<Operation>>,
        bounds: [f64; 4],
    ) -> Result<DynamicImage, String> {
        render_page(doc, page_id, content, bounds, Resolution::PagePoints)
    }

    fn operation(operator: &str, operands: Vec<Object>) -> Operation {
        Operation::new(operator, operands)
    }

    fn minimal_type1c_program() -> Vec<u8> {
        // A complete two-glyph CFF: .notdef plus /A, whose Type2 charstring is
        // a 500x700 rectangle. The PDF Encoding maps binary code 0 to /A.
        vec![
            1, 0, 4, 4, // header
            0, 1, 1, 1, 2, b'T', // Name INDEX
            0, 1, 1, 1, 5, 162, 15, 165, 17, // Top DICT: charset=23, CharStrings=26
            0, 0, // String INDEX
            0, 0, // Global Subr INDEX
            0, 0, 34, // format-0 charset: GID 1 is standard SID 34 (/A)
            0, 2, 1, 1, 2, 19, // CharStrings INDEX header and offsets
            14, // .notdef: endchar
            139, 139, 21, // /A: 0 0 rmoveto
            248, 136, 139, 139, 249, 80, 252, 136, 139, 139, 253, 80, 5,  // rectangle rlineto
            14, // endchar
        ]
    }

    fn type1c_pdf(extra_ext_gstate_key: bool) -> Vec<u8> {
        let cff = minimal_type1c_program();
        assert!(
            cff::Table::parse(&cff).is_some(),
            "constructed CFF is invalid"
        );
        let mut encoder =
            flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        encoder.write_all(&cff).expect("compress Type1C fixture");
        let compressed = encoder.finish().expect("finish Type1C compression");

        let mut doc = Document::with_version("1.7");
        let pages_id = doc.new_object_id();
        let font_file_id = doc.add_object(Stream::new(
            dictionary! {
                "Filter" => "FlateDecode",
                "Subtype" => "Type1C",
            },
            compressed,
        ));
        let descriptor_id = doc.add_object(dictionary! {
            "Type" => "FontDescriptor",
            "FontName" => "FixtureType1C",
            "FontFile3" => font_file_id,
        });
        let encoding_id = doc.add_object(dictionary! {
            "Type" => "Encoding",
            "BaseEncoding" => "WinAnsiEncoding",
            "Differences" => vec![0.into(), Object::Name(b"A".to_vec()), 32.into(), Object::Name(b"A".to_vec())],
        });
        let font_id = doc.add_object(dictionary! {
            "Type" => "Font",
            "Subtype" => "Type1",
            "BaseFont" => "FixtureType1C",
            "FirstChar" => 0,
            "LastChar" => 32,
            "Widths" => vec![Object::Integer(500); 33],
            "Encoding" => encoding_id,
            "FontDescriptor" => descriptor_id,
        });
        let mut ext_gstate = dictionary! {
            "Type" => "ExtGState",
            "SA" => false,
        };
        if extra_ext_gstate_key {
            ext_gstate.set("ca", Object::Real(0.5));
        }
        let ext_gstate_id = doc.add_object(ext_gstate);
        let resources_id = doc.add_object(dictionary! {
            "Font" => dictionary! { "F1" => font_id },
            "ExtGState" => dictionary! { "GS1" => ext_gstate_id },
        });
        let glyph = || Object::String(vec![0], StringFormat::Hexadecimal);
        let content = Content {
            operations: vec![
                operation("q", vec![]),
                operation("gs", vec![Object::Name(b"GS1".to_vec())]),
                operation("J", vec![1.into()]),
                operation("j", vec![1.into()]),
                operation("w", vec![2.into()]),
                operation("re", vec![10.into(), 10.into(), 30.into(), 10.into()]),
                operation("S", vec![]),
                operation("Q", vec![]),
                operation("BT", vec![]),
                operation("Tf", vec![Object::Name(b"F1".to_vec()), 20.into()]),
                operation("TL", vec![20.into()]),
                operation(
                    "Tm",
                    vec![1.into(), 0.into(), 0.into(), 1.into(), 20.into(), 60.into()],
                ),
                operation("TJ", vec![Object::Array(vec![glyph()])]),
                operation("ET", vec![]),
                operation("q", vec![]),
                operation("BT", vec![]),
                operation("TL", vec![10.into()]),
                operation("ET", vec![]),
                operation("Q", vec![]),
                operation("BT", vec![]),
                operation(
                    "Tm",
                    vec![1.into(), 0.into(), 0.into(), 1.into(), 20.into(), 60.into()],
                ),
                operation("'", vec![glyph()]),
                operation("ET", vec![]),
            ],
        }
        .encode()
        .expect("encode vector fixture");
        let content_id = doc.add_object(Stream::new(Dictionary::new(), content));
        let page_id = doc.add_object(dictionary! {
            "Type" => "Page",
            "Parent" => pages_id,
            "Resources" => resources_id,
            "Contents" => content_id,
            "MediaBox" => vec![0.into(), 0.into(), 100.into(), 100.into()],
        });
        doc.objects.insert(
            pages_id,
            Object::Dictionary(dictionary! {
                "Type" => "Pages",
                "Kids" => vec![page_id.into()],
                "Count" => 1,
            }),
        );
        let catalog_id = doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages_id });
        doc.trailer.set("Root", catalog_id);
        let mut bytes = Vec::new();
        doc.save_to(&mut bytes).expect("save vector fixture");
        bytes
    }

    #[test]
    fn filled_path_and_stroke_render_nonblank_at_pdf_coordinates() {
        let content = Content {
            operations: vec![
                operation("m", vec![10.into(), 10.into()]),
                operation("l", vec![30.into(), 10.into()]),
                operation("l", vec![30.into(), 30.into()]),
                operation("l", vec![10.into(), 30.into()]),
                operation("h", vec![]),
                operation("f", vec![]),
                operation("w", vec![2.into()]),
                operation("m", vec![5.into(), 40.into()]),
                operation("l", vec![45.into(), 40.into()]),
                operation("S", vec![]),
            ],
        };
        let image =
            render_mtdt_vector_page(&Document::new(), (1, 0), &content, [0.0, 0.0, 50.0, 50.0])
                .expect("render admitted paths");
        let gray = image.to_luma8();
        assert_eq!(gray.dimensions(), (50, 50));
        assert!(gray.get_pixel(20, 30).0[0] < 32, "filled square missing");
        assert!(gray.get_pixel(20, 10).0[0] < 200, "stroked line missing");
        assert_eq!(gray.get_pixel(2, 2).0[0], 255, "background is not white");
    }

    #[test]
    fn clipping_intersects_restores_and_handles_unaligned_sample_rows() {
        // 17 * 4 samples per row crosses mask words at a different offset on
        // every row. The inner clip intersects the outer one; Q restores it.
        let content = Content::decode_strict(
            b"q 2 1 12 11 re W n \
              q 5 3 4 6 re W n 1 0 0 rg 0 0 17 13 re f Q \
              0 0 1 rg 10 4 2 2 re f \
              q W n 0 1 0 rg 0 0 17 13 re f Q \
              Q 0 g 15 1 1 2 re f",
        )
        .unwrap();
        let page = render_mtdt_vector_page(&Document::new(), (1, 0), &content, [0., 0., 17., 13.])
            .unwrap()
            .into_rgb8();
        for y in 0..13 {
            for x in 0..17 {
                let page_y = 12 - y;
                let expected = if (5..9).contains(&x) && (3..9).contains(&page_y) {
                    [255, 0, 0]
                } else if (10..12).contains(&x) && (4..6).contains(&page_y) {
                    [0, 0, 255]
                } else if x == 15 && (1..3).contains(&page_y) {
                    [0; 3]
                } else {
                    [255; 3]
                };
                assert_eq!(page.get_pixel(x, y).0, expected, "pixel ({x}, {y})");
            }
        }
    }

    #[test]
    fn clipping_intersection_cannot_reopen_previously_excluded_samples() {
        let content =
            Content::decode_strict(b"1 1 6 6 re W n 5 3 7 7 re W n 0 0 17 13 re f").unwrap();
        let page = render_mtdt_vector_page(&Document::new(), (1, 0), &content, [0., 0., 17., 13.])
            .unwrap()
            .into_luma8();
        for y in 0..13 {
            for x in 0..17 {
                let expected = if (5..7).contains(&x) && (3..7).contains(&(12 - y)) {
                    0
                } else {
                    255
                };
                assert_eq!(page.get_pixel(x, y).0[0], expected, "pixel ({x}, {y})");
            }
        }
    }

    #[test]
    fn clipping_fill_rules_preserve_even_odd_holes() {
        for (operator, center) in [("W", 0), ("W*", 255)] {
            let content = Content::decode_strict(
                format!("1 1 14 10 re 5 4 6 4 re {operator} n 0 0 17 13 re f").as_bytes(),
            )
            .unwrap();
            let page =
                render_mtdt_vector_page(&Document::new(), (1, 0), &content, [0., 0., 17., 13.])
                    .unwrap()
                    .into_luma8();
            assert_eq!(page.get_pixel(7, 6).0[0], center, "{operator} center");
            assert_eq!(page.get_pixel(3, 6).0[0], 0, "{operator} outer ring");
            assert_eq!(page.get_pixel(0, 6).0[0], 255, "{operator} outside");
        }
    }

    #[test]
    fn clipping_takes_effect_after_the_ending_operator_paints() {
        let content =
            Content::decode_strict(b"4 w 4 4 8 8 re W S 1 0 0 rg 0 0 16 16 re f").unwrap();
        let page = render_mtdt_vector_page(&Document::new(), (1, 0), &content, [0., 0., 16., 16.])
            .unwrap()
            .into_rgb8();
        assert_eq!(
            page.get_pixel(3, 8).0,
            [0; 3],
            "outer half of stroke is painted before clipping"
        );
        assert_eq!(
            page.get_pixel(5, 8).0,
            [255, 0, 0],
            "later fill uses the new clip"
        );
        assert_eq!(
            page.get_pixel(1, 8).0,
            [255; 3],
            "outside both stroke and clip"
        );
    }

    #[test]
    fn clipping_closes_subpaths_and_keeps_the_original_transform() {
        let content = Content::decode_strict(
            b"1 0 0 1 3 2 cm 0 0 m 6 0 l 6 5 l 0 5 l W n \
              1 0 0 1 20 20 cm -100 -100 200 200 re f",
        )
        .unwrap();
        let page = render_mtdt_vector_page(&Document::new(), (1, 0), &content, [0., 0., 17., 13.])
            .unwrap()
            .into_luma8();
        for y in 0..13 {
            for x in 0..17 {
                let expected = if (3..9).contains(&x) && (2..7).contains(&(12 - y)) {
                    0
                } else {
                    255
                };
                assert_eq!(page.get_pixel(x, y).0[0], expected, "pixel ({x}, {y})");
            }
        }
    }

    #[test]
    fn clipping_applies_to_embedded_glyphs_through_public_pdf_renderer() {
        let mut doc = Document::load_mem(&type1c_pdf(false)).unwrap();
        let page_id = doc.get_pages()[&1];
        let mut content = b"0 0 25 100 re W n\n".to_vec();
        content.extend(doc.get_page_content(page_id).unwrap());
        let stream = doc.add_object(Stream::new(Dictionary::new(), content));
        doc.get_dictionary_mut(page_id)
            .unwrap()
            .set("Contents", stream);
        let mut bytes = Vec::new();
        doc.save_to(&mut bytes).unwrap();
        let page = PdfPages::from_bytes(&bytes)
            .unwrap()
            .render(0)
            .unwrap()
            .into_luma8();
        assert_eq!(
            page.get_pixel(22, 32).0[0],
            0,
            "left half of embedded glyph"
        );
        assert_eq!(page.get_pixel(27, 32).0[0], 255, "right half is clipped");
        assert!(
            page.enumerate_pixels()
                .all(|(x, _, pixel)| x < 25 || pixel.0[0] == 255)
        );
    }

    #[test]
    fn clipping_refuses_unterminated_or_malformed_sequences() {
        for bytes in [
            b"0 0 4 4 re W".as_slice(),
            b"W 1 0 0 1 0 0 cm n",
            b"1 W n",
            b"W W* n",
        ] {
            let content = Content::decode_strict(bytes).unwrap();
            assert!(
                render_mtdt_vector_page(&Document::new(), (1, 0), &content, [0., 0., 8., 8.],)
                    .is_err(),
                "accepted {:?}",
                String::from_utf8_lossy(bytes)
            );
        }
    }

    #[test]
    fn clipping_memory_counts_unique_live_masks_and_the_replacement() {
        let mask = Arc::new(ClipMask {
            words: vec![u64::MAX],
        });
        let mut graphics = GraphicsState {
            clip: Some(mask),
            ..GraphicsState::default()
        };
        let stack = vec![(graphics.clone(), TextState::default().persistent()); 64];
        let ink_bytes = MAX_VECTOR_WORKING_BYTES as usize - 16;
        check_clip_memory(ink_bytes, 8, &graphics, &stack).unwrap();
        graphics.clip = Some(Arc::new(ClipMask { words: vec![0] }));
        assert!(check_clip_memory(ink_bytes, 8, &graphics, &stack).is_err());
        check_clip_memory(ink_bytes, 8, &graphics, &[]).unwrap();
    }

    #[test]
    fn graphics_stack_preserves_fill_stroke_and_white_overpaint() {
        let content = Content::decode_strict(
            b"1 0 0 rg 0 0 12 12 re f q 1 g 2 2 8 8 re f \
              0 0 1 RG 2 w 3 6 m 9 6 l S Q 4 3 2 2 re f",
        )
        .unwrap();
        let page = render_mtdt_vector_page(&Document::new(), (1, 0), &content, [0., 0., 12., 12.])
            .unwrap()
            .into_rgb8();
        assert_eq!(page.get_pixel(0, 0).0, [255, 0, 0]);
        assert_eq!(page.get_pixel(2, 2).0, [255; 3]);
        assert_eq!(page.get_pixel(5, 5).0, [0, 0, 255]);
        assert_eq!(page.get_pixel(4, 8).0, [255, 0, 0]);

        let cmyk =
            Content::decode_strict(b"0.25 0.5 0 0.25 k 0 1 0 0 K 0 0 8 8 re f 2 w 4 1 m 4 7 l S")
                .unwrap();
        let cmyk = render_mtdt_vector_page(&Document::new(), (1, 0), &cmyk, [0., 0., 8., 8.])
            .unwrap()
            .into_rgb8();
        assert_eq!(
            cmyk.get_pixel(1, 4).0,
            [128, 64, 191],
            "CMYK fill and black ink"
        );
        assert_eq!(
            cmyk.get_pixel(4, 4).0,
            [255, 0, 255],
            "independent CMYK stroke"
        );

        for bad in ["0 1 1 k", "1 0 0 K"] {
            let content = Content::decode_strict(bad.as_bytes()).unwrap();
            let error =
                render_mtdt_vector_page(&Document::new(), (1, 0), &content, [0., 0., 1., 1.])
                    .expect_err("CMYK requires all four components");
            assert!(error.contains("color operands"), "{error}");
        }

        let gray = Content::decode_strict(b"0.5 g 0 0 2 2 re f").unwrap();
        let gray =
            render_mtdt_vector_page(&Document::new(), (1, 0), &gray, [0., 0., 2., 2.]).unwrap();
        assert_eq!(gray.color(), image::ColorType::L8);
        assert_eq!(gray.into_luma8().get_pixel(0, 0).0, [128]);
    }

    #[test]
    fn unknown_operator_refuses_with_exact_operation_context() {
        let content = Content {
            operations: vec![operation("UnsupportedPaint", vec![])],
        };
        let error =
            render_mtdt_vector_page(&Document::new(), (1, 0), &content, [0.0, 0.0, 10.0, 10.0])
                .expect_err("unknown paint must refuse");
        assert!(error.contains("operation 0 (UnsupportedPaint)"), "{error}");
        assert!(error.contains("outside the admitted MTDT"), "{error}");
    }

    #[test]
    fn ocr_resolution_respects_the_output_budget_on_large_sheets() {
        let (letter, _) = Resolution::Ocr.sampling(612., 792.);
        assert_eq!(letter * 72., 300.);
        for (width, height) in [(1400., 1400.), (4000., 4000.), (12000., 200.)] {
            let (scale, _) = Resolution::Ocr.sampling(width, height);
            assert!(scale >= 1.);
            let pixels = (width * scale).ceil() * (height * scale).ceil();
            assert!(pixels <= MAX_VECTOR_OUTPUT_PIXELS as f64);
        }
    }

    #[test]
    fn page_pixel_budget_fails_before_allocation() {
        let error = SupersampledRaster::new(
            [0.0, 0.0, 10_000.0, 10_000.0],
            false,
            Resolution::PagePoints,
        )
        .err()
        .expect("oversized page must refuse");
        assert!(error.contains("output pixels"), "{error}");
    }

    #[test]
    fn cid_width_runs_use_pdf_defaults_ranges_and_arrays_without_overlap() {
        let descendant = dictionary! {
            "DW" => 700,
            "W" => vec![
                1.into(),
                Object::Array(vec![250.into(), 300.into()]),
                10.into(),
                12.into(),
                400.into(),
            ],
        };
        let widths = parse_cid_widths(&Document::new(), &descendant).expect("parse CID widths");
        assert_eq!(widths.get(0), 700.0);
        assert_eq!(widths.get(1), 250.0);
        assert_eq!(widths.get(2), 300.0);
        assert_eq!(widths.get(10), 400.0);
        assert_eq!(widths.get(12), 400.0);
        assert_eq!(widths.get(13), 700.0);

        let duplicate = dictionary! {
            "W" => vec![
                1.into(),
                Object::Array(vec![250.into(), 300.into()]),
                2.into(),
                2.into(),
                400.into(),
            ],
        };
        let error = parse_cid_widths(&Document::new(), &duplicate)
            .expect_err("duplicate CID widths must refuse");
        assert!(error.contains("assigns CID 2 more than once"), "{error}");
    }

    #[test]
    fn win_ansi_base_covers_extended_codes_before_differences_override() {
        let encoding = dictionary! {
            "Type" => "Encoding",
            "BaseEncoding" => "WinAnsiEncoding",
        };
        let font = dictionary! { "Encoding" => encoding };
        let names = parse_simple_type1_encoding(&Document::new(), &font)
            .expect("parse complete WinAnsi base");
        assert_eq!(names[0x7f].as_deref(), Some("bullet"));
        assert_eq!(names[0x80].as_deref(), Some("Euro"));
        assert_eq!(names[0x91].as_deref(), Some("quoteleft"));
        assert_eq!(names[0xa0].as_deref(), Some("space"));
        assert_eq!(names[0xff].as_deref(), Some("ydieresis"));
    }

    #[test]
    fn type1_named_win_ansi_encoding_accepts_direct_and_indirect_names_only() {
        let direct_font = dictionary! {
            "Encoding" => Object::Name(b"WinAnsiEncoding".to_vec()),
        };
        let direct = parse_simple_type1_encoding(&Document::new(), &direct_font)
            .expect("direct /WinAnsiEncoding name is a legal Type1 encoding");

        let mut indirect_doc = Document::with_version("1.7");
        let indirect_encoding = indirect_doc.add_object(Object::Name(b"WinAnsiEncoding".to_vec()));
        let indirect_font = dictionary! { "Encoding" => indirect_encoding };
        let indirect = parse_simple_type1_encoding(&indirect_doc, &indirect_font)
            .expect("indirect /WinAnsiEncoding name is a legal Type1 encoding");

        assert_eq!(direct, indirect);
        assert_eq!(direct[0x20].as_deref(), Some("space"));
        assert_eq!(direct[0x41].as_deref(), Some("A"));
        assert_eq!(direct[0x80].as_deref(), Some("Euro"));

        for wrong_name in [b"MacRomanEncoding".as_slice(), b"MacExpertEncoding"] {
            let wrong_font = dictionary! {
                "Encoding" => Object::Name(wrong_name.to_vec()),
            };
            let error = parse_simple_type1_encoding(&Document::new(), &wrong_font)
                .expect_err("unreviewed named Type1 encoding must refuse");
            assert!(error.contains("expected /WinAnsiEncoding"), "{error}");
        }

        let wrong_type = dictionary! { "Encoding" => Object::Integer(7) };
        let error = parse_simple_type1_encoding(&Document::new(), &wrong_type)
            .expect_err("non-name, non-dictionary Type1 encoding must refuse");
        assert!(error.contains("must be /WinAnsiEncoding"), "{error}");
    }

    #[test]
    fn stroke_semantics_handle_hairlines_scaled_dashes_and_refuse_shear() {
        let content = Content {
            operations: vec![
                operation("w", vec![0.into()]),
                operation("m", vec![1.into(), 5.into()]),
                operation("l", vec![9.into(), 5.into()]),
                operation("S", vec![]),
            ],
        };
        let image =
            render_mtdt_vector_page(&Document::new(), (1, 0), &content, [0.0, 0.0, 10.0, 10.0])
                .expect("render device hairline")
                .to_luma8();
        assert!(
            image.pixels().any(|pixel| pixel.0[0] < 128),
            "device hairline disappeared"
        );

        let graphics = GraphicsState {
            ctm: Matrix {
                a: 2.0,
                b: 0.0,
                c: 0.0,
                d: -2.0,
                e: 0.0,
                f: 0.0,
            },
            line_width: 2.0,
            dash: vec![1.0, 2.0],
            dash_phase: 1.0,
            ..GraphicsState::default()
        };
        let (width, dash, phase) =
            page_space_stroke_parameters(&graphics).expect("scale similarity stroke");
        assert_eq!(width, 4.0);
        assert_eq!(dash, vec![2.0, 4.0]);
        assert_eq!(phase, 2.0);

        let unsupported = Content {
            operations: vec![
                operation(
                    "cm",
                    vec![2.into(), 0.into(), 0.into(), 1.into(), 0.into(), 0.into()],
                ),
                operation("w", vec![1.into()]),
                operation("m", vec![1.into(), 5.into()]),
                operation("l", vec![9.into(), 5.into()]),
                operation("S", vec![]),
            ],
        };
        let error = render_mtdt_vector_page(
            &Document::new(),
            (1, 0),
            &unsupported,
            [0.0, 0.0, 20.0, 10.0],
        )
        .expect_err("anisotropic stroke must refuse");
        assert!(error.contains("operation 4 (S)"), "{error}");
        assert!(error.contains("anisotropic scale or shear"), "{error}");
    }

    #[test]
    fn odd_dash_arrays_double_and_text_operators_require_bt_et() {
        let (pattern, phase) = dash_operands(&[Object::Array(vec![3.into()]), 4.into()])
            .expect("normalize odd dash array");
        assert_eq!(pattern, vec![3.0, 3.0]);
        let cursor = DashCursor::new(&pattern, phase).expect("position dash cursor");
        assert!(!cursor.ink, "phase in doubled half must begin with a gap");
        assert_eq!(cursor.remaining, 2.0);
        let all_zero = dash_operands(&[Object::Array(vec![0.into()]), 0.into()])
            .expect_err("all-zero dash must refuse");
        assert!(all_zero.contains("only zero"), "{all_zero}");

        let content = Content {
            operations: vec![operation(
                "Tj",
                vec![Object::String(vec![0], StringFormat::Hexadecimal)],
            )],
        };
        let error =
            render_mtdt_vector_page(&Document::new(), (1, 0), &content, [0.0, 0.0, 10.0, 10.0])
                .expect_err("text show outside BT must refuse");
        assert!(error.contains("operation 0 (Tj)"), "{error}");
        assert!(error.contains("outside BT/ET"), "{error}");
    }

    #[test]
    fn text_marked_content_is_raster_neutral_but_strictly_balanced() {
        let content = Content {
            operations: vec![
                operation("BT", vec![]),
                operation(
                    "BDC",
                    vec![
                        Object::Name(b"Span".to_vec()),
                        dictionary! { "ActualText" => Object::string_literal("mf") }.into(),
                    ],
                ),
                operation("BMC", vec![Object::Name(b"Artifact".to_vec())]),
                operation("EMC", vec![]),
                operation("EMC", vec![]),
                operation("ET", vec![]),
            ],
        };
        render_mtdt_vector_page(&Document::new(), (1, 0), &content, [0.0, 0.0, 10.0, 10.0])
            .expect("balanced text marked content is metadata, not unsupported paint");

        let outside = Content {
            operations: vec![
                operation(
                    "BDC",
                    vec![Object::Name(b"Span".to_vec()), Dictionary::new().into()],
                ),
                operation("BT", vec![]),
                operation("ET", vec![]),
                operation("EMC", vec![]),
            ],
        };
        render_mtdt_vector_page(&Document::new(), (1, 0), &outside, [0.0, 0.0, 10.0, 10.0])
            .expect("marked content can enclose a complete text object");

        let crossing = Content {
            operations: vec![
                operation("BMC", vec![Object::Name(b"Tx".to_vec())]),
                operation("BT", vec![]),
                operation("EMC", vec![]),
                operation("ET", vec![]),
            ],
        };
        let error =
            render_mtdt_vector_page(&Document::new(), (1, 0), &crossing, [0.0, 0.0, 10.0, 10.0])
                .expect_err("marked content must not cross a text-object boundary");
        assert!(error.contains("crosses a text-object boundary"), "{error}");

        let optional = Content {
            operations: vec![
                operation(
                    "BDC",
                    vec![Object::Name(b"OC".to_vec()), Dictionary::new().into()],
                ),
                operation("EMC", vec![]),
            ],
        };
        let error =
            render_mtdt_vector_page(&Document::new(), (1, 0), &optional, [0.0, 0.0, 10.0, 10.0])
                .expect_err("optional content needs a visibility evaluator");
        assert!(error.contains("optional marked content"), "{error}");

        let unbalanced = Content {
            operations: vec![
                operation("BT", vec![]),
                operation("EMC", vec![]),
                operation("ET", vec![]),
            ],
        };
        let error = render_mtdt_vector_page(
            &Document::new(),
            (1, 0),
            &unbalanced,
            [0.0, 0.0, 10.0, 10.0],
        )
        .expect_err("unmatched EMC must refuse");
        assert!(error.contains("EMC has no matching"), "{error}");
    }

    #[test]
    fn cumulative_page_budget_counts_transient_paths_and_glyphs() {
        let path = PaintPath {
            contours: vec![Contour::default()],
            segment_count: 1,
        };
        let mut budget = RenderBudget {
            path_segments: MAX_VECTOR_PATH_SEGMENTS,
            ..RenderBudget::default()
        };
        let error = budget
            .charge_complete_path(&path)
            .expect_err("cumulative path overflow must refuse");
        assert!(error.contains("cumulative"), "{error}");

        let mut budget = RenderBudget {
            glyphs: MAX_VECTOR_GLYPHS,
            ..RenderBudget::default()
        };
        let error = budget
            .charge_glyph()
            .expect_err("cumulative glyph overflow must refuse");
        assert!(error.contains("glyph limit"), "{error}");
    }

    #[test]
    fn lilypond_score_renders_from_page_content_without_a_scan() {
        let bytes = include_bytes!("../tests/fixtures/lilypond_selectable_text.pdf");
        let pages = PdfPages::from_bytes(bytes).unwrap();
        assert!(pages.render_scan(0).unwrap().is_none());
        let score = pages.render(0).unwrap().into_luma8();
        assert_eq!(score.dimensions(), (596, 842));
        // The title, score systems and footer occupy all eight horizontal bands.
        for band in 0..8 {
            let y0 = band * score.height() as usize / 8;
            let y1 = (band + 1) * score.height() as usize / 8;
            let w = score.width() as usize;
            assert!(
                score.as_raw()[y0 * w..y1 * w]
                    .iter()
                    .filter(|&&v| v < 180)
                    .count()
                    > 500
            );
        }
    }

    #[test]
    fn simple_truetype_encodings_match_the_same_cid_outlines_and_positions() {
        // Four pages built from the same two-glyph font as the CID reference:
        // WinAnsi, WinAnsi Differences (post name and word spacing), a raw
        // Macintosh subset cmap, and a Windows symbol cmap at U+F000.
        let pages =
            PdfPages::from_bytes(include_bytes!("../tests/fixtures/simple_truetype.pdf")).unwrap();
        let reference =
            PdfPages::from_bytes(include_bytes!("../tests/fixtures/mapped_truetype.pdf"))
                .unwrap()
                .render(0)
                .unwrap()
                .into_luma8();
        assert_eq!(pages.len(), 4);
        assert!(reference.as_raw().contains(&0));
        for i in 0..pages.len() {
            assert_eq!(
                pages.render(i).unwrap().into_luma8(),
                reference,
                "page {}",
                i + 1
            );
        }
    }

    #[test]
    fn compressed_truetype_and_cid_maps_render_at_declared_pdf_widths() {
        let bytes = include_bytes!("../tests/fixtures/mapped_truetype.pdf");
        let pages = PdfPages::from_bytes(bytes).unwrap();
        let mapped = pages.render(0).unwrap().into_luma8();
        let identity = pages.render(1).unwrap().into_luma8();
        assert_eq!(mapped, identity);
        assert_eq!(mapped.dimensions(), (80, 40));
        assert_eq!(mapped.get_pixel(12, 22).0, [0]);
        assert_eq!(mapped.get_pixel(32, 27).0, [0]);
        assert_eq!(mapped.get_pixel(32, 15).0, [255]);
        assert_eq!(mapped.get_pixel(25, 26).0, [255]);
    }

    fn pages_with_text_content(pdf: &[u8], content: &[u8]) -> PdfPages {
        let mut doc = Document::load_mem(pdf).unwrap();
        let page_id = doc.get_pages()[&1];
        let stream = doc.add_object(Stream::new(Dictionary::new(), content.to_vec()));
        doc.get_dictionary_mut(page_id)
            .unwrap()
            .set("Contents", stream);
        let mut bytes = Vec::new();
        doc.save_to(&mut bytes).unwrap();
        PdfPages::from_bytes(&bytes).unwrap()
    }

    fn render_with_text_content(pdf: &[u8], content: &[u8]) -> GrayImage {
        pages_with_text_content(pdf, content)
            .render(0)
            .unwrap()
            .into_luma8()
    }

    fn assert_text_clip_matches_paths(pdf: &[u8], text: &[u8], paths: &[u8]) {
        let actual = pages_with_text_content(pdf, text);
        let expected = pages_with_text_content(pdf, paths);
        assert_eq!(actual.render(0).unwrap(), expected.render(0).unwrap());
        assert_eq!(
            actual.render_for_ocr(0).unwrap(),
            expected.render_for_ocr(0).unwrap()
        );
    }

    #[test]
    fn simple_font_text_layout_matches_explicit_glyph_positions() {
        let pdf = type1c_pdf(false);
        // Code 0x20 is mapped to visible /A so word spacing is independently
        // observable. At 150% scaling the ordinary advance is 9, space is 12,
        // and the -200 TJ adjustment adds 3.
        let layout = br#"
            150 Tz 4 Ts
            BT /F1 10 Tf 1 0 0 1 6 80 Tm 0 -10 TD T*
            2 1 <002000> " [-200 <00>] TJ ET
            q 50 Tz -9 Ts 3 Tc 5 Tw Q
            BT 1 0 0 1 6 20 Tm <2000> Tj ET
        "#;
        let positioned = b"
            BT /F1 10 Tf
            1.5 0 0 1 6 54 Tm <00> Tj
            1.5 0 0 1 15 54 Tm <00> Tj
            1.5 0 0 1 27 54 Tm <00> Tj
            1.5 0 0 1 39 54 Tm <00> Tj
            1.5 0 0 1 6 24 Tm <00> Tj
            1.5 0 0 1 18 24 Tm <00> Tj ET";
        let expected = render_with_text_content(&pdf, positioned);
        assert!(expected.as_raw().contains(&0));
        assert_eq!(render_with_text_content(&pdf, layout), expected);
    }

    #[test]
    fn identity_h_two_byte_space_does_not_receive_word_spacing() {
        let pdf = include_bytes!("../tests/fixtures/mapped_truetype.pdf");
        let layout = b"BT /F 20 Tf 1 0 0 1 4 8 Tm 50 Tz 120 Tw 2 Tc 5 Ts <004100200042> Tj ET";
        let positioned = b"BT /F 20 Tf
            0.5 0 0 1 4 13 Tm <0041> Tj
            0.5 0 0 1 15 13 Tm <0020> Tj
            0.5 0 0 1 26 13 Tm <0042> Tj ET";
        let expected = render_with_text_content(pdf, positioned);
        assert!(expected.as_raw().contains(&0));
        assert_eq!(render_with_text_content(pdf, layout), expected);
    }

    #[test]
    fn text_render_modes_use_graphics_state_and_keep_invisible_advances() {
        let pdf = type1c_pdf(false);
        let layout = b"
            2 w 0.5 g 0 G BT /F1 20 Tf 8 70 Td
            1 Tr <00> Tj 2 Tr <00> Tj 3 Tr <00> Tj 0 Tr <00> Tj ET
            1 Tr q 3 Tr Q BT 12 30 Td <00> Tj ET";
        // The fixture's glyph is a 500x700 design-unit rectangle. The
        // invisible glyph must advance by 10 points while leaving no ink.
        let paths = b"
            2 w 0.5 g 0 G
            8 70 10 14 re S 18 70 10 14 re B 38 70 10 14 re f
            12 30 10 14 re S";
        let expected = render_with_text_content(&pdf, paths);
        let page = render_with_text_content(&pdf, layout);
        for (x, y, gray) in [
            (8, 22, 0),
            (12, 22, 255), // stroke only
            (18, 22, 0),
            (24, 22, 128), // stroke and fill
            (32, 22, 255),
            (42, 22, 128), // invisible advance, then fill
            (12, 62, 0),
            (17, 62, 255), // restored stroke-only mode
        ] {
            assert_eq!(page.get_pixel(x, y), expected.get_pixel(x, y));
            assert_eq!(page.get_pixel(x, y).0, [gray]);
        }
    }

    #[test]
    fn clipping_text_modes_paint_before_clipping_and_restore_with_q() {
        let pdf = type1c_pdf(false);
        for mode in 4..=7 {
            let text = format!(
                "q 2 w 0.5 g 0 G BT /F1 20 Tf 8 70 Td {mode} Tr <00> Tj ET
                 0.75 g 0 0 13 100 re f Q 0 g 60 10 10 10 re f"
            );
            let paths = format!(
                "q 2 w 0.5 g 0 G BT /F1 20 Tf 8 70 Td {} Tr <00> Tj ET
                 8 70 10 14 re W n 0.75 g 0 0 13 100 re f Q 0 g 60 10 10 10 re f",
                mode - 4,
            );
            // In modes 5/6 the outer stroke survives ET, while subsequent
            // paint is constrained to the filled outline, not the stroke.
            // The existing nonclipping mode supplies the exact glyph paint;
            // the subsequent explicit path independently supplies its clip.
            assert_text_clip_matches_paths(&pdf, text.as_bytes(), paths.as_bytes());
        }
    }

    #[test]
    fn text_clip_accumulates_glyphs_and_defers_intersection_until_et() {
        let pdf = type1c_pdf(false);
        assert_text_clip_matches_paths(
            &pdf,
            b"q 2 w 0.4 g 0 G BT /F1 20 Tf 10 60 Td
              4 Tr <00> Tj 5 Tr [-500 <00>] TJ 6 Tr <00> Tj ET
              0.75 g 0 0 100 65 re f Q",
            b"q 2 w 0.4 g 0 G BT /F1 20 Tf 10 60 Td
              0 Tr <00> Tj 1 Tr [-500 <00>] TJ 2 Tr <00> Tj ET
              10 60 10 14 re 30 60 10 14 re 40 60 10 14 re W n
              0.75 g 0 0 100 65 re f Q",
        );
    }

    #[test]
    fn text_clip_uses_layout_transforms_and_intersects_the_existing_clip() {
        let pdf = type1c_pdf(false);
        assert_text_clip_matches_paths(
            &pdf,
            br#"q 10 0 30 100 re W n 1 0 0 1 3 5 cm 150 Tz 4 Ts
                BT /F1 10 Tf 1 0 0 1 6 80 Tm 0 -10 TD T* 7 Tr
                2 1 <002000> " [-200 <00>] TJ
                1 0 0 1 6 20 Tm <2000> Tj ET 0 0 100 100 re f Q"#,
            b"q 10 0 30 100 re W n 1 0 0 1 3 5 cm
              6 54 7.5 7 re 15 54 7.5 7 re 27 54 7.5 7 re 39 54 7.5 7 re
              6 24 7.5 7 re 18 24 7.5 7 re W n 0 0 100 100 re f Q",
        );
        // Glyph transforms may also reflect/shear/rotate, independently of
        // the page CTM. All outlines retain the transform at show time.
        assert_text_clip_matches_paths(
            &pdf,
            b"q BT /F1 20 Tf 7 Tr
              0 1 -1 0 30 20 Tm <00> Tj
              1 0.5 0.25 1 50 40 Tm <00> Tj ET 0 0 100 100 re f Q",
            b"q 30 20 m 30 30 l 16 30 l 16 20 l h
              50 40 m 60 45 l 63.5 59 l 53.5 54 l h W n 0 0 100 100 re f Q",
        );
    }

    #[test]
    fn text_clip_combines_all_glyphs_with_nonzero_winding() {
        let pdf = type1c_pdf(false);
        let text = b"q BT /F1 40 Tf 7 Tr 1 0 0 1 20 40 Tm <00> Tj
                     -1 0 0 1 50 40 Tm <00> Tj ET 0 0 100 100 re f Q";
        assert_text_clip_matches_paths(
            &pdf,
            text,
            b"q 20 40 20 28 re 50 40 -20 28 re W n 0 0 100 100 re f Q",
        );
        let image = render_with_text_content(&pdf, text);
        assert_eq!(image.get_pixel(25, 50)[0], 0);
        assert_eq!(image.get_pixel(35, 50)[0], 255, "opposite windings cancel");
        assert_eq!(image.get_pixel(45, 50)[0], 0);
    }

    fn standard_text_pdf() -> Vec<u8> {
        let mut doc = Document::load_mem(&type1c_pdf(false)).unwrap();
        let page = doc.get_pages()[&1];
        let mut resources = page_resources(&doc, page).unwrap().unwrap().clone();
        resources.set("Font", dictionary! {
            "F1" => dictionary! { "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica" },
        });
        doc.get_dictionary_mut(page)
            .unwrap()
            .set("Resources", resources);
        let mut bytes = Vec::new();
        doc.save_to(&mut bytes).unwrap();
        bytes
    }

    #[test]
    fn text_clip_preserves_curved_glyph_holes_and_truetype_outlines() {
        let pdf = standard_text_pdf();
        let filled = b"BT /F1 60 Tf 20 20 Td (O) Tj ET";
        let clipped = b"BT /F1 60 Tf 7 Tr 20 20 Td (O) Tj ET 0 0 100 100 re f";
        assert_text_clip_matches_paths(&pdf, clipped, filled);
        let image = render_with_text_content(&pdf, clipped);
        assert!(image.as_raw().contains(&0));
        assert_eq!(image.get_pixel(42, 55)[0], 255, "O must retain its counter");

        let truetype = include_bytes!("../tests/fixtures/mapped_truetype.pdf");
        assert_text_clip_matches_paths(
            truetype,
            b"BT /F 20 Tf 7 Tr 4 8 Td <004100200042> Tj ET 0 0 80 40 re f",
            b"BT /F 20 Tf 4 8 Td <004100200042> Tj ET",
        );
    }

    #[test]
    fn text_clip_geometry_is_independent_of_alpha() {
        let states = dictionary! {
            "Invisible" => dictionary! { "ca" => 0, "CA" => 0 },
            "Opaque" => dictionary! { "ca" => 1, "CA" => 1 },
        };
        for mode in 4..=7 {
            let content = format!(
                "/Invisible gs BT /F1 20 Tf {mode} Tr 20 30 Td <00> Tj ET
                 /Opaque gs 0 0 100 100 re f"
            );
            let pdf = pdf_with_states(
                Document::load_mem(&type1c_pdf(false)).unwrap(),
                states.clone(),
                content.as_bytes(),
            );
            let actual = PdfPages::from_bytes(&pdf).unwrap();
            let expected = pages_with_text_content(&type1c_pdf(false), b"20 30 10 14 re f");
            assert_eq!(actual.render(0).unwrap(), expected.render(0).unwrap());
            assert_eq!(
                actual.render_for_ocr(0).unwrap(),
                expected.render_for_ocr(0).unwrap()
            );
        }
    }

    #[test]
    fn empty_text_clips_preserve_coverage_but_degenerate_outlines_clip_to_empty() {
        let pdf = standard_text_pdf();
        for text in [
            b"7 Tr BT ET 0 0 100 100 re f".as_slice(),
            b"BT /F1 20 Tf 7 Tr () Tj ET 0 0 100 100 re f",
            b"BT /F1 20 Tf 7 Tr 20 30 Td (   ) Tj ET 0 0 100 100 re f",
        ] {
            assert_text_clip_matches_paths(&pdf, text, b"0 0 100 100 re f");
        }
        assert_text_clip_matches_paths(
            &type1c_pdf(false),
            b"BT /F1 20 Tf 7 Tr 0 Tz 20 30 Td <00> Tj ET 0 0 100 100 re f",
            b"1 g 0 0 100 100 re f",
        );
    }

    #[test]
    fn clipping_text_rejects_invalid_mode_transitions_and_unbalanced_objects() {
        for text in [
            b"BT 7 Tr 0 Tr ET".as_slice(),
            b"4 Tr BT 3 Tr ET",
            b"BT 5 Tr q 0 Tr Q ET",
            b"q 0 Tr BT 7 Tr Q ET",
            b"BT 7 Tr",
            b"BT 8 Tr ET",
            b"BT -1 Tr ET",
            b"BT 4.0 Tr ET",
        ] {
            let content = Content::decode_strict(text).unwrap();
            assert!(
                render_mtdt_vector_page(&Document::new(), (1, 0), &content, [0., 0., 8., 8.],)
                    .is_err(),
                "accepted {}",
                String::from_utf8_lossy(text)
            );
        }
        let content = Content::decode_strict(b"7 Tr BT 4 Tr 5 Tr 6 Tr 7 Tr ET 0 Tr BT ET").unwrap();
        render_mtdt_vector_page(&Document::new(), (1, 0), &content, [0., 0., 8., 8.]).unwrap();
    }

    #[test]
    fn text_clip_preflights_paint_scratch_and_retained_geometry_before_painting() {
        let mut raster =
            SupersampledRaster::new([0., 0., 8., 8.], false, Resolution::PagePoints).unwrap();
        let graphics = GraphicsState {
            text_paint: TextPaint::FillClip,
            ..GraphicsState::default()
        };
        let mut clip = TextClip::begin(&raster, &graphics, &[]).unwrap();
        let rectangle = || {
            let mut path = PaintPath::default();
            append_rectangle(
                &mut path,
                Matrix::IDENTITY,
                &[1.into(), 1.into(), 4.into(), 4.into()],
            )
            .unwrap();
            path
        };
        clip.append(rectangle()).unwrap();
        let glyph = rectangle();
        clip.available_bytes = clip.point_bytes
            + (clip.path.contours.capacity() + glyph.contours.capacity()) * size_of::<Contour>()
            + glyph
                .contours
                .iter()
                .map(|c| c.points.capacity() * size_of::<Point>())
                .sum::<usize>();
        clip.check_glyph_paint(&glyph, false).unwrap();
        let mut text = TextState::default();
        let fonts = BTreeMap::new();
        let mut budget = RenderBudget::default();
        let mut context = TextRenderContext {
            scoped_fonts: &fonts,
            graphics: &graphics,
            text: &mut text,
            raster: &mut raster,
            budget: &mut budget,
            clip: &mut clip,
        };
        assert!(
            context
                .paint_glyph(glyph)
                .unwrap_err()
                .contains("text clipping needs")
        );
        assert!(
            raster.ink.iter().all(|&sample| sample == 0),
            "budget must fail before paint"
        );
        assert_eq!(clip.path.contours.len(), 1);

        let mut clip = TextClip::begin(&raster, &graphics, &[]).unwrap();
        clip.available_bytes = clip.mask_bytes;
        assert!(
            clip.append(rectangle()).is_err(),
            "geometry and new mask must fit together"
        );
        assert!(clip.path.contours.is_empty());
        assert_eq!(clip.point_bytes, 0);
        assert!(clip.required_bytes(usize::MAX, 1, 1, 0).is_err());

        let mut clip = TextClip::begin(&raster, &graphics, &[]).unwrap();
        clip.path.segment_count = MAX_VECTOR_PATH_SEGMENTS;
        assert!(clip.append(rectangle()).unwrap_err().contains("complexity"));
    }

    #[test]
    fn form_text_clip_stays_inside_its_bbox_and_restores_caller_text_mode() {
        let base = type1c_pdf(false);
        let mut doc = Document::load_mem(&base).unwrap();
        let page = doc.get_pages()[&1];
        let mut resources = page_resources(&doc, page).unwrap().unwrap().clone();
        let form = doc.add_object(Stream::new(
            dictionary! {
                "Type" => "XObject", "Subtype" => "Form",
                "BBox" => vec![0.into(), 0.into(), 25.into(), 100.into()],
                "Matrix" => vec![1.into(), 0.into(), 0.into(), 1.into(), 10.into(), 20.into()],
                "Resources" => dictionary! { "Font" => resources.get(b"Font").unwrap().clone() },
            },
            b"BT /F1 20 Tf 7 Tr 20 30 Td <00> Tj ET 0 0 100 100 re f".to_vec(),
        ));
        resources.set("XObject", dictionary! { "Letters" => form });
        doc.get_dictionary_mut(page)
            .unwrap()
            .set("Resources", resources);
        let bytes = pdf_with_states(
            doc,
            Dictionary::new(),
            b"/Letters Do 0 0 5 5 re f BT /F1 20 Tf 60 70 Td <00> Tj ET",
        );
        assert_text_clip_matches_paths(
            &bytes,
            b"/Letters Do 0 0 5 5 re f BT /F1 20 Tf 60 70 Td <00> Tj ET",
            b"30 50 5 14 re f 0 0 5 5 re f 60 70 10 14 re f",
        );
    }

    #[test]
    fn compressed_type1c_binary_codes_and_lilypond_operators_render_deterministically() {
        let pages = PdfPages::from_bytes(&type1c_pdf(false)).expect("open constructed PDF");
        let first = pages
            .render(0)
            .expect("render constructed Type1C page")
            .to_luma8();
        let second = pages
            .render(0)
            .expect("replay constructed Type1C page")
            .to_luma8();
        assert_eq!(first.dimensions(), (100, 100));
        assert_eq!(first.as_raw(), second.as_raw(), "vector replay drifted");
        let first_glyph_ink = (20..30)
            .flat_map(|x| (25..41).map(move |y| (x, y)))
            .filter(|(x, y)| first.get_pixel(*x, *y).0[0] < 128)
            .count();
        let second_glyph_ink = (20..30)
            .flat_map(|x| (45..61).map(move |y| (x, y)))
            .filter(|(x, y)| first.get_pixel(*x, *y).0[0] < 128)
            .count();
        assert!(first_glyph_ink > 50, "TJ one-byte Type1C glyph is missing");
        assert!(
            second_glyph_ink > 50,
            "quote-operator Type1C glyph is missing"
        );
    }

    #[test]
    fn fill_alpha_does_not_change_strokes_or_escape_q_restore() {
        let pages = PdfPages::from_bytes(&type1c_pdf(true)).expect("open constructed PDF");
        let opaque = PdfPages::from_bytes(&type1c_pdf(false)).unwrap();
        // The fixture changes only ca inside q/Q, draws a stroke there, then
        // fills glyphs after Q. Neither operation inherits that fill alpha.
        assert_eq!(pages.render(0).unwrap(), opaque.render(0).unwrap());
    }

    fn pdf_with_states(mut doc: Document, states: Dictionary, content: &[u8]) -> Vec<u8> {
        let page = doc.get_pages()[&1];
        let mut resources = page_resources(&doc, page).unwrap().unwrap().clone();
        resources.set("ExtGState", states);
        let content = doc.add_object(Stream::new(Dictionary::new(), content.to_vec()));
        let page = doc.get_dictionary_mut(page).unwrap();
        page.set("Resources", resources);
        page.set("Contents", content);
        let mut bytes = Vec::new();
        doc.save_to(&mut bytes).unwrap();
        bytes
    }

    #[test]
    fn cubic_shorthand_matches_explicit_curves_with_changed_ctm_and_closed_subpaths() {
        for (short, explicit) in [
            (
                "10 10 m 2 0 0 2 0 0 cm 10 5 20 15 v 20 20 30 5 y h f",
                "10 10 m 2 0 0 2 0 0 cm 5 5 10 5 20 15 c 20 20 30 5 30 5 c h f",
            ),
            (
                "2 w 10 10 m 10 30 l 30 30 l h 40 10 50 20 v S",
                "2 w 10 10 m 10 30 l 30 30 l h 10 10 m 10 10 40 10 50 20 c S",
            ),
        ] {
            let render = |program: &str| {
                let content = Content::decode_strict(program.as_bytes()).unwrap();
                render_mtdt_vector_page(&Document::new(), (1, 0), &content, [0., 0., 64., 64.])
                    .unwrap()
                    .into_luma8()
            };
            let actual = render(short);
            assert_eq!(actual, render(explicit), "{short}");
            assert!(actual.pixels().filter(|pixel| pixel.0[0] < 128).count() > 50);
        }
        for program in ["1 2 3 4 v", "1 2 3 4 y", "0 0 m 1 2 v", "0 0 m 1 2 3 4 5 y"] {
            let content = Content::decode_strict(program.as_bytes()).unwrap();
            assert!(
                render_mtdt_vector_page(&Document::new(), (1, 0), &content, [0., 0., 10., 10.])
                    .is_err(),
                "{program}"
            );
        }
    }

    #[test]
    fn selected_device_colours_match_direct_operators_and_restore_independently() {
        let selected = Content::decode_strict(
            b"/DeviceRGB cs 1 0 0 scn 0 0 30 100 re f
              /DeviceCMYK CS 1 0 0 0 SC 4 w 40 10 40 80 re S
              q /DeviceGray cs 0.5 sc 35 35 15 15 re f Q
              0 1 0 sc 60 35 15 15 re f
              /DeviceCMYK cs 10 60 10 10 re f
              0 0 1 rg 1 1 0 scn 10 20 10 10 re f
              1 0 0 0 k 0 1 0 0 scn 10 40 10 10 re f
              1 G 0.25 SC 4 w 85 10 m 85 90 l S
              /DeviceRGB CS 4 w 90 10 m 90 90 l S",
        )
        .unwrap();
        let explicit = Content::decode_strict(
            b"1 0 0 rg 0 0 30 100 re f
              1 0 0 0 K 4 w 40 10 40 80 re S
              q 0.5 g 35 35 15 15 re f Q
              0 1 0 rg 60 35 15 15 re f
              0 0 0 1 k 10 60 10 10 re f
              1 1 0 rg 10 20 10 10 re f
              0 1 0 0 k 10 40 10 10 re f
              0.25 G 4 w 85 10 m 85 90 l S
              0 0 0 RG 4 w 90 10 m 90 90 l S",
        )
        .unwrap();
        let render = |content: &Content<Vec<Operation>>| {
            render_mtdt_vector_page(&Document::new(), (1, 0), content, [0., 0., 100., 100.])
                .unwrap()
        };
        let actual = render(&selected);
        assert_eq!(actual, render(&explicit));
        let image = actual.into_rgb8();
        for (x, y, expected) in [
            (5, 50, [255, 0, 0]),
            (40, 80, [0, 255, 255]),
            (40, 60, [128, 128, 128]),
            (65, 60, [0, 255, 0]),
            (15, 35, [0, 0, 0]),
            (15, 75, [255, 255, 0]),
            (15, 55, [255, 0, 255]),
            (85, 50, [64, 64, 64]),
            (90, 50, [0, 0, 0]),
        ] {
            assert_eq!(image.get_pixel(x, y).0, expected, "pixel ({x}, {y})");
        }
    }

    #[test]
    fn selected_colours_keep_gray_pages_gray_and_reset_each_device_space() {
        let gray = Content::decode_strict(
            b"0.5 sc 0 0 10 10 re f
              /DeviceRGB cs 0.25 0.25 0.25 scn 10 0 10 10 re f
              /DeviceCMYK cs 0.25 0.25 0.25 0.25 scn 20 0 10 10 re f",
        )
        .unwrap();
        let image =
            render_mtdt_vector_page(&Document::new(), (1, 0), &gray, [0., 0., 30., 10.])
                .unwrap();
        assert!(matches!(&image, DynamicImage::ImageLuma8(_)));
        let gray = image.into_luma8();
        assert_eq!(gray.get_pixel(5, 5).0, [128]);
        assert_eq!(gray.get_pixel(15, 5).0, [64]);
        assert_eq!(gray.get_pixel(25, 5).0, [128]);
        for name in ["DeviceGray", "DeviceRGB", "DeviceCMYK"] {
            let content = Content::decode_strict(
                format!("1 0 0 rg /{name} cs 0 0 10 10 re f").as_bytes(),
            )
            .unwrap();
            let image =
                render_mtdt_vector_page(&Document::new(), (1, 0), &content, [0., 0., 10., 10.])
                    .unwrap()
                    .into_rgb8();
            assert_eq!(image.get_pixel(5, 5).0, [0; 3], "{name}");
        }
    }

    #[test]
    fn named_colour_spaces_are_bound_in_the_selecting_form_scope() {
        let base = type1c_pdf(false);
        let mut doc = Document::load_mem(&base).unwrap();
        let gray_name = doc.add_object(Object::Name(b"DeviceGray".to_vec()));
        let gray_space = doc.add_object(Object::Array(vec![gray_name.into()]));
        let child = doc.add_object(Stream::new(
            dictionary! {
                "Subtype" => "Form", "BBox" => vec![0.into(), 0.into(), 10.into(), 10.into()],
                "Resources" => dictionary! {
                    "ColorSpace" => dictionary! { "Ink" => gray_space },
                },
            },
            b"/Ink cs 0.5 scn 0 0 10 10 re f".to_vec(),
        ));
        let outer = doc.add_object(Stream::new(
            dictionary! {
                "Subtype" => "Form", "BBox" => vec![0.into(), 0.into(), 40.into(), 40.into()],
                "Resources" => dictionary! {
                    "ColorSpace" => dictionary! { "Ink" => "DeviceCMYK" },
                    "XObject" => dictionary! { "Child" => child },
                },
            },
            b"/Ink cs 1 0 0 0 scn 0 0 40 40 re f
              q 1 0 0 1 10 10 cm /Child Do Q
              0 1 0 0 scn 20 0 20 10 re f".to_vec(),
        ));
        let alias = doc.add_object(Object::Name(b"Ink".to_vec()));
        let page = doc.get_pages()[&1];
        let mut resources = page_resources(&doc, page).unwrap().unwrap().clone();
        resources.set("ColorSpace", dictionary! {
            "Ink" => "DeviceRGB", "Alias" => alias,
            "DeviceRGB" => "DeviceGray",
            "DefaultCMYK" => vec![Object::Name(b"ICCBased".to_vec()), Dictionary::new().into()],
        });
        resources.set("XObject", dictionary! { "Outer" => outer });
        doc.get_dictionary_mut(page).unwrap().set("Resources", resources);
        let mut scoped_pdf = Vec::new();
        doc.save_to(&mut scoped_pdf).unwrap();
        let selected = pdf_with_states(
            Document::load_mem(&scoped_pdf).unwrap(),
            Dictionary::new(),
            b"/Alias cs 1 0 0 scn 0 0 100 100 re f
              q 1 0 0 1 20 20 cm /Outer Do Q
              0 0 1 scn 70 10 20 20 re f",
        );
        let explicit = pdf_with_states(
            Document::load_mem(&base).unwrap(),
            Dictionary::new(),
            b"1 0 0 rg 0 0 100 100 re f
              0 1 1 rg 20 20 40 40 re f
              0.5 g 30 30 10 10 re f
              1 0 1 rg 40 20 20 10 re f
              0 0 1 rg 70 10 20 20 re f",
        );
        let selected = PdfPages::from_bytes(&selected).unwrap();
        let explicit = PdfPages::from_bytes(&explicit).unwrap();
        assert_eq!(selected.render(0).unwrap(), explicit.render(0).unwrap());
        assert_eq!(
            selected.render_for_ocr(0).unwrap(),
            explicit.render_for_ocr(0).unwrap()
        );
        for selection in ["/Alias", "/DeviceRGB"] {
            let bytes = pdf_with_states(
                Document::load_mem(&scoped_pdf).unwrap(),
                Dictionary::new(),
                format!("{selection} cs 0 0 1 scn 0 0 100 100 re f").as_bytes(),
            );
            let image = PdfPages::from_bytes(&bytes).unwrap().render(0).unwrap().into_rgb8();
            assert_eq!(image.get_pixel(50, 50).0, [0, 0, 255]);
        }
    }

    #[test]
    fn selected_colour_operators_apply_inside_text_objects() {
        let base = type1c_pdf(false);
        let selected = pdf_with_states(
            Document::load_mem(&base).unwrap(),
            Dictionary::new(),
            b"BT /F1 20 Tf /DeviceRGB cs 1 0 0 scn
              /DeviceCMYK CS 1 0 0 0 SCN 2 Tr 2 w 20 60 Td <00> Tj ET",
        );
        let explicit = pdf_with_states(
            Document::load_mem(&base).unwrap(),
            Dictionary::new(),
            b"BT /F1 20 Tf 1 0 0 rg 1 0 0 0 K 2 Tr 2 w 20 60 Td <00> Tj ET",
        );
        let actual = PdfPages::from_bytes(&selected).unwrap().render(0).unwrap();
        let expected = PdfPages::from_bytes(&explicit).unwrap().render(0).unwrap();
        assert_eq!(actual, expected);
        let actual = actual.into_rgb8();
        assert!(actual.pixels().any(|p| p.0 == [255, 0, 0]));
        assert!(actual.pixels().any(|p| p.0 == [0, 255, 255]));
    }

    #[test]
    fn colour_selections_refuse_bad_components_aliases_and_unsupported_conversions() {
        for program in [
            "1 0 0 sc",
            "/DeviceRGB cs 1 scn",
            "/DeviceCMYK CS 1 0 0 SC",
            "/DeviceGray cs /P scn",
            "/Pattern cs",
            "/Missing cs",
            "7 cs",
            "/DeviceRGB /DeviceGray CS",
        ] {
            let content = Content::decode_strict(program.as_bytes()).unwrap();
            assert!(
                render_mtdt_vector_page(&Document::new(), (1, 0), &content, [0., 0., 10., 10.])
                    .is_err(),
                "{program}"
            );
        }
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let content = Content {
                operations: vec![operation("sc", vec![Object::Real(value)])],
            };
            let error =
                render_mtdt_vector_page(&Document::new(), (1, 0), &content, [0., 0., 10., 10.])
                    .unwrap_err();
            assert!(error.contains("not finite"), "{error}");
        }
        let mut doc = Document::new();
        let profile = doc.add_object(Stream::new(dictionary! { "N" => 3 }, vec![]));
        for spaces in [
            dictionary! { "Ink" => "Again", "Again" => "Ink" },
            dictionary! { "Ink" => vec![Object::Name(b"ICCBased".to_vec()), profile.into()] },
            dictionary! {
                "Ink" => vec![Object::Name(b"Separation".to_vec()), Object::Name(b"Spot".to_vec()),
                    Object::Name(b"DeviceRGB".to_vec()), Dictionary::new().into()],
            },
        ] {
            let resources = dictionary! { "ColorSpace" => spaces };
            assert!(resolve_device_color_space(&doc, Some(&resources), b"Ink").is_err());
        }
        let resources = dictionary! { "ColorSpace" => dictionary! {
            "DefaultRGB" => Object::Null,
            "DefaultGray" => vec![Object::Name(b"DeviceGray".to_vec())],
        }};
        assert_eq!(
            resolve_device_color_space(&doc, Some(&resources), b"DeviceRGB").unwrap(),
            DeviceColorSpace::Rgb
        );
        assert_eq!(
            resolve_device_color_space(&doc, Some(&resources), b"DeviceGray").unwrap(),
            DeviceColorSpace::Gray
        );
    }

    #[test]
    fn device_defaults_are_checked_when_initial_or_selected_colours_paint() {
        let mut doc = Document::load_mem(&type1c_pdf(false)).unwrap();
        let page = doc.get_pages()[&1];
        let empty = doc.add_object(Stream::new(
            dictionary! {
                "Subtype" => "Form",
                "BBox" => vec![0.into(), 0.into(), 100.into(), 100.into()],
            },
            vec![],
        ));
        let mut resources = page_resources(&doc, page).unwrap().unwrap().clone();
        resources.set("XObject", dictionary! { "Empty" => empty });
        resources.set("ColorSpace", dictionary! {
            "DefaultGray" => vec![
                Object::Name(b"CalGray".to_vec()),
                dictionary! { "WhitePoint" => vec![1.into(), 1.into(), 1.into()] }.into(),
            ],
        });
        doc.get_dictionary_mut(page)
            .unwrap()
            .set("Resources", resources);

        // An empty Form forces expansion, covering the same page operations
        // on both paths (including the path used when appearances are added).
        for suffix in ["", " /Empty Do"] {
            for program in [
                "0.5 sc 10 10 20 20 re f",
                "0.5 SC 10 10 m 30 30 l S",
                "10 10 20 20 re f",
                "10 10 m 30 30 l S",
                "BT /F1 20 Tf <00> Tj ET",
                "1 Tr BT /F1 20 Tf <00> Tj ET",
                "q 1 0 0 rg Q 10 10 20 20 re f",
                "1 0 0 rg 10 10 20 20 re B",
                "1 0 0 RG 10 10 20 20 re B",
            ] {
                let program = format!("{program}{suffix}");
                let content = Content::decode_strict(program.as_bytes()).unwrap();
                let error =
                    render_mtdt_vector_page(&doc, page, &content, [0., 0., 100., 100.])
                        .unwrap_err();
                assert!(error.contains("DefaultGray"), "{program}: {error}");
            }
            for program in [
                "1 0 0 rg 10 10 20 20 re f",
                "1 0 0 RG 10 10 m 30 30 l S",
                "/DeviceGray cs 0.5 sc 1 0 0 rg 10 10 20 20 re f",
                "q 1 0 0 rg 10 10 20 20 re f Q",
                "10 10 20 20 re W n",
                "3 Tr BT /F1 20 Tf <00> Tj ET",
                "7 Tr BT /F1 20 Tf <00> Tj ET",
                "BT /F1 20 Tf <> Tj [100 -50] TJ 0 0 <> \" ET",
            ] {
                let program = format!("{program}{suffix}");
                let content = Content::decode_strict(program.as_bytes()).unwrap();
                render_mtdt_vector_page(&doc, page, &content, [0., 0., 100., 100.])
                    .unwrap_or_else(|error| panic!("{program}: {error}"));
            }
        }
    }

    #[test]
    fn inherited_form_colours_use_local_defaults_and_restore_caller_state() {
        let mut doc = Document::load_mem(&type1c_pdf(false)).unwrap();
        let page = doc.get_pages()[&1];
        let calibrated_rgb = Object::Array(vec![
            Object::Name(b"CalRGB".to_vec()),
            dictionary! { "WhitePoint" => vec![1.into(), 1.into(), 1.into()] }.into(),
        ]);
        let calibrated_gray = Object::Array(vec![
            Object::Name(b"CalGray".to_vec()),
            dictionary! { "WhitePoint" => vec![1.into(), 1.into(), 1.into()] }.into(),
        ]);
        let child = doc.add_object(Stream::new(
            dictionary! {
                "Subtype" => "Form",
                "BBox" => vec![0.into(), 0.into(), 100.into(), 100.into()],
                "Resources" => dictionary! {
                    "ColorSpace" => dictionary! { "DefaultRGB" => calibrated_rgb.clone() },
                },
            },
            b"10 10 20 20 re f".to_vec(),
        ));
        let outer = doc.add_object(Stream::new(
            dictionary! {
                "Subtype" => "Form",
                "BBox" => vec![0.into(), 0.into(), 100.into(), 100.into()],
                "Resources" => dictionary! {
                    "XObject" => dictionary! { "Child" => child },
                },
            },
            b"/Child Do".to_vec(),
        ));
        let mut resources = page_resources(&doc, page).unwrap().unwrap().clone();
        resources.set("XObject", dictionary! { "Outer" => outer });
        doc.get_dictionary_mut(page)
            .unwrap()
            .set("Resources", resources.clone());

        // Neither Form selects a space: both inherit it through the Do calls.
        for (prefix, body) in [
            ("1 0 0 rg", "10 10 20 20 re f"),
            ("1 0 0 rg", "0.2 0.3 0.4 scn 10 10 20 20 re f"),
            ("1 0 0 RG", "0.2 0.3 0.4 SC 10 10 m 30 30 l S"),
        ] {
            doc.get_object_mut(child)
                .unwrap()
                .as_stream_mut()
                .unwrap()
                .set_plain_content(body.as_bytes().to_vec());
            let content =
                Content::decode_strict(format!("{prefix} /Outer Do").as_bytes()).unwrap();
            let error =
                render_mtdt_vector_page(&doc, page, &content, [0., 0., 100., 100.])
                    .unwrap_err();
            assert!(error.contains("DefaultRGB"), "{prefix}: {error}");
        }

        // The page's unused replacement must not leak into a Form with its
        // own resources, even when the page selected RGB before the call.
        resources.set("ColorSpace", dictionary! { "DefaultRGB" => calibrated_rgb });
        doc.get_dictionary_mut(page)
            .unwrap()
            .set("Resources", resources.clone());
        let stream = doc.get_object_mut(child).unwrap().as_stream_mut().unwrap();
        stream.dict.set("Resources", Dictionary::new());
        stream.set_plain_content(b"10 10 20 20 re f".to_vec());
        let content = Content::decode_strict(b"1 0 0 rg /Outer Do").unwrap();
        let image = render_mtdt_vector_page(&doc, page, &content, [0., 0., 100., 100.])
            .unwrap()
            .into_rgb8();
        assert_eq!(image.get_pixel(20, 80).0, [255, 0, 0]);

        // q/Q restores RGB inside the child, and changing the child's state
        // afterwards cannot change the caller's RGB fill.
        resources.set("ColorSpace", dictionary! {
            "DefaultGray" => calibrated_gray.clone(),
        });
        doc.get_dictionary_mut(page)
            .unwrap()
            .set("Resources", resources);
        let stream = doc.get_object_mut(child).unwrap().as_stream_mut().unwrap();
        stream.dict.set("Resources", dictionary! {
            "ColorSpace" => dictionary! { "DefaultGray" => calibrated_gray },
        });
        stream.set_plain_content(b"q 0 g Q 10 10 20 20 re f 0 g".to_vec());
        let content =
            Content::decode_strict(b"1 0 0 rg /Outer Do 50 10 20 20 re f").unwrap();
        let image = render_mtdt_vector_page(&doc, page, &content, [0., 0., 100., 100.])
            .unwrap()
            .into_rgb8();
        assert_eq!(image.get_pixel(20, 80).0, [255, 0, 0]);
        assert_eq!(image.get_pixel(60, 80).0, [255, 0, 0]);
    }

    #[test]
    fn form_default_checks_follow_inherited_and_saved_text_rendering_modes() {
        let mut doc = Document::load_mem(&type1c_pdf(false)).unwrap();
        let page = doc.get_pages()[&1];
        let mut resources = page_resources(&doc, page).unwrap().unwrap().clone();
        let mut local = resources.clone();
        let calibrated_rgb = Object::Array(vec![
            Object::Name(b"CalRGB".to_vec()),
            dictionary! { "WhitePoint" => vec![1.into(), 1.into(), 1.into()] }.into(),
        ]);
        local.set("ColorSpace", dictionary! { "DefaultRGB" => calibrated_rgb });
        let child = doc.add_object(Stream::new(
            dictionary! {
                "Subtype" => "Form",
                "BBox" => vec![0.into(), 0.into(), 100.into(), 100.into()],
                "Resources" => local,
            },
            b"BT /F1 20 Tf 10 10 Td <00> Tj ET".to_vec(),
        ));
        let outer = doc.add_object(Stream::new(
            dictionary! {
                "Subtype" => "Form",
                "BBox" => vec![0.into(), 0.into(), 100.into(), 100.into()],
                "Resources" => dictionary! {
                    "XObject" => dictionary! { "Child" => child },
                },
            },
            // The saved mode must survive a change in the outer Form.
            b"q 2 Tr Q /Child Do".to_vec(),
        ));
        resources.set("XObject", dictionary! { "Outer" => outer });
        doc.get_dictionary_mut(page)
            .unwrap()
            .set("Resources", resources.clone());

        for mode in 0..=7 {
            let program = format!("0 0 1 RG {mode} Tr /Outer Do");
            let content = Content::decode_strict(program.as_bytes()).unwrap();
            let result =
                render_mtdt_vector_page(&doc, page, &content, [0., 0., 100., 100.]);
            if matches!(mode, 1 | 2 | 5 | 6) {
                let error = result.unwrap_err();
                assert!(error.contains("DefaultRGB"), "mode {mode}: {error}");
            } else {
                result.unwrap_or_else(|error| panic!("mode {mode}: {error}"));
            }
        }

        // A child may paint with its own mode, but the caller's mode survives
        // the call and BT/ET. Its unused Gray replacement remains harmless.
        let calibrated_gray = Object::Array(vec![
            Object::Name(b"CalGray".to_vec()),
            dictionary! { "WhitePoint" => vec![1.into(), 1.into(), 1.into()] }.into(),
        ]);
        resources.set("ColorSpace", dictionary! { "DefaultGray" => calibrated_gray });
        doc.get_dictionary_mut(page)
            .unwrap()
            .set("Resources", resources.clone());
        resources.set("ColorSpace", Dictionary::new());
        resources.set("XObject", Dictionary::new());
        let stream = doc.get_object_mut(child).unwrap().as_stream_mut().unwrap();
        stream.dict.set("Resources", resources);
        stream.set_plain_content(b"0 Tr BT /F1 20 Tf 10 10 Td <00> Tj ET".to_vec());
        let content = Content::decode_strict(
            b"0 0 1 RG 1 Tr /Outer Do BT /F1 20 Tf 50 10 Td <00> Tj ET",
        )
        .unwrap();
        let image = render_mtdt_vector_page(&doc, page, &content, [0., 0., 100., 100.])
            .unwrap()
            .into_rgb8();
        assert!(image.pixels().any(|pixel| pixel.0[2] > pixel.0[0]));
    }

    #[test]
    fn stencil_paint_checks_inherited_fill_defaults_in_its_resource_scope() {
        let mut doc = Document::load_mem(&type1c_pdf(false)).unwrap();
        let page = doc.get_pages()[&1];
        let yes = doc.add_object(Object::Boolean(true));
        let mask = doc.add_object(Stream::new(
            dictionary! {
                "Subtype" => "Image", "ImageMask" => yes,
                "Width" => 1, "Height" => 1, "BitsPerComponent" => 1,
            },
            vec![0],
        ));
        let sample = doc.add_object(Stream::new(
            dictionary! {
                "Subtype" => "Image", "ColorSpace" => "DeviceGray",
                "Width" => 1, "Height" => 1, "BitsPerComponent" => 8,
            },
            vec![128],
        ));
        let calibrated_rgb = Object::Array(vec![
            Object::Name(b"CalRGB".to_vec()),
            dictionary! { "WhitePoint" => vec![1.into(), 1.into(), 1.into()] }.into(),
        ]);
        let form = doc.add_object(Stream::new(
            dictionary! {
                "Subtype" => "Form",
                "BBox" => vec![0.into(), 0.into(), 100.into(), 100.into()],
                "Resources" => dictionary! {
                    "ColorSpace" => dictionary! { "DefaultRGB" => calibrated_rgb.clone() },
                    "XObject" => dictionary! { "Mask" => mask },
                },
            },
            b"20 0 0 20 10 10 cm /Mask Do".to_vec(),
        ));
        let mut resources = page_resources(&doc, page).unwrap().unwrap().clone();
        resources.set("XObject", dictionary! {
            "Mask" => mask, "Sample" => sample, "Form" => form,
        });
        resources.set("ColorSpace", dictionary! {
            "DefaultGray" => vec![
                Object::Name(b"CalGray".to_vec()),
                dictionary! { "WhitePoint" => vec![1.into(), 1.into(), 1.into()] }.into(),
            ],
        });
        doc.get_dictionary_mut(page)
            .unwrap()
            .set("Resources", resources.clone());
        for (program, expected) in [
            ("20 0 0 20 10 10 cm /Mask Do", "DefaultGray"),
            ("/DeviceRGB cs 1 0 0 scn /Form Do", "DefaultRGB"),
        ] {
            let content = Content::decode_strict(program.as_bytes()).unwrap();
            let error =
                render_mtdt_vector_page(&doc, page, &content, [0., 0., 100., 100.])
                    .unwrap_err();
            assert!(error.contains(expected), "{program}: {error}");
        }
        let content = Content::decode_strict(
            b"/DeviceRGB cs 1 0 0 scn 20 0 0 20 10 10 cm /Mask Do",
        )
        .unwrap();
        let image = render_mtdt_vector_page(&doc, page, &content, [0., 0., 100., 100.])
            .unwrap()
            .into_rgb8();
        assert_eq!(image.get_pixel(20, 80).0, [255, 0, 0]);

        // Sampled images do not use the current fill. An unsupported RGB
        // replacement is unused when this image supplies its own Gray space.
        resources.set("ColorSpace", dictionary! { "DefaultRGB" => calibrated_rgb });
        doc.get_dictionary_mut(page)
            .unwrap()
            .set("Resources", resources);
        let content = Content::decode_strict(
            b"/DeviceRGB cs 1 0 0 scn 20 0 0 20 10 10 cm /Sample Do",
        )
        .unwrap();
        let image = render_mtdt_vector_page(&doc, page, &content, [0., 0., 100., 100.])
            .unwrap()
            .into_rgb8();
        assert_eq!(image.get_pixel(20, 80).0, [128; 3]);
    }

    #[test]
    fn opaque_ext_gstate_defaults_and_empty_dictionaries_preserve_paint() {
        let base = type1c_pdf(false);
        let doc = Document::load_mem(&base).unwrap();
        // /Type and /SA are optional. Explicit opaque defaults must not make
        // a page unreadable merely because its producer writes them out.
        let states = dictionary! {
            "Opaque" => dictionary! {
                "CA" => 1, "ca" => Object::Real(1.0), "BM" => "Normal", "SMask" => "None",
                "SA" => false, "AIS" => false, "OP" => false, "op" => false, "OPM" => 0,
                "TK" => true,
            },
            "Empty" => Dictionary::new(),
            "Typed" => dictionary! { "Type" => "ExtGState" },
        };
        let paint = b"2 w 10 10 30 10 re S BT /F1 20 Tf 20 60 Td <00> Tj ET";
        let content = [b"/Opaque gs /Empty gs /Typed gs ".as_slice(), paint].concat();
        let actual = PdfPages::from_bytes(&pdf_with_states(doc, states, &content)).unwrap();
        let reference = PdfPages::from_bytes(&pdf_with_states(
            Document::load_mem(&base).unwrap(),
            Dictionary::new(),
            paint,
        ))
        .unwrap();
        assert_eq!(actual.render(0).unwrap(), reference.render(0).unwrap());
        assert_eq!(
            actual.render_for_ocr(0).unwrap(),
            reference.render_for_ocr(0).unwrap()
        );
    }

    fn alpha_page(states: Dictionary, content: &[u8]) -> RgbImage {
        let bytes = pdf_with_states(
            Document::load_mem(&type1c_pdf(false)).unwrap(),
            states,
            content,
        );
        PdfPages::from_bytes(&bytes)
            .unwrap()
            .render(0)
            .unwrap()
            .into_rgb8()
    }

    #[test]
    fn constant_alpha_blends_separate_objects_in_paint_order() {
        let image = alpha_page(
            dictionary! { "Half" => dictionary! { "ca" => 0.5 } },
            b"0 0 1 rg 0 0 100 100 re f
              /Half gs 1 0 0 rg 10 10 60 60 re f 40 40 50 50 re f",
        );
        assert_eq!(image.get_pixel(5, 50).0, [0, 0, 255]);
        assert_eq!(image.get_pixel(20, 50).0, [128, 0, 128]);
        assert_eq!(image.get_pixel(50, 50).0, [192, 0, 64]);
    }

    #[test]
    fn standard_blend_modes_match_pinned_opaque_pixel_oracles() {
        // Independent CPU capture: PyMuPDF 1.27.2.2 / MuPDF 1.27.2,
        // Page.get_pixmap(colorspace=csRGB, alpha=False), at 72 and 300 DPI.
        // Poppler 26.05.0 agrees to <=1 component value. Backdrop RGB is
        // (.2,.6,.8), source RGB is (.8,.4,.2), both opaque, over the page.
        // Interior samples avoid differences in edge antialiasing.
        let oracle = [
            ("Normal", [204, 102, 51]),
            ("Multiply", [41, 61, 41]),
            ("Screen", [214, 194, 214]),
            ("Overlay", [82, 133, 173]),
            ("Darken", [51, 102, 51]),
            ("Lighten", [204, 153, 204]),
            ("ColorDodge", [255, 255, 255]),
            ("ColorBurn", [0, 0, 0]),
            ("HardLight", [173, 122, 82]),
            ("SoftLight", [89, 141, 180]),
            ("Difference", [153, 51, 153]),
            ("Exclusion", [173, 133, 173]),
            ("Hue", [205, 103, 52]),
            ("Saturation", [51, 153, 204]),
            ("Color", [205, 103, 52]),
            ("Luminosity", [50, 152, 203]),
        ];
        let base = type1c_pdf(false);
        for (mode, expected) in oracle {
            let bytes = pdf_with_states(
                Document::load_mem(&base).unwrap(),
                dictionary! { "Blend" => dictionary! { "BM" => mode } },
                b"0.2 0.6 0.8 rg 0 0 100 100 re f
                  /Blend gs 0.8 0.4 0.2 rg 0 0 100 100 re f",
            );
            let pdf = PdfPages::from_bytes(&bytes).unwrap();
            for (image, point) in [
                (pdf.render(0).unwrap(), 50),
                (pdf.render_for_ocr(0).unwrap(), 208),
            ] {
                let actual = image.into_rgb8().get_pixel(point, point).0;
                for (actual, expected) in actual.into_iter().zip(expected) {
                    assert!(
                        actual.abs_diff(expected) <= 1,
                        "{mode}: {actual} vs {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn translucent_blend_modes_match_the_independent_alpha_oracle() {
        // Poppler 26.05.0, pdftoppm -r 72, on the same RGB pair as above,
        // with backdrop ca=.4 and source ca=.6. Quantization differs by <=1
        // from the full ISO premultiplied equation stored at 16 bits here.
        // MuPDF 1.27.2 agrees on separable modes to <=3 but its non-isolated
        // nonseparable path differs materially; see DISC-PDF-001. An isolated
        // source Form in that same pinned MuPDF confirms these expectations.
        let oracle = [
            ("Normal", [191, 146, 124]),
            ("Multiply", [152, 136, 121]),
            ("Screen", [194, 168, 164]),
            ("Overlay", [161, 154, 154]),
            ("Darken", [155, 146, 124]),
            ("Lighten", [191, 158, 161]),
            ("ColorDodge", [203, 183, 173]),
            ("ColorBurn", [142, 122, 112]),
            ("HardLight", [184, 152, 131]),
            ("SoftLight", [164, 156, 155]),
            ("Difference", [179, 134, 148]),
            ("Exclusion", [184, 154, 154]),
            ("Hue", [191, 147, 124]),
            ("Saturation", [155, 158, 161]),
            ("Color", [191, 147, 124]),
            ("Luminosity", [155, 158, 161]),
        ];
        let base = type1c_pdf(false);
        for (mode, expected) in oracle {
            let bytes = pdf_with_states(
                Document::load_mem(&base).unwrap(),
                dictionary! {
                    "Back" => dictionary! { "ca" => 0.4 },
                    "Blend" => dictionary! { "BM" => mode, "ca" => 0.6 },
                },
                b"/Back gs 0.2 0.6 0.8 rg 0 0 100 100 re f
                  /Blend gs 0.8 0.4 0.2 rg 0 0 100 100 re f",
            );
            let pdf = PdfPages::from_bytes(&bytes).unwrap();
            for (image, point) in [
                (pdf.render(0).unwrap(), 50),
                (pdf.render_for_ocr(0).unwrap(), 208),
            ] {
                let actual = image.into_rgb8().get_pixel(point, point).0;
                for (actual, expected) in actual.into_iter().zip(expected) {
                    assert!(
                        actual.abs_diff(expected) <= 1,
                        "{mode}: {actual} vs {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn achromatic_blend_pages_keep_the_gray_route_and_render_expected_values() {
        // Poppler 26.05.0, pdftoppm -r 72 and -r 300, with g=.4 then
        // g=.8. Its 8-bit multiplication differs from our 16-bit intermediate
        // by one level. Nonseparable RGB functions must stay achromatic and
        // preserve the backdrop except for Luminosity, which takes the source.
        let base = type1c_pdf(false);
        for (mode, expected) in [
            ("Multiply", 81_u8),
            ("Screen", 225),
            ("Hue", 102),
            ("Saturation", 102),
            ("Color", 102),
            ("Luminosity", 204),
        ] {
            let bytes = pdf_with_states(
                Document::load_mem(&base).unwrap(),
                dictionary! { "Blend" => dictionary! { "BM" => mode } },
                b"0.4 g 0 0 100 100 re f /Blend gs 0.8 g 0 0 100 100 re f",
            );
            let pdf = PdfPages::from_bytes(&bytes).unwrap();
            for (image, point) in [
                (pdf.render(0).unwrap(), 50),
                (pdf.render_for_ocr(0).unwrap(), 208),
            ] {
                let DynamicImage::ImageLuma8(image) = image else {
                    panic!("{mode} unnecessarily expanded a gray page to RGB");
                };
                let actual = image.get_pixel(point, point).0[0];
                assert!(
                    actual.abs_diff(expected) <= 1,
                    "{mode}: {actual} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn first_blended_object_sees_a_transparent_page_not_white_paint() {
        for mode in [
            "Screen",
            "Difference",
            "Exclusion",
            "Hue",
            "Color",
            "Luminosity",
        ] {
            let states = dictionary! { "Blend" => dictionary! { "BM" => mode } };
            let image = alpha_page(states.clone(), b"/Blend gs 1 0 0 rg 10 10 60 60 re f");
            assert_eq!(image.get_pixel(20, 50).0, [255, 0, 0], "{mode}");
            assert_eq!(image.get_pixel(80, 50).0, [255; 3]);
            // Explicit white paint is real backdrop coverage, unlike the
            // output medium. Difference over it must produce cyan.
            if mode == "Difference" {
                let white = alpha_page(
                    states,
                    b"1 g 0 0 100 100 re f /Blend gs 1 0 0 rg 10 10 60 60 re f",
                );
                assert_eq!(white.get_pixel(20, 50).0, [0, 255, 255]);
            }
        }
    }

    #[test]
    fn blend_mode_restores_with_q_and_respects_clipping() {
        let image = alpha_page(
            dictionary! { "Blend" => dictionary! { "BM" => "Multiply" } },
            b"0 0 1 rg 0 0 100 100 re f
              q /Blend gs 0 0 50 100 re W n 1 0 0 rg 0 0 100 100 re f Q
              1 0 0 rg 70 0 30 100 re f",
        );
        assert_eq!(image.get_pixel(20, 50).0, [0; 3]);
        assert_eq!(image.get_pixel(60, 50).0, [0, 0, 255]);
        assert_eq!(image.get_pixel(80, 50).0, [255, 0, 0]);
    }

    #[test]
    fn opaque_blended_stroke_and_fill_stroke_are_single_paint_objects() {
        let states = dictionary! { "Blend" => dictionary! { "BM" => "Screen" } };
        let prefix = b"0.2 0.6 0.8 rg 0 0 100 100 re f /Blend gs
            0.8 0.4 0.2 rg 0.8 0.4 0.2 RG 10 w 1 J 1 j ";
        let once = alpha_page(
            states.clone(),
            &[prefix.as_slice(), b"20 50 m 80 50 l S"].concat(),
        );
        let repeated = alpha_page(
            states.clone(),
            &[prefix.as_slice(), b"20 50 m 80 50 l 20 50 m 80 50 l S"].concat(),
        );
        assert_eq!(repeated, once, "overlapping segments must not self-blend");
        let separate = alpha_page(
            states.clone(),
            &[prefix.as_slice(), b"20 50 m 80 50 l S 20 50 m 80 50 l S"].concat(),
        );
        assert_ne!(separate, once, "two objects must blend in paint order");
        let combined = alpha_page(
            states.clone(),
            &[prefix.as_slice(), b"20 20 60 60 re B"].concat(),
        );
        let filled = alpha_page(states, &[prefix.as_slice(), b"20 20 60 60 re f"].concat());
        assert_eq!(
            combined.get_pixel(22, 50),
            filled.get_pixel(22, 50),
            "the stroke uses the pre-fill backdrop even at alpha=1"
        );
    }

    #[test]
    fn late_blend_mode_in_text_captures_color_and_alpha_before_the_first_glyph() {
        let states = dictionary! {
            "Back" => dictionary! { "ca" => 0.4 },
            "Opaque" => dictionary! { "ca" => 1 },
            "Blend" => dictionary! { "BM" => "Screen", "ca" => 0.6 },
        };
        let prefix = b"/Back gs 0.2 0.6 0.8 rg 0 0 100 100 re f /Opaque gs ";
        let once = alpha_page(
            states.clone(),
            &[
                prefix.as_slice(),
                b"/Blend gs 0.8 0.4 0.2 rg BT /F1 20 Tf 1 0 0 1 20 60 Tm <00> Tj ET",
            ]
            .concat(),
        );
        let late = alpha_page(
            states,
            &[
                prefix.as_slice(),
                b"1 0 0 rg BT /F1 20 Tf 1 0 0 1 20 60 Tm <00> Tj
              /Blend gs 0.8 0.4 0.2 rg 1 0 0 1 20 60 Tm <00> Tj ET",
            ]
            .concat(),
        );
        assert_eq!(late, once, "TK=true snapshots must include the page alpha");
    }

    #[test]
    fn nested_form_blend_preflight_resolves_indirect_arrays_and_local_names() {
        let base = type1c_pdf(false);
        let mut doc = Document::load_mem(&base).unwrap();
        let page = doc.get_pages()[&1];
        let multiply = doc.add_object(Object::Name(b"Multiply".to_vec()));
        let choices = doc.add_object(vec![Object::Name(b"FutureMode".to_vec()), multiply.into()]);
        let local = doc.add_object(dictionary! { "BM" => choices });
        let inner = doc.add_object(Stream::new(
            dictionary! {
                "Type" => "XObject", "Subtype" => "Form",
                "BBox" => vec![0.into(), 0.into(), 50.into(), 100.into()],
                "Resources" => dictionary! { "ExtGState" => dictionary! { "Mode" => local } },
            },
            b"/Mode gs 0.8 0.4 0.2 rg 0 0 100 100 re f".to_vec(),
        ));
        let outer = doc.add_object(Stream::new(
            dictionary! {
                "Type" => "XObject", "Subtype" => "Form",
                "Matrix" => vec![1.into(), 0.into(), 0.into(), 1.into(), 10.into(), 0.into()],
                "BBox" => vec![0.into(), 0.into(), 50.into(), 100.into()],
                "Resources" => dictionary! { "XObject" => dictionary! { "Inner" => inner } },
            },
            b"/Inner Do".to_vec(),
        ));
        let mut resources = page_resources(&doc, page).unwrap().unwrap().clone();
        resources.set("XObject", dictionary! { "Outer" => outer });
        doc.get_dictionary_mut(page)
            .unwrap()
            .set("Resources", resources);
        let bytes = pdf_with_states(
            doc,
            dictionary! { "Mode" => dictionary! { "BM" => "Screen" } },
            b"0.2 0.6 0.8 rg 0 0 100 100 re f /Mode gs /Outer Do
              0.8 0.4 0.2 rg 70 0 30 100 re f",
        );
        let expected = pdf_with_states(
            Document::load_mem(&base).unwrap(),
            dictionary! {
                "Multiply" => dictionary! { "BM" => "Multiply" },
                "Screen" => dictionary! { "BM" => "Screen" },
            },
            b"0.2 0.6 0.8 rg 0 0 100 100 re f
             q 10 0 50 100 re W n /Multiply gs 0.8 0.4 0.2 rg 10 0 100 100 re f Q
             /Screen gs 0.8 0.4 0.2 rg 70 0 30 100 re f",
        );
        let actual = PdfPages::from_bytes(&bytes).unwrap();
        let expected = PdfPages::from_bytes(&expected).unwrap();
        assert_eq!(actual.render(0).unwrap(), expected.render(0).unwrap());
        assert_eq!(
            actual.render_for_ocr(0).unwrap(),
            expected.render_for_ocr(0).unwrap()
        );
    }

    #[test]
    fn blended_color_alpha_and_object_backdrops_share_the_existing_memory_cap() {
        for (color, components) in [(false, 2), (true, 4)] {
            let mut raster = SupersampledRaster::new_with_blending(
                [0., 0., 8., 8.],
                color,
                Resolution::PagePoints,
                true,
            )
            .unwrap();
            let graphics = GraphicsState {
                blend_mode: BlendMode::Multiply,
                ..GraphicsState::default()
            };
            assert!(
                raster.ink.is_empty(),
                "do not retain an unused u8 page buffer"
            );
            assert_eq!(raster.blended.len(), 32 * 32 * components);
            let sample_bytes = raster.blended.len() * size_of::<u16>();
            raster.begin_object(false, &graphics, &[]).unwrap();
            let backdrop = raster.backdrop.as_ref().unwrap();
            assert!(backdrop.samples.is_empty());
            let pointer = backdrop.blended.as_ptr();
            assert_eq!(
                raster.working_bytes(),
                sample_bytes * 2 + raster.clip_words() * (size_of::<u64>() + size_of::<usize>())
            );
            raster.paint_blend = BlendMode::Multiply;
            raster.paint_alpha = 0.5;
            raster.mark(0, 0).unwrap();
            let once = raster.blended[..components].to_vec();
            raster.mark(0, 0).unwrap();
            assert_eq!(&raster.blended[..components], once);
            raster.end_object();
            raster.begin_object(false, &graphics, &[]).unwrap();
            raster.mark(0, 0).unwrap();
            assert_ne!(&raster.blended[..components], once);
            assert_eq!(raster.backdrop.as_ref().unwrap().blended.as_ptr(), pointer);
            let bytes = raster.working_bytes();
            let available = MAX_VECTOR_WORKING_BYTES as usize - bytes;
            check_clip_memory(bytes, available, &graphics, &[]).unwrap();
            assert!(check_clip_memory(bytes, available + 1, &graphics, &[]).is_err());
        }
        assert!(
            SupersampledRaster::new_with_blending(
                [0., 0., 2048., 2048.],
                true,
                Resolution::PagePoints,
                true
            )
            .is_err()
        );
    }

    #[test]
    fn page_rgb_transparency_group_preserves_non_knockout_compositing() {
        let states = dictionary! { "Half" => dictionary! { "ca" => 0.5 } };
        let content = b"/Half gs 10 10 60 60 re f 40 40 50 50 re f";
        let reference = alpha_page(states.clone(), content);
        assert_eq!(reference.get_pixel(20, 50).0, [128; 3]);
        assert_eq!(reference.get_pixel(50, 50).0, [64; 3]);
        for isolated in [None, Some(false), Some(true)] {
            let mut doc = Document::load_mem(&type1c_pdf(false)).unwrap();
            let page = doc.get_pages()[&1];
            let mut group = dictionary! { "S" => "Transparency" };
            if let Some(isolated) = isolated {
                let color_space = doc.add_object(Object::Name(b"DeviceRGB".to_vec()));
                let knockout = doc.add_object(Object::Boolean(false));
                group.set("Type", "Group");
                group.set("CS", color_space);
                group.set("K", knockout);
                group.set("I", isolated);
            }
            let group = doc.add_object(group);
            doc.get_dictionary_mut(page).unwrap().set("Group", group);
            let bytes = pdf_with_states(doc, states.clone(), content);
            let actual = PdfPages::from_bytes(&bytes).unwrap().render(0).unwrap();
            assert_eq!(actual.into_rgb8(), reference, "I={isolated:?}");
        }
    }

    #[test]
    fn page_group_refuses_knockout_and_unsupported_blending_spaces() {
        for group in [
            dictionary! { "S" => "Transparency", "K" => true },
            dictionary! { "S" => "Transparency", "CS" => "DeviceCMYK" },
            dictionary! { "S" => "Transparency", "CS" => vec![Object::Name(b"ICCBased".to_vec()), Object::Null] },
            dictionary! { "S" => "Transparency", "I" => 1 },
            dictionary! { "S" => "Transparency", "Type" => "Other" },
            dictionary! { "S" => "Other" },
            dictionary! { "K" => false },
        ] {
            let mut doc = Document::load_mem(&type1c_pdf(false)).unwrap();
            let page = doc.get_pages()[&1];
            doc.get_dictionary_mut(page).unwrap().set("Group", group);
            let bytes = pdf_with_states(
                doc,
                dictionary! { "Half" => dictionary! { "ca" => 0.5 } },
                b"/Half gs 10 10 60 60 re f 40 40 50 50 re f",
            );
            let pages = PdfPages::from_bytes(&bytes).unwrap();
            for result in [pages.render(0), pages.render_for_ocr(0)] {
                let error = result.unwrap_err().to_string();
                assert!(error.contains("/Group"), "{error}");
            }
        }
    }

    #[test]
    fn translucent_stroke_is_atomic_across_subpaths_caps_and_joins() {
        let image = alpha_page(
            dictionary! { "Half" => dictionary! { "CA" => 0.5 } },
            b"/Half gs 1 0 0 RG 10 w 1 J 1 j
              10 50 m 90 50 l 50 10 m 50 90 l
              20 20 m 20 80 l 80 80 l S",
        );
        for (x, y) in [(50, 50), (30, 50), (20, 50), (20, 20), (50, 20)] {
            assert_eq!(image.get_pixel(x, y).0, [255, 128, 128], "{x},{y}");
        }
    }

    #[test]
    fn combined_translucent_fill_stroke_knocks_out_fill_under_the_stroke() {
        let states = dictionary! { "Alpha" => dictionary! { "ca" => 0.5, "CA" => 0.25 } };
        let prefix = b"/Alpha gs 1 0 0 rg 0 0 1 RG 10 w ";
        for operator in ["B", "B*", "b", "b*"] {
            let content = [
                prefix.as_slice(),
                format!("20 20 60 60 re {operator}").as_bytes(),
            ]
            .concat();
            let combined = alpha_page(states.clone(), &content);
            assert_eq!(combined.get_pixel(50, 50).0, [255, 128, 128]);
            for (x, y) in [(17, 50), (22, 50), (20, 20)] {
                assert_eq!(
                    combined.get_pixel(x, y).0,
                    [191, 191, 255],
                    "{operator} {x},{y}"
                );
            }
        }
        let separate = alpha_page(
            states,
            &[prefix.as_slice(), b"20 20 60 60 re f 20 20 60 60 re S"].concat(),
        );
        assert_eq!(separate.get_pixel(17, 50).0, [191, 191, 255]);
        assert_eq!(separate.get_pixel(22, 50).0, [191, 96, 160]);

        let zero_stroke = alpha_page(
            dictionary! { "Clear" => dictionary! { "CA" => 0 } },
            b"0 0 1 rg 0 0 100 100 re f
              /Clear gs 1 0 0 rg 10 w 20 20 60 60 re B",
        );
        assert_eq!(zero_stroke.get_pixel(50, 50).0, [255, 0, 0]);
        assert_eq!(zero_stroke.get_pixel(22, 50).0, [0, 0, 255]);
    }

    #[test]
    fn translucent_text_knocks_out_overlapping_glyphs_across_alpha_changes() {
        let states = dictionary! { "Half" => dictionary! { "ca" => 0.5 } };
        let once = alpha_page(
            states.clone(),
            b"/Half gs BT /F1 20 Tf 1 0 0 1 20 60 Tm <00> Tj ET",
        );
        assert!(once.pixels().any(|pixel| pixel.0 == [128; 3]));
        let overlapping = alpha_page(
            states.clone(),
            b"/Half gs BT /F1 20 Tf 1 0 0 1 20 60 Tm <00> Tj
              1 0 0 1 20 60 Tm <00> Tj ET",
        );
        assert_eq!(
            overlapping, once,
            "TK=true makes the whole text object atomic"
        );
        let late_alpha = alpha_page(
            states.clone(),
            b"BT /F1 20 Tf 1 0 0 1 20 60 Tm <00> Tj
              /Half gs 1 0 0 1 20 60 Tm <00> Tj ET",
        );
        assert_eq!(
            late_alpha, once,
            "the backdrop predates the opaque first glyph"
        );
        let separate = alpha_page(
            states,
            b"/Half gs BT /F1 20 Tf 1 0 0 1 20 60 Tm <00> Tj ET
              BT 1 0 0 1 20 60 Tm <00> Tj ET",
        );
        assert!(separate.pixels().any(|pixel| pixel.0 == [64; 3]));
        assert_ne!(separate, once, "ET ends the knockout group");
    }

    #[test]
    fn alpha_state_is_cumulative_dereferenced_clipped_and_scoped() {
        let base = type1c_pdf(false);
        let mut doc = Document::load_mem(&base).unwrap();
        let half = doc.add_object(Object::Real(0.5));
        let states = dictionary! {
            "Half" => dictionary! { "ca" => half },
            "Clear" => dictionary! { "ca" => 0 },
            "Stroke" => dictionary! { "CA" => 0.25 },
        };
        let content = b"/Half gs /Stroke gs
            q 0 0 50 100 re W n 0 0 100 100 re f Q
            q /Clear gs 0 0 100 100 re f Q
            60 10 20 20 re f";
        let image = PdfPages::from_bytes(&pdf_with_states(doc, states, content))
            .unwrap()
            .render(0)
            .unwrap()
            .into_luma8();
        assert_eq!(image.get_pixel(20, 50)[0], 128);
        assert_eq!(image.get_pixel(70, 50)[0], 255);
        assert_eq!(image.get_pixel(70, 80)[0], 128);
    }

    #[test]
    fn paint_backdrop_is_reused_and_counted_with_live_clipping_masks() {
        let graphics = GraphicsState::default();
        let mut raster =
            SupersampledRaster::new([0., 0., 8., 8.], true, Resolution::PagePoints).unwrap();
        raster.begin_object(false, &graphics, &[]).unwrap();
        assert!(
            raster.backdrop.is_none(),
            "opaque pages need no extra buffer"
        );
        raster.begin_object(true, &graphics, &[]).unwrap();
        raster.paint_alpha = 0.5;
        raster.mark(0, 0).unwrap();
        raster.mark(0, 0).unwrap();
        assert_eq!(&raster.ink[..3], &[127; 3]);
        let bytes = raster.working_bytes();
        let original = raster.backdrop.as_ref().unwrap().samples.as_ptr();
        raster.end_object();
        raster.begin_object(true, &graphics, &[]).unwrap();
        raster.mark(0, 0).unwrap();
        assert_eq!(&raster.ink[..3], &[191; 3]);
        assert_eq!(raster.backdrop.as_ref().unwrap().samples.as_ptr(), original);
        assert_eq!(raster.working_bytes(), bytes);
        let available = MAX_VECTOR_WORKING_BYTES as usize - bytes;
        check_clip_memory(bytes, available, &graphics, &[]).unwrap();
        assert!(check_clip_memory(bytes, available + 1, &graphics, &[]).is_err());
    }

    #[test]
    fn ext_gstate_line_parameters_are_cumulative_scoped_and_dereferenced() {
        let base = type1c_pdf(false);
        let mut doc = Document::load_mem(&base).unwrap();
        let width = doc.add_object(Object::Integer(4));
        let dash_length = doc.add_object(Object::Integer(5));
        let dash = doc.add_object(Object::Array(vec![dash_length.into(), 3.into()]));
        let phase = doc.add_object(Object::Integer(1));
        let state = doc.add_object(dictionary! {
            "LW" => width, "LC" => 2, "LJ" => 0, "ML" => 2,
            "D" => vec![dash.into(), phase.into()],
        });
        let states = dictionary! {
            "Wide" => state,
            "Thin" => dictionary! { "LW" => 2 },
        };
        let content = b"/Wide gs 10 20 m 80 20 l S
            q /Thin gs 10 40 m 80 40 l S Q
            10 60 m 80 60 l S
            BT /F1 12 Tf 10 75 Td /Thin gs 1 Tr <00> Tj ET
            30 90 m 80 90 l S";
        let explicit = b"4 w 2 J 0 j 2 M [5 3] 1 d 10 20 m 80 20 l S
            q 2 w 10 40 m 80 40 l S Q
            10 60 m 80 60 l S
            BT /F1 12 Tf 10 75 Td 2 w 1 Tr <00> Tj ET
            30 90 m 80 90 l S";
        let pages = PdfPages::from_bytes(&pdf_with_states(doc, states, content)).unwrap();
        let reference = render_with_text_content(&base, explicit);
        assert!(reference.as_raw().contains(&0));
        assert_eq!(pages.render(0).unwrap().into_luma8(), reference);
    }

    #[test]
    fn miter_limit_changes_join_geometry_and_restores_with_q() {
        let base = type1c_pdf(false);
        let path = b"8 w 20 20 m 20 50 l 50 50 l S";
        let render = |prefix: &[u8]| render_with_text_content(&base, &[prefix, path].concat());
        let default = render(b"");
        let bevel = render(b"2 j ");
        let limited = render(b"1 M ");
        assert_eq!(limited, bevel, "a right-angle miter exceeds the unit limit");
        assert_ne!(
            limited, default,
            "the limit must change the raster, not just state"
        );
        assert!(default.get_pixel(17, 47)[0] < limited.get_pixel(17, 47)[0]);
        assert_eq!(render(b"q 1 M Q "), default);
        let states = dictionary! { "Limit" => dictionary! { "ML" => 1 } };
        let content = [b"/Limit gs ".as_slice(), path].concat();
        let pages = PdfPages::from_bytes(&pdf_with_states(
            Document::load_mem(&base).unwrap(),
            states,
            &content,
        ))
        .unwrap();
        assert_eq!(pages.render(0).unwrap().into_luma8(), limited);
    }

    #[test]
    fn form_ext_gstate_uses_local_resources_and_restores_caller_geometry() {
        let base = type1c_pdf(false);
        let mut doc = Document::load_mem(&base).unwrap();
        let form = doc.add_object(Stream::new(
            dictionary! {
                "Type" => "XObject", "Subtype" => "Form",
                "BBox" => vec![0.into(), 0.into(), 100.into(), 100.into()],
                "Resources" => dictionary! {
                    "ExtGState" => dictionary! { "Line" => dictionary! { "LW" => 6 } },
                },
            },
            b"/Line gs 10 20 m 80 20 l S".to_vec(),
        ));
        let page = doc.get_pages()[&1];
        let mut resources = page_resources(&doc, page).unwrap().unwrap().clone();
        resources.set("XObject", dictionary! { "Box" => form });
        doc.get_dictionary_mut(page)
            .unwrap()
            .set("Resources", resources);
        let states = dictionary! { "Line" => dictionary! { "LW" => 2 } };
        let bytes = pdf_with_states(doc, states, b"/Line gs /Box Do 10 60 m 80 60 l S");
        let pages = PdfPages::from_bytes(&bytes).unwrap();
        let reference =
            render_with_text_content(&base, b"6 w 10 20 m 80 20 l S 2 w 10 60 m 80 60 l S");
        assert_eq!(pages.render(0).unwrap().into_luma8(), reference);
    }

    #[test]
    fn form_alpha_uses_local_state_and_restores_the_caller() {
        let base = type1c_pdf(false);
        let mut doc = Document::load_mem(&base).unwrap();
        let page = doc.get_pages()[&1];
        let mut resources = page_resources(&doc, page).unwrap().unwrap().clone();
        let form = doc.add_object(Stream::new(
            dictionary! {
                "Type" => "XObject", "Subtype" => "Form",
                "BBox" => vec![0.into(), 0.into(), 100.into(), 100.into()],
                "Resources" => dictionary! {
                    "ExtGState" => dictionary! { "Alpha" => dictionary! { "ca" => 0.25 } },
                },
            },
            b"/Alpha gs 10 10 30 30 re f".to_vec(),
        ));
        resources.set("XObject", dictionary! { "Box" => form });
        doc.get_dictionary_mut(page)
            .unwrap()
            .set("Resources", resources);
        let bytes = pdf_with_states(
            doc,
            dictionary! { "Alpha" => dictionary! { "ca" => 0.5 } },
            b"/Alpha gs /Box Do 60 10 30 30 re f",
        );
        let pages = PdfPages::from_bytes(&bytes).unwrap();
        let image = pages.render(0).unwrap().into_luma8();
        assert_eq!(image.get_pixel(20, 80)[0], 191);
        assert_eq!(image.get_pixel(70, 80)[0], 128);
    }

    fn isolated_form_page(body: &[u8], form_states: Dictionary, content: &[u8]) -> PdfPages {
        let mut doc = Document::load_mem(&type1c_pdf(false)).unwrap();
        let page = doc.get_pages()[&1];
        let form = doc.add_object(Stream::new(
            dictionary! {
                "Subtype" => "Form",
                "BBox" => vec![0.into(), 0.into(), 90.into(), 100.into()],
                "Group" => dictionary! { "S" => "Transparency", "I" => true },
                "Resources" => dictionary! { "ExtGState" => form_states },
            },
            body.to_vec(),
        ));
        let mut resources = page_resources(&doc, page).unwrap().unwrap().clone();
        resources.set("XObject", dictionary! { "Box" => form });
        doc.get_dictionary_mut(page)
            .unwrap()
            .set("Resources", resources);
        let bytes = pdf_with_states(
            doc,
            dictionary! {
                "Half" => dictionary! { "ca" => 0.5, "CA" => 0.25 },
                "Multiply" => dictionary! { "BM" => "Multiply" },
            },
            content,
        );
        PdfPages::from_bytes(&bytes).unwrap()
    }

    #[test]
    fn isolated_form_opacity_applies_once_to_overlapping_objects() {
        let page = isolated_form_page(
            b"1 0 0 rg 0 0 60 100 re f 30 0 60 100 re f",
            Dictionary::new(),
            b"0 0 1 rg 0 0 100 100 re f /Half gs /Box Do
              0 1 0 rg 90 0 10 100 re f",
        );
        let image = page.render(0).unwrap().into_rgb8();
        for x in [10, 40, 80] {
            assert_eq!(image[(x, 50)].0, [128, 0, 128], "group opacity at {x}");
        }
        assert_eq!(image[(95, 50)].0, [0, 128, 128], "caller alpha restored");
        let ocr = page.render_for_ocr(0).unwrap().into_rgb8();
        assert_eq!(ocr[(167, 208)].0, [128, 0, 128]);
    }

    #[test]
    fn isolated_form_resets_inherited_blend_and_stroke_alpha() {
        let page = isolated_form_page(
            b"1 0 0 rg 0 0 60 100 re f
              0 1 0 rg 30 0 60 100 re f
              1 1 1 RG 10 w 10 10 m 80 10 l S",
            Dictionary::new(),
            b"0.2 0.6 0.8 rg 0 0 100 100 re f /Half gs /Multiply gs /Box Do",
        );
        let image = page.render(0).unwrap().into_rgb8();
        // Internal Normal blending makes the overlap green before the entire
        // group is multiplied against the backdrop with the caller's ca=0.5.
        assert_eq!(image[(40, 50)].0, [26, 153, 102]);
        assert_eq!(image[(10, 50)].0, [51, 77, 102]);
        // CA=0.25 belongs to the caller. The group's white stroke is opaque,
        // so multiplying it leaves the colored backdrop unchanged.
        assert_eq!(image[(40, 90)].0, [51, 153, 204]);
    }

    #[test]
    fn isolated_form_internal_blend_never_sees_the_page_backdrop() {
        let page = isolated_form_page(
            b"/Mode gs 0.8 0.4 0.2 rg 0 0 100 100 re f",
            dictionary! { "Mode" => dictionary! { "BM" => "Multiply" } },
            b"0.2 0.6 0.8 rg 0 0 100 100 re f /Box Do",
        );
        let image = page.render(0).unwrap().into_rgb8();
        assert_eq!(image[(40, 50)].0, [204, 102, 51]);
        assert_eq!(image[(95, 50)].0, [51, 153, 204], "Form BBox clips paint");
    }

    #[test]
    fn nested_isolated_forms_composite_once_and_restore_transforms_and_clips() {
        let mut doc = Document::load_mem(&type1c_pdf(false)).unwrap();
        let page = doc.get_pages()[&1];
        let group = doc.add_object(dictionary! {
            "Type" => "Group", "S" => "Transparency", "I" => true, "K" => false,
            "CS" => "DeviceRGB",
        });
        let inner = doc.add_object(Stream::new(
            dictionary! {
                "Subtype" => "Form", "Group" => group,
                "BBox" => vec![0.into(), 0.into(), 50.into(), 100.into()],
            },
            b"0 g 0 0 100 100 re f 0 0 100 100 re f".to_vec(),
        ));
        let empty = doc.add_object(Stream::new(
            dictionary! {
                "Subtype" => "Form", "Group" => group,
                "BBox" => vec![0.into(), 0.into(), 100.into(), 100.into()],
            },
            Vec::new(),
        ));
        let outer = doc.add_object(Stream::new(
            dictionary! {
                "Subtype" => "Form", "Group" => group,
                "Matrix" => vec![1.into(), 0.into(), 0.into(), 1.into(), 10.into(), 0.into()],
                "BBox" => vec![0.into(), 0.into(), 40.into(), 100.into()],
                "Resources" => dictionary! {
                    "XObject" => dictionary! { "Inner" => inner, "Empty" => empty },
                    "ExtGState" => dictionary! { "Half" => dictionary! { "ca" => 0.5 } },
                },
            },
            b"/Half gs /Empty Do /Inner Do".to_vec(),
        ));
        let mut resources = page_resources(&doc, page).unwrap().unwrap().clone();
        resources.set("XObject", dictionary! { "Outer" => outer });
        doc.get_dictionary_mut(page)
            .unwrap()
            .set("Resources", resources);
        let bytes = pdf_with_states(
            doc,
            dictionary! { "Half" => dictionary! { "ca" => 0.5 } },
            b"q 20 0 60 100 re W n /Half gs /Outer Do Q
              0 g 90 0 10 100 re f",
        );
        let image = PdfPages::from_bytes(&bytes)
            .unwrap()
            .render(0)
            .unwrap()
            .into_luma8();
        assert_eq!(image[(15, 50)][0], 255, "caller clip");
        assert_eq!(image[(25, 50)][0], 191, "nested opacity 0.5 * 0.5");
        assert_eq!(image[(55, 50)][0], 255, "transformed Form BBox");
        assert_eq!(image[(95, 50)][0], 0, "parent clip/CTM/opacity restored");
    }

    #[test]
    fn isolated_group_buffers_and_sampling_share_bounded_page_resources() {
        let mut raster = SupersampledRaster::new_with_blending(
            [0., 0., 8., 8.],
            true,
            Resolution::PagePoints,
            true,
        )
        .unwrap();
        let graphics = GraphicsState::default();
        let mut budget = RenderBudget::default();
        let bytes = raster.sample_bytes();
        let mut child = raster.isolated_layer(&graphics, &[], &mut budget).unwrap();
        assert_eq!(child.working_bytes(), bytes * 2);
        let grandchild = child.isolated_layer(&graphics, &[], &mut budget).unwrap();
        assert_eq!(grandchild.working_bytes(), bytes * 3);
        assert_eq!(budget.group_samples, 2 * 32 * 32);
        raster.retained_bytes = MAX_VECTOR_WORKING_BYTES as usize - 2 * bytes + 1;
        assert!(raster.isolated_layer(&graphics, &[], &mut budget).is_err());
        budget.group_samples = MAX_GROUP_SAMPLES;
        assert!(budget.charge_group(1, 1).is_err());
    }

    #[test]
    fn ext_gstate_rejects_malformed_and_unimplemented_paint_parameters() {
        let base = type1c_pdf(false);
        for (key, value) in [
            ("Type", Object::Name(b"Other".to_vec())),
            ("LW", Object::Integer(-1)),
            ("LC", Object::Integer(3)),
            ("LJ", Object::Integer(-1)),
            ("ML", Object::Real(0.5)),
            (
                "D",
                Object::Array(vec![Object::Array(vec![0.into()]), 0.into()]),
            ),
            (
                "D",
                Object::Array(vec![Object::Array(vec![1.into(); 65]), 0.into()]),
            ),
            ("CA", Object::Real(1.01)),
            ("ca", Object::Real(-0.01)),
            ("ca", Object::Boolean(false)),
            ("BM", Object::Name(b"UnrecognizedMode".to_vec())),
            ("SMask", Object::Dictionary(Dictionary::new())),
            ("SA", Object::Boolean(true)),
            ("AIS", Object::Boolean(true)),
            ("OP", Object::Boolean(true)),
            ("op", Object::Boolean(true)),
            ("TK", Object::Boolean(false)),
            ("Unknown", Object::Integer(0)),
        ] {
            let mut state = Dictionary::new();
            state.set(key, value);
            let bytes = pdf_with_states(
                Document::load_mem(&base).unwrap(),
                dictionary! { "Bad" => state },
                b"/Bad gs 10 10 20 20 re f",
            );
            let error = PdfPages::from_bytes(&bytes)
                .unwrap()
                .render(0)
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("operation 0 (gs)") && error.contains(&format!("/{key}")),
                "{error}"
            );
        }
        for key in ["LW", "CA", "ca"] {
            for value in [Object::Real(f32::INFINITY), Object::Real(f32::NAN)] {
                let mut state = Dictionary::new();
                state.set(key, value);
                assert!(
                    apply_ext_gstate(
                        &Document::new(),
                        &state,
                        b"NonFinite",
                        &mut GraphicsState::default(),
                    )
                    .is_err()
                );
            }
        }
    }
}
