//! Bounded direct `sh` painting. ISO 32000-1, 8.7.4 and 7.10 define the
//! geometry and the one-input exponential/stitching colour functions.

use anyhow::{Context, Result, ensure};
use lopdf::{Dictionary, Document, Object};

use super::image_paint::ImageBudget;
use super::{DeviceColorSpace, GraphicsState, Point, SupersampledRaster};

const MAX_FUNCTION_NODES: usize = 4096;
const MAX_FUNCTION_DEPTH: usize = 16;
const MAX_STITCH_PARTS: usize = 256;

#[derive(Clone, Copy)]
pub(super) struct PaintShading<'a> {
    pub dictionary: &'a Dictionary,
    pub resources: Option<&'a Dictionary>,
}

pub(super) struct Shading {
    space: DeviceColorSpace,
    axis: [f64; 4],
    domain: [f64; 2],
    extend: [bool; 2],
    bbox: Option<[f64; 4]>,
    functions: Vec<Function>,
    separate_components: bool,
    work: u64,
}

impl PaintShading<'_> {
    pub(super) fn load(self, doc: &Document, nodes: &mut usize) -> Result<Shading> {
        let dict = self.dictionary;
        let kind = dict.get_deref(b"ShadingType", doc)?.as_i64()?;
        ensure!(
            kind == 2,
            "unsupported ShadingType {kind}; expected an axial shading"
        );
        let value = dict.get_deref(b"ColorSpace", doc)?;
        let space = match value {
            Object::Name(name) => super::resolve_device_color_space(doc, self.resources, name)
                .map_err(anyhow::Error::msg)?,
            value => super::device_space_object(doc, value)
                .context("unsupported shading colour space")?,
        };
        space
            .check_resource_default(doc, self.resources)
            .map_err(anyhow::Error::msg)?;
        let components = match space {
            DeviceColorSpace::Gray => 1,
            DeviceColorSpace::Rgb => 3,
            DeviceColorSpace::Cmyk => 4,
        };
        let axis = numbers::<4>(doc, dict.get(b"Coords")?, "axial Coords")?;
        ensure!(
            axis[0] != axis[2] || axis[1] != axis[3],
            "degenerate axial shading axis"
        );
        let domain = match dict.get(b"Domain") {
            Ok(value) => numbers::<2>(doc, value, "shading Domain")?,
            Err(_) => [0.0, 1.0],
        };
        let extend = match dict.get(b"Extend") {
            Ok(value) => {
                let values = doc.dereference(value)?.1.as_array()?;
                ensure!(values.len() == 2, "shading Extend requires two booleans");
                [
                    doc.dereference(&values[0])?.1.as_bool()?,
                    doc.dereference(&values[1])?.1.as_bool()?,
                ]
            }
            Err(_) => [false; 2],
        };
        let bbox = dict
            .get(b"BBox")
            .ok()
            .map(|value| numbers::<4>(doc, value, "shading BBox"))
            .transpose()?;
        if let Some([x0, y0, x1, y1]) = bbox {
            ensure!(x0 <= x1 && y0 <= y1, "reversed shading BBox");
        }
        if let Ok(value) = dict.get(b"AntiAlias") {
            // Our fixed supersample grid also samples these functions. The
            // standard permits devices to ignore this optional filter hint.
            doc.dereference(value)?.1.as_bool()?;
        }
        // Background belongs to shading patterns. Direct sh explicitly ignores
        // it and leaves undefined parts of the shading's domain unpainted.
        let function = dict.get_deref(b"Function", doc)?;
        let separate_components = matches!(function, Object::Array(_));
        let functions = if let Object::Array(values) = function {
            ensure!(
                values.len() == components,
                "shading function array has the wrong component count"
            );
            values
                .iter()
                .map(|value| Function::load(doc, value, 1, nodes, 0))
                .collect::<Result<Vec<_>>>()?
        } else {
            vec![Function::load(doc, function, components, nodes, 0)?]
        };
        let low = domain[0].min(domain[1]);
        let high = domain[0].max(domain[1]);
        for function in &functions {
            ensure!(
                function.domain[0] <= low && function.domain[1] >= high,
                "function Domain does not contain the shading Domain"
            );
        }
        let work = 1 + functions.iter().map(|function| function.work).sum::<u64>();
        Ok(Shading {
            space,
            axis,
            domain,
            extend,
            bbox,
            functions,
            separate_components,
            work,
        })
    }
}

impl Shading {
    pub(super) fn is_color(&self) -> bool {
        self.space != DeviceColorSpace::Gray
    }

    pub(super) fn paint(
        &self,
        raster: &mut SupersampledRaster,
        graphics: &GraphicsState,
        budget: &mut ImageBudget,
    ) -> Result<(), String> {
        let matrix = graphics.ctm;
        let det = matrix.a * matrix.d - matrix.b * matrix.c;
        if !det.is_finite() {
            return Err("non-finite shading placement".to_owned());
        }
        if det == 0.0 || graphics.fill_alpha == 0.0 {
            return Ok(());
        }
        let (left, top, right, bottom) = if let Some([x0, y0, x1, y1]) = self.bbox {
            if x0 == x1 || y0 == y1 {
                return Ok(());
            }
            let corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
                .map(|(x, y)| raster.device_point(matrix.point(Point { x, y })));
            if corners
                .iter()
                .any(|point| !point.x.is_finite() || !point.y.is_finite())
            {
                return Err("shading BBox exceeds page coordinates".to_owned());
            }
            (
                corners
                    .iter()
                    .map(|p| p.x)
                    .fold(f64::INFINITY, f64::min)
                    .floor() as u32,
                corners
                    .iter()
                    .map(|p| p.y)
                    .fold(f64::INFINITY, f64::min)
                    .floor() as u32,
                (corners
                    .iter()
                    .map(|p| p.x)
                    .fold(f64::NEG_INFINITY, f64::max)
                    .ceil() as u32)
                    .min(raster.high_width),
                (corners
                    .iter()
                    .map(|p| p.y)
                    .fold(f64::NEG_INFINITY, f64::max)
                    .ceil() as u32)
                    .min(raster.high_height),
            )
        } else {
            (0, 0, raster.high_width, raster.high_height)
        };
        if right <= left || bottom <= top {
            return Ok(());
        }
        let work = u64::from(right - left)
            .checked_mul(u64::from(bottom - top))
            .and_then(|samples| samples.checked_mul(self.work))
            .ok_or("shading sample work overflow")?;
        budget.charge_samples(work)?;
        // sh is one paint operation. Each sample is visited once; it must not
        // reuse a completed path/text object's captured backdrop.
        raster.end_object();
        let scale = raster.samples_per_point;
        let [x0, y0, x1, y1] = self.axis;
        let dx = x1 - x0;
        let dy = y1 - y0;
        let length_squared = dx * dx + dy * dy;
        for y in top..bottom {
            let page_y = raster.bounds[3] - (f64::from(y) + 0.5) / scale - matrix.f;
            for x in left..right {
                let index = y as usize * raster.high_width as usize + x as usize;
                if raster
                    .clip
                    .as_ref()
                    .is_some_and(|clip| !clip.contains(index))
                {
                    continue;
                }
                let page_x = raster.bounds[0] + (f64::from(x) + 0.5) / scale - matrix.e;
                let u = (matrix.d * page_x - matrix.c * page_y) / det;
                let v = (matrix.a * page_y - matrix.b * page_x) / det;
                if !u.is_finite() || !v.is_finite() {
                    return Err("shading sample exceeds the supported coordinate range".to_owned());
                }
                if self.bbox.is_some_and(|[left, bottom, right, top]| {
                    u < left || u >= right || v < bottom || v >= top
                }) {
                    continue;
                }
                let s = (dx * (u - x0) + dy * (v - y0)) / length_squared;
                if !s.is_finite() {
                    return Err("axial shading parameter overflow".to_owned());
                }
                if (s < 0.0 && !self.extend[0]) || (s > 1.0 && !self.extend[1]) {
                    continue;
                }
                let rgb = self.color(s.clamp(0.0, 1.0));
                if !raster.blended.is_empty() {
                    raster.composite_blended(index, rgb, graphics.fill_alpha, graphics.blend_mode);
                } else {
                    let start = index * raster.channels;
                    for (channel, ink) in raster.ink[start..start + raster.channels]
                        .iter_mut()
                        .enumerate()
                    {
                        let background = f64::from(255 - *ink);
                        let result = rgb[channel] * 255.0 * graphics.fill_alpha
                            + background * (1.0 - graphics.fill_alpha);
                        *ink = 255 - result.round().clamp(0.0, 255.0) as u8;
                    }
                }
            }
        }
        Ok(())
    }

    fn color(&self, s: f64) -> [f64; 3] {
        let t = self.domain[0] + s * (self.domain[1] - self.domain[0]);
        let values = if self.separate_components {
            let mut values = [0.0; 4];
            for (value, function) in values.iter_mut().zip(&self.functions) {
                *value = function.evaluate(t)[0];
            }
            values
        } else {
            self.functions[0].evaluate(t)
        }
        .map(|value| value.clamp(0.0, 1.0));
        match self.space {
            DeviceColorSpace::Gray => [values[0]; 3],
            DeviceColorSpace::Rgb => [values[0], values[1], values[2]],
            // Match the existing device-CMYK path/image approximation.
            DeviceColorSpace::Cmyk => {
                [values[0], values[1], values[2]].map(|ink| (1.0 - ink - values[3]).max(0.0))
            }
        }
    }
}

struct Function {
    domain: [f64; 2],
    range: Vec<[f64; 2]>,
    kind: FunctionKind,
    work: u64,
}

enum FunctionKind {
    Exponential {
        start: [f64; 4],
        delta: [f64; 4],
        exponent: f64,
    },
    Stitching {
        children: Vec<Function>,
        bounds: Vec<f64>,
        encode: Vec<[f64; 2]>,
    },
}

impl Function {
    fn load(
        doc: &Document,
        value: &Object,
        components: usize,
        nodes: &mut usize,
        depth: usize,
    ) -> Result<Self> {
        ensure!(
            depth < MAX_FUNCTION_DEPTH,
            "shading function nesting limit exceeded (possibly recursive)"
        );
        ensure!(
            *nodes < MAX_FUNCTION_NODES,
            "page shading function node limit exceeded"
        );
        *nodes += 1;
        let value = doc.dereference(value)?.1;
        let dict = value
            .as_dict()
            .context("shading functions must be exponential or stitching dictionaries")?;
        let kind = dict.get_deref(b"FunctionType", doc)?.as_i64()?;
        let domain = numbers::<2>(doc, dict.get(b"Domain")?, "function Domain")?;
        ensure!(domain[0] <= domain[1], "reversed function Domain");
        let range = match dict.get(b"Range") {
            Ok(value) => numeric_array(doc, value, components * 2, "function Range")?
                .as_chunks::<2>()
                .0
                .to_vec(),
            Err(_) => Vec::new(),
        };
        ensure!(
            range.iter().all(|[low, high]| low <= high),
            "reversed function Range"
        );
        let (kind, work) = match kind {
            2 => {
                let start = component_array(doc, dict, b"C0", components, 0.0)?;
                let end = component_array(doc, dict, b"C1", components, 1.0)?;
                let exponent = number(doc, dict.get(b"N")?, "function exponent")?;
                ensure!(
                    exponent.fract() == 0.0 || domain[0] >= 0.0,
                    "fractional function exponent requires a nonnegative Domain"
                );
                ensure!(
                    exponent >= 0.0 || domain[1] < 0.0 || domain[0] > 0.0,
                    "negative function exponent requires a Domain excluding zero"
                );
                let delta = std::array::from_fn(|i| end[i] - start[i]);
                // x^N is monotone on either side of zero. Check both ends and
                // zero when present before any per-device-sample evaluation.
                for x in [domain[0], domain[1], 0.0_f64.clamp(domain[0], domain[1])] {
                    let power = x.powf(exponent);
                    ensure!(
                        power.is_finite()
                            && start
                                .iter()
                                .zip(delta)
                                .all(|(start, delta)| (start + power * delta).is_finite()),
                        "shading function overflows within its Domain"
                    );
                }
                (
                    FunctionKind::Exponential {
                        start,
                        delta,
                        exponent,
                    },
                    1,
                )
            }
            3 => {
                let values = dict.get_deref(b"Functions", doc)?.as_array()?;
                ensure!(
                    !values.is_empty() && values.len() <= MAX_STITCH_PARTS,
                    "stitching function requires 1..={MAX_STITCH_PARTS} children"
                );
                ensure!(
                    values.len() == 1 || domain[0] < domain[1],
                    "empty stitching function Domain"
                );
                let bounds = numeric_array(
                    doc,
                    dict.get(b"Bounds")?,
                    values.len() - 1,
                    "stitching Bounds",
                )?;
                let mut previous = domain[0];
                for (i, &bound) in bounds.iter().enumerate() {
                    ensure!(
                        bound > previous
                            && (bound < domain[1] || i + 1 == bounds.len() && bound == domain[1]),
                        "stitching Bounds must increase within the Domain"
                    );
                    previous = bound;
                }
                let encode = numeric_array(
                    doc,
                    dict.get(b"Encode")?,
                    values.len() * 2,
                    "stitching Encode",
                )?
                .as_chunks::<2>()
                .0
                .to_vec();
                let children = values
                    .iter()
                    .map(|value| Self::load(doc, value, components, nodes, depth + 1))
                    .collect::<Result<Vec<_>>>()?;
                let work = 1
                    + u64::from(values.len().ilog2())
                    + children.iter().map(|child| child.work).max().unwrap_or(0);
                (
                    FunctionKind::Stitching {
                        children,
                        bounds,
                        encode,
                    },
                    work,
                )
            }
            other => anyhow::bail!("unsupported PDF shading function type {other}"),
        };
        Ok(Self {
            domain,
            range,
            kind,
            work,
        })
    }

    fn evaluate(&self, x: f64) -> [f64; 4] {
        let x = x.clamp(self.domain[0], self.domain[1]);
        let mut values = match &self.kind {
            FunctionKind::Exponential {
                start,
                delta,
                exponent,
            } => {
                let power = x.powf(*exponent);
                std::array::from_fn(|i| start[i] + power * delta[i])
            }
            FunctionKind::Stitching {
                children,
                bounds,
                encode,
            } => {
                // ISO 32000-1, 7.10.4: the interval to the right owns a knot;
                // the final interval alone includes its upper endpoint.
                let i = bounds.partition_point(|bound| x >= *bound);
                let low = if i == 0 {
                    self.domain[0]
                } else {
                    bounds[i - 1]
                };
                let high = bounds.get(i).copied().unwrap_or(self.domain[1]);
                let [start, end] = encode[i];
                let argument = if low == high {
                    start
                } else {
                    start + (x - low) / (high - low) * (end - start)
                };
                children[i].evaluate(argument)
            }
        };
        for (value, &[low, high]) in values.iter_mut().zip(&self.range) {
            *value = value.clamp(low, high);
        }
        values
    }
}

fn number(doc: &Document, value: &Object, what: &str) -> Result<f64> {
    let value = match doc.dereference(value)?.1 {
        Object::Integer(value) => *value as f64,
        Object::Real(value) => f64::from(*value),
        _ => anyhow::bail!("{what} requires numbers"),
    };
    ensure!(value.is_finite(), "{what} requires finite numbers");
    Ok(value)
}

fn numeric_array(doc: &Document, value: &Object, length: usize, what: &str) -> Result<Vec<f64>> {
    let values = doc.dereference(value)?.1.as_array()?;
    ensure!(values.len() == length, "{what} requires {length} values");
    values
        .iter()
        .map(|value| number(doc, value, what))
        .collect()
}

fn numbers<const N: usize>(doc: &Document, value: &Object, what: &str) -> Result<[f64; N]> {
    let values = numeric_array(doc, value, N, what)?;
    Ok(std::array::from_fn(|i| values[i]))
}

fn component_array(
    doc: &Document,
    dict: &Dictionary,
    key: &[u8],
    components: usize,
    default: f64,
) -> Result<[f64; 4]> {
    let values = match dict.get(key) {
        Ok(value) => numeric_array(doc, value, components, "exponential function colour")?,
        Err(_) => {
            ensure!(
                components == 1,
                "default exponential function colours have one component"
            );
            vec![default]
        }
    };
    Ok(std::array::from_fn(|i| {
        values.get(i).copied().unwrap_or(0.0)
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use lopdf::dictionary;

    fn exponential(start: f32, end: f32) -> Object {
        dictionary! {
            "FunctionType" => 2, "Domain" => vec![0.into(), 1.into()],
            "C0" => vec![start.into()], "C1" => vec![end.into()], "N" => 1,
        }
        .into()
    }

    fn function(value: Object, components: usize) -> Function {
        Function::load(&Document::new(), &value, components, &mut 0, 0).unwrap()
    }

    #[test]
    fn exponential_functions_apply_domain_then_power_then_range() {
        let f = function(dictionary! {
            "FunctionType" => 2, "Domain" => vec![0.into(), 1.into()],
            "C0" => vec![0.into(), 1.into(), 0.into()],
            "C1" => vec![1.into(), 0.into(), 2.into()], "N" => 2,
            "Range" => vec![0.into(), Object::Real(0.75), Object::Real(0.25), 1.into(), 0.into(), 1.into()],
        }.into(), 3);
        assert_eq!(&f.evaluate(0.5)[..3], &[0.25, 0.75, 0.5]);
        assert_eq!(&f.evaluate(-5.0)[..3], &[0.0, 1.0, 0.0]);
        assert_eq!(&f.evaluate(5.0)[..3], &[0.75, 0.25, 1.0]);
        let f = function(
            dictionary! {
                "FunctionType" => 2, "Domain" => vec![(-4).into(), (-1).into()], "N" => -1,
            }
            .into(),
            1,
        );
        assert_eq!(f.evaluate(-2.0)[0], -0.5);
    }

    #[test]
    fn stitching_functions_reverse_encode_and_assign_knots_to_the_right() {
        let f = function(dictionary! {
            "FunctionType" => 3, "Domain" => vec![0.into(), 1.into()],
            "Functions" => vec![exponential(0.0, 1.0), exponential(0.0, 0.5), exponential(0.75, 1.0)],
            "Bounds" => vec![Object::Real(0.25), Object::Real(0.75)],
            "Encode" => vec![0.into(), 1.into(), 1.into(), 0.into(), 0.into(), 1.into()],
        }.into(), 1);
        for (input, expected) in [
            (0.125, 0.5),
            (0.25, 0.5),
            (0.5, 0.25),
            (0.75, 0.75),
            (1.0, 1.0),
        ] {
            assert_eq!(f.evaluate(input)[0], expected, "x={input}");
        }
        assert!(f.evaluate(0.249)[0] > 0.99);
        let endpoint = function(dictionary! {
            "FunctionType" => 3, "Domain" => vec![0.into(), 1.into()],
            "Functions" => vec![exponential(0.0, 1.0), exponential(0.25, 0.5)],
            "Bounds" => vec![1.into()], "Encode" => vec![0.into(), 1.into(), 0.into(), 1.into()],
        }.into(), 1);
        assert_eq!(endpoint.evaluate(1.0)[0], 0.25);
        let point = function(
            dictionary! {
                "FunctionType" => 3, "Domain" => vec![Object::Real(0.5), Object::Real(0.5)],
                "Functions" => vec![exponential(0.0, 1.0)], "Bounds" => Vec::<Object>::new(),
                "Encode" => vec![Object::Real(0.25), Object::Real(0.75)],
            }
            .into(),
            1,
        );
        assert_eq!(point.evaluate(9.0)[0], 0.25);
    }

    #[test]
    fn invalid_function_domains_ranges_and_recursion_fail_before_sampling() {
        let doc = Document::new();
        for (domain, exponent) in [
            (vec![(-1).into(), 1.into()], Object::Real(0.5)),
            (vec![0.into(), 1.into()], (-1).into()),
            (vec![0.into(), 2.into()], 1024.into()),
            (vec![1.into(), 0.into()], 1.into()),
        ] {
            let value =
                dictionary! { "FunctionType" => 2, "Domain" => domain, "N" => exponent }.into();
            assert!(Function::load(&doc, &value, 1, &mut 0, 0).is_err());
        }
        for key in ["Range", "C0", "C1"] {
            let mut value = exponential(0.0, 1.0);
            value
                .as_dict_mut()
                .unwrap()
                .set(key, vec![1.into(), 0.into()]);
            assert!(Function::load(&doc, &value, 1, &mut 0, 0).is_err());
        }
        let mut recursive = Document::new();
        let id = recursive.new_object_id();
        recursive.set_object(
            id,
            dictionary! {
                "FunctionType" => 3, "Domain" => vec![0.into(), 1.into()],
                "Functions" => vec![id.into()], "Bounds" => Vec::<Object>::new(),
                "Encode" => vec![0.into(), 1.into()],
            },
        );
        let error = Function::load(&recursive, &id.into(), 1, &mut 0, 0)
            .err()
            .unwrap();
        assert!(error.to_string().contains("nesting limit"));
        let mut nodes = MAX_FUNCTION_NODES;
        let error = Function::load(&doc, &exponential(0.0, 1.0), 1, &mut nodes, 0)
            .err()
            .unwrap();
        assert!(error.to_string().contains("node limit"));
    }

    #[test]
    fn image_and_shading_sampling_share_the_page_budget() {
        let doc = Document::new();
        let dict = dictionary! {
            "ShadingType" => 2, "Coords" => vec![0.into(), 0.into(), 1.into(), 0.into()],
            "ColorSpace" => "DeviceGray", "Function" => exponential(0.0, 1.0),
        };
        let shading = PaintShading {
            dictionary: &dict,
            resources: None,
        }
        .load(&doc, &mut 0)
        .unwrap();
        let mut raster = SupersampledRaster::new(
            [0.0, 0.0, 1.0, 1.0],
            false,
            super::super::Resolution::PagePoints,
        )
        .unwrap();
        let mut budget = ImageBudget::default();
        budget.charge_samples(1 << 28).unwrap();
        let error = shading
            .paint(&mut raster, &GraphicsState::default(), &mut budget)
            .unwrap_err();
        assert!(error.contains("sampling budget"));
    }
}
