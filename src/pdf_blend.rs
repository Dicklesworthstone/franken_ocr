//! PDF blend functions and source-over compositing in the admitted RGB space.
//!
//! ISO 32000-1, 11.3.5 (Tables 136/137), 11.3.6 and 11.6.3 define the
//! functions, premultiplied compositing equation and BM fallback arrays:
//! https://opensource.adobe.com/dc-acrobat-sdk-docs/pdfstandards/PDF32000_2008.pdf
//! ColorDodge/ColorBurn use the corrected continuous boundary cases in Adobe's
//! June 2009 supplement, 3.1 (also adopted in ISO 32000-2):
//! https://www.adobe.com/content/dam/cc1/en/devnet/pdf/pdfs/adobe_supplement_iso32000_1.pdf

use lopdf::{Document, Object};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum BlendMode {
    #[default]
    Normal,
    Multiply,
    Screen,
    Overlay,
    Darken,
    Lighten,
    ColorDodge,
    ColorBurn,
    HardLight,
    SoftLight,
    Difference,
    Exclusion,
    Hue,
    Saturation,
    Color,
    Luminosity,
}

impl BlendMode {
    fn named(name: &[u8]) -> Option<Self> {
        Some(match name {
            b"Normal" | b"Compatible" => Self::Normal,
            b"Multiply" => Self::Multiply,
            b"Screen" => Self::Screen,
            b"Overlay" => Self::Overlay,
            b"Darken" => Self::Darken,
            b"Lighten" => Self::Lighten,
            b"ColorDodge" => Self::ColorDodge,
            b"ColorBurn" => Self::ColorBurn,
            b"HardLight" => Self::HardLight,
            b"SoftLight" => Self::SoftLight,
            b"Difference" => Self::Difference,
            b"Exclusion" => Self::Exclusion,
            b"Hue" => Self::Hue,
            b"Saturation" => Self::Saturation,
            b"Color" => Self::Color,
            b"Luminosity" => Self::Luminosity,
            _ => return None,
        })
    }

    pub(super) fn parse(doc: &Document, value: &Object) -> Result<Self, String> {
        let value = doc.dereference(value).map_err(|e| e.to_string())?.1;
        match value {
            Object::Name(name) => Self::named(name).ok_or_else(|| {
                format!("unrecognized blend mode /{}", String::from_utf8_lossy(name))
            }),
            Object::Array(names) => {
                let mut selected = None;
                for name in names {
                    let name = doc
                        .dereference(name)
                        .map_err(|e| e.to_string())?
                        .1
                        .as_name()
                        .map_err(|_| "blend-mode fallback array must contain only names")?;
                    if selected.is_none() {
                        selected = Self::named(name);
                    }
                }
                // ISO 32000-1, 11.6.3 explicitly requires Normal if no entry
                // is recognized. Validate the entire array before admitting it.
                Ok(selected.unwrap_or(Self::Normal))
            }
            _ => Err("blend mode must be a name or an array of names".to_owned()),
        }
    }

    fn color(self, backdrop: [f64; 3], source: [f64; 3]) -> [f64; 3] {
        match self {
            Self::Hue => set_lum(set_sat(source, sat(backdrop)), lum(backdrop)),
            Self::Saturation => set_lum(set_sat(backdrop, sat(source)), lum(backdrop)),
            Self::Color => set_lum(source, lum(backdrop)),
            Self::Luminosity => set_lum(backdrop, lum(source)),
            _ => std::array::from_fn(|i| self.component(backdrop[i], source[i])),
        }
    }

    fn component(self, backdrop: f64, source: f64) -> f64 {
        match self {
            Self::Normal => source,
            Self::Multiply => backdrop * source,
            Self::Screen => backdrop + source - backdrop * source,
            Self::Overlay => Self::HardLight.component(source, backdrop),
            Self::Darken => backdrop.min(source),
            Self::Lighten => backdrop.max(source),
            Self::ColorDodge => {
                if backdrop == 0.0 {
                    0.0
                } else if backdrop >= 1.0 - source {
                    1.0
                } else {
                    backdrop / (1.0 - source)
                }
            }
            Self::ColorBurn => {
                if backdrop == 1.0 {
                    1.0
                } else if 1.0 - backdrop >= source {
                    0.0
                } else {
                    1.0 - (1.0 - backdrop) / source
                }
            }
            Self::HardLight => {
                if source <= 0.5 {
                    2.0 * backdrop * source
                } else {
                    1.0 - 2.0 * (1.0 - backdrop) * (1.0 - source)
                }
            }
            Self::SoftLight => {
                if source <= 0.5 {
                    backdrop - (1.0 - 2.0 * source) * backdrop * (1.0 - backdrop)
                } else {
                    let d = if backdrop <= 0.25 {
                        ((16.0 * backdrop - 12.0) * backdrop + 4.0) * backdrop
                    } else {
                        backdrop.sqrt()
                    };
                    backdrop + (2.0 * source - 1.0) * (d - backdrop)
                }
            }
            Self::Difference => (backdrop - source).abs(),
            Self::Exclusion => backdrop + source - 2.0 * backdrop * source,
            Self::Hue | Self::Saturation | Self::Color | Self::Luminosity => {
                unreachable!("nonseparable blend modes are evaluated as RGB triples")
            }
        }
    }
}

fn lum(color: [f64; 3]) -> f64 {
    0.3 * color[0] + 0.59 * color[1] + 0.11 * color[2]
}

fn sat(color: [f64; 3]) -> f64 {
    color.into_iter().fold(f64::NEG_INFINITY, f64::max)
        - color.into_iter().fold(f64::INFINITY, f64::min)
}

fn set_lum(mut color: [f64; 3], lightness: f64) -> [f64; 3] {
    let delta = lightness - lum(color);
    color = color.map(|c| c + delta);
    let minimum = color.into_iter().fold(f64::INFINITY, f64::min);
    let maximum = color.into_iter().fold(f64::NEG_INFINITY, f64::max);
    // ClipColor scales around the requested luminance, preserving it while
    // bringing every component into gamut. The denominators are positive in
    // their respective branches, including for achromatic inputs.
    if minimum < 0.0 {
        color = color.map(|c| lightness + (c - lightness) * lightness / (lightness - minimum));
    }
    if maximum > 1.0 {
        color =
            color.map(|c| lightness + (c - lightness) * (1.0 - lightness) / (maximum - lightness));
    }
    color.map(|c| c.clamp(0.0, 1.0))
}

fn set_sat(color: [f64; 3], saturation: f64) -> [f64; 3] {
    let minimum = color.into_iter().fold(f64::INFINITY, f64::min);
    let maximum = color.into_iter().fold(f64::NEG_INFINITY, f64::max);
    if maximum > minimum {
        color.map(|c| (c - minimum) * saturation / (maximum - minimum))
    } else {
        [0.0; 3]
    }
}

/// Composite an unassociated source onto a premultiplied gray/alpha or
/// RGB/alpha sample. Sixteen-bit storage limits cumulative rounding without
/// allocating four floating-point channels per supersample. The page starts
/// transparent; white belongs to the output medium, not the blend backdrop.
pub(super) fn composite(
    backdrop: &[u16],
    source: [f64; 3],
    alpha: f64,
    mode: BlendMode,
) -> [u16; 4] {
    let channels = backdrop.len() - 1;
    let mut result = [0; 4];
    if alpha == 0.0 {
        result[..backdrop.len()].copy_from_slice(backdrop);
        return result;
    }
    let scale = f64::from(u16::MAX);
    let backdrop_alpha = f64::from(backdrop[channels]) / scale;
    let backdrop_color = std::array::from_fn(|i| {
        if backdrop_alpha == 0.0 {
            0.0
        } else {
            let channel = if channels == 1 { 0 } else { i };
            f64::from(backdrop[channel]) / (scale * backdrop_alpha)
        }
    });
    let blended = mode.color(backdrop_color, source);
    let result_alpha = alpha + backdrop_alpha * (1.0 - alpha);
    let stored_alpha = (result_alpha * scale).round() as u16;
    for i in 0..channels {
        let premultiplied = (1.0 - alpha) * f64::from(backdrop[i]) / scale
            + alpha * ((1.0 - backdrop_alpha) * source[i] + backdrop_alpha * blended[i]);
        result[i] = ((premultiplied.clamp(0.0, 1.0) * scale).round() as u16).min(stored_alpha);
    }
    result[channels] = stored_alpha;
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fallback_arrays_are_ordered_dereferenced_and_strictly_typed() {
        let mut doc = Document::new();
        let multiply = doc.add_object(Object::Name(b"Multiply".to_vec()));
        let choices = doc.add_object(Object::Array(vec![
            Object::Name(b"FutureMode".to_vec()),
            multiply.into(),
            Object::Name(b"Screen".to_vec()),
        ]));
        assert_eq!(
            BlendMode::parse(&doc, &choices.into()).unwrap(),
            BlendMode::Multiply
        );
        for choices in [vec![], vec![Object::Name(b"FutureMode".to_vec())]] {
            assert_eq!(
                BlendMode::parse(&doc, &Object::Array(choices)).unwrap(),
                BlendMode::Normal
            );
        }
        assert_eq!(
            BlendMode::parse(&doc, &Object::Name(b"Compatible".to_vec())).unwrap(),
            BlendMode::Normal
        );
        for invalid in [
            Object::Integer(0),
            Object::Name(b"FutureMode".to_vec()),
            Object::Array(vec![multiply.into(), Object::Integer(0)]),
            Object::Array(vec![Object::Array(vec![])]),
            Object::Reference((999, 0)),
        ] {
            assert!(BlendMode::parse(&doc, &invalid).is_err());
        }
    }

    #[test]
    fn corrected_dodge_burn_boundaries_and_achromatic_nonseparable_modes() {
        assert_eq!(BlendMode::ColorDodge.component(0.0, 1.0), 0.0);
        assert_eq!(BlendMode::ColorBurn.component(1.0, 0.0), 1.0);
        assert_eq!(BlendMode::ColorDodge.component(0.2, 1.0), 1.0);
        assert_eq!(BlendMode::ColorBurn.component(0.8, 0.0), 0.0);
        assert!(
            BlendMode::Saturation
                .color([0.4; 3], [1.0, 0.0, 0.0])
                .into_iter()
                .all(|c| (c - 0.4).abs() < 1.0e-14)
        );
        assert_eq!(BlendMode::Hue.color([0.0; 3], [1.0; 3]), [0.0; 3]);
        assert!(
            BlendMode::Luminosity
                .color([0.0; 3], [1.0; 3])
                .into_iter()
                .all(|c| (c - 1.0).abs() < 1.0e-14)
        );
    }
}
