//! Resolve normal annotation appearances without executing actions or generating
//! widget content. Appearance streams share the page painter's Form machinery.
use anyhow::{Context, Result, ensure};
use lopdf::{Dictionary, Document, Object, ObjectId, Stream};

const MAX_ANNOTATIONS: usize = 256;

pub(super) struct Appearance<'a> {
    pub id: ObjectId,
    pub stream: &'a Stream,
    /// Maps the Form's transformed BBox into Rect; the expander applies the
    /// Form's own Matrix after this placement.
    pub placement: [f32; 6],
}

/// The canonical screen view: Hidden and NoView do not paint; Print is
/// irrelevant. State dictionaries must select their normal appearance via AS.
pub(super) fn appearances<'a>(
    doc: &'a Document,
    page: &'a Dictionary,
) -> Result<Vec<Appearance<'a>>> {
    let Some(annotations) = page.get(b"Annots").ok() else {
        return Ok(Vec::new());
    };
    let annotations = doc.dereference(annotations)?.1;
    if annotations.is_null() {
        return Ok(Vec::new());
    }
    let annotations = annotations.as_array()?;
    ensure!(
        annotations.len() <= MAX_ANNOTATIONS,
        "page has too many annotations"
    );
    let mut result = Vec::new();
    for (index, annotation) in annotations.iter().enumerate() {
        let annotation = doc.dereference(annotation)?.1.as_dict()?;
        if let Some(appearance) =
            appearance(doc, annotation).with_context(|| format!("annotation {}", index + 1))?
        {
            result.push(appearance);
        }
    }
    Ok(result)
}

fn appearance<'a>(doc: &'a Document, annotation: &'a Dictionary) -> Result<Option<Appearance<'a>>> {
    let flags = if annotation.has(b"F") {
        annotation.get_deref(b"F", doc)?.as_i64()?
    } else {
        0
    };
    ensure!(
        (0..=1023).contains(&flags),
        "invalid or unsupported annotation flags"
    );
    if flags & (2 | 32) != 0 {
        return Ok(None);
    }
    let subtype = annotation.get_deref(b"Subtype", doc)?.as_name()?;
    // ISO 32000-1 Table 165: Invisible suppresses unknown subtypes only.
    if flags & 1 != 0 && !standard_subtype(subtype) {
        return Ok(None);
    }
    if subtype == b"Popup" {
        // ISO 32000-1, 12.5.6.14: a Popup has no appearance stream of its
        // own. Its window is initially closed unless Open says otherwise.
        // Closed popups commonly accompany visible markup appearances.
        let open = annotation
            .get(b"Open")
            .ok()
            .map(|value| doc.dereference(value)?.1.as_bool())
            .transpose()?
            .unwrap_or(false);
        ensure!(!open, "open pop-up annotation windows are unsupported");
        return Ok(None);
    }
    if !annotation.has(b"AP") && borderless_link(doc, annotation, subtype)? {
        return Ok(None);
    }
    let rect = normalized(numbers::<4>(
        doc,
        annotation.get(b"Rect")?,
        "annotation Rect",
    )?);
    if rect[0] == rect[2] || rect[1] == rect[3] {
        return Ok(None);
    }
    ensure!(
        flags & (8 | 16) == 0 && !matches!(subtype, b"Text" | b"FileAttachment"),
        "annotation requires unsupported NoZoom or NoRotate placement"
    );
    ensure!(
        !annotation.has(b"OC"),
        "conditional annotation appearance is unsupported"
    );
    if annotation.has(b"BM") {
        ensure!(
            matches!(
                annotation.get_deref(b"BM", doc)?.as_name()?,
                b"Normal" | b"Compatible"
            ),
            "unsupported annotation blend mode"
        );
    }
    let ap = annotation
        .get_deref(b"AP", doc)
        .context("visible annotation requires a normal appearance stream")?
        .as_dict()?;
    let normal = ap.get(b"N").context("annotation AP requires N")?;
    let (_, object) = doc.dereference(normal)?;
    let selected = if let Object::Dictionary(states) = object {
        let state = annotation
            .get_deref(b"AS", doc)
            .context("annotation appearance states require AS")?
            .as_name()?;
        states
            .get(state)
            .context("annotation AS does not name a normal appearance")?
    } else {
        normal
    };
    let (id, object) = doc.dereference(selected)?;
    let id = id.context("annotation appearance must be an indirect stream")?;
    let stream = object.as_stream()?;
    ensure!(
        stream.dict.get_deref(b"Subtype", doc)?.as_name()? == b"Form",
        "annotation appearance must be a Form XObject"
    );
    let bbox = numbers::<4>(doc, stream.dict.get(b"BBox")?, "appearance BBox")?;
    let matrix = match stream.dict.get(b"Matrix") {
        Ok(matrix) => numbers::<6>(doc, matrix, "appearance Matrix")?,
        Err(_) => [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    };
    let placement = placement(rect, bbox, matrix)?;
    // CA/ca and border/color entries do not override an AP. Opacity and
    // borders must come from the appearance's own instructions.
    Ok(Some(Appearance {
        id,
        stream,
        placement,
    }))
}

fn borderless_link(doc: &Document, annotation: &Dictionary, subtype: &[u8]) -> Result<bool> {
    if subtype != b"Link" {
        return Ok(false);
    }
    // BS takes precedence over Border; its default W is one, not zero.
    let width = if annotation.has(b"BS") {
        let style = annotation.get_deref(b"BS", doc)?.as_dict()?;
        match style.get(b"W") {
            Ok(value) => number(doc, value, "link border width")?,
            Err(_) => 1.0,
        }
    } else if annotation.has(b"Border") {
        let border = annotation.get_deref(b"Border", doc)?.as_array()?;
        ensure!(matches!(border.len(), 3 | 4), "invalid link Border");
        number(doc, &border[2], "link border width")?
    } else {
        1.0
    };
    ensure!(width >= 0.0, "negative link border width");
    Ok(width == 0.0)
}

fn standard_subtype(subtype: &[u8]) -> bool {
    matches!(
        subtype,
        b"Text"
            | b"Link"
            | b"FreeText"
            | b"Line"
            | b"Square"
            | b"Circle"
            | b"Polygon"
            | b"PolyLine"
            | b"Highlight"
            | b"Underline"
            | b"Squiggly"
            | b"StrikeOut"
            | b"Stamp"
            | b"Caret"
            | b"Ink"
            | b"Popup"
            | b"FileAttachment"
            | b"Sound"
            | b"Movie"
            | b"Widget"
            | b"Screen"
            | b"PrinterMark"
            | b"TrapNet"
            | b"Watermark"
            | b"3D"
            | b"Redact"
            | b"Projection"
            | b"RichMedia"
    )
}

fn number(doc: &Document, object: &Object, what: &str) -> Result<f64> {
    let value = match doc.dereference(object)?.1 {
        Object::Integer(value) => *value as f64,
        Object::Real(value) => f64::from(*value),
        _ => anyhow::bail!("{what} requires numeric values"),
    };
    ensure!(value.is_finite(), "{what} requires finite values");
    Ok(value)
}

fn numbers<const N: usize>(doc: &Document, object: &Object, what: &str) -> Result<[f64; N]> {
    let values = doc.dereference(object)?.1.as_array()?;
    ensure!(values.len() == N, "invalid {what} length");
    let mut result = [0.0; N];
    for (out, value) in result.iter_mut().zip(values) {
        *out = number(doc, value, what)?;
    }
    Ok(result)
}

fn normalized([x0, y0, x1, y1]: [f64; 4]) -> [f64; 4] {
    [x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1)]
}

/// ISO 32000-1, 12.5.5: bound all four Matrix-transformed corners before
/// fitting that box to Rect. Using only the diagonal fails under rotation.
fn placement(rect: [f64; 4], bbox: [f64; 4], matrix: [f64; 6]) -> Result<[f32; 6]> {
    let [a, b, c, d, e, f] = matrix;
    let determinant = a * d - b * c;
    ensure!(
        determinant.is_finite() && determinant != 0.0,
        "singular appearance Matrix"
    );
    let [x0, y0, x1, y1] = bbox;
    ensure!(x0 != x1 && y0 != y1, "empty appearance BBox");
    let mut bounds = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    for (x, y) in [(x0, y0), (x1, y0), (x1, y1), (x0, y1)] {
        let x_out = a * x + c * y + e;
        let y_out = b * x + d * y + f;
        ensure!(
            x_out.is_finite() && y_out.is_finite(),
            "appearance bounds overflow"
        );
        bounds[0] = bounds[0].min(x_out);
        bounds[1] = bounds[1].min(y_out);
        bounds[2] = bounds[2].max(x_out);
        bounds[3] = bounds[3].max(y_out);
    }
    ensure!(
        bounds[2] > bounds[0] && bounds[3] > bounds[1],
        "empty transformed appearance BBox"
    );
    let sx = (rect[2] - rect[0]) / (bounds[2] - bounds[0]);
    let sy = (rect[3] - rect[1]) / (bounds[3] - bounds[1]);
    let result = [
        sx as f32,
        0.0,
        0.0,
        sy as f32,
        (rect[0] - sx * bounds[0]) as f32,
        (rect[1] - sy * bounds[1]) as f32,
    ];
    ensure!(
        result.iter().all(|value| value.is_finite()) && result[0] > 0.0 && result[3] > 0.0,
        "annotation placement exceeds the supported numeric range"
    );
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotated_and_sheared_boxes_use_all_corners() {
        assert_eq!(
            placement(
                [20.0, 30.0, 60.0, 50.0],
                [0.0, 0.0, 10.0, 20.0],
                [0.0, 1.0, -1.0, 0.0, 7.0, -3.0],
            )
            .unwrap(),
            [2.0, 0.0, 0.0, 2.0, 46.0, 36.0]
        );
        assert_eq!(
            placement(
                [0.0, 0.0, 40.0, 20.0],
                [0.0, 0.0, 10.0, 10.0],
                [1.0, 1.0, -1.0, 1.0, 0.0, 0.0],
            )
            .unwrap(),
            [2.0, 0.0, 0.0, 1.0, 20.0, 0.0]
        );
    }

    #[test]
    fn degenerate_and_unrepresentable_placement_refuses() {
        let rect = [0.0, 0.0, 1.0, 1.0];
        let bbox = [0.0, 0.0, 1.0, 1.0];
        for matrix in [
            [1.0, 1.0, 1.0, 1.0, 0.0, 0.0],
            [f64::INFINITY, 0.0, 0.0, 1.0, 0.0, 0.0],
            [1.0e-100, 0.0, 0.0, 1.0, 0.0, 0.0],
        ] {
            assert!(placement(rect, bbox, matrix).is_err());
        }
        assert!(placement(rect, [0.0; 4], [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]).is_err());
    }
}
