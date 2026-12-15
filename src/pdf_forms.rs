//! Expand vector Form invocations into the page painter's ordered instruction
//! stream. Bind named resources where selected so a repeated name in another
//! Form cannot change the meaning of a saved font or graphics state.
use std::collections::BTreeMap;

use anyhow::{Context, Result, ensure};
use lopdf::content::Operation;
use lopdf::{Dictionary, Document, Object, ObjectId, Stream};

use super::super::digital::{ContentBudget, MAX_FORMS_DEEP};
use super::super::scan::PaintImage;
use super::shading::PaintShading;

const MAX_FORM_INVOCATIONS: usize = 4096;
const MAX_RESOURCE_BINDINGS: usize = 1024;

#[derive(Clone, Copy)]
pub(super) enum GroupBoundary {
    Begin,
    End,
}

#[derive(Default)]
pub(super) struct Expanded<'a> {
    pub operations: Option<Vec<Operation>>,
    pub fonts: BTreeMap<Vec<u8>, &'a Dictionary>,
    pub states: BTreeMap<Vec<u8>, &'a Dictionary>,
    pub color_spaces: BTreeMap<Vec<u8>, super::DeviceColorSpace>,
    pub images: Vec<PaintImage<'a>>,
    pub shadings: Vec<PaintShading<'a>>,
    // Boundaries are attached to expanded instruction offsets, never encoded
    // as synthetic PDF operators that an input stream could impersonate.
    pub groups: Vec<(usize, GroupBoundary)>,
}

pub(super) fn expand<'a>(
    doc: &'a Document,
    page_id: ObjectId,
    page: &[Operation],
) -> Result<Expanded<'a>, String> {
    let appearances = doc
        .get_dictionary(page_id)
        .ok()
        .map(|page| super::super::annotations::appearances(doc, page))
        .transpose()
        .map_err(|error| format!("page annotations: {error:#}"))?
        .unwrap_or_default();
    if appearances.is_empty()
        && !page
            .iter()
            .any(|op| matches!(op.operator.as_str(), "Do" | "sh"))
    {
        return Ok(Expanded::default());
    }
    let mut expander = Expander {
        doc,
        budget: ContentBudget::default(),
        stack: Vec::new(),
        invocations: 0,
        ops: Vec::new(),
        bindings: Expanded::default(),
    };
    let resources = super::super::inherited(doc, page_id, b"Resources")
        .map(|o| doc.dereference(o)?.1.as_dict())
        .transpose()
        .map_err(|error| format!("read page resources: {error}"))?;
    let has_appearances = !appearances.is_empty();
    if has_appearances {
        expander.ops.push(Operation::new("q", vec![]));
    }
    expander
        .walk(page, resources, ColorState::default())
        .map_err(|error| format!("vector Form content: {error:#}"))?;
    if has_appearances {
        // A page may leave an unpainted path. Discard it before restoring the
        // initial state; the walk rejects pending W/W* instead of completing it.
        expander.ops.push(Operation::new("n", vec![]));
        expander.ops.push(Operation::new("Q", vec![]));
    }
    for appearance in appearances {
        expander.ops.push(Operation::new("q", vec![]));
        expander.ops.push(Operation::new(
            "cm",
            appearance.placement.into_iter().map(Object::Real).collect(),
        ));
        expander
            .form(
                appearance.id,
                appearance.stream,
                resources,
                ColorState::default(),
            )
            .map_err(|error| format!("annotation appearance: {error:#}"))?;
        expander.ops.push(Operation::new("Q", vec![]));
    }
    expander.bindings.operations = Some(expander.ops);
    Ok(expander.bindings)
}

/// Track only the graphics parameters needed to validate colour conversion.
/// A Form receives its caller's values by copy; its changes cannot escape.
#[derive(Clone, Copy)]
struct ColorState {
    fill: super::DeviceColorSpace,
    stroke: super::DeviceColorSpace,
    text_paint: super::TextPaint,
}

impl Default for ColorState {
    fn default() -> Self {
        Self {
            fill: super::DeviceColorSpace::Gray,
            stroke: super::DeviceColorSpace::Gray,
            text_paint: super::TextPaint::Fill,
        }
    }
}

struct Expander<'a> {
    doc: &'a Document,
    budget: ContentBudget,
    stack: Vec<ObjectId>,
    invocations: usize,
    ops: Vec<Operation>,
    bindings: Expanded<'a>,
}

impl<'a> Expander<'a> {
    fn walk(
        &mut self,
        instructions: &[Operation],
        resources: Option<&'a Dictionary>,
        mut colors: ColorState,
    ) -> Result<()> {
        let mut saves = Vec::new();
        let mut in_text = false;
        let mut in_path = false;
        let mut pending_clip = false;
        let mut marked_depth = 0usize;
        for op in instructions {
            super::check_paint_color_spaces(
                self.doc,
                resources,
                op,
                colors.fill,
                colors.stroke,
                colors.text_paint,
            )
            .map_err(anyhow::Error::msg)?;
            match op.operator.as_str() {
                "Do" => {
                    ensure!(!in_text && !in_path, "Do inside a text or path object");
                    let [Object::Name(name)] = op.operands.as_slice() else {
                        anyhow::bail!("Do expects one XObject name");
                    };
                    self.xobject(name, resources, colors)
                        .with_context(|| format!("XObject /{}", String::from_utf8_lossy(name)))?;
                    continue;
                }
                "sh" => {
                    ensure!(!in_text && !in_path, "sh inside a text or path object");
                    let [Object::Name(name)] = op.operands.as_slice() else {
                        anyhow::bail!("sh expects one shading resource name");
                    };
                    let dictionary = resources
                        .context("missing shading resources")?
                        .get_deref(b"Shading", self.doc)?
                        .as_dict()?
                        .get_deref(name, self.doc)?
                        .as_dict()?;
                    // A shared shading can select a different colour alias in
                    // two Forms. Bind both the dictionary and its resource scope.
                    let index = self.bindings.shadings.iter().position(|known| {
                        std::ptr::eq(known.dictionary, dictionary)
                            && match (known.resources, resources) {
                                (None, None) => true,
                                (Some(a), Some(b)) => std::ptr::eq(a, b),
                                _ => false,
                            }
                    });
                    let index = if let Some(index) = index {
                        index
                    } else {
                        ensure!(
                            self.bindings.shadings.len() < MAX_RESOURCE_BINDINGS,
                            "shading resource binding limit exceeded"
                        );
                        let index = self.bindings.shadings.len();
                        self.bindings.shadings.push(PaintShading {
                            dictionary,
                            resources,
                        });
                        index
                    };
                    self.ops
                        .push(Operation::new("sh", vec![Object::Integer(index as i64)]));
                    continue;
                }
                "cs" | "CS" => {
                    let [Object::Name(name)] = op.operands.as_slice() else {
                        anyhow::bail!("{} expects one colour-space name", op.operator);
                    };
                    let space = super::resolve_device_color_space(self.doc, resources, name)
                        .map_err(anyhow::Error::msg)?;
                    if op.operator == "cs" {
                        colors.fill = space;
                    } else {
                        colors.stroke = space;
                    }
                    // Only three device spaces can be bound, so this map is
                    // constant-sized even if every Form uses different aliases.
                    let name = space.name().to_vec();
                    self.bindings.color_spaces.insert(name.clone(), space);
                    let mut bound = op.clone();
                    bound.operands[0] = Object::Name(name);
                    self.ops.push(bound);
                    continue;
                }
                "g" | "G" | "rg" | "RG" | "k" | "K" => {
                    let space = super::DeviceColorSpace::from_operator(&op.operator)
                        .context("invalid device colour operator")?;
                    if matches!(op.operator.as_str(), "g" | "rg" | "k") {
                        colors.fill = space;
                    } else {
                        colors.stroke = space;
                    }
                }
                "Tr" => {
                    colors.text_paint = super::TextPaint::from_operands(&op.operands)
                        .map_err(anyhow::Error::msg)?;
                }
                "Tf" | "gs" => {
                    let Some(Object::Name(name)) = op.operands.first() else {
                        anyhow::bail!("{} expects a resource name", op.operator);
                    };
                    let (kind, bindings) = if op.operator == "Tf" {
                        (b"Font".as_slice(), &mut self.bindings.fonts)
                    } else {
                        (b"ExtGState".as_slice(), &mut self.bindings.states)
                    };
                    let resource = resources
                        .context("missing resource dictionary")?
                        .get_deref(kind, self.doc)?
                        .as_dict()?
                        .get_deref(name, self.doc)?
                        .as_dict()?;
                    let alias = bindings.iter().find_map(|(alias, &known)| {
                        std::ptr::eq(resource, known).then(|| alias.clone())
                    });
                    let alias = match alias {
                        Some(alias) => alias,
                        None => {
                            ensure!(
                                bindings.len() < MAX_RESOURCE_BINDINGS,
                                "Form resource limit exceeded"
                            );
                            let alias = bindings.len().to_string().into_bytes();
                            bindings.insert(alias.clone(), resource);
                            alias
                        }
                    };
                    let mut bound = op.clone();
                    bound.operands[0] = Object::Name(alias);
                    self.ops.push(bound);
                    continue;
                }
                "q" => {
                    ensure!(saves.len() < 64, "graphics-state stack exceeds 64 entries");
                    saves.push(colors);
                }
                "Q" => {
                    colors = saves.pop().context("unmatched Q in content stream")?;
                }
                "BT" => in_text = true,
                "ET" => in_text = false,
                "BMC" | "BDC" => {
                    marked_depth += 1;
                    ensure!(
                        marked_depth <= 64,
                        "marked-content nesting exceeds 64 entries"
                    );
                }
                "EMC" => {
                    marked_depth = marked_depth
                        .checked_sub(1)
                        .context("EMC has no matching BMC/BDC")?;
                }
                "m" | "l" | "c" | "v" | "y" | "re" | "h" => in_path = true,
                "W" | "W*" => {
                    in_path = true;
                    pending_clip = true;
                }
                "S" | "s" | "f" | "F" | "f*" | "B" | "B*" | "b" | "b*" | "n" => {
                    in_path = false;
                    pending_clip = false;
                }
                _ => {}
            }
            self.ops.push(op.clone());
        }
        // A malformed child may not restore a caller's stack frame or leave
        // a path/text object for the caller to finish.
        ensure!(
            saves.is_empty(),
            "unbalanced graphics state in content stream"
        );
        ensure!(!in_text, "unterminated text object in content stream");
        ensure!(
            marked_depth == 0,
            "unterminated marked content in content stream"
        );
        ensure!(
            !pending_clip,
            "unterminated clipping path in content stream"
        );
        if !self.stack.is_empty() {
            ensure!(!in_path, "unterminated path in Form");
        }
        Ok(())
    }

    fn xobject(
        &mut self,
        name: &[u8],
        resources: Option<&'a Dictionary>,
        colors: ColorState,
    ) -> Result<()> {
        let objects = resources
            .context("missing XObject resources")?
            .get_deref(b"XObject", self.doc)?
            .as_dict()?;
        let (id, object) = self.doc.dereference(objects.get(name)?)?;
        let id = id.context("expected an indirect XObject")?;
        let stream = object.as_stream()?;
        let dict = &stream.dict;
        if dict.get_deref(b"Subtype", self.doc)?.as_name()? == b"Image" {
            if dict
                .get_deref(b"ImageMask", self.doc)
                .and_then(Object::as_bool)
                .ok()
                == Some(true)
            {
                colors
                    .fill
                    .check_resource_default(self.doc, resources)
                    .map_err(anyhow::Error::msg)?;
            }
            let index = self.bindings.images.len();
            ensure!(
                index < MAX_FORM_INVOCATIONS,
                "image invocation limit exceeded"
            );
            self.bindings.images.push(PaintImage {
                id,
                stream,
                resources,
            });
            self.ops
                .push(Operation::new("Do", vec![Object::Integer(index as i64)]));
            return Ok(());
        }
        self.form(id, stream, resources, colors)
    }

    fn form(
        &mut self,
        id: ObjectId,
        stream: &'a Stream,
        resources: Option<&'a Dictionary>,
        colors: ColorState,
    ) -> Result<()> {
        let dict = &stream.dict;
        ensure!(
            dict.get_deref(b"Subtype", self.doc)?.as_name()? == b"Form",
            "unsupported XObject subtype"
        );
        ensure!(!self.stack.contains(&id), "recursive Form XObject");
        self.invocations += 1;
        ensure!(
            self.invocations <= MAX_FORM_INVOCATIONS,
            "Form invocation limit exceeded"
        );
        ensure!(
            self.stack.len() < MAX_FORMS_DEEP,
            "Form nesting limit exceeded"
        );
        if dict.has(b"FormType") {
            ensure!(
                dict.get_deref(b"FormType", self.doc)?.as_i64()? == 1,
                "unsupported FormType"
            );
        }
        let isolated = if dict.has(b"Group") {
            check_isolated_group(self.doc, dict.get_deref(b"Group", self.doc)?.as_dict()?)?;
            true
        } else {
            false
        };
        for key in [b"OC".as_slice(), b"Ref", b"OPI", b"PS", b"Subtype2"] {
            ensure!(
                !dict.has(key),
                "unsupported Form /{}",
                String::from_utf8_lossy(key)
            );
        }
        let resolved = |value: &Object| -> Result<Object> {
            let value = self.doc.dereference(value)?.1;
            ensure!(
                matches!(value, Object::Integer(_) | Object::Real(_))
                    && value.as_float()?.is_finite(),
                "invalid Form coordinate"
            );
            Ok(value.clone())
        };
        self.ops.push(Operation::new("q", vec![]));
        if dict.has(b"Matrix") {
            let matrix = dict.get_deref(b"Matrix", self.doc)?.as_array()?;
            ensure!(matrix.len() == 6, "invalid Form Matrix");
            self.ops.push(Operation::new(
                "cm",
                matrix.iter().map(resolved).collect::<Result<_>>()?,
            ));
        }
        let bbox = dict.get_deref(b"BBox", self.doc)?.as_array()?;
        let [x0, y0, x1, y1] = bbox.as_slice() else {
            anyhow::bail!("invalid Form BBox");
        };
        // Clip after concatenating the Form matrix. A rotated or sheared BBox
        // is a quadrilateral in page coordinates.
        for (operator, x, y) in [("m", x0, y0), ("l", x1, y0), ("l", x1, y1), ("l", x0, y1)] {
            self.ops
                .push(Operation::new(operator, vec![resolved(x)?, resolved(y)?]));
        }
        for operator in ["h", "W", "n"] {
            self.ops.push(Operation::new(operator, vec![]));
        }
        let local = if dict.has(b"Resources") {
            Some(dict.get_deref(b"Resources", self.doc)?.as_dict()?)
        } else {
            resources
        };
        let bytes = self.budget.read_stream(stream)?;
        let content = self.budget.operations(&bytes)?;
        if isolated {
            self.bindings
                .groups
                .push((self.ops.len(), GroupBoundary::Begin));
        }
        self.stack.push(id);
        self.walk(&content.operations, local, colors)?;
        self.stack.pop();
        if isolated {
            self.bindings
                .groups
                .push((self.ops.len(), GroupBoundary::End));
        }
        self.ops.push(Operation::new("Q", vec![]));
        Ok(())
    }
}

/// ISO 32000-1, 11.4.5 and 11.6.6: an isolated, non-knockout group starts
/// transparent, blends in its own space, then paints once into its parent.
/// Keep other group semantics explicit until their compositors exist.
fn check_isolated_group(doc: &Document, group: &Dictionary) -> Result<()> {
    ensure!(
        group.get_deref(b"S", doc)?.as_name()? == b"Transparency"
            && group.get_deref(b"I", doc).and_then(Object::as_bool).ok() == Some(true),
        "unsupported Form /Group: requires isolated transparency (/I true)"
    );
    for (key, value) in group {
        let value = doc.dereference(value)?.1;
        let supported = match key.as_slice() {
            b"Type" => value.as_name().ok() == Some(b"Group".as_slice()),
            b"S" => value.as_name().ok() == Some(b"Transparency".as_slice()),
            b"I" => value.as_bool().ok() == Some(true),
            b"K" => value.as_bool().ok() == Some(false),
            // The surrounding page painter admits RGB blending. Omitted CS
            // inherits that space; other explicit spaces need conversions.
            b"CS" => value.as_name().ok() == Some(b"DeviceRGB".as_slice()),
            _ => false,
        };
        ensure!(
            supported,
            "unsupported Form /Group /{}",
            String::from_utf8_lossy(key)
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pdf::PdfPages;
    use lopdf::{Stream, dictionary};

    const NESTED: &[u8] = include_bytes!("../tests/fixtures/nested_vector_forms.pdf");

    #[test]
    fn nested_paint_matches_explicit_clips_text_and_color() {
        // Both pages paint the same glyphs and rectangles. The first uses a
        // sheared Form and a translated child. /F and /GS shadow page names,
        // the child inherits the caller's font selection, and the page after
        // Do resumes its original font and fill color.
        let pages = PdfPages::from_bytes(NESTED).unwrap();
        let form = pages.render(0).unwrap().into_rgb8();
        let flat = pages.render(1).unwrap().into_rgb8();
        assert_eq!(form, flat);
        for color in [[0, 0, 255], [255, 0, 0], [0, 153, 0]] {
            assert!(form.pixels().any(|p| p.0 == color), "missing {color:?}");
        }
    }

    fn expanded_error(doc: &Document) -> String {
        let page = doc.get_pages()[&1];
        let op = Operation::new("Do", vec![Object::Name(b"Box".to_vec())]);
        expand(doc, page, &[op])
            .err()
            .expect("expected invalid Form")
    }

    #[test]
    fn refuses_form_groups_cycles_and_unbalanced_child_state() {
        let mut doc = Document::load_mem(NESTED).unwrap();
        let original = doc
            .get_object((15, 0))
            .unwrap()
            .as_stream()
            .unwrap()
            .clone();
        let mutate = |doc: &mut Document, stream| {
            doc.set_object((15, 0), Object::Stream(stream));
            expanded_error(doc)
        };

        let mut stream = original.clone();
        stream
            .dict
            .set("Group", dictionary! { "S" => "Transparency" });
        assert!(mutate(&mut doc, stream).contains("unsupported Form /Group"));
        let mut stream = original.clone();
        stream.set_plain_content(b"/Inner Do".to_vec());
        assert!(mutate(&mut doc, stream).contains("recursive Form"));
        let mut stream = original;
        stream.set_plain_content(b"Q".to_vec());
        assert!(mutate(&mut doc, stream).contains("unmatched Q"));
    }

    #[test]
    fn refuses_too_many_nested_forms() {
        let mut doc = Document::load_mem(NESTED).unwrap();
        let mut next = doc.add_object(Stream::new(
            dictionary! {
                "Subtype" => "Form", "BBox" => vec![0.into(), 0.into(), 1.into(), 1.into()],
            },
            vec![],
        ));
        for _ in 0..MAX_FORMS_DEEP {
            next = doc.add_object(Stream::new(
                dictionary! {
                    "Subtype" => "Form", "BBox" => vec![0.into(), 0.into(), 1.into(), 1.into()],
                    "Resources" => dictionary! { "XObject" => dictionary! { "Child" => next } },
                },
                b"/Child Do".to_vec(),
            ));
        }
        let page = doc.get_pages()[&1];
        doc.get_dictionary_mut(page).unwrap().set(
            "Resources",
            dictionary! {
                "XObject" => dictionary! { "Box" => next },
            },
        );
        assert!(expanded_error(&doc).contains("Form nesting limit"));
    }

    #[test]
    fn isolated_group_attributes_are_dereferenced_and_strictly_validated() {
        let mut doc = Document::new();
        let yes = doc.add_object(Object::Boolean(true));
        let rgb = doc.add_object(Object::Name(b"DeviceRGB".to_vec()));
        let valid = dictionary! {
            "S" => "Transparency", "I" => yes, "CS" => rgb, "K" => false,
        };
        check_isolated_group(&doc, &valid).unwrap();
        for (key, value) in [
            ("I", Object::Boolean(false)),
            ("I", Object::Integer(1)),
            ("K", Object::Boolean(true)),
            ("K", Object::Integer(0)),
            ("CS", Object::Name(b"DeviceCMYK".to_vec())),
            ("Type", Object::Name(b"Other".to_vec())),
            ("S", Object::Name(b"Other".to_vec())),
        ] {
            let mut invalid = valid.clone();
            invalid.set(key, value);
            assert!(check_isolated_group(&doc, &invalid).is_err(), "key {key}");
        }
    }
}
