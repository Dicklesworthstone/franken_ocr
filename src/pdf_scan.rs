//! Determine which scanned image is painted by a page and its nested Forms.

use anyhow::{Context, Result, ensure};
use image::DynamicImage;
use lopdf::xobject::PdfImage;
use lopdf::{Dictionary, Document, Object, ObjectId, Stream};

use super::digital::{ContentBudget, MAX_FORMS_DEEP, MAX_STATE_DEPTH, Matrix};

pub(super) struct Placement(Matrix);

impl Placement {
    pub(super) fn orient(&self, image: DynamicImage, page_rotation: i64) -> DynamicImage {
        let [a, b, c, d, _, _] = self.0.0;
        // PDF's y axis points up; decoded raster rows run down. Factor the
        // transform into a source reflection and a clockwise quarter turn.
        let tolerance = 1e-6;
        let turn = if b.abs() <= tolerance * a.abs() && c.abs() <= tolerance * d.abs() {
            if a < 0.0 { 180 } else { 0 }
        } else if a.abs() <= tolerance * b.abs() && d.abs() <= tolerance * c.abs() {
            if b > 0.0 { 270 } else { 90 }
        } else {
            return super::apply_rotation(image, page_rotation);
        };
        let image = if a * d - b * c < 0.0 {
            image.flipv()
        } else {
            image
        };
        super::apply_rotation(image, (turn + page_rotation).rem_euclid(360))
    }
}

pub(super) fn main_image(
    doc: &Document,
    page_id: ObjectId,
) -> Result<Option<(PdfImage<'_>, Placement)>> {
    let page = doc.get_dictionary(page_id)?;
    let mut finder = Finder {
        doc,
        budget: ContentBudget::default(),
        forms: Vec::new(),
        best: None,
    };
    if let Ok(contents) = page.get(b"Contents") {
        let resources = super::inherited(doc, page_id, b"Resources")
            .map(|r| doc.dereference(r)?.1.as_dict())
            .transpose()?;
        let bytes = finder.budget.page(doc, contents)?;
        finder.walk(&bytes, resources, Matrix::IDENTITY)?;
    } else {
        // Preserve the resource-only single-scan input accepted by older
        // callers. Never guess among resources or borrow an inherited scan.
        let objects = page
            .get_deref(b"Resources", doc)
            .and_then(Object::as_dict)
            .and_then(|res| res.get_deref(b"XObject", doc))
            .and_then(Object::as_dict);
        if let Ok(objects) = objects
            && objects.len() == 1
            && let Some((_, object)) = objects.iter().next()
        {
            let (id, object) = doc.dereference(object)?;
            let stream = object.as_stream()?;
            if stream.dict.get(b"Subtype")?.as_name()? == b"Image" {
                finder.image(
                    id.context("expected an indirect image")?,
                    stream,
                    Matrix::IDENTITY,
                )?;
            }
        }
    }
    finder.best.map(|best| best.finish(doc)).transpose()
}

struct Candidate<'a> {
    id: ObjectId,
    stream: &'a Stream,
    width: i64,
    height: i64,
    area: f64,
    ctm: Matrix,
}
impl<'a> Candidate<'a> {
    fn finish(self, doc: &Document) -> Result<(PdfImage<'a>, Placement)> {
        let stream = self.stream;
        let color_space = stream
            .dict
            .get_deref(b"ColorSpace", doc)
            .ok()
            .map(|value| {
                let name = match value {
                    Object::Array(items) => items
                        .first()
                        .context("empty image color space")?
                        .as_name()?,
                    other => other.as_name()?,
                };
                Ok::<_, anyhow::Error>(String::from_utf8_lossy(name).into_owned())
            })
            .transpose()?;
        let filters = if stream.dict.has(b"Filter") {
            Some(
                stream
                    .filters()?
                    .iter()
                    .map(|name| String::from_utf8_lossy(name).into_owned())
                    .collect(),
            )
        } else {
            None
        };
        let image = PdfImage {
            id: self.id,
            width: self.width,
            height: self.height,
            bits_per_component: stream
                .dict
                .get(b"BitsPerComponent")
                .ok()
                .map(Object::as_i64)
                .transpose()?,
            color_space,
            filters,
            content: &stream.content,
            origin_dict: &stream.dict,
        };
        Ok((image, Placement(self.ctm)))
    }
}

struct Finder<'a> {
    doc: &'a Document,
    budget: ContentBudget,
    forms: Vec<ObjectId>,
    best: Option<Candidate<'a>>,
}

impl<'a> Finder<'a> {
    fn image(&mut self, id: ObjectId, stream: &'a Stream, ctm: Matrix) -> Result<()> {
        let [a, b, c, d, _, _] = ctm.0;
        let area = (a * d - b * c).abs();
        ensure!(area.is_finite(), "nonfinite image placement");
        if area == 0.0 {
            return Ok(());
        }
        let width = stream.dict.get(b"Width")?.as_i64()?;
        let height = stream.dict.get(b"Height")?.as_i64()?;
        ensure!(width > 0 && height > 0, "invalid scan dimensions");
        // A PDF image paints the transformed unit square regardless of its
        // native pixel size. Break equal-area ties by source resolution.
        if self.best.as_ref().is_none_or(|best| {
            area > best.area
                || (area == best.area
                    && i128::from(width) * i128::from(height)
                        > i128::from(best.width) * i128::from(best.height))
        }) {
            self.best = Some(Candidate {
                id,
                stream,
                width,
                height,
                area,
                ctm,
            });
        }
        Ok(())
    }

    fn walk(
        &mut self,
        bytes: &[u8],
        resources: Option<&'a Dictionary>,
        mut ctm: Matrix,
    ) -> Result<()> {
        let content = self.budget.operations(bytes)?;
        let mut stack = Vec::new();
        for op in &content.operations {
            match op.operator.as_str() {
                "q" => {
                    ensure!(
                        stack.len() < MAX_STATE_DEPTH,
                        "graphics state nesting limit exceeded"
                    );
                    stack.push(ctm);
                }
                "Q" => ctm = stack.pop().context("unmatched Q")?,
                "cm" => ctm = ctm.concat(Matrix::parse(&op.operands)?),
                "Do" => {
                    let [name] = op.operands.as_slice() else {
                        anyhow::bail!("expected an XObject name")
                    };
                    let objects = resources
                        .context("missing PDF resources")?
                        .get_deref(b"XObject", self.doc)?
                        .as_dict()?;
                    let (id, object) = self.doc.dereference(objects.get(name.as_name()?)?)?;
                    let id = id.context("expected an indirect XObject")?;
                    let stream = object.as_stream()?;
                    match stream.dict.get(b"Subtype")?.as_name()? {
                        b"Image" => self.image(id, stream, ctm)?,
                        b"Form" => self.form(id, stream, resources, ctm)?,
                        _ => {}
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn form(
        &mut self,
        id: ObjectId,
        stream: &'a Stream,
        resources: Option<&'a Dictionary>,
        mut ctm: Matrix,
    ) -> Result<()> {
        ensure!(!self.forms.contains(&id), "recursive Form XObject");
        ensure!(
            self.forms.len() < MAX_FORMS_DEEP,
            "Form nesting limit exceeded"
        );
        if let Ok(matrix) = stream.dict.get(b"Matrix") {
            ctm = ctm.concat(Matrix::parse(self.doc.dereference(matrix)?.1.as_array()?)?);
        }
        let resources = match stream.dict.get(b"Resources") {
            Ok(value) => Some(self.doc.dereference(value)?.1.as_dict()?),
            Err(_) => resources,
        };
        let bytes = self.budget.read_stream(stream)?;
        self.forms.push(id);
        self.walk(&bytes, resources, ctm)?;
        self.forms.pop();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pdf::PdfPages;
    use lopdf::dictionary;

    fn gray_scan(doc: &mut Document, pixels: &[u8], width: i64) -> ObjectId {
        doc.add_object(
            Stream::new(
                dictionary! {
                    "Type" => "XObject", "Subtype" => "Image", "Width" => width,
                    "Height" => i64::try_from(pixels.len()).unwrap() / width,
                    "ColorSpace" => "DeviceGray", "BitsPerComponent" => 8,
                },
                pixels.to_vec(),
            )
            .with_compression(false),
        )
    }

    fn page_stream(doc: &mut Document, content: &[u8]) -> ObjectId {
        doc.add_object(Stream::new(Dictionary::new(), content.to_vec()))
    }

    // Resources live on the parent and are shared across every source page.
    fn pages(mut doc: Document, resources: Dictionary, contents: Vec<Object>) -> PdfPages {
        let parent = doc.new_object_id();
        let kids: Vec<Object> = contents
            .into_iter()
            .map(|contents| {
                doc.add_object(dictionary! {
                    "Type" => "Page", "Parent" => parent, "Contents" => contents,
                    "MediaBox" => vec![0.into(), 0.into(), 20.into(), 20.into()],
                })
                .into()
            })
            .collect();
        doc.objects.insert(
            parent,
            dictionary! {
                "Type" => "Pages", "Count" => kids.len() as i64,
                "Kids" => kids, "Resources" => resources,
            }
            .into(),
        );
        let root = doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => parent });
        doc.trailer.set("Root", root);
        let mut bytes = Vec::new();
        doc.save_to(&mut bytes).unwrap();
        PdfPages::from_bytes(&bytes).unwrap()
    }

    #[test]
    fn shared_resources_render_each_painted_scan_and_skip_unused_images() {
        let mut doc = Document::with_version("1.5");
        let a = gray_scan(&mut doc, &[1, 2, 3, 4], 2);
        let b = gray_scan(&mut doc, &[41, 42, 43, 44, 45, 46], 3);
        let logo = gray_scan(&mut doc, &[99; 64], 8);
        let resources =
            dictionary! { "XObject" => dictionary! { "A" => a, "B" => b, "Logo" => logo } };
        let p1 = page_stream(
            &mut doc,
            b"q 0 1 -1 0 3 0 cm /Logo Do Q q 20 0 0 20 0 0 cm /A Do Q",
        );
        let p2 = page_stream(&mut doc, b"/B Do");
        let empty = page_stream(&mut doc, b"q Q");
        let pdf = pages(
            doc,
            resources,
            vec![p1.into(), p2.into(), empty.into(), Object::Null],
        );
        assert_eq!(pdf.render(0).unwrap().into_luma8().as_raw(), &[1, 2, 3, 4]);
        assert_eq!(
            pdf.render(1).unwrap().into_luma8().as_raw(),
            &[41, 42, 43, 44, 45, 46]
        );
        for idx in [2, 3] {
            assert!(
                pdf.render(idx)
                    .unwrap_err()
                    .to_string()
                    .contains("no image XObject")
            );
        }
    }

    #[test]
    fn form_local_scan_uses_saved_ctm_form_matrix_and_split_contents() {
        let mut doc = Document::with_version("1.5");
        let scan = gray_scan(&mut doc, &[1, 2, 3, 4, 5, 6], 3);
        let shadow = gray_scan(&mut doc, &[99; 16], 4);
        let form = doc.add_object(Stream::new(
            dictionary! {
                "Type" => "XObject", "Subtype" => "Form",
                "BBox" => vec![0.into(), 0.into(), 1.into(), 1.into()],
                "Matrix" => vec![0.into(), 1.into(), (-1).into(), 0.into(), 1.into(), 0.into()],
                "Resources" => dictionary! { "XObject" => dictionary! { "Scan" => scan } },
            },
            b"/Scan Do".to_vec(),
        ));
        let wrapper = doc.add_object(Stream::new(
            dictionary! {
                "Subtype" => "Form", "BBox" => vec![0.into(), 0.into(), 1.into(), 1.into()],
            },
            b"/F Do".to_vec(),
        ));
        let resources = dictionary! { "XObject" => dictionary! { "Scan" => shadow, "F" => form, "Wrap" => wrapper } };
        let a = page_stream(&mut doc, b"q 10 0 0 -10 0 10 cm q 0 1 -1");
        let b = page_stream(&mut doc, b"0 0 0 cm Q /Wrap Do Q");
        let pdf = pages(
            doc,
            resources,
            vec![Object::Array(vec![a.into(), b.into()])],
        );
        let raster = pdf.render(0).unwrap().into_luma8();
        assert_eq!(raster.dimensions(), (2, 3));
        // A 90-degree counterclockwise Form, reflected vertically on the page.
        assert_eq!(raster.as_raw(), &[1, 4, 2, 5, 3, 6]);
    }

    #[test]
    fn recursive_painted_form_is_refused_even_when_an_unused_scan_exists() {
        let mut doc = Document::with_version("1.5");
        let scan = gray_scan(&mut doc, &[7], 1);
        let form = doc.add_object(Stream::new(
            dictionary! { "Subtype" => "Form" },
            b"/F Do".to_vec(),
        ));
        let resources = dictionary! { "XObject" => dictionary! { "F" => form, "Scan" => scan } };
        let body = page_stream(&mut doc, b"/F Do");
        let pdf = pages(doc, resources, vec![body.into()]);
        assert!(
            pdf.render(0)
                .unwrap_err()
                .to_string()
                .contains("recursive Form XObject")
        );
    }
}
