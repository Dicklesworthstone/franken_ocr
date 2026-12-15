#![cfg(feature = "pdf")]

use franken_ocr::{FocrError, pdf::PdfPages};

const MIXED: &[u8] = include_bytes!("fixtures/mixed_text_and_scan.pdf");

#[test]
fn isolated_transparency_group_preserves_outlined_text_and_scan_for_ocr() {
    use lopdf::{Document, Object, Stream, dictionary};
    let mut doc = Document::load_mem(MIXED).unwrap();
    let page = doc.get_pages()[&1];
    let parent = doc
        .get_dictionary(page)
        .unwrap()
        .get(b"Parent")
        .unwrap()
        .as_reference()
        .unwrap();
    let resources = doc
        .get_dictionary(parent)
        .unwrap()
        .get(b"Resources")
        .unwrap()
        .as_dict()
        .unwrap()
        .clone();
    let form = doc.add_object(Stream::new(
        dictionary! {
            "Subtype" => "Form", "BBox" => vec![0.into(), 0.into(), 100.into(), 100.into()],
            "Group" => dictionary! { "S" => "Transparency", "I" => true },
            "Resources" => resources,
        },
        b"0 g 10 10 2 12 re 18 10 2 12 re 12 15 6 2 re f
          q 40 0 0 40 45 40 cm /Scan Do Q"
            .to_vec(),
    ));
    let content = doc.add_object(Stream::new(dictionary! {}, b"/Art Do".to_vec()));
    let page_dict = doc.get_dictionary_mut(page).unwrap();
    page_dict.set("Contents", Object::Reference(content));
    page_dict.set(
        "Resources",
        dictionary! { "XObject" => dictionary! { "Art" => form } },
    );
    let mut bytes = Vec::new();
    doc.save_to(&mut bytes).unwrap();
    let pdf = PdfPages::from_bytes(&bytes).unwrap();
    assert!(pdf.extract_text(0).unwrap().trim().is_empty());
    let text = pdf
        .extract_text_or_ocr(0, |raster| {
            let raster = raster.into_rgb8();
            assert_eq!(raster.dimensions(), (417, 417));
            assert!(raster[(46, 350)][0] < 32, "outlined letter was lost");
            assert!(raster[(230, 120)][0] < 220, "scan was lost");
            Ok("H and scan".into())
        })
        .unwrap();
    assert_eq!(text, "H and scan");
}

#[test]
fn mixed_pages_prefer_embedded_text_and_recognize_only_the_scan() {
    let document = PdfPages::from_bytes(MIXED).unwrap();
    let mut calls = 0;
    let pages: Vec<_> = (0..document.len())
        .map(|page| {
            document.extract_text_or_ocr(page, |raster| {
                calls += 1;
                assert_eq!((raster.width(), raster.height()), (2, 2));
                assert_eq!(raster.to_luma8().as_raw().as_slice(), b"AzzA");
                Ok("Recognized scan".to_owned())
            })
        })
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(
        pages,
        ["Embedded text", "Recognized scan", "", "Embedded text"]
    );
    assert_eq!(calls, 1);
}

#[test]
fn recognition_errors_keep_their_category_and_invalid_indices_do_not_invoke_ocr() {
    let document = PdfPages::from_bytes(MIXED).unwrap();
    let cancelled = document.extract_text_or_ocr(1, |_| Err(FocrError::Cancelled));
    assert!(matches!(cancelled, Err(FocrError::Cancelled)));
    let invalid = document.extract_text_or_ocr(document.len(), |_| panic!("invalid page"));
    assert!(matches!(invalid, Err(FocrError::InputDecode(_))));
}

#[test]
fn unreadable_text_recovers_only_if_the_page_has_a_painted_scan() {
    // Break the shared font resource without changing any xref offsets.
    let mut bytes = MIXED.to_vec();
    let font = b"/F1 7 0 R";
    let at = bytes
        .windows(font.len())
        .position(|window| window == font)
        .unwrap();
    bytes[at + 2] = b'9';
    let doc = PdfPages::from_bytes(&bytes).unwrap();
    let err = doc.extract_text(0).unwrap_err().to_string();
    let missing = doc.extract_text_or_ocr(0, |_| panic!("text-only page has no scan"));
    assert_eq!(missing.unwrap_err().to_string(), err);

    assert!(doc.extract_text(3).is_err());
    let recovered = doc.extract_text_or_ocr(3, |scan| {
        assert_eq!(scan.into_luma8().into_raw(), b"AzzA");
        Ok("Recovered from scan".to_owned())
    });
    assert_eq!(recovered.unwrap(), "Recovered from scan");
}

#[test]
fn a_uniform_scan_skips_the_model_but_one_faint_pixel_reaches_it() {
    let sample = MIXED
        .windows(4)
        .position(|window| window == b"AzzA")
        .unwrap();
    let mut bytes = MIXED.to_vec();
    bytes[sample..sample + 4].fill(250);
    let blank = PdfPages::from_bytes(&bytes).unwrap();
    assert_eq!(
        blank
            .extract_text_or_ocr(1, |_| panic!("uniform page"))
            .unwrap(),
        ""
    );

    bytes[sample + 3] -= 1;
    let faint = PdfPages::from_bytes(&bytes).unwrap();
    let text = faint.extract_text_or_ocr(1, |scan| {
        assert_eq!(scan.into_luma8().into_raw(), [250, 250, 250, 249]);
        Ok("pencil mark".into())
    });
    assert_eq!(text.unwrap(), "pencil mark");
}

#[test]
fn outlined_letters_and_mixed_paint_reach_ocr_as_the_complete_page() {
    use lopdf::{Document, Object, Stream, dictionary};
    // An outlined H has no text operators. Its stems must survive both on
    // their own and beside a scan in the composite raster.
    for with_image in [false, true] {
        let mut doc = Document::load_mem(MIXED).unwrap();
        let id = doc.get_pages()[&1];
        let mut ops = b"0 g 10 10 2 12 re 18 10 2 12 re 12 15 6 2 re f\n".to_vec();
        if with_image {
            ops.extend_from_slice(b"q 40 0 0 40 45 40 cm /Scan Do Q\n");
        }
        let content = doc.add_object(Stream::new(dictionary! {}, ops));
        doc.get_dictionary_mut(id)
            .unwrap()
            .set("Contents", Object::Reference(content));
        let mut bytes = Vec::new();
        doc.save_to(&mut bytes).unwrap();
        let pdf = PdfPages::from_bytes(&bytes).unwrap();
        assert!(pdf.extract_text(0).unwrap().trim().is_empty());
        let expected = pdf.render_for_ocr(0).unwrap().into_rgb8();
        let text = pdf
            .extract_text_or_ocr(0, |raster| {
                let raster = raster.into_rgb8();
                assert_eq!(raster.dimensions(), (417, 417));
                assert_eq!(raster, expected);
                assert!(raster[(46, 350)][0] < 32, "letter stem was lost");
                if with_image {
                    assert!(raster[(230, 120)][0] < 220, "scan was lost");
                }
                Ok("H".into())
            })
            .unwrap();
        assert_eq!(text, "H");
    }
}

#[test]
fn opaque_graphics_states_keep_outlined_text_and_scans_in_the_ocr_raster() {
    use lopdf::{Document, Object, Stream, dictionary};

    for with_image in [false, true] {
        let make_pdf = |named_state| {
            let mut doc = Document::load_mem(MIXED).unwrap();
            let page = doc.get_pages()[&1];
            let parent = doc
                .get_dictionary(page)
                .unwrap()
                .get(b"Parent")
                .unwrap()
                .as_reference()
                .unwrap();
            // /Type is optional. These settings are common in generated PDFs,
            // including documents that never use transparency.
            let state = doc.add_object(dictionary! {
                "CA" => 1,
                "ca" => 1,
                "BM" => "Normal",
                "SMask" => "None",
                "LW" => 4,
                "LC" => 1,
                "LJ" => 2,
                "ML" => 2,
                "D" => vec![Object::Array(Vec::new()), Object::Integer(0)],
            });
            doc.get_dictionary_mut(parent)
                .unwrap()
                .get_mut(b"Resources")
                .unwrap()
                .as_dict_mut()
                .unwrap()
                .set("ExtGState", dictionary! { "Opaque" => state });
            let setup = if named_state {
                "/Opaque gs"
            } else {
                "4 w 1 J 2 j 2 M [] 0 d"
            };
            let mut ops = format!(
                "q {setup} 0 g 0 G \
                 10 10 2 12 re 18 10 2 12 re 12 15 6 2 re f \
                 30 10 m 37 25 l 40 10 l S Q\n"
            )
            .into_bytes();
            if with_image {
                ops.extend_from_slice(b"q 40 0 0 40 45 40 cm /Scan Do Q\n");
            }
            let content = doc.add_object(Stream::new(dictionary! {}, ops));
            doc.get_dictionary_mut(page)
                .unwrap()
                .set("Contents", Object::Reference(content));
            let mut bytes = Vec::new();
            doc.save_to(&mut bytes).unwrap();
            PdfPages::from_bytes(&bytes).unwrap()
        };

        let explicit = make_pdf(false);
        let named = make_pdf(true);
        assert_eq!(named.extract_text(0).unwrap(), "");
        assert_eq!(named.render(0).unwrap(), explicit.render(0).unwrap());
        let expected = explicit.render_for_ocr(0).unwrap().into_rgb8();
        assert_eq!(named.render_for_ocr(0).unwrap().into_rgb8(), expected);
        let text = named
            .extract_text_or_ocr(0, |raster| {
                let raster = raster.into_rgb8();
                assert_eq!(raster.dimensions(), (417, 417));
                assert_eq!(raster, expected, "OCR must receive the complete page");
                assert!(raster[(46, 350)][0] < 32, "outlined letter stem was lost");
                if with_image {
                    assert!(raster[(230, 120)][0] < 220, "scan was lost");
                }
                Ok("H".into())
            })
            .unwrap();
        assert_eq!(text, "H");
    }
}

#[test]
fn translucent_paths_and_images_reach_ocr_but_zero_alpha_stays_blank() {
    use lopdf::{Document, Object, Stream, dictionary};

    for opacity in [0.0, 0.5] {
        let mut doc = Document::load_mem(MIXED).unwrap();
        let page = doc.get_pages()[&1];
        let parent = doc
            .get_dictionary(page)
            .unwrap()
            .get(b"Parent")
            .unwrap()
            .as_reference()
            .unwrap();
        doc.get_dictionary_mut(parent)
            .unwrap()
            .get_mut(b"Resources")
            .unwrap()
            .as_dict_mut()
            .unwrap()
            .set(
                "ExtGState",
                dictionary! { "Fade" => dictionary! { "ca" => Object::Real(opacity) } },
            );
        let content = doc.add_object(Stream::new(
            dictionary! {},
            b"q /Fade gs 0 g
              10 10 2 12 re 18 10 2 12 re 12 15 6 2 re f
              q 40 0 0 40 45 40 cm /Scan Do Q Q"
                .to_vec(),
        ));
        doc.get_dictionary_mut(page)
            .unwrap()
            .set("Contents", content);
        let mut bytes = Vec::new();
        doc.save_to(&mut bytes).unwrap();
        let pdf = PdfPages::from_bytes(&bytes).unwrap();
        assert_eq!(pdf.extract_text(0).unwrap(), "");
        let mut calls = 0;
        let text = pdf
            .extract_text_or_ocr(0, |raster| {
                calls += 1;
                let raster = raster.into_rgb8();
                assert_eq!(raster.dimensions(), (417, 417));
                assert_eq!(raster[(46, 350)].0, [128; 3]);
                assert!((160..=190).contains(&raster[(230, 120)][0]));
                Ok("faded H and scan".into())
            })
            .unwrap();
        if opacity == 0.0 {
            assert_eq!(calls, 0, "fully invisible paint must not invoke OCR");
            assert!(text.is_empty());
        } else {
            assert_eq!(calls, 1);
            assert_eq!(text, "faded H and scan");
        }
    }
}

#[test]
fn text_outline_clipping_masks_the_scan_in_the_complete_ocr_raster() {
    use lopdf::{Document, Stream, dictionary};

    let make_pdf = |content: &[u8]| {
        let mut doc = Document::load_mem(MIXED).unwrap();
        let page = doc.get_pages()[&1];
        let stream = doc.add_object(Stream::new(dictionary! {}, content.to_vec()));
        doc.get_dictionary_mut(page)
            .unwrap()
            .set("Contents", stream);
        let mut bytes = Vec::new();
        doc.save_to(&mut bytes).unwrap();
        PdfPages::from_bytes(&bytes).unwrap()
    };
    let clipped = make_pdf(
        b"q BT /F1 70 Tf 7 Tr 10 20 Td (H) Tj ET
          q 100 0 0 100 0 0 cm /Scan Do Q Q 90 0 10 10 re f",
    );
    let preview = clipped.render(0).unwrap();
    assert_eq!((preview.width(), preview.height()), (100, 100));
    let actual = clipped.render_for_ocr(0).unwrap().into_luma8();
    let silhouette = make_pdf(b"BT /F1 70 Tf 10 20 Td (H) Tj ET")
        .render_for_ocr(0)
        .unwrap()
        .into_luma8();
    // An ordinary clip forces full-page composition instead of returning the
    // scan's native 2x2 pixel buffer through the scan-only fast path.
    let scan = make_pdf(b"q 0 0 100 100 re W n 100 0 0 100 0 0 cm /Scan Do Q")
        .render_for_ocr(0)
        .unwrap()
        .into_luma8();
    let restored = make_pdf(b"90 0 10 10 re f")
        .render_for_ocr(0)
        .unwrap()
        .into_luma8();
    assert_eq!(actual.dimensions(), (417, 417));
    for oracle in [&silhouette, &scan, &restored] {
        assert_eq!(oracle.dimensions(), actual.dimensions());
    }
    let mut clipped_samples = 0;
    for (index, &pixel) in actual.as_raw().iter().enumerate() {
        // At this OCR resolution the renderer uses one coverage sample per
        // pixel. The clipped scan must match both the actual glyph silhouette
        // and its image samples exactly; Tr 7 must paint no black letter ink.
        let expected = if restored.as_raw()[index] == 0 {
            0
        } else if silhouette.as_raw()[index] == 0 {
            clipped_samples += 1;
            scan.as_raw()[index]
        } else {
            assert_eq!(silhouette.as_raw()[index], 255);
            255
        };
        assert_eq!(pixel, expected, "OCR sample {index}");
    }
    assert!(
        clipped_samples > 1000,
        "the clipped scan must remain visible"
    );
}

#[test]
fn blend_modes_reach_ocr_with_the_complete_paths_and_scan() {
    use lopdf::{Document, Stream, dictionary};

    let mut doc = Document::load_mem(MIXED).unwrap();
    let page = doc.get_pages()[&1];
    let parent = doc
        .get_dictionary(page)
        .unwrap()
        .get(b"Parent")
        .unwrap()
        .as_reference()
        .unwrap();
    doc.get_dictionary_mut(parent)
        .unwrap()
        .get_mut(b"Resources")
        .unwrap()
        .as_dict_mut()
        .unwrap()
        .set(
            "ExtGState",
            dictionary! {
                "Blend" => dictionary! { "BM" => "Multiply" },
            },
        );
    let content = doc.add_object(Stream::new(
        dictionary! {},
        b"0 0 1 rg 0 0 100 100 re f /Blend gs 1 0 0 rg
          10 10 2 12 re 18 10 2 12 re 12 15 6 2 re f
          q 40 0 0 40 45 40 cm /Scan Do Q"
            .to_vec(),
    ));
    doc.get_dictionary_mut(page)
        .unwrap()
        .set("Contents", content);
    let mut bytes = Vec::new();
    doc.save_to(&mut bytes).unwrap();
    let pdf = PdfPages::from_bytes(&bytes).unwrap();
    assert_eq!(pdf.extract_text(0).unwrap(), "");
    let preview = pdf.render(0).unwrap().into_rgb8();
    assert_eq!(preview.dimensions(), (100, 100));
    assert_eq!(preview.get_pixel(11, 84).0, [0; 3]);
    assert_eq!(preview.get_pixel(55, 29).0, [0, 0, 65]);
    let mut calls = 0;
    let text = pdf
        .extract_text_or_ocr(0, |raster| {
            calls += 1;
            let raster = raster.into_rgb8();
            assert_eq!(raster.dimensions(), (417, 417));
            assert_eq!(raster.get_pixel(46, 350).0, [0; 3]);
            assert_eq!(raster.get_pixel(230, 120).0, [0, 0, 65]);
            assert_eq!(raster.get_pixel(4, 4).0, [0, 0, 255]);
            Ok("blended H and scan".into())
        })
        .unwrap();
    assert_eq!(calls, 1);
    assert_eq!(text, "blended H and scan");
}

#[cfg(feature = "native")]
mod cli {
    use std::fs::File;
    use std::process::Command;

    const FIXTURE: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/mixed_text_and_scan.pdf"
    );
    const ABSENT_MODEL: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/absent-hybrid-model.focrq"
    );

    #[test]
    fn glyphs_jsonl_emits_the_same_versioned_record_as_the_library() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/lilypond_selectable_text.pdf"
        );
        let output = Command::new(env!("CARGO_BIN_EXE_focr"))
            .args(["pdf-text", "-", "--pages", "1", "--glyphs-jsonl"])
            .stdin(File::open(path).unwrap())
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(output.stdout.iter().filter(|&&b| b == b'\n').count(), 1);
        let record: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        let doc =
            super::PdfPages::from_bytes(include_bytes!("fixtures/lilypond_selectable_text.pdf"))
                .unwrap();
        assert_eq!(
            record,
            serde_json::to_value(doc.selectable_text(0).unwrap()).unwrap()
        );
        assert!(
            record["runs"]
                .as_array()
                .unwrap()
                .iter()
                .any(|run| run["unicode_complete"] == false)
        );

        let conflict = Command::new(env!("CARGO_BIN_EXE_focr"))
            .args(["pdf-text", path, "--glyphs-jsonl", "--ocr-fallback"])
            .output()
            .unwrap();
        assert_eq!(conflict.status.code(), Some(2));
        assert!(conflict.stdout.is_empty());
    }

    #[test]
    fn selected_digital_and_blank_pages_from_stdin_need_no_weights() {
        let output = Command::new(env!("CARGO_BIN_EXE_focr"))
            .args([
                "pdf-text",
                "-",
                "--pages",
                "1,3-4",
                "--ocr-fallback",
                "--model",
                ABSENT_MODEL,
            ])
            .stdin(File::open(FIXTURE).unwrap())
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(output.stdout, b"Embedded text\x0c\x0cEmbedded text");
    }

    #[test]
    fn missing_weights_preserve_the_completed_prefix_and_fail_at_the_first_scan() {
        let basic = Command::new(env!("CARGO_BIN_EXE_focr"))
            .args(["pdf-text", FIXTURE])
            .output()
            .unwrap();
        assert!(
            basic.status.success(),
            "{}",
            String::from_utf8_lossy(&basic.stderr)
        );
        assert_eq!(basic.stdout, b"Embedded text\x0c\x0c\x0cEmbedded text");

        let fallback = Command::new(env!("CARGO_BIN_EXE_focr"))
            .args([
                "pdf-text",
                FIXTURE,
                "--ocr-fallback",
                "--model",
                ABSENT_MODEL,
            ])
            .output()
            .unwrap();
        assert_eq!(
            fallback.status.code(),
            Some(3),
            "{}",
            String::from_utf8_lossy(&fallback.stderr)
        );
        assert_eq!(fallback.stdout, b"Embedded text");
        assert!(String::from_utf8_lossy(&fallback.stderr).contains("PDF page 2"));
    }
}

mod annotations {
    use super::*;
    use lopdf::{Document, Object, ObjectId, Stream, dictionary};

    fn document(content: Option<&[u8]>) -> (Document, ObjectId) {
        let mut doc = Document::load_mem(MIXED).unwrap();
        let page = doc.get_pages()[&1];
        match content {
            Some(content) => {
                let content = doc.add_object(Stream::new(dictionary! {}, content.to_vec()));
                doc.get_dictionary_mut(page)
                    .unwrap()
                    .set("Contents", content);
            }
            None => {
                doc.get_dictionary_mut(page).unwrap().remove(b"Contents");
            }
        }
        (doc, page)
    }

    fn parsed(mut doc: Document) -> PdfPages {
        let mut bytes = Vec::new();
        doc.save_to(&mut bytes).unwrap();
        PdfPages::from_bytes(&bytes).unwrap()
    }

    fn form(doc: &mut Document, content: &[u8], bbox: [i64; 4]) -> ObjectId {
        doc.add_object(Stream::new(
            dictionary! {
                "Subtype" => "Form",
                "BBox" => bbox.into_iter().map(Object::Integer).collect::<Vec<_>>(),
                "Resources" => dictionary! {},
            },
            content.to_vec(),
        ))
    }

    fn annotation(doc: &mut Document, normal: Object, rect: [i64; 4], subtype: &str) -> ObjectId {
        doc.add_object(dictionary! {
            "Type" => "Annot",
            "Subtype" => subtype,
            "Rect" => rect.into_iter().map(Object::Integer).collect::<Vec<_>>(),
            "AP" => dictionary! { "N" => normal },
        })
    }

    fn attach(doc: &mut Document, page: ObjectId, annotations: &[ObjectId]) {
        doc.get_dictionary_mut(page).unwrap().set(
            "Annots",
            annotations
                .iter()
                .copied()
                .map(Object::Reference)
                .collect::<Vec<_>>(),
        );
    }

    #[test]
    fn scan_annotation_reaches_ocr_as_part_of_the_complete_page() {
        let (mut doc, page) = document(Some(b"q 100 0 0 100 0 0 cm /Scan Do Q"));
        let appearance = form(
            &mut doc,
            b"0 g 0 0 2 12 re 8 0 2 12 re 2 5 6 2 re f",
            [0, 0, 10, 12],
        );
        let stamp = annotation(&mut doc, appearance.into(), [10, 10, 20, 22], "Stamp");
        attach(&mut doc, page, &[stamp]);
        let pdf = parsed(doc);
        let (flat, _) = document(Some(
            b"q 100 0 0 100 0 0 cm /Scan Do Q
              0 g 10 10 2 12 re 18 10 2 12 re 12 15 6 2 re f",
        ));
        let expected = parsed(flat).render_for_ocr(0).unwrap().into_rgb8();
        assert_eq!(expected.dimensions(), (417, 417));
        assert_eq!(expected[(46, 350)].0, [0; 3]);
        assert_eq!(pdf.render_for_ocr(0).unwrap().into_rgb8(), expected);
        let scan = pdf.render_scan(0).unwrap().unwrap().into_luma8();
        assert_eq!(scan.dimensions(), (2, 2));
        assert_eq!(scan.into_raw(), b"AzzA");
        let mut calls = 0;
        let text = pdf
            .extract_text_or_ocr(0, |image| {
                calls += 1;
                assert_eq!(image.into_rgb8(), expected);
                Ok("annotated scan".into())
            })
            .unwrap();
        assert_eq!(calls, 1);
        assert_eq!(text, "annotated scan");
    }

    #[test]
    fn closed_popup_companions_do_not_hide_visible_annotation_appearances() {
        let (flat, _) = document(Some(
            b"q 100 0 0 100 0 0 cm /Scan Do Q 0 0 1 rg 20 20 20 20 re f",
        ));
        let expected = parsed(flat).render(0).unwrap().into_rgb8();
        assert_eq!(expected[(30, 70)].0, [0, 0, 255]);
        for open in [None, Some(false), Some(true)] {
            let (mut doc, page) = document(Some(b"q 100 0 0 100 0 0 cm /Scan Do Q"));
            let appearance = form(&mut doc, b"0 0 1 rg 0 0 1 1 re f", [0, 0, 1, 1]);
            let stamp = annotation(&mut doc, appearance.into(), [20, 20, 40, 40], "Stamp");
            let popup = doc.add_object(dictionary! {
                "Type" => "Annot",
                "Subtype" => "Popup",
                "Rect" => vec![40.into(), 40.into(), 90.into(), 90.into()],
                "Parent" => stamp,
            });
            if let Some(indirect) = open {
                let closed = if indirect {
                    Object::Reference(doc.add_object(Object::Boolean(false)))
                } else {
                    Object::Boolean(false)
                };
                doc.get_dictionary_mut(popup).unwrap().set("Open", closed);
            }
            doc.get_dictionary_mut(stamp).unwrap().set("Popup", popup);
            attach(&mut doc, page, &[stamp, popup]);
            assert_eq!(parsed(doc).render(0).unwrap().into_rgb8(), expected);
        }
    }

    #[test]
    fn open_popup_windows_require_explicit_rendering_support() {
        for open in [Object::Boolean(true), Object::Integer(1)] {
            let (mut doc, page) = document(Some(b"q 100 0 0 100 0 0 cm /Scan Do Q"));
            let popup = doc.add_object(dictionary! {
                "Type" => "Annot",
                "Subtype" => "Popup",
                "Rect" => vec![40.into(), 40.into(), 90.into(), 90.into()],
                "Open" => open,
            });
            attach(&mut doc, page, &[popup]);
            assert!(matches!(
                parsed(doc).render(0),
                Err(FocrError::InputDecode(_))
            ));
        }
    }

    #[test]
    fn annotation_only_page_selects_state_and_maps_rotated_bbox_to_rect() {
        let (mut doc, page) = document(None);
        let appearance = form(
            &mut doc,
            b"0 1 0 rg 0 0 100 100 re f
              1 0 0 rg 10 20 10 40 re f
              0 0 1 rg 20 20 10 40 re f",
            [10, 20, 30, 60],
        );
        let matrix = doc.add_object(Object::Array(
            [0, 1, -1, 0, 70, -5]
                .into_iter()
                .map(Object::Integer)
                .collect(),
        ));
        let mut stream = doc
            .get_object(appearance)
            .unwrap()
            .as_stream()
            .unwrap()
            .clone();
        stream.dict.set("Matrix", matrix);
        doc.set_object(appearance, Object::Stream(stream));
        let off = form(&mut doc, b"0 g 0 0 1 1 re f", [0, 0, 1, 1]);
        let stamp = annotation(
            &mut doc,
            Object::Dictionary(dictionary! { "On" => appearance, "Off" => off }),
            [70, 80, 30, 20],
            "Stamp",
        );
        let state = doc.add_object(Object::Name(b"On".to_vec()));
        doc.get_dictionary_mut(stamp).unwrap().set("AS", state);
        attach(&mut doc, page, &[stamp]);
        let actual = parsed(doc).render(0).unwrap().into_rgb8();
        // Matrix maps BBox to [10,5,50,25]; fitting normalized Rect yields
        // [0,3,-1,0,90,-10]. Green paint must remain clipped to that BBox.
        let (flat, _) = document(Some(b"1 0 0 rg 30 20 40 30 re f 0 0 1 rg 30 50 40 30 re f"));
        assert_eq!(actual, parsed(flat).render(0).unwrap().into_rgb8());
        assert_eq!(actual[(50, 65)].0, [255, 0, 0]);
        assert_eq!(actual[(50, 35)].0, [0, 0, 255]);
        assert_eq!(actual[(20, 50)].0, [255; 3]);
    }

    #[test]
    fn annotation_graphics_state_is_independent_of_page_and_other_annotations() {
        let (mut doc, page) = document(Some(
            b"1 0 0 rg 0 0 10 10 re f
              0 0 5 5 re W n 1 0 0 1 80 80 cm",
        ));
        let blue = form(
            &mut doc,
            b"0 0 1 rg 0 0 10 10 re f 0 1 0 rg",
            [0, 0, 10, 10],
        );
        let black = form(&mut doc, b"0 0 10 10 re f", [0, 0, 10, 10]);
        let first = annotation(&mut doc, blue.into(), [20, 20, 40, 40], "Stamp");
        let second = annotation(&mut doc, black.into(), [50, 50, 70, 70], "Stamp");
        attach(&mut doc, page, &[first, second]);
        let actual = parsed(doc).render(0).unwrap().into_rgb8();
        let (flat, _) = document(Some(
            b"1 0 0 rg 0 0 10 10 re f
              0 0 1 rg 20 20 20 20 re f 0 g 50 50 20 20 re f",
        ));
        assert_eq!(actual, parsed(flat).render(0).unwrap().into_rgb8());
        assert_eq!(actual[(30, 70)].0, [0, 0, 255]);
        assert_eq!(actual[(60, 40)].0, [0; 3]);
    }

    #[test]
    fn annotation_visibility_flags_do_not_hide_standard_invisible_subtypes() {
        for (flags, subtype, visible) in [
            (2, "Stamp", false),
            (32, "Stamp", false),
            (1, "CustomAnnotation", false),
            (1, "Stamp", true),
            (4, "Stamp", true),
            (0, "CustomAnnotation", true),
        ] {
            let (mut doc, page) = document(Some(b"0 0 1 rg 0 0 10 10 re f"));
            let appearance = form(&mut doc, b"1 0 0 rg 0 0 10 10 re f", [0, 0, 10, 10]);
            let stamp = annotation(&mut doc, appearance.into(), [20, 20, 40, 40], subtype);
            let dict = doc.get_dictionary_mut(stamp).unwrap();
            dict.set("F", flags);
            if !visible {
                dict.set("AP", dictionary! { "N" => 42 });
            }
            attach(&mut doc, page, &[stamp]);
            let image = parsed(doc).render(0).unwrap().into_rgb8();
            let expected = if visible { [255, 0, 0] } else { [255; 3] };
            assert_eq!(image[(30, 70)].0, expected, "{subtype}, F={flags}");
            assert_eq!(image[(5, 95)].0, [0, 0, 255]);
        }
    }

    #[test]
    fn widget_normal_appearance_uses_its_font_and_standard_tx_marked_content() {
        let (mut doc, page) = document(None);
        let font = doc.add_object(dictionary! {
            "Type" => "Font", "Subtype" => "Type1",
            "BaseFont" => "Helvetica", "Encoding" => "WinAnsiEncoding",
        });
        let appearance = doc.add_object(Stream::new(
            dictionary! {
                "Subtype" => "Form",
                "BBox" => vec![0.into(), 0.into(), 40.into(), 24.into()],
                "Resources" => dictionary! { "Font" => dictionary! { "F" => font } },
            },
            b"/Tx BMC q BT /F 18 Tf 2 4 Td (Hi) Tj ET Q EMC".to_vec(),
        ));
        let widget = annotation(&mut doc, appearance.into(), [10, 20, 50, 44], "Widget");
        doc.get_dictionary_mut(page).unwrap().set(
            "Resources",
            dictionary! {
                "Font" => dictionary! { "F" => dictionary! { "Subtype" => "Type3" } },
            },
        );
        attach(&mut doc, page, &[widget]);
        let pdf = parsed(doc);
        let (mut flat, page) = document(Some(b"BT /Expected 18 Tf 12 24 Td (Hi) Tj ET"));
        let font = flat.add_object(dictionary! {
            "Type" => "Font", "Subtype" => "Type1",
            "BaseFont" => "Helvetica", "Encoding" => "WinAnsiEncoding",
        });
        flat.get_dictionary_mut(page).unwrap().set(
            "Resources",
            dictionary! { "Font" => dictionary! { "Expected" => font } },
        );
        let expected = parsed(flat).render_for_ocr(0).unwrap().into_rgb8();
        assert!(expected.pixels().filter(|p| p[0] < 128).count() > 100);
        assert_eq!(pdf.render_for_ocr(0).unwrap().into_rgb8(), expected);
        assert_eq!(
            pdf.extract_text_or_ocr(0, |image| {
                assert_eq!(image.into_rgb8(), expected);
                Ok("Hi".into())
            })
            .unwrap(),
            "Hi"
        );
    }

    #[test]
    fn appearance_stream_owns_opacity_instead_of_annotation_ca() {
        let (mut doc, page) = document(Some(b"0 0 1 rg 0 0 100 100 re f"));
        let appearance = doc.add_object(Stream::new(
            dictionary! {
                "Subtype" => "Form",
                "BBox" => vec![0.into(), 0.into(), 10.into(), 10.into()],
                "Resources" => dictionary! {
                    "ExtGState" => dictionary! {
                        "Fade" => dictionary! { "ca" => Object::Real(0.5) },
                    },
                },
            },
            b"/Fade gs 1 0 0 rg 0 0 10 10 re f".to_vec(),
        ));
        let stamp = annotation(&mut doc, appearance.into(), [30, 30, 50, 50], "Stamp");
        doc.get_dictionary_mut(stamp).unwrap().set("CA", 0);
        attach(&mut doc, page, &[stamp]);
        let image = parsed(doc).render(0).unwrap().into_rgb8();
        assert_eq!(image[(40, 60)].0, [128, 0, 128]);
        assert_eq!(image[(10, 10)].0, [0, 0, 255]);
    }

    #[test]
    fn malformed_or_unsupported_visible_annotations_refuse_instead_of_disappearing() {
        for case in [
            "missing_state",
            "unknown_state",
            "invalid_normal",
            "missing_appearance",
            "invalid_matrix",
            "no_zoom",
            "no_rotate",
            "optional_content",
            "annotation_blend",
            "text_icon",
            "attachment_icon",
        ] {
            let (mut doc, page) = document(Some(b"q 100 0 0 100 0 0 cm /Scan Do Q"));
            let appearance = form(&mut doc, b"0 g 0 0 1 1 re f", [0, 0, 1, 1]);
            let stamp = annotation(&mut doc, appearance.into(), [20, 20, 40, 40], "Stamp");
            if case == "invalid_matrix" {
                let mut stream = doc
                    .get_object(appearance)
                    .unwrap()
                    .as_stream()
                    .unwrap()
                    .clone();
                stream.dict.set("Matrix", vec![Object::Integer(1)]);
                doc.set_object(appearance, Object::Stream(stream));
            } else {
                let dict = doc.get_dictionary_mut(stamp).unwrap();
                match case {
                    "missing_state" | "unknown_state" => {
                        dict.set(
                            "AP",
                            dictionary! { "N" => dictionary! { "On" => appearance } },
                        );
                        if case == "unknown_state" {
                            dict.set("AS", "Missing");
                        }
                    }
                    "invalid_normal" => dict.set("AP", dictionary! { "N" => 42 }),
                    "missing_appearance" => {
                        dict.remove(b"AP");
                    }
                    "no_zoom" => dict.set("F", 8),
                    "no_rotate" => dict.set("F", 16),
                    "optional_content" => dict.set("OC", dictionary! {}),
                    "annotation_blend" => dict.set("BM", "Multiply"),
                    "text_icon" => dict.set("Subtype", "Text"),
                    "attachment_icon" => dict.set("Subtype", "FileAttachment"),
                    _ => unreachable!(),
                }
            }
            attach(&mut doc, page, &[stamp]);
            assert!(
                matches!(parsed(doc).render(0), Err(FocrError::InputDecode(_))),
                "{case} should produce a page-specific decode error"
            );
        }
    }

    #[test]
    fn recursive_and_excessive_annotation_appearances_obey_page_limits() {
        let (mut doc, page) = document(Some(b"0 g 0 0 10 10 re f"));
        let appearance = form(&mut doc, b"/Again Do", [0, 0, 10, 10]);
        let mut stream = doc
            .get_object(appearance)
            .unwrap()
            .as_stream()
            .unwrap()
            .clone();
        stream.dict.set(
            "Resources",
            dictionary! { "XObject" => dictionary! { "Again" => appearance } },
        );
        doc.set_object(appearance, Object::Stream(stream));
        let stamp = annotation(&mut doc, appearance.into(), [20, 20, 40, 40], "Stamp");
        attach(&mut doc, page, &[stamp]);
        assert!(matches!(
            parsed(doc).render(0),
            Err(FocrError::InputDecode(_))
        ));

        let (mut doc, page) = document(Some(b"0 g 0 0 10 10 re f"));
        let appearance = form(&mut doc, b"0 g 0 0 1 1 re f", [0, 0, 1, 1]);
        let stamp = annotation(&mut doc, appearance.into(), [20, 20, 40, 40], "Stamp");
        attach(&mut doc, page, &[stamp; 257]);
        assert!(matches!(
            parsed(doc).render(0),
            Err(FocrError::InputDecode(_))
        ));
    }
}

mod image_masks {
    use super::*;
    use lopdf::{Dictionary, Document, Object, ObjectId, Stream, dictionary};

    fn document() -> (Document, ObjectId) {
        let doc = Document::load_mem(MIXED).unwrap();
        let page = doc.get_pages()[&1];
        (doc, page)
    }

    fn image(
        doc: &mut Document,
        space: Object,
        size: (i64, i64),
        bits: i64,
        samples: &[u8],
    ) -> ObjectId {
        doc.add_object(Stream::new(
            dictionary! {
                "Type" => "XObject", "Subtype" => "Image",
                "Width" => size.0, "Height" => size.1,
                "BitsPerComponent" => bits, "ColorSpace" => space,
            },
            samples.to_vec(),
        ))
    }

    fn image_dict(doc: &mut Document, id: ObjectId) -> &mut Dictionary {
        &mut doc
            .get_object_mut(id)
            .unwrap()
            .as_stream_mut()
            .unwrap()
            .dict
    }

    fn stencil(doc: &mut Document, size: (i64, i64), samples: &[u8]) -> ObjectId {
        doc.add_object(Stream::new(
            dictionary! {
                "Type" => "XObject", "Subtype" => "Image", "ImageMask" => true,
                "Width" => size.0, "Height" => size.1, "BitsPerComponent" => 1,
            },
            samples.to_vec(),
        ))
    }

    fn resources(image: ObjectId) -> Dictionary {
        dictionary! { "XObject" => dictionary! { "Im" => image } }
    }

    fn pdf(mut doc: Document, page: ObjectId, resources: Dictionary, content: &[u8]) -> PdfPages {
        let contents = doc.add_object(Stream::new(dictionary! {}, content.to_vec()));
        let page = doc.get_dictionary_mut(page).unwrap();
        page.set("Contents", contents);
        page.set("Resources", resources);
        let mut bytes = Vec::new();
        doc.save_to(&mut bytes).unwrap();
        PdfPages::from_bytes(&bytes).unwrap()
    }

    fn flattened(content: &[u8]) -> PdfPages {
        let (doc, page) = document();
        pdf(doc, page, dictionary! {}, content)
    }

    fn assert_same_page(actual: &PdfPages, expected: &PdfPages) {
        for (name, actual, expected) in [
            (
                "preview",
                actual.render(0).unwrap(),
                expected.render(0).unwrap(),
            ),
            (
                "OCR",
                actual.render_for_ocr(0).unwrap(),
                expected.render_for_ocr(0).unwrap(),
            ),
        ] {
            let (actual, expected) = (actual.into_rgb8(), expected.into_rgb8());
            assert_eq!(actual.dimensions(), expected.dimensions(), "{name}");
            let difference = actual
                .enumerate_pixels()
                .zip(expected.pixels())
                .find(|((_, _, a), b)| a != b);
            assert!(
                difference.is_none(),
                "{name}: first differing pixel {difference:?}"
            );
        }
    }

    #[test]
    fn indexed_colour_keys_use_indices_before_decode_and_palette_lookup() {
        for reversed in [false, true] {
            let (mut doc, page) = document();
            // The first two palette entries are identical. Masking by rendered
            // RGB would incorrectly discard the second entry as well.
            let palette = doc.add_object(Object::Array(vec![
                "Indexed".into(),
                "DeviceRGB".into(),
                2.into(),
                Object::string_literal(vec![255, 0, 0, 255, 0, 0, 0, 255, 0]),
            ]));
            let im = image(&mut doc, "CS0".into(), (3, 1), 8, &[0, 1, 2]);
            let zero = doc.add_object(Object::Integer(0));
            let key = doc.add_object(Object::Array(vec![zero.into(), zero.into()]));
            image_dict(&mut doc, im).set("Mask", key);
            if reversed {
                image_dict(&mut doc, im).set("Decode", vec![2.into(), (-253).into()]);
            }
            let mut res = resources(im);
            res.set("ColorSpace", dictionary! { "CS0" => palette });
            let actual = pdf(
                doc,
                page,
                res,
                b"0 0 1 rg 0 0 100 100 re f q 60 0 0 20 20 40 cm /Im Do Q",
            );
            let expected = flattened(if reversed {
                b"0 0 1 rg 0 0 100 100 re f 1 0 0 rg 40 40 40 20 re f"
            } else {
                b"0 0 1 rg 0 0 100 100 re f 1 0 0 rg 40 40 20 20 re f
                  0 1 0 rg 60 40 20 20 re f"
            });
            assert_same_page(&actual, &expected);
        }
    }

    #[test]
    fn packed_colour_keys_keep_row_padding_and_predecode_sample_precision() {
        let expected = flattened(
            b"0 0 1 rg 0 0 100 100 re f 1 g
              20 50 20 20 re 60 50 20 20 re 40 30 20 20 re f",
        );
        for (bits, samples) in [
            (1, vec![0b0101_1111, 0b1011_1111]),
            (2, vec![0b0001_0011, 0b0100_0111]),
            (4, vec![0x01, 0x0f, 0x10, 0x1f]),
            (8, vec![0, 1, 0, 1, 0, 1]),
            (16, vec![0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1]),
        ] {
            let (mut doc, page) = document();
            let im = image(&mut doc, "DeviceGray".into(), (3, 2), bits, &samples);
            let dict = image_dict(&mut doc, im);
            dict.set("Mask", vec![1.into(), 1.into()]);
            dict.set("Decode", vec![1.into(), 0.into()]);
            dict.set("SMask", Object::Null);
            let actual = pdf(
                doc,
                page,
                resources(im),
                b"0 0 1 rg 0 0 100 100 re f q 60 0 0 40 20 30 cm /Im Do Q",
            );
            assert_same_page(&actual, &expected);
            let scan = actual.render_scan(0).unwrap().unwrap().into_rgb8();
            assert_eq!(scan.dimensions(), (3, 2));
            assert!(
                scan.pixels().all(|pixel| pixel.0 == [255; 3]),
                "bits={bits}"
            );
        }
    }

    #[test]
    fn colour_keys_use_all_inclusive_components_and_all_sixteen_source_bits() {
        let (mut doc, page) = document();
        let im = image(
            &mut doc,
            "DeviceRGB".into(),
            (4, 1),
            8,
            &[10, 20, 30, 12, 22, 32, 11, 21, 31, 10, 99, 30],
        );
        image_dict(&mut doc, im).set(
            "Mask",
            vec![
                10.into(),
                12.into(),
                20.into(),
                22.into(),
                30.into(),
                32.into(),
            ],
        );
        let actual = pdf(
            doc,
            page,
            resources(im),
            b"0 0 1 rg 0 0 100 100 re f q 80 0 0 20 10 40 cm /Im Do Q",
        );
        let rendered = actual.render(0).unwrap().into_rgb8();
        for x in [20, 40, 60] {
            assert_eq!(rendered[(x, 50)].0, [0, 0, 255]);
        }
        assert_eq!(rendered[(80, 50)].0, [10, 99, 30]);
        let scan = actual.render_scan(0).unwrap().unwrap().into_rgb8();
        assert_eq!(
            scan.pixels().map(|pixel| pixel.0).collect::<Vec<_>>(),
            [[255; 3], [255; 3], [255; 3], [10, 99, 30]]
        );

        let (mut doc, page) = document();
        let im = image(
            &mut doc,
            "DeviceRGB".into(),
            (3, 1),
            16,
            &[
                0x12, 1, 0x34, 1, 0x56, 1, 0x12, 2, 0x34, 1, 0x56, 1, 0x12, 1, 0x34, 2, 0x56, 1,
            ],
        );
        image_dict(&mut doc, im).set(
            "Mask",
            vec![
                0x1201.into(),
                0x1201.into(),
                0x3401.into(),
                0x3401.into(),
                0x5601.into(),
                0x5601.into(),
            ],
        );
        let actual = pdf(
            doc,
            page,
            resources(im),
            b"0 0 1 rg 0 0 100 100 re f q 60 0 0 20 20 40 cm /Im Do Q",
        );
        let rendered = actual.render(0).unwrap().into_rgb8();
        assert_eq!(rendered[(30, 50)].0, [0, 0, 255]);
        assert_eq!(rendered[(50, 50)].0, [0x12, 0x34, 0x56]);
        assert_eq!(rendered[(70, 50)].0, [0x12, 0x34, 0x56]);
    }

    #[test]
    fn colour_keys_precede_cmyk_and_icc_alternate_conversion() {
        let (mut doc, page) = document();
        let im = image(
            &mut doc,
            "DeviceCMYK".into(),
            (2, 1),
            8,
            &[0, 255, 255, 0, 0, 255, 255, 1],
        );
        image_dict(&mut doc, im).set(
            "Mask",
            vec![
                0.into(),
                0.into(),
                255.into(),
                255.into(),
                255.into(),
                255.into(),
                0.into(),
                0.into(),
            ],
        );
        let actual = pdf(
            doc,
            page,
            resources(im),
            b"0 0 1 rg 0 0 100 100 re f q 40 0 0 20 30 40 cm /Im Do Q",
        );
        let rendered = actual.render(0).unwrap().into_rgb8();
        assert_eq!(rendered[(40, 50)].0, [0, 0, 255]);
        assert_eq!(rendered[(60, 50)].0, [254, 0, 0]);

        let (mut doc, page) = document();
        let profile = doc.add_object(Stream::new(
            dictionary! {
                "N" => 1, "Alternate" => "DeviceGray",
                "Range" => vec![0.into(), Object::Real(0.25)],
            },
            Vec::new(),
        ));
        let im = image(
            &mut doc,
            Object::Array(vec!["ICCBased".into(), profile.into()]),
            (2, 1),
            8,
            &[0, 1],
        );
        image_dict(&mut doc, im).set("Mask", vec![0.into(), 0.into()]);
        let actual = pdf(
            doc,
            page,
            resources(im),
            b"0 0 1 rg 0 0 100 100 re f q 40 0 0 20 30 40 cm /Im Do Q",
        );
        assert_same_page(
            &actual,
            &flattened(b"0 0 1 rg 0 0 100 100 re f 0 g 50 40 20 20 re f"),
        );
    }

    #[test]
    fn colour_keys_follow_lossless_filters_and_predictors_before_decode() {
        use std::io::Write;

        let mut zlib = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        // Sub then Up reconstruct black/red and red/black source rows.
        zlib.write_all(&[1, 0, 0, 0, 255, 0, 0, 2, 255, 0, 0, 1, 0, 0])
            .unwrap();
        let compressed = zlib.finish().unwrap();
        let encoded = compressed
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
            + ">";
        let (mut doc, page) = document();
        let im = image(&mut doc, "DeviceRGB".into(), (2, 2), 8, encoded.as_bytes());
        let dict = image_dict(&mut doc, im);
        dict.set(
            "Filter",
            vec!["ASCIIHexDecode".into(), "FlateDecode".into()],
        );
        dict.set(
            "DecodeParms",
            vec![
                Object::Null,
                dictionary! {
                    "Predictor" => 15, "Colors" => 3, "BitsPerComponent" => 8, "Columns" => 2,
                }
                .into(),
            ],
        );
        dict.set(
            "Mask",
            vec![0.into(), 0.into(), 0.into(), 0.into(), 0.into(), 0.into()],
        );
        dict.set(
            "Decode",
            vec![1.into(), 0.into(), 1.into(), 0.into(), 1.into(), 0.into()],
        );
        let actual = pdf(
            doc,
            page,
            resources(im),
            b"0 0 1 rg 0 0 100 100 re f q 40 0 0 40 30 30 cm /Im Do Q",
        );
        let expected =
            flattened(b"0 0 1 rg 0 0 100 100 re f 0 1 1 rg 50 50 20 20 re 30 30 20 20 re f");
        assert_same_page(&actual, &expected);
    }

    #[test]
    fn colour_key_interpolation_preserves_backdrop_and_multiplies_graphics_alpha() {
        let make = |soft: bool| {
            let (mut doc, page) = document();
            let im = image(
                &mut doc,
                "DeviceRGB".into(),
                (2, 1),
                8,
                &[0, 255, 0, 255, 0, 0],
            );
            image_dict(&mut doc, im).set("Interpolate", true);
            if soft {
                let mask = image(&mut doc, "DeviceGray".into(), (2, 1), 8, &[0, 255]);
                image_dict(&mut doc, im).set("SMask", mask);
            } else {
                image_dict(&mut doc, im).set(
                    "Mask",
                    vec![
                        0.into(),
                        0.into(),
                        255.into(),
                        255.into(),
                        0.into(),
                        0.into(),
                    ],
                );
            }
            let mut res = resources(im);
            res.set(
                "ExtGState",
                dictionary! { "Half" => dictionary! { "ca" => 0.5 } },
            );
            pdf(
                doc,
                page,
                res,
                b"0 0 1 rg 0 0 100 100 re f q /Half gs 60 0 0 20 20 40 cm /Im Do Q",
            )
        };
        let actual = make(false);
        assert_same_page(&actual, &make(true));
        let rendered = actual.render(0).unwrap().into_rgb8();
        assert_eq!(rendered[(25, 50)].0, [0, 0, 255]);
        assert_eq!(rendered[(75, 50)].0, [128, 0, 128]);
    }

    #[test]
    fn a_real_soft_mask_overrides_even_an_invalid_colour_key() {
        let (mut doc, page) = document();
        let im = image(&mut doc, "DeviceGray".into(), (2, 1), 8, &[0, 0]);
        let mask = image(&mut doc, "DeviceGray".into(), (2, 1), 8, &[0, 255]);
        let dict = image_dict(&mut doc, im);
        dict.set("SMask", mask);
        dict.set("Mask", vec![Object::Name(b"invalid".to_vec())]);
        let actual = pdf(
            doc,
            page,
            resources(im),
            b"0 0 1 rg 0 0 100 100 re f q 40 0 0 20 30 40 cm /Im Do Q",
        );
        assert_same_page(
            &actual,
            &flattened(b"0 0 1 rg 0 0 100 100 re f 0 g 50 40 20 20 re f"),
        );
    }

    #[test]
    fn malformed_or_unsupported_colour_keys_never_become_opaque_scans() {
        for key in [
            Object::Array(vec![0.into()]),
            Object::Array(vec![0.into(), 0.into(), 0.into(), 0.into()]),
            Object::Array(vec![Object::Real(0.5), 0.into()]),
            Object::Array(vec![(-1).into(), 0.into()]),
            Object::Array(vec![0.into(), 256.into()]),
            Object::Array(vec![9.into(), 8.into()]),
            Object::Array(vec![Object::Null, 0.into()]),
            Object::Name(b"None".to_vec()),
        ] {
            let (mut doc, page) = document();
            let im = image(&mut doc, "DeviceGray".into(), (1, 1), 8, &[0]);
            image_dict(&mut doc, im).set("Mask", key);
            let actual = pdf(doc, page, resources(im), b"100 0 0 100 0 0 cm /Im Do");
            assert!(matches!(actual.render(0), Err(FocrError::InputDecode(_))));
            assert!(matches!(
                actual.render_scan(0),
                Err(FocrError::InputDecode(_))
            ));
        }
        for filter in ["DCTDecode", "JPXDecode", "CCITTFaxDecode"] {
            let (mut doc, page) = document();
            let im = image(&mut doc, "DeviceGray".into(), (1, 1), 8, &[0]);
            image_dict(&mut doc, im).set("Mask", vec![0.into(), 0.into()]);
            image_dict(&mut doc, im).set("Filter", filter);
            let actual = pdf(doc, page, resources(im), b"100 0 0 100 0 0 cm /Im Do");
            let error = actual.render_scan(0).unwrap_err().to_string();
            assert!(
                error.contains("colour-key Mask") && error.contains(filter),
                "{error}"
            );
        }
        let (mut doc, page) = document();
        let im = image(&mut doc, "DeviceGray".into(), ((1 << 26) + 1, 1), 8, &[0]);
        image_dict(&mut doc, im).set("Mask", vec![0.into(), 0.into()]);
        let actual = pdf(doc, page, resources(im), b"100 0 0 100 0 0 cm /Im Do");
        let error = actual.render_scan(0).unwrap_err().to_string();
        assert!(error.contains("pixel limit"), "{error}");
    }

    #[test]
    fn explicit_masks_keep_fine_detail_over_a_one_pixel_base_image() {
        for background in ["", "0 0 1 rg 0 0 100 100 re f"] {
            let (mut doc, page) = document();
            let im = image(&mut doc, "DeviceRGB".into(), (1, 1), 8, &[255, 0, 0]);
            let mask = stencil(&mut doc, (6, 2), &[0b0101_0111, 0b1010_1011]);
            image_dict(&mut doc, im).set("Mask", mask);
            image_dict(&mut doc, im).set("SMask", Object::Null);
            let actual = pdf(
                doc,
                page,
                resources(im),
                format!("{background} q 60 0 0 40 20 30 cm /Im Do Q").as_bytes(),
            );
            let expected = flattened(
                format!(
                    "{background} 1 0 0 rg
                 20 50 10 20 re 40 50 10 20 re 60 50 10 20 re
                 30 30 10 20 re 50 30 10 20 re 70 30 10 20 re f"
                )
                .as_bytes(),
            );
            assert_same_page(&actual, &expected);
            // A standalone masked image still needs page painting: its sole
            // native colour pixel cannot represent the detailed stencil.
            let mut recognized = false;
            assert_eq!(
                actual
                    .extract_text_or_ocr(0, |raster| {
                        recognized = true;
                        assert_eq!(
                            raster.into_rgb8(),
                            expected.render_for_ocr(0).unwrap().into_rgb8()
                        );
                        Ok("mask detail".to_owned())
                    })
                    .unwrap(),
                "mask detail"
            );
            assert!(recognized);
            let scan = actual.render_scan(0).unwrap().unwrap().into_rgb8();
            assert_eq!(scan.dimensions(), (1, 1));
            assert_eq!(scan[(0, 0)].0, [255, 0, 0]);
        }
    }

    #[test]
    fn explicit_mask_polarity_and_absent_bit_depth_preserve_native_scan_pixels() {
        for reverse in [false, true] {
            let (mut doc, page) = document();
            let im = image(
                &mut doc,
                "DeviceRGB".into(),
                (2, 1),
                8,
                &[255, 0, 0, 0, 255, 0],
            );
            let mask = stencil(&mut doc, (4, 1), &[0b0101_1111]);
            let dict = image_dict(&mut doc, mask);
            dict.remove(b"BitsPerComponent");
            if reverse {
                dict.set("Decode", vec![1.into(), 0.into()]);
            }
            image_dict(&mut doc, im).set("Mask", mask);
            let actual = pdf(
                doc,
                page,
                resources(im),
                b"0 0 1 rg 0 0 100 100 re f q 60 0 0 20 20 40 cm /Im Do Q",
            );
            let expected = flattened(if reverse {
                b"0 0 1 rg 0 0 100 100 re f 1 0 0 rg 35 40 15 20 re f
                  0 1 0 rg 65 40 15 20 re f"
            } else {
                b"0 0 1 rg 0 0 100 100 re f 1 0 0 rg 20 40 15 20 re f
                  0 1 0 rg 50 40 15 20 re f"
            });
            assert_same_page(&actual, &expected);
            let scan = actual.render_scan(0).unwrap().unwrap().into_rgb8();
            assert_eq!(scan.dimensions(), (2, 1));
            let pixels = scan.pixels().map(|p| p.0).collect::<Vec<_>>();
            assert_eq!(
                pixels,
                if reverse {
                    [[255, 0, 0], [0, 255, 0]]
                } else {
                    [[255; 3]; 2]
                }
            );
        }
    }

    #[test]
    fn explicit_mask_interpolation_matches_a_stencil_through_alpha_and_blend_modes() {
        for blend in ["Normal", "Multiply", "Screen"] {
            let make = |explicit: bool| {
                let (mut doc, page) = document();
                let mask = stencil(&mut doc, (2, 1), &[0b0100_0000]);
                image_dict(&mut doc, mask).set("Interpolate", true);
                let im = if explicit {
                    let im = image(&mut doc, "DeviceRGB".into(), (1, 1), 8, &[255, 0, 0]);
                    image_dict(&mut doc, im).set("Mask", mask);
                    image_dict(&mut doc, im).set("Interpolate", false);
                    im
                } else {
                    mask
                };
                let mut res = resources(im);
                res.set(
                    "ExtGState",
                    dictionary! {
                        "Half" => dictionary! { "ca" => 0.5, "BM" => blend },
                    },
                );
                pdf(
                    doc,
                    page,
                    res,
                    b"0 0 1 rg 0 0 100 100 re f q /Half gs 1 0 0 rg
                      60 0 0 20 20 40 cm /Im Do Q",
                )
            };
            let actual = make(true);
            assert_same_page(&actual, &make(false));
            if blend == "Normal" {
                let raster = actual.render(0).unwrap().into_rgb8();
                assert_eq!(raster[(25, 50)].0, [128, 0, 128]);
                assert_eq!(raster[(75, 50)].0, [0, 0, 255]);
            }
        }
    }

    #[test]
    fn explicit_masks_follow_form_scope_crop_reflection_rotation_and_shear() {
        for placement in [
            "60 0 0 40 20 30",
            "-60 0 0 40 80 30",
            "0 60 -40 0 70 20",
            "60 10 10 40 15 20",
        ] {
            let make = |masked: bool| {
                let (mut doc, page) = document();
                let (res, content) = if masked {
                    let mask = stencil(&mut doc, (4, 1), &[0b0101_0000]);
                    let im = image(&mut doc, "SourceColor".into(), (1, 1), 8, &[255, 0, 0]);
                    image_dict(&mut doc, im).set("Mask", mask);
                    let mut res = resources(im);
                    res.set("ColorSpace", dictionary! { "SourceColor" => "DeviceRGB" });
                    (res, b"/Im Do".to_vec())
                } else {
                    (
                        dictionary! {},
                        b"1 0 0 rg 0 0 0.25 1 re 0.5 0 0.25 1 re f".to_vec(),
                    )
                };
                let form = doc.add_object(Stream::new(dictionary! {
                    "Type" => "XObject", "Subtype" => "Form",
                    "BBox" => vec![Object::Real(0.125), 0.into(), Object::Real(0.875), 1.into()],
                    "Resources" => res,
                }, content));
                let page_dict = doc.get_dictionary_mut(page).unwrap();
                page_dict.set("CropBox", vec![10.into(), 10.into(), 90.into(), 90.into()]);
                page_dict.set("Rotate", 90);
                pdf(
                    doc,
                    page,
                    dictionary! { "XObject" => dictionary! { "Fm" => form } },
                    format!("0 0 1 rg 0 0 100 100 re f q {placement} cm /Fm Do Q").as_bytes(),
                )
            };
            assert_same_page(&make(true), &make(false));
        }
    }

    #[test]
    fn explicit_masks_reuse_lossless_and_ccitt_stencil_codecs_on_jpeg_images() {
        use image::{Rgb, RgbImage, codecs::jpeg::JpegEncoder};

        let rgb = RgbImage::from_pixel(1, 1, Rgb([240, 30, 20]));
        let mut jpeg = Vec::new();
        JpegEncoder::new_with_quality(&mut jpeg, 100)
            .encode_image(&rgb)
            .unwrap();
        let masks = Document::load_mem(include_bytes!("fixtures/image_stencils.pdf")).unwrap();
        for id in [(6, 0), (7, 0), (14, 0), (15, 0)] {
            let make = |masked: bool| {
                let (mut doc, page) = document();
                let im = image(&mut doc, "DeviceRGB".into(), (1, 1), 8, &jpeg);
                image_dict(&mut doc, im).set("Filter", "DCTDecode");
                let res = resources(im);
                let content = if masked {
                    let mask = doc.add_object(masks.get_object(id).unwrap().clone());
                    image_dict(&mut doc, im).set("Mask", mask);
                    b"0 0 1 rg 0 0 100 100 re f q 60 0 0 40 20 30 cm /Im Do Q".as_slice()
                } else {
                    // An ordinary JPEG painted through equivalent path clips.
                    if id == (7, 0) {
                        b"0 0 1 rg 0 0 100 100 re f q
                          40 50 20 20 re 20 30 20 20 re 60 30 20 20 re W n
                          60 0 0 40 20 30 cm /Im Do Q"
                            .as_slice()
                    } else {
                        b"0 0 1 rg 0 0 100 100 re f q
                          20 50 20 20 re 60 50 20 20 re 40 30 20 20 re W n
                          60 0 0 40 20 30 cm /Im Do Q"
                            .as_slice()
                    }
                };
                pdf(doc, page, res, content)
            };
            assert_same_page(&make(true), &make(false));
        }
    }

    #[test]
    fn soft_masks_override_invalid_explicit_streams_without_decoding_them() {
        let (mut doc, page) = document();
        let im = image(
            &mut doc,
            "DeviceRGB".into(),
            (2, 1),
            8,
            &[255, 0, 0, 255, 0, 0],
        );
        let soft = image(&mut doc, "DeviceGray".into(), (2, 1), 8, &[0, 255]);
        let invalid = stencil(&mut doc, (i64::MAX, i64::MAX), &[]);
        image_dict(&mut doc, invalid).set("Mask", invalid);
        image_dict(&mut doc, im).set("Mask", invalid);
        image_dict(&mut doc, im).set("SMask", soft);
        let actual = pdf(
            doc,
            page,
            resources(im),
            b"0 0 1 rg 0 0 100 100 re f q 40 0 0 20 30 40 cm /Im Do Q",
        );
        assert_same_page(
            &actual,
            &flattened(b"0 0 1 rg 0 0 100 100 re f 1 0 0 rg 50 40 20 20 re f"),
        );
        let scan = actual.render_scan(0).unwrap().unwrap().into_rgb8();
        assert_eq!(
            scan.pixels().map(|p| p.0).collect::<Vec<_>>(),
            [[255; 3], [255, 0, 0]]
        );
    }

    #[test]
    fn malformed_recursive_and_oversized_explicit_masks_refuse_before_rendering() {
        for fault in [
            "flag",
            "kind",
            "color",
            "bits",
            "decode",
            "mask",
            "soft",
            "embedded",
            "matte",
            "optional",
            "alternate",
            "opi",
            "interpolate",
            "empty",
            "budget",
            "truncated",
            "missing",
            "base_stencil",
        ] {
            let (mut doc, page) = document();
            let im = image(&mut doc, "DeviceRGB".into(), (1, 1), 8, &[255, 0, 0]);
            let mask = stencil(&mut doc, (3, 1), &[0]);
            let dict = image_dict(&mut doc, mask);
            match fault {
                "flag" => dict.set("ImageMask", false),
                "kind" => dict.set("Subtype", "Form"),
                "color" => dict.set("ColorSpace", "DeviceGray"),
                "bits" => dict.set("BitsPerComponent", 8),
                "decode" => dict.set("Decode", vec![0.into(), 2.into()]),
                "mask" => dict.set("Mask", mask),
                "soft" => dict.set("SMask", mask),
                "embedded" => dict.set("SMaskInData", 0),
                "matte" => dict.set("Matte", vec![0.into()]),
                "optional" => dict.set("OC", dictionary! {}),
                "alternate" => dict.set("Alternates", Vec::<Object>::new()),
                "opi" => dict.set("OPI", dictionary! {}),
                "interpolate" => dict.set("Interpolate", "true"),
                "empty" => dict.set("Width", 0),
                "budget" => dict.set("Width", 1 << 26),
                "truncated" => dict.set("Width", 9),
                "missing" | "base_stencil" => {}
                _ => unreachable!(),
            }
            let target = if fault == "missing" {
                doc.new_object_id()
            } else {
                mask
            };
            image_dict(&mut doc, im).set("Mask", target);
            if fault == "base_stencil" {
                image_dict(&mut doc, im).set("ImageMask", true);
            }
            let actual = pdf(doc, page, resources(im), b"100 0 0 100 0 0 cm /Im Do");
            assert!(
                matches!(actual.render(0), Err(FocrError::InputDecode(_))),
                "{fault}"
            );
            assert!(
                matches!(actual.render_scan(0), Err(FocrError::InputDecode(_))),
                "{fault}"
            );
        }
        for null_soft_mask in [false, true] {
            let (mut doc, page) = document();
            let im = image(&mut doc, "DeviceRGB".into(), (1, 1), 8, &[]);
            let mask = stencil(&mut doc, (1, 1), &[0]);
            let dict = image_dict(&mut doc, im);
            dict.set("Mask", mask);
            dict.set("Filter", "JPXDecode");
            if null_soft_mask {
                dict.set("SMask", Object::Null);
            }
            let actual = pdf(doc, page, resources(im), b"100 0 0 100 0 0 cm /Im Do");
            for error in [
                actual.render(0).unwrap_err(),
                actual.render_scan(0).unwrap_err(),
            ] {
                assert!(
                    error
                        .to_string()
                        .contains("explicit JPX image masking is unsupported"),
                    "{error}"
                );
            }
        }
    }
}

mod shadings {
    use super::*;
    use lopdf::{Dictionary, Document, Object, ObjectId, Stream, dictionary};

    fn document() -> (Document, ObjectId) {
        let doc = Document::load_mem(MIXED).unwrap();
        let page = doc.get_pages()[&1];
        (doc, page)
    }

    fn values(values: &[f32]) -> Vec<Object> {
        values.iter().copied().map(Object::Real).collect()
    }

    fn exponential(start: &[f32], end: &[f32]) -> Object {
        dictionary! {
            "FunctionType" => 2, "Domain" => values(&[0.0, 1.0]),
            "C0" => values(start), "C1" => values(end), "N" => 1,
        }
        .into()
    }

    fn axial(space: &str, coords: [f32; 4], function: Object) -> Dictionary {
        dictionary! {
            "ShadingType" => 2, "ColorSpace" => Object::Name(space.as_bytes().to_vec()),
            "Coords" => values(&coords), "Function" => function,
            "Extend" => vec![true.into(), true.into()],
        }
    }

    fn ramp(doc: &mut Document, samples: &[u8]) -> ObjectId {
        doc.add_object(Stream::new(
            dictionary! {
                "Type" => "XObject", "Subtype" => "Image", "Width" => 2, "Height" => 1,
                "BitsPerComponent" => 8, "ColorSpace" => "DeviceRGB", "Interpolate" => true,
            },
            samples.to_vec(),
        ))
    }

    fn pdf(mut doc: Document, page: ObjectId, resources: Dictionary, content: &[u8]) -> PdfPages {
        let contents = doc.add_object(Stream::new(dictionary! {}, content.to_vec()));
        let page = doc.get_dictionary_mut(page).unwrap();
        page.set("Contents", contents);
        page.set("Resources", resources);
        let mut bytes = Vec::new();
        doc.save_to(&mut bytes).unwrap();
        PdfPages::from_bytes(&bytes).unwrap()
    }

    fn flat(content: &[u8]) -> PdfPages {
        let (doc, page) = document();
        pdf(doc, page, dictionary! {}, content)
    }

    fn same_page(actual: &PdfPages, expected: &PdfPages, tolerance: u8) {
        for (name, actual, expected) in [
            (
                "preview",
                actual.render(0).unwrap(),
                expected.render(0).unwrap(),
            ),
            (
                "OCR",
                actual.render_for_ocr(0).unwrap(),
                expected.render_for_ocr(0).unwrap(),
            ),
        ] {
            let (actual, expected) = (actual.into_rgb8(), expected.into_rgb8());
            assert_eq!(actual.dimensions(), expected.dimensions(), "{name}");
            let difference = actual
                .enumerate_pixels()
                .zip(expected.pixels())
                .find(|((_, _, a), b)| a.0.iter().zip(b.0).any(|(a, b)| a.abs_diff(b) > tolerance));
            assert!(
                difference.is_none(),
                "{name}: first differing pixel {difference:?}"
            );
        }
    }

    #[test]
    fn axial_rgb_ramps_match_interpolated_images_with_clip_alpha_and_blending() {
        for mode in ["Normal", "Multiply", "Screen"] {
            let build = |gradient| {
                let (mut doc, page) = document();
                let image = ramp(&mut doc, &[255, 0, 0, 0, 0, 255]);
                // A two-pixel image places its sample centres at x=25 and 75.
                let shading = axial(
                    "DeviceRGB",
                    [25.0, 0.0, 75.0, 0.0],
                    exponential(&[1.0, 0.0, 0.0], &[0.0, 0.0, 1.0]),
                );
                let resource = dictionary! {
                    "Shading" => dictionary! { "Shade" => shading },
                    "XObject" => dictionary! { "Ramp" => image },
                    "ExtGState" => dictionary! { "Half" => dictionary! {
                        "ca" => 0.5, "BM" => Object::Name(mode.as_bytes().to_vec()),
                    } },
                };
                let paint = if gradient {
                    "/Shade sh"
                } else {
                    "100 0 0 100 0 0 cm /Ramp Do"
                };
                pdf(
                    doc,
                    page,
                    resource,
                    format!(
                        "0 1 0 rg 0 0 100 100 re f q 5 10 90 80 re W n /Half gs {paint} Q \
                     0 g 10 12 2 15 re 18 12 2 15 re 12 18 6 2 re f"
                    )
                    .as_bytes(),
                )
            };
            // Images quantize their interpolated source before composition;
            // the shading evaluates continuous colours. Allow that one LSB.
            same_page(&build(true), &build(false), 1);
        }
    }

    #[test]
    fn axial_domain_extend_and_bbox_preserve_unpainted_background_and_current_colour() {
        let build = |bbox| {
            let (doc, page) = document();
            let mut shading = axial(
                "DeviceGray",
                [20.0, 0.0, 80.0, 0.0],
                exponential(&[0.0], &[1.0]),
            );
            shading.set("Domain", values(&[1.0, 0.0]));
            shading.set("Extend", vec![true.into(), false.into()]);
            shading.set("Background", values(&[0.0]));
            shading.set("AntiAlias", true);
            if bbox {
                shading.set("BBox", values(&[10.0, 20.0, 90.0, 80.0]));
            }
            let clip = if bbox { "" } else { "10 20 80 60 re W n" };
            pdf(
                doc,
                page,
                dictionary! { "Shading" => dictionary! { "Shade" => shading } },
                format!("0 1 0 rg 0 0 100 100 re f 1 0 1 rg q {clip} /Shade sh Q 0 0 5 5 re f")
                    .as_bytes(),
            )
        };
        let actual = build(true);
        same_page(&actual, &build(false), 0);
        let raster = actual.render(0).unwrap().into_rgb8();
        assert_eq!(raster[(15, 50)].0, [255, 255, 255]);
        assert_eq!(raster[(35, 50)].0, [189, 189, 189]);
        for point in [(5, 50), (85, 50), (50, 10)] {
            assert_eq!(raster[point].0, [0, 255, 0], "{point:?}");
        }
        assert_eq!(raster[(2, 97)].0, [255, 0, 255]);
    }

    #[test]
    fn device_function_arrays_and_stitched_stops_match_flat_vector_colours() {
        for (space, components, content) in [
            ("DeviceGray", vec![0.25], ".25 g 0 0 100 100 re f"),
            (
                "DeviceRGB",
                vec![1.0, 0.25, 0.0],
                "1 .25 0 rg 0 0 100 100 re f",
            ),
            (
                "DeviceCMYK",
                vec![1.0, 0.0, 0.25, 0.0],
                "1 0 .25 0 k 0 0 100 100 re f",
            ),
        ] {
            let functions = components
                .iter()
                .map(|&value| exponential(&[value], &[value]))
                .collect();
            let (doc, page) = document();
            let shade = axial("CS0", [0.0, 0.0, 100.0, 0.0], Object::Array(functions));
            let actual = pdf(
                doc,
                page,
                dictionary! {
                    "ColorSpace" => dictionary! { "CS0" => Object::Name(space.as_bytes().to_vec()) },
                    "Shading" => dictionary! { "Shade" => shade },
                },
                b"/Shade sh",
            );
            same_page(&actual, &flat(content.as_bytes()), 0);
        }
        let stitched = dictionary! {
            "FunctionType" => 3, "Domain" => values(&[0.0, 1.0]),
            "Functions" => vec![exponential(&[1.0, 0.0, 0.0], &[1.0, 0.0, 0.0]),
                               exponential(&[0.0, 0.0, 1.0], &[0.0, 0.0, 1.0])],
            "Bounds" => values(&[0.5]), "Encode" => values(&[1.0, 0.0, 0.0, 1.0]),
        };
        let (doc, page) = document();
        let actual = pdf(
            doc,
            page,
            dictionary! { "Shading" => dictionary! {
                "Shade" => axial("DeviceRGB", [0.0, 0.0, 100.0, 0.0], stitched.into()),
            } },
            b"/Shade sh",
        );
        same_page(
            &actual,
            &flat(b"1 0 0 rg 0 0 50 100 re f 0 0 1 rg 50 0 50 100 re f"),
            0,
        );
    }

    #[test]
    fn independent_component_functions_apply_exponents_ranges_and_domains() {
        let mut red = exponential(&[0.0], &[1.0]);
        red.as_dict_mut().unwrap().set("N", 2);
        red.as_dict_mut()
            .unwrap()
            .set("Range", values(&[0.25, 0.75]));
        let (doc, page) = document();
        let shade = axial(
            "DeviceRGB",
            [0.0, 0.0, 100.0, 0.0],
            Object::Array(vec![
                red,
                exponential(&[1.0], &[0.0]),
                exponential(&[0.5], &[0.5]),
            ]),
        );
        let actual = pdf(
            doc,
            page,
            dictionary! { "Shading" => dictionary! { "Shade" => shade } },
            b"/Shade sh",
        );
        let raster = actual.render(0).unwrap().into_rgb8();
        assert_eq!(raster[(50, 50)].0, [65, 126, 128]);
        assert_eq!(raster[(95, 50)].0, [191, 11, 128]);
        assert_eq!(raster[(0, 50)].0, [64, 254, 128]);
    }

    fn shaded_form(doc: &mut Document, gradient: bool, start: [u8; 3], end: [u8; 3]) -> ObjectId {
        let image = ramp(doc, &[start[0], start[1], start[2], end[0], end[1], end[2]]);
        let shade = axial(
            "CS0",
            [0.25, 0.0, 0.75, 0.0],
            exponential(
                &start.map(|x| f32::from(x) / 255.0),
                &end.map(|x| f32::from(x) / 255.0),
            ),
        );
        doc.add_object(Stream::new(
            dictionary! {
                "Type" => "XObject", "Subtype" => "Form", "BBox" => values(&[0.0, 0.0, 1.0, 1.0]),
                "Resources" => dictionary! {
                    "ColorSpace" => dictionary! { "CS0" => "DeviceRGB" },
                    "Shading" => dictionary! { "Shade" => shade },
                    "XObject" => dictionary! { "Ramp" => image },
                },
            },
            if gradient {
                b"/Shade sh".to_vec()
            } else {
                b"/Ramp Do".to_vec()
            },
        ))
    }

    #[test]
    fn shading_resources_stay_local_to_nested_forms_groups_and_annotation_appearances() {
        let build = |gradient| {
            let (mut doc, page) = document();
            let inner = shaded_form(&mut doc, gradient, [255, 0, 0], [255, 255, 255]);
            let outer = doc.add_object(Stream::new(
                dictionary! {
                    "Subtype" => "Form", "BBox" => values(&[0.0, 0.0, 1.0, 1.0]),
                    "Group" => dictionary! { "S" => "Transparency", "I" => true },
                    "Resources" => dictionary! { "XObject" => dictionary! { "Nested" => inner } },
                },
                b"/Nested Do".to_vec(),
            ));
            let second = shaded_form(&mut doc, gradient, [0, 0, 255], [255, 255, 255]);
            let appearance = shaded_form(&mut doc, gradient, [0, 255, 0], [255, 255, 255]);
            doc.get_object_mut(appearance)
                .unwrap()
                .as_stream_mut()
                .unwrap()
                .dict
                .set("Matrix", values(&[0.0, 1.0, -1.0, 0.0, 1.0, 0.0]));
            let annotation = doc.add_object(dictionary! {
                "Subtype" => "Stamp", "Rect" => values(&[65.0, 65.0, 90.0, 85.0]),
                "AP" => dictionary! { "N" => appearance },
            });
            let page_dict = doc.get_dictionary_mut(page).unwrap();
            page_dict.set("Annots", vec![annotation.into()]);
            page_dict.set("CropBox", values(&[5.0, 5.0, 95.0, 95.0]));
            page_dict.set("Rotate", 90);
            let resources = dictionary! {
                "ColorSpace" => dictionary! { "CS0" => "DeviceGray" },
                "Shading" => dictionary! { "Shade" => axial("CS0", [0.0, 0.0, 100.0, 0.0], exponential(&[0.8], &[0.8])) },
                "XObject" => dictionary! { "One" => outer, "Two" => second },
                "ExtGState" => dictionary! { "Faded" => dictionary! { "ca" => 0.75 } },
            };
            let background = if gradient {
                "/Shade sh"
            } else {
                ".8 g 0 0 100 100 re f"
            };
            pdf(
                doc,
                page,
                resources,
                format!(
                    "{background} q 5 5 m 95 10 l 90 90 l 10 95 l h W n \
                 q /Faded gs 35 8 -5 30 10.13 10.29 cm /One Do Q \
                 q -30 -6 5 32 85.13 30.29 cm /Two Do Q Q"
                )
                .as_bytes(),
            )
        };
        same_page(&build(true), &build(false), 1);
    }

    #[test]
    fn gradients_join_scans_and_outlined_text_in_the_complete_ocr_page() {
        let (mut doc, page) = document();
        let image = ramp(&mut doc, &[0, 0, 0, 255, 255, 255]);
        let actual = pdf(doc, page, dictionary! {
            "Shading" => dictionary! { "Shade" => axial("DeviceGray", [0.0, 0.0, 100.0, 0.0], exponential(&[0.2], &[0.8])) },
            "XObject" => dictionary! { "Photo" => image },
        }, b"/Shade sh q 20 0 0 20 60 40 cm /Photo Do Q 0 g 10 10 2 12 re 18 10 2 12 re 12 15 6 2 re f");
        assert!(actual.extract_text(0).unwrap().trim().is_empty());
        let expected = actual.render_for_ocr(0).unwrap().into_rgb8();
        let text = actual
            .extract_text_or_ocr(0, |raster| {
                let raster = raster.into_rgb8();
                assert_eq!(raster.dimensions(), (417, 417));
                assert_eq!(raster, expected);
                assert!(raster[(45, 350)][0] < 10, "outlined letter is missing");
                assert!(raster[(255, 220)][0] < 10, "scan is missing");
                assert!(
                    raster[(20, 20)][0] < raster[(390, 20)][0],
                    "gradient is missing"
                );
                Ok("gradient, scan and H".into())
            })
            .unwrap();
        assert_eq!(text, "gradient, scan and H");
        let scan = actual.render_scan(0).unwrap().unwrap();
        assert_eq!((scan.width(), scan.height()), (2, 1));
    }

    #[test]
    fn malformed_and_unsupported_shadings_refuse_without_silently_dropping_paint() {
        for fault in [
            "mesh",
            "coords",
            "axis",
            "extend",
            "space",
            "domain",
            "functions",
            "calculator",
            "defaults",
        ] {
            let (doc, page) = document();
            let mut shade = axial(
                "DeviceGray",
                [0.0, 0.0, 100.0, 0.0],
                exponential(&[0.0], &[1.0]),
            );
            match fault {
                "mesh" => shade.set("ShadingType", 4),
                "coords" => shade.set("Coords", values(&[0.0, 1.0])),
                "axis" => shade.set("Coords", values(&[0.0, 0.0, 0.0, 0.0])),
                "extend" => shade.set("Extend", vec![true.into(), 1.into()]),
                "space" => shade.set("ColorSpace", "Pattern"),
                "domain" => shade.set("Domain", values(&[-1.0, 1.0])),
                "functions" => shade.set(
                    "Function",
                    vec![exponential(&[0.0], &[1.0]), exponential(&[0.0], &[1.0])],
                ),
                "calculator" => shade.set(
                    "Function",
                    dictionary! { "FunctionType" => 4, "Domain" => values(&[0.0, 1.0]) },
                ),
                "defaults" => {}
                _ => unreachable!(),
            }
            let mut resources = dictionary! { "Shading" => dictionary! { "Shade" => shade } };
            if fault == "defaults" {
                resources.set("ColorSpace", dictionary! { "DefaultGray" => "DeviceRGB" });
            }
            let actual = pdf(doc, page, resources, b"/Shade sh");
            assert!(
                matches!(actual.render(0), Err(FocrError::InputDecode(_))),
                "{fault}"
            );
            assert!(
                matches!(actual.render_for_ocr(0), Err(FocrError::InputDecode(_))),
                "{fault}"
            );
        }
        for content in [
            b"0 sh".as_slice(),
            b"/Missing sh",
            b"BT /Shade sh ET",
            b"0 0 m /Shade sh",
        ] {
            let (doc, page) = document();
            let actual = pdf(
                doc,
                page,
                dictionary! { "Shading" => dictionary! {
                    "Shade" => axial("DeviceGray", [0.0, 0.0, 100.0, 0.0], exponential(&[0.0], &[1.0])),
                } },
                content,
            );
            assert!(actual.render(0).is_err(), "{content:?}");
        }
        // Resource dictionaries may contain unused unsupported shading kinds.
        let (doc, page) = document();
        let unused = pdf(
            doc,
            page,
            dictionary! { "Shading" => dictionary! {
                "NeverUsed" => dictionary! { "ShadingType" => 7 },
            } },
            b"0 g 10 10 20 20 re f",
        );
        same_page(&unused, &flat(b"0 g 10 10 20 20 re f"), 0);
    }
}
