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
