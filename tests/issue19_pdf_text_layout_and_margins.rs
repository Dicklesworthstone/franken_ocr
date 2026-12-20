#![forbid(unsafe_code)]

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use franken_ocr::error::FocrResult;
use franken_ocr::native_engine::decoder_qwen2::refine_topk_f32_with_margin;
use franken_ocr::native_engine::postprocess::parse_layout;
use franken_ocr::native_engine::{
    LayoutSpan, RawTokenMarginAccumulator, RawTokenMarginSummary, RecognizedDocument,
    grid_999_to_norm_1000, normalize_box_1000, raw_top1_top2_margin_milli,
};
use franken_ocr::pdf::{PDF_TEXT_LAYER_SCHEMA_V1, PdfPages};
use franken_ocr::resident::{PROTOCOL, ResidentWorkerBackend, encode_base64};
use image::{DynamicImage, ImageBuffer, ImageFormat, Rgb};
use lopdf::{Document, Object, Stream, StringFormat, dictionary};
use serde_json::json;

#[cfg(unix)]
use franken_ocr::resident::{
    serve_unix_socket_with_backend, try_recognize_regions_batch_unix, try_recognize_unix,
};

static NEXT_SEQ: AtomicU64 = AtomicU64::new(0);

fn unique_tmp_path(tag: &str, ext: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let seq = NEXT_SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "focr-i19-{tag}-{}-{seq}-{}.{ext}",
        std::process::id(),
        nanos % 1_000_000_000
    ))
}

fn save_pdf_bytes(doc: &mut Document) -> Vec<u8> {
    let mut out = Vec::new();
    doc.save_to(&mut out).expect("serialize lopdf document");
    out
}

/// Build a valid born-digital PDF containing:
/// - `/F1`: Type1 Helvetica with `WinAnsiEncoding` (`Tj`, `TJ` kerning, `Td`, `Tm`, `cm`)
/// - `/F2`: Type0 `Identity-H` with a complete embedded `ToUnicode` CMap (`€950`)
/// - `/F3`: Type1 Helvetica with `MacRomanEncoding` (byte `0x8E` -> `é`)
fn build_clean_born_digital_pdf(rotate: Option<i64>) -> Vec<u8> {
    let mut doc = Document::with_version("1.5");
    let pages_id = doc.new_object_id();

    let f1_id = doc.add_object(dictionary! {
        "Type" => "Font",
        "Subtype" => "Type1",
        "BaseFont" => "Helvetica",
        "Encoding" => "WinAnsiEncoding",
    });

    let cmap_bytes = b"/CIDInit /ProcSet findresource begin\n\
12 dict begin\n\
begincmap\n\
/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n\
/CMapName /Adobe-Identity-UCS def\n\
/CMapType 2 def\n\
1 begincodespacerange\n\
<0000> <FFFF>\n\
endcodespacerange\n\
4 beginbfchar\n\
<0001> <20AC>\n\
<0002> <0039>\n\
<0003> <0035>\n\
<0004> <0030>\n\
endbfchar\n\
endcmap\n\
CMapName currentdict /CMap defineresource pop\n\
end\n\
end\n"
        .to_vec();
    let cmap_id = doc.add_object(Stream::new(dictionary! {}, cmap_bytes));
    let cid_font_id = doc.add_object(dictionary! {
        "Type" => "Font",
        "Subtype" => "CIDFontType2",
        "BaseFont" => "SyntheticUnicode",
        "CIDSystemInfo" => dictionary! {
            "Registry" => Object::String(b"Adobe".to_vec(), StringFormat::Literal),
            "Ordering" => Object::String(b"Identity".to_vec(), StringFormat::Literal),
            "Supplement" => 0,
        },
        "DW" => 600,
    });
    let f2_id = doc.add_object(dictionary! {
        "Type" => "Font",
        "Subtype" => "Type0",
        "BaseFont" => "SyntheticUnicode",
        "Encoding" => "Identity-H",
        "DescendantFonts" => vec![cid_font_id.into()],
        "ToUnicode" => cmap_id,
    });

    let f3_id = doc.add_object(dictionary! {
        "Type" => "Font",
        "Subtype" => "Type1",
        "BaseFont" => "Helvetica",
        "Encoding" => "MacRomanEncoding",
    });

    let mut content_bytes = Vec::new();
    // Line 1 near top of 600x800 page (y=720 -> top-left norm y ~= 100) using WinAnsi + TJ kerning.
    content_bytes.extend_from_slice(
        b"q 1 0 0 1 0 0 cm BT /F1 14 Tf 60 720 Td [(Inv) -10 (oice) -240 (#42)] TJ ET Q\n",
    );
    // Line 2 middle of page (y=400 -> norm y ~= 500) using Type0 ToUnicode CMap ("€950").
    content_bytes.extend_from_slice(b"BT /F2 12 Tf 1 0 0 1 60 400 Tm <0001000200030004> Tj ET\n");
    // Line 3 lower on page (y=120 -> norm y ~= 850) using MacRomanEncoding ("Caf\x8e" -> "Café").
    content_bytes.extend_from_slice(b"BT /F3 12 Tf 60 120 Td (Caf");
    content_bytes.push(0x8E);
    content_bytes.extend_from_slice(b") Tj ET\n");

    let content_id = doc.add_object(Stream::new(dictionary! {}, content_bytes));
    let resources = dictionary! {
        "Font" => dictionary! {
            "F1" => f1_id,
            "F2" => f2_id,
            "F3" => f3_id,
        },
    };
    let mut page_dict = dictionary! {
        "Type" => "Page",
        "Parent" => pages_id,
        "MediaBox" => vec![0.into(), 0.into(), 600.into(), 800.into()],
        "Resources" => resources,
        "Contents" => content_id,
    };
    if let Some(rot) = rotate {
        page_dict.set("Rotate", rot);
    }
    let page_id = doc.add_object(page_dict);
    let pages_dict = dictionary! {
        "Type" => "Pages",
        "Kids" => vec![page_id.into()],
        "Count" => 1,
    };
    doc.objects.insert(pages_id, Object::Dictionary(pages_dict));
    let catalog_id = doc.add_object(dictionary! {
        "Type" => "Catalog",
        "Pages" => pages_id,
    });
    doc.trailer.set("Root", catalog_id);
    save_pdf_bytes(&mut doc)
}

/// Build a valid PDF with unmapped glyphs in both a partial ToUnicode CMap and a
/// WinAnsi + Differences `/.notdef` slot.
fn build_unmapped_glyph_pdf() -> Vec<u8> {
    let mut doc = Document::with_version("1.5");
    let pages_id = doc.new_object_id();

    let cmap_bytes = b"/CIDInit /ProcSet findresource begin\n\
12 dict begin\n\
begincmap\n\
1 begincodespacerange\n\
<0000> <FFFF>\n\
endcodespacerange\n\
2 beginbfchar\n\
<0001> <0041>\n\
<0002> <0042>\n\
endbfchar\n\
endcmap\n\
end\n\
end\n"
        .to_vec();
    let cmap_id = doc.add_object(Stream::new(dictionary! {}, cmap_bytes));
    let cid_font_id = doc.add_object(dictionary! {
        "Type" => "Font",
        "Subtype" => "CIDFontType2",
        "BaseFont" => "PartialMap",
        "CIDSystemInfo" => dictionary! {
            "Registry" => Object::String(b"Adobe".to_vec(), StringFormat::Literal),
            "Ordering" => Object::String(b"Identity".to_vec(), StringFormat::Literal),
            "Supplement" => 0,
        },
        "DW" => 600,
    });
    let f_type0 = doc.add_object(dictionary! {
        "Type" => "Font",
        "Subtype" => "Type0",
        "BaseFont" => "PartialMap",
        "Encoding" => "Identity-H",
        "DescendantFonts" => vec![cid_font_id.into()],
        "ToUnicode" => cmap_id,
    });
    let f_notdef = doc.add_object(dictionary! {
        "Type" => "Font",
        "Subtype" => "Type1",
        "BaseFont" => "Helvetica",
        "Encoding" => dictionary! {
            "Type" => "Encoding",
            "BaseEncoding" => "WinAnsiEncoding",
            "Differences" => vec![128.into(), Object::Name(b".notdef".to_vec())],
        },
    });

    // Type0 shows <0001> ('A'), <0099> (unmapped!), <0002> ('B'); WinAnsi shows byte 0x80 (.notdef).
    let mut content_bytes = b"BT /F1 12 Tf 50 700 Td <000100990002> Tj ET\n".to_vec();
    content_bytes.extend_from_slice(b"BT /F2 12 Tf 50 650 Td (");
    content_bytes.push(0x80);
    content_bytes.extend_from_slice(b") Tj ET\n");
    let content_id = doc.add_object(Stream::new(dictionary! {}, content_bytes));
    let page_id = doc.add_object(dictionary! {
        "Type" => "Page",
        "Parent" => pages_id,
        "MediaBox" => vec![0.into(), 0.into(), 600.into(), 800.into()],
        "Resources" => dictionary! {
            "Font" => dictionary! {
                "F1" => f_type0,
                "F2" => f_notdef,
            },
        },
        "Contents" => content_id,
    });
    doc.objects.insert(
        pages_id,
        Object::Dictionary(dictionary! {
            "Type" => "Pages",
            "Kids" => vec![page_id.into()],
            "Count" => 1,
        }),
    );
    let catalog_id = doc.add_object(dictionary! {
        "Type" => "Catalog",
        "Pages" => pages_id,
    });
    doc.trailer.set("Root", catalog_id);
    save_pdf_bytes(&mut doc)
}

/// Build a valid PDF with both clean text AND a painted raster Image XObject.
fn build_image_xobject_pdf() -> Vec<u8> {
    let mut doc = Document::with_version("1.5");
    let pages_id = doc.new_object_id();

    let f1_id = doc.add_object(dictionary! {
        "Type" => "Font",
        "Subtype" => "Type1",
        "BaseFont" => "Helvetica",
        "Encoding" => "WinAnsiEncoding",
    });
    let im1_id = doc.add_object(Stream::new(
        dictionary! {
            "Type" => "XObject",
            "Subtype" => "Image",
            "Width" => 2,
            "Height" => 2,
            "ColorSpace" => "DeviceGray",
            "BitsPerComponent" => 8,
        },
        vec![0xFF, 0x00, 0x00, 0xFF],
    ));

    let content_bytes =
        b"BT /F1 12 Tf 50 700 Td (Scanned signature below) Tj ET\nq 100 0 0 40 50 500 cm /Im1 Do Q\n"
            .to_vec();
    let content_id = doc.add_object(Stream::new(dictionary! {}, content_bytes));
    let page_id = doc.add_object(dictionary! {
        "Type" => "Page",
        "Parent" => pages_id,
        "MediaBox" => vec![0.into(), 0.into(), 600.into(), 800.into()],
        "Resources" => dictionary! {
            "Font" => dictionary! { "F1" => f1_id },
            "XObject" => dictionary! { "Im1" => im1_id },
        },
        "Contents" => content_id,
    });
    doc.objects.insert(
        pages_id,
        Object::Dictionary(dictionary! {
            "Type" => "Pages",
            "Kids" => vec![page_id.into()],
            "Count" => 1,
        }),
    );
    let catalog_id = doc.add_object(dictionary! {
        "Type" => "Catalog",
        "Pages" => pages_id,
    });
    doc.trailer.set("Root", catalog_id);
    save_pdf_bytes(&mut doc)
}

#[test]
fn pdf_text_layer_extracts_clean_born_digital_tounicode_winansi_macroman_and_rotation() {
    let bytes = build_clean_born_digital_pdf(None);
    let pdf = PdfPages::from_bytes(&bytes).expect("parse clean born-digital PDF");
    let page = pdf.extract_text_layer(0).expect("extract text layer");

    assert_eq!(page.schema_version, PDF_TEXT_LAYER_SCHEMA_V1);
    assert_eq!(page.page, 1);
    assert_eq!(page.unmapped_glyph_count, 0);
    assert_eq!(page.image_xobject_count, 0);
    assert!(!page.requires_visual_ocr);
    assert!(page.fallback_reasons.is_empty());
    assert_eq!(page.spans.len(), 3);
    assert_eq!(page.spans[0].text, "Invoice #42");
    assert_eq!(page.spans[1].text, "€950");
    assert_eq!(page.spans[2].text, "Café");
    assert!(page.text.contains("Invoice #42"));
    assert!(page.text.contains("€950"));
    assert!(page.text.contains("Café"));

    for span in &page.spans {
        let [x0, y0, x1, y1] = span.bbox_norm_1000;
        assert!(x0 <= x1 && x1 <= 1000, "x out of 0..=1000: {span:?}");
        assert!(y0 <= y1 && y1 <= 1000, "y out of 0..=1000: {span:?}");
        assert_eq!(span.unmapped_glyph_count, 0);
    }
    // Top-left upright ordering: y(Invoice #42) < y(€950) < y(Café).
    assert!(page.spans[0].bbox_norm_1000[1] < page.spans[1].bbox_norm_1000[1]);
    assert!(page.spans[1].bbox_norm_1000[1] < page.spans[2].bbox_norm_1000[1]);

    // Verify /Rotate 90 transforms coordinates into post-rotation upright 0..=1000.
    let rot_bytes = build_clean_born_digital_pdf(Some(90));
    let rot_pdf = PdfPages::from_bytes(&rot_bytes).expect("parse rotated PDF");
    let rot_page = rot_pdf
        .extract_text_layer(0)
        .expect("extract rotated text layer");
    assert!(!rot_page.requires_visual_ocr);
    assert_eq!(rot_page.spans.len(), 3);
    for span in &rot_page.spans {
        let [x0, y0, x1, y1] = span.bbox_norm_1000;
        assert!(x0 <= x1 && x1 <= 1000);
        assert!(y0 <= y1 && y1 <= 1000);
    }
    // Under 90° CW rotation, original top (y=720) rotates to the right (larger nx),
    // while original bottom (y=120) rotates to the left (smaller nx).
    assert!(rot_page.spans[0].bbox_norm_1000[0] > rot_page.spans[2].bbox_norm_1000[0]);
}

#[test]
fn pdf_text_layer_fail_closed_on_unmapped_glyphs_and_raster_image_xobjects() {
    // 1. Unmapped glyphs must be counted accurately and NEVER guessed.
    let unmapped_bytes = build_unmapped_glyph_pdf();
    let unmapped_pdf = PdfPages::from_bytes(&unmapped_bytes).expect("parse unmapped PDF");
    let page = unmapped_pdf
        .extract_text_layer(0)
        .expect("extract text layer with unmapped glyphs");
    assert_eq!(page.unmapped_glyph_count, 2);
    assert_eq!(page.image_xobject_count, 0);
    assert!(page.requires_visual_ocr);
    assert!(page.fallback_reasons.iter().any(|r| r == "unmapped_glyphs"));
    assert_eq!(page.text, "AB");

    // 2. Raster Image XObject must be flagged explicitly as requiring visual OCR.
    let img_bytes = build_image_xobject_pdf();
    let img_pdf = PdfPages::from_bytes(&img_bytes).expect("parse image-XObject PDF");
    let img_page = img_pdf
        .extract_text_layer(0)
        .expect("extract text layer with image XObject");
    assert_eq!(img_page.unmapped_glyph_count, 0);
    assert_eq!(img_page.image_xobject_count, 1);
    assert!(img_page.requires_visual_ocr);
    assert!(
        img_page
            .fallback_reasons
            .iter()
            .any(|r| r == "image_xobjects_present")
    );
}

#[test]
fn cli_pdf_text_layer_fast_path_and_fail_closed_json() {
    let bin = env!("CARGO_BIN_EXE_focr");
    let clean_pdf = unique_tmp_path("clean", "pdf");
    std::fs::write(&clean_pdf, build_clean_born_digital_pdf(None)).expect("write clean pdf");

    // `focr ocr --pdf-text-layer --json` succeeds on a clean born-digital PDF WITHOUT any model!
    let out = Command::new(bin)
        .args(["ocr", "--pdf-text-layer", "--json"])
        .arg(&clean_pdf)
        .output()
        .expect("run focr ocr --pdf-text-layer --json");
    assert!(
        out.status.success(),
        "focr ocr --pdf-text-layer failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let parsed: serde_json::Value =
        serde_json::from_slice(&out.stdout).expect("parse focr ocr --pdf-text-layer JSON");
    assert_eq!(parsed["source"], "pdf_text_layer");
    assert!(
        parsed["markdown"]
            .as_str()
            .unwrap_or("")
            .contains("Invoice #42")
    );
    assert_eq!(
        parsed["pages"][0]["pdf_text_layer"]["unmapped_glyph_count"],
        0
    );
    assert_eq!(
        parsed["pages"][0]["pdf_text_layer"]["image_xobject_count"],
        0
    );
    assert_eq!(
        parsed["pages"][0]["pdf_text_layer"]["requires_visual_ocr"],
        false
    );
    let first_norm = parsed["pages"][0]["layout"][0]["boxes_norm_1000"][0]
        .as_array()
        .expect("boxes_norm_1000 array");
    assert_eq!(first_norm.len(), 4);
    for coord in first_norm {
        let v = coord.as_u64().expect("u64 coord");
        assert!(v <= 1000);
    }

    // `focr pdf-text --pdf-text-layer` on an Image-XObject PDF reports fail-closed JSON.
    let img_pdf = unique_tmp_path("imgxobj", "pdf");
    std::fs::write(&img_pdf, build_image_xobject_pdf()).expect("write image xobj pdf");
    let img_out = Command::new(bin)
        .args(["pdf-text", "--pdf-text-layer"])
        .arg(&img_pdf)
        .output()
        .expect("run focr pdf-text --pdf-text-layer");
    assert!(
        img_out.status.success(),
        "focr pdf-text --pdf-text-layer failed: stderr={}",
        String::from_utf8_lossy(&img_out.stderr)
    );
    let img_json: serde_json::Value =
        serde_json::from_slice(&img_out.stdout).expect("parse pdf-text JSONL");
    assert_eq!(img_json["image_xobject_count"], 1);
    assert_eq!(img_json["requires_visual_ocr"], true);
}

#[test]
fn layout_span_emits_boxes_norm_1000_while_preserving_boxes_pixel_coords() {
    let raw = "<|ref|>title<|/ref|><|det|>[[0, 0, 999, 100]]<|/det|>\nHeader\n\
               <|ref|>text<|/ref|><|det|>[[100, 200, 900, 999]]<|/det|>\nBody paragraph";
    let spans = parse_layout(raw, 1600, 1200);
    assert_eq!(spans.len(), 2);

    // Existing pixel coordinates stay 100% unchanged: floor(c / 999 * dim).
    assert_eq!(spans[0].boxes, vec![[0, 0, 1600, 120]]);
    assert_eq!(spans[0].boxes_norm_1000, vec![[0, 0, 1000, 100]]);
    assert_eq!(spans[1].boxes, vec![[160, 240, 1441, 1200]]);
    assert_eq!(spans[1].boxes_norm_1000, vec![[100, 200, 901, 1000]]);

    // JSON includes both `boxes` and `boxes_norm_1000` within [0, 1000] and round-trips.
    for span in &spans {
        let j = span.to_json();
        assert_eq!(j["boxes"], json!(span.boxes));
        assert_eq!(j["boxes_norm_1000"], json!(span.boxes_norm_1000));
        for &[x0, y0, x1, y1] in &span.boxes_norm_1000 {
            assert!(x0 <= x1 && x1 <= 1000);
            assert!(y0 <= y1 && y1 <= 1000);
        }
        assert_eq!(LayoutSpan::from_json(&j), Some(span.clone()));
    }

    // Legacy wire payload omitting `boxes_norm_1000` still parses cleanly.
    let legacy = json!({
        "label": "text",
        "boxes": [[10, 20, 30, 40]],
        "text": "legacy",
    });
    let parsed_legacy = LayoutSpan::from_json(&legacy).expect("parse legacy LayoutSpan");
    assert_eq!(parsed_legacy.boxes, vec![[10, 20, 30, 40]]);
    assert!(parsed_legacy.boxes_norm_1000.is_empty());

    // Helper sanity: reversed coords are ordered and clamped cleanly.
    assert_eq!(grid_999_to_norm_1000([999, 500, 0, 0]), [0, 0, 1000, 501]);
    assert_eq!(
        normalize_box_1000([800, 600, 1600, 1200], 1600, 1200),
        [500, 500, 1000, 1000]
    );
}

#[test]
fn refine_topk_f32_margin_is_deterministic_and_preserves_exact_logits() {
    let hidden = 4usize;
    let vocab = 8usize;
    let normed = [1.0f32, 0.5, -0.25, 2.0];
    // Row 3 dot normed = 3.0 + 0.5 + 0.25 + 2.0 = 5.75
    // Row 6 dot normed = 2.0 + 0.5 + 0.0 + 1.0  = 3.50
    // Expected exact margin = (5.75 - 3.50) * 1000 = 2250 millilogits.
    let embed: Vec<f32> = vec![
        0.0, 0.0, 0.0, 0.0, // 0 -> 0.0
        1.0, 0.0, 0.0, 0.0, // 1 -> 1.0
        0.5, 0.0, 0.0, 0.0, // 2 -> 0.5
        3.0, 1.0, -1.0, 1.0, // 3 -> 5.75 (top1)
        -1.0, 0.0, 0.0, 0.0, // 4 -> -1.0
        0.2, 0.0, 0.0, 0.0, // 5 -> 0.2
        2.0, 1.0, 0.0, 0.5, // 6 -> 3.50 (top2)
        1.0, 1.0, 0.0, 0.0, // 7 -> 1.50
    ];
    assert_eq!(embed.len(), vocab * hidden);

    let approx_init = vec![0.1, 0.9, 0.4, 5.5, -0.9, 0.2, 3.4, 1.4];
    let mut logits_off = approx_init.clone();
    let mut logits_on = approx_init;

    let off = refine_topk_f32_with_margin(&mut logits_off, &normed, &embed, hidden, false);
    let on = refine_topk_f32_with_margin(&mut logits_on, &normed, &embed, hidden, true);

    assert_eq!(off, None);
    assert_eq!(on, Some(2250));
    // Bit-identical logits regardless of margin capture toggle!
    assert_eq!(logits_off.len(), logits_on.len());
    for (a, b) in logits_off.iter().zip(&logits_on) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert_eq!(raw_top1_top2_margin_milli(&logits_on), Some(2250));

    // Accumulator determinism across multiple steps including -inf masked tokens and ties.
    let mut acc = RawTokenMarginAccumulator::default();
    acc.record_logits(&[f32::NEG_INFINITY, 4.0, 3.25, 1.0]); // margin 750
    acc.record_logits(&[2.5, 2.5, 1.0]); // exact tie -> margin 0
    acc.record_logits(&[10.0, 7.75, 0.0]); // margin 2250
    let summary = acc.finish().expect("summary present");
    assert!(summary.uncalibrated);
    assert_eq!(summary.token_count, 3);
    assert_eq!(summary.raw_min_logit_margin_milli, 0);
    assert_eq!(summary.raw_mean_logit_margin_milli, 1000); // (750 + 0 + 2250) / 3
}

#[cfg(unix)]
struct MarginTestBackend;

#[cfg(unix)]
impl ResidentWorkerBackend for MarginTestBackend {
    type Handle = String;

    fn hydrate(&self, model_root: &Path) -> FocrResult<Self::Handle> {
        Ok(model_root
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("got-ocr2")
            .to_owned())
    }

    fn recognize_image(
        &self,
        handle: &Self::Handle,
        _model_root: &Path,
        _img: DynamicImage,
    ) -> FocrResult<RecognizedDocument> {
        Ok(RecognizedDocument {
            markdown: format!("decoded:{handle}"),
            raw: format!("raw:{handle}"),
            layout: vec![LayoutSpan {
                label: "text".to_owned(),
                boxes: vec![[10, 20, 90, 80]],
                boxes_norm_1000: vec![[100, 200, 900, 800]],
                level: None,
                text: Some(format!("decoded:{handle}")),
            }],
        })
    }

    fn recognize_regions_batch(
        &self,
        handle: &Self::Handle,
        _model_root: &Path,
        crops: Vec<DynamicImage>,
    ) -> FocrResult<Vec<RecognizedDocument>> {
        Ok(crops
            .into_iter()
            .enumerate()
            .map(|(i, _)| RecognizedDocument {
                markdown: format!("region:{handle}:{i}"),
                raw: format!("raw:{handle}:{i}"),
                layout: Vec::new(),
            })
            .collect())
    }

    fn model_id(&self, handle: &Self::Handle, _model_root: &Path) -> String {
        handle.clone()
    }

    fn take_last_raw_token_margins(&self, _handle: &Self::Handle) -> Option<RawTokenMarginSummary> {
        Some(RawTokenMarginSummary {
            uncalibrated: true,
            token_count: 12,
            raw_min_logit_margin_milli: 412,
            raw_mean_logit_margin_milli: 1875,
        })
    }

    fn take_batch_raw_token_margins(
        &self,
        _handle: &Self::Handle,
    ) -> Vec<Option<RawTokenMarginSummary>> {
        vec![
            Some(RawTokenMarginSummary {
                uncalibrated: true,
                token_count: 5,
                raw_min_logit_margin_milli: 300,
                raw_mean_logit_margin_milli: 1200,
            }),
            Some(RawTokenMarginSummary {
                uncalibrated: true,
                token_count: 8,
                raw_min_logit_margin_milli: 650,
                raw_mean_logit_margin_milli: 2100,
            }),
        ]
    }
}

#[cfg(unix)]
fn raw_unix_wire(socket_path: &Path, request: &serde_json::Value) -> serde_json::Value {
    use std::os::unix::net::UnixStream;
    let mut stream = UnixStream::connect(socket_path).expect("connect unix socket");
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .expect("timeout");
    stream
        .write_all(format!("{request}\n").as_bytes())
        .and_then(|()| stream.flush())
        .expect("write");
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        let n = stream.read(&mut chunk).expect("read");
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..n]);
        if let Some(pos) = buf.iter().position(|&b| b == b'\n') {
            buf.truncate(pos);
            break;
        }
    }
    serde_json::from_slice(&buf).expect("parse wire json")
}

#[cfg(unix)]
#[test]
fn resident_daemon_raw_token_margins_opt_in_only_and_default_schema_unchanged() {
    let sock = unique_tmp_path("margins", "sock");
    let shutdown = Arc::new(AtomicBool::new(false));
    let srv_sock = sock.clone();
    let srv_shutdown = Arc::clone(&shutdown);
    let handle = std::thread::spawn(move || {
        serve_unix_socket_with_backend(
            &srv_sock,
            None,
            2,
            Duration::from_secs(30),
            srv_shutdown,
            Arc::new(MarginTestBackend),
        )
    });
    for _ in 0..200 {
        if sock.exists() {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }

    let img = DynamicImage::ImageRgb8(ImageBuffer::from_pixel(64, 64, Rgb([240, 240, 240])));
    let mut png = Vec::new();
    img.write_to(&mut std::io::Cursor::new(&mut png), ImageFormat::Png)
        .expect("encode png");
    let model = Path::new("/virtual/models/got-ocr2");

    // 1. Default OFF: ZERO margin fields in raw wire JSON!
    let raw_default = raw_unix_wire(
        &sock,
        &json!({
            "protocol": PROTOCOL,
            "op": "ocr",
            "version": env!("CARGO_PKG_VERSION"),
            "model_root": model.to_string_lossy(),
            "image_b64": encode_base64(&png),
            "options": {},
        }),
    );
    assert_eq!(raw_default["ok"], true);
    assert!(raw_default.get("raw_token_margins").is_none());
    assert!(raw_default.get("raw_min_logit_margin_milli").is_none());
    assert!(raw_default.get("raw_mean_logit_margin_milli").is_none());
    assert_eq!(
        raw_default["layout"][0]["boxes_norm_1000"][0],
        json!([100, 200, 900, 800])
    );

    // 2. Opt-in ON: identical decoded text + deterministic integer millilogit fields!
    let raw_opt_in = raw_unix_wire(
        &sock,
        &json!({
            "protocol": PROTOCOL,
            "op": "ocr",
            "version": env!("CARGO_PKG_VERSION"),
            "model_root": model.to_string_lossy(),
            "image_b64": encode_base64(&png),
            "options": { "include_raw_token_margins": true },
        }),
    );
    assert_eq!(raw_opt_in["ok"], true);
    assert_eq!(raw_opt_in["markdown"], raw_default["markdown"]);
    assert_eq!(raw_opt_in["raw"], raw_default["raw"]);
    assert_eq!(raw_opt_in["raw_min_logit_margin_milli"], 412);
    assert_eq!(raw_opt_in["raw_mean_logit_margin_milli"], 1875);
    assert_eq!(raw_opt_in["raw_token_margins"]["uncalibrated"], true);
    assert_eq!(raw_opt_in["raw_token_margins"]["token_count"], 12);

    // 3. Structured client APIs (`try_recognize_unix` + `try_recognize_regions_batch_unix`).
    let single_off = try_recognize_unix(&sock, model, &png, json!({})).expect("single off");
    assert_eq!(single_off.raw_token_margins, None);
    let single_on = try_recognize_unix(
        &sock,
        model,
        &png,
        json!({ "include_raw_token_margins": true }),
    )
    .expect("single on");
    assert_eq!(
        single_on.raw_token_margins,
        Some(RawTokenMarginSummary {
            uncalibrated: true,
            token_count: 12,
            raw_min_logit_margin_milli: 412,
            raw_mean_logit_margin_milli: 1875,
        })
    );

    let batch_off = try_recognize_regions_batch_unix(
        &sock,
        model,
        &png,
        &[[0, 0, 32, 32], [32, 32, 64, 64]],
        json!({}),
    )
    .expect("batch off");
    assert!(
        batch_off
            .regions
            .iter()
            .all(|r| r.raw_token_margins.is_none())
    );

    let batch_on = try_recognize_regions_batch_unix(
        &sock,
        model,
        &png,
        &[[0, 0, 32, 32], [32, 32, 64, 64]],
        json!({ "include_raw_token_margins": true }),
    )
    .expect("batch on");
    assert_eq!(
        batch_on.regions[0]
            .raw_token_margins
            .expect("region 0 margins")
            .raw_min_logit_margin_milli,
        300
    );
    assert_eq!(
        batch_on.regions[1]
            .raw_token_margins
            .expect("region 1 margins")
            .raw_mean_logit_margin_milli,
        2100
    );

    shutdown.store(true, Ordering::Release);
    handle.join().expect("join").expect("clean exit");
}
