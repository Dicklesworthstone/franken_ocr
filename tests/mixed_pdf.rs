#![cfg(feature = "pdf")]

use franken_ocr::{FocrError, pdf::PdfPages};

const MIXED: &[u8] = include_bytes!("fixtures/mixed_text_and_scan.pdf");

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
    assert_eq!(pages, ["Embedded text", "Recognized scan", "", "Embedded text"]);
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

#[cfg(feature = "native")]
mod cli {
    use std::fs::File;
    use std::process::Command;

    const FIXTURE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/mixed_text_and_scan.pdf");
    const ABSENT_MODEL: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/absent-hybrid-model.focrq");

    #[test]
    fn selected_digital_and_blank_pages_from_stdin_need_no_weights() {
        let output = Command::new(env!("CARGO_BIN_EXE_focr"))
            .args(["pdf-text", "-", "--pages", "1,3-4", "--ocr-fallback", "--model", ABSENT_MODEL])
            .stdin(File::open(FIXTURE).unwrap())
            .output()
            .unwrap();
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        assert_eq!(output.stdout, b"Embedded text\x0c\x0cEmbedded text");
    }

    #[test]
    fn missing_weights_preserve_the_completed_prefix_and_fail_at_the_first_scan() {
        let basic = Command::new(env!("CARGO_BIN_EXE_focr"))
            .args(["pdf-text", FIXTURE])
            .output()
            .unwrap();
        assert!(basic.status.success(), "{}", String::from_utf8_lossy(&basic.stderr));
        assert_eq!(basic.stdout, b"Embedded text\x0c\x0c\x0cEmbedded text");

        let fallback = Command::new(env!("CARGO_BIN_EXE_focr"))
            .args(["pdf-text", FIXTURE, "--ocr-fallback", "--model", ABSENT_MODEL])
            .output()
            .unwrap();
        assert_eq!(fallback.status.code(), Some(3), "{}", String::from_utf8_lossy(&fallback.stderr));
        assert_eq!(fallback.stdout, b"Embedded text");
        assert!(String::from_utf8_lossy(&fallback.stderr).contains("PDF page 2"));
    }
}
