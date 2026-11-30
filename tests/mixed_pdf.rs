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
