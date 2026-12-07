//! Exercise the document walk and the later crop/reread path on the same page.

#![cfg(feature = "pdf")]

use std::path::{Path, PathBuf};

use franken_ocr::page_source::PageSource;
use franken_ocr::pdf::PdfPages;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

#[test]
fn document_walk_resolves_subpoint_detail_and_fetch_uses_identical_pixels() {
    let path = fixture("ocr_fine_detail.pdf");
    let pdf = PdfPages::open(&path).unwrap();
    assert_eq!(pdf.render(0).unwrap().to_rgb8().dimensions(), (72, 36));
    let mut source = PageSource::pdf(&path).unwrap();
    let first = source.next().unwrap().raster.unwrap().into_rgb8();
    assert_eq!(first.dimensions(), (300, 150));
    // Thirty-two stripes fit in about fifteen PDF points. OCR preserves each
    // line independently, including white one-pixel spaces between them.
    for x in 12..76 {
        assert_eq!(first[(x, 90)].0, if x % 2 == 0 { [0; 3] } else { [255; 3] });
    }
    assert_eq!(first[(120, 50)].0, [255, 0, 0]);
    assert_eq!(first[(239, 50)].0, [0, 0, 255]);
    assert_eq!(source.page_map()[0].size, Some(first.dimensions()));
    assert_eq!(source.fetch(1, None).unwrap().into_rgb8(), first);
    let rotated = source.next().unwrap().raster.unwrap().into_rgb8();
    assert_eq!(rotated, image::imageops::rotate90(&first));
}

#[test]
fn isolated_scans_keep_their_original_sample_grid_in_ocr_mode() {
    let pdf = PdfPages::open(&fixture("jbig2_book_scans.pdf")).unwrap();
    let ocr = pdf.render_for_ocr(0).unwrap().into_luma8();
    assert_eq!(ocr.dimensions(), (19, 12));
    assert_eq!(ocr, pdf.render_scan(0).unwrap().unwrap().into_luma8());
}

#[test]
fn mobile_cross_page_sources_share_the_open_pdf_and_preserve_source_numbers() {
    let pdf = std::sync::Arc::new(PdfPages::open(&fixture("ocr_fine_detail.pdf")).unwrap());
    let mut source = PageSource::from_open_pdf(std::sync::Arc::clone(&pdf))
        .select(Some("2"))
        .unwrap();
    assert!(source.page_map().is_empty());
    drop(pdf);
    let selected = source.next().unwrap();
    assert_eq!(selected.source_page, 2);
    assert_eq!(
        selected.raster.unwrap().into_rgb8().dimensions(),
        (150, 300)
    );
    assert!(source.next().is_none());
}
