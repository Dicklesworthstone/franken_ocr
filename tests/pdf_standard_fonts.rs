//! Common digital PDFs omit the standard fonts' programs and advance widths.
#![cfg(feature = "pdf")]

use franken_ocr::pdf::PdfPages;
use image::{GrayImage, imageops};

const FIXTURE: &[u8] = include_bytes!("fixtures/standard_pdf_fonts.pdf");

#[test]
fn all_fourteen_faces_paint_at_the_expected_positions() {
    let pdf = PdfPages::from_bytes(FIXTURE).unwrap();
    let page = pdf.render_for_ocr(0).unwrap().into_luma8();
    assert_eq!(page.dimensions(), (625, 1225));
    // Rightmost ink extents at 300 DPI from Poppler with URW Base 35.
    // Readers can substitute different outlines for these unembedded faces.
    let right_edges = [
        411, 412, 418, 419, 365, 377, 368, 366, 433, 434, 439, 440, 142, 151,
    ];
    for (row, expected) in right_edges.into_iter().enumerate() {
        let baseline = (((16 + row * 20) * 25 + 3) / 6) as u32;
        let band = imageops::crop_imm(&page, 0, baseline - 60, page.width(), 78);
        let band = band.to_image();
        let max_x = band
            .enumerate_pixels()
            .filter(|(_, _, p)| p[0] < 128)
            .map(|(x, _, _)| x + 1)
            .max()
            .expect("font produced no ink");
        assert!(
            max_x.abs_diff(expected) <= 8,
            "font row {row}: {max_x}, expected near {expected}"
        );
    }
}

fn band(image: &GrayImage, y: u32, height: u32) -> GrayImage {
    imageops::crop_imm(image, 0, y, image.width(), height).to_image()
}

#[test]
fn encodings_and_pdf_supplied_widths_control_painted_glyphs() {
    let pdf = PdfPages::from_bytes(FIXTURE).unwrap();
    let page = pdf.render_for_ocr(1).unwrap().into_luma8();
    // Each pair paints the same glyphs via different codes in a different
    // encoding, exactly 24 PDF points (100 pixels) apart. Pairs cover
    // WinAnsi, Symbol and Dingbats Differences, and MacRoman accents.
    for top in [0, 200, 400, 600] {
        let first = band(&page, top, 100);
        assert!(first.pixels().any(|p| p[0] < 128));
        assert_eq!(
            first.as_raw(),
            band(&page, top + 100, 100).as_raw(),
            "pair at {top}"
        );
    }
    let widths = pdf.render_for_ocr(2).unwrap().into_luma8();
    // The PDF's explicit 1000-unit A advance must beat Helvetica's 667.
    assert_eq!(
        band(&widths, 0, 100).as_raw(),
        band(&widths, 100, 100).as_raw()
    );
}

#[test]
fn a_named_standard_font_never_masks_a_broken_embedded_program() {
    use lopdf::{Document, Object, dictionary};
    let mut document = Document::load_mem(FIXTURE).unwrap();
    let embedded = document.add_object(dictionary! {
        "Type" => "FontDescriptor", "FontFile3" => 42,
    });
    document
        .get_object_mut((3, 0))
        .unwrap()
        .as_dict_mut()
        .unwrap()
        .set("FontDescriptor", Object::Reference(embedded));
    let mut pdf = Vec::new();
    document.save_to(&mut pdf).unwrap();
    assert!(
        PdfPages::from_bytes(&pdf)
            .unwrap()
            .render_for_ocr(0)
            .is_err()
    );
}

#[test]
fn fonts_and_graphics_states_can_be_inherited_as_direct_dictionaries() {
    use lopdf::{Document, Object};
    let fixture = include_bytes!("fixtures/lilypond_selectable_text.pdf");
    let original = PdfPages::from_bytes(fixture).unwrap();
    let mut document = Document::load_mem(fixture).unwrap();
    let page_id = document.get_pages()[&1];
    let page = document.get_dictionary_mut(page_id).unwrap();
    let parent_id = page.get(b"Parent").and_then(Object::as_reference).unwrap();
    let resources = page.remove(b"Resources").unwrap();
    let resources = document.dereference(&resources).unwrap().1.clone();
    document
        .get_dictionary_mut(parent_id)
        .unwrap()
        .set("Resources", resources);
    let mut bytes = Vec::new();
    document.save_to(&mut bytes).unwrap();
    let inherited = PdfPages::from_bytes(&bytes).unwrap();
    assert_eq!(
        original.selectable_text(0).unwrap().runs,
        inherited.selectable_text(0).unwrap().runs
    );
    assert_eq!(original.render(0).unwrap(), inherited.render(0).unwrap());
}
