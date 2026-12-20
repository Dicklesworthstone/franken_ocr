//! Native PDF text extraction and scanned-page rasterization in pure Rust.
//!
//! [`PdfPages::extract_text`] reads embedded text in page content and Form
//! XObjects without loading an OCR model. [`PdfPages::render`] supplies page
//! images to the visual OCR pipeline.
//!
//! `focr ocr file.pdf` renders each PDF page to an [`image::DynamicImage`] and
//! feeds it through the same preprocess + OCR pipeline a PNG/JPG would take, so
//! a PDF no longer has to be rasterized out of band (poppler / `pdftoppm`).
//!
//! ## Scope: the scanned-image fast path
//!
//! The overwhelming majority of OCR-input PDFs are *scans* — one full-page image
//! XObject per page. This module extracts that image and decodes it to RGB/gray
//! with the codecs the project already trusts ([`image`]'s JPEG via `zune-jpeg`,
//! `flate2`/`miniz_oxide` for `FlateDecode`, the pure-Rust [`fax`] crate for
//! CCITT Group 3 and Group 4). Everything here is pure Rust with no C/C++ FFI, matching the
//! project's no-FFI doctrine. `lopdf` (with `default-features` off) is the new
//! container parser; `fax` is already in the lock graph. We own the image-codec
//! decode dispatch below, so the parser is the only borrowed piece.
//!
//! Raw Gray, RGB and CMYK samples may be packed at 1, 2 or 4 bits, or use 8 or
//! 16 bits. Image Decode arrays map source components before palette lookup or
//! color conversion. Raw ICCBased images use their PDF device alternate and profile
//! component ranges. JPEG Decode ranges require matching decoded components.
//! Color-key Mask arrays compare the original integer components before Decode,
//! palette lookup or color conversion, including packed and 16-bit samples.
//! This path supports raw, lossless byte-filter and JBIG2 images. Colour-key
//! masking of JPEG, JPEG 2000 and CCITT images remains explicitly unsupported.
//! Explicit one-bit Mask streams retain their own resolution and interpolation
//! during page painting, including masks finer than their base image. Native
//! scan extraction samples their coverage on the base image's pixel grid.
//! Explicit masks on JPEG 2000 images remain unsupported.
//!
//! ## Honest limits
//!
//! JPEG 2000 scans are decoded in-process using a pure-Rust codec. The decoder
//! checks the codestream's dimensions, tile count, and component sample budget.
//! Embedded JBIG2 pages can reference a shared symbol dictionary through /JBIG2Globals.
//!
//! Pages without a painted scan can instead use the bounded vector renderer
//! for paths and embedded Type1C or Identity-H TrueType glyphs. Device Gray,
//! RGB and CMYK selections, scoped color-space names, and cubic path shortcuts
//! use the same painter for page content and nested Forms.
//! Direct axial shadings (`sh`) support device colours, exponential and
//! stitching functions, transformed bounds, clipping and transparency. Pattern
//! paints, radial/mesh shadings and sampled/calculator functions remain unsupported.
//!
//! Visible annotations with normal appearance streams are composited after the
//! page, including scan pages and pages with no Contents. Appearance state,
//! Rect/BBox/Matrix placement, Form resources and clipping are honored. Hidden
//! and NoView annotations and closed pop-up windows do not paint; the Print
//! flag does not affect this screen view. The explicit scan-extraction API
//! remains scan-only.
//!
//! Appearance generation, actions, optional-content visibility, and NoZoom or
//! NoRotate placement are unsupported. Visible annotations without a supported
//! normal appearance, unsupported color conversions, operators or fonts produce
//! a page-specific error. Embedded-text extraction does not read annotations.

use std::path::Path;

use sha2::{Digest, Sha256};

use image::{DynamicImage, GrayImage, ImageBuffer, RgbImage};
use lopdf::xobject::PdfImage;
use lopdf::{Document, Object, ObjectId};

use crate::error::{FocrError, FocrResult};

#[path = "pdf_annotations.rs"]
mod annotations;
#[path = "pdf_digital.rs"]
mod digital;
#[path = "pdf_fax.rs"]
mod fax_scan;
#[path = "pdf_fonts.rs"]
mod fonts;
#[path = "pdf_icc.rs"]
mod icc;
#[path = "pdf_jbig2.rs"]
mod jbig2;
#[path = "pdf_jpeg.rs"]
mod jpeg;
#[path = "pdf_jpx.rs"]
mod jpx;
#[path = "pdf_predict.rs"]
mod predict;
#[path = "pdf_samples.rs"]
mod samples;
#[path = "pdf_scan.rs"]
mod scan;
#[path = "pdf_text.rs"]
mod selectable;
pub use selectable::{
    PDF_SELECTABLE_TEXT_SCHEMA_V2, PDF_TEXT_LAYER_SCHEMA_V1, PdfSelectableTextEncodingV2,
    PdfSelectableTextError, PdfSelectableTextErrorKind, PdfSelectableTextPageV2,
    PdfSelectableTextRunV2, PdfTextLayerPage, PdfTextLayerSpan, PdfTextPositionV1,
};
#[path = "pdf_vector.rs"]
mod vector;

/// The 5-byte header every PDF begins with (`%PDF-`).
const PDF_MAGIC: &[u8] = b"%PDF-";

/// Whether `path` names a PDF: a `.pdf` extension, or a `%PDF-` magic prefix.
///
/// The magic check makes the routing robust to extension-less inputs; it reads
/// only the first few bytes and never fails the caller (an unreadable file just
/// returns `false` and is handled as a normal image path downstream).
#[must_use]
pub fn looks_like_pdf(path: &Path) -> bool {
    if path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("pdf"))
    {
        return true;
    }
    let Ok(mut file) = std::fs::File::open(path) else {
        return false;
    };
    let mut head = [0u8; 5];
    use std::io::Read;
    matches!(file.read_exact(&mut head), Ok(())) && head == PDF_MAGIC
}

/// Whether `bytes` look like a PDF: the `%PDF-` magic prefix. The in-memory
/// twin of [`looks_like_pdf`] for callers (the browser/wasm boundary) that
/// hold the document as bytes and have no filesystem path to sniff.
#[must_use]
pub fn looks_like_pdf_bytes(bytes: &[u8]) -> bool {
    bytes.starts_with(PDF_MAGIC)
}

/// A lazily-rendered PDF: the parsed document plus its page object ids in order.
///
/// Pages are rendered one at a time via [`PdfPages::render`] so a 600-page book
/// never materializes 600 rasters at once — the OCR driver pulls one page,
/// recognizes it, and drops it before the next.
pub struct PdfPages {
    doc: Document,
    // The structured-text identities refer to the exact original byte stream.
    source_sha256: [u8; 32],
    /// Page object ids in 1-based page order (the value of `get_pages`).
    pages: Vec<ObjectId>,
}

impl PdfPages {
    /// Parse the PDF at `path`. Does not render any page yet.
    ///
    /// # Errors
    /// [`FocrError::InputDecode`] if the file cannot be parsed as a PDF.
    pub fn open(path: &Path) -> FocrResult<Self> {
        let bytes = std::fs::read(path)
            .map_err(|e| FocrError::InputDecode(format!("parse PDF {}: {e}", path.display())))?;
        Self::parse_bytes(&bytes, &path.display().to_string())
    }

    /// Parse a PDF already held in memory (the browser/wasm path, where the
    /// document arrives as bytes and there is no filesystem). Does not render
    /// any page yet. Everything downstream — page iteration, rasterization,
    /// rotation normalization — is the exact same code [`Self::open`] uses, so
    /// the two constructors render byte-identical pages for the same input.
    ///
    /// # Errors
    /// [`FocrError::InputDecode`] if the bytes cannot be parsed as a PDF.
    pub fn from_bytes(bytes: &[u8]) -> FocrResult<Self> {
        Self::parse_bytes(bytes, "bytes")
    }

    fn parse_bytes(bytes: &[u8], what: &str) -> FocrResult<Self> {
        let doc = Document::load_mem(bytes)
            .map_err(|e| FocrError::InputDecode(format!("parse PDF {what}: {e}")))?;
        if doc.is_encrypted() {
            return Err(FocrError::InputDecode(format!(
                "PDF {what} is encrypted; open a decrypted copy"
            )));
        }
        let pages: Vec<ObjectId> = doc.get_pages().into_values().collect();
        if pages.is_empty() {
            return Err(FocrError::InputDecode(format!("PDF {what} has no pages")));
        }
        Ok(Self {
            doc,
            pages,
            source_sha256: Sha256::digest(bytes).into(),
        })
    }

    /// SHA-256 of the source file bytes used to open this document.
    #[must_use]
    pub fn source_sha256(&self) -> &[u8; 32] {
        &self.source_sha256
    }

    /// Number of pages.
    #[must_use]
    pub fn len(&self) -> usize {
        self.pages.len()
    }

    /// Whether the document has no pages (never true after [`Self::open`], which
    /// rejects empty documents — present for lint-clean `len()` ergonomics).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.pages.is_empty()
    }

    /// Return positional text runs for embedded Identity-H CIDFontType2 or
    /// LilyPond Type1C fonts. Unmapped music glyphs retain their source codes
    /// and glyph names. Matrices use the PDF's declared coordinate system.
    ///
    /// # Errors
    /// Returns a classified error for unsupported fonts, operations or invalid
    /// content. For general Unicode text extraction use [`Self::extract_text`].
    pub fn selectable_text(
        &self,
        page_index: usize,
    ) -> Result<PdfSelectableTextPageV2, PdfSelectableTextError> {
        let error = |kind, detail| PdfSelectableTextError {
            kind,
            page_index,
            operation_index: None,
            font_resource: None,
            detail,
        };
        let &page = self.pages.get(page_index).ok_or_else(|| {
            error(
                PdfSelectableTextErrorKind::PageOutOfRange,
                format!("page index {page_index} out of range ({})", self.len()),
            )
        })?;
        let contents = (|| -> anyhow::Result<_> {
            let dictionary = self.doc.get_dictionary(page)?;
            let mut budget = digital::ContentBudget::default();
            let bytes = match dictionary.get(b"Contents") {
                Ok(contents) => budget.page(&self.doc, contents)?,
                Err(_) => Vec::new(),
            };
            budget.operations(&bytes)
        })()
        .map_err(|e| error(PdfSelectableTextErrorKind::PageContent, format!("{e:#}")))?;
        selectable::extract_page(&self.doc, page, page_index, self.source_sha256, &contents)
    }

    /// Extract positioned born-digital text spans with upright `0..=1000`
    /// normalized bounding boxes and fail-closed `unmapped_glyph_count` /
    /// `image_xobject_count` / `requires_visual_ocr` accounting (`--pdf-text-layer`).
    ///
    /// # Errors
    /// [`FocrError::InputDecode`] on an invalid page index or unreadable PDF
    /// content/box geometry.
    pub fn extract_text_layer(&self, idx: usize) -> FocrResult<PdfTextLayerPage> {
        let id = *self.pages.get(idx).ok_or_else(|| {
            FocrError::InputDecode(format!(
                "PDF page index {idx} out of range ({})",
                self.len()
            ))
        })?;
        selectable::extract_text_layer_page(&self.doc, id, idx).map_err(|e| {
            FocrError::InputDecode(format!(
                "extract PDF text layer from page {}: {e:#}",
                idx + 1
            ))
        })
    }

    /// Extract embedded Unicode text from one zero-based page without OCR.
    ///
    /// Returns an empty string for a page without text, including image-only
    /// scans. Lines follow PDF content order. Within a left-to-right line,
    /// glyph positions determine word order and spacing. Multi-column layout
    /// may require further processing.
    ///
    /// # Errors
    /// [`FocrError::InputDecode`] on an invalid index, unreadable content or
    /// font encoding, or a page exceeding the extraction limits.
    pub fn extract_text(&self, idx: usize) -> FocrResult<String> {
        let id = *self.pages.get(idx).ok_or_else(|| {
            FocrError::InputDecode(format!(
                "PDF page index {idx} out of range ({})",
                self.len()
            ))
        })?;
        digital::extract(&self.doc, id).map_err(|e| {
            FocrError::InputDecode(format!("extract text from PDF page {}: {e:#}", idx + 1))
        })
    }

    /// Read embedded text, or recognize the visible page when it lacks a
    /// usable text layer. The callback receives one oriented OCR raster.
    /// Pages containing non-whitespace embedded text skip inference.
    ///
    /// Blank and uniformly colored pages keep their extracted text. Outlined
    /// glyphs and mixed graphics use the full page composition. If an unsupported
    /// layer prevents composition, a painted scan can still be recovered.
    ///
    /// # Errors
    /// Returns the extraction or rendering error for an unreadable page,
    /// or the error from the recognition callback.
    pub fn extract_text_or_ocr(
        &self,
        idx: usize,
        recognize: impl FnOnce(DynamicImage) -> FocrResult<String>,
    ) -> FocrResult<String> {
        let embedded = self.extract_text(idx);
        if embedded.as_ref().is_ok_and(|text| !text.trim().is_empty()) {
            return embedded;
        }
        let image = match self.raster(idx, scan::RasterMode::TextFallback) {
            Ok(image) => image,
            Err(render_error) => match self.render_scan(idx)? {
                Some(scan) => Some(scan),
                None => return Err(embedded.err().unwrap_or(render_error)),
            },
        };
        match image {
            Some(image) if !solid_raster(&image) => recognize(image),
            _ => embedded,
        }
    }

    /// Render page `idx` (0-based) to a [`DynamicImage`], applying the page's
    /// `/Rotate`.
    ///
    /// Joins a grid of adjoining scan images when their native pixels cover
    /// the visible page exactly. Isolated scans retain their source resolution.
    /// Mixed pages paint images, paths and embedded glyphs in page order on a
    /// page-space canvas at one output pixel per PDF point, honoring the crop,
    /// placement matrices, Form bounds and supported clipping paths.
    ///
    /// # Errors
    /// [`FocrError::InputDecode`] for an unsupported codec, color space, vector
    /// operator or font, or for a page without renderable content.
    pub fn render(&self, idx: usize) -> FocrResult<DynamicImage> {
        self.render_page(idx, vector::Resolution::PagePoints)
    }

    /// Render an OCR input page. Isolated scans and exact scan grids keep their
    /// native pixels. Vector and mixed content is painted at up to 300 DPI,
    /// reducing the resolution of large sheets to fit the page pixel budget.
    /// Pixel coordinates in recognition results refer to this returned raster.
    ///
    /// # Errors
    /// As [`Self::render`] for invalid page indices and unsupported page content.
    pub fn render_for_ocr(&self, idx: usize) -> FocrResult<DynamicImage> {
        self.render_page(idx, vector::Resolution::Ocr)
    }

    fn render_page(&self, idx: usize, resolution: vector::Resolution) -> FocrResult<DynamicImage> {
        self.raster(idx, scan::RasterMode::Page(resolution))?.ok_or_else(|| {
            FocrError::InputDecode(format!(
                "PDF page {} has no image XObject painted on it; use focr pdf-text for embedded text, or \
                 rasterize with pdftoppm and pass the page images for visual OCR",
                idx + 1
            ))
        })
    }

    /// Extract a native-resolution scan, returning `None` for a page without one.
    /// Complex layouts return the image with the greatest visible painted area.
    ///
    /// # Errors
    /// As [`Self::render`] for invalid page indices and undecodable scans.
    pub fn render_scan(&self, idx: usize) -> FocrResult<Option<DynamicImage>> {
        self.raster(idx, scan::RasterMode::ScanOnly)
    }

    fn raster(&self, idx: usize, mode: scan::RasterMode) -> FocrResult<Option<DynamicImage>> {
        let page_id = *self.pages.get(idx).ok_or_else(|| {
            FocrError::InputDecode(format!(
                "PDF page index {idx} out of range ({})",
                self.len()
            ))
        })?;

        scan::render(&self.doc, page_id, mode)
            .map_err(|e| FocrError::InputDecode(format!("PDF page {}: {e:#}", idx + 1)))
    }
}

/// Uniform pixels across the entire raster cannot contain visible glyphs.
fn solid_raster(image: &DynamicImage) -> bool {
    let stride = usize::from(image.color().bytes_per_pixel());
    let mut pixels = image.as_bytes().chunks_exact(stride);
    pixels
        .next()
        .is_none_or(|first| pixels.all(|pixel| pixel == first))
}

/// Decode one image XObject to RGB/gray, dispatching on its terminal `/Filter`.
fn decode_image_xobject(
    doc: &Document,
    img: &PdfImage,
    space: Option<&Object>,
    color_key: Option<&[Object]>,
) -> Result<DynamicImage, String> {
    let width = u32::try_from(img.width).map_err(|_| "negative image width".to_string())?;
    let height = u32::try_from(img.height).map_err(|_| "negative image height".to_string())?;
    if width == 0 || height == 0 {
        return Err("zero image dimension".to_string());
    }
    // Bound the DECLARED dimensions before any per-pixel allocation. A crafted PDF
    // can claim a gigapixel image and make a downstream `width*height` product
    // overflow `usize` (the CMYK guard) or reserve hundreds of TB (a raster
    // `Vec`). Real document scans are far below this (a 600-DPI A0 page is ~0.5
    // Gpx). `u32 * u32` is computed in `u64` so the check itself cannot overflow.
    const MAX_PIXELS: u64 = 1 << 30; // 1 Gpx
    if u64::from(width) * u64::from(height) > MAX_PIXELS {
        return Err(format!(
            "image dimensions {width}x{height} exceed the {MAX_PIXELS}-pixel maximum"
        ));
    }
    let bpc = img.bits_per_component.unwrap_or(8);
    let color_space = img.color_space.as_deref().unwrap_or("DeviceRGB");
    let filters = img.filters.clone().unwrap_or_default();
    let terminal = filters.last().map(String::as_str).unwrap_or("");
    // These codecs currently return converted or expanded pixels, rather than
    // the original component samples against which a colour key is defined.
    if color_key.is_some() && matches!(terminal, "DCTDecode" | "JPXDecode" | "CCITTFaxDecode") {
        return Err(format!(
            "colour-key Mask requires original component samples; {terminal} is unsupported"
        ));
    }
    let color_key = color_key
        .map(|values| {
            let components = match color_space {
                "DeviceGray" | "CalGray" | "Indexed" | "I" => 1,
                "DeviceRGB" | "CalRGB" => 3,
                "DeviceCMYK" => 4,
                "ICCBased" => {
                    let profile = icc::profile(doc, space)?.ok_or("missing ICCBased profile")?;
                    icc::components(doc, profile)?
                }
                other => {
                    return Err(format!(
                        "colour-key Mask unsupported for color space {other}"
                    ));
                }
            };
            samples::color_key_ranges(doc, values, bpc, components)
        })
        .transpose()?;
    // JPEG 2000 provides its own bit depth and ignores the PDF image Decode array.
    if terminal == "JPXDecode" {
        let bytes = codec_payload(doc, img, &filters)?;
        return jpx::decode(&bytes, doc, img.origin_dict, space, (width, height))
            .map_err(|e| format!("JPEG 2000 (JPXDecode): {e:#}"));
    }
    let ranges = samples::ranges(doc, img.origin_dict)?;

    let samples = match terminal {
        "DCTDecode" => {
            let bytes = codec_payload(doc, img, &filters)?;
            return jpeg::decode(&bytes, doc, space, color_space, &ranges, width, height);
        }
        "JBIG2Decode" => {
            if bpc != 1 {
                return Err("JBIG2Decode requires BitsPerComponent 1".into());
            }
            let single_component = match color_space {
                "DeviceGray" | "CalGray" | "Indexed" | "I" => true,
                "ICCBased" => {
                    let profile = icc::profile(doc, space)?.ok_or("missing ICCBased profile")?;
                    icc::components(doc, profile)? == 1
                }
                _ => false,
            };
            if !single_component {
                return Err(format!(
                    "JBIG2Decode requires a single sample per pixel, got {color_space}"
                ));
            }
            let bytes = codec_payload(doc, img, &filters)?;
            let params = filter_params(doc, img.origin_dict, filters.len() - 1)?;
            jbig2::decode(doc, &bytes, params, width, height)?
        }
        "CCITTFaxDecode" => {
            let bytes = codec_payload(doc, img, &filters)?;
            let params = filter_params(doc, img.origin_dict, filters.len() - 1)?;
            let k = predict::integer(doc, params, b"K", 0)?;
            let image = if k >= 0 {
                fax_scan::group3(&bytes, doc, params, width, height, k > 0)?
            } else {
                decode_ccitt_g4(&bytes, params, width, height)?
            };
            return samples::map_decoded_image(image, color_space, &ranges);
        }
        "FlateDecode" | "Fl" | "LZWDecode" | "LZW" | "ASCII85Decode" | "A85" | "ASCIIHexDecode"
        | "AHx" | "RunLengthDecode" | "RL" | "" => {
            let cap = expected_sample_cap(width, height, bpc, color_space);
            let sized = expected_sample_bytes(width, height, bpc, color_space);
            sample_stream(doc, img, &filters, cap, sized)?
        }
        other => return Err(format!("unsupported image filter {other}")),
    };
    // ISO 32000-1, 8.9.6.4: compare stored components before Decode, palette
    // lookup, ICC alternate mapping, or loss of the low eight bits of a sample.
    let alpha = color_key
        .as_deref()
        .map(|key| samples::color_key_alpha(&samples, width, height, bpc, key))
        .transpose()?;
    let image = if color_space == "Indexed" || color_space == "I" {
        let space = space.ok_or("missing Indexed color space")?;
        indexed_to_image(doc, space, &samples, width, height, bpc, &ranges)?
    } else if color_space == "ICCBased" {
        let profile = icc::profile(doc, space)?.ok_or("ICCBased image without a profile stream")?;
        icc::render(doc, profile, samples, (width, height), bpc, &ranges)?
    } else {
        raw_samples_to_image(samples, width, height, bpc, color_space, &ranges)?
    };
    match alpha {
        None => Ok(image),
        Some(alpha) => {
            let mut image = image.into_rgba8();
            for (pixel, coverage) in image.pixels_mut().zip(alpha) {
                pixel[3] = coverage;
            }
            Ok(DynamicImage::ImageRgba8(image))
        }
    }
}

/// A PDF stream applies filters left to right. For a JPEG or fax codec,
/// resolve only its outer byte-stream filters and leave the codec itself to
/// its image decoder. A sole codec borrows the original bytes.
fn codec_payload<'a>(
    doc: &Document,
    img: &PdfImage<'a>,
    filters: &[String],
) -> Result<std::borrow::Cow<'a, [u8]>, String> {
    use std::borrow::Cow;
    const MAX_INTERMEDIATE_BYTES: usize = 256 * 1024 * 1024;
    if filters.len() > 8 {
        return Err("too many filters in image filter chain".into());
    }
    let mut bytes = Cow::Borrowed(img.content);
    for (i, filter) in filters[..filters.len() - 1].iter().enumerate() {
        if let Some(params) = filter_params(doc, img.origin_dict, i)?
            && let Ok(predictor) = params.get(b"Predictor")
            && predictor.as_i64().ok() != Some(1)
        {
            return Err(format!(
                "unsupported predictor on image filter chain /{filter}"
            ));
        }
        bytes = Cow::Owned(
            digital::decode_filter(filter.as_bytes(), &bytes, MAX_INTERMEDIATE_BYTES)
                .map_err(|e| format!("image filter chain /{filter}: {e}"))?,
        );
    }
    Ok(bytes)
}

/// Parameters at the same index as the corresponding /Filter. The array
/// form commonly begins with null for an ASCII wrapper around a fax stream.
fn filter_params<'a>(
    doc: &'a Document,
    dict: &'a lopdf::Dictionary,
    index: usize,
) -> Result<Option<&'a lopdf::Dictionary>, String> {
    let Ok(value) = dict.get(b"DecodeParms").or_else(|_| dict.get(b"DP")) else {
        return Ok(None);
    };
    let result = (|| -> lopdf::Result<_> {
        let value = doc.dereference(value)?.1;
        let value = match value {
            Object::Array(items) => match items.get(index) {
                Some(item) => doc.dereference(item)?.1,
                None => return Ok(None),
            },
            other if index == 0 => other,
            _ => return Ok(None),
        };
        if value.is_null() {
            Ok(None)
        } else {
            value.as_dict().map(Some)
        }
    })();
    result.map_err(|e| format!("invalid image DecodeParms: {e}"))
}

/// Apply byte filters in PDF order. Predictors belong to the Flate or LZW
/// stage whose DecodeParms declare them. Intermediate compressed data can
/// exceed the final sample size (a zlib header on a tiny image, for example).
fn sample_stream(
    doc: &Document,
    img: &PdfImage<'_>,
    filters: &[String],
    cap: u64,
    sized: u64,
) -> Result<Vec<u8>, String> {
    use std::borrow::Cow;
    if filters.len() > 8 {
        return Err("too many image stream filters".into());
    }
    let mut bytes = Cow::Borrowed(img.content);
    for (i, filter) in filters.iter().enumerate() {
        let last = i + 1 == filters.len();
        let params = filter_params(doc, img.origin_dict, i)?;
        let limit = if last { cap } else { cap.max(64 * 1024) };
        let limit = usize::try_from(limit)
            .unwrap_or(usize::MAX - 1)
            .min(usize::MAX - 1);
        let mut decoded = match filter.as_str() {
            "FlateDecode" | "Fl" => {
                let hint = if last { sized } else { 0 };
                match bounded_inflate(&bytes, limit as u64, hint)? {
                    Some(output) => output,
                    None => {
                        // Keep the existing framing tolerance for PDF producers
                        // with a damaged zlib checksum, under the same byte cap.
                        use std::io::Read;
                        let raw = bytes.get(2..).ok_or("invalid Flate image stream")?;
                        let mut output = Vec::new();
                        flate2::read::DeflateDecoder::new(raw)
                            .take(limit as u64 + 1)
                            .read_to_end(&mut output)
                            .map_err(|e| format!("invalid Flate image stream: {e}"))?;
                        if output.len() > limit {
                            return Err("decompressed image exceeds byte cap".into());
                        }
                        output
                    }
                }
            }
            "LZWDecode" | "LZW" => {
                let early = predict::integer(doc, params, b"EarlyChange", 1)?;
                if !matches!(early, 0 | 1) {
                    return Err(format!("invalid LZW EarlyChange {early}"));
                }
                digital::lzw(&bytes, limit, early == 1).map_err(|e| e.to_string())?
            }
            other => digital::decode_filter(other.as_bytes(), &bytes, limit)
                .map_err(|e| format!("image {other}: {e}"))?,
        };
        if matches!(filter.as_str(), "FlateDecode" | "Fl" | "LZWDecode" | "LZW") {
            predict::undo(&mut decoded, doc, params)?;
        }
        bytes = Cow::Owned(decoded);
    }
    if bytes.len() as u64 > cap {
        return Err("image sample stream exceeds the declared dimensions' byte cap".into());
    }
    Ok(bytes.into_owned())
}

/// Inflate a sole-FlateDecode (zlib) stream, refusing to allocate past `cap`.
///
/// PDF `/FlateDecode` is the zlib data format (RFC 1950), so `ZlibDecoder` is the
/// right reader. Reading just one byte past `cap` distinguishes "fits" from
/// "overruns" without buffering the whole bomb. Returns `Ok(None)` — *not* an error
/// — when `raw` is not valid standalone zlib, so the caller can try bounded raw
/// deflate; a clean inflate that overruns `cap` is the bomb signal
/// and is the only `Err`.
///
/// For ordinary pages, reserve the expected sample size. Limit the initial
/// reservation when a small source claims implausibly large dimensions. On an exact fit `read_to_end` probes for the end instead
/// of doubling, so the raster is one allocation. A buffer grown by doubling
/// leaves its freed blocks in the macOS allocator: walking 100 Flate pages
/// grew the process footprint by about one raster per page, though no raster
/// was kept (U2-D0).
fn bounded_inflate(raw: &[u8], cap: u64, sized: u64) -> Result<Option<Vec<u8>>, String> {
    use std::io::Read;
    let reserve = sized
        .min(cap)
        .min((raw.len() as u64).saturating_mul(1024))
        .min(32 << 20);
    let mut out = Vec::with_capacity(usize::try_from(reserve).unwrap_or(0));
    if flate2::read::ZlibDecoder::new(raw)
        .take(cap.saturating_add(1))
        .read_to_end(&mut out)
        .is_err()
    {
        return Ok(None);
    }
    if out.len() as u64 > cap {
        return Err(format!(
            "decompressed image stream exceeds the {cap}-byte cap \
             (4x the expected sample size; possible decompression bomb)"
        ));
    }
    Ok(Some(out))
}

/// A generous cap on the inflated sample buffer: `4 × width × height × components ×
/// ceil(bpc/8)`.
///
/// The declared dimensions are already `MAX_PIXELS`-bounded, so this bounds a
/// decompression bomb to a small multiple of the bytes those dimensions could
/// legitimately decode to, instead of the GBs an adversarial stream would inflate
/// to. Unknown color spaces get the 4-component (CMYK) upper bound;
/// `raw_samples_to_image` rejects them afterward. `saturating_mul` keeps the
/// arithmetic from overflowing on hostile inputs.
///
/// `bpc` is clamped to the PDF-legal image range `1..=16` BEFORE it scales the cap:
/// a crafted `/BitsPerComponent` (e.g. `i64::MAX`) would otherwise blow the cap up
/// to `u64::MAX`, and a `cap` of `u64::MAX` makes the `take(cap + 1)` bound in
/// [`bounded_inflate`] effectively unbounded — re-opening the very bomb hole this
/// guards. The real bit-depth is validated separately in `raw_samples_to_image`.
fn expected_sample_cap(width: u32, height: u32, bpc: i64, color_space: &str) -> u64 {
    let comps: u64 = match color_space {
        "DeviceGray" | "CalGray" => 1,
        "DeviceRGB" | "CalRGB" => 3,
        _ => 4, // DeviceCMYK and any unknown: the largest plausible component count
    };
    // PDF images are 1/2/4/8/16 bpc; clamp so a hostile bit-depth cannot inflate
    // the cap past the bytes a real 16-bit image of these dimensions would need.
    let bytes_per_comp = (bpc.clamp(1, 16) as u64).div_ceil(8);
    u64::from(width)
        .saturating_mul(u64::from(height))
        .saturating_mul(comps)
        .saturating_mul(bytes_per_comp)
        .saturating_mul(4)
}

/// The bytes a well-formed image of these dimensions decodes to: `height` rows
/// of `ceil(width × components × bpc / 8)` bytes. A color space whose component
/// count is not known here gives 0 (no size to plan for).
fn expected_sample_bytes(width: u32, height: u32, bpc: i64, color_space: &str) -> u64 {
    let comps: u64 = match color_space {
        "DeviceGray" | "CalGray" | "Indexed" | "I" => 1,
        "DeviceRGB" | "CalRGB" => 3,
        "DeviceCMYK" => 4,
        _ => return 0,
    };
    let row = u64::from(width)
        .saturating_mul(comps)
        .saturating_mul(bpc.clamp(1, 16) as u64)
        .div_ceil(8);
    row.saturating_mul(u64::from(height))
}

/// Build a [`DynamicImage`] from raw component samples.
fn raw_samples_to_image(
    samples: Vec<u8>,
    width: u32,
    height: u32,
    bpc: i64,
    color_space: &str,
    ranges: &[[f64; 2]],
) -> Result<DynamicImage, String> {
    let comps = match color_space {
        "DeviceRGB" | "CalRGB" => 3usize,
        "DeviceGray" | "CalGray" => 1,
        "DeviceCMYK" => 4,
        // ICCBased and Indexed streams are resolved before device conversion.
        other => return Err(format!("unsupported color space {other}")),
    };

    let bytes = samples::device_bytes(samples, width, height, bpc, comps, ranges)?;
    device_image(bytes, width, height, comps)
}

fn device_image(
    bytes: Vec<u8>,
    width: u32,
    height: u32,
    comps: usize,
) -> Result<DynamicImage, String> {
    match comps {
        1 => from_raw_gray(width, height, bytes),
        3 => from_raw_rgb(width, height, bytes),
        _ => Ok(DynamicImage::ImageRgb8(cmyk8_to_rgb(
            &bytes, width, height,
        )?)),
    }
}

fn from_raw_rgb(width: u32, height: u32, samples: Vec<u8>) -> Result<DynamicImage, String> {
    let buf: RgbImage = ImageBuffer::from_raw(width, height, samples)
        .ok_or_else(|| "RGB sample count does not match image dimensions".to_string())?;
    Ok(DynamicImage::ImageRgb8(buf))
}

fn from_raw_gray(width: u32, height: u32, samples: Vec<u8>) -> Result<DynamicImage, String> {
    let buf: GrayImage = ImageBuffer::from_raw(width, height, samples)
        .ok_or_else(|| "gray sample count does not match image dimensions".to_string())?;
    Ok(DynamicImage::ImageLuma8(buf))
}

/// Expand 8-bpc CMYK to RGB (the naive `r = 255 - min(255, c + k)` conversion;
/// adequate for OCR, which only needs legible contrast, not color fidelity).
fn cmyk8_to_rgb(samples: &[u8], width: u32, height: u32) -> Result<RgbImage, String> {
    let pixels = (width as usize) * (height as usize);
    if samples.len() < pixels * 4 {
        return Err("CMYK sample count does not match image dimensions".to_string());
    }
    let mut out = Vec::with_capacity(pixels * 3);
    for px in samples.as_chunks::<4>().0.iter().take(pixels) {
        let (c, m, y, k) = (
            u16::from(px[0]),
            u16::from(px[1]),
            u16::from(px[2]),
            u16::from(px[3]),
        );
        out.push((255 - (c + k).min(255)) as u8);
        out.push((255 - (m + k).min(255)) as u8);
        out.push((255 - (y + k).min(255)) as u8);
    }
    ImageBuffer::from_raw(width, height, out).ok_or_else(|| "CMYK->RGB pack failed".to_string())
}

/// Expand an `/Indexed` image XObject's palette indices to a direct-color image
/// (GH#4: `[/Indexed /DeviceRGB 1 <000000FFFFFF>]` at 1 bpc and kin).
///
/// The samples are `bpc`-wide palette indices (1/2/4/8 bits, MSB-first,
/// byte-padded rows — the same packing as bilevel). Each index selects one
/// entry of the lookup table declared in the color-space array; the entry's
/// component values are in the BASE color space. Bases resolved here:
/// `DeviceGray`/`CalGray` (1 component, renders gray), `DeviceRGB`/`CalRGB`
/// (3, renders RGB), `DeviceCMYK` (4, palette converted to RGB up front), and
/// `ICCBased` via its `/N` component count (treated as the matching device
/// space — adequate for OCR, which needs contrast, not colorimetry).
fn indexed_to_image(
    doc: &Document,
    space: &Object,
    samples: &[u8],
    width: u32,
    height: u32,
    bpc: i64,
    ranges: &[[f64; 2]],
) -> Result<DynamicImage, String> {
    let (comps, palette) = indexed_palette(doc, space)?;
    let mut indices = unpack_indices(samples, width, height, bpc)?;
    samples::map_indices(&mut indices, bpc, ranges)?;
    let last = (palette.len() / comps).saturating_sub(1);
    match comps {
        1 => {
            let out: Vec<u8> = indices
                .iter()
                .map(|&i| palette[(usize::from(i)).min(last)])
                .collect();
            from_raw_gray(width, height, out)
        }
        3 => {
            let mut out = Vec::with_capacity(indices.len() * 3);
            for &i in &indices {
                let at = (usize::from(i)).min(last) * 3;
                out.extend_from_slice(&palette[at..at + 3]);
            }
            from_raw_rgb(width, height, out)
        }
        other => Err(format!("unsupported Indexed component count {other}")),
    }
}

/// Resolve the `[/Indexed base hival lookup]` color-space array of an image
/// XObject: returns `(base component count, palette bytes)`, with the palette
/// zero-padded to exactly `(hival + 1) * comps` bytes (some producers truncate
/// the table; Acrobat treats missing entries as 0) and a `DeviceCMYK` base
/// already converted to RGB so the caller only sees 1- or 3-component entries.
fn indexed_palette(doc: &Document, space: &Object) -> Result<(usize, Vec<u8>), String> {
    let deref = |obj: &'_ Object| -> Result<Object, String> {
        doc.dereference(obj)
            .map(|(_, o)| o.clone())
            .map_err(|e| format!("resolve Indexed color space: {e}"))
    };
    let arr = space
        .as_array()
        .map_err(|_| "Indexed /ColorSpace is not an array".to_string())?;
    if arr.len() < 4 {
        return Err(format!(
            "Indexed color space array has {} elements, expected 4",
            arr.len()
        ));
    }

    // Base color space: a name, or an array whose head names the family
    // ([/ICCBased <stream>], [/CalRGB <dict>], ...).
    let base = deref(&arr[1])?;
    let (base_name, base_arr): (Vec<u8>, Option<&[Object]>) = match &base {
        Object::Name(n) => (n.clone(), None),
        Object::Array(a) => {
            let head = a
                .first()
                .and_then(|o| o.as_name().ok())
                .ok_or_else(|| "Indexed base color-space array has no name".to_string())?;
            (head.to_vec(), Some(a.as_slice()))
        }
        _ => return Err("unsupported Indexed base color space object".to_string()),
    };
    let comps: usize = match base_name.as_slice() {
        b"DeviceGray" | b"CalGray" | b"G" => 1,
        b"DeviceRGB" | b"CalRGB" | b"RGB" => 3,
        b"DeviceCMYK" | b"CMYK" => 4,
        b"ICCBased" => {
            // /N of the ICC profile stream: 1, 3, or 4 components.
            let profile = base_arr
                .and_then(|a| a.get(1))
                .ok_or_else(|| "ICCBased Indexed base without a profile stream".to_string())?;
            let profile = deref(profile)?;
            let n = profile
                .as_stream()
                .ok()
                .and_then(|s| s.dict.get(b"N").ok())
                .and_then(|o| o.as_i64().ok())
                .ok_or_else(|| "ICCBased Indexed base without /N".to_string())?;
            usize::try_from(n)
                .ok()
                .filter(|n| [1, 3, 4].contains(n))
                .ok_or_else(|| {
                    format!("ICCBased Indexed base with unsupported component count {n}")
                })?
        }
        other => {
            return Err(format!(
                "unsupported Indexed base color space {}",
                String::from_utf8_lossy(other)
            ));
        }
    };

    // hival: the maximum valid index. Indexed images are at most 8 bpc, so a
    // conforming hival fits in a byte; clamp a hostile value rather than let it
    // size the padded palette allocation below.
    let hival = deref(&arr[2])?
        .as_i64()
        .map_err(|_| "Indexed hival is not an integer".to_string())?;
    if !(0..=255).contains(&hival) {
        return Err(format!("Indexed hival {hival} outside 0..=255"));
    }
    #[allow(clippy::cast_sign_loss)] // 0..=255 checked above
    let entries = hival as usize + 1;

    // Lookup table: a (possibly hex) string, or a stream of the packed bytes.
    let lookup = deref(&arr[3])?;
    let mut palette: Vec<u8> = match &lookup {
        Object::String(bytes, _) => bytes.clone(),
        Object::Stream(s) => s
            .decompressed_content()
            .map_err(|e| format!("inflate Indexed palette stream: {e}"))?,
        _ => return Err("Indexed palette is neither a string nor a stream".to_string()),
    };
    palette.resize(entries * comps, 0);

    // A CMYK palette is converted once, per entry, so the pixel loop only ever
    // sees gray or RGB (adequate-for-OCR conversion, same as `cmyk8_to_rgb`).
    if comps == 4 {
        let rgb = cmyk8_to_rgb(&palette, u32::try_from(entries).unwrap_or(1), 1)?;
        return Ok((3, rgb.into_raw()));
    }
    Ok((comps, palette))
}

/// Unpack MSB-first, byte-padded-row index samples (1/2/4/8 bpc — the only
/// legal depths for `/Indexed` images) to one `u8` index per pixel.
fn unpack_indices(samples: &[u8], width: u32, height: u32, bpc: i64) -> Result<Vec<u8>, String> {
    let bits: usize = match bpc {
        1 | 2 | 4 | 8 => usize::try_from(bpc).expect("bpc in 1..=8"),
        other => {
            return Err(format!(
                "unsupported bits-per-component {other} for Indexed"
            ));
        }
    };
    let (w, h) = (width as usize, height as usize);
    let row_bits = w
        .checked_mul(bits)
        .ok_or("packed sample row size overflow")?;
    let row_bytes = row_bits.div_ceil(8);
    if samples.len()
        < row_bytes
            .checked_mul(h)
            .ok_or("packed sample size overflow")?
    {
        return Err("indexed sample count does not match image dimensions".to_string());
    }
    let mask = if bits == 8 { 0xFF } else { (1u8 << bits) - 1 };
    let mut out = Vec::with_capacity(w * h);
    for y in 0..h {
        let row = &samples[y * row_bytes..];
        for x in 0..w {
            let bit = x * bits;
            out.push((row[bit / 8] >> (8 - bits - bit % 8)) & mask);
        }
    }
    Ok(out)
}

/// Decode a CCITT Group 4 (T.6) fax image XObject to an 8-bpc gray image.
///
/// The dispatcher selects Group 4 for `/K < 0`. `/BlackIs1`
/// flips the 0=black / 255=white convention.
fn decode_ccitt_g4(
    bytes: &[u8],
    parms: Option<&lopdf::Dictionary>,
    width: u32,
    height: u32,
) -> Result<DynamicImage, String> {
    use fax::Color;
    use fax::decoder::{decode_g4, pels};

    let param_i64 = |key: &[u8], default: i64| -> i64 {
        parms
            .and_then(|p| p.get(key).ok())
            .and_then(|o| o.as_i64().ok())
            .unwrap_or(default)
    };
    let columns = u16::try_from(param_i64(b"Columns", 1728)).unwrap_or(1728);
    let black_is_1 = parms
        .and_then(|p| p.get(b"BlackIs1").ok())
        .and_then(|o| o.as_bool().ok())
        .unwrap_or(false);

    let cols = if columns == 0 {
        u16::try_from(width).unwrap_or(1728)
    } else {
        columns
    };
    let (black, white) = if black_is_1 {
        (255u8, 0u8)
    } else {
        (0u8, 255u8)
    };
    let rows_hint = u16::try_from(height).ok().filter(|&h| h != 0);

    // Grow as the decode emits lines; do NOT pre-reserve from the declared
    // `/Height`, which is an attacker-controlled `u32` (`cols * height` could
    // reserve hundreds of TB and abort). The real output is bounded by the actual
    // G4 stream — `decode_g4` stops at end-of-data or `rows_hint` rows.
    let mut out: Vec<u8> = Vec::new();
    decode_g4(bytes.iter().copied(), cols, rows_hint, |line| {
        out.extend(pels(line, cols).map(|c| match c {
            Color::Black => black,
            Color::White => white,
        }));
    })
    .ok_or_else(|| "CCITT Group 4 decode failed".to_string())?;

    let decoded_rows = u32::try_from(out.len() / usize::from(cols).max(1)).unwrap_or(0);
    from_raw_gray(u32::from(cols), decoded_rows, out)
}

/// The page's `/Rotate` (an inheritable multiple of 90, clockwise), normalized
/// to `0 | 90 | 180 | 270`.
fn page_rotation(doc: &Document, page_id: ObjectId) -> i64 {
    inherited(doc, page_id, b"Rotate")
        .and_then(|o| o.as_i64().ok())
        .unwrap_or(0)
        .rem_euclid(360)
}

/// Apply a clockwise rotation (0/90/180/270) to the rendered page.
fn apply_rotation(img: DynamicImage, degrees: i64) -> DynamicImage {
    match degrees {
        90 => DynamicImage::ImageRgba8(image::imageops::rotate90(&img)),
        180 => DynamicImage::ImageRgba8(image::imageops::rotate180(&img)),
        270 => DynamicImage::ImageRgba8(image::imageops::rotate270(&img)),
        _ => img,
    }
}

/// Resolve an inheritable page attribute, walking `/Parent` (bounded against a
/// cyclic page tree).
fn inherited<'a>(doc: &'a Document, mut id: ObjectId, key: &[u8]) -> Option<&'a Object> {
    for _ in 0..64 {
        let dict = doc.get_dictionary(id).ok()?;
        if let Ok(value) = dict.get(key) {
            return Some(value);
        }
        id = dict.get(b"Parent").and_then(Object::as_reference).ok()?;
    }
    None
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn looks_like_pdf_by_extension() {
        assert!(looks_like_pdf(Path::new("/x/y/scan.pdf")));
        assert!(looks_like_pdf(Path::new("/x/y/scan.PDF")));
        assert!(!looks_like_pdf(Path::new("/x/y/page.png")));
        // Missing file, no .pdf extension -> not a PDF (no panic).
        assert!(!looks_like_pdf(Path::new("/no/such/file.bin")));
    }

    #[test]
    fn looks_like_pdf_bytes_by_magic() {
        assert!(looks_like_pdf_bytes(b"%PDF-1.5\n..."));
        assert!(!looks_like_pdf_bytes(b"\x89PNG\r\n\x1a\n"));
        assert!(!looks_like_pdf_bytes(b"%PDF")); // truncated magic
        assert!(!looks_like_pdf_bytes(b""));
    }

    /// `from_bytes(read(file))` must produce byte-identical page rasters to
    /// `open(file)` — the two constructors share every line after the parser
    /// entry, and this pins that contract for the wasm boundary that rides
    /// `from_bytes`.
    #[test]
    fn from_bytes_renders_identically_to_open() {
        use image::{ImageBuffer, Rgb};
        use lopdf::{Stream, dictionary};
        use std::io::Cursor;

        let (w, h) = (24u32, 18u32);
        let src = DynamicImage::ImageRgb8(ImageBuffer::from_fn(w, h, |x, y| {
            Rgb([(x * 10) as u8, (y * 13) as u8, 200])
        }));
        let mut jpeg = Vec::new();
        src.write_to(&mut Cursor::new(&mut jpeg), image::ImageFormat::Jpeg)
            .expect("encode jpeg");
        let image = Stream::new(
            dictionary! {
                "Type" => "XObject",
                "Subtype" => "Image",
                "Width" => i64::from(w),
                "Height" => i64::from(h),
                "ColorSpace" => "DeviceRGB",
                "BitsPerComponent" => 8,
                "Filter" => "DCTDecode",
            },
            jpeg,
        )
        .with_compression(false);
        let path = build_single_page_pdf(Some(image));

        let by_path = PdfPages::open(&path).expect("open by path");
        let bytes = std::fs::read(&path).expect("read pdf bytes");
        assert!(looks_like_pdf_bytes(&bytes));
        let by_bytes = PdfPages::from_bytes(&bytes).expect("open from bytes");

        assert_eq!(by_path.len(), by_bytes.len());
        let a = by_path.render(0).expect("render by path");
        let b = by_bytes.render(0).expect("render from bytes");
        assert_eq!((a.width(), a.height()), (b.width(), b.height()));
        assert_eq!(
            a.to_rgb8().into_raw(),
            b.to_rgb8().into_raw(),
            "open() and from_bytes() rasters must be byte-identical"
        );
        std::fs::remove_file(&path).expect("remove input after both documents are loaded");
        let source_digest: [u8; 32] = Sha256::digest(&bytes).into();
        let stored = by_path
            .selectable_text(0)
            .expect("extract after input removal");
        assert_eq!(stored.source_sha256, source_digest);
        assert_eq!(stored, by_bytes.selectable_text(0).unwrap());
    }

    /// Junk bytes must surface the precise parse error, not a panic; an empty
    /// but well-formed document must report "has no pages".
    #[test]
    fn from_bytes_rejects_junk_with_named_error() {
        let Err(err) = PdfPages::from_bytes(b"not a pdf at all") else {
            panic!("junk must error");
        };
        assert!(err.to_string().contains("parse PDF bytes"), "got: {err}");
    }

    #[test]
    fn painted_icc_scans_use_device_alternates_and_clip_component_ranges() {
        let pages =
            PdfPages::from_bytes(include_bytes!("../tests/fixtures/scan_icc_alternates.pdf"))
                .unwrap();
        assert_eq!(pages.len(), 6);
        // The grayscale and RGB pages embed matrix/TRC display profiles.
        let gray = pages.render(0).unwrap().into_luma8().into_raw();
        assert_eq!(gray, [64, 128, 191]); // Range supplies the default Decode.
        let rgb = pages.render(1).unwrap().into_rgb8().into_raw();
        assert_eq!(rgb, [191, 12, 34, 64, 56, 78]); // Invert, then clip red.
        let cmyk = pages.render(2).unwrap().into_rgb8().into_raw();
        assert_eq!(cmyk, [255, 255, 255, 0, 0, 0]); // /N 4 defaults to DeviceCMYK.
        for (page, message) in [
            (3, "Alternate has 3 components but N is 1"),
            (4, "unsupported non-device ICCBased Alternate"),
            (5, "reversed ICCBased Range"),
        ] {
            let err = pages.render(page).unwrap_err();
            assert!(err.to_string().contains(message), "{err}");
        }
    }

    #[test]
    fn painted_flate_and_lzw_scans_reconstruct_predictor_rows() {
        let pages =
            PdfPages::from_bytes(include_bytes!("../tests/fixtures/scan_predictors.pdf")).unwrap();
        assert_eq!(pages.len(), 6);
        let gray = |i| pages.render(i).unwrap().into_luma8().into_raw();
        let rgb = |i| pages.render(i).unwrap().into_rgb8().into_raw();
        assert_eq!(gray(0), [0, 1, 2]); // TIFF differences carry across bytes.
        assert_eq!(gray(1), [17, 34, 51, 68, 85, 102]); // Hex + Flate + packed PNG.
        assert_eq!(rgb(2), [255, 0, 85, 85, 170, 0, 0, 85, 255]); // packed TIFF + LZW
        assert_eq!(
            rgb(3),
            [
                20, 100, 70, 30, 90, 110, 11, 99, 89, 25, 81, 120, 22, 11, 99, 33, 55, 77, 19, 9,
                88, 34, 54, 72, 200, 0, 1, 22, 220, 78,
            ]
        ); // all five PNG tags, three bytes per pixel
        let err = pages.render(4).unwrap_err();
        assert!(
            err.to_string().contains("invalid PNG predictor tag 7"),
            "{err}"
        );
        let err = pages.render(5).unwrap_err();
        assert!(
            err.to_string().contains("truncated TIFF predictor row"),
            "{err}"
        );
    }

    #[test]
    fn painted_scans_map_components_before_palette_lookup_and_color_conversion() {
        let pages =
            PdfPages::from_bytes(include_bytes!("../tests/fixtures/scan_decode_samples.pdf"))
                .unwrap();
        assert_eq!(pages.len(), 7);
        let gray = |i| pages.render(i).unwrap().into_luma8().into_raw();
        let rgb = |i| pages.render(i).unwrap().into_rgb8().into_raw();
        assert_eq!(gray(0), [255, 0, 255, 0, 255, 0, 255, 255, 255, 0]);
        assert_eq!(rgb(1), [0, 0, 85, 255, 255, 170]); // two padded RGB rows
        assert_eq!(rgb(2), [0, 0, 0, 255, 255, 255]); // invert K before CMYK -> RGB
        assert_eq!(gray(3), [34, 204, 85]); // ignore the last padding nibble
        assert_eq!(rgb(4), [255, 255, 0, 255, 255, 0, 119, 170, 0, 17, 34, 51]);
        assert_eq!(gray(5), [0, 64]); // low-order bits matter to this Decode range
        let err = pages.render(6).unwrap_err();
        assert!(
            err.to_string().contains("3 pairs for 1 components"),
            "{err}"
        );
    }

    #[test]
    fn jpeg_decode_remaps_only_the_requested_component() {
        use lopdf::Object;
        let original = jpeg_xobject();
        let mut complemented = original.clone();
        complemented.dict.set(
            "Decode",
            Object::Array(
                [1, 0, 0, 1, 0, 1]
                    .into_iter()
                    .map(Object::Integer)
                    .collect(),
            ),
        );
        let path = build_multi_page_pdf(&[Some(original), Some(complemented)]);
        let pages = PdfPages::open(&path).unwrap();
        let a = pages.render(0).unwrap().into_rgb8();
        let b = pages.render(1).unwrap().into_rgb8();
        for (source, result) in a.pixels().zip(b.pixels()) {
            assert_eq!(result.0, [255 - source[0], source[1], source[2]]);
        }
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn bilevel_unpacks_msb_first() {
        // 8x1: 0b1010_0000 -> px0=255, px1=0, px2=255, rest 0.
        let img =
            raw_samples_to_image(vec![0b1010_0000], 8, 1, 1, "DeviceGray", &[]).expect("bilevel");
        let gray = img.to_luma8();
        assert_eq!(gray.get_pixel(0, 0).0[0], 255);
        assert_eq!(gray.get_pixel(1, 0).0[0], 0);
        assert_eq!(gray.get_pixel(2, 0).0[0], 255);
        assert_eq!(gray.get_pixel(3, 0).0[0], 0);
    }

    #[test]
    fn cmyk_pure_black_and_white() {
        // pixel0 = pure K (black), pixel1 = all-zero (white).
        let rgb = cmyk8_to_rgb(&[0, 0, 0, 255, 0, 0, 0, 0], 2, 1).expect("cmyk");
        assert_eq!(rgb.get_pixel(0, 0).0, [0, 0, 0]);
        assert_eq!(rgb.get_pixel(1, 0).0, [255, 255, 255]);
    }

    #[test]
    fn rgb_dimension_mismatch_errors() {
        // 3 bytes is not enough for a 2x2 RGB image (needs 12).
        assert!(from_raw_rgb(2, 2, vec![1, 2, 3]).is_err());
    }

    /// A minimal one-page PDF whose only object is a single image XObject — the
    /// shared scaffold for the round-trip tests. `image_xobject` is `None` for a
    /// page with no image (the vector/text case).
    /// A synthetic document whose pages each either carry a full-page image or
    /// carry none. An image-free page is exactly the "born-digital vector page"
    /// the renderer refuses, so this builds a document with real skips in it
    /// without needing a JPEG-2000 fixture.
    pub(crate) fn build_multi_page_pdf(pages_spec: &[Option<lopdf::Stream>]) -> std::path::PathBuf {
        use lopdf::{Object, dictionary};

        let mut doc = lopdf::Document::with_version("1.5");
        let pages_id = doc.new_object_id();
        let mut kids: Vec<Object> = Vec::new();
        for image_xobject in pages_spec {
            let resources = match image_xobject.clone() {
                Some(stream) => {
                    let image_id = doc.add_object(stream);
                    dictionary! { "XObject" => dictionary! { "Im0" => image_id } }
                }
                None => dictionary! {},
            };
            let resources_id = doc.add_object(resources);
            let page_id = doc.add_object(dictionary! {
                "Type" => "Page",
                "Parent" => pages_id,
                "Resources" => resources_id,
                "MediaBox" => vec![0_i64.into(), 0_i64.into(), 100_i64.into(), 100_i64.into()],
            });
            kids.push(page_id.into());
        }
        let count = i64::try_from(pages_spec.len()).expect("page count fits");
        doc.objects.insert(
            pages_id,
            Object::Dictionary(dictionary! {
                "Type" => "Pages",
                "Kids" => kids,
                "Count" => count,
            }),
        );
        let catalog_id = doc.add_object(dictionary! {
            "Type" => "Catalog",
            "Pages" => pages_id,
        });
        doc.trailer.set("Root", catalog_id);

        use std::sync::atomic::{AtomicU32, Ordering};
        static SEQ: AtomicU32 = AtomicU32::new(0);
        let path = std::env::temp_dir().join(format!(
            "focr_pdf_walk_{}_{}.pdf",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        doc.save(&path).expect("save synthesized pdf");
        path
    }

    /// A small JPEG image XObject, the "this page is a scan" case.
    pub(crate) fn jpeg_xobject() -> lopdf::Stream {
        use image::{ImageBuffer, Rgb};
        use lopdf::{Stream, dictionary};
        use std::io::Cursor;

        let (w, h) = (16u32, 12u32);
        let src = DynamicImage::ImageRgb8(ImageBuffer::from_fn(w, h, |x, _| {
            Rgb([(x * 16) as u8, 64, 128])
        }));
        let mut jpeg = Vec::new();
        src.write_to(&mut Cursor::new(&mut jpeg), image::ImageFormat::Jpeg)
            .expect("encode jpeg");
        Stream::new(
            dictionary! {
                "Type" => "XObject",
                "Subtype" => "Image",
                "Width" => i64::from(w),
                "Height" => i64::from(h),
                "ColorSpace" => "DeviceRGB",
                "BitsPerComponent" => 8,
                "Filter" => "DCTDecode",
            },
            jpeg,
        )
        .with_compression(false)
    }

    fn build_single_page_pdf(image_xobject: Option<lopdf::Stream>) -> std::path::PathBuf {
        use lopdf::{Object, dictionary};

        let mut doc = lopdf::Document::with_version("1.5");
        let pages_id = doc.new_object_id();
        let resources = match image_xobject {
            Some(stream) => {
                let image_id = doc.add_object(stream);
                dictionary! { "XObject" => dictionary! { "Im0" => image_id } }
            }
            None => dictionary! {},
        };
        let resources_id = doc.add_object(resources);
        let page_id = doc.add_object(dictionary! {
            "Type" => "Page",
            "Parent" => pages_id,
            "Resources" => resources_id,
            "MediaBox" => vec![0_i64.into(), 0_i64.into(), 100_i64.into(), 100_i64.into()],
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

        // Unique temp path per call (tests run on parallel threads): pid + a
        // process-wide atomic sequence, not a stack-address pointer.
        use std::sync::atomic::{AtomicU32, Ordering};
        static SEQ: AtomicU32 = AtomicU32::new(0);
        let path = std::env::temp_dir().join(format!(
            "focr_pdf_test_{}_{}.pdf",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        doc.save(&path).expect("save synthesized pdf");
        path
    }

    /// End-to-end through the real `lopdf` parser: synthesize a one-page PDF whose
    /// only XObject is a `DCTDecode` (JPEG) image, reopen it via [`PdfPages`], and
    /// confirm the page renders to an image of the JPEG's dimensions. Exercises
    /// `get_page_images` + the `DCTDecode` dispatch + the JPEG decoder — the
    /// dominant real scanned-PDF path.
    #[test]
    fn render_dctdecode_pdf_page_decodes_jpeg_xobject() {
        use image::{ImageBuffer, Rgb};
        use lopdf::{Stream, dictionary};
        use std::io::Cursor;

        let (w, h) = (16u32, 12u32);
        let src = DynamicImage::ImageRgb8(ImageBuffer::from_fn(w, h, |x, _| {
            Rgb([(x * 16) as u8, 64, 128])
        }));
        let mut jpeg = Vec::new();
        src.write_to(&mut Cursor::new(&mut jpeg), image::ImageFormat::Jpeg)
            .expect("encode jpeg");

        let image = Stream::new(
            dictionary! {
                "Type" => "XObject",
                "Subtype" => "Image",
                "Width" => i64::from(w),
                "Height" => i64::from(h),
                "ColorSpace" => "DeviceRGB",
                "BitsPerComponent" => 8,
                "Filter" => "DCTDecode",
            },
            jpeg,
        )
        .with_compression(false);
        let path = build_single_page_pdf(Some(image));

        let pages = PdfPages::open(&path).expect("open synthesized pdf");
        assert_eq!(pages.len(), 1);
        let page = pages.render(0).expect("render dct page");
        // The JPEG decoder reports the encoded dimensions back unchanged.
        assert_eq!((page.width(), page.height()), (w, h));

        let _ = std::fs::remove_file(&path);
    }

    /// A page with no image XObject (a vector/text page) must surface the precise,
    /// actionable [`FocrError::InputDecode`] rather than rendering garbage.
    #[test]
    fn render_image_free_page_errors_clearly() {
        let path = build_single_page_pdf(None);
        let pages = PdfPages::open(&path).expect("open synthesized pdf");
        assert_eq!(pages.len(), 1);
        let err = pages.render(0).expect_err("vector page must error");
        let msg = err.to_string();
        assert!(
            msg.contains("no image XObject"),
            "expected an actionable no-image message, got: {msg}"
        );
        let _ = std::fs::remove_file(&path);
    }

    /// A crafted image claiming gigapixel dimensions must be rejected by the
    /// dimension guard BEFORE any per-pixel allocation (no 280 TB reserve / no
    /// `width*height` overflow), regardless of the (never-reached) codec content.
    #[test]
    fn oversized_pdf_image_is_rejected_before_allocation() {
        use lopdf::{Stream, dictionary};

        let image = Stream::new(
            dictionary! {
                "Type" => "XObject",
                "Subtype" => "Image",
                "Width" => 100_000_i64,
                "Height" => 100_000_i64, // 1e10 px, far over the 1 Gpx cap
                "ColorSpace" => "DeviceRGB",
                "BitsPerComponent" => 8,
                "Filter" => "DCTDecode",
            },
            vec![0u8; 16], // dummy content; the guard fires before it is touched
        )
        .with_compression(false);
        let path = build_single_page_pdf(Some(image));
        let err = PdfPages::open(&path)
            .expect("open")
            .render(0)
            .expect_err("oversized image must error");
        assert!(err.to_string().contains("exceed"), "got: {err}");
        let _ = std::fs::remove_file(&path);
    }

    // ReportLab 4.4.9 Canvas.drawImage, default ASCII85 wrapping, one JPEG
    // per page. The dark and light page backgrounds distinguish the two scans.
    #[test]
    fn renders_reportlab_default_jpeg_pages_without_external_conversion() {
        let pages = PdfPages::from_bytes(include_bytes!(
            "../tests/fixtures/reportlab_ascii85_scans.pdf"
        ))
        .unwrap();
        assert_eq!(pages.len(), 2);
        for (idx, background) in [5_u8, 155].into_iter().enumerate() {
            let page = pages.render(idx).unwrap().into_rgb8();
            assert_eq!(page.dimensions(), (12, 8));
            for channel in page.get_pixel(11, 7).0 {
                assert!(channel.abs_diff(background) < 20, "page {idx}: {channel}");
            }
            let [red, green, blue] = page.get_pixel(3, 3).0;
            assert!(red.saturating_sub(green) > 100 && red.saturating_sub(blue) > 100);
        }
    }

    #[test]
    fn ascii_hex_wrapped_jpeg_matches_the_unwrapped_scan() {
        use lopdf::Object;
        let mut stream = jpeg_xobject();
        let expected =
            image::load_from_memory_with_format(&stream.content, image::ImageFormat::Jpeg)
                .unwrap()
                .into_rgb8();
        let mut encoded: String = stream.content.iter().map(|v| format!("{v:02x}")).collect();
        encoded.push('>');
        stream.set_content(encoded.into_bytes());
        stream.dict.set(
            "Filter",
            Object::Array(vec!["ASCIIHexDecode".into(), "DCTDecode".into()]),
        );
        let path = build_single_page_pdf(Some(stream));
        let actual = PdfPages::open(&path)
            .unwrap()
            .render(0)
            .unwrap()
            .into_rgb8();
        assert_eq!(actual, expected);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn flate_wrapped_fax_uses_the_terminal_decode_parameters() {
        use fax::{Color, VecWriter, encoder::Encoder};
        use lopdf::{Object, Stream, dictionary};
        use std::io::Write;
        let mut fax = Encoder::new(VecWriter::new());
        fax.encode_line(
            [Color::White, Color::Black, Color::White, Color::White].into_iter(),
            4,
        )
        .unwrap();
        let g4 = fax.finish().unwrap().finish();
        let mut zlib = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        zlib.write_all(&g4).unwrap();
        let stream = Stream::new(dictionary! {
            "Type" => "XObject", "Subtype" => "Image", "Width" => 4, "Height" => 1,
            "ColorSpace" => "DeviceGray", "BitsPerComponent" => 1,
            "Filter" => Object::Array(vec!["FlateDecode".into(), "CCITTFaxDecode".into()]),
            "DecodeParms" => Object::Array(vec![Object::Null, dictionary! { "K" => -1, "Columns" => 4 }.into()]),
        }, zlib.finish().unwrap()).with_compression(false);
        let mut reversed = stream.clone();
        reversed
            .dict
            .set("Decode", Object::Array(vec![1.into(), 0.into()]));
        reversed.dict.set(
            "DecodeParms",
            Object::Array(vec![
                Object::Null,
                dictionary! { "K" => -1, "Columns" => 4, "BlackIs1" => true }.into(),
            ]),
        );
        let path = build_multi_page_pdf(&[Some(stream), Some(reversed)]);
        let pages = PdfPages::open(&path).unwrap();
        for page in 0..2 {
            let actual = pages.render(page).unwrap().into_luma8();
            assert_eq!(actual.as_raw(), &[255, 0, 255, 255]);
        }
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn malformed_ascii85_is_rejected_before_jpeg_decode() {
        use lopdf::Object;
        let mut stream = jpeg_xobject();
        stream.set_content(b"invalid~~".to_vec());
        stream.dict.set(
            "Filter",
            Object::Array(vec!["ASCII85Decode".into(), "DCTDecode".into()]),
        );
        let path = build_single_page_pdf(Some(stream));
        let err = PdfPages::open(&path).unwrap().render(0).unwrap_err();
        assert!(
            err.to_string()
                .contains("image filter chain /ASCII85Decode"),
            "{err}"
        );
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn valid_wrapper_with_invalid_jpeg_returns_page_decode_error() {
        use lopdf::Object;
        let mut stream = jpeg_xobject();
        stream.set_content(b"4E4F4A504547>".to_vec());
        stream.dict.set(
            "Filter",
            Object::Array(vec!["ASCIIHexDecode".into(), "DCTDecode".into()]),
        );
        let path = build_single_page_pdf(Some(stream));
        let err = PdfPages::open(&path).unwrap().render(0).unwrap_err();
        assert!(
            err.to_string()
                .contains("PDF page 1: JPEG (DCTDecode) decode failed"),
            "{err}"
        );
        let _ = std::fs::remove_file(path);
    }

    /// GH#4 end-to-end: a 1-bpc `[/Indexed /DeviceRGB 1 <000000FFFFFF>]` image —
    /// the exact shape of the reporter's file — must decode by expanding each
    /// packed index bit through the palette, not error "unsupported color space
    /// Indexed".
    #[test]
    fn render_indexed_1bpc_rgb_pdf_page_expands_palette() {
        use lopdf::{Object, Stream, StringFormat, dictionary};

        // 8x2, 1 bpc: row 0 = 0b1010_0000, row 1 = 0b0101_0000 (rows are
        // byte-padded, so each row is exactly one byte here).
        let image = Stream::new(
            dictionary! {
                "Type" => "XObject",
                "Subtype" => "Image",
                "Width" => 8_i64,
                "Height" => 2_i64,
                "ColorSpace" => Object::Array(vec![
                    Object::Name(b"Indexed".to_vec()),
                    Object::Name(b"DeviceRGB".to_vec()),
                    Object::Integer(1),
                    // <000000FFFFFF>: index 0 = black, index 1 = white.
                    Object::String(vec![0, 0, 0, 255, 255, 255], StringFormat::Hexadecimal),
                ]),
                "BitsPerComponent" => 1,
            },
            vec![0b1010_0000, 0b0101_0000],
        )
        .with_compression(false);
        let path = build_single_page_pdf(Some(image));

        let page = PdfPages::open(&path)
            .expect("open")
            .render(0)
            .expect("indexed 1-bpc page renders");
        assert_eq!((page.width(), page.height()), (8, 2));
        let rgb = page.to_rgb8();
        // Row 0: px0 white, px1 black, px2 white...
        assert_eq!(rgb.get_pixel(0, 0).0, [255, 255, 255]);
        assert_eq!(rgb.get_pixel(1, 0).0, [0, 0, 0]);
        assert_eq!(rgb.get_pixel(2, 0).0, [255, 255, 255]);
        // Row 1 is the complement.
        assert_eq!(rgb.get_pixel(0, 1).0, [0, 0, 0]);
        assert_eq!(rgb.get_pixel(1, 1).0, [255, 255, 255]);
        let _ = std::fs::remove_file(&path);
    }

    /// 8-bpc Indexed with a DeviceGray base and the palette in a REFERENCED
    /// stream object (both spec-legal forms the string-palette test does not
    /// cover), plus an out-of-range index that must clamp to hival, not panic.
    #[test]
    fn render_indexed_8bpc_gray_palette_stream_clamps_out_of_range() {
        use lopdf::{Object, Stream, dictionary};

        // Palette: 3 gray entries 10, 128, 250 (hival 2), as a stream object.
        // Build the PDF manually so the palette can live behind a reference.
        let mut doc = lopdf::Document::with_version("1.5");
        let palette_id = doc
            .add_object(Stream::new(dictionary! {}, vec![10u8, 128, 250]).with_compression(false));
        let image = Stream::new(
            dictionary! {
                "Type" => "XObject",
                "Subtype" => "Image",
                "Width" => 4_i64,
                "Height" => 1_i64,
                "ColorSpace" => Object::Array(vec![
                    Object::Name(b"Indexed".to_vec()),
                    Object::Name(b"DeviceGray".to_vec()),
                    Object::Integer(2),
                    Object::Reference(palette_id),
                ]),
                "BitsPerComponent" => 8,
            },
            // Index 9 is past hival=2 and must clamp to entry 2 (250).
            vec![0u8, 1, 2, 9],
        )
        .with_compression(false);
        let image_id = doc.add_object(image);
        let pages_id = doc.new_object_id();
        let resources_id = doc.add_object(dictionary! {
            "XObject" => dictionary! { "Im0" => image_id },
        });
        let page_id = doc.add_object(dictionary! {
            "Type" => "Page",
            "Parent" => pages_id,
            "Resources" => resources_id,
            "MediaBox" => vec![0_i64.into(), 0_i64.into(), 100_i64.into(), 100_i64.into()],
        });
        doc.objects.insert(
            pages_id,
            Object::Dictionary(dictionary! {
                "Type" => "Pages",
                "Kids" => vec![page_id.into()],
                "Count" => 1,
            }),
        );
        let catalog_id = doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages_id });
        doc.trailer.set("Root", catalog_id);
        let path =
            std::env::temp_dir().join(format!("focr_pdf_indexed_gray_{}.pdf", std::process::id()));
        doc.save(&path).expect("save synthesized pdf");

        let page = PdfPages::open(&path)
            .expect("open")
            .render(0)
            .expect("indexed gray page renders");
        let gray = page.to_luma8();
        assert_eq!(
            [
                gray.get_pixel(0, 0).0[0],
                gray.get_pixel(1, 0).0[0],
                gray.get_pixel(2, 0).0[0],
                gray.get_pixel(3, 0).0[0],
            ],
            [10, 128, 250, 250], // last pixel: index 9 clamped to hival entry
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn unpack_indices_handles_all_legal_depths() {
        // 4 bpc, 3px wide: 0xAB 0xC0 -> [0xA, 0xB, 0xC].
        assert_eq!(
            unpack_indices(&[0xAB, 0xC0], 3, 1, 4).expect("4 bpc"),
            vec![0xA, 0xB, 0xC]
        );
        // 2 bpc, 5px wide (row pads to 2 bytes): 0b11_10_01_00, 0b01_000000.
        assert_eq!(
            unpack_indices(&[0b1110_0100, 0b0100_0000], 5, 1, 2).expect("2 bpc"),
            vec![3, 2, 1, 0, 1]
        );
        // 8 bpc is the identity.
        assert_eq!(
            unpack_indices(&[7, 0, 255], 3, 1, 8).expect("8 bpc"),
            vec![7, 0, 255]
        );
        // 16 bpc is not a legal Indexed depth.
        assert!(unpack_indices(&[0, 0], 1, 1, 16).is_err());
        // Truncated sample buffers error rather than panic.
        assert!(unpack_indices(&[0xFF], 8, 2, 1).is_err());
    }

    #[test]
    fn expected_sample_cap_clamps_a_hostile_bit_depth() {
        // A real 16-bit RGB image of these dims: 4 * w*h * 3 comps * 2 bytes.
        assert_eq!(
            expected_sample_cap(1024, 1024, 16, "DeviceRGB"),
            4 * 1024 * 1024 * 3 * 2
        );
        // A crafted /BitsPerComponent must NOT inflate the cap past the 16-bpc
        // figure — an unclamped i64::MAX would saturate `cap` to u64::MAX, which
        // makes bounded_inflate's `take(cap + 1)` effectively unbounded and
        // re-opens the decompression-bomb hole this guard exists to close.
        assert_eq!(
            expected_sample_cap(1024, 1024, i64::MAX, "DeviceRGB"),
            expected_sample_cap(1024, 1024, 16, "DeviceRGB")
        );
        // A zero/negative bit depth clamps UP to 1 (never a zero or giant cap).
        assert_eq!(expected_sample_cap(8, 8, -5, "DeviceGray"), 4 * 8 * 8);
        // Unknown color spaces take the 4-component (CMYK) upper bound.
        assert_eq!(expected_sample_cap(2, 2, 8, "Indexed"), 4 * 2 * 2 * 4);
    }

    #[test]
    fn bounded_inflate_passes_small_streams_and_rejects_a_bomb() {
        use std::io::Write;
        let zlib_of = |n: usize| -> Vec<u8> {
            let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::best());
            enc.write_all(&vec![0u8; n]).expect("encode");
            enc.finish().expect("finish")
        };

        // Inflates within the cap → Ok(Some(bytes)).
        let small = zlib_of(1000);
        let out = bounded_inflate(&small, 4096, 0)
            .expect("no error")
            .expect("inflated");
        assert_eq!(out.len(), 1000);

        // Sized to the stream, the output is one allocation of exactly that size.
        let out = bounded_inflate(&small, 4096, 1000)
            .expect("no error")
            .expect("inflated");
        assert_eq!((out.len(), out.capacity()), (1000, 1000));

        // A ~1000:1 "zip bomb" that inflates far past the cap → Err (the bomb signal),
        // having allocated at most cap + 1 bytes rather than the full inflation.
        // A size hint past the cap is held to the cap.
        let bomb = zlib_of(1_000_000);
        let err = bounded_inflate(&bomb, 4096, u64::MAX).expect_err("bomb must be rejected");
        assert!(err.contains("cap"), "got: {err}");

        // Not standalone zlib -> Ok(None) so the caller can try bounded raw deflate.
        assert!(
            bounded_inflate(b"not a zlib stream", 4096, 0)
                .expect("no error")
                .is_none()
        );
    }

    #[test]
    fn expected_sample_bytes_counts_packed_rows() {
        assert_eq!(
            expected_sample_bytes(1200, 1600, 8, "DeviceRGB"),
            1200 * 1600 * 3
        );
        assert_eq!(
            expected_sample_bytes(1200, 1600, 16, "DeviceGray"),
            1200 * 1600 * 2
        );
        // Sub-byte rows round up per row: 10 one-bit pixels take 2 bytes.
        assert_eq!(expected_sample_bytes(10, 3, 1, "DeviceGray"), 2 * 3);
        assert_eq!(expected_sample_bytes(5, 2, 4, "Indexed"), 3 * 2);
        // An unknown component count plans nothing.
        assert_eq!(expected_sample_bytes(64, 64, 8, "Separation"), 0);
    }
}
