//! Lazy document pages from classic TIFF and BigTIFF files.
//!
//! A normal image decoder reads only the first TIFF image directory (IFD).
//! Scanners also store whole documents as linked IFDs. We index that chain
//! without reading any pixels, then expose each selected IFD as the first
//! image through a seekable header overlay. All pixel decoding, color handling,
//! EXIF orientation and image limits stay in the shared image decoder.
//!
//! Only the main IFD chain represents pages; SubIFDs (thumbnails, pyramids and
//! auxiliary images) are not additional pages. A malformed chain is rejected on open;
//! an unsupported or damaged image is a per-page error, so the document walk
//! can skip it and still read later pages. No input bytes are modified.

use std::cell::RefCell;
use std::collections::HashSet;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use image::{DynamicImage, ImageFormat, ImageReader};

use crate::error::{FocrError, FocrResult};

/// Bound the page index independently of the file's size. No pixels are kept
/// here; even at this ceiling the offsets occupy less than one MiB.
const MAX_PAGES: usize = 100_000;

/// Recognize TIFF by its suffix or byte-order/version signature, including
/// extensionless input and BigTIFF. The opener validates the complete header.
#[must_use]
pub fn looks_like_tiff(path: &Path) -> bool {
    if path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("tif") || ext.eq_ignore_ascii_case("tiff"))
    {
        return true;
    }
    let mut signature = [0; 4];
    File::open(path)
        .and_then(|mut file| file.read_exact(&mut signature))
        .is_ok()
        && looks_like_tiff_bytes(&signature)
}

/// TIFF's byte order and version, sufficient for input dispatch.
#[must_use]
pub fn looks_like_tiff_bytes(bytes: &[u8]) -> bool {
    matches!(
        bytes.get(..4),
        Some(b"II\x2a\0" | b"MM\0\x2a" | b"II\x2b\0" | b"MM\0\x2b")
    )
}

/// A TIFF document whose raster memory is bounded by the page being read.
///
/// The open file is retained so a pathname replacement cannot mix the old
/// page index with a different file. Reads are sequential, as [`crate::page_source::PageSource`]
/// is; interior mutability lets figure extraction re-fetch a page after the
/// walk has passed it, without keeping every raster or opening every page.
pub struct TiffPages {
    path: PathBuf,
    file: RefCell<File>,
    ifds: Vec<u64>,
    little_endian: bool,
    big: bool,
}

impl TiffPages {
    /// Index the document's pages without decoding their image data.
    ///
    /// # Errors
    /// [`FocrError::InputDecode`] for unreadable input, an invalid/truncated
    /// directory chain, cycles, or more than 100,000 pages. Cancellation is
    /// checked between directory reads.
    pub fn open(path: &Path) -> FocrResult<Self> {
        let invalid =
            |reason: String| FocrError::InputDecode(format!("TIFF {}: {reason}", path.display()));
        let mut file = File::open(path).map_err(|e| invalid(e.to_string()))?;
        let length = file.metadata().map_err(|e| invalid(e.to_string()))?.len();
        let mut header = [0u8; 16];
        file.read_exact(&mut header[..8])
            .map_err(|e| invalid(e.to_string()))?;
        if !looks_like_tiff_bytes(&header) {
            return Err(invalid("expected a TIFF or BigTIFF header".into()));
        }
        let little_endian = &header[..2] == b"II";
        let big = number(&header[2..4], little_endian) == 43;
        let (header_len, count_size, entry_size, offset_size) = if big {
            file.read_exact(&mut header[8..])
                .map_err(|e| invalid(e.to_string()))?;
            if number(&header[4..6], little_endian) != 8
                || number(&header[6..8], little_endian) != 0
            {
                return Err(invalid(
                    "BigTIFF requires 8-byte offsets and a zero reserved field".into(),
                ));
            }
            (16u64, 8usize, 20u64, 8usize)
        } else {
            (8, 2, 12, 4)
        };
        let mut next = number(&header[offset_size..2 * offset_size], little_endian);
        let mut ifds = Vec::new();
        let mut seen = HashSet::new();
        let mut field = [0u8; 8];
        // TIFF 6.0 §2: u16 count, 12-byte entries, u32 next pointer.
        // BigTIFF: u64 count, 20-byte entries, u64 next pointer. The offsets
        // are absolute, so no image/tag offsets need changing for the view.
        while next != 0 {
            crate::cancel_checkpoint()?;
            if ifds.len() == MAX_PAGES {
                return Err(invalid(format!("exceeds the limit of {MAX_PAGES} pages")));
            }
            if !seen.insert(next) {
                return Err(invalid(format!(
                    "cyclic image directory chain at offset {next}"
                )));
            }
            if next < header_len
                || next
                    .checked_add(count_size as u64)
                    .is_none_or(|end| end > length)
            {
                return Err(invalid(format!(
                    "image directory offset {next} is outside the file"
                )));
            }
            file.seek(SeekFrom::Start(next))
                .map_err(|e| invalid(e.to_string()))?;
            file.read_exact(&mut field[..count_size])
                .map_err(|e| invalid(e.to_string()))?;
            let count = number(&field[..count_size], little_endian);
            let trailer = count
                .checked_mul(entry_size)
                .and_then(|bytes| next.checked_add(count_size as u64)?.checked_add(bytes))
                .filter(|&at| {
                    at.checked_add(offset_size as u64)
                        .is_some_and(|end| end <= length)
                })
                .ok_or_else(|| {
                    invalid(format!(
                        "image directory {} is truncated or oversized",
                        ifds.len() + 1
                    ))
                })?;
            file.seek(SeekFrom::Start(trailer))
                .map_err(|e| invalid(e.to_string()))?;
            file.read_exact(&mut field[..offset_size])
                .map_err(|e| invalid(e.to_string()))?;
            ifds.push(next);
            next = number(&field[..offset_size], little_endian);
        }
        if ifds.is_empty() {
            return Err(invalid("document has no image directories".into()));
        }
        Ok(Self {
            path: path.to_owned(),
            file: RefCell::new(file),
            ifds,
            little_endian,
            big,
        })
    }

    /// Number of source pages, including images whose pixels cannot decode.
    #[must_use]
    pub fn len(&self) -> usize {
        self.ifds.len()
    }

    /// A successfully opened TIFF always contains at least one page.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ifds.is_empty()
    }

    /// Decode 0-based page `index`, applying that page's EXIF orientation.
    ///
    /// # Errors
    /// [`FocrError::InputDecode`] for an out-of-range or damaged page, an
    /// unsupported pixel format/codec, or a page exceeding image limits.
    pub fn render(&self, index: usize) -> FocrResult<DynamicImage> {
        let invalid = |reason: String| {
            FocrError::InputDecode(format!(
                "TIFF {} page {}: {reason}",
                self.path.display(),
                index.saturating_add(1)
            ))
        };
        let &offset = self
            .ifds
            .get(index)
            .ok_or_else(|| invalid(format!("out of range ({} pages)", self.len())))?;
        crate::cancel_checkpoint()?;
        let mut file = self
            .file
            .try_borrow_mut()
            .map_err(|_| invalid("this TIFF is already being read".into()))?;
        file.seek(SeekFrom::Start(0))
            .map_err(|e| invalid(e.to_string()))?;
        let pointer = if self.little_endian {
            offset.to_le_bytes()
        } else {
            offset.to_be_bytes()
        };
        let pointer = if !self.big && !self.little_endian {
            let mut short = [0u8; 8];
            short[..4].copy_from_slice(&pointer[4..]);
            short
        } else {
            pointer
        };
        let reader = FirstIfdReader {
            inner: &mut *file,
            position: 0,
            field_start: if self.big { 8 } else { 4 },
            pointer,
        };
        let reader = ImageReader::with_format(BufReader::new(reader), ImageFormat::Tiff);
        let image = crate::preprocess::decode_reader(reader).map_err(|e| invalid(e.to_string()))?;
        crate::cancel_checkpoint()?;
        Ok(image)
    }
}

/// Interpret only the small integer fields used by the directory index.
fn number(bytes: &[u8], little_endian: bool) -> u64 {
    if little_endian {
        bytes
            .iter()
            .rev()
            .fold(0, |n, &byte| (n << 8) | u64::from(byte))
    } else {
        bytes.iter().fold(0, |n, &byte| (n << 8) | u64::from(byte))
    }
}

/// Overlay the first-IFD pointer on reads, including reads that split the
/// field or revisit the header. Every other byte retains its absolute offset.
struct FirstIfdReader<R> {
    inner: R,
    position: u64,
    field_start: u64,
    pointer: [u8; 8],
}

impl<R: Read> Read for FirstIfdReader<R> {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        let start = self.position;
        let count = self.inner.read(bytes)?;
        self.position += count as u64;
        let begin = start.max(self.field_start);
        let end = self.position.min(2 * self.field_start);
        if begin < end {
            let dst = (begin - start) as usize..(end - start) as usize;
            let src = (begin - self.field_start) as usize..(end - self.field_start) as usize;
            bytes[dst].copy_from_slice(&self.pointer[src]);
        }
        Ok(count)
    }
}

impl<R: Seek> Seek for FirstIfdReader<R> {
    fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
        self.position = self.inner.seek(position)?;
        Ok(self.position)
    }
}

#[cfg(test)]
#[path = "../tests/support/tiff.rs"]
mod fixtures;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::page_source::{PageSource, WalkCursor};
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn write_fixture(bytes: &[u8]) -> PathBuf {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "focr_tiff_{}_{}.tiff",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::write(&path, bytes).expect("write TIFF");
        path
    }

    fn book(big: bool, little: bool) -> Vec<u8> {
        fixtures::grayscale(
            &[
                (2, 3, 1, &[10, 20, 30, 40, 50, 60]),
                (2, 3, 6, &[1, 2, 3, 4, 5, 6]),
                (1, 2, 1, &[200, 240]),
            ],
            big,
            little,
        )
    }

    #[test]
    fn every_tiff_page_decodes_in_both_byte_orders_and_bigtiff() {
        for big in [false, true] {
            for little in [false, true] {
                let bytes = book(big, little);
                let path = write_fixture(&bytes);
                let pages = TiffPages::open(&path).expect("index all pages");
                assert_eq!(pages.len(), 3);
                assert!(!pages.is_empty());
                assert_eq!(
                    pages.render(0).unwrap().to_luma8().as_raw(),
                    &[10, 20, 30, 40, 50, 60]
                );
                let rotated = pages.render(1).expect("page-local orientation");
                assert_eq!((rotated.width(), rotated.height()), (3, 2));
                assert_eq!(rotated.to_luma8().as_raw(), &[5, 3, 1, 6, 4, 2]);
                assert_eq!(pages.render(2).unwrap().to_luma8().as_raw(), &[200, 240]);
                assert_eq!(
                    pages.render(0).unwrap().to_luma8().as_raw(),
                    &[10, 20, 30, 40, 50, 60]
                );
                assert!(pages.render(3).unwrap_err().to_string().contains("3 pages"));
                assert_eq!(
                    std::fs::read(path).unwrap(),
                    bytes,
                    "the header overlay never writes the input"
                );
            }
        }
    }

    #[test]
    fn tiff_selection_resume_and_figure_refetch_share_source_page_numbers() {
        let path = write_fixture(&book(false, true));
        let mut source = PageSource::open(&path)
            .unwrap()
            .select(Some("3,2,3"))
            .unwrap();
        assert_eq!((source.source_len(), source.len()), (3, 2));
        let first = source.next().expect("selected page 2");
        assert_eq!(first.source_page, 2);
        assert_eq!(
            first.raster.unwrap().to_luma8().as_raw(),
            &[5, 3, 1, 6, 4, 2]
        );
        let map = source.page_map().to_vec();
        let mut resumed = PageSource::tiff(&path)
            .unwrap()
            .select(Some("2-3"))
            .unwrap();
        resumed
            .seek(first.walk, map)
            .expect("resume without reading old pixels");
        let last = resumed.next().unwrap();
        assert_eq!((last.index, last.source_page), (1, 3));
        assert_eq!(last.raster.unwrap().to_luma8().as_raw(), &[200, 240]);
        assert!(resumed.next().is_none());
        assert_eq!(
            resumed.fetch(2, None).unwrap().to_luma8().as_raw(),
            &[5, 3, 1, 6, 4, 2]
        );
        assert!(
            PageSource::tiff(&path)
                .unwrap()
                .select(Some("4"))
                .err()
                .unwrap()
                .to_string()
                .contains("3 page(s)")
        );
    }

    #[test]
    fn tiff_spread_resume_restores_the_held_right_half() {
        let white = vec![255; 8 * 4];
        let path = write_fixture(&fixtures::grayscale(&[(8, 4, 1, &white)], false, true));
        let mut source = PageSource::tiff(&path).unwrap().split_spreads(true);
        let left = source.next().unwrap();
        assert_eq!(left.half, Some(crate::Half::Left));
        assert_eq!(
            left.walk,
            WalkCursor {
                next: 1,
                held: true
            }
        );
        let map = source.page_map().to_vec();
        let right = source.next().unwrap().raster.unwrap();
        let mut resumed = PageSource::tiff(&path).unwrap().split_spreads(true);
        resumed.seek(left.walk, map).unwrap();
        let resumed_right = resumed.next().unwrap();
        assert_eq!(resumed_right.half, Some(crate::Half::Right));
        assert_eq!(resumed_right.raster.unwrap(), right);
        assert_eq!(resumed.fetch(1, Some(crate::Half::Right)).unwrap(), right);
    }

    #[test]
    fn damaged_tiff_pixels_are_lazy_page_errors_and_later_pages_survive() {
        let mut bytes = book(false, true);
        // The second IFD's StripOffsets points beyond EOF. Its directory
        // remains readable, and neither opening nor selecting another page
        // should try to decode these pixels.
        let value = 8 + 126 + 2 + 5 * 12 + 8;
        bytes[value..value + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        let path = write_fixture(&bytes);
        let mut source = PageSource::tiff(&path).expect("index does not decode pixels");
        let read = source
            .read_pages(|image| Ok(image.to_luma8().into_raw()), &mut |_| {})
            .unwrap();
        assert_eq!(
            read.pages.iter().map(|p| p.source_page).collect::<Vec<_>>(),
            [1, 3]
        );
        assert_eq!(read.skipped.len(), 1);
        assert_eq!(read.skipped[0].page, 2);
        assert!(read.skipped[0].reason.contains("page 2"));
        let selected = PageSource::tiff(&path)
            .unwrap()
            .select(Some("1,3"))
            .unwrap();
        assert!(selected.into_iter().all(|item| item.raster.is_ok()));
    }

    #[test]
    fn unsupported_first_tiff_page_does_not_hide_later_valid_pages() {
        let mut bytes = book(false, true);
        let compression = 8 + 2 + 3 * 12 + 8;
        bytes[compression..compression + 2].copy_from_slice(&u16::MAX.to_le_bytes());
        let path = write_fixture(&bytes);
        let mut source = PageSource::tiff(&path).unwrap();
        assert!(source.next().unwrap().raster.is_err());
        assert!(source.next().unwrap().raster.is_ok());
        assert!(source.next().unwrap().raster.is_ok());
    }

    #[test]
    fn one_image_per_path_sources_never_silently_drop_tiff_pages() {
        let path = write_fixture(&book(false, true));
        let mut source = PageSource::images(vec![path]).unwrap();
        let error = source.next().unwrap().raster.unwrap_err();
        assert!(error.to_string().contains("3 TIFF pages"));
        assert!(error.to_string().contains("PageSource::tiff"));
        let single = write_fixture(&fixtures::grayscale(&[(2, 1, 1, &[3, 8])], false, true));
        let mut source = PageSource::images(vec![single]).unwrap();
        assert_eq!(
            source.next().unwrap().raster.unwrap().to_luma8().as_raw(),
            &[3, 8]
        );
    }

    #[test]
    fn malformed_tiff_chains_are_refused_before_any_pixel_allocation() {
        let mut cyclic = book(false, true);
        cyclic[8 + 2 + 120..8 + 2 + 124].copy_from_slice(&8u32.to_le_bytes());
        let mut enormous = book(true, true);
        enormous[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
        let mut outside = book(false, true);
        outside[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
        let mut wrong_big = book(true, true);
        wrong_big[4] = 4;
        for (bytes, message) in [
            (cyclic, "cyclic"),
            (enormous, "truncated or oversized"),
            (outside, "outside the file"),
            (wrong_big, "8-byte offsets"),
            (vec![0; 8], "expected a TIFF"),
        ] {
            let result = TiffPages::open(&write_fixture(&bytes));
            let error = result.err().expect("must refuse a malformed chain");
            assert_eq!(error.exit_code(), crate::error::EXIT_INPUT_DECODE);
            assert!(error.to_string().contains(message), "{error}");
        }
    }

    #[test]
    fn tiff_pixel_resource_limits_apply_before_decode() {
        let mut bytes = book(false, true);
        // A tiny file claiming a 2^31-wide first page must not allocate its
        // alleged raster. Later small pages remain usable.
        let width = 8 + 2 + 8;
        bytes[width..width + 4].copy_from_slice(&(1u32 << 31).to_le_bytes());
        let path = write_fixture(&bytes);
        let pages = TiffPages::open(&path).unwrap();
        assert!(pages.render(0).is_err());
        assert!(pages.render(2).is_ok());
    }

    #[test]
    fn tiff_header_overlay_survives_short_reads_and_seeks() {
        let bytes: Vec<u8> = (0..32).collect();
        let mut reader = FirstIfdReader {
            inner: io::Cursor::new(&bytes),
            position: 0,
            field_start: 4,
            pointer: [100, 101, 102, 103, 0, 0, 0, 0],
        };
        let mut read = Vec::new();
        let mut one = [0];
        while reader.read(&mut one).unwrap() != 0 {
            read.push(one[0]);
        }
        let mut expected = bytes.clone();
        expected[4..8].copy_from_slice(&[100, 101, 102, 103]);
        assert_eq!(read, expected);
        reader.seek(SeekFrom::Start(5)).unwrap();
        let mut chunk = [0; 6];
        reader.read_exact(&mut chunk).unwrap();
        assert_eq!(chunk, [101, 102, 103, 8, 9, 10]);
    }
}
