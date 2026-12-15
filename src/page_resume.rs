//! Verified reuse of independent page decodes. Windowed documents use the engine checkpoint.

use super::{FocrError, FocrResult};
use crate::native_engine::{
    DecodeReport, FinishReason, Half, LayoutSpan, PageFinish, RecognizedDocument,
};
use crate::page_source::PageStep;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io::BufRead;

pub(crate) type ReplayPages = BTreeMap<u64, Value>;

pub(crate) fn reusable(report: &DecodeReport) -> bool {
    report.finish_reason == FinishReason::Stop
        && report.decodes == 1
        && report.length_stops == 0
        && report.runaway_stops == 0
        && report.admission_warnings.is_empty()
        && report
            .document
            .as_ref()
            .is_none_or(|doc| doc.page_finish.as_slice() == [PageFinish::Eos])
        && report
            .pages
            .is_none_or(|pages| pages.bodies == 1 && pages.expected == 1)
}

pub(crate) fn raster_sha256(image: &image::DynamicImage) -> String {
    let mut digest = Sha256::new();
    digest.update(image.width().to_le_bytes());
    digest.update(image.height().to_le_bytes());
    digest.update(format!("{:?}", image.color()));
    digest.update(image.as_bytes());
    format!("{:x}", digest.finalize())
}

pub(crate) fn seal(row: &mut Value, raster: &str, report: &DecodeReport) {
    if !reusable(report) {
        return;
    }
    row["raster_sha256"] = raster.into();
    row["decode_report"] = json!(report);
    row["record_sha256"] = format!("{:x}", Sha256::digest(row.to_string().as_bytes())).into();
}

/// Load only certified pages from matching sections. A new visit can be killed
/// before it replays its entire prefix, so earlier matching sections still count.
pub(crate) fn read(mut reader: impl BufRead, key: &str) -> FocrResult<ReplayPages> {
    let mut pages = BTreeMap::new();
    let mut matching = false;
    let mut header = false;
    let mut line = Vec::new();
    loop {
        line.clear();
        if reader
            .read_until(b'\n', &mut line)
            .map_err(|e| FocrError::InputDecode(format!("reading resumable pages: {e}")))?
            == 0
        {
            break;
        }
        let row: Value = match serde_json::from_slice(&line) {
            Ok(v) => v,
            Err(_) if !line.ends_with(b"\n") => break,
            Err(e) => {
                return Err(FocrError::InputDecode(format!(
                    "invalid page-results record: {e}"
                )));
            }
        };
        if row["event"] == "start" {
            header = true;
            matching = row["format"] == crate::page_results::FORMAT
                && row["resume_key"].as_str() == Some(key);
            if !matching {
                pages.clear();
            }
        } else if matching
            && row["event"] == "page"
            && row["status"] == "decoded"
            && let Some(index) = row["input_index"].as_u64()
        {
            if row["record_sha256"].is_string() {
                pages.insert(index, row);
            } else {
                pages.remove(&index);
            }
        }
    }
    if !header || !matching {
        return Err(FocrError::Usage("the last page-results run has no matching resume identity (source, model, executable or settings changed); use recover-pages to export it or start a new stream".into()));
    }
    Ok(pages)
}

pub(crate) fn restore(
    mut row: Value,
    step: PageStep,
    raster: &str,
    size: (u32, u32),
) -> FocrResult<(RecognizedDocument, DecodeReport)> {
    let invalid = || {
        FocrError::FormatMismatch(format!(
            "invalid saved result for source page {}",
            step.source_page
        ))
    };
    let checksum = row
        .as_object_mut()
        .and_then(|obj| obj.remove("record_sha256"))
        .ok_or_else(invalid)?;
    if checksum != format!("{:x}", Sha256::digest(row.to_string().as_bytes()))
        || row["input_index"] != step.index + 1
        || row["source_page"] != step.source_page
        || row["half"].as_str() != step.half.map(Half::as_str)
        || row["width"] != size.0
        || row["height"] != size.1
        || row["raster_sha256"] != raster
    {
        return Err(invalid());
    }
    let report: DecodeReport =
        serde_json::from_value(row["decode_report"].take()).map_err(|_| invalid())?;
    if !reusable(&report) {
        return Err(invalid());
    }
    let layout = row["layout"]
        .as_array()
        .ok_or_else(invalid)?
        .iter()
        .map(LayoutSpan::from_json)
        .collect::<Option<Vec<_>>>()
        .ok_or_else(invalid)?;
    Ok((
        RecognizedDocument {
            markdown: row["markdown"].as_str().ok_or_else(invalid)?.to_owned(),
            raw: row["raw"].as_str().ok_or_else(invalid)?.to_owned(),
            layout,
        },
        report,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::page_results::PageResults;
    use std::path::Path;

    fn stopped() -> DecodeReport {
        serde_json::from_value(
            json!({"finish_reason":"stop","cap":null,"pages":null,"max_length":100,
            "max_positions":512,"decodes":1,"length_stops":0,"runaway_stops":0,"document":null}),
        )
        .unwrap()
    }

    #[test]
    fn only_complete_matching_pages_are_replayed_across_interrupted_sections() {
        let dir = std::env::temp_dir().join(format!("focr-verified-pages-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("run.ndjson");
        let _ = std::fs::remove_file(&file);
        let open =
            |key| PageResults::open(&file, Path::new("book.pdf"), &[], 4, 4, false, Some(key));
        let step = PageStep {
            index: 0,
            source_page: 1,
            half: Some(Half::Left),
        };
        let doc = RecognizedDocument {
            markdown: "title".into(),
            raw: "raw title".into(),
            layout: vec![],
        };
        let image = image::DynamicImage::new_rgb8(3, 4);
        let digest = raster_sha256(&image);
        let stream = open("a").unwrap();
        stream
            .independent(step, &doc, (3, 4), Some((&digest, &stopped())), None)
            .unwrap();
        let mut limited = stopped();
        limited.finish_reason = FinishReason::Length;
        stream
            .independent(
                PageStep { index: 1, ..step },
                &doc,
                (3, 4),
                Some((&digest, &limited)),
                None,
            )
            .unwrap();
        drop(stream);
        let before = std::fs::read(&file).unwrap();
        assert!(open("different").is_err());
        assert_eq!(std::fs::read(&file).unwrap(), before);
        drop(open("a").unwrap());
        let stream = open("a").unwrap();
        let mut pages = stream.reusable_pages().unwrap();
        assert_eq!(pages.len(), 1);
        let row = pages.remove(&1).unwrap();
        assert!(restore(row.clone(), step, "changed pixels", (3, 4)).is_err());
        assert!(
            restore(
                row.clone(),
                PageStep {
                    half: Some(Half::Right),
                    ..step
                },
                &digest,
                (3, 4)
            )
            .is_err()
        );
        let mut corrupt = row.clone();
        corrupt["markdown"] = "altered".into();
        assert!(restore(corrupt, step, &digest, (3, 4)).is_err());
        let (saved, report) = restore(row, step, &digest, (3, 4)).unwrap();
        assert_eq!(saved.markdown, "title");
        assert_eq!(report, stopped());
        drop(stream);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
