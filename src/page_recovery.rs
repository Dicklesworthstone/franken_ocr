//! Recover an individual run from the append-only document page stream.

use std::collections::BTreeMap;
use std::io::BufRead;

use serde_json::{Value, json};

use crate::{FocrError, FocrResult};

#[derive(Default)]
pub(crate) struct RecoveredRun {
    number: usize,
    header: Value,
    pages: BTreeMap<u64, Value>,
    skipped: Vec<Value>,
    end: Option<Value>,
}

impl RecoveredRun {
    pub(crate) fn markdown(&self) -> String {
        self.pages
            .values()
            .map(|page| {
                page["markdown"]
                    .as_str()
                    .or_else(|| page["raw"].as_str())
                    .expect("validated page")
                    .trim_end()
            })
            .collect::<Vec<_>>()
            .join("\n\n")
    }

    pub(crate) fn json(&self) -> Value {
        json!({
            "format": "focr.recovered-document.v1", "run": self.number, "start": self.header,
            "outcome": self.end.as_ref().map_or("unfinished", |e| e["outcome"].as_str().unwrap_or("unknown")),
            "end": self.end, "markdown": self.markdown(),
            "pages": self.pages.values().collect::<Vec<_>>(), "skipped": self.skipped,
        })
    }

    fn add(&mut self, row: Value) -> Result<(), &'static str> {
        if self.end.is_some() {
            return Err("record after the end of a run");
        }
        match row["event"].as_str() {
            Some("end") if row["outcome"].is_string() && row["exit_code"].is_number() => {
                self.end = Some(row);
            }
            Some("page")
                if row["status"] == "skipped"
                    && row["source_page"].as_u64().is_some_and(|p| p > 0) =>
            {
                self.skipped.push(row);
            }
            Some("page") if row["status"] == "decoded" || row["status"] == "mapped" => {
                let index = row["run_index"]
                    .as_u64()
                    .or_else(|| row["input_index"].as_u64())
                    .filter(|i| *i > 0)
                    .ok_or("invalid logical page index")?;
                let raw = row["raw"].as_str().ok_or("missing raw page text")?;
                if !row["source_page"].is_null()
                    && (row["source_page"].as_u64().is_none_or(|p| p == 0)
                        || !row["markdown"].is_string())
                {
                    return Err("invalid source page or Markdown");
                }
                if let Some(earlier) = self.pages.get(&index) {
                    // v1 emits provisional bodies before it knows their source pages.
                    // Final mappings enrich those same bodies without printing them twice.
                    if row["status"] != "mapped"
                        || !earlier["source_page"].is_null()
                        || row["source_page"].is_null()
                        || earlier["raw"].as_str().map(str::trim) != Some(raw.trim())
                    {
                        return Err("conflicting records for the same logical page");
                    }
                }
                self.pages.insert(index, row);
            }
            _ => return Err("unrecognized page or terminal record"),
        }
        Ok(())
    }
}

/// Default to the latest run with decoded pages. Never mix different run
/// sections, even if their source path happens to match.
pub(crate) fn recover(
    mut reader: impl BufRead,
    selected: Option<usize>,
) -> FocrResult<RecoveredRun> {
    if selected == Some(0) {
        return Err(FocrError::Usage("--run is 1-based".into()));
    }
    let mut current = RecoveredRun::default();
    let mut previous = None;
    let mut bytes = Vec::new();
    let mut line = 0;
    loop {
        bytes.clear();
        if reader
            .read_until(b'\n', &mut bytes)
            .map_err(|e| FocrError::InputDecode(format!("reading page-results: {e}")))?
            == 0
        {
            break;
        }
        line += 1;
        let invalid =
            |why: &str| FocrError::InputDecode(format!("page-results line {line}: {why}"));
        let row: Value = match serde_json::from_slice(&bytes) {
            Ok(row) => row,
            Err(_) if !bytes.ends_with(b"\n") => break,
            Err(e) => return Err(invalid(&e.to_string())),
        };
        if row["event"] == "start" {
            if selected == Some(current.number) {
                return Ok(current);
            }
            if row["format"] != crate::page_results::FORMAT || !row["source"].is_string() {
                return Err(invalid("unrecognized run header"));
            }
            let next = current.number + 1;
            if selected.is_none() && !current.pages.is_empty() {
                previous = Some(current);
            }
            current = RecoveredRun {
                number: next,
                header: row,
                ..Default::default()
            };
        } else if current.number == 0 {
            return Err(invalid("expected a run header"));
        } else if selected.is_none_or(|wanted| current.number == wanted) {
            current.add(row).map_err(invalid)?;
        }
    }
    match selected {
        Some(wanted) if wanted == current.number => Ok(current),
        Some(wanted) => Err(FocrError::Usage(format!(
            "page-results contains {} run(s), requested {wanted}",
            current.number
        ))),
        None if !current.pages.is_empty() => Ok(current),
        None if current.number > 0 => Ok(previous.unwrap_or(current)),
        None => Err(FocrError::InputDecode(
            "page-results contains no run header".into(),
        )),
    }
}
