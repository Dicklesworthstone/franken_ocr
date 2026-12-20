//! Per-page recovery output for document OCR. Each invocation begins a new
//! section, so a resumed run can replay pages without erasing the earlier run.

use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use serde_json::{Value, json};

use crate::native_engine::{LayoutSpan, RecognizedDocument};
use crate::page_source::PageStep;
use crate::{FocrError, FocrResult, Half, PageResult, StreamedPage};

pub(crate) const FORMAT: &str = "focr.page-results.v1";

/// One independently decoded page, before an optional Unlimited-OCR resume
/// seal. Music evidence belongs to this page and does not affect non-music rows.
fn independent_page_row(
    step: PageStep,
    doc: &RecognizedDocument,
    size: (u32, u32),
    music: Option<&crate::native_engine::MusicPageMeta>,
) -> Value {
    let mut row = json!({"event":"page","status":"decoded","source_page":step.source_page,
        "half":step.half.map(Half::as_str),"input_index":step.index+1,
        "markdown":doc.markdown,"raw":doc.raw,"width":size.0,"height":size.1,
        "layout":doc.layout.iter().map(LayoutSpan::to_json).collect::<Vec<_>>() });
    if let Some(music) = music {
        row["staves"] = crate::cli::music_meta_to_json(music);
        row["warnings"] = crate::cli::music_warnings_to_json(music);
    }
    row
}

struct Stream {
    reusable: crate::page_resume::ReplayPages,
    file: File,
    error: Option<String>,
    ended: bool,
}

#[derive(Clone)]
pub(crate) struct PageResults {
    stream: Arc<Mutex<Stream>>,
    path: PathBuf,
    header: Arc<Value>,
}

impl PageResults {
    pub(crate) fn open(
        path: &Path,
        input: &Path,
        protected: &[&Path],
        pages: usize,
        selected: usize,
        multi_page: bool,
        resume_key: Option<&str>,
    ) -> FocrResult<Self> {
        let failed = |why: &dyn std::fmt::Display| {
            FocrError::Usage(format!("--page-results {}: {why}", path.display()))
        };
        if path == Path::new("-") {
            return Err(failed(&"name a file; --robot streams to stdout"));
        }
        if protected.iter().any(|other| same_file(path, other)) {
            return Err(failed(
                &"choose a file separate from the input, final output and checkpoint",
            ));
        }
        if path.metadata().is_ok_and(|meta| !meta.is_file()) {
            return Err(failed(&"destination must be a regular file"));
        }
        let mut file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(path)
            .map_err(|e| failed(&e))?;
        file.try_lock().map_err(|e| failed(&e))?;
        for other in protected {
            if same_file(path, other) {
                return Err(failed(
                    &"choose a file separate from the input and final output",
                ));
            }
        }
        let len = file.metadata().map_err(|e| failed(&e))?.len();
        let mut reusable = crate::page_resume::ReplayPages::new();
        if len != 0 {
            let mut first = String::new();
            BufReader::new((&file).take(64 * 1024))
                .read_line(&mut first)
                .map_err(|e| failed(&e))?;
            if !serde_json::from_str::<Value>(&first)
                .is_ok_and(|v| v["format"] == FORMAT && v["event"] == "start")
            {
                return Err(failed(&"existing file is not a page-results stream"));
            }
            if let Some(key) = resume_key {
                file.rewind().map_err(|e| failed(&e))?;
                reusable = crate::page_resume::read(BufReader::new(&file), key)?;
            }
            // A killed writer can leave the final line incomplete. Keep every
            // complete record from earlier runs, including their last page.
            let end = last_newline(&mut file, len).map_err(|e| failed(&e))?;
            if end < len {
                file.seek(SeekFrom::Start(end)).map_err(|e| failed(&e))?;
                // A complete object can reach disk before its delimiter. Validate
                // without allocating the potentially large raw and Markdown text.
                match serde_json::from_reader::<_, serde::de::IgnoredAny>(BufReader::new(&file)) {
                    Ok(_) => {
                        file.seek(SeekFrom::End(0)).map_err(|e| failed(&e))?;
                        file.write_all(b"\n").map_err(|e| failed(&e))?;
                    }
                    Err(e) if e.is_io() => return Err(failed(&e)),
                    Err(_) => file.set_len(end).map_err(|e| failed(&e))?,
                }
            }
        }
        file.seek(SeekFrom::End(0)).map_err(|e| failed(&e))?;
        let mut header = json!({"format":FORMAT,"event":"start","source":input.to_string_lossy(),
            "source_pages":pages,"selected":selected,"mode":if multi_page {"multi_page"}else{"independent"}});
        if let Some(key) = resume_key {
            header["resume_key"] = key.into();
        }
        let stream = Self {
            stream: Arc::new(Mutex::new(Stream {
                reusable,
                file,
                error: None,
                ended: false,
            })),
            path: path.to_owned(),
            header: Arc::new(header),
        };
        stream.begin()?;
        Ok(stream)
    }

    pub(crate) fn reusable_pages(&self) -> Option<crate::page_resume::ReplayPages> {
        self.header.get("resume_key")?;
        Some(std::mem::take(
            &mut self
                .stream
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .reusable,
        ))
    }

    pub(crate) fn begin(&self) -> FocrResult<()> {
        self.record(&self.header)
    }

    fn record(&self, value: &Value) -> FocrResult<()> {
        let mut stream = self.stream.lock().unwrap_or_else(|e| e.into_inner());
        self.active_result(&stream)?;
        self.record_locked(&mut stream, value)
    }

    fn active_result(&self, stream: &Stream) -> FocrResult<()> {
        if let Some(reason) = &stream.error {
            Err(self.write_error(reason))
        } else if stream.ended {
            Err(self.write_error("the page-results stream has already ended"))
        } else {
            Ok(())
        }
    }

    fn write_error(&self, reason: &str) -> FocrError {
        FocrError::Other(anyhow::anyhow!(
            "writing --page-results {}: {reason}",
            self.path.display()
        ))
    }

    /// The first failed durable write stops delivery. Keep its cause for the
    /// final run error, and never notify a downstream consumer of an unsaved page.
    fn record_locked(&self, stream: &mut Stream, value: &Value) -> FocrResult<()> {
        if let Some(reason) = &stream.error {
            return Err(self.write_error(reason));
        }
        let mut line = serde_json::to_vec(value).expect("a JSON value serializes");
        line.push(b'\n');
        if let Err(e) = stream
            .file
            .write_all(&line)
            .and_then(|()| stream.file.sync_data())
        {
            stream.error = Some(e.to_string());
        }
        stream
            .error
            .as_deref()
            .map_or(Ok(()), |reason| Err(self.write_error(reason)))
    }

    pub(crate) fn end(&self, error: Option<&FocrError>) -> FocrResult<()> {
        let mut stream = self.stream.lock().unwrap_or_else(|e| e.into_inner());
        if stream.ended {
            return stream
                .error
                .as_deref()
                .map_or(Ok(()), |reason| Err(self.write_error(reason)));
        }
        // Closing and writing the terminal record share the same lock, so a
        // late producer cannot insert a page on either side of the end marker.
        stream.ended = true;
        let code = error.map_or(0, FocrError::exit_code);
        self.record_locked(
            &mut stream,
            &json!({"event":"end", "exit_code":code, "outcome":match code {
                0 => "completed", crate::error::EXIT_CANCELLED => "cancelled", _ => "failed"
            }}),
        )
    }

    pub(crate) fn error(&self) -> Option<FocrError> {
        self.stream
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .error
            .as_ref()
            .map(|reason| self.write_error(reason))
    }

    pub(crate) fn independent(
        &self,
        step: PageStep,
        doc: &RecognizedDocument,
        size: (u32, u32),
        resume: Option<(&str, &crate::native_engine::DecodeReport)>,
        music: Option<&crate::native_engine::MusicPageMeta>,
    ) -> FocrResult<()> {
        self.independent_with_kern(step, doc, size, resume, music, None)
    }

    /// Keep native recognition recoverable even when a requested music export
    /// fails. The projection is part of the row before any resume seal is made.
    pub(crate) fn independent_with_kern(
        &self,
        step: PageStep,
        doc: &RecognizedDocument,
        size: (u32, u32),
        resume: Option<(&str, &crate::native_engine::DecodeReport)>,
        music: Option<&crate::native_engine::MusicPageMeta>,
        kern: Option<&FocrResult<String>>,
    ) -> FocrResult<()> {
        let mut row = independent_page_row(step, doc, size, music);
        if let Some(kern) = kern {
            crate::cli::merge_kern_result(&mut row, kern);
        }
        if let Some((raster, report)) = resume {
            crate::page_resume::seal(&mut row, raster, report);
        }
        self.record(&row)
    }

    pub(crate) fn skipped(
        &self,
        page: usize,
        half: Option<Half>,
        error: &FocrError,
    ) -> FocrResult<()> {
        self.record(
            &json!({"event":"page","status":"skipped","source_page":page,
            "half":half.map(Half::as_str),"error_kind":error.kind(),"message":error.to_string()}),
        )
    }

    pub(crate) fn document_sink(
        &self,
        mut previous: Option<crate::DocumentSink>,
    ) -> crate::DocumentSink {
        let results = self.clone();
        Box::new(move |event| {
            if let crate::DocumentEvent::Page(page) = event {
                results.streamed(page)?;
            } else {
                results.active_result(&results.stream.lock().unwrap_or_else(|e| e.into_inner()))?;
            }
            if let Some(sink) = &mut previous {
                sink(event)?;
            }
            Ok(())
        })
    }

    fn streamed(&self, item: &StreamedPage<'_>) -> FocrResult<()> {
        if let Some(page) = item.page {
            self.mapped(page, "decoded")
        } else {
            self.record(
                &json!({"event":"page","status":"decoded","run_index":item.index,
                "source_page":null,"raw":item.body}),
            )
        }
    }

    /// v1 may only establish a source mapping after it has decoded the entire document.
    pub(crate) fn mapped(&self, page: &PageResult, status: &str) -> FocrResult<()> {
        let mut value = page.to_json();
        let fields = value.as_object_mut().expect("page results are objects");
        fields.remove("page");
        fields.remove("text");
        fields.insert("event".into(), "page".into());
        fields.insert("status".into(), status.into());
        fields.insert("source_page".into(), page.source_page.into());
        fields.insert("markdown".into(), page.text.as_str().into());
        fields.insert("raw".into(), page.raw.as_str().into());
        fields.insert("model_id".into(), page.model_id.into());
        self.record(&value)
    }
}

pub(crate) fn same_file(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        if let (Ok(a), Ok(b)) = (a.metadata(), b.metadata()) {
            return (a.dev(), a.ino()) == (b.dev(), b.ino());
        }
    }
    output_target(a)
        .zip(output_target(b))
        .is_some_and(|(a, b)| a.as_os_str().eq_ignore_ascii_case(b.as_os_str()))
}

/// Resolve an output's existing ancestors too: two destinations can alias
/// before either leaf exists, including through a symlinked output directory.
/// Resolve links one component at a time, including dangling links and links
/// reached after a missing directory followed by `..`. A symlink followed by
/// `..` must keep its filesystem meaning, even before the output is created.
pub(crate) fn output_target(path: &Path) -> Option<PathBuf> {
    use std::path::Component;

    fn resolve(path: &Path, links_left: &mut usize) -> Option<PathBuf> {
        let absolute = std::path::absolute(path).ok()?;
        let mut target = PathBuf::new();
        for part in absolute.components() {
            match part {
                Component::Normal(name) => {
                    target.push(name);
                    match std::fs::symlink_metadata(&target) {
                        Ok(meta) if meta.file_type().is_symlink() => {
                            *links_left = links_left.checked_sub(1)?;
                            let link = std::fs::read_link(&target).ok()?;
                            target.pop();
                            target = resolve(&target.join(link), links_left)?;
                        }
                        Ok(_) => target = std::fs::canonicalize(&target).ok()?,
                        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                        Err(_) => return None,
                    }
                }
                Component::ParentDir => {
                    target.pop();
                }
                Component::CurDir => {}
                Component::RootDir | Component::Prefix(_) => target.push(part.as_os_str()),
            }
        }
        Some(target)
    }

    resolve(path, &mut 40)
}

fn last_newline(file: &mut File, mut end: u64) -> std::io::Result<u64> {
    let mut buf = [0; 8192];
    while end > 0 {
        let start = end.saturating_sub(buf.len() as u64);
        let block = &mut buf[..(end - start) as usize];
        file.seek(SeekFrom::Start(start))?;
        file.read_exact(block)?;
        if let Some(i) = block.iter().rposition(|&b| b == b'\n') {
            return Ok(start + i as u64 + 1);
        }
        end = start;
    }
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(path: &Path) -> Vec<Value> {
        std::fs::read_to_string(path)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    fn delivery_stream(name: &str) -> PageResults {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "focr-page-delivery-{name}-{}-{nonce}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        PageResults::open(
            &dir.join("pages.ndjson"),
            Path::new("book.pdf"),
            &[],
            3,
            3,
            false,
            None,
        )
        .unwrap()
    }

    #[test]
    fn durable_write_failure_stops_page_admission_and_keeps_completed_prefix() {
        use crate::page_source::{PageDecision, PageSource};

        let results = delivery_stream("independent");
        let mut source = PageSource::rasters(
            (0..3)
                .map(|_| image::DynamicImage::new_rgb8(3, 4))
                .collect(),
        )
        .unwrap();
        let reads = std::cell::Cell::new(0);
        let outcome = source.read_pages_while_at(
            |step, _| {
                reads.set(reads.get() + 1);
                Ok(RecognizedDocument {
                    markdown: format!("page {}", step.source_page),
                    raw: format!("raw page {}", step.source_page),
                    layout: Vec::new(),
                })
            },
            &mut |_| Ok(()),
            |step, doc| {
                results.independent(step, doc, (3, 4), None, None)?;
                if step.index == 0 {
                    // Exercise an actual OS write failure through the production
                    // writer after one durable page, without a synthetic sink.
                    results.stream.lock().unwrap().file = File::open(&results.path).unwrap();
                }
                Ok(PageDecision::COMPLETE)
            },
        );
        let error = outcome.err().expect("the second durable write must fail");
        assert!(error.to_string().contains("writing --page-results"));
        assert_eq!(reads.get(), 2, "the third page must not be recognized");
        assert_eq!(source.unread(), 1, "the third raster must remain unread");
        assert_eq!(source.page_map().len(), 2);
        let kept = rows(&results.path);
        assert_eq!(kept.len(), 2, "only the header and first page are durable");
        assert_eq!(kept[1]["markdown"], "page 1");
        let recovered =
            crate::page_recovery::recover(BufReader::new(File::open(&results.path).unwrap()), None)
                .unwrap();
        assert_eq!(recovered.markdown(), "page 1");
        assert_eq!(
            results.end(Some(&error)).unwrap_err().to_string(),
            error.to_string()
        );
        assert_eq!(rows(&results.path), kept);
    }

    #[test]
    fn failed_document_write_blocks_notifications_and_preserves_its_error() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let results = delivery_stream("document");
        let notified = Arc::new(AtomicUsize::new(0));
        let observed = Arc::clone(&notified);
        let mut sink = results.document_sink(Some(Box::new(move |_| {
            observed.fetch_add(1, Ordering::SeqCst);
            Ok(())
        })));
        sink(&crate::DocumentEvent::Page(StreamedPage {
            index: 1,
            body: "saved page",
            page: None,
        }))
        .unwrap();
        results.stream.lock().unwrap().file = File::open(&results.path).unwrap();
        let event = crate::DocumentEvent::Page(StreamedPage {
            index: 2,
            body: "unsaved page",
            page: None,
        });
        let first = sink(&event).unwrap_err().to_string();
        assert!(first.contains("writing --page-results"));
        assert_eq!(sink(&event).unwrap_err().to_string(), first);
        assert_eq!(results.error().unwrap().to_string(), first);
        assert_eq!(notified.load(Ordering::SeqCst), 1);
        assert_eq!(rows(&results.path).len(), 2);
    }

    #[test]
    fn a_closed_recovery_stream_rejects_late_delivery_without_changing_the_file() {
        let results = delivery_stream("ended");
        let mut sink = results.document_sink(Some(Box::new(|_| {
            panic!("a late page must not reach the consumer");
        })));
        results.end(None).unwrap();
        let ended = rows(&results.path);
        assert_eq!(ended.last().unwrap()["event"], "end");
        let late = sink(&crate::DocumentEvent::Page(StreamedPage {
            index: 1,
            body: "too late",
            page: None,
        }));
        assert!(late.unwrap_err().to_string().contains("already ended"));
        assert!(results.begin().is_err());
        results.end(None).unwrap();
        assert_eq!(rows(&results.path), ended);
    }

    #[test]
    fn independent_music_rows_keep_exact_evidence_on_its_source_page() {
        let semantic = " clef-G2+note-F4N_quarter|note-A4_quarter+nonote_eighth+barline\n";
        let music = crate::native_engine::MusicPageMeta {
            staves: vec![crate::native_engine::MusicStaffResult {
                index: 1,
                bbox: (4, 120, 800, 90),
                semantic: semantic.into(),
            }],
            skips: vec![crate::native_engine::tromr::StaffSkip {
                index: 0,
                bbox: (4, 10, 800, 90),
                reason: "decode budget".into(),
            }],
            warnings: vec![crate::native_engine::tromr::MusicWarning {
                kind: "underfull_bar",
                part: 1,
                measure: 2,
                detail: "incomplete measure".into(),
            }],
        };
        let doc = RecognizedDocument {
            markdown: "<score-partwise/>".into(),
            raw: "<score-partwise/>".into(),
            layout: Vec::new(),
        };
        let row = independent_page_row(
            PageStep {
                index: 9,
                source_page: 4,
                half: Some(Half::Right),
            },
            &doc,
            (808, 220),
            Some(&music),
        );
        assert_eq!(row["source_page"], 4);
        assert_eq!(row["input_index"], 10);
        assert_eq!(row["half"], "right");
        assert_eq!(row["raw"], doc.raw);
        assert_eq!(row["staves"][0]["staff"], 1);
        assert_eq!(row["staves"][0]["status"], "skipped");
        assert!(row["staves"][0].get("semantic").is_none());
        assert_eq!(row["staves"][1]["staff"], 2);
        assert_eq!(
            row["staves"][1]["semantic"].as_str().unwrap().as_bytes(),
            semantic.as_bytes()
        );
        assert_eq!(row["warnings"][0]["part"], 1);
        let back: Value = serde_json::from_str(&serde_json::to_string(&row).unwrap()).unwrap();
        assert_eq!(back, row);
        let next = independent_page_row(
            PageStep {
                index: 10,
                source_page: 5,
                half: None,
            },
            &doc,
            (808, 220),
            None,
        );
        assert_eq!(next["source_page"], 5);
        assert!(next.get("staves").is_none());
        assert!(next.get("warnings").is_none());
    }

    #[test]
    fn kern_export_failure_keeps_native_page_recoverable() {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "focr-page-results-kern-{}-{nonce}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("score.ndjson");
        let input = dir.join("score.tiff");
        let results = PageResults::open(&path, &input, &[&input], 3, 3, false, None).unwrap();
        let semantic = " clef-G2+note-F4N_quarter|note-A4_quarter+nonote_eighth+barline\n";
        let music = crate::native_engine::MusicPageMeta {
            staves: vec![crate::native_engine::MusicStaffResult {
                index: 1,
                bbox: (4, 120, 800, 90),
                semantic: semantic.into(),
            }],
            skips: vec![crate::native_engine::tromr::StaffSkip {
                index: 0,
                bbox: (4, 10, 800, 90),
                reason: "decode budget".into(),
            }],
            warnings: vec![crate::native_engine::tromr::MusicWarning {
                kind: "underfull_bar",
                part: 1,
                measure: 2,
                detail: "incomplete measure".into(),
            }],
        };
        let doc = RecognizedDocument {
            markdown: "<score-partwise>\n  <part id=\"P1\"/>\n</score-partwise>".into(),
            raw: "<score-partwise>\n  <part id=\"P1\"/>\n</score-partwise>\n".into(),
            layout: Vec::new(),
        };
        let kern = Ok("**kern\n4fn 4a\n*-\n".to_owned());
        results
            .independent_with_kern(
                PageStep {
                    index: 0,
                    source_page: 1,
                    half: None,
                },
                &doc,
                (808, 220),
                None,
                Some(&music),
                Some(&kern),
            )
            .unwrap();
        let failed = Err(FocrError::InputDecode(
            "**kern export cannot align the staff rhythms".into(),
        ));
        results
            .independent_with_kern(
                PageStep {
                    index: 1,
                    source_page: 2,
                    half: Some(Half::Right),
                },
                &doc,
                (808, 220),
                None,
                Some(&music),
                Some(&failed),
            )
            .unwrap();
        let live = rows(&path);
        assert_eq!(
            live.len(),
            3,
            "both pages are durable before the writer closes"
        );
        assert_eq!(live[1]["output_format"], "kern");
        assert_eq!(live[1]["kern"], kern.as_ref().unwrap().as_str());
        assert!(live[1].get("export_error").is_none());
        let retained = &live[2];
        assert_eq!(retained["status"], "decoded");
        assert_eq!(retained["input_index"], 2);
        assert_eq!(retained["source_page"], 2);
        assert_eq!(retained["half"], "right");
        assert_eq!(retained["markdown"], doc.markdown);
        assert_eq!(retained["raw"], doc.raw);
        assert_eq!(retained["staves"][1]["semantic"], semantic);
        assert_eq!(retained["staves"][0]["reason"], "decode budget");
        assert_eq!(retained["warnings"][0]["detail"], "incomplete measure");
        assert_eq!(retained["output_format"], "kern");
        assert_eq!(
            retained["export_error"],
            failed.as_ref().unwrap_err().to_string()
        );
        assert!(retained.get("kern").is_none());
        assert!(
            results.error().is_none(),
            "an export error is not a write error"
        );

        let recovered =
            crate::page_recovery::recover(BufReader::new(File::open(&path).unwrap()), None)
                .unwrap();
        assert_eq!(
            recovered.markdown(),
            format!("{}\n\n{}", doc.markdown, doc.markdown)
        );
        assert_eq!(recovered.json()["pages"][1], *retained);

        results
            .independent(
                PageStep {
                    index: 2,
                    source_page: 3,
                    half: None,
                },
                &doc,
                (808, 220),
                None,
                None,
            )
            .unwrap();
        let native = &rows(&path)[3];
        for field in [
            "output_format",
            "kern",
            "export_error",
            "staves",
            "warnings",
        ] {
            assert!(
                native.get(field).is_none(),
                "{field} must not leak to the next page"
            );
        }
    }

    #[test]
    fn mapped_and_unmapped_records_are_visible_before_the_writer_closes() {
        let dir = std::env::temp_dir().join(format!("focr-page-results-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("book.ndjson");
        let _ = std::fs::remove_file(&path);
        let input = dir.join("book.tiff");
        let open = || PageResults::open(&path, &input, &[&input], 9, 2, false, None);
        let first = open().unwrap();
        assert!(open().is_err());
        let page = RecognizedDocument {
            markdown: "first line\nsecond line".into(),
            raw: "raw\npage".into(),
            layout: vec![LayoutSpan {
                label: "title".into(),
                boxes: vec![[0, 1, 9, 10]],
                boxes_norm_1000: vec![[0, 100, 900, 1000]],
                level: Some(1),
                text: Some("first".into()),
            }],
        };
        first
            .independent(
                PageStep {
                    index: 0,
                    source_page: 4,
                    half: Some(Half::Right),
                },
                &page,
                (80, 100),
                None,
                None,
            )
            .unwrap();
        let live = rows(&path);
        assert_eq!(live.len(), 2);
        assert_eq!(live[1]["source_page"], 4);
        assert_eq!(live[1]["half"], "right");
        assert_eq!(live[1]["layout"][0]["boxes"][0], json!([0, 1, 9, 10]));
        assert_eq!(live[1]["markdown"], page.markdown);
        let count = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let observed = count.clone();
        let mut sink = first.document_sink(Some(Box::new(move |_| {
            observed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(())
        })));
        sink(&crate::DocumentEvent::Page(StreamedPage {
            index: 2,
            body: "merged",
            page: None,
        }))
        .unwrap();
        let v1 = rows(&path);
        assert!(v1[2]["source_page"].is_null());
        assert_eq!(v1[2]["raw"], "merged");
        let exact = PageResult {
            run_index: 2,
            source_page: 7,
            half: None,
            window: Some(1),
            text: "final".into(),
            raw: "grounded".into(),
            size: (23, 45),
            layout: page.layout,
            figures: Vec::new(),
            tokens: Some(11),
            finish: Some(crate::PageFinish::Eos),
            elapsed_ms: Some(100),
            model_id: "unlimited-ocr-2",
        };
        sink(&crate::DocumentEvent::Page(StreamedPage {
            index: 2,
            body: &exact.raw,
            page: Some(&exact),
        }))
        .unwrap();
        assert_eq!(count.load(std::sync::atomic::Ordering::Relaxed), 2);
        drop(sink);
        first.mapped(&exact, "mapped").unwrap();
        let live = rows(&path);
        assert_eq!(live[3]["source_page"], 7);
        assert_eq!(live[3]["window"], 1);
        assert_eq!(live[3]["markdown"], "final");
        assert_eq!(live[4]["status"], "mapped");
        drop(first);
        let mut torn = OpenOptions::new().append(true).open(&path).unwrap();
        torn.write_all(&vec![b'x'; 20_000]).unwrap();
        drop(torn);
        let next = open().unwrap();
        assert_eq!(rows(&path).len(), 6);
        assert_eq!(rows(&path)[5]["event"], "start");
        drop(next);
        let complete = json!({"event":"page","raw":"recovered before newline"});
        let mut tail = OpenOptions::new().append(true).open(&path).unwrap();
        serde_json::to_writer(&mut tail, &complete).unwrap();
        drop(tail);
        let final_run = open().unwrap();
        let kept = rows(&path);
        assert_eq!(kept[6], complete);
        assert_eq!(kept[7]["event"], "start");
        drop(final_run);
        let _ = std::fs::remove_dir_all(dir);
    }
}
