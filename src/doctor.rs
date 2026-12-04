//! `focr doctor` — idempotent, reversible, capability-reflecting self-check
//! and repair (bd-wp8.4, the world-class-doctor spec).
//!
//! ## The three laws this module encodes
//!
//! 1. **Detect-then-fix, never fix-then-detect.** Detectors are PURE: they
//!    read state and return findings; only the runtime decides — after the
//!    fact — whether `--fix` was passed. No detector mutates anything.
//! 2. **Single-chokepoint mutation.** Every disk write under `--fix` goes
//!    through [`mutation`]: a verbatim backup lands in
//!    `.doctor/runs/<run-id>/backups/` FIRST, before/after SHA-256 and mode
//!    are appended to `actions.jsonl`, and the whole run holds the
//!    `.doctor/lock` sentinel. A code-search test
//!    (`tests/doctor_fixtures.rs::all_mutation_is_inside_the_chokepoint`)
//!    fails CI if any other code path in this module writes to disk.
//! 3. **Blast-radius containment.** The doctor only touches paths inside the
//!    cache root it owns; anything else is REFUSED (exit 4). Irreversible
//!    repairs (re-quantizing weights) are never auto-run — refused with the
//!    exact recommended command instead.
//!
//! ## Exit-code contract (the doctor-skill canon, declared in
//! `doctor capabilities --json`; deliberately a SUB-contract distinct from
//! the §7.4 pipeline codes — an agent reads it from the tool)
//!
//! `0` healthy / all fixed · `1` findings present (detect-only) · `2` partial
//! fix (some fixed, some refused/advice-only) · `3` a fix failed and was
//! rolled back · `4` refused unsafe (nothing auto-fixable) · `5` concurrency
//! lost (lock held).

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::{FocrError, FocrResult};

/// Version stamped on every doctor artifact (`actions.jsonl` lines, run
/// summaries, capabilities).
pub const DOCTOR_SCHEMA_VERSION: u32 = 1;

pub const EXIT_HEALTHY: i32 = 0;
pub const EXIT_FINDINGS: i32 = 1;
pub const EXIT_PARTIAL: i32 = 2;
pub const EXIT_FAILED_ROLLED_BACK: i32 = 3;
pub const EXIT_REFUSED_UNSAFE: i32 = 4;
pub const EXIT_CONCURRENCY_LOST: i32 = 5;

/// How a finding can be handled.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum Fixability {
    /// Safe, reversible, applied by `--fix` through the mutation chokepoint.
    Auto { op: String },
    /// Deliberately NOT auto-run (irreversible or expensive); the exact
    /// command an agent should run instead.
    RefusedUnsafe { recommended_command: String },
    /// Nothing to mutate — the fix is an environment/action hint.
    AdviceOnly { hint: String },
}

/// One detector finding. Pure data; producing one mutates nothing.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Finding {
    pub detector: &'static str,
    pub severity: &'static str,
    pub path: Option<String>,
    pub message: String,
    pub fixability: Fixability,
}

/// The doctor's world: the cache root it owns (everything it may touch) and
/// the `.doctor` state dir inside it. Resolved from the same user cache the
/// model resolver uses, so tests steer it hermetically via `HOME`.
pub struct DoctorRoot {
    pub cache_root: PathBuf,
}

impl DoctorRoot {
    /// Resolve from the user cache root.
    ///
    /// # Errors
    /// When no user cache directory is resolvable (no HOME).
    pub fn resolve() -> FocrResult<Self> {
        let cache_root = crate::dist::cache_root().ok_or_else(|| {
            FocrError::Other(anyhow::anyhow!(
                "cannot resolve a user cache directory (set HOME)"
            ))
        })?;
        Ok(Self { cache_root })
    }

    pub fn document_runs_dir(&self) -> PathBuf {
        self.cache_root.join("document-runs")
    }
    pub fn models_dir(&self) -> PathBuf {
        self.cache_root.join("models")
    }
    pub fn doctor_dir(&self) -> PathBuf {
        self.cache_root.join(".doctor")
    }
    pub fn runs_dir(&self) -> PathBuf {
        self.doctor_dir().join("runs")
    }
    pub fn lock_path(&self) -> PathBuf {
        self.doctor_dir().join("lock")
    }
}

// ───────────────────────────── detectors (PURE) ─────────────────────────────

/// Run every detector. Read-only by construction: detectors receive `&DoctorRoot`
/// and return findings; the mutation chokepoint is a different module.
#[must_use]
pub fn detect(root: &DoctorRoot) -> Vec<Finding> {
    let mut findings = Vec::new();
    detect_model_not_resolvable(root, &mut findings);
    detect_stale_focrq_format(root, &mut findings);
    detect_sidecar_tokenizers(root, &mut findings);
    detect_unreadable_cache_entries(root, &mut findings);
    detect_unloadable_installed_models(root, &mut findings);
    detect_orphaned_partials(root, &mut findings);
    detect_package_transactions(root, &mut findings);
    detect_document_runs(root, &mut findings);
    findings
}

/// Runs a document left under `document-runs/` (U2-D4): resumable state, not
/// litter, so this reports each with the command that continues it and no
/// fixer touches them. A run with `-o` keeps its files beside the output,
/// where the doctor does not look.
fn detect_document_runs(root: &DoctorRoot, out: &mut Vec<Finding>) {
    use crate::native_engine::checkpoint::{KEYED_CHECKPOINT, KEYED_JOURNAL, journal_summary};
    let Ok(entries) = std::fs::read_dir(root.document_runs_dir()) else {
        return;
    };
    let mut runs: Vec<PathBuf> = entries.flatten().map(|entry| entry.path()).collect();
    runs.sort();
    for run in runs {
        let (journal, checkpoint) = (run.join(KEYED_JOURNAL), run.join(KEYED_CHECKPOINT));
        if journal.exists() {
            let (message, fixability) = match journal_summary(&journal) {
                Ok(summary) => (
                    format!(
                        "an interrupted document run (or one still running): {} pages in {} \
                         windows, {}",
                        summary.pages,
                        summary.windows,
                        if checkpoint.exists() {
                            "with its checkpoint"
                        } else {
                            "no checkpoint, so only `--resume=recompute` can continue it"
                        }
                    ),
                    match summary.command {
                        Some(command) => Fixability::RefusedUnsafe {
                            recommended_command: command,
                        },
                        None => Fixability::AdviceOnly {
                            hint: "re-run the command that started it".into(),
                        },
                    },
                ),
                Err(e) => (
                    format!("an interrupted document run whose journal does not read: {e}"),
                    Fixability::AdviceOnly {
                        hint: "re-run the command with `--resume=recompute`, or remove the \
                               directory to start over"
                            .into(),
                    },
                ),
            };
            out.push(Finding {
                detector: "interrupted_document_run",
                severity: "warn",
                path: Some(journal.display().to_string()),
                message,
                fixability,
            });
        } else if checkpoint.exists() {
            out.push(Finding {
                detector: "kept_document_checkpoint",
                severity: "info",
                path: Some(checkpoint.display().to_string()),
                message: "a finished document run's checkpoint (`--keep-checkpoint`)".into(),
                fixability: Fixability::AdviceOnly {
                    hint: "nothing reads it; remove the directory when you are done with it".into(),
                },
            });
        }
    }
}

fn detect_model_not_resolvable(_root: &DoctorRoot, out: &mut Vec<Finding>) {
    let spec = crate::OcrEngine::model_path();
    if !crate::native_engine::native_model_available(&spec) {
        let dirs: Vec<String> = crate::native_engine::model_resolution_search_dirs()
            .into_iter()
            .map(|p| p.display().to_string())
            .collect();
        out.push(Finding {
            detector: "model_not_resolvable",
            severity: "warn",
            path: None,
            message: format!(
                "no default model artifact resolvable (searched: {})",
                dirs.join(", ")
            ),
            fixability: Fixability::AdviceOnly {
                hint: "run `focr pull` to download the int8 weights, or set FOCR_MODEL_PATH / FOCR_MODEL_DIR".into(),
            },
        });
    }
}

/// The model cache's root and each model package in it. Hidden directories
/// are pull state, and a symlink is not a package.
fn model_cache_dirs(root: &DoctorRoot) -> Vec<PathBuf> {
    let models = root.models_dir();
    let packages = std::fs::read_dir(&models)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|entry| !entry.file_name().as_encoded_bytes().starts_with(b"."))
        .map(|entry| entry.path())
        .filter(|path| {
            std::fs::symlink_metadata(path).is_ok_and(|metadata| metadata.file_type().is_dir())
        });
    let mut dirs: Vec<PathBuf> = packages.collect();
    dirs.sort();
    dirs.insert(0, models);
    dirs
}

/// Installed artifacts from the resolver's own search roots, plus its selected
/// default. Discovery and inspection never mutate the cache. The ordinary
/// probe reads bounded model headers and tokenizers; full weight reads require
/// `verify`, so embedding this report in `robot triage` stays inexpensive.
pub(crate) fn model_health_inventory(
    spec: &Path,
    search_dirs: &[PathBuf],
    verify: bool,
) -> (
    Vec<crate::native_engine::ModelHealth>,
    Vec<String>,
    Option<PathBuf>,
) {
    use crate::native_engine::{OcrModel, shards};
    // Sidecars resolve beside the supplied artifact, including symlinks.
    // Canonicalizing here would inspect a different package than the loader.
    let selected = OcrModel::resolve_model(spec).ok();
    let mut paths = std::collections::BTreeSet::new();
    let mut errors = Vec::new();
    paths.extend(selected.iter().cloned());
    for directory in search_dirs {
        if directory.is_file() {
            paths.insert(directory.clone());
            continue;
        }
        let entries = match std::fs::read_dir(directory) {
            Ok(entries) => entries,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => {
                errors.push(format!("{}: {error}", directory.display()));
                continue;
            }
        };
        let index = directory.join(shards::SHARD_INDEX_NAME);
        let indexed = index.is_file();
        let mut found = false;
        for entry in entries {
            let entry = match entry {
                Ok(entry) => entry,
                Err(error) => {
                    errors.push(format!("{}: {error}", directory.display()));
                    continue;
                }
            };
            let path = entry.path();
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if name.starts_with('.') || !path.is_file() {
                continue;
            }
            if name.ends_with(".focrq")
                || shards::is_index_path(&path)
                || (!indexed && name.ends_with(".safetensors"))
            {
                found = true;
                paths.insert(path);
            }
        }
        // An empty or stale package is still an installed package worth
        // diagnosing; do not make it disappear from health's inventory.
        if !found
            && let Some(arch) = directory
                .file_name()
                .and_then(|name| name.to_str())
                .and_then(crate::model_arch::arch_by_id)
        {
            paths.insert(directory.join(arch.default_artifact_basename()));
        }
    }
    let manifest = crate::dist::builtin_manifest().ok();
    let mut models = Vec::with_capacity(paths.len());
    for path in paths {
        let mut health = crate::native_engine::inspect_model_health(&path);
        health.package_model_id = path
            .parent()
            .and_then(Path::file_name)
            .and_then(|name| name.to_str())
            .and_then(crate::model_arch::arch_by_id)
            .map(crate::model_arch::ModelArch::id);
        if let (Some(package), Some(declared)) = (health.package_model_id, health.model_id)
            && package != declared
        {
            health.issue("identity_mismatch", format!(
                "package {package} contains an artifact declaring {declared}; re-install with `focr pull {package}`"
            ));
        }
        if let Some(manifest) = &manifest
            && !health.is_raw_checkpoint()
        {
            let model_id = health.model_id.or(health.package_model_id);
            let quants = if model_id == Some(manifest.model.as_str()) {
                Some(&manifest.quants)
            } else {
                model_id
                    .and_then(|id| manifest.models.get(id))
                    .map(|model| &model.quants)
            };
            health.expected_artifact_sha256 = quants
                .and_then(|quants| {
                    quants.values().find(|quant| {
                        path.file_name().and_then(|name| name.to_str())
                            == Some(quant.focrq.filename.as_str())
                    })
                })
                .map(|quant| quant.focrq.sha256.clone());
        }
        if verify {
            verify_model_health(&mut health);
        }
        models.push(health);
    }
    models.sort_by(|a, b| {
        a.model_id
            .cmp(&b.model_id)
            .then(a.artifact_path.cmp(&b.artifact_path))
    });
    (models, errors, selected)
}

/// Hash exactly the files the loader opens. In particular, hashing an index
/// JSON alone never passes for verifying a multi-shard checkpoint.
fn verify_model_health(health: &mut crate::native_engine::ModelHealth) {
    use crate::native_engine::{shards, unlimited_ocr_census};
    let digests = match crate::native_engine::validate_model_file_type(&health.artifact_path)
        .and_then(|()| shards::hash_shards(&health.artifact_path))
    {
        Ok(digests) => digests,
        Err(error) => {
            health.artifact_verification = "failed";
            health.issue("artifact_unreadable", error.to_string());
            return;
        }
    };
    // The loader identifies containers by their bytes, not their suffixes.
    // A focrq source digest must remain distinct from its artifact digest.
    let raw = health.is_raw_checkpoint();
    let pins = raw
        .then(|| {
            health
                .model_id
                .or(health.package_model_id)
                .and_then(crate::model_arch::arch_by_id)
                .and_then(crate::model_arch::ModelArch::tensor_census)
                .map(unlimited_ocr_census::source_shards)
        })
        .flatten();
    let mut all_pinned = true;
    let mut mismatch = false;
    for digest in &digests {
        let actual = digest.sha256_hex();
        let expected = if raw {
            pins.and_then(|pins| {
                // A single-shard checkpoint has one source pin even when
                // its file is renamed. Multi-shard pins name their files.
                if pins.len() == 1 && digests.len() == 1 {
                    pins.first()
                } else {
                    pins.iter().find(|(name, _)| *name == digest.name)
                }
            })
            .map(|(_, hash)| (*hash).to_owned())
        } else {
            health.expected_artifact_sha256.clone()
        };
        all_pinned &= expected.is_some();
        if let Some(expected) = &expected
            && *expected != actual
        {
            mismatch = true;
            health.issue(
                "artifact_mismatch",
                format!("{} has sha256 {actual}, expected {expected}", digest.name),
            );
        }
        health.verified_files.push(serde_json::json!({
            "name": digest.name, "size": digest.size, "sha256": actual,
            "expected_sha256": expected,
        }));
    }
    if raw {
        let digest = shards::source_sha256(&digests);
        health.source_sha256 = Some(digest.iter().fold(String::new(), |mut hex, byte| {
            let _ = write!(hex, "{byte:02x}");
            hex
        }));
    }
    if !shards::is_index_path(&health.artifact_path) {
        health.artifact_sha256 = digests.first().map(shards::ShardDigest::sha256_hex);
    }
    health.artifact_verification = if mismatch {
        "mismatch"
    } else if all_pinned {
        "verified"
    } else {
        "hashed_unpinned"
    };
}

/// One raw checkpoint shard compared with its published source pin.
#[derive(Debug, Serialize)]
pub struct SourceShardVerification {
    pub name: String,
    pub size: u64,
    pub expected_size: Option<u64>,
    pub sha256: String,
    pub expected_sha256: Option<String>,
    pub verified: bool,
    pub error: Option<String>,
}

/// Read-only, streaming integrity report for an explicit raw checkpoint.
/// This checks weight bytes against the source pins; it neither loads a model
/// nor checks its tokenizer or inference readiness.
#[derive(Debug, Serialize)]
pub struct ShardVerification {
    pub schema_version: u32,
    pub command: &'static str,
    pub model_id: &'static str,
    pub path: PathBuf,
    pub source_sha256: String,
    pub verified: bool,
    pub shards: Vec<SourceShardVerification>,
    pub errors: Vec<String>,
}

/// Stream an explicit safetensors directory, index or single file through
/// SHA-256 and compare every shard with its model's source pins (U2-E7, D16).
///
/// Header damage must not make a known source impossible to diagnose: when
/// its census no longer reads, the exact pinned shard names identify which
/// hashes to compare. A converted `.focrq` is never a raw source checkpoint.
/// Nothing is written, downloaded or loaded for inference.
///
/// # Errors
/// [`FocrError::ModelNotFound`] (exit 3) for missing/unreadable files;
/// [`FocrError::FormatMismatch`] (exit 7) for an invalid index, nonregular
/// file, converted artifact, or a checkpoint without identifiable source
/// pins, or a source changed during verification; [`FocrError::Cancelled`]
/// (exit 6) or [`FocrError::Timeout`] on cooperative shutdown. A
/// successfully hashed but mismatched checkpoint returns a report
/// with `verified: false` (the CLI exits 1).
pub fn verify_shards(path: &Path) -> FocrResult<ShardVerification> {
    use crate::native_engine::{self, model_arch, shards, unlimited_ocr_census};

    crate::cancel_checkpoint()?;
    // This command names a local path, never an id to search in an unrelated
    // model cache. Make even `unlimited-ocr-2/` explicitly path-like before
    // passing it to the shared raw-directory resolver.
    let path = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|error| {
                FocrError::ModelNotFound(format!("cannot resolve checkpoint path: {error}"))
            })?
            .join(path)
    };
    let metadata = std::fs::metadata(&path).map_err(|error| {
        FocrError::ModelNotFound(format!(
            "cannot stat checkpoint {}: {error}",
            path.display()
        ))
    })?;
    let resolved = if metadata.is_dir() {
        let index = path.join(shards::SHARD_INDEX_NAME);
        // An existing index is authoritative even when its target is invalid.
        // The loader's regular-file probe must not bypass it to another shard.
        match std::fs::symlink_metadata(&index) {
            Ok(_) => index,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                native_engine::OcrModel::resolve_model(&path)?
            }
            Err(error) => {
                return Err(FocrError::ModelNotFound(format!(
                    "cannot stat checkpoint index {}: {error}",
                    index.display()
                )));
            }
        }
    } else {
        native_engine::OcrModel::resolve_model(&path)?
    };
    native_engine::validate_model_file_type(&resolved)?;
    let source = shards::SourceShards::open(&resolved)?;
    for (_, file) in source.files() {
        native_engine::validate_model_file_type(file)?;
    }
    if source.index().is_none() {
        use std::io::Read as _;
        let mut file = std::fs::File::open(&resolved).map_err(|error| {
            FocrError::ModelNotFound(format!("cannot read {}: {error}", resolved.display()))
        })?;
        let mut magic = [0; 6];
        if file.read_exact(&mut magic).is_ok() && magic == *native_engine::weights::FOCRQ_MAGIC {
            return Err(FocrError::FormatMismatch(format!(
                "{} is a converted .focrq artifact, not a raw source checkpoint; \
                 use `focr robot health --verify` to verify installed artifacts",
                resolved.display()
            )));
        }
    }

    let from_header = native_engine::read_source_headers(&source).and_then(|(header, prefixes)| {
        native_engine::conversion_arch(None, &header).map(|arch| (arch, prefixes))
    });
    if let Err(
        error @ (FocrError::ModelNotFound(_) | FocrError::Cancelled | FocrError::Timeout(_)),
    ) = from_header
    {
        return Err(error);
    }
    let arch = from_header
        .as_ref()
        .ok()
        .map(|(arch, _)| *arch)
        .filter(|arch| arch.tensor_census().is_some())
        .or_else(|| {
            model_arch::registry().iter().copied().find(|arch| {
                arch.tensor_census().is_some_and(|census| {
                    let pins = unlimited_ocr_census::source_shards(census);
                    source.files().len() == pins.len()
                        && source
                            .files()
                            .iter()
                            .zip(pins)
                            .all(|((name, _), (pin, _))| name.as_str() == *pin)
                })
            })
        })
        .ok_or_else(|| {
            FocrError::FormatMismatch(format!(
                "{} is not a raw checkpoint of a model with pinned source shards; \
                 neither its tensor census nor its shard names identify one",
                resolved.display()
            ))
        })?;
    let census = arch.tensor_census().ok_or_else(|| {
        FocrError::FormatMismatch(format!("{} has no pinned source shards", arch.id()))
    })?;
    let pins = unlimited_ocr_census::source_shards(census);
    let pin_sizes = unlimited_ocr_census::source_shard_sizes(census);
    if pins.len() != pin_sizes.len() {
        return Err(FocrError::Other(anyhow::anyhow!(
            "{} source pin sizes do not match its shard list",
            arch.id()
        )));
    }

    // Use the source plan already inspected above, not a second read of the
    // index that could name different files. Only one fixed-size hash buffer
    // is live; a multi-gigabyte shard is never retained in memory.
    let digests = hash_source_shards(
        &source,
        &resolved,
        from_header
            .as_ref()
            .ok()
            .map(|(_, prefixes)| prefixes.as_slice()),
        crate::cancel_checkpoint,
    )?;
    let shards = compare_source_shards(&digests, pins, pin_sizes);
    let mut errors = Vec::new();
    if let Err(error) = from_header {
        // The names let us diagnose damaged bytes, but cannot certify an
        // index whose tensor mapping disagrees with otherwise intact shards.
        errors.push(format!("checkpoint headers did not validate: {error}"));
    }
    if digests.len() != pins.len() {
        errors.push(format!(
            "{} requires {} pinned source shards; this checkpoint has {}",
            arch.id(),
            pins.len(),
            digests.len()
        ));
    }
    let source_sha256 =
        shards::source_sha256(&digests)
            .iter()
            .fold(String::new(), |mut hex, byte| {
                let _ = write!(hex, "{byte:02x}");
                hex
            });
    Ok(ShardVerification {
        schema_version: DOCTOR_SCHEMA_VERSION,
        command: "doctor.verify_shards",
        model_id: arch.id(),
        path: resolved,
        source_sha256,
        verified: errors.is_empty() && shards.iter().all(|shard| shard.verified),
        shards,
        errors,
    })
}

fn compare_source_shards(
    digests: &[crate::native_engine::shards::ShardDigest],
    pins: &[(&str, &str)],
    pin_sizes: &[u64],
) -> Vec<SourceShardVerification> {
    digests
        .iter()
        .map(|digest| {
            // A complete single-shard checkpoint may be renamed. In an indexed
            // checkpoint the shard names, not just their positions, bind the pins.
            let position = if pins.len() == 1 && digests.len() == 1 {
                Some(0)
            } else {
                pins.iter().position(|(name, _)| *name == digest.name)
            };
            let expected = position
                .and_then(|position| pins.get(position).zip(pin_sizes.get(position)))
                .map(|((_, hash), size)| (*hash, *size));
            let actual = digest.sha256_hex();
            let verified = expected == Some((actual.as_str(), digest.size));
            let error = match expected {
                Some((expected, size)) if !verified => Some(format!(
                    "{} has {} bytes and SHA-256 {actual}, expected {size} bytes and \
                     pinned SHA-256 {expected}",
                    digest.name, digest.size
                )),
                None => Some(format!("{} has no pinned source SHA-256", digest.name)),
                _ => None,
            };
            SourceShardVerification {
                name: digest.name.clone(),
                size: digest.size,
                expected_size: expected.map(|(_, size)| size),
                sha256: actual,
                expected_sha256: expected.map(|(hash, _)| hash.to_owned()),
                verified,
                error,
            }
        })
        .collect()
}

/// Hash the inspected source plan while checking that its files and index
/// remain the same. The callback is the production cancellation checkpoint;
/// tests use it to exercise deterministic changes during streaming.
fn hash_source_shards(
    source: &crate::native_engine::shards::SourceShards,
    checkpoint_path: &Path,
    prefixes: Option<&[Vec<u8>]>,
    mut checkpoint: impl FnMut() -> FocrResult<()>,
) -> FocrResult<Vec<crate::native_engine::shards::ShardDigest>> {
    use crate::native_engine::{self, shards};
    use std::io::Read as _;

    let mut digests = Vec::with_capacity(source.files().len());
    let mut versions = Vec::with_capacity(source.files().len());
    for (position, (name, path)) in source.files().iter().enumerate() {
        checkpoint()?;
        native_engine::validate_model_file_type(path)?;
        let file = std::fs::File::open(path).map_err(|error| {
            FocrError::ModelNotFound(format!("cannot read {}: {error}", path.display()))
        })?;
        let before = file.metadata().map_err(|error| {
            FocrError::ModelNotFound(format!("cannot stat {}: {error}", path.display()))
        })?;
        if !before.is_file() {
            return Err(FocrError::FormatMismatch(format!(
                "{} is not a regular source shard",
                path.display()
            )));
        }
        let prefix = prefixes.and_then(|prefixes| prefixes.get(position));
        let mut prefix_read = 0usize;
        let mut prefix_changed = false;
        // One extra byte detects growth without following an append-only
        // writer indefinitely. Retain the descriptor for its metadata check.
        let (size, sha256) = shards::stream_sha256(
            (&file).take(before.len().saturating_add(1)),
            path,
            |chunk| {
                checkpoint()?;
                if let Some(prefix) = prefix {
                    let take = chunk.len().min(prefix.len() - prefix_read);
                    prefix_changed |= chunk[..take] != prefix[prefix_read..prefix_read + take];
                    prefix_read += take;
                }
                Ok(())
            },
        )?;
        checkpoint()?;
        if size != before.len() {
            return Err(FocrError::FormatMismatch(format!(
                "{} changed size while it was hashed ({} -> {size} bytes)",
                path.display(),
                before.len()
            )));
        }
        if prefix_changed || prefix.is_some_and(|prefix| prefix_read != prefix.len()) {
            return Err(FocrError::FormatMismatch(format!(
                "{} header changed between validation and hashing",
                path.display()
            )));
        }
        let after = file.metadata().map_err(|error| {
            FocrError::ModelNotFound(format!("cannot stat {}: {error}", path.display()))
        })?;
        if !same_source_file(&before, &after) {
            return Err(FocrError::FormatMismatch(format!(
                "{} changed while it was hashed",
                path.display()
            )));
        }
        digests.push(shards::ShardDigest {
            name: name.clone(),
            size,
            sha256,
        });
        versions.push(before);
    }
    // Earlier files may change while later shards are read. Following the
    // supplied paths also detects retargeted HF snapshot symlinks.
    for ((_, path), before) in source.files().iter().zip(versions) {
        checkpoint()?;
        let after = std::fs::metadata(path).map_err(|error| {
            FocrError::ModelNotFound(format!("cannot stat {}: {error}", path.display()))
        })?;
        if !same_source_file(&before, &after) {
            return Err(FocrError::FormatMismatch(format!(
                "{} changed while its source shards were verified",
                path.display()
            )));
        }
    }
    if let Some(index) = source.index() {
        checkpoint()?;
        native_engine::validate_model_file_type(checkpoint_path)?;
        if &shards::read_index(checkpoint_path)? != index {
            return Err(FocrError::FormatMismatch(format!(
                "{} changed while its source shards were verified",
                checkpoint_path.display()
            )));
        }
    }
    Ok(digests)
}

/// Compare the target file, not the spelling of a snapshot symlink. Unix
/// change time catches same-size writes even if mtime is restored, and the
/// device/inode pair detects replacement of the supplied path.
fn same_source_file(before: &std::fs::Metadata, after: &std::fs::Metadata) -> bool {
    if !after.is_file()
        || before.len() != after.len()
        || before.modified().ok() != after.modified().ok()
        || before
            .created()
            .ok()
            .zip(after.created().ok())
            .is_some_and(|(left, right)| left != right)
    {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        if before.dev() != after.dev()
            || before.ino() != after.ino()
            || before.ctime() != after.ctime()
            || before.ctime_nsec() != after.ctime_nsec()
        {
            return false;
        }
    }
    true
}

fn detect_stale_focrq_format(root: &DoctorRoot, out: &mut Vec<Finding>) {
    let entries = model_cache_dirs(root)
        .into_iter()
        .filter_map(|dir| std::fs::read_dir(dir).ok())
        .flatten();
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        // exFAT/AppleDouble junk is never a model artifact (bd-re8.19 class).
        if name.starts_with('.') || !name.ends_with(".focrq") {
            continue;
        }
        let Ok(prefix) = prefix_reader::read_prefix(&path, 16) else {
            continue;
        };
        fn version_of(prefix: &[u8]) -> Option<u32> {
            if prefix.len() < 10 || &prefix[..6] != crate::native_engine::weights::FOCRQ_MAGIC {
                return None;
            }
            Some(u32::from_le_bytes([
                prefix[6], prefix[7], prefix[8], prefix[9],
            ]))
        }
        if let Some(version) = version_of(prefix.as_bytes()) {
            let current = crate::native_engine::weights::FOCRQ_FORMAT_VERSION;
            if version != current {
                out.push(Finding {
                    detector: "stale_focrq_format",
                    severity: "error",
                    path: Some(path.display().to_string()),
                    message: format!(
                        "{name}: format version {version} != current {current}"
                    ),
                    fixability: Fixability::RefusedUnsafe {
                        recommended_command: format!(
                            "focr pull   # re-fetch a current artifact (re-quantizing locally: `focr convert <safetensors> -o {name}`)"
                        ),
                    },
                });
            }
        }
    }
}

/// An installed `.focrq` whose `tokenizer.json` is missing, or is not the file
/// its model pins (U2-E7): chiefly v1's tokenizer beside a v2 artifact, or the
/// reverse. A foreign file refuses the open; a missing one fails the first
/// page. `focr pull <model>` re-installs the package with its pinned
/// tokenizer; the doctor never touches the file.
fn detect_sidecar_tokenizers(root: &DoctorRoot, out: &mut Vec<Finding>) {
    let entries = model_cache_dirs(root)
        .into_iter()
        .filter_map(|dir| std::fs::read_dir(dir).ok())
        .flatten();
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') || !name.ends_with(".focrq") {
            continue;
        }
        let Some(fault) = crate::native_engine::sidecar_tokenizer_fault(&entry.path()) else {
            continue;
        };
        let model = fault.model_id;
        let (detector, message) = match (&fault.refusal, fault.owner) {
            (None, _) => (
                "missing_tokenizer",
                format!("{name} ({model}) has no tokenizer.json beside it"),
            ),
            (Some(refusal), Some(owner)) => (
                "tokenizer_mismatch",
                format!("{name} ({model}) sits beside {owner}'s tokenizer.json: {refusal}"),
            ),
            (Some(refusal), None) => ("tokenizer_mismatch", format!("{name} ({model}): {refusal}")),
        };
        out.push(Finding {
            detector,
            severity: "error",
            path: Some(fault.tokenizer_path.display().to_string()),
            message,
            fixability: Fixability::RefusedUnsafe {
                recommended_command: fault.recommended_command,
            },
        });
    }
}

/// Each installed model package that `focr ocr --model <id>` would not load
/// (U2-E7): nothing in the cache resolves to it, as after an upgrade that moves
/// the artifact version, or what it resolves to fails the header checks.
/// [`detect_model_not_resolvable`] asks only about the default model. An
/// artifact another detector already reports (a stale format, no read
/// permission) is left to that finding.
fn detect_unloadable_installed_models(root: &DoctorRoot, out: &mut Vec<Finding>) {
    let models = root.models_dir();
    let manifest = crate::dist::builtin_manifest().ok();
    let published = |id: &str| {
        manifest
            .as_ref()
            .is_some_and(|manifest| manifest.model == id || manifest.models.contains_key(id))
    };
    for package in model_cache_dirs(root)
        .into_iter()
        .filter(|dir| *dir != models)
    {
        let Some(id) = package.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        let Some(fault) = crate::native_engine::installed_model_fault(&models, id) else {
            continue;
        };
        let artifact = fault
            .artifact
            .map(|artifact| artifact.display().to_string());
        if artifact.is_some() && out.iter().any(|finding| finding.path == artifact) {
            continue;
        }
        out.push(Finding {
            detector: "installed_model_not_loadable",
            severity: "error",
            path: Some(artifact.unwrap_or_else(|| package.display().to_string())),
            message: format!(
                "{id} is installed but `focr ocr --model {id}` would not load it: {}",
                fault.refusal
            ),
            fixability: if published(id) {
                Fixability::RefusedUnsafe {
                    recommended_command: format!("focr pull {id}"),
                }
            } else {
                Fixability::AdviceOnly {
                    hint: format!("`focr pull` does not publish {id}; re-install its artifact"),
                }
            },
        });
    }
}

#[cfg(unix)]
fn detect_unreadable_cache_entries(root: &DoctorRoot, out: &mut Vec<Finding>) {
    use std::os::unix::fs::PermissionsExt;
    let entries = model_cache_dirs(root)
        .into_iter()
        .filter_map(|dir| std::fs::read_dir(dir).ok())
        .flatten();
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') || !path.is_file() {
            continue;
        }
        let Ok(meta) = std::fs::metadata(&path) else {
            continue;
        };
        if meta.permissions().mode() & 0o400 == 0 {
            out.push(Finding {
                detector: "unreadable_cache_entry",
                severity: "error",
                path: Some(path.display().to_string()),
                message: format!(
                    "{name}: owner has no read permission (mode {:o})",
                    meta.permissions().mode() & 0o7777
                ),
                fixability: Fixability::Auto {
                    op: "chmod_u_rw".into(),
                },
            });
        }
    }
}

#[cfg(not(unix))]
fn detect_unreadable_cache_entries(_root: &DoctorRoot, _out: &mut Vec<Finding>) {}

fn staging_download_is_active(path: &Path) -> bool {
    let Some(lock_path) = crate::dist::pull_lock_path_for_staging(path) else {
        return false;
    };
    let metadata = match std::fs::symlink_metadata(&lock_path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return false,
        Err(_) => return true,
    };
    if metadata.file_type().is_symlink() || !metadata.is_file() {
        return true;
    }
    let file = match std::fs::File::options()
        .read(true)
        .write(true)
        .open(&lock_path)
    {
        Ok(file) => file,
        Err(_) => return true,
    };
    crate::dist::try_lock_settled(&file).is_err()
}

fn detect_orphaned_partials_in_dir(directory: &Path, out: &mut Vec<Finding>) {
    let Ok(entries) = std::fs::read_dir(directory) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        // macOS represents extended attributes as `._*` AppleDouble files on
        // filesystems such as exFAT. They shadow the real staging file and must
        // not become a second repair candidate.
        if !name.starts_with("._")
            && (name.ends_with(".tmp") || name.ends_with(".partial"))
            && !staging_download_is_active(&path)
        {
            out.push(Finding {
                detector: "orphaned_partial_download",
                severity: "warn",
                path: Some(path.display().to_string()),
                message: format!("{name}: leftover partial/temp file in the model cache"),
                fixability: Fixability::Auto {
                    op: "quarantine".into(),
                },
            });
        }
    }
}

fn detect_orphaned_partials(root: &DoctorRoot, out: &mut Vec<Finding>) {
    let models = root.models_dir();
    detect_orphaned_partials_in_dir(&models, out);
    let Ok(entries) = std::fs::read_dir(&models) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(metadata) = std::fs::symlink_metadata(&path) else {
            continue;
        };
        if metadata.is_dir() && !metadata.file_type().is_symlink() {
            detect_orphaned_partials_in_dir(&path, out);
        }
    }
}

/// The model whose package directory (`models/<id>/`) has coordination key
/// `key`: a registry id or an installed package's name.
fn package_model_for_key(models: &Path, key: &str) -> Option<String> {
    let installed = std::fs::read_dir(models)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| entry.file_name().to_str().map(str::to_owned))
        .filter(|name| !name.starts_with('.'));
    crate::model_arch::registry()
        .iter()
        .map(|arch| arch.id().to_owned())
        .chain(installed)
        .find(|id| crate::dist::package_key(id) == key)
}

/// A per-model package install (bd-jprb) leaves hidden state beside
/// `models/<id>/` only when it is interrupted: an abandoned stage, or the
/// previous package moved aside by a commit that did not finish. A live pull
/// holds the package lock, so its state is not reported. The repair is the
/// pull itself, which recovers this state under the lock before anything
/// else, so doctor names it instead of moving package directories.
fn detect_package_transactions(root: &DoctorRoot, out: &mut Vec<Finding>) {
    use crate::dist::PullState;
    let models = root.models_dir();
    let Ok(entries) = std::fs::read_dir(&models) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some(state) = crate::dist::parse_pull_state(&name) else {
            continue;
        };
        if !std::fs::symlink_metadata(&path).is_ok_and(|metadata| metadata.is_dir())
            || staging_download_is_active(&path)
        {
            continue;
        }
        let model = package_model_for_key(&models, state.key());
        let command = format!("focr pull {}", model.as_deref().unwrap_or("<model>"));
        let model = model.unwrap_or_else(|| "a model".to_owned());
        let (detector, severity, message) = match state {
            PullState::PackageStage { .. } => (
                "abandoned_package_stage",
                "warn",
                format!(
                    "{name}: the {model} package an interrupted pull was assembling; `{command}` \
                     removes it"
                ),
            ),
            PullState::PackageAside { .. } if models.join(&model).is_dir() => (
                "superseded_package_left",
                "warn",
                format!(
                    "{name}: the previous {model} package, left by an interrupted pull after \
                     the new one was installed; `{command}` removes it"
                ),
            ),
            PullState::PackageAside { .. } => (
                "interrupted_package_install",
                "error",
                format!(
                    "{name}: an interrupted pull moved the installed {model} package aside \
                     and did not finish, so {model} is not installed; `{command}` restores it"
                ),
            ),
        };
        out.push(Finding {
            detector,
            severity,
            path: Some(path.display().to_string()),
            message,
            fixability: Fixability::RefusedUnsafe {
                recommended_command: command,
            },
        });
    }
}

/// Read only the first `n` bytes (a 3.6 GB artifact must never be pulled
/// into RAM to check a 10-byte header).
pub(crate) mod prefix_reader {
    use std::io::Read;
    use std::path::Path;

    pub struct PrefixBytes(Vec<u8>);
    impl PrefixBytes {
        pub fn as_bytes(&self) -> &[u8] {
            &self.0
        }
    }

    pub fn read_prefix(path: &Path, n: usize) -> std::io::Result<PrefixBytes> {
        let mut f = std::fs::File::open(path)?;
        let mut buf = vec![0u8; n];
        let mut filled = 0;
        while filled < n {
            let k = f.read(&mut buf[filled..])?;
            if k == 0 {
                break;
            }
            filled += k;
        }
        buf.truncate(filled);
        Ok(PrefixBytes(buf))
    }
}

// ─────────────────────── the mutation chokepoint ───────────────────────
//
// EVERY disk write under `--fix` lives inside this module — the code-search
// test enforces it. Backups first, hashes always, one lock for the run.

pub mod mutation {
    use super::{DOCTOR_SCHEMA_VERSION, DoctorRoot, EXIT_CONCURRENCY_LOST};
    use crate::{FocrError, FocrResult};
    use serde::{Deserialize, Serialize};
    use std::io::Write as _;
    use std::path::{Path, PathBuf};

    /// One reversible action, as recorded in `actions.jsonl`.
    #[derive(Clone, Debug, Serialize, Deserialize)]
    pub struct Action {
        pub schema_version: u32,
        pub op: String,
        pub path: String,
        pub before_hash: String,
        pub after_hash: String,
        pub before_mode: Option<u32>,
        pub after_mode: Option<u32>,
        /// Backup file name inside the run's `backups/` dir (None for
        /// pure-metadata ops where the bytes were not touched — the bytes
        /// backup is still taken for uniformity when the file is readable).
        pub backup: Option<String>,
    }

    /// A live `--fix` run: owns the lock, the run dir, and the action log.
    pub struct DoctorRun {
        pub id: String,
        root_cache: PathBuf,
        dir: PathBuf,
        lock: PathBuf,
        pub actions: Vec<Action>,
    }

    pub fn sha256_file(path: &Path) -> String {
        use sha2::{Digest, Sha256};
        match std::fs::read(path) {
            Ok(bytes) => {
                let mut h = Sha256::new();
                h.update(&bytes);
                format!("{:x}", h.finalize())
            }
            Err(_) => "unreadable".into(),
        }
    }

    impl DoctorRun {
        /// Open a run: acquire the lock (exit-5 contract on contention),
        /// create `.doctor/runs/<id>/backups/`.
        ///
        /// # Errors
        /// A held lock maps to the doctor exit-5 contract; IO errors bubble.
        pub fn begin(root: &DoctorRoot, id: &str) -> FocrResult<Self> {
            std::fs::create_dir_all(root.runs_dir())
                .map_err(|e| FocrError::Other(anyhow::anyhow!("create runs dir: {e}")))?;
            let lock = root.lock_path();
            match std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&lock)
            {
                Ok(mut f) => {
                    let _ = writeln!(f, "{}", std::process::id());
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    return Err(FocrError::Other(anyhow::anyhow!(
                        "doctor lock held ({}) — another doctor run is live (exit {})",
                        lock.display(),
                        EXIT_CONCURRENCY_LOST
                    )));
                }
                Err(e) => {
                    return Err(FocrError::Other(anyhow::anyhow!(
                        "acquire doctor lock: {e}"
                    )));
                }
            }
            let dir = root.runs_dir().join(id);
            std::fs::create_dir_all(dir.join("backups"))
                .map_err(|e| FocrError::Other(anyhow::anyhow!("create run dir: {e}")))?;
            Ok(Self {
                id: id.to_string(),
                root_cache: root.cache_root.clone(),
                dir,
                lock,
                actions: Vec::new(),
            })
        }

        fn backups_dir(&self) -> PathBuf {
            self.dir.join("backups")
        }

        fn backup_name(&self, path: &Path) -> String {
            format!(
                "{:03}_{}",
                self.actions.len(),
                path.file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default()
            )
        }

        fn guard_blast_radius(&self, path: &Path) -> FocrResult<()> {
            if !path.starts_with(&self.root_cache) {
                return Err(FocrError::Other(anyhow::anyhow!(
                    "REFUSED: {} is outside the doctor's blast radius ({})",
                    path.display(),
                    self.root_cache.display()
                )));
            }
            Ok(())
        }

        fn record(&mut self, action: Action) -> FocrResult<()> {
            let line = serde_json::to_string(&action)
                .map_err(|e| FocrError::Other(anyhow::anyhow!("serialize action: {e}")))?;
            let log = self.dir.join("actions.jsonl");
            let mut f = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&log)
                .map_err(|e| FocrError::Other(anyhow::anyhow!("open {}: {e}", log.display())))?;
            writeln!(f, "{line}")
                .map_err(|e| FocrError::Other(anyhow::anyhow!("append action: {e}")))?;
            f.sync_all().ok();
            self.actions.push(action);
            Ok(())
        }

        /// chmod the file owner-readable/writable, backing up bytes + mode.
        #[cfg(unix)]
        pub fn chmod_readable(&mut self, path: &Path) -> FocrResult<()> {
            use std::os::unix::fs::PermissionsExt;
            self.guard_blast_radius(path)?;
            let before_mode = std::fs::metadata(path)
                .map_err(|e| FocrError::Other(anyhow::anyhow!("stat {}: {e}", path.display())))?
                .permissions()
                .mode()
                & 0o7777;
            // Bytes-backup for uniform reversibility (readable only after we
            // grant ourselves read — so hash/backup may be pre- or post-chmod;
            // the mode is what this op changes, the bytes must not change).
            let before_hash = sha256_file(path);
            let new_mode = before_mode | 0o600;
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(new_mode))
                .map_err(|e| FocrError::Other(anyhow::anyhow!("chmod {}: {e}", path.display())))?;
            let backup = self.backup_name(path);
            std::fs::copy(path, self.backups_dir().join(&backup))
                .map_err(|e| FocrError::Other(anyhow::anyhow!("backup {}: {e}", path.display())))?;
            let after_hash = sha256_file(path);
            self.record(Action {
                schema_version: DOCTOR_SCHEMA_VERSION,
                op: "chmod_u_rw".into(),
                path: path.display().to_string(),
                before_hash,
                after_hash,
                before_mode: Some(before_mode),
                after_mode: Some(new_mode),
                backup: Some(backup),
            })
        }

        /// Quarantine (reversibly move) an orphaned file into the run's backups.
        pub fn quarantine(&mut self, path: &Path) -> FocrResult<()> {
            self.guard_blast_radius(path)?;
            let before_hash = sha256_file(path);
            let backup = self.backup_name(path);
            let dest = self.backups_dir().join(&backup);
            std::fs::rename(path, &dest).map_err(|e| {
                FocrError::Other(anyhow::anyhow!("quarantine {}: {e}", path.display()))
            })?;
            self.record(Action {
                schema_version: DOCTOR_SCHEMA_VERSION,
                op: "quarantine".into(),
                path: path.display().to_string(),
                before_hash: before_hash.clone(),
                after_hash: "absent".into(),
                before_mode: None,
                after_mode: None,
                backup: Some(backup),
            })
        }

        /// Roll back every action of THIS run, newest first (used when a fix
        /// fails mid-run: exit-3 contract).
        pub fn rollback(&mut self, root: &DoctorRoot) -> FocrResult<usize> {
            let actions = std::mem::take(&mut self.actions);
            let n = actions.len();
            undo_actions(root, &self.dir, actions.into_iter().rev())?;
            Ok(n)
        }
    }

    impl Drop for DoctorRun {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.lock);
        }
    }

    /// Restore a sequence of actions (already reversed by the caller),
    /// verifying each restored file hashes back to its recorded
    /// `before_hash`. Fails CLOSED on a missing backup.
    pub fn undo_actions<I>(root: &DoctorRoot, run_dir: &Path, actions: I) -> FocrResult<()>
    where
        I: Iterator<Item = Action>,
    {
        for a in actions {
            let path = PathBuf::from(&a.path);
            if !path.starts_with(&root.cache_root) {
                return Err(FocrError::Other(anyhow::anyhow!(
                    "undo refused: {} outside blast radius",
                    a.path
                )));
            }
            match a.op.as_str() {
                "quarantine" => {
                    let backup = a.backup.as_deref().ok_or_else(|| {
                        FocrError::Other(anyhow::anyhow!(
                            "undo failed closed: quarantine of {} has no backup",
                            a.path
                        ))
                    })?;
                    let src = run_dir.join("backups").join(backup);
                    if !src.exists() {
                        return Err(FocrError::Other(anyhow::anyhow!(
                            "undo failed closed: backup {} missing",
                            src.display()
                        )));
                    }
                    std::fs::rename(&src, &path).map_err(|e| {
                        FocrError::Other(anyhow::anyhow!("restore {}: {e}", a.path))
                    })?;
                    let restored = sha256_file(&path);
                    if restored != a.before_hash {
                        return Err(FocrError::Other(anyhow::anyhow!(
                            "undo verification failed: {} restored hash {} != recorded {}",
                            a.path,
                            restored,
                            a.before_hash
                        )));
                    }
                }
                "chmod_u_rw" => {
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::PermissionsExt;
                        let mode = a.before_mode.ok_or_else(|| {
                            FocrError::Other(anyhow::anyhow!(
                                "undo failed closed: chmod of {} has no before_mode",
                                a.path
                            ))
                        })?;
                        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(mode))
                            .map_err(|e| {
                                FocrError::Other(anyhow::anyhow!("restore mode {}: {e}", a.path))
                            })?;
                    }
                }
                other => {
                    return Err(FocrError::Other(anyhow::anyhow!(
                        "undo failed closed: unknown op {other:?} in actions.jsonl"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Load a past run's actions for `doctor undo <run-id>`.
    ///
    /// # Errors
    /// Missing run dir / malformed action lines fail closed.
    pub fn load_actions(root: &DoctorRoot, run_id: &str) -> FocrResult<(PathBuf, Vec<Action>)> {
        let dir = root.runs_dir().join(run_id);
        let log = dir.join("actions.jsonl");
        let text = std::fs::read_to_string(&log)
            .map_err(|e| FocrError::Other(anyhow::anyhow!("no run {run_id}: {e}")))?;
        let mut actions = Vec::new();
        for (i, line) in text.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let a: Action = serde_json::from_str(line).map_err(|e| {
                FocrError::Other(anyhow::anyhow!("actions.jsonl line {}: {e}", i + 1))
            })?;
            actions.push(a);
        }
        Ok((dir, actions))
    }
}

// ─────────────────────────── fix orchestration ───────────────────────────

/// Outcome of `--fix` over one findings list.
#[derive(Debug, Serialize)]
pub struct FixReport {
    pub run_id: String,
    pub fixed: usize,
    pub refused: usize,
    pub advice_only: usize,
    pub failed_rolled_back: bool,
    pub exit_code: i32,
}

/// Apply `--fix`: Auto findings go through the chokepoint; RefusedUnsafe and
/// AdviceOnly are reported, never forced. A failed auto-fix rolls back THIS
/// run's actions and reports the exit-3 contract.
///
/// # Errors
/// Lock contention (exit-5 contract) or unrecoverable IO.
pub fn fix(root: &DoctorRoot, findings: &[Finding], run_id: &str) -> FocrResult<FixReport> {
    let mut run = mutation::DoctorRun::begin(root, run_id)?;
    let mut fixed = 0usize;
    let mut refused = 0usize;
    let mut advice = 0usize;
    for f in findings {
        match &f.fixability {
            Fixability::Auto { op } => {
                let path = f.path.as_deref().map(PathBuf::from).ok_or_else(|| {
                    FocrError::Other(anyhow::anyhow!("auto finding without a path"))
                })?;
                let applied = match op.as_str() {
                    #[cfg(unix)]
                    "chmod_u_rw" => run.chmod_readable(&path),
                    "quarantine" => run.quarantine(&path),
                    other => Err(FocrError::Other(anyhow::anyhow!("unknown auto op {other}"))),
                };
                match applied {
                    Ok(()) => fixed += 1,
                    Err(e) => {
                        let undone = run.rollback(root)?;
                        eprintln!("focr doctor: fix failed ({e}); rolled back {undone} action(s)");
                        return Ok(FixReport {
                            run_id: run.id.clone(),
                            fixed: 0,
                            refused,
                            advice_only: advice,
                            failed_rolled_back: true,
                            exit_code: EXIT_FAILED_ROLLED_BACK,
                        });
                    }
                }
            }
            Fixability::RefusedUnsafe { .. } => refused += 1,
            Fixability::AdviceOnly { .. } => advice += 1,
        }
    }
    let exit_code = if fixed > 0 && refused == 0 && advice == 0 {
        EXIT_HEALTHY
    } else if fixed > 0 {
        EXIT_PARTIAL
    } else if refused > 0 {
        EXIT_REFUSED_UNSAFE
    } else if advice > 0 {
        EXIT_PARTIAL
    } else {
        EXIT_HEALTHY
    };
    Ok(FixReport {
        run_id: run.id.clone(),
        fixed,
        refused,
        advice_only: advice,
        failed_rolled_back: false,
        exit_code,
    })
}

/// `doctor undo <run-id>`: restore byte-for-byte from the run's backups,
/// newest action first, verifying recorded hashes; fails closed.
///
/// # Errors
/// Missing run/backup, hash mismatch after restore, or IO.
pub fn undo(root: &DoctorRoot, run_id: &str) -> FocrResult<usize> {
    let (dir, actions) = mutation::load_actions(root, run_id)?;
    let n = actions.len();
    mutation::undo_actions(root, &dir, actions.into_iter().rev())?;
    Ok(n)
}

/// The capabilities contract (read the tool, not a doc).
#[must_use]
pub fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "schema_version": DOCTOR_SCHEMA_VERSION,
        "command": "doctor.capabilities",
        "contract_version": 1,
        "detectors": [
            {"name": "model_not_resolvable", "fix": "advice_only"},
            {"name": "stale_focrq_format", "fix": "refused_unsafe (re-quantization is irreversible; exact command recommended)"},
            {"name": "missing_tokenizer", "fix": "refused_unsafe (`focr pull <model>` re-installs the package with its pinned tokenizer)"},
            {"name": "tokenizer_mismatch", "fix": "refused_unsafe (`focr pull <model>` re-installs the package with its pinned tokenizer)"},
            {"name": "unreadable_cache_entry", "fix": "auto (chmod_u_rw, mode+bytes backed up)", "platform": "unix"},
            {"name": "installed_model_not_loadable", "fix": "refused_unsafe (`focr pull <model>` re-installs a published model; advice_only otherwise)"},
            {"name": "orphaned_partial_download", "fix": "auto (quarantine into the run's backups; reversible)"},
            {"name": "abandoned_package_stage", "fix": "refused_unsafe (`focr pull <model>` removes it under the package lock)"},
            {"name": "superseded_package_left", "fix": "refused_unsafe (`focr pull <model>` removes it under the package lock)"},
            {"name": "interrupted_package_install", "fix": "refused_unsafe (`focr pull <model>` restores the previous package under the package lock)"},
            {"name": "interrupted_document_run", "fix": "refused_unsafe (the journal and checkpoint are resumable state; its command continues the run)"},
            {"name": "kept_document_checkpoint", "fix": "advice_only"},
        ],
        "fixers": ["chmod_u_rw", "quarantine"],
        "exit_codes": {
            "0": "healthy / all fixed",
            "1": "findings present (detect-only)",
            "2": "partial fix",
            "3": "fix failed and was rolled back",
            "4": "refused unsafe (nothing auto-fixable)",
            "5": "concurrency lost (doctor lock held)",
        },
        "mutation_contract": "single chokepoint: backup-first into .doctor/runs/<run-id>/backups/, before/after SHA-256 + mode in actions.jsonl, one lock per run; blast radius = the user cache root only",
        "undo": "focr doctor undo <run-id>  # byte-for-byte restore, hash-verified, fails closed",
        "verify_shards": {
            "command": "focr doctor --verify-shards <path> --json",
            "scope": "raw safetensors directory, index or single shard; streaming full-file SHA-256 against pinned source shards, without loading weights or checking tokenizer readiness",
            "read_only": true,
            "exit_codes": {
                "0": "checkpoint headers validate and every source shard matches its pin",
                "1": "source hash, header or shard count mismatch",
                "2": "conflicting command options",
                "3": "missing or unreadable checkpoint/shard",
                "6": "verification cancelled",
                "7": "invalid index, nonregular file, converted artifact or checkpoint without identifiable source pins",
            },
        },
        "env": ["HOME (cache root)", "FOCR_MODEL_PATH", "FOCR_MODEL_DIR"],
        "run_artifact_schema_version": DOCTOR_SCHEMA_VERSION,
    })
}

/// The paste-ready agent handbook (`doctor robot-docs`).
#[must_use]
pub fn robot_docs() -> String {
    let mut s = String::new();
    let _ = writeln!(
        s,
        "# focr doctor — agent handbook (contract v{DOCTOR_SCHEMA_VERSION})"
    );
    let _ = writeln!(
        s,
        "\nfocr doctor                # detect-only. exit 0 healthy, 1 findings"
    );
    let _ = writeln!(
        s,
        "focr doctor --json         # same, one JSON object on stdout"
    );
    let _ = writeln!(
        s,
        "focr doctor --dry-run      # worst-case blast radius, NO mutation"
    );
    let _ = writeln!(
        s,
        "focr doctor --fix          # safe repairs only. exit 0/2/3/4/5 (see capabilities)"
    );
    let _ = writeln!(
        s,
        "focr doctor --verify-shards <path> --json  # read-only raw checkpoint hashes. exit 0/1/2/3/6/7 (separate from repair codes; see capabilities)"
    );
    let _ = writeln!(
        s,
        "focr doctor undo <run-id>  # byte-for-byte restore, hash-verified"
    );
    let _ = writeln!(
        s,
        "focr doctor capabilities --json   # the full contract, from the tool"
    );
    let _ = writeln!(
        s,
        "\nRules: detect-then-fix; every write is backed up first under"
    );
    let _ = writeln!(
        s,
        ".doctor/runs/<run-id>/backups/ with SHA-256s in actions.jsonl;"
    );
    let _ = writeln!(
        s,
        "irreversible repairs are REFUSED with the exact command to run instead;"
    );
    let _ = writeln!(s, "blast radius is the user cache root only.");
    s
}

#[cfg(test)]
mod shard_verification_tests {
    use super::*;
    use crate::native_engine::{
        read_source_headers,
        shards::{ShardDigest, SourceShards},
    };
    use sha2::{Digest as _, Sha256};

    #[test]
    fn shard_verification_checks_cancellation_before_opening_a_source() {
        let stage = std::sync::Arc::new(crate::StageStop::default());
        stage.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        let _running = crate::RunningStage::enter(stage);
        let error = super::verify_shards(std::path::Path::new("/nonexistent/checkpoint"))
            .expect_err("a stopped verification must not open its input");
        assert!(matches!(error, crate::FocrError::Timeout(_)), "{error}");
    }

    #[test]
    fn shard_pins_bind_names_and_localize_a_corrupted_shard() {
        let first: [u8; 32] = Sha256::digest(b"first").into();
        let second: [u8; 32] = Sha256::digest(b"second").into();
        let first_pin = format!("{:x}", Sha256::digest(b"first"));
        let second_pin = format!("{:x}", Sha256::digest(b"second"));
        let pins = [
            ("b.safetensors", second_pin.as_str()),
            ("a.safetensors", first_pin.as_str()),
        ];
        let mut digests = vec![
            ShardDigest {
                name: "a.safetensors".into(),
                size: 5,
                sha256: first,
            },
            ShardDigest {
                name: "b.safetensors".into(),
                size: 6,
                sha256: second,
            },
        ];
        assert!(
            compare_source_shards(&digests, &pins, &[6, 5])
                .iter()
                .all(|shard| shard.verified)
        );
        digests[1].sha256[0] ^= 1;
        let verdicts = compare_source_shards(&digests, &pins, &[6, 5]);
        assert!(verdicts[0].verified);
        assert!(!verdicts[1].verified);
        assert!(
            verdicts[1]
                .error
                .as_ref()
                .unwrap()
                .contains("b.safetensors")
        );
        digests[0].name = "unlisted.safetensors".into();
        let verdicts = compare_source_shards(&digests, &pins, &[6, 5]);
        assert!(!verdicts[0].verified);
        assert!(verdicts[0].expected_sha256.is_none());
    }

    #[test]
    fn single_shard_pin_covers_a_renamed_file_but_not_extra_shards() {
        let sha256: [u8; 32] = Sha256::digest(b"checkpoint").into();
        let pin = format!("{:x}", Sha256::digest(b"checkpoint"));
        let pins = [("canonical.safetensors", pin.as_str())];
        let mut digests = vec![ShardDigest {
            name: "renamed.safetensors".into(),
            size: 10,
            sha256,
        }];
        assert!(compare_source_shards(&digests, &pins, &[10])[0].verified);
        digests.push(ShardDigest {
            name: "extra.safetensors".into(),
            size: 10,
            sha256,
        });
        assert!(
            compare_source_shards(&digests, &pins, &[10])
                .iter()
                .all(|shard| !shard.verified)
        );
    }

    struct Fixture {
        directory: PathBuf,
        index: PathBuf,
        bytes: [Vec<u8>; 2],
        hashes: [String; 2],
    }

    fn shard(name: &str, value: f32) -> Vec<u8> {
        let mut header = serde_json::Map::new();
        header.insert(
            name.into(),
            serde_json::json!({
                "dtype": "F32", "shape": [1], "data_offsets": [0, 4],
            }),
        );
        let header = serde_json::to_vec(&header).expect("tensor header");
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header);
        bytes.extend(value.to_le_bytes());
        bytes
    }

    impl Fixture {
        fn new(tag: &str) -> Self {
            let directory = std::env::temp_dir().join(format!(
                "focr_verify_shards_{tag}_{}_{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .expect("clock")
                    .as_nanos(),
            ));
            std::fs::create_dir_all(&directory).expect("source directory");
            let bytes = [shard("tensor_a", 1.0), shard("tensor_b", 2.0)];
            for (name, bytes) in ["model-a.safetensors", "model-b.safetensors"]
                .iter()
                .zip(&bytes)
            {
                std::fs::write(directory.join(name), bytes).expect("source shard");
            }
            let index = directory.join(crate::native_engine::shards::SHARD_INDEX_NAME);
            std::fs::write(&index, serde_json::to_vec(&serde_json::json!({
                "metadata": {"total_size": 8},
                "weight_map": {"tensor_a": "model-a.safetensors", "tensor_b": "model-b.safetensors"},
            })).expect("index JSON")).expect("source index");
            let hashes = bytes
                .each_ref()
                .map(|bytes| format!("{:x}", Sha256::digest(bytes)));
            Self {
                directory,
                index,
                bytes,
                hashes,
            }
        }

        fn digests(
            &self,
            checkpoint: impl FnMut() -> FocrResult<()>,
        ) -> FocrResult<Vec<ShardDigest>> {
            let source = SourceShards::open(&self.index)?;
            let (_, prefixes) = read_source_headers(&source)?;
            hash_source_shards(&source, &self.index, Some(&prefixes), checkpoint)
        }

        fn verdicts(&self, digests: &[ShardDigest]) -> Vec<SourceShardVerification> {
            let pins = [
                ("model-a.safetensors", self.hashes[0].as_str()),
                ("model-b.safetensors", self.hashes[1].as_str()),
            ];
            let sizes = self.bytes.each_ref().map(|bytes| bytes.len() as u64);
            compare_source_shards(digests, &pins, &sizes)
        }
    }

    #[test]
    fn source_verification_matches_every_shard_and_the_combined_identity() {
        let fixture = Fixture::new("intact");
        let digests = fixture.digests(|| Ok(())).expect("stable source");
        let verdicts = fixture.verdicts(&digests);
        let mut combined = Sha256::new();
        for (index, verdict) in verdicts.iter().enumerate() {
            assert!(verdict.verified, "{verdict:?}");
            assert_eq!(verdict.sha256, fixture.hashes[index]);
            assert_eq!(
                verdict.expected_size,
                Some(fixture.bytes[index].len() as u64)
            );
            combined.update(Sha256::digest(&fixture.bytes[index]));
            assert_eq!(
                std::fs::read(fixture.directory.join(&verdict.name)).unwrap(),
                fixture.bytes[index]
            );
        }
        let expected: [u8; 32] = combined.finalize().into();
        assert_eq!(
            crate::native_engine::shards::source_sha256(&digests),
            expected
        );
        // A digest match alone must not bypass the registered size pin.
        let pins = [(digests[0].name.as_str(), fixture.hashes[0].as_str())];
        let wrong_size = compare_source_shards(&digests[..1], &pins, &[1]);
        assert!(!wrong_size[0].verified);
        assert_eq!(wrong_size[0].expected_size, Some(1));
    }

    #[test]
    fn one_flipped_payload_byte_fails_only_the_corrupted_shard() {
        let fixture = Fixture::new("flipped");
        let clean = fixture.digests(|| Ok(())).unwrap();
        let mut damaged = fixture.bytes[1].clone();
        *damaged.last_mut().unwrap() ^= 1;
        let path = fixture.directory.join("model-b.safetensors");
        std::fs::write(&path, &damaged).unwrap();
        let digests = fixture
            .digests(|| Ok(()))
            .expect("corrupt payload with stable header");
        let verdicts = fixture.verdicts(&digests);
        assert!(verdicts[0].verified);
        assert!(!verdicts[1].verified);
        assert_eq!(verdicts[1].size, clean[1].size);
        assert_eq!(
            verdicts[1].expected_sha256.as_deref(),
            Some(fixture.hashes[1].as_str())
        );
        assert!(
            verdicts[1]
                .error
                .as_ref()
                .unwrap()
                .contains("model-b.safetensors")
        );
        assert_ne!(
            crate::native_engine::shards::source_sha256(&digests),
            crate::native_engine::shards::source_sha256(&clean)
        );
        assert_eq!(std::fs::read(path).unwrap(), damaged);
    }

    #[test]
    fn header_and_index_changes_during_verification_cannot_pass() {
        for (tag, index_changed) in [("header", false), ("index", true)] {
            let fixture = Fixture::new(tag);
            let mut checkpoints = 0;
            let error = fixture
                .digests(|| {
                    checkpoints += 1;
                    if checkpoints == 1 {
                        if index_changed {
                            let mut index: serde_json::Value =
                                serde_json::from_slice(&std::fs::read(&fixture.index).unwrap())
                                    .unwrap();
                            index["metadata"]["total_size"] = 12.into();
                            std::fs::write(&fixture.index, serde_json::to_vec(&index).unwrap())
                                .unwrap();
                        } else {
                            std::fs::write(
                                fixture.directory.join("model-a.safetensors"),
                                shard("tensor_c", 1.0),
                            )
                            .unwrap();
                        }
                    }
                    Ok(())
                })
                .expect_err("changed source plan must fail closed");
            assert!(matches!(error, FocrError::FormatMismatch(_)), "{error}");
            assert!(
                error.to_string().contains(if index_changed {
                    "index.json changed"
                } else {
                    "header changed"
                }),
                "{error}"
            );
        }
    }

    #[test]
    fn source_verification_rejects_edits_to_already_hashed_bytes() {
        for (tag, mutate_at) in [("during_read", 2), ("later_shard", 5)] {
            let fixture = Fixture::new(tag);
            let path = fixture.directory.join("model-a.safetensors");
            let modified = std::fs::metadata(&path).unwrap().modified().unwrap();
            let mut damaged = fixture.bytes[0].clone();
            *damaged.last_mut().unwrap() ^= 1;
            let mut checkpoints = 0;
            let error = fixture
                .digests(|| {
                    checkpoints += 1;
                    if checkpoints == mutate_at {
                        std::fs::write(&path, &damaged).unwrap();
                        std::fs::OpenOptions::new()
                            .write(true)
                            .open(&path)
                            .unwrap()
                            .set_modified(modified + std::time::Duration::from_secs(1))
                            .unwrap();
                    }
                    Ok(())
                })
                .expect_err("already-hashed bytes changed");
            assert!(checkpoints >= mutate_at);
            assert!(
                matches!(error, FocrError::FormatMismatch(_)),
                "{tag}: {error}"
            );
            assert!(error.to_string().contains("changed"), "{error}");
            assert_eq!(std::fs::read(path).unwrap(), damaged);
        }
    }

    #[cfg(unix)]
    #[test]
    fn source_verification_rejects_retargeted_snapshot_symlinks() {
        use std::os::unix::fs::symlink;

        let fixture = Fixture::new("retargeted");
        let path = fixture.directory.join("model-a.safetensors");
        let original = fixture.directory.join("original-blob");
        std::fs::rename(&path, &original).unwrap();
        symlink(&original, &path).unwrap();
        assert!(
            fixture
                .verdicts(&fixture.digests(|| Ok(())).unwrap())
                .iter()
                .all(|shard| shard.verified)
        );
        let modified = std::fs::metadata(&path).unwrap().modified().unwrap();
        let mut damaged = fixture.bytes[0].clone();
        *damaged.last_mut().unwrap() ^= 1;
        let replacement = fixture.directory.join("replacement-blob");
        std::fs::write(&replacement, &damaged).unwrap();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&replacement)
            .unwrap()
            .set_modified(modified)
            .unwrap();
        let link = fixture.directory.join("replacement-link");
        symlink(&replacement, &link).unwrap();
        let mut checkpoints = 0;
        let error = fixture
            .digests(|| {
                checkpoints += 1;
                if checkpoints == 2 {
                    std::fs::rename(&link, &path).unwrap();
                }
                Ok(())
            })
            .expect_err("same-size, same-mtime replacement must fail");
        assert!(matches!(error, FocrError::FormatMismatch(_)), "{error}");
        assert!(error.to_string().contains("changed"));
        assert_eq!(std::fs::read(original).unwrap(), fixture.bytes[0]);
        assert_eq!(std::fs::read(path).unwrap(), damaged);
    }

    #[test]
    fn source_verification_preserves_in_stream_cancellation() {
        let fixture = Fixture::new("cancelled");
        let mut checkpoints = 0;
        let error = fixture
            .digests(|| {
                checkpoints += 1;
                if checkpoints == 2 {
                    Err(FocrError::Cancelled)
                } else {
                    Ok(())
                }
            })
            .expect_err("streaming cancellation");
        assert!(matches!(error, FocrError::Cancelled), "{error}");
        assert_eq!(checkpoints, 2);
    }

    #[test]
    fn growing_source_is_bounded_to_its_initial_size_plus_one() {
        use std::io::Write as _;
        let fixture = Fixture::new("growing");
        let path = fixture.directory.join("model-a.safetensors");
        let mut checkpoints = 0;
        let error = fixture
            .digests(|| {
                checkpoints += 1;
                if matches!(checkpoints, 2 | 3) {
                    std::fs::OpenOptions::new()
                        .append(true)
                        .open(&path)
                        .unwrap()
                        .write_all(&[0; 4096])
                        .unwrap();
                }
                Ok(())
            })
            .expect_err("growing source must fail after a bounded read");
        assert!(matches!(error, FocrError::FormatMismatch(_)), "{error}");
        assert_eq!(
            checkpoints, 4,
            "open, original bytes, one extra byte, final checkpoint"
        );
        assert!(
            error
                .to_string()
                .contains(&format!("-> {} bytes", fixture.bytes[0].len() + 1)),
            "{error}"
        );
    }
}

#[cfg(test)]
mod document_run_tests {
    use super::*;
    use crate::native_engine::checkpoint::{Journal, KEYED_CHECKPOINT, KEYED_JOURNAL};

    fn root(test: &str) -> DoctorRoot {
        let cache_root =
            std::env::temp_dir().join(format!("focr_doctor_{test}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&cache_root);
        std::fs::create_dir_all(&cache_root).expect("create test root");
        DoctorRoot { cache_root }
    }

    /// A journal with only its key line, as a run writes it.
    fn write_journal(dir: &Path, command: &str) -> PathBuf {
        std::fs::create_dir_all(dir).expect("run directory");
        let path = dir.join(KEYED_JOURNAL);
        let mut journal = Journal::create(&path).expect("journal");
        journal
            .append(&[serde_json::json!({"kind": "key", "key": {}, "command": command})])
            .expect("key line");
        path
    }

    #[test]
    fn a_stale_run_is_reported_with_its_command_and_left_in_place() {
        let root = root("stale");
        let run = root.document_runs_dir().join("abc");
        let journal = write_journal(&run, "focr ocr book.pdf --multi-page");
        let checkpoint = run.join(KEYED_CHECKPOINT);
        std::fs::write(&checkpoint, b"state").expect("checkpoint");
        let findings: Vec<Finding> = detect(&root)
            .into_iter()
            .filter(|f| f.detector == "interrupted_document_run")
            .collect();
        assert_eq!(findings.len(), 1, "{findings:?}");
        assert_eq!(
            findings[0].fixability,
            Fixability::RefusedUnsafe {
                recommended_command: "focr ocr book.pdf --multi-page".into()
            }
        );
        assert!(findings[0].message.contains("with its checkpoint"));

        let report = fix(&root, &findings, "doctor-test").expect("the fix pass");
        assert_eq!((report.fixed, report.refused), (0, 1));
        assert_eq!(std::fs::read(&checkpoint).expect("kept"), b"state");
        assert!(journal.exists());
    }

    #[test]
    fn a_checkpoint_without_a_journal_is_a_finished_runs_and_a_damaged_journal_says_so() {
        let root = root("kept");
        let kept = root.document_runs_dir().join("kept");
        std::fs::create_dir_all(&kept).expect("run directory");
        std::fs::write(kept.join(KEYED_CHECKPOINT), b"state").expect("checkpoint");
        let damaged = root.document_runs_dir().join("damaged");
        std::fs::create_dir_all(&damaged).expect("run directory");
        std::fs::write(damaged.join(KEYED_JOURNAL), b"not json\n").expect("journal");
        let detected = detect(&root);
        let names: Vec<&str> = detected.iter().map(|f| f.detector).collect();
        assert!(names.contains(&"kept_document_checkpoint"), "{names:?}");
        let run = detected
            .iter()
            .find(|f| f.detector == "interrupted_document_run")
            .expect("the damaged run");
        assert!(run.message.contains("does not read"), "{}", run.message);
        assert!(matches!(run.fixability, Fixability::AdviceOnly { .. }));
    }
}

#[cfg(test)]
mod pull_coordination_tests {
    use super::*;

    #[test]
    fn live_pull_staging_is_not_reported_as_orphaned() {
        let root =
            std::env::temp_dir().join(format!("focr_doctor_pull_lock_{}", std::process::id()));
        std::fs::create_dir_all(&root).expect("create test root");
        let key = "a".repeat(32);
        let lock_path = root.join(format!(".focr-pull-{key}.lock"));
        let stage_path = root.join(format!(".focr-stage-{key}-{}-0.pkg", std::process::id()));
        let holder = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
            .expect("open lock");
        holder.try_lock().expect("hold pull lock");
        std::fs::create_dir(&stage_path).expect("create stage");

        assert!(staging_download_is_active(&stage_path));
        drop(holder);
        assert!(
            !staging_download_is_active(&stage_path),
            "descriptor release must make crash-left staging discoverable"
        );

        std::fs::remove_dir(stage_path).expect("remove stage");
        std::fs::remove_file(lock_path).expect("remove lock");
        std::fs::remove_dir(root).expect("remove test root");
    }

    /// bd-jprb: every model lives in a package, so the cache's file scans look
    /// inside packages. Pull state and a symlink stay out of them.
    #[cfg(unix)]
    #[test]
    fn a_model_package_is_scanned_like_the_cache_root() {
        use std::os::unix::fs::{PermissionsExt as _, symlink};

        let cache_root =
            std::env::temp_dir().join(format!("focr_doctor_packages_{}", std::process::id()));
        let root = DoctorRoot {
            cache_root: cache_root.clone(),
        };
        let models = root.models_dir();
        let package = models.join("unlimited-ocr");
        let pull_state = models.join(format!(".focr-prev-{}.pkg", "d".repeat(32)));
        std::fs::create_dir_all(&package).expect("create package");
        std::fs::create_dir_all(&pull_state).expect("create pull state");
        symlink(&package, models.join("linked")).expect("link a package");
        assert_eq!(
            model_cache_dirs(&root),
            [models.clone(), package.clone()],
            "hidden directories and symlinks are not packages"
        );

        let mut stale = crate::native_engine::weights::FOCRQ_MAGIC.to_vec();
        stale.extend_from_slice(
            &(crate::native_engine::weights::FOCRQ_FORMAT_VERSION + 1).to_le_bytes(),
        );
        stale.extend_from_slice(&[0; 8]);
        let artifact = package.join("unlimited-ocr.int8.focrq");
        std::fs::write(&artifact, &stale).expect("write a stale artifact");
        std::fs::write(pull_state.join("old.focrq"), &stale).expect("write into pull state");
        let mut findings = Vec::new();
        detect_stale_focrq_format(&root, &mut findings);
        assert_eq!(findings.len(), 1, "{findings:?}");
        assert_eq!(findings[0].detector, "stale_focrq_format");
        assert_eq!(findings[0].path.as_deref(), artifact.to_str());

        let locked = package.join("tokenizer.json");
        std::fs::write(&locked, b"{}").expect("write a tokenizer");
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o000))
            .expect("drop read permission");
        let mut findings = Vec::new();
        detect_unreadable_cache_entries(&root, &mut findings);
        assert_eq!(findings.len(), 1, "{findings:?}");
        assert_eq!(findings[0].detector, "unreadable_cache_entry");
        assert_eq!(findings[0].path.as_deref(), locked.to_str());

        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o600))
            .expect("restore read permission");
        std::fs::remove_dir_all(cache_root).expect("remove test root");
    }

    #[test]
    fn nested_model_staging_is_detected_after_pull_crash() {
        let root =
            std::env::temp_dir().join(format!("focr_doctor_nested_stage_{}", std::process::id()));
        let model = root.join("got-ocr2");
        std::fs::create_dir_all(&model).expect("create nested model directory");
        let stage = model.join(format!(
            ".focr-stage-{}-{}-0.partial",
            "b".repeat(32),
            std::process::id()
        ));
        std::fs::write(&stage, b"crash-left bytes").expect("write nested stage");

        let mut findings = Vec::new();
        detect_orphaned_partials_in_dir(&model, &mut findings);
        assert_eq!(findings.len(), 1);
        assert_eq!(findings[0].detector, "orphaned_partial_download");
        assert_eq!(findings[0].path.as_deref(), stage.to_str());

        std::fs::remove_file(stage).expect("remove nested stage");
        std::fs::remove_dir(model).expect("remove nested model directory");
        std::fs::remove_dir(root).expect("remove nested test root");
    }
}
