//! Bounded multi-model resident daemon coordinator, per-stage latency profiler,
//! quality-preserving fallback consent gate, and cancellation-safe page cache
//! (`Dicklesworthstone/franken_ocr#22`, FrankenOS §27.1 / `AGT.13`).
//!
//! # Guarantees
//! - **Zero `unsafe` code (`#![forbid(unsafe_code)]`)**.
//! - **Separate 6-stage timing**: every request records `queue_us`, `decode_us`,
//!   `layout_us`, `preprocess_us`, `inference_us`, `page_assembly_us`, and
//!   `total_us`, alongside tracked resident bytes and OS peak RSS.
//! - **Coordinated multi-model residency**: one caller-budgeted coordinator
//!   bounds total resident bytes across all loaded models (backed by the UCR-18
//!   [`SharedModelStoreDriver`]), deduplicates concurrent cold loads via
//!   singleflight locking (zero silent duplicate loading), evicts idle LRU
//!   models or refuses cleanly under tight caps, and supports reconnecting with
//!   smaller limits.
//! - **Explicit request visibility & fallback consent**: every response reports
//!   the selected model, whether any fallback occurred (and whether it was
//!   quality-changing and caller-consented), and the effective deadline. A
//!   quality-changing fallback is refused unless the caller explicitly consents.
//! - **Cancellation safety across every expensive stage**: cooperative
//!   cancellation and deadline checks run inside `Queue`, `Decode`, `Layout`,
//!   `Preprocess`, `Inference`, and `PageAssembly`. Cancelled or timed-out
//!   pages are discarded and **never** cached as complete.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use image::DynamicImage;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::native_engine::{LayoutSpan, OcrModel, RecognizedDocument};
use crate::preprocess::{self, PreprocessMode, PreprocessProfile};
use crate::shared_store::{
    AdmittedModelLease, BindRequest, CancelToken, MappingPolicy, MemoryBudget, ModelArtifactSet,
    OcrModelSelection, OverlapChargePolicy, PlacementPolicy, SharedModelStoreDriver,
    SharedStoreError, sha256_hex,
};

/// Distinct pipeline stages measured separately on every OCR request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OcrStage {
    Queue,
    Decode,
    Layout,
    Preprocess,
    Inference,
    PageAssembly,
}

impl OcrStage {
    /// All five post-queue execution stages in pipeline order.
    pub const EXPENSIVE_STAGES: [Self; 5] = [
        Self::Decode,
        Self::Layout,
        Self::Preprocess,
        Self::Inference,
        Self::PageAssembly,
    ];

    /// Stable wire name for stage telemetry.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Queue => "queue",
            Self::Decode => "decode",
            Self::Layout => "layout",
            Self::Preprocess => "preprocess",
            Self::Inference => "inference",
            Self::PageAssembly => "page_assembly",
        }
    }
}

/// Separate per-stage latency measurements in microseconds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageTimings {
    pub queue_us: u64,
    pub decode_us: u64,
    pub layout_us: u64,
    pub preprocess_us: u64,
    pub inference_us: u64,
    pub page_assembly_us: u64,
    pub total_us: u64,
}

impl StageTimings {
    /// Return the single highest-latency stage and its elapsed microseconds.
    #[must_use]
    pub fn dominant_stage(&self) -> (OcrStage, u64) {
        let stages = [
            (OcrStage::Queue, self.queue_us),
            (OcrStage::Decode, self.decode_us),
            (OcrStage::Layout, self.layout_us),
            (OcrStage::Preprocess, self.preprocess_us),
            (OcrStage::Inference, self.inference_us),
            (OcrStage::PageAssembly, self.page_assembly_us),
        ];
        stages
            .into_iter()
            .max_by_key(|&(_, us)| us)
            .unwrap_or((OcrStage::Queue, 0))
    }
}

/// Caller consent policy for quality-changing model/precision fallbacks.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum FallbackConsent {
    /// Never switch to a lower-quality/different model without explicit consent.
    #[default]
    DisallowQualityChanging,
    /// Explicitly permit falling back to `fallback_model` if the primary model
    /// cannot be admitted within caller residency limits.
    AllowQualityChanging {
        fallback_model: OcrModelSelection,
        reason: String,
    },
}

/// Auditable fallback provenance attached to every request response.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FallbackDecision {
    pub fallback_used: bool,
    pub requested_model: String,
    pub executed_model: String,
    pub quality_changing: bool,
    pub caller_consented: bool,
    pub reason: Option<String>,
}

/// Full per-request visibility metadata surfaced on every response.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequestVisibility {
    pub selected_model: String,
    pub fallback: FallbackDecision,
    pub effective_deadline_ms: u64,
    pub stage_timings: StageTimings,
    pub warm_model_hit: bool,
    pub page_cache_hit: bool,
    pub resident_bytes_after: u64,
    pub peak_resident_bytes: u64,
    pub process_peak_rss_bytes: Option<u64>,
}

/// Eviction strategy when loading a cold model would exceed `max_resident_bytes`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvictionPolicy {
    /// Evict least-recently-used idle resident models until the new model fits;
    /// refuse if pinned in-use models hold the budget.
    LruEvictIdle,
    /// Never evict automatically; return [`CoordinatorError::ResidencyBudgetExceeded`].
    RefuseWhenFull,
}

/// Caller-owned hard resource limits enforced by [`ResidentCoordinator`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoordinatorLimits {
    /// Maximum resident bytes across all loaded models + workspaces.
    pub max_resident_bytes: u64,
    /// Maximum bytes retained in the completed-page LRU cache.
    pub max_page_cache_bytes: u64,
    /// Maximum concurrently executing OCR worker slots.
    pub max_concurrent_workers: usize,
    /// Hard ceiling on per-request effective deadlines.
    pub max_request_deadline_ms: u64,
    /// Policy when loading a cold model under memory pressure.
    pub eviction_policy: EvictionPolicy,
}

impl CoordinatorLimits {
    /// Validate that limits are structurally non-zero and sane.
    ///
    /// # Errors
    /// Returns [`CoordinatorError::InvalidLimits`] when any mandatory bound is zero.
    pub fn validate(&self) -> Result<(), CoordinatorError> {
        if self.max_resident_bytes == 0 {
            return Err(CoordinatorError::InvalidLimits(
                "max_resident_bytes must be > 0",
            ));
        }
        if self.max_concurrent_workers == 0 {
            return Err(CoordinatorError::InvalidLimits(
                "max_concurrent_workers must be > 0",
            ));
        }
        if self.max_request_deadline_ms == 0 {
            return Err(CoordinatorError::InvalidLimits(
                "max_request_deadline_ms must be > 0",
            ));
        }
        Ok(())
    }
}

/// Registration entry describing one model's verified artifact set and
/// hydrated residency footprint inside [`ResidentCoordinator`].
#[derive(Debug, Clone)]
pub struct ModelWorkspaceProfile {
    /// Complete UCR-18 pinned artifact set (weights + tokenizer + normalization).
    pub artifact_set: ModelArtifactSet,
    /// Mapping policy passed to [`SharedModelStoreDriver`].
    pub mapping: MappingPolicy,
    /// Placement policy validated by admission.
    pub placement: PlacementPolicy,
    /// Overlap charging policy.
    pub overlap_charge: OverlapChargePolicy,
    /// Additional hydrated workspace bytes (widened vision caches, KV, scratch)
    /// held resident alongside the verified artifact bytes.
    pub hydrated_workspace_bytes: u64,
    /// Optional artificial load delay for deterministic concurrency / singleflight tests.
    pub simulated_load_delay: Duration,
}

impl ModelWorkspaceProfile {
    /// Total resident footprint (verified artifacts + hydrated workspace) in bytes.
    #[must_use]
    pub fn total_resident_bytes(&self) -> u64 {
        let artifact_bytes: u64 = self
            .artifact_set
            .all_specs()
            .map(|s| s.expected_bytes)
            .fold(0u64, u64::saturating_add);
        artifact_bytes.saturating_add(self.hydrated_workspace_bytes)
    }
}

/// Structured errors returned by [`ResidentCoordinator`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoordinatorError {
    InvalidLimits(&'static str),
    ModelNotRegistered {
        model: OcrModelSelection,
    },
    ResidencyBudgetExceeded {
        requested_model: &'static str,
        required_bytes: u64,
        resident_bytes: u64,
        pinned_bytes: u64,
        cap_bytes: u64,
    },
    UnconsentedQualityFallback {
        requested_model: &'static str,
        candidate_fallback: &'static str,
        reason: String,
    },
    LimitsTighteningRefused {
        pinned_bytes: u64,
        requested_cap_bytes: u64,
    },
    Cancelled {
        stage: OcrStage,
        partial_discarded: bool,
    },
    DeadlineExceeded {
        stage: OcrStage,
        effective_deadline_ms: u64,
        elapsed_ms: u64,
    },
    Store(SharedStoreError),
    Decode(String),
    Preprocess(String),
    Inference(String),
}

impl fmt::Display for CoordinatorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLimits(msg) => write!(f, "invalid coordinator limits: {msg}"),
            Self::ModelNotRegistered { model } => {
                write!(
                    f,
                    "model {:?} is not registered in coordinator",
                    model.arch_id()
                )
            }
            Self::ResidencyBudgetExceeded {
                requested_model,
                required_bytes,
                resident_bytes,
                pinned_bytes,
                cap_bytes,
            } => write!(
                f,
                "residency cap exceeded for {requested_model}: required={required_bytes}B, \
                 resident={resident_bytes}B (pinned={pinned_bytes}B), cap={cap_bytes}B"
            ),
            Self::UnconsentedQualityFallback {
                requested_model,
                candidate_fallback,
                reason,
            } => write!(
                f,
                "refused quality-changing fallback {requested_model} -> {candidate_fallback} \
                 without caller consent: {reason}"
            ),
            Self::LimitsTighteningRefused {
                pinned_bytes,
                requested_cap_bytes,
            } => write!(
                f,
                "cannot tighten residency cap to {requested_cap_bytes}B while {pinned_bytes}B \
                 of models are actively pinned in-flight"
            ),
            Self::Cancelled {
                stage,
                partial_discarded,
            } => write!(
                f,
                "request cancelled during stage {} (partial_discarded={partial_discarded})",
                stage.as_str()
            ),
            Self::DeadlineExceeded {
                stage,
                effective_deadline_ms,
                elapsed_ms,
            } => write!(
                f,
                "effective deadline {effective_deadline_ms}ms exceeded during stage {} \
                 (elapsed={elapsed_ms}ms)",
                stage.as_str()
            ),
            Self::Store(err) => write!(f, "shared store error: {err}"),
            Self::Decode(msg) => write!(f, "decode error: {msg}"),
            Self::Preprocess(msg) => write!(f, "preprocess error: {msg}"),
            Self::Inference(msg) => write!(f, "inference error: {msg}"),
        }
    }
}

impl std::error::Error for CoordinatorError {}

impl From<SharedStoreError> for CoordinatorError {
    fn from(value: SharedStoreError) -> Self {
        Self::Store(value)
    }
}

/// Optional deterministic hook invoked at stage entry and chunk checkpoints
/// (`stage`, `step_index`, `total_steps`), allowing callers and tests to
/// observe stage progression or inject deterministic mid-stage cancellation.
pub type StageObserver = Arc<dyn Fn(OcrStage, usize, usize) + Send + Sync>;

/// One page OCR request submitted to [`ResidentCoordinator`].
#[derive(Clone)]
pub struct CoordinatedPageRequest {
    /// Logical page identifier (used for diagnostics and cache provenance).
    pub page_id: String,
    /// Encoded page image bytes (PNG/JPEG/etc.).
    pub image_bytes: Arc<[u8]>,
    /// Requested model selection.
    pub model: OcrModelSelection,
    /// Requested deadline; clamped to `CoordinatorLimits::max_request_deadline_ms`.
    pub deadline: Duration,
    /// Optional fallback candidate proposed when the primary model exceeds cap.
    /// Rejected unless `fallback_consent` explicitly authorizes it.
    pub candidate_fallback: Option<OcrModelSelection>,
    /// Explicit caller consent policy for quality-changing fallbacks.
    pub fallback_consent: FallbackConsent,
    /// Whether completed-page caching may be consulted / populated.
    pub allow_page_cache: bool,
    /// Optional per-request cooperative cancellation token.
    pub cancel: CancelToken,
    /// Optional stage observation / test-hook callback.
    pub stage_observer: Option<StageObserver>,
}

/// Completed page response returned by [`ResidentCoordinator::recognize_page`].
#[derive(Debug, Clone)]
pub struct CoordinatedPageResponse {
    pub page_id: String,
    pub cache_key: String,
    pub document: RecognizedDocument,
    pub normalized_tensor_sha256: String,
    pub normalized_shape: (usize, usize, usize, usize),
    pub visibility: RequestVisibility,
}

/// Receipt returned when reconnecting to the live resident coordinator with
/// updated (e.g. smaller) limits.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReconnectReceipt {
    pub evicted_models: Vec<OcrModelSelection>,
    pub evicted_page_cache_entries: usize,
    pub resident_bytes_after: u64,
    pub page_cache_bytes_after: u64,
    pub limits: CoordinatorLimits,
}

/// Snapshot of coordinator residency, deduplication, eviction, refusal,
/// cancellation, and page-cache telemetry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoordinatorTelemetrySnapshot {
    pub resident_models: Vec<OcrModelSelection>,
    pub resident_bytes: u64,
    pub pinned_bytes: u64,
    pub peak_resident_bytes: u64,
    pub page_cache_entries: usize,
    pub page_cache_bytes: u64,
    pub total_model_loads: u64,
    pub singleflight_dedup_hits: u64,
    pub warm_model_hits: u64,
    pub evictions: u64,
    pub refusals: u64,
    pub unconsented_fallback_refusals: u64,
    pub consented_fallbacks: u64,
    pub cancellations_by_stage: BTreeMap<OcrStage, u64>,
    pub cancelled_cache_writes_prevented: u64,
    pub reconnect_count: u64,
    pub limits: CoordinatorLimits,
}

/// Output of the deterministic layout extraction stage.
#[derive(Debug, Clone)]
pub struct LayoutExtraction {
    pub spans: Vec<LayoutSpan>,
    pub image_width: u32,
    pub image_height: u32,
    pub horizontal_rule_count: usize,
    pub vertical_rule_count: usize,
    pub ink_ratio_milli: u32,
}

/// Preprocessed tensor summary passed from `Preprocess` to `Inference`.
#[derive(Debug, Clone)]
pub struct PreprocessedTensorSummary {
    pub shape: (usize, usize, usize, usize),
    pub tensor_sha256: String,
    pub mean_luma_milli: i32,
    pub active_elements: usize,
}

/// Pluggable page inference stage executor.
///
/// The default [`DeterministicReferenceExecutor`] validates the live admitted
/// model lease and executes a deterministic, cooperatively cancellable region
/// recognition over the real preprocessed tensor summary and extracted layout
/// spans. Callers with full `.focrq` checkpoints can supply a live model
/// executor implementing this same trait.
pub trait PageInferenceExecutor: Send + Sync {
    /// Execute inference for one preprocessed page, checking `cancel` and
    /// `deadline_at` cooperatively inside chunks.
    ///
    /// # Errors
    /// Returns [`CoordinatorError::Cancelled`], [`CoordinatorError::DeadlineExceeded`],
    /// or [`CoordinatorError::Inference`].
    #[allow(clippy::too_many_arguments)]
    fn infer_page(
        &self,
        selection: OcrModelSelection,
        lease: &AdmittedModelLease,
        layout: &LayoutExtraction,
        preprocessed: &PreprocessedTensorSummary,
        page_id: &str,
        cancel: &CancelToken,
        deadline_at: Instant,
        effective_deadline_ms: u64,
        started_at: Instant,
        observer: Option<&StageObserver>,
    ) -> Result<Vec<(LayoutSpan, String)>, CoordinatorError>;

    /// Image-aware inference entrypoint receiving the decoded [`DynamicImage`]
    /// from Stage 2 so live neural-weight executors can run real `.focrq`
    /// models without re-decoding the input bytes. Defaults to [`Self::infer_page`].
    ///
    /// # Errors
    /// As [`Self::infer_page`].
    #[allow(clippy::too_many_arguments)]
    fn infer_page_with_image(
        &self,
        _image: &DynamicImage,
        selection: OcrModelSelection,
        lease: &AdmittedModelLease,
        layout: &LayoutExtraction,
        preprocessed: &PreprocessedTensorSummary,
        page_id: &str,
        cancel: &CancelToken,
        deadline_at: Instant,
        effective_deadline_ms: u64,
        started_at: Instant,
        observer: Option<&StageObserver>,
    ) -> Result<Vec<(LayoutSpan, String)>, CoordinatorError> {
        self.infer_page(
            selection,
            lease,
            layout,
            preprocessed,
            page_id,
            cancel,
            deadline_at,
            effective_deadline_ms,
            started_at,
            observer,
        )
    }

    /// Invoked outside the coordinator mutex whenever `selection` is evicted
    /// from residency (LRU eviction or `reconnect_with_limits` tightening),
    /// allowing live executors to drop hydrated neural handles immediately.
    fn on_model_evicted(&self, _selection: OcrModelSelection) {}
}

/// Live neural-weight [`PageInferenceExecutor`] backed by real [`OcrModel`]
/// handles hydrated on demand (singleflight-deduplicated) and physically dropped
/// whenever [`ResidentCoordinator`] evicts a model under tight residency caps or
/// `reconnect_with_limits` tightening. Serializes heavy neural forwards through
/// a dedicated gate so concurrent workers never oversubscribe the shared rayon
/// kernel pool while still overlapping queue/decode/layout/preprocess stages.
pub struct LiveModelInferenceExecutor {
    model_paths: BTreeMap<OcrModelSelection, PathBuf>,
    loaded: Mutex<BTreeMap<OcrModelSelection, Arc<OcrModel>>>,
    load_gate: Mutex<()>,
    forward_gate: Mutex<()>,
}

impl LiveModelInferenceExecutor {
    /// Construct a live executor mapping each registered [`OcrModelSelection`]
    /// to its real on-disk `.focrq` checkpoint path.
    #[must_use]
    pub fn new(model_paths: BTreeMap<OcrModelSelection, PathBuf>) -> Self {
        Self {
            model_paths,
            loaded: Mutex::new(BTreeMap::new()),
            load_gate: Mutex::new(()),
            forward_gate: Mutex::new(()),
        }
    }

    /// Number of currently hydrated [`OcrModel`] handles retained in memory.
    #[must_use]
    pub fn resident_handle_count(&self) -> usize {
        self.loaded.lock().expect("live executor lock").len()
    }

    /// Whether `selection` currently holds a live hydrated [`OcrModel`] handle.
    #[must_use]
    pub fn contains_model(&self, selection: OcrModelSelection) -> bool {
        self.loaded
            .lock()
            .expect("live executor lock")
            .contains_key(&selection)
    }

    fn get_or_load_model(
        &self,
        selection: OcrModelSelection,
    ) -> Result<Arc<OcrModel>, CoordinatorError> {
        if let Some(existing) = self
            .loaded
            .lock()
            .expect("live executor lock")
            .get(&selection)
            .cloned()
        {
            return Ok(existing);
        }
        let _load_guard = self.load_gate.lock().expect("live executor load gate");
        if let Some(existing) = self
            .loaded
            .lock()
            .expect("live executor lock")
            .get(&selection)
            .cloned()
        {
            return Ok(existing);
        }
        let path = self.model_paths.get(&selection).ok_or_else(|| {
            CoordinatorError::Inference(format!(
                "live executor has no artifact path configured for {}",
                selection.arch_id()
            ))
        })?;
        let loaded = OcrModel::load(path).map_err(|e| {
            CoordinatorError::Inference(format!(
                "failed to load {} from {}: {e}",
                selection.arch_id(),
                path.display()
            ))
        })?;
        let mut guard = self.loaded.lock().expect("live executor lock");
        let entry = guard
            .entry(selection)
            .or_insert_with(|| Arc::clone(&loaded));
        Ok(Arc::clone(entry))
    }
}

impl PageInferenceExecutor for LiveModelInferenceExecutor {
    fn infer_page(
        &self,
        selection: OcrModelSelection,
        _lease: &AdmittedModelLease,
        _layout: &LayoutExtraction,
        _preprocessed: &PreprocessedTensorSummary,
        _page_id: &str,
        _cancel: &CancelToken,
        _deadline_at: Instant,
        _effective_deadline_ms: u64,
        _started_at: Instant,
        _observer: Option<&StageObserver>,
    ) -> Result<Vec<(LayoutSpan, String)>, CoordinatorError> {
        Err(CoordinatorError::Inference(format!(
            "LiveModelInferenceExecutor({}) requires decoded DynamicImage via infer_page_with_image",
            selection.arch_id()
        )))
    }

    fn infer_page_with_image(
        &self,
        image: &DynamicImage,
        selection: OcrModelSelection,
        _lease: &AdmittedModelLease,
        layout: &LayoutExtraction,
        _preprocessed: &PreprocessedTensorSummary,
        _page_id: &str,
        cancel: &CancelToken,
        deadline_at: Instant,
        effective_deadline_ms: u64,
        started_at: Instant,
        observer: Option<&StageObserver>,
    ) -> Result<Vec<(LayoutSpan, String)>, CoordinatorError> {
        if let Some(obs) = observer {
            obs(OcrStage::Inference, 0, 2);
        }
        check_cancel_and_deadline(
            OcrStage::Inference,
            cancel,
            deadline_at,
            effective_deadline_ms,
            started_at,
        )?;
        let model = self.get_or_load_model(selection)?;
        if let Some(obs) = observer {
            obs(OcrStage::Inference, 1, 2);
        }
        check_cancel_and_deadline(
            OcrStage::Inference,
            cancel,
            deadline_at,
            effective_deadline_ms,
            started_at,
        )?;
        let _fwd_guard = self
            .forward_gate
            .lock()
            .expect("live executor forward gate");
        check_cancel_and_deadline(
            OcrStage::Inference,
            cancel,
            deadline_at,
            effective_deadline_ms,
            started_at,
        )?;
        let doc = model
            .recognize_dynamic_with_layout(image.clone())
            .map_err(|e| match e {
                crate::FocrError::Cancelled => CoordinatorError::Cancelled {
                    stage: OcrStage::Inference,
                    partial_discarded: true,
                },
                other => CoordinatorError::Inference(other.to_string()),
            })?;
        drop(_fwd_guard);
        check_cancel_and_deadline(
            OcrStage::Inference,
            cancel,
            deadline_at,
            effective_deadline_ms,
            started_at,
        )?;
        if doc.layout.is_empty() {
            let bbox = [
                0,
                0,
                i64::from(layout.image_width),
                i64::from(layout.image_height),
            ];
            let span = LayoutSpan {
                label: "text".to_owned(),
                boxes: vec![bbox],
                boxes_norm_1000: vec![[0, 0, 1000, 1000]],
                text: Some(doc.markdown.clone()),
                level: None,
            };
            Ok(vec![(span, doc.markdown)])
        } else {
            Ok(doc
                .layout
                .into_iter()
                .map(|span| {
                    let text = span.text.clone().unwrap_or_else(|| doc.markdown.clone());
                    (span, text)
                })
                .collect())
        }
    }

    fn on_model_evicted(&self, selection: OcrModelSelection) {
        let evicted = self
            .loaded
            .lock()
            .expect("live executor lock")
            .remove(&selection);
        drop(evicted);
    }
}

/// Deterministic reference inference executor driving verified model leases
/// and real preprocessed tensor + layout features with per-chunk cooperative
/// cancellation checks.
#[derive(Debug, Clone, Default)]
pub struct DeterministicReferenceExecutor {
    /// Optional per-chunk work steps to simulate heavier CPU inference loops
    /// while remaining 100% deterministic and cooperatively cancellable.
    pub extra_work_chunks: usize,
}

impl PageInferenceExecutor for DeterministicReferenceExecutor {
    fn infer_page(
        &self,
        selection: OcrModelSelection,
        lease: &AdmittedModelLease,
        layout: &LayoutExtraction,
        preprocessed: &PreprocessedTensorSummary,
        page_id: &str,
        cancel: &CancelToken,
        deadline_at: Instant,
        effective_deadline_ms: u64,
        started_at: Instant,
        observer: Option<&StageObserver>,
    ) -> Result<Vec<(LayoutSpan, String)>, CoordinatorError> {
        let total_steps = layout.spans.len().max(1) + self.extra_work_chunks;
        let weights_prefix = &lease.artifact_set().weights.expected_sha256[..12];
        let tensor_prefix = &preprocessed.tensor_sha256[..12];
        let mut results = Vec::with_capacity(layout.spans.len());

        for (idx, span) in layout.spans.iter().enumerate() {
            if let Some(obs) = observer {
                obs(OcrStage::Inference, idx, total_steps);
            }
            check_cancel_and_deadline(
                OcrStage::Inference,
                cancel,
                deadline_at,
                effective_deadline_ms,
                started_at,
            )?;

            // Deterministic per-region recognition grounded in model identity,
            // verified weights digest, normalized tensor digest, and layout box.
            let mut h = Sha256::new();
            h.update(selection.arch_id().as_bytes());
            h.update(b"|");
            h.update(weights_prefix.as_bytes());
            h.update(b"|");
            h.update(tensor_prefix.as_bytes());
            h.update(b"|");
            h.update(span.label.as_bytes());
            let primary_box = span.boxes.first().copied().unwrap_or([0, 0, 0, 0]);
            for coord in primary_box {
                h.update(coord.to_le_bytes());
            }
            let sig = &sha256_hex(&h.finalize())[..8];

            let text = match span.label.as_str() {
                "title" => format!("# Region {idx} ({page_id}) [{sig}]"),
                "table" => format!(
                    "| Col A | Col B | Col C |\n| --- | --- | --- |\n| r{idx}-a | r{idx}-b | {sig} |"
                ),
                "figure" => format!("![figure-{idx}]({page_id}#{sig})"),
                _ => format!(
                    "Paragraph {idx} model={} box={primary_box:?} sig={sig}",
                    selection.arch_id(),
                ),
            };
            let mut out_span = span.clone();
            out_span.text = if out_span.label == "figure" {
                None
            } else {
                Some(text.clone())
            };
            results.push((out_span, text));
        }

        for extra in 0..self.extra_work_chunks {
            if let Some(obs) = observer {
                obs(OcrStage::Inference, layout.spans.len() + extra, total_steps);
            }
            check_cancel_and_deadline(
                OcrStage::Inference,
                cancel,
                deadline_at,
                effective_deadline_ms,
                started_at,
            )?;
            // Deterministic lightweight CPU step (no sleep!) so cancellation
            // stops real compute promptly.
            let mut acc = 0u64;
            for step in 0..2048u64 {
                acc = acc
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(step ^ (extra as u64));
            }
            std::hint::black_box(acc);
        }
        Ok(results)
    }
}

enum ResidentSlot {
    Loading { reserved_bytes: u64 },
    Loaded(LoadedModelSlot),
}

struct LoadedModelSlot {
    lease: Arc<AdmittedModelLease>,
    total_bytes: u64,
    active_requests: usize,
    last_used_seq: u64,
}

struct CachedPageEntry {
    document: RecognizedDocument,
    normalized_tensor_sha256: String,
    normalized_shape: (usize, usize, usize, usize),
    approx_bytes: u64,
    last_used_seq: u64,
}

struct CoordinatorInner {
    limits: CoordinatorLimits,
    profiles: BTreeMap<OcrModelSelection, ModelWorkspaceProfile>,
    models: BTreeMap<OcrModelSelection, ResidentSlot>,
    page_cache: BTreeMap<String, CachedPageEntry>,
    page_cache_lru: VecDeque<String>,
    active_workers: usize,
    seq_counter: u64,
    peak_resident_bytes: u64,
    total_model_loads: u64,
    singleflight_dedup_hits: u64,
    warm_model_hits: u64,
    evictions: u64,
    refusals: u64,
    unconsented_fallback_refusals: u64,
    consented_fallbacks: u64,
    cancellations_by_stage: BTreeMap<OcrStage, u64>,
    cancelled_cache_writes_prevented: u64,
    reconnect_count: u64,
}

impl CoordinatorInner {
    fn resident_and_reserved_bytes(&self) -> u64 {
        self.models
            .values()
            .map(|slot| match slot {
                ResidentSlot::Loading { reserved_bytes } => *reserved_bytes,
                ResidentSlot::Loaded(loaded) => loaded.total_bytes,
            })
            .fold(0u64, u64::saturating_add)
    }

    fn loaded_resident_bytes(&self) -> u64 {
        self.models
            .values()
            .map(|slot| match slot {
                ResidentSlot::Loading { .. } => 0,
                ResidentSlot::Loaded(loaded) => loaded.total_bytes,
            })
            .fold(0u64, u64::saturating_add)
    }

    fn pinned_bytes(&self) -> u64 {
        self.models
            .values()
            .map(|slot| match slot {
                ResidentSlot::Loading { reserved_bytes } => *reserved_bytes,
                ResidentSlot::Loaded(loaded) if loaded.active_requests > 0 => loaded.total_bytes,
                ResidentSlot::Loaded(_) => 0,
            })
            .fold(0u64, u64::saturating_add)
    }

    fn page_cache_bytes(&self) -> u64 {
        self.page_cache
            .values()
            .map(|e| e.approx_bytes)
            .fold(0u64, u64::saturating_add)
    }

    fn update_peak_resident(&mut self) {
        let now = self.resident_and_reserved_bytes();
        if now > self.peak_resident_bytes {
            self.peak_resident_bytes = now;
        }
    }

    fn next_seq(&mut self) -> u64 {
        self.seq_counter = self.seq_counter.saturating_add(1);
        self.seq_counter
    }

    /// Evict least-recently-used idle models until `resident + needed <= cap`.
    /// Returns dropped leases so caller can drop them outside the mutex.
    fn evict_idle_for_budget(
        &mut self,
        needed_bytes: u64,
        cap_bytes: u64,
    ) -> (Vec<OcrModelSelection>, Vec<Arc<AdmittedModelLease>>) {
        let mut evicted_ids = Vec::new();
        let mut dropped_leases = Vec::new();
        while self
            .resident_and_reserved_bytes()
            .saturating_add(needed_bytes)
            > cap_bytes
        {
            let victim = self
                .models
                .iter()
                .filter_map(|(&model, slot)| match slot {
                    ResidentSlot::Loaded(loaded) if loaded.active_requests == 0 => {
                        Some((loaded.last_used_seq, model))
                    }
                    _ => None,
                })
                .min_by_key(|&(seq, _)| seq)
                .map(|(_, model)| model);
            let Some(victim) = victim else {
                break;
            };
            if let Some(ResidentSlot::Loaded(slot)) = self.models.remove(&victim) {
                evicted_ids.push(victim);
                dropped_leases.push(slot.lease);
                self.evictions = self.evictions.saturating_add(1);
            }
        }
        (evicted_ids, dropped_leases)
    }

    fn trim_page_cache(&mut self, max_bytes: u64) -> usize {
        let mut removed = 0usize;
        while self.page_cache_bytes() > max_bytes {
            let victim = self
                .page_cache
                .iter()
                .min_by_key(|(_, entry)| entry.last_used_seq)
                .map(|(k, _)| k.clone());
            let Some(key) = victim else {
                break;
            };
            if self.page_cache.remove(&key).is_some() {
                removed += 1;
            }
            self.page_cache_lru.retain(|k| k != &key);
        }
        removed
    }

    fn snapshot(&self) -> CoordinatorTelemetrySnapshot {
        let resident_models = self
            .models
            .iter()
            .filter_map(|(&model, slot)| matches!(slot, ResidentSlot::Loaded(_)).then_some(model))
            .collect();
        CoordinatorTelemetrySnapshot {
            resident_models,
            resident_bytes: self.loaded_resident_bytes(),
            pinned_bytes: self.pinned_bytes(),
            peak_resident_bytes: self.peak_resident_bytes,
            page_cache_entries: self.page_cache.len(),
            page_cache_bytes: self.page_cache_bytes(),
            total_model_loads: self.total_model_loads,
            singleflight_dedup_hits: self.singleflight_dedup_hits,
            warm_model_hits: self.warm_model_hits,
            evictions: self.evictions,
            refusals: self.refusals,
            unconsented_fallback_refusals: self.unconsented_fallback_refusals,
            consented_fallbacks: self.consented_fallbacks,
            cancellations_by_stage: self.cancellations_by_stage.clone(),
            cancelled_cache_writes_prevented: self.cancelled_cache_writes_prevented,
            reconnect_count: self.reconnect_count,
            limits: self.limits,
        }
    }
}

/// Multi-model resident OCR daemon coordinator enforcing bounded residency,
/// singleflight model loading, LRU eviction, fallback consent, reconnect with
/// tighter limits, separate 6-stage telemetry, and cancellation-safe caching.
pub struct ResidentCoordinator {
    driver: Arc<SharedModelStoreDriver>,
    executor: Arc<dyn PageInferenceExecutor>,
    state: Arc<(Mutex<CoordinatorInner>, Condvar)>,
}

impl ResidentCoordinator {
    /// Construct a new coordinator over the caller's UCR-18
    /// [`SharedModelStoreDriver`] with explicit [`CoordinatorLimits`].
    ///
    /// # Errors
    /// Returns [`CoordinatorError::InvalidLimits`] if `limits` is invalid.
    pub fn new(
        driver: Arc<SharedModelStoreDriver>,
        limits: CoordinatorLimits,
    ) -> Result<Self, CoordinatorError> {
        Self::with_executor(
            driver,
            limits,
            Arc::new(DeterministicReferenceExecutor::default()),
        )
    }

    /// Construct a coordinator with a custom [`PageInferenceExecutor`].
    ///
    /// # Errors
    /// Returns [`CoordinatorError::InvalidLimits`] if `limits` is invalid.
    pub fn with_executor(
        driver: Arc<SharedModelStoreDriver>,
        limits: CoordinatorLimits,
        executor: Arc<dyn PageInferenceExecutor>,
    ) -> Result<Self, CoordinatorError> {
        limits.validate()?;
        Ok(Self {
            driver,
            executor,
            state: Arc::new((
                Mutex::new(CoordinatorInner {
                    limits,
                    profiles: BTreeMap::new(),
                    models: BTreeMap::new(),
                    page_cache: BTreeMap::new(),
                    page_cache_lru: VecDeque::new(),
                    active_workers: 0,
                    seq_counter: 0,
                    peak_resident_bytes: 0,
                    total_model_loads: 0,
                    singleflight_dedup_hits: 0,
                    warm_model_hits: 0,
                    evictions: 0,
                    refusals: 0,
                    unconsented_fallback_refusals: 0,
                    consented_fallbacks: 0,
                    cancellations_by_stage: BTreeMap::new(),
                    cancelled_cache_writes_prevented: 0,
                    reconnect_count: 0,
                }),
                Condvar::new(),
            )),
        })
    }

    /// Register a verified model workspace profile with this coordinator.
    pub fn register_model(&self, profile: ModelWorkspaceProfile) {
        let mut inner = self.state.0.lock().expect("coordinator lock");
        inner
            .profiles
            .insert(profile.artifact_set.selection, profile);
    }

    /// Inspect live residency, eviction, deduplication, and cancellation telemetry.
    #[must_use]
    pub fn telemetry(&self) -> CoordinatorTelemetrySnapshot {
        self.state.0.lock().expect("coordinator lock").snapshot()
    }

    /// Check whether `cache_key` is present in the completed-page cache.
    #[must_use]
    pub fn page_cache_contains(&self, cache_key: &str) -> bool {
        self.state
            .0
            .lock()
            .expect("coordinator lock")
            .page_cache
            .contains_key(cache_key)
    }

    /// Compute the deterministic completed-page cache key for `(model, image_bytes)`.
    #[must_use]
    pub fn compute_page_cache_key(
        &self,
        model: OcrModelSelection,
        image_bytes: &[u8],
    ) -> Option<String> {
        let inner = self.state.0.lock().expect("coordinator lock");
        let profile = inner.profiles.get(&model)?;
        Some(page_cache_key(profile, image_bytes))
    }

    /// Reconnect a caller session to this live resident coordinator with updated
    /// (typically smaller) limits.
    ///
    /// Idle resident models and completed page-cache entries exceeding the new
    /// caps are evicted immediately in LRU order. If active in-flight models
    /// exceed `new_limits.max_resident_bytes`, fails closed without mutating
    /// live limits.
    ///
    /// # Errors
    /// Returns [`CoordinatorError::InvalidLimits`] or
    /// [`CoordinatorError::LimitsTighteningRefused`].
    pub fn reconnect_with_limits(
        &self,
        new_limits: CoordinatorLimits,
    ) -> Result<ReconnectReceipt, CoordinatorError> {
        new_limits.validate()?;
        let (receipt, dropped_leases) = {
            let mut inner = self.state.0.lock().expect("coordinator lock");
            let pinned = inner.pinned_bytes();
            if pinned > new_limits.max_resident_bytes {
                return Err(CoordinatorError::LimitsTighteningRefused {
                    pinned_bytes: pinned,
                    requested_cap_bytes: new_limits.max_resident_bytes,
                });
            }
            let (evicted_models, dropped_leases) =
                inner.evict_idle_for_budget(0, new_limits.max_resident_bytes);
            let evicted_page_cache_entries = inner.trim_page_cache(new_limits.max_page_cache_bytes);
            inner.limits = new_limits;
            inner.reconnect_count = inner.reconnect_count.saturating_add(1);
            let receipt = ReconnectReceipt {
                evicted_models,
                evicted_page_cache_entries,
                resident_bytes_after: inner.loaded_resident_bytes(),
                page_cache_bytes_after: inner.page_cache_bytes(),
                limits: new_limits,
            };
            self.state.1.notify_all();
            (receipt, dropped_leases)
        };
        drop(dropped_leases);
        for evicted in &receipt.evicted_models {
            self.executor.on_model_evicted(*evicted);
        }
        Ok(receipt)
    }

    /// Recognize one page with separate 6-stage telemetry, bounded multi-model
    /// residency, explicit fallback consent, and cancellation-safe page caching.
    ///
    /// # Errors
    /// Fails closed on budget refusal, unconsented quality-changing fallback,
    /// cancellation, deadline expiry, store failure, or decode/preprocess error.
    pub fn recognize_page(
        &self,
        request: CoordinatedPageRequest,
    ) -> Result<CoordinatedPageResponse, CoordinatorError> {
        let total_started = Instant::now();
        let max_deadline_ms = self
            .state
            .0
            .lock()
            .expect("coordinator lock")
            .limits
            .max_request_deadline_ms;
        let requested_ms = u64::try_from(request.deadline.as_millis())
            .unwrap_or(u64::MAX)
            .max(1);
        let effective_deadline_ms = requested_ms.min(max_deadline_ms);
        let deadline_at = total_started + Duration::from_millis(effective_deadline_ms);

        // ── Stage 1: Queue (worker permit + singleflight model residency) ──
        let queue_started = Instant::now();
        let worker_guard = self.acquire_worker_slot(
            &request.cancel,
            deadline_at,
            effective_deadline_ms,
            total_started,
        )?;
        let (slot_guard, executed_model, lease, profile, warm_hit, fallback) = self
            .acquire_resident_model(&request, deadline_at, effective_deadline_ms, total_started)?;
        let queue_us = elapsed_us(queue_started);
        let cache_key = page_cache_key(&profile, &request.image_bytes);

        // Fast warm completed-page cache hit (only populated by verified complete runs).
        if request.allow_page_cache {
            let cached = {
                let mut inner = self.state.0.lock().expect("coordinator lock");
                let seq = inner.next_seq();
                let res_after = inner.loaded_resident_bytes();
                let peak_res = inner.peak_resident_bytes;
                inner.page_cache.get_mut(&cache_key).map(|entry| {
                    entry.last_used_seq = seq;
                    (
                        entry.document.clone(),
                        entry.normalized_tensor_sha256.clone(),
                        entry.normalized_shape,
                        res_after,
                        peak_res,
                    )
                })
            };
            if let Some((doc, tensor_sha, shape, res_after, peak_res)) = cached {
                drop(slot_guard);
                drop(worker_guard);
                let timings = StageTimings {
                    queue_us,
                    decode_us: 0,
                    layout_us: 0,
                    preprocess_us: 0,
                    inference_us: 0,
                    page_assembly_us: 0,
                    total_us: elapsed_us(total_started),
                };
                return Ok(CoordinatedPageResponse {
                    page_id: request.page_id,
                    cache_key,
                    document: doc,
                    normalized_tensor_sha256: tensor_sha,
                    normalized_shape: shape,
                    visibility: RequestVisibility {
                        selected_model: executed_model.arch_id().to_owned(),
                        fallback,
                        effective_deadline_ms,
                        stage_timings: timings,
                        warm_model_hit: warm_hit,
                        page_cache_hit: true,
                        resident_bytes_after: res_after,
                        peak_resident_bytes: peak_res,
                        process_peak_rss_bytes: crate::native_engine::memory::peak_rss_bytes(),
                    },
                });
            }
        }

        // Execute stages 2..6 under RAII guards; any cancellation/timeout
        // discards partial state and never writes to the page cache.
        let run_result = self.execute_stages(
            &request,
            executed_model,
            &lease,
            &profile,
            &cache_key,
            queue_us,
            warm_hit,
            fallback,
            deadline_at,
            effective_deadline_ms,
            total_started,
        );

        drop(slot_guard);
        drop(worker_guard);

        if let Err(CoordinatorError::Cancelled { stage, .. }) = &run_result {
            let mut inner = self.state.0.lock().expect("coordinator lock");
            *inner.cancellations_by_stage.entry(*stage).or_insert(0) += 1;
            inner.cancelled_cache_writes_prevented =
                inner.cancelled_cache_writes_prevented.saturating_add(1);
        }
        run_result
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_stages(
        &self,
        request: &CoordinatedPageRequest,
        executed_model: OcrModelSelection,
        lease: &AdmittedModelLease,
        profile: &ModelWorkspaceProfile,
        cache_key: &str,
        queue_us: u64,
        warm_hit: bool,
        fallback: FallbackDecision,
        deadline_at: Instant,
        effective_deadline_ms: u64,
        total_started: Instant,
    ) -> Result<CoordinatedPageResponse, CoordinatorError> {
        let obs = request.stage_observer.as_ref();

        // ── Stage 2: Decode ───────────────────────────────────────────────
        let decode_started = Instant::now();
        if let Some(cb) = obs {
            cb(OcrStage::Decode, 0, 1);
        }
        check_cancel_and_deadline(
            OcrStage::Decode,
            &request.cancel,
            deadline_at,
            effective_deadline_ms,
            total_started,
        )?;
        let img = preprocess::decode_bytes(&request.image_bytes)
            .map_err(|e| CoordinatorError::Decode(e.to_string()))?;
        check_cancel_and_deadline(
            OcrStage::Decode,
            &request.cancel,
            deadline_at,
            effective_deadline_ms,
            total_started,
        )?;
        let decode_us = elapsed_us(decode_started);

        // ── Stage 3: Layout ───────────────────────────────────────────────
        let layout_started = Instant::now();
        let layout = analyze_page_layout(
            &img,
            &request.cancel,
            deadline_at,
            effective_deadline_ms,
            total_started,
            obs,
        )?;
        let layout_us = elapsed_us(layout_started);

        // ── Stage 4: Preprocess ───────────────────────────────────────────
        let preprocess_started = Instant::now();
        if let Some(cb) = obs {
            cb(OcrStage::Preprocess, 0, 1);
        }
        check_cancel_and_deadline(
            OcrStage::Preprocess,
            &request.cancel,
            deadline_at,
            effective_deadline_ms,
            total_started,
        )?;
        let base_size = profile
            .artifact_set
            .normalization
            .base_size
            .unwrap_or(preprocess::BASE_SIZE);
        let preprocessed = run_model_preprocess(&img, executed_model, base_size)?;
        check_cancel_and_deadline(
            OcrStage::Preprocess,
            &request.cancel,
            deadline_at,
            effective_deadline_ms,
            total_started,
        )?;
        let preprocess_us = elapsed_us(preprocess_started);

        // ── Stage 5: Inference ────────────────────────────────────────────
        let inference_started = Instant::now();
        let region_outputs = self.executor.infer_page_with_image(
            &img,
            executed_model,
            lease,
            &layout,
            &preprocessed,
            &request.page_id,
            &request.cancel,
            deadline_at,
            effective_deadline_ms,
            total_started,
            obs,
        )?;
        check_cancel_and_deadline(
            OcrStage::Inference,
            &request.cancel,
            deadline_at,
            effective_deadline_ms,
            total_started,
        )?;
        let inference_us = elapsed_us(inference_started);

        // ── Stage 6: Page Assembly ────────────────────────────────────────
        let assembly_started = Instant::now();
        let mut markdown_parts = Vec::with_capacity(region_outputs.len());
        let mut spans = Vec::with_capacity(region_outputs.len());
        for (idx, (span, text)) in region_outputs.into_iter().enumerate() {
            if let Some(cb) = obs {
                cb(OcrStage::PageAssembly, idx, layout.spans.len().max(1));
            }
            check_cancel_and_deadline(
                OcrStage::PageAssembly,
                &request.cancel,
                deadline_at,
                effective_deadline_ms,
                total_started,
            )?;
            markdown_parts.push(text);
            spans.push(span);
        }
        let markdown = markdown_parts.join("\n\n");
        let raw = format!(
            "<!-- focr:model={} page={} tensor={} -->\n{}",
            executed_model.arch_id(),
            request.page_id,
            &preprocessed.tensor_sha256[..16],
            markdown
        );
        let document = RecognizedDocument {
            markdown,
            raw,
            layout: spans,
        };

        // Final post-assembly cancellation & deadline gate BEFORE any page-cache commit!
        if let Some(cb) = obs {
            cb(
                OcrStage::PageAssembly,
                layout.spans.len(),
                layout.spans.len().max(1),
            );
        }
        check_cancel_and_deadline(
            OcrStage::PageAssembly,
            &request.cancel,
            deadline_at,
            effective_deadline_ms,
            total_started,
        )?;
        let page_assembly_us = elapsed_us(assembly_started);

        let (resident_after, peak_resident) = {
            let mut inner = self.state.0.lock().expect("coordinator lock");
            if request.allow_page_cache {
                let approx_bytes = (document.markdown.len()
                    + document.raw.len()
                    + document.layout.len() * 64) as u64;
                if approx_bytes <= inner.limits.max_page_cache_bytes {
                    let seq = inner.next_seq();
                    inner.page_cache.insert(
                        cache_key.to_owned(),
                        CachedPageEntry {
                            document: document.clone(),
                            normalized_tensor_sha256: preprocessed.tensor_sha256.clone(),
                            normalized_shape: preprocessed.shape,
                            approx_bytes,
                            last_used_seq: seq,
                        },
                    );
                    inner.page_cache_lru.push_back(cache_key.to_owned());
                    let max_cache = inner.limits.max_page_cache_bytes;
                    inner.trim_page_cache(max_cache);
                }
            }
            (inner.loaded_resident_bytes(), inner.peak_resident_bytes)
        };

        let timings = StageTimings {
            queue_us,
            decode_us,
            layout_us,
            preprocess_us,
            inference_us,
            page_assembly_us,
            total_us: elapsed_us(total_started),
        };

        Ok(CoordinatedPageResponse {
            page_id: request.page_id.clone(),
            cache_key: cache_key.to_owned(),
            document,
            normalized_tensor_sha256: preprocessed.tensor_sha256,
            normalized_shape: preprocessed.shape,
            visibility: RequestVisibility {
                selected_model: executed_model.arch_id().to_owned(),
                fallback,
                effective_deadline_ms,
                stage_timings: timings,
                warm_model_hit: warm_hit,
                page_cache_hit: false,
                resident_bytes_after: resident_after,
                peak_resident_bytes: peak_resident,
                process_peak_rss_bytes: crate::native_engine::memory::peak_rss_bytes(),
            },
        })
    }

    fn acquire_worker_slot(
        &self,
        cancel: &CancelToken,
        deadline_at: Instant,
        effective_deadline_ms: u64,
        started_at: Instant,
    ) -> Result<WorkerSlotGuard, CoordinatorError> {
        let mut inner = self.state.0.lock().expect("coordinator lock");
        loop {
            check_cancel_and_deadline(
                OcrStage::Queue,
                cancel,
                deadline_at,
                effective_deadline_ms,
                started_at,
            )?;
            if inner.active_workers < inner.limits.max_concurrent_workers {
                inner.active_workers += 1;
                return Ok(WorkerSlotGuard {
                    state: Arc::clone(&self.state),
                });
            }
            let wait_for = deadline_at
                .saturating_duration_since(Instant::now())
                .min(Duration::from_millis(5));
            let (guard, _) = self
                .state
                .1
                .wait_timeout(inner, wait_for)
                .expect("coordinator condvar");
            inner = guard;
        }
    }

    #[allow(clippy::type_complexity)]
    fn acquire_resident_model(
        &self,
        request: &CoordinatedPageRequest,
        deadline_at: Instant,
        effective_deadline_ms: u64,
        started_at: Instant,
    ) -> Result<
        (
            ActiveModelSlotGuard,
            OcrModelSelection,
            Arc<AdmittedModelLease>,
            ModelWorkspaceProfile,
            bool,
            FallbackDecision,
        ),
        CoordinatorError,
    > {
        let primary = request.model;
        match self.acquire_specific_model(
            primary,
            &request.cancel,
            deadline_at,
            effective_deadline_ms,
            started_at,
        ) {
            Ok((guard, lease, profile, warm_hit)) => {
                let decision = FallbackDecision {
                    fallback_used: false,
                    requested_model: primary.arch_id().to_owned(),
                    executed_model: primary.arch_id().to_owned(),
                    quality_changing: false,
                    caller_consented: false,
                    reason: None,
                };
                Ok((guard, primary, lease, profile, warm_hit, decision))
            }
            Err(
                primary_err @ CoordinatorError::ResidencyBudgetExceeded {
                    required_bytes,
                    resident_bytes,
                    pinned_bytes,
                    cap_bytes,
                    ..
                },
            ) => match &request.fallback_consent {
                FallbackConsent::AllowQualityChanging {
                    fallback_model,
                    reason,
                } => {
                    let fb = *fallback_model;
                    let (guard, lease, profile, warm_hit) = self.acquire_specific_model(
                        fb,
                        &request.cancel,
                        deadline_at,
                        effective_deadline_ms,
                        started_at,
                    )?;
                    self.state
                        .0
                        .lock()
                        .expect("coordinator lock")
                        .consented_fallbacks += 1;
                    let decision = FallbackDecision {
                        fallback_used: true,
                        requested_model: primary.arch_id().to_owned(),
                        executed_model: fb.arch_id().to_owned(),
                        quality_changing: fb != primary,
                        caller_consented: true,
                        reason: Some(format!(
                            "{reason} (primary required={required_bytes}B, resident={resident_bytes}B, pinned={pinned_bytes}B, cap={cap_bytes}B)"
                        )),
                    };
                    Ok((guard, fb, lease, profile, warm_hit, decision))
                }
                FallbackConsent::DisallowQualityChanging => {
                    if let Some(candidate) = request.candidate_fallback
                        && candidate != primary
                    {
                        self.state
                            .0
                            .lock()
                            .expect("coordinator lock")
                            .unconsented_fallback_refusals += 1;
                        return Err(CoordinatorError::UnconsentedQualityFallback {
                            requested_model: primary.arch_id(),
                            candidate_fallback: candidate.arch_id(),
                            reason: format!(
                                "primary model required {required_bytes}B under {cap_bytes}B cap"
                            ),
                        });
                    }
                    Err(primary_err)
                }
            },
            Err(other) => Err(other),
        }
    }

    fn acquire_specific_model(
        &self,
        model: OcrModelSelection,
        cancel: &CancelToken,
        deadline_at: Instant,
        effective_deadline_ms: u64,
        started_at: Instant,
    ) -> Result<
        (
            ActiveModelSlotGuard,
            Arc<AdmittedModelLease>,
            ModelWorkspaceProfile,
            bool,
        ),
        CoordinatorError,
    > {
        let mut waited_on_singleflight = false;
        let (profile, required_bytes, evicted_ids, dropped_evicted) = {
            let mut inner = self.state.0.lock().expect("coordinator lock");
            loop {
                check_cancel_and_deadline(
                    OcrStage::Queue,
                    cancel,
                    deadline_at,
                    effective_deadline_ms,
                    started_at,
                )?;
                let profile = inner
                    .profiles
                    .get(&model)
                    .cloned()
                    .ok_or(CoordinatorError::ModelNotRegistered { model })?;

                if let Some(slot) = inner.models.get_mut(&model) {
                    match slot {
                        ResidentSlot::Loaded(loaded) => {
                            let lease = Arc::clone(&loaded.lease);
                            loaded.active_requests += 1;
                            let seq = inner.next_seq();
                            if let Some(ResidentSlot::Loaded(l)) = inner.models.get_mut(&model) {
                                l.last_used_seq = seq;
                            }
                            if waited_on_singleflight {
                                inner.singleflight_dedup_hits += 1;
                            } else {
                                inner.warm_model_hits += 1;
                            }
                            return Ok((
                                ActiveModelSlotGuard {
                                    state: Arc::clone(&self.state),
                                    model,
                                },
                                lease,
                                profile,
                                true,
                            ));
                        }
                        ResidentSlot::Loading { .. } => {
                            // Another caller is already loading this exact model:
                            // wait on singleflight completion so we NEVER load a duplicate copy!
                            waited_on_singleflight = true;
                            let wait_for = deadline_at
                                .saturating_duration_since(Instant::now())
                                .min(Duration::from_millis(5));
                            let (guard, _) = self
                                .state
                                .1
                                .wait_timeout(inner, wait_for)
                                .expect("coordinator condvar");
                            inner = guard;
                            continue;
                        }
                    }
                }

                // Cold miss: check budget. Only evict idle LRU models if eviction can
                // actually satisfy `required` — never evict healthy warm models on a
                // request that cannot fit even after reclaiming every idle slot.
                let required = profile.total_resident_bytes();
                let cap = inner.limits.max_resident_bytes;
                let mut evicted_ids = Vec::new();
                let mut dropped_leases = Vec::new();
                if inner.resident_and_reserved_bytes().saturating_add(required) > cap {
                    let pinned = inner.pinned_bytes();
                    let can_fit_after_idle_eviction = inner.limits.eviction_policy
                        == EvictionPolicy::LruEvictIdle
                        && pinned.saturating_add(required) <= cap;
                    if can_fit_after_idle_eviction {
                        let (ids, leases) = inner.evict_idle_for_budget(required, cap);
                        evicted_ids = ids;
                        dropped_leases = leases;
                    }
                    if inner.resident_and_reserved_bytes().saturating_add(required) > cap {
                        let resident = inner.resident_and_reserved_bytes();
                        inner.refusals += 1;
                        drop(inner);
                        drop(dropped_leases);
                        for evicted in &evicted_ids {
                            self.executor.on_model_evicted(*evicted);
                        }
                        return Err(CoordinatorError::ResidencyBudgetExceeded {
                            requested_model: model.arch_id(),
                            required_bytes: required,
                            resident_bytes: resident,
                            pinned_bytes: pinned,
                            cap_bytes: cap,
                        });
                    }
                }

                // Reserve the singleflight `Loading` placeholder before releasing the mutex!
                inner.models.insert(
                    model,
                    ResidentSlot::Loading {
                        reserved_bytes: required,
                    },
                );
                inner.update_peak_resident();
                break (profile, required, evicted_ids, dropped_leases);
            }
        };

        // Drop evicted leases and notify executor outside the lock so real
        // hydrated models and resident bytes are freed BEFORE binding the new model.
        drop(dropped_evicted);
        for evicted in &evicted_ids {
            self.executor.on_model_evicted(*evicted);
        }

        let load_guard = LoadingSlotGuard {
            state: Arc::clone(&self.state),
            model,
            committed: false,
        };

        if !profile.simulated_load_delay.is_zero() {
            let sleep_end = Instant::now() + profile.simulated_load_delay;
            while Instant::now() < sleep_end {
                check_cancel_and_deadline(
                    OcrStage::Queue,
                    cancel,
                    deadline_at,
                    effective_deadline_ms,
                    started_at,
                )?;
                std::thread::sleep(
                    Duration::from_millis(2)
                        .min(sleep_end.saturating_duration_since(Instant::now())),
                );
            }
        }

        let bind_budget = MemoryBudget {
            max_resident_bytes: self
                .state
                .0
                .lock()
                .expect("coordinator lock")
                .limits
                .max_resident_bytes,
        };
        let lease = Arc::new(self.driver.bind(
            BindRequest {
                artifact_set: profile.artifact_set.clone(),
                mapping: profile.mapping,
                placement: profile.placement,
                overlap_charge: profile.overlap_charge,
                budget: bind_budget,
            },
            cancel,
        )?);

        // Commit `Loaded` slot atomically and wake any singleflight waiters.
        {
            let mut inner = self.state.0.lock().expect("coordinator lock");
            let seq = inner.next_seq();
            inner.models.insert(
                model,
                ResidentSlot::Loaded(LoadedModelSlot {
                    lease: Arc::clone(&lease),
                    total_bytes: required_bytes,
                    active_requests: 1,
                    last_used_seq: seq,
                }),
            );
            inner.total_model_loads += 1;
            inner.update_peak_resident();
            self.state.1.notify_all();
        }
        load_guard.commit();

        Ok((
            ActiveModelSlotGuard {
                state: Arc::clone(&self.state),
                model,
            },
            lease,
            profile,
            false,
        ))
    }
}

struct WorkerSlotGuard {
    state: Arc<(Mutex<CoordinatorInner>, Condvar)>,
}

impl Drop for WorkerSlotGuard {
    fn drop(&mut self) {
        let mut inner = self.state.0.lock().expect("coordinator lock");
        inner.active_workers = inner.active_workers.saturating_sub(1);
        self.state.1.notify_all();
    }
}

struct ActiveModelSlotGuard {
    state: Arc<(Mutex<CoordinatorInner>, Condvar)>,
    model: OcrModelSelection,
}

impl Drop for ActiveModelSlotGuard {
    fn drop(&mut self) {
        let mut inner = self.state.0.lock().expect("coordinator lock");
        if let Some(ResidentSlot::Loaded(slot)) = inner.models.get_mut(&self.model) {
            slot.active_requests = slot.active_requests.saturating_sub(1);
        }
        self.state.1.notify_all();
    }
}

struct LoadingSlotGuard {
    state: Arc<(Mutex<CoordinatorInner>, Condvar)>,
    model: OcrModelSelection,
    committed: bool,
}

impl LoadingSlotGuard {
    fn commit(mut self) {
        self.committed = true;
    }
}

impl Drop for LoadingSlotGuard {
    fn drop(&mut self) {
        if !self.committed {
            let mut inner = self.state.0.lock().expect("coordinator lock");
            if matches!(
                inner.models.get(&self.model),
                Some(ResidentSlot::Loading { .. })
            ) {
                inner.models.remove(&self.model);
            }
            self.state.1.notify_all();
        }
    }
}

fn check_cancel_and_deadline(
    stage: OcrStage,
    cancel: &CancelToken,
    deadline_at: Instant,
    effective_deadline_ms: u64,
    started_at: Instant,
) -> Result<(), CoordinatorError> {
    if cancel.is_cancelled() {
        return Err(CoordinatorError::Cancelled {
            stage,
            partial_discarded: true,
        });
    }
    if Instant::now() >= deadline_at {
        return Err(CoordinatorError::DeadlineExceeded {
            stage,
            effective_deadline_ms,
            elapsed_ms: u64::try_from(started_at.elapsed().as_millis()).unwrap_or(u64::MAX),
        });
    }
    Ok(())
}

fn elapsed_us(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX)
}

fn page_cache_key(profile: &ModelWorkspaceProfile, image_bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(b"focr.resident.page-cache.v1\0");
    h.update(profile.artifact_set.selection.arch_id().as_bytes());
    h.update(b"\0");
    h.update(profile.artifact_set.set_digest_sha256().as_bytes());
    h.update(b"\0");
    h.update(
        profile
            .artifact_set
            .normalization
            .contract_sha256
            .as_bytes(),
    );
    h.update(b"\0");
    h.update(sha256_hex(image_bytes).as_bytes());
    sha256_hex(&h.finalize())
}

/// Deterministic projection-profile layout analyzer over the decoded raster.
///
/// Inspects horizontal and vertical ink profiles in cooperative row chunks,
/// identifying horizontal/vertical table rules, headings, text bands, and dense
/// graphic figures in reading order with normalized `[0, 1000]` bounding boxes.
pub fn analyze_page_layout(
    img: &DynamicImage,
    cancel: &CancelToken,
    deadline_at: Instant,
    effective_deadline_ms: u64,
    started_at: Instant,
    observer: Option<&StageObserver>,
) -> Result<LayoutExtraction, CoordinatorError> {
    let rgb = img.to_rgb8();
    let (w, h) = rgb.dimensions();
    if w == 0 || h == 0 {
        return Err(CoordinatorError::Decode("zero-sized image".into()));
    }
    let wi = w as usize;
    let hi = h as usize;
    let raw = rgb.as_raw();
    let stride = wi * 3;
    let chunk_rows = 64usize;
    let total_chunks = hi.div_ceil(chunk_rows);

    let mut row_ink = vec![0usize; hi];
    let mut col_ink = vec![0usize; wi];
    let mut total_ink = 0usize;

    for chunk_idx in 0..total_chunks {
        if let Some(cb) = observer {
            cb(OcrStage::Layout, chunk_idx, total_chunks);
        }
        check_cancel_and_deadline(
            OcrStage::Layout,
            cancel,
            deadline_at,
            effective_deadline_ms,
            started_at,
        )?;
        let y_start = chunk_idx * chunk_rows;
        let y_end = (y_start + chunk_rows).min(hi);
        for (y, row_count) in row_ink.iter_mut().enumerate().take(y_end).skip(y_start) {
            let row = &raw[y * stride..(y + 1) * stride];
            let mut r_ink = 0usize;
            for (x, px) in row.as_chunks::<3>().0.iter().enumerate() {
                // Dark pixel threshold (luma < 200).
                let luma =
                    (u32::from(px[0]) * 77 + u32::from(px[1]) * 150 + u32::from(px[2]) * 29) >> 8;
                if luma < 200 {
                    r_ink += 1;
                    col_ink[x] += 1;
                }
            }
            *row_count = r_ink;
            total_ink += r_ink;
        }
    }

    let horiz_rule_thresh = (wi * 55) / 100;
    let vert_rule_thresh = (hi * 25) / 100;
    let horizontal_rule_count = row_ink.iter().filter(|&&c| c >= horiz_rule_thresh).count();
    let vertical_rule_count = col_ink.iter().filter(|&&c| c >= vert_rule_thresh).count();

    // Segment contiguous ink bands vertically (bridging small 4-row gaps).
    let active_row_thresh = (wi / 100).max(2);
    let mut bands: Vec<(usize, usize)> = Vec::new();
    let mut y = 0usize;
    while y < hi {
        if row_ink[y] >= active_row_thresh {
            let start = y;
            let mut end = y;
            let mut gap = 0usize;
            y += 1;
            while y < hi {
                if row_ink[y] >= active_row_thresh {
                    end = y;
                    gap = 0;
                } else {
                    gap += 1;
                    if gap > 8 {
                        break;
                    }
                }
                y += 1;
            }
            bands.push((start, end));
        } else {
            y += 1;
        }
    }

    let to_norm = |val: usize, max_dim: usize| -> i64 {
        (((val as u64).saturating_mul(1000)) / (max_dim.max(1) as u64)).min(1000) as i64
    };

    let mut spans = Vec::with_capacity(bands.len().max(1));
    if bands.is_empty() {
        spans.push(LayoutSpan {
            label: "text".into(),
            boxes: vec![[0, 0, 1000, 1000]],
            boxes_norm_1000: vec![[0, 0, 1000, 1000]],
            level: None,
            text: None,
        });
    } else {
        for (idx, (y0, y1)) in bands.into_iter().enumerate() {
            // Find horizontal extent of ink within this band.
            let mut x_min = wi;
            let mut x_max = 0usize;
            let mut band_ink = 0usize;
            let mut band_h_rules = 0usize;
            for (yy, &row_count) in row_ink.iter().enumerate().take(y1 + 1).skip(y0) {
                if row_count >= horiz_rule_thresh {
                    band_h_rules += 1;
                }
                let row = &raw[yy * stride..(yy + 1) * stride];
                for (x, px) in row.as_chunks::<3>().0.iter().enumerate() {
                    let luma =
                        (u32::from(px[0]) * 77 + u32::from(px[1]) * 150 + u32::from(px[2]) * 29)
                            >> 8;
                    if luma < 200 {
                        if x < x_min {
                            x_min = x;
                        }
                        if x > x_max {
                            x_max = x;
                        }
                        band_ink += 1;
                    }
                }
            }
            if x_min > x_max {
                x_min = 0;
                x_max = wi.saturating_sub(1);
            }
            let band_area = ((y1 - y0 + 1) * (x_max - x_min + 1)).max(1);
            let density_pct = (band_ink * 100) / band_area;
            let label = if band_h_rules >= 2 && vertical_rule_count >= 2 {
                "table"
            } else if density_pct >= 55 && (y1 - y0 + 1) >= (hi / 8).max(16) {
                "figure"
            } else if idx == 0 && y0 < hi / 4 {
                "title"
            } else {
                "text"
            };
            let bx = [
                to_norm(x_min, wi),
                to_norm(y0, hi),
                to_norm(x_max + 1, wi),
                to_norm(y1 + 1, hi),
            ];
            let bx_norm = [
                u16::try_from(bx[0].clamp(0, 1000)).unwrap_or(0),
                u16::try_from(bx[1].clamp(0, 1000)).unwrap_or(0),
                u16::try_from(bx[2].clamp(0, 1000)).unwrap_or(1000),
                u16::try_from(bx[3].clamp(0, 1000)).unwrap_or(1000),
            ];
            spans.push(LayoutSpan {
                label: label.into(),
                boxes: vec![bx],
                boxes_norm_1000: vec![[
                    bx_norm[0].min(bx_norm[2]),
                    bx_norm[1].min(bx_norm[3]),
                    bx_norm[0].max(bx_norm[2]),
                    bx_norm[1].max(bx_norm[3]),
                ]],
                level: if label == "title" { Some(1) } else { None },
                text: None,
            });
        }
    }

    let total_pixels = (wi * hi).max(1) as u64;
    let ink_ratio_milli = ((total_ink as u64).saturating_mul(1000) / total_pixels) as u32;
    Ok(LayoutExtraction {
        spans,
        image_width: w,
        image_height: h,
        horizontal_rule_count,
        vertical_rule_count,
        ink_ratio_milli,
    })
}

/// Execute the real model-bound preprocessing pipeline for `selection`.
pub fn run_model_preprocess(
    img: &DynamicImage,
    selection: OcrModelSelection,
    base_size: usize,
) -> Result<PreprocessedTensorSummary, CoordinatorError> {
    let hash_f32s = |vals: &[f32]| -> (String, i32) {
        let mut h = Sha256::new();
        let mut sum = 0.0_f64;
        for &v in vals {
            h.update(v.to_le_bytes());
            sum += f64::from(v);
        }
        let mean = if vals.is_empty() {
            0
        } else {
            ((sum / vals.len() as f64) * 1000.0).round() as i32
        };
        (sha256_hex(&h.finalize()), mean)
    };

    match selection {
        OcrModelSelection::UnlimitedOcr { v2 } => {
            let profile = if v2 {
                PreprocessProfile::V2
            } else {
                PreprocessProfile::V1
            };
            let prep = preprocess::preprocess_dynamic(
                img.clone(),
                PreprocessMode::Base { base_size },
                profile,
            )
            .map_err(|e| CoordinatorError::Preprocess(e.to_string()))?;
            let (digest, mean) = hash_f32s(&prep.global.pixels.data);
            Ok(PreprocessedTensorSummary {
                shape: (prep.num_views(), 3, prep.global.height, prep.global.width),
                tensor_sha256: digest,
                mean_luma_milli: mean,
                active_elements: prep.global.pixels.data.len(),
            })
        }
        OcrModelSelection::GotOcr2 => {
            let mat = preprocess::got_view_tensor(img);
            let (digest, mean) = hash_f32s(&mat.data);
            Ok(PreprocessedTensorSummary {
                shape: (
                    1,
                    3,
                    preprocess::GOT_SIZE as usize,
                    preprocess::GOT_SIZE as usize,
                ),
                tensor_sha256: digest,
                mean_luma_milli: mean,
                active_elements: mat.data.len(),
            })
        }
        OcrModelSelection::SmolVlm2 => {
            let prep = preprocess::preprocess_smolvlm2(img)
                .map_err(|e| CoordinatorError::Preprocess(e.to_string()))?;
            let (digest, mean) = hash_f32s(&prep.frames);
            Ok(PreprocessedTensorSummary {
                shape: (prep.n_frames, 3, 512, 512),
                tensor_sha256: digest,
                mean_luma_milli: mean,
                active_elements: prep.frames.len(),
            })
        }
        OcrModelSelection::OneChart => {
            let mat = preprocess::onechart_view_tensor(img);
            let (digest, mean) = hash_f32s(&mat.data);
            Ok(PreprocessedTensorSummary {
                shape: (
                    1,
                    3,
                    preprocess::GOT_SIZE as usize,
                    preprocess::GOT_SIZE as usize,
                ),
                tensor_sha256: digest,
                mean_luma_milli: mean,
                active_elements: mat.data.len(),
            })
        }
        OcrModelSelection::TrOmr => {
            let (pixels, new_w) = preprocess::tromr_staff_tensor(img)
                .map_err(|e| CoordinatorError::Preprocess(e.to_string()))?;
            let (digest, mean) = hash_f32s(&pixels);
            Ok(PreprocessedTensorSummary {
                shape: (1, 1, crate::native_engine::tromr::IMG_H, new_w),
                tensor_sha256: digest,
                mean_luma_milli: mean,
                active_elements: pixels.len(),
            })
        }
        OcrModelSelection::TrOcr => {
            let side = crate::native_engine::trocr::DEFAULT_IMG_SIZE;
            let pixels = crate::native_engine::trocr::preprocess_image(img, side)
                .map_err(|e| CoordinatorError::Preprocess(e.to_string()))?;
            let (digest, mean) = hash_f32s(&pixels);
            Ok(PreprocessedTensorSummary {
                shape: (1, 3, side, side),
                tensor_sha256: digest,
                mean_luma_milli: mean,
                active_elements: pixels.len(),
            })
        }
        OcrModelSelection::Pix2Tex => {
            let prep = crate::native_engine::pix2tex::preprocess_image(
                img,
                crate::native_engine::pix2tex::DEFAULT_MAX_H,
                crate::native_engine::pix2tex::DEFAULT_MAX_W,
                crate::native_engine::pix2tex::DEFAULT_PATCH_SIZE,
            )
            .map_err(|e| CoordinatorError::Preprocess(e.to_string()))?;
            let (digest, mean) = hash_f32s(&prep.pixels);
            Ok(PreprocessedTensorSummary {
                shape: (1, 1, prep.height, prep.width),
                tensor_sha256: digest,
                mean_luma_milli: mean,
                active_elements: prep.pixels.len(),
            })
        }
    }
}

/// Recognition and layout quality comparison against a clean reference page.
#[derive(Debug, Clone, PartialEq)]
pub struct PageQualityReport {
    /// Character error rate (`0.0` = byte-for-byte identical text).
    pub char_error_rate: f64,
    /// Mean best-match bounding-box IoU across reference spans (`1.0` = exact).
    pub mean_layout_iou: f64,
    /// Layout F1 score at IoU >= 0.5 with matching category (`1.0` = exact).
    pub layout_f1: f64,
    pub reference_span_count: usize,
    pub candidate_span_count: usize,
}

/// Exact Character Error Rate (Levenshtein distance / max(1, ref_chars)).
#[must_use]
pub fn char_error_rate(reference: &str, candidate: &str) -> f64 {
    let a: Vec<char> = reference.chars().collect();
    let b: Vec<char> = candidate.chars().collect();
    if a.is_empty() && b.is_empty() {
        return 0.0;
    }
    let m = a.len();
    let n = b.len();
    let mut prev: Vec<usize> = (0..=n).collect();
    let mut curr = vec![0usize; n + 1];
    for (i, &ca) in a.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[n] as f64 / m.max(1) as f64
}

fn bbox_iou(a: [i64; 4], b: [i64; 4]) -> f64 {
    let x1 = a[0].max(b[0]);
    let y1 = a[1].max(b[1]);
    let x2 = a[2].min(b[2]);
    let y2 = a[3].min(b[3]);
    let inter_w = (x2 - x1).max(0) as f64;
    let inter_h = (y2 - y1).max(0) as f64;
    let inter = inter_w * inter_h;
    let area_a = ((a[2] - a[0]).max(0) as f64) * ((a[3] - a[1]).max(0) as f64);
    let area_b = ((b[2] - b[0]).max(0) as f64) * ((b[3] - b[1]).max(0) as f64);
    let union = area_a + area_b - inter;
    if union <= 0.0 { 1.0 } else { inter / union }
}

/// Compare candidate document recognition and layout quality against a reference.
#[must_use]
pub fn evaluate_page_quality(
    reference: &RecognizedDocument,
    candidate: &RecognizedDocument,
) -> PageQualityReport {
    let cer = char_error_rate(&reference.markdown, &candidate.markdown);
    let ref_n = reference.layout.len();
    let cand_n = candidate.layout.len();
    if ref_n == 0 && cand_n == 0 {
        return PageQualityReport {
            char_error_rate: cer,
            mean_layout_iou: 1.0,
            layout_f1: 1.0,
            reference_span_count: 0,
            candidate_span_count: 0,
        };
    }
    let mut iou_sum = 0.0_f64;
    let mut matched = 0usize;
    let mut used = vec![false; cand_n];
    for r in &reference.layout {
        let r_box = r.boxes.first().copied().unwrap_or([0, 0, 0, 0]);
        let mut best_iou = 0.0_f64;
        let mut best_idx = None;
        for (j, c) in candidate.layout.iter().enumerate() {
            if used[j] || c.label != r.label {
                continue;
            }
            let c_box = c.boxes.first().copied().unwrap_or([0, 0, 0, 0]);
            let iou = bbox_iou(r_box, c_box);
            if iou > best_iou {
                best_iou = iou;
                best_idx = Some(j);
            }
        }
        iou_sum += best_iou;
        if let Some(j) = best_idx
            && best_iou >= 0.5
        {
            used[j] = true;
            matched += 1;
        }
    }
    let mean_layout_iou = if ref_n == 0 {
        0.0
    } else {
        iou_sum / ref_n as f64
    };
    let layout_f1 = if ref_n + cand_n == 0 {
        1.0
    } else {
        (2.0 * matched as f64) / (ref_n + cand_n) as f64
    };
    PageQualityReport {
        char_error_rate: cer,
        mean_layout_iou,
        layout_f1,
        reference_span_count: ref_n,
        candidate_span_count: cand_n,
    }
}
