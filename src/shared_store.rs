//! Caller-owned shared model store, admission policy, and read-only mapping
//! boundary for FrankenOS UCR-18 (`AGT.13` / `bd-fos-ucr-18-44u`).
//!
//! This module separates model-store ownership, admission, memory-budget
//! accounting, and mapping lifetime from OCR execution:
//!
//! * Callers supply a [`SharedModelStore`], an [`AdmissionController`], a
//!   [`ModelArtifactSet`] binding one of the five implemented OCR model
//!   selections ([`OcrModelSelection`]) and its [`ImageNormalizationBinding`]
//!   to pinned SHA-256 digests, a [`MappingPolicy`], an [`OverlapChargePolicy`],
//!   a [`PlacementPolicy`], a [`MemoryBudget`], and a [`CancelToken`].
//! * Every artifact's raw bytes are verified against its pinned SHA-256 digest
//!   and `.focrq` architecture header before any result is published.
//! * Denied, withdrawn, tampered, mixed, or incomplete sets fail closed without
//!   retaining stale cache entries, without leaving pinned buffers behind, and
//!   without ever falling back to `FOCR_MODEL_PATH`, [`crate::DEFAULT_MODEL_PATH`],
//!   an ambient cache, or network download.
//! * Overlapping `SharedReadOnly` leases share one immutable resident backing
//!   and account resident bytes cleanly through quiescence (all active users
//!   dropped).

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use image::DynamicImage;
use sha2::{Digest, Sha256};

use crate::native_engine::model_arch::{self, Maturity, ModelArch};
use crate::native_engine::weights::Weights;
use crate::preprocess::{self, PreprocessMode, PreprocessProfile};

/// The five implemented OCR model selections supported by the shared model
/// store boundary (binding both Unlimited-OCR v1/v2 and the four ready zoo
/// models to their registered [`ModelArch`] descriptors and image
/// normalization routes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OcrModelSelection {
    /// Baidu Unlimited-OCR v1 (`unlimited-ocr`) or v2 (`unlimited-ocr-2`).
    UnlimitedOcr {
        /// `false` selects `unlimited-ocr` (v1), `true` selects `unlimited-ocr-2` (v2).
        v2: bool,
    },
    /// StepFun GOT-OCR2.0 (`got-ocr2`).
    GotOcr2,
    /// HuggingFaceTB SmolVLM2-500M (`smolvlm2`).
    SmolVlm2,
    /// OneChart (`onechart`).
    OneChart,
    /// Polyphonic-TrOMR (`tromr`).
    TrOmr,
    /// TrOCR handwriting (`trocr`).
    TrOcr,
    /// pix2tex formula LaTeX-OCR (`pix2tex`).
    Pix2Tex,
}

impl OcrModelSelection {
    /// The canonical five model selections (v1 default for Unlimited-OCR plus
    /// the four original ready specialist models).
    pub const FIVE_SELECTIONS: [Self; 5] = [
        Self::UnlimitedOcr { v2: false },
        Self::GotOcr2,
        Self::SmolVlm2,
        Self::OneChart,
        Self::TrOmr,
    ];

    /// All eight implemented model selections (including Unlimited-OCR-2,
    /// TrOCR, and pix2tex).
    pub const ALL_IMPLEMENTED: [Self; 8] = [
        Self::UnlimitedOcr { v2: false },
        Self::UnlimitedOcr { v2: true },
        Self::GotOcr2,
        Self::SmolVlm2,
        Self::OneChart,
        Self::TrOmr,
        Self::TrOcr,
        Self::Pix2Tex,
    ];

    /// Resolve a registered architecture id to an implemented selection.
    ///
    /// Unknown or `Planned` ids are explicitly refused.
    ///
    /// # Errors
    /// Returns [`SharedStoreError::UnsupportedModel`] for unknown or planned
    /// models.
    pub fn from_arch_id(arch_id: &str) -> Result<Self, SharedStoreError> {
        let selection = match arch_id {
            model_arch::UNLIMITED_OCR_V1_ID => Self::UnlimitedOcr { v2: false },
            model_arch::UNLIMITED_OCR_V2_ID => Self::UnlimitedOcr { v2: true },
            "got-ocr2" => Self::GotOcr2,
            "smolvlm2" => Self::SmolVlm2,
            "onechart" => Self::OneChart,
            "tromr" => Self::TrOmr,
            "trocr" => Self::TrOcr,
            "pix2tex" => Self::Pix2Tex,
            other => {
                let reason = match model_arch::arch_by_id(other) {
                    Some(arch) if arch.maturity() == Maturity::Planned => {
                        "model architecture is Planned (not implemented)"
                    }
                    _ => "unknown model architecture id",
                };
                return Err(SharedStoreError::UnsupportedModel {
                    model_id: other.to_owned(),
                    reason,
                });
            }
        };
        if selection.arch().maturity() == Maturity::Planned {
            return Err(SharedStoreError::UnsupportedModel {
                model_id: arch_id.to_owned(),
                reason: "model architecture is Planned",
            });
        }
        Ok(selection)
    }

    /// Stable architecture id matching [`ModelArch::id`].
    #[must_use]
    pub const fn arch_id(self) -> &'static str {
        match self {
            Self::UnlimitedOcr { v2: false } => model_arch::UNLIMITED_OCR_V1_ID,
            Self::UnlimitedOcr { v2: true } => model_arch::UNLIMITED_OCR_V2_ID,
            Self::GotOcr2 => "got-ocr2",
            Self::SmolVlm2 => "smolvlm2",
            Self::OneChart => "onechart",
            Self::TrOmr => "tromr",
            Self::TrOcr => "trocr",
            Self::Pix2Tex => "pix2tex",
        }
    }

    /// Registered [`ModelArch`] descriptor for this selection.
    #[must_use]
    pub fn arch(self) -> &'static dyn ModelArch {
        model_arch::arch_by_id(self.arch_id())
            .expect("OcrModelSelection always maps to a registered ModelArch")
    }

    /// The canonical image normalization route bound to this model selection.
    #[must_use]
    pub const fn normalization_route(self) -> ImageNormalizationRoute {
        match self {
            Self::UnlimitedOcr { v2: false } => ImageNormalizationRoute::UnlimitedOcrV1Base,
            Self::UnlimitedOcr { v2: true } => ImageNormalizationRoute::UnlimitedOcrV2Base,
            Self::GotOcr2 => ImageNormalizationRoute::GotOcr2Squash1024,
            Self::SmolVlm2 => ImageNormalizationRoute::SmolVlm2Siglip512,
            Self::OneChart => ImageNormalizationRoute::OneChartSquash1024,
            Self::TrOmr => ImageNormalizationRoute::TrOmrStaffGrayscale,
            Self::TrOcr => ImageNormalizationRoute::TrOcrBilinear384,
            Self::Pix2Tex => ImageNormalizationRoute::Pix2TexFormulaGrayscale,
        }
    }
}

/// The explicit image normalization route bound alongside a model artifact set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ImageNormalizationRoute {
    /// Unlimited-OCR v1 Base (aspect-preserving pad to `base_size`, mean/std 0.5).
    UnlimitedOcrV1Base,
    /// Unlimited-OCR v2 Base (PIL-exact bicubic, aspect-preserving pad, mean/std 0.5).
    UnlimitedOcrV2Base,
    /// GOT-OCR2.0 1024x1024 squash-bicubic CLIP normalization.
    GotOcr2Squash1024,
    /// SmolVLM2 SigLIP 512x512 tiled Lanczos normalization.
    SmolVlm2Siglip512,
    /// OneChart 1024x1024 squash-bicubic raw `[0, 1]` normalization.
    OneChartSquash1024,
    /// Polyphonic-TrOMR staff height-128 grayscale normalization.
    TrOmrStaffGrayscale,
    /// TrOCR 384x384 Pillow-bilinear RGB `[-1, 1]` normalization.
    TrOcrBilinear384,
    /// pix2tex formula tight-crop div-32 grayscale normalization.
    Pix2TexFormulaGrayscale,
}

impl ImageNormalizationRoute {
    /// Stable route identifier string included in binding digests.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UnlimitedOcrV1Base => "unlimited-ocr-v1-base",
            Self::UnlimitedOcrV2Base => "unlimited-ocr-v2-base",
            Self::GotOcr2Squash1024 => "got-ocr2-squash-1024",
            Self::SmolVlm2Siglip512 => "smolvlm2-siglip-512",
            Self::OneChartSquash1024 => "onechart-squash-1024",
            Self::TrOmrStaffGrayscale => "tromr-staff-grayscale",
            Self::TrOcrBilinear384 => "trocr-bilinear-384",
            Self::Pix2TexFormulaGrayscale => "pix2tex-formula-grayscale",
        }
    }
}

/// Caller-pinned image normalization parameters bound to a model selection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageNormalizationBinding {
    /// Normalization route; must match [`OcrModelSelection::normalization_route`].
    pub route: ImageNormalizationRoute,
    /// Optional explicit base edge length for Unlimited-OCR modes (defaults to `1024`).
    pub base_size: Option<usize>,
    /// Canonical SHA-256 hex digest of this normalization contract.
    pub contract_sha256: String,
}

impl ImageNormalizationBinding {
    /// Build a verified canonical binding for `selection` with optional `base_size`.
    #[must_use]
    pub fn canonical_for(selection: OcrModelSelection, base_size: Option<usize>) -> Self {
        let route = selection.normalization_route();
        let effective_base = base_size.unwrap_or(preprocess::BASE_SIZE);
        let descriptor = format!(
            "focr.norm.v1|model={}|route={}|base_size={effective_base}",
            selection.arch_id(),
            route.as_str()
        );
        Self {
            route,
            base_size,
            contract_sha256: sha256_hex(descriptor.as_bytes()),
        }
    }
}

/// Caller-owned model store identity (never a local ambient path).
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ModelStoreIdentity {
    /// Logical store identifier (e.g. `"frankenos.model-store.v1"`).
    pub store_id: String,
    /// Store epoch/generation monotonically bumped when artifacts rotate.
    pub generation: u64,
}

impl fmt::Debug for ModelStoreIdentity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ModelStoreIdentity")
            .field("store_id", &self.store_id)
            .field("generation", &self.generation)
            .finish()
    }
}

/// Role of a pinned artifact inside a [`ModelArtifactSet`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ArtifactRole {
    /// Primary `.focrq` weight container.
    Weights,
    /// Bound tokenizer or vocabulary artifact.
    Tokenizer,
    /// Auxiliary sidecar (e.g., calibration/config manifest).
    Sidecar,
}

/// Pinned immutable artifact descriptor provided by the caller's model store.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PinnedArtifactSpec {
    /// Artifact role within the model set.
    pub role: ArtifactRole,
    /// Opaque caller-owned artifact identifier inside the store.
    pub artifact_id: String,
    /// Expected lowercase 64-hex SHA-256 digest of the artifact bytes.
    pub expected_sha256: String,
    /// Expected exact byte length of the artifact.
    pub expected_bytes: u64,
    /// Registered model id this artifact is bound to (must match set selection).
    pub bound_model_id: String,
}

/// Complete, versioned set of verified artifacts required to admit one OCR model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelArtifactSet {
    /// Caller-owned model store identity.
    pub store: ModelStoreIdentity,
    /// Selected OCR model.
    pub selection: OcrModelSelection,
    /// Bound image normalization route & contract digest.
    pub normalization: ImageNormalizationBinding,
    /// Required `.focrq` weight container.
    pub weights: PinnedArtifactSpec,
    /// Required bound tokenizer artifact.
    pub tokenizer: PinnedArtifactSpec,
    /// Additional required sidecars (optional, empty if none).
    pub sidecars: Vec<PinnedArtifactSpec>,
}

impl ModelArtifactSet {
    /// Deterministic SHA-256 digest over the complete artifact set identity.
    #[must_use]
    pub fn set_digest_sha256(&self) -> String {
        let mut h = Sha256::new();
        h.update(b"focr.artifact-set.v1\0");
        h.update(self.store.store_id.as_bytes());
        h.update(b"\0");
        h.update(self.store.generation.to_le_bytes());
        h.update(self.selection.arch_id().as_bytes());
        h.update(b"\0");
        h.update(self.normalization.route.as_str().as_bytes());
        h.update(b"\0");
        h.update(self.normalization.contract_sha256.as_bytes());
        for spec in self.all_specs() {
            h.update(b"\0");
            h.update(spec.artifact_id.as_bytes());
            h.update(b":");
            h.update(spec.expected_sha256.as_bytes());
            h.update(b":");
            h.update(spec.expected_bytes.to_le_bytes());
            h.update(b":");
            h.update(spec.bound_model_id.as_bytes());
        }
        hex_lower(&h.finalize())
    }

    /// Iterate over every pinned artifact in deterministic order.
    pub fn all_specs(&self) -> impl Iterator<Item = &PinnedArtifactSpec> {
        std::iter::once(&self.weights)
            .chain(std::iter::once(&self.tokenizer))
            .chain(self.sidecars.iter())
    }
}

/// How an admitted artifact is mapped into process memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MappingPolicy {
    /// Private read-only owned copy per lease (isolated buffer, never shared).
    PrivateCopy,
    /// Shared read-only mapping (`memmap2` read-only file mapping or zero-copy
    /// `Arc<[u8]>` backing shared across overlapping leases).
    SharedReadOnly,
}

/// Where admitted buffers may be placed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PlacementPolicy {
    /// Host CPU read-only memory.
    HostCpuReadOnly,
    /// Host CPU read-only memory pinned to a logical NUMA domain.
    HostCpuNumaNode(u32),
}

/// How overlapping leases against the same verified artifact are charged against
/// the caller's [`MemoryBudget`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OverlapChargePolicy {
    /// Every active lease is charged the full byte size of its bound artifacts.
    FullPerLease,
    /// Overlapping `SharedReadOnly` leases on the same `(store, artifact_digest)`
    /// share one physical backing and charge resident bytes once until every
    /// user quiesces (`PrivateCopy` always charges per lease).
    SharedSingleCharge,
    /// Overlapping `SharedReadOnly` leases charge the shared physical footprint
    /// once globally while reporting each lease's proportional `ceil(bytes / users)`
    /// attribution; drops back to `0` once all users quiesce.
    ProportionalSplit,
}

/// Explicit memory ceiling enforced at admission and mapping time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryBudget {
    /// Maximum charged resident bytes permitted across active leases.
    pub max_resident_bytes: u64,
}

/// Cooperative cancellation token owned by the caller.
#[derive(Debug, Clone, Default)]
pub struct CancelToken {
    cancelled: Arc<AtomicBool>,
}

impl CancelToken {
    /// Create a new non-cancelled token.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Request cooperative cancellation.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
    }

    /// Whether cancellation has been requested via this token or the process-wide
    /// cooperative shutdown flag.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst) || crate::cancel_checkpoint().is_err()
    }

    /// Fail with [`SharedStoreError::Cancelled`] if cancelled.
    ///
    /// # Errors
    /// Returns [`SharedStoreError::Cancelled`] when cancelled.
    pub fn checkpoint(&self) -> Result<(), SharedStoreError> {
        if self.is_cancelled() {
            return Err(SharedStoreError::Cancelled);
        }
        Ok(())
    }
}

/// Typed errors emitted by the shared model store and admission boundary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SharedStoreError {
    /// Model id is unknown or still `Planned`.
    UnsupportedModel {
        model_id: String,
        reason: &'static str,
    },
    /// Artifact set is missing a required role, digest, or binding.
    IncompleteArtifactSet(String),
    /// Artifacts disagree on model identity, normalization route, or `.focrq` header.
    MixedArtifactSet(String),
    /// Caller's admission controller denied the request (no ambient fallback).
    AdmissionDenied { reason: String },
    /// Previously issued admission grant was withdrawn before or during use.
    AdmissionWithdrawn { grant_id: u64, reason: String },
    /// Actual artifact bytes failed SHA-256 or length verification.
    DigestMismatch {
        artifact_id: String,
        expected: String,
        observed: String,
    },
    /// Artifact could not be read/mapped read-only from the caller's store.
    StoreAccessDenied { artifact_id: String, reason: String },
    /// `.focrq` container structure or header failed validation.
    InvalidArtifactFormat { artifact_id: String, reason: String },
    /// Mapping would exceed the admitted [`MemoryBudget`].
    BudgetExceeded {
        requested_bytes: u64,
        charged_bytes: u64,
        budget_bytes: u64,
    },
    /// Cooperative cancellation was triggered before completion.
    Cancelled,
    /// Image normalization failed on the provided input page.
    NormalizationFailed(String),
}

impl fmt::Display for SharedStoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedModel { model_id, reason } => {
                write!(f, "unsupported model {model_id:?}: {reason}")
            }
            Self::IncompleteArtifactSet(msg) => write!(f, "incomplete artifact set: {msg}"),
            Self::MixedArtifactSet(msg) => write!(f, "mixed artifact set: {msg}"),
            Self::AdmissionDenied { reason } => {
                write!(f, "admission denied (ambient fallback forbidden): {reason}")
            }
            Self::AdmissionWithdrawn { grant_id, reason } => {
                write!(f, "admission grant {grant_id} withdrawn: {reason}")
            }
            Self::DigestMismatch {
                artifact_id,
                expected,
                observed,
            } => write!(
                f,
                "digest mismatch for {artifact_id:?}: expected {expected}, observed {observed}"
            ),
            Self::StoreAccessDenied {
                artifact_id,
                reason,
            } => write!(f, "store access denied for {artifact_id:?}: {reason}"),
            Self::InvalidArtifactFormat {
                artifact_id,
                reason,
            } => write!(f, "invalid artifact format for {artifact_id:?}: {reason}"),
            Self::BudgetExceeded {
                requested_bytes,
                charged_bytes,
                budget_bytes,
            } => write!(
                f,
                "memory budget exceeded: requested={requested_bytes} charged={charged_bytes} budget={budget_bytes}"
            ),
            Self::Cancelled => write!(f, "operation cancelled"),
            Self::NormalizationFailed(msg) => write!(f, "image normalization failed: {msg}"),
        }
    }
}

impl std::error::Error for SharedStoreError {}

/// Request submitted to the caller's [`AdmissionController`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdmissionRequest {
    /// Store identity.
    pub store: ModelStoreIdentity,
    /// Selected OCR model.
    pub selection: OcrModelSelection,
    /// Digest over the complete artifact set.
    pub artifact_set_digest: String,
    /// Total artifact bytes across the set.
    pub total_artifact_bytes: u64,
    /// Requested mapping policy.
    pub mapping: MappingPolicy,
    /// Requested placement policy.
    pub placement: PlacementPolicy,
    /// Requested overlap charging policy.
    pub overlap_charge: OverlapChargePolicy,
    /// Requested budget ceiling.
    pub budget: MemoryBudget,
}

/// Capability token returned by an [`AdmissionController`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdmissionGrant {
    /// Unique monotonic grant identifier.
    pub grant_id: u64,
    /// Store identity authorized by this grant.
    pub store: ModelStoreIdentity,
    /// Model selection authorized by this grant.
    pub selection: OcrModelSelection,
    /// Artifact-set digest bound to this grant.
    pub artifact_set_digest: String,
    /// Approved mapping policy.
    pub mapping: MappingPolicy,
    /// Approved placement policy.
    pub placement: PlacementPolicy,
    /// Approved overlap charging policy.
    pub overlap_charge: OverlapChargePolicy,
    /// Approved memory budget.
    pub budget: MemoryBudget,
}

/// Caller-owned admission policy gate.
pub trait AdmissionController: Send + Sync {
    /// Decide whether to admit `request`. Returning `Err` refuses binding and
    /// never triggers ambient cache or download fallback.
    ///
    /// # Errors
    /// Returns [`SharedStoreError::AdmissionDenied`] when refused.
    fn admit(&self, request: &AdmissionRequest) -> Result<AdmissionGrant, SharedStoreError>;

    /// Re-verify that `grant` has not been withdrawn.
    ///
    /// # Errors
    /// Returns [`SharedStoreError::AdmissionWithdrawn`] if revoked.
    fn verify_grant_active(&self, grant: &AdmissionGrant) -> Result<(), SharedStoreError>;
}

/// Reference in-process [`AdmissionController`] supporting explicit allowlists,
/// placement enforcement, global denials, and live grant withdrawal.
#[derive(Debug, Default)]
pub struct PolicyAdmissionController {
    next_id: AtomicU64,
    state: Mutex<PolicyAdmissionState>,
}

#[derive(Debug, Default)]
struct PolicyAdmissionState {
    deny_all: bool,
    allowed_stores: Option<Vec<String>>,
    allowed_placements: Option<Vec<PlacementPolicy>>,
    denied_models: Vec<OcrModelSelection>,
    withdrawn_grants: HashMap<u64, String>,
    active_grants: HashMap<u64, String>,
}

impl PolicyAdmissionController {
    /// Create a controller that admits valid requests unless explicitly denied
    /// or withdrawn.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Restrict admission to specific logical store ids.
    pub fn allow_only_stores(&self, stores: Vec<String>) {
        self.state.lock().expect("policy state lock").allowed_stores = Some(stores);
    }

    /// Restrict admission to specific placement policies.
    pub fn allow_only_placements(&self, placements: Vec<PlacementPolicy>) {
        self.state
            .lock()
            .expect("policy state lock")
            .allowed_placements = Some(placements);
    }

    /// Deny a specific model selection.
    pub fn deny_model(&self, selection: OcrModelSelection) {
        self.state
            .lock()
            .expect("policy state lock")
            .denied_models
            .push(selection);
    }

    /// Toggle global admission denial.
    pub fn set_deny_all(&self, deny: bool) {
        self.state.lock().expect("policy state lock").deny_all = deny;
    }

    /// Withdraw a previously issued grant so subsequent verification/execution
    /// fails closed and evicts any cached entry.
    pub fn withdraw_grant(&self, grant_id: u64, reason: impl Into<String>) {
        let mut st = self.state.lock().expect("policy state lock");
        st.active_grants.remove(&grant_id);
        st.withdrawn_grants.insert(grant_id, reason.into());
    }
}

impl AdmissionController for PolicyAdmissionController {
    fn admit(&self, request: &AdmissionRequest) -> Result<AdmissionGrant, SharedStoreError> {
        let mut st = self.state.lock().expect("policy state lock");
        if st.deny_all {
            return Err(SharedStoreError::AdmissionDenied {
                reason: "global admission gate closed".into(),
            });
        }
        if let Some(allowed) = &st.allowed_stores
            && !allowed.iter().any(|id| id == &request.store.store_id)
        {
            return Err(SharedStoreError::AdmissionDenied {
                reason: format!(
                    "store {:?} is not in caller allowlist",
                    request.store.store_id
                ),
            });
        }
        if let Some(allowed) = &st.allowed_placements
            && !allowed.contains(&request.placement)
        {
            return Err(SharedStoreError::AdmissionDenied {
                reason: format!(
                    "placement {:?} is not permitted by policy",
                    request.placement
                ),
            });
        }
        if st.denied_models.contains(&request.selection) {
            return Err(SharedStoreError::AdmissionDenied {
                reason: format!("model {:?} denied by policy", request.selection.arch_id()),
            });
        }
        let grant_id = self.next_id.fetch_add(1, Ordering::SeqCst) + 1;
        st.active_grants
            .insert(grant_id, request.artifact_set_digest.clone());
        Ok(AdmissionGrant {
            grant_id,
            store: request.store.clone(),
            selection: request.selection,
            artifact_set_digest: request.artifact_set_digest.clone(),
            mapping: request.mapping,
            placement: request.placement,
            overlap_charge: request.overlap_charge,
            budget: request.budget,
        })
    }

    fn verify_grant_active(&self, grant: &AdmissionGrant) -> Result<(), SharedStoreError> {
        let st = self.state.lock().expect("policy state lock");
        if let Some(reason) = st.withdrawn_grants.get(&grant.grant_id) {
            return Err(SharedStoreError::AdmissionWithdrawn {
                grant_id: grant.grant_id,
                reason: reason.clone(),
            });
        }
        match st.active_grants.get(&grant.grant_id) {
            Some(digest) if digest == &grant.artifact_set_digest => Ok(()),
            _ => Err(SharedStoreError::AdmissionWithdrawn {
                grant_id: grant.grant_id,
                reason: "grant is not active".into(),
            }),
        }
    }
}

/// Read-only payload returned by a caller's [`SharedModelStore`].
#[derive(Debug, Clone)]
pub enum StoreArtifactHandle {
    /// Immutable in-memory shared slice.
    SharedBytes(Arc<[u8]>),
    /// Immutable read-only file path owned by the caller's model store.
    ReadOnlyFile(PathBuf),
}

/// Caller-owned model store interface.
///
/// The OCR driver obtains every weight and sidecar byte exclusively through
/// this trait — it never reads ambient environment paths or invokes network
/// downloads.
pub trait SharedModelStore: Send + Sync {
    /// Store identity.
    fn identity(&self) -> ModelStoreIdentity;

    /// Open a read-only handle to the named artifact.
    ///
    /// # Errors
    /// Returns [`SharedStoreError::StoreAccessDenied`] if absent or unreadable.
    fn open_read_only(
        &self,
        spec: &PinnedArtifactSpec,
    ) -> Result<StoreArtifactHandle, SharedStoreError>;
}

/// Caller-owned read-only file-backed model store (enforcing read-only access
/// and verifying every file lives within the store root without ambient fallback).
#[derive(Debug)]
pub struct ReadOnlyFileModelStore {
    identity: ModelStoreIdentity,
    root: PathBuf,
    entries: Mutex<BTreeMap<String, PathBuf>>,
}

impl ReadOnlyFileModelStore {
    /// Create a read-only file store rooted at `root`.
    #[must_use]
    pub fn new(identity: ModelStoreIdentity, root: PathBuf) -> Self {
        Self {
            identity,
            root,
            entries: Mutex::new(BTreeMap::new()),
        }
    }

    /// Register a relative file path inside `root` under `artifact_id`.
    ///
    /// # Errors
    /// Rejects path traversal outside `root` or missing files.
    pub fn register_file(
        &self,
        artifact_id: impl Into<String>,
        relative_path: impl AsRef<Path>,
    ) -> Result<PathBuf, SharedStoreError> {
        let artifact_id = artifact_id.into();
        let canonical_root =
            std::fs::canonicalize(&self.root).map_err(|e| SharedStoreError::StoreAccessDenied {
                artifact_id: artifact_id.clone(),
                reason: format!("cannot resolve store root: {e}"),
            })?;
        let candidate = canonical_root.join(relative_path.as_ref());
        let canonical =
            std::fs::canonicalize(&candidate).map_err(|e| SharedStoreError::StoreAccessDenied {
                artifact_id: artifact_id.clone(),
                reason: format!("cannot resolve artifact file: {e}"),
            })?;
        if !canonical.starts_with(&canonical_root) {
            return Err(SharedStoreError::StoreAccessDenied {
                artifact_id,
                reason: "artifact path escapes caller model store root".into(),
            });
        }
        self.entries
            .lock()
            .expect("file store entries")
            .insert(artifact_id, canonical.clone());
        Ok(canonical)
    }

    /// Replace an already-registered artifact with another file inside `root`
    /// (used to simulate artifact replacement / mismatch tests).
    ///
    /// # Errors
    /// Same as [`Self::register_file`].
    pub fn replace_file(
        &self,
        artifact_id: impl Into<String>,
        relative_path: impl AsRef<Path>,
    ) -> Result<PathBuf, SharedStoreError> {
        self.register_file(artifact_id, relative_path)
    }
}

impl SharedModelStore for ReadOnlyFileModelStore {
    fn identity(&self) -> ModelStoreIdentity {
        self.identity.clone()
    }

    fn open_read_only(
        &self,
        spec: &PinnedArtifactSpec,
    ) -> Result<StoreArtifactHandle, SharedStoreError> {
        let path = self
            .entries
            .lock()
            .expect("file store entries")
            .get(&spec.artifact_id)
            .cloned()
            .ok_or_else(|| SharedStoreError::StoreAccessDenied {
                artifact_id: spec.artifact_id.clone(),
                reason: "artifact not registered in caller model store".into(),
            })?;
        let meta = std::fs::metadata(&path).map_err(|e| SharedStoreError::StoreAccessDenied {
            artifact_id: spec.artifact_id.clone(),
            reason: format!("stat failed: {e}"),
        })?;
        if !meta.is_file() {
            return Err(SharedStoreError::StoreAccessDenied {
                artifact_id: spec.artifact_id.clone(),
                reason: "store entry is not a regular file".into(),
            });
        }
        Ok(StoreArtifactHandle::ReadOnlyFile(path))
    }
}

/// Caller-owned in-memory immutable model store (useful for wasm/library hosts
/// and deterministic unit tests).
#[derive(Debug)]
pub struct InMemoryModelStore {
    identity: ModelStoreIdentity,
    blobs: Mutex<BTreeMap<String, Arc<[u8]>>>,
}

impl InMemoryModelStore {
    /// Create a new empty in-memory store.
    #[must_use]
    pub fn new(identity: ModelStoreIdentity) -> Self {
        Self {
            identity,
            blobs: Mutex::new(BTreeMap::new()),
        }
    }

    /// Insert or replace an immutable byte buffer under `artifact_id`.
    pub fn insert(&self, artifact_id: impl Into<String>, bytes: Vec<u8>) {
        self.blobs
            .lock()
            .expect("memory store lock")
            .insert(artifact_id.into(), Arc::from(bytes));
    }
}

impl SharedModelStore for InMemoryModelStore {
    fn identity(&self) -> ModelStoreIdentity {
        self.identity.clone()
    }

    fn open_read_only(
        &self,
        spec: &PinnedArtifactSpec,
    ) -> Result<StoreArtifactHandle, SharedStoreError> {
        let blob = self
            .blobs
            .lock()
            .expect("memory store lock")
            .get(&spec.artifact_id)
            .cloned()
            .ok_or_else(|| SharedStoreError::StoreAccessDenied {
                artifact_id: spec.artifact_id.clone(),
                reason: "artifact not registered in caller model store".into(),
            })?;
        Ok(StoreArtifactHandle::SharedBytes(blob))
    }
}

/// Snapshot of resident memory and mapping-lifetime accounting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResidentAccountingSnapshot {
    /// Physical resident bytes currently pinned in the driver across all active leases.
    pub physical_resident_bytes: u64,
    /// Policy-charged bytes currently accounted against caller budgets.
    pub charged_resident_bytes: u64,
    /// Peak physical resident bytes observed so far.
    pub peak_physical_resident_bytes: u64,
    /// Peak policy-charged bytes observed so far.
    pub peak_charged_resident_bytes: u64,
    /// Number of currently live [`AdmittedModelLease`] instances.
    pub active_leases: usize,
    /// Number of distinct pinned resident artifact buffers currently alive.
    pub pinned_buffer_count: usize,
    /// Number of entries currently present in the shared cache (always `0` when
    /// no active shared lease pins them — revoked/failed bindings leave `0`).
    pub shared_cache_entries: usize,
    /// Count of ambient cache or download fallbacks ever attempted (invariant: always `0`).
    pub ambient_fallback_attempts: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct SharedCacheKey {
    store_id: String,
    store_generation: u64,
    artifact_set_digest: String,
}

type SidecarBlobs = Vec<(String, Arc<[u8]>)>;
type LoadedArtifactBundle = (Arc<Weights>, Arc<[u8]>, SidecarBlobs);
type NormalizationResult = ((usize, usize, usize, usize), String);

struct SharedResidentBundle {
    weights: Arc<Weights>,
    tokenizer_bytes: Arc<[u8]>,
    sidecar_bytes: SidecarBlobs,
    total_bytes: u64,
    buffer_count: usize,
    active_users: usize,
}

struct DriverLedger {
    shared_bundles: BTreeMap<SharedCacheKey, SharedResidentBundle>,
    active_leases: usize,
    private_buffer_count: usize,
    private_resident_bytes: u64,
    charged_bytes: u64,
    peak_physical_bytes: u64,
    peak_charged_bytes: u64,
    lease_records: HashMap<u64, ActiveLeaseRecord>,
}

struct ActiveLeaseRecord {
    shared_key: Option<SharedCacheKey>,
    total_bytes: u64,
    buffer_count: usize,
    overlap_charge: OverlapChargePolicy,
    charged_contribution: u64,
}

impl DriverLedger {
    fn new() -> Self {
        Self {
            shared_bundles: BTreeMap::new(),
            active_leases: 0,
            private_buffer_count: 0,
            private_resident_bytes: 0,
            charged_bytes: 0,
            peak_physical_bytes: 0,
            peak_charged_bytes: 0,
            lease_records: HashMap::new(),
        }
    }

    fn physical_resident_bytes(&self) -> u64 {
        let shared: u64 = self.shared_bundles.values().map(|b| b.total_bytes).sum();
        shared.saturating_add(self.private_resident_bytes)
    }

    fn pinned_buffer_count(&self) -> usize {
        let shared: usize = self.shared_bundles.values().map(|b| b.buffer_count).sum();
        shared.saturating_add(self.private_buffer_count)
    }

    fn recompute_charged_bytes(&mut self) {
        let mut total = 0u64;
        let mut shared_counted: BTreeMap<SharedCacheKey, u64> = BTreeMap::new();
        for rec in self.lease_records.values() {
            match (&rec.shared_key, rec.overlap_charge) {
                (Some(key), OverlapChargePolicy::SharedSingleCharge)
                | (Some(key), OverlapChargePolicy::ProportionalSplit) => {
                    shared_counted.entry(key.clone()).or_insert(rec.total_bytes);
                }
                _ => {
                    total = total.saturating_add(rec.total_bytes);
                }
            }
        }
        for bytes in shared_counted.values() {
            total = total.saturating_add(*bytes);
        }
        self.charged_bytes = total;
        let physical = self.physical_resident_bytes();
        if physical > self.peak_physical_bytes {
            self.peak_physical_bytes = physical;
        }
        if self.charged_bytes > self.peak_charged_bytes {
            self.peak_charged_bytes = self.charged_bytes;
        }
    }

    fn snapshot(&self) -> ResidentAccountingSnapshot {
        ResidentAccountingSnapshot {
            physical_resident_bytes: self.physical_resident_bytes(),
            charged_resident_bytes: self.charged_bytes,
            peak_physical_resident_bytes: self.peak_physical_bytes,
            peak_charged_resident_bytes: self.peak_charged_bytes,
            active_leases: self.active_leases,
            pinned_buffer_count: self.pinned_buffer_count(),
            shared_cache_entries: self.shared_bundles.len(),
            ambient_fallback_attempts: 0,
        }
    }
}

/// Request to bind an OCR model artifact set under caller policy.
#[derive(Debug, Clone)]
pub struct BindRequest {
    /// Complete artifact set with pinned SHA-256 digests and normalization route.
    pub artifact_set: ModelArtifactSet,
    /// Private copy vs shared read-only mapping policy.
    pub mapping: MappingPolicy,
    /// Placement policy validated by admission.
    pub placement: PlacementPolicy,
    /// Overlap resident-byte charging policy.
    pub overlap_charge: OverlapChargePolicy,
    /// Explicit memory budget ceiling.
    pub budget: MemoryBudget,
}

/// Output of executing the bound image normalization route and verified model
/// artifact check on a pinned page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NormalizedPageExecution {
    /// Selected model architecture id.
    pub model_id: &'static str,
    /// Image normalization route executed.
    pub normalization_route: ImageNormalizationRoute,
    /// Shape metadata of the normalized pixel tensor(s) `(views, channels, height, width)`.
    pub tensor_shape: (usize, usize, usize, usize),
    /// Exact SHA-256 hex digest over the normalized f32 tensor bytes (little-endian).
    pub normalized_tensor_sha256: String,
    /// Verified `.focrq` weight artifact SHA-256 digest.
    pub weights_sha256: String,
    /// Verified tokenizer artifact SHA-256 digest.
    pub tokenizer_sha256: String,
    /// Number of verified tensors indexed in the `.focrq` directory.
    pub indexed_tensor_count: usize,
    /// Mapping policy used for this execution.
    pub mapping_policy: MappingPolicy,
    /// Whether the weights backing is shared/mapped read-only.
    pub shared_or_mapped_backing: bool,
    /// Underlying read-only buffer address (identical across shared leases).
    pub weights_backing_addr: usize,
    /// Lease-attributed resident bytes during execution.
    pub lease_attributed_bytes: u64,
    /// Global physical resident bytes during execution.
    pub physical_resident_bytes_during_run: u64,
}

/// Driver binding OCR execution to a caller-owned [`SharedModelStore`] and
/// [`AdmissionController`].
pub struct SharedModelStoreDriver {
    store: Arc<dyn SharedModelStore>,
    admission: Arc<dyn AdmissionController>,
    ledger: Arc<Mutex<DriverLedger>>,
    next_lease_id: AtomicU64,
}

impl SharedModelStoreDriver {
    /// Construct a driver backed exclusively by `store` and `admission`.
    #[must_use]
    pub fn new(store: Arc<dyn SharedModelStore>, admission: Arc<dyn AdmissionController>) -> Self {
        Self {
            store,
            admission,
            ledger: Arc::new(Mutex::new(DriverLedger::new())),
            next_lease_id: AtomicU64::new(1),
        }
    }

    /// Inspect current resident bytes, pinned buffer count, and active leases.
    #[must_use]
    pub fn accounting(&self) -> ResidentAccountingSnapshot {
        self.ledger.lock().expect("driver ledger").snapshot()
    }

    /// Evict a shared cache entry immediately (used on admission withdrawal or
    /// tamper detection so no stale cache entry survives).
    fn evict_shared_key(&self, key: &SharedCacheKey) {
        let mut ledger = self.ledger.lock().expect("driver ledger");
        ledger.shared_bundles.remove(key);
        ledger.recompute_charged_bytes();
    }

    /// Bind and verify a complete [`ModelArtifactSet`] under the caller's
    /// admission, mapping, placement, overlap-charging, budget, and cancellation
    /// policies.
    ///
    /// # Errors
    /// Fails closed on cancellation, incomplete/mixed artifact sets, denied or
    /// withdrawn admission, digest mismatch, malformed `.focrq` container, or
    /// budget overflow — leaving zero stale cache entries and zero leaked
    /// pinned buffers.
    pub fn bind(
        &self,
        request: BindRequest,
        cancel: &CancelToken,
    ) -> Result<AdmittedModelLease, SharedStoreError> {
        cancel.checkpoint()?;

        let set = &request.artifact_set;
        validate_artifact_set_contract(set, &self.store.identity())?;

        let total_artifact_bytes = set
            .all_specs()
            .try_fold(0u64, |acc, s| acc.checked_add(s.expected_bytes))
            .ok_or_else(|| {
                SharedStoreError::IncompleteArtifactSet("artifact set byte total overflow".into())
            })?;
        let set_digest = set.set_digest_sha256();

        let admission_req = AdmissionRequest {
            store: set.store.clone(),
            selection: set.selection,
            artifact_set_digest: set_digest.clone(),
            total_artifact_bytes,
            mapping: request.mapping,
            placement: request.placement,
            overlap_charge: request.overlap_charge,
            budget: request.budget,
        };
        let grant = self.admission.admit(&admission_req)?;

        let shared_key = SharedCacheKey {
            store_id: set.store.store_id.clone(),
            store_generation: set.store.generation,
            artifact_set_digest: set_digest,
        };

        cancel.checkpoint()?;

        // Fast path for SharedReadOnly reuse: verify the existing shared bundle
        // is still backed by matching verified store bytes (so tampering or file
        // replacement between leases is NEVER masked by a stale cache entry!).
        let (weights, tokenizer_bytes, sidecar_bytes, reused_shared) =
            if request.mapping == MappingPolicy::SharedReadOnly {
                let maybe_cached = {
                    let ledger = self.ledger.lock().expect("driver ledger");
                    ledger.shared_bundles.get(&shared_key).map(|bundle| {
                        (
                            Arc::clone(&bundle.weights),
                            Arc::clone(&bundle.tokenizer_bytes),
                            bundle.sidecar_bytes.clone(),
                        )
                    })
                };
                if let Some((w, tok, sidecars)) = maybe_cached {
                    // Re-verify live store bytes match pinned digests before reusing
                    // the cached shared backing; if the store changed or tampered,
                    // evict immediately and fail closed.
                    if let Err(err) = self.verify_store_artifacts_unchanged(set, cancel) {
                        self.evict_shared_key(&shared_key);
                        return Err(err);
                    }
                    (w, tok, sidecars, true)
                } else {
                    let loaded = self.load_and_verify_set(set, request.mapping, cancel);
                    match loaded {
                        Ok((w, tok, sidecars)) => (w, tok, sidecars, false),
                        Err(err) => {
                            self.evict_shared_key(&shared_key);
                            return Err(err);
                        }
                    }
                }
            } else {
                let (w, tok, sidecars) = self.load_and_verify_set(set, request.mapping, cancel)?;
                (w, tok, sidecars, false)
            };

        // Re-check cancellation and admission BEFORE committing to the resident
        // ledger or shared cache so a concurrent withdrawal never leaves a stale
        // cache entry or leaked buffer.
        cancel.checkpoint()?;
        if let Err(err) = self.admission.verify_grant_active(&grant) {
            if request.mapping == MappingPolicy::SharedReadOnly {
                self.evict_shared_key(&shared_key);
            }
            return Err(err);
        }

        let buffer_count = 2usize.saturating_add(sidecar_bytes.len());
        let lease_id = self.next_lease_id.fetch_add(1, Ordering::SeqCst);

        let mut ledger = self.ledger.lock().expect("driver ledger");
        let incremental_charge = match (request.mapping, request.overlap_charge) {
            (
                MappingPolicy::SharedReadOnly,
                OverlapChargePolicy::SharedSingleCharge | OverlapChargePolicy::ProportionalSplit,
            ) => {
                if ledger.shared_bundles.contains_key(&shared_key) {
                    0
                } else {
                    total_artifact_bytes
                }
            }
            _ => total_artifact_bytes,
        };
        let projected_charged = ledger.charged_bytes.saturating_add(incremental_charge);
        if projected_charged > grant.budget.max_resident_bytes {
            let current_charged = ledger.charged_bytes;
            return Err(SharedStoreError::BudgetExceeded {
                requested_bytes: incremental_charge,
                charged_bytes: current_charged,
                budget_bytes: grant.budget.max_resident_bytes,
            });
        }

        let registered_shared_key = if request.mapping == MappingPolicy::SharedReadOnly {
            if let Some(existing) = ledger.shared_bundles.get_mut(&shared_key) {
                existing.active_users += 1;
            } else {
                let _ = reused_shared;
                ledger.shared_bundles.insert(
                    shared_key.clone(),
                    SharedResidentBundle {
                        weights: Arc::clone(&weights),
                        tokenizer_bytes: Arc::clone(&tokenizer_bytes),
                        sidecar_bytes: sidecar_bytes.clone(),
                        total_bytes: total_artifact_bytes,
                        buffer_count,
                        active_users: 1,
                    },
                );
            }
            Some(shared_key)
        } else {
            ledger.private_buffer_count = ledger.private_buffer_count.saturating_add(buffer_count);
            ledger.private_resident_bytes = ledger
                .private_resident_bytes
                .saturating_add(total_artifact_bytes);
            None
        };

        ledger.active_leases += 1;
        ledger.lease_records.insert(
            lease_id,
            ActiveLeaseRecord {
                shared_key: registered_shared_key.clone(),
                total_bytes: total_artifact_bytes,
                buffer_count,
                overlap_charge: grant.overlap_charge,
                charged_contribution: incremental_charge,
            },
        );
        ledger.recompute_charged_bytes();
        drop(ledger);

        Ok(AdmittedModelLease {
            lease_id,
            grant,
            artifact_set: request.artifact_set,
            weights,
            tokenizer_bytes,
            sidecar_bytes,
            shared_key: registered_shared_key,
            admission: Arc::clone(&self.admission),
            ledger: Arc::clone(&self.ledger),
        })
    }

    fn verify_store_artifacts_unchanged(
        &self,
        set: &ModelArtifactSet,
        cancel: &CancelToken,
    ) -> Result<(), SharedStoreError> {
        for spec in set.all_specs() {
            cancel.checkpoint()?;
            let handle = self.store.open_read_only(spec)?;
            let observed = hash_handle_and_len(&handle, spec)?;
            verify_digest_and_len(spec, &observed.0, observed.1)?;
        }
        Ok(())
    }

    fn load_and_verify_set(
        &self,
        set: &ModelArtifactSet,
        mapping: MappingPolicy,
        cancel: &CancelToken,
    ) -> Result<LoadedArtifactBundle, SharedStoreError> {
        cancel.checkpoint()?;

        // 1. Load + verify primary weights artifact.
        let weights_handle = self.store.open_read_only(&set.weights)?;
        let weights = Arc::new(load_verified_weights(
            &weights_handle,
            &set.weights,
            set.selection,
            mapping,
        )?);

        cancel.checkpoint()?;

        // 2. Load + verify bound tokenizer artifact.
        let tok_handle = self.store.open_read_only(&set.tokenizer)?;
        let tokenizer_bytes = load_verified_blob(&tok_handle, &set.tokenizer, mapping)?;

        // 3. Load + verify any sidecars.
        let mut sidecars = Vec::with_capacity(set.sidecars.len());
        for spec in &set.sidecars {
            cancel.checkpoint()?;
            let handle = self.store.open_read_only(spec)?;
            let bytes = load_verified_blob(&handle, spec, mapping)?;
            sidecars.push((spec.artifact_id.clone(), bytes));
        }

        Ok((weights, tokenizer_bytes, sidecars))
    }
}

/// RAII lease representing one caller's admitted, verified model mapping.
///
/// Dropping the lease releases its resident accounting; when the last
/// overlapping user of a shared mapping drops (quiescence), the shared resident
/// backing is released immediately and resident bytes return to `0`.
pub struct AdmittedModelLease {
    lease_id: u64,
    grant: AdmissionGrant,
    artifact_set: ModelArtifactSet,
    weights: Arc<Weights>,
    tokenizer_bytes: Arc<[u8]>,
    sidecar_bytes: Vec<(String, Arc<[u8]>)>,
    shared_key: Option<SharedCacheKey>,
    admission: Arc<dyn AdmissionController>,
    ledger: Arc<Mutex<DriverLedger>>,
}

impl AdmittedModelLease {
    /// The active [`AdmissionGrant`] backing this lease.
    #[must_use]
    pub fn grant(&self) -> &AdmissionGrant {
        &self.grant
    }

    /// Bound [`ModelArtifactSet`].
    #[must_use]
    pub fn artifact_set(&self) -> &ModelArtifactSet {
        &self.artifact_set
    }

    /// Borrow the verified `.focrq` [`Weights`] handle.
    #[must_use]
    pub fn weights(&self) -> &Weights {
        &self.weights
    }

    /// Borrow the verified tokenizer artifact bytes.
    #[must_use]
    pub fn tokenizer_bytes(&self) -> &[u8] {
        &self.tokenizer_bytes
    }

    /// Borrow the verified sidecar artifact bytes.
    #[must_use]
    pub fn sidecar_bytes(&self) -> &[(String, Arc<[u8]>)] {
        &self.sidecar_bytes
    }

    /// Bytes currently attributed to this lease under the active
    /// [`OverlapChargePolicy`].
    #[must_use]
    pub fn attributed_bytes(&self) -> u64 {
        let ledger = self.ledger.lock().expect("driver ledger");
        let Some(rec) = ledger.lease_records.get(&self.lease_id) else {
            return 0;
        };
        match (&rec.shared_key, rec.overlap_charge) {
            (Some(key), OverlapChargePolicy::ProportionalSplit) => {
                let users = ledger
                    .shared_bundles
                    .get(key)
                    .map_or(1, |b| b.active_users.max(1)) as u64;
                rec.total_bytes.div_ceil(users)
            }
            (Some(_), OverlapChargePolicy::SharedSingleCharge) => rec.charged_contribution,
            _ => rec.total_bytes,
        }
    }

    /// Execute the bound image normalization route and verified model check on
    /// `page_image`, re-verifying cancellation and live admission before
    /// publishing any result.
    ///
    /// # Errors
    /// Returns [`SharedStoreError::Cancelled`],
    /// [`SharedStoreError::AdmissionWithdrawn`] (evicting any shared cache entry
    /// so no stale cache survives), or [`SharedStoreError::NormalizationFailed`].
    pub fn normalize_and_prepare_page(
        &self,
        page_image: &DynamicImage,
        cancel: &CancelToken,
    ) -> Result<NormalizedPageExecution, SharedStoreError> {
        cancel.checkpoint()?;
        if let Err(err) = self.admission.verify_grant_active(&self.grant) {
            if let Some(key) = &self.shared_key {
                let mut ledger = self.ledger.lock().expect("driver ledger");
                ledger.shared_bundles.remove(key);
                ledger.recompute_charged_bytes();
            }
            return Err(err);
        }

        let (shape, tensor_sha256) = run_bound_normalization(
            self.artifact_set.selection,
            &self.artifact_set.normalization,
            page_image,
        )?;

        cancel.checkpoint()?;
        if let Err(err) = self.admission.verify_grant_active(&self.grant) {
            if let Some(key) = &self.shared_key {
                let mut ledger = self.ledger.lock().expect("driver ledger");
                ledger.shared_bundles.remove(key);
                ledger.recompute_charged_bytes();
            }
            return Err(err);
        }

        let attributed = self.attributed_bytes();
        let physical = self
            .ledger
            .lock()
            .expect("driver ledger")
            .physical_resident_bytes();

        Ok(NormalizedPageExecution {
            model_id: self.artifact_set.selection.arch_id(),
            normalization_route: self.artifact_set.normalization.route,
            tensor_shape: shape,
            normalized_tensor_sha256: tensor_sha256,
            weights_sha256: self.weights.artifact_digest_sha256().to_owned(),
            tokenizer_sha256: sha256_hex(&self.tokenizer_bytes),
            indexed_tensor_count: self.weights.names().count(),
            mapping_policy: self.grant.mapping,
            shared_or_mapped_backing: self.weights.is_shared_or_mapped_backing(),
            weights_backing_addr: self.weights.backing_ptr_addr(),
            lease_attributed_bytes: attributed,
            physical_resident_bytes_during_run: physical,
        })
    }
}

impl Drop for AdmittedModelLease {
    fn drop(&mut self) {
        let mut ledger = self.ledger.lock().expect("driver ledger");
        if let Some(rec) = ledger.lease_records.remove(&self.lease_id) {
            ledger.active_leases = ledger.active_leases.saturating_sub(1);
            if let Some(key) = rec.shared_key {
                let remove_entry = if let Some(bundle) = ledger.shared_bundles.get_mut(&key) {
                    bundle.active_users = bundle.active_users.saturating_sub(1);
                    bundle.active_users == 0
                } else {
                    false
                };
                if remove_entry {
                    ledger.shared_bundles.remove(&key);
                }
            } else {
                ledger.private_buffer_count =
                    ledger.private_buffer_count.saturating_sub(rec.buffer_count);
                ledger.private_resident_bytes = ledger
                    .private_resident_bytes
                    .saturating_sub(rec.total_bytes);
            }
            ledger.recompute_charged_bytes();
        }
    }
}

fn validate_artifact_set_contract(
    set: &ModelArtifactSet,
    store_identity: &ModelStoreIdentity,
) -> Result<(), SharedStoreError> {
    if set.store != *store_identity {
        return Err(SharedStoreError::MixedArtifactSet(format!(
            "artifact set targets store {:?}@{} but driver owns {:?}@{}",
            set.store.store_id,
            set.store.generation,
            store_identity.store_id,
            store_identity.generation
        )));
    }
    if set.store.store_id.trim().is_empty() {
        return Err(SharedStoreError::IncompleteArtifactSet(
            "store_id must be non-empty".into(),
        ));
    }
    let expected_route = set.selection.normalization_route();
    if set.normalization.route != expected_route {
        return Err(SharedStoreError::MixedArtifactSet(format!(
            "model {} requires normalization route {}, got {}",
            set.selection.arch_id(),
            expected_route.as_str(),
            set.normalization.route.as_str()
        )));
    }
    let canonical_norm =
        ImageNormalizationBinding::canonical_for(set.selection, set.normalization.base_size);
    if set.normalization.contract_sha256 != canonical_norm.contract_sha256 {
        return Err(SharedStoreError::MixedArtifactSet(format!(
            "normalization contract digest mismatch for {} (expected {}, got {})",
            set.selection.arch_id(),
            canonical_norm.contract_sha256,
            set.normalization.contract_sha256
        )));
    }
    if set.weights.role != ArtifactRole::Weights {
        return Err(SharedStoreError::IncompleteArtifactSet(
            "primary weights slot must have ArtifactRole::Weights".into(),
        ));
    }
    if set.tokenizer.role != ArtifactRole::Tokenizer {
        return Err(SharedStoreError::IncompleteArtifactSet(
            "tokenizer slot must have ArtifactRole::Tokenizer".into(),
        ));
    }
    for spec in set.all_specs() {
        if spec.artifact_id.trim().is_empty() {
            return Err(SharedStoreError::IncompleteArtifactSet(format!(
                "missing artifact_id for {:?}",
                spec.role
            )));
        }
        if !is_valid_sha256_hex(&spec.expected_sha256) {
            return Err(SharedStoreError::IncompleteArtifactSet(format!(
                "artifact {:?} must provide a 64-hex lowercase SHA-256 digest",
                spec.artifact_id
            )));
        }
        if spec.expected_bytes == 0 {
            return Err(SharedStoreError::IncompleteArtifactSet(format!(
                "artifact {:?} has zero expected_bytes",
                spec.artifact_id
            )));
        }
        if spec.bound_model_id != set.selection.arch_id() {
            return Err(SharedStoreError::MixedArtifactSet(format!(
                "artifact {:?} is bound to model {:?}, not selected model {:?}",
                spec.artifact_id,
                spec.bound_model_id,
                set.selection.arch_id()
            )));
        }
    }
    Ok(())
}

fn load_verified_weights(
    handle: &StoreArtifactHandle,
    spec: &PinnedArtifactSpec,
    selection: OcrModelSelection,
    mapping: MappingPolicy,
) -> Result<Weights, SharedStoreError> {
    let weights = match (handle, mapping) {
        (StoreArtifactHandle::ReadOnlyFile(path), MappingPolicy::SharedReadOnly) => {
            Weights::load_read_only_mapped(path).map_err(|e| {
                SharedStoreError::InvalidArtifactFormat {
                    artifact_id: spec.artifact_id.clone(),
                    reason: e.to_string(),
                }
            })?
        }
        (StoreArtifactHandle::ReadOnlyFile(path), MappingPolicy::PrivateCopy) => {
            let bytes = std::fs::read(path).map_err(|e| SharedStoreError::StoreAccessDenied {
                artifact_id: spec.artifact_id.clone(),
                reason: format!("read-only copy failed: {e}"),
            })?;
            Weights::from_bytes(bytes).map_err(|e| SharedStoreError::InvalidArtifactFormat {
                artifact_id: spec.artifact_id.clone(),
                reason: e.to_string(),
            })?
        }
        (StoreArtifactHandle::SharedBytes(bytes), MappingPolicy::SharedReadOnly) => {
            Weights::from_shared_bytes(Arc::clone(bytes)).map_err(|e| {
                SharedStoreError::InvalidArtifactFormat {
                    artifact_id: spec.artifact_id.clone(),
                    reason: e.to_string(),
                }
            })?
        }
        (StoreArtifactHandle::SharedBytes(bytes), MappingPolicy::PrivateCopy) => {
            Weights::from_bytes(bytes.to_vec()).map_err(|e| {
                SharedStoreError::InvalidArtifactFormat {
                    artifact_id: spec.artifact_id.clone(),
                    reason: e.to_string(),
                }
            })?
        }
    };

    let observed_sha = weights.artifact_digest_sha256();
    verify_digest_and_len(spec, observed_sha, weights.backing_len())?;

    if weights.model_id() != selection.arch_id() {
        return Err(SharedStoreError::MixedArtifactSet(format!(
            "weights artifact {:?} declares model_id {:?}, expected {:?}",
            spec.artifact_id,
            weights.model_id(),
            selection.arch_id()
        )));
    }

    Ok(weights)
}

fn load_verified_blob(
    handle: &StoreArtifactHandle,
    spec: &PinnedArtifactSpec,
    mapping: MappingPolicy,
) -> Result<Arc<[u8]>, SharedStoreError> {
    let bytes: Arc<[u8]> = match (handle, mapping) {
        (StoreArtifactHandle::SharedBytes(buf), MappingPolicy::SharedReadOnly) => Arc::clone(buf),
        (StoreArtifactHandle::SharedBytes(buf), MappingPolicy::PrivateCopy) => {
            Arc::from(buf.to_vec())
        }
        (StoreArtifactHandle::ReadOnlyFile(path), _) => {
            let raw = std::fs::read(path).map_err(|e| SharedStoreError::StoreAccessDenied {
                artifact_id: spec.artifact_id.clone(),
                reason: format!("read-only read failed: {e}"),
            })?;
            Arc::from(raw)
        }
    };
    let observed_sha = sha256_hex(&bytes);
    verify_digest_and_len(spec, &observed_sha, bytes.len() as u64)?;
    Ok(bytes)
}

fn hash_handle_and_len(
    handle: &StoreArtifactHandle,
    spec: &PinnedArtifactSpec,
) -> Result<(String, u64), SharedStoreError> {
    match handle {
        StoreArtifactHandle::SharedBytes(buf) => Ok((sha256_hex(buf), buf.len() as u64)),
        StoreArtifactHandle::ReadOnlyFile(path) => {
            let raw = std::fs::read(path).map_err(|e| SharedStoreError::StoreAccessDenied {
                artifact_id: spec.artifact_id.clone(),
                reason: format!("verification read failed: {e}"),
            })?;
            Ok((sha256_hex(&raw), raw.len() as u64))
        }
    }
}

fn verify_digest_and_len(
    spec: &PinnedArtifactSpec,
    observed_sha: &str,
    observed_len: u64,
) -> Result<(), SharedStoreError> {
    if observed_len != spec.expected_bytes {
        return Err(SharedStoreError::DigestMismatch {
            artifact_id: spec.artifact_id.clone(),
            expected: format!("{} ({} bytes)", spec.expected_sha256, spec.expected_bytes),
            observed: format!("{observed_sha} ({observed_len} bytes)"),
        });
    }
    if observed_sha != spec.expected_sha256 {
        return Err(SharedStoreError::DigestMismatch {
            artifact_id: spec.artifact_id.clone(),
            expected: spec.expected_sha256.clone(),
            observed: observed_sha.to_owned(),
        });
    }
    Ok(())
}

fn run_bound_normalization(
    selection: OcrModelSelection,
    binding: &ImageNormalizationBinding,
    img: &DynamicImage,
) -> Result<NormalizationResult, SharedStoreError> {
    match selection {
        OcrModelSelection::UnlimitedOcr { v2 } => {
            let side = binding.base_size.unwrap_or(preprocess::BASE_SIZE);
            let profile = if v2 {
                PreprocessProfile::V2
            } else {
                PreprocessProfile::V1
            };
            let pre = preprocess::preprocess_dynamic(
                img.clone(),
                PreprocessMode::Base { base_size: side },
                profile,
            )
            .map_err(|e| SharedStoreError::NormalizationFailed(e.to_string()))?;
            let digest = sha256_f32_slice(&pre.global.pixels.data);
            Ok(((1, pre.global.pixels.rows, side, side), digest))
        }
        OcrModelSelection::GotOcr2 => {
            let mat = preprocess::got_view_tensor(img);
            let side = isqrt_exact(mat.cols);
            Ok(((1, mat.rows, side, side), sha256_f32_slice(&mat.data)))
        }
        OcrModelSelection::SmolVlm2 => {
            let pre = preprocess::preprocess_smolvlm2(img)
                .map_err(|e| SharedStoreError::NormalizationFailed(e.to_string()))?;
            Ok(((pre.n_frames, 3, 512, 512), sha256_f32_slice(&pre.frames)))
        }
        OcrModelSelection::OneChart => {
            let mat = preprocess::onechart_view_tensor(img);
            let side = isqrt_exact(mat.cols);
            Ok(((1, mat.rows, side, side), sha256_f32_slice(&mat.data)))
        }
        OcrModelSelection::TrOmr => {
            let (pixels, width) = preprocess::tromr_staff_tensor(img)
                .map_err(|e| SharedStoreError::NormalizationFailed(e.to_string()))?;
            let height = pixels.len().checked_div(width).unwrap_or(0);
            Ok(((1, 1, height, width), sha256_f32_slice(&pixels)))
        }
        OcrModelSelection::TrOcr => {
            let side = crate::native_engine::trocr::DEFAULT_IMG_SIZE;
            let pixels = crate::native_engine::trocr::preprocess_image(img, side)
                .map_err(|e| SharedStoreError::NormalizationFailed(e.to_string()))?;
            Ok(((1, 3, side, side), sha256_f32_slice(&pixels)))
        }
        OcrModelSelection::Pix2Tex => {
            let prep = crate::native_engine::pix2tex::preprocess_image(
                img,
                crate::native_engine::pix2tex::DEFAULT_MAX_H,
                crate::native_engine::pix2tex::DEFAULT_MAX_W,
                crate::native_engine::pix2tex::DEFAULT_PATCH_SIZE,
            )
            .map_err(|e| SharedStoreError::NormalizationFailed(e.to_string()))?;
            Ok((
                (1, 1, prep.height, prep.width),
                sha256_f32_slice(&prep.pixels),
            ))
        }
    }
}

fn isqrt_exact(n: usize) -> usize {
    (n as f64).sqrt().round() as usize
}

/// Compute lowercase hex SHA-256 of arbitrary bytes.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    hex_lower(&Sha256::digest(bytes))
}

fn sha256_f32_slice(values: &[f32]) -> String {
    let mut h = Sha256::new();
    for &v in values {
        h.update(v.to_le_bytes());
    }
    hex_lower(&h.finalize())
}

fn hex_lower(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Build a structurally valid minimal `.focrq` container bound to `selection`
/// (with valid magic, format version 2, registered `model_id`, exact registered
/// license notice, and one `f32` tensor payload).
///
/// Useful for deterministic consumer fixtures and admission/tamper tests without
/// requiring multi-gigabyte external downloads.
#[must_use]
pub fn build_minimal_focrq_fixture(
    selection: OcrModelSelection,
    tensor_name: &str,
    payload_f32: &[f32],
) -> Vec<u8> {
    let arch = selection.arch();
    let payload: Vec<u8> = payload_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
    let source_sha = sha256_hex(&payload);
    let header_json = serde_json::json!({
        "model_id": arch.id(),
        "license_notice": arch.license_notice(),
        "source_sha256": source_sha,
        "arch_target": 0u8,
        "tensors": {
            tensor_name: {
                "dtype": "F32",
                "shape": [1usize, payload_f32.len()],
                "byte_offset": 0u64,
                "byte_len": payload.len() as u64,
            }
        }
    })
    .to_string();
    let header_bytes = header_json.as_bytes();

    let mut out = Vec::with_capacity(6 + 4 + 1 + 32 + 8 + header_bytes.len() + payload.len());
    out.extend_from_slice(b"FOCRQ\0");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.push(0u8);
    let src_digest = Sha256::digest(&payload);
    out.extend_from_slice(&src_digest);
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(header_bytes);
    out.extend_from_slice(&payload);
    out
}
