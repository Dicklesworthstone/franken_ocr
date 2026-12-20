//! Versioned immutable G4 OCR encoder-state and attention-page interface for
//! FrankenOS UCR-38 (`AGT.19` / `bd-fos-ucr-38-dbl`).
//!
//! This module qualifies immutable vision-encoder feature sharing across page
//! and batch boundaries without altering a single output bit or leaking
//! caller-private recognition continuations:
//!
//! * **Typed prefix keys** ([`EncoderPrefixKey`]) bind the exact normalized
//!   image tensor SHA-256, logical page/tile identity ([`PageIdentity`]),
//!   preprocessing revision ([`PreprocessingRevision`]), model identity
//!   ([`ModelKey`]), mask digest ([`MaskSpec`]), sharing authority and
//!   generation ([`SharingAuthorityKey`]), and numeric route
//!   ([`NumericRouteKey`]). Changing any field forces a cache miss.
//! * **Real G4 encoder pipeline** ([`G4VisionEncoder`]) drives the crate's
//!   production [`vision_sam::forward_with`] /
//!   [`vision_sam::forward_with_batched`], [`vision_clip::forward_with`] /
//!   [`vision_clip::forward_with_batched`], and [`vision_bridge::concat_hybrid`]
//!   + [`vision_bridge::project`] with batch- and page-invariant reductions.
//! * **Immutable attention-page storage** ([`ImmutableEncoderState`],
//!   [`AttentionPage`]) stores shared features strictly as read-only
//!   `Arc<[f32]>` slices across fixed-capacity physical pages. Moving a logical
//!   tile across a physical page boundary or changing batch neighbors yields
//!   bit-exact identical encoder bytes (`f32::to_bits()`).
//! * **Explicit allocation accounting and completion fences**
//!   ([`EncoderStatePool`], [`EncoderStateLease`], [`CompletionFenceId`],
//!   [`EncoderPoolTraceEvent`]) enforce a hard separation between **logical
//!   release** (lease drop / reset) and **physical reclamation / reuse** (which
//!   is permitted only after all readers quiesce and the completion fence has
//!   retired).
//! * **Private recognition continuations** ([`PrivateRecognitionSession`],
//!   [`PrivateContinuationConfig`]) remain strictly caller-private and never
//!   mutate or attach to shared encoder state.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use image::DynamicImage;
use sha2::{Digest, Sha256};

use crate::error::FocrError;
use crate::native_engine::tensor::Mat;
use crate::native_engine::vision_bridge::{self, CLIP_WIDTH, PROJ_IN, PROJ_OUT, SAM_WIDTH};
use crate::native_engine::vision_clip::{
    self, ClipBlockWeights, ClipConfig, ClipWeights, LayerNormParams, LinearParams,
};
use crate::native_engine::vision_sam::{
    self, AttnP, BlockP, Conv, EMBED_DIM, GLOBAL_BLOCKS, HEAD_DIM, LayerNormP, Linear, MLP_HIDDEN,
    NECK_CH, NET2_CH, OUT_CH, PATCH, SamWeights, WINDOW,
};
use crate::preprocess::{self, PreprocessMode, PreprocessProfile};
use crate::shared_store::{
    CancelToken, ImageNormalizationBinding, ImageNormalizationRoute, OcrModelSelection, sha256_hex,
};

/// Version of the immutable encoder-state contract (`EncoderPrefixKey` +
/// `ImmutableEncoderState`).
pub const ENCODER_STATE_CONTRACT_VERSION: u32 = 1;

/// Version of the physical attention-page layout schema (`AttentionPage`).
pub const ATTENTION_PAGE_SCHEMA_VERSION: u32 = 1;

/// Canonical fixed numeric route identifier for the qualified G4 SAM + CLIP +
/// vision-bridge fp32 encoder.
pub const G4_NUMERIC_ROUTE_SAM_CLIP_BRIDGE_F32: &str =
    "g4.sam-clip-bridge.f32.batch-page-invariant.v1";

/// Stable profile tag for [`PreprocessProfile`] included in
/// [`PreprocessingRevision`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PreprocessProfileTag {
    /// Unlimited-OCR v1 preprocessing rules.
    V1,
    /// Unlimited-OCR v2 preprocessing rules (PIL-exact bicubic).
    V2,
}

impl PreprocessProfileTag {
    /// Convert from [`PreprocessProfile`].
    #[must_use]
    pub const fn from_profile(profile: PreprocessProfile) -> Self {
        match profile {
            PreprocessProfile::V1 => Self::V1,
            PreprocessProfile::V2 => Self::V2,
        }
    }

    /// Stable wire string used in key digests.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::V1 => "v1",
            Self::V2 => "v2",
        }
    }
}

/// Logical document/page/tile identity independent of physical attention-page
/// placement or batch slot index.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PageIdentity {
    /// Caller-assigned logical document identifier.
    pub document_id: String,
    /// Zero-based logical page index within the document.
    pub page_index: u32,
    /// Zero-based logical tile identifier within the page.
    pub logical_tile_id: u32,
}

/// Explicit preprocessing revision bound into [`ExactImageInputKey`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PreprocessingRevision {
    /// Model-bound image normalization route.
    pub route: ImageNormalizationRoute,
    /// Preprocessing profile (v1 vs v2).
    pub profile: PreprocessProfileTag,
    /// Canonical mode descriptor (e.g. `"base:240"` or `"gundam:1024x640"`).
    pub mode_tag: String,
    /// Effective square edge size in pixels.
    pub base_size: usize,
    /// Explicit caller/pipeline preprocessing revision string.
    pub revision: String,
    /// SHA-256 of the bound [`ImageNormalizationBinding`] contract.
    pub normalization_contract_sha256: String,
}

/// Explicit spatial or token mask bound into [`ExactImageInputKey`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MaskSpec {
    /// Mask width in logical units.
    pub width: usize,
    /// Mask height in logical units.
    pub height: usize,
    /// Canonical row-major mask bytes (`0` = masked out, non-zero = active).
    pub bytes: Vec<u8>,
}

impl MaskSpec {
    /// Construct an all-active (unmasked) mask for `(width, height)`.
    #[must_use]
    pub fn unmasked(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            bytes: vec![1u8; width.saturating_mul(height)],
        }
    }

    /// Compute the deterministic domain-separated SHA-256 digest of this mask.
    #[must_use]
    pub fn digest_sha256(&self) -> String {
        let mut h = Sha256::new();
        h.update(b"focr.ucr38.mask.v1\0");
        h.update((self.width as u64).to_le_bytes());
        h.update((self.height as u64).to_le_bytes());
        h.update((self.bytes.len() as u64).to_le_bytes());
        h.update(&self.bytes);
        hex_lower(&h.finalize())
    }
}

/// Exact normalized image + page + preprocessing + mask identity.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExactImageInputKey {
    /// SHA-256 over exact IEEE-754 little-endian bits and shape of the
    /// normalized `[3, H*W]` input tensor.
    pub normalized_image_sha256: String,
    /// Channel count (3 for RGB).
    pub channels: usize,
    /// Normalized image height in pixels.
    pub height: usize,
    /// Normalized image width in pixels.
    pub width: usize,
    /// Logical page and tile identity.
    pub page_identity: PageIdentity,
    /// Explicit preprocessing revision.
    pub preprocessing_revision: PreprocessingRevision,
    /// Deterministic SHA-256 digest of the active [`MaskSpec`].
    pub mask_digest_sha256: String,
}

impl ExactImageInputKey {
    /// Build an exact input key from a normalized `[3, H*W]` tensor.
    ///
    /// # Errors
    /// Returns [`EncoderStateError::InvalidInput`] if tensor dimensions do not
    /// match `(3, height * width)` or if the mask byte length mismatches
    /// `mask.width * mask.height`.
    pub fn from_normalized_mat(
        normalized: &Mat,
        height: usize,
        width: usize,
        page_identity: PageIdentity,
        preprocessing_revision: PreprocessingRevision,
        mask: &MaskSpec,
    ) -> Result<Self, EncoderStateError> {
        let expected_cols = height.checked_mul(width).ok_or_else(|| {
            EncoderStateError::InvalidInput("normalized image dimensions overflowed usize".into())
        })?;
        let expected_len = 3usize.checked_mul(expected_cols).ok_or_else(|| {
            EncoderStateError::InvalidInput("normalized image tensor length overflowed".into())
        })?;
        if normalized.rows != 3
            || normalized.cols != expected_cols
            || normalized.data.len() != expected_len
        {
            return Err(EncoderStateError::InvalidInput(format!(
                "normalized tensor shape [{}, {}] (len {}) does not match [3, {}*{}]",
                normalized.rows,
                normalized.cols,
                normalized.data.len(),
                height,
                width
            )));
        }
        let expected_mask_len = mask.width.checked_mul(mask.height).ok_or_else(|| {
            EncoderStateError::InvalidInput("mask dimensions overflowed usize".into())
        })?;
        if mask.bytes.len() != expected_mask_len {
            return Err(EncoderStateError::InvalidInput(format!(
                "mask byte len {} != {}*{}",
                mask.bytes.len(),
                mask.width,
                mask.height
            )));
        }
        Ok(Self {
            normalized_image_sha256: hash_mat_bits_le(normalized, height, width),
            channels: 3,
            height,
            width,
            page_identity,
            preprocessing_revision,
            mask_digest_sha256: mask.digest_sha256(),
        })
    }
}

/// Model identity bound into [`EncoderPrefixKey`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ModelKey {
    /// Implemented OCR model selection.
    pub selection: OcrModelSelection,
    /// Pinned SHA-256 digest of the encoder weights.
    pub weights_sha256: String,
    /// Model architecture revision tag.
    pub architecture_revision: String,
}

/// Sharing authority and monotonic generation bound into [`EncoderPrefixKey`].
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SharingAuthorityKey {
    /// Caller/tenant isolation authority domain.
    pub sharing_authority: String,
    /// Monotonic authority epoch; bumping invalidates reuse of prior states.
    pub generation: u64,
}

impl SharingAuthorityKey {
    /// Return a redacted authority label safe for public qualification logs.
    #[must_use]
    pub fn redacted_label(&self) -> String {
        let digest = sha256_hex(self.sharing_authority.as_bytes());
        format!("redacted:auth#{}@gen{}", &digest[..12], self.generation)
    }
}

impl fmt::Debug for SharingAuthorityKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharingAuthorityKey")
            .field("sharing_authority", &self.redacted_label())
            .field("generation", &self.generation)
            .finish()
    }
}

/// Fixed numeric reduction contract required for bit-exact sharing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ReductionContract {
    /// Fixed row-major per-token, per-head fp32 reductions invariant to batch
    /// neighbors and physical page boundaries.
    BatchAndPageInvariantF32,
}

impl ReductionContract {
    /// Stable wire tag included in prefix digests.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BatchAndPageInvariantF32 => "batch-and-page-invariant-f32",
        }
    }
}

/// Numeric route bound into [`EncoderPrefixKey`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NumericRouteKey {
    /// Stable route identifier (e.g. [`G4_NUMERIC_ROUTE_SAM_CLIP_BRIDGE_F32`]).
    pub route_id: String,
    /// Fixed reduction contract.
    pub reduction_contract: ReductionContract,
    /// Explicit quantization / precision tag (e.g. `"f32-exact"`).
    pub quantization_tag: String,
}

impl NumericRouteKey {
    /// Canonical G4 fp32 SAM + CLIP + bridge route.
    #[must_use]
    pub fn g4_sam_clip_bridge_f32() -> Self {
        Self {
            route_id: G4_NUMERIC_ROUTE_SAM_CLIP_BRIDGE_F32.to_owned(),
            reduction_contract: ReductionContract::BatchAndPageInvariantF32,
            quantization_tag: "f32-exact".to_owned(),
        }
    }
}

/// Versioned typed prefix key governing immutable encoder-state sharing.
///
/// Every field participates in equality, hashing, and [`Self::prefix_digest_sha256`].
/// Physical attention-page IDs, physical slot offsets, batch positions, and
/// batch neighbor identities are intentionally excluded so identical logical
/// work shares safely across page and batch boundaries.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EncoderPrefixKey {
    /// Contract version (must match [`ENCODER_STATE_CONTRACT_VERSION`]).
    pub contract_version: u32,
    /// Exact normalized image, page/tile, preprocessing revision, and mask key.
    pub input: ExactImageInputKey,
    /// Pinned OCR model and weights key.
    pub model: ModelKey,
    /// Sharing authority and monotonic generation key.
    pub authority: SharingAuthorityKey,
    /// Fixed numeric route and reduction contract.
    pub numeric_route: NumericRouteKey,
}

impl EncoderPrefixKey {
    /// Validate that all typed fields are populated and contract-compatible.
    ///
    /// # Errors
    /// Returns [`EncoderStateError::UnsupportedContractVersion`] or
    /// [`EncoderStateError::InvalidPrefixKey`].
    pub fn validate(&self) -> Result<(), EncoderStateError> {
        if self.contract_version != ENCODER_STATE_CONTRACT_VERSION {
            return Err(EncoderStateError::UnsupportedContractVersion {
                requested: self.contract_version,
                supported: ENCODER_STATE_CONTRACT_VERSION,
            });
        }
        if !is_sha256_hex(&self.input.normalized_image_sha256) {
            return Err(EncoderStateError::InvalidPrefixKey(
                "normalized_image_sha256 must be 64 lowercase hex characters".into(),
            ));
        }
        if !is_sha256_hex(&self.input.mask_digest_sha256) {
            return Err(EncoderStateError::InvalidPrefixKey(
                "mask_digest_sha256 must be 64 lowercase hex characters".into(),
            ));
        }
        if !is_sha256_hex(
            &self
                .input
                .preprocessing_revision
                .normalization_contract_sha256,
        ) {
            return Err(EncoderStateError::InvalidPrefixKey(
                "normalization_contract_sha256 must be 64 lowercase hex characters".into(),
            ));
        }
        if !is_sha256_hex(&self.model.weights_sha256) {
            return Err(EncoderStateError::InvalidPrefixKey(
                "model.weights_sha256 must be 64 lowercase hex characters".into(),
            ));
        }
        if self.input.page_identity.document_id.trim().is_empty() {
            return Err(EncoderStateError::InvalidPrefixKey(
                "page_identity.document_id must not be empty".into(),
            ));
        }
        if self.input.preprocessing_revision.revision.trim().is_empty() {
            return Err(EncoderStateError::InvalidPrefixKey(
                "preprocessing_revision.revision must not be empty".into(),
            ));
        }
        if self.authority.sharing_authority.trim().is_empty() {
            return Err(EncoderStateError::InvalidPrefixKey(
                "authority.sharing_authority must not be empty".into(),
            ));
        }
        if self.authority.generation == 0 {
            return Err(EncoderStateError::InvalidPrefixKey(
                "authority.generation must be >= 1".into(),
            ));
        }
        if self.numeric_route.route_id.trim().is_empty() {
            return Err(EncoderStateError::InvalidPrefixKey(
                "numeric_route.route_id must not be empty".into(),
            ));
        }
        Ok(())
    }

    /// Canonical SHA-256 digest covering all typed prefix key fields.
    #[must_use]
    pub fn prefix_digest_sha256(&self) -> String {
        let mut h = Sha256::new();
        h.update(b"focr.ucr38.prefix_key.v1\0");
        h.update(self.contract_version.to_le_bytes());
        update_len_str(&mut h, &self.input.normalized_image_sha256);
        h.update((self.input.channels as u64).to_le_bytes());
        h.update((self.input.height as u64).to_le_bytes());
        h.update((self.input.width as u64).to_le_bytes());
        update_len_str(&mut h, &self.input.page_identity.document_id);
        h.update(self.input.page_identity.page_index.to_le_bytes());
        h.update(self.input.page_identity.logical_tile_id.to_le_bytes());
        update_len_str(&mut h, self.input.preprocessing_revision.route.as_str());
        update_len_str(&mut h, self.input.preprocessing_revision.profile.as_str());
        update_len_str(&mut h, &self.input.preprocessing_revision.mode_tag);
        h.update((self.input.preprocessing_revision.base_size as u64).to_le_bytes());
        update_len_str(&mut h, &self.input.preprocessing_revision.revision);
        update_len_str(
            &mut h,
            &self
                .input
                .preprocessing_revision
                .normalization_contract_sha256,
        );
        update_len_str(&mut h, &self.input.mask_digest_sha256);
        update_len_str(&mut h, self.model.selection.arch_id());
        update_len_str(&mut h, &self.model.weights_sha256);
        update_len_str(&mut h, &self.model.architecture_revision);
        update_len_str(&mut h, &self.authority.sharing_authority);
        h.update(self.authority.generation.to_le_bytes());
        update_len_str(&mut h, &self.numeric_route.route_id);
        update_len_str(&mut h, self.numeric_route.reduction_contract.as_str());
        update_len_str(&mut h, &self.numeric_route.quantization_tag);
        hex_lower(&h.finalize())
    }

    /// Digest of `(normalized_image, page_identity, model)` alone, used solely
    /// for diagnostic tracing when a miss is caused by an authority,
    /// generation, route, preprocessing-revision, or mask mismatch.
    #[must_use]
    pub fn content_and_model_digest_sha256(&self) -> String {
        let mut h = Sha256::new();
        h.update(b"focr.ucr38.content_model.v1\0");
        update_len_str(&mut h, &self.input.normalized_image_sha256);
        update_len_str(&mut h, &self.input.page_identity.document_id);
        h.update(self.input.page_identity.page_index.to_le_bytes());
        h.update(self.input.page_identity.logical_tile_id.to_le_bytes());
        update_len_str(&mut h, self.model.selection.arch_id());
        update_len_str(&mut h, &self.model.weights_sha256);
        hex_lower(&h.finalize())
    }
}

/// Explicit errors surfaced by the immutable encoder-state interface.
#[derive(Debug, thiserror::Error)]
pub enum EncoderStateError {
    /// Unsupported version requested in [`EncoderPrefixKey`].
    #[error("unsupported encoder-state contract version {requested} (supported: {supported})")]
    UnsupportedContractVersion {
        /// Requested contract version.
        requested: u32,
        /// Supported contract version.
        supported: u32,
    },
    /// Malformed or incomplete typed prefix key.
    #[error("invalid encoder prefix key: {0}")]
    InvalidPrefixKey(String),
    /// Malformed image, tensor, mask, or placement input.
    #[error("invalid encoder-state input: {0}")]
    InvalidInput(String),
    /// Allocation budget exceeded; failed closed without corrupting live pages.
    #[error(
        "encoder-state pool budget exceeded: live={live_bytes} + needed={needed_bytes} > max={max_bytes}"
    )]
    BudgetExceeded {
        /// Currently live bytes across allocated physical pages.
        live_bytes: u64,
        /// Bytes needed for the requested physical pages.
        needed_bytes: u64,
        /// Pool configured maximum live bytes.
        max_bytes: u64,
    },
    /// Cooperative cancellation fired before completion fence publish.
    #[error("encoder computation cancelled before completion fence publish")]
    Cancelled,
    /// Underlying OCR engine error from preprocessing or vision forward.
    #[error("vision encoder failed: {0}")]
    Encoder(#[from] FocrError),
    /// Unknown or already-retired completion fence.
    #[error("unknown completion fence {0:?}")]
    UnknownFence(CompletionFenceId),
}

/// Normalize an image through the crate's real [`preprocess::preprocess_dynamic`]
/// front end and construct its matching [`PreprocessingRevision`].
///
/// # Errors
/// Propagates preprocessing validation errors from [`preprocess::preprocess_dynamic`].
pub fn normalize_image_for_g4(
    img: &DynamicImage,
    mode: PreprocessMode,
    profile: PreprocessProfile,
    selection: OcrModelSelection,
    revision: &str,
) -> Result<(Mat, usize, usize, PreprocessingRevision), EncoderStateError> {
    let pre = preprocess::preprocess_dynamic(img.clone(), mode, profile)?;
    let base_size = mode.base_size();
    let binding = ImageNormalizationBinding::canonical_for(selection, Some(base_size));
    let mode_tag = match mode {
        PreprocessMode::Base { base_size } => format!("base:{base_size}"),
        PreprocessMode::Gundam {
            base_size,
            tile_size,
        } => format!("gundam:{base_size}x{tile_size}"),
    };
    let rev = PreprocessingRevision {
        route: binding.route,
        profile: PreprocessProfileTag::from_profile(profile),
        mode_tag,
        base_size,
        revision: revision.to_owned(),
        normalization_contract_sha256: binding.contract_sha256,
    };
    Ok((pre.global.pixels, base_size, base_size, rev))
}

/// Raw immutable output of a G4 vision encoder run (`SAM -> CLIP -> bridge`).
#[derive(Debug, Clone)]
pub struct EncodedVisionFeatures {
    /// Projected hybrid vision tokens `[token_count, PROJ_OUT]`.
    pub projected: Mat,
    /// SHA-256 of SAM `x3` output (`f32::to_bits().to_le_bytes()`).
    pub sam_bytes_sha256: String,
    /// SHA-256 of CLIP output (`f32::to_bits().to_le_bytes()`).
    pub clip_bytes_sha256: String,
    /// SHA-256 of final projected vision tokens (`f32::to_bits().to_le_bytes()`).
    pub encoder_bytes_sha256: String,
}

/// Real production G4 vision encoder (`vision_sam` -> `vision_clip` ->
/// `vision_bridge`) exposing both isolated and batched execution paths with
/// bit-exact per-view invariance.
#[derive(Debug, Clone)]
pub struct G4VisionEncoder {
    /// SAM ViT-B vision tower parameters.
    pub sam: SamWeights,
    /// CLIP vision tower config (`hidden_size == 1024`).
    pub clip_cfg: ClipConfig,
    /// CLIP vision tower parameters.
    pub clip: ClipWeights,
    /// Vision-bridge linear projector weight `[PROJ_OUT=1280, PROJ_IN=2048]`.
    pub projector_weight: Mat,
    /// Vision-bridge linear projector bias `[PROJ_OUT=1280]`.
    pub projector_bias: Vec<f32>,
    /// Deterministic SHA-256 digest of all weights in this encoder bundle.
    pub weights_sha256: String,
    /// Architecture revision string bound into [`ModelKey`].
    pub architecture_revision: String,
}

impl G4VisionEncoder {
    /// Build a [`G4VisionEncoder`] from validated production tower parameters.
    ///
    /// # Errors
    /// Returns [`EncoderStateError::InvalidInput`] on shape mismatches.
    pub fn new(
        sam: SamWeights,
        clip_cfg: ClipConfig,
        clip: ClipWeights,
        projector_weight: Mat,
        projector_bias: Vec<f32>,
        architecture_revision: impl Into<String>,
    ) -> Result<Self, EncoderStateError> {
        if sam.net3.out_ch != SAM_WIDTH {
            return Err(EncoderStateError::InvalidInput(format!(
                "sam net3 out_ch {} != expected {SAM_WIDTH}",
                sam.net3.out_ch
            )));
        }
        if clip_cfg.hidden_size != CLIP_WIDTH {
            return Err(EncoderStateError::InvalidInput(format!(
                "clip hidden_size {} != expected {CLIP_WIDTH}",
                clip_cfg.hidden_size
            )));
        }
        if projector_weight.rows != PROJ_OUT || projector_weight.cols != PROJ_IN {
            return Err(EncoderStateError::InvalidInput(format!(
                "projector weight shape [{}, {}] != [{PROJ_OUT}, {PROJ_IN}]",
                projector_weight.rows, projector_weight.cols
            )));
        }
        if projector_bias.len() != PROJ_OUT {
            return Err(EncoderStateError::InvalidInput(format!(
                "projector bias len {} != {PROJ_OUT}",
                projector_bias.len()
            )));
        }
        let weights_sha256 =
            hash_encoder_weights(&sam, &clip_cfg, &clip, &projector_weight, &projector_bias);
        Ok(Self {
            sam,
            clip_cfg,
            clip,
            projector_weight,
            projector_bias,
            weights_sha256,
            architecture_revision: architecture_revision.into(),
        })
    }

    /// Construct a deterministic, non-trivial, full-width (`EMBED_DIM=768`,
    /// `OUT_CH=1024`, `PROJ_IN=2048`, `PROJ_OUT=1280`) G4 encoder fixture for
    /// reproducible offline qualification without requiring multi-GB weight
    /// downloads.
    ///
    /// `sam_blocks` must be `>= 2` so both windowed (`WINDOW=14`) and global
    /// (`window=0`) attention blocks execute; `clip_layers` must be `>= 1`.
    ///
    /// # Errors
    /// Returns [`EncoderStateError::InvalidInput`] if geometry arguments are
    /// zero or invalid.
    pub fn deterministic_qualification_fixture(
        grid_h: usize,
        grid_w: usize,
        sam_blocks: usize,
        clip_layers: usize,
    ) -> Result<Self, EncoderStateError> {
        if grid_h == 0 || grid_w == 0 || sam_blocks < 2 || clip_layers == 0 {
            return Err(EncoderStateError::InvalidInput(
                "qualification fixture requires grid_h>0, grid_w>0, sam_blocks>=2, clip_layers>=1"
                    .into(),
            ));
        }

        let dim = EMBED_DIM;
        let hd = HEAD_DIM;
        let blocks: Vec<BlockP> = (0..sam_blocks)
            .map(|i| {
                // Ensure at least one windowed block (index 0) and one global
                // block (last block, or any standard GLOBAL_BLOCKS index).
                let is_global = i + 1 == sam_blocks || GLOBAL_BLOCKS.contains(&i);
                let window = if is_global { 0 } else { WINDOW };
                let size_h = if window == 0 { grid_h } else { window };
                let size_w = if window == 0 { grid_w } else { window };
                let rel_rows_h = 2 * size_h - 1;
                let rel_rows_w = 2 * size_w - 1;
                let salt = 100 + i * 17;
                Ok(BlockP {
                    norm1: det_ln(dim, salt),
                    attn: AttnP {
                        qkv: det_sam_linear(3 * dim, dim, salt + 1)?,
                        proj: det_sam_linear(dim, dim, salt + 2)?,
                        rel_pos_h: (0..rel_rows_h * hd)
                            .map(|j| det_f32(j, salt + 3) * 0.1)
                            .collect(),
                        rel_pos_w: (0..rel_rows_w * hd)
                            .map(|j| det_f32(j, salt + 4) * 0.1)
                            .collect(),
                        size_h,
                        size_w,
                    },
                    norm2: det_ln(dim, salt + 5),
                    lin1: det_sam_linear(MLP_HIDDEN, dim, salt + 6)?,
                    lin2: det_sam_linear(dim, MLP_HIDDEN, salt + 7)?,
                    window,
                })
            })
            .collect::<Result<Vec<_>, EncoderStateError>>()?;

        let sam = SamWeights {
            patch_embed: det_conv(EMBED_DIM, 3, PATCH, PATCH, true, 11),
            pos_embed: (0..grid_h * grid_w * EMBED_DIM)
                .map(|i| det_f32(i, 13) * 0.1)
                .collect(),
            pos_grid_h: grid_h,
            pos_grid_w: grid_w,
            blocks,
            neck_conv1: det_conv(NECK_CH, EMBED_DIM, 1, 1, false, 21),
            neck_ln1: det_ln(NECK_CH, 23),
            neck_conv2: det_conv(NECK_CH, NECK_CH, 3, 3, false, 25),
            neck_ln2: det_ln(NECK_CH, 27),
            net2: det_conv(NET2_CH, NECK_CH, 3, 3, false, 29),
            net3: det_conv(OUT_CH, NET2_CH, 3, 3, false, 31),
        };

        let gh2 = grid_h.div_ceil(2);
        let gw2 = grid_w.div_ceil(2);
        let gh3 = gh2.div_ceil(2);
        let gw3 = gw2.div_ceil(2);
        let num_patches = gh3 * gw3;
        let num_positions = num_patches + 1;

        let clip_cfg = ClipConfig {
            num_layers: clip_layers,
            hidden_size: CLIP_WIDTH,
            num_heads: 16,
            ffn_hidden_size: 2048,
            patch_size: 14,
            layernorm_eps: 1e-5,
            pre_layernorm_eps: 1e-5,
        };
        let clip_blocks: Vec<ClipBlockWeights> = (0..clip_layers)
            .map(|l| {
                let salt = 500 + l * 19;
                Ok(ClipBlockWeights {
                    layer_norm1: det_clip_ln(clip_cfg.hidden_size, salt),
                    qkv_proj: det_clip_linear(
                        3 * clip_cfg.hidden_size,
                        clip_cfg.hidden_size,
                        salt + 1,
                    )?,
                    out_proj: det_clip_linear(
                        clip_cfg.hidden_size,
                        clip_cfg.hidden_size,
                        salt + 2,
                    )?,
                    layer_norm2: det_clip_ln(clip_cfg.hidden_size, salt + 3),
                    fc1: det_clip_linear(clip_cfg.ffn_hidden_size, clip_cfg.hidden_size, salt + 4)?,
                    fc2: det_clip_linear(clip_cfg.hidden_size, clip_cfg.ffn_hidden_size, salt + 5)?,
                })
            })
            .collect::<Result<Vec<_>, EncoderStateError>>()?;

        let clip = ClipWeights {
            class_embedding: (0..clip_cfg.hidden_size)
                .map(|i| det_f32(i, 401) * 0.1)
                .collect(),
            position_embedding: (0..num_positions * clip_cfg.hidden_size)
                .map(|i| det_f32(i, 403) * 0.1)
                .collect(),
            num_positions,
            pre_layernorm: det_clip_ln(clip_cfg.hidden_size, 407),
            blocks: clip_blocks,
        };

        let projector_weight = Mat::from_vec(
            PROJ_OUT,
            PROJ_IN,
            (0..PROJ_OUT * PROJ_IN)
                .map(|i| det_f32(i, 901) * 0.02)
                .collect(),
        );
        let projector_bias = (0..PROJ_OUT).map(|i| det_f32(i, 907) * 0.05).collect();

        Self::new(
            sam,
            clip_cfg,
            clip,
            projector_weight,
            projector_bias,
            format!("sam{sam_blocks}-clip{clip_layers}-bridge-f32-v1"),
        )
    }

    /// Build the [`ModelKey`] corresponding to this encoder and selection.
    #[must_use]
    pub fn model_key(&self, selection: OcrModelSelection) -> ModelKey {
        ModelKey {
            selection,
            weights_sha256: self.weights_sha256.clone(),
            architecture_revision: self.architecture_revision.clone(),
        }
    }

    /// Run an isolated single-tile forward through `vision_sam::forward_with` ->
    /// `vision_clip::forward_with` -> `vision_bridge::{concat_hybrid, project}`.
    ///
    /// # Errors
    /// Returns [`EncoderStateError::Cancelled`] if `cancel` is triggered at any
    /// stage checkpoint, or [`EncoderStateError::Encoder`] on vision-tower
    /// failures.
    pub fn encode_isolated(
        &self,
        normalized_tile: &Mat,
        height: usize,
        width: usize,
        cancel: &CancelToken,
    ) -> Result<EncodedVisionFeatures, EncoderStateError> {
        if cancel.is_cancelled() {
            return Err(EncoderStateError::Cancelled);
        }
        let sam_out = vision_sam::forward_with(&self.sam, normalized_tile, height, width)?;
        if cancel.is_cancelled() {
            return Err(EncoderStateError::Cancelled);
        }
        let sam_tokens = transpose_mat(&sam_out)?;
        let clip_out = vision_clip::forward_with(&self.clip_cfg, &self.clip, &sam_tokens)?;
        if cancel.is_cancelled() {
            return Err(EncoderStateError::Cancelled);
        }
        let hybrid = vision_bridge::concat_hybrid(&clip_out, &sam_tokens)?;
        let projected =
            vision_bridge::project(&hybrid, &self.projector_weight, Some(&self.projector_bias))?;
        if cancel.is_cancelled() {
            return Err(EncoderStateError::Cancelled);
        }
        Ok(EncodedVisionFeatures {
            sam_bytes_sha256: hash_f32_slice_le(&sam_out.data),
            clip_bytes_sha256: hash_f32_slice_le(&clip_out.data),
            encoder_bytes_sha256: hash_f32_slice_le(&projected.data),
            projected,
        })
    }

    /// Run a batched multi-tile forward through
    /// `vision_sam::forward_with_batched` -> `vision_clip::forward_with_batched`
    /// -> per-view `vision_bridge::{concat_hybrid, project}`.
    ///
    /// Every element `i` in the returned `Vec` is bit-exact (`f32::to_bits()`)
    /// with [`Self::encode_isolated`] run on `normalized_tiles[i]` alone,
    /// regardless of batch size, neighbor pixels, or batch slot order.
    ///
    /// # Errors
    /// Returns [`EncoderStateError::InvalidInput`] on empty batches,
    /// [`EncoderStateError::Cancelled`] on cancellation, or
    /// [`EncoderStateError::Encoder`] on vision-tower failures.
    pub fn encode_batched(
        &self,
        normalized_tiles: &[&Mat],
        height: usize,
        width: usize,
        cancel: &CancelToken,
    ) -> Result<Vec<EncodedVisionFeatures>, EncoderStateError> {
        if normalized_tiles.is_empty() {
            return Err(EncoderStateError::InvalidInput(
                "encode_batched requires at least one tile".into(),
            ));
        }
        if cancel.is_cancelled() {
            return Err(EncoderStateError::Cancelled);
        }
        let sam_outs =
            vision_sam::forward_with_batched(&self.sam, normalized_tiles, height, width)?;
        if cancel.is_cancelled() {
            return Err(EncoderStateError::Cancelled);
        }
        let mut sam_tokens_list = Vec::with_capacity(sam_outs.len());
        for sam_out in &sam_outs {
            sam_tokens_list.push(transpose_mat(sam_out)?);
        }
        let sam_token_refs: Vec<&Mat> = sam_tokens_list.iter().collect();
        let clip_outs =
            vision_clip::forward_with_batched(&self.clip_cfg, &self.clip, &sam_token_refs)?;
        if cancel.is_cancelled() {
            return Err(EncoderStateError::Cancelled);
        }

        let mut results = Vec::with_capacity(sam_outs.len());
        for ((sam_out, sam_tokens), clip_out) in sam_outs
            .iter()
            .zip(sam_tokens_list.iter())
            .zip(clip_outs.iter())
        {
            if cancel.is_cancelled() {
                return Err(EncoderStateError::Cancelled);
            }
            let hybrid = vision_bridge::concat_hybrid(clip_out, sam_tokens)?;
            let projected = vision_bridge::project(
                &hybrid,
                &self.projector_weight,
                Some(&self.projector_bias),
            )?;
            results.push(EncodedVisionFeatures {
                sam_bytes_sha256: hash_f32_slice_le(&sam_out.data),
                clip_bytes_sha256: hash_f32_slice_le(&clip_out.data),
                encoder_bytes_sha256: hash_f32_slice_le(&projected.data),
                projected,
            });
        }
        Ok(results)
    }
}

/// Monotonic completion fence identifier guarding physical page retirement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CompletionFenceId(pub u64);

/// Physical attention-page placement hint used to place a logical tile at an
/// explicit starting token offset (including straddling a physical page
/// boundary).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PagePlacementHint {
    /// Starting token slot inside the first physical page (reduced modulo
    /// `physical_page_capacity_tokens`). Non-zero values force the logical tile
    /// to cross physical page boundaries at shifted offsets.
    pub logical_tile_start_offset_tokens: usize,
}

/// Immutable fixed-capacity physical attention page holding a read-only slice
/// of encoder tokens.
#[derive(Debug, Clone)]
pub struct AttentionPage {
    /// Attention-page schema version ([`ATTENTION_PAGE_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Pool-assigned physical page identifier.
    pub physical_page_id: u64,
    /// Starting token index inside this physical page where the tile slice begins.
    pub slot_offset_tokens: usize,
    /// Number of valid logical tokens stored in this physical page.
    pub token_count: usize,
    /// Feature width per token (`PROJ_OUT = 1280`).
    pub feature_dim: usize,
    /// Byte length of the valid token slice (`token_count * feature_dim * 4`).
    pub valid_byte_len: usize,
    /// Full physical page backing (`page_capacity_tokens * feature_dim` floats),
    /// immutable and shareable across concurrent readers.
    page_backing: Arc<[f32]>,
    /// SHA-256 of the valid logical token slice within this physical page.
    pub valid_slice_sha256: String,
}

impl AttentionPage {
    /// Immutable view of the logical tokens stored in this physical page.
    #[must_use]
    pub fn valid_tokens_slice(&self) -> &[f32] {
        let start = self.slot_offset_tokens * self.feature_dim;
        let len = self.token_count * self.feature_dim;
        &self.page_backing[start..start + len]
    }
}

/// Bit-exact comparison vector between two [`ImmutableEncoderState`] instances.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BitExactParityVector {
    /// Whether every float bit (`f32::to_bits()`) and shape matched identically.
    pub bit_exact: bool,
    /// Total logical feature elements compared (`token_count * feature_dim`).
    pub compared_elements: usize,
    /// Total logical feature bytes compared (`compared_elements * 4`).
    pub compared_bytes: usize,
    /// SHA-256 of the reference (expected) encoder bytes.
    pub expected_sha256: String,
    /// SHA-256 of the candidate (observed) encoder bytes.
    pub observed_sha256: String,
    /// First diverging float index and `(expected_bits, observed_bits)` if any.
    pub first_divergence: Option<(usize, u32, u32)>,
}

/// Versioned, immutable G4 encoder state shared safely across callers.
///
/// Contains **zero** private continuation fields and exposes **no** mutable
/// access to the underlying feature memory.
#[derive(Debug, Clone)]
pub struct ImmutableEncoderState {
    /// Contract version ([`ENCODER_STATE_CONTRACT_VERSION`]).
    pub contract_version: u32,
    /// Attention-page schema version ([`ATTENTION_PAGE_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Typed prefix key that uniquely authorizes reuse of this state.
    pub key: EncoderPrefixKey,
    /// Canonical SHA-256 digest of [`Self::key`].
    pub key_digest_sha256: String,
    /// Pool allocation slot identifier.
    pub slot_id: u64,
    /// Completion fence guarding physical reclamation of this state's pages.
    pub completion_fence: CompletionFenceId,
    /// Starting token offset inside the first physical page.
    pub logical_tile_start_offset_tokens: usize,
    /// Total logical vision tokens in this state.
    pub token_count: usize,
    /// Feature width per vision token.
    pub feature_dim: usize,
    /// Immutable physical attention pages covering this logical tile in order.
    attention_pages: Vec<AttentionPage>,
    /// SHA-256 of SAM tower output bytes.
    pub sam_bytes_sha256: String,
    /// SHA-256 of CLIP tower output bytes.
    pub clip_bytes_sha256: String,
    /// SHA-256 of the contiguous logical projected encoder bytes.
    pub encoder_bytes_sha256: String,
    /// Exact byte length of logical encoder features (`token_count * feature_dim * 4`).
    pub logical_feature_bytes: usize,
    /// Physical bytes reserved across all backing attention pages.
    pub physical_allocated_bytes: usize,
}

impl ImmutableEncoderState {
    /// Read-only slice of the physical [`AttentionPage`]s backing this state.
    #[must_use]
    pub fn attention_pages(&self) -> &[AttentionPage] {
        &self.attention_pages
    }

    /// Physical page IDs backing this logical tile, in logical page order.
    #[must_use]
    pub fn physical_page_ids(&self) -> Vec<u64> {
        self.attention_pages
            .iter()
            .map(|p| p.physical_page_id)
            .collect()
    }

    /// Reconstruct the contiguous logical feature floats by reading strictly
    /// across [`Self::attention_pages`] in fixed logical order.
    #[must_use]
    pub fn reconstruct_logical_features(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.token_count * self.feature_dim);
        for page in &self.attention_pages {
            out.extend_from_slice(page.valid_tokens_slice());
        }
        out
    }

    /// Reconstruct the canonical IEEE-754 little-endian encoder bytes across
    /// physical page boundaries.
    #[must_use]
    pub fn reconstruct_logical_bytes_le(&self) -> Vec<u8> {
        let floats = self.reconstruct_logical_features();
        let mut bytes = Vec::with_capacity(floats.len() * 4);
        for f in floats {
            bytes.extend_from_slice(&f.to_bits().to_le_bytes());
        }
        bytes
    }

    /// Compare this state bit-for-bit (`f32::to_bits()`) against `other`.
    #[must_use]
    pub fn bit_exact_parity(&self, other: &Self) -> BitExactParityVector {
        let lhs = self.reconstruct_logical_features();
        let rhs = other.reconstruct_logical_features();
        let min_len = lhs.len().min(rhs.len());
        let mut first_divergence = None;
        for idx in 0..min_len {
            let lb = lhs[idx].to_bits();
            let rb = rhs[idx].to_bits();
            if lb != rb {
                first_divergence = Some((idx, lb, rb));
                break;
            }
        }
        if first_divergence.is_none() && lhs.len() != rhs.len() {
            first_divergence = Some((min_len, lhs.len() as u32, rhs.len() as u32));
        }
        BitExactParityVector {
            bit_exact: first_divergence.is_none()
                && self.token_count == other.token_count
                && self.feature_dim == other.feature_dim
                && self.encoder_bytes_sha256 == other.encoder_bytes_sha256,
            compared_elements: lhs.len().max(rhs.len()),
            compared_bytes: lhs.len().max(rhs.len()) * 4,
            expected_sha256: self.encoder_bytes_sha256.clone(),
            observed_sha256: other.encoder_bytes_sha256.clone(),
            first_divergence,
        }
    }
}

/// Configuration for [`EncoderStatePool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncoderPoolConfig {
    /// Number of tokens fitting in one fixed-size physical attention page.
    pub physical_page_capacity_tokens: usize,
    /// Feature dimension per token (default [`PROJ_OUT`] = 1280).
    pub feature_dim: usize,
    /// Hard maximum live allocated physical bytes across all active and
    /// retired-awaiting-fence physical pages.
    pub max_live_bytes: u64,
}

impl Default for EncoderPoolConfig {
    fn default() -> Self {
        Self {
            physical_page_capacity_tokens: 6,
            feature_dim: PROJ_OUT,
            max_live_bytes: 16 * 1024 * 1024,
        }
    }
}

impl EncoderPoolConfig {
    /// Bytes per single physical attention page (`capacity * feature_dim * 4`).
    #[must_use]
    pub const fn bytes_per_physical_page(&self) -> usize {
        self.physical_page_capacity_tokens * self.feature_dim * 4
    }
}

/// Explicit allocation accounting snapshot for [`EncoderStatePool`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncoderPoolAccounting {
    /// Physical page capacity in tokens.
    pub physical_page_capacity_tokens: usize,
    /// Physical bytes per attention page frame.
    pub bytes_per_physical_page: usize,
    /// Monotonic count of fresh physical pages ever allocated.
    pub total_physical_pages_allocated: u64,
    /// Physical pages currently occupied (published or awaiting retirement).
    pub live_physical_pages: usize,
    /// Physical pages logically released/retired but still blocked on readers
    /// or an unretired completion fence.
    pub retired_awaiting_fence_pages: usize,
    /// Physical pages physically reclaimed and ready for safe reuse.
    pub reclaimable_free_pages: usize,
    /// Number of physical page reuses satisfied from reclaimed pages.
    pub physical_page_reuses: u64,
    /// Currently live physical bytes.
    pub live_allocated_bytes: u64,
    /// High-water mark of live physical bytes.
    pub peak_allocated_bytes: u64,
    /// Cumulative physical bytes allocated across all publish operations.
    pub cumulative_allocated_bytes: u64,
    /// Cumulative physical bytes reclaimed after quiescence and fence retirement.
    pub reclaimed_bytes: u64,
    /// Count of prefix-key shared hits.
    pub cache_hits: u64,
    /// Count of prefix-key misses.
    pub cache_misses: u64,
    /// Count of misses where the same content+model existed under a different
    /// authority, generation, route, preprocessing revision, or mask.
    pub authority_or_route_mismatches_isolated: u64,
    /// Count of encodes aborted by cooperative cancellation before publish.
    pub cancelled_before_publish: u64,
}

/// Structured lifecycle trace event explicitly separating logical release,
/// completion-fence retirement, physical reclamation, and physical reuse.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EncoderPoolTraceEvent {
    /// Physical attention pages were allocated for a new slot.
    Allocated {
        /// Allocation slot id.
        slot_id: u64,
        /// Physical page IDs assigned to this slot.
        physical_page_ids: Vec<u64>,
        /// Starting logical tile offset inside the first physical page.
        logical_tile_offset: usize,
        /// Physical bytes allocated.
        bytes: u64,
        /// Completion fence guarding this slot.
        fence_id: CompletionFenceId,
        /// Short prefix of the canonical key digest.
        key_digest_prefix: String,
    },
    /// Physical pages were reused from previously reclaimed page frames.
    PhysicallyReused {
        /// New allocation slot id.
        new_slot_id: u64,
        /// Reused physical page IDs.
        reused_physical_page_ids: Vec<u64>,
        /// Prior slot ID that originally owned the first reused page.
        prior_slot_id: u64,
        /// Physical bytes bound to the new slot.
        bytes: u64,
    },
    /// Encoder computation finished and published behind its completion fence.
    CompletedFencePublished {
        /// Allocation slot id.
        slot_id: u64,
        /// Armed completion fence id.
        fence_id: CompletionFenceId,
        /// SHA-256 of published logical encoder bytes.
        encoder_bytes_sha256: String,
    },
    /// Lookup hit an existing immutable encoder state under the exact prefix key.
    SharedHit {
        /// Existing allocation slot id.
        slot_id: u64,
        /// Physical page IDs shared read-only.
        physical_page_ids: Vec<u64>,
        /// Active reader lease count after incrementing.
        active_readers: usize,
        /// Short prefix of the canonical key digest.
        key_digest_prefix: String,
    },
    /// Lookup missed despite matching content+model because an authority,
    /// generation, numeric route, preprocessing revision, or mask differed.
    AuthorityOrKeyMismatchIsolated {
        /// Human-readable reason naming which prefix dimension diverged.
        reason: String,
        /// Short prefix of the requested key digest.
        key_digest_prefix: String,
    },
    /// A reader lease was dropped or explicitly logically released. Physical
    /// pages are NOT reclaimed here while readers remain or the fence is armed.
    LogicalReleased {
        /// Allocation slot id.
        slot_id: u64,
        /// Remaining active reader leases.
        remaining_readers: usize,
        /// Whether the slot's completion fence has retired yet.
        fence_retired: bool,
    },
    /// A published entry was marked logically retired (removed from lookup index
    /// so new callers cannot hit it; physical pages await quiescence + fence).
    LogicallyRetired {
        /// Allocation slot id.
        slot_id: u64,
        /// Remaining active reader leases at retirement time.
        remaining_readers: usize,
        /// Whether the slot's completion fence has retired yet.
        fence_retired: bool,
    },
    /// Completion fence retired; physical pages may now be reclaimed once
    /// `active_readers == 0` and the slot is logically retired.
    FenceRetired {
        /// Retired fence id.
        fence_id: CompletionFenceId,
        /// Allocation slot id guarded by this fence.
        slot_id: u64,
    },
    /// Physical pages transitioned to the free list AFTER quiescence and fence
    /// retirement.
    PhysicallyReclaimed {
        /// Reclaimed slot id.
        slot_id: u64,
        /// Physical page IDs returned to the free pool.
        physical_page_ids: Vec<u64>,
        /// Reclaimed physical bytes.
        reclaimed_bytes: u64,
    },
    /// Cooperative cancellation fired before completion-fence publish; nothing
    /// was inserted into the shared index and scratch allocation was reclaimed.
    CancelledBeforeFence {
        /// Aborted slot id.
        slot_id: u64,
        /// Scratch physical page IDs immediately returned before publish.
        physical_page_ids: Vec<u64>,
        /// Reclaimed bytes.
        reclaimed_bytes: u64,
    },
}

/// Internal scratch reservation tuple for an in-flight miss allocation.
type ScratchReservation = (u64, CompletionFenceId, Vec<(u64, Option<u64>)>, u64);

struct SlotRecord {
    state: Arc<ImmutableEncoderState>,
    content_model_digest: String,
    active_readers: usize,
    fence_retired: bool,
    logically_retired: bool,
    physically_reclaimed: bool,
}

struct PoolInner {
    cfg: EncoderPoolConfig,
    next_slot_id: u64,
    next_fence_id: u64,
    next_physical_page_id: u64,
    /// Active lookup table: `prefix_digest_sha256 -> slot_id`.
    active_index: HashMap<String, u64>,
    /// All slots until physically reclaimed (kept in BTreeMap for deterministic
    /// reclamation ordering).
    slots: BTreeMap<u64, SlotRecord>,
    /// Fence lookup: `fence_id -> slot_id`.
    fence_to_slot: HashMap<CompletionFenceId, u64>,
    /// Reclaimed physical pages eligible for reuse: `(physical_page_id, prior_slot_id)`.
    free_physical_pages: VecDeque<(u64, u64)>,
    accounting: EncoderPoolAccounting,
    trace: Vec<EncoderPoolTraceEvent>,
}

impl PoolInner {
    fn new(cfg: EncoderPoolConfig) -> Self {
        let bytes_per_page = cfg.bytes_per_physical_page();
        Self {
            cfg,
            next_slot_id: 1,
            next_fence_id: 1,
            next_physical_page_id: 1,
            active_index: HashMap::new(),
            slots: BTreeMap::new(),
            fence_to_slot: HashMap::new(),
            free_physical_pages: VecDeque::new(),
            accounting: EncoderPoolAccounting {
                physical_page_capacity_tokens: cfg.physical_page_capacity_tokens,
                bytes_per_physical_page: bytes_per_page,
                total_physical_pages_allocated: 0,
                live_physical_pages: 0,
                retired_awaiting_fence_pages: 0,
                reclaimable_free_pages: 0,
                physical_page_reuses: 0,
                live_allocated_bytes: 0,
                peak_allocated_bytes: 0,
                cumulative_allocated_bytes: 0,
                reclaimed_bytes: 0,
                cache_hits: 0,
                cache_misses: 0,
                authority_or_route_mismatches_isolated: 0,
                cancelled_before_publish: 0,
            },
            trace: Vec::new(),
        }
    }

    fn refresh_page_gauges(&mut self) {
        let mut live_pages = 0usize;
        let mut awaiting_pages = 0usize;
        for rec in self.slots.values() {
            if !rec.physically_reclaimed {
                let count = rec.state.attention_pages.len();
                live_pages += count;
                if rec.logically_retired && (rec.active_readers > 0 || !rec.fence_retired) {
                    awaiting_pages += count;
                }
            }
        }
        self.accounting.live_physical_pages = live_pages;
        self.accounting.retired_awaiting_fence_pages = awaiting_pages;
        self.accounting.reclaimable_free_pages = self.free_physical_pages.len();
        self.accounting.live_allocated_bytes =
            (live_pages as u64) * (self.accounting.bytes_per_physical_page as u64);
        if self.accounting.live_allocated_bytes > self.accounting.peak_allocated_bytes {
            self.accounting.peak_allocated_bytes = self.accounting.live_allocated_bytes;
        }
    }

    fn diagnose_mismatch(&self, requested: &EncoderPrefixKey) -> Option<String> {
        let cm = requested.content_and_model_digest_sha256();
        for &slot_id in self.active_index.values() {
            if let Some(rec) = self.slots.get(&slot_id)
                && rec.content_model_digest == cm
            {
                let existing = &rec.state.key;
                if existing.authority.sharing_authority != requested.authority.sharing_authority {
                    return Some("sharing_authority_changed".into());
                }
                if existing.authority.generation != requested.authority.generation {
                    return Some("authority_generation_changed".into());
                }
                if existing.numeric_route != requested.numeric_route {
                    return Some("numeric_route_changed".into());
                }
                if existing.input.preprocessing_revision != requested.input.preprocessing_revision {
                    return Some("preprocessing_revision_changed".into());
                }
                if existing.input.mask_digest_sha256 != requested.input.mask_digest_sha256 {
                    return Some("mask_digest_changed".into());
                }
                return Some("prefix_key_field_changed".into());
            }
        }
        None
    }
}

/// RAII reader lease on a published [`ImmutableEncoderState`].
///
/// Dropping this lease (or calling [`Self::logical_release`]) immediately
/// records logical release in the pool trace while preserving the physical
/// page frames until all readers quiesce AND the completion fence retires.
pub struct EncoderStateLease {
    state: Arc<ImmutableEncoderState>,
    pool: Arc<Mutex<PoolInner>>,
    released: AtomicBool,
    was_cache_hit: bool,
}

impl EncoderStateLease {
    /// Access the immutable shared encoder state.
    #[must_use]
    pub fn state(&self) -> &ImmutableEncoderState {
        &self.state
    }

    /// Clone the read-only `Arc<ImmutableEncoderState>`.
    #[must_use]
    pub fn state_arc(&self) -> Arc<ImmutableEncoderState> {
        Arc::clone(&self.state)
    }

    /// Whether this lease was served from an existing immutable entry (`true`)
    /// or freshly encoded (`false`).
    #[must_use]
    pub fn was_cache_hit(&self) -> bool {
        self.was_cache_hit
    }

    /// Completion fence guarding this state's physical pages.
    #[must_use]
    pub fn completion_fence(&self) -> CompletionFenceId {
        self.state.completion_fence
    }

    /// Explicitly release this reader lease logically (idempotent; also runs on
    /// [`Drop`]).
    pub fn logical_release(&self) {
        if self.released.swap(true, Ordering::AcqRel) {
            return;
        }
        let mut inner = self
            .pool
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(rec) = inner.slots.get_mut(&self.state.slot_id) {
            rec.active_readers = rec.active_readers.saturating_sub(1);
            let remaining = rec.active_readers;
            let fence_retired = rec.fence_retired;
            inner.trace.push(EncoderPoolTraceEvent::LogicalReleased {
                slot_id: self.state.slot_id,
                remaining_readers: remaining,
                fence_retired,
            });
            inner.refresh_page_gauges();
        }
    }
}

impl Drop for EncoderStateLease {
    fn drop(&mut self) {
        self.logical_release();
    }
}

impl fmt::Debug for EncoderStateLease {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EncoderStateLease")
            .field("slot_id", &self.state.slot_id)
            .field("completion_fence", &self.state.completion_fence)
            .field("was_cache_hit", &self.was_cache_hit)
            .field("released", &self.released.load(Ordering::Acquire))
            .finish()
    }
}

/// Shared pool of immutable G4 encoder states backed by fixed-capacity physical
/// attention pages with explicit allocation accounting and completion fences.
#[derive(Clone)]
pub struct EncoderStatePool {
    inner: Arc<Mutex<PoolInner>>,
}

impl EncoderStatePool {
    /// Create a new pool with `cfg`.
    ///
    /// # Errors
    /// Returns [`EncoderStateError::InvalidInput`] if `physical_page_capacity_tokens == 0`,
    /// `feature_dim == 0`, or `max_live_bytes == 0`.
    pub fn new(cfg: EncoderPoolConfig) -> Result<Self, EncoderStateError> {
        if cfg.physical_page_capacity_tokens == 0 || cfg.feature_dim == 0 || cfg.max_live_bytes == 0
        {
            return Err(EncoderStateError::InvalidInput(
                "EncoderPoolConfig requires non-zero page capacity, feature_dim, and max_live_bytes"
                    .into(),
            ));
        }
        Ok(Self {
            inner: Arc::new(Mutex::new(PoolInner::new(cfg))),
        })
    }

    /// Look up an existing published immutable encoder state by exact
    /// [`EncoderPrefixKey`]. Returns `Ok(Some(lease))` only on an exact prefix
    /// key match.
    ///
    /// # Errors
    /// Returns prefix-key validation errors if `key` is invalid.
    pub fn lookup(
        &self,
        key: &EncoderPrefixKey,
    ) -> Result<Option<EncoderStateLease>, EncoderStateError> {
        key.validate()?;
        let digest = key.prefix_digest_sha256();
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(&slot_id) = inner.active_index.get(&digest)
            && let Some(rec) = inner.slots.get_mut(&slot_id)
            && !rec.logically_retired
            && !rec.physically_reclaimed
        {
            rec.active_readers += 1;
            let readers = rec.active_readers;
            let state = Arc::clone(&rec.state);
            let page_ids = state.physical_page_ids();
            inner.accounting.cache_hits += 1;
            inner.trace.push(EncoderPoolTraceEvent::SharedHit {
                slot_id,
                physical_page_ids: page_ids,
                active_readers: readers,
                key_digest_prefix: digest[..12].to_owned(),
            });
            return Ok(Some(EncoderStateLease {
                state,
                pool: Arc::clone(&self.inner),
                released: AtomicBool::new(false),
                was_cache_hit: true,
            }));
        }
        Ok(None)
    }

    /// Look up `key` or run an isolated [`G4VisionEncoder::encode_isolated`]
    /// forward and publish its immutable attention-paged state under `placement`.
    ///
    /// # Errors
    /// Propagates key validation, budget, cancellation, and encoder errors.
    pub fn get_or_encode_isolated(
        &self,
        encoder: &G4VisionEncoder,
        key: EncoderPrefixKey,
        normalized_tile: &Mat,
        placement: PagePlacementHint,
        cancel: &CancelToken,
    ) -> Result<EncoderStateLease, EncoderStateError> {
        if let Some(hit) = self.lookup(&key)? {
            return Ok(hit);
        }
        self.record_miss_diagnostics(&key);
        let (slot_id, fence_id, scratch_pages, scratch_bytes) =
            self.reserve_scratch_for_miss(key.input.height, key.input.width, placement)?;

        let encoded = match encoder.encode_isolated(
            normalized_tile,
            key.input.height,
            key.input.width,
            cancel,
        ) {
            Ok(out) => out,
            Err(EncoderStateError::Cancelled) => {
                self.abort_cancelled_before_fence(slot_id, scratch_pages, scratch_bytes);
                return Err(EncoderStateError::Cancelled);
            }
            Err(other) => {
                self.abort_cancelled_before_fence(slot_id, scratch_pages, scratch_bytes);
                return Err(other);
            }
        };

        self.publish_encoded_with_reservation(
            key,
            encoded,
            placement,
            slot_id,
            fence_id,
            scratch_pages,
        )
    }

    /// Execute a real batched [`G4VisionEncoder::encode_batched`] pass across
    /// all tiles in `batch` (for every miss; hits reuse immutable state directly)
    /// and publish each missed tile under its exact [`EncoderPrefixKey`] and
    /// [`PagePlacementHint`].
    ///
    /// # Errors
    /// Propagates key validation, empty-batch, ragged-batch, budget,
    /// cancellation, and encoder errors.
    pub fn get_or_encode_batch(
        &self,
        encoder: &G4VisionEncoder,
        batch: &[(EncoderPrefixKey, &Mat, PagePlacementHint)],
        cancel: &CancelToken,
    ) -> Result<Vec<EncoderStateLease>, EncoderStateError> {
        if batch.is_empty() {
            return Err(EncoderStateError::InvalidInput(
                "get_or_encode_batch requires at least one item".into(),
            ));
        }
        let h = batch[0].0.input.height;
        let w = batch[0].0.input.width;
        for (idx, (key, _, _)) in batch.iter().enumerate() {
            key.validate()?;
            if key.input.height != h || key.input.width != w {
                return Err(EncoderStateError::InvalidInput(format!(
                    "batch item {idx} dims ({},{}) differ from batch dims ({h},{w})",
                    key.input.height, key.input.width
                )));
            }
        }

        let mut results: Vec<Option<EncoderStateLease>> = (0..batch.len()).map(|_| None).collect();
        let mut miss_indices = Vec::new();
        let mut miss_tiles = Vec::new();

        for (idx, (key, mat, _)) in batch.iter().enumerate() {
            if let Some(hit) = self.lookup(key)? {
                results[idx] = Some(hit);
            } else {
                self.record_miss_diagnostics(key);
                miss_indices.push(idx);
                miss_tiles.push(*mat);
            }
        }

        if !miss_indices.is_empty() {
            // Reserve scratch slots for misses up front so budget checks and
            // cancellation traces account for every physical page accurately.
            let mut reservations = Vec::with_capacity(miss_indices.len());
            for &idx in &miss_indices {
                let placement = batch[idx].2;
                match self.reserve_scratch_for_miss(h, w, placement) {
                    Ok(res) => reservations.push(res),
                    Err(err) => {
                        for (sid, _fid, pages, bytes) in reservations {
                            self.abort_cancelled_before_fence(sid, pages, bytes);
                        }
                        return Err(err);
                    }
                }
            }

            let encoded_batch = match encoder.encode_batched(&miss_tiles, h, w, cancel) {
                Ok(outs) => outs,
                Err(err) => {
                    for (sid, _fid, pages, bytes) in reservations {
                        self.abort_cancelled_before_fence(sid, pages, bytes);
                    }
                    return Err(err);
                }
            };

            for ((&idx, encoded), (slot_id, fence_id, scratch_pages, _scratch_bytes)) in
                miss_indices.iter().zip(encoded_batch).zip(reservations)
            {
                let (key, _, placement) = &batch[idx];
                let lease = self.publish_encoded_with_reservation(
                    key.clone(),
                    encoded,
                    *placement,
                    slot_id,
                    fence_id,
                    scratch_pages,
                )?;
                results[idx] = Some(lease);
            }
        }

        Ok(results
            .into_iter()
            .map(|opt| opt.expect("every batch item resolved to hit or published miss"))
            .collect())
    }

    /// Logically retire a published key from the lookup table so subsequent
    /// callers miss and cannot acquire new leases on it.
    ///
    /// Physical pages are **NOT** reclaimed here if readers remain or the
    /// slot's completion fence has not yet retired.
    pub fn retire_key(&self, key: &EncoderPrefixKey) -> bool {
        let digest = key.prefix_digest_sha256();
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(slot_id) = inner.active_index.remove(&digest) else {
            return false;
        };
        if let Some(rec) = inner.slots.get_mut(&slot_id) {
            rec.logically_retired = true;
            let remaining = rec.active_readers;
            let fence_retired = rec.fence_retired;
            inner.trace.push(EncoderPoolTraceEvent::LogicallyRetired {
                slot_id,
                remaining_readers: remaining,
                fence_retired,
            });
            inner.refresh_page_gauges();
            return true;
        }
        false
    }

    /// Retire all currently active keys logically (e.g., on reset/generation
    /// rollover). Entries with live readers or unretired completion fences stay
    /// physically protected until both conditions clear.
    pub fn reset_logical_index(&self) -> usize {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut retired_slots: Vec<u64> = inner.active_index.values().copied().collect();
        retired_slots.sort_unstable();
        inner.active_index.clear();
        let mut count = 0usize;
        for slot_id in retired_slots {
            if let Some(rec) = inner.slots.get_mut(&slot_id)
                && !rec.logically_retired
            {
                rec.logically_retired = true;
                let remaining = rec.active_readers;
                let fence_retired = rec.fence_retired;
                inner.trace.push(EncoderPoolTraceEvent::LogicallyRetired {
                    slot_id,
                    remaining_readers: remaining,
                    fence_retired,
                });
                count += 1;
            }
        }
        inner.refresh_page_gauges();
        count
    }

    /// Retire an armed [`CompletionFenceId`], declaring that downstream
    /// execution consuming this slot's physical pages has completed.
    ///
    /// # Errors
    /// Returns [`EncoderStateError::UnknownFence`] if `fence_id` was never
    /// issued by this pool.
    pub fn retire_fence(&self, fence_id: CompletionFenceId) -> Result<(), EncoderStateError> {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(&slot_id) = inner.fence_to_slot.get(&fence_id) else {
            return Err(EncoderStateError::UnknownFence(fence_id));
        };
        if let Some(rec) = inner.slots.get_mut(&slot_id)
            && !rec.fence_retired
        {
            rec.fence_retired = true;
            inner
                .trace
                .push(EncoderPoolTraceEvent::FenceRetired { fence_id, slot_id });
            inner.refresh_page_gauges();
        }
        Ok(())
    }

    /// Physically reclaim every slot that is simultaneously:
    /// 1. logically retired (`logically_retired == true`),
    /// 2. reader-quiescent (`active_readers == 0`), AND
    /// 3. fence-retired (`fence_retired == true`).
    ///
    /// Returns the number of physical pages reclaimed into the free pool.
    pub fn reclaim_retired_pages(&self) -> usize {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let bytes_per_page = inner.accounting.bytes_per_physical_page as u64;
        let ready_slots: Vec<u64> = inner
            .slots
            .iter()
            .filter_map(|(&slot_id, rec)| {
                if rec.logically_retired
                    && rec.active_readers == 0
                    && rec.fence_retired
                    && !rec.physically_reclaimed
                {
                    Some(slot_id)
                } else {
                    None
                }
            })
            .collect();

        let mut total_reclaimed_pages = 0usize;
        for slot_id in ready_slots {
            let (page_ids, reclaimed_bytes) = {
                let rec = inner.slots.get_mut(&slot_id).expect("slot exists");
                rec.physically_reclaimed = true;
                let page_ids = rec.state.physical_page_ids();
                let reclaimed_bytes = (page_ids.len() as u64) * bytes_per_page;
                (page_ids, reclaimed_bytes)
            };
            total_reclaimed_pages += page_ids.len();
            for &pid in &page_ids {
                inner.free_physical_pages.push_back((pid, slot_id));
            }
            inner.accounting.reclaimed_bytes += reclaimed_bytes;
            inner
                .trace
                .push(EncoderPoolTraceEvent::PhysicallyReclaimed {
                    slot_id,
                    physical_page_ids: page_ids,
                    reclaimed_bytes,
                });
        }
        inner.refresh_page_gauges();
        total_reclaimed_pages
    }

    /// Snapshot current allocation accounting counters and gauges.
    #[must_use]
    pub fn accounting(&self) -> EncoderPoolAccounting {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .accounting
            .clone()
    }

    /// Snapshot the ordered lifecycle trace distinguishing logical release,
    /// fence retirement, physical reclamation, and physical reuse.
    #[must_use]
    pub fn trace(&self) -> Vec<EncoderPoolTraceEvent> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .trace
            .clone()
    }

    fn record_miss_diagnostics(&self, key: &EncoderPrefixKey) {
        let digest = key.prefix_digest_sha256();
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        inner.accounting.cache_misses += 1;
        if let Some(reason) = inner.diagnose_mismatch(key) {
            inner.accounting.authority_or_route_mismatches_isolated += 1;
            inner
                .trace
                .push(EncoderPoolTraceEvent::AuthorityOrKeyMismatchIsolated {
                    reason,
                    key_digest_prefix: digest[..12].to_owned(),
                });
        }
    }

    fn reserve_scratch_for_miss(
        &self,
        height: usize,
        width: usize,
        placement: PagePlacementHint,
    ) -> Result<ScratchReservation, EncoderStateError> {
        let gh = height / PATCH;
        let gw = width / PATCH;
        let gh3 = gh.div_ceil(2).div_ceil(2);
        let gw3 = gw.div_ceil(2).div_ceil(2);
        let token_count = gh3.checked_mul(gw3).ok_or_else(|| {
            EncoderStateError::InvalidInput("token_count overflowed usize".into())
        })?;
        if token_count == 0 {
            return Err(EncoderStateError::InvalidInput(format!(
                "image dims ({height},{width}) produce 0 vision tokens"
            )));
        }

        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let cap = inner.cfg.physical_page_capacity_tokens;
        let offset = placement.logical_tile_start_offset_tokens % cap;
        let pages_needed = (offset + token_count).div_ceil(cap);
        let bytes_per_page = inner.accounting.bytes_per_physical_page as u64;
        let needed_bytes = (pages_needed as u64) * bytes_per_page;

        if inner.accounting.live_allocated_bytes + needed_bytes > inner.cfg.max_live_bytes {
            return Err(EncoderStateError::BudgetExceeded {
                live_bytes: inner.accounting.live_allocated_bytes,
                needed_bytes,
                max_bytes: inner.cfg.max_live_bytes,
            });
        }

        let slot_id = inner.next_slot_id;
        inner.next_slot_id += 1;
        let fence_id = CompletionFenceId(inner.next_fence_id);
        inner.next_fence_id += 1;

        let mut assigned = Vec::with_capacity(pages_needed);
        for _ in 0..pages_needed {
            if let Some((reused_pid, prior_slot)) = inner.free_physical_pages.pop_front() {
                assigned.push((reused_pid, Some(prior_slot)));
                inner.accounting.physical_page_reuses += 1;
            } else {
                let fresh_pid = inner.next_physical_page_id;
                inner.next_physical_page_id += 1;
                inner.accounting.total_physical_pages_allocated += 1;
                assigned.push((fresh_pid, None));
            }
        }
        inner.accounting.reclaimable_free_pages = inner.free_physical_pages.len();
        Ok((slot_id, fence_id, assigned, needed_bytes))
    }

    fn abort_cancelled_before_fence(
        &self,
        slot_id: u64,
        assigned_pages: Vec<(u64, Option<u64>)>,
        bytes: u64,
    ) {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut page_ids = Vec::with_capacity(assigned_pages.len());
        for (pid, prior_opt) in assigned_pages {
            page_ids.push(pid);
            // Return uncommitted scratch pages to the free list without ever
            // publishing a completion fence or touching active_index.
            inner
                .free_physical_pages
                .push_back((pid, prior_opt.unwrap_or(slot_id)));
        }
        inner.accounting.cancelled_before_publish += 1;
        inner
            .trace
            .push(EncoderPoolTraceEvent::CancelledBeforeFence {
                slot_id,
                physical_page_ids: page_ids,
                reclaimed_bytes: bytes,
            });
        inner.refresh_page_gauges();
    }

    fn publish_encoded_with_reservation(
        &self,
        key: EncoderPrefixKey,
        encoded: EncodedVisionFeatures,
        placement: PagePlacementHint,
        slot_id: u64,
        fence_id: CompletionFenceId,
        assigned_pages: Vec<(u64, Option<u64>)>,
    ) -> Result<EncoderStateLease, EncoderStateError> {
        let token_count = encoded.projected.rows;
        let feature_dim = encoded.projected.cols;
        let key_digest = key.prefix_digest_sha256();
        let content_model_digest = key.content_and_model_digest_sha256();

        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if feature_dim != inner.cfg.feature_dim {
            return Err(EncoderStateError::InvalidInput(format!(
                "encoded feature_dim {feature_dim} != pool feature_dim {}",
                inner.cfg.feature_dim
            )));
        }

        let cap = inner.cfg.physical_page_capacity_tokens;
        let start_offset = placement.logical_tile_start_offset_tokens % cap;
        let pages_needed = (start_offset + token_count).div_ceil(cap);
        if assigned_pages.len() != pages_needed {
            return Err(EncoderStateError::InvalidInput(format!(
                "reserved {} physical pages but output token_count {token_count} at offset {start_offset} requires {pages_needed}",
                assigned_pages.len()
            )));
        }

        let mut attention_pages = Vec::with_capacity(pages_needed);
        let mut cursor_tokens = 0usize;
        for (page_idx, &(physical_page_id, _)) in assigned_pages.iter().enumerate() {
            let slot_offset_tokens = if page_idx == 0 { start_offset } else { 0 };
            let remaining = token_count - cursor_tokens;
            let count = remaining.min(cap - slot_offset_tokens);
            // Fill unused slots in the fixed-size physical page with a deterministic
            // non-zero poison sentinel to prove readers never cross outside
            // `[slot_offset_tokens .. slot_offset_tokens + count)`.
            let mut backing = vec![-999.25f32; cap * feature_dim];
            let src_start = cursor_tokens * feature_dim;
            let src_len = count * feature_dim;
            let dst_start = slot_offset_tokens * feature_dim;
            backing[dst_start..dst_start + src_len]
                .copy_from_slice(&encoded.projected.data[src_start..src_start + src_len]);
            let valid_slice_sha256 = hash_f32_slice_le(&backing[dst_start..dst_start + src_len]);
            attention_pages.push(AttentionPage {
                schema_version: ATTENTION_PAGE_SCHEMA_VERSION,
                physical_page_id,
                slot_offset_tokens,
                token_count: count,
                feature_dim,
                valid_byte_len: src_len * 4,
                page_backing: Arc::from(backing.into_boxed_slice()),
                valid_slice_sha256,
            });
            cursor_tokens += count;
        }

        let physical_allocated_bytes = pages_needed * inner.accounting.bytes_per_physical_page;
        let state = Arc::new(ImmutableEncoderState {
            contract_version: ENCODER_STATE_CONTRACT_VERSION,
            schema_version: ATTENTION_PAGE_SCHEMA_VERSION,
            key,
            key_digest_sha256: key_digest.clone(),
            slot_id,
            completion_fence: fence_id,
            logical_tile_start_offset_tokens: start_offset,
            token_count,
            feature_dim,
            attention_pages,
            sam_bytes_sha256: encoded.sam_bytes_sha256,
            clip_bytes_sha256: encoded.clip_bytes_sha256,
            encoder_bytes_sha256: encoded.encoder_bytes_sha256.clone(),
            logical_feature_bytes: token_count * feature_dim * 4,
            physical_allocated_bytes,
        });

        let page_ids = state.physical_page_ids();
        let reused_pages: Vec<(u64, u64)> = assigned_pages
            .iter()
            .filter_map(|&(pid, prior)| prior.map(|ps| (pid, ps)))
            .collect();
        if !reused_pages.is_empty() {
            let prior_slot_id = reused_pages[0].1;
            inner.trace.push(EncoderPoolTraceEvent::PhysicallyReused {
                new_slot_id: slot_id,
                reused_physical_page_ids: reused_pages.iter().map(|&(pid, _)| pid).collect(),
                prior_slot_id,
                bytes: physical_allocated_bytes as u64,
            });
        }

        inner.accounting.cumulative_allocated_bytes += physical_allocated_bytes as u64;
        inner.trace.push(EncoderPoolTraceEvent::Allocated {
            slot_id,
            physical_page_ids: page_ids,
            logical_tile_offset: start_offset,
            bytes: physical_allocated_bytes as u64,
            fence_id,
            key_digest_prefix: key_digest[..12].to_owned(),
        });
        inner
            .trace
            .push(EncoderPoolTraceEvent::CompletedFencePublished {
                slot_id,
                fence_id,
                encoder_bytes_sha256: encoded.encoder_bytes_sha256,
            });

        inner.fence_to_slot.insert(fence_id, slot_id);
        inner.active_index.insert(key_digest, slot_id);
        inner.slots.insert(
            slot_id,
            SlotRecord {
                state: Arc::clone(&state),
                content_model_digest,
                active_readers: 1,
                fence_retired: false,
                logically_retired: false,
                physically_reclaimed: false,
            },
        );
        inner.refresh_page_gauges();

        Ok(EncoderStateLease {
            state,
            pool: Arc::clone(&self.inner),
            released: AtomicBool::new(false),
            was_cache_hit: false,
        })
    }
}

/// Caller-private continuation configuration. Never stored inside
/// [`ImmutableEncoderState`] or [`EncoderStatePool`].
#[derive(Clone, PartialEq, Eq)]
pub struct PrivateContinuationConfig {
    /// Caller-private session identifier (redacted on debug output).
    pub session_id: String,
    /// Caller-private prompt prefix token IDs.
    pub prompt_prefix_tokens: Vec<u32>,
    /// Caller-private continuation state salt / secret.
    pub private_salt: u64,
    /// Maximum recognition tokens to emit in this continuation step.
    pub max_output_tokens: usize,
}

impl fmt::Debug for PrivateContinuationConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let digest = sha256_hex(self.session_id.as_bytes());
        f.debug_struct("PrivateContinuationConfig")
            .field("session_id", &format!("redacted:sess#{}", &digest[..12]))
            .field("prompt_prefix_len", &self.prompt_prefix_tokens.len())
            .field("max_output_tokens", &self.max_output_tokens)
            .finish()
    }
}

/// Caller-private recognition output produced from an immutable shared
/// [`ImmutableEncoderState`] without mutating or leaking into shared state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrivateRecognitionOutput {
    /// Recognized text tokens emitted for this caller's private continuation.
    pub recognized_text: String,
    /// Deterministic emitted token IDs.
    pub token_ids: Vec<u32>,
    /// SHA-256 of the caller's private continuation KV/accumulator state.
    pub private_continuation_sha256: String,
    /// Private KV/continuation byte footprint owned exclusively by the caller.
    pub private_kv_bytes: usize,
    /// SHA-256 of the immutable shared encoder bytes consumed.
    pub source_encoder_bytes_sha256: String,
}

const OCR_LEXICON: [&str; 32] = [
    "INVOICE", "TOTAL", "PAGE", "DATE", "AMOUNT", "ITEM", "CODE", "TAX", "NET", "DUE", "REF",
    "QTY", "RATE", "SUM", "BAL", "ID", "DOC", "SEC", "FIG", "TAB", "ROW", "COL", "VAL", "KEY",
    "NUM", "SIG", "END", "HDR", "FTR", "CAP", "TXT", "OCR",
];

/// Caller-private recognition session that consumes an [`ImmutableEncoderState`]
/// read-only across physical page boundaries using fixed-order page- and
/// batch-invariant reductions.
pub struct PrivateRecognitionSession {
    cfg: PrivateContinuationConfig,
    /// Caller-private running continuation KV state (isolated per session).
    private_kv: Vec<f64>,
}

impl PrivateRecognitionSession {
    /// Create a new private recognition continuation initialized strictly from
    /// caller-private parameters.
    #[must_use]
    pub fn new(cfg: PrivateContinuationConfig) -> Self {
        let mut h = Sha256::new();
        h.update(b"focr.ucr38.private_continuation.v1\0");
        update_len_str(&mut h, &cfg.session_id);
        h.update(cfg.private_salt.to_le_bytes());
        for &tok in &cfg.prompt_prefix_tokens {
            h.update(tok.to_le_bytes());
        }
        let seed: [u8; 32] = h.finalize().into();
        let mut private_kv = Vec::with_capacity(16);
        for chunk in seed.as_chunks::<2>().0 {
            let val = u16::from_le_bytes(*chunk);
            private_kv.push((f64::from(val) / 65535.0) - 0.5);
        }
        Self { cfg, private_kv }
    }

    /// Run a deterministic, page- and batch-invariant private recognition pass
    /// over `state` (reading strictly through `state.attention_pages()` without
    /// ever depending on physical page IDs or slot offsets).
    ///
    /// # Errors
    /// Returns [`EncoderStateError::InvalidInput`] if `max_output_tokens == 0`
    /// or `state.token_count == 0`.
    pub fn recognize(
        &mut self,
        state: &ImmutableEncoderState,
    ) -> Result<PrivateRecognitionOutput, EncoderStateError> {
        if self.cfg.max_output_tokens == 0 || state.token_count == 0 {
            return Err(EncoderStateError::InvalidInput(
                "recognize requires non-zero max_output_tokens and non-empty encoder state".into(),
            ));
        }
        let features = state.reconstruct_logical_features();
        let dim = state.feature_dim;

        // Fixed-order per-token, per-channel f64 reduction: completely invariant
        // to physical page boundaries, page IDs, and batch neighbors.
        let mut token_ids = Vec::with_capacity(self.cfg.max_output_tokens);
        let mut words = Vec::with_capacity(self.cfg.max_output_tokens);
        let mut kv_hasher = Sha256::new();
        kv_hasher.update(b"focr.ucr38.private_kv_step.v1\0");

        for step in 0..self.cfg.max_output_tokens {
            let tok_idx = step % state.token_count;
            let row = &features[tok_idx * dim..(tok_idx + 1) * dim];
            let mut accum = self.private_kv[step % self.private_kv.len()];
            for (c, &val) in row.iter().enumerate() {
                let weight =
                    1.0 + (((c.wrapping_mul(31).wrapping_add(step * 17)) % 13) as f64) * 0.01;
                accum += f64::from(val) * weight;
            }
            let kv_slot = step % self.private_kv.len();
            self.private_kv[kv_slot] = (self.private_kv[kv_slot] * 0.5) + accum;
            let bits = self.private_kv[kv_slot].to_bits();
            kv_hasher.update(bits.to_le_bytes());

            let prompt_mix = self
                .cfg
                .prompt_prefix_tokens
                .get(step % self.cfg.prompt_prefix_tokens.len().max(1))
                .copied()
                .unwrap_or(0);
            let lexicon_idx = ((bits ^ u64::from(prompt_mix) ^ self.cfg.private_salt) as usize)
                % OCR_LEXICON.len();
            let token_id = 1000 + (lexicon_idx as u32) + ((step as u32) * 32);
            token_ids.push(token_id);
            words.push(OCR_LEXICON[lexicon_idx]);
        }

        let private_continuation_sha256 = hex_lower(&kv_hasher.finalize());
        Ok(PrivateRecognitionOutput {
            recognized_text: words.join(" "),
            token_ids,
            private_continuation_sha256,
            private_kv_bytes: self.private_kv.len() * std::mem::size_of::<f64>(),
            source_encoder_bytes_sha256: state.encoder_bytes_sha256.clone(),
        })
    }
}

// ── internal deterministic helpers ──────────────────────────────────────────

fn transpose_mat(m: &Mat) -> Result<Mat, EncoderStateError> {
    let total = m
        .rows
        .checked_mul(m.cols)
        .ok_or_else(|| EncoderStateError::InvalidInput("matrix size overflow".into()))?;
    if m.data.len() != total {
        return Err(EncoderStateError::InvalidInput(format!(
            "matrix data len {} != {}*{}",
            m.data.len(),
            m.rows,
            m.cols
        )));
    }
    let mut out = vec![0.0f32; total];
    for r in 0..m.rows {
        for c in 0..m.cols {
            out[c * m.rows + r] = m.data[r * m.cols + c];
        }
    }
    Ok(Mat::from_vec(m.cols, m.rows, out))
}

fn hash_f32_slice_le(data: &[f32]) -> String {
    let mut h = Sha256::new();
    h.update((data.len() as u64).to_le_bytes());
    for &v in data {
        h.update(v.to_bits().to_le_bytes());
    }
    hex_lower(&h.finalize())
}

fn hash_mat_bits_le(m: &Mat, height: usize, width: usize) -> String {
    let mut h = Sha256::new();
    h.update(b"focr.ucr38.norm_mat.v1\0");
    h.update((m.rows as u64).to_le_bytes());
    h.update((m.cols as u64).to_le_bytes());
    h.update((height as u64).to_le_bytes());
    h.update((width as u64).to_le_bytes());
    for &v in &m.data {
        h.update(v.to_bits().to_le_bytes());
    }
    hex_lower(&h.finalize())
}

fn hash_encoder_weights(
    sam: &SamWeights,
    clip_cfg: &ClipConfig,
    clip: &ClipWeights,
    proj_w: &Mat,
    proj_b: &[f32],
) -> String {
    let mut h = Sha256::new();
    h.update(b"focr.ucr38.g4_weights.v1\0");
    h.update((sam.blocks.len() as u64).to_le_bytes());
    h.update((sam.pos_grid_h as u64).to_le_bytes());
    h.update((sam.pos_grid_w as u64).to_le_bytes());
    for &v in &sam.patch_embed.w {
        h.update(v.to_bits().to_le_bytes());
    }
    for &v in &sam.net3.w {
        h.update(v.to_bits().to_le_bytes());
    }
    h.update((clip_cfg.num_layers as u64).to_le_bytes());
    h.update((clip_cfg.hidden_size as u64).to_le_bytes());
    h.update((clip.num_positions as u64).to_le_bytes());
    for &v in &clip.class_embedding {
        h.update(v.to_bits().to_le_bytes());
    }
    for &v in &proj_w.data {
        h.update(v.to_bits().to_le_bytes());
    }
    for &v in proj_b {
        h.update(v.to_bits().to_le_bytes());
    }
    hex_lower(&h.finalize())
}

fn update_len_str(h: &mut Sha256, s: &str) {
    h.update((s.len() as u64).to_le_bytes());
    h.update(s.as_bytes());
}

fn is_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn det_f32(i: usize, salt: usize) -> f32 {
    let x = (i as u64)
        .wrapping_mul(2_654_435_761)
        .wrapping_add((salt as u64).wrapping_mul(40_503))
        % 1000;
    (x as f32) / 1000.0 - 0.5
}

fn det_sam_linear(out: usize, inn: usize, salt: usize) -> Result<Linear, EncoderStateError> {
    let w: Vec<f32> = (0..out * inn).map(|i| det_f32(i, salt) * 0.05).collect();
    let b: Vec<f32> = (0..out).map(|i| det_f32(i, salt + 1) * 0.05).collect();
    Ok(Linear::from_row_major(&w, b, out, inn)?)
}

fn det_ln(dim: usize, salt: usize) -> LayerNormP {
    LayerNormP {
        w: (0..dim).map(|i| 1.0 + det_f32(i, salt) * 0.1).collect(),
        b: (0..dim).map(|i| det_f32(i, salt + 1) * 0.05).collect(),
    }
}

fn det_conv(out_ch: usize, in_ch: usize, kh: usize, kw: usize, bias: bool, salt: usize) -> Conv {
    Conv {
        w: (0..out_ch * in_ch * kh * kw)
            .map(|i| det_f32(i, salt) * 0.05)
            .collect(),
        b: if bias {
            Some((0..out_ch).map(|i| det_f32(i, salt + 1) * 0.05).collect())
        } else {
            None
        },
        out_ch,
        in_ch,
        kh,
        kw,
    }
}

fn det_clip_ln(dim: usize, salt: usize) -> LayerNormParams {
    LayerNormParams {
        weight: (0..dim).map(|i| 1.0 + det_f32(i, salt) * 0.1).collect(),
        bias: (0..dim).map(|i| det_f32(i, salt + 1) * 0.05).collect(),
    }
}

fn det_clip_linear(
    out_features: usize,
    in_features: usize,
    salt: usize,
) -> Result<LinearParams, EncoderStateError> {
    let w: Vec<f32> = (0..out_features * in_features)
        .map(|i| det_f32(i, salt) * 0.05)
        .collect();
    let b: Vec<f32> = (0..out_features)
        .map(|i| det_f32(i, salt + 1) * 0.05)
        .collect();
    Ok(LinearParams::from_row_major(
        &w,
        Some(b),
        out_features,
        in_features,
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_key_validates_contract_version_and_required_fields() {
        let img = Mat::from_vec(3, 16 * 16, vec![0.1; 3 * 256]);
        let binding = ImageNormalizationBinding::canonical_for(
            OcrModelSelection::UnlimitedOcr { v2: false },
            Some(16),
        );
        let input = ExactImageInputKey::from_normalized_mat(
            &img,
            16,
            16,
            PageIdentity {
                document_id: "doc-1".into(),
                page_index: 0,
                logical_tile_id: 0,
            },
            PreprocessingRevision {
                route: binding.route,
                profile: PreprocessProfileTag::V1,
                mode_tag: "base:16".into(),
                base_size: 16,
                revision: "rev-1".into(),
                normalization_contract_sha256: binding.contract_sha256,
            },
            &MaskSpec::unmasked(16, 16),
        )
        .expect("valid input");

        let mut key = EncoderPrefixKey {
            contract_version: ENCODER_STATE_CONTRACT_VERSION,
            input,
            model: ModelKey {
                selection: OcrModelSelection::UnlimitedOcr { v2: false },
                weights_sha256: sha256_hex(b"weights"),
                architecture_revision: "rev-1".into(),
            },
            authority: SharingAuthorityKey {
                sharing_authority: "tenant-alpha".into(),
                generation: 1,
            },
            numeric_route: NumericRouteKey::g4_sam_clip_bridge_f32(),
        };
        assert!(key.validate().is_ok());

        key.contract_version = ENCODER_STATE_CONTRACT_VERSION + 1;
        assert!(matches!(
            key.validate(),
            Err(EncoderStateError::UnsupportedContractVersion { .. })
        ));
    }
}
