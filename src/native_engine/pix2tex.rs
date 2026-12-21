//! Pure-Rust, zero-`unsafe` pix2tex (`lukas-blecher/LaTeX-OCR v0.0.1`)
//! mathematical formula → LaTeX recognition engine (FrankenOS audit #24).
//!
//! Architecture (pinned to `lukas-blecher/LaTeX-OCR v0.0.1`, MIT):
//! * **Preprocess**: Grayscale (alpha composited over white), contrast stretch,
//!   auto-invert dark backgrounds, tight-crop ink bbox, resize/pad within
//!   `[min, max]` (`[32..672] × [32..192]`) to a multiple of 32 with white pad,
//!   normalize `(px / 255.0 - 0.7931) / 0.1738` → `[1, H, W]`.
//! * **Encoder (`ResNetV2 [2, 3, 7] + HybridViT`)**: Weight-standardized
//!   (`StdConv2dSame`, `eps=1e-6`) ResNetV2 stem (`conv 1→64 k7 s2` + GN32 +
//!   ReLU + TF-SAME `-∞` max-pool k3 s2) + 3 post-act bottleneck stages
//!   (`[2, 3, 7]`, strides `[1, 2, 2]`, widths `256/512/1024`) → `1×1` proj
//!   `1024→256` + `cls_token` + crop-indexed learned `pos_embed` (`12×42`) →
//!   4 pre-LN (`eps=1e-6`) ViT blocks (8×32, fused QKV, exact-erf GELU MLP
//!   1024) → final LayerNorm (`eps=1e-6`).
//! * **Decoder (`x-transformers`, 4 layers)**: `token_emb` (`[8000, 256]`,
//!   scale 1.0) + `pos_emb` (`[512, 256]`, scale 1.0) → 4 × (pre-LN `eps=1e-5`
//!   causal KV-cached self-attn, pre-LN pre-projected cross-attn, pre-LN GEGLU
//!   FFN `256→2048→1024→256`), with biased GLU `on_attn` out-projections
//!   (`a * σ(b)`) → final LayerNorm (`eps=1e-5`) → `to_logits` (`[8000, 256]`).
//! * **Decode contract**: `pad=0`, `bos=1`, `eos=2`, greedy `temperature=0.0`,
//!   `max_seq_len=512`.
//! * **Tokenizer**: `tokenizer.json` BPE vocab (`[PAD]=0, [BOS]=1, [EOS]=2`) +
//!   upstream `token2str` / LaTeX `post_process`.

#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet};
use std::path::Path;

use image::{DynamicImage, GenericImageView, Rgb, RgbImage};
use serde::Deserialize;

use crate::error::{FocrError, FocrResult};
use crate::preprocess::pil_resample;

use super::nn;
use super::sampler;
use super::tensor::{Mat, QInt8};
use super::vision_sam::Linear;
use super::weights::{DType, Weights};

/// Pinned `lukas-blecher/LaTeX-OCR v0.0.1` maximum height (12 patches × 16).
pub const DEFAULT_MAX_H: usize = 192;
/// Pinned `lukas-blecher/LaTeX-OCR v0.0.1` maximum width (42 patches × 16).
pub const DEFAULT_MAX_W: usize = 672;
/// Pinned ViT patch stride (backbone total downsample).
pub const DEFAULT_PATCH_SIZE: usize = 16;
/// Pinned max generation length (`max_seq_len = 512`).
pub const DEFAULT_MAX_SEQ_LEN: usize = 512;

/// pix2tex `[PAD]` token id.
pub const PAD_TOKEN_ID: u32 = 0;
/// pix2tex `[BOS]` token id.
pub const BOS_TOKEN_ID: u32 = 1;
/// pix2tex `[EOS]` token id.
pub const EOS_TOKEN_ID: u32 = 2;

const NORM_MEAN: f32 = 0.7931;
const NORM_STD: f32 = 0.1738;
const WS_EPS: f32 = 1e-6;
const GN_EPS: f32 = 1e-5;
const ENC_LN_EPS: f32 = 1e-6;
const DEC_LN_EPS: f32 = 1e-5;

// ─────────────────────────────── Tokenizer ───────────────────────────────────

#[derive(Debug, Deserialize)]
struct RawPix2TexTokenizer {
    #[serde(default)]
    added_tokens: Vec<RawAddedToken>,
    model: RawPix2TexModel,
}

#[derive(Debug, Deserialize)]
struct RawAddedToken {
    id: u32,
    content: String,
    #[serde(default)]
    special: bool,
}

#[derive(Debug, Deserialize)]
struct RawPix2TexModel {
    vocab: HashMap<String, u32>,
}

/// Pure-Rust decoder for the pix2tex `tokenizer.json` BPE vocabulary.
#[derive(Debug, Clone)]
pub struct Pix2TexTokenizer {
    id_to_token: HashMap<u32, String>,
    special_ids: HashSet<u32>,
    vocab_len: usize,
}

impl Pix2TexTokenizer {
    /// Load `tokenizer.json` from `dir`.
    ///
    /// # Errors
    /// [`FocrError::ModelNotFound`] if `tokenizer.json` is absent or unreadable;
    /// [`FocrError::FormatMismatch`] if the JSON is malformed or missing the
    /// pinned `[PAD]=0`, `[BOS]=1`, `[EOS]=2` tokens.
    pub fn from_dir(dir: &Path) -> FocrResult<Self> {
        let path = dir.join("tokenizer.json");
        let bytes = std::fs::read(&path).map_err(|e| {
            FocrError::ModelNotFound(format!(
                "pix2tex tokenizer.json not found at {}: {e}",
                path.display()
            ))
        })?;
        Self::from_json_bytes(&bytes)
    }

    /// Parse `tokenizer.json` bytes and validate pinned pix2tex control tokens.
    ///
    /// # Errors
    /// [`FocrError::FormatMismatch`] on parse error or pinned-token mismatch.
    pub fn from_json_bytes(bytes: &[u8]) -> FocrResult<Self> {
        let raw: RawPix2TexTokenizer = serde_json::from_slice(bytes)
            .map_err(|e| FocrError::FormatMismatch(format!("pix2tex tokenizer.json parse: {e}")))?;
        let mut id_to_token =
            HashMap::with_capacity(raw.model.vocab.len() + raw.added_tokens.len());
        for (tok, id) in &raw.model.vocab {
            id_to_token.insert(*id, tok.clone());
        }
        let mut special_ids = HashSet::new();
        for at in &raw.added_tokens {
            id_to_token.insert(at.id, at.content.clone());
            if at.special {
                special_ids.insert(at.id);
            }
        }
        // Validate pinned pix2tex special tokens so foreign tokenizers fail loud.
        for (id, expected) in [
            (PAD_TOKEN_ID, "[PAD]"),
            (BOS_TOKEN_ID, "[BOS]"),
            (EOS_TOKEN_ID, "[EOS]"),
        ] {
            match id_to_token.get(&id).map(String::as_str) {
                Some(got) if got == expected => {
                    special_ids.insert(id);
                }
                got => {
                    return Err(FocrError::FormatMismatch(format!(
                        "pix2tex tokenizer.json maps id {id} to {got:?}, expected {expected:?}"
                    )));
                }
            }
        }
        let vocab_len = id_to_token.len();
        Ok(Self {
            id_to_token,
            special_ids,
            vocab_len,
        })
    }

    /// Number of entries in the loaded token table.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.vocab_len
    }

    /// Lookup the literal token string for `id`.
    #[must_use]
    pub fn id_to_token(&self, id: u32) -> Option<&str> {
        self.id_to_token.get(&id).map(String::as_str)
    }

    /// Decode generated token IDs into raw LaTeX (upstream `token2str`
    /// semantics: skip specials, stop at EOS if encountered after BOS, replace
    /// `Ġ` with ASCII space, trim).
    ///
    /// # Errors
    /// [`FocrError::FormatMismatch`] if an emitted token id is not in the vocab.
    pub fn decode_raw(&self, ids: &[u32]) -> FocrResult<String> {
        let mut out = String::new();
        for (idx, &id) in ids.iter().enumerate() {
            if id == EOS_TOKEN_ID && idx > 0 {
                break;
            }
            if self.special_ids.contains(&id) {
                continue;
            }
            let tok = self.id_to_token.get(&id).ok_or_else(|| {
                FocrError::FormatMismatch(format!("pix2tex decode: unknown token id {id}"))
            })?;
            for ch in tok.chars() {
                if ch == 'Ġ' {
                    out.push(' ');
                } else {
                    out.push(ch);
                }
            }
        }
        Ok(out.trim().to_string())
    }

    /// Decode and apply upstream-style LaTeX whitespace normalization.
    ///
    /// # Errors
    /// See [`Self::decode_raw`].
    pub fn decode(&self, ids: &[u32]) -> FocrResult<String> {
        let raw = self.decode_raw(ids)?;
        Ok(post_process_latex(&raw))
    }
}

/// Clean redundant BPE spacing around LaTeX braces and sub/superscript
/// operators without altering mathematical tokens.
#[must_use]
pub fn post_process_latex(s: &str) -> String {
    // Collapse consecutive ASCII spaces first.
    let mut collapsed = String::with_capacity(s.len());
    let mut prev_space = false;
    for ch in s.trim().chars() {
        if ch == ' ' {
            if !prev_space {
                collapsed.push(' ');
                prev_space = true;
            }
        } else {
            collapsed.push(ch);
            prev_space = false;
        }
    }
    // Remove spaces immediately before closing delimiters or after opening `{`,
    // and spaces around `^` / `_` (matching pix2tex `post_process` cleanup).
    let chars: Vec<char> = collapsed.chars().collect();
    let mut out = String::with_capacity(collapsed.len());
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if c == ' ' {
            let prev = out.chars().last();
            let next = chars.get(i + 1).copied();
            let drop_space = matches!(prev, Some('{' | '^' | '_' | '(' | '['))
                || matches!(next, Some('}' | '^' | '_' | ')' | ']' | ',' | '.'));
            if drop_space {
                i += 1;
                continue;
            }
        }
        out.push(c);
        i += 1;
    }
    out
}

// ─────────────────────────────── Config ──────────────────────────────────────

/// Per-stage ResNetV2 geometry inferred from the weight directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StageSpec {
    pub blocks: usize,
    pub in_ch: usize,
    pub mid_ch: usize,
    pub out_ch: usize,
    pub stride: usize,
}

/// Inferred and strictly validated pix2tex model geometry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pix2TexConfig {
    pub stem_ch: usize,
    pub stem_k: usize,
    pub stages: Vec<StageSpec>,
    pub patch_size: usize,
    pub pos_rows: usize,
    pub pos_cols: usize,
    pub max_h: usize,
    pub max_w: usize,
    pub dim: usize,
    pub enc_depth: usize,
    pub enc_heads: usize,
    pub enc_head_dim: usize,
    pub enc_mlp_dim: usize,
    pub dec_depth: usize,
    pub dec_inner: usize,
    pub dec_heads: usize,
    pub dec_head_dim: usize,
    pub dec_ff_hidden: usize,
    pub vocab_size: usize,
    pub max_seq_len: usize,
}

impl Pix2TexConfig {
    /// Infer and strictly validate pix2tex geometry from `weights`.
    ///
    /// # Errors
    /// [`FocrError::FormatMismatch`] if required tensors are missing, have
    /// incompatible shapes, or belong to a different model family.
    pub fn from_weights(weights: &Weights) -> FocrResult<Self> {
        let b = "encoder.patch_embed.backbone.";
        let stem_rec = require_record(weights, &format!("{b}stem.conv.weight"))?;
        if stem_rec.shape.len() != 4
            || stem_rec.shape[1] != 1
            || stem_rec.shape[2] != stem_rec.shape[3]
        {
            return Err(FocrError::FormatMismatch(format!(
                "pix2tex: stem.conv.weight must be [out, 1, k, k], got {:?}",
                stem_rec.shape
            )));
        }
        let stem_ch = stem_rec.shape[0];
        let stem_k = stem_rec.shape[2];

        // Discover contiguous ResNetV2 stages and blocks.
        let num_stages = count_contiguous_prefix(
            weights,
            &format!("{b}stages."),
            ".blocks.0.conv1.weight",
            "pix2tex backbone stages",
        )?;
        let mut stages = Vec::with_capacity(num_stages);
        let mut prev_out = stem_ch;
        let mut total_stride = 4usize; // stem conv s2 + max-pool s2
        for s in 0..num_stages {
            let stage_prefix = format!("{b}stages.{s}.blocks.");
            let blocks = count_contiguous_prefix(
                weights,
                &stage_prefix,
                ".conv1.weight",
                "pix2tex backbone blocks",
            )?;
            let c1 = require_record(weights, &format!("{stage_prefix}0.conv1.weight"))?;
            let c3 = require_record(weights, &format!("{stage_prefix}0.conv3.weight"))?;
            if c1.shape.len() != 4 || c3.shape.len() != 4 {
                return Err(FocrError::FormatMismatch(format!(
                    "pix2tex: stage {s} block 0 conv weights must be rank 4"
                )));
            }
            let in_ch = c1.shape[1];
            let mid_ch = c1.shape[0];
            let out_ch = c3.shape[0];
            if in_ch != prev_out {
                return Err(FocrError::FormatMismatch(format!(
                    "pix2tex: stage {s} in_ch {in_ch} != previous stage out_ch {prev_out}"
                )));
            }
            let stride = if s == 0 { 1 } else { 2 };
            total_stride = total_stride.checked_mul(stride).ok_or_else(|| {
                FocrError::FormatMismatch("pix2tex: backbone stride overflow".to_string())
            })?;
            stages.push(StageSpec {
                blocks,
                in_ch,
                mid_ch,
                out_ch,
                stride,
            });
            prev_out = out_ch;
        }
        let patch_size = total_stride;
        let backbone_out = prev_out;

        let proj_rec = require_record(weights, "encoder.patch_embed.proj.weight")?;
        if proj_rec.shape.len() != 4
            || proj_rec.shape[1] != backbone_out
            || proj_rec.shape[2] != 1
            || proj_rec.shape[3] != 1
        {
            return Err(FocrError::FormatMismatch(format!(
                "pix2tex: patch_embed.proj.weight shape {:?} expected [dim, {backbone_out}, 1, 1]",
                proj_rec.shape
            )));
        }
        let dim = proj_rec.shape[0];

        let pos_rec = require_record(weights, "encoder.pos_embed")?;
        if pos_rec.shape.len() != 3 || pos_rec.shape[0] != 1 || pos_rec.shape[2] != dim {
            return Err(FocrError::FormatMismatch(format!(
                "pix2tex: encoder.pos_embed shape {:?} expected [1, 1+R*C, {dim}]",
                pos_rec.shape
            )));
        }
        let pos_patches = pos_rec.shape[1].checked_sub(1).ok_or_else(|| {
            FocrError::FormatMismatch(
                "pix2tex: encoder.pos_embed must have at least 2 entries".into(),
            )
        })?;
        let (pos_rows, pos_cols) = resolve_pos_grid(pos_patches)?;
        let max_h = pos_rows * patch_size;
        let max_w = pos_cols * patch_size;

        let enc_depth = count_contiguous_prefix(
            weights,
            "encoder.blocks.",
            ".norm1.weight",
            "pix2tex ViT blocks",
        )?;
        let enc_fc1 = require_record(weights, "encoder.blocks.0.mlp.fc1.weight")?;
        if enc_fc1.shape.len() != 2 || enc_fc1.shape[1] != dim {
            return Err(FocrError::FormatMismatch(format!(
                "pix2tex: encoder.blocks.0.mlp.fc1.weight shape {:?} expected [mlp, {dim}]",
                enc_fc1.shape
            )));
        }
        let enc_mlp_dim = enc_fc1.shape[0];
        let enc_heads = choose_heads(dim, 32)?;
        let enc_head_dim = dim / enc_heads;

        // Decoder geometry.
        let tok_rec = require_record(weights, "decoder.net.token_emb.weight")?;
        if tok_rec.shape.len() != 2 || tok_rec.shape[1] != dim {
            return Err(FocrError::FormatMismatch(format!(
                "pix2tex: decoder.net.token_emb.weight shape {:?} expected [vocab, {dim}]",
                tok_rec.shape
            )));
        }
        let vocab_size = tok_rec.shape[0];
        if vocab_size < 3 {
            return Err(FocrError::FormatMismatch(format!(
                "pix2tex: vocab_size {vocab_size} must be >= 3"
            )));
        }

        let dpos_rec = require_record(weights, "decoder.net.pos_emb.emb.weight")?;
        if dpos_rec.shape.len() != 2 || dpos_rec.shape[1] != dim || dpos_rec.shape[0] < 2 {
            return Err(FocrError::FormatMismatch(format!(
                "pix2tex: decoder.net.pos_emb.emb.weight shape {:?} expected [max_seq>=2, {dim}]",
                dpos_rec.shape
            )));
        }
        let max_seq_len = dpos_rec.shape[0];

        let total_sublayers = count_contiguous_prefix(
            weights,
            "decoder.net.attn_layers.layers.",
            ".0.weight",
            "pix2tex decoder sublayers",
        )?;
        if total_sublayers == 0 || !total_sublayers.is_multiple_of(3) {
            return Err(FocrError::FormatMismatch(format!(
                "pix2tex: decoder sublayer count {total_sublayers} must be a non-zero multiple of 3"
            )));
        }
        let dec_depth = total_sublayers / 3;

        let q0 = require_record(weights, "decoder.net.attn_layers.layers.0.1.to_q.weight")?;
        if q0.shape.len() != 2 || q0.shape[1] != dim {
            return Err(FocrError::FormatMismatch(format!(
                "pix2tex: decoder to_q.weight shape {:?} expected [inner, {dim}]",
                q0.shape
            )));
        }
        let dec_inner = q0.shape[0];
        let dec_heads = choose_heads(dec_inner, 64)?;
        let dec_head_dim = dec_inner / dec_heads;

        let ff0 = require_record(
            weights,
            "decoder.net.attn_layers.layers.2.1.net.0.proj.weight",
        )?;
        if ff0.shape.len() != 2 || ff0.shape[1] != dim || !ff0.shape[0].is_multiple_of(2) {
            return Err(FocrError::FormatMismatch(format!(
                "pix2tex: decoder GEGLU proj shape {:?} expected [2*ff, {dim}]",
                ff0.shape
            )));
        }
        let dec_ff_hidden = ff0.shape[0] / 2;

        // Verify untied output head exists and matches [vocab_size, dim].
        let head_rec = require_record(weights, "decoder.net.to_logits.weight")?;
        if head_rec.shape != [vocab_size, dim] {
            return Err(FocrError::FormatMismatch(format!(
                "pix2tex: decoder.net.to_logits.weight shape {:?} expected [{vocab_size}, {dim}]",
                head_rec.shape
            )));
        }

        Ok(Self {
            stem_ch,
            stem_k,
            stages,
            patch_size,
            pos_rows,
            pos_cols,
            max_h,
            max_w,
            dim,
            enc_depth,
            enc_heads,
            enc_head_dim,
            enc_mlp_dim,
            dec_depth,
            dec_inner,
            dec_heads,
            dec_head_dim,
            dec_ff_hidden,
            vocab_size,
            max_seq_len,
        })
    }
}

fn resolve_pos_grid(pos_patches: usize) -> FocrResult<(usize, usize)> {
    // Pinned lukas-blecher/LaTeX-OCR v0.0.1: max_h=192 (12), max_w=672 (42).
    if pos_patches == 12 * 42 {
        return Ok((12, 42));
    }
    let root = (pos_patches as f64).sqrt().round() as usize;
    if root > 0 && root.checked_mul(root) == Some(pos_patches) {
        return Ok((root, root));
    }
    // Support rectangular test grids (e.g. 2x4 = 8) where cols >= rows.
    for r in (1..=root).rev() {
        if pos_patches.is_multiple_of(r) {
            return Ok((r, pos_patches / r));
        }
    }
    Err(FocrError::FormatMismatch(format!(
        "pix2tex: cannot factor encoder.pos_embed patch count {pos_patches}"
    )))
}

fn require_record<'a>(
    weights: &'a Weights,
    name: &str,
) -> FocrResult<&'a super::weights::TensorRecord> {
    weights.record(name).ok_or_else(|| {
        FocrError::FormatMismatch(format!(
            "pix2tex: required tensor {name:?} missing from weights (wrong model family or truncated artifact)"
        ))
    })
}

fn choose_heads(dim: usize, preferred_head_dim: usize) -> FocrResult<usize> {
    if dim == 0 {
        return Err(FocrError::FormatMismatch(
            "pix2tex: attention dimension must be non-zero".to_string(),
        ));
    }
    if dim.is_multiple_of(preferred_head_dim) {
        return Ok(dim / preferred_head_dim);
    }
    for hd in [32usize, 16, 8, 4, 2, 1] {
        if dim.is_multiple_of(hd) {
            return Ok(dim / hd);
        }
    }
    Ok(1)
}

fn choose_gn_groups(ch: usize) -> usize {
    for g in [32usize, 16, 8, 4, 2, 1] {
        if ch.is_multiple_of(g) {
            return g;
        }
    }
    1
}

fn count_contiguous_prefix(
    weights: &Weights,
    prefix: &str,
    suffix: &str,
    label: &str,
) -> FocrResult<usize> {
    let mut max_seen: Option<usize> = None;
    for name in weights.names() {
        let Some(rest) = name.strip_prefix(prefix) else {
            continue;
        };
        let Some((idx_str, _)) = rest.split_once('.') else {
            continue;
        };
        if let Ok(idx) = idx_str.parse::<usize>() {
            max_seen = Some(max_seen.map_or(idx, |m| m.max(idx)));
        }
    }
    let Some(last) = max_seen else {
        return Err(FocrError::FormatMismatch(format!(
            "{label}: no tensors found under prefix {prefix:?}"
        )));
    };
    let count = last + 1;
    for i in 0..count {
        let probe = format!("{prefix}{i}{suffix}");
        if weights.record(&probe).is_none() {
            return Err(FocrError::FormatMismatch(format!(
                "{label}: missing index {i} tensor {probe:?} (expected 0..{count})"
            )));
        }
    }
    Ok(count)
}

// ────────────────────────────── Preprocess ───────────────────────────────────

/// Preprocessed pix2tex grayscale tensor ready for [`encode`].
#[derive(Debug, Clone)]
pub struct PreprocessedFormula {
    /// Normalized `(px / 255.0 - 0.7931) / 0.1738` flat `[1, height, width]`.
    pub pixels: Vec<f32>,
    /// Padded height (multiple of `patch_size`, `<= max_h`).
    pub height: usize,
    /// Padded width (multiple of `patch_size`, `<= max_w`).
    pub width: usize,
}

/// Preprocess a formula image matching upstream `pix2tex` (`pad` + `minmax_size`
/// + `Normalize(0.7931, 0.1738)`).
///
/// # Errors
/// [`FocrError::InputDecode`] on zero-dimension images or invalid bounds.
pub fn preprocess_image(
    img: &DynamicImage,
    max_h: usize,
    max_w: usize,
    patch_size: usize,
) -> FocrResult<PreprocessedFormula> {
    let (w_u32, h_u32) = img.dimensions();
    if w_u32 == 0 || h_u32 == 0 || max_h == 0 || max_w == 0 || patch_size == 0 {
        return Err(FocrError::InputDecode(format!(
            "pix2tex preprocess: invalid dimensions {w_u32}x{h_u32} (bounds {max_w}x{max_h}, patch {patch_size})"
        )));
    }
    let w = w_u32 as usize;
    let h = h_u32 as usize;

    // 1. Alpha-aware grayscale conversion (composite transparent pixels over white).
    let rgba = img.to_rgba8();
    let raw = rgba.as_raw();
    let mut gray = vec![0u8; w * h];
    for idx in 0..(w * h) {
        let r = f32::from(raw[idx * 4]);
        let g = f32::from(raw[idx * 4 + 1]);
        let b = f32::from(raw[idx * 4 + 2]);
        let a = f32::from(raw[idx * 4 + 3]) / 255.0;
        // Standard ITU-R BT.601 luma (matches Pillow `.convert('L')`), composited on white.
        let luma = 0.299 * r + 0.587 * g + 0.114 * b;
        let comp = luma * a + 255.0 * (1.0 - a);
        gray[idx] = comp.round().clamp(0.0, 255.0) as u8;
    }

    // 2. Contrast stretch to full [0, 255] range (matching pix2tex `pad()`).
    let (mut min_v, mut max_v) = (255u8, 0u8);
    for &p in &gray {
        min_v = min_v.min(p);
        max_v = max_v.max(p);
    }
    if max_v > min_v {
        let span = f32::from(max_v - min_v);
        for p in &mut gray {
            let stretched = (f32::from(*p - min_v) / span * 255.0).round();
            *p = stretched.clamp(0.0, 255.0) as u8;
        }
    }

    // 3. Auto-invert dark-background formula images (ink must be dark on white).
    let sum: u64 = gray.iter().map(|&p| u64::from(p)).sum();
    let mean = sum as f64 / gray.len() as f64;
    if mean <= 128.0 {
        for p in &mut gray {
            *p = 255 - *p;
        }
    }

    // 4. Tight-crop ink bounding box (`pixel < 200`).
    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0usize, 0usize);
    for y in 0..h {
        let row_off = y * w;
        for x in 0..w {
            if gray[row_off + x] < 200 {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x + 1);
                y1 = y1.max(y + 1);
            }
        }
    }
    let (cw, ch, cropped) = if x0 < x1 && y0 < y1 {
        let cw = x1 - x0;
        let ch = y1 - y0;
        let mut buf = vec![255u8; cw * ch];
        for y in 0..ch {
            let src = (y0 + y) * w + x0;
            buf[y * cw..(y + 1) * cw].copy_from_slice(&gray[src..src + cw]);
        }
        (cw, ch, buf)
    } else {
        (w, h, gray)
    };

    // 5. Resize proportionally if larger than (max_w, max_h) using Pillow bilinear.
    let (rw, rh, resized) = if cw > max_w || ch > max_h {
        let scale = (max_w as f64 / cw as f64).min(max_h as f64 / ch as f64);
        let nw = ((cw as f64 * scale).round() as usize).clamp(1, max_w);
        let nh = ((ch as f64 * scale).round() as usize).clamp(1, max_h);
        let mut rgb = RgbImage::new(cw as u32, ch as u32);
        for y in 0..ch {
            for x in 0..cw {
                let v = cropped[y * cw + x];
                rgb.put_pixel(x as u32, y as u32, Rgb([v, v, v]));
            }
        }
        let r = pil_resample::resize_bilinear(&rgb, nw as u32, nh as u32);
        let mut out = vec![0u8; nw * nh];
        let raw_r = r.as_raw();
        for i in 0..(nw * nh) {
            out[i] = raw_r[i * 3];
        }
        (nw, nh, out)
    } else {
        (cw, ch, cropped)
    };

    // 6. Pad right/bottom with white (255) to a multiple of div (32 for full
    // pix2tex, or `patch_size` for small micro test fixtures), clamped to max.
    let pad_div = if max_h >= 32 && max_w >= 32 && patch_size <= 32 {
        32
    } else {
        patch_size
    };
    let out_w = (rw.max(pad_div).div_ceil(pad_div) * pad_div).min(max_w);
    let out_h = (rh.max(pad_div).div_ceil(pad_div) * pad_div).min(max_h);
    let mut padded = vec![255u8; out_w * out_h];
    let copy_h = rh.min(out_h);
    let copy_w = rw.min(out_w);
    for y in 0..copy_h {
        padded[y * out_w..y * out_w + copy_w].copy_from_slice(&resized[y * rw..y * rw + copy_w]);
    }

    // 7. Normalize: (px / 255.0 - 0.7931) / 0.1738.
    let pixels: Vec<f32> = padded
        .iter()
        .map(|&p| (f32::from(p) / 255.0 - NORM_MEAN) / NORM_STD)
        .collect();

    Ok(PreprocessedFormula {
        pixels,
        height: out_h,
        width: out_w,
    })
}

// ─────────────────────────────── Weights ─────────────────────────────────────

/// Weight standardization matching timm's `StdConv2dSame` (`eps = 1e-6`).
/// Standardizes each output channel `[in_ch * k * k]` to zero mean and unit
/// population variance.
fn weight_standardize(w: &mut [f32], out_ch: usize, fan_in: usize) {
    for o in 0..out_ch {
        let slice = &mut w[o * fan_in..(o + 1) * fan_in];
        let n = fan_in as f64;
        let mean = slice.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
        let var = slice
            .iter()
            .map(|&v| {
                let d = f64::from(v) - mean;
                d * d
            })
            .sum::<f64>()
            / n;
        let inv_std = 1.0 / (var + f64::from(WS_EPS)).sqrt();
        for v in slice.iter_mut() {
            *v = ((f64::from(*v) - mean) * inv_std) as f32;
        }
    }
}

struct Feature {
    data: Vec<f32>,
    ch: usize,
    h: usize,
    w: usize,
}

struct ConvGn {
    w: Vec<f32>,
    out_ch: usize,
    in_ch: usize,
    k: usize,
    stride: usize,
    groups: usize,
    gn_w: Vec<f32>,
    gn_b: Vec<f32>,
}

impl ConvGn {
    fn apply(&self, x: &Feature, relu: bool) -> FocrResult<Feature> {
        let (padded, ph, pw) = nn::tf_same_pad(
            &x.data,
            1,
            x.ch,
            x.h,
            x.w,
            self.k,
            self.k,
            self.stride,
            self.stride,
            0.0,
        );
        let (oh, ow) = (x.h.div_ceil(self.stride), x.w.div_ceil(self.stride));
        let mut data = nn::conv2d(
            &padded,
            &self.w,
            None,
            1,
            self.in_ch,
            ph,
            pw,
            self.k,
            self.k,
            oh,
            ow,
            self.stride,
            self.stride,
            self.out_ch,
        );
        nn::group_norm(
            &mut data,
            1,
            self.out_ch,
            oh * ow,
            self.groups,
            GN_EPS,
            &self.gn_w,
            &self.gn_b,
            relu,
        )?;
        Ok(Feature {
            data,
            ch: self.out_ch,
            h: oh,
            w: ow,
        })
    }
}

struct Bottleneck {
    conv1: ConvGn,
    conv2: ConvGn,
    conv3: ConvGn,
    downsample: Option<ConvGn>,
}

impl Bottleneck {
    fn apply(&self, x: &Feature) -> FocrResult<Feature> {
        let shortcut = match &self.downsample {
            Some(d) => d.apply(x, false)?,
            None => Feature {
                data: x.data.clone(),
                ch: x.ch,
                h: x.h,
                w: x.w,
            },
        };
        let h = self.conv1.apply(x, true)?;
        let h = self.conv2.apply(&h, true)?;
        let mut h = self.conv3.apply(&h, false)?;
        if h.data.len() != shortcut.data.len() {
            return Err(FocrError::FormatMismatch(format!(
                "pix2tex bottleneck: residual len {} != shortcut len {}",
                h.data.len(),
                shortcut.data.len()
            )));
        }
        for (a, b) in h.data.iter_mut().zip(shortcut.data.iter()) {
            *a = (*a + b).max(0.0);
        }
        Ok(h)
    }
}

struct Ln {
    w: Vec<f32>,
    b: Vec<f32>,
}

impl Ln {
    fn build(weights: &Weights, prefix: &str, dim: usize) -> FocrResult<Self> {
        let wn = format!("{prefix}.weight");
        let bn = format!("{prefix}.bias");
        let wrec = require_record(weights, &wn)?;
        let brec = require_record(weights, &bn)?;
        if wrec.shape != [dim] || brec.shape != [dim] {
            return Err(FocrError::FormatMismatch(format!(
                "pix2tex: layernorm {prefix:?} shapes ({:?}, {:?}) != ([{dim}], [{dim}])",
                wrec.shape, brec.shape
            )));
        }
        Ok(Self {
            w: weights.vec(&wn)?,
            b: weights.vec(&bn)?,
        })
    }
}

struct VitBlock {
    ln1: Ln,
    qkv: Linear,
    proj: Linear,
    ln2: Ln,
    fc1: Linear,
    fc2: Linear,
}

/// Hydrated pix2tex ResNetV2 + HybridViT encoder weights (with `StdConv2dSame`
/// weight standardization pre-folded once at hydration).
pub struct Pix2TexEncoderW {
    pub cfg: Pix2TexConfig,
    stem: ConvGn,
    stages: Vec<Vec<Bottleneck>>,
    patch_proj: Linear,
    cls_token: Vec<f32>,
    pos_embed: Vec<f32>,
    blocks: Vec<VitBlock>,
    final_ln: Ln,
}

impl Pix2TexEncoderW {
    /// Hydrate and strictly validate all encoder tensors from `weights`.
    ///
    /// # Errors
    /// [`FocrError::FormatMismatch`] on missing or mis-shaped tensors.
    pub fn build(weights: &Weights, cfg: Pix2TexConfig) -> FocrResult<Self> {
        let b = "encoder.patch_embed.backbone.";
        let load_conv_gn = |conv: String,
                            norm: String,
                            out_ch: usize,
                            in_ch: usize,
                            k: usize,
                            stride: usize|
         -> FocrResult<ConvGn> {
            let rec = require_record(weights, &conv)?;
            if rec.shape != [out_ch, in_ch, k, k] {
                return Err(FocrError::FormatMismatch(format!(
                    "pix2tex: conv {conv:?} shape {:?} != [{out_ch}, {in_ch}, {k}, {k}]",
                    rec.shape
                )));
            }
            let nw = require_record(weights, &format!("{norm}.weight"))?;
            let nb = require_record(weights, &format!("{norm}.bias"))?;
            if nw.shape != [out_ch] || nb.shape != [out_ch] {
                return Err(FocrError::FormatMismatch(format!(
                    "pix2tex: norm {norm:?} shapes ({:?}, {:?}) != ([{out_ch}], [{out_ch}])",
                    nw.shape, nb.shape
                )));
            }
            let mut w = weights.vec(&conv)?;
            weight_standardize(&mut w, out_ch, in_ch * k * k);
            Ok(ConvGn {
                w,
                out_ch,
                in_ch,
                k,
                stride,
                groups: choose_gn_groups(out_ch),
                gn_w: weights.vec(&format!("{norm}.weight"))?,
                gn_b: weights.vec(&format!("{norm}.bias"))?,
            })
        };

        let stem = load_conv_gn(
            format!("{b}stem.conv.weight"),
            format!("{b}stem.norm"),
            cfg.stem_ch,
            1,
            cfg.stem_k,
            2,
        )?;

        let mut stages = Vec::with_capacity(cfg.stages.len());
        for (s, st) in cfg.stages.iter().enumerate() {
            let mut blocks = Vec::with_capacity(st.blocks);
            for blk in 0..st.blocks {
                let p = format!("{b}stages.{s}.blocks.{blk}.");
                let (in_ch, stride) = if blk == 0 {
                    (st.in_ch, st.stride)
                } else {
                    (st.out_ch, 1)
                };
                let ds_name = format!("{p}downsample.conv.weight");
                let downsample = if weights.record(&ds_name).is_some() {
                    Some(load_conv_gn(
                        ds_name,
                        format!("{p}downsample.norm"),
                        st.out_ch,
                        in_ch,
                        1,
                        stride,
                    )?)
                } else if blk == 0 && (in_ch != st.out_ch || stride != 1) {
                    return Err(FocrError::FormatMismatch(format!(
                        "pix2tex: missing required downsample {ds_name:?}"
                    )));
                } else {
                    None
                };
                blocks.push(Bottleneck {
                    conv1: load_conv_gn(
                        format!("{p}conv1.weight"),
                        format!("{p}norm1"),
                        st.mid_ch,
                        in_ch,
                        1,
                        1,
                    )?,
                    conv2: load_conv_gn(
                        format!("{p}conv2.weight"),
                        format!("{p}norm2"),
                        st.mid_ch,
                        st.mid_ch,
                        3,
                        stride,
                    )?,
                    conv3: load_conv_gn(
                        format!("{p}conv3.weight"),
                        format!("{p}norm3"),
                        st.out_ch,
                        st.mid_ch,
                        1,
                        1,
                    )?,
                    downsample,
                });
            }
            stages.push(blocks);
        }

        let backbone_out = cfg.stages.last().map_or(cfg.stem_ch, |s| s.out_ch);
        let d = cfg.dim;
        let load_lin = |wn: String, bn: String, out: usize, in_: usize| -> FocrResult<Linear> {
            let rec = require_record(weights, &wn)?;
            let expected_elems = out * in_;
            let actual_elems: usize = rec.shape.iter().product();
            if actual_elems != expected_elems {
                return Err(FocrError::FormatMismatch(format!(
                    "pix2tex: tensor {wn:?} shape {:?} ({actual_elems} elems) != {out}*{in_}",
                    rec.shape
                )));
            }
            let brec = require_record(weights, &bn)?;
            if brec.shape != [out] {
                return Err(FocrError::FormatMismatch(format!(
                    "pix2tex: bias {bn:?} shape {:?} != [{out}]",
                    brec.shape
                )));
            }
            Linear::from_row_major(&weights.vec(&wn)?, weights.vec(&bn)?, out, in_)
        };

        let patch_proj = load_lin(
            "encoder.patch_embed.proj.weight".to_string(),
            "encoder.patch_embed.proj.bias".to_string(),
            d,
            backbone_out,
        )?;
        let cls_rec = require_record(weights, "encoder.cls_token")?;
        if cls_rec.shape.iter().product::<usize>() != d {
            return Err(FocrError::FormatMismatch(format!(
                "pix2tex: encoder.cls_token shape {:?} != [1, 1, {d}]",
                cls_rec.shape
            )));
        }
        let cls_token = weights.vec("encoder.cls_token")?;
        let pos_embed = weights.vec("encoder.pos_embed")?;

        let mut blocks = Vec::with_capacity(cfg.enc_depth);
        for i in 0..cfg.enc_depth {
            let p = format!("encoder.blocks.{i}.");
            blocks.push(VitBlock {
                ln1: Ln::build(weights, &format!("{p}norm1"), d)?,
                qkv: load_lin(
                    format!("{p}attn.qkv.weight"),
                    format!("{p}attn.qkv.bias"),
                    3 * d,
                    d,
                )?,
                proj: load_lin(
                    format!("{p}attn.proj.weight"),
                    format!("{p}attn.proj.bias"),
                    d,
                    d,
                )?,
                ln2: Ln::build(weights, &format!("{p}norm2"), d)?,
                fc1: load_lin(
                    format!("{p}mlp.fc1.weight"),
                    format!("{p}mlp.fc1.bias"),
                    cfg.enc_mlp_dim,
                    d,
                )?,
                fc2: load_lin(
                    format!("{p}mlp.fc2.weight"),
                    format!("{p}mlp.fc2.bias"),
                    d,
                    cfg.enc_mlp_dim,
                )?,
            });
        }
        let final_ln = Ln::build(weights, "encoder.norm", d)?;

        Ok(Self {
            cfg,
            stem,
            stages,
            patch_proj,
            cls_token,
            pos_embed,
            blocks,
            final_ln,
        })
    }
}

/// Linear projection supporting both high-precision row-major f32 (avoiding
/// cold-load transpose copies and accelerating m=1 decode via parallel GEMV)
/// and zero-copy per-output-channel symmetric int8 (`QInt8`).
enum ProjW {
    F32 {
        w: Vec<f32>,
        bias: Option<Vec<f32>>,
        out: usize,
        in_: usize,
    },
    Int8 {
        w: QInt8,
        bias: Option<Vec<f32>>,
    },
}

impl ProjW {
    fn build(
        weights: &Weights,
        w_name: &str,
        b_name: Option<&str>,
        out: usize,
        in_: usize,
    ) -> FocrResult<Self> {
        let rec = require_record(weights, w_name)?;
        if rec.shape != [out, in_] {
            return Err(FocrError::FormatMismatch(format!(
                "pix2tex: tensor {w_name:?} shape {:?} != [{out}, {in_}]",
                rec.shape
            )));
        }
        let bias = match b_name {
            Some(bn) => {
                let brec = require_record(weights, bn)?;
                if brec.shape != [out] {
                    return Err(FocrError::FormatMismatch(format!(
                        "pix2tex: bias {bn:?} shape {:?} != [{out}]",
                        brec.shape
                    )));
                }
                Some(weights.vec(bn)?)
            }
            None => None,
        };
        if rec.dtype == DType::QInt8PerChan {
            let q = weights.qint8(w_name)?;
            Ok(Self::Int8 { w: q, bias })
        } else {
            let w = weights.vec(w_name)?;
            if w.len() != out.saturating_mul(in_) {
                return Err(FocrError::FormatMismatch(format!(
                    "pix2tex: tensor {w_name:?} len {} != {out}*{in_}",
                    w.len()
                )));
            }
            Ok(Self::F32 { w, bias, out, in_ })
        }
    }

    fn apply(&self, x: &Mat) -> FocrResult<Mat> {
        match self {
            Self::F32 { w, bias, out, in_ } => {
                if x.cols != *in_ {
                    return Err(FocrError::FormatMismatch(format!(
                        "pix2tex linear: input cols {} != expected in_features {in_}",
                        x.cols
                    )));
                }
                if x.rows == 1 {
                    let mut y = super::decoder::gemv(x.row(0), w, *out, *in_);
                    if let Some(b) = bias {
                        for (v, &bv) in y.iter_mut().zip(b.iter()) {
                            *v += bv;
                        }
                    }
                    Ok(Mat::from_vec(1, *out, y))
                } else {
                    let mut y = super::decoder::linear_no_bias(x, w, *in_, *out)?;
                    if let Some(b) = bias {
                        for r in 0..y.rows {
                            let row = y.row_mut(r);
                            for (v, &bv) in row.iter_mut().zip(b.iter()) {
                                *v += bv;
                            }
                        }
                    }
                    Ok(y)
                }
            }
            Self::Int8 { w, bias } => nn::linear_int8_dynamic(x, w, bias.as_deref()),
        }
    }
}

struct DecAttnW {
    to_q: ProjW,
    to_k: ProjW,
    to_v: ProjW,
    to_out: ProjW,
}

struct DecLayer {
    ln_a: Ln,
    self_attn: DecAttnW,
    ln_c: Ln,
    cross_attn: DecAttnW,
    ln_f: Ln,
    ff_proj: ProjW,
    ff_out: ProjW,
}

/// Hydrated pix2tex x-transformers decoder weights (supports F32 and QInt8).
pub struct Pix2TexDecoderW {
    pub cfg: Pix2TexConfig,
    token_emb: Vec<f32>,
    pos_emb: Vec<f32>,
    layers: Vec<DecLayer>,
    final_ln: Ln,
    to_logits: ProjW,
}

impl Pix2TexDecoderW {
    /// Hydrate and strictly validate all decoder tensors from `weights`.
    ///
    /// # Errors
    /// [`FocrError::FormatMismatch`] on missing or mis-shaped tensors.
    pub fn build(weights: &Weights, cfg: Pix2TexConfig) -> FocrResult<Self> {
        let d = cfg.dim;
        let inner = cfg.dec_inner;
        let token_emb = weights.vec("decoder.net.token_emb.weight")?;
        let pos_emb = weights.vec("decoder.net.pos_emb.emb.weight")?;

        let load_attn = |idx: usize| -> FocrResult<DecAttnW> {
            let p = format!("decoder.net.attn_layers.layers.{idx}.1.");
            let out_bias_name = format!("{p}to_out.0.bias");
            let out_bias = weights
                .record(&out_bias_name)
                .map(|_| out_bias_name.as_str());
            Ok(DecAttnW {
                to_q: ProjW::build(weights, &format!("{p}to_q.weight"), None, inner, d)?,
                to_k: ProjW::build(weights, &format!("{p}to_k.weight"), None, inner, d)?,
                to_v: ProjW::build(weights, &format!("{p}to_v.weight"), None, inner, d)?,
                to_out: ProjW::build(
                    weights,
                    &format!("{p}to_out.0.weight"),
                    out_bias,
                    2 * d,
                    inner,
                )?,
            })
        };

        let mut layers = Vec::with_capacity(cfg.dec_depth);
        for l in 0..cfg.dec_depth {
            let base = 3 * l;
            layers.push(DecLayer {
                ln_a: Ln::build(
                    weights,
                    &format!("decoder.net.attn_layers.layers.{base}.0"),
                    d,
                )?,
                self_attn: load_attn(base)?,
                ln_c: Ln::build(
                    weights,
                    &format!("decoder.net.attn_layers.layers.{}.0", base + 1),
                    d,
                )?,
                cross_attn: load_attn(base + 1)?,
                ln_f: Ln::build(
                    weights,
                    &format!("decoder.net.attn_layers.layers.{}.0", base + 2),
                    d,
                )?,
                ff_proj: ProjW::build(
                    weights,
                    &format!(
                        "decoder.net.attn_layers.layers.{}.1.net.0.proj.weight",
                        base + 2
                    ),
                    Some(&format!(
                        "decoder.net.attn_layers.layers.{}.1.net.0.proj.bias",
                        base + 2
                    )),
                    2 * cfg.dec_ff_hidden,
                    d,
                )?,
                ff_out: ProjW::build(
                    weights,
                    &format!("decoder.net.attn_layers.layers.{}.1.net.2.weight", base + 2),
                    Some(&format!(
                        "decoder.net.attn_layers.layers.{}.1.net.2.bias",
                        base + 2
                    )),
                    d,
                    cfg.dec_ff_hidden,
                )?,
            });
        }

        let final_ln = Ln::build(weights, "decoder.net.norm", d)?;
        let to_logits = ProjW::build(
            weights,
            "decoder.net.to_logits.weight",
            Some("decoder.net.to_logits.bias"),
            cfg.vocab_size,
            d,
        )?;

        Ok(Self {
            cfg,
            token_emb,
            pos_emb,
            layers,
            final_ln,
            to_logits,
        })
    }
}

/// Cached hydrated pix2tex encoder + decoder weights reused across formulas/batches.
pub struct Pix2TexStatics {
    pub cfg: Pix2TexConfig,
    pub encoder: Pix2TexEncoderW,
    pub decoder: Pix2TexDecoderW,
}

/// Hydrate encoder + decoder statics once from `weights`.
///
/// # Errors
/// [`FocrError::FormatMismatch`] if the artifact fails schema or shape validation.
pub fn hydrate_statics(weights: &Weights) -> FocrResult<Pix2TexStatics> {
    crate::cancel_checkpoint()?;
    let cfg = Pix2TexConfig::from_weights(weights)?;
    let encoder = Pix2TexEncoderW::build(weights, cfg.clone())?;
    let decoder = Pix2TexDecoderW::build(weights, cfg.clone())?;
    Ok(Pix2TexStatics {
        cfg,
        encoder,
        decoder,
    })
}

// ─────────────────────────────── Forward ─────────────────────────────────────

/// Run the pix2tex ResNetV2 + HybridViT encoder over normalized grayscale
/// pixels `[1, height, width]`. Returns `[1 + (h/P)*(w/P), dim]`.
///
/// # Errors
/// [`FocrError::Cancelled`], [`FocrError::Timeout`] (scratch budget), or
/// [`FocrError::FormatMismatch`] on invalid geometry.
pub fn encode(w: &Pix2TexEncoderW, pixels: &[f32], height: usize, width: usize) -> FocrResult<Mat> {
    crate::cancel_checkpoint()?;
    let cfg = &w.cfg;
    if height == 0
        || width == 0
        || !height.is_multiple_of(cfg.patch_size)
        || !width.is_multiple_of(cfg.patch_size)
        || height > cfg.max_h
        || width > cfg.max_w
    {
        return Err(FocrError::FormatMismatch(format!(
            "pix2tex encode: dimensions {height}x{width} must be non-zero multiples of {} <= {}x{}",
            cfg.patch_size, cfg.max_h, cfg.max_w
        )));
    }
    if pixels.len() != height * width {
        return Err(FocrError::FormatMismatch(format!(
            "pix2tex encode: pixel len {} != {height}*{width}",
            pixels.len()
        )));
    }

    let hp = height / cfg.patch_size;
    let wp = width / cfg.patch_size;
    let seq = 1 + hp * wp;
    let stem_elems = cfg.stem_ch * (height / 2) * (width / 2);
    let vit_elems = seq * cfg.dim * 4 + seq * cfg.enc_mlp_dim + cfg.enc_heads * seq * seq;
    let est_scratch = stem_elems
        .max(vit_elems)
        .saturating_mul(std::mem::size_of::<f32>());
    super::check_scratch_budget("pix2tex.encode", est_scratch)?;

    // ResNetV2 stem + -inf-padded maxpool.
    let x = Feature {
        data: pixels.to_vec(),
        ch: 1,
        h: height,
        w: width,
    };
    let x = w.stem.apply(&x, true)?;
    let (padded, ph, pw) =
        nn::tf_same_pad(&x.data, 1, x.ch, x.h, x.w, 3, 3, 2, 2, f32::NEG_INFINITY);
    let (oh, ow) = (x.h.div_ceil(2), x.w.div_ceil(2));
    let mut feat = Feature {
        data: nn::max_pool2d(&padded, 1, x.ch, ph, pw, 3, 2, oh, ow),
        ch: x.ch,
        h: oh,
        w: ow,
    };
    for stage in &w.stages {
        for block in stage {
            crate::cancel_checkpoint()?;
            feat = block.apply(&feat)?;
        }
    }

    // Channel-major (C, hp*wp) -> token-major [hp*wp, C] -> 1x1 proj -> [hp*wp, dim].
    let spatial = feat.h * feat.w;
    let mut tok_in = vec![0.0f32; spatial * feat.ch];
    for c in 0..feat.ch {
        for s in 0..spatial {
            tok_in[s * feat.ch + c] = feat.data[c * spatial + s];
        }
    }
    let projected = w
        .patch_proj
        .apply(&Mat::from_vec(spatial, feat.ch, tok_in))?;

    // Assemble [cls, patches...] + crop-indexed pos_embed[1 + r*pos_cols + c].
    let d = cfg.dim;
    let mut tok = Mat::from_vec(seq, d, vec![0.0f32; seq * d]);
    for c in 0..d {
        tok.data[c] = w.cls_token[c] + w.pos_embed[c];
    }
    for r in 0..feat.h {
        for c_idx in 0..feat.w {
            let t = 1 + r * feat.w + c_idx;
            let pos = (1 + r * cfg.pos_cols + c_idx) * d;
            let src = (r * feat.w + c_idx) * d;
            for dim_i in 0..d {
                tok.data[t * d + dim_i] = projected.data[src + dim_i] + w.pos_embed[pos + dim_i];
            }
        }
    }

    // ViT transformer blocks.
    let head_span = seq * cfg.enc_head_dim;
    let scale = 1.0 / (cfg.enc_head_dim as f32).sqrt();
    for blk in &w.blocks {
        crate::cancel_checkpoint()?;
        let h = nn::layer_norm(&tok, Some(&blk.ln1.w), Some(&blk.ln1.b), ENC_LN_EPS)?;
        let qkv = blk.qkv.apply(&h)?;
        let mut qf = vec![0.0f32; cfg.enc_heads * head_span];
        let mut kf = vec![0.0f32; cfg.enc_heads * head_span];
        let mut vf = vec![0.0f32; cfg.enc_heads * head_span];
        for s in 0..seq {
            let row = qkv.row(s);
            for hd in 0..cfg.enc_heads {
                let src = hd * cfg.enc_head_dim;
                let dst = hd * head_span + s * cfg.enc_head_dim;
                qf[dst..dst + cfg.enc_head_dim].copy_from_slice(&row[src..src + cfg.enc_head_dim]);
                kf[dst..dst + cfg.enc_head_dim]
                    .copy_from_slice(&row[d + src..d + src + cfg.enc_head_dim]);
                vf[dst..dst + cfg.enc_head_dim]
                    .copy_from_slice(&row[2 * d + src..2 * d + src + cfg.enc_head_dim]);
            }
        }
        let ctx = nn::sdpa(
            &qf,
            &kf,
            &vf,
            cfg.enc_heads,
            seq,
            seq,
            cfg.enc_head_dim,
            cfg.enc_head_dim,
            scale,
            false,
        );
        let mut merged = vec![0.0f32; seq * d];
        for hd in 0..cfg.enc_heads {
            for s in 0..seq {
                let src = hd * head_span + s * cfg.enc_head_dim;
                let dst = s * d + hd * cfg.enc_head_dim;
                merged[dst..dst + cfg.enc_head_dim]
                    .copy_from_slice(&ctx[src..src + cfg.enc_head_dim]);
            }
        }
        let attn = blk.proj.apply(&Mat::from_vec(seq, d, merged))?;
        add_assign(&mut tok, &attn)?;

        let h2 = nn::layer_norm(&tok, Some(&blk.ln2.w), Some(&blk.ln2.b), ENC_LN_EPS)?;
        let mut ff = blk.fc1.apply(&h2)?;
        nn::gelu(&mut ff);
        let ff = blk.fc2.apply(&ff)?;
        add_assign(&mut tok, &ff)?;
    }

    nn::layer_norm(&tok, Some(&w.final_ln.w), Some(&w.final_ln.b), ENC_LN_EPS)
}

/// Output of a pix2tex formula recognition run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pix2TexResult {
    /// Complete generated sequence starting with [`BOS_TOKEN_ID`] (`1`) and
    /// ending with [`EOS_TOKEN_ID`] (`2`) when EOS was reached.
    pub token_ids: Vec<u32>,
    /// Raw decoded token string (before LaTeX spacing cleanup).
    pub raw_latex: String,
    /// Post-processed LaTeX output.
    pub latex: String,
    /// Whether generation stopped on EOS.
    pub hit_eos: bool,
    /// Effective generation cap that governed this decode.
    pub max_new_tokens: usize,
}

#[derive(Clone, Copy)]
struct MhaShape {
    heads: usize,
    head_dim: usize,
    seq_k: usize,
    scale: f32,
}

fn single_step_mha(
    q_row: &[f32],
    k_heads: &[Vec<f32>],
    v_heads: &[Vec<f32>],
    shape: MhaShape,
    out: &mut [f32],
    scores: &mut Vec<f32>,
) {
    let MhaShape {
        heads,
        head_dim,
        seq_k,
        scale,
    } = shape;
    scores.resize(seq_k, 0.0);
    for h in 0..heads {
        let qh = &q_row[h * head_dim..(h + 1) * head_dim];
        let kh = &k_heads[h];
        let vh = &v_heads[h];
        let mut max_s = f32::NEG_INFINITY;
        for t in 0..seq_k {
            let kt = &kh[t * head_dim..(t + 1) * head_dim];
            let s = dot_f32(qh, kt) * scale;
            scores[t] = s;
            if s > max_s {
                max_s = s;
            }
        }
        let mut sum = 0.0f32;
        for s in scores.iter_mut().take(seq_k) {
            let e = (*s - max_s).exp();
            *s = e;
            sum += e;
        }
        let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
        let dst = &mut out[h * head_dim..(h + 1) * head_dim];
        dst.fill(0.0);
        for t in 0..seq_k {
            let w = scores[t] * inv;
            let vt = &vh[t * head_dim..(t + 1) * head_dim];
            for (d_val, &v_val) in dst.iter_mut().zip(vt.iter()) {
                *d_val += w * v_val;
            }
        }
    }
}

/// Apply `on_attn` linear `[inner -> 2*dim]` + GLU `a * sigmoid(b) -> [1, dim]`.
fn apply_glu_out(to_out: &ProjW, attn_inner: &[f32], inner: usize, dim: usize) -> FocrResult<Mat> {
    let o = to_out.apply(&Mat::from_vec(1, inner, attn_inner.to_vec()))?;
    let row = o.row(0);
    let mut out = vec![0.0f32; dim];
    for d in 0..dim {
        out[d] = row[d] * (1.0 / (1.0 + (-row[dim + d]).exp()));
    }
    Ok(Mat::from_vec(1, dim, out))
}

/// Greedy autoregressive decode with O(n) self-attention KV cache and
/// pre-projected encoder cross-attention K/V.
///
/// # Errors
/// [`FocrError::Cancelled`], [`FocrError::Timeout`] (scratch budget), or
/// [`FocrError::FormatMismatch`] on shape mismatch.
pub fn generate_greedy(
    w: &Pix2TexDecoderW,
    enc_hidden: &Mat,
    max_new_tokens: usize,
) -> FocrResult<(Vec<u32>, bool, usize)> {
    crate::cancel_checkpoint()?;
    let cfg = &w.cfg;
    if enc_hidden.cols != cfg.dim {
        return Err(FocrError::FormatMismatch(format!(
            "pix2tex decode: enc_hidden cols {} != expected {}",
            enc_hidden.cols, cfg.dim
        )));
    }
    let enc_seq = enc_hidden.rows;
    let d = cfg.dim;
    let inner = cfg.dec_inner;
    let heads = cfg.dec_heads;
    let head_dim = cfg.dec_head_dim;
    let effective_cap = max_new_tokens.min(cfg.max_seq_len.saturating_sub(1));

    let kv_elems = cfg
        .dec_depth
        .saturating_mul(2)
        .saturating_mul(enc_seq.saturating_add(effective_cap + 1))
        .saturating_mul(inner);
    let est_scratch = kv_elems
        .saturating_add(cfg.vocab_size)
        .saturating_add(2 * cfg.dec_ff_hidden)
        .saturating_mul(std::mem::size_of::<f32>());
    super::check_scratch_budget("pix2tex.decode", est_scratch)?;

    // Pre-project cross-attention K and V once per layer.
    let mut cross_k: Vec<Vec<Vec<f32>>> = Vec::with_capacity(cfg.dec_depth);
    let mut cross_v: Vec<Vec<Vec<f32>>> = Vec::with_capacity(cfg.dec_depth);
    for layer in &w.layers {
        crate::cancel_checkpoint()?;
        let km = layer.cross_attn.to_k.apply(enc_hidden)?;
        let vm = layer.cross_attn.to_v.apply(enc_hidden)?;
        cross_k.push(split_heads(&km, heads, head_dim));
        cross_v.push(split_heads(&vm, heads, head_dim));
    }

    let mut self_k: Vec<Vec<Vec<f32>>> = (0..cfg.dec_depth)
        .map(|_| {
            (0..heads)
                .map(|_| Vec::with_capacity((effective_cap + 1) * head_dim))
                .collect()
        })
        .collect();
    let mut self_v: Vec<Vec<Vec<f32>>> = (0..cfg.dec_depth)
        .map(|_| {
            (0..heads)
                .map(|_| Vec::with_capacity((effective_cap + 1) * head_dim))
                .collect()
        })
        .collect();

    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut ids = Vec::with_capacity(effective_cap + 1);
    ids.push(BOS_TOKEN_ID);
    let mut hit_eos = false;
    let mut attn_buf = vec![0.0f32; inner];
    let mut scores = Vec::with_capacity(enc_seq.max(effective_cap + 1));

    for step in 0..effective_cap {
        crate::cancel_checkpoint()?;
        let tok = *ids.last().expect("seeded with BOS") as usize;
        if tok >= cfg.vocab_size {
            return Err(FocrError::FormatMismatch(format!(
                "pix2tex decode: token id {tok} out of vocab range {}",
                cfg.vocab_size
            )));
        }
        // x_t = token_emb[tok] + pos_emb[step] (both scale 1.0 in pix2tex).
        let tok_off = tok * d;
        let pos_off = step * d;
        let mut x_data = vec![0.0f32; d];
        for i in 0..d {
            x_data[i] = w.token_emb[tok_off + i] + w.pos_emb[pos_off + i];
        }
        let mut x = Mat::from_vec(1, d, x_data);

        let seq_self = step + 1;
        for (l, layer) in w.layers.iter().enumerate() {
            // 1. Pre-LN causal self-attention with GLU out-proj
            let h = nn::layer_norm(&x, Some(&layer.ln_a.w), Some(&layer.ln_a.b), DEC_LN_EPS)?;
            let q = layer.self_attn.to_q.apply(&h)?;
            let k = layer.self_attn.to_k.apply(&h)?;
            let v = layer.self_attn.to_v.apply(&h)?;
            let kr = k.row(0);
            let vr = v.row(0);
            for hd in 0..heads {
                let s = hd * head_dim;
                self_k[l][hd].extend_from_slice(&kr[s..s + head_dim]);
                self_v[l][hd].extend_from_slice(&vr[s..s + head_dim]);
            }
            single_step_mha(
                q.row(0),
                &self_k[l],
                &self_v[l],
                MhaShape {
                    heads,
                    head_dim,
                    seq_k: seq_self,
                    scale,
                },
                &mut attn_buf,
                &mut scores,
            );
            let a = apply_glu_out(&layer.self_attn.to_out, &attn_buf, inner, d)?;
            add_assign(&mut x, &a)?;

            // 2. Pre-LN cross-attention over encoder hidden with GLU out-proj
            let h = nn::layer_norm(&x, Some(&layer.ln_c.w), Some(&layer.ln_c.b), DEC_LN_EPS)?;
            let cq = layer.cross_attn.to_q.apply(&h)?;
            single_step_mha(
                cq.row(0),
                &cross_k[l],
                &cross_v[l],
                MhaShape {
                    heads,
                    head_dim,
                    seq_k: enc_seq,
                    scale,
                },
                &mut attn_buf,
                &mut scores,
            );
            let c = apply_glu_out(&layer.cross_attn.to_out, &attn_buf, inner, d)?;
            add_assign(&mut x, &c)?;

            // 3. Pre-LN GEGLU FFN: proj -> (up, gate) -> up * GELU(gate) -> net.2
            let h = nn::layer_norm(&x, Some(&layer.ln_f.w), Some(&layer.ln_f.b), DEC_LN_EPS)?;
            let pr = layer.ff_proj.apply(&h)?;
            let ff_h = cfg.dec_ff_hidden;
            let row = pr.row(0);
            let mut gate = Mat::from_vec(1, ff_h, row[ff_h..2 * ff_h].to_vec());
            nn::gelu(&mut gate);
            let mut gated = vec![0.0f32; ff_h];
            for i in 0..ff_h {
                gated[i] = row[i] * gate.data[i];
            }
            let f = layer.ff_out.apply(&Mat::from_vec(1, ff_h, gated))?;
            add_assign(&mut x, &f)?;
        }

        let x_norm = nn::layer_norm(&x, Some(&w.final_ln.w), Some(&w.final_ln.b), DEC_LN_EPS)?;
        let logits = w.to_logits.apply(&x_norm)?;
        let logit_row = logits.row(0);
        sampler::record_active_logits_margin(logit_row);
        let next_id = argmax_f32(logit_row);
        ids.push(next_id);
        if next_id == EOS_TOKEN_ID {
            hit_eos = true;
            break;
        }
    }

    Ok((ids, hit_eos, effective_cap))
}

/// End-to-end pix2tex formula recognition returning token IDs, raw LaTeX, and
/// post-processed LaTeX.
///
/// # Errors
/// Propagates preprocessing, cancellation, scratch-budget, weight-shape, or
/// tokenizer errors.
pub fn recognize_with_ids(
    statics: &Pix2TexStatics,
    tokenizer: &Pix2TexTokenizer,
    img: &DynamicImage,
    max_new_tokens: usize,
) -> FocrResult<Pix2TexResult> {
    let _margin_guard = sampler::RawMarginCaptureGuard::start_if_enabled();
    let prep = preprocess_image(
        img,
        statics.cfg.max_h,
        statics.cfg.max_w,
        statics.cfg.patch_size,
    )?;
    let enc = encode(&statics.encoder, &prep.pixels, prep.height, prep.width)?;
    let (token_ids, hit_eos, effective_cap) =
        generate_greedy(&statics.decoder, &enc, max_new_tokens)?;
    let raw_latex = tokenizer.decode_raw(&token_ids)?;
    let latex = post_process_latex(&raw_latex);
    Ok(Pix2TexResult {
        token_ids,
        raw_latex,
        latex,
        hit_eos,
        max_new_tokens: effective_cap,
    })
}

/// End-to-end pix2tex formula recognition returning post-processed LaTeX.
///
/// # Errors
/// See [`recognize_with_ids`].
pub fn recognize(
    statics: &Pix2TexStatics,
    tokenizer: &Pix2TexTokenizer,
    img: &DynamicImage,
    max_new_tokens: usize,
) -> FocrResult<String> {
    Ok(recognize_with_ids(statics, tokenizer, img, max_new_tokens)?.latex)
}

/// Batch pix2tex formula recognition with bit-exact parity against sequential
/// [`recognize_with_ids`] calls.
///
/// # Errors
/// Stops on cooperative cancellation or the first failing image.
pub fn recognize_batch(
    statics: &Pix2TexStatics,
    tokenizer: &Pix2TexTokenizer,
    images: &[&DynamicImage],
    max_new_tokens: usize,
) -> FocrResult<Vec<Pix2TexResult>> {
    let mut out = Vec::with_capacity(images.len());
    for img in images {
        crate::cancel_checkpoint()?;
        out.push(recognize_with_ids(statics, tokenizer, img, max_new_tokens)?);
    }
    Ok(out)
}

fn split_heads(m: &Mat, heads: usize, head_dim: usize) -> Vec<Vec<f32>> {
    let seq = m.rows;
    let mut out: Vec<Vec<f32>> = (0..heads)
        .map(|_| Vec::with_capacity(seq * head_dim))
        .collect();
    for s in 0..seq {
        let row = m.row(s);
        for (h, slot) in out.iter_mut().enumerate().take(heads) {
            let off = h * head_dim;
            slot.extend_from_slice(&row[off..off + head_dim]);
        }
    }
    out
}

fn add_assign(x: &mut Mat, y: &Mat) -> FocrResult<()> {
    if x.rows != y.rows || x.cols != y.cols {
        return Err(FocrError::FormatMismatch(format!(
            "pix2tex add_assign: [{}, {}] += [{}, {}]",
            x.rows, x.cols, y.rows, y.cols
        )));
    }
    for (a, b) in x.data.iter_mut().zip(y.data.iter()) {
        *a += b;
    }
    Ok(())
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let chunks = n / 4;
    let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for c in 0..chunks {
        let i = c * 4;
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    let mut acc = (s0 + s1) + (s2 + s3);
    for i in (chunks * 4)..n {
        acc += a[i] * b[i];
    }
    acc
}

fn argmax_f32(logits: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}
