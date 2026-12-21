//! Pure-Rust, zero-`unsafe` TrOCR (`microsoft/trocr-base-handwritten`)
//! handwriting recognition engine (FrankenOS audit #24).
//!
//! Architecture (pinned to `microsoft/trocr-base-handwritten`, MIT):
//! * **Preprocess**: RGB Pillow-exact bilinear resize to `img_size × img_size`
//!   (`384 × 384`), normalize `(px / 255.0 - 0.5) / 0.5`, CHW `[3, H, W]`.
//! * **Encoder (`ViTModel`)**: Patch-embed Conv2d `3→768 k16 s16`, `cls_token`,
//!   and learned `position_embeddings` (`[1, 577, 768]`) → 12 pre-LN (`eps=1e-12`)
//!   ViT blocks (12 heads × 64, bias-free Q/K/V, biased output proj, exact-erf
//!   GELU MLP 3072) → final LayerNorm (`eps=1e-12`).
//! * **Decoder (`TrOCRForCausalLM`)**: Learned `embed_tokens` (`[50265, 1024]`,
//!   also tied as the output projection) + `embed_positions` (`[514, 1024]`,
//!   offset 2) → `layernorm_embedding` (`eps=1e-5`) → 12 post-LN (`eps=1e-5`)
//!   decoder layers (causal KV-cached self-attn 16×64, pre-projected cross-attn
//!   over encoder hidden `768→1024`, exact-erf GELU FFN `1024→4096→1024`) →
//!   tied logits `h @ embed_tokens^T`.
//! * **Decode contract**: `decoder_start_token_id = 2`, `eos_token_id = 2`,
//!   `pad_token_id = 1`, `bos_token_id = 0`, greedy `temperature = 0.0`.
//! * **Tokenizer**: RoBERTa byte-level BPE (`vocab.json` + `merges.txt`).

#![forbid(unsafe_code)]

use image::DynamicImage;
use rayon::prelude::*;

use crate::error::{FocrError, FocrResult};
use crate::preprocess::pil_resample;
use crate::tokenizer::Tokenizer;

use super::nn;
use super::sampler;
use super::tensor::{Mat, QInt8};
use super::vision_sam::Linear;
use super::weights::{DType, Weights};

/// Default pinned image size for `microsoft/trocr-base-handwritten`.
pub const DEFAULT_IMG_SIZE: usize = 384;
/// Default patch stride for `microsoft/trocr-base-handwritten`.
pub const DEFAULT_PATCH_SIZE: usize = 16;
/// Default encoder hidden width (`ViT-base`).
pub const DEFAULT_ENC_HIDDEN: usize = 768;
/// Default decoder width (`TrOCR-base`).
pub const DEFAULT_DEC_DIM: usize = 1024;
/// Default maximum generation length (leaving 1 slot for start token inside 512).
pub const DEFAULT_MAX_NEW_TOKENS: usize = 128;

/// TrOCR BOS token id (`<s>`).
pub const BOS_TOKEN_ID: u32 = 0;
/// TrOCR PAD token id (`<pad>`).
pub const PAD_TOKEN_ID: u32 = 1;
/// TrOCR `decoder_start_token_id` AND `eos_token_id` (`</s>`).
pub const DECODER_START_TOKEN_ID: u32 = 2;
/// TrOCR EOS token id (`</s>`).
pub const EOS_TOKEN_ID: u32 = 2;

const ENC_LN_EPS: f32 = 1e-12;
const DEC_LN_EPS: f32 = 1e-5;
const POS_OFFSET: usize = 2;

/// Inferred and validated TrOCR geometry (matches both the pinned
/// `microsoft/trocr-base-handwritten` checkpoint and small test fixtures).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrocrConfig {
    pub img_size: usize,
    pub patch_size: usize,
    pub grid_size: usize,
    pub enc_hidden: usize,
    pub enc_layers: usize,
    pub enc_heads: usize,
    pub enc_head_dim: usize,
    pub enc_intermediate: usize,
    pub dec_d_model: usize,
    pub dec_layers: usize,
    pub dec_heads: usize,
    pub dec_head_dim: usize,
    pub dec_ffn: usize,
    pub vocab_size: usize,
    pub max_positions: usize,
}

impl TrocrConfig {
    /// Infer and strictly validate TrOCR geometry from `weights`.
    ///
    /// # Errors
    /// [`FocrError::FormatMismatch`] if any required tensor is missing, has an
    /// incompatible rank/shape, or belongs to a different model family.
    pub fn from_weights(weights: &Weights) -> FocrResult<Self> {
        let patch_rec = require_record(
            weights,
            "encoder.embeddings.patch_embeddings.projection.weight",
        )?;
        if patch_rec.shape.len() != 4 {
            return Err(FocrError::FormatMismatch(format!(
                "trocr: patch projection weight must be rank 4 [out, 3, p, p], got {:?}",
                patch_rec.shape
            )));
        }
        let enc_hidden = patch_rec.shape[0];
        let in_ch = patch_rec.shape[1];
        let patch_h = patch_rec.shape[2];
        let patch_w = patch_rec.shape[3];
        if in_ch != 3 || patch_h == 0 || patch_h != patch_w {
            return Err(FocrError::FormatMismatch(format!(
                "trocr: patch projection shape {:?} must be [enc_hidden, 3, P, P] with P > 0",
                patch_rec.shape
            )));
        }
        let patch_size = patch_h;

        let pos_rec = require_record(weights, "encoder.embeddings.position_embeddings")?;
        if pos_rec.shape.len() != 3 || pos_rec.shape[0] != 1 || pos_rec.shape[2] != enc_hidden {
            return Err(FocrError::FormatMismatch(format!(
                "trocr: encoder position_embeddings shape {:?} incompatible with [1, N+1, {enc_hidden}]",
                pos_rec.shape
            )));
        }
        let enc_seq = pos_rec.shape[1];
        if enc_seq < 2 {
            return Err(FocrError::FormatMismatch(format!(
                "trocr: encoder position_embeddings length {enc_seq} must be >= 2"
            )));
        }
        let num_patches = enc_seq - 1;
        let grid_size = integer_sqrt(num_patches).ok_or_else(|| {
            FocrError::FormatMismatch(format!(
                "trocr: encoder patch count {num_patches} (seq {enc_seq} - 1) is not a square grid"
            ))
        })?;
        let img_size = grid_size
            .checked_mul(patch_size)
            .ok_or_else(|| FocrError::FormatMismatch("trocr: img_size overflow".to_string()))?;

        let enc_layers = count_contiguous_layers(
            weights,
            "encoder.encoder.layer.",
            ".layernorm_before.weight",
            "trocr encoder",
        )?;
        let enc_fc1 = require_record(weights, "encoder.encoder.layer.0.intermediate.dense.weight")?;
        if enc_fc1.shape.len() != 2 || enc_fc1.shape[1] != enc_hidden {
            return Err(FocrError::FormatMismatch(format!(
                "trocr: encoder layer 0 intermediate.dense.weight shape {:?} expected [inter, {enc_hidden}]",
                enc_fc1.shape
            )));
        }
        let enc_intermediate = enc_fc1.shape[0];
        let enc_heads = choose_heads(enc_hidden, 64)?;
        let enc_head_dim = enc_hidden / enc_heads;

        let embed_rec = require_record(weights, "decoder.model.decoder.embed_tokens.weight")?;
        if embed_rec.shape.len() != 2 {
            return Err(FocrError::FormatMismatch(format!(
                "trocr: decoder embed_tokens.weight must be rank 2 [vocab, d_model], got {:?}",
                embed_rec.shape
            )));
        }
        let vocab_size = embed_rec.shape[0];
        let dec_d_model = embed_rec.shape[1];
        if vocab_size < 3 || dec_d_model == 0 {
            return Err(FocrError::FormatMismatch(format!(
                "trocr: invalid decoder embed_tokens shape {:?}",
                embed_rec.shape
            )));
        }

        let dec_pos_rec = require_record(weights, "decoder.model.decoder.embed_positions.weight")?;
        if dec_pos_rec.shape.len() != 2
            || dec_pos_rec.shape[0] <= POS_OFFSET
            || dec_pos_rec.shape[1] != dec_d_model
        {
            return Err(FocrError::FormatMismatch(format!(
                "trocr: decoder embed_positions.weight shape {:?} expected [>{POS_OFFSET}, {dec_d_model}]",
                dec_pos_rec.shape
            )));
        }
        let max_positions = dec_pos_rec.shape[0] - POS_OFFSET;

        let dec_layers = count_contiguous_layers(
            weights,
            "decoder.model.decoder.layers.",
            ".self_attn_layer_norm.weight",
            "trocr decoder",
        )?;
        let dec_fc1 = require_record(weights, "decoder.model.decoder.layers.0.fc1.weight")?;
        if dec_fc1.shape.len() != 2 || dec_fc1.shape[1] != dec_d_model {
            return Err(FocrError::FormatMismatch(format!(
                "trocr: decoder layer 0 fc1.weight shape {:?} expected [ffn, {dec_d_model}]",
                dec_fc1.shape
            )));
        }
        let dec_ffn = dec_fc1.shape[0];
        let dec_heads = choose_heads(dec_d_model, 64)?;
        let dec_head_dim = dec_d_model / dec_heads;

        Ok(Self {
            img_size,
            patch_size,
            grid_size,
            enc_hidden,
            enc_layers,
            enc_heads,
            enc_head_dim,
            enc_intermediate,
            dec_d_model,
            dec_layers,
            dec_heads,
            dec_head_dim,
            dec_ffn,
            vocab_size,
            max_positions,
        })
    }
}

fn require_record<'a>(
    weights: &'a Weights,
    name: &str,
) -> FocrResult<&'a super::weights::TensorRecord> {
    weights.record(name).ok_or_else(|| {
        FocrError::FormatMismatch(format!(
            "trocr: required tensor {name:?} missing from weights (wrong model family or truncated artifact)"
        ))
    })
}

fn integer_sqrt(n: usize) -> Option<usize> {
    let r = (n as f64).sqrt().round() as usize;
    if r.checked_mul(r) == Some(n) {
        Some(r)
    } else {
        None
    }
}

fn choose_heads(dim: usize, preferred_head_dim: usize) -> FocrResult<usize> {
    if dim == 0 {
        return Err(FocrError::FormatMismatch(
            "trocr: model hidden dimension must be non-zero".to_string(),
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

fn count_contiguous_layers(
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
            "{label}: no layer tensors found under prefix {prefix:?}"
        )));
    };
    let count = last + 1;
    for i in 0..count {
        let probe = format!("{prefix}{i}{suffix}");
        if weights.record(&probe).is_none() {
            return Err(FocrError::FormatMismatch(format!(
                "{label}: missing layer {i} tensor {probe:?} (expected 0..{count})"
            )));
        }
    }
    Ok(count)
}

/// Preprocess an image for TrOCR: RGB Pillow-exact bilinear resize to
/// `img_size × img_size`, normalized `(px / 255.0 - 0.5) / 0.5` into flat CHW
/// `[3, img_size, img_size]`.
///
/// # Errors
/// [`FocrError::InputDecode`] if the image has a zero dimension or `img_size == 0`.
pub fn preprocess_image(img: &DynamicImage, img_size: usize) -> FocrResult<Vec<f32>> {
    if img.width() == 0 || img.height() == 0 || img_size == 0 {
        return Err(FocrError::InputDecode(format!(
            "trocr preprocess: non-positive dimensions {}x{} -> {img_size}",
            img.width(),
            img.height()
        )));
    }
    let target = u32::try_from(img_size).map_err(|_| {
        FocrError::InputDecode(format!("trocr preprocess: img_size {img_size} exceeds u32"))
    })?;
    let rgb = img.to_rgb8();
    let resized = pil_resample::resize_bilinear(&rgb, target, target);
    let plane = img_size * img_size;
    let mut out = vec![0.0f32; 3 * plane];
    let raw = resized.as_raw();
    for idx in 0..plane {
        let base = idx * 3;
        out[idx] = (f32::from(raw[base]) / 255.0 - 0.5) * 2.0;
        out[plane + idx] = (f32::from(raw[base + 1]) / 255.0 - 0.5) * 2.0;
        out[2 * plane + idx] = (f32::from(raw[base + 2]) / 255.0 - 0.5) * 2.0;
    }
    Ok(out)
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
        if rec.shape.len() != 2 || rec.shape[0] != out || rec.shape[1] != in_ {
            return Err(FocrError::FormatMismatch(format!(
                "trocr: tensor {w_name:?} has shape {:?}, expected [{out}, {in_}]",
                rec.shape
            )));
        }
        let bias = match b_name {
            Some(bn) => {
                let brec = require_record(weights, bn)?;
                if brec.shape != [out] {
                    return Err(FocrError::FormatMismatch(format!(
                        "trocr: bias {bn:?} has shape {:?}, expected [{out}]",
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
                    "trocr: tensor {w_name:?} len {} != {out}*{in_}",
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
                        "trocr linear: input cols {} != expected in_features {in_}",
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
                "trocr: layernorm {prefix:?} shapes ({:?}, {:?}) != ([{dim}], [{dim}])",
                wrec.shape, brec.shape
            )));
        }
        Ok(Self {
            w: weights.vec(&wn)?,
            b: weights.vec(&bn)?,
        })
    }
}

struct EncLayer {
    ln1: Ln,
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    ln2: Ln,
    fc1: Linear,
    fc2: Linear,
}

/// Hydrated TrOCR ViT encoder weights.
pub struct TrocrEncoderW {
    pub cfg: TrocrConfig,
    patch_w: Vec<f32>,
    patch_b: Vec<f32>,
    cls_token: Vec<f32>,
    pos_embed: Vec<f32>,
    layers: Vec<EncLayer>,
    final_ln: Ln,
}

impl TrocrEncoderW {
    /// Hydrate and strictly validate all encoder tensors from `weights`.
    ///
    /// # Errors
    /// [`FocrError::FormatMismatch`] on missing or mis-shaped tensors.
    pub fn build(weights: &Weights, cfg: TrocrConfig) -> FocrResult<Self> {
        let d = cfg.enc_hidden;
        let patch_w = weights.vec("encoder.embeddings.patch_embeddings.projection.weight")?;
        let pb_rec = require_record(
            weights,
            "encoder.embeddings.patch_embeddings.projection.bias",
        )?;
        if pb_rec.shape != [d] {
            return Err(FocrError::FormatMismatch(format!(
                "trocr: patch projection bias shape {:?} != [{d}]",
                pb_rec.shape
            )));
        }
        let patch_b = weights.vec("encoder.embeddings.patch_embeddings.projection.bias")?;

        let cls_rec = require_record(weights, "encoder.embeddings.cls_token")?;
        let cls_elems: usize = cls_rec.shape.iter().product();
        if cls_elems != d {
            return Err(FocrError::FormatMismatch(format!(
                "trocr: cls_token shape {:?} ({cls_elems} elems) != {d}",
                cls_rec.shape
            )));
        }
        let cls_token = weights.vec("encoder.embeddings.cls_token")?;
        let pos_embed = weights.vec("encoder.embeddings.position_embeddings")?;

        let load_lin =
            |wn: String, bn: Option<String>, out: usize, in_: usize| -> FocrResult<Linear> {
                let rec = require_record(weights, &wn)?;
                if rec.shape != [out, in_] {
                    return Err(FocrError::FormatMismatch(format!(
                        "trocr: tensor {wn:?} shape {:?} != [{out}, {in_}]",
                        rec.shape
                    )));
                }
                let b = match bn {
                    Some(ref bname) => {
                        let brec = require_record(weights, bname)?;
                        if brec.shape != [out] {
                            return Err(FocrError::FormatMismatch(format!(
                                "trocr: bias {bname:?} shape {:?} != [{out}]",
                                brec.shape
                            )));
                        }
                        weights.vec(bname)?
                    }
                    None => Vec::new(),
                };
                Linear::from_row_major(&weights.vec(&wn)?, b, out, in_)
            };

        let mut layers = Vec::with_capacity(cfg.enc_layers);
        for i in 0..cfg.enc_layers {
            let p = format!("encoder.encoder.layer.{i}.");
            // HF ViT for trocr-base-handwritten has qkv_bias = false (weights only),
            // but support optional bias if a variant includes one.
            let opt_bias = |suffix: &str| {
                let bn = format!("{p}{suffix}");
                weights.record(&bn).map(|_| bn)
            };
            layers.push(EncLayer {
                ln1: Ln::build(weights, &format!("{p}layernorm_before"), d)?,
                q: load_lin(
                    format!("{p}attention.attention.query.weight"),
                    opt_bias("attention.attention.query.bias"),
                    d,
                    d,
                )?,
                k: load_lin(
                    format!("{p}attention.attention.key.weight"),
                    opt_bias("attention.attention.key.bias"),
                    d,
                    d,
                )?,
                v: load_lin(
                    format!("{p}attention.attention.value.weight"),
                    opt_bias("attention.attention.value.bias"),
                    d,
                    d,
                )?,
                out: load_lin(
                    format!("{p}attention.output.dense.weight"),
                    Some(format!("{p}attention.output.dense.bias")),
                    d,
                    d,
                )?,
                ln2: Ln::build(weights, &format!("{p}layernorm_after"), d)?,
                fc1: load_lin(
                    format!("{p}intermediate.dense.weight"),
                    Some(format!("{p}intermediate.dense.bias")),
                    cfg.enc_intermediate,
                    d,
                )?,
                fc2: load_lin(
                    format!("{p}output.dense.weight"),
                    Some(format!("{p}output.dense.bias")),
                    d,
                    cfg.enc_intermediate,
                )?,
            });
        }
        let final_ln = Ln::build(weights, "encoder.layernorm", d)?;

        Ok(Self {
            cfg,
            patch_w,
            patch_b,
            cls_token,
            pos_embed,
            layers,
            final_ln,
        })
    }
}

struct DecLayer {
    self_q: ProjW,
    self_k: ProjW,
    self_v: ProjW,
    self_out: ProjW,
    self_ln: Ln,
    cross_q: ProjW,
    cross_k: ProjW,
    cross_v: ProjW,
    cross_out: ProjW,
    cross_ln: Ln,
    fc1: ProjW,
    fc2: ProjW,
    final_ln: Ln,
}

/// Hydrated TrOCR causal decoder weights (supports both F32 and QInt8PerChan).
pub struct TrocrDecoderW {
    pub cfg: TrocrConfig,
    embed_tokens: Vec<f32>,
    embed_positions: Vec<f32>,
    embed_ln: Ln,
    layers: Vec<DecLayer>,
    /// Optional untied output projection `[vocab_size, dec_d_model]`.
    /// When `None`, output logits use tied `embed_tokens`.
    output_proj: Option<Vec<f32>>,
}

impl TrocrDecoderW {
    /// Hydrate and strictly validate all decoder tensors from `weights`.
    ///
    /// # Errors
    /// [`FocrError::FormatMismatch`] on missing or mis-shaped tensors.
    pub fn build(weights: &Weights, cfg: TrocrConfig) -> FocrResult<Self> {
        let d = cfg.dec_d_model;
        let enc_d = cfg.enc_hidden;
        let embed_tokens = weights.vec("decoder.model.decoder.embed_tokens.weight")?;
        if embed_tokens.len() != cfg.vocab_size * d {
            return Err(FocrError::FormatMismatch(format!(
                "trocr: embed_tokens len {} != {}*{d}",
                embed_tokens.len(),
                cfg.vocab_size
            )));
        }
        let embed_positions = weights.vec("decoder.model.decoder.embed_positions.weight")?;
        let embed_ln = Ln::build(weights, "decoder.model.decoder.layernorm_embedding", d)?;

        let mut layers = Vec::with_capacity(cfg.dec_layers);
        for i in 0..cfg.dec_layers {
            let p = format!("decoder.model.decoder.layers.{i}.");
            layers.push(DecLayer {
                self_q: ProjW::build(
                    weights,
                    &format!("{p}self_attn.q_proj.weight"),
                    Some(&format!("{p}self_attn.q_proj.bias")),
                    d,
                    d,
                )?,
                self_k: ProjW::build(
                    weights,
                    &format!("{p}self_attn.k_proj.weight"),
                    Some(&format!("{p}self_attn.k_proj.bias")),
                    d,
                    d,
                )?,
                self_v: ProjW::build(
                    weights,
                    &format!("{p}self_attn.v_proj.weight"),
                    Some(&format!("{p}self_attn.v_proj.bias")),
                    d,
                    d,
                )?,
                self_out: ProjW::build(
                    weights,
                    &format!("{p}self_attn.out_proj.weight"),
                    Some(&format!("{p}self_attn.out_proj.bias")),
                    d,
                    d,
                )?,
                self_ln: Ln::build(weights, &format!("{p}self_attn_layer_norm"), d)?,
                cross_q: ProjW::build(
                    weights,
                    &format!("{p}encoder_attn.q_proj.weight"),
                    Some(&format!("{p}encoder_attn.q_proj.bias")),
                    d,
                    d,
                )?,
                cross_k: ProjW::build(
                    weights,
                    &format!("{p}encoder_attn.k_proj.weight"),
                    Some(&format!("{p}encoder_attn.k_proj.bias")),
                    d,
                    enc_d,
                )?,
                cross_v: ProjW::build(
                    weights,
                    &format!("{p}encoder_attn.v_proj.weight"),
                    Some(&format!("{p}encoder_attn.v_proj.bias")),
                    d,
                    enc_d,
                )?,
                cross_out: ProjW::build(
                    weights,
                    &format!("{p}encoder_attn.out_proj.weight"),
                    Some(&format!("{p}encoder_attn.out_proj.bias")),
                    d,
                    d,
                )?,
                cross_ln: Ln::build(weights, &format!("{p}encoder_attn_layer_norm"), d)?,
                fc1: ProjW::build(
                    weights,
                    &format!("{p}fc1.weight"),
                    Some(&format!("{p}fc1.bias")),
                    cfg.dec_ffn,
                    d,
                )?,
                fc2: ProjW::build(
                    weights,
                    &format!("{p}fc2.weight"),
                    Some(&format!("{p}fc2.bias")),
                    d,
                    cfg.dec_ffn,
                )?,
                final_ln: Ln::build(weights, &format!("{p}final_layer_norm"), d)?,
            });
        }

        let output_proj = if let Some(rec) = weights.record("decoder.output_projection.weight") {
            if rec.shape != [cfg.vocab_size, d] {
                return Err(FocrError::FormatMismatch(format!(
                    "trocr: decoder.output_projection.weight shape {:?} != [{}, {d}]",
                    rec.shape, cfg.vocab_size
                )));
            }
            Some(weights.vec("decoder.output_projection.weight")?)
        } else {
            None
        };

        Ok(Self {
            cfg,
            embed_tokens,
            embed_positions,
            embed_ln,
            layers,
            output_proj,
        })
    }
}

/// Cached hydrated TrOCR encoder + decoder weights reused across pages/batches.
pub struct TrocrStatics {
    pub cfg: TrocrConfig,
    pub encoder: TrocrEncoderW,
    pub decoder: TrocrDecoderW,
}

/// Hydrate encoder + decoder statics once from `weights`.
///
/// # Errors
/// [`FocrError::FormatMismatch`] if the artifact fails schema or shape validation.
pub fn hydrate_statics(weights: &Weights) -> FocrResult<TrocrStatics> {
    crate::cancel_checkpoint()?;
    let cfg = TrocrConfig::from_weights(weights)?;
    let encoder = TrocrEncoderW::build(weights, cfg)?;
    let decoder = TrocrDecoderW::build(weights, cfg)?;
    Ok(TrocrStatics {
        cfg,
        encoder,
        decoder,
    })
}

/// Run the TrOCR ViT encoder over preprocessed CHW pixels `[3, img_size, img_size]`.
/// Returns `[1 + grid_size^2, enc_hidden]`.
///
/// # Errors
/// [`FocrError::Cancelled`] on cooperative shutdown, [`FocrError::Timeout`] on
/// scratch-budget overflow, or [`FocrError::FormatMismatch`] on buffer mismatch.
pub fn encode(w: &TrocrEncoderW, pixels: &[f32]) -> FocrResult<Mat> {
    crate::cancel_checkpoint()?;
    let cfg = w.cfg;
    let expected = 3 * cfg.img_size * cfg.img_size;
    if pixels.len() != expected {
        return Err(FocrError::FormatMismatch(format!(
            "trocr encode: pixel len {} != 3*{}*{} ({expected})",
            pixels.len(),
            cfg.img_size,
            cfg.img_size
        )));
    }
    let seq = 1 + cfg.grid_size * cfg.grid_size;
    let d = cfg.enc_hidden;
    // Estimate peak scratch: hidden + Q/K/V + SDPA attention matrix + FFN intermediate.
    let est_scratch = (seq * d * 4 + seq * cfg.enc_intermediate + cfg.enc_heads * seq * seq)
        .saturating_mul(std::mem::size_of::<f32>());
    super::check_scratch_budget("trocr.encode", est_scratch)?;

    // Patch projection Conv2d (stride = patch_size, pad = 0).
    let conv_out = nn::conv2d(
        pixels,
        &w.patch_w,
        Some(&w.patch_b),
        1,
        3,
        cfg.img_size,
        cfg.img_size,
        cfg.patch_size,
        cfg.patch_size,
        cfg.grid_size,
        cfg.grid_size,
        cfg.patch_size,
        cfg.patch_size,
        d,
    );
    let spatial = cfg.grid_size * cfg.grid_size;
    let mut tok = Mat::from_vec(seq, d, vec![0.0f32; seq * d]);
    // Token 0: cls_token + pos_embed[0]
    for c in 0..d {
        tok.data[c] = w.cls_token[c] + w.pos_embed[c];
    }
    // Patch tokens 1..seq: transpose CHW -> token-major + pos_embed[1..]
    for s in 0..spatial {
        let dst_row = (s + 1) * d;
        for c in 0..d {
            tok.data[dst_row + c] = conv_out[c * spatial + s] + w.pos_embed[dst_row + c];
        }
    }

    let head_span = seq * cfg.enc_head_dim;
    let scale = 1.0 / (cfg.enc_head_dim as f32).sqrt();
    for layer in &w.layers {
        crate::cancel_checkpoint()?;
        let h = nn::layer_norm(&tok, Some(&layer.ln1.w), Some(&layer.ln1.b), ENC_LN_EPS)?;
        let q = layer.q.apply(&h)?;
        let k = layer.k.apply(&h)?;
        let v = layer.v.apply(&h)?;

        let mut qf = vec![0.0f32; cfg.enc_heads * head_span];
        let mut kf = vec![0.0f32; cfg.enc_heads * head_span];
        let mut vf = vec![0.0f32; cfg.enc_heads * head_span];
        for s in 0..seq {
            let qr = q.row(s);
            let kr = k.row(s);
            let vr = v.row(s);
            for hd in 0..cfg.enc_heads {
                let src = hd * cfg.enc_head_dim;
                let dst = hd * head_span + s * cfg.enc_head_dim;
                qf[dst..dst + cfg.enc_head_dim].copy_from_slice(&qr[src..src + cfg.enc_head_dim]);
                kf[dst..dst + cfg.enc_head_dim].copy_from_slice(&kr[src..src + cfg.enc_head_dim]);
                vf[dst..dst + cfg.enc_head_dim].copy_from_slice(&vr[src..src + cfg.enc_head_dim]);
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
        let attn = layer.out.apply(&Mat::from_vec(seq, d, merged))?;
        add_assign(&mut tok, &attn)?;

        let h2 = nn::layer_norm(&tok, Some(&layer.ln2.w), Some(&layer.ln2.b), ENC_LN_EPS)?;
        let mut ff = layer.fc1.apply(&h2)?;
        nn::gelu(&mut ff);
        let ff = layer.fc2.apply(&ff)?;
        add_assign(&mut tok, &ff)?;
    }

    nn::layer_norm(&tok, Some(&w.final_ln.w), Some(&w.final_ln.b), ENC_LN_EPS)
}

/// Output of a TrOCR recognition run (including exact generated token IDs for
/// reference parity audits and `DecodeReport` provenance).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrocrResult {
    /// Complete generated sequence starting with [`DECODER_START_TOKEN_ID`] (`2`)
    /// and ending with [`EOS_TOKEN_ID`] (`2`) if EOS was reached.
    pub token_ids: Vec<u32>,
    /// Decoded text (`skip_special_tokens = true`).
    pub text: String,
    /// Whether generation terminated on EOS (false = hit `max_new_tokens` or position cap).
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

/// Single-step multi-head attention over head-major cached K/V `[heads, seq_k, head_dim]`.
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

/// Greedy autoregressive decode with O(n) self-attention KV cache and
/// pre-projected encoder cross-attention K/V.
///
/// # Errors
/// [`FocrError::Cancelled`], [`FocrError::Timeout`] (scratch budget), or
/// [`FocrError::FormatMismatch`] on shape mismatch.
pub fn generate_greedy(
    w: &TrocrDecoderW,
    enc_hidden: &Mat,
    max_new_tokens: usize,
) -> FocrResult<(Vec<u32>, bool, usize)> {
    crate::cancel_checkpoint()?;
    let cfg = w.cfg;
    if enc_hidden.cols != cfg.enc_hidden {
        return Err(FocrError::FormatMismatch(format!(
            "trocr decode: enc_hidden cols {} != expected {}",
            enc_hidden.cols, cfg.enc_hidden
        )));
    }
    let enc_seq = enc_hidden.rows;
    let d = cfg.dec_d_model;
    let heads = cfg.dec_heads;
    let head_dim = cfg.dec_head_dim;
    let effective_cap = max_new_tokens.min(cfg.max_positions.saturating_sub(1));

    // Estimate KV cache + cross-KV + logits buffer bytes against caller scratch budget.
    let kv_elems = cfg
        .dec_layers
        .saturating_mul(2)
        .saturating_mul(enc_seq.saturating_add(effective_cap + 1))
        .saturating_mul(d);
    let est_scratch = kv_elems
        .saturating_add(cfg.vocab_size)
        .saturating_add(cfg.dec_ffn)
        .saturating_mul(std::mem::size_of::<f32>());
    super::check_scratch_budget("trocr.decode", est_scratch)?;

    // Pre-project cross-attention K and V once per layer.
    let mut cross_k: Vec<Vec<Vec<f32>>> = Vec::with_capacity(cfg.dec_layers);
    let mut cross_v: Vec<Vec<Vec<f32>>> = Vec::with_capacity(cfg.dec_layers);
    for layer in &w.layers {
        crate::cancel_checkpoint()?;
        let km = layer.cross_k.apply(enc_hidden)?;
        let vm = layer.cross_v.apply(enc_hidden)?;
        cross_k.push(split_heads(&km, heads, head_dim));
        cross_v.push(split_heads(&vm, heads, head_dim));
    }

    // Per-layer self-attention KV cache: [layer][head] -> flat [seq * head_dim].
    let mut self_k: Vec<Vec<Vec<f32>>> = (0..cfg.dec_layers)
        .map(|_| {
            (0..heads)
                .map(|_| Vec::with_capacity((effective_cap + 1) * head_dim))
                .collect()
        })
        .collect();
    let mut self_v: Vec<Vec<Vec<f32>>> = (0..cfg.dec_layers)
        .map(|_| {
            (0..heads)
                .map(|_| Vec::with_capacity((effective_cap + 1) * head_dim))
                .collect()
        })
        .collect();

    let scale = 1.0 / (head_dim as f32).sqrt();
    let out_weight: &[f32] = w.output_proj.as_deref().unwrap_or(&w.embed_tokens);
    let mut ids = Vec::with_capacity(effective_cap + 1);
    ids.push(DECODER_START_TOKEN_ID);
    let mut hit_eos = false;
    let mut attn_buf = vec![0.0f32; d];
    let mut scores = Vec::with_capacity(enc_seq.max(effective_cap + 1));

    for step in 0..effective_cap {
        crate::cancel_checkpoint()?;
        let tok = *ids.last().expect("seeded with start token") as usize;
        if tok >= cfg.vocab_size {
            return Err(FocrError::FormatMismatch(format!(
                "trocr decode: token id {tok} out of vocab range {}",
                cfg.vocab_size
            )));
        }
        let pos_idx = step + POS_OFFSET;
        let tok_off = tok * d;
        let pos_off = pos_idx * d;
        let mut emb = vec![0.0f32; d];
        for i in 0..d {
            emb[i] = w.embed_tokens[tok_off + i] + w.embed_positions[pos_off + i];
        }
        let mut x = nn::layer_norm(
            &Mat::from_vec(1, d, emb),
            Some(&w.embed_ln.w),
            Some(&w.embed_ln.b),
            DEC_LN_EPS,
        )?;

        let seq_self = step + 1;
        for (l, layer) in w.layers.iter().enumerate() {
            // 1. Causal self-attention + POST-LN
            let q = layer.self_q.apply(&x)?;
            let k = layer.self_k.apply(&x)?;
            let v = layer.self_v.apply(&x)?;
            let kr = k.row(0);
            let vr = v.row(0);
            for h in 0..heads {
                let s = h * head_dim;
                self_k[l][h].extend_from_slice(&kr[s..s + head_dim]);
                self_v[l][h].extend_from_slice(&vr[s..s + head_dim]);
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
            let a = layer
                .self_out
                .apply(&Mat::from_vec(1, d, attn_buf.clone()))?;
            add_assign(&mut x, &a)?;
            x = nn::layer_norm(
                &x,
                Some(&layer.self_ln.w),
                Some(&layer.self_ln.b),
                DEC_LN_EPS,
            )?;

            // 2. Encoder cross-attention + POST-LN
            let cq = layer.cross_q.apply(&x)?;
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
            let c = layer
                .cross_out
                .apply(&Mat::from_vec(1, d, attn_buf.clone()))?;
            add_assign(&mut x, &c)?;
            x = nn::layer_norm(
                &x,
                Some(&layer.cross_ln.w),
                Some(&layer.cross_ln.b),
                DEC_LN_EPS,
            )?;

            // 3. FFN (exact-erf GELU) + POST-LN
            let mut ff = layer.fc1.apply(&x)?;
            nn::gelu(&mut ff);
            let ff = layer.fc2.apply(&ff)?;
            add_assign(&mut x, &ff)?;
            x = nn::layer_norm(
                &x,
                Some(&layer.final_ln.w),
                Some(&layer.final_ln.b),
                DEC_LN_EPS,
            )?;
        }

        // Tied (or untied) output projection: logits[v] = dot(x, out_weight[v])
        let h_row = x.row(0);
        let logits: Vec<f32> = if cfg.vocab_size >= 4096 {
            out_weight
                .par_chunks_exact(d)
                .map(|row| dot_f32(h_row, row))
                .collect()
        } else {
            out_weight
                .chunks_exact(d)
                .map(|row| dot_f32(h_row, row))
                .collect()
        };
        sampler::record_active_logits_margin(&logits);
        let next_id = argmax_f32(&logits);
        ids.push(next_id);
        if next_id == EOS_TOKEN_ID {
            hit_eos = true;
            break;
        }
    }

    Ok((ids, hit_eos, effective_cap))
}

/// End-to-end TrOCR handwriting recognition returning token IDs and decoded text.
///
/// # Errors
/// Propagates preprocessing, cancellation, scratch-budget, weight-shape, or
/// tokenizer errors.
pub fn recognize_with_ids(
    statics: &TrocrStatics,
    tokenizer: &Tokenizer,
    img: &DynamicImage,
    max_new_tokens: usize,
) -> FocrResult<TrocrResult> {
    let _margin_guard = sampler::RawMarginCaptureGuard::start_if_enabled();
    let pixels = preprocess_image(img, statics.cfg.img_size)?;
    let enc = encode(&statics.encoder, &pixels)?;
    let (token_ids, hit_eos, effective_cap) =
        generate_greedy(&statics.decoder, &enc, max_new_tokens)?;
    let text = tokenizer.decode_skip_special_lossy(&token_ids)?;
    Ok(TrocrResult {
        token_ids,
        text,
        hit_eos,
        max_new_tokens: effective_cap,
    })
}

/// End-to-end TrOCR handwriting recognition returning decoded text.
///
/// # Errors
/// See [`recognize_with_ids`].
pub fn recognize(
    statics: &TrocrStatics,
    tokenizer: &Tokenizer,
    img: &DynamicImage,
    max_new_tokens: usize,
) -> FocrResult<String> {
    Ok(recognize_with_ids(statics, tokenizer, img, max_new_tokens)?.text)
}

/// Batch TrOCR handwriting recognition with bit-exact parity against sequential
/// [`recognize_with_ids`] calls.
///
/// # Errors
/// Stops on cooperative cancellation or the first failing image.
pub fn recognize_batch(
    statics: &TrocrStatics,
    tokenizer: &Tokenizer,
    images: &[&DynamicImage],
    max_new_tokens: usize,
) -> FocrResult<Vec<TrocrResult>> {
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
            "trocr add_assign: [{}, {}] += [{}, {}]",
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
