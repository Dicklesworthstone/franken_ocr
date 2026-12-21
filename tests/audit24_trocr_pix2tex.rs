//! FrankenOS audit #24 acceptance suite: working TrOCR handwriting and pix2tex
//! formula inference (CLI + library, `.focrq` conversion, negative controls,
//! cancellation, scratch budgets, cold loading, and batch consistency).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::{Arc, Mutex};

use franken_ocr::error::FocrError;
use franken_ocr::native_engine::model_arch::{self, Maturity};
use franken_ocr::native_engine::weights::Weights;
use franken_ocr::native_engine::{
    OcrModel, SidecarBundle, pix2tex, set_scratch_budget_bytes, trocr,
};
use franken_ocr::quant::convert::{ConvertQuant, safetensors_to_focrq};
use franken_ocr::quant::focrq::{FocrqBuilder, WriteDType};
use image::{DynamicImage, Rgb, RgbImage};

/// Serialize in-process tests that mutate process-wide cancellation or scratch
/// budget knobs so parallel test threads never race on global atomics.
static GLOBAL_CTRL_LOCK: Mutex<()> = Mutex::new(());

fn focr_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_focr"))
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "focr-audit24-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn run_focr(args: &[&str], envs: &[(&str, &str)]) -> Output {
    let mut cmd = Command::new(focr_bin());
    cmd.args(args);
    // Never inherit ambient model overrides or resident daemon state.
    cmd.env_remove("FOCR_MODEL_PATH")
        .env_remove("FOCR_MODEL_DIR")
        .env_remove("FOCR_SCRATCH_BUDGET_BYTES")
        .env("FOCR_NO_DAEMON", "1");
    for &(k, v) in envs {
        cmd.env(k, v);
    }
    cmd.output().expect("spawn focr binary")
}

/// Minimal deterministic safetensors serializer (F32 tensors only).
fn build_safetensors_f32(tensors: &BTreeMap<String, (Vec<usize>, Vec<f32>)>) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, (shape, vals)) in tensors {
        let expected: usize = shape.iter().product();
        assert_eq!(vals.len(), expected, "tensor {name} shape {shape:?}");
        let start = payload.len();
        for &v in vals {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let end = payload.len();
        header.insert(
            name.clone(),
            serde_json::json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).expect("header json");
    let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&payload);
    out
}

fn det_weights(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let u = ((s >> 40) as f32) / ((1u32 << 24) as f32); // [0, 1)
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

fn write_png(path: &Path, img: &DynamicImage) {
    img.save(path).expect("save png");
}

fn sample_image(w: u32, h: u32, dark_ink: bool) -> DynamicImage {
    let mut rgb = RgbImage::from_pixel(w, h, Rgb([250, 250, 250]));
    if dark_ink {
        // Horizontal ink band across center
        for y in (h / 3)..(2 * h / 3) {
            for x in (w / 6)..(5 * w / 6) {
                rgb.put_pixel(x, y, Rgb([15, 15, 15]));
            }
        }
    } else {
        // Small centered ink dot (high overall luminance)
        for y in (h / 2 - 2)..(h / 2 + 2) {
            for x in (w / 2 - 2)..(w / 2 + 2) {
                rgb.put_pixel(x, y, Rgb([120, 120, 120]));
            }
        }
    }
    DynamicImage::ImageRgb8(rgb)
}

// ───────────────────── Synthetic micro-TrOCR fixture ─────────────────────────

const TROCR_VOCAB_JSON: &str =
    r#"{"<s>":0,"<pad>":1,"</s>":2,"<unk>":3,"Hello":4,"Ġworld":5,"Total":6,"Ġ42":7}"#;
const TROCR_MERGES_TXT: &[u8] = b"#version: 0.2\nH e\n";

/// Build a valid exact-architecture micro-TrOCR safetensors checkpoint:
/// `img_size=32, patch=16, grid=2 (enc_seq=5), enc_hidden=16, enc_layers=2,
///  dec_d_model=16, dec_layers=2, dec_ffn=32, vocab=8, max_pos=16`.
///
/// The weights exercise all non-zero conv2d/ViT/self-attn/cross-attn/FFN/LN
/// math while structuring `embed_tokens` + `embed_positions` so greedy decode
/// emits a deterministic multi-token sequence (`[2, 4, 5, 2]` -> `"Hello world"`)
/// cleanly terminating at EOS (`2`) under both F32 and INT8 quantization.
fn build_micro_trocr_tensors() -> BTreeMap<String, (Vec<usize>, Vec<f32>)> {
    let d_enc = 16usize;
    let inter = 32usize;
    let d_dec = 16usize;
    let ffn = 32usize;
    let vocab = 8usize;
    let max_pos = 16usize;
    let mut t: BTreeMap<String, (Vec<usize>, Vec<f32>)> = BTreeMap::new();

    // Encoder embeddings
    t.insert(
        "encoder.embeddings.patch_embeddings.projection.weight".into(),
        (
            vec![d_enc, 3, 16, 16],
            det_weights(101, d_enc * 3 * 16 * 16, 0.01),
        ),
    );
    t.insert(
        "encoder.embeddings.patch_embeddings.projection.bias".into(),
        (vec![d_enc], vec![0.0; d_enc]),
    );
    t.insert(
        "encoder.embeddings.cls_token".into(),
        (vec![1, 1, d_enc], det_weights(102, d_enc, 0.02)),
    );
    t.insert(
        "encoder.embeddings.position_embeddings".into(),
        (vec![1, 5, d_enc], det_weights(103, 5 * d_enc, 0.02)),
    );

    // 2 ViT encoder layers (bias-free Q/K/V, biased out/fc1/fc2)
    for i in 0..2 {
        let p = format!("encoder.encoder.layer.{i}.");
        let s = (i as u64 + 1) * 1000;
        t.insert(
            format!("{p}layernorm_before.weight"),
            (vec![d_enc], vec![1.0; d_enc]),
        );
        t.insert(
            format!("{p}layernorm_before.bias"),
            (vec![d_enc], vec![0.0; d_enc]),
        );
        t.insert(
            format!("{p}attention.attention.query.weight"),
            (vec![d_enc, d_enc], det_weights(s + 1, d_enc * d_enc, 0.02)),
        );
        t.insert(
            format!("{p}attention.attention.key.weight"),
            (vec![d_enc, d_enc], det_weights(s + 2, d_enc * d_enc, 0.02)),
        );
        t.insert(
            format!("{p}attention.attention.value.weight"),
            (vec![d_enc, d_enc], det_weights(s + 3, d_enc * d_enc, 0.02)),
        );
        t.insert(
            format!("{p}attention.output.dense.weight"),
            (vec![d_enc, d_enc], det_weights(s + 4, d_enc * d_enc, 0.02)),
        );
        t.insert(
            format!("{p}attention.output.dense.bias"),
            (vec![d_enc], vec![0.0; d_enc]),
        );
        t.insert(
            format!("{p}layernorm_after.weight"),
            (vec![d_enc], vec![1.0; d_enc]),
        );
        t.insert(
            format!("{p}layernorm_after.bias"),
            (vec![d_enc], vec![0.0; d_enc]),
        );
        t.insert(
            format!("{p}intermediate.dense.weight"),
            (vec![inter, d_enc], det_weights(s + 5, inter * d_enc, 0.02)),
        );
        t.insert(
            format!("{p}intermediate.dense.bias"),
            (vec![inter], vec![0.0; inter]),
        );
        t.insert(
            format!("{p}output.dense.weight"),
            (vec![d_enc, inter], det_weights(s + 6, d_enc * inter, 0.02)),
        );
        t.insert(
            format!("{p}output.dense.bias"),
            (vec![d_enc], vec![0.0; d_enc]),
        );
    }
    t.insert(
        "encoder.layernorm.weight".into(),
        (vec![d_enc], vec![1.0; d_enc]),
    );
    t.insert(
        "encoder.layernorm.bias".into(),
        (vec![d_enc], vec![0.0; d_enc]),
    );

    // Decoder embeddings: orthogonal basis rows for clean tied-head separation.
    // Row v has +3.0 at slot 2*v and -3.0 at slot 2*v+1 (zero-mean unit direction).
    let mut embed = vec![0.0f32; vocab * d_dec];
    for v in 0..vocab {
        embed[v * d_dec + 2 * v] = 3.0;
        embed[v * d_dec + 2 * v + 1] = -3.0;
    }
    t.insert(
        "decoder.model.decoder.embed_tokens.weight".into(),
        (vec![vocab, d_dec], embed),
    );

    // Position table [max_pos + 2, d_dec] (offset 2):
    // step 0 (idx 2) -> target token 4 ("Hello")
    // step 1 (idx 3) -> target token 5 ("Ġworld")
    // step 2 (idx 4) -> target token 2 ("</s>" EOS)
    let mut pos = vec![0.0f32; (max_pos + 2) * d_dec];
    for (step, target_tok) in [(0usize, 4usize), (1, 5), (2, 2)] {
        let row = (step + 2) * d_dec;
        pos[row + 2 * target_tok] = 12.0;
        pos[row + 2 * target_tok + 1] = -12.0;
    }
    t.insert(
        "decoder.model.decoder.embed_positions.weight".into(),
        (vec![max_pos + 2, d_dec], pos),
    );
    t.insert(
        "decoder.model.decoder.layernorm_embedding.weight".into(),
        (vec![d_dec], vec![1.0; d_dec]),
    );
    t.insert(
        "decoder.model.decoder.layernorm_embedding.bias".into(),
        (vec![d_dec], vec![0.0; d_dec]),
    );

    // 2 decoder layers with small non-zero weights (real int8 quant + GEMM,
    // while residual stream keeps target direction dominant).
    for i in 0..2 {
        let p = format!("decoder.model.decoder.layers.{i}.");
        let s = (i as u64 + 10) * 1000;
        for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            t.insert(
                format!("{p}self_attn.{proj}.weight"),
                (
                    vec![d_dec, d_dec],
                    det_weights(s + proj.len() as u64, d_dec * d_dec, 0.015),
                ),
            );
            t.insert(
                format!("{p}self_attn.{proj}.bias"),
                (vec![d_dec], vec![0.0; d_dec]),
            );
        }
        t.insert(
            format!("{p}self_attn_layer_norm.weight"),
            (vec![d_dec], vec![1.0; d_dec]),
        );
        t.insert(
            format!("{p}self_attn_layer_norm.bias"),
            (vec![d_dec], vec![0.0; d_dec]),
        );

        for (proj, in_d) in [
            ("q_proj", d_dec),
            ("k_proj", d_enc),
            ("v_proj", d_enc),
            ("out_proj", d_dec),
        ] {
            t.insert(
                format!("{p}encoder_attn.{proj}.weight"),
                (
                    vec![d_dec, in_d],
                    det_weights(s + 50 + proj.len() as u64, d_dec * in_d, 0.015),
                ),
            );
            t.insert(
                format!("{p}encoder_attn.{proj}.bias"),
                (vec![d_dec], vec![0.0; d_dec]),
            );
        }
        t.insert(
            format!("{p}encoder_attn_layer_norm.weight"),
            (vec![d_dec], vec![1.0; d_dec]),
        );
        t.insert(
            format!("{p}encoder_attn_layer_norm.bias"),
            (vec![d_dec], vec![0.0; d_dec]),
        );

        t.insert(
            format!("{p}fc1.weight"),
            (vec![ffn, d_dec], det_weights(s + 91, ffn * d_dec, 0.015)),
        );
        t.insert(format!("{p}fc1.bias"), (vec![ffn], vec![0.0; ffn]));
        t.insert(
            format!("{p}fc2.weight"),
            (vec![d_dec, ffn], det_weights(s + 92, d_dec * ffn, 0.015)),
        );
        t.insert(format!("{p}fc2.bias"), (vec![d_dec], vec![0.0; d_dec]));
        t.insert(
            format!("{p}final_layer_norm.weight"),
            (vec![d_dec], vec![1.0; d_dec]),
        );
        t.insert(
            format!("{p}final_layer_norm.bias"),
            (vec![d_dec], vec![0.0; d_dec]),
        );
    }
    t
}

// ───────────────────── Synthetic micro-pix2tex fixture ───────────────────────

const PIX2TEX_TOKENIZER_JSON: &str = r#"{
  "added_tokens": [
    {"id": 0, "content": "[PAD]", "special": true},
    {"id": 1, "content": "[BOS]", "special": true},
    {"id": 2, "content": "[EOS]", "special": true}
  ],
  "model": {
    "type": "BPE",
    "vocab": {
      "[PAD]": 0,
      "[BOS]": 1,
      "[EOS]": 2,
      "E": 3,
      "Ġ=": 4,
      "Ġmc^2": 5,
      "\\frac": 6,
      "{1}{2}": 7
    },
    "merges": []
  }
}"#;

/// Build a valid exact-architecture micro-pix2tex safetensors checkpoint:
/// ResNetV2 stages `[1, 1, 1]` (`stem_ch=4, out=[4, 8, 16]`, total stride 16),
/// `pos_rows=2, pos_cols=2` (`max_h=32, max_w=32`), ViT `dim=16, depth=2`,
/// x-transformers decoder `depth=2, inner=16, ff=32, vocab=8, max_seq=16`.
///
/// Emits deterministic multi-token LaTeX `[1, 3, 4, 5, 2]` -> `"E = mc^2"`
/// under both F32 and INT8 quantization.
fn build_micro_pix2tex_tensors() -> BTreeMap<String, (Vec<usize>, Vec<f32>)> {
    let dim = 16usize;
    let inner = 16usize;
    let enc_mlp = 32usize;
    let dec_ff = 32usize;
    let vocab = 8usize;
    let max_seq = 16usize;
    let b = "encoder.patch_embed.backbone.";
    let mut t: BTreeMap<String, (Vec<usize>, Vec<f32>)> = BTreeMap::new();

    // Stem conv 1->4 k3 s2 + GN
    t.insert(
        format!("{b}stem.conv.weight"),
        (vec![4, 1, 3, 3], det_weights(201, 4 * 9, 0.2)),
    );
    t.insert(format!("{b}stem.norm.weight"), (vec![4], vec![1.0; 4]));
    t.insert(format!("{b}stem.norm.bias"), (vec![4], vec![0.0; 4]));

    // 3 ResNetV2 stages [1, 1, 1] with strides [1, 2, 2] -> total downsample 16
    let plan: [(usize, usize, usize, usize); 3] = [(4, 4, 4, 1), (4, 4, 8, 2), (8, 8, 16, 2)];
    for (s, &(in_ch, mid, out_ch, stride)) in plan.iter().enumerate() {
        let p = format!("{b}stages.{s}.blocks.0.");
        let seed = (s as u64 + 1) * 300;
        t.insert(
            format!("{p}conv1.weight"),
            (
                vec![mid, in_ch, 1, 1],
                det_weights(seed + 1, mid * in_ch, 0.2),
            ),
        );
        t.insert(format!("{p}norm1.weight"), (vec![mid], vec![1.0; mid]));
        t.insert(format!("{p}norm1.bias"), (vec![mid], vec![0.0; mid]));
        t.insert(
            format!("{p}conv2.weight"),
            (
                vec![mid, mid, 3, 3],
                det_weights(seed + 2, mid * mid * 9, 0.2),
            ),
        );
        t.insert(format!("{p}norm2.weight"), (vec![mid], vec![1.0; mid]));
        t.insert(format!("{p}norm2.bias"), (vec![mid], vec![0.0; mid]));
        t.insert(
            format!("{p}conv3.weight"),
            (
                vec![out_ch, mid, 1, 1],
                det_weights(seed + 3, out_ch * mid, 0.2),
            ),
        );
        t.insert(
            format!("{p}norm3.weight"),
            (vec![out_ch], vec![1.0; out_ch]),
        );
        t.insert(format!("{p}norm3.bias"), (vec![out_ch], vec![0.0; out_ch]));
        if in_ch != out_ch || stride != 1 {
            t.insert(
                format!("{p}downsample.conv.weight"),
                (
                    vec![out_ch, in_ch, 1, 1],
                    det_weights(seed + 4, out_ch * in_ch, 0.2),
                ),
            );
            t.insert(
                format!("{p}downsample.norm.weight"),
                (vec![out_ch], vec![1.0; out_ch]),
            );
            t.insert(
                format!("{p}downsample.norm.bias"),
                (vec![out_ch], vec![0.0; out_ch]),
            );
        }
    }

    // HybridViT projection + cls + 2x2 pos_embed + 2 ViT blocks
    t.insert(
        "encoder.patch_embed.proj.weight".into(),
        (vec![dim, 16, 1, 1], det_weights(401, dim * 16, 0.02)),
    );
    t.insert(
        "encoder.patch_embed.proj.bias".into(),
        (vec![dim], vec![0.0; dim]),
    );
    t.insert(
        "encoder.cls_token".into(),
        (vec![1, 1, dim], det_weights(402, dim, 0.02)),
    );
    t.insert(
        "encoder.pos_embed".into(),
        (vec![1, 5, dim], det_weights(403, 5 * dim, 0.02)),
    );

    for i in 0..2 {
        let p = format!("encoder.blocks.{i}.");
        let s = (i as u64 + 5) * 500;
        t.insert(format!("{p}norm1.weight"), (vec![dim], vec![1.0; dim]));
        t.insert(format!("{p}norm1.bias"), (vec![dim], vec![0.0; dim]));
        t.insert(
            format!("{p}attn.qkv.weight"),
            (vec![3 * dim, dim], det_weights(s + 1, 3 * dim * dim, 0.02)),
        );
        t.insert(
            format!("{p}attn.qkv.bias"),
            (vec![3 * dim], vec![0.0; 3 * dim]),
        );
        t.insert(
            format!("{p}attn.proj.weight"),
            (vec![dim, dim], det_weights(s + 2, dim * dim, 0.02)),
        );
        t.insert(format!("{p}attn.proj.bias"), (vec![dim], vec![0.0; dim]));
        t.insert(format!("{p}norm2.weight"), (vec![dim], vec![1.0; dim]));
        t.insert(format!("{p}norm2.bias"), (vec![dim], vec![0.0; dim]));
        t.insert(
            format!("{p}mlp.fc1.weight"),
            (vec![enc_mlp, dim], det_weights(s + 3, enc_mlp * dim, 0.02)),
        );
        t.insert(
            format!("{p}mlp.fc1.bias"),
            (vec![enc_mlp], vec![0.0; enc_mlp]),
        );
        t.insert(
            format!("{p}mlp.fc2.weight"),
            (vec![dim, enc_mlp], det_weights(s + 4, dim * enc_mlp, 0.02)),
        );
        t.insert(format!("{p}mlp.fc2.bias"), (vec![dim], vec![0.0; dim]));
    }
    t.insert("encoder.norm.weight".into(), (vec![dim], vec![1.0; dim]));
    t.insert("encoder.norm.bias".into(), (vec![dim], vec![0.0; dim]));

    // x-transformers decoder (2 layers -> 6 sublayers)
    t.insert(
        "decoder.net.token_emb.weight".into(),
        (vec![vocab, dim], det_weights(601, vocab * dim, 0.05)),
    );
    // Position signals: step 0->3("E"), 1->4("Ġ="), 2->5("Ġmc^2"), 3->2("[EOS]")
    let mut pos_emb = vec![0.0f32; max_seq * dim];
    for (step, target_tok) in [(0usize, 3usize), (1, 4), (2, 5), (3, 2)] {
        pos_emb[step * dim + 2 * target_tok] = 10.0;
        pos_emb[step * dim + 2 * target_tok + 1] = -10.0;
    }
    t.insert(
        "decoder.net.pos_emb.emb.weight".into(),
        (vec![max_seq, dim], pos_emb),
    );

    for l in 0..2 {
        let base = 3 * l;
        for sub in [base, base + 1] {
            let p = format!("decoder.net.attn_layers.layers.{sub}.");
            let s = (sub as u64 + 1) * 700;
            t.insert(format!("{p}0.weight"), (vec![dim], vec![1.0; dim]));
            t.insert(format!("{p}0.bias"), (vec![dim], vec![0.0; dim]));
            t.insert(
                format!("{p}1.to_q.weight"),
                (vec![inner, dim], det_weights(s + 1, inner * dim, 0.015)),
            );
            t.insert(
                format!("{p}1.to_k.weight"),
                (vec![inner, dim], det_weights(s + 2, inner * dim, 0.015)),
            );
            t.insert(
                format!("{p}1.to_v.weight"),
                (vec![inner, dim], det_weights(s + 3, inner * dim, 0.015)),
            );
            t.insert(
                format!("{p}1.to_out.0.weight"),
                (
                    vec![2 * dim, inner],
                    det_weights(s + 4, 2 * dim * inner, 0.015),
                ),
            );
            t.insert(
                format!("{p}1.to_out.0.bias"),
                (vec![2 * dim], vec![0.0; 2 * dim]),
            );
        }
        let ff_sub = base + 2;
        let pf = format!("decoder.net.attn_layers.layers.{ff_sub}.");
        let sf = (ff_sub as u64 + 1) * 900;
        t.insert(format!("{pf}0.weight"), (vec![dim], vec![1.0; dim]));
        t.insert(format!("{pf}0.bias"), (vec![dim], vec![0.0; dim]));
        t.insert(
            format!("{pf}1.net.0.proj.weight"),
            (
                vec![2 * dec_ff, dim],
                det_weights(sf + 1, 2 * dec_ff * dim, 0.015),
            ),
        );
        t.insert(
            format!("{pf}1.net.0.proj.bias"),
            (vec![2 * dec_ff], vec![0.0; 2 * dec_ff]),
        );
        t.insert(
            format!("{pf}1.net.2.weight"),
            (vec![dim, dec_ff], det_weights(sf + 2, dim * dec_ff, 0.015)),
        );
        t.insert(format!("{pf}1.net.2.bias"), (vec![dim], vec![0.0; dim]));
    }
    t.insert(
        "decoder.net.norm.weight".into(),
        (vec![dim], vec![1.0; dim]),
    );
    t.insert("decoder.net.norm.bias".into(), (vec![dim], vec![0.0; dim]));

    let mut head_w = vec![0.0f32; vocab * dim];
    for v in 0..vocab {
        head_w[v * dim + 2 * v] = 3.0;
        head_w[v * dim + 2 * v + 1] = -3.0;
    }
    t.insert(
        "decoder.net.to_logits.weight".into(),
        (vec![vocab, dim], head_w),
    );
    t.insert(
        "decoder.net.to_logits.bias".into(),
        (vec![vocab], vec![0.0; vocab]),
    );
    t
}

fn setup_trocr_package(dir: &Path) -> (PathBuf, PathBuf, PathBuf) {
    let st_bytes = build_safetensors_f32(&build_micro_trocr_tensors());
    let st_path = dir.join("trocr_src.safetensors");
    std::fs::write(&st_path, &st_bytes).expect("write trocr safetensors");
    std::fs::write(dir.join("vocab.json"), TROCR_VOCAB_JSON.as_bytes()).expect("write vocab.json");
    std::fs::write(dir.join("merges.txt"), TROCR_MERGES_TXT).expect("write merges.txt");

    let f32_path = dir.join("trocr.f32.focrq");
    let int8_path = dir.join("trocr.int8.focrq");
    let out_f32 = run_focr(
        &[
            "convert",
            st_path.to_str().unwrap(),
            "-o",
            f32_path.to_str().unwrap(),
            "--model-id",
            "trocr",
            "--quant",
            "f32",
        ],
        &[],
    );
    assert!(
        out_f32.status.success(),
        "focr convert trocr f32 failed: {}",
        String::from_utf8_lossy(&out_f32.stderr)
    );
    let out_i8 = run_focr(
        &[
            "convert",
            st_path.to_str().unwrap(),
            "-o",
            int8_path.to_str().unwrap(),
            "--model-id",
            "trocr",
            "--quant",
            "int8",
        ],
        &[],
    );
    assert!(
        out_i8.status.success(),
        "focr convert trocr int8 failed: {}",
        String::from_utf8_lossy(&out_i8.stderr)
    );
    (st_path, f32_path, int8_path)
}

fn setup_pix2tex_package(dir: &Path) -> (PathBuf, PathBuf, PathBuf) {
    let st_bytes = build_safetensors_f32(&build_micro_pix2tex_tensors());
    let st_path = dir.join("pix2tex_src.safetensors");
    std::fs::write(&st_path, &st_bytes).expect("write pix2tex safetensors");
    std::fs::write(
        dir.join("tokenizer.json"),
        PIX2TEX_TOKENIZER_JSON.as_bytes(),
    )
    .expect("write tokenizer.json");

    let f32_path = dir.join("pix2tex.f32.focrq");
    let int8_path = dir.join("pix2tex.int8.focrq");
    let out_f32 = run_focr(
        &[
            "convert",
            st_path.to_str().unwrap(),
            "-o",
            f32_path.to_str().unwrap(),
            "--model-id",
            "pix2tex",
            "--quant",
            "f32",
        ],
        &[],
    );
    assert!(
        out_f32.status.success(),
        "focr convert pix2tex f32 failed: {}",
        String::from_utf8_lossy(&out_f32.stderr)
    );
    let out_i8 = run_focr(
        &[
            "convert",
            st_path.to_str().unwrap(),
            "-o",
            int8_path.to_str().unwrap(),
            "--model-id",
            "pix2tex",
            "--quant",
            "int8",
        ],
        &[],
    );
    assert!(
        out_i8.status.success(),
        "focr convert pix2tex int8 failed: {}",
        String::from_utf8_lossy(&out_i8.stderr)
    );
    (st_path, f32_path, int8_path)
}

// ────────────────────────── Acceptance Tests ─────────────────────────────────

#[test]
fn registry_and_cli_models_report_trocr_and_pix2tex_honestly() {
    for id in ["trocr", "pix2tex"] {
        let arch = model_arch::arch_by_id(id).expect("registered");
        assert_eq!(arch.maturity(), Maturity::Experimental);
        assert!(arch.implemented());
        assert_eq!(arch.decode_contract().eos_token_id, 2);
        assert!(arch.required_quant_recipe("int8").is_some());
        assert!(arch.required_quant_recipe("f32").is_some());
    }

    let home = temp_dir("models-json");
    let out = run_focr(&["models", "--json"], &[("HOME", home.to_str().unwrap())]);
    assert!(
        out.status.success(),
        "focr models --json failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).expect("valid json");
    let models = v["models"].as_array().expect("models array");
    for id in ["trocr", "pix2tex"] {
        let entry = models
            .iter()
            .find(|m| m["id"].as_str() == Some(id))
            .expect("model present in CLI JSON");
        assert_eq!(entry["status"], "experimental");
        assert_eq!(entry["implemented"], true);
        // Fresh HOME has no installed local weights and pull manifest does not publish them yet.
        assert_eq!(entry["installed"], false);
        assert_eq!(entry["pull"]["available"], false);
    }
}

#[test]
fn trocr_end_to_end_cli_library_cold_warm_and_batch_parity() {
    let _guard = GLOBAL_CTRL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = temp_dir("trocr-e2e");
    let (_st, f32_path, int8_path) = setup_trocr_package(&dir);

    let img_a_path = dir.join("handwriting_a.png");
    let img_b_path = dir.join("handwriting_b.png");
    let img_a = sample_image(64, 32, true);
    let img_b = sample_image(48, 48, false);
    write_png(&img_a_path, &img_a);
    write_png(&img_b_path, &img_b);

    // 1. Library cold load vs warm reuse (both F32 and INT8 artifacts)
    for model_path in [&f32_path, &int8_path] {
        let cold = OcrModel::load(model_path).expect("cold load trocr");
        assert_eq!(cold.arch().id(), "trocr");
        let text_cold = cold.recognize(&img_a_path).expect("cold recognize");
        let report_cold = cold.take_last_decode().expect("decode report");
        assert_eq!(report_cold.ids, vec![2, 4, 5, 2]);
        assert_eq!(text_cold, "Hello world");

        // Warm call on same model handle
        let text_warm = cold.recognize(&img_a_path).expect("warm recognize");
        let report_warm = cold.take_last_decode().expect("warm report");
        assert_eq!(text_warm, text_cold);
        assert_eq!(report_warm.ids, report_cold.ids);

        // Batch parity (file batch AND in-memory image batch match sequential bit-for-bit)
        let seq_a = cold.recognize(&img_a_path).expect("seq a");
        let seq_b = cold.recognize(&img_b_path).expect("seq b");
        let batch_paths = cold.recognize_batch(&[img_a_path.as_path(), img_b_path.as_path()]);
        assert_eq!(batch_paths.len(), 2);
        assert_eq!(batch_paths[0].as_ref().expect("batch 0"), &seq_a);
        assert_eq!(batch_paths[1].as_ref().expect("batch 1"), &seq_b);

        let batch_imgs = cold
            .recognize_images_batch(&[img_a.clone(), img_b.clone()])
            .expect("recognize_images_batch");
        assert_eq!(batch_imgs.len(), 2);
        assert_eq!(batch_imgs[0].markdown, seq_a);
        assert_eq!(batch_imgs[1].markdown, seq_b);

        drop(cold);
        // Full reload after dropping last Arc (second cold load)
        let reloaded = OcrModel::load(model_path).expect("reload trocr");
        assert_eq!(
            reloaded.recognize(&img_a_path).expect("reloaded"),
            text_cold
        );
    }

    // 2. Byte-loaded in-memory OcrModel::from_weights with SidecarBundle
    let f32_bytes = std::fs::read(&f32_path).expect("read f32 bytes");
    let mem_model = OcrModel::from_weights(
        Weights::from_bytes(f32_bytes).expect("parse weights"),
        SidecarBundle {
            roberta_pair: Some([
                TROCR_VOCAB_JSON.as_bytes().to_vec(),
                TROCR_MERGES_TXT.to_vec(),
            ]),
            ..SidecarBundle::default()
        },
    )
    .expect("in-memory trocr");
    assert_eq!(
        mem_model
            .recognize_dynamic(img_a.clone())
            .expect("in-memory recognize"),
        "Hello world"
    );

    // 3. Installed CLI (`focr ocr --task handwriting --model ...`) plain + JSON + margins
    let cli_plain = run_focr(
        &[
            "ocr",
            "--task",
            "handwriting",
            "--model",
            int8_path.to_str().unwrap(),
            img_a_path.to_str().unwrap(),
        ],
        &[],
    );
    assert!(
        cli_plain.status.success(),
        "cli trocr failed: {}",
        String::from_utf8_lossy(&cli_plain.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&cli_plain.stdout).trim(),
        "Hello world"
    );

    let cli_json = run_focr(
        &[
            "ocr",
            "--task",
            "handwriting",
            "--json",
            "--include-raw-token-margins",
            "--model",
            int8_path.to_str().unwrap(),
            img_a_path.to_str().unwrap(),
        ],
        &[],
    );
    assert!(
        cli_json.status.success(),
        "cli trocr json failed: {}",
        String::from_utf8_lossy(&cli_json.stderr)
    );
    let parsed: serde_json::Value = serde_json::from_slice(&cli_json.stdout).expect("cli json");
    assert_eq!(parsed["markdown"], "Hello world");
    assert_eq!(parsed["raw_token_margins"]["uncalibrated"], true);
    assert_eq!(parsed["raw_token_margins"]["token_count"], 3);
}

#[test]
fn pix2tex_end_to_end_cli_library_cold_warm_and_batch_parity() {
    let _guard = GLOBAL_CTRL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = temp_dir("pix2tex-e2e");
    let (_st, f32_path, int8_path) = setup_pix2tex_package(&dir);

    let img_a_path = dir.join("formula_a.png");
    let img_b_path = dir.join("formula_b.png");
    let img_a = sample_image(80, 32, true);
    let img_b = sample_image(60, 28, false);
    write_png(&img_a_path, &img_a);
    write_png(&img_b_path, &img_b);

    // 1. Library cold load, warm reuse, and batch parity for both F32 & INT8
    for model_path in [&f32_path, &int8_path] {
        let cold = OcrModel::load(model_path).expect("cold load pix2tex");
        assert_eq!(cold.arch().id(), "pix2tex");
        let latex_cold = cold.recognize(&img_a_path).expect("cold recognize");
        let report_cold = cold.take_last_decode().expect("decode report");
        assert_eq!(report_cold.ids, vec![1, 3, 4, 5, 2]);
        assert_eq!(latex_cold, "E = mc^2");

        let latex_warm = cold.recognize(&img_a_path).expect("warm recognize");
        assert_eq!(latex_warm, latex_cold);

        let seq_a = cold.recognize(&img_a_path).expect("seq a");
        let seq_b = cold.recognize(&img_b_path).expect("seq b");
        let batch_paths = cold.recognize_batch(&[img_a_path.as_path(), img_b_path.as_path()]);
        assert_eq!(batch_paths[0].as_ref().expect("batch 0"), &seq_a);
        assert_eq!(batch_paths[1].as_ref().expect("batch 1"), &seq_b);

        let batch_imgs = cold
            .recognize_images_batch(&[img_a.clone(), img_b.clone()])
            .expect("recognize_images_batch");
        assert_eq!(batch_imgs[0].markdown, seq_a);
        assert_eq!(batch_imgs[1].markdown, seq_b);

        drop(cold);
        let reloaded = OcrModel::load(model_path).expect("reload pix2tex");
        assert_eq!(
            reloaded.recognize(&img_a_path).expect("reloaded"),
            latex_cold
        );
    }

    // 2. Byte-loaded in-memory OcrModel::from_weights
    let f32_bytes = std::fs::read(&f32_path).expect("read f32 bytes");
    let mem_model = OcrModel::from_weights(
        Weights::from_bytes(f32_bytes).expect("parse weights"),
        SidecarBundle {
            pix2tex_tokenizer_json: Some(PIX2TEX_TOKENIZER_JSON.as_bytes().to_vec()),
            ..SidecarBundle::default()
        },
    )
    .expect("in-memory pix2tex");
    assert_eq!(
        mem_model
            .recognize_dynamic(img_a.clone())
            .expect("in-memory recognize"),
        "E = mc^2"
    );

    // 3. Installed CLI (`focr ocr --task formula --model ...`) plain + JSON + margins
    let cli_plain = run_focr(
        &[
            "ocr",
            "--task",
            "formula",
            "--model",
            int8_path.to_str().unwrap(),
            img_a_path.to_str().unwrap(),
        ],
        &[],
    );
    assert!(
        cli_plain.status.success(),
        "cli pix2tex failed: {}",
        String::from_utf8_lossy(&cli_plain.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&cli_plain.stdout).trim(),
        "E = mc^2"
    );

    let cli_json = run_focr(
        &[
            "ocr",
            "--task",
            "formula",
            "--json",
            "--include-raw-token-margins",
            "--model",
            int8_path.to_str().unwrap(),
            img_a_path.to_str().unwrap(),
        ],
        &[],
    );
    assert!(
        cli_json.status.success(),
        "cli pix2tex json failed: {}",
        String::from_utf8_lossy(&cli_json.stderr)
    );
    let parsed: serde_json::Value = serde_json::from_slice(&cli_json.stdout).expect("cli json");
    assert_eq!(parsed["markdown"], "E = mc^2");
    assert_eq!(parsed["raw_token_margins"]["uncalibrated"], true);
    assert_eq!(parsed["raw_token_margins"]["token_count"], 4);
}

#[test]
fn negative_controls_reject_mismatched_tensors_missing_tokenizers_and_wrong_families() {
    let _guard = GLOBAL_CTRL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = temp_dir("negatives");
    let trocr_dir = dir.join("trocr");
    let pix_dir = dir.join("pix2tex");
    std::fs::create_dir_all(&trocr_dir).unwrap();
    std::fs::create_dir_all(&pix_dir).unwrap();
    let (_st_t, trocr_f32, _trocr_i8) = setup_trocr_package(&trocr_dir);
    let (_st_p, pix_f32, _pix_i8) = setup_pix2tex_package(&pix_dir);

    let img_path = dir.join("sample.png");
    let img = sample_image(48, 32, true);
    write_png(&img_path, &img);

    // ── A. Wrong model family: ZERO silent default model substitution ──
    // 1. --task handwriting with NO --model must refuse (never fall back to unlimited-ocr)
    let no_model_hw = run_focr(
        &["ocr", "--task", "handwriting", img_path.to_str().unwrap()],
        &[],
    );
    assert_eq!(
        no_model_hw.status.code(),
        Some(2),
        "must refuse missing trocr"
    );

    // 2. --task handwriting with explicit pix2tex model must refuse (exit 2)
    let wrong_hw = run_focr(
        &[
            "ocr",
            "--task",
            "handwriting",
            "--model",
            pix_f32.to_str().unwrap(),
            img_path.to_str().unwrap(),
        ],
        &[],
    );
    assert_eq!(
        wrong_hw.status.code(),
        Some(2),
        "pix2tex must be refused for handwriting"
    );

    // 3. --task formula with explicit trocr model must refuse (exit 2)
    let wrong_fm = run_focr(
        &[
            "ocr",
            "--task",
            "formula",
            "--model",
            trocr_f32.to_str().unwrap(),
            img_path.to_str().unwrap(),
        ],
        &[],
    );
    assert_eq!(
        wrong_fm.status.code(),
        Some(2),
        "trocr must be refused for formula"
    );

    // 4. Ambiguous filename `mystery.focrq` holding pix2tex passed to --task handwriting
    //    must be caught by header validation (exit 2), never silently executed!
    let mystery_pix = dir.join("mystery_a.focrq");
    std::fs::copy(&pix_f32, &mystery_pix).unwrap();
    let ambig_hw = run_focr(
        &[
            "ocr",
            "--task",
            "handwriting",
            "--model",
            mystery_pix.to_str().unwrap(),
            img_path.to_str().unwrap(),
        ],
        &[],
    );
    assert_eq!(
        ambig_hw.status.code(),
        Some(2),
        "ambiguous pix2tex file must be rejected by header check for handwriting: {}",
        String::from_utf8_lossy(&ambig_hw.stderr)
    );

    let mystery_trocr = dir.join("mystery_b.focrq");
    std::fs::copy(&trocr_f32, &mystery_trocr).unwrap();
    let ambig_fm = run_focr(
        &[
            "ocr",
            "--task",
            "formula",
            "--model",
            mystery_trocr.to_str().unwrap(),
            img_path.to_str().unwrap(),
        ],
        &[],
    );
    assert_eq!(
        ambig_fm.status.code(),
        Some(2),
        "ambiguous trocr file must be rejected by header check for formula: {}",
        String::from_utf8_lossy(&ambig_fm.stderr)
    );

    // ── B. Cross-family weights inside tagged `.focrq` header ──
    let trocr_arch = model_arch::arch_by_id("trocr").unwrap();
    let pix_arch = model_arch::arch_by_id("pix2tex").unwrap();
    let pix_st =
        Weights::from_bytes(build_safetensors_f32(&build_micro_pix2tex_tensors())).unwrap();
    let cross_trocr_blob =
        safetensors_to_focrq(&pix_st, ConvertQuant::F32, 0, [1u8; 32], trocr_arch).unwrap();
    let cross_trocr_w = Weights::from_bytes(cross_trocr_blob).unwrap();
    let err = trocr::hydrate_statics(&cross_trocr_w)
        .err()
        .expect("cross-family must fail");
    assert!(matches!(err, FocrError::FormatMismatch(_)), "got {err:?}");

    let trocr_st =
        Weights::from_bytes(build_safetensors_f32(&build_micro_trocr_tensors())).unwrap();
    let cross_pix_blob =
        safetensors_to_focrq(&trocr_st, ConvertQuant::F32, 0, [2u8; 32], pix_arch).unwrap();
    let cross_pix_w = Weights::from_bytes(cross_pix_blob).unwrap();
    let err = pix2tex::hydrate_statics(&cross_pix_w)
        .err()
        .expect("cross-family must fail");
    assert!(matches!(err, FocrError::FormatMismatch(_)), "got {err:?}");

    // ── C. Mismatched tensor shape & missing required tensor ──
    let mut bad_trocr = build_micro_trocr_tensors();
    bad_trocr.insert(
        "decoder.model.decoder.layers.0.fc1.weight".into(),
        (vec![32, 8], vec![0.0; 32 * 8]), // wrong in_features (8 != 16)
    );
    let bad_trocr_blob = safetensors_to_focrq(
        &Weights::from_bytes(build_safetensors_f32(&bad_trocr)).unwrap(),
        ConvertQuant::F32,
        0,
        [3u8; 32],
        trocr_arch,
    )
    .unwrap();
    let err = trocr::hydrate_statics(&Weights::from_bytes(bad_trocr_blob).unwrap())
        .err()
        .expect("mismatched trocr tensor must fail");
    assert!(matches!(err, FocrError::FormatMismatch(_)), "got {err:?}");

    let mut missing_pix = build_micro_pix2tex_tensors();
    missing_pix.remove("encoder.norm.weight");
    let missing_pix_blob = safetensors_to_focrq(
        &Weights::from_bytes(build_safetensors_f32(&missing_pix)).unwrap(),
        ConvertQuant::F32,
        0,
        [4u8; 32],
        pix_arch,
    )
    .unwrap();
    let err = pix2tex::hydrate_statics(&Weights::from_bytes(missing_pix_blob).unwrap())
        .err()
        .expect("missing pix2tex tensor must fail");
    assert!(matches!(err, FocrError::FormatMismatch(_)), "got {err:?}");

    // ── D. Missing and corrupt tokenizer sidecars (disk & in-memory) ──
    let missing_tok_trocr_dir = dir.join("missing_tok_trocr");
    std::fs::create_dir_all(&missing_tok_trocr_dir).unwrap();
    let trocr_no_tok = missing_tok_trocr_dir.join("trocr.focrq");
    std::fs::copy(&trocr_f32, &trocr_no_tok).unwrap();
    let cli_missing_t = run_focr(
        &[
            "ocr",
            "--task",
            "handwriting",
            "--model",
            trocr_no_tok.to_str().unwrap(),
            img_path.to_str().unwrap(),
        ],
        &[],
    );
    assert_eq!(
        cli_missing_t.status.code(),
        Some(3),
        "missing trocr vocab -> exit 3"
    );

    // Corrupt RoBERTa vocab missing </s>=2 -> exit 7 (FormatMismatch)
    std::fs::write(missing_tok_trocr_dir.join("vocab.json"), br#"{"foo": 0}"#).unwrap();
    std::fs::write(missing_tok_trocr_dir.join("merges.txt"), b"#version: 0.2\n").unwrap();
    let cli_corrupt_t = run_focr(
        &[
            "ocr",
            "--task",
            "handwriting",
            "--model",
            trocr_no_tok.to_str().unwrap(),
            img_path.to_str().unwrap(),
        ],
        &[],
    );
    assert_eq!(
        cli_corrupt_t.status.code(),
        Some(7),
        "corrupt trocr vocab -> exit 7"
    );

    let missing_tok_pix_dir = dir.join("missing_tok_pix");
    std::fs::create_dir_all(&missing_tok_pix_dir).unwrap();
    let pix_no_tok = missing_tok_pix_dir.join("pix2tex.focrq");
    std::fs::copy(&pix_f32, &pix_no_tok).unwrap();
    let cli_missing_p = run_focr(
        &[
            "ocr",
            "--task",
            "formula",
            "--model",
            pix_no_tok.to_str().unwrap(),
            img_path.to_str().unwrap(),
        ],
        &[],
    );
    assert_eq!(
        cli_missing_p.status.code(),
        Some(3),
        "missing pix2tex tokenizer -> exit 3"
    );

    // Foreign tokenizer JSON missing [PAD]/[BOS]/[EOS] -> exit 7
    std::fs::write(
        missing_tok_pix_dir.join("tokenizer.json"),
        br#"{"added_tokens":[],"model":{"vocab":{"a":0}}}"#,
    )
    .unwrap();
    let cli_corrupt_p = run_focr(
        &[
            "ocr",
            "--task",
            "formula",
            "--model",
            pix_no_tok.to_str().unwrap(),
            img_path.to_str().unwrap(),
        ],
        &[],
    );
    assert_eq!(
        cli_corrupt_p.status.code(),
        Some(7),
        "foreign pix2tex tokenizer -> exit 7"
    );

    // In-memory byte-loaded models missing sidecars must fail with ModelNotFound
    let mem_trocr = OcrModel::from_weights(
        Weights::from_bytes(std::fs::read(&trocr_f32).unwrap()).unwrap(),
        SidecarBundle::default(),
    )
    .unwrap();
    assert!(matches!(
        mem_trocr.recognize_dynamic(img.clone()),
        Err(FocrError::ModelNotFound(_))
    ));
    let mem_pix = OcrModel::from_weights(
        Weights::from_bytes(std::fs::read(&pix_f32).unwrap()).unwrap(),
        SidecarBundle::default(),
    )
    .unwrap();
    assert!(matches!(
        mem_pix.recognize_dynamic(img),
        Err(FocrError::ModelNotFound(_))
    ));

    // Corrupt `.focrq` with missing tensor checked via FocrqBuilder
    let mut builder = FocrqBuilder::new()
        .with_model_id("trocr")
        .with_license_notice(trocr_arch.license_notice());
    builder
        .add_tensor("dummy", WriteDType::F32, vec![1], vec![0, 0, 0, 0])
        .expect("add dummy");
    let empty_trocr = builder.build();
    let err = trocr::hydrate_statics(&Weights::from_bytes(empty_trocr).unwrap())
        .err()
        .expect("empty trocr artifact must fail");
    assert!(matches!(err, FocrError::FormatMismatch(_)));
}

#[test]
fn cancellation_and_scratch_budgets_enforced_for_trocr_and_pix2tex() {
    let _guard = GLOBAL_CTRL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = temp_dir("ctrl-budget");
    let trocr_dir = dir.join("trocr");
    let pix_dir = dir.join("pix2tex");
    std::fs::create_dir_all(&trocr_dir).unwrap();
    std::fs::create_dir_all(&pix_dir).unwrap();
    let (_st_t, trocr_f32, _trocr_i8) = setup_trocr_package(&trocr_dir);
    let (_st_p, pix_f32, _pix_i8) = setup_pix2tex_package(&pix_dir);

    let img_path = dir.join("input.png");
    let img = sample_image(48, 32, true);
    write_png(&img_path, &img);

    let trocr_model: Arc<OcrModel> = OcrModel::load(&trocr_f32).expect("load trocr");
    let pix_model: Arc<OcrModel> = OcrModel::load(&pix_f32).expect("load pix2tex");

    // 1. Tight scratch budget refuses BOTH models via library API AND CLI (exit 5)
    struct ScratchReset;
    impl Drop for ScratchReset {
        fn drop(&mut self) {
            set_scratch_budget_bytes(None);
        }
    }
    {
        let _reset = ScratchReset;
        set_scratch_budget_bytes(Some(16));
        let t_err = trocr_model
            .recognize_dynamic(img.clone())
            .expect_err("tight scratch must refuse trocr");
        assert!(matches!(t_err, FocrError::Timeout(_)), "got {t_err:?}");
        assert!(t_err.to_string().contains("scratch budget"), "{t_err}");

        let p_err = pix_model
            .recognize_dynamic(img.clone())
            .expect_err("tight scratch must refuse pix2tex");
        assert!(matches!(p_err, FocrError::Timeout(_)), "got {p_err:?}");
        assert!(p_err.to_string().contains("scratch budget"), "{p_err}");

        // Generous budget succeeds
        set_scratch_budget_bytes(Some(16 * 1024 * 1024));
        assert_eq!(
            trocr_model.recognize_dynamic(img.clone()).unwrap(),
            "Hello world"
        );
        assert_eq!(
            pix_model.recognize_dynamic(img.clone()).unwrap(),
            "E = mc^2"
        );
    }

    // CLI env FOCR_SCRATCH_BUDGET_BYTES=16 -> exit 5 (Timeout/budget exceeded)
    let cli_t_budget = run_focr(
        &[
            "ocr",
            "--task",
            "handwriting",
            "--model",
            trocr_f32.to_str().unwrap(),
            img_path.to_str().unwrap(),
        ],
        &[("FOCR_SCRATCH_BUDGET_BYTES", "16")],
    );
    assert_eq!(
        cli_t_budget.status.code(),
        Some(5),
        "trocr tight scratch -> exit 5"
    );

    let cli_p_budget = run_focr(
        &[
            "ocr",
            "--task",
            "formula",
            "--model",
            pix_f32.to_str().unwrap(),
            img_path.to_str().unwrap(),
        ],
        &[("FOCR_SCRATCH_BUDGET_BYTES", "16")],
    );
    assert_eq!(
        cli_p_budget.status.code(),
        Some(5),
        "pix2tex tight scratch -> exit 5"
    );

    // 2. Cooperative cancellation aborts cleanly with FocrError::Cancelled
    //    and recovery succeeds once shutdown is reset.
    struct CancelReset;
    impl Drop for CancelReset {
        fn drop(&mut self) {
            franken_ocr::reset_shutdown();
        }
    }
    {
        let _cancel_guard = CancelReset;
        franken_ocr::request_shutdown();
        assert!(matches!(
            trocr_model.recognize_dynamic(img.clone()),
            Err(FocrError::Cancelled)
        ));
        assert!(matches!(
            pix_model.recognize_dynamic(img.clone()),
            Err(FocrError::Cancelled)
        ));
    }
    assert_eq!(
        trocr_model.recognize_dynamic(img.clone()).unwrap(),
        "Hello world"
    );
    assert_eq!(pix_model.recognize_dynamic(img).unwrap(), "E = mc^2");
}

/// Optional real-checkpoint exact token-ID & decoded-text parity harness:
/// runs ONLY when `FOCR_AUDIT24_REAL_PARITY_DIR` points at a directory
/// containing `trocr/trocr.{f32,int8}.focrq`, `pix2tex/pix2tex.{f32,int8}.focrq`,
/// and `parity_run/parity_report.json` produced by the independent PyTorch
/// reference using the exact same weights.
#[test]
fn real_checkpoint_token_id_parity_when_configured() {
    let Ok(ref_root) = std::env::var("FOCR_AUDIT24_REAL_PARITY_DIR") else {
        eprintln!(
            "[audit24] skip real_checkpoint_token_id_parity: FOCR_AUDIT24_REAL_PARITY_DIR unset"
        );
        return;
    };
    let root = PathBuf::from(ref_root);
    let report_path = root.join("parity_run/parity_report.json");
    let report: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&report_path).expect("read parity_report.json"))
            .expect("parse parity_report.json");

    // 1. TrOCR F32 + INT8 exact token-ID & text comparison vs PyTorch
    for (tag, artifact) in [
        ("f32", root.join("trocr/trocr.f32.focrq")),
        ("int8", root.join("trocr/trocr.int8.focrq")),
    ] {
        let model = OcrModel::load(&artifact).expect("load real trocr artifact");
        let rows = report["trocr_results"].as_array().expect("trocr_results");
        let mut exact_ids = 0usize;
        let mut exact_text = 0usize;
        for row in rows {
            let sample = row["sample"].as_str().unwrap();
            let pt_ids: Vec<u32> = row["pytorch_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            let pt_text = row["pytorch_text"].as_str().unwrap();
            let img_path = root.join("parity_run/heldout_handwriting").join(sample);
            let rs_text = model.recognize(&img_path).expect("trocr recognize");
            let dec = model.take_last_decode().expect("trocr decode report");
            let ids_eq = dec.ids == pt_ids;
            let txt_eq = rs_text == pt_text;
            if ids_eq {
                exact_ids += 1;
            }
            if txt_eq {
                exact_text += 1;
            }
            eprintln!(
                "[audit24-real] trocr/{tag} {sample}: ids_eq={ids_eq} txt_eq={txt_eq} pt={pt_text:?} rs={rs_text:?} pt_ids={pt_ids:?} rs_ids={:?}",
                dec.ids
            );
        }
        eprintln!(
            "[audit24-real] trocr/{tag} summary: exact_ids={exact_ids}/{} exact_text={exact_text}/{}",
            rows.len(),
            rows.len()
        );
        if tag == "f32" {
            assert_eq!(
                exact_ids,
                rows.len(),
                "TrOCR F32 must match PyTorch token IDs exactly across all held-out samples"
            );
        }
    }

    // 2. pix2tex F32 + INT8 exact token-ID & text comparison vs PyTorch
    for (tag, artifact) in [
        ("f32", root.join("pix2tex/pix2tex.f32.focrq")),
        ("int8", root.join("pix2tex/pix2tex.int8.focrq")),
    ] {
        let model = OcrModel::load(&artifact).expect("load real pix2tex artifact");
        let rows = report["pix2tex_results"]
            .as_array()
            .expect("pix2tex_results");
        let mut exact_ids = 0usize;
        for row in rows {
            let sample = row["sample"].as_str().unwrap();
            let pt_ids: Vec<u32> = row["pytorch_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            let pt_raw = row["pytorch_raw"].as_str().unwrap();
            let img_path = root.join("parity_run/heldout_formula").join(sample);
            let rs_latex = model.recognize(&img_path).expect("pix2tex recognize");
            let dec = model.take_last_decode().expect("pix2tex decode report");
            let ids_eq = dec.ids == pt_ids;
            if ids_eq {
                exact_ids += 1;
            }
            eprintln!(
                "[audit24-real] pix2tex/{tag} {sample}: ids_eq={ids_eq} pt_raw={pt_raw:?} rs_latex={rs_latex:?} len_pt={} len_rs={}",
                pt_ids.len(),
                dec.ids.len()
            );
        }
        eprintln!(
            "[audit24-real] pix2tex/{tag} summary: exact_ids={exact_ids}/{}",
            rows.len()
        );
        if tag == "f32" {
            assert_eq!(
                exact_ids,
                rows.len(),
                "pix2tex F32 must match PyTorch token IDs exactly across all held-out samples"
            );
        }
    }
}
