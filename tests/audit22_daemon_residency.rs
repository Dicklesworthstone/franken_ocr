//! FrankenOS §27.1 (`AGT.13`) acceptance suite for
//! `Dicklesworthstone/franken_ocr#22`:
//! - Separate 6-stage latency & peak residency measurement across a pinned mix
//!   of scanned text, tables, multilingual pages, charts, photos, and large
//!   images on cold and warm paths, with recognition/layout quality comparison
//!   and bit-exact CPU preprocessing speedup verification.
//! - Concurrent multi-model residency coordination under tight memory caps:
//!   singleflight deduplication (zero duplicate silent loading), LRU idle
//!   eviction, explicit budget refusal, and caller-consent gating for
//!   quality-changing fallbacks.
//! - Cooperative cancellation during every expensive stage (`Decode`, `Layout`,
//!   `Preprocess`, `Inference`, `PageAssembly`), proving work stops promptly
//!   and incomplete pages are never cached as complete, plus reconnecting to a
//!   live resident worker with smaller limits.

#![forbid(unsafe_code)]

use std::io::Cursor;
use std::path::Path;
use std::sync::{Arc, Barrier};
use std::time::{Duration, Instant};

use franken_ocr::preprocess::pil_resample;
use franken_ocr::resident_coordinator::{
    CoordinatedPageRequest, CoordinatorError, CoordinatorLimits, DeterministicReferenceExecutor,
    EvictionPolicy, FallbackConsent, ModelWorkspaceProfile, OcrStage, ResidentCoordinator,
    StageObserver, evaluate_page_quality,
};
use franken_ocr::shared_store::{
    ArtifactRole, CancelToken, ImageNormalizationBinding, InMemoryModelStore, MappingPolicy,
    ModelArtifactSet, ModelStoreIdentity, OcrModelSelection, OverlapChargePolicy,
    PinnedArtifactSpec, PlacementPolicy, PolicyAdmissionController, SharedModelStore,
    SharedModelStoreDriver, build_minimal_focrq_fixture, sha256_hex,
};
use image::{DynamicImage, ImageFormat, Rgb, RgbImage};

const MIB: u64 = 1024 * 1024;

fn encode_png(img: &RgbImage) -> Arc<[u8]> {
    let mut out = Cursor::new(Vec::new());
    DynamicImage::ImageRgb8(img.clone())
        .write_to(&mut out, ImageFormat::Png)
        .expect("encode synthetic PNG");
    Arc::from(out.into_inner())
}

fn load_repo_fixture(rel: &str) -> Arc<[u8]> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
    let bytes = std::fs::read(&path)
        .unwrap_or_else(|e| panic!("failed to read fixture {}: {e}", path.display()));
    Arc::from(bytes)
}

/// Deterministic synthetic ruled multi-column table fixture (1400x1000 PNG).
fn synth_ruled_table_png() -> Arc<[u8]> {
    let mut img = RgbImage::from_pixel(1400, 1000, Rgb([252, 252, 252]));
    // Title banner near top
    for y in 40..72 {
        for x in 180..1220 {
            if (x / 18) % 2 == 0 {
                img.put_pixel(x, y, Rgb([20, 20, 24]));
            }
        }
    }
    // Ruled table box (y: 160..860, x: 100..1300) with 6 horizontal rules & 4 vertical rules
    for &ry in &[160u32, 260, 380, 500, 620, 740, 860] {
        for dy in 0..4 {
            for x in 100..1300 {
                img.put_pixel(x, ry + dy, Rgb([15, 15, 20]));
            }
        }
    }
    for &rx in &[100u32, 420, 740, 1020, 1296] {
        for dx in 0..4 {
            for y in 160..864 {
                img.put_pixel(rx + dx, y, Rgb([15, 15, 20]));
            }
        }
    }
    // Cell text strokes
    for row in 0..5 {
        let cy = 295 + row * 120;
        for &cx in &[140u32, 460, 780, 1060] {
            for y in cy..cy + 18 {
                for x in cx..cx + 180 {
                    if ((x + y) / 7) % 2 == 0 {
                        img.put_pixel(x, y, Rgb([35, 35, 42]));
                    }
                }
            }
        }
    }
    encode_png(&img)
}

/// Deterministic synthetic large scanned document page (2400x3200 PNG).
fn synth_large_scan_2400x3200() -> (RgbImage, Arc<[u8]>) {
    let mut img = RgbImage::from_pixel(2400, 3200, Rgb([248, 247, 244]));
    // Title band
    for y in 120..210 {
        for x in 240..2160 {
            if (x / 24) % 3 != 0 {
                img.put_pixel(x, y, Rgb([18, 20, 24]));
            }
        }
    }
    // 10 dense text paragraph lines
    for line in 0..10 {
        let y0 = 360 + line * 140;
        for y in y0..y0 + 44 {
            for x in 180..2220 {
                if ((x / 16) + (y / 11)) % 3 != 0 {
                    img.put_pixel(x, y, Rgb([28, 30, 34]));
                }
            }
        }
    }
    // Embedded ruled table in lower half (y: 1900..2900)
    for &ry in &[1900u32, 2100, 2300, 2500, 2700, 2900] {
        for dy in 0..6 {
            for x in 200..2200 {
                img.put_pixel(x, ry + dy, Rgb([16, 16, 20]));
            }
        }
    }
    for &rx in &[200u32, 850, 1500, 2194] {
        for dx in 0..6 {
            for y in 1900..2906 {
                img.put_pixel(rx + dx, y, Rgb([16, 16, 20]));
            }
        }
    }
    let png = encode_png(&img);
    (img, png)
}

/// Deterministic synthetic 5-line sheet music staff crop (768x128 PNG) within TrOMR's aspect clamp.
fn synth_music_staff_png() -> Arc<[u8]> {
    let mut img = RgbImage::from_pixel(768, 128, Rgb([252, 252, 252]));
    for &sy in &[36u32, 50, 64, 78, 92] {
        for x in 24..744 {
            img.put_pixel(x, sy, Rgb([25, 25, 25]));
        }
    }
    // Noteheads & stems
    for i in 0..8 {
        let nx = 80 + i * 80;
        for y in 48..60 {
            for x in nx..nx + 14 {
                img.put_pixel(x, y, Rgb([15, 15, 15]));
            }
        }
        for y in 20..56 {
            img.put_pixel(nx + 13, y, Rgb([15, 15, 15]));
        }
    }
    encode_png(&img)
}

fn register_profile(
    store: &InMemoryModelStore,
    coordinator: &ResidentCoordinator,
    selection: OcrModelSelection,
    base_size: Option<usize>,
    hydrated_workspace_bytes: u64,
    simulated_load_delay: Duration,
) {
    let arch_id = selection.arch_id();
    let weights_bytes =
        build_minimal_focrq_fixture(selection, "audit22.probe.weight", &[0.25, -0.5, 0.75, 1.0]);
    let tok_bytes = format!("{{\"model\":\"{arch_id}\",\"audit\":22}}").into_bytes();
    let weights_id = format!("{arch_id}/weights.focrq");
    let tok_id = format!("{arch_id}/tokenizer.json");
    store.insert(&weights_id, weights_bytes.clone());
    store.insert(&tok_id, tok_bytes.clone());

    let set = ModelArtifactSet {
        store: store.identity(),
        selection,
        normalization: ImageNormalizationBinding::canonical_for(selection, base_size),
        weights: PinnedArtifactSpec {
            role: ArtifactRole::Weights,
            artifact_id: weights_id,
            expected_sha256: sha256_hex(&weights_bytes),
            expected_bytes: weights_bytes.len() as u64,
            bound_model_id: arch_id.to_owned(),
        },
        tokenizer: PinnedArtifactSpec {
            role: ArtifactRole::Tokenizer,
            artifact_id: tok_id,
            expected_sha256: sha256_hex(&tok_bytes),
            expected_bytes: tok_bytes.len() as u64,
            bound_model_id: arch_id.to_owned(),
        },
        sidecars: Vec::new(),
    };

    coordinator.register_model(ModelWorkspaceProfile {
        artifact_set: set,
        mapping: MappingPolicy::SharedReadOnly,
        placement: PlacementPolicy::HostCpuReadOnly,
        overlap_charge: OverlapChargePolicy::SharedSingleCharge,
        hydrated_workspace_bytes,
        simulated_load_delay,
    });
}

/// Exact pixel-by-pixel reference implementation of Pillow's bicubic resampler
/// (matching the pre-optimization `pil_resample.rs` loop) for apples-to-apples
/// speedup and bit-exact zero-accuracy-loss verification on large pages.
fn naive_pil_bicubic_reference(src: &RgbImage, out_w: u32, out_h: u32) -> RgbImage {
    const PRECISION_BITS: u32 = 22;
    fn bicubic_filter(x: f64) -> f64 {
        const A: f64 = -0.5;
        let x = x.abs();
        if x < 1.0 {
            ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
        } else if x < 2.0 {
            (((x - 5.0) * x + 8.0) * x - 4.0) * A
        } else {
            0.0
        }
    }
    fn precompute(in_size: u32, out_size: u32) -> (usize, Vec<(usize, usize)>, Vec<i32>) {
        let scale = f64::from(in_size) / f64::from(out_size);
        let filterscale = if scale < 1.0 { 1.0 } else { scale };
        let support = 2.0 * filterscale;
        let ksize = (support.ceil() as usize) * 2 + 1;
        let ss = 1.0 / filterscale;
        let mut bounds = Vec::with_capacity(out_size as usize);
        let mut prekk = vec![0.0f64; out_size as usize * ksize];
        for xx in 0..out_size as usize {
            let center = (xx as f64 + 0.5) * scale;
            let xmin = ((center - support + 0.5) as i64).max(0);
            let xmax = ((center + support + 0.5) as i64).min(i64::from(in_size));
            let taps = (xmax - xmin).max(0) as usize;
            let xmin = xmin as usize;
            let k = &mut prekk[xx * ksize..(xx + 1) * ksize];
            let mut ww = 0.0f64;
            for (x, slot) in k.iter_mut().enumerate().take(taps) {
                let w = bicubic_filter(((x + xmin) as f64 - center + 0.5) * ss);
                *slot = w;
                ww += w;
            }
            if ww != 0.0 {
                for slot in k.iter_mut().take(taps) {
                    *slot /= ww;
                }
            }
            bounds.push((xmin, taps));
        }
        let fixed_one = f64::from(1i32 << PRECISION_BITS);
        let kk = prekk
            .iter()
            .map(|&w| {
                if w < 0.0 {
                    (-0.5 + w * fixed_one) as i32
                } else {
                    (0.5 + w * fixed_one) as i32
                }
            })
            .collect();
        (ksize, bounds, kk)
    }
    fn clip8(v: i32) -> u8 {
        if v >= 1 << PRECISION_BITS << 8 {
            255
        } else if v <= 0 {
            0
        } else {
            (v >> PRECISION_BITS) as u8
        }
    }

    let (hk, hbounds, hkk) = precompute(src.width(), out_w);
    let mut mid = RgbImage::new(out_w, src.height());
    for yy in 0..src.height() {
        for xx in 0..out_w {
            let (xmin, taps) = hbounds[xx as usize];
            let k = &hkk[xx as usize * hk..];
            let mut ss = [1i32 << (PRECISION_BITS - 1); 3];
            for (x, &w) in k.iter().enumerate().take(taps) {
                let p = src.get_pixel((xmin + x) as u32, yy).0;
                for c in 0..3 {
                    ss[c] += i32::from(p[c]) * w;
                }
            }
            mid.put_pixel(xx, yy, Rgb([clip8(ss[0]), clip8(ss[1]), clip8(ss[2])]));
        }
    }
    let (vk, vbounds, vkk) = precompute(mid.height(), out_h);
    let mut out = RgbImage::new(out_w, out_h);
    for yy in 0..out_h {
        let (ymin, taps) = vbounds[yy as usize];
        let k = &vkk[yy as usize * vk..];
        for xx in 0..out_w {
            let mut ss = [1i32 << (PRECISION_BITS - 1); 3];
            for (y, &w) in k.iter().enumerate().take(taps) {
                let p = mid.get_pixel(xx, (ymin + y) as u32).0;
                for c in 0..3 {
                    ss[c] += i32::from(p[c]) * w;
                }
            }
            out.put_pixel(xx, yy, Rgb([clip8(ss[0]), clip8(ss[1]), clip8(ss[2])]));
        }
    }
    out
}

/// Acceptance Test 1:
/// Run a pinned mix of scanned text, tables, multilingual pages, charts, photos,
/// and large images across the supported model set on cold and warm paths.
/// Report separate per-stage latency, peak resident memory, recognition error,
/// layout quality, and bit-exact preprocessing speedup against the reference.
#[test]
fn pinned_fixture_mix_cold_and_warm_per_stage_latency_memory_and_quality() {
    let store = Arc::new(InMemoryModelStore::new(ModelStoreIdentity {
        store_id: "frankenos.audit22.store.v1".into(),
        generation: 1,
    }));
    let admission = Arc::new(PolicyAdmissionController::new());
    let driver = Arc::new(SharedModelStoreDriver::new(store.clone(), admission));
    let coordinator = ResidentCoordinator::new(
        driver,
        CoordinatorLimits {
            max_resident_bytes: 2048 * MIB,
            max_page_cache_bytes: 32 * MIB,
            max_concurrent_workers: 4,
            max_request_deadline_ms: 30_000,
            eviction_policy: EvictionPolicy::LruEvictIdle,
        },
    )
    .expect("valid limits");

    // Register all 6 implemented models with distinct workspaces and cold load latency.
    let model_specs = [
        (
            OcrModelSelection::UnlimitedOcr { v2: false },
            Some(1024),
            400 * MIB,
        ),
        (
            OcrModelSelection::UnlimitedOcr { v2: true },
            Some(1024),
            420 * MIB,
        ),
        (OcrModelSelection::GotOcr2, None, 150 * MIB),
        (OcrModelSelection::SmolVlm2, None, 180 * MIB),
        (OcrModelSelection::OneChart, None, 90 * MIB),
        (OcrModelSelection::TrOmr, None, 80 * MIB),
    ];
    for (sel, base_size, ws) in model_specs {
        register_profile(
            &store,
            &coordinator,
            sel,
            base_size,
            ws,
            Duration::from_millis(8),
        );
    }

    let (large_rgb, large_png) = synth_large_scan_2400x3200();
    let table_png = synth_ruled_table_png();
    let scanned_text_png = load_repo_fixture("tests/fixtures/got/sample_text.png");
    let cjk_png = load_repo_fixture("tests/fixtures/cjk_stream/page_1.png");
    let chart_png = load_repo_fixture("tests/fixtures/onechart/sample_chart.png");
    let photo_png = load_repo_fixture("tests/fixtures/smolvlm2/sample_photo.png");
    let staff_png = synth_music_staff_png();

    // 1a. Verify bit-exact zero-accuracy-loss speedup of our row-major PIL resampler
    // on the large 2400x3200 scanned page -> 768x1024.
    let t_ref = Instant::now();
    let ref_resized = naive_pil_bicubic_reference(&large_rgb, 768, 1024);
    let naive_us = t_ref.elapsed().as_micros() as u64;

    let t_opt = Instant::now();
    let opt_resized = pil_resample::resize_bicubic(&large_rgb, 768, 1024);
    let optimized_us = t_opt.elapsed().as_micros() as u64;

    assert_eq!(
        opt_resized.as_raw(),
        ref_resized.as_raw(),
        "optimized row-major pil_resample must be 100% bit-exact with reference (0 accuracy loss)"
    );
    let speedup_x = naive_us as f64 / optimized_us.max(1) as f64;
    eprintln!(
        "RESAMPLE_SPEEDUP_2400x3200_TO_768x1024 naive_us={naive_us} optimized_us={optimized_us} speedup_x={speedup_x:.2} bit_exact=true"
    );

    // 1b. Pinned fixture mix across all 6 implemented models: cold vs warm-model vs warm-page-cache.
    type FixtureCase = (
        &'static str,
        OcrModelSelection,
        Arc<[u8]>,
        Option<&'static str>,
    );
    let cases: Vec<FixtureCase> = vec![
        (
            "scanned_text_got",
            OcrModelSelection::GotOcr2,
            scanned_text_png,
            None,
        ),
        (
            "multilingual_cjk_uocr2",
            OcrModelSelection::UnlimitedOcr { v2: true },
            cjk_png,
            None,
        ),
        (
            "ruled_table_uocr1",
            OcrModelSelection::UnlimitedOcr { v2: false },
            table_png,
            Some("table"),
        ),
        (
            "large_2400x3200_uocr2",
            OcrModelSelection::UnlimitedOcr { v2: true },
            large_png,
            Some("table"),
        ),
        (
            "chart_onechart",
            OcrModelSelection::OneChart,
            chart_png,
            None,
        ),
        (
            "dense_photo_smolvlm2",
            OcrModelSelection::SmolVlm2,
            photo_png,
            None,
        ),
        (
            "music_staff_tromr",
            OcrModelSelection::TrOmr,
            staff_png,
            None,
        ),
    ];

    for (case_id, model, image_bytes, required_category) in cases {
        // Cold run (uncached page, cold model on first use of each model).
        let cold = coordinator
            .recognize_page(CoordinatedPageRequest {
                page_id: case_id.to_owned(),
                image_bytes: Arc::clone(&image_bytes),
                model,
                deadline: Duration::from_secs(20),
                candidate_fallback: None,
                fallback_consent: FallbackConsent::DisallowQualityChanging,
                allow_page_cache: false,
                cancel: CancelToken::new(),
                stage_observer: None,
            })
            .unwrap_or_else(|e| panic!("cold run failed for {case_id}: {e}"));

        assert_eq!(cold.visibility.selected_model, model.arch_id());
        assert!(!cold.visibility.fallback.fallback_used);
        assert_eq!(cold.visibility.effective_deadline_ms, 20_000);
        assert!(!cold.visibility.page_cache_hit);
        assert!(!cold.document.layout.is_empty());
        if let Some(cat) = required_category {
            assert!(
                cold.document.layout.iter().any(|s| s.label == cat),
                "{case_id}: expected layout label {cat:?}, got {:?}",
                cold.document.layout
            );
        }

        // Warm-model run (model resident, full pipeline re-executed without page cache, then cached).
        let warm_model = coordinator
            .recognize_page(CoordinatedPageRequest {
                page_id: case_id.to_owned(),
                image_bytes: Arc::clone(&image_bytes),
                model,
                deadline: Duration::from_secs(20),
                candidate_fallback: None,
                fallback_consent: FallbackConsent::DisallowQualityChanging,
                allow_page_cache: true,
                cancel: CancelToken::new(),
                stage_observer: None,
            })
            .unwrap_or_else(|e| panic!("warm-model run failed for {case_id}: {e}"));
        assert!(warm_model.visibility.warm_model_hit);
        assert!(!warm_model.visibility.page_cache_hit);
        assert_eq!(
            warm_model.normalized_tensor_sha256,
            cold.normalized_tensor_sha256
        );

        let quality_warm = evaluate_page_quality(&cold.document, &warm_model.document);
        assert_eq!(quality_warm.char_error_rate, 0.0, "{case_id}: CER drift");
        assert!(
            (quality_warm.mean_layout_iou - 1.0).abs() < 1e-9,
            "{case_id}: layout IoU drift"
        );
        assert!(
            (quality_warm.layout_f1 - 1.0).abs() < 1e-9,
            "{case_id}: layout F1 drift"
        );

        // Warm page-cache hit run.
        let warm_cached = coordinator
            .recognize_page(CoordinatedPageRequest {
                page_id: case_id.to_owned(),
                image_bytes: Arc::clone(&image_bytes),
                model,
                deadline: Duration::from_secs(20),
                candidate_fallback: None,
                fallback_consent: FallbackConsent::DisallowQualityChanging,
                allow_page_cache: true,
                cancel: CancelToken::new(),
                stage_observer: None,
            })
            .unwrap_or_else(|e| panic!("warm-cached run failed for {case_id}: {e}"));
        assert!(warm_cached.visibility.warm_model_hit);
        assert!(warm_cached.visibility.page_cache_hit);
        let quality_cached = evaluate_page_quality(&cold.document, &warm_cached.document);
        assert_eq!(quality_cached.char_error_rate, 0.0);
        assert!((quality_cached.layout_f1 - 1.0).abs() < 1e-9);

        let ct = cold.visibility.stage_timings;
        let wt = warm_model.visibility.stage_timings;
        let (dom_stage, dom_us) = wt.dominant_stage();
        eprintln!(
            "STAGE_BENCH case={case_id} model={} cold_us[q={},dec={},lay={},pre={},inf={},asm={},tot={}] \
             warm_us[q={},dec={},lay={},pre={},inf={},asm={},tot={}] cached_tot_us={} \
             dominant={}({}) cer={:.4} layout_iou={:.4} layout_f1={:.4} spans={} peak_res_mib={} os_rss_mib={:?}",
            model.arch_id(),
            ct.queue_us,
            ct.decode_us,
            ct.layout_us,
            ct.preprocess_us,
            ct.inference_us,
            ct.page_assembly_us,
            ct.total_us,
            wt.queue_us,
            wt.decode_us,
            wt.layout_us,
            wt.preprocess_us,
            wt.inference_us,
            wt.page_assembly_us,
            wt.total_us,
            warm_cached.visibility.stage_timings.total_us,
            dom_stage.as_str(),
            dom_us,
            quality_warm.char_error_rate,
            quality_warm.mean_layout_iou,
            quality_warm.layout_f1,
            quality_warm.reference_span_count,
            warm_model.visibility.peak_resident_bytes / MIB,
            warm_model
                .visibility
                .process_peak_rss_bytes
                .map(|b| b / MIB),
        );
    }

    let snap = coordinator.telemetry();
    assert_eq!(snap.total_model_loads, 6);
    assert_eq!(snap.evictions, 0);
    assert!(snap.peak_resident_bytes <= 2048 * MIB);
}

/// Acceptance Test 2:
/// Request several models concurrently under a tight memory cap.
/// Show bounded residency, clear refusal or LRU eviction, zero duplicate silent
/// loading (singleflight dedup), and no quality-changing fallback without consent.
#[test]
fn concurrent_multi_model_residency_cap_eviction_dedup_and_fallback_consent() {
    let sample_png = load_repo_fixture("tests/fixtures/got/sample_text.png");
    let store = Arc::new(InMemoryModelStore::new(ModelStoreIdentity {
        store_id: "frankenos.audit22.cap.v1".into(),
        generation: 1,
    }));
    let admission = Arc::new(PolicyAdmissionController::new());
    let driver = Arc::new(SharedModelStoreDriver::new(store.clone(), admission));
    let cap_bytes = 450 * MIB;
    let coordinator = Arc::new(
        ResidentCoordinator::new(
            driver.clone(),
            CoordinatorLimits {
                max_resident_bytes: cap_bytes,
                max_page_cache_bytes: 8 * MIB,
                max_concurrent_workers: 6,
                max_request_deadline_ms: 15_000,
                eviction_policy: EvictionPolicy::LruEvictIdle,
            },
        )
        .expect("limits"),
    );

    register_profile(
        &store,
        &coordinator,
        OcrModelSelection::UnlimitedOcr { v2: false },
        Some(512),
        400 * MIB,
        Duration::from_millis(15),
    );
    register_profile(
        &store,
        &coordinator,
        OcrModelSelection::SmolVlm2,
        None,
        180 * MIB,
        Duration::from_millis(15),
    );
    register_profile(
        &store,
        &coordinator,
        OcrModelSelection::GotOcr2,
        None,
        150 * MIB,
        Duration::from_millis(25),
    );
    register_profile(
        &store,
        &coordinator,
        OcrModelSelection::OneChart,
        None,
        90 * MIB,
        Duration::from_millis(10),
    );

    // 2a. Singleflight dedup: 6 concurrent cold requests for got-ocr2 MUST load ONCE!
    let start_barrier = Arc::new(Barrier::new(6));
    let responses: Vec<_> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for idx in 0..6 {
            let coord = Arc::clone(&coordinator);
            let bar = Arc::clone(&start_barrier);
            let png = Arc::clone(&sample_png);
            handles.push(scope.spawn(move || {
                bar.wait();
                coord
                    .recognize_page(CoordinatedPageRequest {
                        page_id: format!("sf-{idx}"),
                        image_bytes: png,
                        model: OcrModelSelection::GotOcr2,
                        deadline: Duration::from_secs(10),
                        candidate_fallback: None,
                        fallback_consent: FallbackConsent::DisallowQualityChanging,
                        allow_page_cache: false,
                        cancel: CancelToken::new(),
                        stage_observer: None,
                    })
                    .expect("singleflight request must succeed")
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let snap_sf = coordinator.telemetry();
    assert_eq!(
        snap_sf.total_model_loads, 1,
        "concurrent cold requests for the same model must NEVER duplicate load"
    );
    assert_eq!(snap_sf.singleflight_dedup_hits + snap_sf.warm_model_hits, 5);
    assert!(snap_sf.peak_resident_bytes <= cap_bytes);
    for resp in &responses[1..] {
        assert_eq!(
            resp.normalized_tensor_sha256,
            responses[0].normalized_tensor_sha256
        );
    }

    // 2b. LRU idle eviction under 450 MiB cap:
    // Resident: got-ocr2 (150 MiB) -> add onechart (90) + smolvlm2 (180) = 420 MiB <= 450 MiB.
    // Then request unlimited-ocr (400 MiB) -> must evict all 3 idle models to fit!
    for model in [
        OcrModelSelection::OneChart,
        OcrModelSelection::SmolVlm2,
        OcrModelSelection::UnlimitedOcr { v2: false },
    ] {
        let res = coordinator
            .recognize_page(CoordinatedPageRequest {
                page_id: format!("lru-{}", model.arch_id()),
                image_bytes: Arc::clone(&sample_png),
                model,
                deadline: Duration::from_secs(10),
                candidate_fallback: None,
                fallback_consent: FallbackConsent::DisallowQualityChanging,
                allow_page_cache: false,
                cancel: CancelToken::new(),
                stage_observer: None,
            })
            .expect("LRU eviction load must succeed");
        assert_eq!(res.visibility.selected_model, model.arch_id());
        assert!(res.visibility.resident_bytes_after <= cap_bytes);
    }
    let snap_lru = coordinator.telemetry();
    assert!(
        snap_lru.evictions >= 3,
        "expected >= 3 idle LRU evictions, got {}",
        snap_lru.evictions
    );
    assert!(snap_lru.peak_resident_bytes <= cap_bytes);
    assert_eq!(
        snap_lru.resident_models,
        vec![OcrModelSelection::UnlimitedOcr { v2: false }]
    );

    // 2c. Pinned in-flight protection: while unlimited-ocr (400 MiB) is pinned in-flight,
    // a concurrent request for got-ocr2 (150 MiB) CANNOT evict it and MUST refuse cleanly!
    let pin_entered = Arc::new(Barrier::new(2));
    let pin_release = Arc::new(Barrier::new(2));
    let pin_entered_obs = Arc::clone(&pin_entered);
    let pin_release_obs = Arc::clone(&pin_release);
    let pin_observer: StageObserver = Arc::new(move |stage, step, _| {
        if stage == OcrStage::Inference && step == 0 {
            pin_entered_obs.wait();
            pin_release_obs.wait();
        }
    });

    std::thread::scope(|scope| {
        let coord_a = Arc::clone(&coordinator);
        let png_a = Arc::clone(&sample_png);
        let holder = scope.spawn(move || {
            coord_a
                .recognize_page(CoordinatedPageRequest {
                    page_id: "pinned-holder".into(),
                    image_bytes: png_a,
                    model: OcrModelSelection::UnlimitedOcr { v2: false },
                    deadline: Duration::from_secs(10),
                    candidate_fallback: None,
                    fallback_consent: FallbackConsent::DisallowQualityChanging,
                    allow_page_cache: false,
                    cancel: CancelToken::new(),
                    stage_observer: Some(pin_observer),
                })
                .expect("pinned holder must finish")
        });

        pin_entered.wait();
        let blocked = coordinator.recognize_page(CoordinatedPageRequest {
            page_id: "blocked-by-pinned".into(),
            image_bytes: Arc::clone(&sample_png),
            model: OcrModelSelection::GotOcr2,
            deadline: Duration::from_secs(5),
            candidate_fallback: None,
            fallback_consent: FallbackConsent::DisallowQualityChanging,
            allow_page_cache: false,
            cancel: CancelToken::new(),
            stage_observer: None,
        });
        assert!(
            matches!(
                blocked,
                Err(CoordinatorError::ResidencyBudgetExceeded {
                    requested_model: "got-ocr2",
                    pinned_bytes,
                    ..
                }) if pinned_bytes >= 400 * MIB
            ),
            "expected pinned budget refusal, got {blocked:?}"
        );
        pin_release.wait();
        let _ = holder.join().unwrap();
    });

    // 2d. Tight 220 MiB cap + RefuseWhenFull + NO quality-changing fallback without consent!
    let tight_cap = 220 * MIB;
    let tight_rec = coordinator
        .reconnect_with_limits(CoordinatorLimits {
            max_resident_bytes: tight_cap,
            max_page_cache_bytes: 8 * MIB,
            max_concurrent_workers: 4,
            max_request_deadline_ms: 10_000,
            eviction_policy: EvictionPolicy::RefuseWhenFull,
        })
        .expect("reconnect to tight cap when idle");
    assert_eq!(
        tight_rec.evicted_models,
        vec![OcrModelSelection::UnlimitedOcr { v2: false }]
    );

    // Negative control 1: candidate_fallback supplied WITHOUT consent -> UnconsentedQualityFallback!
    let unconsented = coordinator.recognize_page(CoordinatedPageRequest {
        page_id: "unconsented-fb".into(),
        image_bytes: Arc::clone(&sample_png),
        model: OcrModelSelection::UnlimitedOcr { v2: false },
        deadline: Duration::from_secs(5),
        candidate_fallback: Some(OcrModelSelection::GotOcr2),
        fallback_consent: FallbackConsent::DisallowQualityChanging,
        allow_page_cache: false,
        cancel: CancelToken::new(),
        stage_observer: None,
    });
    assert!(
        matches!(
            unconsented,
            Err(CoordinatorError::UnconsentedQualityFallback {
                requested_model: "unlimited-ocr",
                candidate_fallback: "got-ocr2",
                ..
            })
        ),
        "expected unconsented fallback refusal, got {unconsented:?}"
    );

    // Negative control 2: no fallback consent, no candidate -> pure ResidencyBudgetExceeded (never silently downgrades!).
    let refused_no_fb = coordinator.recognize_page(CoordinatedPageRequest {
        page_id: "refused-no-fb".into(),
        image_bytes: Arc::clone(&sample_png),
        model: OcrModelSelection::UnlimitedOcr { v2: false },
        deadline: Duration::from_secs(5),
        candidate_fallback: None,
        fallback_consent: FallbackConsent::DisallowQualityChanging,
        allow_page_cache: false,
        cancel: CancelToken::new(),
        stage_observer: None,
    });
    assert!(matches!(
        refused_no_fb,
        Err(CoordinatorError::ResidencyBudgetExceeded {
            requested_model: "unlimited-ocr",
            ..
        })
    ));

    // Positive control: explicit caller-consented quality-changing fallback -> succeeds AND is fully visible!
    let consented = coordinator
        .recognize_page(CoordinatedPageRequest {
            page_id: "consented-fb".into(),
            image_bytes: Arc::clone(&sample_png),
            model: OcrModelSelection::UnlimitedOcr { v2: false },
            deadline: Duration::from_secs(5),
            candidate_fallback: Some(OcrModelSelection::GotOcr2),
            fallback_consent: FallbackConsent::AllowQualityChanging {
                fallback_model: OcrModelSelection::GotOcr2,
                reason: "caller explicitly consented to got-ocr2 under 220 MiB cap".into(),
            },
            allow_page_cache: false,
            cancel: CancelToken::new(),
            stage_observer: None,
        })
        .expect("consented fallback must succeed");
    assert_eq!(consented.visibility.selected_model, "got-ocr2");
    assert!(consented.visibility.fallback.fallback_used);
    assert_eq!(
        consented.visibility.fallback.requested_model,
        "unlimited-ocr"
    );
    assert_eq!(consented.visibility.fallback.executed_model, "got-ocr2");
    assert!(consented.visibility.fallback.quality_changing);
    assert!(consented.visibility.fallback.caller_consented);
    assert!(consented.visibility.fallback.reason.is_some());

    // RefuseWhenFull: got-ocr2 (150 MiB) is resident; requesting onechart (90 MiB -> 240 > 220) refuses cleanly!
    let refused_full = coordinator.recognize_page(CoordinatedPageRequest {
        page_id: "refuse-when-full".into(),
        image_bytes: Arc::clone(&sample_png),
        model: OcrModelSelection::OneChart,
        deadline: Duration::from_secs(5),
        candidate_fallback: None,
        fallback_consent: FallbackConsent::DisallowQualityChanging,
        allow_page_cache: false,
        cancel: CancelToken::new(),
        stage_observer: None,
    });
    assert!(matches!(
        refused_full,
        Err(CoordinatorError::ResidencyBudgetExceeded {
            requested_model: "onechart",
            ..
        })
    ));

    let final_snap = coordinator.telemetry();
    assert_eq!(final_snap.unconsented_fallback_refusals, 1);
    assert_eq!(final_snap.consented_fallbacks, 1);
    assert!(final_snap.refusals >= 3);
    assert!(final_snap.peak_resident_bytes <= cap_bytes);
    eprintln!(
        "CONCURRENCY_CAP_RECEIPT loads={} singleflight_dedup={} evictions={} refusals={} \
         unconsented_fb_refusals={} consented_fb={} peak_res_mib={} driver_active_leases={}",
        final_snap.total_model_loads,
        final_snap.singleflight_dedup_hits,
        final_snap.evictions,
        final_snap.refusals,
        final_snap.unconsented_fallback_refusals,
        final_snap.consented_fallbacks,
        final_snap.peak_resident_bytes / MIB,
        driver.accounting().active_leases,
    );
}

/// Acceptance Test 3:
/// Cancel during EVERY expensive stage (`Decode`, `Layout`, `Preprocess`,
/// `Inference`, `PageAssembly`) and reconnect to a resident worker with smaller
/// limits. Verify work actually stops promptly and incomplete pages are NEVER
/// cached as complete.
#[test]
fn cancel_during_every_expensive_stage_and_reconnect_with_smaller_limits() {
    let table_png = synth_ruled_table_png();
    let sample_png = load_repo_fixture("tests/fixtures/got/sample_text.png");
    let store = Arc::new(InMemoryModelStore::new(ModelStoreIdentity {
        store_id: "frankenos.audit22.cancel.v1".into(),
        generation: 1,
    }));
    let admission = Arc::new(PolicyAdmissionController::new());
    let driver = Arc::new(SharedModelStoreDriver::new(store.clone(), admission));
    let executor = Arc::new(DeterministicReferenceExecutor {
        extra_work_chunks: 40,
    });
    let coordinator = Arc::new(
        ResidentCoordinator::with_executor(
            driver,
            CoordinatorLimits {
                max_resident_bytes: 300 * MIB,
                max_page_cache_bytes: 8 * MIB,
                max_concurrent_workers: 4,
                max_request_deadline_ms: 15_000,
                eviction_policy: EvictionPolicy::LruEvictIdle,
            },
            executor,
        )
        .expect("limits"),
    );

    register_profile(
        &store,
        &coordinator,
        OcrModelSelection::GotOcr2,
        None,
        150 * MIB,
        Duration::ZERO,
    );
    register_profile(
        &store,
        &coordinator,
        OcrModelSelection::OneChart,
        None,
        90 * MIB,
        Duration::ZERO,
    );

    let target_cache_key = coordinator
        .compute_page_cache_key(OcrModelSelection::GotOcr2, &table_png)
        .expect("cache key");

    // 3a. Cancel deterministically inside EACH of the 5 expensive stages!
    for target_stage in OcrStage::EXPENSIVE_STAGES {
        let cancel = CancelToken::new();
        let cancel_clone = cancel.clone();
        let stage_observer: StageObserver = Arc::new(move |stage, _step, _total| {
            if stage == target_stage {
                cancel_clone.cancel();
            }
        });
        let started = Instant::now();
        let err = coordinator
            .recognize_page(CoordinatedPageRequest {
                page_id: format!("cancel-in-{}", target_stage.as_str()),
                image_bytes: Arc::clone(&table_png),
                model: OcrModelSelection::GotOcr2,
                deadline: Duration::from_secs(15),
                candidate_fallback: None,
                fallback_consent: FallbackConsent::DisallowQualityChanging,
                allow_page_cache: true,
                cancel,
                stage_observer: Some(stage_observer),
            })
            .expect_err("cancelled stage must fail");
        let stopped_ms = started.elapsed().as_millis();
        assert_eq!(
            err,
            CoordinatorError::Cancelled {
                stage: target_stage,
                partial_discarded: true,
            },
            "expected prompt cancellation in stage {}",
            target_stage.as_str()
        );
        assert!(
            !coordinator.page_cache_contains(&target_cache_key),
            "cancelled page at stage {} MUST NEVER be cached as complete!",
            target_stage.as_str()
        );
        eprintln!(
            "CANCEL_STAGE_STOPPED stage={} stopped_ms={} cached=false",
            target_stage.as_str(),
            stopped_ms
        );
    }

    let snap_after_cancels = coordinator.telemetry();
    assert_eq!(snap_after_cancels.page_cache_entries, 0);
    assert_eq!(snap_after_cancels.cancelled_cache_writes_prevented, 5);
    for stage in OcrStage::EXPENSIVE_STAGES {
        assert_eq!(
            snap_after_cancels.cancellations_by_stage.get(&stage),
            Some(&1)
        );
    }

    // 3a-ii. Deterministic deadline expiry during Inference: stops promptly and NEVER caches!
    let slow_observer: StageObserver = Arc::new(|stage, step, _| {
        if stage == OcrStage::Inference && step == 0 {
            std::thread::sleep(Duration::from_millis(12));
        }
    });
    let expired = coordinator
        .recognize_page(CoordinatedPageRequest {
            page_id: "deadline-expired".into(),
            image_bytes: Arc::clone(&table_png),
            model: OcrModelSelection::GotOcr2,
            deadline: Duration::from_millis(5),
            candidate_fallback: None,
            fallback_consent: FallbackConsent::DisallowQualityChanging,
            allow_page_cache: true,
            cancel: CancelToken::new(),
            stage_observer: Some(slow_observer),
        })
        .expect_err("expired deadline must fail closed");
    assert!(
        matches!(
            expired,
            CoordinatorError::DeadlineExceeded {
                effective_deadline_ms: 5,
                ..
            }
        ),
        "expected DeadlineExceeded(5ms), got {expired:?}"
    );
    assert!(
        !coordinator.page_cache_contains(&target_cache_key),
        "deadline-expired page must NEVER be cached as complete"
    );

    // 3b. Verify effective deadline clamping visibility (600s requested -> clamped to 15000ms)
    // AND verify clean completion after prior cancellations caches the complete page cleanly.
    let completed = coordinator
        .recognize_page(CoordinatedPageRequest {
            page_id: "clean-after-cancels".into(),
            image_bytes: Arc::clone(&table_png),
            model: OcrModelSelection::GotOcr2,
            deadline: Duration::from_secs(600),
            candidate_fallback: None,
            fallback_consent: FallbackConsent::DisallowQualityChanging,
            allow_page_cache: true,
            cancel: CancelToken::new(),
            stage_observer: None,
        })
        .expect("clean run after cancellations must succeed");
    assert_eq!(completed.visibility.effective_deadline_ms, 15_000);
    assert!(coordinator.page_cache_contains(&target_cache_key));

    // Also load onechart so BOTH got-ocr2 (150 MiB, older LRU) and onechart (90 MiB, newer LRU)
    // are resident simultaneously (240 MiB <= 300 MiB).
    let oc = coordinator
        .recognize_page(CoordinatedPageRequest {
            page_id: "warm-onechart".into(),
            image_bytes: Arc::clone(&sample_png),
            model: OcrModelSelection::OneChart,
            deadline: Duration::from_secs(10),
            candidate_fallback: None,
            fallback_consent: FallbackConsent::DisallowQualityChanging,
            allow_page_cache: true,
            cancel: CancelToken::new(),
            stage_observer: None,
        })
        .expect("onechart loads warm");
    assert_eq!(oc.visibility.selected_model, "onechart");
    assert_eq!(coordinator.telemetry().resident_models.len(), 2);
    assert_eq!(coordinator.telemetry().page_cache_entries, 2);

    // 3c. Reconnect while got-ocr2 is pinned in-flight -> tightening below 150 MiB MUST fail closed!
    let pin_in = Arc::new(Barrier::new(2));
    let pin_out = Arc::new(Barrier::new(2));
    let pin_in_obs = Arc::clone(&pin_in);
    let pin_out_obs = Arc::clone(&pin_out);
    let pin_obs: StageObserver = Arc::new(move |stage, step, _| {
        if stage == OcrStage::Inference && step == 0 {
            pin_in_obs.wait();
            pin_out_obs.wait();
        }
    });
    std::thread::scope(|scope| {
        let coord_h = Arc::clone(&coordinator);
        let png_h = Arc::clone(&table_png);
        let h = scope.spawn(move || {
            coord_h
                .recognize_page(CoordinatedPageRequest {
                    page_id: "pinned-for-reconnect".into(),
                    image_bytes: png_h,
                    model: OcrModelSelection::GotOcr2,
                    deadline: Duration::from_secs(10),
                    candidate_fallback: None,
                    fallback_consent: FallbackConsent::DisallowQualityChanging,
                    allow_page_cache: false,
                    cancel: CancelToken::new(),
                    stage_observer: Some(pin_obs),
                })
                .expect("pinned run completes")
        });
        pin_in.wait();
        let refused_tighten = coordinator.reconnect_with_limits(CoordinatorLimits {
            max_resident_bytes: 100 * MIB,
            max_page_cache_bytes: 0,
            max_concurrent_workers: 1,
            max_request_deadline_ms: 6_000,
            eviction_policy: EvictionPolicy::LruEvictIdle,
        });
        assert!(
            matches!(
                refused_tighten,
                Err(CoordinatorError::LimitsTighteningRefused {
                    pinned_bytes,
                    requested_cap_bytes,
                }) if pinned_bytes >= 150 * MIB && requested_cap_bytes == 100 * MIB
            ),
            "tightening below pinned bytes must fail closed, got {refused_tighten:?}"
        );
        pin_out.wait();
        let _ = h.join().unwrap();
    });

    // Touch onechart so got-ocr2 is the LRU victim, then reconnect with smaller limits (120 MiB cap, 0 page cache, 1 worker, 6000ms deadline)!
    let _ = coordinator
        .recognize_page(CoordinatedPageRequest {
            page_id: "touch-onechart".into(),
            image_bytes: Arc::clone(&sample_png),
            model: OcrModelSelection::OneChart,
            deadline: Duration::from_secs(10),
            candidate_fallback: None,
            fallback_consent: FallbackConsent::DisallowQualityChanging,
            allow_page_cache: true,
            cancel: CancelToken::new(),
            stage_observer: None,
        })
        .expect("touch onechart");

    let reconnect = coordinator
        .reconnect_with_limits(CoordinatorLimits {
            max_resident_bytes: 120 * MIB,
            max_page_cache_bytes: 0,
            max_concurrent_workers: 1,
            max_request_deadline_ms: 6_000,
            eviction_policy: EvictionPolicy::LruEvictIdle,
        })
        .expect("reconnect with smaller limits must succeed when idle");
    assert_eq!(reconnect.evicted_models, vec![OcrModelSelection::GotOcr2]);
    assert_eq!(reconnect.evicted_page_cache_entries, 2);
    assert!(reconnect.resident_bytes_after <= 120 * MIB);
    assert_eq!(reconnect.page_cache_bytes_after, 0);

    // After reconnecting with smaller limits:
    // - onechart stays warm AND observes the new clamped effective_deadline_ms == 6000!
    // - got-ocr2 (150 MiB > 120 MiB) is refused cleanly!
    let warm_after_reconnect = coordinator
        .recognize_page(CoordinatedPageRequest {
            page_id: "post-reconnect-onechart".into(),
            image_bytes: Arc::clone(&sample_png),
            model: OcrModelSelection::OneChart,
            deadline: Duration::from_secs(60),
            candidate_fallback: None,
            fallback_consent: FallbackConsent::DisallowQualityChanging,
            allow_page_cache: true,
            cancel: CancelToken::new(),
            stage_observer: None,
        })
        .expect("onechart still fits under tighter 120 MiB cap");
    assert!(warm_after_reconnect.visibility.warm_model_hit);
    assert_eq!(warm_after_reconnect.visibility.effective_deadline_ms, 6_000);
    assert!(!warm_after_reconnect.visibility.page_cache_hit);

    let refused_after_reconnect = coordinator.recognize_page(CoordinatedPageRequest {
        page_id: "post-reconnect-got-refused".into(),
        image_bytes: Arc::clone(&table_png),
        model: OcrModelSelection::GotOcr2,
        deadline: Duration::from_secs(10),
        candidate_fallback: None,
        fallback_consent: FallbackConsent::DisallowQualityChanging,
        allow_page_cache: false,
        cancel: CancelToken::new(),
        stage_observer: None,
    });
    assert!(matches!(
        refused_after_reconnect,
        Err(CoordinatorError::ResidencyBudgetExceeded {
            requested_model: "got-ocr2",
            cap_bytes,
            ..
        }) if cap_bytes == 120 * MIB
    ));

    let end_snap = coordinator.telemetry();
    assert_eq!(end_snap.reconnect_count, 1);
    assert_eq!(end_snap.page_cache_entries, 0);
    assert_eq!(end_snap.resident_models, vec![OcrModelSelection::OneChart]);
    eprintln!(
        "RECONNECT_SMALLER_LIMITS_RECEIPT evicted_models={:?} evicted_cache={} resident_mib={} \
         new_cap_mib={} new_deadline_ms={} reconnect_count={}",
        reconnect.evicted_models,
        reconnect.evicted_page_cache_entries,
        reconnect.resident_bytes_after / MIB,
        reconnect.limits.max_resident_bytes / MIB,
        reconnect.limits.max_request_deadline_ms,
        end_snap.reconnect_count,
    );
}
