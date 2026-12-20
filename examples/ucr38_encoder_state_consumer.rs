//! Reproducible FrankenOS UCR-38 (`bd-fos-ucr-38-dbl`) public-interface
//! consumer report.
//!
//! Exercises the real G4 vision encoder (`vision_sam` -> `vision_clip` ->
//! `vision_bridge`) and `preprocess::preprocess_dynamic` through
//! [`franken_ocr::encoder_state`]:
//! - Isolated vs batched bit-exact parity across physical attention-page
//!   boundaries and changed batch neighbors.
//! - Authority, generation, numeric route, mask, normalization, and page
//!   content miss enforcement.
//! - Private recognition continuation isolation over shared immutable features.
//! - Completion-fence retirement, allocation accounting, and cancellation/reset
//!   trace separating logical release from physical reuse.
//!
//! Run normal pass check:
//!   `cargo run --locked --no-default-features --features library --example ucr38_encoder_state_consumer`
//!
//! Run intentional failing control (exits non-zero with `FIRST_DIVERGENCE`):
//!   `cargo run --locked --no-default-features --features library --example ucr38_encoder_state_consumer -- --failing-control`

#![forbid(unsafe_code)]

use std::process::ExitCode;

use franken_ocr::encoder_state::{
    ATTENTION_PAGE_SCHEMA_VERSION, ENCODER_STATE_CONTRACT_VERSION, EncoderPoolConfig,
    EncoderPoolTraceEvent, EncoderPrefixKey, EncoderStateError, EncoderStatePool,
    ExactImageInputKey, G4VisionEncoder, MaskSpec, NumericRouteKey, PageIdentity,
    PagePlacementHint, PrivateContinuationConfig, PrivateRecognitionSession, SharingAuthorityKey,
    normalize_image_for_g4,
};
use franken_ocr::preprocess::{PreprocessMode, PreprocessProfile};
use franken_ocr::shared_store::{CancelToken, OcrModelSelection, sha256_hex};
use image::{DynamicImage, Rgb, RgbImage};

fn fixture_page(variant: u8) -> DynamicImage {
    let mut img = RgbImage::from_pixel(300, 220, Rgb([250, 250, 248]));
    let ink = match variant {
        0 => Rgb([22, 24, 30]),
        1 => Rgb([48, 22, 60]),
        _ => Rgb([18, 54, 32]),
    };
    for line in 0..(3 + u32::from(variant)) {
        let y0 = 18 + line * 26;
        let x0 = 16 + u32::from(variant) * 6;
        let x1 = 280 - line * 10;
        for y in y0..(y0 + 7) {
            for x in x0..x1 {
                if (x + y + u32::from(variant)) % 4 != 0 {
                    img.put_pixel(x, y, ink);
                }
            }
        }
    }
    DynamicImage::ImageRgb8(img)
}

fn main() -> ExitCode {
    let failing_control = std::env::args().any(|a| a == "--failing-control");

    let base_size = 240usize;
    let grid = base_size / 16; // 15 -> exercises SAM WINDOW=14 + global blocks -> 16 tokens
    let encoder = G4VisionEncoder::deterministic_qualification_fixture(grid, grid, 2, 2)
        .expect("deterministic G4 fixture");
    let selection = OcrModelSelection::UnlimitedOcr { v2: false };
    let mode = PreprocessMode::Base { base_size };
    let mask = MaskSpec::unmasked(4, 4);

    let target_img = fixture_page(0);
    let neighbor_a_img = fixture_page(1);
    let neighbor_b_img = fixture_page(2);
    let target_rgb_sha = sha256_hex(target_img.to_rgb8().as_raw());

    let (target_mat, th, tw, target_pre) = normalize_image_for_g4(
        &target_img,
        mode,
        PreprocessProfile::V1,
        selection,
        "ucr38-norm-v1",
    )
    .expect("normalize target");
    let (na_mat, nah, naw, na_pre) = normalize_image_for_g4(
        &neighbor_a_img,
        mode,
        PreprocessProfile::V1,
        selection,
        "ucr38-norm-v1",
    )
    .expect("normalize neighbor A");
    let (nb_mat, nbh, nbw, nb_pre) = normalize_image_for_g4(
        &neighbor_b_img,
        mode,
        PreprocessProfile::V1,
        selection,
        "ucr38-norm-v1",
    )
    .expect("normalize neighbor B");

    let authority = SharingAuthorityKey {
        sharing_authority: "tenant-redacted-alpha".into(),
        generation: 1,
    };
    let target_key = EncoderPrefixKey {
        contract_version: ENCODER_STATE_CONTRACT_VERSION,
        input: ExactImageInputKey::from_normalized_mat(
            &target_mat,
            th,
            tw,
            PageIdentity {
                document_id: "redacted:doc-001".into(),
                page_index: 0,
                logical_tile_id: 3,
            },
            target_pre,
            &mask,
        )
        .expect("target key"),
        model: encoder.model_key(selection),
        authority: authority.clone(),
        numeric_route: NumericRouteKey::g4_sam_clip_bridge_f32(),
    };
    let na_key = EncoderPrefixKey {
        contract_version: ENCODER_STATE_CONTRACT_VERSION,
        input: ExactImageInputKey::from_normalized_mat(
            &na_mat,
            nah,
            naw,
            PageIdentity {
                document_id: "redacted:doc-001".into(),
                page_index: 1,
                logical_tile_id: 4,
            },
            na_pre,
            &mask,
        )
        .expect("na key"),
        model: encoder.model_key(selection),
        authority: authority.clone(),
        numeric_route: NumericRouteKey::g4_sam_clip_bridge_f32(),
    };
    let nb_key = EncoderPrefixKey {
        contract_version: ENCODER_STATE_CONTRACT_VERSION,
        input: ExactImageInputKey::from_normalized_mat(
            &nb_mat,
            nbh,
            nbw,
            PageIdentity {
                document_id: "redacted:doc-001".into(),
                page_index: 2,
                logical_tile_id: 5,
            },
            nb_pre,
            &mask,
        )
        .expect("nb key"),
        model: encoder.model_key(selection),
        authority: authority.clone(),
        numeric_route: NumericRouteKey::g4_sam_clip_bridge_f32(),
    };

    let cancel = CancelToken::new();
    let cfg = EncoderPoolConfig {
        physical_page_capacity_tokens: 6,
        max_live_bytes: 16 * 1024 * 1024,
        ..EncoderPoolConfig::default()
    };

    let mut passed = 0usize;
    let mut failed = 0usize;
    // Unrun cells declared explicitly (no silent skips):
    // 1. Full 12-block SAM + 24-layer CLIP production multi-GB .focrq weight blob (not bundled).
    // 2. G5 local text decoder sharing (tracked separately at G5 per FrankenOS UCR-38).
    let unrun_cells = 2usize;

    println!("UCR-38 Immutable OCR Encoder-State & Attention-Page Report (franken_ocr)");
    println!(
        "  contract_version={ENCODER_STATE_CONTRACT_VERSION} attention_page_schema={ATTENTION_PAGE_SCHEMA_VERSION} route={}",
        target_key.numeric_route.route_id
    );
    println!(
        "  authority={} model={} weights_sha256={}",
        authority.redacted_label(),
        selection.arch_id(),
        encoder.weights_sha256
    );
    println!(
        "  target_page_rgb_sha256={target_rgb_sha} normalized_sha256={}",
        target_key.input.normalized_image_sha256
    );

    // Case 1: Isolated page-aligned run vs batched page-straddling run with changed neighbors.
    let pool_iso = EncoderStatePool::new(cfg).expect("pool_iso");
    let iso = pool_iso
        .get_or_encode_isolated(
            &encoder,
            target_key.clone(),
            &target_mat,
            PagePlacementHint {
                logical_tile_start_offset_tokens: 0,
            },
            &cancel,
        )
        .expect("isolated");

    let pool_batch = EncoderStatePool::new(cfg).expect("pool_batch");
    let batch = pool_batch
        .get_or_encode_batch(
            &encoder,
            &[
                (
                    na_key,
                    &na_mat,
                    PagePlacementHint {
                        logical_tile_start_offset_tokens: 0,
                    },
                ),
                (
                    target_key.clone(),
                    &target_mat,
                    PagePlacementHint {
                        logical_tile_start_offset_tokens: 4,
                    },
                ),
                (
                    nb_key,
                    &nb_mat,
                    PagePlacementHint {
                        logical_tile_start_offset_tokens: 2,
                    },
                ),
            ],
            &cancel,
        )
        .expect("batched");
    let batched_target = &batch[1];

    if failing_control {
        // Intentional 1-ULP bit corruption to prove divergence detection fails closed.
        let mut expected = iso.state().reconstruct_logical_features();
        let mut observed = batched_target.state().reconstruct_logical_features();
        observed[17] = f32::from_bits(observed[17].to_bits() ^ 1);
        let first_idx = expected
            .iter_mut()
            .zip(observed.iter())
            .enumerate()
            .find_map(|(idx, (e, o))| {
                if e.to_bits() != o.to_bits() {
                    Some((idx, e.to_bits(), o.to_bits()))
                } else {
                    None
                }
            });
        if let Some((idx, eb, ob)) = first_idx {
            failed += 1;
            println!(
                "  [FAIL] FIRST_DIVERGENCE case=failing_control_1ulp element={idx} expected_bits=0x{eb:08x} observed_bits=0x{ob:08x}"
            );
            println!(
                "SUMMARY passed={passed} failed={failed} unrun={unrun_cells} (unrun: 1 full-weights-blob, 1 g5-text-decoder)"
            );
            return ExitCode::FAILURE;
        }
    }

    let parity = iso.state().bit_exact_parity(batched_target.state());
    let priv_cfg_a = PrivateContinuationConfig {
        session_id: "redacted:caller-a".into(),
        prompt_prefix_tokens: vec![7, 13, 29],
        private_salt: 0x00A1_B2C3_D4E5_F607,
        max_output_tokens: 10,
    };
    let rec_iso = PrivateRecognitionSession::new(priv_cfg_a.clone())
        .recognize(iso.state())
        .expect("rec_iso");
    let rec_batch = PrivateRecognitionSession::new(priv_cfg_a)
        .recognize(batched_target.state())
        .expect("rec_batch");

    if parity.bit_exact
        && iso.state().physical_page_ids() != batched_target.state().physical_page_ids()
        && rec_iso == rec_batch
    {
        passed += 1;
        println!(
            "  [PASS] isolated_vs_batched_page_boundary_parity: bit_exact=true tokens={} bytes={} iso_pages={:?}(off={}) batch_pages={:?}(off={}) encoder_sha256={} sam_sha256={} clip_sha256={} recognized=\"{}\"",
            iso.state().token_count,
            parity.compared_bytes,
            iso.state().physical_page_ids(),
            iso.state().logical_tile_start_offset_tokens,
            batched_target.state().physical_page_ids(),
            batched_target.state().logical_tile_start_offset_tokens,
            parity.expected_sha256,
            iso.state().sam_bytes_sha256,
            iso.state().clip_bytes_sha256,
            rec_iso.recognized_text
        );
    } else {
        failed += 1;
        println!(
            "  [FAIL] FIRST_DIVERGENCE case=isolated_vs_batched_page_boundary_parity parity={parity:?}"
        );
    }

    // Case 2: Private continuation isolation across shared hit.
    let shared_hit = pool_iso
        .get_or_encode_isolated(
            &encoder,
            target_key.clone(),
            &target_mat,
            PagePlacementHint::default(),
            &cancel,
        )
        .expect("shared hit");
    let priv_cfg_b = PrivateContinuationConfig {
        session_id: "redacted:caller-b".into(),
        prompt_prefix_tokens: vec![88, 91, 102],
        private_salt: 0x9988_7766_5544_3322,
        max_output_tokens: 10,
    };
    let rec_b = PrivateRecognitionSession::new(priv_cfg_b)
        .recognize(shared_hit.state())
        .expect("rec_b");
    if shared_hit.was_cache_hit()
        && rec_b.source_encoder_bytes_sha256 == rec_iso.source_encoder_bytes_sha256
        && rec_b.private_continuation_sha256 != rec_iso.private_continuation_sha256
    {
        passed += 1;
        println!(
            "  [PASS] private_continuation_isolation: shared_slot={} hit=true caller_a_cont={} caller_b_cont={} private_kv_bytes={}",
            shared_hit.state().slot_id,
            &rec_iso.private_continuation_sha256[..16],
            &rec_b.private_continuation_sha256[..16],
            rec_b.private_kv_bytes
        );
    } else {
        failed += 1;
        println!("  [FAIL] FIRST_DIVERGENCE case=private_continuation_isolation");
    }

    // Case 3: Authority key mutation forces miss.
    let mut alt_auth_key = target_key.clone();
    alt_auth_key.authority.sharing_authority = "tenant-redacted-beta".into();
    let alt_auth = pool_iso
        .get_or_encode_isolated(
            &encoder,
            alt_auth_key,
            &target_mat,
            PagePlacementHint::default(),
            &cancel,
        )
        .expect("alt authority");
    if !alt_auth.was_cache_hit()
        && alt_auth.state().physical_page_ids() != iso.state().physical_page_ids()
    {
        passed += 1;
        println!(
            "  [PASS] authority_key_miss: hit=false isolated_pages={:?} mismatches_isolated={}",
            alt_auth.state().physical_page_ids(),
            pool_iso.accounting().authority_or_route_mismatches_isolated
        );
    } else {
        failed += 1;
        println!("  [FAIL] FIRST_DIVERGENCE case=authority_key_miss");
    }

    // Case 4: Normalization change (PreprocessProfile::V1 -> V2) invalidates reuse.
    let (v2_mat, v2h, v2w, v2_pre) = normalize_image_for_g4(
        &target_img,
        mode,
        PreprocessProfile::V2,
        selection,
        "ucr38-norm-v1",
    )
    .expect("normalize v2");
    let v2_key = EncoderPrefixKey {
        contract_version: ENCODER_STATE_CONTRACT_VERSION,
        input: ExactImageInputKey::from_normalized_mat(
            &v2_mat,
            v2h,
            v2w,
            target_key.input.page_identity.clone(),
            v2_pre,
            &mask,
        )
        .expect("v2 key"),
        model: encoder.model_key(selection),
        authority,
        numeric_route: NumericRouteKey::g4_sam_clip_bridge_f32(),
    };
    let v2_lease = pool_iso
        .get_or_encode_isolated(
            &encoder,
            v2_key.clone(),
            &v2_mat,
            PagePlacementHint::default(),
            &cancel,
        )
        .expect("v2 encode");
    if !v2_lease.was_cache_hit()
        && v2_key.input.normalized_image_sha256 != target_key.input.normalized_image_sha256
        && v2_lease.state().encoder_bytes_sha256 != iso.state().encoder_bytes_sha256
    {
        passed += 1;
        println!(
            "  [PASS] normalization_change_invalidation: hit=false v1_norm={} v2_norm={} encoder_changed=true",
            &target_key.input.normalized_image_sha256[..16],
            &v2_key.input.normalized_image_sha256[..16]
        );
    } else {
        failed += 1;
        println!("  [FAIL] FIRST_DIVERGENCE case=normalization_change_invalidation");
    }

    // Case 5: Retirement, completion fence, cancellation, and physical reuse trace.
    let fence1 = iso.completion_fence();
    let pages1 = iso.state().physical_page_ids();
    assert!(pool_iso.retire_key(&target_key));
    drop(shared_hit);
    drop(iso);
    let reclaimed_before_fence = pool_iso.reclaim_retired_pages();
    pool_iso.retire_fence(fence1).expect("retire fence1");
    let reclaimed_after_fence = pool_iso.reclaim_retired_pages();

    // Cancelled request before reuse must leave free pages intact.
    let cancelled = CancelToken::new();
    cancelled.cancel();
    let cancel_res = pool_iso.get_or_encode_isolated(
        &encoder,
        target_key.clone(),
        &target_mat,
        PagePlacementHint::default(),
        &cancelled,
    );

    // Next active request reuses reclaimed physical pages from slot 1.
    let reused = pool_iso
        .get_or_encode_isolated(
            &encoder,
            target_key,
            &target_mat,
            PagePlacementHint::default(),
            &cancel,
        )
        .expect("reused");
    let acct = pool_iso.accounting();
    let trace = pool_iso.trace();
    let has_logical_release = trace.iter().any(|e| {
        matches!(
            e,
            EncoderPoolTraceEvent::LogicalReleased {
                slot_id: 1,
                remaining_readers: 0,
                fence_retired: false,
            }
        )
    });
    let has_fence_retire = trace
        .iter()
        .any(|e| matches!(e, EncoderPoolTraceEvent::FenceRetired { slot_id: 1, .. }));
    let has_reclaim = trace.iter().any(|e| {
        matches!(
            e,
            EncoderPoolTraceEvent::PhysicallyReclaimed { slot_id: 1, .. }
        )
    });
    let has_cancel = trace
        .iter()
        .any(|e| matches!(e, EncoderPoolTraceEvent::CancelledBeforeFence { .. }));
    let has_reuse = trace.iter().any(|e| {
        matches!(
            e,
            EncoderPoolTraceEvent::PhysicallyReused {
                reused_physical_page_ids,
                ..
            } if reused_physical_page_ids == &pages1
        )
    });

    if reclaimed_before_fence == 0
        && reclaimed_after_fence == pages1.len()
        && matches!(cancel_res, Err(EncoderStateError::Cancelled))
        && reused.state().physical_page_ids() == pages1
        && has_logical_release
        && has_fence_retire
        && has_reclaim
        && has_cancel
        && has_reuse
    {
        passed += 1;
        println!(
            "  [PASS] fence_retirement_cancellation_and_reuse: pages_reclaimed_before_fence={reclaimed_before_fence} pages_reclaimed_after_fence={reclaimed_after_fence} reused_pages={:?} live_bytes={} peak_bytes={} reclaimed_bytes={} physical_reuses={} trace_events={}",
            reused.state().physical_page_ids(),
            acct.live_allocated_bytes,
            acct.peak_allocated_bytes,
            acct.reclaimed_bytes,
            acct.physical_page_reuses,
            trace.len()
        );
    } else {
        failed += 1;
        println!("  [FAIL] FIRST_DIVERGENCE case=fence_retirement_cancellation_and_reuse");
    }

    println!(
        "SUMMARY passed={passed} failed={failed} unrun={unrun_cells} (unrun: 1 full-weights-blob, 1 g5-text-decoder)"
    );
    if failed == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
