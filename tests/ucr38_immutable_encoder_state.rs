//! Focused FrankenOS UCR-38 (`bd-fos-ucr-38-dbl`) acceptance suite.
//!
//! Exercises the real production G4 vision encoder (`vision_sam` -> `vision_clip`
//! -> `vision_bridge`) and real `preprocess::preprocess_dynamic` through the
//! versioned immutable [`franken_ocr::encoder_state`] public interface:
//!
//! 1. Isolated vs batched bit-exact parity across physical page boundaries and
//!    changed batch neighbors (both encoder bytes and private recognized output).
//! 2. Authority, generation, numeric route, preprocessing revision, mask, real
//!    normalization, page identity, model, and pixel-content miss enforcement.
//! 3. Strict private recognition continuation isolation over shared immutable
//!    encoder state.
//! 4. Completion-fence retirement, allocation accounting, budget refusal, and
//!    cancellation/reset traces separating logical release from physical reuse.

#![forbid(unsafe_code)]

use franken_ocr::encoder_state::{
    ENCODER_STATE_CONTRACT_VERSION, EncoderPoolConfig, EncoderPoolTraceEvent, EncoderPrefixKey,
    EncoderStateError, EncoderStatePool, ExactImageInputKey, G4VisionEncoder, MaskSpec,
    NumericRouteKey, PageIdentity, PagePlacementHint, PrivateContinuationConfig,
    PrivateRecognitionSession, ReductionContract, SharingAuthorityKey, normalize_image_for_g4,
};
use franken_ocr::preprocess::{PreprocessMode, PreprocessProfile};
use franken_ocr::shared_store::{CancelToken, OcrModelSelection};
use image::{DynamicImage, Rgb, RgbImage};

fn synthetic_page(width: u32, height: u32, variant: u8) -> DynamicImage {
    let mut img = RgbImage::from_pixel(width, height, Rgb([248, 248, 246]));
    let base_ink = match variant {
        0 => Rgb([20, 24, 34]),
        1 => Rgb([42, 18, 56]),
        _ => Rgb([14, 52, 28]),
    };
    // Deterministic "document lines" varying by variant.
    let bands = 3 + u32::from(variant);
    for b in 0..bands {
        let y0 = 14 + b * 22;
        let x0 = 12 + u32::from(variant) * 7;
        let x1 = width.saturating_sub(14 + b * 5);
        for y in y0..(y0 + 7).min(height) {
            for x in x0..x1.min(width) {
                if (x + y + u32::from(variant)) % 5 != 0 {
                    img.put_pixel(x, y, base_ink);
                }
            }
        }
    }
    DynamicImage::ImageRgb8(img)
}

#[allow(clippy::too_many_arguments)]
fn build_key(
    encoder: &G4VisionEncoder,
    selection: OcrModelSelection,
    img: &DynamicImage,
    mode: PreprocessMode,
    profile: PreprocessProfile,
    revision: &str,
    page_identity: PageIdentity,
    mask: &MaskSpec,
    authority: &str,
    generation: u64,
) -> (EncoderPrefixKey, franken_ocr::native_engine::tensor::Mat) {
    let (mat, h, w, pre_rev) =
        normalize_image_for_g4(img, mode, profile, selection, revision).expect("normalize");
    let input = ExactImageInputKey::from_normalized_mat(&mat, h, w, page_identity, pre_rev, mask)
        .expect("input key");
    let key = EncoderPrefixKey {
        contract_version: ENCODER_STATE_CONTRACT_VERSION,
        input,
        model: encoder.model_key(selection),
        authority: SharingAuthorityKey {
            sharing_authority: authority.to_owned(),
            generation,
        },
        numeric_route: NumericRouteKey::g4_sam_clip_bridge_f32(),
    };
    (key, mat)
}

#[test]
fn isolated_vs_batched_across_page_boundary_and_changed_neighbors_is_bit_exact() {
    // 240x240 -> gh=gw=15 patches: exercises SAM WINDOW=14 (2x2 windowed grid
    // with zero-padded tail) AND global attention -> net2/net3 -> 4x4 = 16 tokens.
    let base_size = 240usize;
    let grid = base_size / 16; // 15
    let encoder = G4VisionEncoder::deterministic_qualification_fixture(grid, grid, 2, 2)
        .expect("qualification fixture");
    let selection = OcrModelSelection::UnlimitedOcr { v2: false };
    let mode = PreprocessMode::Base { base_size };
    let mask = MaskSpec::unmasked(4, 4);

    let target_img = synthetic_page(320, 220, 0);
    let neighbor_a_img = synthetic_page(320, 220, 1);
    let neighbor_b_img = synthetic_page(320, 220, 2);

    let (target_key, target_mat) = build_key(
        &encoder,
        selection,
        &target_img,
        mode,
        PreprocessProfile::V1,
        "norm-rev-1",
        PageIdentity {
            document_id: "doc-ucr38".into(),
            page_index: 0,
            logical_tile_id: 7,
        },
        &mask,
        "authority-alpha",
        1,
    );
    let (neighbor_a_key, neighbor_a_mat) = build_key(
        &encoder,
        selection,
        &neighbor_a_img,
        mode,
        PreprocessProfile::V1,
        "norm-rev-1",
        PageIdentity {
            document_id: "doc-ucr38".into(),
            page_index: 1,
            logical_tile_id: 8,
        },
        &mask,
        "authority-alpha",
        1,
    );
    let (neighbor_b_key, neighbor_b_mat) = build_key(
        &encoder,
        selection,
        &neighbor_b_img,
        mode,
        PreprocessProfile::V1,
        "norm-rev-1",
        PageIdentity {
            document_id: "doc-ucr38".into(),
            page_index: 2,
            logical_tile_id: 9,
        },
        &mask,
        "authority-alpha",
        1,
    );

    let cancel = CancelToken::new();
    let cfg = EncoderPoolConfig {
        physical_page_capacity_tokens: 6, // 16 tokens => 3 pages aligned, 4 pages straddled
        ..EncoderPoolConfig::default()
    };

    // Run 1: isolated, page-aligned at offset 0 (3 physical pages: 6 + 6 + 4 tokens).
    let pool_isolated = EncoderStatePool::new(cfg).expect("pool");
    let iso_lease = pool_isolated
        .get_or_encode_isolated(
            &encoder,
            target_key.clone(),
            &target_mat,
            PagePlacementHint {
                logical_tile_start_offset_tokens: 0,
            },
            &cancel,
        )
        .expect("isolated encode");
    assert_eq!(iso_lease.state().token_count, 16);
    assert_eq!(iso_lease.state().attention_pages().len(), 3);
    assert_eq!(iso_lease.state().logical_tile_start_offset_tokens, 0);

    // Run 2: batched [neighbor_a, target, neighbor_b], target moved across physical
    // page boundary (start offset 4 => 4 physical pages: 2 + 6 + 6 + 2 tokens)
    // and different physical page IDs.
    let pool_batch_a = EncoderStatePool::new(cfg).expect("pool");
    let batch_a = pool_batch_a
        .get_or_encode_batch(
            &encoder,
            &[
                (
                    neighbor_a_key.clone(),
                    &neighbor_a_mat,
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
                    neighbor_b_key.clone(),
                    &neighbor_b_mat,
                    PagePlacementHint {
                        logical_tile_start_offset_tokens: 2,
                    },
                ),
            ],
            &cancel,
        )
        .expect("batch A encode");
    let target_batch_a = &batch_a[1];
    assert_eq!(target_batch_a.state().attention_pages().len(), 4);
    assert_eq!(target_batch_a.state().logical_tile_start_offset_tokens, 4);
    assert_ne!(
        iso_lease.state().physical_page_ids(),
        target_batch_a.state().physical_page_ids(),
        "logical tile must occupy distinct physical pages across the boundary move"
    );

    // Run 3: batched with changed neighbors and order [neighbor_b, neighbor_a, target],
    // shifted to offset 5 (4 physical pages: 1 + 6 + 6 + 3 tokens).
    let pool_batch_b = EncoderStatePool::new(cfg).expect("pool");
    let batch_b = pool_batch_b
        .get_or_encode_batch(
            &encoder,
            &[
                (
                    neighbor_b_key,
                    &neighbor_b_mat,
                    PagePlacementHint {
                        logical_tile_start_offset_tokens: 1,
                    },
                ),
                (
                    neighbor_a_key,
                    &neighbor_a_mat,
                    PagePlacementHint {
                        logical_tile_start_offset_tokens: 3,
                    },
                ),
                (
                    target_key,
                    &target_mat,
                    PagePlacementHint {
                        logical_tile_start_offset_tokens: 5,
                    },
                ),
            ],
            &cancel,
        )
        .expect("batch B encode");
    let target_batch_b = &batch_b[2];
    assert_eq!(target_batch_b.state().attention_pages().len(), 4);
    assert_eq!(target_batch_b.state().logical_tile_start_offset_tokens, 5);

    // Bit-exact encoder byte parity across isolated, batch A, and batch B.
    let parity_a = iso_lease.state().bit_exact_parity(target_batch_a.state());
    assert!(
        parity_a.bit_exact,
        "isolated vs batch A diverged: {parity_a:?}"
    );
    assert_eq!(parity_a.compared_elements, 16 * 1280);
    assert_eq!(parity_a.compared_bytes, 16 * 1280 * 4);
    assert_eq!(
        iso_lease.state().sam_bytes_sha256,
        target_batch_a.state().sam_bytes_sha256
    );
    assert_eq!(
        iso_lease.state().clip_bytes_sha256,
        target_batch_a.state().clip_bytes_sha256
    );
    assert_eq!(
        iso_lease.state().reconstruct_logical_bytes_le(),
        target_batch_a.state().reconstruct_logical_bytes_le()
    );

    let parity_b = iso_lease.state().bit_exact_parity(target_batch_b.state());
    assert!(
        parity_b.bit_exact,
        "isolated vs batch B diverged: {parity_b:?}"
    );
    assert_eq!(
        iso_lease.state().reconstruct_logical_bytes_le(),
        target_batch_b.state().reconstruct_logical_bytes_le()
    );

    // Non-degeneracy: distinct neighbor pages must produce distinct encoder bytes.
    assert_ne!(
        batch_a[0].state().encoder_bytes_sha256,
        target_batch_a.state().encoder_bytes_sha256
    );
    assert_ne!(
        batch_a[2].state().encoder_bytes_sha256,
        target_batch_a.state().encoder_bytes_sha256
    );

    // Recognized output from the same private continuation must be identical
    // across isolated, batch A, and batch B.
    let priv_cfg = PrivateContinuationConfig {
        session_id: "caller-session-main".into(),
        prompt_prefix_tokens: vec![11, 29, 47],
        private_salt: 0x00C0_FFEE_2026_0038,
        max_output_tokens: 12,
    };
    let rec_iso = PrivateRecognitionSession::new(priv_cfg.clone())
        .recognize(iso_lease.state())
        .expect("iso recognize");
    let rec_batch_a = PrivateRecognitionSession::new(priv_cfg.clone())
        .recognize(target_batch_a.state())
        .expect("batch A recognize");
    let rec_batch_b = PrivateRecognitionSession::new(priv_cfg)
        .recognize(target_batch_b.state())
        .expect("batch B recognize");
    assert_eq!(rec_iso, rec_batch_a);
    assert_eq!(rec_iso, rec_batch_b);
}

#[test]
fn changing_authority_generation_route_mask_normalization_or_content_forces_miss() {
    // Compact 128x128 (gh=gw=8 -> 2x2 = 4 tokens) so we can exercise every single
    // prefix-key mutation cleanly and quickly.
    let base_size = 128usize;
    let grid = base_size / 16; // 8
    let encoder =
        G4VisionEncoder::deterministic_qualification_fixture(grid, grid, 2, 1).expect("fixture");
    let selection = OcrModelSelection::UnlimitedOcr { v2: false };
    let mode = PreprocessMode::Base { base_size };
    let mask = MaskSpec::unmasked(2, 2);
    let page_id = PageIdentity {
        document_id: "doc-auth".into(),
        page_index: 0,
        logical_tile_id: 0,
    };

    let page_img = synthetic_page(210, 140, 0);
    let (base_key, base_mat) = build_key(
        &encoder,
        selection,
        &page_img,
        mode,
        PreprocessProfile::V1,
        "norm-rev-1",
        page_id.clone(),
        &mask,
        "authority-alpha",
        1,
    );

    let pool = EncoderStatePool::new(EncoderPoolConfig {
        physical_page_capacity_tokens: 2,
        max_live_bytes: 64 * 1024 * 1024,
        ..EncoderPoolConfig::default()
    })
    .expect("pool");
    let cancel = CancelToken::new();

    // Seed baseline entry.
    let base_lease = pool
        .get_or_encode_isolated(
            &encoder,
            base_key.clone(),
            &base_mat,
            PagePlacementHint::default(),
            &cancel,
        )
        .expect("baseline");
    assert!(!base_lease.was_cache_hit());
    let live_after_base = pool.accounting().live_allocated_bytes;

    // Exact same key must HIT with zero extra allocation.
    let hit_lease = pool
        .get_or_encode_isolated(
            &encoder,
            base_key.clone(),
            &base_mat,
            PagePlacementHint::default(),
            &cancel,
        )
        .expect("hit");
    assert!(hit_lease.was_cache_hit());
    assert_eq!(
        hit_lease.state().physical_page_ids(),
        base_lease.state().physical_page_ids()
    );
    assert_eq!(pool.accounting().live_allocated_bytes, live_after_base);

    // 1. Change sharing_authority -> MISS.
    let mut k_auth = base_key.clone();
    k_auth.authority.sharing_authority = "authority-beta".into();
    let l_auth = pool
        .get_or_encode_isolated(
            &encoder,
            k_auth,
            &base_mat,
            PagePlacementHint::default(),
            &cancel,
        )
        .expect("auth miss");
    assert!(!l_auth.was_cache_hit());
    assert_ne!(
        l_auth.state().physical_page_ids(),
        base_lease.state().physical_page_ids()
    );

    // 2. Change generation -> MISS.
    let mut k_gen = base_key.clone();
    k_gen.authority.generation = 2;
    let l_gen = pool
        .get_or_encode_isolated(
            &encoder,
            k_gen,
            &base_mat,
            PagePlacementHint::default(),
            &cancel,
        )
        .expect("gen miss");
    assert!(!l_gen.was_cache_hit());

    // 3. Change numeric_route -> MISS.
    let mut k_route = base_key.clone();
    k_route.numeric_route = NumericRouteKey {
        route_id: "g4.sam-clip-bridge.f32.alt-route.v1".into(),
        reduction_contract: ReductionContract::BatchAndPageInvariantF32,
        quantization_tag: "f32-exact".into(),
    };
    let l_route = pool
        .get_or_encode_isolated(
            &encoder,
            k_route,
            &base_mat,
            PagePlacementHint::default(),
            &cancel,
        )
        .expect("route miss");
    assert!(!l_route.was_cache_hit());

    // 4. Change preprocessing revision string -> MISS.
    let mut k_rev = base_key.clone();
    k_rev.input.preprocessing_revision.revision = "norm-rev-2".into();
    let l_rev = pool
        .get_or_encode_isolated(
            &encoder,
            k_rev,
            &base_mat,
            PagePlacementHint::default(),
            &cancel,
        )
        .expect("rev miss");
    assert!(!l_rev.was_cache_hit());

    // 5. Change mask (flip one mask byte) -> MISS.
    let mut changed_mask = mask.clone();
    changed_mask.bytes[0] = 0;
    let mut k_mask = base_key.clone();
    k_mask.input.mask_digest_sha256 = changed_mask.digest_sha256();
    let l_mask = pool
        .get_or_encode_isolated(
            &encoder,
            k_mask,
            &base_mat,
            PagePlacementHint::default(),
            &cancel,
        )
        .expect("mask miss");
    assert!(!l_mask.was_cache_hit());

    // 6. Real normalization change (PreprocessProfile::V1 CatmullRom -> V2 PIL bicubic) -> MISS
    //    AND changed normalized tensor + encoder bytes!
    let (k_norm_v2, mat_norm_v2) = build_key(
        &encoder,
        selection,
        &page_img,
        mode,
        PreprocessProfile::V2,
        "norm-rev-1",
        page_id.clone(),
        &mask,
        "authority-alpha",
        1,
    );
    assert_ne!(
        k_norm_v2.input.normalized_image_sha256, base_key.input.normalized_image_sha256,
        "real V1 vs V2 resample kernel must alter normalized image digest"
    );
    let l_norm_v2 = pool
        .get_or_encode_isolated(
            &encoder,
            k_norm_v2,
            &mat_norm_v2,
            PagePlacementHint::default(),
            &cancel,
        )
        .expect("norm v2 miss");
    assert!(!l_norm_v2.was_cache_hit());
    assert_ne!(
        l_norm_v2.state().encoder_bytes_sha256,
        base_lease.state().encoder_bytes_sha256
    );

    // 7. Real page pixel content change -> MISS AND changed encoder bytes!
    let mut edited_rgb = page_img.to_rgb8();
    for y in 60..76 {
        for x in 40..150 {
            edited_rgb.put_pixel(x, y, Rgb([10, 10, 10]));
        }
    }
    let edited_img = DynamicImage::ImageRgb8(edited_rgb);
    let (k_content, mat_content) = build_key(
        &encoder,
        selection,
        &edited_img,
        mode,
        PreprocessProfile::V1,
        "norm-rev-1",
        page_id,
        &mask,
        "authority-alpha",
        1,
    );
    assert_ne!(
        k_content.input.normalized_image_sha256,
        base_key.input.normalized_image_sha256
    );
    let l_content = pool
        .get_or_encode_isolated(
            &encoder,
            k_content,
            &mat_content,
            PagePlacementHint::default(),
            &cancel,
        )
        .expect("content miss");
    assert!(!l_content.was_cache_hit());
    assert_ne!(
        l_content.state().encoder_bytes_sha256,
        base_lease.state().encoder_bytes_sha256
    );

    // 8. Change page identity -> MISS.
    let mut k_page = base_key.clone();
    k_page.input.page_identity.page_index = 1;
    let l_page = pool
        .get_or_encode_isolated(
            &encoder,
            k_page,
            &base_mat,
            PagePlacementHint::default(),
            &cancel,
        )
        .expect("page id miss");
    assert!(!l_page.was_cache_hit());

    // 9. Change model selection -> MISS.
    let mut k_model = base_key;
    k_model.model.selection = OcrModelSelection::UnlimitedOcr { v2: true };
    let l_model = pool
        .get_or_encode_isolated(
            &encoder,
            k_model,
            &base_mat,
            PagePlacementHint::default(),
            &cancel,
        )
        .expect("model miss");
    assert!(!l_model.was_cache_hit());

    // Verify diagnostic mismatch accounting recorded all 5 same-content/model isolations.
    let acct = pool.accounting();
    assert_eq!(acct.cache_hits, 1);
    assert!(acct.authority_or_route_mismatches_isolated >= 5);
}

#[test]
fn private_continuation_isolation_across_shared_immutable_encoder_state() {
    let base_size = 128usize;
    let grid = base_size / 16;
    let encoder =
        G4VisionEncoder::deterministic_qualification_fixture(grid, grid, 2, 1).expect("fixture");
    let selection = OcrModelSelection::UnlimitedOcr { v2: false };
    let mode = PreprocessMode::Base { base_size };
    let mask = MaskSpec::unmasked(2, 2);
    let img = synthetic_page(180, 140, 0);
    let (key, mat) = build_key(
        &encoder,
        selection,
        &img,
        mode,
        PreprocessProfile::V1,
        "norm-rev-1",
        PageIdentity {
            document_id: "doc-priv".into(),
            page_index: 0,
            logical_tile_id: 0,
        },
        &mask,
        "shared-domain",
        1,
    );

    let pool = EncoderStatePool::new(EncoderPoolConfig {
        physical_page_capacity_tokens: 2,
        ..EncoderPoolConfig::default()
    })
    .expect("pool");
    let cancel = CancelToken::new();

    let lease_a = pool
        .get_or_encode_isolated(
            &encoder,
            key.clone(),
            &mat,
            PagePlacementHint::default(),
            &cancel,
        )
        .expect("encode A");
    let lease_b = pool
        .get_or_encode_isolated(&encoder, key, &mat, PagePlacementHint::default(), &cancel)
        .expect("hit B");
    assert!(lease_b.was_cache_hit());
    assert_eq!(lease_a.state().slot_id, lease_b.state().slot_id);
    assert_eq!(
        lease_a.state().physical_page_ids(),
        lease_b.state().physical_page_ids()
    );

    let bytes_before = lease_a.state().reconstruct_logical_bytes_le();

    let cfg_a = PrivateContinuationConfig {
        session_id: "caller-A-secret-session".into(),
        prompt_prefix_tokens: vec![1, 2, 3],
        private_salt: 0xAAAA_BBBB_CCCC_DDDD,
        max_output_tokens: 10,
    };
    let cfg_b = PrivateContinuationConfig {
        session_id: "caller-B-secret-session".into(),
        prompt_prefix_tokens: vec![99, 100, 101],
        private_salt: 0x1111_2222_3333_4444,
        max_output_tokens: 10,
    };

    let out_a1 = PrivateRecognitionSession::new(cfg_a.clone())
        .recognize(lease_a.state())
        .expect("recognize A1");
    let out_b = PrivateRecognitionSession::new(cfg_b)
        .recognize(lease_b.state())
        .expect("recognize B");
    let out_a2 = PrivateRecognitionSession::new(cfg_a)
        .recognize(lease_a.state())
        .expect("recognize A2");

    // Same immutable encoder state consumed, completely isolated private continuations.
    assert_eq!(
        out_a1.source_encoder_bytes_sha256,
        out_b.source_encoder_bytes_sha256
    );
    assert_ne!(
        out_a1.private_continuation_sha256,
        out_b.private_continuation_sha256
    );
    assert_ne!(out_a1.recognized_text, out_b.recognized_text);
    // Zero cross-caller contamination: A2 reproduces A1 identically.
    assert_eq!(out_a1, out_a2);
    // Shared immutable encoder bytes never mutated.
    assert_eq!(bytes_before, lease_a.state().reconstruct_logical_bytes_le());
}

#[test]
fn retirement_completion_fence_allocation_accounting_and_cancellation_trace() {
    let base_size = 128usize;
    let grid = base_size / 16;
    let encoder =
        G4VisionEncoder::deterministic_qualification_fixture(grid, grid, 2, 1).expect("fixture");
    let selection = OcrModelSelection::UnlimitedOcr { v2: false };
    let mode = PreprocessMode::Base { base_size };
    let mask = MaskSpec::unmasked(2, 2);

    let img1 = synthetic_page(160, 128, 0);
    let img2 = synthetic_page(160, 128, 1);
    let img3 = synthetic_page(160, 128, 2);

    let (k1, m1) = build_key(
        &encoder,
        selection,
        &img1,
        mode,
        PreprocessProfile::V1,
        "norm-rev-1",
        PageIdentity {
            document_id: "doc-life".into(),
            page_index: 0,
            logical_tile_id: 0,
        },
        &mask,
        "auth-life",
        1,
    );
    let (k2, m2) = build_key(
        &encoder,
        selection,
        &img2,
        mode,
        PreprocessProfile::V1,
        "norm-rev-1",
        PageIdentity {
            document_id: "doc-life".into(),
            page_index: 1,
            logical_tile_id: 0,
        },
        &mask,
        "auth-life",
        1,
    );
    let (k3, m3) = build_key(
        &encoder,
        selection,
        &img3,
        mode,
        PreprocessProfile::V1,
        "norm-rev-1",
        PageIdentity {
            document_id: "doc-life".into(),
            page_index: 2,
            logical_tile_id: 0,
        },
        &mask,
        "auth-life",
        1,
    );

    // 4 tokens per 128x128 tile, 2 tokens/page => 2 physical pages per slot.
    // Max budget allows 4 live physical pages (2 full slots), preventing a 3rd
    // slot until physical reclamation occurs.
    let bytes_per_page = (2 * 1280 * 4) as u64;
    let pool = EncoderStatePool::new(EncoderPoolConfig {
        physical_page_capacity_tokens: 2,
        max_live_bytes: 4 * bytes_per_page,
        ..EncoderPoolConfig::default()
    })
    .expect("pool");
    let cancel = CancelToken::new();

    // Step 1: Allocate Slot 1 -> physical pages [1, 2].
    let lease1a = pool
        .get_or_encode_isolated(
            &encoder,
            k1.clone(),
            &m1,
            PagePlacementHint::default(),
            &cancel,
        )
        .expect("slot 1");
    let lease1b = pool
        .get_or_encode_isolated(
            &encoder,
            k1.clone(),
            &m1,
            PagePlacementHint::default(),
            &cancel,
        )
        .expect("slot 1 hit");
    assert!(lease1b.was_cache_hit());
    let slot1_pages = lease1a.state().physical_page_ids();
    let slot1_fence = lease1a.completion_fence();
    assert_eq!(slot1_pages, vec![1, 2]);
    assert_eq!(pool.accounting().live_physical_pages, 2);

    // Step 2: Logically retire Slot 1 while readers are still active and fence
    // is armed -> lookup misses, physical reclamation MUST remain 0.
    assert!(pool.retire_key(&k1));
    assert!(pool.lookup(&k1).expect("lookup").is_none());
    assert_eq!(pool.reclaim_retired_pages(), 0);
    assert_eq!(pool.accounting().retired_awaiting_fence_pages, 2);

    // Step 3: Logical release of both leases -> readers == 0, STILL blocked on
    // armed completion fence!
    drop(lease1a);
    drop(lease1b);
    assert_eq!(pool.reclaim_retired_pages(), 0);
    assert_eq!(pool.accounting().live_physical_pages, 2);
    assert_eq!(pool.accounting().retired_awaiting_fence_pages, 2);

    // Step 4: Allocate Slot 2 while Slot 1's fence is STILL armed -> MUST use
    // fresh pages [3, 4], NEVER reusing [1, 2]!
    let lease2 = pool
        .get_or_encode_isolated(&encoder, k2, &m2, PagePlacementHint::default(), &cancel)
        .expect("slot 2");
    assert_eq!(lease2.state().physical_page_ids(), vec![3, 4]);
    assert_eq!(pool.accounting().physical_page_reuses, 0);
    assert_eq!(pool.accounting().live_physical_pages, 4);

    // Step 5: Budget cap refuses Slot 3 before Slot 1 is physically reclaimed.
    let budget_err = pool
        .get_or_encode_isolated(
            &encoder,
            k3.clone(),
            &m3,
            PagePlacementHint::default(),
            &cancel,
        )
        .expect_err("budget must refuse while 4/4 physical pages live");
    assert!(matches!(
        budget_err,
        EncoderStateError::BudgetExceeded { .. }
    ));

    // Step 6: Retire Slot 1's completion fence -> NOW physical reclamation frees [1, 2].
    pool.retire_fence(slot1_fence).expect("retire fence");
    assert_eq!(pool.reclaim_retired_pages(), 2);
    let acct_after_reclaim = pool.accounting();
    assert_eq!(acct_after_reclaim.live_physical_pages, 2);
    assert_eq!(acct_after_reclaim.retired_awaiting_fence_pages, 0);
    assert_eq!(acct_after_reclaim.reclaimable_free_pages, 2);
    assert_eq!(acct_after_reclaim.reclaimed_bytes, 2 * bytes_per_page);

    // Step 7: Cooperative cancellation BEFORE fence publish must not leak pages
    // or publish into active_index.
    let pre_cancelled = CancelToken::new();
    pre_cancelled.cancel();
    let cancel_err = pool
        .get_or_encode_isolated(
            &encoder,
            k3.clone(),
            &m3,
            PagePlacementHint::default(),
            &pre_cancelled,
        )
        .expect_err("cancelled");
    assert!(matches!(cancel_err, EncoderStateError::Cancelled));
    assert!(pool.lookup(&k3).expect("lookup").is_none());
    assert_eq!(pool.accounting().cancelled_before_publish, 1);
    assert_eq!(pool.accounting().live_physical_pages, 2);

    // Step 8: Now allocate Slot 3 with active cancel token -> reuses reclaimed
    // physical pages [1, 2]!
    let lease3 = pool
        .get_or_encode_isolated(&encoder, k3, &m3, PagePlacementHint::default(), &cancel)
        .expect("slot 3 reuse");
    assert_eq!(lease3.state().physical_page_ids(), vec![1, 2]);
    assert!(pool.accounting().physical_page_reuses >= 2);

    // Step 9: Verify strict ordering in trace:
    // LogicalReleased(slot 1, remaining=0) < FenceRetired(slot 1) <
    // PhysicallyReclaimed(slot 1) < PhysicallyReused(reused=[1,2]).
    let trace = pool.trace();
    let pos_logical_release = trace
        .iter()
        .position(|e| {
            matches!(
                e,
                EncoderPoolTraceEvent::LogicalReleased {
                    slot_id: 1,
                    remaining_readers: 0,
                    fence_retired: false,
                }
            )
        })
        .expect("LogicalReleased(slot 1, remaining=0) in trace");
    let pos_fence_retired = trace
        .iter()
        .position(|e| matches!(e, EncoderPoolTraceEvent::FenceRetired { slot_id: 1, .. }))
        .expect("FenceRetired(slot 1) in trace");
    let pos_phys_reclaimed = trace
        .iter()
        .position(|e| {
            matches!(
                e,
                EncoderPoolTraceEvent::PhysicallyReclaimed { slot_id: 1, .. }
            )
        })
        .expect("PhysicallyReclaimed(slot 1) in trace");
    let pos_cancelled = trace
        .iter()
        .position(|e| matches!(e, EncoderPoolTraceEvent::CancelledBeforeFence { .. }))
        .expect("CancelledBeforeFence in trace");
    let pos_phys_reused = trace
        .iter()
        .position(|e| {
            matches!(
                e,
                EncoderPoolTraceEvent::PhysicallyReused {
                    reused_physical_page_ids,
                    ..
                } if reused_physical_page_ids == &vec![1, 2]
            )
        })
        .expect("PhysicallyReused([1, 2]) in trace");

    assert!(pos_logical_release < pos_fence_retired);
    assert!(pos_fence_retired < pos_phys_reclaimed);
    assert!(pos_phys_reclaimed < pos_cancelled);
    assert!(pos_cancelled < pos_phys_reused);

    // Reset logical index leaves live Slot 2 & Slot 3 physically protected until
    // leases drop and fences retire.
    let retired_count = pool.reset_logical_index();
    assert_eq!(retired_count, 2);
    assert_eq!(pool.reclaim_retired_pages(), 0);
    let f2 = lease2.completion_fence();
    let f3 = lease3.completion_fence();
    drop(lease2);
    drop(lease3);
    assert_eq!(pool.reclaim_retired_pages(), 0);
    pool.retire_fence(f2).expect("retire f2");
    pool.retire_fence(f3).expect("retire f3");
    assert_eq!(pool.reclaim_retired_pages(), 4);
    assert_eq!(pool.accounting().live_physical_pages, 0);
    assert_eq!(pool.accounting().live_allocated_bytes, 0);
}
