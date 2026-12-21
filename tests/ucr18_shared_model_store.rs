//! FrankenOS UCR-18 acceptance suite (`AGT.13` / `bd-fos-ucr-18-44u`).
//!
//! Verifies caller-owned shared model store identity, read-only mapping,
//! admission grant/withdrawal, digest tamper rejection without stale cache
//! retention, zero ambient cache/download fallback, binding of image
//! normalization and all five OCR model selections, private-vs-shared parity,
//! mixed/incomplete artifact rejection, overlap charging policies, budget
//! enforcement, cancellation, and resident-byte quiescence.

#![forbid(unsafe_code)]

use std::sync::Arc;

use franken_ocr::shared_store::{
    ArtifactRole, BindRequest, CancelToken, ImageNormalizationBinding, ImageNormalizationRoute,
    InMemoryModelStore, MappingPolicy, MemoryBudget, ModelArtifactSet, ModelStoreIdentity,
    OcrModelSelection, OverlapChargePolicy, PinnedArtifactSpec, PlacementPolicy,
    PolicyAdmissionController, ReadOnlyFileModelStore, SharedModelStore, SharedModelStoreDriver,
    SharedStoreError, build_minimal_focrq_fixture, sha256_hex,
};
use image::{DynamicImage, Rgb, RgbImage};

struct TempDir(std::path::PathBuf);

impl TempDir {
    fn new() -> std::io::Result<Self> {
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "focr-ucr18-test-{}-{n}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&path)?;
        Ok(Self(path))
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Deterministic synthetic document page fixture (160x120 RGB with dark text bars
/// on a white sheet) used across all five model normalization routes.
fn pinned_document_page() -> DynamicImage {
    let mut img = RgbImage::from_pixel(160, 120, Rgb([250, 250, 250]));
    for y in 18..26 {
        for x in 14..146 {
            img.put_pixel(x, y, Rgb([20, 20, 24]));
        }
    }
    for y in 42..48 {
        for x in 14..120 {
            img.put_pixel(x, y, Rgb([36, 40, 52]));
        }
    }
    for y in 68..74 {
        for x in 20..136 {
            img.put_pixel(x, y, Rgb([18, 22, 28]));
        }
    }
    DynamicImage::ImageRgb8(img)
}

fn build_set_in_memory(
    store: &InMemoryModelStore,
    selection: OcrModelSelection,
) -> (ModelArtifactSet, Vec<u8>, Vec<u8>) {
    let arch_id = selection.arch_id();
    let weights_bytes =
        build_minimal_focrq_fixture(selection, "ucr18.probe.weight", &[0.25, -0.5, 0.75, 1.0]);
    let tok_bytes =
        format!("{{\"model\":\"{arch_id}\",\"vocab\":[\"<s>\",\"</s>\",\"ocr\"]}}").into_bytes();

    let weights_id = format!("{arch_id}/weights.focrq");
    let tok_id = format!("{arch_id}/tokenizer.json");
    store.insert(&weights_id, weights_bytes.clone());
    store.insert(&tok_id, tok_bytes.clone());

    let set = ModelArtifactSet {
        store: store.identity(),
        selection,
        normalization: ImageNormalizationBinding::canonical_for(selection, Some(256)),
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
    (set, weights_bytes, tok_bytes)
}

fn build_set_on_readonly_files(
    dir: &TempDir,
    store: &ReadOnlyFileModelStore,
    selection: OcrModelSelection,
) -> (ModelArtifactSet, std::path::PathBuf, std::path::PathBuf) {
    let arch_id = selection.arch_id();
    let weights_bytes =
        build_minimal_focrq_fixture(selection, "ucr18.file.weight", &[0.5, -0.25, 1.25, -1.0]);
    let tok_bytes = format!("{{\"model\":\"{arch_id}\",\"pinned\":true}}").into_bytes();

    let weights_rel = format!("{arch_id}.focrq");
    let tok_rel = format!("{arch_id}.tokenizer.json");
    let weights_path = dir.path().join(&weights_rel);
    let tok_path = dir.path().join(&tok_rel);
    std::fs::write(&weights_path, &weights_bytes).expect("write weights fixture");
    std::fs::write(&tok_path, &tok_bytes).expect("write tokenizer fixture");

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&weights_path, std::fs::Permissions::from_mode(0o444))
            .expect("chmod 0444 weights");
        std::fs::set_permissions(&tok_path, std::fs::Permissions::from_mode(0o444))
            .expect("chmod 0444 tokenizer");
    }

    let weights_id = format!("ro:{arch_id}:weights");
    let tok_id = format!("ro:{arch_id}:tokenizer");
    store
        .register_file(&weights_id, &weights_rel)
        .expect("register weights file");
    store
        .register_file(&tok_id, &tok_rel)
        .expect("register tokenizer file");

    let set = ModelArtifactSet {
        store: store.identity(),
        selection,
        normalization: ImageNormalizationBinding::canonical_for(selection, Some(256)),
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
    (set, weights_path, tok_path)
}

#[test]
fn readonly_load_tamper_withdrawal_and_denied_access_leave_zero_stale_cache_or_ambient_fallback() {
    let dir = TempDir::new().expect("tempdir");
    let identity = ModelStoreIdentity {
        store_id: "frankenos.shared-store.v1".into(),
        generation: 1,
    };
    let store = Arc::new(ReadOnlyFileModelStore::new(
        identity,
        dir.path().to_path_buf(),
    ));
    let admission = Arc::new(PolicyAdmissionController::new());
    let driver = SharedModelStoreDriver::new(Arc::clone(&store) as _, Arc::clone(&admission) as _);
    let cancel = CancelToken::new();
    let page = pinned_document_page();

    let (set, weights_path, _tok_path) =
        build_set_on_readonly_files(&dir, &store, OcrModelSelection::UnlimitedOcr { v2: false });

    // 1. Pinned read-only load succeeds and executes bound normalization.
    let lease = driver
        .bind(
            BindRequest {
                artifact_set: set.clone(),
                mapping: MappingPolicy::SharedReadOnly,
                placement: PlacementPolicy::HostCpuReadOnly,
                overlap_charge: OverlapChargePolicy::SharedSingleCharge,
                budget: MemoryBudget {
                    max_resident_bytes: 16 * 1024 * 1024,
                },
            },
            &cancel,
        )
        .expect("admitted read-only bind succeeds");
    assert!(lease.weights().is_shared_or_mapped_backing());
    let run = lease
        .normalize_and_prepare_page(&page, &cancel)
        .expect("admitted execution succeeds");
    assert_eq!(run.model_id, "unlimited-ocr");
    assert_eq!(
        run.normalization_route,
        ImageNormalizationRoute::UnlimitedOcrV1Base
    );
    assert_eq!(driver.accounting().shared_cache_entries, 1);

    // 2. Withdraw admission live -> execution fails closed AND evicts the shared cache entry.
    admission.withdraw_grant(lease.grant().grant_id, "operator revoked model grant");
    let withdrawn_err = lease
        .normalize_and_prepare_page(&page, &cancel)
        .expect_err("withdrawn grant must refuse execution");
    assert!(matches!(
        withdrawn_err,
        SharedStoreError::AdmissionWithdrawn { .. }
    ));
    assert_eq!(
        driver.accounting().shared_cache_entries,
        0,
        "withdrawn admission must evict shared cache immediately"
    );
    drop(lease);
    let post_drop = driver.accounting();
    assert_eq!(post_drop.active_leases, 0);
    assert_eq!(post_drop.pinned_buffer_count, 0);
    assert_eq!(post_drop.physical_resident_bytes, 0);
    assert_eq!(post_drop.shared_cache_entries, 0);

    // 3. Tamper with the artifact digest -> binding fails closed with zero cached/pinned state.
    let mut tampered_bytes = std::fs::read(&weights_path).expect("read original weights");
    let last = tampered_bytes.len() - 1;
    tampered_bytes[last] ^= 0xFF;
    let tampered_rel = "unlimited-ocr.tampered.focrq";
    let tampered_path = dir.path().join(tampered_rel);
    std::fs::write(&tampered_path, &tampered_bytes).expect("write tampered weights");
    store
        .replace_file(&set.weights.artifact_id, tampered_rel)
        .expect("swap tampered file");

    let tamper_err = driver
        .bind(
            BindRequest {
                artifact_set: set.clone(),
                mapping: MappingPolicy::SharedReadOnly,
                placement: PlacementPolicy::HostCpuReadOnly,
                overlap_charge: OverlapChargePolicy::SharedSingleCharge,
                budget: MemoryBudget {
                    max_resident_bytes: 16 * 1024 * 1024,
                },
            },
            &cancel,
        )
        .err()
        .expect("tampered artifact must be rejected");
    assert!(matches!(
        tamper_err,
        SharedStoreError::DigestMismatch { .. }
    ));
    let after_tamper = driver.accounting();
    assert_eq!(after_tamper.active_leases, 0);
    assert_eq!(after_tamper.pinned_buffer_count, 0);
    assert_eq!(after_tamper.physical_resident_bytes, 0);
    assert_eq!(after_tamper.shared_cache_entries, 0);

    // 4. Restore valid file, deny admission globally -> must fail closed with
    // zero ambient fallback even though a valid file sits on disk.
    store
        .replace_file(&set.weights.artifact_id, "unlimited-ocr.focrq")
        .expect("restore valid weights");
    admission.set_deny_all(true);
    let denied = driver
        .bind(
            BindRequest {
                artifact_set: set,
                mapping: MappingPolicy::SharedReadOnly,
                placement: PlacementPolicy::HostCpuReadOnly,
                overlap_charge: OverlapChargePolicy::SharedSingleCharge,
                budget: MemoryBudget {
                    max_resident_bytes: 16 * 1024 * 1024,
                },
            },
            &cancel,
        )
        .err()
        .expect("denied admission must fail closed without ambient fallback");
    assert!(matches!(denied, SharedStoreError::AdmissionDenied { .. }));
    assert_eq!(driver.accounting().ambient_fallback_attempts, 0);
    assert_eq!(driver.accounting().pinned_buffer_count, 0);
    assert_eq!(driver.accounting().shared_cache_entries, 0);

    // Restore write bit inside temp dir before TempDir drops cleanly.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&weights_path, std::fs::Permissions::from_mode(0o644));
        let _ = std::fs::set_permissions(&_tok_path, std::fs::Permissions::from_mode(0o644));
    }
}

#[test]
fn all_five_model_selections_and_normalization_routes_preserve_private_vs_shared_parity() {
    let store = Arc::new(InMemoryModelStore::new(ModelStoreIdentity {
        store_id: "frankenos.zoo-store.v1".into(),
        generation: 7,
    }));
    let admission = Arc::new(PolicyAdmissionController::new());
    let driver = SharedModelStoreDriver::new(Arc::clone(&store) as _, Arc::clone(&admission) as _);
    let cancel = CancelToken::new();
    let page = pinned_document_page();

    // Unknown models are explicitly refused; TrOCR and pix2tex are now ready.
    assert_eq!(
        OcrModelSelection::from_arch_id("trocr").expect("trocr ready"),
        OcrModelSelection::TrOcr
    );
    assert_eq!(
        OcrModelSelection::from_arch_id("pix2tex").expect("pix2tex ready"),
        OcrModelSelection::Pix2Tex
    );
    assert!(matches!(
        OcrModelSelection::from_arch_id("nonexistent-model"),
        Err(SharedStoreError::UnsupportedModel { .. })
    ));

    // All 8 implemented selections (including Unlimited-OCR v1/v2, TrOCR, pix2tex).
    for selection in OcrModelSelection::ALL_IMPLEMENTED {
        assert_eq!(
            OcrModelSelection::from_arch_id(selection.arch_id()).expect("implemented arch"),
            selection
        );
        let (set, _, _) = build_set_in_memory(&store, selection);
        let req_private = BindRequest {
            artifact_set: set.clone(),
            mapping: MappingPolicy::PrivateCopy,
            placement: PlacementPolicy::HostCpuReadOnly,
            overlap_charge: OverlapChargePolicy::FullPerLease,
            budget: MemoryBudget {
                max_resident_bytes: 32 * 1024 * 1024,
            },
        };
        let req_shared = BindRequest {
            artifact_set: set,
            mapping: MappingPolicy::SharedReadOnly,
            placement: PlacementPolicy::HostCpuReadOnly,
            overlap_charge: OverlapChargePolicy::SharedSingleCharge,
            budget: MemoryBudget {
                max_resident_bytes: 32 * 1024 * 1024,
            },
        };

        let lease_priv = driver.bind(req_private, &cancel).expect("private bind");
        let run_priv = lease_priv
            .normalize_and_prepare_page(&page, &cancel)
            .expect("private run");
        assert!(!run_priv.shared_or_mapped_backing);

        let lease_shared_a = driver
            .bind(req_shared.clone(), &cancel)
            .expect("shared bind A");
        let lease_shared_b = driver.bind(req_shared, &cancel).expect("shared bind B");
        let run_shared_a = lease_shared_a
            .normalize_and_prepare_page(&page, &cancel)
            .expect("shared run A");
        let run_shared_b = lease_shared_b
            .normalize_and_prepare_page(&page, &cancel)
            .expect("shared run B");

        assert!(run_shared_a.shared_or_mapped_backing);
        assert_eq!(
            run_shared_a.weights_backing_addr,
            run_shared_b.weights_backing_addr,
            "{}: overlapping shared leases must share one immutable backing",
            selection.arch_id()
        );
        assert_ne!(
            run_priv.weights_backing_addr,
            run_shared_a.weights_backing_addr,
            "{}: private mapping must not alias shared backing",
            selection.arch_id()
        );
        assert_eq!(
            run_priv.normalized_tensor_sha256,
            run_shared_a.normalized_tensor_sha256,
            "{}: private and shared normalized pixel tensors must be bit-identical",
            selection.arch_id()
        );
        assert_eq!(run_priv.tensor_shape, run_shared_a.tensor_shape);
        assert_eq!(run_priv.weights_sha256, run_shared_a.weights_sha256);
        assert_eq!(run_priv.tokenizer_sha256, run_shared_a.tokenizer_sha256);

        drop(lease_priv);
        drop(lease_shared_a);
        assert_eq!(
            driver.accounting().active_leases,
            1,
            "resident state stays tracked until last user drops"
        );
        drop(lease_shared_b);
        let q = driver.accounting();
        assert_eq!(q.active_leases, 0);
        assert_eq!(q.pinned_buffer_count, 0);
        assert_eq!(q.physical_resident_bytes, 0);
        assert_eq!(q.charged_resident_bytes, 0);
        assert_eq!(q.shared_cache_entries, 0);
    }
}

#[test]
fn replacing_one_artifact_or_mixing_sets_rejects_cleanly_with_zero_pinned_buffers() {
    let store = Arc::new(InMemoryModelStore::new(ModelStoreIdentity {
        store_id: "frankenos.replace-test.v1".into(),
        generation: 3,
    }));
    let admission = Arc::new(PolicyAdmissionController::new());
    let driver = SharedModelStoreDriver::new(Arc::clone(&store) as _, Arc::clone(&admission) as _);
    let cancel = CancelToken::new();

    let (mut got_set, _, _) = build_set_in_memory(&store, OcrModelSelection::GotOcr2);
    let (chart_set, chart_weights, _) = build_set_in_memory(&store, OcrModelSelection::OneChart);

    // 1. Replace weights in store with a valid `.focrq` belonging to ANOTHER model
    //    AND update the digest to match the foreign `.focrq` -> `.focrq` header
    //    model_id check MUST still reject as MixedArtifactSet!
    store.insert(&got_set.weights.artifact_id, chart_weights.clone());
    got_set.weights.expected_sha256 = sha256_hex(&chart_weights);
    got_set.weights.expected_bytes = chart_weights.len() as u64;
    let mixed_err = driver
        .bind(
            BindRequest {
                artifact_set: got_set.clone(),
                mapping: MappingPolicy::SharedReadOnly,
                placement: PlacementPolicy::HostCpuReadOnly,
                overlap_charge: OverlapChargePolicy::SharedSingleCharge,
                budget: MemoryBudget {
                    max_resident_bytes: 16 * 1024 * 1024,
                },
            },
            &cancel,
        )
        .err()
        .expect("foreign-model .focrq must be rejected");
    assert!(matches!(mixed_err, SharedStoreError::MixedArtifactSet(_)));
    assert_eq!(driver.accounting().pinned_buffer_count, 0);
    assert_eq!(driver.accounting().physical_resident_bytes, 0);

    // 2. Replace tokenizer artifact bytes after one valid bind -> second bind
    //    re-verifies live store bytes and rejects without leaving stale cache!
    let lease1 = driver
        .bind(
            BindRequest {
                artifact_set: chart_set.clone(),
                mapping: MappingPolicy::SharedReadOnly,
                placement: PlacementPolicy::HostCpuReadOnly,
                overlap_charge: OverlapChargePolicy::SharedSingleCharge,
                budget: MemoryBudget {
                    max_resident_bytes: 16 * 1024 * 1024,
                },
            },
            &cancel,
        )
        .expect("initial onechart bind succeeds");
    store.insert(
        &chart_set.tokenizer.artifact_id,
        b"{\"model\":\"replaced-tokenizer\"}".to_vec(),
    );
    let replaced_err = driver
        .bind(
            BindRequest {
                artifact_set: chart_set.clone(),
                mapping: MappingPolicy::SharedReadOnly,
                placement: PlacementPolicy::HostCpuReadOnly,
                overlap_charge: OverlapChargePolicy::SharedSingleCharge,
                budget: MemoryBudget {
                    max_resident_bytes: 16 * 1024 * 1024,
                },
            },
            &cancel,
        )
        .err()
        .expect("replaced tokenizer must fail closed on next bind");
    assert!(matches!(
        replaced_err,
        SharedStoreError::DigestMismatch { .. }
    ));
    assert_eq!(driver.accounting().shared_cache_entries, 0);
    drop(lease1);
    assert_eq!(driver.accounting().pinned_buffer_count, 0);
    assert_eq!(driver.accounting().physical_resident_bytes, 0);

    // 3. Mismatched normalization route is refused before opening any artifact.
    let mut bad_norm = chart_set.clone();
    bad_norm.normalization.route = ImageNormalizationRoute::TrOmrStaffGrayscale;
    let norm_err = driver
        .bind(
            BindRequest {
                artifact_set: bad_norm,
                mapping: MappingPolicy::PrivateCopy,
                placement: PlacementPolicy::HostCpuReadOnly,
                overlap_charge: OverlapChargePolicy::FullPerLease,
                budget: MemoryBudget {
                    max_resident_bytes: 16 * 1024 * 1024,
                },
            },
            &cancel,
        )
        .err()
        .expect("mismatched normalization route must be rejected");
    assert!(matches!(norm_err, SharedStoreError::MixedArtifactSet(_)));

    // 4. Incomplete set (empty digest / zero bytes) is refused cleanly.
    let mut incomplete = chart_set;
    incomplete.tokenizer.expected_sha256 = "not-a-sha256".into();
    let inc_err = driver
        .bind(
            BindRequest {
                artifact_set: incomplete,
                mapping: MappingPolicy::PrivateCopy,
                placement: PlacementPolicy::HostCpuReadOnly,
                overlap_charge: OverlapChargePolicy::FullPerLease,
                budget: MemoryBudget {
                    max_resident_bytes: 16 * 1024 * 1024,
                },
            },
            &cancel,
        )
        .err()
        .expect("incomplete artifact set must be rejected");
    assert!(matches!(
        inc_err,
        SharedStoreError::IncompleteArtifactSet(_)
    ));
    assert_eq!(driver.accounting().pinned_buffer_count, 0);
}

#[test]
fn overlapping_mappings_charge_per_policy_enforce_budgets_and_quiesce_cleanly() {
    let store = Arc::new(InMemoryModelStore::new(ModelStoreIdentity {
        store_id: "frankenos.budget-store.v1".into(),
        generation: 11,
    }));
    let admission = Arc::new(PolicyAdmissionController::new());
    let driver = SharedModelStoreDriver::new(Arc::clone(&store) as _, Arc::clone(&admission) as _);
    let cancel = CancelToken::new();

    let (set, w, t) = build_set_in_memory(&store, OcrModelSelection::SmolVlm2);
    let set_bytes = (w.len() + t.len()) as u64;

    // Budget allows 1x artifact set bytes (not 2x).
    let tight_budget = MemoryBudget {
        max_resident_bytes: set_bytes,
    };

    // 1. SharedSingleCharge: TWO overlapping shared leases fit inside 1x budget!
    let s1 = driver
        .bind(
            BindRequest {
                artifact_set: set.clone(),
                mapping: MappingPolicy::SharedReadOnly,
                placement: PlacementPolicy::HostCpuReadOnly,
                overlap_charge: OverlapChargePolicy::SharedSingleCharge,
                budget: tight_budget,
            },
            &cancel,
        )
        .expect("first shared lease fits in 1x budget");
    let s2 = driver
        .bind(
            BindRequest {
                artifact_set: set.clone(),
                mapping: MappingPolicy::SharedReadOnly,
                placement: PlacementPolicy::HostCpuReadOnly,
                overlap_charge: OverlapChargePolicy::SharedSingleCharge,
                budget: tight_budget,
            },
            &cancel,
        )
        .expect("second overlapping shared lease fits under SharedSingleCharge");
    let snap2 = driver.accounting();
    assert_eq!(snap2.active_leases, 2);
    assert_eq!(snap2.physical_resident_bytes, set_bytes);
    assert_eq!(snap2.charged_resident_bytes, set_bytes);
    assert_eq!(snap2.pinned_buffer_count, 2); // 1 shared weights + 1 shared tokenizer
    assert_eq!(s1.attributed_bytes(), set_bytes);
    assert_eq!(s2.attributed_bytes(), 0);

    // Dropping user 1 keeps bytes resident until user 2 quiesces.
    drop(s1);
    let snap1 = driver.accounting();
    assert_eq!(snap1.active_leases, 1);
    assert_eq!(snap1.physical_resident_bytes, set_bytes);
    assert_eq!(snap1.charged_resident_bytes, set_bytes);
    drop(s2);
    let snap0 = driver.accounting();
    assert_eq!(snap0.active_leases, 0);
    assert_eq!(snap0.physical_resident_bytes, 0);
    assert_eq!(snap0.charged_resident_bytes, 0);
    assert_eq!(snap0.pinned_buffer_count, 0);

    // 2. FullPerLease: second overlapping lease EXCEEDS 1x budget and is refused!
    let f1 = driver
        .bind(
            BindRequest {
                artifact_set: set.clone(),
                mapping: MappingPolicy::SharedReadOnly,
                placement: PlacementPolicy::HostCpuReadOnly,
                overlap_charge: OverlapChargePolicy::FullPerLease,
                budget: tight_budget,
            },
            &cancel,
        )
        .expect("first FullPerLease fits in 1x budget");
    let f2_err = driver
        .bind(
            BindRequest {
                artifact_set: set.clone(),
                mapping: MappingPolicy::SharedReadOnly,
                placement: PlacementPolicy::HostCpuReadOnly,
                overlap_charge: OverlapChargePolicy::FullPerLease,
                budget: tight_budget,
            },
            &cancel,
        )
        .err()
        .expect("second FullPerLease must exceed 1x budget");
    assert!(matches!(f2_err, SharedStoreError::BudgetExceeded { .. }));
    assert_eq!(driver.accounting().active_leases, 1);
    drop(f1);
    assert_eq!(driver.accounting().physical_resident_bytes, 0);

    // 3. ProportionalSplit: 2 overlapping shared leases split attribution cleanly
    //    (ceil(bytes/2)) while global physical/charged footprint stays 1x.
    let p1 = driver
        .bind(
            BindRequest {
                artifact_set: set.clone(),
                mapping: MappingPolicy::SharedReadOnly,
                placement: PlacementPolicy::HostCpuReadOnly,
                overlap_charge: OverlapChargePolicy::ProportionalSplit,
                budget: tight_budget,
            },
            &cancel,
        )
        .expect("p1");
    let p2 = driver
        .bind(
            BindRequest {
                artifact_set: set.clone(),
                mapping: MappingPolicy::SharedReadOnly,
                placement: PlacementPolicy::HostCpuReadOnly,
                overlap_charge: OverlapChargePolicy::ProportionalSplit,
                budget: tight_budget,
            },
            &cancel,
        )
        .expect("p2");
    assert_eq!(p1.attributed_bytes(), set_bytes.div_ceil(2));
    assert_eq!(p2.attributed_bytes(), set_bytes.div_ceil(2));
    assert_eq!(driver.accounting().physical_resident_bytes, set_bytes);
    drop(p1);
    assert_eq!(p2.attributed_bytes(), set_bytes);
    drop(p2);
    assert_eq!(driver.accounting().physical_resident_bytes, 0);

    // 4. Cooperative cancellation aborts bind & execution without leaking buffers.
    let cancelled = CancelToken::new();
    cancelled.cancel();
    let cancel_err = driver
        .bind(
            BindRequest {
                artifact_set: set,
                mapping: MappingPolicy::PrivateCopy,
                placement: PlacementPolicy::HostCpuReadOnly,
                overlap_charge: OverlapChargePolicy::FullPerLease,
                budget: MemoryBudget {
                    max_resident_bytes: 16 * 1024 * 1024,
                },
            },
            &cancelled,
        )
        .err()
        .expect("cancelled bind must fail");
    assert_eq!(cancel_err, SharedStoreError::Cancelled);
    assert_eq!(driver.accounting().pinned_buffer_count, 0);
}
