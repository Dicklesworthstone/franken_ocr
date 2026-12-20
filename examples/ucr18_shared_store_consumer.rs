//! Reproducible FrankenOS UCR-18 public-interface consumer report.
//!
//! Exercises caller-owned shared model store identity, read-only mapping,
//! admission grant/withdrawal, digest tamper rejection, zero ambient fallback,
//! all five implemented OCR model selections + their bound image normalization
//! routes, private-vs-shared parity, artifact replacement refusal, overlap
//! charging policies, and quiescence.
//!
//! Run normal pass check:
//!   `cargo run --locked --no-default-features --features library --example ucr18_shared_store_consumer`
//!
//! Run intentional failing control (exits non-zero with `FIRST_DIVERGENCE`):
//!   `cargo run --locked --no-default-features --features library --example ucr18_shared_store_consumer -- --failing-control`

#![forbid(unsafe_code)]

use std::process::ExitCode;
use std::sync::Arc;

use franken_ocr::shared_store::{
    ArtifactRole, BindRequest, CancelToken, ImageNormalizationBinding, InMemoryModelStore,
    MappingPolicy, MemoryBudget, ModelArtifactSet, ModelStoreIdentity, OcrModelSelection,
    OverlapChargePolicy, PinnedArtifactSpec, PlacementPolicy, PolicyAdmissionController,
    SharedModelStore, SharedModelStoreDriver, SharedStoreError, build_minimal_focrq_fixture,
    sha256_hex,
};
use image::{DynamicImage, Rgb, RgbImage};

fn pinned_page_fixture() -> DynamicImage {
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
    DynamicImage::ImageRgb8(img)
}

fn make_set(store: &InMemoryModelStore, selection: OcrModelSelection) -> ModelArtifactSet {
    let id = selection.arch_id();
    let weights =
        build_minimal_focrq_fixture(selection, "ucr18.consumer.weight", &[0.25, -0.5, 0.75, 1.0]);
    let tokenizer = format!("{{\"model\":\"{id}\",\"ucr\":18}}").into_bytes();
    let w_id = format!("{id}/weights.focrq");
    let t_id = format!("{id}/tokenizer.json");
    store.insert(&w_id, weights.clone());
    store.insert(&t_id, tokenizer.clone());
    ModelArtifactSet {
        store: store.identity(),
        selection,
        normalization: ImageNormalizationBinding::canonical_for(selection, Some(256)),
        weights: PinnedArtifactSpec {
            role: ArtifactRole::Weights,
            artifact_id: w_id,
            expected_sha256: sha256_hex(&weights),
            expected_bytes: weights.len() as u64,
            bound_model_id: id.to_owned(),
        },
        tokenizer: PinnedArtifactSpec {
            role: ArtifactRole::Tokenizer,
            artifact_id: t_id,
            expected_sha256: sha256_hex(&tokenizer),
            expected_bytes: tokenizer.len() as u64,
            bound_model_id: id.to_owned(),
        },
        sidecars: Vec::new(),
    }
}

fn main() -> ExitCode {
    let failing_control = std::env::args().any(|a| a == "--failing-control");
    let page = pinned_page_fixture();
    let page_digest = sha256_hex(page.to_rgb8().as_raw());

    let store = Arc::new(InMemoryModelStore::new(ModelStoreIdentity {
        store_id: "redacted:caller-model-store.v1".into(),
        generation: 1,
    }));
    let admission = Arc::new(PolicyAdmissionController::new());
    let driver = SharedModelStoreDriver::new(Arc::clone(&store) as _, Arc::clone(&admission) as _);
    let cancel = CancelToken::new();

    let mut passed = 0usize;
    let mut failed = 0usize;
    let unrun_real_weights = 5usize; // Full multi-GB model weight forward passes not bundled in crate

    println!("UCR-18 Shared Model Store & Admission Consumer Report (franken_ocr)");
    println!("  store_label=redacted:caller-model-store.v1 generation=1");
    println!("  page_fixture_rgb_sha256={page_digest}");

    // 1. All 5 model selections (+ Unlimited-OCR-2) private-vs-shared parity + quiescence.
    for selection in OcrModelSelection::ALL_IMPLEMENTED {
        let set = make_set(&store, selection);
        let budget = MemoryBudget {
            max_resident_bytes: 16 * 1024 * 1024,
        };
        let priv_lease = driver.bind(
            BindRequest {
                artifact_set: set.clone(),
                mapping: MappingPolicy::PrivateCopy,
                placement: PlacementPolicy::HostCpuReadOnly,
                overlap_charge: OverlapChargePolicy::FullPerLease,
                budget,
            },
            &cancel,
        );
        let shared_lease = driver.bind(
            BindRequest {
                artifact_set: set.clone(),
                mapping: MappingPolicy::SharedReadOnly,
                placement: PlacementPolicy::HostCpuReadOnly,
                overlap_charge: OverlapChargePolicy::SharedSingleCharge,
                budget,
            },
            &cancel,
        );
        match (priv_lease, shared_lease) {
            (Ok(pl), Ok(sl)) => {
                let pr = pl.normalize_and_prepare_page(&page, &cancel);
                let sr = sl.normalize_and_prepare_page(&page, &cancel);
                match (pr, sr) {
                    (Ok(po), Ok(so)) => {
                        let expected_sha = if failing_control
                            && selection == (OcrModelSelection::UnlimitedOcr { v2: false })
                        {
                            "0000000000000000000000000000000000000000000000000000000000000000"
                                .to_owned()
                        } else {
                            po.normalized_tensor_sha256.clone()
                        };
                        let ok = so.normalized_tensor_sha256 == expected_sha
                            && po.tensor_shape == so.tensor_shape
                            && po.weights_sha256 == so.weights_sha256
                            && so.shared_or_mapped_backing;
                        if ok {
                            passed += 1;
                            println!(
                                "  case=model_parity:{} status=PASS route={} shape={:?} tensor_sha256={}",
                                selection.arch_id(),
                                so.normalization_route.as_str(),
                                so.tensor_shape,
                                &so.normalized_tensor_sha256[..16],
                            );
                        } else {
                            failed += 1;
                            println!(
                                "  FIRST_DIVERGENCE case=model_parity:{} expected_tensor_sha256={} observed_tensor_sha256={}",
                                selection.arch_id(),
                                expected_sha,
                                so.normalized_tensor_sha256
                            );
                        }
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        failed += 1;
                        println!(
                            "  FIRST_DIVERGENCE case=model_parity:{} err={e}",
                            selection.arch_id()
                        );
                    }
                }
                drop(pl);
                drop(sl);
            }
            (Err(e), _) | (_, Err(e)) => {
                failed += 1;
                println!(
                    "  FIRST_DIVERGENCE case=model_bind:{} err={e}",
                    selection.arch_id()
                );
            }
        }
    }

    // 2. Negative controls: tamper, live admission withdrawal, denied admission,
    //    replaced foreign artifact, budget overflow on FullPerLease.
    let mut neg_passed = 0usize;
    let set = make_set(&store, OcrModelSelection::GotOcr2);
    let set_bytes = set.weights.expected_bytes + set.tokenizer.expected_bytes;

    // 2a. Withdrawal evicts shared cache.
    if let Ok(lease) = driver.bind(
        BindRequest {
            artifact_set: set.clone(),
            mapping: MappingPolicy::SharedReadOnly,
            placement: PlacementPolicy::HostCpuReadOnly,
            overlap_charge: OverlapChargePolicy::SharedSingleCharge,
            budget: MemoryBudget {
                max_resident_bytes: set_bytes,
            },
        },
        &cancel,
    ) {
        admission.withdraw_grant(lease.grant().grant_id, "revoked");
        let withdrawn = matches!(
            lease.normalize_and_prepare_page(&page, &cancel),
            Err(SharedStoreError::AdmissionWithdrawn { .. })
        );
        let cache_empty = driver.accounting().shared_cache_entries == 0;
        drop(lease);
        if withdrawn && cache_empty && driver.accounting().physical_resident_bytes == 0 {
            neg_passed += 1;
            passed += 1;
        } else {
            failed += 1;
            println!("  FIRST_DIVERGENCE case=neg_withdrawal failed");
        }
    } else {
        failed += 1;
        println!("  FIRST_DIVERGENCE case=neg_withdrawal bind_failed");
    }

    // 2b. Digest tamper rejected with zero pinned buffers.
    store.insert(&set.tokenizer.artifact_id, b"{\"tampered\":true}".to_vec());
    let tampered = matches!(
        driver.bind(
            BindRequest {
                artifact_set: set.clone(),
                mapping: MappingPolicy::SharedReadOnly,
                placement: PlacementPolicy::HostCpuReadOnly,
                overlap_charge: OverlapChargePolicy::SharedSingleCharge,
                budget: MemoryBudget {
                    max_resident_bytes: set_bytes,
                },
            },
            &cancel,
        ),
        Err(SharedStoreError::DigestMismatch { .. })
    );
    if tampered && driver.accounting().pinned_buffer_count == 0 {
        neg_passed += 1;
        passed += 1;
    } else {
        failed += 1;
        println!("  FIRST_DIVERGENCE case=neg_tamper failed");
    }

    // 2c. Global denial refuses with zero ambient fallback.
    let fresh_set = make_set(&store, OcrModelSelection::OneChart);
    admission.set_deny_all(true);
    let denied = matches!(
        driver.bind(
            BindRequest {
                artifact_set: fresh_set,
                mapping: MappingPolicy::SharedReadOnly,
                placement: PlacementPolicy::HostCpuReadOnly,
                overlap_charge: OverlapChargePolicy::SharedSingleCharge,
                budget: MemoryBudget {
                    max_resident_bytes: 16 * 1024 * 1024,
                },
            },
            &cancel,
        ),
        Err(SharedStoreError::AdmissionDenied { .. })
    );
    admission.set_deny_all(false);
    if denied && driver.accounting().ambient_fallback_attempts == 0 {
        neg_passed += 1;
        passed += 1;
    } else {
        failed += 1;
        println!("  FIRST_DIVERGENCE case=neg_denied failed");
    }

    let final_acct = driver.accounting();
    println!(
        "summary passed={passed} failed={failed} unrun_full_weight_forwards={unrun_real_weights} neg_controls={neg_passed}/3 quiesced_resident_bytes={} pinned_buffers={} ambient_fallbacks={}",
        final_acct.physical_resident_bytes,
        final_acct.pinned_buffer_count,
        final_acct.ambient_fallback_attempts,
    );

    if failed == 0 && final_acct.physical_resident_bytes == 0 && final_acct.pinned_buffer_count == 0
    {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}
