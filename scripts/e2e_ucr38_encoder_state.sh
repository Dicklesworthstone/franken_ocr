#!/usr/bin/env bash
set -euo pipefail

# FrankenOS UCR-38 reproducible end-to-end verification script.
# Exercises:
# 1. Existing production batched-vs-isolated vision encoder parity unit tests.
# 2. Focused UCR-38 immutable encoder-state acceptance tests (library profile).
# 3. Public-interface consumer report (expected PASS).
# 4. Intentional --failing-control negative control (expected exit 1 + FIRST_DIVERGENCE).

echo "=== 1. Existing production encoder batched-vs-isolated parity tests ==="
cargo test --locked --no-default-features --features library --lib -- \
  batched_sam_equals_per_view_byte_for_byte \
  batched_clip_equals_per_view_byte_for_byte \
  batched_frames_match_sequential_byte_for_byte

echo "=== 2. Focused UCR-38 immutable encoder-state acceptance suite ==="
cargo test --locked --no-default-features --features library --test ucr38_immutable_encoder_state

echo "=== 3. Public-interface consumer report (expected PASS) ==="
cargo run --locked --no-default-features --features library --example ucr38_encoder_state_consumer

echo "=== 4. Intentional failing control (expected exit 1 + FIRST_DIVERGENCE) ==="
set +e
neg_out="$(cargo run --locked --no-default-features --features library --example ucr38_encoder_state_consumer -- --failing-control 2>&1)"
neg_rc=$?
set -e
printf '%s\n' "$neg_out"
if [ "$neg_rc" -eq 0 ]; then
  echo "ERROR: --failing-control unexpectedly exited 0" >&2
  exit 1
fi
if ! printf '%s\n' "$neg_out" | grep -q 'FIRST_DIVERGENCE'; then
  echo "ERROR: --failing-control did not emit FIRST_DIVERGENCE" >&2
  exit 1
fi

echo "UCR38_E2E_ALL_PASS"
