#!/usr/bin/env bash
set -euo pipefail

# FrankenOS UCR-18 reproducible end-to-end verification script.
# Exercises focused unit/integration tests, the public-interface consumer
# example, and its intentional --failing-control negative control.

echo "=== 1. Focused UCR-18 acceptance suite (library profile, no ambient CLI/network) ==="
cargo test --locked --no-default-features --features library --test ucr18_shared_model_store

echo "=== 2. Public-interface consumer report (expected PASS) ==="
cargo run --locked --no-default-features --features library --example ucr18_shared_store_consumer

echo "=== 3. Intentional failing control (expected exit 1 + FIRST_DIVERGENCE) ==="
set +e
neg_out="$(cargo run --locked --no-default-features --features library --example ucr18_shared_store_consumer -- --failing-control 2>&1)"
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

echo "UCR18_E2E_ALL_PASS"
