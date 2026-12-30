#!/usr/bin/env bash
# Full validation suite for ternary-engine. Writes logs under logs/.
set -u
cd "$(dirname "$0")/.."
mkdir -p logs

run() {
  local name="$1"; shift
  echo "== $name =="
  "$@" > "logs/$name.log" 2>&1
  echo "exit=$? -> logs/$name.log"
}

run fmt-check      cargo fmt --check
run clippy         cargo clippy --all-targets -- -D warnings
run test-debug     cargo test
run test-release   cargo test --release
run no-i128        grep -rnE '(^|[^!/:a-zA-Z0-9_])(i128|u128)([^0-9a-fA-F]|$)' src/ || true

echo "done. see logs/"
