#!/usr/bin/env bash
# Regenerate the golden vector files under golden/.
set -euo pipefail
cd "$(dirname "$0")/.."
cargo run --release --example gen_golden
