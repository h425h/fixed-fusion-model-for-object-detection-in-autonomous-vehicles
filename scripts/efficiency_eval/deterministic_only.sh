#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_common.sh
source "$SCRIPT_DIR/_common.sh"

GATE_CONFIG="${GATE_CONFIG:-}"

prepare_benchmark "gated"
run_benchmark \
  "gated" \
  "Deterministic gated fusion" \
  "${FUSION_CHECKPOINT:-}" \
  "$GATE_CONFIG"
