#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_common.sh
source "$SCRIPT_DIR/_common.sh"

GATE_CONFIG="${GATE_CONFIG:-}"

# Gated mode needs both sensor inputs, so this validates the complete dataset.
prepare_benchmark "gated"
[[ -z "$GATE_CONFIG" ]] || \
  require_file "$GATE_CONFIG" "deterministic gate configuration"
[[ -z "${RGB_CHECKPOINT:-}" ]] || \
  require_file "$RGB_CHECKPOINT" "RGB-only checkpoint"
[[ -z "${EVENT_CHECKPOINT:-}" ]] || \
  require_file "$EVENT_CHECKPOINT" "Event-only checkpoint"
[[ -z "${FUSION_CHECKPOINT:-}" ]] || \
  require_file "$FUSION_CHECKPOINT" "fusion checkpoint"

run_benchmark "rgb" "RGB-only" "${RGB_CHECKPOINT:-}"
run_benchmark "event" "Event-only" "${EVENT_CHECKPOINT:-}"
run_benchmark "fusion" "Fixed fusion" "${FUSION_CHECKPOINT:-}"
run_benchmark \
  "gated" \
  "Deterministic gated fusion" \
  "${FUSION_CHECKPOINT:-}" \
  "$GATE_CONFIG"

printf 'All efficiency benchmarks completed. Summary: %s\n' "$OUTPUT"
