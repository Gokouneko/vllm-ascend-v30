#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
: "${MODEL:?Set MODEL to the local unquantized Qwen3-30B-A3B BF16 directory}"
if [[ "${1:-}" == "--check-model" ]]; then
    exec python3 -B "$here/g535_model.py" "$MODEL"
fi
out=${OUT:-/workspace/m0/pcp-results/g541-$(date +%Y%m%d-%H%M%S)}
args=(--model "$MODEL" --out "$out" --p-device "${P_DEVICE:-14}")
if [[ -n ${EXP:-} ]]; then
    args+=(--exp-dir "$EXP")
fi
exec python3 -B "$here/launch_g541.py" "${args[@]}" "$@"
