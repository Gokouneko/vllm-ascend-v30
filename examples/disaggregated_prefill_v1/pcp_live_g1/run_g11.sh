#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# The existing PR #19884 installation supplies the proxy and pcp_shadow scripts.
set -euo pipefail

: "${MODEL:?Set MODEL to the local BF16 Qwen3-1.7B directory}"
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
out=${OUT:-/workspace/m0/pcp-results/g11-$(date +%Y%m%d-%H%M%S)}
args=(--model "$MODEL" --out "$out" --p-device "${P_DEVICE:-8}" --d-device "${D_DEVICE:-9}")
if [[ -n ${EXP:-} ]]; then
    args+=(--exp-dir "$EXP")
fi
if [[ -n ${HELPER_DEVICE:-} ]]; then
    args+=(--helper-device "$HELPER_DEVICE")
fi

printf 'G1.1 output directory: %s\n' "$out"
exec python3 "$here/launch_g11.py" "${args[@]}" "$@"
