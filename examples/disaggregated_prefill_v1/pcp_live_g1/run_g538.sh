#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
: "${MODEL:?Set MODEL to the local unquantized Qwen3-30B-A3B BF16 directory}"
if [[ "${1:-}" == "--check-model" ]]; then
    exec python3 -B "$here/g535_model.py" "$MODEL" --max-model-len 16640
fi
export OUT="${OUT:-/workspace/m0/pcp-results/g538-$(date +%Y%m%d-%H%M%S)}"
exec bash "$here/run_g536.sh" "$@" --low-memory --g538-sweep
