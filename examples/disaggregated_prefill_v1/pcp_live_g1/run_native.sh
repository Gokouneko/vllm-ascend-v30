#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
out=${OUT:-/workspace/m0/pcp-results/native-$(date +%Y%m%d-%H%M%S)}
printf 'Native PCP output directory: %s\n' "$out"
exec python3 "$here/launch_native.py" --model "${MODEL:-/models/Qwen3-1.7B}" --out "$out" \
    --devices "${P_DEVICE:-8}" "${D_DEVICE:-9}" "$@"
