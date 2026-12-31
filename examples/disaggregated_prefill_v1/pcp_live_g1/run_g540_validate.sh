#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# Always default to one point. Never infer permission for the full matrix from the host clock.
batch=quick
if [[ "${1:-}" == "--3072" ]]; then
    batch=quick3072
    shift
elif [[ "${1:-}" == "--8192" ]]; then
    batch=quick8192
    shift
elif [[ "${1:-}" == "--8192-8" ]]; then
    batch=quick8192-8
    shift
elif [[ "${1:-}" == "--8192-32" ]]; then
    batch=quick8192-32
    shift
elif [[ "${1:-}" == "--full" ]]; then
    batch=validate
    shift
fi
exec python3 -Bu "$here/g540_night.py" \
    --out "/workspace/m0/pcp-results/g540-$batch-$(date +%Y%m%d-%H%M%S)" \
    --devices 8,9,10,11 --p-device 14 "$@" --batch "$batch"
