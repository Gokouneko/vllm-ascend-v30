#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

if (( $# > 2 )); then
    echo "Usage: bash run_g55-review.sh [G55_ROOT [NEW_JSON]]" >&2
    exit 2
fi
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=${1:-/workspace/m0/pcp-results/g55-triton-run1}
out=${2:-pcp-live-g55-triton-run1-review.json}
if [[ -e "$out" ]]; then
    echo "Output already exists. Choose a new path: $out" >&2
    exit 2
fi
exec python3 -B "$here/review_g55.py" "$root" --out "$out"
