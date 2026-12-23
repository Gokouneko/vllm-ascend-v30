#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

if (( $# > 2 )); then
    echo "Usage: bash run_g58-review.sh [G58_ROOT [NEW_JSON]]" >&2
    exit 2
fi
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=${1:-/workspace/m0/pcp-results/g58-run1}
out=${2:-pcp-live-g58-run1-review.json}
exec python3 -B "$here/review_g58.py" "$root" --out "$out"
