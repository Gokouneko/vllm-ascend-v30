#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

if (( $# > 2 )); then
    echo "Usage: bash run_g59-review.sh [G59_ROOT [NEW_JSON]]" >&2
    exit 2
fi
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=${1:-/workspace/m0/pcp-results/g59-run1}
out=${2:-pcp-live-g59-run1-review.json}
exec python3 -B "$here/review_g59.py" "$root" --out "$out"
