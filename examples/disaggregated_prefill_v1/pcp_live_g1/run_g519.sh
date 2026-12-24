#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
if (( $# > 2 )); then
    echo "Usage: bash run_g519.sh [G518_RUN_ROOT [NEW_JSON]]" >&2
    exit 2
fi
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=${1:-/workspace/m0/pcp-results/g518-run1}
output=${2:-pcp-live-g519-run1-review.json}
exec python3 -B "$here/review_g518.py" "$root" --out "$output"
