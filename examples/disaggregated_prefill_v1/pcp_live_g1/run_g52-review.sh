#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

if (( $# > 3 || $# == 1 )); then
    echo "Usage: bash run_g52-review.sh [EIGHT_D_ROOT FOUR_D_ROOT [NEW_JSON]]" >&2
    exit 2
fi
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
eight=${1:-/workspace/m0/pcp-results/g52-8d-run1}
four=${2:-/workspace/m0/pcp-results/g52-4d-run1}
output=${3:-pcp-live-g52-run1-review.json}
if [[ -e "$output" ]]; then
    echo "Output already exists. Choose a new path: $output" >&2
    exit 2
fi
exec python3 -BS "$here/review_g52.py" "$eight" "$four" --out "$output"
