#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

if (( $# > 3 || $# == 1 )); then
    echo "Usage: bash run_g51-review.sh [DEFAULT_ROOT PADDED_ROOT [NEW_JSON]]" >&2
    exit 2
fi
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
plain=${1:-/workspace/m0/pcp-results/g51-run1}
padded=${2:-/workspace/m0/pcp-results/g51-run1-pad}
output=${3:-pcp-live-g51-run1-review.json}
if [[ -e "$output" ]]; then
    echo "Output already exists. Choose a new path: $output" >&2
    exit 2
fi
exec python3 -BS "$here/review_g51.py" "$plain" "$padded" --out "$output"
