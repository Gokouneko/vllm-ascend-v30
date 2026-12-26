#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
out="${OUT:-/workspace/m0/pcp-results/g529-$(date +%Y%m%d-%H%M%S)}"
exec python3 -B "$here/review_g529.py" --out "$out" "$@"
