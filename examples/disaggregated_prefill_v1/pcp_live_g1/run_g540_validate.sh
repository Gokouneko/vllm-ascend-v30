#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec python3 -Bu "$here/g540_night.py" \
    --out "/workspace/m0/pcp-results/g540-validate-$(date +%Y%m%d-%H%M%S)" \
    --devices 8,9,10,11 --p-device 14 "$@" --batch validate
