#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export OUT="${OUT:-/workspace/m0/pcp-results/g540-$(date +%Y%m%d-%H%M%S)}"
exec bash "$here/run_g536.sh" "$@" --low-memory --g538-sweep --g540-load
