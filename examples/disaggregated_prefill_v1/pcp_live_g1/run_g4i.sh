#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

: "${MODEL:?Set MODEL to the local BF16 Qwen3-1.7B directory}"
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
out=${OUT:-/workspace/m0/pcp-results/g4i-$(date +%Y%m%d-%H%M%S)}
G4H_OUT=${G4H_OUT:-/workspace/m0/pcp-results/g4h-run1}
args=(--model "$MODEL" --p-device "${P_DEVICE:-8}" --d-device "${D_DEVICE:-9}" --helper-device "${HELPER_DEVICE:-10}")
if [[ -n ${EXP:-} ]]; then
    args+=(--exp-dir "$EXP")
fi

# Resolve the output override once for both the launcher and the offline comparison.
preview=0
while (( $# )); do
    case "$1" in
        --out) out=${2:?Missing --out path}; shift ;;
        --out=*) out=${1#--out=} ;;
        --dry-run|--help|-h) preview=1; args+=("$1") ;;
        *) args+=("$1") ;;
    esac
    shift
done
args+=(--out "$out")
printf 'G4I output directory: %s\n' "$out"
if (( preview )) || [[ -e "$out" || -L "$out" ]]; then
    # An existing directory is rejected by the launcher. Never compare its stale report.
    exec python3 "$here/launch_g4i.py" "${args[@]}"
fi

rc=0
python3 "$here/launch_g4i.py" "${args[@]}" || rc=$?
if (( rc > 1 )) || [[ ! -f "$out/report.json" || ! -f "$out/summary.json" ]]; then
    exit "$rc"
fi
if ! python3 -BS -c '
import json, sys
with open(sys.argv[1]) as f:
    result = json.load(f)
raise SystemExit(0 if result.get("status") in ("G4I_PASS", "G4I_REVIEW") and result.get("trials_completed") == 39 else 1)
' "$out/report.json"; then
    exit "$rc"
fi
if [[ ! -d "$G4H_OUT/C" || ! -f "$G4H_OUT/config.json" || ! -f "$G4H_OUT/summary.json" ]]; then
    printf 'Original G4H run unavailable at %s. Keep %s/summary.json and run g4i_compare.py later.\n' "$G4H_OUT" "$out" >&2
elif (set -C; python3 -BS "$here/g4i_compare.py" "$out" --g4h "$G4H_OUT" > "$out/comparison.json"); then
    printf 'G4I comparison: %s/comparison.json\n' "$out"
else
    printf 'G4I comparison failed. Keep %s/summary.json and check the G4H run directory.\n' "$out" >&2
fi
exit "$rc"
