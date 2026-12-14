#!/usr/bin/env bash
# Matched physical direct vs short sweep discovery; not PPO, not evaluation.
set -euo pipefail
checkout="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
platform="${SRNEW_ROOT:-$(dirname -- "$checkout")}"
campaign="$(realpath "${1:?Pass the original Seen collection campaign}")"
shift
rounds=8
worlds=8
diagnostic=""
for arg in "$@"; do
    case "$arg" in
        --rounds=*) rounds="${arg#*=}" ;;
        --worlds=*) worlds="${arg#*=}" ;;
        --diagnostic=calibration|--diagnostic=recovery) diagnostic="${arg#*=}" ;;
        *) echo "Usage: bash isaac/run_ral_paired_probe.sh CAMPAIGN [--rounds=8] [--worlds=8|16] [--diagnostic=calibration|recovery]";exit 2 ;;
    esac
done
[[ "$rounds" =~ ^[1-9][0-9]?$ && "$worlds" =~ ^(8|16)$ ]] || exit 2
(( rounds<=16 )) || exit 2
[[ "$campaign" == "$checkout"/unified_4090/gomp_campaign/run_* && -f "$campaign/campaign_plan.json" ]] || { echo "Invalid source campaign";exit 2; }
unset PYTHONPATH LD_LIBRARY_PATH LD_PRELOAD
source "$platform/scripts/common.sh"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH="$checkout/isaac:${PYTHONPATH:-}"
export SRNEW_ROOT="$ROOT"
"$PYTHON" -m py_compile "$checkout/isaac/ral_paired_recovery_probe.py" "$checkout/isaac/ral_paired_probe_video.py"
unset RAL_RECOVERY_DIAGNOSTIC_MODE
if [[ -n "$diagnostic" ]]; then
    export RAL_RECOVERY_DIAGNOSTIC_MODE="$diagnostic"
    "$PYTHON" "$checkout/isaac/ral_prepare_recovery.py" "$campaign" --diagnostic "$diagnostic"
    bank="$campaign/recovery_${diagnostic}_bank.json"
else
    "$PYTHON" "$checkout/isaac/ral_prepare_recovery.py" "$campaign"
    bank="$campaign/recovery_training_bank.json"
fi
"$PYTHON" -m py_compile "$checkout/isaac/ral_recovery_calibration.py" "$checkout/isaac/ral_pregrasp_waypoints.py"
objects="$("$PYTHON" -c 'import json,sys; print(",".join(json.load(open(sys.argv[1]))["objects"]))' "$bank")"
echo "Matched probe | $worlds worlds | $rounds rounds | $objects"
bash "$checkout/isaac/run_seed_pilot.sh" --visual-pilot-v3 --worlds="$worlds" --rounds=5 \
    --objects="$objects" --seed=309273 --recovery-bank="$bank" --ppo-verify-worlds="$worlds" --probe-rounds="$rounds"
