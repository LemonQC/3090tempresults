#!/usr/bin/env bash
# Reuse the completed seen campaign, fit provisional PointNet and begin real PPO.
set -euo pipefail
checkout="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
platform="${SRNEW_ROOT:-$(dirname -- "$checkout")}"
campaign="${1:?Pass the completed campaign directory as first argument}"
shift
updates=10
horizon=120
for arg in "$@"; do
    case "$arg" in
        --updates=*) updates="${arg#*=}" ;;
        --horizon=*) horizon="${arg#*=}" ;;
        *) echo "Usage: bash isaac/run_ral_live_ppo.sh CAMPAIGN [--updates=10] [--horizon=120]";exit 2 ;;
    esac
done
[[ "$updates" =~ ^[1-9][0-9]*$ && "$horizon" =~ ^[1-9][0-9]*$ ]] || exit 2
(( updates<=1000 && horizon>=10 && horizon<=300 )) || exit 2
campaign="$(realpath "$campaign")"
[[ "$campaign" == "$checkout"/unified_4090/gomp_campaign/run_* && -f "$campaign/campaign_plan.json" ]] || { echo 'Invalid campaign';exit 2; }
unset PYTHONPATH LD_LIBRARY_PATH LD_PRELOAD
source "$platform/scripts/common.sh"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH="$checkout/isaac:${PYTHONPATH:-}"
export SRNEW_ROOT="$ROOT"
"$PYTHON" "$checkout/isaac/ral_live_visual_ppo.py"
"$PYTHON" "$checkout/isaac/ral_prepare_recovery.py" "$campaign" --fit
bank="$campaign/recovery_training_bank.json"
objects="$("$PYTHON" -c 'import json,sys; print(",".join(json.load(open(sys.argv[1]))["objects"]))' "$bank")"
echo "Launching genuine visual PPO: $objects"
bash "$checkout/isaac/run_seed_pilot.sh" --visual-pilot-v3 --worlds=8 --rounds=5 \
    --objects="$objects" --seed=309173 --recovery-bank="$bank" --ppo-updates="$updates" --ppo-horizon="$horizon"
