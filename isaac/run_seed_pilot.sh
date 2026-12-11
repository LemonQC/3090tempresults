#!/usr/bin/env bash
# Separate offline diagnostic. Does not change the original collector or train PPO.
set -euo pipefail
checkout="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
platform="${SRNEW_ROOT:-$(dirname -- "$checkout")}"
revision=dc3d2ad96f1fd8f30e1d951ef7cd81fba12caaba
unset PYTHONPATH LD_LIBRARY_PATH LD_PRELOAD
source "$platform/scripts/common.sh"
export PYTHONPATH="$ROOT/research/GOMP_SR5:$ROOT/hardware/sr5:$ROOT/research/sr5:$ROOT:$checkout/isaac:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1
export OPENSSL_CONF="$ROOT/envs/gomp/ssl/openssl.cnf"
stack="${RAL_GRASPNET_STACK:-/data/GraspPushFlicks}"
grasp_python="$stack/.conda/isaac-apfg/bin/python"
grasp_root="$stack/third_party/graspnet-baseline"
weights="$stack/assets/models/graspnet/checkpoint-rs.tar"
asset_root="$ROOT/GOMP/data/GOMP_USD"
robot="${RAL_ROBOT_URDF:-}"
robot_sha=3844cc26d5a37536ea462279889a59fc79e9f5b921917c512a93ceed19fe75f8
if [[ -z "$robot" ]]; then
    while IFS= read -r -d '' f; do
        if [[ "$(sha256sum "$f" | cut -d' ' -f1)" == "$robot_sha" ]]; then robot="$f"; break; fi
    done < <(find "$ROOT" /data/RAL/RAL_MuJoCo -name assembled_portable.urdf -type f -print0 2>/dev/null || true)
fi
[[ -f "$robot" ]] || { echo 'Set RAL_ROBOT_URDF to the known SR5 URDF'; exit 2; }
[[ "$(sha256sum "$robot" | cut -d' ' -f1)" == "$robot_sha" ]] || { echo 'Unexpected URDF hash'; exit 2; }
[[ -x "$grasp_python" && -d "$asset_root" && -d "$grasp_root" && -f "$weights" ]] || { echo 'Missing existing GraspNet/GOMP asset paths'; exit 2; }
[[ "$(sha256sum "$weights" | cut -d' ' -f1)" == 60680087c61cba2b6791614fef1519071e294f6dcaf99b3f581bb95f7c51a868 ]] || { echo 'GraspNet weight hash mismatch'; exit 2; }
if ! git -C "$checkout" cat-file -e "$revision^{commit}" 2>/dev/null; then
    git -C "$checkout" fetch --no-tags https://github.com/LemonQC/tempresults.git main
fi
git -C "$checkout" cat-file -e "$revision^{commit}"
work="$checkout/unified_4090/seed_pilot"
mkdir -p "$work"
run="$(mktemp -d "$work/run_$(date -u +%Y%m%dT%H%M%S)_XXXXXX")"
code="$run/code"
out="$run/dataset"
mkdir -p "$code" "$out"
git -C "$checkout" archive --format=tar "$revision" RAL_Isaac/scripts RAL_Isaac/assets | tar -xf - -C "$code"
printf '%s\n' "$revision" > "$code/.exported_revision"
"$PYTHON" "$checkout/isaac/seed_pilot_overlay.py" "$code/RAL_Isaac/scripts"
cd "$code/RAL_Isaac"
"$PYTHON" -m compileall -q scripts/
objects=(gomp_seen_001 gomp_seen_002 gomp_seen_007 gomp_seen_049)
# 3 geometry-guided rounds, then 3 random + 3 parent-based perturbation rounds.
# No resume for this pilot; each invocation creates an independent new run.
echo "Seed pilot dataset: $out"
set +e
"$PYTHON" scripts/ral_isaac_state_collect.py \
  --manifest assets/gomp_manifest.json --contract assets/sr5_contract.json \
  --robot-urdf "$robot" --asset-root "$asset_root" \
  --graspnet-root "$grasp_root" --graspnet-checkpoint "$weights" --graspnet-python "$grasp_python" \
  --objects "${objects[@]}" --num-envs 8 --rounds 9 --seed 309072 \
  --seed-guided-pilot --drop-mode support --reverse-per-positive 0 \
  --grasp-controller joint --robot-dynamics gomp --graspnet-collision-thresh .01 \
  --candidate-policy vertical --min-down 0 --top-k 10 --archive-mode labeled \
  --width 640 --height 480 --headless --enable_cameras --device cuda:0 --out "$out" --exit-on-complete \
  2>&1 | tee "$out/run.log"
rc=${PIPESTATUS[0]}
set -e
"$PYTHON" "$checkout/isaac/seed_pilot_audit.py" "$out" > "$run/seed_pilot_report.json"
echo "Report: $run/seed_pilot_report.json"
exit "$rc"
