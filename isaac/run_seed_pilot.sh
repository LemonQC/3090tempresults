#!/usr/bin/env bash
# Separate offline diagnostic. Does not change the original collector or train PPO.
set -euo pipefail
# Network/package installation is opt-in; never modify the existing CUDA env.
install_deps=0
preflight_only=0
executor_args=()
visual_pilot=0
visual_v2=0
visual_v3=0
worlds=8
rounds=9
requested_rounds=""
requested_objects=""
seed=309072
campaign_dir=""
recovery_bank=""
ppo_updates=10
ppo_horizon=120
ppo_verify_worlds=16
probe_rounds=0
candidate_policy=vertical
min_down=0
for arg in "$@"; do
    case "$arg" in
        --install-deps) install_deps=1 ;;
        --preflight-only) preflight_only=1 ;;
        --dls-v4) executor_args=(--ral-dls-v4) ;;
        --visual-pilot) visual_pilot=1; executor_args=(--ral-dls-v4); rounds=5; candidate_policy=score ;;
        --visual-pilot-v2) visual_pilot=1; visual_v2=1; rounds=5; candidate_policy=score ;;
        --visual-pilot-v3) visual_pilot=1; visual_v2=1; visual_v3=1; rounds=5; candidate_policy=vertical; min_down=.25 ;;
        --rounds=*) requested_rounds="${arg#*=}" ;;
        --worlds=*) worlds="${arg#*=}" ;;
        --objects=*) requested_objects="${arg#*=}" ;;
        --seed=*) seed="${arg#*=}" ;;
        --campaign-dir=*) campaign_dir="${arg#*=}" ;;
        --recovery-bank=*) recovery_bank="${arg#*=}" ;;
        --ppo-updates=*) ppo_updates="${arg#*=}" ;;
        --ppo-horizon=*) ppo_horizon="${arg#*=}" ;;
        --ppo-verify-worlds=*) ppo_verify_worlds="${arg#*=}" ;;
        --probe-rounds=*) probe_rounds="${arg#*=}" ;;
        *) echo "Usage: bash isaac/run_seed_pilot.sh [--install-deps] [--preflight-only] [--dls-v4] [--visual-pilot | --visual-pilot-v2 [--worlds=8|16] | --visual-pilot-v3 [--worlds=8|16] [--rounds=5..120]]"; exit 2 ;;
    esac
done
if [[ -n "$requested_rounds" ]]; then
    (( visual_v3 )) || { echo '--rounds requires --visual-pilot-v3'; exit 2; }
    [[ "$requested_rounds" =~ ^[0-9]{1,3}$ ]] || { echo 'Invalid rounds'; exit 2; }
    rounds=$((10#$requested_rounds))
    (( rounds>=5 && rounds<=120 )) || { echo 'V3 rounds must be 5..120'; exit 2; }
fi
if (( visual_v2 )); then
    if [[ -n "$recovery_bank" ]]; then
        [[ "$worlds" =~ ^(8|16|64|128|256|512)$ ]] || { echo "Unsupported PPO world count"; exit 2; }
    else
        [[ "$worlds" == 8 || "$worlds" == 16 ]] || { echo "v2 permits 8 or 16 worlds only"; exit 2; }
    fi
    executor_args=(--ral-dls-v4 --ral-visual-v2)
    if (( visual_v3 )); then executor_args+=(--ral-visual-v3); fi
elif [[ "$worlds" != 8 ]]; then
    echo '16-world diagnostic requires --visual-pilot-v2'; exit 2
fi
[[ "$seed" =~ ^[0-9]{1,9}$ ]] || { echo 'Invalid seed'; exit 2; }
if [[ -n "$requested_objects" || -n "$campaign_dir" ]]; then
    (( visual_v3 )) || { echo 'Official seen campaign requires V3'; exit 2; }
fi
objects=(gomp_seen_001 gomp_seen_002 gomp_seen_007 gomp_seen_049)
if [[ -n "$requested_objects" ]]; then
    [[ "$requested_objects" =~ ^gomp_seen_[0-9]{3}(,gomp_seen_[0-9]{3})*$ ]] || { echo 'Only official seen IDs permitted'; exit 2; }
    IFS=, read -ra objects <<< "$requested_objects"
    (( ${#objects[@]}<=worlds )) || { echo 'Too many distinct objects'; exit 2; }
fi
if [[ -n "$recovery_bank" ]]; then
    (( visual_v3 )) && [[ -z "$campaign_dir" ]] || { echo "Recovery requires isolated V3"; exit 2; }
    recovery_bank="$(realpath "$recovery_bank")"
    [[ -f "$recovery_bank" ]] || exit 2
    [[ "$ppo_updates" =~ ^[1-9][0-9]*$ && "$ppo_horizon" =~ ^[1-9][0-9]*$ ]] || exit 2
    (( ppo_updates<=1000 && ppo_horizon>=10 && ppo_horizon<=300 )) || exit 2
    [[ "$ppo_verify_worlds" =~ ^[1-9][0-9]*$ ]] && (( ppo_verify_worlds<=32 && ppo_verify_worlds<=worlds )) || exit 2
    (( ppo_verify_worlds>=${#objects[@]} )) || { echo "Need one native camera world per object"; exit 2; }
    executor_args+=(--ral-recovery-bank "$recovery_bank" --ral-ppo-updates "$ppo_updates" --ral-ppo-horizon "$ppo_horizon" --ral-ppo-verify-worlds "$ppo_verify_worlds")
fi
[[ "$probe_rounds" =~ ^[0-9]{1,2}$ ]] || exit 2
probe_rounds=$((10#$probe_rounds))
if [[ -n "${RAL_RECOVERY_DIAGNOSTIC_MODE:-}" ]] && (( ! probe_rounds )); then
    echo "Recovery diagnostic mode requires a paired probe; unset RAL_RECOVERY_DIAGNOSTIC_MODE before ordinary collection or PPO."
    exit 2
fi
if (( probe_rounds )); then
    [[ -n "$recovery_bank" && "$worlds" =~ ^(8|16)$ && "$ppo_verify_worlds" == "$worlds" ]] && (( probe_rounds<=16 )) || { echo 'Paired probe requires 8/16 native-camera worlds, 1..16 rounds and verified D bank'; exit 2; }
    executor_args+=(--ral-probe-rounds "$probe_rounds")
fi
checkout="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
platform="${SRNEW_ROOT:-$(dirname -- "$checkout")}"
revision=dc3d2ad96f1fd8f30e1d951ef7cd81fba12caaba
unset PYTHONPATH LD_LIBRARY_PATH LD_PRELOAD
source "$platform/scripts/common.sh"
export PYTHONPATH="$ROOT/research/GOMP_SR5:$ROOT/hardware/sr5:$ROOT/research/sr5:$ROOT:$checkout/isaac:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1
export OPENSSL_CONF="$ROOT/envs/gomp/ssl/openssl.cnf"
stack="${RAL_GRASPNET_STACK:-/data/GraspPushFlicks}"
grasp_python="${RAL_GRASPNET_PYTHON:-$stack/.conda/isaac-apfg/bin/python}"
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
if [[ -n "$recovery_bank" ]]; then work="$checkout/unified_4090/visual_ppo"; fi
if (( probe_rounds )); then work="$checkout/unified_4090/recovery_probe"; fi
if [[ -n "$campaign_dir" ]]; then
    work="$(realpath "$campaign_dir")"
    [[ "$work" == "$checkout"/unified_4090/gomp_campaign/run_* && -d "$work" ]] || { echo "Invalid campaign folder"; exit 2; }
fi
mkdir -p "$work"
run="$(mktemp -d "$work/run_$(date -u +%Y%m%dT%H%M%S)_XXXXXX")"
code="$run/code"
out="$run/dataset"
mkdir -p "$code" "$out"
if [[ -n "$recovery_bank" ]] && (( ! probe_rounds )); then
    "$PYTHON" - "$run" "$ppo_updates" <<'PY'
import sys
from ral_ppo_progress import progress
progress(sys.argv[1],phase="initializing",completed_updates=0,planned_updates=int(sys.argv[2]),environment_steps=0)
PY
fi
git -C "$checkout" archive --format=tar "$revision" RAL_Isaac/scripts RAL_Isaac/assets | tar -xf - -C "$code"
printf '%s\n' "$revision" > "$code/.exported_revision"
"$PYTHON" "$checkout/isaac/seed_pilot_overlay.py" "$code/RAL_Isaac/scripts"
if (( ${#executor_args[@]} )); then
    "$PYTHON" "$checkout/isaac/visual_pilot_overlay.py" "$code/RAL_Isaac/scripts"
fi
if (( visual_v2 )); then
    "$PYTHON" "$checkout/isaac/visual_v2_overlay.py" "$code/RAL_Isaac/scripts"
fi
if (( visual_v3 )); then
    "$PYTHON" "$checkout/isaac/visual_v3_overlay.py" "$code/RAL_Isaac/scripts"
fi
if [[ -n "$campaign_dir" || -n "$recovery_bank" ]]; then
    "$PYTHON" "$checkout/isaac/gomp_campaign_overlay.py" "$code/RAL_Isaac/scripts" \
        "$checkout/isaac/reports/vector_benchmark/run_20261211T151219_unx6S3/reference/depth_calibration.json"
fi
if [[ -n "$recovery_bank" ]]; then
    "$PYTHON" "$checkout/isaac/ral_ppo_overlay.py" "$code/RAL_Isaac/scripts"
fi
if (( visual_pilot )); then
    # The archived 512-world result qualifies basic control only; it does
    # not qualify this different vision-enabled URDF scene.
    proof="$checkout/isaac/reports/sr5_benchmark/run_20261211T130123_uWYvI4/worlds_512/summary.json"
    "$PYTHON" - "$proof" "$checkout" "$rounds" "$worlds" "$visual_v2" "$visual_v3" "$candidate_policy" "$min_down" <<'PY' > "$out/visual_integration_qualification.json"
import hashlib,json,sys
from pathlib import Path
p=Path(sys.argv[1]);root=Path(sys.argv[2]);s=json.loads(p.read_text())
assert s["status"]=="PASS" and s["worlds"]==512 and s["all_worlds_passed"]
assert not s["rendering"] and not s["action_trace_replay"] and not s["graspnet"]
files={k:hashlib.sha256((root/"isaac"/k).read_bytes()).hexdigest()
       for k in ("ral_dls_motion.py","ral_native_guard.py","seed_pilot_overlay.py","visual_pilot_overlay.py",
                 "ral_pregrasp_waypoints.py","visual_v2_overlay.py","visual_v3_overlay.py")}
print(json.dumps(dict(scope="basic_physics_only_vision_integration_unqualified",proof=str(p),
                      proof_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),planned_rounds=int(sys.argv[3]),
                      worlds=int(sys.argv[4]),visual_v2=bool(int(sys.argv[5])),visual_v3=bool(int(sys.argv[6])),
                      top_k=10,provider_budget=30,candidate_policy=sys.argv[7],min_down=float(sys.argv[8]),source_hashes=files),indent=2))
PY
fi
cd "$code/RAL_Isaac"
"$PYTHON" -m compileall -q scripts/
# The shared worker deliberately clears PYTHONPATH. Explicit dependency roots
# are passed through a separate variable and appended to its own sys.path.
deps="${RAL_GRASPNET_DEPS_DIR:-$checkout/unified_4090/graspnet_deps_v3}"
extras="${RAL_GRASPNET_EXTRA_PATHS:-}"
for d in "$stack/third_party/graspnetAPI" "$stack/third_party/graspnet-api" "$ROOT/research/graspnetAPI" "$ROOT/third_party/graspnetAPI" "$deps"; do
    if [[ -d "$d" ]]; then extras="${extras:+$extras:}$d"; fi
done
export RAL_GRASPNET_EXTRA_PATHS="$extras"
grasp_bin="$(dirname "$grasp_python")"
run_grasp_python() {
    env -u PYTHONPATH -u PYTHONHOME -u LD_PRELOAD -u LD_LIBRARY_PATH \
        PATH="$grasp_bin:$PATH" LD_LIBRARY_PATH="$(dirname "$grasp_bin")/lib" "$grasp_python" "$@"
}
cloud="${RAL_GRASPNET_PREFLIGHT_CLOUD:-}"
if [[ -z "$cloud" ]]; then
    cloud="$(find "$work" -type f -path '*/dataset/batches/*/clouds/env_*.npz' -print -quit)"
fi
preflight_args=(--scripts "$code/RAL_Isaac/scripts" --graspnet-root "$grasp_root" --graspnet-checkpoint "$weights")
if [[ -n "$cloud" ]]; then preflight_args+=(--cloud "$cloud"); fi
preflight() {
    run_grasp_python "$checkout/isaac/graspnet_preflight.py" "${preflight_args[@]}" 2>&1 | tee "$out/graspnet_preflight.log" | tee -a "$out/run.log"
}
preflight_failed() {
    printf '{"status":"GRASPNET_PREFLIGHT_FAILED","error":"See graspnet_preflight.log and run.log; Isaac was not started."}\n' > "$out/fatal.json"
    "$PYTHON" "$checkout/isaac/seed_pilot_audit.py" "$out" > "$run/seed_pilot_report.json"
    echo "Preflight failed. Report: $run/seed_pilot_report.json"
    exit 2
}
if ! preflight; then
    if [[ "$install_deps" != 1 ]]; then
        echo 'If native NMS or Open3D is missing, rerun with --install-deps (isolated target).'
        preflight_failed
    fi
    if ! grep -q 'ModuleNotFoundError' "$out/graspnet_preflight.log"; then
        echo 'Failure is not a missing Python module; do not install dependencies blindly.'
        preflight_failed
    fi
    if [[ -e "$deps" ]]; then
        echo "Dependency target already exists: $deps. Inspect the error or specify a new RAL_GRASPNET_DEPS_DIR."
        preflight_failed
    fi
    mkdir -p "$(dirname "$deps")"
    stage="$(mktemp -d "$(dirname "$deps")/.graspnet_install_XXXXXX")"
    constraints="$run/graspnet_constraints.txt"
    # Do not install graspnetAPI: PyPI 1.2.11 pins NumPy 1.20.3, whereas
    # this verified CUDA environment uses NumPy 1.26.4. Its inference-facing
    # container is replaced by our adapter; native NMS and baseline collision
    # filtering are still mandatory.
    run_grasp_python -c 'from importlib.metadata import version; print("\n".join(p+"=="+version(p) for p in ("numpy","scipy","torch")))' > "$constraints"
    saved_extras="$RAL_GRASPNET_EXTRA_PATHS"
    export RAL_GRASPNET_EXTRA_PATHS="${saved_extras:+$saved_extras:}$stage"
    module_check() {
        run_grasp_python -c 'import importlib,os,sys; sys.path.extend(p for p in os.environ.get("RAL_GRASPNET_EXTRA_PATHS","").split(os.pathsep) if p); m=importlib.import_module(sys.argv[1]); print(m.__file__)' "$1"
    }
    if ! module_check grasp_nms; then
        # Compile the official extension without resolving the obsolete full API.
        # PIP_CONSTRAINT also constrains NumPy in older pip build isolation.
        if ! PIP_CONSTRAINT="$constraints" PIP_BUILD_CONSTRAINT="$constraints" run_grasp_python -m pip install --disable-pip-version-check --no-deps --target "$stage" --constraint "$constraints" 'grasp-nms==1.0.2' 2>&1 | tee -a "$out/graspnet_install.log" | tee -a "$out/run.log"; then
            echo "Native NMS install failed; staging left at $stage."
            preflight_failed
        fi
    fi
    if ! module_check open3d; then
        # Baseline collision detection uses only CPU geometry.PointCloud voxel
        # downsampling; the official CPU-only wheel provides the same API.
        # Linux cp310: 99.6 MB instead of the 447.7 MB CUDA wheel.
        if ! run_grasp_python -m pip install --disable-pip-version-check --progress-bar on --timeout 60 --retries 3 --target "$stage" --constraint "$constraints" 'open3d-cpu==0.19.0' 2>&1 | tee -a "$out/graspnet_install.log" | tee -a "$out/run.log"; then
            echo "Open3D install failed; staging left at $stage."
            preflight_failed
        fi
    fi
    # Test the staging directory before publishing the dependency set.
    preflight || preflight_failed
    mv "$stage" "$deps"
    export RAL_GRASPNET_EXTRA_PATHS="${saved_extras:+$saved_extras:}$deps"
    preflight || preflight_failed
fi
if [[ "$preflight_only" == 1 ]]; then
    echo "GraspNet preflight PASS. Logs: $out"
    exit 0
fi
 # 3 geometry-guided rounds, then 3 random + 3 parent-based perturbation rounds.
# No resume for this pilot; each invocation creates an independent new run.
echo "Seed pilot dataset: $out"
monitor_pid=""
cleanup_monitor() {
    if [[ -n "$monitor_pid" ]]; then
        kill "$monitor_pid" 2>/dev/null || true
        wait "$monitor_pid" 2>/dev/null || true
        monitor_pid=""
    fi
}
trap cleanup_monitor EXIT
if (( visual_v2 )) && command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits -lms 500 > "$out/gpu_utilization.csv" 2>"$out/gpu_monitor_error.txt" &
    monitor_pid=$!
fi
set +e
"$PYTHON" scripts/ral_isaac_state_collect.py \
  --manifest assets/gomp_manifest.json --contract assets/sr5_contract.json \
  --robot-urdf "$robot" --asset-root "$asset_root" \
  --graspnet-root "$grasp_root" --graspnet-checkpoint "$weights" --graspnet-python "$grasp_python" \
  --objects "${objects[@]}" --num-envs "$worlds" --rounds "$rounds" --seed "$seed" \
  --seed-guided-pilot "${executor_args[@]}" --drop-mode support --reverse-per-positive 0 \
  --grasp-controller joint --robot-dynamics gomp --graspnet-collision-thresh .01 \
  --candidate-policy "$candidate_policy" --min-down "$min_down" --top-k 10 --archive-mode labeled \
  --width 640 --height 480 --headless --enable_cameras --device cuda:0 --out "$out" --exit-on-complete \
  2>&1 | tee -a "$out/run.log"
rc=${PIPESTATUS[0]}
set -e
cleanup_monitor
if (( probe_rounds )); then
    echo "Paired recovery probe run: $run"
    if (( rc != 0 )); then exit "$rc";fi
    "$PYTHON" - "$out/summary.json" "${RAL_RECOVERY_DIAGNOSTIC_MODE:-}" <<'PY'
import sys,json
from pathlib import Path
p=Path(sys.argv[1])
s=json.loads(p.read_text()) if p.is_file() else {}
expected="GRASP_CALIBRATION_COMPLETE" if sys.argv[2]=="calibration" else "PAIRED_PROBE_COMPLETE"
if s.get("status")!=expected:raise SystemExit("Missing explicit probe completion verdict: "+str(p))
PY
    exit 0
fi
if [[ -n "$recovery_bank" ]]; then
    "$PYTHON" - "$run" "$rc" <<'PY'
import sys,json
from pathlib import Path
from ral_ppo_progress import progress
root=Path(sys.argv[1])
p=root/"training_progress.json"
s=json.loads(p.read_text())
if int(sys.argv[2])!=0 or s["phase"]!="complete":
    progress(root,phase="failed",completed_updates=s["completed_updates"],planned_updates=s["planned_updates"],environment_steps=s["environment_steps"])
PY
    echo "Visual PPO run: $run"
    exit "$rc"
fi
"$PYTHON" "$checkout/isaac/seed_pilot_audit.py" "$out" > "$run/seed_pilot_report.json"
echo "Report: $run/seed_pilot_report.json"
exit "$rc"
