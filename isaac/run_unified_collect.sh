#!/usr/bin/env bash
# Run the shared 4090 collector on the existing SRNew Isaac 5.0 runtime.
# Usage: bash isaac/run_unified_collect.sh [smoke|collect]
set -euo pipefail
checkout="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
platform="${SRNEW_ROOT:-$(dirname -- "$checkout")}"
mode="${1:-smoke}"
case "$mode" in smoke|collect) ;; *) echo "Use smoke or collect"; exit 2;; esac
unset PYTHONPATH LD_LIBRARY_PATH LD_PRELOAD
source "$platform/scripts/common.sh"
export PYTHONPATH="$ROOT/research/GOMP_SR5:$ROOT/hardware/sr5:$ROOT/research/sr5:$ROOT:$checkout/isaac:$PYTHONPATH"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1
export OPENSSL_CONF="$ROOT/envs/gomp/ssl/openssl.cnf"
stack="${RAL_GRASPNET_STACK:-/data/GraspPushFlicks}"
grasp_python="$stack/.conda/isaac-apfg/bin/python"
grasp_root="$stack/third_party/graspnet-baseline"
weights="$stack/assets/models/graspnet/checkpoint-rs.tar"
asset_root="$ROOT/GOMP/data/GOMP_USD"
work="$checkout/unified_4090"
mkdir -p "$work"
revision=dc3d2ad96f1fd8f30e1d951ef7cd81fba12caaba
code="$work/code_${revision:0:7}"
# The 3090 checkout already fetched the shared repository's objects.
# Export a pinned revision without cloning, merging, or changing local HEAD.
if ! git -C "$checkout" cat-file -e "$revision^{commit}" 2>/dev/null; then
    git -C "$checkout" fetch --no-tags https://github.com/LemonQC/tempresults.git main
fi
git -C "$checkout" cat-file -e "$revision^{commit}"
if [[ ! -f "$code/.exported_revision" ]] || [[ "$(cat "$code/.exported_revision")" != "$revision" ]]; then
    stage="$(mktemp -d "$work/.export_XXXXXX")"
    git -C "$checkout" archive --format=tar "$revision" RAL_Isaac/scripts RAL_Isaac/assets | tar -xf - -C "$stage"
    test -f "$stage/RAL_Isaac/scripts/ral_isaac_state_campaign.py"
    test -f "$stage/RAL_Isaac/assets/gomp_manifest.json"
    printf '%s\n' "$revision" > "$stage/.exported_revision"
    if [[ -e "$code" ]]; then
        echo "Incomplete code directory exists: $code. Move it aside and retry."
        exit 2
    fi
    mv "$stage" "$code"
fi
cd "$code/RAL_Isaac"
# Select only the URDF identified by the 3090 runtime hash report.
robot="${RAL_ROBOT_URDF:-}"
if [[ -z "$robot" ]]; then
    while IFS= read -r -d '' f; do
        if [[ "$(sha256sum "$f" | cut -d' ' -f1)" == 3844cc26d5a37536ea462279889a59fc79e9f5b921917c512a93ceed19fe75f8 ]]; then robot="$f"; break; fi
    done < <(find "$ROOT" /data/RAL/RAL_MuJoCo -name assembled_portable.urdf -type f -print0 2>/dev/null || true)
fi
[[ -f "$robot" ]] || { echo "Set RAL_ROBOT_URDF to the existing assembled_portable.urdf"; exit 2; }
[[ -x "$grasp_python" && -d "$asset_root" && -d "$grasp_root" && -f "$weights" ]] || { echo "Missing existing asset or GraspNet path"; exit 2; }
[[ "$(sha256sum "$weights" | cut -d' ' -f1)" == 60680087c61cba2b6791614fef1519071e294f6dcaf99b3f581bb95f7c51a868 ]] || { echo "GraspNet weight hash mismatch"; exit 2; }
echo "Isaac Python: $PYTHON"
echo "Robot: $robot"
echo "GOMP assets: $asset_root"
echo "GraspNet Python: $grasp_python"
"$PYTHON" -m compileall -q scripts/
if [[ "$mode" == smoke ]]; then
    objects=(gomp_seen_001 gomp_seen_002 gomp_seen_007 gomp_seen_049)
    rounds=6
    out="$work/datasets/compatibility_smoke"
else
    objects=(gomp_seen_001 gomp_seen_002 gomp_seen_006 gomp_seen_007
             gomp_seen_004 gomp_seen_005 gomp_seen_008 gomp_seen_009
             gomp_seen_000 gomp_seen_003 gomp_seen_010 gomp_seen_049
             gomp_seen_052 gomp_seen_057 gomp_seen_060 gomp_seen_063)
    rounds=60
    out="$work/datasets/state_bank_3090_v1"
    [[ -f "$work/datasets/compatibility_smoke/campaign_summary.json" ]] || { echo "Run smoke first"; exit 2; }
    "$PYTHON" -c 'import json,sys; x=json.load(open(sys.argv[1])); assert x["status"]=="COLLECTION_COMPLETE" and x["positive"]+x["hard"]>0, "Smoke has no verified labels; inspect results"' "$work/datasets/compatibility_smoke/campaign_summary.json"
fi
mkdir -p "$out"
"$PYTHON" scripts/ral_isaac_state_campaign.py \
    --manifest assets/gomp_manifest.json --contract assets/sr5_contract.json \
    --robot-urdf "$robot" --asset-root "$asset_root" \
    --graspnet-root "$grasp_root" --graspnet-checkpoint "$weights" --graspnet-python "$grasp_python" \
    --node-id rtx3090 --objects "${objects[@]}" --group-size 4 --replicas 2 --rounds "$rounds" \
    --seed "$([[ "$mode" == smoke ]] && echo 309072 || echo 309073)" \
    --drop-mode support --reverse-per-positive 0 --grasp-controller joint --robot-dynamics gomp \
    --graspnet-collision-thresh .01 --candidate-policy vertical --min-down 0 --top-k 10 \
    --archive-mode labeled --width 640 --height 480 --device cuda:0 --out "$out" \
    2>&1 | tee -a "$out/campaign.log"
