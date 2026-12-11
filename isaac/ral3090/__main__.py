"""Execute RAL stages using the already installed SRNew runtime."""
import argparse
import json
import os
from pathlib import Path
import sys
import traceback

from srnew.io import atomic_json

ROOT=Path(os.environ["RAL_CHECKOUT"])
PLATFORM=Path(os.environ["SRNEW_ROOT"])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("manifest","pilot","collect","recover","shape-audit","gpu-audit",
                                    "gpu-qualification","gpu-collect","gpu-seed","gpu-reverse","gpu-pair","gpu-visual"))
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--observation",choices=("cad","rgbd","wrist"),default="cad")
    p.add_argument("--physics",choices=("cpu","cuda:0"),default="cpu")
    p.add_argument("--paired-only",action="store_true")
    p.add_argument("--multi-view",action="store_true")
    p.add_argument("--repeats",type=int,default=1)
    p.add_argument("--worlds",type=int,default=128)
    p.add_argument("--visual-reference",action="store_true")
    p.add_argument("--visual-calibration",type=Path)
    p.add_argument("--visual-asset",default="gomp_seen_007")
    p.add_argument("--visual-steps",type=int,default=40)
    p.add_argument("--visual-width",type=int,default=160)
    p.add_argument("--visual-height",type=int,default=120)
    p.add_argument("--render-chunk",type=int,default=16)
    p.add_argument("--tune-render-chunk",action="store_true",help="Benchmark valid visual chunks up to --render-chunk on the same scene")
    p.add_argument("--fast-render",action="store_true",help="Qualify and use cached static visual geometry; optionally simplify only moving robot visual meshes")
    p.add_argument("--focus-sampling",action="store_true",help="Audit sensor-only tabletop-focused point sampling")
    p.add_argument("--raster-backend",choices=("cuda","gl"),default="cuda")
    p.add_argument("--dls-mode",choices=("substep","control"),default="substep")
    p.add_argument("--closed-loop",action="store_true",help="Use new live Cartesian DLS rather than a saved action trace in gpu-audit")
    p.add_argument("--source-slot",type=int,default=0)
    p.add_argument("--min-success-rate",type=float,default=.95)
    p.add_argument("--source",action="append",default=[],type=Path)
    p.add_argument("--reverse-rounds",type=int,default=1)
    p.add_argument("--reverse-offset",type=int,default=0)
    p.add_argument("--random-rounds",type=int,default=1)
    p.add_argument("--bank",type=Path)
    p.add_argument("--bank-feed",type=Path)
    p.add_argument("--qualification",type=Path)
    p.add_argument("--updates",type=int,default=2)
    p.add_argument("--horizon",type=int,default=24)
    p.add_argument("--objective",choices=("isaac_pilot","mujoco_orientation"),default="isaac_pilot")
    p.add_argument("--methods",choices=("geometry","random","ppo","ppo_standard"),nargs="+",default=["geometry","random","ppo"])
    p.add_argument("--resume",type=Path)
    p.add_argument("--initialize-from",type=Path,help="Initialize a new PPO run from policy weights with a fresh optimizer.")
    p.add_argument("--extra-list",type=Path)
    p.add_argument("--manifest",type=Path)
    p.add_argument("--settings",type=Path,default=ROOT/"isaac/config/pilot_3090.json")
    a=p.parse_args()
    if (a.closed_loop or a.source_slot!=0) and a.stage!="gpu-audit":
        p.error("Closed-loop and source-slot apply to gpu-audit only")
    if a.source_slot<0 or not 0<a.min_success_rate<=1:
        p.error("Invalid source slot or success-rate gate")
    if a.stage=="pilot" and a.repeats<1:
        p.error("pilot requires at least one repeat")
    if a.multi_view and a.observation=="wrist":
        p.error("wrist-only inference cannot use external camera candidates")
    if a.stage=="collect" and (not a.source or min(a.reverse_rounds,a.random_rounds,a.reverse_offset)<0
                               or a.reverse_rounds+a.random_rounds<1):
        p.error("collect requires a physical source and at least one valid round")
    if a.stage=="recover" and (not a.bank or a.horizon<2 or a.updates<1):
        p.error("recover requires a physical bank, horizon >=2 and updates >=1")
    if a.paired_only and (a.stage!="recover" or a.methods!=["ppo"]):
        p.error("paired-only expects a PPO recovery run")
    if a.physics=="cuda:0" and (a.stage!="recover" or not a.qualification):
        p.error("CUDA recovery requires the same native grasp qualification used to collect its bank")
    if a.resume and (a.stage!="recover" or a.methods not in (["ppo"],["ppo_standard"])):
        p.error("resume requires recover with exactly one PPO method")
    if a.initialize_from and (a.resume or a.stage!="recover" or a.methods not in (["ppo"],["ppo_standard"])):
        p.error("initialize-from requires a new recovery run with exactly one PPO method")
    if a.bank_feed and (a.stage!="recover" or a.methods!=["ppo"]):
        p.error("a live physical bank is supported only for RAL PPO recovery")
    if a.stage=="shape-audit" and not a.manifest:
        p.error("shape-audit requires --manifest with the frozen asset list")
    if a.stage=="gpu-visual":
        if not 1<=a.worlds<=2048 or not 1<=a.visual_steps<=1000 or not 1<=a.render_chunk<=256:
            p.error("gpu-visual requires 1..2048 worlds, 1..1000 control steps and 1..256 render chunk")
        if not 32<=a.visual_width<=640 or not 32<=a.visual_height<=480 or a.visual_width*3!=a.visual_height*4:
            p.error("gpu-visual requires a 4:3 policy resolution in supported bounds")
        if a.visual_reference and (a.worlds>8 or a.visual_calibration):
            p.error("Native-camera reference requires at most 8 worlds and no imported calibration")
        if not a.visual_reference and not a.visual_calibration:
            p.error("Scale run requires the passed reference calibration")
    if a.stage=="gpu-audit":
        if min(a.worlds,a.repeats)<1 or a.worlds>512:
            p.error("gpu-audit requires 1..512 worlds and positive repeat count")
        if len(a.source)>1 or (not a.closed_loop and len(a.source)!=1):
            p.error("Trace replay requires one verified episode; closed-loop can use a procedural fixture")
        if not a.source and a.source_slot!=0:
            p.error("Source-free calibration fixture has no recorded source slot")
    if a.stage=="gpu-qualification" and len(a.source)!=1:
        p.error("gpu-qualification requires one verified CPU direct episode directory")
    if a.stage=="gpu-collect" and (not a.qualification or len(a.source)>1 or a.worlds<1 or
                                   min(a.random_rounds,a.reverse_rounds)<0 or a.random_rounds+a.reverse_rounds<1):
        p.error("gpu-collect requires a passed qualification and at least one batch")
    if a.stage in ("gpu-seed","gpu-reverse","gpu-pair") and (not a.qualification or len(a.source)!=1):
        p.error(f"{a.stage} requires a passed qualification and one physically verified bank")
    out=a.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    from scripts.ral_isaac_manifest import build
    manifest=build(PLATFORM/"GOMP/data/GOMP_USD",a.extra_list)
    assert not manifest["missing"]
    atomic_json(out/"ASSET_MANIFEST.json",manifest)
    if a.stage=="manifest":
        print(manifest["counts"],flush=True)
        return
    from isaaclab.app import AppLauncher
    app=AppLauncher(headless=True,device="cuda:0" if a.stage.startswith("gpu-") else a.physics,
                    enable_cameras=a.visual_reference if a.stage=="gpu-visual" else a.stage not in ("shape-audit","gpu-audit"),
                    kit_args=os.environ["SRNEW_KIT_ARGS"]).app
    status=1
    try:
        settings=json.loads(a.settings.read_text())
        if a.stage=="pilot":
            from .pilot import run
            run(settings,manifest,out,a.observation,a.repeats,a.multi_view)
        elif a.stage=="collect":
            from .bank import collect
            collect(settings,manifest,out,a.source,a.reverse_rounds,a.random_rounds,a.reverse_offset)
        elif a.stage=="recover":
            from .recovery import recover
            if a.physics=="cuda:0" and (json.loads(a.qualification.read_text()).get("status")!="PASS" or
                    json.loads(a.bank.read_text()).get("physics")!="cuda:0"):
                raise ValueError("CUDA recovery requires physically verified CUDA start states")
            recover(settings,manifest,out,a.bank.resolve(),a.updates,a.horizon,a.methods,a.resume,a.objective,
                    a.bank_feed.resolve() if a.bank_feed else None,a.physics,a.paired_only,
                    initialize_from=a.initialize_from.resolve() if a.initialize_from else None)
        elif a.stage=="shape-audit":
            from .audit_shapes import run
            run(a.manifest.resolve(),out/"CROSS_SPLIT_GEOMETRY.json")
        elif a.stage=="gpu-visual":
            from .gpu_visual_benchmark import run
            run(manifest,out,a.worlds,a.visual_steps,a.visual_asset,a.visual_calibration,a.visual_reference,
                width=a.visual_width,height=a.visual_height,chunk_worlds=a.render_chunk,backend=a.raster_backend,tune_chunks=a.tune_render_chunk,fast_render=a.fast_render,focus_sampling=a.focus_sampling)
        elif a.stage=="gpu-qualification":
            from .gpu_qualification import run
            run(settings,manifest,a.source[0].resolve(),out)
        elif a.stage=="gpu-collect":
            from .gpu_collect import run
            run(settings,manifest,a.source[0].resolve() if a.source else None,
                a.qualification.resolve(),out,a.worlds,a.random_rounds,a.reverse_rounds)
        elif a.stage=="gpu-seed":
            from .gpu_seed import run
            run(settings,manifest,a.source[0].resolve(),a.qualification.resolve(),out)
        elif a.stage=="gpu-pair":
            from .gpu_pair import run
            run(settings,manifest,a.source[0].resolve(),a.qualification.resolve(),out)
        elif a.stage=="gpu-reverse":
            from .gpu_pair import sample_orientations
            sample_orientations(settings,manifest,a.source[0].resolve(),a.qualification.resolve(),out)
        else:
            from .gpu_audit import run
            run(a.source[0].resolve() if a.source else None,manifest,out,a.worlds,a.repeats,a.dls_mode,closed_loop=a.closed_loop,source_slot=a.source_slot,min_success_rate=a.min_success_rate)
        status=0
    except BaseException:
        error=traceback.format_exc()
        (out/"error.log").write_text(error)
        print(error,file=sys.stderr,flush=True)
    finally:
        app.close(wait_for_replicator=False)
    raise SystemExit(status)


if __name__=="__main__":
    main()
