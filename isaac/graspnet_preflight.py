#!/usr/bin/env python3
"""Check the exact GraspNet runtime before starting Isaac Sim."""
import argparse
import json
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scripts', required=True, type=Path)
    p.add_argument('--graspnet-root', required=True)
    p.add_argument('--graspnet-checkpoint', required=True)
    p.add_argument('--cloud', type=Path)
    a = p.parse_args()
    a.graspnet_device = 'cuda:0'
    a.graspnet_points = 20000
    a.graspnet_collision_thresh = .01
    a.grasp_budget = 30
    a.infer_batch_size = 2
    sys.path.insert(0, str(a.scripts.resolve()))
    import numpy as np
    from ral_isaac_graspnet_worker import GraspNetProvider
    from ral_isaac_graspnet_daemon import run_batch

    provider = GraspNetProvider(a)
    import ral_grasp_group
    import grasp_nms
    import open3d
    # Exercise the actual native NMS and collision libraries, not merely imports.
    g = np.array([.9,.04,.02,.02,1,0,0,0,1,0,0,0,1,0,0,.4,-1], dtype=np.float64)
    gg = provider.group(np.stack([g,g])).nms().sort_by_score()
    if len(gg) != 1:
        raise RuntimeError('GraspNet NMS did not suppress an identical grasp')
    context = np.array([[0,0,.4],[.05,0,.4],[0,.05,.4]], dtype=np.float64)
    hit = provider.detector(context, voxel_size=.005).detect(
        gg, approach_dist=.05, collision_thresh=.01)
    if np.asarray(hit).shape != (1,):
        raise RuntimeError('Unexpected GraspNet collision output')
    report = dict(status='PASS',python=sys.executable,torch=provider.torch.__version__,
                  numpy=np.__version__,grasp_group_adapter=ral_grasp_group.__file__,grasp_nms=grasp_nms.__file__,
                  open3d=open3d.__version__,provider=provider.identity,
                  nms='PASS',collision='PASS',saved_cloud=None)
    # Always require actual network forward; the previously failed pilot saved
    # real point clouds, so use one if present, otherwise a labeled synthetic
    # runtime-only smoke input. Neither is an experience-bank label.
    if a.cloud:
        with np.load(a.cloud, allow_pickle=False) as z:
            target, scene = z['target_camera'], z['scene_camera']
        result = run_batch(provider, [(0,target,scene)], 309072)[0]
        if result['status'] != 'PREDICTED':
            raise RuntimeError('Saved-cloud inference failed')
        report['saved_cloud'] = dict(path=str(a.cloud),target_points=len(target),
                                     status=result['status'],counts=result['counts'])
    else:
        rng = np.random.default_rng(309072)
        target = rng.uniform([-.03,-.02,.35],[.03,.02,.39],size=(2048,3)).astype(np.float32)
        result = run_batch(provider, [(0,target,target)], 309072)[0]
        if result['status'] != 'PREDICTED':
            raise RuntimeError('Synthetic runtime smoke inference failed')
        report['synthetic_runtime_only'] = dict(status=result['status'],counts=result['counts'])
    print('RAL_GRASPNET_PREFLIGHT '+json.dumps(report,allow_nan=False),flush=True)


if __name__ == '__main__':
    main()
