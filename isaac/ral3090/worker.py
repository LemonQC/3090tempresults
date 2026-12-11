"""Read independent optical point clouds, run official GraspNet, save raw rows."""
import ctypes
import json
from pathlib import Path
import signal
import sys
import time

import numpy as np
import torch


def write(path,text):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def main(stack,out):
    ctypes.CDLL(None).prctl(1,signal.SIGTERM)
    repo=stack/"third_party/graspnet-baseline"
    for sub in (repo,repo/"models",repo/"utils",repo/"pointnet2",repo/"knn",stack/"third_party/graspnet_extensions"):
        sys.path.insert(0,str(sub))
    from graspnet import GraspNet,pred_decode
    torch.set_num_threads(2)
    torch.manual_seed(71)
    net=GraspNet(input_feature_dim=0,num_view=300,num_angle=12,num_depth=4,cylinder_radius=.05,
                 hmin=-.02,hmax_list=[.01,.02,.03,.04],is_training=False)
    weights=stack/"assets/models/graspnet/checkpoint-rs.tar"
    net.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True)["model_state_dict"],strict=True)
    net.cuda().eval()
    write(out/"ready.json",json.dumps({"status":"ACTUAL_GRASPNET","torch":torch.__version__}))
    while not (out/"STOP").exists():
        req=out/"request.json"
        if not req.exists():
            time.sleep(.02)
            continue
        doc=json.loads(req.read_text()); req.unlink()
        token=doc["token"]
        try:
            start=time.perf_counter()
            with np.load(doc['cloud'],allow_pickle=False) as a:
                cloud=a['cloud']
            indices=np.random.default_rng(71).choice(cloud.shape[1],20000,replace=cloud.shape[1]<20000)
            with torch.inference_mode():
                outp=[]
                for v in cloud:
                    preds=net({"point_clouds":torch.from_numpy(v[None,indices].copy()).cuda()})
                    outp.append(pred_decode(preds)[0].cpu().numpy())
            np.savez_compressed(out/(token+"_raw.npz"),**{f"g{i}":v for i,v in enumerate(outp)},
                                elapsed_s=time.perf_counter()-start)
            write(out/(token+".done"),"VERIFIED_UPSTREAM_INFERENCE")
        except Exception:
            import traceback
            write(out/(token+".error"),traceback.format_exc())


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
