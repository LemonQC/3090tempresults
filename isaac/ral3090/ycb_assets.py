"""Reuse local YCB assets and fill missing scans from the official low-poly archive."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import tarfile
import time

import numpy as np
import requests
import trimesh

INDEX="https://ycb-benchmarks.s3.amazonaws.com/index.html"
HOST=INDEX.rsplit("/",1)[0]


def save(path,data):
    p=Path(path)
    tmp=p.with_suffix(".pending")
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")
    tmp.replace(p)


def file_hash(p):
    with Path(p).open("rb") as f:
        return sha256(f.read()).hexdigest()


def download(asset,out):
    url=f"{HOST}/data/google/{asset}_google_16k.tgz"
    raw=out/f"{asset}.tgz"
    obj=out/f"{asset}.obj"
    if not raw.exists():
        error=None
        for _ in range(3):
            try:
                with requests.get(url,timeout=(8,30),stream=True) as req:
                    req.raise_for_status()
                    tmp=raw.with_suffix(".download")
                    with tmp.open("wb") as f:
                        size=0
                        for b in req.iter_content(2**20):
                            size+=len(b)
                            if size>60*2**20:
                                raise ValueError("unexpected scan archive size")
                            f.write(b)
                    if req.headers.get("Content-Length") and size!=int(req.headers["Content-Length"]):
                        raise IOError("archive transfer incomplete")
                    tmp.replace(raw)
                error=None
                break
            except (OSError,requests.RequestException) as exc:
                error=exc
                time.sleep(.3)
        if error is not None:
            raise error
    if not obj.exists():
        with tarfile.open(raw,"r:gz") as tar:
            files=[v for v in tar if v.isfile() and Path(v.name).name=="textured.obj"]
            if len(files)!=1 or files[0].size>40*2**20:
                raise ValueError("unexpected source mesh list")
            tmp=obj.with_suffix(".extract")
            tmp.write_bytes(tar.extractfile(files[0]).read())
            tmp.replace(obj)
    return obj,url,file_hash(raw)


def describe(src):
    m=trimesh.load(src,force="mesh",process=False,skip_materials=True)
    vertices,faces=np.asarray(m.vertices),np.asarray(m.faces)
    if not len(faces) or not np.isfinite(vertices).all():
        raise ValueError("invalid object mesh")
    dimensions=np.ptp(vertices,axis=0)
    if not (min(dimensions)>1e-5 and max(dimensions)<1.):
        raise ValueError(f"metric bounds {dimensions}")
    sample,_=trimesh.sample.sample_surface(m,2048,seed=123)
    sample-=sample.mean(0)
    denom=np.sqrt(np.mean(np.sum(sample**2,axis=1)))
    p=sample/denom
    eig=np.sort(np.linalg.eigvalsh(p.T@p/len(p)))
    rad=np.quantile(np.linalg.norm(p,axis=1),np.linspace(.1,.9,9))
    pair=np.quantile(np.linalg.norm(p[:1024]-p[1024:],axis=1),np.linspace(.1,.9,9))
    return vertices,faces,dimensions,np.r_[eig,rad,pair]


def make_usd(path,vertices,faces,size):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, Vt

    stage=Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage,1.)
    body=UsdGeom.Xform.Define(stage,"/Object")
    stage.SetDefaultPrim(body.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    mass=UsdPhysics.MassAPI.Apply(body.GetPrim())
    mass.CreateMassAttr(float(np.clip(np.prod(size)*125,.02,2.)))
    mesh=UsdGeom.Mesh.Define(stage,"/Object/Mesh")
    centered=(vertices-(vertices.min(0)+vertices.max(0))/2).astype(np.float32)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(centered))
    mesh.CreateFaceVertexCountsAttr([3]*len(faces))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(faces,dtype=np.int32).ravel()))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDisplayColorAttr([Gf.Vec3f(.51,.63,.72)])
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".partial.usda")
    stage.GetRootLayer().Export(str(tmp))
    tmp.replace(path)


def family(s):
    num=s.split("_",1)[0].split("-")[0]
    return "clamp" if num in ("050","051","052") else num


def run(platform,existing,out):
    out.mkdir(parents=True,exist_ok=True)
    scan=out/"scans"
    scan.mkdir(exist_ok=True)
    gomp=platform/"GOMP/data/GOMP_USD"
    old={Path(a["usd_path"]).stem for f in ("seen.json","unseen.json")
         for a in json.loads((gomp/f).read_text()) if "/ycb/" in a["usd_path"]}
    hit=requests.get(INDEX,timeout=20)
    hit.raise_for_status()
    names=sorted(set(re.findall(r'data/google/([A-Za-z0-9_-]+)_google_16k\.tgz',hit.text))-old)
    save(out/"catalog.json",{"catalog_source":INDEX,"official_ycb_overlap":sorted(old),"extra_scan_ids":names})
    def fetch(name):
        try:
            local=existing/"assets/converted_usd"/f"{name}.usda"
            if local.is_file():
                meta=json.loads(local.with_suffix(".json").read_text())
                obj=existing/meta["mesh_path"]
                assert file_hash(local)==meta["usd_sha256"] and file_hash(obj)==meta["mesh_sha256"]
                url=meta["url"]
                archive=meta["sha256"]
            else:
                obj,url,archive=download(name,scan)
            return name,obj,url,archive,local,None
        except Exception as e:
            return name,None,None,None,None,str(e)

    with ThreadPoolExecutor(max_workers=6) as ex:
        source=list(ex.map(fetch,names))
    rows=[];failures=[];descriptors=[]
    # Make dedup decisions before simulation outcomes are available.
    for name,obj,url,archive,local,error in source:
        if error:
            failures.append({"object":name,"error":error})
            continue
        try:
            v,f,dim,feat=describe(obj)
            scores=[float(np.max(np.abs(feat-a))) for a in descriptors]
            j=int(np.argmin(scores)) if scores else None
            near=rows[j]["source_id"] if scores and scores[j]<.045 else None
            path=local if local.is_file() else out/"usd"/f"{name}.usda"
            if not path.exists():
                make_usd(path,v,f,dim)
            rows.append({"object_id":"extra_ycb_"+name,"source":"YCB-genuine-scans","source_id":name,
                         "usd_path":str(path.resolve()),"scale":[1.,1.,1.],"identity_family":family(name),
                         "source_mesh_sha256":file_hash(obj),"archive_sha256":archive,"dimensions_m":dim.tolist(),
                         "url":url,"license":"CC BY 4.0","native_reused":local.is_file(),
                         "collision_approximation":"original convex decomposition" if local.is_file() else "convexHull",
                         "near_geometry_flag":near,"near_score":scores[j] if scores else None})
            descriptors.append(feat)
            print("RAL_YCB_ASSET",name,"REUSED" if local.is_file() else "CONVERTED",flush=True)
        except Exception as e:
            failures.append({"object":name,"error":repr(e)})
    groups={}
    for row in rows:
        groups.setdefault(row["identity_family"],[]).append(row)
    # Group approximately matching dimension-normalized shapes across splits.
    families={r["source_id"]:r["identity_family"] for r in rows}
    for r in rows:
        if r["near_geometry_flag"]:
            a=families[r["source_id"]];b=families[r["near_geometry_flag"]]
            if a!=b and a in groups and b in groups:
                for member in groups[a]:
                    families[member["source_id"]]=b
                groups[b].extend(groups.pop(a))
    unseen=0
    for family_key, group in sorted(groups.items(),key=lambda x:sha256(f"341091:{x[0]}".encode()).hexdigest()):
        for row in group:
            row["split"]="unseen" if unseen<22 else "train"
            row["split_group"]=family_key
        if unseen<22:
            unseen+=len(group)
    save(out/"EXTRA_LIST.json",rows)
    save(out/"SOURCE_AUDIT.json",{"official_ycb_overlap":sorted(old),"actual":len(rows),"failures":failures,
         "split":{k:sum(r["split"]==k for r in rows) for k in ("train","unseen")},
         "scope":"YCB names + shared instance families + rigid-transform/scale invariant approximate geometry grouping, not a complete cross-dataset semantic proof."})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--platform",type=Path,required=True)
    p.add_argument("--existing",type=Path,default=Path("/data/GraspPushFlicks"))
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    run(a.platform,a.existing,a.out)
