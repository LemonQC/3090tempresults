"""Compare scaled composed USD geometry across the provisional asset split."""
import argparse
import json
from pathlib import Path
from itertools import permutations, product

import numpy as np
from pxr import Usd, UsdGeom
from scipy.spatial import cKDTree
import trimesh


def shape(row):
    stage = Usd.Stage.Open(row["usd_path"])
    cache = UsdGeom.XformCache()
    samples=[]
    for prim in Usd.PrimRange(stage.GetDefaultPrim(), Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        im=UsdGeom.Imageable(prim)
        if im.ComputeVisibility()==UsdGeom.Tokens.invisible or im.ComputePurpose() not in (UsdGeom.Tokens.default_,UsdGeom.Tokens.render):
            continue
        mesh=UsdGeom.Mesh(prim)
        points=np.asarray(mesh.GetPointsAttr().Get())
        counts=np.asarray(mesh.GetFaceVertexCountsAttr().Get())
        indexes=np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
        if not len(points) or not len(counts):
            continue
        triangles=[]
        for start,num in zip(np.r_[0,np.cumsum(counts)[:-1]],counts,strict=True):
            triangles.extend((indexes[start],indexes[start+j],indexes[start+j+1]) for j in range(1,num-1))
        transform=np.array(cache.GetLocalToWorldTransform(prim))
        xyz=(np.c_[points,np.ones(len(points))]@transform)[:,:3]*row["scale"]
        samples.append(trimesh.Trimesh(xyz,np.array(triangles),process=False))
    if not samples:
        raise ValueError("No visible mesh in the composed USD")
    mesh=trimesh.util.concatenate(samples)
    p,_=trimesh.sample.sample_surface(mesh,1024,seed=413)
    p-=p.mean(axis=0)
    size=np.sqrt(np.sum(p*p,axis=1).mean())
    p/=size
    eig,axes=np.linalg.eigh(p.T@p/len(p))
    return {"points":p@axes,"eig":eig,"radius":np.quantile(np.linalg.norm(p,axis=-1),[.2,.4,.6,.8]),
            "size":size}


def orientations():
    for p in permutations(range(3)):
        for sign in product((-1,1),repeat=3):
            q=np.eye(3)[:,p]*np.asarray(sign)
            # Mirror configurations account for ambiguity in PCA eigenframes.
            yield q


def score(a,b,alignment):
    p,q=a["points"],b["points"]
    qtree=cKDTree(q)
    best=float("inf")
    for r in alignment:
        x=p@r
        first=qtree.query(x,workers=1)[0]
        if np.quantile(first,.90)>=best:
            continue
        second=cKDTree(x).query(q,workers=1)[0]
        best=min(best,max(np.quantile(first,.9),np.quantile(second,.9)))
    return float(best)


def run(manifest,out):
    rows=json.loads(manifest.read_text())["objects"]
    features={}
    errors={}
    for r in rows:
        try:
            features[r["object_id"]]=shape(r)
        except Exception as exc:
            errors[r["object_id"]]=str(exc)
    result=[]
    inspected=0
    aligned=list(orientations())
    for i,a in enumerate(rows):
        aid=a["object_id"]
        if aid not in features:
            continue
        fa=features[aid]
        for b in rows[i+1:]:
            bid=b["object_id"]
            if a["split"]==b["split"] or bid not in features:
                continue
            fb=features[bid]
            inspected+=1
            if max(abs(fa["eig"]-fb["eig"]))>.065 or max(abs(fa["radius"]-fb["radius"]))>.10:
                continue
            distance=score(fa,fb,aligned)
            if distance<=.17:
                result.append(dict(first=aid,second=bid,first_split=a["split"],second_split=b["split"],
                                   normalized_surface_q90=distance,size_ratio=float(fa["size"]/fb["size"])))
    payload={"manifest":str(manifest),"asset_count":len(rows),"shapes_loaded":len(features),
             "cross_split_pairs":inspected,"near_shape_candidates":sorted(result,key=lambda x:x["normalized_surface_q90"]),
             "errors":errors,"note":"Geometric screening; identity of flagged pairs requires provenance and visual review."}
    temp=out.with_suffix(".tmp")
    temp.write_text(json.dumps(payload,indent=2)+"\n")
    temp.replace(out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    run(a.manifest,a.out)
