"""Read one compressed physical trajectory for the browser."""
import argparse
import json

import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("path")
    p.add_argument("slot",type=int)
    a=p.parse_args()
    with np.load(a.path,allow_pickle=False) as trace:
        poses=trace["v_local_object"][:,a.slot]
        phases=trace["phase"].astype(str)
        contacts=trace["v_contacts"][:,a.slot]
        support=trace["v_support"][:,a.slot]
        enabled=trace["v_active"][:,a.slot]
        unsafe=trace["v_unsafe"][:,a.slot]
        times=trace["time_s"]
    if not np.isfinite(poses).all() or not len(poses):
        raise ValueError("No finite physical trajectory")
    quat=poses[:,3:7]
    quat=quat/np.maximum(np.linalg.norm(quat,axis=1,keepdims=True),1e-12)
    angle=np.degrees(2*np.arccos(np.clip(np.abs(quat@quat[0]),0,1)))
    picks=set(np.linspace(0,len(poses)-1,min(300,len(poses)),dtype=int))
    picks.update(np.flatnonzero(np.r_[True,phases[1:]!=phases[:-1]]))
    picks=sorted(picks)
    rows=[{"t":float(times[j]-times[0]),"xyz":poses[j,:3].tolist(),"rotation_deg":float(angle[j]),
           "phase":str(phases[j]),"both":bool(contacts[j].all()),"supported":bool(support[j]),
           "active":bool(enabled[j]),"unsafe":bool(unsafe[j])} for j in picks]
    print(json.dumps({"samples":rows,"physical_ticks":len(times)},allow_nan=False))


if __name__=="__main__":
    main()
