#!/usr/bin/env python3
"""Read-only, localhost RAL training monitor. Standard library only.

Reads actual committed round files and training scalar files. Never starts,
stops or changes a collector/learner. No arbitrary filesystem HTTP route.
"""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import time
from urllib.parse import urlsplit

HERE=Path(__file__).resolve().parent
PPO_PROTOCOL="ral_visual_ppo_progress_v1"
VIDEO_PROTOCOL="ral_continuous_physical_recovery_video_v1"


def read(path,default=None):
    try:return json.loads(path.read_text(encoding="utf-8"))
    except (OSError,ValueError):return default


def stamp(p):
    try:
        s=p.stat()
        return s.st_mtime_ns,s.st_size
    except OSError:return None


def within(path,root):
    # Ubuntu 20.04 system Python 3.8 has no Path.is_relative_to().
    try:path.resolve().relative_to(root.resolve());return True
    except ValueError:return False


def latest(parent,marker=None):
    candidates=[p for p in parent.glob("run_*") if p.is_dir() and (marker is None or (p/marker).is_file())]
    return max(candidates,key=lambda p:p.name,default=None)


@lru_cache(maxsize=8192)
def committed_round(path,version):
    file=Path(path)
    row=read(file)
    if not isinstance(row,dict) or not isinstance(row.get("states"),list):return None
    c=Counter()
    objects={}
    for s in row["states"]:
        oid=s.get("object_id")
        if not isinstance(oid,str) or not re.fullmatch(r"gomp_seen_\d{3}",oid):
            c["invalid_identity"]+=1;continue
        label="A" if s.get("label")=="POSITIVE" else "D" if s.get("label")=="HARD_BOUNDED" else "U"
        c[label]+=1
        c["states"]+=1
        item=objects.setdefault(oid,Counter())
        item[label]+=1;item["states"]+=1
    sample_files=list((file.parent.parent/"batches").glob(f'r{row["round"]:07d}_*/sampling.json'))
    if len(sample_files)==1:
        sample=read(sample_files[0],{})
        keys=("object_ids","requested","accepted")
        arrays=[sample.get(k) for k in keys]
        if all(isinstance(x,list) for x in arrays) and len({len(x) for x in arrays})==1:
            for oid,req,ok in zip(*arrays):
                if not isinstance(oid,str) or not re.fullmatch(r"gomp_seen_\d{3}",oid):
                    c["invalid_identity"]+=1;continue
                item=objects.setdefault(oid,Counter())
                for k,v in (("requested",req),("accepted",ok)):
                    item[k]+=int(bool(v));c[k]+=int(bool(v))
        else:c["sampling_missing"]+=1
    else:c["sampling_missing"]+=1
    return dict(counts=dict(c),objects={k:dict(v) for k,v in objects.items()},round=row["round"])


def collection(root):
    campaign=latest(root/"gomp_campaign","campaign_plan.json")
    if campaign is None:
        return dict(status="NO_CAMPAIGN",history=[],objects=[],groups_done=0,groups_total=0)
    plan=read(campaign/"campaign_plan.json",{})
    prog=read(campaign/"campaign_progress.json",{})
    jobs=plan.get("jobs",[])
    group_records=prog.get("groups",[])
    children=sorted(p for p in campaign.glob("run_*/dataset") if p.is_dir())
    counts=Counter()
    obj={}
    history=[]
    for child in children:
        for f in sorted((child/"rounds").glob("round_*.json")):
            v=stamp(f)
            data=committed_round(str(f),v) if v else None
            if data is None:continue
            counts.update(data["counts"])
            for oid,entry in data["objects"].items():
                obj.setdefault(oid,Counter()).update(entry)
            history.append(dict(round=len(history)+1,A=counts["A"],D=counts["D"],U=counts["U"],states=counts["states"]))
    objects=[]
    for i in range(66):
        oid=f"gomp_seen_{i:03d}"
        c=obj.get(oid,Counter())
        objects.append(dict(object_id=oid,A=c["A"],D=c["D"],U=c["U"],states=c["states"],requested=c["requested"],accepted=c["accepted"]))
    active=children[-1] if children else None
    live=read(active/"live_progress.json",{}) if active else {}
    fatal=read(active/"fatal.json") if active else None
    source=active/"live_progress.json" if active else campaign/"campaign_progress.json"
    ver=stamp(source)
    age=max(0,time.time()-ver[0]/1e9) if ver else None
    training=read(campaign/"graspability_training.json",{})
    fit_live=read(campaign/"graspability_live.json",{})
    # History belongs to the last completed refit, not cumulative PPO.
    return dict(status=prog.get("status","UNKNOWN"),run=campaign.name,
        groups_done=sum(x.get("status") in ("COLLECTED","QUALITY_GATED") for x in group_records),
        groups_total=len(jobs),failed_groups=sum(x.get("status")=="FAILED" for x in group_records),
        quality_gated_groups=sum(x.get("status")=="QUALITY_GATED" for x in group_records),
        active_job=prog.get("active_job"),worlds=plan.get("worlds"),rounds_per_group=plan.get("rounds_per_group"),
        scheduled_slots=len(jobs)*plan.get("worlds",0)*plan.get("rounds_per_group",0),
        committed_rounds=len(history),counts={k:counts[k] for k in ("A","D","U","states","requested","accepted","sampling_missing","invalid_identity")},
        covered_objects=sum(x["states"]>0 for x in objects),objects=objects,history=history,
        stage=live.get("stage"),current_round=live.get("round"),candidate_attempts=live.get("candidate_attempts"),
        physics_world_steps=live.get("physics_world_steps"),last_update_age_s=age,
        error=str(fatal)[:400] if fatal else None,
        learner=dict(status=training.get("status","NOT_STARTED"),class_counts=training.get("class_counts"),
                     validation=training.get("validation"),history=training.get("history",[]),live=fit_live,
                     qualified_for_ppo=training.get("qualified_for_ppo",False)))


def ppo(root):
    run=latest(root/"visual_ppo","training_progress.json")
    if run is None:
        return dict(status="NOT_STARTED",history=[],scope="No new visual PPO run has published measured updates.")
    progress=read(run/"training_progress.json",{})
    if progress.get("protocol")!=PPO_PROTOCOL:
        return dict(status="UNRECOGNIZED_PROTOCOL",history=[])
    rows=[]
    for p in sorted((run/"updates").glob("update_*.json")):
        x=read(p,{})
        if x.get("protocol")!=PPO_PROTOCOL:continue
        if not isinstance(x.get("update"),int) or not isinstance(x.get("environment_steps"),int):continue
        x=dict(x)
        for k,num,den in (("physical_success_rate","physical_successes","physical_tasks"),
                          ("recovery_success_rate","recovery_successes","recovery_tasks")):
            n,d=x.get(num),x.get(den)
            x[k]=100*n/d if isinstance(n,int) and isinstance(d,int) and d>0 and 0<=n<=d else None
        rows.append(x)
    ver=stamp(run/"training_progress.json")
    return dict(status=progress.get("phase","UNKNOWN"),run=run.name,progress=progress,
                history=rows,last_update_age_s=max(0,time.time()-ver[0]/1e9) if ver else None)


@lru_cache(maxsize=64)
def video_hash(path,version):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()


def videos(root):
    folder=root/"recovery_gallery"
    result=[]
    for p in sorted(folder.glob("case_*/evidence.json")):
        d=read(p,{})
        movie=p.parent/"recovery.mp4"
        ver=stamp(movie)
        if not (d.get("protocol")==VIDEO_PROTOCOL and d.get("status")=="VERIFIED_CONTINUOUS_D_TO_A"
                and d.get("resolution")==[640,480] and ver and within(movie,folder)):
            continue
        if video_hash(str(movie),ver)!=d.get("video_sha256"):continue
        evidence=d.get("winning_grasp_evidence",{})
        result.append(dict(case=p.parent.name,object_id=d["object_id"],split=d["split"],method=d["method"],
            duration_s=d["duration_s"],min_lift_m=evidence.get("min_lift_m"),
            hold_seconds=evidence.get("hold_seconds"),phase_start_s=d.get("phase_start_s",{}),
            video="/video/"+p.parent.name+"/recovery.mp4",evidence="/video/"+p.parent.name+"/evidence.json"))
    return result[:5]


def gpu():
    try:
        raw=subprocess.check_output(["nvidia-smi","--query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu",
                                     "--format=csv,noheader,nounits"],text=True,timeout=2)
        row=next(x for x in raw.splitlines() if x.split(",")[0].strip()=="0")
        _,u,m,t,temp=(x.strip() for x in row.split(","))
        return dict(util_pct=int(u),memory_mib=int(m),total_mib=int(t),temperature_c=int(temp))
    except (OSError,ValueError,StopIteration,subprocess.SubprocessError):return None


def snapshot(root):
    return dict(protocol="ral_monitor_v1",unix_s=time.time(),collection=collection(root),
                ppo=ppo(root),gpu=gpu(),disk_free_gib=shutil.disk_usage(root).free/1024**3,videos=videos(root))


class Handler(BaseHTTPRequestHandler):
    server_version="RALMonitor/1.0"
    def log_message(self,format,*args):
        # Avoid logging every five-second dashboard refresh.
        if self.path!="/api/status":super().log_message(format,*args)

    def send_bytes(self,data,ctype,head=False,status=200):
        self.send_response(status)
        self.send_header("Content-Type",ctype)
        self.send_header("Content-Length",str(len(data)))
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Content-Type-Options","nosniff")
        self.end_headers()
        if not head:self.wfile.write(data)

    def do_HEAD(self):self.route(True)
    def do_GET(self):self.route(False)

    def route(self,head=False):
        # Only localhost and an SSH-forwarded localhost origin. No arbitrary
        # path queries, directory listings, CORS or write endpoints.
        host=self.headers.get("Host","").split(":")[0]
        if host not in ("localhost","127.0.0.1"):
            self.send_error(403);return
        url=urlsplit(self.path).path
        try:
            if url=="/":
                self.send_bytes((HERE/"ral_monitor.html").read_bytes(),"text/html; charset=utf-8",head)
            elif url=="/api/status":
                data=json.dumps(snapshot(self.server.root),ensure_ascii=False,allow_nan=False).encode("utf-8")
                self.send_bytes(data,"application/json; charset=utf-8",head)
            elif re.fullmatch(r"/video/case_[A-Za-z0-9_-]+/(recovery\.mp4|evidence\.json)",url):
                _,_,case,name=url.split("/")
                approved={v["case"] for v in videos(self.server.root)}
                if case not in approved:self.send_error(404);return
                folder=(self.server.root/"recovery_gallery").resolve()
                file=(folder/case/name).resolve()
                if not within(file,folder) or not file.is_file():self.send_error(404);return
                if name.endswith(".json"):
                    self.send_bytes(file.read_bytes(),"application/json; charset=utf-8",head);return
                self.send_movie(file,head)
            else:self.send_error(404)
        except (BrokenPipeError,ConnectionResetError):pass
        except Exception as exc:
            print("RAL_MONITOR_ERROR",repr(exc),flush=True)
            self.send_error(500,"Unable to read current experiment state")

    def send_movie(self,file,head):
        size=file.stat().st_size
        start,end=0,size-1
        partial=False
        request=self.headers.get("Range")
        if request:
            m=re.fullmatch(r"bytes=(\d*)-(\d*)",request)
            if not m or not any(m.groups()):
                self.send_error(416);return
            left,right=m.groups()
            if left:
                start=int(left);end=min(end,int(right)) if right else end
            else:start=max(0,size-int(right))
            if start>end or start>=size:
                self.send_response(416);self.send_header("Content-Range",f"bytes */{size}");self.end_headers();return
            partial=True
        self.send_response(206 if partial else 200)
        self.send_header("Content-Type","video/mp4")
        self.send_header("Accept-Ranges","bytes")
        self.send_header("Content-Length",str(end-start+1))
        self.send_header("Cache-Control","private, max-age=60")
        if partial:self.send_header("Content-Range",f"bytes {start}-{end}/{size}")
        self.end_headers()
        if head:return
        with file.open("rb") as f:
            f.seek(start);remaining=end-start+1
            while remaining:
                b=f.read(min(remaining,256*1024))
                if not b:break
                self.wfile.write(b);remaining-=len(b)


def self_test():
    """Temporary test records, never written into real experiment data."""
    import tempfile
    with tempfile.TemporaryDirectory(prefix="ral_monitor_test_") as tmp:
        root=Path(tmp)
        assert collection(root)["status"]=="NO_CAMPAIGN"
        assert ppo(root)["status"]=="NOT_STARTED"
        assert not videos(root)
        c=root/"gomp_campaign/run_test"
        d=c/"run_test/dataset"
        rounds=d/"rounds"
        batch=d/"batches/r0000000_test"
        rounds.mkdir(parents=True);batch.mkdir(parents=True)
        def write(path,data):path.write_text(json.dumps(data),encoding="utf-8")
        write(c/"campaign_plan.json",dict(jobs=[{}],worlds=3,rounds_per_group=1))
        write(c/"campaign_progress.json",dict(status="COLLECTING",groups=[]))
        oid="gomp_seen_001"
        write(rounds/"round_0000000.json",dict(round=0,states=[
            dict(object_id=oid,label="POSITIVE"),dict(object_id=oid,label="HARD_BOUNDED"),
            dict(object_id=oid,label="UNKNOWN_OBSERVATION")]))
        write(batch/"sampling.json",dict(object_ids=[oid]*3,requested=[True]*3,accepted=[True]*3))
        x=collection(root)
        assert x["counts"]["A"]==x["counts"]["D"]==x["counts"]["U"]==1
        assert x["counts"]["requested"]==3 and x["covered_objects"]==1
        assert x["committed_rounds"]==1 and x["history"][0]["states"]==3
        p=root/"visual_ppo/run_test";(p/"updates").mkdir(parents=True)
        write(p/"training_progress.json",dict(protocol=PPO_PROTOCOL,phase="rollout",
            completed_updates=1,planned_updates=2,environment_steps=128))
        write(p/"updates/update_00000001.json",dict(protocol=PPO_PROTOCOL,
            update=1,environment_steps=128,physical_successes=1,physical_tasks=4,
            recovery_successes=None,recovery_tasks=None))
        y=ppo(root)
        assert y["history"][0]["physical_success_rate"]==25.
        assert y["history"][0]["recovery_success_rate"] is None
        assert within(root/"gomp_campaign",root) and not within(root.parent,root)
        assert json.dumps(dict(collection=x,ppo=y),allow_nan=False)
    print("PASS monitor collection, committed-label counts, missing PPO, physical-rate denominator and path isolation",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,help="The original 3090 checkout, not the monitor code directory")
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--port",type=int,default=8765)
    a=p.parse_args()
    if a.self_test:self_test();return
    if a.root is None:p.error("--root is required to serve real experiments")
    if not 1024<=a.port<=65535:p.error("Use an unprivileged port")
    root=(a.root/"unified_4090").resolve()
    if not root.is_dir():p.error("Missing experiment directory "+str(root))
    if not (HERE/"ral_monitor.html").is_file():p.error("Missing monitor frontend")
    server=ThreadingHTTPServer(("127.0.0.1",a.port),Handler)
    server.root=root
    print(f"RAL monitor: http://127.0.0.1:{a.port}/ (read-only; existing experiments untouched)",flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()

if __name__=="__main__":main()
