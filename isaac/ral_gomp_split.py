"""Frozen object identities from the official GOMP split; no training leakage."""
from collections import Counter
import hashlib
import json
from pathlib import Path

SPLIT_FILE=Path(__file__).resolve().parent/"config/gomp_official_split.json"

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda:f.read(1024*1024),b""):h.update(part)
    return h.hexdigest()

def split():
    d=json.loads(SPLIT_FILE.read_text())
    assert d["protocol"]=="ral_gomp_official_split_v1"
    rows=d["objects"]
    assert Counter(r["split"] for r in rows)=={"seen":66,"unseen":20}
    assert len({r["object_id"] for r in rows})==86
    assert not ({r["source_sha256"] for r in rows if r["split"]=="seen"}&
                {r["source_sha256"] for r in rows if r["split"]=="unseen"})
    return d

def verify_official_lists(asset_root):
    d=split();root=Path(asset_root)
    for name,digest in d["official_list_sha256"].items():
        file=root/(name+".json")
        if sha(file)!=digest:
            raise RuntimeError("Official list hash mismatch: "+str(file))
    # Individual assets are checked by the collector before spawning.
    return d

def seen_rows():
    return [r for r in split()["objects"] if r["split"]=="seen"]

def groups():
    # The initial 8-world batch repeats the previous four diagnostic
    # objects, then covers every remaining official seen object. No
    # removal of hard-to-grasp shapes from the training identity list.
    first=["gomp_seen_001","gomp_seen_002","gomp_seen_007","gomp_seen_049"]
    rest=[r["object_id"] for r in sorted(seen_rows(),key=lambda x:x["official_id"])
          if r["object_id"] not in first]
    result=[first]+[rest[i:i+4] for i in range(0,len(rest),4)]
    assert len(result)==17 and len({x for g in result for x in g})==66
    return result

def validation_ids():
    # Fixed object-disjoint inner validation subset of Seen only. Can
    # refit all 66 after hyperparameter and threshold selection is frozen.
    rows=sorted(seen_rows(),key=lambda x:hashlib.sha256(
        ("RAL-internal-validation-v1:"+x["object_id"]).encode()).hexdigest())
    return frozenset(r["object_id"] for r in rows[:8])
