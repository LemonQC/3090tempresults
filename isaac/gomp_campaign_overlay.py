"""Align only the collection external camera to the qualified PPO view.

Apply after seed/visual v1-v3 overlays to the isolated pinned source.
The wrist calibration, scene physics and physical label criteria are unchanged.
"""
import ast
import json
import sys
from pathlib import Path
from seed_pilot_overlay import replace_once

def apply(folder,calibration):
    cpath=folder/"ral_isaac_state_collect.py"
    bpath=folder/"ral_isaac_state_bank.py"
    c=cpath.read_text()
    b=bpath.read_text()
    cal=json.loads(calibration.read_text())
    if (cal["width"],cal["height"])!=(640,480) or abs(cal["fx"]-cal["fy"])>.01 or cal["pixel_center_offset"]!=.5:
        raise ValueError("Expected qualified centered 640x480 external calibration")
    T=cal["camera_to_base"]
    rot=[r[:3] for r in T[:3]]
    pos=[r[3] for r in T[:3]]
    c=replace_once(c,'    ext_q=tuple(quat_from_matrix(ext_R).cpu().tolist())',
        '    ext_R=torch.tensor('+repr(rot)+',device=a.device,dtype=torch.float32)\n'
        '    ext_q=tuple(quat_from_matrix(ext_R).cpu().tolist())\n'
        '    external_spawn=su.PinholeCameraCfg(focal_length=18.,horizontal_aperture='+repr(18.*cal["width"]/cal["fx"])+',clipping_range=(.03,3.))',
        "qualified fixed optical geometry")
    c=replace_once(c,'("external",env+"/ExternalCamera",(1.26,0.,.7205),ext_q,"ros")',
        '("external",env+"/ExternalCamera",'+repr(tuple(pos))+',ext_q,"ros")',"qualified external pose")
    c=replace_once(c,'spawn=camera_spawn,offset=CameraCfg.OffsetCfg(pos=pos,rot=rot,convention=conv)',
        'spawn=(external_spawn if name=="external" else camera_spawn),offset=CameraCfg.OffsetCfg(pos=pos,rot=rot,convention=conv)',"independent wrist and external intrinsics")
    b=replace_once(b,'    cf=a.out/"collection_config.json"',
        '    config.update(campaign_protocol="gomp_seen_collection_v1",external_observation_contract="ral_tabletop_focus_v1",external_camera_expected='+repr(cal)+')\n    cf=a.out/"collection_config.json"',
        "campaign calibration provenance")
    ast.parse(c);ast.parse(b)
    cpath.write_text(c);bpath.write_text(b)
if __name__=="__main__":apply(Path(sys.argv[1]),Path(sys.argv[2]))
