#!/usr/bin/env python3
"""Read-only live dashboard for the local RAL experiment records."""
from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import json
import re
import shutil
import subprocess
from threading import Lock
from urllib.parse import parse_qs, unquote, urlsplit
import collection


WEB = Path(__file__).resolve().parent
STAGES = {
    "m0": "GPU 资产兼容性",
    "m1": "SR5 + GraspNet",
    "m2": "物理经验库",
    "m3": "共享连续 PPO",
    "m4": "同初态基线",
}
COMPLETION_FILES = (
    "PHYSICAL_COMPLETE.json", "BANK_COMPLETE.json", "RECOVERY_COMPLETE.json",
    "summary.json", "CROSS_SPLIT_GEOMETRY.json",
)
REPORTS = {
    "SR5_GOMP_STYLE_PREVIEW.png": "image/png",
    "SR5_GOMP_WRIST_PREVIEW.png": "image/png",
    "SR5_GRAY_TABLE_PREVIEW.png": "image/png",
    "SR5_WHITE_TABLE_ORANGE_OBJECT_PREVIEW.png": "image/png",
    "RAL_3090_EXPERIMENT_CN.md": "text/plain; charset=utf-8",
    "MUJOCO_ISAAC_PORT_CN.md": "text/plain; charset=utf-8",
    "ROTATION_EXPANSION_CN.md": "text/plain; charset=utf-8",
    "GPU_WRIST_COLLECTION_CN.md": "text/plain; charset=utf-8",
    "PPO_UPDATES.csv": "text/csv; charset=utf-8",
    "GPU_REPLAY_METRICS.csv": "text/csv; charset=utf-8",
    "BANK_PHYSICAL_STATES.csv": "text/csv; charset=utf-8",
    "DIRECT_PHYSICAL_ATTEMPTS.csv": "text/csv; charset=utf-8",
    "RECOVERY_EPISODES.csv": "text/csv; charset=utf-8",
}
CONVERSION = Lock()


def load(path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return default


def stage(path):
    return path.name.split("_", 1)[0]


def dashboard_roots(runs):
    return sorted(
        (p for p in runs.iterdir() if p.is_dir() and stage(p) in STAGES),
        key=lambda p: (p.stat().st_mtime, p.name),
        reverse=True,
    )


def stats(run):
    stage_name = stage(run)
    has_results = any((run / n).is_file() for n in COMPLETION_FILES)
    live = load(run / "live_control.json", {})
    if (run / "STOP.json").exists():
        status = "BLOCKED"
    elif (run / "error.log").exists() or (run / "fatal.json").exists():
        status = "ERROR"
    elif has_results:
        status = "COMPLETE"
    else:
        modified = max(run.stat().st_mtime, (run / "live_control.json").stat().st_mtime if live else 0)
        age = datetime.now(timezone.utc).timestamp() - modified
        status = "RECORDING" if age < 180 else "NO_RECENT_DATA"
    config = load(run / "RUN_CONFIG.json", {})
    bank = load(run / "BANK.json", {})
    physical_paths = sorted(run.glob("direct_*/result.json"))
    physical_paths += sorted(run.glob("*/grasp/result.json"))
    grasp = []
    for path in physical_paths:
        data = load(path, {})
        method = data.get("episode", {}).get("method", data.get("observation"))
        for row in data.get("rows", []):
            if row.get("verdict") == "NOT_SCHEDULED":
                continue
            grasp.append(
                {"method": method, **{k: row.get(k) for k in
                  ("slot", "object_id", "physical_attempts", "label", "verdict")}}
            )
    latest_progress = sorted(
        [*run.glob("*/progress.json"), *run.glob("*/*/progress.json")],
        key=lambda p: p.stat().st_mtime, reverse=True,
    )
    completion = load(run / "RECOVERY_COMPLETE.json", {})
    if completion:
        recovery = completion.get("episodes", [])
    else:
        recovery = [row for p in sorted(run.glob("*/episode.json")) for row in load(p, [])]
    audit = load(run / "summary.json", {})
    audit_fields = ("expected", "passed", "failed", "worlds", "device", "world_control_steps_per_s",
                    "world_physics_steps_per_s", "contact_based_hold_diagnostic")
    select_audit = {k: audit[k] for k in audit_fields if k in audit}
    ppo = load(run / "PPO_LOG.json", [])
    return {
        "id": run.name, "stage": STAGES[stage_name], "status": status,
        "target_updates": config.get("ppo_updates"), "physics": config.get("physics"),
        "learner": config.get("learner"), "objective":config.get("objective"), "control": live,
        "candidate_rank": load(latest_progress[0], {}).get("rank") if latest_progress else None,
        "counts": dict(Counter(r["label"] for r in grasp)),
        "bank": bank.get("counts", {}), "asset_audit": select_audit,
        "ppo": ppo, "grasp": grasp[-45:],
        "recovery": [
            {k: r.get(k) for k in ("object_id", "contact", "contact_effect", "reobserved",
                "physical_grasp_label", "continuous_recovery", "retried_from_restored_endpoint",
                "verification_status")} | {"method": r.get("episode", {}).get("method")}
            for r in recovery[-35:]
        ],
    }


def gpu_status():
    query = "name,utilization.gpu,memory.used,memory.total,temperature.gpu"
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=" + query, "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True, timeout=2,
        )
        cards = []
        for row in result.stdout.splitlines():
            name, *raw = [x.strip() for x in row.split(",")]
            if len(raw) == 4:
                cards.append(dict(zip(("utilization", "memory", "memory_total", "temperature"),
                                      (int(x) for x in raw)), name=name))
        return cards
    except (OSError, ValueError, subprocess.SubprocessError):
        return []


def videos(run, reports):
    samples = sorted(reports.glob("*.mp4"))
    clips = sorted(run.glob("**/*.mp4")) if run else []
    clips.sort(key=lambda p: (p.stat().st_mtime, p.name), reverse=True)
    paths = [*clips[:22], *samples]
    return [
        {"title": f"{p.parent.name} · {p.name}", "path": p.relative_to(run.parent.parent).as_posix()
         if run and p.is_relative_to(run) else p.relative_to(reports.parent.parent).as_posix()}
        for p in paths
    ]


class Dashboard(BaseHTTPRequestHandler):
    def do_GET(self):
        request = urlsplit(self.path)
        if request.path == "/":
            return self.send_file(WEB / "index.html", "text/html; charset=utf-8")
        if request.path == "/collection":
            return self.send_file(WEB / "collection.html", "text/html; charset=utf-8")
        if request.path in ("/app.js", "/collection.js", "/style.css"):
            body_type = "text/css" if request.path.endswith(".css") else "text/javascript"
            return self.send_file(WEB / request.path[1:], body_type + "; charset=utf-8")
        if request.path in ("/api/collection", "/api/collection/trace"):
            parameters=parse_qs(request.query)
            run=parameters.get("run",[""])[0]
            batch=parameters.get("batch",[""])[0]
            if request.path.endswith("/trace"):
                try:
                    slot=int(parameters.get("slot",["-1"])[0])
                    rank=int(parameters.get("rank",["-1"])[0])
                    data=collection.trace(self.server.runs,self.server.root,run,batch,slot,rank)
                except (ValueError,OSError,subprocess.SubprocessError):
                    return self.send_error(HTTPStatus.UNPROCESSABLE_ENTITY,"Physical trace could not be decoded")
                if data is None:
                    return self.send_error(HTTPStatus.NOT_FOUND,"No verified physical trace for the selected attempt")
            else:
                data=collection.status(self.server.runs,self.server.root,run,batch)
            return self.send_json(data)
        if request.path == "/api/status":
            runs = dashboard_roots(self.server.runs)
            selected = parse_qs(request.query).get("run", [""])[0]
            default = next((r for r in runs if (r / "RUN_CONFIG.json").is_file()), None)
            run = next((r for r in runs if r.name == selected), default or (runs[0] if runs else None))
            data = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "gpu": gpu_status(), "runs": [r.name for r in runs],
                    "selected": stats(run) if run else None, "videos": videos(run, self.server.reports)}
            return self.send_json(data)
        if request.path.startswith("/report/"):
            name = request.path.removeprefix("/report/")
            path = self.server.reports.parent / name
            if name in REPORTS and path.is_file():
                return self.send_file(path, REPORTS[name])
        if request.path.startswith(("/video/", "/webm/")):
            _, format_name, name = request.path.split("/", maxsplit=2)
            path = (self.server.root / unquote(name)).resolve()
            if path.suffix == ".mp4" and (path.is_relative_to(self.server.runs) or
                                           path.is_relative_to(self.server.reports)) and path.is_file():
                if format_name == "webm":
                    p = self.webm(path)
                    if p:
                        return self.send_file(p, "video/webm")
                    return self.send_error(HTTPStatus.SERVICE_UNAVAILABLE, "WebM conversion unavailable")
                return self.send_file(path, "video/mp4")
        self.send_error(HTTPStatus.NOT_FOUND)

    def send_json(self,data):
        body = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError,ConnectionResetError):
            return

    def webm(self, path):
        if not self.server.ffmpeg:
            return None
        info = path.stat()
        key = sha256(f"vp9-20:{path}:{info.st_size}:{info.st_mtime_ns}".encode()).hexdigest()[:24]
        cache = self.server.runs / ".dashboard_webm"
        cache.mkdir(exist_ok=True)
        result = cache / f"{key}.webm"
        with CONVERSION:
            if not result.is_file():
                temp = cache / f"{key}.pending.webm"
                try:
                    subprocess.run(
                        [self.server.ffmpeg, "-nostdin", "-loglevel", "error", "-y", "-i", str(path),
                         "-an", "-c:v", "libvpx-vp9", "-crf", "20", "-b:v", "0", "-deadline",
                         "realtime", "-threads", "2", str(temp)],
                        check=True, capture_output=True, timeout=30,
                    )
                    temp.replace(result)
                except (OSError, subprocess.SubprocessError):
                    temp.unlink(missing_ok=True)
                    return None
        return result

    def send_file(self, path, mime):
        size = path.stat().st_size
        start, end = 0, size - 1
        ranges = self.headers.get("Range") if mime.startswith("video/") else None
        if ranges:
            match = re.fullmatch(r"bytes=(\d+)-(\d*)", ranges)
            if not match or int(match[1]) >= size:
                return self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
            start, end = int(match[1]), min(end, int(match[2])) if match[2] else end
            if start > end:
                return self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
        code = HTTPStatus.PARTIAL_CONTENT if ranges else HTTPStatus.OK
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("X-Content-Type-Options", "nosniff")
        if mime.startswith("video/"):
            self.send_header("Accept-Ranges", "bytes")
        if ranges:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with path.open("rb") as body:
            body.seek(start)
            remaining = end - start + 1
            while remaining:
                block = body.read(min(remaining, 256 * 1024))
                if not block:
                    break
                try:
                    self.wfile.write(block)
                except (BrokenPipeError, ConnectionResetError):
                    return
                remaining -= len(block)

    def log_message(self, format, *args):
        if self.path.startswith(("/api/status","/api/collection")):
            return
        super().log_message(format, *args)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8773)
    args = p.parse_args()
    root = WEB.parent
    with ThreadingHTTPServer((args.host, args.port), Dashboard) as server:
        server.root = root
        server.runs = (root / "runs").resolve()
        server.reports = (root / "reports/media").resolve()
        bundled = root.parent.parent / "envs/gomp/lib/python3.11/site-packages/imageio_ffmpeg/binaries"
        server.ffmpeg = shutil.which("ffmpeg") or next((str(p) for p in bundled.glob("ffmpeg-*")), None)
        print(f"RAL dashboard · listening on {args.host}:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
