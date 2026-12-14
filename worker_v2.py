"""
Persistent Warm GPU Daemon #1 (runs inside /opt/venv-v2, port 8001):
  - DA3METRIC-LARGE + GeoCalib + SAM 2.1 + KeypointRCNN + fit_fixed (v2 Scene)
Models are lazy-loaded on first request (or /warmup) and kept resident in VRAM on L40S.
Weights are cached on /runpod-volume/models (when mounted) so cold starts stay fast.
"""
import base64
import json
import os
import sys
import tempfile
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "algorithms"))

import torch
import run_v2_live

PORT = int(os.environ.get("V2_PORT", "8001"))
DEV = "cuda" if torch.cuda.is_available() else "cpu"

LOCK = threading.Lock()
MODELS = {}  # keyed by sam_size -> warm models dict


def get_vram_gb():
    if not torch.cuda.is_available():
        return {"allocated_gb": 0.0, "reserved_gb": 0.0}
    return {
        "allocated_gb": round(torch.cuda.memory_allocated() / 1e9, 3),
        "reserved_gb": round(torch.cuda.memory_reserved() / 1e9, 3),
    }


def ensure_models(sam_size="small"):
    if sam_size not in MODELS:
        t0 = time.perf_counter()
        print(f"[worker_v2] Loading warm models onto {DEV} (sam={sam_size})...", flush=True)
        m = run_v2_live.load_warm_models(target_dev=DEV, sam_size=sam_size)
        m["wall_load_s"] = round(time.perf_counter() - t0, 2)
        MODELS[sam_size] = m
        print(f"[worker_v2] Loaded sam={sam_size} in {m['wall_load_s']}s | VRAM={get_vram_gb()}", flush=True)
    return MODELS[sam_size]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, code, obj):
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {
                "ok": True,
                "device": DEV,
                "loaded_sam": list(MODELS.keys()),
                "vram": get_vram_gb(),
                "models_dir": str(run_v2_live.MODELS_DIR),
            })
            return
        self._send(404, {"error": "Not found"})

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}

            if self.path == "/warmup":
                sam = body.get("sam", "small")
                with LOCK:
                    was_loaded = sam in MODELS
                    t0 = time.perf_counter()
                    m = ensure_models(sam)
                    dt = round(time.perf_counter() - t0, 2)
                self._send(200, {
                    "ok": True,
                    "was_loaded": was_loaded,
                    "load_s": dt,
                    "sam": sam,
                    "pose_loaded": m.get("pose_model") is not None,
                    "vram": get_vram_gb(),
                })
                return

            if self.path == "/v2_scene":
                sam = body.get("sam", "small")
                expanded = body["expanded"]
                image_b64 = body["image_b64"]
                return_fit = bool(body.get("return_fit", True))
                force_cloud = bool(body.get("force_cloud", True))

                with LOCK:
                    t_req = time.perf_counter()
                    was_loaded = sam in MODELS
                    t_load0 = time.perf_counter()
                    m = ensure_models(sam)
                    load_s = round(time.perf_counter() - t_load0, 3)

                    with tempfile.TemporaryDirectory(prefix="v2_scene_") as tmp:
                        tmp_dir = Path(tmp)
                        img_bytes = base64.b64decode(image_b64)
                        (tmp_dir / "original.jpg").write_bytes(img_bytes)
                        out_fit = tmp_dir / "fit.json"

                        summary = run_v2_live.process_scene(
                            str(tmp_dir),
                            expanded,
                            str(out_fit),
                            target_dev=DEV,
                            sam_size=sam,
                            force_cloud=force_cloud,
                            models=m,
                        )
                        fit_data = json.loads(out_fit.read_text(encoding="utf-8")) if return_fit else None

                    wall_s = round(time.perf_counter() - t_req, 3)
                    resp = {
                        "ok": True,
                        "was_warm": was_loaded,
                        "model_load_s": load_s,
                        "wall_s": wall_s,
                        "summary": summary,
                        "vram": get_vram_gb(),
                    }
                    if return_fit:
                        resp["fit"] = fit_data
                self._send(200, resp)
                return

            self._send(404, {"error": f"Unknown path {self.path}"})
        except Exception as e:
            traceback.print_exc()
            self._send(500, {"ok": False, "error": str(e), "traceback": traceback.format_exc()[-1500:]})


if __name__ == "__main__":
    print(f"[worker_v2] Listening on http://127.0.0.1:{PORT} | device={DEV} | MODELS_DIR={run_v2_live.MODELS_DIR}", flush=True)
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    srv.serve_forever()
