"""
Persistent Warm GPU Daemon #2 (runs inside /opt/venv-sharp, port 8002):
  - Apple ML-SHARP (single photo -> 3D Gaussian Splat .ply)
  - NVIDIA Difix3D+ (nvidia/difix_ref, 1-step novel-view restoration with reference image)
Models are lazy-loaded on first request (or /warmup) and kept resident in VRAM on L40S.
"""
import base64
import gzip
import io
import json
import os
import sys
import tempfile
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, "/app/vendor/Difix3D/src")

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import diffusers.loaders
if not hasattr(diffusers.loaders, "FromOriginalVAEMixin"):
    diffusers.loaders.FromOriginalVAEMixin = diffusers.loaders.FromOriginalModelMixin

from pipeline_difix import DifixPipeline
from sharp.models import PredictorParams, create_predictor
from sharp.utils import io as sharp_io
from sharp.utils.gaussians import save_ply, unproject_gaussians

DEFAULT_MODEL_URL = "https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt"


@torch.no_grad()
def predict_image(predictor, image: np.ndarray, f_px: float, device: torch.device):
    """Predict metric 3D Gaussians from an RGB image (without importing sharp.cli.render / gsplat)."""
    internal_shape = (1536, 1536)
    image_pt = torch.from_numpy(image.copy()).float().to(device).permute(2, 0, 1) / 255.0
    _, height, width = image_pt.shape
    disparity_factor = torch.tensor([f_px / width], device=device, dtype=torch.float32)
    image_resized_pt = F.interpolate(
        image_pt[None],
        size=(internal_shape[1], internal_shape[0]),
        mode="bilinear",
        align_corners=True,
    )
    gaussians_ndc = predictor(image_resized_pt, disparity_factor)
    intrinsics = torch.tensor(
        [[f_px, 0, width / 2, 0], [0, f_px, height / 2, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        dtype=torch.float32,
        device=device,
    )
    intrinsics_resized = intrinsics.clone()
    intrinsics_resized[0] *= internal_shape[0] / width
    intrinsics_resized[1] *= internal_shape[1] / height
    return unproject_gaussians(gaussians_ndc, torch.eye(4, device=device), intrinsics_resized, internal_shape)

PORT = int(os.environ.get("SHARP_PORT", "8002"))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
MODELS_DIR = Path(os.environ.get("MODELS_DIR", "/tmp/model_cache/models"))
MODELS_DIR.mkdir(parents=True, exist_ok=True)

LOCK = threading.Lock()
STATE = {
    "sharp": None,
    "difix": None,
}


def get_vram_gb():
    if not torch.cuda.is_available():
        return {"allocated_gb": 0.0, "reserved_gb": 0.0}
    return {
        "allocated_gb": round(torch.cuda.memory_allocated() / 1e9, 3),
        "reserved_gb": round(torch.cuda.memory_reserved() / 1e9, 3),
    }


def ensure_sharp():
    if STATE["sharp"] is None:
        t0 = time.perf_counter()
        ckpt_dir = MODELS_DIR / "sharp"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = ckpt_dir / "sharp_2572gikvuh.pt"
        if not ckpt_path.exists():
            print(f"[worker_sharp] Downloading SHARP checkpoint to {ckpt_path}...", flush=True)
            tmp_path = ckpt_path.with_suffix(".pt.part")
            torch.hub.download_url_to_file(DEFAULT_MODEL_URL, str(tmp_path), progress=False)
            tmp_path.replace(ckpt_path)
        print(f"[worker_sharp] Loading SHARP from {ckpt_path} onto {DEV}...", flush=True)
        sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        predictor = create_predictor(PredictorParams())
        predictor.load_state_dict(sd)
        predictor.eval().to(DEV)
        STATE["sharp"] = predictor
        print(f"[worker_sharp] SHARP ready in {time.perf_counter() - t0:.2f}s | VRAM={get_vram_gb()}", flush=True)
    return STATE["sharp"]


def ensure_difix():
    if STATE["difix"] is None:
        t0 = time.perf_counter()
        difix_dir = MODELS_DIR / "difix_ref"
        idx_file = difix_dir / "model_index.json"
        if not (idx_file.exists() and idx_file.stat().st_size > 10):
            from huggingface_hub import snapshot_download
            print(f"[worker_sharp] Downloading nvidia/difix_ref (plain files, no symlinks) to {difix_dir}...", flush=True)
            difix_dir.mkdir(parents=True, exist_ok=True)
            snapshot_download(
                repo_id="nvidia/difix_ref",
                local_dir=str(difix_dir),
                local_dir_use_symlinks=False,
            )
        print(f"[worker_sharp] Loading nvidia/difix_ref from {difix_dir} onto {DEV}...", flush=True)
        pipe = DifixPipeline.from_pretrained(
            str(difix_dir),
            torch_dtype=torch.float16 if DEV == "cuda" else torch.float32,
            trust_remote_code=True,
            local_files_only=True,
        )
        pipe.to(DEV)
        STATE["difix"] = pipe
        print(f"[worker_sharp] Difix3D+ ready in {time.perf_counter() - t0:.2f}s | VRAM={get_vram_gb()}", flush=True)
    return STATE["difix"]


def decode_pil(b64_str):
    raw = base64.b64decode(b64_str)
    return Image.open(io.BytesIO(raw)).convert("RGB")


def encode_pil(img, fmt="PNG", quality=92):
    buf = io.BytesIO()
    if fmt.upper() in ("JPG", "JPEG"):
        img.save(buf, format="JPEG", quality=quality)
    else:
        img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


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
                "sharp_loaded": STATE["sharp"] is not None,
                "difix_loaded": STATE["difix"] is not None,
                "vram": get_vram_gb(),
                "models_dir": str(MODELS_DIR),
            })
            return
        self._send(404, {"error": "Not found"})

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}

            if self.path == "/warmup":
                targets = body.get("models", ["sharp", "difix"])
                res = {}
                with LOCK:
                    if "sharp" in targets:
                        was = STATE["sharp"] is not None
                        t0 = time.perf_counter()
                        ensure_sharp()
                        res["sharp"] = {"was_loaded": was, "load_s": round(time.perf_counter() - t0, 2)}
                    if "difix" in targets:
                        was = STATE["difix"] is not None
                        t0 = time.perf_counter()
                        ensure_difix()
                        res["difix"] = {"was_loaded": was, "load_s": round(time.perf_counter() - t0, 2)}
                self._send(200, {"ok": True, "loaded": res, "vram": get_vram_gb()})
                return

            if self.path == "/sharp":
                image_b64 = body["image_b64"]
                focal_px_override = body.get("focal_px")
                return_ply = bool(body.get("return_ply", False))
                gzip_ply = bool(body.get("gzip_ply", True))

                with LOCK:
                    t_req = time.perf_counter()
                    was_warm = STATE["sharp"] is not None
                    t_l0 = time.perf_counter()
                    predictor = ensure_sharp()
                    load_s = round(time.perf_counter() - t_l0, 3)

                    with tempfile.TemporaryDirectory(prefix="sharp_") as tmp:
                        tmp_dir = Path(tmp)
                        img_path = tmp_dir / "input.jpg"
                        img_path.write_bytes(base64.b64decode(image_b64))
                        image, _, f_px = sharp_io.load_rgb(img_path)
                        if focal_px_override:
                            f_px = float(focal_px_override)
                        height, width = image.shape[:2]

                        if DEV == "cuda":
                            torch.cuda.synchronize()
                        t_inf = time.perf_counter()
                        gaussians = predict_image(predictor, image, f_px, torch.device(DEV))
                        if DEV == "cuda":
                            torch.cuda.synchronize()
                        inf_ms = round((time.perf_counter() - t_inf) * 1000.0, 1)

                        t_save = time.perf_counter()
                        ply_path = tmp_dir / "out.ply"
                        save_ply(gaussians, f_px, (height, width), ply_path)
                        ply_bytes = ply_path.read_bytes()
                        save_ms = round((time.perf_counter() - t_save) * 1000.0, 1)

                        num_gaussians = int(gaussians.mean_vectors.shape[1]) if gaussians.mean_vectors.ndim == 3 else int(gaussians.mean_vectors.shape[0])

                        resp = {
                            "ok": True,
                            "was_warm": was_warm,
                            "model_load_s": load_s,
                            "image_size": [width, height],
                            "focal_px": round(float(f_px), 2),
                            "num_gaussians": num_gaussians,
                            "ply_bytes": len(ply_bytes),
                            "inference_ms": inf_ms,
                            "save_ply_ms": save_ms,
                            "wall_s": round(time.perf_counter() - t_req, 3),
                            "vram": get_vram_gb(),
                        }
                        if return_ply:
                            if gzip_ply:
                                gz = gzip.compress(ply_bytes, compresslevel=3)
                                resp["ply_gzip_b64"] = base64.b64encode(gz).decode("ascii")
                                resp["ply_gzip_bytes"] = len(gz)
                            else:
                                resp["ply_b64"] = base64.b64encode(ply_bytes).decode("ascii")
                self._send(200, resp)
                return

            if self.path == "/difix":
                # Supports single item (image_b64 + ref_image_b64) OR batch items: [{id, image_b64, ref_image_b64}]
                prompt = body.get("prompt", "remove degradation")
                timestep = int(body.get("timestep", 199))
                out_format = body.get("format", "JPEG")
                quality = int(body.get("quality", 92))
                return_images = bool(body.get("return_images", True))

                if "items" in body:
                    items = body["items"]
                else:
                    items = [{
                        "id": body.get("id", "frame_0"),
                        "image_b64": body["image_b64"],
                        "ref_image_b64": body.get("ref_image_b64"),
                    }]

                with LOCK:
                    t_req = time.perf_counter()
                    was_warm = STATE["difix"] is not None
                    t_l0 = time.perf_counter()
                    pipe = ensure_difix()
                    load_s = round(time.perf_counter() - t_l0, 3)

                    results = []
                    total_inf_ms = 0.0
                    for idx, item in enumerate(items):
                        inp = decode_pil(item["image_b64"])
                        ref_b64 = item.get("ref_image_b64") or body.get("ref_image_b64")
                        ref = decode_pil(ref_b64).resize(inp.size, Image.Resampling.LANCZOS) if ref_b64 else None

                        if DEV == "cuda":
                            torch.cuda.synchronize()
                        ts = time.perf_counter()
                        with torch.inference_mode():
                            kwargs = dict(
                                image=inp,
                                num_inference_steps=1,
                                timesteps=[timestep],
                                guidance_scale=0.0,
                            )
                            if ref is not None:
                                kwargs["ref_image"] = ref
                            out_img = pipe(prompt, **kwargs).images[0]
                        if DEV == "cuda":
                            torch.cuda.synchronize()
                        dt_ms = round((time.perf_counter() - ts) * 1000.0, 1)
                        total_inf_ms += dt_ms

                        rec = {
                            "id": item.get("id", f"frame_{idx}"),
                            "size": list(out_img.size),
                            "inference_ms": dt_ms,
                        }
                        if return_images:
                            rec["image_b64"] = encode_pil(out_img, fmt=out_format, quality=quality)
                            rec["format"] = out_format
                        results.append(rec)

                    wall_s = round(time.perf_counter() - t_req, 3)
                    resp = {
                        "ok": True,
                        "was_warm": was_warm,
                        "model_load_s": load_s,
                        "count": len(results),
                        "total_inference_ms": round(total_inf_ms, 1),
                        "avg_inference_ms": round(total_inf_ms / max(len(results), 1), 1),
                        "wall_s": wall_s,
                        "results": results,
                        "vram": get_vram_gb(),
                    }
                self._send(200, resp)
                return

            self._send(404, {"error": f"Unknown path {self.path}"})
        except Exception as e:
            traceback.print_exc()
            self._send(500, {"ok": False, "error": str(e), "traceback": traceback.format_exc()[-1500:]})


if __name__ == "__main__":
    print(f"[worker_sharp] Listening on http://127.0.0.1:{PORT} | device={DEV} | MODELS_DIR={MODELS_DIR}", flush=True)
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    srv.serve_forever()
