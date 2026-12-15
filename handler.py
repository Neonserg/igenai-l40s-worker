"""
RunPod Serverless Unified L40S Handler.
Supervises two local persistent warm daemons sharing one NVIDIA L40S (48 GB VRAM):
  - worker_v2.py (127.0.0.1:8001, /opt/venv-v2): DA3METRIC-LARGE + GeoCalib + SAM 2.1 + KeypointRCNN
  - worker_sharp_difix.py (127.0.0.1:8002, /opt/venv-sharp): ML-SHARP + Difix3D+

Actions supported in job["input"]["action"]:
  - "health"   : GPU info, VRAM, Network Volume status, daemon health
  - "warmup"   : Preload models onto /runpod-volume and L40S VRAM
  - "v2_scene" : Run live v2 3D scene reconstruction
  - "sharp"    : Run Apple ML-SHARP (photo -> 3DGS .ply)
  - "difix"    : Run NVIDIA Difix3D+ (single or batch novel-view cleanup)
"""
import base64
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import requests
import runpod
import torch

BOOT_T0 = time.perf_counter()

VOLUME_ROOT = Path("/runpod-volume") if Path("/runpod-volume").exists() else Path("/tmp/model_cache")
MODELS_DIR = VOLUME_ROOT / "models"
TORCH_DIR = VOLUME_ROOT / "torch_cache"

# Keep HF_HOME / modules cache on local NVMe (/tmp) because RunPod Global Volumes are FUSE/object-storage
# and break POSIX symlinks + chmod used by HuggingFace Hub cache. Persistent models live as plain files in MODELS_DIR.
HF_V2_DIR = Path("/tmp/hf_v2")
HF_DIFIX_DIR = Path("/tmp/hf_difix")

for d in (MODELS_DIR, TORCH_DIR, HF_V2_DIR, HF_DIFIX_DIR):
    d.mkdir(parents=True, exist_ok=True)

V2_URL = "http://127.0.0.1:8001"
SHARP_URL = "http://127.0.0.1:8002"

PROCS = {}


def gpu_info():
    if not torch.cuda.is_available():
        return {"available": False}
    props = torch.cuda.get_device_properties(0)
    free_b, total_b = torch.cuda.mem_get_info(0)
    return {
        "available": True,
        "name": torch.cuda.get_device_name(0),
        "total_vram_gb": round(total_b / 1e9, 2),
        "used_vram_gb": round((total_b - free_b) / 1e9, 2),
        "free_vram_gb": round(free_b / 1e9, 2),
        "cuda_version": torch.version.cuda,
        "sm_count": props.multi_processor_count,
    }


def start_daemon(name, python_bin, script_path, port, hf_dir):
    if name in PROCS and PROCS[name].poll() is None:
        return
    env = os.environ.copy()
    env["MODELS_DIR"] = str(MODELS_DIR)
    env["HF_HOME"] = str(hf_dir)
    env["HUGGINGFACE_HUB_CACHE"] = str(hf_dir / "hub")
    env["TORCH_HOME"] = str(TORCH_DIR)
    env["XDG_CACHE_HOME"] = f"/tmp/xdg_cache_{name}"
    # Global Volume forbids chmod/copystat -> dynamic remote-code modules (difix_ref UNet) must live on local disk
    env["HF_MODULES_CACHE"] = f"/tmp/hf_modules_{name}"
    if name == "v2":
        env["V2_PORT"] = str(port)
    else:
        env["SHARP_PORT"] = str(port)

    print(f"[handler] Starting daemon {name}: {python_bin} {script_path}", flush=True)
    p = subprocess.Popen([python_bin, "-u", script_path], env=env)
    PROCS[name] = p

    url = f"http://127.0.0.1:{port}/health"
    deadline = time.time() + 60
    while time.time() < deadline:
        if p.poll() is not None:
            raise RuntimeError(f"Daemon {name} exited prematurely with code {p.returncode}")
        try:
            r = requests.get(url, timeout=2)
            if r.status_code == 200:
                print(f"[handler] Daemon {name} ready on :{port}", flush=True)
                return
        except Exception:
            pass
        time.sleep(0.3)
    raise RuntimeError(f"Daemon {name} failed to become healthy within 60s")


def ensure_daemons():
    start_daemon("v2", "/opt/venv-v2/bin/python", "/app/worker_v2.py", 8001, HF_V2_DIR)
    start_daemon("sharp", "/opt/venv-sharp/bin/python", "/app/worker_sharp_difix.py", 8002, HF_DIFIX_DIR)


def forward_json(base_url, path, payload, timeout=600):
    r = requests.post(f"{base_url}{path}", json=payload, timeout=timeout)
    data = r.json()
    if r.status_code >= 400:
        return {"ok": False, "status": r.status_code, **data}
    return data


def handler(job):
    t0 = time.perf_counter()
    inp = job.get("input") or {}
    action = inp.get("action", "health")

    try:
        ensure_daemons()
    except Exception as e:
        return {"ok": False, "error": f"Daemon startup failed: {e}", "gpu": gpu_info()}

    if action == "health":
        h_v2 = requests.get(f"{V2_URL}/health", timeout=10).json()
        h_sharp = requests.get(f"{SHARP_URL}/health", timeout=10).json()
        vol_files = []
        if VOLUME_ROOT.exists():
            try:
                vol_files = [p.name for p in VOLUME_ROOT.iterdir()][:20]
            except Exception:
                pass
        return {
            "ok": True,
            "action": "health",
            "uptime_s": round(time.perf_counter() - BOOT_T0, 1),
            "volume_mounted": Path("/runpod-volume").exists(),
            "volume_root": str(VOLUME_ROOT),
            "volume_entries": vol_files,
            "gpu": gpu_info(),
            "daemons": {"v2": h_v2, "sharp_difix": h_sharp},
        }

    if action == "warmup":
        targets = inp.get("models", ["v2", "sharp", "difix"])
        sam = inp.get("sam", "small")
        out = {}
        if "v2" in targets:
            out["v2"] = forward_json(V2_URL, "/warmup", {"sam": sam})
        sd_targets = [m for m in targets if m in ("sharp", "difix")]
        if sd_targets:
            out["sharp_difix"] = forward_json(SHARP_URL, "/warmup", {"models": sd_targets})
        return {
            "ok": True,
            "action": "warmup",
            "total_s": round(time.perf_counter() - t0, 2),
            "gpu": gpu_info(),
            "details": out,
        }

    if action == "v2_scene":
        res = forward_json(V2_URL, "/v2_scene", inp)
        res["action"] = "v2_scene"
        res["gpu"] = gpu_info()
        return res

    if action == "video_3dgs":
        ret_fmt = str(inp.get("return_format", "splat")).lower()
        if ret_fmt == "spz":
            export_id = uuid.uuid4().hex
            exports_dir = VOLUME_ROOT / "exports"
            exports_dir.mkdir(parents=True, exist_ok=True)
            out_spz_path = exports_dir / f"{export_id}.spz"
            fwd_inp = dict(inp)
            fwd_inp["out_export_path"] = str(out_spz_path)
            res = forward_json(V2_URL, "/video_3dgs", fwd_inp, timeout=600)
            res["action"] = "video_3dgs"
            res["gpu"] = gpu_info()
            if not res.get("ok") or not out_spz_path.exists():
                return res
            spz_bytes = out_spz_path.stat().st_size
            chunk_bytes = int(inp.get("chunk_bytes", 10_000_000))
            res["spz_bytes"] = spz_bytes
            if spz_bytes <= 13_000_000:
                res["spz_b64"] = base64.b64encode(out_spz_path.read_bytes()).decode("ascii")
                out_spz_path.unlink(missing_ok=True)
            else:
                num_chunks = (spz_bytes + chunk_bytes - 1) // chunk_bytes
                with out_spz_path.open("rb") as f:
                    c0 = f.read(chunk_bytes)
                res["export_id"] = export_id
                res["export_ext"] = "spz"
                res["chunk_bytes"] = chunk_bytes
                res["num_chunks"] = num_chunks
                res["chunk_0_b64"] = base64.b64encode(c0).decode("ascii")
            return res
        res = forward_json(V2_URL, "/video_3dgs", inp, timeout=600)
        res["action"] = "video_3dgs"
        res["gpu"] = gpu_info()
        return res

    if action == "anysplat":
        out_format = str(inp.get("out_format", "spz")).lower()
        return_splat = bool(inp.get("return_splat", True))
        if out_format == "spz" and return_splat:
            export_id = uuid.uuid4().hex
            exports_dir = VOLUME_ROOT / "exports"
            exports_dir.mkdir(parents=True, exist_ok=True)
            out_spz_path = exports_dir / f"{export_id}.spz"
            fwd_inp = dict(inp)
            fwd_inp["out_export_path"] = str(out_spz_path)
            res = forward_json(V2_URL, "/anysplat", fwd_inp, timeout=600)
            res["action"] = "anysplat"
            res["gpu"] = gpu_info()
            if not res.get("ok") or not out_spz_path.exists():
                return res
            spz_bytes = out_spz_path.stat().st_size
            chunk_bytes = int(inp.get("chunk_bytes", 10_000_000))
            res["spz_bytes"] = spz_bytes
            if spz_bytes <= 13_000_000:
                res["spz_b64"] = base64.b64encode(out_spz_path.read_bytes()).decode("ascii")
                out_spz_path.unlink(missing_ok=True)
            else:
                num_chunks = (spz_bytes + chunk_bytes - 1) // chunk_bytes
                with out_spz_path.open("rb") as f:
                    c0 = f.read(chunk_bytes)
                res["export_id"] = export_id
                res["export_ext"] = "spz"
                res["chunk_bytes"] = chunk_bytes
                res["num_chunks"] = num_chunks
                res["chunk_0_b64"] = base64.b64encode(c0).decode("ascii")
            return res
        res = forward_json(V2_URL, "/anysplat", inp, timeout=600)
        res["action"] = "anysplat"
        res["gpu"] = gpu_info()
        return res

    if action == "sharp":
        res = forward_json(SHARP_URL, "/sharp", inp)
        res["action"] = "sharp"
        res["gpu"] = gpu_info()
        return res

    if action == "sharp_pano":
        res = forward_json(SHARP_URL, "/sharp_pano", inp, timeout=300)
        res["action"] = "sharp_pano"
        res["gpu"] = gpu_info()
        return res

    if action == "sharp_pano_ultra":
        # Full 4-stage ultra quality 360-deg panorama pipeline on L40S:
        #   1. RealESRGAN 4x AI upscale -> 10-face ring8 Apple ML-SHARP -> feathering + floater filter
        #   2. gsplat 1.5.3 renders 8 off-center parallax views
        #   3. NVIDIA Difix3D+ repairs disocclusions/halos on the 8 parallax views
        #   4. gsplat 1.5.3 fine-tunes all ~4M Gaussians on 10x 4K origin + 8x Difix views -> Niantic SPZ v2
        work_dir = Path(tempfile.mkdtemp(prefix="pano_ultra_"))
        try:
            export_id = uuid.uuid4().hex
            exports_dir = VOLUME_ROOT / "exports"
            exports_dir.mkdir(parents=True, exist_ok=True)
            out_spz_path = exports_dir / f"{export_id}.spz"

            # Stage 1: RealESRGAN 4x + Apple ML-SHARP (10 faces)
            s1 = forward_json(SHARP_URL, "/sharp_pano_init", {
                "image_b64": inp["image_b64"],
                "work_dir": str(work_dir),
                "upscale_4x": bool(inp.get("upscale_4x", True)),
                "upscale_scale": float(inp.get("upscale_scale", 0.0)),
                "face_size": int(inp.get("face_size", 1024)),
                "face_fov_deg": float(inp.get("face_fov_deg", 96.0)),
                "pole_fov_deg": float(inp.get("pole_fov_deg", 104.0)),
                "align_scales": bool(inp.get("align_scales", True)),
                "min_opacity": float(inp.get("min_opacity", 0.01)),
            }, timeout=300)
            if not s1.get("ok"):
                return {"ok": False, "stage": "1_sharp_init", "details": s1, "gpu": gpu_info()}

            # Stage 2: optional gsplat novel parallax render + Difix3D+ repair
            use_difix = bool(inp.get("use_difix", False))
            s2 = None
            s3 = None
            if use_difix:
                s2 = forward_json(V2_URL, "/pano_gsplat_render_novel", {
                    "work_dir": str(work_dir),
                    "shift_m": float(inp.get("shift_m", 0.30)),
                    "novel_size": int(inp.get("novel_size", 768)),
                }, timeout=120)
                if not s2.get("ok"):
                    return {"ok": False, "stage": "2_gsplat_novel", "s1": s1, "details": s2, "gpu": gpu_info()}

                # Stage 3: Difix3D+ repairs disocclusions on the 8 shifted views
                s3 = forward_json(SHARP_URL, "/difix_dir", {
                    "work_dir": str(work_dir),
                    "prompt": inp.get("difix_prompt", "remove degradation"),
                    "timestep": int(inp.get("difix_timestep", 199)),
                }, timeout=300)
                if not s3.get("ok"):
                    return {"ok": False, "stage": "3_difix", "s1": s1, "s2": s2, "details": s3, "gpu": gpu_info()}

            # Stage 4: optional gsplat fine-tuning + 3D hole-fill + Niantic SPZ v2 export
            s4 = forward_json(V2_URL, "/pano_gsplat_refine", {
                "work_dir": str(work_dir),
                "out_spz_path": str(out_spz_path),
                "refine_steps": int(inp.get("refine_steps", 0)),
                "novel_weight": float(inp.get("novel_weight", 0.35)),
                "min_opacity": float(inp.get("min_opacity", 0.008)),
                "fill_holes": bool(inp.get("fill_holes", True)),
            }, timeout=360)
            if not s4.get("ok"):
                return {"ok": False, "stage": "4_gsplat_refine", "s1": s1, "s2": s2, "s3": s3, "details": s4, "gpu": gpu_info()}

            return_spz = bool(inp.get("return_spz", True))
            chunk_bytes = int(inp.get("chunk_bytes", 10_000_000))
            spz_bytes = out_spz_path.stat().st_size

            resp = {
                "ok": True,
                "action": "sharp_pano_ultra",
                "wall_s": round(time.perf_counter() - t0, 3),
                "spz_bytes": spz_bytes,
                "stage1_esrgan_sharp": s1,
                "stage2_gsplat_novel": s2,
                "stage3_difix": s3,
                "stage4_gsplat_refine": s4,
                "gpu": gpu_info(),
            }
            if return_spz:
                if spz_bytes <= 13_000_000:
                    resp["spz_b64"] = base64.b64encode(out_spz_path.read_bytes()).decode("ascii")
                    out_spz_path.unlink(missing_ok=True)
                else:
                    num_chunks = (spz_bytes + chunk_bytes - 1) // chunk_bytes
                    with out_spz_path.open("rb") as f:
                        c0 = f.read(chunk_bytes)
                    resp["export_id"] = export_id
                    resp["export_ext"] = "spz"
                    resp["chunk_bytes"] = chunk_bytes
                    resp["num_chunks"] = num_chunks
                    resp["chunk_0_b64"] = base64.b64encode(c0).decode("ascii")
            else:
                out_spz_path.unlink(missing_ok=True)
            return resp
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    if action == "fetch_chunk":
        export_id = str(inp.get("export_id", ""))
        if not export_id or not export_id.isalnum():
            return {"ok": False, "error": "Invalid export_id"}
        ext = str(inp.get("ext", "splat.gz"))
        if ext not in ("splat.gz", "spz"):
            return {"ok": False, "error": "Invalid ext"}
        idx = int(inp.get("chunk_index", 0))
        chunk_bytes = int(inp.get("chunk_bytes", 10_000_000))
        cleanup = bool(inp.get("cleanup", False))
        p = VOLUME_ROOT / "exports" / f"{export_id}.{ext}"
        if not p.exists():
            return {"ok": False, "error": f"Export {export_id}.{ext} not found"}
        total_bytes = p.stat().st_size
        offset = idx * chunk_bytes
        with p.open("rb") as f:
            f.seek(offset)
            data = f.read(chunk_bytes)
        if cleanup:
            try:
                p.unlink()
            except Exception:
                pass
        return {
            "ok": True,
            "action": "fetch_chunk",
            "export_id": export_id,
            "chunk_index": idx,
            "bytes": len(data),
            "total_bytes": total_bytes,
            "chunk_b64": base64.b64encode(data).decode("ascii"),
        }

    if action == "difix":
        res = forward_json(SHARP_URL, "/difix", inp)
        res["action"] = "difix"
        res["gpu"] = gpu_info()
        return res

    return {"ok": False, "error": f"Unknown action: {action}. Expected: health, warmup, v2_scene, video_3dgs, sharp, sharp_pano, difix"}


if __name__ == "__main__":
    print(f"[handler] Booting unified L40S worker | volume={VOLUME_ROOT} | gpu={gpu_info()}", flush=True)
    ensure_daemons()
    # Optional background/boot preload if PRELOAD_MODELS env is set (e.g. "v2,sharp,difix")
    preload = [x.strip() for x in os.environ.get("PRELOAD_MODELS", "").split(",") if x.strip()]
    if preload:
        print(f"[handler] PRELOAD_MODELS={preload}", flush=True)
        handler({"input": {"action": "warmup", "models": preload}})
    runpod.serverless.start({"handler": handler})
