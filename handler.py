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
import subprocess
import sys
import time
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
        res = forward_json(V2_URL, "/video_3dgs", inp, timeout=600)
        res["action"] = "video_3dgs"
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

    if action == "fetch_chunk":
        export_id = str(inp.get("export_id", ""))
        if not export_id or not export_id.isalnum():
            return {"ok": False, "error": "Invalid export_id"}
        idx = int(inp.get("chunk_index", 0))
        chunk_bytes = int(inp.get("chunk_bytes", 10_000_000))
        cleanup = bool(inp.get("cleanup", False))
        p = VOLUME_ROOT / "exports" / f"{export_id}.splat.gz"
        if not p.exists():
            return {"ok": False, "error": f"Export {export_id} not found"}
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
