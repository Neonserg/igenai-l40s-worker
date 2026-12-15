"""
Client for Apple ML-SHARP 360° ULTRA pipeline on RunPod Serverless L40S:
  1. RealESRGAN_x4plus 4x AI upscale (1024x512 -> 4096x2048, 360-deg wrap padding)
  2. 10-face ring8 Apple ML-SHARP (GPU eigh) + depth alignment + 2-deg feathering + floater filter
  3. gsplat 1.5.3 novel parallax render (8 views) -> NVIDIA Difix3D+ occlusion/halo repair
  4. gsplat 1.5.3 fine-tuning (300 steps on 10x 4K origin + 8x Difix views) -> Niantic SPZ v2 export
Measures every stage's timing, VRAM, RAM, PSNR improvement, SPZ size, and exact USD cost.
"""
import argparse
import base64
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = ROOT.parent
ENV_FILE = WORKSPACE / ".env.runpod"
STATE_FILE = ROOT / ".runpod_state.json"


def load_config():
    env = {}
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()
    state = json.loads(STATE_FILE.read_text(encoding="utf-8"))
    return env["RUNPOD_API_KEY"], state["endpoint_id"]


def get_balance(key):
    req = urllib.request.Request(
        "https://api.runpod.io/v2/billing/balance",
        headers={"Authorization": f"Bearer {key}", "User-Agent": "igenai-ultra/1.0"},
    )
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode())


def run_job(key, ep_id, payload, label="job", timeout_s=600):
    t0 = time.perf_counter()
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "User-Agent": "igenai-ultra/1.0",
    }
    req = urllib.request.Request(
        f"https://api.runpod.ai/v2/{ep_id}/run",
        data=json.dumps({"input": payload, "policy": {"ttl": (timeout_s + 60) * 1000}}).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        sub = json.loads(r.read().decode())
    job_id = sub["id"]
    print(f"[{label}] Submitted job {job_id}...", flush=True)

    last_status = None
    while True:
        if time.perf_counter() - t0 > timeout_s:
            raise TimeoutError(f"[{label}] Timed out after {timeout_s}s (job {job_id})")
        sreq = urllib.request.Request(
            f"https://api.runpod.ai/v2/{ep_id}/status/{job_id}",
            headers={"Authorization": f"Bearer {key}", "User-Agent": "igenai-ultra/1.0"},
        )
        with urllib.request.urlopen(sreq, timeout=30) as r:
            st = json.loads(r.read().decode())
        status = st.get("status")
        if status != last_status:
            print(f"[{label}] {status} (+{time.perf_counter() - t0:.1f}s)", flush=True)
            last_status = status
        if status in ("COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT"):
            st["_client_wall_s"] = round(time.perf_counter() - t0, 2)
            return st
        time.sleep(1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out-dir", default=str(WORKSPACE / "sharp_test_output" / "pano_living_room"))
    ap.add_argument("--out-name", default="panorama_sharp_360_ultra.spz")
    ap.add_argument("--report-name", default="benchmark_report_ultra.json")
    ap.add_argument("--refine-steps", type=int, default=0)
    ap.add_argument("--upscale-scale", type=float, default=0.0)
    ap.add_argument("--face-size", type=int, default=1024)
    ap.add_argument("--no-difix", action="store_true")
    ap.add_argument("--also-warm", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_b64 = base64.b64encode(Path(args.image).read_bytes()).decode("ascii")

    key, ep_id = load_config()
    bal_before = get_balance(key)
    print(f"=== Apple ML-SHARP 360° ULTRA (4x ESRGAN + 10-face SHARP + Difix3D+ + gsplat {args.refine_steps}st + SPZ v2) | EP: {ep_id} | Balance: ${bal_before['balanceAmount']:.5f} ===", flush=True)

    res1 = run_job(key, ep_id, {
        "action": "sharp_pano_ultra",
        "image_b64": img_b64,
        "upscale_4x": True,
        "upscale_scale": args.upscale_scale,
        "face_size": args.face_size,
        "use_difix": (not args.no_difix),
        "refine_steps": args.refine_steps,
        "return_spz": True,
    }, label="sharp_pano_ultra", timeout_s=600)

    out1 = res1.get("output") or {}
    if res1.get("status") != "COMPLETED" or not out1.get("ok"):
        print("RUN 1 FAILED:", json.dumps(res1, indent=2)[:2500], flush=True)
        sys.exit(1)

    spz_path = out_dir / args.out_name
    spz_b64 = out1.pop("spz_b64", None)
    chunk0_b64 = out1.pop("chunk_0_b64", None)
    chunk_times = []
    if spz_b64:
        spz_bytes = base64.b64decode(spz_b64)
        spz_path.write_bytes(spz_bytes)
        print(f"Saved {spz_path} ({len(spz_bytes)/1e6:.2f} MB SPZ inline)", flush=True)
    elif chunk0_b64 and out1.get("export_id"):
        export_id = out1["export_id"]
        ext = out1.get("export_ext", "spz")
        num_chunks = int(out1["num_chunks"])
        chunk_bytes = int(out1["chunk_bytes"])
        parts = [base64.b64decode(chunk0_b64)]
        print(f"Downloading {num_chunks} SPZ chunks (export_id={export_id})...", flush=True)
        for ci in range(1, num_chunks):
            cres = run_job(key, ep_id, {
                "action": "fetch_chunk",
                "export_id": export_id,
                "ext": ext,
                "chunk_index": ci,
                "chunk_bytes": chunk_bytes,
                "cleanup": (ci == num_chunks - 1),
            }, label=f"spz_chunk_{ci}/{num_chunks-1}", timeout_s=120)
            cout = cres.get("output") or {}
            if cres.get("status") != "COMPLETED" or not cout.get("ok"):
                raise RuntimeError(f"Chunk {ci} failed: {cres}")
            parts.append(base64.b64decode(cout["chunk_b64"]))
            chunk_times.append(cres.get("executionTime"))
        spz_bytes = b"".join(parts)
        spz_path.write_bytes(spz_bytes)
        print(f"Saved {spz_path} ({len(spz_bytes)/1e6:.2f} MB SPZ from {num_chunks} chunks)", flush=True)

    report = {
        "endpoint_id": ep_id,
        "balance_before": bal_before,
        "spz_path": str(spz_path),
        "chunk_exec_ms": chunk_times,
        "run1": {
            "status": res1.get("status"),
            "delayTime_ms": res1.get("delayTime"),
            "executionTime_ms": res1.get("executionTime"),
            "client_wall_s": res1.get("_client_wall_s"),
            "output": out1,
        },
    }

    if args.also_warm:
        res2 = run_job(key, ep_id, {
            "action": "sharp_pano_ultra",
            "image_b64": img_b64,
            "upscale_4x": True,
            "face_size": 1024,
            "use_difix": (not args.no_difix),
            "refine_steps": args.refine_steps,
            "fill_holes": True,
            "return_spz": False,
        }, label="sharp_pano_ultra_warm", timeout_s=420)
        out2 = res2.get("output") or {}
        out2.pop("spz_b64", None)
        out2.pop("chunk_0_b64", None)
        report["run2_warm"] = {
            "status": res2.get("status"),
            "delayTime_ms": res2.get("delayTime"),
            "executionTime_ms": res2.get("executionTime"),
            "client_wall_s": res2.get("_client_wall_s"),
            "output": out2,
        }

    time.sleep(3)
    bal_after = get_balance(key)
    report["balance_after"] = bal_after
    report["spent_usd"] = round(bal_before["balanceAmount"] - bal_after["balanceAmount"], 6)

    rep_path = out_dir / args.report_name
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== DONE! Report saved to {rep_path} | Balance delta: ${report['spent_usd']:.6f} ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
