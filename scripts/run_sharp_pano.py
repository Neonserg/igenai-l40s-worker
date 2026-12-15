"""
Run Apple ML-SHARP 360-degree panorama -> Gaussian Splat (.splat) on RunPod Serverless L40S
and measure all resources (cold/warm times, per-stage timings, peak VRAM, RAM, file sizes, USD cost).
"""
import argparse
import base64
import gzip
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
        headers={"Authorization": f"Bearer {key}", "User-Agent": "igenai-pano/1.0"},
    )
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode())


def run_job(key, ep_id, payload, label="job", timeout_s=420):
    t0 = time.perf_counter()
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "User-Agent": "igenai-pano/1.0",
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
            headers={"Authorization": f"Bearer {key}", "User-Agent": "igenai-pano/1.0"},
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
    ap.add_argument("--image", required=True, help="Path to 2:1 equirectangular panorama image")
    ap.add_argument("--out-dir", default=str(WORKSPACE / "sharp_test_output" / "pano_living_room"))
    ap.add_argument("--out-name", default="panorama_sharp_360.splat")
    ap.add_argument("--layout", default="ring8", choices=["ring8", "cube6"])
    ap.add_argument("--face-size", type=int, default=1024)
    ap.add_argument("--face-fov", type=float, default=96.0)
    ap.add_argument("--pole-fov", type=float, default=104.0)
    ap.add_argument("--max-gaussians", type=int, default=2_500_000)
    ap.add_argument("--min-opacity", type=float, default=0.01)
    ap.add_argument("--also-warm", action="store_true", help="Run a second warm pass to measure steady-state speed")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_path = Path(args.image)
    img_bytes = img_path.read_bytes()
    (out_dir / "panorama.jpg").write_bytes(img_bytes)
    img_b64 = base64.b64encode(img_bytes).decode("ascii")

    key, ep_id = load_config()
    bal_before = get_balance(key)
    print(f"=== Apple ML-SHARP 360° HD ({args.layout}, {args.max_gaussians:,} max) on RunPod L40S | EP: {ep_id} | Balance: ${bal_before['balanceAmount']:.5f} ===", flush=True)

    # Run 1
    res1 = run_job(key, ep_id, {
        "action": "sharp_pano",
        "image_b64": img_b64,
        "layout": args.layout,
        "face_size": args.face_size,
        "face_fov_deg": args.face_fov,
        "pole_fov_deg": args.pole_fov,
        "max_gaussians": args.max_gaussians,
        "min_opacity": args.min_opacity,
        "align_scales": True,
        "return_splat": True,
    }, label="sharp_pano_hd", timeout_s=420)

    out1 = res1.get("output") or {}
    if res1.get("status") != "COMPLETED" or not out1.get("ok"):
        print("RUN 1 FAILED:", json.dumps(res1, indent=2)[:2000], flush=True)
        sys.exit(1)

    # Assemble .splat file (inline or chunked via /runpod-volume/exports)
    splat_path = out_dir / args.out_name
    gz_b64 = out1.pop("splat_gzip_b64", None)
    chunk0_b64 = out1.pop("chunk_0_b64", None)
    chunk_times = []
    if gz_b64:
        gz_bytes = base64.b64decode(gz_b64)
        raw_splat = gzip.decompress(gz_bytes)
        splat_path.write_bytes(raw_splat)
        print(f"Saved {splat_path} ({len(raw_splat)/1e6:.2f} MB raw, {len(gz_bytes)/1e6:.2f} MB gz)", flush=True)
    elif chunk0_b64 and out1.get("export_id"):
        export_id = out1["export_id"]
        num_chunks = int(out1["num_chunks"])
        chunk_bytes = int(out1["chunk_bytes"])
        parts = [base64.b64decode(chunk0_b64)]
        print(f"Downloading {num_chunks} chunks (export_id={export_id})...", flush=True)
        for ci in range(1, num_chunks):
            cres = run_job(key, ep_id, {
                "action": "fetch_chunk",
                "export_id": export_id,
                "chunk_index": ci,
                "chunk_bytes": chunk_bytes,
                "cleanup": (ci == num_chunks - 1),
            }, label=f"chunk_{ci}/{num_chunks-1}", timeout_s=120)
            cout = cres.get("output") or {}
            if cres.get("status") != "COMPLETED" or not cout.get("ok"):
                raise RuntimeError(f"Chunk {ci} failed: {cres}")
            parts.append(base64.b64decode(cout["chunk_b64"]))
            chunk_times.append(cres.get("executionTime"))
        gz_bytes = b"".join(parts)
        raw_splat = gzip.decompress(gz_bytes)
        splat_path.write_bytes(raw_splat)
        print(f"Saved {splat_path} ({len(raw_splat)/1e6:.2f} MB raw, {len(gz_bytes)/1e6:.2f} MB gz from {num_chunks} chunks)", flush=True)

    report = {
        "endpoint_id": ep_id,
        "balance_before": bal_before,
        "splat_path": str(splat_path),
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
            "action": "sharp_pano",
            "image_b64": img_b64,
            "layout": args.layout,
            "face_size": args.face_size,
            "face_fov_deg": args.face_fov,
            "pole_fov_deg": args.pole_fov,
            "max_gaussians": args.max_gaussians,
            "min_opacity": args.min_opacity,
            "align_scales": True,
            "return_splat": False,
        }, label="sharp_pano_hd_warm", timeout_s=300)
        out2 = res2.get("output") or {}
        out2.pop("splat_gzip_b64", None)
        out2.pop("chunk_0_b64", None)
        report["run2_warm"] = {
            "status": res2.get("status"),
            "delayTime_ms": res2.get("delayTime"),
            "executionTime_ms": res2.get("executionTime"),
            "client_wall_s": res2.get("_client_wall_s"),
            "output": out2,
        }

    # Wait briefly for billing to settle, then check balance
    time.sleep(3)
    bal_after = get_balance(key)
    report["balance_after"] = bal_after
    report["spent_usd"] = round(bal_before["balanceAmount"] - bal_after["balanceAmount"], 6)

    rep_path = out_dir / "benchmark_report_hd.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== DONE! Report saved to {rep_path} | Balance delta: ${report['spent_usd']:.6f} ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
