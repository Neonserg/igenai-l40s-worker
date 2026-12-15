"""
End-to-End Benchmark Client for our RunPod Serverless L40S Endpoint.
Tests all 3 pipelines using real workspace inputs:
  1. Health & Cold Start check
  2. Warmup (initial download to Network Volume + VRAM load)
  3. v2 Scene (DA3METRIC-LARGE + GeoCalib + SAM 2.1 + KeypointRCNN) on bench/scenes/truck
  4. ML-SHARP (photo -> 3DGS .ply) on sharp_test_output/packing_worker.jpg & truck_unloading.jpg
  5. Difix3D+ (nvidia/difix_ref) single frame & 6-frame batch on sharp_test_output/renders/*
  6. Cost & balance summary (before vs after)
"""
import base64
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = ROOT.parent
ENV_FILE = WORKSPACE / ".env.runpod"
STATE_FILE = ROOT / ".runpod_state.json"
OUT_DIR = ROOT / "benchmark_results"
OUT_DIR.mkdir(exist_ok=True)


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
        headers={"Authorization": f"Bearer {key}", "User-Agent": "igenai-bench/1.0"},
    )
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode())


def run_job(key, ep_id, payload, label="job", timeout_s=600):
    t0 = time.perf_counter()
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "User-Agent": "igenai-bench/1.0",
    }
    req = urllib.request.Request(
        f"https://api.runpod.ai/v2/{ep_id}/run",
        # policy.ttl: job self-expires (incl. queue time) so an orphaned job can't keep waking workers for 24h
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
            headers={"Authorization": f"Bearer {key}", "User-Agent": "igenai-bench/1.0"},
        )
        with urllib.request.urlopen(sreq, timeout=30) as r:
            st = json.loads(r.read().decode())
        status = st.get("status")
        if status != last_status:
            print(f"[{label}] {status} (+{time.perf_counter() - t0:.1f}s)", flush=True)
            last_status = status
        if status in ("COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT"):
            wall_s = round(time.perf_counter() - t0, 2)
            st["_client_wall_s"] = wall_s
            return st
        time.sleep(1.0)


def b64_file(path):
    return base64.b64encode(Path(path).read_bytes()).decode("ascii")


def main():
    key, ep_id = load_config()
    bal_before = get_balance(key)
    print(f"=== L40S RunPod Benchmark | Endpoint: {ep_id} | Balance: ${bal_before['balanceAmount']:.4f} ===", flush=True)

    report = {"endpoint_id": ep_id, "balance_before": bal_before, "runs": []}

    def record(name, res):
        out = res.get("output") or {}
        rec = {
            "name": name,
            "status": res.get("status"),
            "delayTime_ms": res.get("delayTime"),
            "executionTime_ms": res.get("executionTime"),
            "client_wall_s": res.get("_client_wall_s"),
            "ok": out.get("ok"),
            "gpu": out.get("gpu"),
            "error": out.get("error") or res.get("error"),
        }
        # Strip large binary payloads from report summary
        meta = {k: v for k, v in out.items() if k not in ("fit", "ply_gzip_b64", "ply_b64", "results")}
        if "results" in out:
            meta["results_summary"] = [
                {k: v for k, v in r.items() if k != "image_b64"} for r in out["results"]
            ]
        rec["meta"] = meta
        report["runs"].append(rec)
        print(f"--> [{name}] status={rec['status']} delay={rec['delayTime_ms']}ms exec={rec['executionTime_ms']}ms wall={rec['client_wall_s']}s", flush=True)
        if not rec["ok"]:
            print(f"    ERROR: {rec['error']}", flush=True)
        return out

    # 1. Health (cold start!)
    h = record("1_health_cold", run_job(key, ep_id, {"action": "health"}, "health_cold", timeout_s=420))
    if not h.get("ok"):
        (OUT_DIR / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        sys.exit(1)

    # 2. Warmup all 3 model groups (downloads onto /runpod-volume + loads into L40S VRAM)
    record("2_warmup_all", run_job(key, ep_id, {"action": "warmup", "models": ["v2", "sharp", "difix"], "sam": "small"}, "warmup_all", timeout_s=600))

    # 3. v2 Scene (2 warm runs on bench/scenes/truck)
    truck_img = WORKSPACE / "bench" / "scenes" / "truck" / "original.jpg"
    truck_expanded = json.loads((WORKSPACE / "bench" / "scenes" / "truck" / "model-answer.json").read_text(encoding="utf-8"))
    truck_b64 = b64_file(truck_img)
    for i in (1, 2):
        out_v2 = record(f"3_v2_scene_run{i}", run_job(key, ep_id, {
            "action": "v2_scene",
            "image_b64": truck_b64,
            "expanded": truck_expanded,
            "sam": "small",
            "return_fit": (i == 1),
        }, f"v2_scene_{i}"))
        if i == 1 and out_v2.get("fit"):
            (OUT_DIR / "truck_fit_l40s.json").write_text(json.dumps(out_v2["fit"]), encoding="utf-8")

    # 4. ML-SHARP (2 warm runs: packing_worker.jpg & truck_unloading.jpg)
    worker_jpg = WORKSPACE / "sharp_test_output" / "packing_worker.jpg"
    truck_jpg = WORKSPACE / "sharp_test_output" / "truck_unloading.jpg"
    record("4_sharp_worker", run_job(key, ep_id, {
        "action": "sharp",
        "image_b64": b64_file(worker_jpg),
        "return_ply": False,
    }, "sharp_worker"))
    record("4_sharp_truck", run_job(key, ep_id, {
        "action": "sharp",
        "image_b64": b64_file(truck_jpg),
        "return_ply": False,
    }, "sharp_truck"))

    # 5. Difix3D+ (1 single frame + 1 batch of 6 frames!)
    renders = WORKSPACE / "sharp_test_output" / "renders"
    single_out = record("5_difix_single", run_job(key, ep_id, {
        "action": "difix",
        "id": "truck_right",
        "image_b64": b64_file(renders / "truck_right.png"),
        "ref_image_b64": b64_file(truck_jpg),
        "format": "JPEG",
        "quality": 92,
        "return_images": True,
    }, "difix_single"))
    if single_out.get("results") and single_out["results"][0].get("image_b64"):
        (OUT_DIR / "difix_truck_right_l40s.jpg").write_bytes(base64.b64decode(single_out["results"][0]["image_b64"]))

    batch_jobs = [
        ("truck_right", renders / "truck_right.png", truck_jpg),
        ("truck_push", renders / "truck_push.png", truck_jpg),
        ("truck_wide", renders / "truck_wide.png", truck_jpg),
        ("worker_left", renders / "worker_left.png", worker_jpg),
        ("worker_right", renders / "worker_right.png", worker_jpg),
        ("worker_wide", renders / "worker_wide.png", worker_jpg),
    ]
    batch_items = [
        {"id": jid, "image_b64": b64_file(img_p), "ref_image_b64": b64_file(ref_p)}
        for jid, img_p, ref_p in batch_jobs
    ]
    record("5_difix_batch6", run_job(key, ep_id, {
        "action": "difix",
        "items": batch_items,
        "format": "JPEG",
        "quality": 92,
        "return_images": False,
    }, "difix_batch6"))

    # 6. Final health + VRAM + balance
    record("6_health_final", run_job(key, ep_id, {"action": "health"}, "health_final"))
    bal_after = get_balance(key)
    report["balance_after"] = bal_after
    report["spent_usd"] = round(bal_before["balanceAmount"] - bal_after["balanceAmount"], 5)

    out_path = OUT_DIR / "report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== DONE! Spent: ${report['spent_usd']:.5f} | Report saved to {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
