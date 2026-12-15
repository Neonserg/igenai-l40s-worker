"""
RunPod Serverless L40S deployment manager (RunPod REST API v2).
Reads RUNPOD_API_KEY from ../../.env.runpod (never committed to git).

Usage:
  python scripts/runpod_deploy.py deploy --image ghcr.io/neonserg/igenai-l40s-worker:latest --dc EU-RO-1 --vol-gb 30
  python scripts/runpod_deploy.py status
  python scripts/runpod_deploy.py logs
  python scripts/runpod_deploy.py cleanup [--keep-volume]
"""
import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = ROOT.parent / ".env.runpod"
STATE_FILE = ROOT / ".runpod_state.json"
API_BASE = "https://api.runpod.io"


def load_env():
    env = {}
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip()
    if not env.get("RUNPOD_API_KEY"):
        raise RuntimeError(f"RUNPOD_API_KEY not found in {ENV_FILE}")
    return env


def api(method, path, body=None, key=None):
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "User-Agent": "igenai-l40s-manager/1.0",
    }
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(API_BASE + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, (json.loads(raw) if raw.strip() else {})
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"raw": raw}


def load_state():
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    return {}


def save_state(state):
    STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def cmd_deploy(args, env):
    key = env["RUNPOD_API_KEY"]
    state = load_state()

    # 1. Create or reuse Global Volume (multi-DC L40S) or regional Network Volume
    vol_id = state.get("volume_id")
    vol_kind = state.get("volume_kind", "global" if args.global_volume else "network")
    if vol_id:
        ep_check = f"/v2/global-volumes/{vol_id}" if vol_kind == "global" else f"/v2/network-volumes/{vol_id}"
        st, v = api("GET", ep_check, key=key)
        if st != 200:
            vol_id = None

    if not vol_id and not args.no_volume:
        if args.global_volume:
            print(f"[deploy] Creating Global Volume '{args.vol_name}' (multi-region, mounted at /runpod-volume)...", flush=True)
            st, res = api("POST", "/v2/global-volumes", {"name": args.vol_name}, key=key)
            if st in (200, 201):
                vol_id = res["id"]
                vol_kind = "global"
                state["volume_id"] = vol_id
                state["volume_kind"] = "global"
                save_state(state)
                print(f"[deploy] Created Global Volume: {vol_id}", flush=True)
            else:
                print(f"[deploy] Global Volume failed ({st}): {res} -> falling back to regional Network Volume", flush=True)

        if not vol_id:
            dcs = [args.dc] + [d for d in ["EU-RO-1", "EU-SE-1", "US-TX-3", "US-IL-1", "US-KS-2"] if d != args.dc]
            for dc in dcs:
                print(f"[deploy] Creating {args.vol_gb}GB Network Volume in {dc}...", flush=True)
                st, res = api("POST", "/v2/network-volumes", {
                    "name": args.vol_name,
                    "size": args.vol_gb,
                    "dataCenter": dc,
                }, key=key)
                if st in (200, 201):
                    vol_id = res["id"]
                    vol_kind = "network"
                    state["volume_id"] = vol_id
                    state["volume_kind"] = "network"
                    state["volume_dc"] = dc
                    state["volume_gb"] = args.vol_gb
                    save_state(state)
                    print(f"[deploy] Created Network Volume: {vol_id} ({dc}, {args.vol_gb} GB)", flush=True)
                    break
                else:
                    print(f"[deploy] DC {dc} failed ({st}): {res}", flush=True)
        if not vol_id:
            raise RuntimeError("Could not create Global or Network Volume")

    # 2. Create or update Serverless Endpoint on L40S
    ep_env = {}
    if env.get("HF_TOKEN"):
        ep_env["HF_TOKEN"] = env["HF_TOKEN"]

    gpu_cfg = {
        "pools": ["ADA_48_PRO"],
        "count": 1,
    }
    if not args.allow_any_ada48:
        # ADA_48_PRO also contains Blackwell MIG slices (sm_120) unsupported by torch 2.6+cu124 -> L40S only
        gpu_cfg["excludedTypes"] = [
            "NVIDIA L40",
            "NVIDIA RTX 6000 Ada Generation",
            "NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 2g.48gb",
        ]
        gpu_cfg["minCudaVersion"] = "12.4"

    payload = {
        "name": args.name,
        "image": args.image,
        "type": "QUEUE",
        "disk": args.disk_gb,
        "gpu": gpu_cfg,
        "scaling": {
            "type": "QUEUE_DELAY",
            "queueDelay": 4,
        },
        "workers": {
            "min": 0,
            "max": args.max_workers,
            "idleTimeout": args.idle_timeout,
        },
        "flashboot": "FLASHBOOT",
        "timeout": 600000,
    }
    if ep_env:
        payload["env"] = ep_env
    if vol_id:
        payload["mounts"] = {vol_kind: [{"volumeId": vol_id}]}

    ep_id = state.get("endpoint_id")
    if ep_id:
        st, existing = api("GET", f"/v2/serverless/{ep_id}", key=key)
        if st == 200:
            print(f"[deploy] Updating existing endpoint {ep_id} (preserving workers config unless --update-workers)...", flush=True)
            patch_body = {
                "image": args.image,
                "gpu": gpu_cfg,
                "timeout": payload["timeout"],
            }
            if getattr(args, "update_workers", False):
                patch_body["workers"] = payload["workers"]
            if ep_env:
                patch_body["env"] = ep_env
            st2, res2 = api("PATCH", f"/v2/serverless/{ep_id}", patch_body, key=key)
            print(f"[deploy] PATCH -> {st2}: {json.dumps(res2, indent=2)[:800]}", flush=True)
            return

    print(f"[deploy] Creating Serverless Endpoint '{args.name}' on L40S (image={args.image})...", flush=True)
    st, res = api("POST", "/v2/serverless", payload, key=key)
    if st not in (200, 201):
        print(f"[deploy] Create failed ({st}): {json.dumps(res, indent=2)}", flush=True)
        sys.exit(1)

    ep_id = res["id"]
    state["endpoint_id"] = ep_id
    state["endpoint_name"] = args.name
    state["image"] = args.image
    save_state(state)
    print(f"[deploy] READY! Endpoint ID: {ep_id}")
    print(f"[deploy] Run URL: https://api.runpod.ai/v2/{ep_id}/runsync")
    print(json.dumps(res, indent=2)[:1500])


def cmd_status(args, env):
    key = env["RUNPOD_API_KEY"]
    state = load_state()
    _, bal = api("GET", "/v2/billing/balance", key=key)
    print("Balance:", bal)
    ep_id = state.get("endpoint_id")
    if ep_id:
        st, ep = api("GET", f"/v2/serverless/{ep_id}", key=key)
        print(f"Endpoint {ep_id} ({st}):", json.dumps(ep, indent=2)[:1500])
        st_w, workers = api("GET", f"/v2/serverless/{ep_id}/workers", key=key)
        print(f"Workers ({st_w}):", json.dumps(workers, indent=2)[:1500])
    else:
        print("No endpoint recorded in .runpod_state.json")


def cmd_logs(args, env):
    key = env["RUNPOD_API_KEY"]
    state = load_state()
    ep_id = state.get("endpoint_id")
    if not ep_id:
        print("No endpoint_id in state")
        return
    st, workers = api("GET", f"/v2/serverless/{ep_id}/workers", key=key)
    wlist = workers.get("workers", []) if isinstance(workers, dict) else []
    print(f"Found {len(wlist)} workers")
    for w in wlist[:3]:
        wid = w.get("id")
        st_l, logs = api("GET", f"/v2/serverless/{ep_id}/workers/{wid}/logs", key=key)
        print(f"=== Worker {wid} ({w.get('status')}) logs ({st_l}) ===")
        print(json.dumps(logs, indent=2)[-3000:] if isinstance(logs, dict) else str(logs)[-3000:])


def cmd_cleanup(args, env):
    key = env["RUNPOD_API_KEY"]
    state = load_state()
    ep_id = state.get("endpoint_id")
    if ep_id:
        st, res = api("DELETE", f"/v2/serverless/{ep_id}", key=key)
        print(f"[cleanup] Delete endpoint {ep_id} -> {st} {res}")
        state.pop("endpoint_id", None)
    vol_id = state.get("volume_id")
    vol_kind = state.get("volume_kind", "network")
    if vol_id and not args.keep_volume:
        del_path = f"/v2/global-volumes/{vol_id}" if vol_kind == "global" else f"/v2/network-volumes/{vol_id}"
        st, res = api("DELETE", del_path, key=key)
        print(f"[cleanup] Delete {vol_kind} volume {vol_id} -> {st} {res}")
        state.pop("volume_id", None)
        state.pop("volume_kind", None)
    save_state(state)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("deploy")
    d.add_argument("--image", default="ghcr.io/neonserg/igenai-l40s-worker:latest")
    d.add_argument("--name", default="igenai-l40s-test")
    d.add_argument("--dc", default="EU-RO-1")
    d.add_argument("--vol-name", default="igenai-l40s-models")
    d.add_argument("--vol-gb", type=int, default=30)
    d.add_argument("--disk-gb", type=int, default=20)
    d.add_argument("--max-workers", type=int, default=2)
    d.add_argument("--idle-timeout", type=int, default=20)
    d.add_argument("--update-workers", action="store_true")
    d.add_argument("--no-volume", action="store_true")
    d.add_argument("--global-volume", action="store_true", default=True)
    d.add_argument("--regional-volume", dest="global_volume", action="store_false")
    d.add_argument("--allow-any-ada48", action="store_true")

    sub.add_parser("status")
    sub.add_parser("logs")
    c = sub.add_parser("cleanup")
    c.add_argument("--keep-volume", action="store_true")

    args = p.parse_args()
    env = load_env()
    {"deploy": cmd_deploy, "status": cmd_status, "logs": cmd_logs, "cleanup": cmd_cleanup}[args.cmd](args, env)


if __name__ == "__main__":
    main()
