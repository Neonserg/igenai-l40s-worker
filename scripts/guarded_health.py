"""Scale endpoint to max=1, send a health job, watch workers (GPU type/status); auto scale-to-0 + purge on failure/timeout."""
import json, sys, time, urllib.request
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from runpod_deploy import api, load_env, load_state

K = load_env()["RUNPOD_API_KEY"]; EP = load_state()["endpoint_id"]
H = {"Authorization": f"Bearer {K}", "Content-Type": "application/json", "User-Agent": "igenai-guard/1.0"}
TIMEOUT = int(sys.argv[1]) if len(sys.argv) > 1 else 900


def ai(method, path, body=None):
    r = urllib.request.Request(f"https://api.runpod.ai/v2/{EP}{path}", method=method, headers=H,
                               data=json.dumps(body).encode() if body is not None else None)
    return json.loads(urllib.request.urlopen(r, timeout=30).read().decode())


def stop(reason):
    print(f"[guard] STOP: {reason}", flush=True)
    api("PATCH", f"/v2/serverless/{EP}", {"workers": {"max": 0, "min": 0}}, key=K)
    try: print("[guard] purge:", ai("POST", "/purge-queue"))
    except Exception as e: print("[guard] purge err", e)
    sys.exit(1)


print("[guard] scale max=1:", api("PATCH", f"/v2/serverless/{EP}", {"workers": {"max": 1, "min": 0}}, key=K)[0], flush=True)
job = None
for attempt in range(10):
    time.sleep(3)
    try:
        job = ai("POST", "/run", {"input": {"action": "health"}, "policy": {"ttl": (TIMEOUT + 60) * 1000}})["id"]
        break
    except Exception as e:
        print(f"[guard] submit retry {attempt+1}: {e}", flush=True)
if not job:
    stop("failed to submit health job after retries")
print("[guard] job", job, flush=True)
t0 = time.time(); last = None; unhealthy_seen = 0
while True:
    el = time.time() - t0
    st = ai("GET", f"/status/{job}")
    _, w = api("GET", f"/v2/serverless/{EP}/workers", key=K)
    ws = [(x.get("gpuTypeId"), x.get("status"), x.get("dataCenterId")) for x in (w.get("workers") or [])]
    snap = (st.get("status"), tuple(ws))
    if snap != last:
        print(f"[guard] +{el:.0f}s job={st.get('status')} workers={ws}", flush=True); last = snap
    bad = [g for g, s, _ in ws if g and "L40S" not in g]
    if bad: stop(f"non-L40S worker scheduled: {bad}")
    if any(s == "UNHEALTHY" for _, s, _ in ws):
        unhealthy_seen += 1
        if unhealthy_seen > 6: stop("worker UNHEALTHY")
    if st.get("status") == "COMPLETED":
        print("[guard] OUTPUT:", json.dumps(st.get("output"), indent=1)[:3000], flush=True)
        print(f"[guard] delay={st.get('delayTime')}ms exec={st.get('executionTime')}ms total={el:.0f}s")
        break
    if st.get("status") in ("FAILED", "CANCELLED", "TIMED_OUT"):
        print("[guard] JOB:", json.dumps(st)[:3000]); stop(st.get("status"))
    if el > TIMEOUT: stop(f"timeout {TIMEOUT}s")
    time.sleep(5)
