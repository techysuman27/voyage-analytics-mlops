"""
Phase 7: prove self-healing and zero-downtime updates WITH TRAFFIC RUNNING.

    <venv python> -I 05_kubernetes/resilience_demo.py heal
    <venv python> -I 05_kubernetes/resilience_demo.py rollout --image voyage-api:0.1.1
    <venv python> -I 05_kubernetes/resilience_demo.py undo

While the experiment runs, 4 background clients keep sending price requests to the Service
(http://localhost:8080) and every answer is recorded: status, which pod answered, which API
version. "No downtime" then means a number: failed requests = 0.

  heal     delete one pod; measure how long until the Deployment has 2 ready pods again
  rollout  switch the Deployment to a new image; Kubernetes replaces pods one by one
  undo     `kubectl rollout undo`: go back to the previous version the same way
"""
import argparse
import json
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import requests

BASE = "http://localhost:8080"
NS = ["-n", "voyage"]
OUT = Path(__file__).resolve().parent / "results"
ONE = {"from": "Recife (PE)", "to": "Florianopolis (SC)", "flightType": "firstClass", "agency": "FlyingDrops"}


def kubectl(*args, check=True) -> str:
    r = subprocess.run(["kubectl", *args], capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(r.stderr)
    return r.stdout.strip()


def ready_pods() -> int:
    d = json.loads(kubectl("get", "deploy", "voyage-api", *NS, "-o", "json"))
    return d["status"].get("readyReplicas", 0)


class Traffic:
    """4 clients sending requests until stopped; each opens a fresh connection per request so the
    Service can spread them over all pods (a kept-open connection would stick to one pod)."""

    def __init__(self, clients=4):
        self.stop = threading.Event()
        self.log = []          # (time, status, pod, api_version)
        self.lock = threading.Lock()
        self.threads = [threading.Thread(target=self._run, daemon=True) for _ in range(clients)]

    def _run(self):
        while not self.stop.is_set():
            t = time.time()
            try:
                r = requests.post(BASE + "/api/v1/flights/predict", json=ONE, timeout=5,
                                  headers={"Connection": "close"})
                ready = requests.get(BASE + "/health/ready", timeout=5, headers={"Connection": "close"})
                ver = ready.json().get("api_version", "1.0.0") if ready.ok else "-"
                row = (t, r.status_code, r.headers.get("X-Served-By", "(0.1.0: no header)"), ver)
            except requests.RequestException as e:
                row = (t, f"ERROR {type(e).__name__}", "-", "-")
            with self.lock:
                self.log.append(row)
            time.sleep(0.05)

    def __enter__(self):
        for th in self.threads:
            th.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        for th in self.threads:
            th.join()

    def summary(self) -> dict:
        ok = sum(1 for r in self.log if r[1] == 200)
        return {"requests": len(self.log), "succeeded": ok, "failed": len(self.log) - ok,
                "failures": Counter(str(r[1]) for r in self.log if r[1] != 200),
                "api_versions_seen": Counter(r[3] for r in self.log),
                "pods_that_answered": len({r[2] for r in self.log if r[2] not in ("-",)})}


def heal():
    pods = kubectl("get", "pods", *NS, "-l", "app=voyage-api", "-o", "jsonpath={.items[*].metadata.name}").split()
    victim = pods[0]
    print(f"Pods: {pods}. Deleting {victim} while traffic runs…")
    with Traffic() as tr:
        time.sleep(5)
        t0 = time.time()
        kubectl("delete", "pod", victim, *NS, "--wait=false")
        dipped, back = False, None
        while time.time() - t0 < 120:
            n = ready_pods()
            dipped |= n < 2
            if dipped and n >= 2:
                back = time.time() - t0
                break
            time.sleep(0.5)
        time.sleep(5)
    new = kubectl("get", "pods", *NS, "-l", "app=voyage-api", "-o", "jsonpath={.items[*].metadata.name}").split()
    res = {"deleted": victim, "pods_after": new, "seconds_until_2_ready_again": round(back, 1) if back else None,
           **tr.summary()}
    return "heal", res


def rollout(image: str):
    before = kubectl("get", "deploy", "voyage-api", *NS, "-o", "jsonpath={.spec.template.spec.containers[0].image}")
    print(f"Rolling update {before} → {image} while traffic runs…")
    with Traffic() as tr:
        time.sleep(5)
        t0 = time.time()
        kubectl("set", "image", "deployment/voyage-api", f"api={image}", *NS)
        kubectl("annotate", "deployment/voyage-api", *NS, "--overwrite",
                f"kubernetes.io/change-cause=set image {image}")
        kubectl("rollout", "status", "deployment/voyage-api", *NS, "--timeout=180s")
        secs = time.time() - t0
        time.sleep(5)
    res = {"from_image": before, "to_image": image, "rollout_seconds": round(secs, 1), **tr.summary()}
    return "rollout", res


def undo():
    before = kubectl("get", "deploy", "voyage-api", *NS, "-o", "jsonpath={.spec.template.spec.containers[0].image}")
    print(f"Rollback from {before} while traffic runs…")
    with Traffic() as tr:
        time.sleep(5)
        t0 = time.time()
        kubectl("rollout", "undo", "deployment/voyage-api", *NS)
        kubectl("rollout", "status", "deployment/voyage-api", *NS, "--timeout=180s")
        secs = time.time() - t0
        time.sleep(5)
    after = kubectl("get", "deploy", "voyage-api", *NS, "-o", "jsonpath={.spec.template.spec.containers[0].image}")
    res = {"from_image": before, "to_image": after, "rollback_seconds": round(secs, 1), **tr.summary()}
    return "undo", res


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["heal", "rollout", "undo"])
    ap.add_argument("--image", default="voyage-api:0.1.1")
    a = ap.parse_args()
    name, res = {"heal": heal, "rollout": lambda: rollout(a.image), "undo": undo}[a.action]()
    res["history"] = kubectl("rollout", "history", "deployment/voyage-api", *NS)
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(res, indent=2, default=dict), encoding="utf-8")
    print(json.dumps(res, indent=2, default=dict))


if __name__ == "__main__":
    main()
