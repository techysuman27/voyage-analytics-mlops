"""
Phase 7: put the API under load and watch the autoscaler add pods, then remove them.

    <venv python> -I 05_kubernetes/load_test.py [--workers 12 --load 180 --cooldown 150]

  * `--workers` clients send price requests for `--load` seconds, then stop;
  * every 5 s a sampler records: wanted and ready pods, CPU use vs the 60% target (from the
    HorizontalPodAutoscaler), requests per second, latency, and which pods answered;
  * it keeps sampling for `--cooldown` seconds without load, to see the scale-down.

Each client reconnects every 20 requests. Why: the Service balances CONNECTIONS, not requests.
A client that kept one connection open forever would stay on the same pod, and new pods would
sit idle. Real traffic (many users, short connections) spreads naturally.

Saves results/autoscale_timeline.csv, results/autoscale_summary.json, and the chart
docs/images/p7_c01_autoscaling.png.
"""
import argparse
import json
import statistics
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from voyage import style  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

BASE = "http://localhost:8080"
OUT = Path(__file__).resolve().parent / "results"
ROUTES = [{"from": "Recife (PE)", "to": "Florianopolis (SC)", "flightType": "firstClass", "agency": "FlyingDrops"},
          {"from": "Aracaju (SE)", "to": "Natal (RN)", "flightType": "economic", "agency": "Rainbow"},
          {"from": "Sao Paulo (SP)", "to": "Brasilia (DF)", "flightType": "premium", "agency": "CloudFy"}]


def hpa_state() -> dict:
    r = subprocess.run(["kubectl", "get", "hpa", "voyage-api", "-n", "voyage", "-o", "json"],
                       capture_output=True, text=True)
    st = json.loads(r.stdout)["status"]
    cpu = next((m["resource"]["current"].get("averageUtilization") for m in st.get("currentMetrics") or []
                if m.get("type") == "Resource"), None)
    d = json.loads(subprocess.run(["kubectl", "get", "deploy", "voyage-api", "-n", "voyage", "-o", "json"],
                                  capture_output=True, text=True).stdout)["status"]
    return {"wanted_pods": st.get("desiredReplicas"), "ready_pods": d.get("readyReplicas", 0), "cpu_pct": cpu}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--load", type=int, default=180)
    ap.add_argument("--cooldown", type=int, default=150)
    a = ap.parse_args()

    stop_load = threading.Event()
    lock = threading.Lock()
    window = []                      # (latency_ms, ok, pod) since the last sample

    def client(i):
        n = 0
        s = requests.Session()
        while not stop_load.is_set():
            if n % 20 == 0:
                s.close()
                s = requests.Session()
            t0 = time.perf_counter()
            try:
                r = s.post(BASE + "/api/v1/flights/predict", json=[ROUTES[n % 3]] * 20, timeout=10)
                ok, pod = r.status_code == 200, r.headers.get("X-Served-By", "?")
            except requests.RequestException:
                ok, pod = False, "-"
            with lock:
                window.append(((time.perf_counter() - t0) * 1000, ok, pod))
            n += 1

    rows, t_start = [], time.time()
    threads = [threading.Thread(target=client, args=(i,), daemon=True) for i in range(a.workers)]
    print(f"Load: {a.workers} clients × 20 flights per request for {a.load}s, then {a.cooldown}s cool-down")
    for th in threads:
        th.start()
    while time.time() - t_start < a.load + a.cooldown:
        time.sleep(5)
        if time.time() - t_start >= a.load and not stop_load.is_set():
            stop_load.set()
        with lock:
            w, window[:] = list(window), []
        st = hpa_state()
        lat = [x[0] for x in w]
        row = {"t": round(time.time() - t_start), "phase": "load" if not stop_load.is_set() else "cool-down",
               **st, "requests_per_s": round(len(w) / 5, 1),
               "median_ms": round(statistics.median(lat), 1) if lat else None,
               "errors": sum(1 for x in w if not x[1]),
               "pods_answering": len({x[2] for x in w if x[1]})}
        rows.append(row)
        print(f"  t={row['t']:>4}s {row['phase']:<9} pods wanted {row['wanted_pods']} ready {row['ready_pods']} "
              f"| CPU {row['cpu_pct']}% | {row['requests_per_s']} req/s, median {row['median_ms']} ms, "
              f"errors {row['errors']} | {row['pods_answering']} pods answering")
    for th in threads:
        th.join(timeout=15)

    df = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "autoscale_timeline.csv", index=False)
    load = df[df["phase"] == "load"]
    first, peak_idx = load.head(3), load["ready_pods"].idxmax()
    summary = {
        "workers": a.workers, "flights_per_request": 20, "load_seconds": a.load, "cooldown_seconds": a.cooldown,
        "pods_start": int(df["ready_pods"].iloc[0]), "pods_max": int(df["ready_pods"].max()),
        "pods_end": int(df["ready_pods"].iloc[-1]),
        "seconds_to_max_pods": int(df.loc[peak_idx, "t"]),
        "cpu_pct_max": None if df["cpu_pct"].isna().all() else int(df["cpu_pct"].max()),
        "req_per_s_first_15s": round(first["requests_per_s"].mean(), 1),
        "req_per_s_last_30s_of_load": round(load.tail(6)["requests_per_s"].mean(), 1),
        "median_ms_first_15s": round(first["median_ms"].mean(), 1),
        "median_ms_last_30s_of_load": round(load.tail(6)["median_ms"].mean(), 1),
        "errors_total": int(df["errors"].sum()),
    }
    (OUT / "autoscale_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

    # Chart: three panels on one time axis (no dual axes)
    fig, axes = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True)
    end_load = a.load
    for ax in axes:
        ax.axvspan(0, end_load, color=style.GRID, alpha=0.5, linewidth=0)
    axes[0].step(df["t"], df["wanted_pods"], where="post", color=style.MUTED, linestyle="--", label="wanted by autoscaler")
    axes[0].step(df["t"], df["ready_pods"], where="post", color=style.BLUE, label="ready pods")
    axes[0].set_ylabel("Pods"); axes[0].set_ylim(0, 6); axes[0].legend(loc="upper right")
    axes[0].set_title("Autoscaling under load (shaded = load running)")
    axes[1].plot(df["t"], df["cpu_pct"], color=style.ORANGE)
    axes[1].axhline(60, color=style.INK2, linewidth=1, linestyle=":")
    axes[1].text(df["t"].max(), 60, " target 60%", va="bottom", ha="right", fontsize=8, color=style.INK2)
    axes[1].set_ylabel("CPU (% of request)")
    axes[2].plot(df["t"], df["requests_per_s"], color=style.AQUA)
    axes[2].set_ylabel("Requests / s"); axes[2].set_xlabel("Seconds since start")
    style.save(fig, ROOT / "docs" / "images" / "p7_c01_autoscaling.png")


if __name__ == "__main__":
    main()
