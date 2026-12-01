"""
Phase 5: measure how fast the running API answers (real HTTP, real server).

    <venv python> -I 03_flask_api/benchmark.py [--base http://127.0.0.1:8000]

Method (so the numbers mean something):
  * 20 warm-up requests first (the first calls pay one-off costs: connections, caches);
  * then 300 single-flight requests one after another → median and 95th percentile latency;
  * 30 requests carrying 100 flights each → cost per flight when batching;
  * 400 single requests from 8 parallel clients → throughput (requests per second).
Results are saved to 03_flask_api/results/benchmark.json.
"""
import argparse
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

OUT = Path(__file__).resolve().parent / "results" / "benchmark.json"
ONE = {"from": "Recife (PE)", "to": "Florianopolis (SC)", "flightType": "firstClass", "agency": "FlyingDrops"}


def timed(session, url, body):
    t0 = time.perf_counter()
    r = session.post(url, json=body, timeout=30)
    ms = (time.perf_counter() - t0) * 1000
    r.raise_for_status()
    return ms


def pct(values, p):
    v = sorted(values)
    return v[min(len(v) - 1, int(round(p / 100 * (len(v) - 1))))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    args = ap.parse_args()
    url = args.base + "/api/v1/flights/predict"
    s = requests.Session()   # keep the connection open, like a real client would

    for _ in range(20):
        timed(s, url, ONE)
    single = [timed(s, url, ONE) for _ in range(300)]
    batch = [timed(s, url, [ONE] * 100) for _ in range(30)]

    def worker(n):
        ws = requests.Session()
        return [timed(ws, url, ONE) for _ in range(n)]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(8) as pool:
        conc = [ms for part in pool.map(worker, [50] * 8) for ms in part]
    wall = time.perf_counter() - t0

    res = {
        "single_request_ms": {"median": round(statistics.median(single), 2), "p95": round(pct(single, 95), 2),
                              "min": round(min(single), 2), "max": round(max(single), 2), "n": len(single)},
        "batch_100_ms": {"median": round(statistics.median(batch), 2), "p95": round(pct(batch, 95), 2),
                         "per_flight_median": round(statistics.median(batch) / 100, 3), "n": len(batch)},
        "concurrent_8_clients": {"requests": len(conc), "seconds": round(wall, 2),
                                 "requests_per_second": round(len(conc) / wall, 1),
                                 "median_ms": round(statistics.median(conc), 2), "p95_ms": round(pct(conc, 95), 2),
                                 "errors": 0},
        "note": "local machine (4 cores, 7.7 GB RAM), waitress with 4 threads, after 20 warm-up requests",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
