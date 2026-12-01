"""
Smoke test for a RUNNING API (a container, a Kubernetes service, or the local server).
Used by hand in Phase 6, by Kubernetes checks in Phase 7, and by Jenkins in Phase 9.

    <venv python> -I 04_docker/smoke_test.py --base http://127.0.0.1:8000
    <venv python> -I 04_docker/smoke_test.py --base http://127.0.0.1:8000 --parity

Checks (exit code 1 if any fails):
  1. becomes ready within --wait seconds (the model takes a few seconds to load)
  2. serves the same model version as models/flight_price/model_card.json
  3. prices 3 known flights within 15% of their real prices in the data
  4. refuses bad requests with the right status (400 / 422 / 404)
  5. (--parity) predicts all 490 combinations EXACTLY like the model file loaded here, i.e. the
     container gives the same answers as this PC. Needs the local venv and data/raw.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
CARD = ROOT / "models" / "flight_price" / "model_card.json"
KNOWN = [  # real prices from flights.csv
    ({"from": "Recife (PE)", "to": "Florianopolis (SC)", "flightType": "firstClass", "agency": "FlyingDrops"}, 1434.38),
    ({"from": "Florianopolis (SC)", "to": "Recife (PE)", "flightType": "firstClass", "agency": "FlyingDrops"}, 1292.29),
    ({"from": "Brasilia (DF)", "to": "Florianopolis (SC)", "flightType": "firstClass", "agency": "CloudFy"}, 1487.52),
]
BAD = [
    ({"from": "Recife (PE)", "to": "Natal (RN)", "flightType": "economic"}, 400),
    ({"from": "Rio de Janeiro (RJ)", "to": "Salvador (BH)", "flightType": "economic", "agency": "Rainbow"}, 422),
    ({"from": "Recife (PE)", "to": "Natal (RN)", "flightType": "economic", "agency": "FlyingDrops"}, 422),
]
results = []


def check(ok: bool, msg: str) -> None:
    results.append(ok)
    print(f"  {'✅' if ok else '⚠️ '} {msg}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--wait", type=int, default=60)
    ap.add_argument("--parity", action="store_true")
    args = ap.parse_args()
    s = requests.Session()
    print(f"Smoke test against {args.base}")

    # 1. ready?
    t0, ready = time.perf_counter(), False
    while time.perf_counter() - t0 < args.wait:
        try:
            ready = s.get(args.base + "/health/ready", timeout=3).status_code == 200
        except requests.RequestException:
            pass
        if ready:
            break
        time.sleep(1)
    check(ready, f"ready after {time.perf_counter() - t0:.1f} s")
    if not ready:
        sys.exit(1)

    # 2. right model?
    info = s.get(args.base + "/api/v1/model-info", timeout=5).json()
    expected = json.loads(CARD.read_text(encoding="utf-8"))["registered_version"] if CARD.exists() else None
    check(expected is None or info["version"] == expected,
          f"serves {info['name']} v{info['version']} (expected v{expected})")

    # 3. sensible prices
    r = s.post(args.base + "/api/v1/flights/predict", json=[k for k, _ in KNOWN], timeout=10)
    for (req, real), p in zip(KNOWN, r.json()["predictions"]):
        err = abs(p["price"] - real) / real
        check(err < 0.15, f"{req['from'][:6]}→{req['to'][:6]} {req['flightType']}/{req['agency']}: "
                          f"{p['price']:.2f} vs real {real:.2f} ({err:.1%} off)")

    # 4. refusals
    for body, status in BAD:
        got = s.post(args.base + "/api/v1/flights/predict", json=body, timeout=5)
        check(got.status_code == status, f"bad request → {got.status_code} (expected {status}): "
                                         f"{got.json().get('error', '')[:60]}")
    check(s.get(args.base + "/no-such-page", timeout=5).status_code == 404, "unknown path → 404")

    # 4b. gender-label endpoint (Phase 10), if this build includes it
    g = s.post(args.base + "/api/v1/users/gender/predict", json={"name": "Robert Jones"}, timeout=10)
    if g.status_code != 404:
        body = g.json()
        check(g.status_code == 200 and body.get("label") in {"female", "male", "none"}
              and abs(sum(body.get("probabilities", {}).values()) - 1) < 0.01,
              f"gender label for 'Robert': {body.get('label')} {body.get('probabilities')}")
        bad = s.post(args.base + "/api/v1/users/gender/predict", json={"name": "123"}, timeout=5)
        check(bad.status_code == 400, f"gender bad request → {bad.status_code} (expected 400)")

    # 4c. hotel suggestions (Phase 11), if this build includes them
    h = s.post(args.base + "/api/v1/hotels/recommend", json={"origin": "Recife (PE)", "user_code": 0, "nights": 3},
               timeout=10)
    if h.status_code != 404:
        recs = h.json().get("recommendations", [])
        check(h.status_code == 200 and len(recs) == 3 and all(r["city"] != "Recife (PE)" for r in recs),
              f"hotel suggestions from Recife: {[r['hotel'] for r in recs]}")

    # 5. parity with the local model on all 490 combinations
    if args.parity:
        sys.path.insert(0, str(ROOT / "src"))
        import numpy as np
        import skops.io as sio
        from voyage import data, features
        card = json.loads(CARD.read_text(encoding="utf-8"))
        model = sio.load(ROOT / "models" / "flight_price" / "model.skops", trusted=card["trusted_types"])
        combos = features.combo_table(data.load_flights(ROOT / "data" / "raw"))
        local = np.round(model.predict(features.prepare(combos)), 2)
        rows = combos[features.KEYS].to_dict("records")
        remote = []
        for i in range(0, len(rows), 100):
            remote += [p["price"] for p in
                       s.post(args.base + "/api/v1/flights/predict", json=rows[i:i + 100], timeout=30)
                       .json()["predictions"]]
        diff = float(np.max(np.abs(np.array(remote) - local)))
        check(diff == 0.0, f"all {len(rows)} combinations: container == local model (max difference {diff})")

    failed = results.count(False)
    print("\nSMOKE TEST PASSED" if not failed else f"\n{failed} CHECK(S) FAILED")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
