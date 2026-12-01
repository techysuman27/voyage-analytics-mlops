"""
Takes wide, repeatable screenshots of the running services for the submission document (Phase 13).

    <venv python> -I docs/submission/capture.py mlflow            # one group
    <venv python> -I docs/submission/capture.py --url file:///C:/.../architecture.svg --out arch.png --size 1200x790

How: starts Microsoft Edge headless with its DevTools port open and drives it over the DevTools protocol
(a websocket, via tornado, already installed with Jupyter): set the window size, open the page, wait for it
to finish drawing, optionally click something (a few lines of JavaScript), then save a PNG.
Every image is a real capture of the real service. Nothing is edited afterwards.

Jenkins hides everything from anonymous visitors, so its pages are opened with HTTP basic authentication
using the local admin password read from 07_jenkins/.env (git-ignored; the same way 07_jenkins/watch_build.py
reads build results). The password is only sent to 127.0.0.1 and is never printed.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from tornado.websocket import websocket_connect

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "screenshots"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
PORT = 9333

# JavaScript helper used by click steps: click the first button/link whose text contains `label`
CLICK = """(label => { const el = [...document.querySelectorAll('button, a, [role=tab], [role=button]')]
  .find(e => e.innerText && e.innerText.trim().includes(label)); if (el) { el.click(); return 'clicked ' + label; }
  return 'NOT FOUND ' + label; })(%s)"""

# MLflow 3.18 opens an "Assistant" side panel and the GenAI view on a fresh browser: close the panel and switch
# to the "Model training" view, so the screenshots show the classic ML tracking pages
MLFLOW_PREP = """(() => { document.querySelector('button[aria-label="Close"]')?.click();
  [...document.querySelectorAll('div')].find(e => e.innerText && e.innerText.trim() === 'Model training')?.click();
  return 'prepared'; })()"""

CLOSE_MODAL = """(() => { const b = document.querySelector('[role=dialog] button[aria-label="Close"], [role=dialog] button[aria-label="close"], .ant-modal-close');
  if (b) { b.click(); return 'closed dialog'; } return 'no dialog'; })()"""

# Click section headers (found by their exact text) to collapse them, e.g. on MLflow's compare page
COLLAPSE = """(titles => { const out = []; for (const t of titles) { const w = document.createTreeWalker(document.body,
  NodeFilter.SHOW_TEXT); while (w.nextNode()) if (w.currentNode.nodeValue.trim() === t) {
  w.currentNode.parentElement.click(); out.push(t); break; } } return 'collapsed ' + out.join(', '); })(%s)"""

# Airflow 3: switch a run's page to the graph view and collapse the details panel, so the graph gets the full width
AIRFLOW_GRAPH = """(() => { document.querySelector('button[aria-label^="Show Graph"]')?.click();
  setTimeout(() => document.querySelector('button[aria-label="Collapse Details Panel"]')?.click(), 1500);
  setTimeout(() => document.querySelector('.react-flow__controls-fitview, button[aria-label="fit view"]')?.click(), 4000);
  setTimeout(() => document.querySelectorAll('.react-flow__minimap').forEach(m => m.style.display = 'none'), 4500);
  return 'graph view'; })()"""

# The 8 candidates (6 models + 2 baselines) trained by the Airflow run that produced champion v3
CANDIDATE_RUNS = ["2e19cba18e33480c816f6742ff0fb154", "c9c00f52448544e389b08a01088641d1",
                  "ef1a66cc801b4a27ad5f0649a4656e07", "cb960cc06c324d84b6dd2b3d71db0add",
                  "9d3b6b9876b54e2c8798d55c52be33c3", "d06c49da77134415bd78978acd1a9c02",
                  "4a74364c4ac649079e79cdf22fd20ae0", "97c96371ecb74ac29c01c434e8a161fb"]

# name: (url, width x height, seconds to wait, [steps], needs Jenkins auth)
#   a step is ("click", "label", seconds) or ("js", "code", seconds)
GROUPS: dict[str, list[tuple]] = {
    "mlflow": [
        ("01_mlflow_compare_candidates", "http://127.0.0.1:5000/", (2000, 960), 6,
         [("js", MLFLOW_PREP, 3), ("js", "location.hash = '#/compare-runs?runs=" + json.dumps(CANDIDATE_RUNS)
                                         + "&experiments=[\"1\"]'", 10),
          ("js", COLLAPSE % json.dumps(["Visualizations", "Parameters"]), 3)], False),
        ("02_mlflow_champion_run", "http://127.0.0.1:5000/", (1600, 1000), 6,
         [("js", MLFLOW_PREP, 3), ("js", "location.hash = '#/experiments/1/runs/5c5827e91e604ea59b4a7590a018be71'", 8)],
         False),
        ("03_mlflow_models", "http://127.0.0.1:5000/", (1600, 600), 6,
         [("js", MLFLOW_PREP, 3), ("js", "location.hash = '#/models'", 6), ("js", CLOSE_MODAL, 2)], False),
        ("04_mlflow_price_versions", "http://127.0.0.1:5000/", (1600, 800), 6,
         [("js", MLFLOW_PREP, 3), ("js", "location.hash = '#/models/flight-price-regressor'", 6)], False),
    ],
    "airflow": [
        ("05_airflow_grid", "http://127.0.0.1:8081/dags/flight_price_retraining", (1600, 900), 12, [], False),
        # the forced retrain that promoted champion v3, then the weak model (rate card) that the gate rejected
        ("06_airflow_graph_promoted",
         "http://127.0.0.1:8081/dags/flight_price_retraining/runs/manual__20261201T021331", (1600, 470), 12,
         [("js", AIRFLOW_GRAPH, 8)], False),
        ("06b_airflow_graph_rejected",
         "http://127.0.0.1:8081/dags/flight_price_retraining/runs/manual__20261201T022517", (1600, 470), 12,
         [("js", AIRFLOW_GRAPH, 8)], False),
    ],
    "jenkins": [
        ("07_jenkins_job", "http://127.0.0.1:8082/job/voyage-api/", (1600, 1150), 8, [], True),
        ("08_jenkins_bad_commit_stopped", "http://127.0.0.1:8082/job/voyage-api/3/console", (1600, 1000), 6,
         [("js", "(() => { const pre = document.querySelector('pre.console-output, pre'); const t = [...document"
                 ".querySelectorAll('pre span, pre')].find(e => /FAILED tests|test_quality_gate/.test(e.textContent));"
                 " (t || pre)?.scrollIntoView({block: 'center'}); return t ? 'scrolled to failure' : 'no match'; })()", 2)],
         True),
    ],
    "streamlit": [
        ("09_streamlit_plan", "http://127.0.0.1:8501/", (1600, 1000), 12, [("click", "Suggest hotels", 10)], False),
        ("09b_streamlit_models", "http://127.0.0.1:8501/", (1600, 900), 12,
         [("click", "Models", 4), ("click", "Predict label", 6)], False),
        ("09c_streamlit_insights", "http://127.0.0.1:8501/", (1600, 1200), 12, [("click", "Insights", 8)], False),
    ],
}


def jenkins_auth_header() -> dict:
    line = next(l for l in (ROOT / "07_jenkins" / ".env").read_text(encoding="utf-8").splitlines()
                if l.startswith("JENKINS_ADMIN_PASSWORD="))
    token = base64.b64encode(f"admin:{line.split('=', 1)[1].strip()}".encode()).decode()
    return {"Authorization": f"Basic {token}"}


class Browser:
    def __init__(self):
        self.profile = tempfile.mkdtemp(prefix="edge-capture-")
        self.proc = subprocess.Popen([EDGE, "--headless=new", "--disable-gpu", "--no-first-run",
                                      "--hide-scrollbars", f"--remote-debugging-port={PORT}",
                                      f"--user-data-dir={self.profile}", "about:blank"],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.ws, self.next_id = None, 0

    async def connect(self):
        for _ in range(60):
            try:
                pages = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json/list", timeout=2))
                page = next(p for p in pages if p["type"] == "page")
                self.ws = await websocket_connect(page["webSocketDebuggerUrl"], max_message_size=200 * 2**20)
                return
            except Exception:
                await asyncio.sleep(0.5)
        raise RuntimeError("Edge DevTools did not start")

    async def send(self, method: str, **params):
        self.next_id += 1
        my_id = self.next_id
        await self.ws.write_message(json.dumps({"id": my_id, "method": method, "params": params}))
        while True:                                   # skip events until our answer arrives
            msg = json.loads(await self.ws.read_message())
            if msg.get("id") == my_id:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error']}")
                return msg.get("result", {})

    async def shot(self, url, size, wait, steps, headers, out: Path, full_page=False):
        w, h = size
        await self.send("Network.enable")
        await self.send("Network.setExtraHTTPHeaders", headers=headers or {})
        await self.send("Emulation.setDeviceMetricsOverride", width=w, height=h, deviceScaleFactor=1, mobile=False)
        await self.send("Page.enable")
        await self.send("Page.navigate", url=url)
        await asyncio.sleep(wait)
        for kind, arg, secs in steps:
            code = CLICK % json.dumps(arg) if kind == "click" else arg
            r = await self.send("Runtime.evaluate", expression=code, returnByValue=True)
            print(f"   {kind}: {r.get('result', {}).get('value')}")
            await asyncio.sleep(secs)
        params = {"format": "png"}
        if full_page:
            m = await self.send("Page.getLayoutMetrics")
            cs = m["cssContentSize"]
            params.update(captureBeyondViewport=True,
                          clip={"x": 0, "y": 0, "width": w, "height": cs["height"], "scale": 1})
        data = await self.send("Page.captureScreenshot", **params)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(base64.b64decode(data["data"]))
        print(f"saved {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")

    def close(self):
        self.proc.terminate()
        try:
            self.proc.wait(10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        time.sleep(1)
        shutil.rmtree(self.profile, ignore_errors=True)


async def run(jobs):
    b = Browser()
    try:
        await b.connect()
        for name, url, size, wait, steps, auth, out, full in jobs:
            print(f"{name}: {url}")
            await b.shot(url, size, wait, steps, jenkins_auth_header() if auth else None, out, full)
    finally:
        b.close()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("group", nargs="?", choices=list(GROUPS))
    ap.add_argument("--url"); ap.add_argument("--out"); ap.add_argument("--size", default="1600x900")
    ap.add_argument("--wait", type=float, default=3); ap.add_argument("--full", action="store_true")
    ap.add_argument("--auth", action="store_true", help="send the Jenkins admin credentials (127.0.0.1 only)")
    ap.add_argument("--click", action="append", default=[], help="text of a button/link to click (repeatable)")
    a = ap.parse_args()
    if a.url:
        w, h = map(int, a.size.lower().split("x"))
        if a.auth and not a.url.startswith("http://127.0.0.1"):
            raise SystemExit("--auth is only allowed for http://127.0.0.1")
        jobs = [(Path(a.out).stem, a.url, (w, h), a.wait, [("click", c, 6) for c in a.click], a.auth,
                 Path(a.out) if Path(a.out).is_absolute() else OUT / a.out, a.full)]
    else:
        jobs = [(n, u, s, wt, st, au, OUT / f"{n}.png", False) for n, u, s, wt, st, au in GROUPS[a.group]]
    asyncio.run(run(jobs))


if __name__ == "__main__":
    main()
