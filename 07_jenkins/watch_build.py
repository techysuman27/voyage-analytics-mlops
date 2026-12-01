"""
Wait for a Jenkins build of the voyage-api job and print each stage's result and duration.

    <venv python> -I 07_jenkins/watch_build.py --build 2          # wait for build #2
    <venv python> -I 07_jenkins/watch_build.py                    # wait for the next new build

Reads the admin password from 07_jenkins/.env (local, git-ignored) and uses Jenkins' REST API:
/job/voyage-api/<n>/wfapi/describe gives the stages (from the Pipeline Stage View plugin).
Saves the stage table and the console log to 07_jenkins/results/build_<n>.txt.
"""
import argparse
import sys
import time
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
BASE = "http://127.0.0.1:8082/job/voyage-api"


def auth():
    line = next(l for l in (HERE / ".env").read_text(encoding="utf-8").splitlines()
                if l.startswith("JENKINS_ADMIN_PASSWORD="))
    return ("admin", line.split("=", 1)[1].strip())


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", type=int)
    ap.add_argument("--timeout", type=int, default=900)
    a = ap.parse_args()
    s = requests.Session()
    s.auth = auth()
    last = s.get(BASE + "/api/json", timeout=60).json().get("lastBuild") or {}
    want = a.build or (last.get("number", 0) + 1)
    t0 = time.time()
    print(f"waiting for build #{want}…", flush=True)
    while time.time() - t0 < a.timeout:
        r = s.get(f"{BASE}/{want}/api/json", timeout=60)
        if r.ok and not r.json().get("building"):
            break
        time.sleep(5)
    info = s.get(f"{BASE}/{want}/api/json", timeout=60).json()
    wf = s.get(f"{BASE}/{want}/wfapi/describe", timeout=60).json()
    lines = [f"Build #{want}: {info.get('result')} in {info.get('duration', 0) / 1000:.0f} s "
             f"({info.get('description') or ''})",
             f"cause: {', '.join(c.get('shortDescription', '') for a_ in info.get('actions', []) for c in a_.get('causes', []))}"]
    for st in wf.get("stages", []):
        lines.append(f"  {st['name']:<22} {st['status']:<12} {st['durationMillis'] / 1000:6.1f} s")
    tests = next((a_ for a_ in info.get("actions", []) if a_.get("_class", "").endswith("TestResultAction")), None)
    if tests:
        lines.append(f"tests: {tests['totalCount']} total, {tests['failCount']} failed, {tests['skipCount']} skipped")
    print("\n".join(lines))
    log = s.get(f"{BASE}/{want}/consoleText", timeout=120).text
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    (out / f"build_{want}.txt").write_text("\n".join(lines) + "\n\n" + log, encoding="utf-8")
    print(f"\nsaved 07_jenkins/results/build_{want}.txt")


if __name__ == "__main__":
    main()
