"""
Phase 2, step 1b (Windows only): "warm up" every compiled file in the venv for Smart App Control.

    <venv python> -I setup/01b_warm_up_binaries.py

Why this exists (found in Phase 2, see setup/NOTES.md):
  Smart App Control (a Windows 11 security feature, ON on this PC) only lets a DLL load if it is
  signed or has a good reputation in Microsoft's cloud. The FIRST time a newly installed file is
  loaded, Windows looks its reputation up online, and some of those first lookups end in a block.
  The same file loads fine seconds later. In the first smoke test three different packages
  (SciPy, SQLAlchemy, pywin32) were each blocked exactly once.

  So instead of discovering these one-off blocks in the middle of a training run or a notebook,
  this script loads every compiled file (.pyd / .dll) in the venv once, waits, and retries the
  blocked ones. It changes nothing on the PC: it only loads files, like an import would.

Run it after every package install (00_create_env.py) and before the smoke test.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

if os.name != "nt":
    sys.exit("Windows only: nothing to warm up on Linux/macOS/Colab")

REPO = Path(__file__).resolve().parent.parent
SITE = Path(sys.prefix) / "Lib" / "site-packages"
OUT = REPO / "setup" / "results" / "warm_up.json"
BLOCKED = 4551  # Windows error: "An Application Control policy has blocked this file"


# Runs in a fresh child process: load each file (like an import does), and report
# {path: Windows error code} for the ones that failed.
CHILD = """
import ctypes, json, sys
failed = {}
for p in json.load(sys.stdin):
    try:
        ctypes.WinDLL(p)
    except OSError as e:
        failed[p] = getattr(e, "winerror", None) or -1
# Tag the result line: some DLLs print their own messages when loaded (debugpy does).
print("RESULT " + json.dumps(failed), flush=True)
# Exit at once: some raw-loaded DLLs (pywin32's) crash Python's normal shutdown.
# All the work is done and printed by now, so skipping the shutdown loses nothing.
import os; os._exit(0)
"""


def load_in_child(paths: list[str]) -> dict:
    """Load the files in a fresh Python process, so one pass can't affect the next."""
    r = subprocess.run([sys.executable, "-I", "-c", CHILD], input=json.dumps(paths),
                       capture_output=True, text=True, timeout=900)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-400:])
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT ")]
    if not line:
        raise RuntimeError(f"child printed no result: {r.stdout[-300:]} {r.stderr[-300:]}")
    return json.loads(line[-1][len("RESULT "):])


def short(p: str) -> str:
    return str(Path(p).relative_to(SITE))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    files = sorted(str(p) for p in SITE.rglob("*") if p.suffix.lower() in (".pyd", ".dll"))
    print(f"{len(files)} compiled files in {SITE}")

    t0 = time.perf_counter()
    first = load_in_child(files)
    blocked1 = [p for p, code in first.items() if code == BLOCKED]
    other = {p: code for p, code in first.items() if code != BLOCKED}
    print(f"pass 1: {len(files) - len(first)} loaded, {len(blocked1)} blocked by Smart App Control, "
          f"{len(other)} other load errors  ({time.perf_counter() - t0:.0f}s)")

    still = blocked1
    for attempt in range(2, 5):  # up to 3 retries, 20 s apart
        if not still:
            break
        time.sleep(20)
        tried = len(still)
        again = load_in_child(still)
        still = [p for p, code in again.items() if code == BLOCKED]
        print(f"pass {attempt}: retried {tried} blocked file(s); {len(still)} still blocked")

    for p in blocked1:
        print(f"   {'✅ allowed on retry' if p not in still else '⚠️  still blocked '}  {short(p)}")
    if other:
        # Not a security block: usually a helper DLL that can only load from inside its package
        # (its own dependencies aren't on the search path). Imports handle that fine.
        print(f"   ({len(other)} files failed for other reasons, e.g. missing dependency: "
              f"{', '.join(sorted({str(c) for c in other.values()}))}; not a Smart App Control block)")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "files": len(files),
        "blocked_first_pass": [short(p) for p in blocked1],
        "still_blocked": [short(p) for p in still],
        "other_load_errors": {short(p): c for p, c in other.items()},
    }, indent=2) + "\n", encoding="utf-8")
    print(f"\nReport: {OUT.relative_to(REPO)}")
    sys.exit(1 if still else 0)


if __name__ == "__main__":
    main()
