"""
Phase 2, step 1: create the project's Python environment.

Run once, from the repo root, with Windows' Python launcher:

    py -3.13 setup/00_create_env.py

What it does
  1. Creates a virtual environment (an isolated Python with its own packages)
     OUTSIDE OneDrive, at  ~/venvs/voyage  by default. A venv holds thousands of
     small files, and OneDrive would try to sync every one of them.
     Override the location with the VOYAGE_VENV environment variable.
  2. Installs the packages listed in requirements.txt.
  3. Registers the venv as a Jupyter kernel called "voyage-mod1", so notebooks
     (nbconvert, VS Code, JupyterLab) always run with exactly these packages.
     The kernel is stored INSIDE the venv (--sys-prefix), not in AppData: when this
     script is started from a packaged app such as the Claude desktop app, Windows
     silently redirects AppData writes into that app's private folder (Mod 3 lesson).
  4. Records every installed version in setup/requirements-lock.txt.

Why Python 3.13 and not the PC's default 3.15: 3.15 is so new that several packages
(MLflow, pyarrow, Streamlit) don't publish ready-made Windows builds ("wheels") for it yet.

Safe to re-run: an existing venv is reused and pip only installs what's missing.
"""
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
VENV = Path(os.environ.get("VOYAGE_VENV", Path.home() / "venvs" / "voyage"))
KERNEL_NAME = "voyage-mod1"
KERNEL_LABEL = "Python 3.13 (voyage Mod 1)"


def venv_python(venv: Path) -> Path:
    """Path of the venv's own python executable (Windows vs Linux/macOS layout)."""
    if os.name == "nt":
        return venv / "Scripts" / "python.exe"
    return venv / "bin" / "python"


def run(cmd: list) -> None:
    """Run a command, echo it first, and stop the script if it fails."""
    print(">", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True)


def main() -> None:
    if sys.version_info[:2] != (3, 13):
        print(f"Note: this project is tested on Python 3.13; you are using {sys.version.split()[0]}")

    py = venv_python(VENV)

    # 1. Create the venv (skipped if it already exists)
    if py.exists():
        print(f"[1/4] venv already exists: {VENV}")
    else:
        print(f"[1/4] creating venv at {VENV}")
        run([sys.executable, "-m", "venv", VENV])

    # 2. Install packages. Always "python -m pip", never pip.exe: Windows Smart App Control
    #    blocks the small unsigned launcher .exe files pip creates (Mod 3 lesson).
    print("[2/4] installing packages from requirements.txt")
    run([py, "-m", "pip", "install", "--upgrade", "pip"])
    run([py, "-m", "pip", "install", "-r", REPO / "requirements.txt"])
    # SQLAlchemy (used by MLflow's database) ships optional compiled speed-ups. In Phase 8 Windows
    # Smart App Control kept blocking one of them (_util_cy) on every retry, so we reinstall the
    # SAME version without them (SQLAlchemy's supported pure-Python mode). Same results, a little slower.
    sqla = [l for l in subprocess.run([str(py), "-m", "pip", "show", "sqlalchemy"], capture_output=True,
                                      text=True).stdout.splitlines() if l.startswith("Version:")]
    if os.name == "nt" and sqla:
        version = sqla[0].split(":", 1)[1].strip()
        subprocess.run([str(py), "-m", "pip", "install", "--force-reinstall", "--no-deps", "--no-binary",
                        "sqlalchemy", f"sqlalchemy=={version}"], check=True,
                       env={**os.environ, "DISABLE_SQLALCHEMY_CEXT": "1"})

    # 3. Register the Jupyter kernel inside the venv
    print(f"[3/4] registering Jupyter kernel '{KERNEL_NAME}' inside the venv")
    run([py, "-m", "ipykernel", "install", "--sys-prefix",
         "--name", KERNEL_NAME, "--display-name", KERNEL_LABEL])

    # 4. Lock file: exact versions of everything installed
    print("[4/4] writing setup/requirements-lock.txt")
    frozen = subprocess.run([str(py), "-m", "pip", "freeze"],
                            check=True, capture_output=True, text=True).stdout
    lock = REPO / "setup" / "requirements-lock.txt"
    lock.write_text(f"# pip freeze from Python {sys.version.split()[0]} venv ({VENV.name})\n" + frozen,
                    encoding="utf-8")

    print(f"\nDone. Project python: {py}")


if __name__ == "__main__":
    main()
