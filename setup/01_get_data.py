"""
Phase 2, step 2: download the travel dataset from AlmaBetter's shared Drive link.

    <venv python> -I setup/01_get_data.py            # download (skips files already verified)
    <venv python> -I setup/01_get_data.py --force    # download again

Source (the "Link to Dataset" on the capstone page):
    https://drive.google.com/file/d/1fd21ljY3KS3B6ZPITmSlDHVD2yff46OC/view   (travel_capstone.zip)

What it does
  1. Downloads the zip with gdown (the same tool Colab uses, so the notebooks can do it too).
  2. Extracts ONLY the three expected CSVs (users, flights, hotels). Anything else in the zip
     is ignored, and folder names inside the zip are dropped, so a strange path in a
     downloaded archive can never write outside data/raw/.
  3. Checks each CSV really is a CSV with the expected header (not a Google "sign in" page).
  4. Records size and SHA-256 fingerprint of the zip and of each CSV in data/raw/MANIFEST.json.
     On later runs the fingerprints are compared, so we'd notice if the source ever changed.
"""
import argparse
import datetime as dt
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import gdown

REPO = Path(__file__).resolve().parent.parent
RAW = REPO / "data" / "raw"
MANIFEST = RAW / "MANIFEST.json"
ZIP_PATH = RAW / "travel_capstone.zip"
DRIVE_ID = "1fd21ljY3KS3B6ZPITmSlDHVD2yff46OC"
SOURCE_URL = f"https://drive.google.com/file/d/{DRIVE_ID}/view"

# Expected header of each file, from the capstone brief's column list
EXPECTED = {
    "users.csv": "code,company,name,gender,age",
    "flights.csv": "travelCode,userCode,from,to,flightType,price,time,distance,agency,date",
    "hotels.csv": "travelCode,userCode,name,place,days,price,total,date",
}
MAX_CSV_BYTES = 500 * 1024 * 1024  # refuse anything absurdly large (a "zip bomb")


def sha256(path: Path) -> str:
    """Fingerprint of a file: any change to its bytes changes this value."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def first_line(path: Path) -> str:
    with path.open("r", encoding="utf-8-sig", errors="replace") as f:
        return f.readline().strip()


def all_verified(manifest: dict) -> bool:
    """True if the three CSVs exist and match the fingerprints in the manifest."""
    files = manifest.get("files", {})
    return all((RAW / n).exists() and files.get(n, {}).get("sha256") == sha256(RAW / n)
               for n in EXPECTED)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="download even if already verified")
    args = ap.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    old = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}

    if not args.force and all_verified(old):
        print("✅ users.csv, flights.csv, hotels.csv already present and match the manifest")
        return

    # 1. Download the zip
    print(f"⬇️  travel_capstone.zip  ←  {SOURCE_URL}")
    out = gdown.download(id=DRIVE_ID, output=str(ZIP_PATH), quiet=True)
    if out is None or not ZIP_PATH.exists() or not zipfile.is_zipfile(ZIP_PATH):
        sys.exit("⚠️  download failed or the file is not a zip (Drive may have sent an HTML page)")
    zip_digest = sha256(ZIP_PATH)
    print(f"   {ZIP_PATH.stat().st_size:,} bytes, sha256 {zip_digest[:12]}…")

    # 2. Extract only the expected CSVs, by their bare file name
    problems = 0
    found = set()
    with zipfile.ZipFile(ZIP_PATH) as zf:
        print("   zip contents:", ", ".join(i.filename for i in zf.infolist()))
        for info in zf.infolist():
            name = Path(info.filename).name
            if info.is_dir() or name not in EXPECTED or info.filename.startswith("__MACOSX"):
                continue
            if info.file_size > MAX_CSV_BYTES:
                sys.exit(f"⚠️  {name} claims {info.file_size:,} bytes; refusing to extract")
            (RAW / name).write_bytes(zf.read(info))
            found.add(name)

    # 3 + 4. Check each CSV and fingerprint it
    files = {}
    for name, header in EXPECTED.items():
        path = RAW / name
        if name not in found:
            print(f"⚠️  {name}: not found in the zip")
            problems += 1
            continue
        got = first_line(path)
        if got != header:
            print(f"⚠️  {name}: unexpected header {got[:100]!r}")
            problems += 1
        digest = sha256(path)
        before = old.get("files", {}).get(name, {}).get("sha256")
        if before and before != digest:
            print(f"⚠️  {name}: fingerprint differs from the manifest (source changed?)")
            problems += 1
        files[name] = {"bytes": path.stat().st_size, "sha256": digest}
        print(f"✅ {name}: {path.stat().st_size:,} bytes, header OK, sha256 {digest[:12]}…")

    manifest = {
        "source": SOURCE_URL,
        "zip": {"name": ZIP_PATH.name, "bytes": ZIP_PATH.stat().st_size, "sha256": zip_digest},
        "files": files,
        "downloaded_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\nManifest: {MANIFEST.relative_to(REPO)}")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
