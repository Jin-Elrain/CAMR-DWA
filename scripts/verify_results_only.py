"""Audit the *original* public historical snapshot plus the fixed-path results overlay."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]

def extract_checked(archive, dest):
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            p = PurePosixPath(item.filename)
            if p.is_absolute() or ".." in p.parts or "\\" in item.filename:
                raise ValueError("Unsafe archived path")
        z.extractall(dest)

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--history", type=Path, required=True, help="CAMR-DWA_historical_source_v1.zip")
    p.add_argument("--results", type=Path, required=True, help="CAMR-DWA_results_overlay_v1.zip")
    a = p.parse_args()
    history = a.history.resolve(); results = a.results.resolve()
    spec = json.loads((ROOT/"docs/HISTORICAL_SOURCE_PATHS.json").read_text())
    if sha(history) != spec["sha256"]:
        raise ValueError("Historical source archive mismatch")
    with tempfile.TemporaryDirectory(prefix="camrdwa-history-") as folder:
        target = Path(folder)
        extract_checked(history, target)
        extract_checked(results, target)
        subprocess.run([sys.executable, "-B", "scripts/verify_results_only.py"], cwd=target, check=True)
if __name__ == "__main__":
    main()
