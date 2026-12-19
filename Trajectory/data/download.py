"""Download official nuScenes archives and extract annotation-only inputs.

Run from Project1 with: conda run -n traj python -m Trajectory.data.download --subset all
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

DATA_DIR = Path(__file__).resolve().parent
RAW_DIR = DATA_DIR / "raw"
ARCHIVE_DIR = RAW_DIR / "archives"
NUSCENES_DIR = RAW_DIR / "nuscenes"
MANIFEST_DIR = DATA_DIR / "manifests"
BASE_URL = "https://d36yt3mvayqw5m.cloudfront.net/public/v1.0"
MIN_FREE_BYTES = 25 * 1024**3
ARCHIVES = {
    "mini": ("v1.0-mini.tgz", "v1.0-mini", 4_168_148_189),
    "trainval": ("v1.0-trainval_meta.tgz", "v1.0-trainval", 461_678_030),
}
REQUIRED_TABLES = (
    "category", "attribute", "visibility", "instance", "sensor",
    "calibrated_sensor", "ego_pose", "log", "scene", "sample",
    "sample_data", "sample_annotation", "map",
)


def save_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def require_space() -> int:
    free = shutil.disk_usage(DATA_DIR).free
    if free < MIN_FREE_BYTES:
        raise RuntimeError(f"Free space {free / 1024**3:.1f} GiB is below 25 GiB")
    return free


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def fetch(name: str, expected_bytes: int) -> Path:
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    final = ARCHIVE_DIR / name
    partial = ARCHIVE_DIR / (name + ".part")
    if final.exists():
        if final.stat().st_size != expected_bytes:
            raise RuntimeError(f"Existing archive has unexpected size: {final}")
        print(f"Archive already present: {final}", flush=True)
        return final
    if partial.exists() and partial.stat().st_size > expected_bytes:
        raise RuntimeError(f"Partial archive exceeds expected size: {partial}")
    url = f"{BASE_URL}/{name}"
    print(f"Downloading {url} -> {partial}", flush=True)
    subprocess.run(
        ["curl", "--fail", "--location", "--retry", "5", "--retry-all-errors",
         "--continue-at", "-", "--output", str(partial), "--progress-bar", url],
        check=True,
    )
    if partial.stat().st_size != expected_bytes:
        raise RuntimeError(f"Downloaded size mismatch: {partial.stat().st_size} != {expected_bytes}")
    os.replace(partial, final)
    return final


def wanted(member: tarfile.TarInfo, version: str) -> bool:
    if not member.isfile() or member.issym() or member.islnk():
        return False
    name = PurePosixPath(member.name)
    if name.is_absolute() or ".." in name.parts:
        raise RuntimeError(f"Unsafe archive path: {member.name}")
    parts = name.parts
    return (
        len(parts) == 2
        and ((parts[0] == version and parts[1].endswith(".json"))
             or (parts[0] == "maps" and parts[1].endswith(".png")))
    )


def extract_selected(archive: Path, version: str) -> list[str]:
    NUSCENES_DIR.mkdir(parents=True, exist_ok=True)
    extracted: list[str] = []
    with tarfile.open(archive, mode="r|gz") as bundle:
        for member in bundle:
            if not wanted(member, version):
                continue
            relative = PurePosixPath(member.name)
            target = NUSCENES_DIR.joinpath(*relative.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            source = bundle.extractfile(member)
            if source is None:
                raise RuntimeError(f"Cannot read archive member {member.name}")
            temporary = target.with_name(target.name + ".tmp")
            with source, temporary.open("wb") as output:
                shutil.copyfileobj(source, output, length=8 * 1024 * 1024)
            os.replace(temporary, target)
            extracted.append(relative.as_posix())
    missing = [table for table in REQUIRED_TABLES if not (NUSCENES_DIR / version / f"{table}.json").is_file()]
    if missing:
        raise RuntimeError(f"Missing {version} metadata tables: {missing}")
    if not list((NUSCENES_DIR / "maps").glob("*.png")):
        raise RuntimeError("No map mask PNG was extracted; the official devkit requires these files")
    return extracted


def run(subset: str) -> None:
    selected = ("mini", "trainval") if subset == "all" else (subset,)
    path = MANIFEST_DIR / "downloads.json"
    manifest = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"archives": {}}
    for key in selected:
        name, version, expected = ARCHIVES[key]
        free_before = require_space()
        archive = fetch(name, expected)
        checksum = digest(archive)
        print(f"Verified {name}: {archive.stat().st_size} bytes, SHA-256 {checksum}", flush=True)
        extracted = extract_selected(archive, version)
        free_after = shutil.disk_usage(DATA_DIR).free
        manifest["archives"][key] = {
            "source": f"{BASE_URL}/{name}",
            "archive": str(archive.relative_to(DATA_DIR)),
            "expected_bytes": expected,
            "actual_bytes": archive.stat().st_size,
            "sha256": checksum,
            "version": version,
            "extracted_files": sorted(extracted),
            "free_bytes_before": free_before,
            "free_bytes_after": free_after,
            "disk_used_delta_bytes": free_before - free_after,
            "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        save_json(path, manifest)
        print(f"Extracted {len(extracted)} metadata/map files for {version}; free {free_after / 1024**3:.1f} GiB", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset", choices=("mini", "trainval", "all"), default="all")
    args = parser.parse_args()
    run(args.subset)


if __name__ == "__main__":
    main()
