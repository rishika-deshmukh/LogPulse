"""Download Loghub datasets from Zenodo (record 8196385) into data/raw/<Dataset>/.

Usage:
    python scripts/download_loghub.py --datasets openstack bgl [hdfs hadoop ssh spark]

Resumable, md5-verified, extracts zip / tar.gz safely (no path traversal).
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import tarfile
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

ZENODO_RECORD = "8196385"
BASE = f"https://zenodo.org/api/records/{ZENODO_RECORD}/files/{{name}}/content"

# name -> (archive file, md5, size bytes)
DATASETS: dict[str, tuple[str, str, int]] = {
    "openstack": ("OpenStack.tar.gz", "66bd42c07837a094d9b0ea2d036b5713", 5_394_691),
    "bgl": ("BGL.zip", "4452953c470f2d95fcb32d5f6e733f7a", 57_489_019),
    "hdfs": ("HDFS_v1.zip", "76a24b4d9a6164d543fb275f89773260", 186_645_559),
    "hadoop": ("Hadoop.zip", "34e28a9943704fd54933e2b455829fcc", 3_416_419),
    "ssh": ("SSH.tar.gz", "a44e40b4348697dabf2bba56885e0a38", 4_596_666),
    "spark": ("Spark.tar.gz", "31ddaff179f6c1ae5203770138156b17", 183_474_743),
}
DIR_NAMES = {"openstack": "OpenStack", "bgl": "BGL", "hdfs": "HDFS", "hadoop": "Hadoop", "ssh": "SSH", "spark": "Spark"}


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(name: str, dest: Path, md5: str, size: int) -> None:
    if dest.exists() and dest.stat().st_size == size and md5sum(dest) == md5:
        print(f"  [ok] {dest.name} already downloaded")
        return
    pos = dest.stat().st_size if dest.exists() and dest.stat().st_size < size else 0
    headers = {"Range": f"bytes={pos}-"} if pos else {}
    with requests.get(BASE.format(name=name), headers=headers, stream=True, timeout=60) as r:
        r.raise_for_status()
        if pos and r.status_code != 206:
            pos = 0
        mode = "ab" if pos else "wb"
        with dest.open(mode) as f, tqdm(total=size, initial=pos, unit="B", unit_scale=True, desc=name) as bar:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    got = md5sum(dest)
    if got != md5:
        dest.unlink(missing_ok=True)
        raise RuntimeError(f"md5 mismatch for {name}: {got} != {md5}")


def _safe_target(root: Path, member: str) -> Path:
    target = (root / member).resolve()
    if not str(target).startswith(str(root.resolve())):
        raise RuntimeError(f"unsafe path in archive: {member}")
    return target


def extract(archive: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            for m in z.namelist():
                _safe_target(out_dir, m)
            z.extractall(out_dir)
    else:
        with tarfile.open(archive, "r:gz") as t:
            members = [m for m in t.getmembers() if m.isfile() or m.isdir()]
            for m in members:
                _safe_target(out_dir, m.name)
            t.extractall(out_dir, members=members)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", nargs="+", default=["openstack", "bgl"], choices=sorted(DATASETS))
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--keep-archive", action="store_true")
    args = ap.parse_args(argv)

    raw = Path(args.raw_dir)
    raw.mkdir(parents=True, exist_ok=True)
    for ds in args.datasets:
        archive_name, md5, size = DATASETS[ds]
        out_dir = raw / DIR_NAMES[ds]
        marker = out_dir / ".extracted"
        if marker.exists():
            print(f"[skip] {ds}: already extracted in {out_dir}")
            continue
        print(f"[get] {ds} ({size / 1e6:.1f} MB)")
        archive = raw / archive_name
        download(archive_name, archive, md5, size)
        print(f"  extracting -> {out_dir}")
        extract(archive, out_dir)
        marker.write_text(md5)
        if not args.keep_archive:
            archive.unlink(missing_ok=True)
        files = sorted(p for p in out_dir.rglob("*") if p.is_file() and p.name != ".extracted")
        for p in files:
            print(f"  {p.relative_to(raw)}  {p.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
