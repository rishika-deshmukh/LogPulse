"""Cut small, real (not synthetic) committed samples from the downloaded Loghub data.

Reproducible: same raw files -> same samples. Writes data/samples/manifest.json with
the exact source line ranges and label counts computed from the files.

    python scripts/download_loghub.py --datasets openstack bgl
    python scripts/make_samples.py
"""
from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import requests

UUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"

# (output name, raw relative path, first line, last line) — 1-based, inclusive
SLICES = [
    # baseline: first ~4k lines of a normal run (2017-05-16)
    ("openstack_normal_sample.log", "OpenStack/openstack_normal1.log", 1, 4000),
    # abnormal run window that contains all 4 labelled anomalous VM instances
    ("openstack_abnormal_sample.log", "OpenStack/openstack_abnormal.log", 11001, 17400),
    # BGL: earlier alerts, a quiet stretch, then a KERNDTLB burst starting at raw line 17742
    ("bgl_sample.log", "BGL/BGL.log", 12001, 22000),
]
# Loghub 2k samples (unlabelled; used for format-detection tests only)
TWO_K = {
    "hdfs_2k.log": "https://raw.githubusercontent.com/logpai/loghub/master/HDFS/HDFS_2k.log",
    "openssh_2k.log": "https://raw.githubusercontent.com/logpai/loghub/master/OpenSSH/OpenSSH_2k.log",
    "spark_2k.log": "https://raw.githubusercontent.com/logpai/loghub/master/Spark/Spark_2k.log",
}


def cut(src: Path, dst: Path, a: int, b: int) -> int:
    n = 0
    with src.open("rb") as f, dst.open("wb") as out:
        for line in itertools.islice(f, a - 1, b):
            out.write(line)
            n += 1
    return n


def openstack_stats(path: Path, anomalous: set[str]) -> dict:
    inst = re.compile(rf"\[instance: ({UUID})\]")
    spawn = re.compile(rf"\[instance: ({UUID})\] Took ([0-9.]+) seconds to spawn")
    levels: dict[str, int] = {}
    instances: set[str] = set()
    anomalous_lines = 0
    spawn_times: dict[str, float] = {}
    first = last = None
    lines = 0
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            lines += 1
            p = line.split(" ", 6)
            ts = f"{p[1]} {p[2]}"
            first = first or ts
            last = ts
            levels[p[4]] = levels.get(p[4], 0) + 1
            ids = set(inst.findall(line))
            instances |= ids
            if ids & anomalous:
                anomalous_lines += 1
            m = spawn.search(line)
            if m:
                spawn_times[m.group(1)] = float(m.group(2))
    normal_spawn = [v for k, v in spawn_times.items() if k not in anomalous]
    return {
        "lines": lines,
        "time_start": first,
        "time_end": last,
        "levels": levels,
        "instances": len(instances),
        "labelled_anomalous_instances_present": sorted(instances & anomalous),
        "lines_mentioning_anomalous_instances": anomalous_lines,
        "spawn_seconds_anomalous": {k: v for k, v in spawn_times.items() if k in anomalous},
        "spawn_seconds_normal_max": max(normal_spawn) if normal_spawn else None,
        "spawn_seconds_normal_mean": round(sum(normal_spawn) / len(normal_spawn), 2) if normal_spawn else None,
    }


def bgl_stats(path: Path) -> dict:
    alerts: dict[str, int] = {}
    lines = 0
    t0 = t1 = None
    first_alert_line = None
    with path.open("rb") as f:
        for i, line in enumerate(f, 1):
            lines += 1
            s = line.split(b" ", 2)
            ep = int(s[1])
            t0 = t0 if t0 is not None else ep
            t1 = ep
            if s[0] != b"-":
                k = s[0].decode()
                alerts[k] = alerts.get(k, 0) + 1
                first_alert_line = first_alert_line or i
    iso = lambda e: datetime.fromtimestamp(e, tz=timezone.utc).isoformat()  # noqa: E731
    return {
        "lines": lines,
        "time_start_utc": iso(t0),
        "time_end_utc": iso(t1),
        "alert_lines": sum(alerts.values()),
        "alert_types": dict(sorted(alerts.items(), key=lambda kv: -kv[1])),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--out-dir", default="data/samples")
    ap.add_argument("--skip-2k", action="store_true", help="do not fetch Loghub 2k samples")
    args = ap.parse_args(argv)
    raw, out = Path(args.raw_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    labels_src = raw / "OpenStack" / "anomaly_labels.txt"
    anomalous = {l.strip() for l in labels_src.read_text().splitlines() if re.fullmatch(UUID, l.strip())}
    (out / "openstack_anomaly_labels.txt").write_text("\n".join(sorted(anomalous)) + "\n")

    manifest: dict = {"source": "Loghub (Zenodo record 8196385)", "files": {}}
    for name, rel, a, b in SLICES:
        n = cut(raw / rel, out / name, a, b)
        entry = {"source_file": rel, "source_lines": [a, a + n - 1], "line_offset": a - 1}
        if name.startswith("openstack"):
            entry.update(openstack_stats(out / name, anomalous))
        else:
            entry.update(bgl_stats(out / name))
        manifest["files"][name] = entry
        print(f"[cut] {name}: {n} lines")

    if not args.skip_2k:
        for name, url in TWO_K.items():
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            (out / name).write_bytes(r.content)
            manifest["files"][name] = {"source_url": url, "lines": r.content.count(b"\n"), "labelled": False}
            print(f"[get] {name}")

    # full-dataset facts (only if full files are present)
    full: dict = {}
    if (raw / "BGL" / "BGL.log").exists():
        s = bgl_stats(raw / "BGL" / "BGL.log")
        full["bgl"] = {k: s[k] for k in ("lines", "alert_lines", "time_start_utc", "time_end_utc")}
        full["bgl"]["alert_type_count"] = len(s["alert_types"])
    os_files = ["openstack_normal1.log", "openstack_normal2.log", "openstack_abnormal.log"]
    if all((raw / "OpenStack" / f).exists() for f in os_files):
        full["openstack"] = {f: openstack_stats(raw / "OpenStack" / f, anomalous) for f in os_files}
        full["openstack"]["labelled_anomalous_instances"] = len(anomalous)
    manifest["full_datasets"] = full
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("[ok] manifest.json written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
