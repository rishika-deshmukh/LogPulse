"""Parse downloaded Loghub datasets into Parquet and report time / peak RAM.

    python scripts/build_datasets.py --datasets openstack bgl [--max-lines N]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from logpulse.storage import _peak_rss_mb, build_dataset

RAW_DIRS = {"openstack": "OpenStack", "bgl": "BGL", "hdfs": "HDFS", "hadoop": "Hadoop", "ssh": "SSH", "spark": "Spark"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["openstack", "bgl"], choices=sorted(RAW_DIRS))
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--processed-dir", default="data/processed")
    ap.add_argument("--max-lines", type=int, default=None)
    ap.add_argument("--chunk-lines", type=int, default=50_000)
    args = ap.parse_args(argv)
    for ds in args.datasets:
        src = Path(args.raw_dir) / RAW_DIRS[ds]
        prof = build_dataset(src, dataset=ds, processed_dir=args.processed_dir,
                             chunk_lines=args.chunk_lines, max_lines=args.max_lines)
        size_mb = sum(p.stat().st_size for p in (Path(args.processed_dir) / ds).rglob("*.parquet")) / 1e6
        print(json.dumps({
            "dataset": ds, "lines": prof.total_lines, "unparsed": prof.unparsed_lines,
            "templates": prof.template_count, "entities": prof.entity_count,
            "labelled_anomalous": prof.labelled_anomalous, "parse_seconds": prof.parse_seconds,
            "lines_per_sec": round(prof.total_lines / prof.parse_seconds) if prof.parse_seconds else None,
            "parquet_mb": round(size_mb, 1), "peak_rss_mb": _peak_rss_mb(),
            "time_start": str(prof.time_start), "time_end": str(prof.time_end),
        }))
    return 0


if __name__ == "__main__":
    sys.exit(main())
