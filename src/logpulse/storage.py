"""Parquet + DuckDB storage layer.

Layout:  <processed_dir>/<dataset>/
            records/<source_stem>.parquet   (one file per source log, row group per chunk)
            templates.parquet
            profile.json
DuckDB is used in-process over the Parquet files (no server, no full load in RAM).
"""
from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from .ingestion import detect_format, discover_files, iter_chunks
from .models import DatasetProfile, LogFormat
from .parser import LogParser, find_labeler

RECORD_SCHEMA = pa.schema([
    ("dataset", pa.string()),
    ("source_file", pa.string()),
    ("line_no", pa.int64()),
    ("ts", pa.timestamp("us", tz="UTC")),
    ("ts_epoch", pa.float64()),
    ("service", pa.string()),
    ("component", pa.string()),
    ("host", pa.string()),
    ("level", pa.string()),
    ("error_code", pa.string()),
    ("entity_id", pa.string()),
    ("entity_type", pa.string()),
    ("request_id", pa.string()),
    ("latency_ms", pa.float64()),
    ("duration_ms", pa.float64()),
    ("status_code", pa.int32()),
    ("template_id", pa.int32()),
    ("template", pa.string()),
    ("is_novel_template", pa.bool_()),
    ("message", pa.string()),
    ("raw", pa.string()),
    ("label", pa.string()),
    ("parsed", pa.bool_()),
])

TEMPLATE_SCHEMA = pa.schema([
    ("template_id", pa.int32()),
    ("template", pa.string()),
    ("count", pa.int64()),
    ("error_count", pa.int64()),
    ("warn_count", pa.int64()),
    ("first_seen_line", pa.int64()),
    ("first_seen_source", pa.string()),
    ("first_seen_ts", pa.timestamp("us", tz="UTC")),
])

_COLS = [f.name for f in RECORD_SCHEMA if f.name != "ts"]


def _rows_to_table(rows: list[dict]) -> pa.Table:
    cols = {c: [r[c] for r in rows] for c in _COLS}
    ep = cols["ts_epoch"]
    cols["ts"] = [None if e is None else int(round(e * 1_000_000)) for e in ep]
    arrays = []
    for f in RECORD_SCHEMA:
        if f.name == "ts":
            arrays.append(pa.array(cols["ts"], type=pa.int64()).cast(f.type))
        else:
            arrays.append(pa.array(cols[f.name], type=f.type))
    return pa.Table.from_arrays(arrays, schema=RECORD_SCHEMA)


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9_]+", "_", name.lower()).strip("_") or "dataset"


def dataset_dir(processed_dir: str | Path, dataset: str) -> Path:
    return Path(processed_dir) / slugify(dataset)


def _peak_rss_mb() -> float | None:
    try:
        import psutil

        mi = psutil.Process().memory_info()
        peak = getattr(mi, "peak_wset", None) or getattr(mi, "rss", None)
        return round(peak / 1e6, 1) if peak else None
    except Exception:  # pragma: no cover
        return None


def build_dataset(
    target: str | Path | list[str | Path],
    dataset: str | None = None,
    processed_dir: str | Path = "data/processed",
    fmt: LogFormat | None = None,
    chunk_lines: int = 50_000,
    warmup_lines: int = 2000,
    max_lines: int | None = None,
) -> DatasetProfile:
    """Stream-parse one file / directory / list of files into Parquet and return its profile."""
    files = [Path(t) for t in target] if isinstance(target, list) else discover_files(target)
    if not files:
        raise FileNotFoundError(f"no log files found in {target}")
    fmt = fmt or detect_format(files[0])
    if dataset is None:
        t = Path(target[0] if isinstance(target, list) else target)
        dataset = t.stem if t.is_file() else t.name
    out = dataset_dir(processed_dir, dataset)
    rec_dir = out / "records"
    rec_dir.mkdir(parents=True, exist_ok=True)
    for old in rec_dir.glob("*.parquet"):
        old.unlink()

    parser = LogParser(dataset=slugify(dataset), fmt=fmt, warmup_lines=warmup_lines,
                       labeler=find_labeler(fmt, files))
    t0 = time.perf_counter()
    total = 0
    for f in files:
        f_fmt = detect_format(f) if f != files[0] else fmt
        if f_fmt != fmt and f_fmt not in (LogFormat.GENERIC,):
            raise ValueError(f"{f.name} looks like {f_fmt.value}, dataset is {fmt.value}; ingest it separately")
        writer: pq.ParquetWriter | None = None
        try:
            for chunk in iter_chunks(f, chunk_lines, fmt):
                if max_lines is not None and total >= max_lines:
                    break
                if max_lines is not None:
                    chunk = chunk[: max_lines - total]
                rows = [parser.parse(e, f.name) for e in chunk]
                total += len(rows)
                table = _rows_to_table(rows)
                if writer is None:
                    writer = pq.ParquetWriter(rec_dir / f"{slugify(f.stem)}.parquet", RECORD_SCHEMA,
                                              compression="snappy")
                writer.write_table(table)
        finally:
            if writer is not None:
                writer.close()
    parse_seconds = time.perf_counter() - t0

    _write_templates(parser, out / "templates.parquet")
    profile = compute_profile(out, fmt=fmt, source_files=[str(f) for f in files],
                              total_lines=total, unparsed=parser.unparsed, parse_seconds=parse_seconds)
    (out / "profile.json").write_text(profile.model_dump_json(indent=2))
    return profile


def _write_templates(parser: LogParser, path: Path) -> None:
    ts = parser.final_templates()
    tbl = pa.table({
        "template_id": pa.array([t.template_id for t in ts], pa.int32()),
        "template": pa.array([t.template for t in ts], pa.string()),
        "count": pa.array([t.count for t in ts], pa.int64()),
        "error_count": pa.array([t.error_count for t in ts], pa.int64()),
        "warn_count": pa.array([t.warn_count for t in ts], pa.int64()),
        "first_seen_line": pa.array([t.first_seen_line for t in ts], pa.int64()),
        "first_seen_source": pa.array([t.first_seen_source for t in ts], pa.string()),
        "first_seen_ts": pa.array(
            [None if t.first_seen_epoch is None else int(t.first_seen_epoch * 1e6) for t in ts], pa.int64()
        ).cast(pa.timestamp("us", tz="UTC")),
    }, schema=TEMPLATE_SCHEMA)
    pq.write_table(tbl, path)


# --------------------------------------------------------------------------- DuckDB access
def connect(ds_dir: str | Path) -> duckdb.DuckDBPyConnection:
    """In-memory DuckDB with `records` and `templates` views over one dataset's Parquet."""
    d = Path(ds_dir)
    con = duckdb.connect(":memory:")
    con.execute("SET TimeZone = 'UTC'")
    rec = (d / "records" / "*.parquet").as_posix()
    con.execute(f"CREATE VIEW records AS SELECT * FROM read_parquet('{rec}')")
    tpl = d / "templates.parquet"
    if tpl.exists():
        con.execute(f"CREATE VIEW templates AS SELECT * FROM read_parquet('{tpl.as_posix()}')")
    return con


def query(ds_dir: str | Path, sql: str, params: list | None = None) -> list[dict]:
    con = connect(ds_dir)
    try:
        cur = con.execute(sql, params or [])
        cols = [c[0] for c in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]
    finally:
        con.close()


def get_lines(ds_dir: str | Path, source_file: str, line_nos: list[int]) -> list[dict]:
    """Fetch exact rows for evidence citations."""
    if not line_nos:
        return []
    ph = ",".join("?" for _ in line_nos)
    return query(ds_dir,
                 f"SELECT source_file, line_no, ts, service, template_id, raw FROM records "
                 f"WHERE source_file = ? AND line_no IN ({ph}) ORDER BY line_no",
                 [source_file, *line_nos])


def load_profile(ds_dir: str | Path) -> DatasetProfile:
    return DatasetProfile.model_validate_json((Path(ds_dir) / "profile.json").read_text())


def list_datasets(processed_dir: str | Path = "data/processed") -> list[str]:
    p = Path(processed_dir)
    return sorted(d.name for d in p.iterdir() if (d / "profile.json").exists()) if p.exists() else []


def compute_profile(ds_dir: Path, fmt: LogFormat, source_files: list[str], total_lines: int,
                    unparsed: int, parse_seconds: float | None = None) -> DatasetProfile:
    con = connect(ds_dir)
    try:
        t_start, t_end, n_ent = con.execute(
            "SELECT min(ts), max(ts), count(DISTINCT entity_id) FROM records").fetchone()
        services = dict(con.execute(
            "SELECT coalesce(service,'(none)'), count(*) FROM records GROUP BY 1 ORDER BY 2 DESC LIMIT 50"
        ).fetchall())
        levels = dict(con.execute("SELECT level, count(*) FROM records GROUP BY 1 ORDER BY 2 DESC").fetchall())
        n_tpl = con.execute("SELECT count(*) FROM templates").fetchone()[0]
        has_labels = con.execute("SELECT count(*) FROM records WHERE label IS NOT NULL").fetchone()[0] > 0
        anomalous = None
        if has_labels:
            if fmt == LogFormat.BGL:
                anomalous = con.execute(
                    "SELECT count(*) FROM records WHERE label IS NOT NULL AND label <> 'normal'").fetchone()[0]
            else:  # entity-level labels: count distinct anomalous entities
                anomalous = con.execute(
                    "SELECT count(DISTINCT entity_id) FROM records WHERE label = 'anomalous'").fetchone()[0]
    finally:
        con.close()

    def _utc(x: datetime | None) -> datetime | None:
        if x is None:
            return None
        return x.astimezone(timezone.utc) if x.tzinfo else x.replace(tzinfo=timezone.utc)

    return DatasetProfile(
        dataset=ds_dir.name,
        log_format=fmt,
        source_files=source_files,
        total_lines=total_lines,
        parsed_lines=total_lines - unparsed,
        unparsed_lines=unparsed,
        time_start=_utc(t_start),
        time_end=_utc(t_end),
        services=services,
        levels=levels,
        template_count=int(n_tpl),
        entity_count=int(n_ent),
        labelled_anomalous=anomalous,
        parquet_path=str(ds_dir / "records"),
        parse_seconds=round(parse_seconds, 2) if parse_seconds is not None else None,
    )


def write_json(path: str | Path, obj: object) -> None:
    Path(path).write_text(json.dumps(obj, indent=2, default=str))
