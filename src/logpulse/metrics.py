"""Key events, time-window metrics, baselines and template-distribution drift.

All numbers come from DuckDB SQL over the Parquet records (no full load in RAM).
"""
from __future__ import annotations

import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .models import KeyEvent, KeyEventType, LogFormat, Template
from .storage import connect, load_profile

# --------------------------------------------------------------------------- key-event vocabulary
# Applied to the *message* (SQL regexp, case-insensitive). Kept narrow on purpose:
# e.g. OpenStack "VM Started (Lifecycle Event)" is normal lifecycle, not a restart.
EVENT_PATTERNS: dict[KeyEventType, str] = {
    KeyEventType.TIMEOUT: r"(^|[^-\w])(timed? ?out|time-out)|deadline exceeded",  # RE2: no lookbehind; skips --timeout flags
    # bare "shutdown" is excluded: sshd logs "Received disconnect ...: Normal Shutdown" for every client hang-up
    KeyEventType.RESTART: (r"\brestart(ed|ing)?\b|\breboot(ed|ing)?\b|has been (re)?started|shutting down"
                           r"|\bshutdown\b(\s+(-[hr]|now|requested|initiated|complete|sequence|of))"),
    KeyEventType.SECURITY: r"authentication failure|failed password|invalid user|break-in|permission denied|unauthori[sz]ed",
    KeyEventType.FAILURE: r"\bfail(ed|ure|ures)?\b|\bfatal\b|\bpanic\b|\bcrash(ed)?\b|\babort(ed)?\b|\bexception\b|unable to|cannot|could not|not found",
}
SLOW_LATENCY_FLOOR_MS = 1000.0
SLOW_LATENCY_MEDIAN_MULT = 4.0
SLOW_DURATION_ROBUST_Z = 3.5
JS_MIN_LINES = 20

DEFAULT_WINDOW_S: dict[LogFormat, int] = {
    LogFormat.OPENSTACK: 60,
    LogFormat.BGL: 300,
    LogFormat.HDFS: 60,
}
NICE_WINDOWS = [10, 30, 60, 300, 900, 1800, 3600, 7200, 21600, 86400]


def choose_window(ds_dir: str | Path, target_windows: int = 400) -> int:
    prof = load_profile(ds_dir)
    if prof.log_format in DEFAULT_WINDOW_S:
        return DEFAULT_WINDOW_S[prof.log_format]
    if prof.time_start is None or prof.time_end is None:
        return 60
    span = max(1.0, (prof.time_end - prof.time_start).total_seconds())
    want = span / target_windows
    return next((w for w in NICE_WINDOWS if w >= want), NICE_WINDOWS[-1])


def _rx(kind: KeyEventType) -> str:
    return "(?i)" + EVENT_PATTERNS[kind]


def _event_case_sql() -> str:
    parts = [f"regexp_matches(message, '{_rx(k)}') AS is_{k.value}" for k in EVENT_PATTERNS]
    return ", ".join(parts)


def thresholds(ds_dir: str | Path) -> dict:
    """Data-derived thresholds for 'slow request'."""
    con = connect(ds_dir)
    try:
        med = con.execute("SELECT median(latency_ms) FROM records WHERE latency_ms IS NOT NULL").fetchone()[0]
    finally:
        con.close()
    slow_ms = max(SLOW_LATENCY_FLOOR_MS, SLOW_LATENCY_MEDIAN_MULT * med) if med is not None else None
    return {"latency_median_ms": med, "slow_latency_ms": slow_ms}


_LABEL_ANOM = "(label IS NOT NULL AND label NOT IN ('normal'))"


def _enriched_sql(slow_ms: float | None) -> str:
    """records + event flags + slow flags (durations judged per operation with a robust z-score)."""
    slow_req = f"(latency_ms > {slow_ms})" if slow_ms is not None else "FALSE"
    return f"""
    WITH base AS (
        SELECT *, {_event_case_sql()},
               regexp_extract(message, 'seconds to (\\w+)', 1) AS op
        FROM records
    ),
    op_med AS (
        SELECT template_id, op, median(duration_ms) AS med
        FROM base WHERE duration_ms IS NOT NULL GROUP BY template_id, op
    ),
    op_stats AS (
        SELECT m.template_id, m.op, m.med, median(abs(b.duration_ms - m.med)) AS mad
        FROM base b JOIN op_med m ON b.template_id = m.template_id AND b.op = m.op
        WHERE b.duration_ms IS NOT NULL GROUP BY m.template_id, m.op, m.med
    )
    SELECT base.*,
           {slow_req} AS is_slow_request,
           (base.duration_ms IS NOT NULL AND s.mad IS NOT NULL AND s.mad > 0
            AND (base.duration_ms - s.med) / (1.4826 * s.mad) > {SLOW_DURATION_ROBUST_Z}) AS is_slow_op
    FROM base LEFT JOIN op_stats s ON base.template_id = s.template_id AND base.op = s.op
    """


# --------------------------------------------------------------------------- windows
def window_metrics(ds_dir: str | Path, window_s: int | None = None, by_service: bool = False) -> pd.DataFrame:
    """One row per non-empty time window (optionally per service)."""
    window_s = window_s or choose_window(ds_dir)
    th = thresholds(ds_dir)
    svc = ", service" if by_service else ""
    sql = f"""
    WITH e AS ({_enriched_sql(th['slow_latency_ms'])})
    SELECT floor(ts_epoch / {window_s}) * {window_s} AS w{svc},
           count(*) AS log_count,
           sum((level IN ('ERROR','FATAL'))::INT) AS error_count,
           sum((level = 'WARN')::INT) AS warn_count,
           sum(is_timeout::INT) AS timeout_count,
           sum(is_restart::INT) AS restart_count,
           sum(is_failure::INT) AS failure_count,
           sum(is_security::INT) AS security_count,
           sum(is_slow_request::INT) AS slow_request_count,
           sum(is_slow_op::INT) AS slow_op_count,
           quantile_cont(latency_ms, 0.95) AS p95_latency_ms,
           max(duration_ms) AS max_duration_ms,
           count(DISTINCT template_id) AS unique_templates,
           sum(is_novel_template::INT) AS novel_templates,
           count(DISTINCT entity_id) AS unique_entities,
           sum({_LABEL_ANOM}::INT) AS label_anomalous_count
    FROM e WHERE ts_epoch IS NOT NULL
    GROUP BY ALL ORDER BY w{svc}
    """
    con = connect(ds_dir)
    try:
        df = con.execute(sql).df()
    finally:
        con.close()
    df["error_rate"] = df["error_count"] / df["log_count"]
    df["warn_rate"] = df["warn_count"] / df["log_count"]
    df["window_start"] = pd.to_datetime(df["w"], unit="s", utc=True)
    df["window_end"] = df["window_start"] + pd.to_timedelta(window_s, unit="s")
    df["window_s"] = window_s
    if not by_service:
        js = template_drift(ds_dir, window_s, df["w"].tolist())
        # template-mix drift is meaningless on near-empty windows
        df["js_divergence"] = [v if n >= JS_MIN_LINES else np.nan for v, n in zip(js, df["log_count"])]
    return df.drop(columns=["w"])


def _js(v: np.ndarray, base: np.ndarray) -> float:
    m = 0.5 * (v + base)
    js = 0.5 * np.sum(v * np.log2(v / m)) + 0.5 * np.sum(base * np.log2(base / m))
    return float(max(0.0, min(1.0, js)))


def template_drift(ds_dir: str | Path, window_s: int, windows: list[float],
                   rolling_windows: int = 24) -> list[float]:
    """Jensen-Shannon divergence (base 2, 0..1) of each window's template mix vs a baseline mix.

    Baseline:
    * dataset with explicit normal + abnormal files (Loghub OpenStack): all records of the normal files;
    * otherwise: a rolling, past-only baseline = the previous `rolling_windows` non-empty windows
      (no look-ahead, so the value is usable for early warning). First window gets NaN.
    Add-one smoothed.
    """
    con = connect(ds_dir)
    try:
        rows = con.execute(f"""
            SELECT floor(ts_epoch / {window_s}) * {window_s} AS w, template_id, count(*) AS n
            FROM records WHERE ts_epoch IS NOT NULL GROUP BY 1, 2
        """).fetchall()
        files = [r[0] for r in con.execute("SELECT DISTINCT source_file FROM records").fetchall()]
        normal_files = [f for f in files if "abnormal" not in f.lower()]
        base_rows = None
        if len(normal_files) < len(files) and normal_files:
            ph = ",".join("?" for _ in normal_files)
            base_rows = con.execute(
                f"SELECT template_id, count(*) FROM records WHERE source_file IN ({ph}) GROUP BY 1", normal_files
            ).fetchall()
    finally:
        con.close()
    if not windows:
        return []
    per_w: dict[float, dict[int, int]] = defaultdict(dict)
    tids: set[int] = set()
    for w, t, n in rows:
        per_w[w][t] = n
        tids.add(t)
    idx = {t: i for i, t in enumerate(sorted(tids))}

    def vec(w: float, eps: float) -> np.ndarray:
        v = np.full(len(idx), eps)
        for t, n in per_w[w].items():
            v[idx[t]] += n
        return v

    out: list[float] = []
    if base_rows is not None:
        base = np.ones(len(idx))
        for t, n in base_rows:
            base[idx[t]] += n
        base /= base.sum()
        for w in windows:
            v = vec(w, 1e-9)
            out.append(_js(v / v.sum(), base))
        return out

    running = np.zeros(len(idx))
    history: list[np.ndarray] = []
    for w in windows:
        raw = vec(w, 0.0)
        if not history:
            out.append(float("nan"))
        else:
            base = running + 1.0
            v = raw + 1e-9
            out.append(_js(v / v.sum(), base / base.sum()))
        history.append(raw)
        running += raw
        if len(history) > rolling_windows:
            running -= history.pop(0)
    return out


# --------------------------------------------------------------------------- baselines
BASELINE_COLS = ["log_count", "error_rate", "warn_rate", "p95_latency_ms", "unique_templates", "js_divergence",
                 "timeout_count", "restart_count", "slow_request_count", "slow_op_count"]


def baselines(windows: pd.DataFrame, by: str | None = None) -> dict:
    """mean / std / median / MAD / p95 per metric (optionally per service)."""

    def _stats(df: pd.DataFrame) -> dict:
        out = {}
        for c in BASELINE_COLS:
            if c not in df:
                continue
            s = df[c].dropna().astype(float)
            if s.empty:
                continue
            med = float(s.median())
            out[c] = {
                "mean": round(float(s.mean()), 6), "std": round(float(s.std(ddof=0)), 6),
                "median": round(med, 6), "mad": round(float((s - med).abs().median()), 6),
                "p95": round(float(s.quantile(0.95)), 6), "max": round(float(s.max()), 6),
            }
        out["windows"] = int(len(df))
        return out

    if by is None:
        return _stats(windows)
    return {str(k): _stats(g) for k, g in windows.groupby(by)}


# --------------------------------------------------------------------------- key events & templates
def key_events(ds_dir: str | Path, limit_per_type: int = 10) -> list[KeyEvent]:
    """Top templates per key-event type (errors, warnings, restarts, timeouts, slow, failure, security)."""
    th = thresholds(ds_dir)
    con = connect(ds_dir)
    try:
        con.execute(f"CREATE TEMP TABLE e AS {_enriched_sql(th['slow_latency_ms'])}")
        conds = {
            KeyEventType.ERROR: "level IN ('ERROR','FATAL')",
            KeyEventType.WARNING: "level = 'WARN'",
            KeyEventType.RESTART: "is_restart",
            KeyEventType.TIMEOUT: "is_timeout",
            KeyEventType.FAILURE: "is_failure",
            KeyEventType.SECURITY: "is_security",
            KeyEventType.SLOW_REQUEST: "(is_slow_request OR is_slow_op)",
        }
        events: list[KeyEvent] = []
        for kind, cond in conds.items():
            rows = con.execute(f"""
                SELECT e.template_id, any_value(t.template) AS template, count(*) AS n,
                       list(DISTINCT coalesce(e.service, '(none)')) AS services,
                       arg_min(e.line_no, coalesce(e.ts_epoch, 0)) AS first_line,
                       arg_min(e.source_file, coalesce(e.ts_epoch, 0)) AS first_file,
                       min(e.ts) AS first_ts
                FROM e LEFT JOIN templates t USING (template_id)
                WHERE {cond}
                GROUP BY e.template_id ORDER BY n DESC LIMIT {limit_per_type}
            """).fetchall()
            for tid, tpl, n, svcs, fl, ff, fts in rows:
                events.append(KeyEvent(event_type=kind, template_id=tid, template=tpl or "", count=n,
                                       services=sorted(svcs)[:10], first_line_no=fl, first_source_file=ff,
                                       first_ts=_utc(fts)))
    finally:
        con.close()
    return events


def key_event_totals(ds_dir: str | Path) -> dict[str, int]:
    th = thresholds(ds_dir)
    con = connect(ds_dir)
    try:
        r = con.execute(f"""
            WITH e AS ({_enriched_sql(th['slow_latency_ms'])})
            SELECT sum((level IN ('ERROR','FATAL'))::INT), sum((level='WARN')::INT), sum(is_restart::INT),
                   sum(is_timeout::INT), sum(is_failure::INT), sum(is_security::INT),
                   sum(is_slow_request::INT), sum(is_slow_op::INT)
            FROM e""").fetchone()
    finally:
        con.close()
    keys = ["error", "warning", "restart", "timeout", "failure", "security", "slow_request", "slow_operation"]
    return {k: int(v or 0) for k, v in zip(keys, r)}


def top_templates(ds_dir: str | Path, n: int = 15) -> list[Template]:
    con = connect(ds_dir)
    try:
        rows = con.execute(f"""
            SELECT template_id, template, count, first_seen_line, first_seen_ts, error_count, warn_count
            FROM templates ORDER BY count DESC LIMIT {n}""").fetchall()
    finally:
        con.close()
    return [Template(template_id=r[0], template=r[1], count=r[2], first_seen_line=r[3], first_seen_ts=_utc(r[4]),
                     error_like=(r[5] or 0) > 0.5 * r[2]) for r in rows]


def rare_error_templates(ds_dir: str | Path, max_count: int = 5, n: int = 10) -> list[Template]:
    """Error-dominated templates seen only a handful of times (classic early-warning candidates)."""
    con = connect(ds_dir)
    try:
        rows = con.execute(f"""
            SELECT template_id, template, count, first_seen_line, first_seen_ts
            FROM templates WHERE count <= {max_count} AND (error_count + warn_count) * 2 >= count
            ORDER BY first_seen_ts NULLS LAST LIMIT {n}""").fetchall()
    finally:
        con.close()
    return [Template(template_id=r[0], template=r[1], count=r[2], first_seen_line=r[3], first_seen_ts=_utc(r[4]),
                     error_like=True) for r in rows]


def operation_durations(ds_dir: str | Path) -> list[dict]:
    """Duration stats per operation ('Took X seconds to <op>'), split by ground-truth label if present."""
    con = connect(ds_dir)
    try:
        rows = con.execute("""
            SELECT regexp_extract(message, 'seconds to (\\w+)', 1) AS op,
                   coalesce(label, 'unlabelled') AS label, count(*) n,
                   round(avg(duration_ms)/1000, 2) mean_s, round(median(duration_ms)/1000, 2) median_s,
                   round(max(duration_ms)/1000, 2) max_s
            FROM records WHERE duration_ms IS NOT NULL
            GROUP BY ALL ORDER BY op, label""").fetchall()
    finally:
        con.close()
    return [dict(zip(["op", "label", "count", "mean_s", "median_s", "max_s"], r)) for r in rows]


def _utc(x: datetime | None) -> datetime | None:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    return x.astimezone(timezone.utc) if x.tzinfo else x.replace(tzinfo=timezone.utc)
