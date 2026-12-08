"""Validation against ground truth: precision / recall / F1, false alarms per day, lead time.

Window level (datasets with per-line labels, e.g. BGL)
  * truth: a window is anomalous if it contains >= 1 labelled alert line
  * only windows AFTER the training split are scored (detectors never saw them)
  * incidents: an alert window preceded by >= `quiet_gap_min` minutes without alert windows
  * detection time = END of the flagged window (you only know a window's counts once it closes)
  * lead time = incident onset (first alert line) - earliest detection in [onset - lookback, onset + grace]
    positive = warned before the first alert line; negative = caught after it started

Entity level (datasets with per-entity labels, e.g. OpenStack VM instances)
  * thresholds come from the normal-run entities; scored on the abnormal-run entities only
"""
from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .anomaly import DetectionResult
from .models import DetectionScore, EarlyWarning, Evidence
from .storage import connect

WINDOW_DETECTORS = {
    "static_threshold": "static_flag",
    "zscore_band": "zscore_trouble",
    "isolation_forest": "if_flag",
    "novel_template": "novel_flag",
    "hybrid": "real_flag",
}


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return round(p, 4), round(r, 4), round(f, 4)


def add_static_baseline(win: pd.DataFrame, train_end) -> pd.DataFrame:
    """The 'traditional' detector: error_count above the training p99 (fixed threshold)."""
    train = win[win["window_start"] < pd.Timestamp(train_end)]
    thr = float(train["error_count"].quantile(0.99)) if len(train) else 0.0
    win = win.copy()
    win["static_flag"] = win["error_count"] > max(thr, 0)
    win["static_threshold"] = thr
    return win


def line_labelled(ds_dir: Path, min_frac: float = 0.9) -> bool:
    """True if (almost) every line carries a label (BGL style), not just some entities (OpenStack style)."""
    con = connect(ds_dir)
    try:
        frac = con.execute("SELECT avg((label IS NOT NULL)::INT) FROM records").fetchone()[0]
    finally:
        con.close()
    return (frac or 0) >= min_frac


def incident_onsets(ds_dir: Path, quiet_gap_min: float = 60.0) -> pd.DataFrame:
    """First alert line of each alert episode (episodes separated by >= quiet_gap_min without alerts)."""
    con = connect(ds_dir)
    try:
        df = con.execute("""
            SELECT ts_epoch, line_no, source_file, raw, label FROM records
            WHERE label IS NOT NULL AND label <> 'normal' AND ts_epoch IS NOT NULL ORDER BY ts_epoch""").df()
    finally:
        con.close()
    if df.empty:
        return df
    gap = df["ts_epoch"].diff().fillna(np.inf) >= quiet_gap_min * 60
    return df[gap].reset_index(drop=True)


def _warned(alarm_t: np.ndarray, on: np.ndarray, lookback_min: float = 60.0) -> int:
    j = np.searchsorted(alarm_t, on - lookback_min * 60, side="left")
    ok = (j < len(alarm_t)) & (alarm_t[np.minimum(j, len(alarm_t) - 1)] < on)
    return int(ok.sum()) if len(alarm_t) else 0


def _shift_chance(alarm_t: np.ndarray, on: np.ndarray, t0: float, t1: float, n: int = 200,
                  observed: int | None = None) -> float | tuple[float, float]:
    """Chance baseline that keeps the alarms' own clustering: slide the whole alarm pattern by random offsets
    (circularly) and count early warnings. A clustered alarm stream covers less time than scattered alarms."""
    if not len(alarm_t) or not len(on):
        return 0.0 if observed is None else (0.0, 1.0)
    rng = np.random.default_rng(0)
    span = t1 - t0
    sims = np.array([_warned(np.sort((alarm_t - t0 + off) % span + t0), on) for off in rng.uniform(0, span, n)])
    if observed is None:
        return float(sims.mean())
    return float(sims.mean()), float((1 + (sims >= observed).sum()) / (n + 1))  # one-sided p-value


def evaluate_windows(ds_dir: str | Path, res: DetectionResult, lookback_min: float = 60.0,
                     quiet_gap_min: float = 60.0) -> tuple[list[DetectionScore], list[EarlyWarning], pd.DataFrame]:
    ds_dir = Path(ds_dir)
    win = add_static_baseline(res.windows, res.train_end)
    if win["label_anomalous_count"].fillna(0).sum() == 0 or not line_labelled(ds_dir):
        return [], [], win
    test = win[win["window_start"] >= pd.Timestamp(res.train_end)].copy()
    truth = test["label_anomalous_count"].fillna(0) > 0
    days = max((test["window_end"].max() - test["window_start"].min()).total_seconds() / 86400, 1e-9)

    onsets = incident_onsets(ds_dir, quiet_gap_min)
    onsets = onsets[onsets["ts_epoch"] >= pd.Timestamp(res.train_end).timestamp()]
    w_end = (test["window_end"] - pd.Timestamp(0, tz="UTC")).dt.total_seconds().to_numpy()
    grace = res.window_s

    scores: list[DetectionScore] = []
    warnings: list[EarlyWarning] = []
    for name, col in WINDOW_DETECTORS.items():
        pred = test[col].astype(bool)
        tp = int((pred & truth).sum())
        fp = int((pred & ~truth).sum())
        fn = int((~pred & truth).sum())
        p, r, f = _prf(tp, fp, fn)
        lab = test["label_anomalous_count"].fillna(0)
        line_recall = round(float(lab[pred].sum() / lab.sum()), 4) if lab.sum() else None
        # if the same number of alarms were fired at random times, how many onsets would get
        # an alarm in the look-back window just by luck?
        leads, detected, early = [], 0, 0
        det_times = w_end[pred.to_numpy()]
        # chance = the same alarm pattern slid to random offsets (keeps its clustering); see predictor.py
        t_lo = pd.Timestamp(res.train_end).timestamp()
        chance = round(_shift_chance(np.sort(det_times), onsets["ts_epoch"].to_numpy(), t_lo,
                                     float(w_end.max()) if len(w_end) else t_lo), 1)
        for o in onsets.itertuples(index=False):
            lo, hi = o.ts_epoch - lookback_min * 60, o.ts_epoch + grace
            hits = det_times[(det_times >= lo) & (det_times <= hi)]
            if len(hits):
                detected += 1
                lead = (o.ts_epoch - hits.min()) / 60
                leads.append(lead)
                early += lead > 0
        scores.append(DetectionScore(
            dataset=res.dataset, level="window", detector=name, precision=p, recall=r, f1=f, tp=tp, fp=fp, fn=fn,
            false_alarms_per_day=round(fp / days, 2), incidents_total=len(onsets), incidents_detected=detected,
            incidents_warned_early=early, early_warnings_expected_by_chance=chance,
            label_line_recall=line_recall,
            median_lead_time_min=round(float(np.median(leads)), 2) if leads else None,
            windows_evaluated=int(len(test))))

    # early warnings from the hybrid detector, with the exact first alert line as the "failure"
    hyb = test[test["real_flag"]]
    hyb_end = (hyb["window_end"] - pd.Timestamp(0, tz="UTC")).dt.total_seconds()
    for o in onsets.itertuples(index=False):
        m = (hyb_end >= o.ts_epoch - lookback_min * 60) & (hyb_end < o.ts_epoch)
        if not m.any():
            continue
        first = hyb[m].iloc[0]
        w0 = int((first["window_start"] - pd.Timestamp(0, tz="UTC")).total_seconds())
        lead = (o.ts_epoch - hyb_end[m].iloc[0]) / 60
        warnings.append(EarlyWarning(
            anomaly_id=f"{res.dataset}-W{w0}",
            warning_ts=first["window_end"].to_pydatetime(),
            failure_ts=_ts(o.ts_epoch),
            lead_time_minutes=round(lead, 2),
            description=f"Hybrid anomaly closed {lead:.1f} min before the first '{o.label}' alert",
            evidence=[Evidence(source_file=o.source_file, line_no=int(o.line_no), raw=o.raw,
                               ts=_ts(o.ts_epoch))],
        ))
    return scores, warnings, win


def _ts(epoch: float):
    return pd.Timestamp(round(epoch * 1e6), unit="us", tz="UTC").to_pydatetime()


ENTITY_DETECTORS = {"robust_zscore": "z_flag", "isolation_forest": "if_flag", "hybrid": "hybrid_flag"}


def evaluate_entities(res: DetectionResult) -> list[DetectionScore]:
    ent = res.entities
    if ent is None or ent.empty or ent["label"].isna().all():
        return []
    test = ent[(ent["split"] == "test") & ent["label"].notna()]
    if test.empty:
        return []
    truth = test["label"] == "anomalous"
    out = []
    for name, col in ENTITY_DETECTORS.items():
        pred = test[col].astype(bool)
        tp, fp, fn = int((pred & truth).sum()), int((pred & ~truth).sum()), int((~pred & truth).sum())
        p, r, f = _prf(tp, fp, fn)
        out.append(DetectionScore(dataset=res.dataset, level="entity", detector=name, precision=p, recall=r, f1=f,
                                  tp=tp, fp=fp, fn=fn, windows_evaluated=int(len(test))))
    return out


def evaluate(ds_dir: str | Path, res: DetectionResult) -> dict:
    ws, warns, win = evaluate_windows(ds_dir, res)
    es = evaluate_entities(res)
    return {"window_scores": ws, "entity_scores": es, "early_warnings": warns, "windows": win}


def score_table(scores: list[DetectionScore]) -> pd.DataFrame:
    return pd.DataFrame([s.model_dump() for s in scores])
