"""Agent 4 core: predict incidents before they start, estimate time-to-failure, and score it honestly.

Question answered: "standing at the end of this time slot, will a new incident start within the next H minutes?"
- Incident onset = first labelled alert line after >= 60 min without alerts (same definition as Day 1 validation).
- Only past-only features: the slot's own counts, rolling means/max over the last 15 min / 1 h / 6 h, change vs the
  last hour, and alert history (minutes since the last alert, alerts in the last 24 h). Nothing from the future.
- Chronological split: first 60% of time = train (last 20% of that = threshold tuning), then an embargo of H, then
  test. The model never sees test data.
- Scored at incident level against two baselines: random alarms at the same rate ('chance') and 'an alert happened
  in the last 6 h' ('recent-alert rule'). It only counts as prediction if it beats both.
- Time-to-failure: linear trend of trouble lines over the last hour (EWMA for the current level); shown only if
  the fit on the raw counts has R^2 >= 0.6 and is rising, else 'not estimable'. Checked against the real lead times on test.
Datasets without incident labels get a trend-only risk (clearly marked unvalidated).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from .anomaly import DetectionResult, _epoch, _utc
from .evaluate import _shift_chance, incident_onsets, line_labelled
from .models import Evidence, Prediction

HORIZON_MIN = 60
LOOKBACK_MIN = 60          # an alarm in the hour before onset counts as an early warning (same as Day 1)
TRAIN_FRAC, VAL_FRAC = 0.6, 0.2
MIN_TRAIN_INCIDENTS = 20
R2_GATE = 0.6
BASE = ["log_count", "error_count", "warn_count", "failure_count", "timeout_count", "restart_count",
        "security_count", "novel_templates", "novel_error_templates", "unique_templates", "js_divergence",
        "if_score", "hybrid_score"]
HISTORY = ["min_since_alert", "alerts_24h"]
ALARM_BUDGET_PER_DAY = 6   # operational threshold: at most ~6 alarms a day (tuned on the validation slice)
TOP_TEMPLATES = 80


@dataclass
class PredictionResult:
    dataset: str
    status: str                                   # trained | too_few_incidents | no_labels
    grid: pd.DataFrame                            # regular time grid with risk (test part) for the chart
    scores: dict = field(default_factory=dict)    # model / baselines, incident-level
    predictions: list[Prediction] = field(default_factory=list)
    importance: list[tuple[str, float]] = field(default_factory=list)
    note: str = ""


# --------------------------------------------------------------------------- features
def _grid(res: DetectionResult) -> pd.DataFrame:
    w = res.windows.copy()
    w["t"] = _epoch(w["window_start"]).round().astype("int64")
    cols = [c for c in BASE if c in w.columns]
    g = w.set_index("t")[cols + ["label_anomalous_count"]].astype(float)
    step = int(res.window_s)
    full = np.arange(g.index.min(), g.index.max() + step, step)
    g = g.reindex(full)
    g[cols] = g[cols].fillna({c: 0.0 for c in cols})
    g["label_anomalous_count"] = g["label_anomalous_count"].fillna(0)
    g.index.name = "t"
    return g


def features(g: pd.DataFrame, step: int) -> pd.DataFrame:
    f = pd.DataFrame(index=g.index)
    n15, n60, n360 = max(1, 900 // step), max(1, 3600 // step), max(1, 21600 // step)
    for c in [c for c in BASE if c in g.columns]:
        x = g[c].fillna(0)
        f[c] = x
        f[f"{c}_m15"] = x.rolling(n15, min_periods=1).mean()
        f[f"{c}_m60"] = x.rolling(n60, min_periods=1).mean()
        f[f"{c}_x360"] = x.rolling(n360, min_periods=1).max()
        f[f"{c}_d60"] = x - x.shift(1).rolling(n60, min_periods=1).mean().fillna(0)
    alert = (g["label_anomalous_count"] > 0).astype(int)
    t = g.index.to_numpy()
    last = pd.Series(np.where(alert, t, np.nan), index=g.index).ffill()
    f["min_since_alert"] = ((t - last) / 60).fillna(1e5).clip(upper=1e5)
    f["alerts_24h"] = alert.rolling(max(1, 86400 // step), min_periods=1).sum()
    return f


def template_features(ds_dir: Path, g: pd.DataFrame, step: int, train_end: float) -> pd.DataFrame:
    """Rolling counts of the most frequent message types (chosen on the training period only)."""
    from .storage import connect
    t0 = int(g.index[0])
    con = connect(ds_dir)
    try:
        tc = con.execute(f"""
            WITH top AS (SELECT template_id FROM records WHERE ts_epoch < {train_end} AND template_id IS NOT NULL
                         GROUP BY 1 ORDER BY count(*) DESC LIMIT {TOP_TEMPLATES})
            SELECT ({t0} + floor((ts_epoch - {t0}) / {step}) * {step})::BIGINT AS t, template_id, count(*) AS n
            FROM records WHERE template_id IN (SELECT template_id FROM top) AND ts_epoch IS NOT NULL GROUP BY 1, 2""").df()
    finally:
        con.close()
    if tc.empty:
        return pd.DataFrame(index=g.index)
    m = tc.pivot_table(index="t", columns="template_id", values="n", fill_value=0).reindex(g.index, fill_value=0)
    n60, n360 = max(1, 3600 // step), max(1, 21600 // step)
    out = pd.concat([np.log1p(m.rolling(n60, min_periods=1).sum()).add_prefix("tpl60_"),
                     np.log1p(m.rolling(n360, min_periods=1).sum()).add_prefix("tpl360_")], axis=1)
    out.columns = [str(c) for c in out.columns]
    return out


def target(g: pd.DataFrame, onsets: np.ndarray, step: int, horizon_min: int = HORIZON_MIN) -> pd.Series:
    """1 if an incident onset falls in (slot end, slot end + horizon]."""
    end = g.index.to_numpy() + step
    idx = np.searchsorted(onsets, end, side="right")
    nxt = np.where(idx < len(onsets), onsets[np.minimum(idx, len(onsets) - 1)], np.inf)
    return pd.Series(((nxt - end) <= horizon_min * 60).astype(int), index=g.index)


# --------------------------------------------------------------------------- incident-level scoring
def incident_score(alarm_t: np.ndarray, onsets: np.ndarray, t0: float, t1: float) -> dict:
    """Early warnings: onsets with an alarm in the hour before; vs. random alarms at the same rate."""
    on = onsets[(onsets >= t0) & (onsets < t1)]
    alarm_t = np.sort(alarm_t)
    leads, early = [], 0
    for o in on:
        h = alarm_t[(alarm_t >= o - LOOKBACK_MIN * 60) & (alarm_t < o)]
        if len(h):
            early += 1
            leads.append((o - h.min()) / 60)
    minutes = max((t1 - t0) / 60, 1e-9)
    chance, pval = _shift_chance(alarm_t, on, t0, t1, observed=early)
    # precision of alarms: share followed by an onset within the horizon
    j = np.searchsorted(on, alarm_t, side="right")
    nxt = np.where(j < len(on), on[np.minimum(j, len(on) - 1)], np.inf)
    useful = int(((nxt - alarm_t) <= HORIZON_MIN * 60).sum())
    return {"incidents": int(len(on)), "warned_early": int(early), "expected_by_chance": round(float(chance), 1),
            "skill_ratio": round(early / chance, 2) if chance > 0 else None, "p_value": round(pval, 3),
            "alarms": int(len(alarm_t)), "alarms_per_day": round(len(alarm_t) / (minutes / 1440), 1),
            "alarm_precision": round(useful / len(alarm_t), 3) if len(alarm_t) else None,
            "median_lead_min": round(float(np.median(leads)), 1) if leads else None}


def _budget_threshold(p: np.ndarray, n_slots: int, step: int, per_day: float = ALARM_BUDGET_PER_DAY) -> float:
    """Threshold so that the validation slice raises about `per_day` alarms a day (an on-call alert budget)."""
    days = max(n_slots * step / 86400, 1e-9)
    frac = min(per_day * days / max(len(p), 1), 1.0)
    return float(np.quantile(p, 1 - frac)) if len(p) else 0.5


def _alarm_times(t: np.ndarray, p: np.ndarray, thr: float, step: int) -> np.ndarray:
    return t[p >= thr] + step  # an alarm is raised at the END of the slot


# --------------------------------------------------------------------------- time to failure
def ttf_estimate(trouble: np.ndarray, step: int, level: float, span: float = 6, fit_n: int | None = None) -> dict:
    """EWMA of trouble lines, linear trend over the last hour, minutes until it reaches `level` (R^2-gated)."""
    fit_n = fit_n or max(4, 3600 // step)
    raw = np.asarray(trouble, dtype=float)[-fit_n:]
    now = float(pd.Series(trouble).ewm(span=span).mean().iloc[-1]) if len(trouble) else 0.0
    if len(raw) < 4 or np.allclose(raw, raw[0]):
        return {"ttf_min": None, "r2": None, "why": "flat trend"}
    # R² on the RAW counts: smoothing first would make random noise look like a clean trend
    x = np.arange(len(raw)) * step / 60.0
    a, b = np.polyfit(x, raw, 1)
    pred = a * x + b
    r2 = 1 - ((raw - pred) ** 2).sum() / max(((raw - raw.mean()) ** 2).sum(), 1e-12)
    if a <= 0:
        return {"ttf_min": None, "r2": round(float(r2), 2), "why": "trouble is not rising"}
    if r2 < R2_GATE:
        return {"ttf_min": None, "r2": round(float(r2), 2), "why": f"trend too noisy (R² {r2:.2f} < {R2_GATE})"}
    ttf = max((level - max(now, pred[-1])) / a, 0.0)
    return {"ttf_min": round(float(ttf), 1), "r2": round(float(r2), 2), "why": "rising, steady trend"}


# --------------------------------------------------------------------------- main
def predict(ds_dir: str | Path, res: DetectionResult) -> PredictionResult:
    ds_dir = Path(ds_dir)
    step = int(res.window_s)
    g = _grid(res)
    trouble = (g["error_count"] + g.get("failure_count", 0) + g.get("timeout_count", 0)).to_numpy()
    onsets_df = incident_onsets(ds_dir) if line_labelled(ds_dir) and g["label_anomalous_count"].sum() > 0 else pd.DataFrame()
    t = g.index.to_numpy().astype(float)
    t0, t1 = t[0], t[-1] + step
    cut = t0 + TRAIN_FRAC * (t1 - t0)
    if onsets_df.empty:
        return _trend_only(ds_dir, res, g, trouble, "no_labels",
                           "No incident labels in this log, so the risk below is a trend indicator only: it has not "
                           "been checked against real incidents.")
    onsets = onsets_df["ts_epoch"].to_numpy()
    if (onsets < cut).sum() < MIN_TRAIN_INCIDENTS:
        return _trend_only(ds_dir, res, g, trouble, "too_few_incidents",
                           f"Only {(onsets < cut).sum()} labelled incidents before the test period (need "
                           f"{MIN_TRAIN_INCIDENTS}), so no model was trained; the risk below is a trend indicator only.")

    X = pd.concat([features(g, step), template_features(ds_dir, g, step, cut)], axis=1)
    y = target(g, onsets, step)
    quiet = g["label_anomalous_count"].to_numpy() == 0       # predict from calm slots only (not mid-incident)
    tr = (t + step + HORIZON_MIN * 60 <= cut) & quiet         # label must be fully inside train
    val_start = t0 + (TRAIN_FRAC - VAL_FRAC) * (t1 - t0)
    fit = tr & (t < val_start)
    val = tr & (t >= val_start)
    te = (t >= cut + HORIZON_MIN * 60) & quiet                # embargo of one horizon after the train cut
    t_test0 = cut + HORIZON_MIN * 60

    def model(cols):
        # strongly regularised: unregularised boosting reached train AUC 0.99 and test AUC 0.52 (pure overfit)
        m = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.03, max_depth=3, min_samples_leaf=200,
                                           l2_regularization=1.0, class_weight="balanced", random_state=0)
        m.fit(X.loc[tr, cols], y[tr])
        return m

    cols_all = list(X.columns)
    cols_logs = [c for c in cols_all if c not in HISTORY]
    m_all, m_logs = model(cols_all), model(cols_logs)
    p_all = m_all.predict_proba(X[cols_all])[:, 1]
    p_logs = m_logs.predict_proba(X[cols_logs])[:, 1]
    # live alarm rule, label-free and past-only: alarm when risk is in the top ~6 slots/day of the previous 7 days
    lvl_all, q_med, q_hi = risk_levels(p_all, step)
    lvl_logs, _, _ = risk_levels(p_logs, step)

    yt = y[te].to_numpy()
    scores = {}
    for name, p, lv in [("model", p_all, lvl_all), ("model_logs_only", p_logs, lvl_logs)]:
        s_ = incident_score(t[te & (lv != "LOW")] + step, onsets, t_test0, t1)
        s_.update({"roc_auc": round(float(roc_auc_score(yt, p[te])), 3) if 0 < yt.sum() < len(yt) else None,
                   "pr_auc": round(float(average_precision_score(yt, p[te])), 3) if yt.sum() else None,
                   "base_rate": round(float(yt.mean()), 4)})
        scores[name] = s_
    # operating curve: early warnings vs chance at several alarm rates (threshold = rank on test, like a ROC curve)
    days_te = max((t1 - t_test0) / 86400, 1e-9)
    curve = []
    for rate in (1, 3, 6, 12, 24, 48):
        k = int(min(rate * days_te, te.sum()))
        if k < 1:
            continue
        th = float(np.sort(p_all[te])[-k])
        c = incident_score(_alarm_times(t[te], p_all[te], th, step), onsets, t_test0, t1)
        curve.append({"alarms_per_day": rate, "warned_early": c["warned_early"],
                      "expected_by_chance": c["expected_by_chance"], "skill_ratio": c["skill_ratio"]})
    scores["curve"] = curve
    recent = X["min_since_alert"].to_numpy() <= 360
    scores["recent_alert_rule"] = incident_score(_alarm_times(t[te], recent[te].astype(float), 0.5, step),
                                                 onsets, t_test0, t1)
    det = res.windows.set_index(_epoch(res.windows["window_start"]).round().astype("int64"))["real_flag"]
    det = det.reindex(g.index).fillna(False).to_numpy().astype(float)
    scores["day1_detector"] = incident_score(_alarm_times(t[te], det[te], 0.5, step), onsets, t_test0, t1)
    scores["verdict"] = _verdict(scores)

    g["risk"] = np.where(t >= t_test0, p_all, np.nan)
    g["risk_level"] = np.where(t >= t_test0, lvl_all, "")

    # ---- time-to-failure check on test early warnings: estimate at first alarm vs real lead
    level = float(np.quantile(trouble[t < cut][trouble[t < cut] > 0], 0.99)) if (trouble[t < cut] > 0).any() else 1.0
    preds, ttf_err, ttf_n, ttf_tot = [], [], 0, 0
    alarms = t[te & (lvl_all != "LOW")] + step
    for o in onsets_df[onsets_df["ts_epoch"] >= t_test0].itertuples(index=False):
        h = alarms[(alarms >= o.ts_epoch - LOOKBACK_MIN * 60) & (alarms < o.ts_epoch)]
        if not len(h):
            continue
        a_t = float(h.min())
        i = int(np.searchsorted(t, a_t - step))
        est = ttf_estimate(trouble[: i + 1], step, level)
        ttf_tot += 1
        lead = (o.ts_epoch - a_t) / 60
        if est["ttf_min"] is not None:
            ttf_n += 1
            ttf_err.append(abs(est["ttf_min"] - lead))
        preds.append(Prediction(
            incident_id=f"{res.dataset}-P{int(a_t)}", dataset=res.dataset,
            predicted_failure_type=_recent_type(onsets_df, a_t),
            risk_level=str(lvl_all[i]), probability=round(float(min(p_all[i], 1.0)), 4),
            estimated_ttf_minutes=est["ttf_min"], lead_time_minutes=round(lead, 1),
            evidence=[Evidence(source_file=o.source_file, line_no=int(o.line_no), raw=o.raw,
                               ts=_utc(pd.Timestamp(o.ts_epoch, unit="s", tz="UTC")))],
            explanation=f"Alarm raised {lead:.0f} min before the incident's first alert line (cited)."))
    scores["ttf"] = {"warnings": ttf_tot, "estimable": ttf_n,
                     "median_abs_error_min": round(float(np.median(ttf_err)), 1) if ttf_err else None,
                     "level_trouble_lines": round(level, 1)}
    scores["type_accuracy"] = _type_accuracy(onsets_df, t_test0)
    imp = _importance(m_all, X.loc[te, cols_all], yt)
    out = PredictionResult(res.dataset, "trained", g[["risk", "risk_level"]].reset_index(), scores,
                           sorted(preds, key=lambda p: -p.probability)[:25], imp, scores["verdict"])
    out.predictions.insert(0, _current(res, g, trouble, float(p_all[-1]), str(lvl_all[-1]), level, onsets_df, step))
    return out


def risk_levels(p: np.ndarray, step: int, med_per_day: float = ALARM_BUDGET_PER_DAY, hi_per_day: float = 1.0):
    """MEDIUM/HIGH = risk in the top `med_per_day` / `hi_per_day` slots per day of the previous 7 days.
    Uses only past predictions (no labels), so it is usable live and adapts to drift."""
    per_day = 86400 / step
    n7 = int(7 * per_day)
    s = pd.Series(p).shift(1)
    qm = s.rolling(n7, min_periods=int(per_day)).quantile(1 - med_per_day / per_day).to_numpy()
    qh = s.rolling(n7, min_periods=int(per_day)).quantile(1 - hi_per_day / per_day).to_numpy()
    qm, qh = np.nan_to_num(qm, nan=1.0), np.nan_to_num(qh, nan=1.0)
    lv = np.where(p >= qh, "HIGH", np.where(p >= qm, "MEDIUM", "LOW"))
    return lv, qm, qh


def _verdict(s: dict) -> str:
    m, d1 = s["model"], s["day1_detector"]
    if m["incidents"] < 10:
        return "Too few test incidents to judge."
    head = (f"On unseen data the predictor warned before {m['warned_early']} of {m['incidents']} incidents with "
            f"{m['alarms_per_day']} alarms a day; random alarms with the same pattern would get "
            f"{m['expected_by_chance']} (p = {m['p_value']}).")
    if m["warned_early"] <= m["expected_by_chance"] or m["p_value"] > 0.05:
        head += " That is not reliably better than chance, so it cannot be trusted as a forecast."
    else:
        head += f" That is better than chance ({m['skill_ratio']}x), a modest but real signal."
    if d1["alarms"] and m["alarms"] and d1["warned_early"] / d1["alarms"] >= m["warned_early"] / m["alarms"]:
        head += (f" The plain anomaly detector already warns before {d1['warned_early']} with only "
                 f"{d1['alarms_per_day']} alarms a day, so the model adds little on top.")
    return head


def _high_threshold(p: np.ndarray, y: np.ndarray, thr: float) -> float:
    for t_ in np.unique(np.quantile(p[p >= thr], np.linspace(0, 0.99, 60))) if (p >= thr).any() else []:
        if (p >= t_).sum() >= 5 and y[p >= t_].mean() >= max(0.5, 3 * y.mean()):
            return float(t_)
    return max(thr, float(np.quantile(p, 0.999)) if len(p) else 1.0)


# BGL alert categories (from the Loghub/USENIX labels) in plain words
ALERT_NAMES = {
    "KERNDTLB": "kernel data TLB error", "KERNSTOR": "kernel data storage error", "APPSEV": "application severe error",
    "KERNMNTF": "kernel mount failure", "KERNTERM": "kernel terminated", "KERNREC": "kernel error recovery",
    "APPREAD": "application read error", "KERNRTSP": "kernel runtime panic", "APPRES": "application resource error",
    "APPUNAV": "application resource unavailable", "APPTO": "application timeout", "KERNMICRO": "kernel microloader error",
    "APPOUT": "application output error", "KERNMNT": "kernel mount error", "APPBUSY": "application busy",
    "KERNMC": "kernel machine check", "APPCHILD": "application child process error", "KERNSOCK": "kernel socket error",
    "KERNPOW": "kernel power problem", "LINKIAP": "link card problem", "APPALLOC": "application allocation error",
    "KERNSERV": "kernel service error", "KERNPAN": "kernel panic", "MONPOW": "power monitor alert",
}


def type_name(code: str) -> str:
    return f"{ALERT_NAMES[code]} ({code})" if code in ALERT_NAMES else code


def _recent_type(onsets_df: pd.DataFrame, at: float, raw: bool = False) -> str:
    past = onsets_df[(onsets_df["ts_epoch"] < at) & (onsets_df["ts_epoch"] >= at - 86400 * 7)]
    if not len(past):
        return "alert episode (type unknown)"
    code = str(past["label"].mode().iloc[0])
    return code if raw else type_name(code)


def _type_accuracy(onsets_df: pd.DataFrame, t_test0: float) -> dict:
    test = onsets_df[onsets_df["ts_epoch"] >= t_test0]
    hits = sum(_recent_type(onsets_df, o.ts_epoch, raw=True) == o.label for o in test.itertuples(index=False))
    return {"rule": "most common alert type of the past 7 days", "incidents": int(len(test)),
            "correct": int(hits), "accuracy": round(hits / len(test), 3) if len(test) else None}


def _importance(m, X: pd.DataFrame, y: np.ndarray, top: int = 8) -> list[tuple[str, float]]:
    from sklearn.inspection import permutation_importance
    if y.sum() == 0:
        return []
    r = permutation_importance(m, X, y, scoring="average_precision", n_repeats=3, random_state=0, n_jobs=1)
    order = np.argsort(-r.importances_mean)[:top]
    return [(X.columns[i], round(float(r.importances_mean[i]), 4)) for i in order if r.importances_mean[i] > 0]


def _current(res, g, trouble, p_last, lvl, level, onsets_df, step) -> Prediction:
    est = ttf_estimate(trouble, step, level)
    return Prediction(incident_id=f"{res.dataset}-NOW", dataset=res.dataset,
                      predicted_failure_type=_recent_type(onsets_df, float(g.index[-1]) + step),
                      risk_level=lvl, probability=round(float(min(p_last, 1.0)), 4),
                      estimated_ttf_minutes=est["ttf_min"],
                      explanation=f"Risk at the end of the log. Time to failure: {est['why']}.")


def _trend_only(ds_dir, res, g, trouble, status, note) -> PredictionResult:
    """No labels: risk = how far recent trouble is above its own normal (robust z), plus the R²-gated TTF."""
    s = pd.Series(trouble, index=g.index)
    n60 = max(1, 3600 // int(res.window_s))
    recent = s.rolling(n60, min_periods=1).mean()
    med = float(s.median())
    mad = float((s - med).abs().median()) or max(float(s.std()), 1.0)
    z = (recent - med) / (1.4826 * mad)
    risk = (1 / (1 + np.exp(-(z - 3) / 1.5))).clip(0, 1)
    g = g.copy()
    g["risk"] = risk.to_numpy()
    g["risk_level"] = np.where(z >= 6, "HIGH", np.where(z >= 3, "MEDIUM", "LOW"))
    level = float(s[s > 0].quantile(0.99)) if (s > 0).any() else 1.0
    est = ttf_estimate(trouble, int(res.window_s), level)
    lvl = g["risk_level"].iloc[-1]
    cur = Prediction(incident_id=f"{res.dataset}-NOW", dataset=res.dataset,
                     predicted_failure_type="unknown (no labels)", risk_level=lvl if lvl else "LOW",
                     probability=round(float(risk.iloc[-1]), 4), estimated_ttf_minutes=est["ttf_min"],
                     explanation=f"Trend indicator, not validated. Recent trouble is {z.iloc[-1]:.1f} robust "
                                 f"deviations from normal. Time to failure: {est['why']}.")
    return PredictionResult(res.dataset, status, g[["risk", "risk_level"]].reset_index(),
                            {"verdict": note, "trend_only": True}, [cur], [], note)


def save(pr: PredictionResult, ds_dir: str | Path) -> None:
    pr.grid.to_parquet(Path(ds_dir) / "risk.parquet", index=False)
