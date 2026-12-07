"""Two-layer anomaly detection with exact evidence.

Layer A - time windows (any dataset with timestamps):
  1. rolling, past-only z-score band  : x > mean + max(3*std, 20% of mean)  (no look-ahead)
  2. IsolationForest                  : multivariate window features, fit on the earliest
                                        `train_frac` of windows only, per-feature attribution
  3. novel error templates            : Drain3 templates first seen after warm-up that are error-like
  4. template-mix drift (JS)          : above the training p99, on windows with enough lines
  -> hybrid vote + spike-vs-anomaly gate -> REAL_ANOMALY | BENIGN_TRAFFIC_SPIKE

Layer B - entity sessions (OpenStack VM instances, HDFS blocks):
  robust z-scores of per-entity features (op durations, line/template counts, warnings, span)
  + IsolationForest, both fit on entities from known-normal runs only; thresholds are the
  training p99.5 so they are never tuned on the test labels.

Every anomaly carries Evidence: exact source_file + line_no + raw line, read back from Parquet.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from . import metrics as M
from .models import Anomaly, Evidence, Signal
from .storage import connect, load_profile

ZSCORE_FEATURES = ["error_count", "warn_count", "failure_count", "timeout_count", "security_count",
                   "restart_count", "slow_request_count", "slow_op_count", "p95_latency_ms", "log_count"]
# features whose spike alone indicates *trouble* (log_count alone = traffic)
TROUBLE_FEATURES = [f for f in ZSCORE_FEATURES if f != "log_count"]
IF_FEATURES = ["log_count", "error_count", "warn_count", "failure_count", "timeout_count", "security_count",
               "restart_count", "slow_request_count", "slow_op_count", "error_rate", "warn_rate",
               "unique_templates", "novel_error_templates", "js_divergence", "p95_latency_ms"]
COUNT_FEATURES = {"log_count", "error_count", "warn_count", "failure_count", "timeout_count", "security_count",
                  "restart_count", "slow_request_count", "slow_op_count", "unique_templates",
                  "novel_error_templates"}
MIN_ABS = {"p95_latency_ms": 0.0}  # count features need >= MIN_COUNT, latency any value
MIN_COUNT = 5


@dataclass
class DetectorConfig:
    window_s: int | None = None
    rolling_windows: int | None = None  # default: ~1 day of windows, clamped to [30, 500]
    z_k: float = 3.0
    z_frac: float = 0.20
    train_frac: float = 0.30
    if_contamination: float = 0.02
    js_min_lines: int = M.JS_MIN_LINES
    entity_threshold_q: float = 0.995
    random_state: int = 42
    max_evidence_lines: int = 3


@dataclass
class DetectionResult:
    dataset: str
    window_s: int
    windows: pd.DataFrame  # per-window features + detector flags/scores
    anomalies: list[Anomaly] = field(default_factory=list)
    entities: pd.DataFrame | None = None  # per-entity features + scores (if entity layer ran)
    config: DetectorConfig = field(default_factory=DetectorConfig)
    train_end: datetime | None = None


# =========================================================================== layer A: windows
def _novel_error_counts(ds_dir: Path, window_s: int) -> pd.DataFrame:
    fail_rx = "(?i)" + M.EVENT_PATTERNS[M.KeyEventType.FAILURE]
    con = connect(ds_dir)
    try:
        return con.execute(f"""
            SELECT floor(ts_epoch / {window_s}) * {window_s} AS w, count(*) AS novel_error_templates
            FROM records
            WHERE is_novel_template AND (level IN ('ERROR','FATAL') OR regexp_matches(message, '{fail_rx}'))
            GROUP BY 1""").df()
    finally:
        con.close()


def rolling_zscores(win: pd.DataFrame, cfg: DetectorConfig, n_roll: int) -> pd.DataFrame:
    """Past-only rolling band per feature. Returns z-scores and boolean breaches."""
    out = pd.DataFrame(index=win.index)
    for f in ZSCORE_FEATURES:
        x = win[f].astype(float)
        hist = x.shift(1).rolling(n_roll, min_periods=10)
        mu = hist.mean().fillna(0.0)
        sd = hist.std(ddof=0).fillna(0.0)
        width = np.maximum(cfg.z_k * sd, cfg.z_frac * mu)
        z = (x - mu) / np.maximum(sd, 1e-9)
        floor = MIN_ABS.get(f, MIN_COUNT)
        breach = (x > mu + width) & (x >= floor) & hist.count().ge(10) & x.notna()
        out[f"z_{f}"] = z.where(sd > 0, np.where(x > mu, 99.0, 0.0)).clip(-99, 99)
        out[f"band_{f}"] = breach
    return out


def detect_windows(ds_dir: str | Path, cfg: DetectorConfig | None = None) -> tuple[pd.DataFrame, datetime]:
    ds_dir = Path(ds_dir)
    cfg = cfg or DetectorConfig()
    window_s = cfg.window_s or M.choose_window(ds_dir)
    win = M.window_metrics(ds_dir, window_s).sort_values("window_start").reset_index(drop=True)
    w_epoch = _epoch(win["window_start"])
    nov = _novel_error_counts(ds_dir, window_s)
    win["novel_error_templates"] = w_epoch.map(dict(zip(nov["w"], nov["novel_error_templates"]))).fillna(0).astype(int)

    n_roll = cfg.rolling_windows or int(min(500, max(30, 86400 // window_s)))
    z = rolling_zscores(win, cfg, n_roll)
    win = pd.concat([win, z], axis=1)
    band_cols = [f"band_{f}" for f in ZSCORE_FEATURES]
    trouble_cols = [f"band_{f}" for f in TROUBLE_FEATURES]
    win["zscore_flag"] = win[band_cols].any(axis=1)
    win["zscore_trouble"] = win[trouble_cols].any(axis=1)
    win["zscore_max"] = win[[f"z_{f}" for f in ZSCORE_FEATURES]].max(axis=1)

    # ---- IsolationForest (fit on earliest windows only)
    n_train = max(20, int(len(win) * cfg.train_frac))
    X = win[IF_FEATURES].astype(float).copy()
    X["js_divergence"] = X["js_divergence"].fillna(0.0)
    X["p95_latency_ms"] = X["p95_latency_ms"].fillna(0.0)
    for c in COUNT_FEATURES & set(IF_FEATURES):
        X[c] = np.log1p(X[c])
    train = X.iloc[:n_train]
    if len(win) >= 30:
        iso = IsolationForest(n_estimators=200, contamination=cfg.if_contamination,
                              random_state=cfg.random_state).fit(train)
        win["if_score"] = -iso.decision_function(X)  # > 0 means anomalous
        win["if_flag"] = win["if_score"] > 0
    else:
        win["if_score"] = 0.0
        win["if_flag"] = False
    mu, sd = train.mean(), train.std(ddof=0).replace(0, np.nan)
    dev = ((X - mu) / sd).fillna(0.0)
    win["if_top_features"] = [
        ",".join(f"{c}" for c in row.sort_values(ascending=False).index[:3] if row[c] > 2) for _, row in dev.iterrows()
    ]

    # ---- novel error templates + JS drift (threshold from training windows)
    win["novel_flag"] = win["novel_error_templates"] > 0
    js_train = win["js_divergence"].iloc[:n_train].dropna()
    js_thr = float(js_train.quantile(0.99)) if len(js_train) >= 10 else 0.5
    win["js_threshold"] = js_thr
    win["js_flag"] = (win["js_divergence"] > js_thr) & (win["log_count"] >= cfg.js_min_lines)

    # ---- hybrid vote + spike-vs-anomaly gate
    win["hybrid_score"] = (0.40 * win["zscore_trouble"] + 0.30 * win["if_flag"] + 0.20 * win["novel_flag"]
                           + 0.10 * win["js_flag"] + 0.05 * (win["zscore_flag"] & ~win["zscore_trouble"]))
    win["hybrid_score"] = (win["hybrid_score"] + 0.1 * np.tanh(win["zscore_max"].clip(lower=0) / 10)).clip(0, 1)
    candidate = win["zscore_flag"] | win["if_flag"] | win["novel_flag"] | win["js_flag"]
    trouble = win["zscore_trouble"] | win["novel_flag"]
    # benign = flagged, but nothing trouble-like moved: pure traffic surge / idle mix shift
    win["candidate"] = candidate
    win["classification"] = np.where(candidate & trouble, "REAL_ANOMALY",
                                     np.where(candidate, "BENIGN_TRAFFIC_SPIKE", ""))
    # IsolationForest alone needs a trouble-ish feature among its top deviations to count as real
    if_trouble = win["if_flag"] & win["if_top_features"].str.contains(
        "error|failure|timeout|security|restart|slow|latency|novel", regex=True)
    win.loc[candidate & ~trouble & if_trouble, "classification"] = "REAL_ANOMALY"
    win["real_flag"] = win["classification"] == "REAL_ANOMALY"
    # benign windows can be unusually QUIET as well as busy: label the direction honestly in the summary
    win["traffic_dip"] = win["log_count"] < win["log_count"].median()
    win["severity"] = np.select([win["hybrid_score"] >= 0.65, win["hybrid_score"] >= 0.35], ["HIGH", "MEDIUM"], "LOW")

    train_end = win["window_start"].iloc[min(n_train, len(win) - 1)].to_pydatetime()
    return win, train_end


# =========================================================================== layer B: entities
ENTITY_TYPES = ("instance", "block")
TRUNCATION_MARGIN_S = 60.0
SHAPE_FEATURES = ["n_lines", "n_templates", "span_s"]  # unreliable for sessions cut by the file boundary


def entity_features(ds_dir: Path) -> pd.DataFrame:
    con = connect(ds_dir)
    try:
        types = [r[0] for r in con.execute(
            "SELECT DISTINCT entity_type FROM records WHERE entity_type IS NOT NULL").fetchall()]
        etype = next((t for t in ENTITY_TYPES if t in types), None)
        if etype is None:
            return pd.DataFrame()
        base = con.execute(f"""
            SELECT entity_id, any_value(entity_type) AS entity_type,
                   any_value(source_file) AS source_file,
                   count(*) AS n_lines, count(DISTINCT template_id) AS n_templates,
                   sum((level IN ('WARN','ERROR','FATAL'))::INT) AS n_warn_err,
                   max(ts_epoch) - min(ts_epoch) AS span_s,
                   min(ts) AS first_ts, max(ts) AS last_ts,
                   max(label) AS label
            FROM records WHERE entity_type = '{etype}' GROUP BY entity_id""").df()
        bounds = con.execute(
            "SELECT source_file, min(ts_epoch) AS f0, max(ts_epoch) AS f1 FROM records GROUP BY 1").df()
        e_t = con.execute(f"""
            SELECT entity_id, min(ts_epoch) AS e0, max(ts_epoch) AS e1
            FROM records WHERE entity_type = '{etype}' GROUP BY 1""").df()
        ops = con.execute(f"""
            SELECT entity_id, regexp_extract(message, 'seconds to (\\w+)', 1) AS op, max(duration_ms) / 1000 AS s
            FROM records WHERE entity_type = '{etype}' AND duration_ms IS NOT NULL GROUP BY 1, 2""").df()
    finally:
        con.close()
    # sessions that touch the start/end of their log file may be cut off by the file boundary
    b = e_t.merge(base[["entity_id", "source_file"]], on="entity_id").merge(bounds, on="source_file")
    trunc = set(b.loc[(b["e0"] - b["f0"] < TRUNCATION_MARGIN_S) | (b["f1"] - b["e1"] < TRUNCATION_MARGIN_S),
                      "entity_id"])
    base["truncated"] = base["entity_id"].isin(trunc)
    if not ops.empty:
        piv = ops.pivot_table(index="entity_id", columns="op", values="s", aggfunc="max")
        piv.columns = [f"dur_{c}_s" for c in piv.columns]
        base = base.merge(piv, left_on="entity_id", right_index=True, how="left")
    # deterministic row order (SQL GROUP BY order is not), so model fits are reproducible
    return base.sort_values("entity_id").reset_index(drop=True)


def detect_entities(ds_dir: str | Path, cfg: DetectorConfig | None = None) -> pd.DataFrame:
    """Score every entity session; thresholds from known-normal runs (or all data if none)."""
    cfg = cfg or DetectorConfig()
    ds_dir = Path(ds_dir)
    ent = entity_features(ds_dir)
    if ent.empty:
        return ent
    feats = [c for c in ent.columns if c.startswith("dur_")] + ["n_lines", "n_templates", "n_warn_err", "span_s"]
    is_normal_file = ~ent["source_file"].str.contains("abnormal", case=False)
    train_mask = is_normal_file if (is_normal_file.any() and (~is_normal_file).any()) else pd.Series(True, index=ent.index)
    ent["split"] = np.where(train_mask, "train", "test")
    X = ent[feats].astype(float)
    Xtr = X[train_mask]
    med = Xtr.median()
    mad = (Xtr - med).abs().median()
    scale = np.maximum(1.4826 * mad, np.maximum(0.05 * med.abs(), 1e-6)).fillna(1.0)
    Z = (X - med) / scale
    # durations / warnings / span: only "worse" (upward) matters; counts: both directions
    up_only = [c for c in feats if c.startswith("dur_")] + ["n_warn_err", "span_s"]
    Zs = Z.copy()
    Zs[up_only] = Zs[up_only].clip(lower=0)
    Zs = Zs.abs().fillna(0.0)
    Zs.loc[ent["truncated"], SHAPE_FEATURES] = 0.0
    # per-feature thresholds = training quantile of that feature's z (never tuned on test labels)
    thr = Zs[train_mask].quantile(cfg.entity_threshold_q).clip(lower=3.0)
    ratio = Zs / thr
    ent["z_score"] = Zs.max(axis=1)
    ent["z_ratio"] = ratio.max(axis=1)
    ent["z_top_feature"] = ratio.idxmax(axis=1)
    ent["z_threshold"] = [float(thr[f]) for f in ent["z_top_feature"]]
    ent["z_flag"] = ent["z_ratio"] > 1.0
    Xf = X.fillna(Xtr.median()).fillna(0.0)
    iso = IsolationForest(n_estimators=200, contamination="auto", random_state=cfg.random_state).fit(Xf[train_mask])
    ent["if_score"] = -iso.decision_function(Xf)
    if_thr = float(ent.loc[train_mask, "if_score"].quantile(cfg.entity_threshold_q))
    ent["if_flag"] = ent["if_score"] > if_thr
    # IsolationForest on ~2k sessions proved unstable (its hits change with row order alone), so the
    # decision is the interpretable robust-z rule; IF only adds to the score / ranking.
    ent["hybrid_flag"] = ent["z_flag"]
    ent["score"] = (0.75 * np.tanh(ent["z_ratio"] / 2) + 0.25 * ent["if_flag"]).clip(0, 1)
    for c in feats:
        ent[f"zv_{c}"] = Z[c]
    return ent


# =========================================================================== evidence
def window_evidence(ds_dir: Path, window_s: int, window_starts: list[float], k: int = 3) -> dict[float, list[Evidence]]:
    """First line of the k most 'trouble-like' templates in each flagged window."""
    if not window_starts:
        return {}
    fail_rx = "(?i)" + M.EVENT_PATTERNS[M.KeyEventType.FAILURE]
    con = connect(ds_dir)
    try:
        con.register("flagged", pd.DataFrame({"w": window_starts}))
        df = con.execute(f"""
            WITH r AS (
                SELECT floor(ts_epoch / {window_s}) * {window_s} AS w, source_file, line_no, ts, service,
                       template_id, raw,
                       CASE WHEN is_novel_template AND level IN ('ERROR','FATAL') THEN 0
                            WHEN level = 'FATAL' THEN 1 WHEN level = 'ERROR' THEN 2
                            WHEN regexp_matches(message, '{fail_rx}') THEN 3
                            WHEN level = 'WARN' THEN 4 ELSE 9 END AS prio
                FROM records WHERE ts_epoch IS NOT NULL
            ),
            f AS (SELECT r.* FROM r SEMI JOIN flagged USING (w)),
            firsts AS (
                SELECT *, row_number() OVER (PARTITION BY w, template_id ORDER BY ts, line_no) AS rn_t,
                       count(*) OVER (PARTITION BY w, template_id) AS n_t
                FROM f
            ),
            ranked AS (
                SELECT *, row_number() OVER (PARTITION BY w ORDER BY prio, n_t DESC, ts) AS rk
                FROM firsts WHERE rn_t = 1
            )
            SELECT w, source_file, line_no, ts, service, template_id, raw FROM ranked WHERE rk <= {k}
            ORDER BY w, rk""").df()
    finally:
        con.close()
    out: dict[float, list[Evidence]] = {}
    for r in df.itertuples(index=False):
        out.setdefault(float(r.w), []).append(Evidence(
            source_file=r.source_file, line_no=int(r.line_no), raw=r.raw, ts=_utc(r.ts),
            service=r.service, template_id=int(r.template_id)))
    return out


def entity_evidence(ds_dir: Path, entity_ids: list[str], k: int = 4) -> dict[str, list[Evidence]]:
    if not entity_ids:
        return {}
    con = connect(ds_dir)
    try:
        con.register("ents", pd.DataFrame({"entity_id": entity_ids}))
        df = con.execute(f"""
            WITH f AS (SELECT * FROM records SEMI JOIN ents USING (entity_id)),
            ranked AS (
                SELECT *, row_number() OVER (PARTITION BY entity_id ORDER BY
                    (duration_ms IS NOT NULL) DESC, duration_ms DESC NULLS LAST,
                    (level IN ('WARN','ERROR','FATAL')) DESC, ts) AS rk
                FROM f)
            SELECT entity_id, source_file, line_no, ts, service, template_id, raw FROM ranked
            WHERE rk <= {k} ORDER BY entity_id, line_no""").df()
    finally:
        con.close()
    out: dict[str, list[Evidence]] = {}
    for r in df.itertuples(index=False):
        out.setdefault(r.entity_id, []).append(Evidence(
            source_file=r.source_file, line_no=int(r.line_no), raw=r.raw, ts=_utc(r.ts),
            service=r.service, template_id=int(r.template_id)))
    return out


# =========================================================================== assemble
def _signals(row: pd.Series) -> list[Signal]:
    sig = []
    for f in ZSCORE_FEATURES:
        if row.get(f"band_{f}"):
            sig.append(Signal(name=f, value=float(row[f]), z_score=round(float(row[f"z_{f}"]), 2)))
    if row.get("if_flag"):
        # IF outlier score > 0 = more isolated than the training contamination cut-off
        sig.append(Signal(name="isolation_forest_outlier_score", value=round(float(row["if_score"]), 4)))
    if row.get("novel_flag"):
        sig.append(Signal(name="novel_error_templates", value=float(row["novel_error_templates"]), threshold=0))
    if row.get("js_flag"):
        sig.append(Signal(name="js_divergence", value=round(float(row["js_divergence"]), 4),
                          threshold=round(float(row["js_threshold"]), 4)))
    return sig


def _summary(row: pd.Series, sigs: list[Signal]) -> str:
    parts = []
    for s in sigs[:4]:
        if s.z_score is not None:
            parts.append(f"{s.name}={s.value:g} (z={s.z_score:g})")
        else:
            parts.append(f"{s.name}={s.value:g}")
    if row["classification"] == "BENIGN_TRAFFIC_SPIKE":
        kind = "Benign traffic dip" if row.get("traffic_dip") else "Benign traffic spike"
    else:
        kind = "Anomaly"
    return f"{kind} in {int(row['log_count'])} lines: " + ", ".join(parts)


def detect(ds_dir: str | Path, cfg: DetectorConfig | None = None, max_window_anomalies: int = 500) -> DetectionResult:
    """Run both layers and build Anomaly objects with evidence."""
    cfg = cfg or DetectorConfig()
    ds_dir = Path(ds_dir)
    prof = load_profile(ds_dir)
    win, train_end = detect_windows(ds_dir, cfg)
    window_s = int(win["window_s"].iloc[0]) if len(win) else (cfg.window_s or 60)

    flagged = win[win["candidate"]].copy()
    # keep the strongest windows if a dataset produces a flood of flags
    flagged = flagged.sort_values(["real_flag", "hybrid_score"], ascending=False).head(max_window_anomalies)
    flagged = flagged.sort_values("window_start")
    w_epochs = _epoch(flagged["window_start"]).tolist()
    ev = window_evidence(ds_dir, window_s, w_epochs, cfg.max_evidence_lines)

    anomalies: list[Anomaly] = []
    for (_, row), we in zip(flagged.iterrows(), w_epochs):
        sigs = _signals(row)
        evid = ev.get(we, [])
        detectors = [d for d, flag in (("zscore", row["zscore_flag"]), ("isolation_forest", row["if_flag"]),
                                       ("novel_template", row["novel_flag"]), ("js_drift", row["js_flag"])) if flag]
        anomalies.append(Anomaly(
            anomaly_id=f"{prof.dataset}-W{int(we)}",
            dataset=prof.dataset,
            detector=detectors[0] if len(detectors) == 1 else "hybrid",
            classification=row["classification"],
            severity=row["severity"] if row["classification"] == "REAL_ANOMALY" else "LOW",
            score=round(float(row["hybrid_score"]), 4),
            window_start=row["window_start"].to_pydatetime(),
            window_end=row["window_end"].to_pydatetime(),
            services=sorted({e.service for e in evid if e.service}),
            signals=sigs,
            evidence=evid,
            summary=_summary(row, sigs),
        ))

    ent = detect_entities(ds_dir, cfg)
    if ent is not None and not ent.empty:
        hits = ent[ent["hybrid_flag"]].sort_values("score", ascending=False)
        eev = entity_evidence(ds_dir, hits["entity_id"].tolist())
        for _, r in hits.iterrows():
            feat = r["z_top_feature"]
            sigs = [Signal(name=feat, value=round(float(r[feat]), 3) if pd.notna(r[feat]) else 0.0,
                           baseline=None, z_score=round(float(r[f"zv_{feat}"]), 2), threshold=round(float(r["z_threshold"]), 2)),
                    Signal(name="isolation_forest_outlier_score", value=round(float(r["if_score"]), 4))]
            evid = eev.get(r["entity_id"], [])
            sev = "HIGH" if r["score"] >= 0.65 else "MEDIUM" if r["score"] >= 0.35 else "LOW"
            anomalies.append(Anomaly(
                anomaly_id=f"{prof.dataset}-E{r['entity_id'][:12]}",
                dataset=prof.dataset, detector="entity_profile", classification="REAL_ANOMALY",
                severity=sev, score=round(float(r["score"]), 4),
                window_start=_utc(r["first_ts"]), window_end=_utc(r["last_ts"]),
                services=sorted({e.service for e in evid if e.service}),
                entity_ids=[r["entity_id"]], signals=sigs, evidence=evid,
                summary=f"{r['entity_type']} {r['entity_id']}: {feat}={r[feat]:.3g} "
                        f"(robust z={r[f'zv_{feat}']:.1f}, threshold {r['z_threshold']:.1f} from normal runs)",
            ))
    return DetectionResult(dataset=prof.dataset, window_s=window_s, windows=win, anomalies=anomalies,
                           entities=ent, config=cfg, train_end=train_end)


def save(result: DetectionResult, ds_dir: str | Path) -> Path:
    ds_dir = Path(ds_dir)
    result.windows.drop(columns=["if_top_features"], errors="ignore").assign(
        if_top_features=result.windows["if_top_features"]).to_parquet(
        ds_dir / f"detections_{result.window_s}s.parquet", index=False)
    if result.entities is not None and not result.entities.empty:
        result.entities.to_parquet(ds_dir / "entity_scores.parquet", index=False)
    p = ds_dir / "anomalies.json"
    p.write_text(json.dumps([json.loads(a.model_dump_json()) for a in result.anomalies], indent=1))
    return p


def _epoch(s: pd.Series) -> pd.Series:
    """Unit-safe datetime -> float epoch seconds (pandas may store ns or us)."""
    return (s - pd.Timestamp(0, tz="UTC")).dt.total_seconds()


def _utc(x) -> datetime | None:
    if x is None or (isinstance(x, float) and np.isnan(x)) or pd.isna(x):
        return None
    if isinstance(x, pd.Timestamp):
        x = x.to_pydatetime()
    return x.astimezone(timezone.utc) if x.tzinfo else x.replace(tzinfo=timezone.utc)
