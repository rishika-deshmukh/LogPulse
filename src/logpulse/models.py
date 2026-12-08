"""Pydantic v2 contracts shared by every LogPulse module and agent.

Rule: numbers / timestamps / line numbers in these objects are produced by
deterministic Python code. LLM text lives only in fields named ``narrative``
or ``explanation`` and must pass the grounding validator.
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=False)


# --------------------------------------------------------------------------- enums
class LogFormat(str, Enum):
    OPENSTACK = "openstack"
    BGL = "bgl"
    HDFS = "hdfs"
    OPENSSH = "openssh"
    SPARK = "spark"
    CSV = "csv"
    JSONL = "jsonl"
    GENERIC = "generic"


class Level(str, Enum):
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARN = "WARN"
    ERROR = "ERROR"
    FATAL = "FATAL"
    UNKNOWN = "UNKNOWN"


Severity = Literal["HIGH", "MEDIUM", "LOW"]
Classification = Literal["REAL_ANOMALY", "BENIGN_TRAFFIC_SPIKE"]


# --------------------------------------------------------------------------- parsing
class LogRecord(_Model):
    """One parsed log line. Mirrors the Parquet schema column-for-column."""

    dataset: str
    source_file: str
    line_no: int = Field(ge=1, description="1-based line number in source_file")
    ts: datetime | None = None
    ts_epoch: float | None = None
    service: str | None = None
    component: str | None = None
    host: str | None = None
    level: Level = Level.UNKNOWN
    error_code: str | None = None
    entity_id: str | None = None
    entity_type: str | None = None
    request_id: str | None = None
    latency_ms: float | None = Field(default=None, description="request latency (e.g. OpenStack 'time:')")
    duration_ms: float | None = Field(default=None, description="operation duration (e.g. 'Took X seconds')")
    status_code: int | None = None
    parsed: bool = Field(default=True, description="False if the header regex did not match")
    template_id: int | None = None
    template: str | None = None
    is_novel_template: bool = False
    message: str
    raw: str
    label: str | None = Field(default=None, description="ground-truth label if dataset provides one")


class Template(_Model):
    template_id: int
    template: str
    count: int
    first_seen_line: int
    first_seen_ts: datetime | None = None
    error_like: bool = False


class DatasetProfile(_Model):
    dataset: str
    log_format: LogFormat
    source_files: list[str]
    total_lines: int
    parsed_lines: int
    unparsed_lines: int
    time_start: datetime | None = None
    time_end: datetime | None = None
    services: dict[str, int] = Field(default_factory=dict)
    levels: dict[str, int] = Field(default_factory=dict)
    template_count: int = 0
    entity_count: int = 0
    labelled_anomalous: int | None = None
    parquet_path: str | None = None
    parse_seconds: float | None = None


# --------------------------------------------------------------------------- metrics
class WindowMetrics(_Model):
    dataset: str
    window_start: datetime
    window_end: datetime
    service: str | None = None  # None = all services
    log_count: int
    error_count: int
    warn_count: int
    error_rate: float
    warn_rate: float
    timeout_count: int = 0
    restart_count: int = 0
    slow_request_count: int = 0
    p95_latency_ms: float | None = None
    unique_templates: int = 0
    novel_templates: int = 0
    js_divergence: float | None = None
    label_anomalous_count: int | None = None


class KeyEventType(str, Enum):
    ERROR = "error"
    WARNING = "warning"
    RESTART = "restart"
    TIMEOUT = "timeout"
    SLOW_REQUEST = "slow_request"
    FAILURE = "failure"
    SECURITY = "security"


class KeyEvent(_Model):
    event_type: KeyEventType
    template_id: int | None = None
    template: str
    count: int
    services: list[str] = Field(default_factory=list)
    first_line_no: int
    first_source_file: str | None = None
    first_ts: datetime | None = None


# --------------------------------------------------------------------------- evidence & anomalies
class Evidence(_Model):
    """A single verifiable citation: the raw line exists at line_no in source_file."""

    source_file: str
    line_no: int = Field(ge=1)
    raw: str
    ts: datetime | None = None
    service: str | None = None
    template_id: int | None = None


class Signal(_Model):
    """A numeric trigger, e.g. error_rate z=5.4 (value 0.31 vs baseline 0.02)."""

    name: str
    value: float
    baseline: float | None = None
    z_score: float | None = None
    threshold: float | None = None


class Anomaly(_Model):
    anomaly_id: str
    dataset: str
    detector: Literal["zscore", "isolation_forest", "novel_template", "js_drift", "hybrid", "entity_profile"]
    classification: Classification
    severity: Severity
    score: float
    window_start: datetime
    window_end: datetime
    services: list[str] = Field(default_factory=list)
    entity_ids: list[str] = Field(default_factory=list)
    signals: list[Signal] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    summary: str = ""  # deterministic one-liner
    narrative: str | None = None  # optional grounded LLM text


class EarlyWarning(_Model):
    """An anomaly that precedes a labelled/observed failure, with lead time."""

    anomaly_id: str
    warning_ts: datetime | None = None
    failure_ts: datetime | None = None
    lead_time_minutes: float | None = None
    description: str
    evidence: list[Evidence] = Field(default_factory=list)


class DetectionScore(_Model):
    dataset: str = ""
    level: Literal["window", "entity"] = "window"
    detector: str
    precision: float
    recall: float
    f1: float
    tp: int = 0
    fp: int = 0
    fn: int = 0
    false_alarms_per_day: float | None = None
    incidents_total: int | None = None
    incidents_detected: int | None = None
    incidents_warned_early: int | None = None
    early_warnings_expected_by_chance: float | None = None
    median_lead_time_min: float | None = None
    label_line_recall: float | None = None
    windows_evaluated: int


class EntityRisk(_Model):
    """Day 1 preview: entity grouping + early risk indicator (fed to Day 2)."""

    entity_id: str
    entity_type: str
    dataset: str
    line_count: int
    error_count: int
    anomaly_count: int
    services: list[str] = Field(default_factory=list)
    first_ts: datetime | None = None
    last_ts: datetime | None = None
    risk_indicator: Severity


# --------------------------------------------------------------------------- Day 2 contracts (filled in M7–M9)
class CorrelationEdge(_Model):
    source: str
    target: str
    kind: Literal["observed", "temporal", "inferred", "confirmed"]
    lag_seconds: float | None = None
    shared_entities: int = 0
    weight: float = 0.0
    incidents: int = 0          # global graph: incidents where this ordering was seen
    consistency: float | None = None  # global graph: share of co-occurrences with this direction


class RootCauseHypothesis(_Model):
    component: str
    evidence_score: float
    supporting: list[Evidence] = Field(default_factory=list)
    reasons_against: list[str] = Field(default_factory=list)
    rank: int = 0
    first_trouble_ts: datetime | None = None
    trouble_lines: int = 0
    downstream: list[str] = Field(default_factory=list)
    score_parts: dict[str, float] = Field(default_factory=dict)  # precedence / reach / evidence / novelty


class TimelineEvent(_Model):
    ts: datetime
    component: str
    what: str
    evidence: Evidence


class IncidentCorrelation(_Model):
    """One incident (run of flagged windows): who was involved, in what order, and the ranked root causes."""

    incident_id: str
    dataset: str
    start: datetime
    end: datetime
    windows: int
    peak_score: float
    node_kind: Literal["service", "component", "entity"]
    involved: list[str] = Field(default_factory=list)
    edges: list[CorrelationEdge] = Field(default_factory=list)
    hypotheses: list[RootCauseHypothesis] = Field(default_factory=list)
    timeline: list[TimelineEvent] = Field(default_factory=list)
    skeptic: str = ""  # deterministic: why the runner-up lost / why the call is weak
    confidence: Literal["strong", "moderate", "weak"] = "weak"
    label_confirmed: bool | None = None  # top cause's first line carries a ground-truth alert label


class Recommendation(_Model):
    action: str
    playbook_id: str
    confidence: float = Field(ge=0.0, le=1.0)
    expected_impact: str
    rationale: str
    evidence: list[Evidence] = Field(default_factory=list)


class Prediction(_Model):
    incident_id: str
    dataset: str
    predicted_failure_type: str
    risk_level: Severity
    probability: float = Field(ge=0.0, le=1.0)
    estimated_ttf_minutes: float | None = None
    lead_time_minutes: float | None = None
    root_cause_component: str | None = None
    evidence: list[Evidence] = Field(default_factory=list)
    recommendations: list[Recommendation] = Field(default_factory=list)
    explanation: str | None = None


# --------------------------------------------------------------------------- agents
class AgentTrace(_Model):
    agent: str
    started_at: datetime
    finished_at: datetime | None = None
    status: Literal["ok", "error", "skipped"] = "ok"
    llm_used: bool = False
    llm_provider: str | None = None
    grounding_passed: bool | None = None
    notes: list[str] = Field(default_factory=list)
    outputs: dict[str, Any] = Field(default_factory=dict)


class Day1Insights(_Model):
    generated_at: datetime
    datasets: list[DatasetProfile]
    top_templates: dict[str, list[Template]] = Field(default_factory=dict)
    key_events: dict[str, list[KeyEvent]] = Field(default_factory=dict)
    anomalies: list[Anomaly] = Field(default_factory=list)
    early_warnings: list[EarlyWarning] = Field(default_factory=list)
    detection_scores: list[DetectionScore] = Field(default_factory=list)
    entity_risks: list[EntityRisk] = Field(default_factory=list)
    incidents: list[IncidentCorrelation] = Field(default_factory=list)          # M7
    correlation_graph: dict[str, list[CorrelationEdge]] = Field(default_factory=dict)  # dataset -> global edges
    rca_scores: dict[str, dict[str, Any]] = Field(default_factory=dict)        # dataset -> proxy checks
    takeaways: dict[str, list[str]] = Field(default_factory=dict)              # dataset -> plain conclusions
    predictions: list[Prediction] = Field(default_factory=list)                 # M8: NOW + test early warnings
    prediction_scores: dict[str, dict[str, Any]] = Field(default_factory=dict) # M8: dataset -> scores/verdict
    recommendations: dict[str, list[Recommendation]] = Field(default_factory=dict)   # M9: dataset -> actions
    incident_advice: dict[str, list[Recommendation]] = Field(default_factory=dict)   # M9: incident_id -> actions
    trace: list[AgentTrace] = Field(default_factory=list)
    summary: str = ""
    narrative: str | None = None
