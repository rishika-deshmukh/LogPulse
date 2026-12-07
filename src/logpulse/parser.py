"""Field extraction + Drain3 template mining.

Each RawEntry -> one flat dict row matching the Parquet schema in storage.py.
Only the free-text message content (headers stripped) is fed to Drain3, with
variable parts masked, so templates do not explode on timestamps / IDs.
"""
from __future__ import annotations

import calendar
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from drain3 import TemplateMiner
from drain3.masking import MaskingInstruction
from drain3.template_miner_config import TemplateMinerConfig

from .ingestion import GENERIC_PATTERNS, HEADER_PATTERNS, UUID, RawEntry
from .models import Level, LogFormat

logging.getLogger("drain3").setLevel(logging.WARNING)

# --------------------------------------------------------------------------- Drain3 setup
DRAIN_MASKS: list[tuple[str, str]] = [
    (rf"req-{UUID}", "REQ"),
    (UUID, "UUID"),
    (r"blk_-?\d+", "BLK"),
    (r"R\d{2}-M\d-[A-Z0-9:\-]+", "NODE"),
    (r"(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?", "IP"),
    (r"\b0x[0-9a-fA-F]+\b", "HEX"),
    (r"\b[0-9a-f]{32,}\b", "HASH"),
    (r"(?:/[\w.\-]+){2,}/?", "PATH"),
    (r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?![\w.])", "NUM"),
    (r"(?<=[A-Za-z]\.)\d+", "NUM"),  # e.g. core.3765
]


def make_miner(sim_th: float = 0.5, depth: int = 4) -> TemplateMiner:
    cfg = TemplateMinerConfig()
    cfg.drain_sim_th = sim_th
    cfg.drain_depth = depth
    cfg.profiling_enabled = False
    cfg.parametrize_numeric_tokens = True
    cfg.masking_instructions = [MaskingInstruction(p, name) for p, name in DRAIN_MASKS]
    return TemplateMiner(config=cfg)


# --------------------------------------------------------------------------- value extractors
LEVEL_MAP = {
    "TRACE": Level.DEBUG, "DEBUG": Level.DEBUG, "INFO": Level.INFO, "NOTICE": Level.INFO,
    "WARN": Level.WARN, "WARNING": Level.WARN,
    "ERR": Level.ERROR, "ERROR": Level.ERROR, "SEVERE": Level.ERROR,
    "CRITICAL": Level.FATAL, "FATAL": Level.FATAL, "FAILURE": Level.FATAL, "PANIC": Level.FATAL,
}
_RE_FATAL = re.compile(r"(?i)\b(fatal|panic|critical|kernel panic)\b")
_RE_ERROR = re.compile(r"(?i)\b(error|exception|failed|failure|refused|denied|traceback)\b")
_RE_WARN = re.compile(r"(?i)\b(warn|warning|invalid|timeout|timed out|break-in|deprecated)\b")

_RE_OS_INSTANCE = re.compile(rf"(?:\[instance: |instance[: ]+|/servers/)({UUID})")
_RE_UUID = re.compile(UUID)
_RE_BLK = re.compile(r"blk_-?\d+")
_RE_IP = re.compile(r"(?:from |rhost=)((?:\d{1,3}\.){3}\d{1,3})")
_RE_ANY_IP = re.compile(r"\b((?:\d{1,3}\.){3}\d{1,3})\b")
_RE_SPARK_APP = re.compile(r"(application_\d+_\d+|app-\d+-\d+)")
_RE_OS_TIME = re.compile(r"\btime: ([0-9]+(?:\.[0-9]+)?)")
_RE_GENERIC_LAT = re.compile(r"(?i)\b(?:latency|response_time|resp_time|elapsed)[=: ]+([0-9]+(?:\.[0-9]+)?)\s*(ms|s)?\b")
_RE_TOOK = re.compile(r"\bTook ([0-9]+(?:\.[0-9]+)?) seconds")
_RE_STATUS = re.compile(r"(?:\bstatus[=: ]+|HTTP/\d\.\d\"? )(\d{3})\b")
_RE_EXC = re.compile(r"\b([A-Z][A-Za-z0-9]*(?:Error|Exception|Fault|NotFound|Timeout|Refused))\b")
_RE_ERRNO = re.compile(r"(?i)\berrno[ =:\[]*(\d+)")

MONTHS = {m: i for i, m in enumerate(calendar.month_abbr) if m}


def infer_level(text: str) -> Level:
    if _RE_FATAL.search(text):
        return Level.FATAL
    if _RE_ERROR.search(text):
        return Level.ERROR
    if _RE_WARN.search(text):
        return Level.WARN
    return Level.INFO


def norm_level(raw: str | None, content: str) -> Level:
    if raw:
        lv = LEVEL_MAP.get(raw.upper())
        if lv:
            return lv
    return infer_level(content)


def extract_error_code(content: str, status: int | None) -> str | None:
    m = _RE_EXC.search(content)
    if m:
        return m.group(1)
    m = _RE_ERRNO.search(content)
    if m:
        return f"ERRNO_{m.group(1)}"
    if status is not None and status >= 400:
        return f"HTTP_{status}"
    return None


class _DayCache:
    def __init__(self) -> None:
        self._c: dict[tuple[int, int, int], int] = {}

    def epoch(self, y: int, mo: int, d: int) -> int:
        k = (y, mo, d)
        v = self._c.get(k)
        if v is None:
            v = calendar.timegm((y, mo, d, 0, 0, 0))
            self._c[k] = v
        return v


def _hms(t: str) -> float:
    h, m, s = t.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s.replace(",", "."))


def parse_iso(s: str) -> float | None:
    try:
        dt = datetime.fromisoformat(s.replace(",", ".").replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def parse_any_ts(v: Any) -> float | None:
    if v is None or v == "":
        return None
    if isinstance(v, (int, float)):
        x = float(v)
        return x / 1000.0 if x > 1e11 else x  # ms epoch
    s = str(v).strip()
    if re.fullmatch(r"\d{9,13}(\.\d+)?", s):
        return parse_any_ts(float(s))
    return parse_iso(s)


# --------------------------------------------------------------------------- labelers
Labeler = Callable[[dict], "str | None"]


def bgl_labeler(row: dict) -> str | None:
    lab = row.pop("_bgl_label", None)
    if lab is None:
        return None
    return "normal" if lab == "-" else lab


def instance_labeler(anomalous_ids: set[str]) -> Labeler:
    def _lab(row: dict) -> str | None:
        if row.get("entity_type") != "instance":
            return None
        return "anomalous" if row["entity_id"] in anomalous_ids else "normal"
    return _lab


def block_labeler(block_labels: dict[str, str]) -> Labeler:
    def _lab(row: dict) -> str | None:
        if row.get("entity_type") != "block":
            return None
        return block_labels.get(row["entity_id"])
    return _lab


def find_labeler(fmt: LogFormat, files: list[Path]) -> Labeler | None:
    """Auto-discover ground truth shipped next to the logs (Loghub conventions)."""
    if fmt == LogFormat.BGL:
        return bgl_labeler
    dirs = {f.parent for f in files}
    if fmt == LogFormat.OPENSTACK:
        for d in dirs:
            for name in ("anomaly_labels.txt", "openstack_anomaly_labels.txt"):
                p = d / name
                if p.exists():
                    ids = {l.strip() for l in p.read_text().splitlines() if _RE_UUID.fullmatch(l.strip())}
                    return instance_labeler(ids)
    if fmt == LogFormat.HDFS:
        for d in dirs:
            for p in list(d.glob("anomaly_label.csv")) + list(d.glob("*/anomaly_label.csv")):
                labels: dict[str, str] = {}
                with p.open() as f:
                    next(f, None)
                    for line in f:
                        b, _, lab = line.strip().partition(",")
                        labels[b] = "anomalous" if lab.lower().startswith("anomal") else "normal"
                return block_labeler(labels)
    return None


# --------------------------------------------------------------------------- parser
@dataclass
class TemplateStat:
    template_id: int
    template: str
    count: int = 0
    first_seen_line: int = 0
    first_seen_source: str = ""
    first_seen_epoch: float | None = None
    error_count: int = 0
    warn_count: int = 0


@dataclass
class LogParser:
    dataset: str
    fmt: LogFormat
    warmup_lines: int = 2000
    assume_year: int = 2000  # for formats without a year (OpenSSH / syslog)
    labeler: Labeler | None = None
    miner: TemplateMiner = field(default_factory=make_miner)
    templates: dict[int, TemplateStat] = field(default_factory=dict)
    lines_seen: int = 0
    unparsed: int = 0
    _days: _DayCache = field(default_factory=_DayCache)
    _year: int | None = None
    _last_month: int | None = None

    def _year_for(self, month: int) -> int:
        """Syslog-style stamps have no year: start at assume_year and roll over when the month jumps back
        (Dec 31 -> Jan 1), so a log that spans New Year stays in time order."""
        if self._year is None:
            self._year = self.assume_year
        elif self._last_month is not None and month < self._last_month - 6:
            self._year += 1
        self._last_month = month
        return self._year

    # ---------------------------------------------------------------- header split
    def _split(self, entry: RawEntry) -> tuple[dict, bool]:
        if entry.fields is not None:
            return self._from_fields(entry.fields), True
        pat = HEADER_PATTERNS.get(self.fmt)
        if pat is not None:
            m = pat.match(entry.text)
            if m:
                return self._from_match(m.groupdict()), True
        for gp in GENERIC_PATTERNS:
            m = gp.match(entry.text)
            if m:
                return self._from_generic(m.groupdict()), True
        return {"content": entry.text}, self.fmt == LogFormat.GENERIC

    def _from_match(self, g: dict) -> dict:
        f = self.fmt
        out: dict[str, Any] = {"content": g.get("content") or ""}
        if f == LogFormat.BGL:
            frac = g["ts"].rsplit(".", 1)[-1]
            out["ts_epoch"] = int(g["epoch"]) + int(frac) / (10 ** len(frac))
            out["level"] = g["level"]
            out["service"] = g["component"]
            out["component"] = f'{g["type"]} {g["component"]}'
            node = g["node"]
            out["host"] = node
            if node not in ("NULL", "UNKNOWN_LOCATION", "-"):
                out["entity"] = (node, "node")
            out["_bgl_label"] = g["label"]
        elif f == LogFormat.OPENSTACK:
            y, mo, d = (int(x) for x in g["date"].split("-"))
            out["ts_epoch"] = self._days.epoch(y, mo, d) + _hms(g["time"])
            out["level"] = g["level"]
            out["service"] = g["logrecord"].split(".log")[0]
            out["component"] = g["component"]
            ctx = (g.get("ctx") or "").split()
            if ctx and ctx[0].startswith("req-"):
                out["request_id"] = ctx[0]
        elif f == LogFormat.HDFS:
            ds, ts = g["date"], g["time"]
            y, mo, d = 2000 + int(ds[:2]), int(ds[2:4]), int(ds[4:6])
            out["ts_epoch"] = self._days.epoch(y, mo, d) + int(ts[:2]) * 3600 + int(ts[2:4]) * 60 + int(ts[4:6])
            out["level"] = g["level"]
            out["component"] = g["component"]
            out["service"] = g["component"].split(".")[-1].split("$")[0]
        elif f == LogFormat.OPENSSH:
            mo = MONTHS[g["month"]]
            out["ts_epoch"] = self._days.epoch(self._year_for(mo), mo, int(g["day"])) + _hms(g["time"])
            out["service"] = "sshd"
            out["component"] = "sshd"
            out["host"] = g["host"]
        elif f == LogFormat.SPARK:
            yy, mo, d = (int(x) for x in g["date"].split("/"))
            out["ts_epoch"] = self._days.epoch(2000 + yy, mo, d) + _hms(g["time"])
            out["level"] = g["level"]
            out["component"] = g["component"]
            out["service"] = g["component"].split(".")[-1]
        return out

    def _from_generic(self, g: dict) -> dict:
        out: dict[str, Any] = {"content": g.get("content") or ""}
        if g.get("iso"):
            out["ts_epoch"] = parse_iso(g["iso"])
        elif g.get("month") in MONTHS:
            mo = MONTHS[g["month"]]
            out["ts_epoch"] = self._days.epoch(self._year_for(mo), mo, int(g["day"])) + _hms(g["time"])
        if g.get("level"):
            out["level"] = g["level"]
        if g.get("component"):
            comp = re.sub(r"\[\d+\]$", "", g["component"])
            out["component"] = comp
            out["service"] = comp
        if g.get("host"):
            out["host"] = g["host"]
        return out

    @staticmethod
    def _pick(d: dict, *keys: str) -> Any:
        lower = {k.lower(): v for k, v in d.items()}
        for k in keys:
            if k in lower and lower[k] not in (None, ""):
                return lower[k]
        return None

    def _from_fields(self, d: dict) -> dict:
        msg = self._pick(d, "message", "msg", "content", "log", "text", "event")
        out: dict[str, Any] = {"content": str(msg) if msg is not None else " ".join(f"{k}={v}" for k, v in d.items())}
        out["ts_epoch"] = parse_any_ts(self._pick(d, "timestamp", "ts", "time", "@timestamp", "datetime", "date"))
        lv = self._pick(d, "level", "severity", "loglevel", "log_level", "levelname")
        if lv is not None:
            out["level"] = str(lv)
        svc = self._pick(d, "service", "component", "app", "logger", "source", "module")
        if svc is not None:
            out["service"] = str(svc)
            out["component"] = str(svc)
        host = self._pick(d, "host", "hostname", "node")
        if host is not None:
            out["host"] = str(host)
        lat = self._pick(d, "latency_ms", "duration_ms", "response_time_ms", "latency", "response_time")
        if lat is not None:
            try:
                out["latency_ms"] = float(lat)
            except (TypeError, ValueError):
                pass
        ent = self._pick(d, "entity_id", "request_id", "trace_id", "instance_id", "session_id")
        if ent is not None:
            out["entity"] = (str(ent), "entity")
        return out

    # ---------------------------------------------------------------- entity
    def _entity(self, content: str, hdr: dict) -> tuple[str | None, str | None]:
        if "entity" in hdr:
            return hdr["entity"]
        f = self.fmt
        if f == LogFormat.OPENSTACK:
            m = _RE_OS_INSTANCE.search(content)
            if m:
                return m.group(1), "instance"
            if hdr.get("request_id"):
                return hdr["request_id"], "request"
            return None, None
        if f == LogFormat.HDFS:
            m = _RE_BLK.search(content)
            return (m.group(0), "block") if m else (None, None)
        if f == LogFormat.OPENSSH:
            m = _RE_IP.search(content) or _RE_ANY_IP.search(content)
            return (m.group(1), "ip") if m else (None, None)
        if f == LogFormat.SPARK:
            m = _RE_SPARK_APP.search(content)
            return (m.group(1), "app") if m else (None, None)
        for rx, kind in ((_RE_OS_INSTANCE, "instance"), (_RE_BLK, "block")):
            m = rx.search(content)
            if m:
                return m.group(m.lastindex or 0), kind
        m = _RE_UUID.search(content)
        if m:
            return m.group(0), "uuid"
        return None, None

    # ---------------------------------------------------------------- main
    def parse(self, entry: RawEntry, source_file: str) -> dict:
        hdr, ok = self._split(entry)
        if not ok:
            self.unparsed += 1
        content = hdr.get("content") or ""
        level = norm_level(hdr.get("level"), content)

        latency = hdr.get("latency_ms")
        if latency is None:
            m = _RE_OS_TIME.search(content) if self.fmt == LogFormat.OPENSTACK else None
            if m:
                latency = float(m.group(1)) * 1000.0
            else:
                m = _RE_GENERIC_LAT.search(content)
                if m:
                    latency = float(m.group(1)) * (1000.0 if (m.group(2) or "ms").lower() == "s" else 1.0)
        m = _RE_TOOK.search(content)
        duration = float(m.group(1)) * 1000.0 if m else None
        m = _RE_STATUS.search(content)
        status = int(m.group(1)) if m else None
        entity_id, entity_type = self._entity(content, hdr)

        self.lines_seen += 1
        res = self.miner.add_log_message(content if content.strip() else "<EMPTY>")
        tid = int(res["cluster_id"])
        novel = res["change_type"] == "cluster_created" and self.lines_seen > self.warmup_lines
        ts_epoch = hdr.get("ts_epoch")

        st = self.templates.get(tid)
        if st is None:
            st = TemplateStat(tid, res["template_mined"], first_seen_line=entry.line_no,
                              first_seen_source=source_file, first_seen_epoch=ts_epoch)
            self.templates[tid] = st
        st.count += 1
        if level in (Level.ERROR, Level.FATAL):
            st.error_count += 1
        elif level == Level.WARN:
            st.warn_count += 1

        row = {
            "dataset": self.dataset,
            "source_file": source_file,
            "line_no": entry.line_no,
            "ts_epoch": ts_epoch,
            "service": hdr.get("service"),
            "component": hdr.get("component"),
            "host": hdr.get("host"),
            "level": level.value,
            "error_code": extract_error_code(content, status),
            "entity_id": entity_id,
            "entity_type": entity_type,
            "request_id": hdr.get("request_id"),
            "latency_ms": latency,
            "duration_ms": duration,
            "status_code": status,
            "template_id": tid,
            "template": res["template_mined"],
            "is_novel_template": novel,
            "message": content,
            "raw": entry.text,
            "label": None,
            "parsed": ok,
            "_bgl_label": hdr.get("_bgl_label"),
        }
        if self.labeler is not None:
            row["label"] = self.labeler(row)
        row.pop("_bgl_label", None)
        return row

    def final_templates(self) -> list[TemplateStat]:
        """Templates with their *final* Drain3 text (clusters generalise as more lines arrive)."""
        for c in self.miner.drain.clusters:
            st = self.templates.get(c.cluster_id)
            if st is not None:
                st.template = c.get_template()
        return sorted(self.templates.values(), key=lambda s: -s.count)
