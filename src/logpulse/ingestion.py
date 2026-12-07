"""Streaming log loader + format auto-detection.

Never reads a whole file into memory: lines are yielded one at a time (or in
chunks) with their 1-based line number, so evidence can always cite the exact
source line.
"""
from __future__ import annotations

import csv
import gzip
import io
import json
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path

from .models import LogFormat

# --------------------------------------------------------------------------- header regexes
UUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"

HEADER_PATTERNS: dict[LogFormat, re.Pattern[str]] = {
    LogFormat.BGL: re.compile(
        r"^(?P<label>\S+)\s+(?P<epoch>\d{9,11})\s+(?P<date>\d{4}\.\d{2}\.\d{2})\s+(?P<node>\S+)\s+"
        r"(?P<ts>\d{4}-\d{2}-\d{2}-\d{2}\.\d{2}\.\d{2}\.\d+)\s+(?P<node2>\S+)\s+(?P<type>\S+)\s+"
        r"(?P<component>\S+)\s+(?P<level>[A-Z]+)\s?(?P<content>.*)$"
    ),
    LogFormat.OPENSTACK: re.compile(
        r"^(?P<logrecord>\S+)\s+(?P<date>\d{4}-\d{2}-\d{2})\s+(?P<time>\d{2}:\d{2}:\d{2}(?:\.\d+)?)\s+"
        r"(?P<pid>\d+)\s+(?P<level>[A-Z]+)\s+(?P<component>\S+)(?:\s+(?:\[(?P<ctx>[^\]]*)\]\s?)?(?P<content>.*))?$"
    ),
    LogFormat.HDFS: re.compile(
        r"^(?P<date>\d{6})\s+(?P<time>\d{6})\s+(?P<pid>\d+)\s+(?P<level>[A-Z]+)\s+"
        r"(?P<component>[^:\s]+):\s*(?P<content>.*)$"
    ),
    LogFormat.OPENSSH: re.compile(
        r"^(?P<month>[A-Z][a-z]{2})\s+(?P<day>\d{1,2})\s+(?P<time>\d{2}:\d{2}:\d{2})\s+(?P<host>\S+)\s+"
        r"(?P<component>sshd)\[(?P<pid>\d+)\]:\s*(?P<content>.*)$"
    ),
    LogFormat.SPARK: re.compile(
        r"^(?P<date>\d{2}/\d{2}/\d{2})\s+(?P<time>\d{2}:\d{2}:\d{2})\s+(?P<level>[A-Z]+)\s+"
        r"(?P<component>[^:\s]+):\s*(?P<content>.*)$"
    ),
}

# Generic fallbacks, tried in order for GENERIC text logs
GENERIC_PATTERNS: list[re.Pattern[str]] = [
    # ISO-ish timestamp, optional level
    re.compile(
        r"^\[?(?P<iso>\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?)\]?\s+"
        r"(?:\[?(?P<level>TRACE|DEBUG|INFO|NOTICE|WARN|WARNING|ERROR|ERR|SEVERE|CRITICAL|FATAL)\]?:?\s+)?"
        r"(?:(?P<component>[\w.\-/$]+(?:\[\d+\])?):\s+)?(?P<content>.*)$"
    ),
    # syslog: "Dec 10 06:55:46 host comp[pid]: msg"
    re.compile(
        r"^(?P<month>[A-Z][a-z]{2})\s+(?P<day>\d{1,2})\s+(?P<time>\d{2}:\d{2}:\d{2})\s+(?P<host>\S+)\s+"
        r"(?P<component>[^:\[\s]+)(?:\[(?P<pid>\d+)\])?:\s*(?P<content>.*)$"
    ),
]

# detection order = tie-break priority (most specific first)
DETECT_ORDER = [LogFormat.BGL, LogFormat.OPENSTACK, LogFormat.HDFS, LogFormat.OPENSSH, LogFormat.SPARK]


@dataclass(slots=True)
class RawEntry:
    line_no: int
    text: str
    fields: dict | None = field(default=None)  # pre-split fields for CSV / JSONL


# --------------------------------------------------------------------------- low-level readers
def _open_text(path: Path) -> io.TextIOBase:
    if path.suffix == ".gz":
        return io.TextIOWrapper(gzip.open(path, "rb"), encoding="utf-8", errors="replace", newline="")
    return path.open("r", encoding="utf-8", errors="replace", newline="")


def _base_suffix(path: Path) -> str:
    return Path(path.stem).suffix.lower() if path.suffix == ".gz" else path.suffix.lower()


def iter_lines(path: str | Path) -> Iterator[tuple[int, str]]:
    """Yield (1-based line number, line without trailing newline).

    Split on '\\n' only (like `wc -l`), so line numbers match grep/editors even
    when a file contains stray '\\r' characters.
    """
    p = Path(path)
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rb") as f:
        for i, line in enumerate(f, 1):
            yield i, line.decode("utf-8", errors="replace").rstrip("\r\n")


def head(path: str | Path, n: int = 200) -> list[str]:
    return [t for _, t in islice(iter_lines(path), n)]


# --------------------------------------------------------------------------- detection
def detect_format(path: str | Path, sample_lines: int = 200, min_ratio: float = 0.6) -> LogFormat:
    p = Path(path)
    suffix = _base_suffix(p)
    lines = [l for l in head(p, sample_lines) if l.strip()]
    if not lines:
        return LogFormat.GENERIC
    if suffix in (".jsonl", ".ndjson") or (lines[0].lstrip().startswith("{") and _all_json(lines[:20])):
        return LogFormat.JSONL
    if suffix == ".csv":
        return LogFormat.CSV
    best, best_ratio = LogFormat.GENERIC, 0.0
    for fmt in DETECT_ORDER:
        pat = HEADER_PATTERNS[fmt]
        ratio = sum(1 for l in lines if pat.match(l)) / len(lines)
        if ratio > best_ratio:
            best, best_ratio = fmt, ratio
    return best if best_ratio >= min_ratio else LogFormat.GENERIC


def _all_json(lines: list[str]) -> bool:
    try:
        return all(isinstance(json.loads(l), dict) for l in lines if l.strip())
    except ValueError:
        return False


# --------------------------------------------------------------------------- entry streams
def iter_entries(path: str | Path, fmt: LogFormat | None = None) -> Iterator[RawEntry]:
    """Stream RawEntry objects for any supported format."""
    p = Path(path)
    fmt = fmt or detect_format(p)
    if fmt == LogFormat.JSONL:
        for i, text in iter_lines(p):
            if not text.strip():
                continue
            try:
                obj = json.loads(text)
                yield RawEntry(i, text, obj if isinstance(obj, dict) else {"message": text})
            except ValueError:
                yield RawEntry(i, text, {"message": text})
    elif fmt == LogFormat.CSV:
        with _open_text(p) as f:
            reader = csv.DictReader(f)
            for i, row in enumerate(reader, 2):  # header is line 1
                text = ",".join("" if v is None else str(v) for v in row.values())
                yield RawEntry(i, text, {k: v for k, v in row.items() if k is not None})
    else:
        for i, text in iter_lines(p):
            if text.strip():
                yield RawEntry(i, text)


def iter_chunks(path: str | Path, chunk_lines: int, fmt: LogFormat | None = None) -> Iterator[list[RawEntry]]:
    it = iter_entries(path, fmt)
    while True:
        chunk = list(islice(it, chunk_lines))
        if not chunk:
            return
        yield chunk


def discover_files(target: str | Path) -> list[Path]:
    """A file, or every log-like file in a directory (sorted, normal runs before abnormal)."""
    t = Path(target)
    if t.is_file():
        return [t]
    exts = {".log", ".txt", ".csv", ".jsonl", ".ndjson", ".gz"}
    files = [
        p for p in t.rglob("*")
        if p.is_file() and p.suffix.lower() in exts and "label" not in p.name.lower() and p.name != "README.md"
    ]
    return sorted(files, key=lambda p: ("abnormal" in p.name.lower(), str(p)))
