"""Streaming log loader + format auto-detection.

Never reads a whole file into memory: lines are yielded one at a time (or in
chunks) with their 1-based line number, so evidence can always cite the exact
source line.
"""
from __future__ import annotations

# Libraries needed for reading files and handling different log formats
import csv
import gzip
import io
import json
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path

# LogFormat contains the different log formats supported by our project
from .models import LogFormat


# Pattern for checking whether a string is a valid UUID
UUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"

# Each log format has its own pattern because different systems
# store their logs in different structures.
# These patterns help us recognize which format a log file follows.
HEADER_PATTERNS: dict[LogFormat, re.Pattern[str]] = {

    # Pattern for BGL logs
    # Extracts fields like label, timestamp, node, component, level and message
    LogFormat.BGL: re.compile(
        r"^(?P<label>\S+)\s+(?P<epoch>\d{9,11})\s+(?P<date>\d{4}\.\d{2}\.\d{2})\s+(?P<node>\S+)\s+"
        r"(?P<ts>\d{4}-\d{2}-\d{2}-\d{2}\.\d{2}\.\d{2}\.\d+)\s+(?P<node2>\S+)\s+(?P<type>\S+)\s+"
        r"(?P<component>\S+)\s+(?P<level>[A-Z]+)\s?(?P<content>.*)$"
    ),

    # Pattern for OpenStack logs
    # Extracts date, time, process ID, log level, component and message
    LogFormat.OPENSTACK: re.compile(
        r"^(?P<logrecord>\S+)\s+(?P<date>\d{4}-\d{2}-\d{2})\s+(?P<time>\d{2}:\d{2}:\d{2}(?:\.\d+)?)\s+"
        r"(?P<pid>\d+)\s+(?P<level>[A-Z]+)\s+(?P<component>\S+)(?:\s+(?:\[(?P<ctx>[^\]]*)\]\s?)?(?P<content>.*))?$"
    ),

    # Pattern for HDFS logs
    # Extracts date, time, process ID, log level, component and message
    LogFormat.HDFS: re.compile(
        r"^(?P<date>\d{6})\s+(?P<time>\d{6})\s+(?P<pid>\d+)\s+(?P<level>[A-Z]+)\s+"
        r"(?P<component>[^:\s]+):\s*(?P<content>.*)$"
    ),

    # Pattern for OpenSSH logs
    # Looks specifically for sshd entries and extracts host, time, PID and message
    LogFormat.OPENSSH: re.compile(
        r"^(?P<month>[A-Z][a-z]{2})\s+(?P<day>\d{1,2})\s+(?P<time>\d{2}:\d{2}:\d{2})\s+(?P<host>\S+)\s+"
        r"(?P<component>sshd)\[(?P<pid>\d+)\]:\s*(?P<content>.*)$"
    ),

    # Pattern for Spark logs
    # Extracts date, time, log level, component and message
    LogFormat.SPARK: re.compile(
        r"^(?P<date>\d{2}/\d{2}/\d{2})\s+(?P<time>\d{2}:\d{2}:\d{2})\s+(?P<level>[A-Z]+)\s+"
        r"(?P<component>[^:\s]+):\s*(?P<content>.*)$"
    ),
}

# Generic fallbacks, tried in order for GENERIC text logs
GENERIC_PATTERNS: list[re.Pattern[str]] = [
    # ISO-ish timestamp, optional level
    # Used when a log follows a common date-time format
    re.compile(
        r"^\[?(?P<iso>\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?)\]?\s+"
        r"(?:\[?(?P<level>TRACE|DEBUG|INFO|NOTICE|WARN|WARNING|ERROR|ERR|SEVERE|CRITICAL|FATAL)\]?:?\s+)?"
        r"(?:(?P<component>[\w.\-/$]+(?:\[\d+\])?):\s+)?(?P<content>.*)$"
    ),
    # syslog: "Dec 10 06:55:46 host comp[pid]: msg"
    # Used for traditional system logs containing month, day, time and host
    re.compile(
        r"^(?P<month>[A-Z][a-z]{2})\s+(?P<day>\d{1,2})\s+(?P<time>\d{2}:\d{2}:\d{2})\s+(?P<host>\S+)\s+"
        r"(?P<component>[^:\[\s]+)(?:\[(?P<pid>\d+)\])?:\s*(?P<content>.*)$"
    ),
]

# detection order = tie-break priority (most specific first)
# If multiple patterns match, the format appearing first gets priority
DETECT_ORDER = [LogFormat.BGL, LogFormat.OPENSTACK, LogFormat.HDFS, LogFormat.OPENSSH, LogFormat.SPARK]


# This class stores one log entry in a common format,
# regardless of which type of file it came from.
@dataclass(slots=True)
class RawEntry:
    line_no: int  # Original line number in the file
    text: str     # Original log line
    fields: dict | None = field(default=None)  # pre-split fields for CSV / JSONL


# --------------------------------------------------------------------------- low-level readers

# Opens a file in text mode.
# If it is compressed (.gz), it first decompresses it.
def _open_text(path: Path) -> io.TextIOBase:
    if path.suffix == ".gz":
        return io.TextIOWrapper(gzip.open(path, "rb"), encoding="utf-8", errors="replace", newline="")
    return path.open("r", encoding="utf-8", errors="replace", newline="")


# Gets the actual file extension.
# For example, server.log.gz should return .log instead of .gz.
def _base_suffix(path: Path) -> str:
    return Path(path.stem).suffix.lower() if path.suffix == ".gz" else path.suffix.lower()


# Reads a file one line at a time and gives each line its original line number.
# This avoids loading the entire file into memory.
def iter_lines(path: str | Path) -> Iterator[tuple[int, str]]:
    """Yield (1-based line number, line without trailing newline).

    Split on '\\n' only (like `wc -l`), so line numbers match grep/editors even
    when a file contains stray '\\r' characters.
    """
    # Convert the given path into a Path object
    p = Path(path)

    # Use gzip to open compressed files and normal open for other files
    opener = gzip.open if p.suffix == ".gz" else open

    # Open the file in binary mode
    with opener(p, "rb") as f:

        # Read each line and number it starting from 1
        for i, line in enumerate(f, 1):

            # Convert the line from bytes into readable text
            # Remove newline characters before returning it
            yield i, line.decode("utf-8", errors="replace").rstrip("\r\n")


# Reads only the first n lines of a file.
# By default, it reads 200 lines instead of the entire file.
def head(path: str | Path, n: int = 200) -> list[str]:
    return [t for _, t in islice(iter_lines(path), n)]


# --------------------------------------------------------------------------- detection

# Checks the file and decides which log format it follows.
def detect_format(path: str | Path, sample_lines: int = 200, min_ratio: float = 0.6) -> LogFormat:

    # Convert path and get the actual file extension
    p = Path(path)
    suffix = _base_suffix(p)

    # Read the first 200 non-empty lines to identify the format
    lines = [l for l in head(p, sample_lines) if l.strip()]

    # If there is nothing in the file, treat it as a generic log
    if not lines:
        return LogFormat.GENERIC

    # Check whether the file is JSONL using its extension
    # or by checking whether its first lines contain JSON objects
    if suffix in (".jsonl", ".ndjson") or (lines[0].lstrip().startswith("{") and _all_json(lines[:20])):
        return LogFormat.JSONL

    # If the extension is CSV, directly identify it as CSV
    if suffix == ".csv":
        return LogFormat.CSV

    # Initially assume that the format is GENERIC
    # best stores the format with the highest number of matching lines
    best, best_ratio = LogFormat.GENERIC, 0.0

    # Try matching the sampled lines against every known log format
    for fmt in DETECT_ORDER:
        pat = HEADER_PATTERNS[fmt]

        # Calculate what percentage of lines match the current format
        ratio = sum(1 for l in lines if pat.match(l)) / len(lines)

        # If this format has a better match percentage, save it
        if ratio > best_ratio:
            best, best_ratio = fmt, ratio

    # Accept the detected format only if at least 60% of lines match
    # Otherwise, treat the file as a generic log
    return best if best_ratio >= min_ratio else LogFormat.GENERIC


# Checks whether all non-empty lines are valid JSON objects.
def _all_json(lines: list[str]) -> bool:
    try:
        return all(isinstance(json.loads(l), dict) for l in lines if l.strip())
    except ValueError:
        # If JSON parsing fails, the lines are not all valid JSON
        return False


# --------------------------------------------------------------------------- entry streams

# Reads log entries and converts them into RawEntry objects.
# It handles JSONL, CSV and normal text log files differently.
def iter_entries(path: str | Path, fmt: LogFormat | None = None) -> Iterator[RawEntry]:

    """Stream RawEntry objects for any supported format."""

    # Convert path into a Path object
    p = Path(path)

    # Use the given format if provided; otherwise detect it automatically
    fmt = fmt or detect_format(p)

    # CASE 1: JSONL FILE
    if fmt == LogFormat.JSONL:

        # Read the file line by line with line numbers
        for i, text in iter_lines(p):

            # Skip empty lines
            if not text.strip():
                continue

            try:
                # Convert the JSON string into a Python dictionary
                obj = json.loads(text)

                # If it is a dictionary, store it directly.
                # Otherwise, keep the original text under the message key.
                yield RawEntry(i, text, obj if isinstance(obj, dict) else {"message": text})

            except ValueError:
                # If a line contains invalid JSON, preserve it as plain text
                # instead of stopping the entire file processing
                yield RawEntry(i, text, {"message": text})

    # CASE 2: CSV FILE
    elif fmt == LogFormat.CSV:

        # Open the CSV file as text
        with _open_text(p) as f:

            # DictReader uses the first row as column names
            # and converts each following row into a dictionary
            reader = csv.DictReader(f)

            # Start from line 2 because line 1 contains the CSV headers
            for i, row in enumerate(reader, 2):

                # Convert the row values into a single text string
                text = ",".join("" if v is None else str(v) for v in row.values())

                # Store both the text and the original CSV fields
                yield RawEntry(i, text, {k: v for k, v in row.items() if k is not None})

    # CASE 3: NORMAL TEXT LOG FILE
    else:

        # Read each line one by one
        for i, text in iter_lines(p):

            # Ignore empty lines and store the remaining lines as RawEntry objects
            if text.strip():
                yield RawEntry(i, text)


# Reads entries in smaller batches instead of processing everything together.
def iter_chunks(path: str | Path, chunk_lines: int, fmt: LogFormat | None = None) -> Iterator[list[RawEntry]]:

    # First get the stream of RawEntry objects
    it = iter_entries(path, fmt)

    # Keep creating batches until there are no entries left
    while True:

        # Take the next chunk_lines entries and put them into a list
        chunk = list(islice(it, chunk_lines))

        # If the list is empty, there is nothing left to process
        if not chunk:
            return

        # Return this batch before moving to the next one
        yield chunk


# Finds log files from a given file or directory.
def discover_files(target: str | Path) -> list[Path]:

    # Convert the given target into a Path object
    t = Path(target)

    # If the target is already a file, simply return that file
    if t.is_file():
        return [t]

    # These are the file extensions that our project supports
    exts = {".log", ".txt", ".csv", ".jsonl", ".ndjson", ".gz"}

    # Search through the directory and all its subdirectories
    # Keep only supported log files and skip label files and README
    files = [
        p for p in t.rglob("*")
        if p.is_file() and p.suffix.lower() in exts and "label" not in p.name.lower() and p.name != "README.md"
    ]

    # Sort the files so normal runs come before abnormal runs
    # Within each group, sort by file path
    return sorted(files, key=lambda p: ("abnormal" in p.name.lower(), str(p)))