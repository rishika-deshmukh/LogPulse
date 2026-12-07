# LogPulse — rules for coding agents

- Python 3.11, venv at `.venv`. Tests: `.venv/Scripts/python -m pytest -q` (all offline, no API keys).
- Contracts live in `src/logpulse/models.py`. Change them only deliberately; every module exchanges these models.
- Deterministic-first: every count, rate, z-score, probability, timestamp and line number is computed in Python. The LLM only writes prose from a fact pack and must pass the grounding validator.
- Every anomaly/prediction cites `Evidence` with a real `line_no` + exact raw line from the source file.
- PII (IPs, emails, tokens, secrets) is masked before any text leaves the machine.
- Never load a whole log file into RAM: stream in chunks, write Parquet row groups, query with DuckDB.
- Out of scope: Grafana/Dynatrace/Prometheus integrations, live production hooks, Kubernetes, chaos/fault injection, load generation.
- Only cite numbers we computed from the data we downloaded.
