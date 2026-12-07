# LogPulse — Predictive Incident Intelligence

Multi-agent system that turns historical logs (Loghub OpenStack, BGL, HDFS, custom uploads) into anomaly, correlation, prediction and remediation insights. Deterministic-first: Python computes every number; the LLM (Groq → Gemini fallback) only writes grounded prose. Runs fully offline with `--no-llm`.

## Quick start
```bash
python -m venv .venv            # Python 3.11+
.venv/Scripts/python -m pip install -e ".[llm,dev]"
.venv/Scripts/python scripts/download_loghub.py --datasets openstack bgl
.venv/Scripts/python scripts/make_samples.py
.venv/Scripts/python -m pytest -q
cp .env.example .env            # optional: add GROQ_API_KEY / GEMINI_API_KEY
logpulse run openstack bgl      # parse -> profile -> detect -> validate -> report
logpulse run --no-llm path/to/your.log   # custom .log / .csv / .jsonl, fully offline
```
Outputs: `outputs/day1_insights.json` (machine contract) and `outputs/DAY1_CHECKPOINT.md` (human report).
Other commands: `download`, `parse`, `explore`, `detect`, `report`, `datasets`, `serve`.

## Status
| Milestone | State |
|---|---|
| M1 Setup & data | done |
| M2 Ingest, parse, store | done |
| M3 Key events, metrics, exploration | done |
| M4 Anomaly detection + validation | done |
| M5 Agents + checkpoint report | done |
| M6 Dashboard, packaging, sign-off | done (tag `day1-stable`) |

## Dashboard & API
```bash
logpulse serve                  # http://127.0.0.1:8000  (API docs at /docs)
```
The dashboard shows per-dataset KPIs, the honest verdicts, log volume and error timelines with REAL_ANOMALY vs benign-spike markers, the validation table (incl. static and chance baselines), top anomalies with **click-through to the exact cited log lines read back from storage**, entity risk, early warnings, the agent trace, and an upload box for your own logs (each upload gets its own report under `outputs/runs/<job>/`).

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | status, LLM providers configured, parsed datasets |
| `GET /api/insights[?run=]` | `day1_insights.json` (main or an upload run) |
| `GET /api/checkpoint[?run=]` | `DAY1_CHECKPOINT.md` |
| `GET /api/datasets` | dataset profiles |
| `GET /api/datasets/{ds}/windows` | per-window series + classification |
| `GET /api/datasets/{ds}/anomalies` | anomalies with evidence |
| `GET /api/datasets/{ds}/evidence?source_file=&line_no=` | cited line + context from Parquet |
| `POST /api/upload` / `POST /api/run` | background analysis job; `GET /api/jobs/{id}` |

## Docker
```bash
docker compose up --build                                  # dashboard on :8000
docker compose run --rm logpulse logpulse download openstack bgl
docker compose run --rm logpulse logpulse run openstack bgl
```
Data, outputs and the LLM cache are mounted volumes; `.env` is optional (no keys = offline mode).

## How it works (Day 1)
1. **Log Parser agent**: stream file(s) in 50k-line chunks → header regex per format → Drain3 templates → Parquet row groups; profile + key events via DuckDB.
2. **Anomaly agent**: per-window features → past-only rolling z-band, IsolationForest (fit on earliest 30%), novel error templates, template-mix JS drift → hybrid vote → REAL_ANOMALY vs BENIGN_TRAFFIC_SPIKE gate; per-entity session profiling (OpenStack VMs, HDFS blocks). Every anomaly cites exact `source_file:line_no` + raw line.
3. **Validation**: held-out windows only; precision/recall/F1, false alarms/day, incidents caught, lead time, and the number of early warnings a random alarm schedule would get.
4. **Reporter**: `day1_insights.json` + `DAY1_CHECKPOINT.md`. The LLM (Groq `openai/gpt-oss-120b` → Gemini `gemini-3.5-flash`) only rewrites fact packs; PII is masked first and any sentence with a number/date/ID not in the facts is rejected.

## Day 1 results (full datasets, held-out)
- **BGL**: hybrid F1 0.41 vs 0.01 for a static error threshold; 192/417 incidents caught, 70% of alert lines covered, 2.2 false alarms/day. Detection is a median 2.3 min *after* onset; 36 early warnings vs 65 expected by chance, so **no prediction claim on Day 1**.
- **OpenStack**: entity-level precision 0.80 / recall 1.00 (4/4 anomalous VMs, 1 FP that is a genuine slow-spawn outlier). Only 4 labelled positives, so indicative only.

See `PLAN.md` for the full plan and `data/samples/README.md` for verified dataset facts.
