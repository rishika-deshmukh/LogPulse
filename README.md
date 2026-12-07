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
Other commands: `download`, `parse`, `explore`, `detect`, `report`, `datasets`, `serve` (M6).

## Status
| Milestone | State |
|---|---|
| M1 Setup & data | done |
| M2 Ingest, parse, store | done |
| M3 Key events, metrics, exploration | done |
| M4 Anomaly detection + validation | done |
| M5 Agents + checkpoint report | done |
| M6 Dashboard, packaging, sign-off | — |

See `PLAN.md` for the full plan and `data/samples/README.md` for verified dataset facts.
