# LogPulse — Predictive Incident Intelligence

Multi-agent system that turns historical logs (Loghub OpenStack, BGL, HDFS, custom uploads) into anomaly, root-cause, prediction and remediation insights. Deterministic-first: Python computes every number; the LLM (Groq → Gemini fallback) only writes grounded prose. Runs fully offline with `--no-llm`.

## Quick start
```bash
python -m venv .venv            # Python 3.11+
.venv/Scripts/python -m pip install -e ".[llm,graph,dev]"
.venv/Scripts/python scripts/download_loghub.py --datasets openstack bgl
.venv/Scripts/python scripts/make_samples.py
.venv/Scripts/python -m pytest -q
cp .env.example .env            # optional: add GROQ_API_KEY / GEMINI_API_KEY
logpulse run openstack bgl      # parse -> detect -> correlate -> predict -> advise -> report
logpulse run --no-llm path/to/your.log   # custom .log / .csv / .jsonl, fully offline
logpulse serve                  # dashboard on http://127.0.0.1:8000
```
Outputs: `outputs/day1_insights.json` (machine contract) and `outputs/DAY1_CHECKPOINT.md` (human report, all milestones). Demo script: [DEMO.md](DEMO.md).

## Status
| Milestone | State |
|---|---|
| M1–M6 Day 1: setup, parse, metrics, detection + validation, agents + report, dashboard | done (tag `day1-stable`) |
| M7 Correlation agent: incidents, evidence graph, skeptic root-cause ranking | done (tag `m7`) |
| M8 Prediction agent: leak-free 60-min predictor, chance baseline, TTF, risk levels | done (tag `m8`) |
| M9 Advisor agent: playbook recommendations + grounded Q&A | done (tag `m9`) |
| M10 LangGraph orchestration, RCA graph view, demo | done (tag `m10`) |
| M11 Stretch (incident memory, HDFS full run, interactive graph, polish) | not started |

## The agents
`parser → anomaly detector → correlator → predictor → advisor → reporter`, run as a **LangGraph** state graph (plain-Python fallback with identical output). Any agent error routes straight to the reporter so the failure shows up in the report.

1. **Log Parser**: stream file(s) in 50k-line chunks → header regex per format → Drain3 templates → Parquet row groups; profile + key events via DuckDB.
2. **Anomaly Detector**: per-window features → past-only rolling z-band, IsolationForest (fit on earliest 30%), novel error templates, template-mix JS drift → hybrid vote → REAL_ANOMALY vs BENIGN_TRAFFIC_SPIKE gate; per-entity profiling. Every anomaly cites exact `source_file:line_no` + raw line, and can be explained (messages that rose vs normal → meaning, likely cause, first check) from a curated knowledge base.
3. **Correlator**: flagged windows → incidents; per part (service / component / entity) onset of above-normal trouble; temporal / observed (shared entity) / label-confirmed / recurring ("inferred") edges; root-cause score 0.4 precedence + 0.3 downstream reach + 0.2 evidence + 0.1 new message; a deterministic skeptic explains why the runner-up lost.
4. **Predictor**: "will an incident start in the next 60 min?" — past-only features, chronological 60/40 split with embargo, regularised HistGradientBoosting, adaptive label-free alarm threshold (~6/day), clustering-preserving chance baseline with p-values, R²-gated time-to-failure. Logs without labels get a trend-only risk marked unvalidated.
5. **Advisor**: fixed playbooks matched to the log's own messages; confidence = share of trouble lines explained × root-cause confidence. `/api/ask` answers questions with read-only tools (overview, date, entity, search, root cause, prediction, advice) and grounded LLM phrasing.
6. **Reporter**: insights JSON + markdown report; plain-English summary for reviewers; PII masked before any LLM call; any number/date/ID not in the facts is rejected.

## Results (full datasets, unseen data only)
- **BGL detection**: hybrid F1 0.41 vs 0.01 for a static error threshold; 192/417 incidents caught, 2.2 false alarms/day, median 2.3 min *after* onset. Early warnings 36 vs 44.8 expected by chance → detection, not prediction.
- **BGL prediction**: 14/188 test incidents warned ahead (median 46 min) at 8.4 alarms/day vs 10.6 by chance (p = 0.19) → **not reliably better than chance**. Test ROC AUC 0.55. Time to failure never passed the R² gate. Reported as is.
- **BGL root cause**: 547 incidents, 115 with competing causes; recurring order KERNEL → HARDWARE (11×, 79%). No root-cause ground truth exists; the label proxy shows no advantage over picking the noisiest part (53.9% vs 57.4%).
- **OpenStack**: entity-level precision 0.80 / recall 1.00 (4/4 anomalous VMs). Only 4 labelled positives, so indicative only. No window labels → trend-only risk.

## Dashboard & API
| Endpoint | Purpose |
|---|---|
| `GET /api/health` | status, LLM providers configured, parsed datasets |
| `GET /api/insights[?run=]` / `GET /api/checkpoint[?run=]` | report JSON / markdown (main or an upload run) |
| `GET /api/datasets/{ds}/windows` | per-window series + classification |
| `GET /api/datasets/{ds}/anomalies` | anomalies with evidence |
| `GET /api/datasets/{ds}/evidence?source_file=&line_no=` | cited line + context from Parquet |
| `GET /api/datasets/{ds}/explain?anomaly_id=` | what a flagged problem means, likely cause, first check |
| `GET /api/datasets/{ds}/risk` | predicted risk over time + incident onsets |
| `POST /api/ask` | read-only grounded Q&A |
| `POST /api/upload` / `POST /api/run` | background analysis job; `GET /api/jobs/{id}` |

## Docker
```bash
docker compose up --build                                  # dashboard on :8000
docker compose run --rm logpulse logpulse download openstack bgl
docker compose run --rm logpulse logpulse run openstack bgl
```
Data, outputs and the LLM cache are mounted volumes; `.env` is optional (no keys = offline mode). (Docker files are written but not tested here.)

See `PLAN.md` for the plan and `data/samples/README.md` for verified dataset facts.
