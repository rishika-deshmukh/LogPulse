# LogPulse — Final Verdict & Build Plan

Source of truth, in priority order:
1. The 5 Bosch slides (problem, guidelines, Day 1, Day 2, deliverables).
2. Our master spec (repo layout, deterministic-first, `--no-llm`, PII masking, Parquet + DuckDB).
3. Friends' inputs (Text 1 "LogPulse X", Text 2 "Groq/Gemini + laptop rules", the Architecture Plan PDF) — accepted only where they serve 1 and 2.

---

## 1. Verdict on friends' inputs

### Text 1 — "LogPulse X" (5 innovations)

| # | Idea | Verdict | Why |
|---|------|---------|-----|
| 1 | Counterfactual Failure Simulator | **Reject as pitched.** Keep a small honest version. | We only have historical logs. We cannot replay "what if we restarted nova-compute" — there is no system to restart, so any simulated outcome is invented. Bosch engineers will ask "how do you know it would have helped?" and there is no answer. The honest part is: *"Our first warning fired N minutes before the labelled failure, so an operator had N minutes to act"* — which is Idea 5. |
| 2 | Skeptic / adversarial agent | **Keep, Day 2, folded into Agent 3.** Not a 6th agent. | Cheap and genuinely useful against hallucinated root causes, **if deterministic**: rank competing root-cause hypotheses by temporal precedence, graph reach, and evidence count, and print why the runner-up lost. Scores must be computed in Python, not by an LLM. |
| 3 | Incident memory with vector embeddings | **Downgrade to stretch, no embeddings.** | Similarity over Drain3 template-ID sequences (Jaccard / TF-IDF) does the same job with no model download. "Learns after every validated incident" is an overclaim — nobody validates incidents during the demo. |
| 4 | Failure propagation graph | **Keep — but it is not an innovation.** | It is already Stretch Goal #1 (RCA with evidence graph) and the spec's `correlator.py`. Their split of *observed / temporally associated / inferred / confirmed* edges is good and we adopt it. |
| 5 | Early-warning lead-time metric | **Top pick. Adopt fully.** | Measurable, honest, and most teams won't do it. BGL has per-line labels, so we can report lead time, precision/recall and false alarms per day for threshold vs IsolationForest vs hybrid. Starts in Day 1 (detection), finishes in Day 2 (prediction). |

Their evaluation table also has problems:
- **"Root-cause Top-1 accuracy"** cannot be measured: Loghub has no ground-truth root-cause labels. Drop it.
- **"Intervention usefulness in replay"** cannot be measured either (see Idea 1). Drop it.
- **Keep:** detection F1, false-positive rate, lead time, evidence coverage (% of claims with a cited line), LLM calls/cost.

Their dataset warning is **correct and important**: Loghub OpenStack labels anomalous *VM instances* (a small set), not time windows, and the normal and abnormal runs are separate files. OpenStack is good for cross-service correlation and latency (`time: 0.247`) but **weak for "predict before it happens"**. **BGL** (labels on every line, a long timeline) is the right dataset for early-warning and lead-time claims. We plan around that.

### Text 2 — Groq + Gemini, laptop rules

| Point | Verdict |
|---|---|
| One LLM wrapper with hash cache | **Adopt** (already in the spec). |
| Groq first, fall back to Gemini on 429/timeout | **Adopt**, as an ordered provider list in `.env` (`LLM_PROVIDERS=groq,gemini`). The spec named only Gemini, so this is an extension, not a conflict. |
| Deterministic `--no-llm` fallback | **Adopt** (already in the spec). |
| Pre-slice big datasets to Parquet once | **Adopt.** |
| Agents run in sequence in one process, no Celery/Redis | **Adopt.** |
| No local BERT/RoBERTa | **Adopt.** |
| LightGBM | **Replace with scikit-learn `HistGradientBoostingClassifier`.** Same idea, one less install (LightGBM wheels can be painful on Windows). |
| Hadoop / Spark / OpenSSH slices | **Out of our primary scope.** Spec = OpenStack + BGL, plus HDFS + generic upload. Spark and OpenSSH are unlabelled. Hadoop is optional, only if time allows. |

### Architecture Plan PDF (29 pages)

**Good, adopt:**
- Strip headers and feed only message content to Drain3, with regex masks (IP, hex, block ID, path, number).
- Unified Parquet schema with `line_no` for citations, plus an `is_novel_template` flag.
- Rolling z-score band: `mean + max(3σ, 20% of mean)`.
- Novel templates after a warm-up period, plus Jensen–Shannon divergence of the template distribution.
- IsolationForest with per-feature z attribution, so every flag says *which* metric moved.
- **Benign-spike vs real-anomaly gate.** Slide 2 explicitly requires this.
- Leak-free sliding-window prediction (Salfner framing: features up to *t*, label in [t+lead, t+lead+horizon]) for Day 2.
- The advisor gets read-only tools only (read-only DuckDB, evidence fetch); playbook-bound recommendations.
- Never share one DuckDB connection across FastAPI threads; open the advisor's connection read-only.
- The "ruthless cut order" idea.

**Reject or change:**
- **Stale / wrong context.** Half the document is about a different brief (a chaos-engineering PDF), a `genesis` repo, pasted Spark/OpenSSH samples, and a 12:55 PM IST schedule for a 4-developer team. None of that applies to this build.
- **9-format regex registry.** Over-scoped. We build OpenStack, BGL, HDFS plus generic text/CSV/JSONL. Their OpenStack and BGL regexes are a fine starting point but will be verified against real lines in tests.
- **React + Vite + Tailwind + React Flow.** Rejected for Day 1. The spec says a static `index.html` + `app.js` + Chart.js served by FastAPI: no node toolchain, nothing to break at demo time. The Day 2 graph uses Cytoscape.js from a CDN (vendored for offline).
- **LangGraph + SQLite checkpointing + SSE streaming in Day 1.** Overkill for Day 1. Day 1 uses a plain-Python orchestrator with explicit state and trace. LangGraph wraps the same agent functions in Day 2 (Stretch #5), so nothing is rewritten.
- **Unverifiable claims — do not put on slides:** "DuckDB v2.0 LTS Oct 2026", the Antigravity "19% faster / 24% less quota" figures, the LangGraph-vs-CrewAI latency numbers, "508 of 5,452 anomalous OpenStack VMs" (from an extended dataset, not Loghub's), "BGL F1 0.937 / 97.5%". Several of these are sourced to `unknown_url`, a personal portfolio site, or lib.rs. Only cite numbers **we compute ourselves**.
- The pinned Hadoop "Issue #56 mislabel" point is a nice EDA detail, but only relevant if we add Hadoop.

**Second pass (full pasted text, including the chart page):**
- **The OpenStack chart numbers are almost certainly from the wrong dataset.** "508 anomalous of 5,452 VMs (199 DHCP-off, 196 immediate-destroy, 113 undefine-after-create)" is sourced to a RoBERTa study on the *extended* ~1.33M-line CloudLab logs. Loghub's OpenStack (~208k lines) is a different, smaller release whose `anomaly_labels.txt` lists far fewer instances. M1 counts the labels in the file we actually download; that count is the only one that goes on a slide.
- **The BGL (348,460 alerts / 4,747,963 lines) and HDFS (16,838 / 575,061 blocks) figures match Loghub's published stats.** M1 still re-counts them from the files.
- **Spark/OpenSSH "Pattern 1/2" samples:** these refer to files a teammate pasted elsewhere; they aren't in this repo. Adding OpenSSH and Spark line formats to the format detector costs ~10 lines, and they make good *unlabelled* demos: OpenSSH brute force fires, a healthy Spark startup burst should be classed `BENIGN_TRAFFIC_SPIKE`. We add them as formats only, with no accuracy claims.
- **Contracts in the PDF need two fixes before we freeze them:**
  - `evidence_line_ids` + `evidence_snippets` as two parallel lists can drift out of sync. We use `list[Evidence]`, where each item carries `line_no`, `raw`, `ts`, `service` and `template_id`.
  - `recommended_actions: list[dict]` is untyped. It becomes `list[Recommendation]`.
  - We keep their `classification: REAL_ANOMALY | BENIGN_TRAFFIC_SPIKE` and `severity` fields.
- **The 4-developer branch-per-module workflow** only applies if all four of you code in parallel. With milestone-by-milestone delivery, use one `main` branch plus a tag per milestone (`m1`, `m2`, …, `day1-stable`), and keep their "known-good tag before every checkpoint" rule.

### Honest corrections to our own master spec
1. **"Any upload under 1 TB."** Memory-safe, yes: chunked streaming keeps RAM bounded. But Drain3 parses roughly 30–100k lines/s on one core, so 1 TB (billions of lines) would take **days**. Claim: *"bounded memory, linear time, tested on X GB"*. Big files go through the CLI path or a server-side path; browser upload is capped (for example 2 GB) and streamed to disk.
2. **Python 3.11+** — this machine has **Python 3.10.8**. See open questions.
3. **`_hackathon_docs/` does not exist yet.** We will save the 5 slide images there.
4. **Committed samples with "known normal + failure windows".** We will cut them from the **real** Loghub files (an OpenStack slice that includes labelled abnormal instances; a BGL slice that includes an alert burst). Synthetic data only if a real slice can't show something, and clearly labelled synthetic.

---

## 2. Datasets (final)

| Dataset | Role | Labels | Notes |
|---|---|---|---|
| **BGL** | Early warning, lead time, Day 2 prediction | Per line (`-` = normal, otherwise alert type) | Full file ~700 MB. Use a chronological slice (~200–500k lines) for dev; full file via streaming to prove scale. |
| **OpenStack** | Multi-service correlation, latency spikes, `entity_id` (req-UUID, instance UUID) | Abnormal VM instance IDs | Normal + abnormal files. Read the README in Part 1.1 and record the exact facts before claiming anything. |
| **HDFS** | Session (block) anomaly support, named on the slide | Per block (`anomaly_label.csv`) | Optional slice; parser support + tests in Phase 1. |
| Generic text / CSV / JSONL | Custom uploads | none | Level, timestamp and message heuristics. |

Full datasets come from the Loghub Zenodo record (the GitHub repo only holds the 2k-line samples). `download_loghub.py` handles that; `data/raw/` is gitignored.

---

## 3. Architecture rules (unchanged, non-negotiable)
- Python computes every number, timestamp, probability and line citation. The LLM only writes prose from a JSON fact pack.
- **Grounding validator:** every number in LLM output must appear in the fact pack (within tolerance), and every quoted log line must exactly match a cited `line_no`. Otherwise the answer is rejected and the deterministic text is used.
- PII masking (IPv4/IPv6, email, tokens/keys/secrets, MAC addresses) runs before anything leaves the machine.
- `--no-llm` everywhere; the whole test suite runs offline with no keys.
- Streaming chunked parsing into Parquet (row groups), queried with DuckDB.

---

## 4. Phase 1 = Day 1 — milestones

Each milestone ends with the same gate: `pytest -q` green → commit → tag `mN` → push → **you verify** → next milestone.
The "Slide" column maps our milestones onto the slide's own Milestone 1 (Setup & Exploration) and Milestone 2 (Anomaly Detection).

| Milestone | Slide | Builds | Done when (you can check) |
|---|---|---|---|
| **M1 — Setup & data** | Slide M1 | Repo scaffold (`pyproject.toml`, `requirements.txt`, `.env.example`, `.gitignore`, `Makefile`, `CLAUDE.md`); frozen Pydantic v2 contracts in `models.py` (`LogRecord`, `Template`, `WindowMetrics`, `KeyEvent`, `Evidence`, `Anomaly`, `DatasetProfile`, `AgentTrace`, `Day1Insights`); `scripts/download_loghub.py` (Zenodo, resume, checksum); real-slice fixtures in `data/samples/` (OpenStack normal + abnormal with labelled instances, BGL with an alert burst, small HDFS slice); `data/samples/README.md` with label counts **we computed** | `pip install -e .[dev]` works; contract tests pass; OpenStack + BGL downloaded; label counts printed |
| **M2 — Ingest, parse, store** | Slide M1 | `ingestion.py`: streaming chunked reader (gzip ok) and format auto-detect (OpenStack, BGL, HDFS, OpenSSH, Spark, generic text / CSV / JSONL). `parser.py`: Drain3 on message content with masks; extractors for UTC timestamp, service, level, `error_code`, `entity_id` (req-UUID, instance UUID, blk_, BGL node), latency, HTTP status. `storage.py`: Parquet row-group writer + DuckDB views, with labels joined | All sample formats detected correctly; spot-checked fields match the raw lines; full OpenStack parse time and peak RAM recorded |
| **M3 — Key events, metrics, exploration** | Slide M1 complete | `metrics.py`: per-window volume, error/warn rates, timeouts, restarts, slow requests (p95 latency), unique/novel templates, JS divergence, per-service baselines; key-event classifier; `explore` command printing the dataset profile (formats, services, time range, top templates, baseline rates) | Profile for OpenStack + BGL matches hand-checked counts. This answers "how you explored the logs" |
| **M4 — Early anomaly detection + validation** | Slide M2 | `anomaly.py`: z-band (`mean + max(3σ, 20% of mean)`), IsolationForest with per-feature attribution, novel error templates, JS drift, benign-spike gate, severity, evidence (line_no, raw snippet, metrics, window). `evaluate.py`: precision, recall, F1, false alarms/day and **lead time** against BGL labels; threshold vs IF vs hybrid table | Known BGL alert bursts and OpenStack abnormal instances are flagged with evidence; benign spikes are not; ablation table printed |
| **M5 — Log Analysis Agents + checkpoint report** | Slide M2 + Day 1 checkpoint | `llm.py` (Groq → Gemini fallback, disk cache, PII masker, grounding validator, `--no-llm`); `agents/base.py`; `parser_agent.py` (Agent 1), `anomaly_agent.py` (Agent 2); `orchestrator.py` Day 1 mode with trace; `reporter.py` → `outputs/day1_insights.json` + `outputs/DAY1_CHECKPOINT.md`; Typer CLI (`download, explore, parse, detect, report, run, serve`) | `logpulse run --no-llm` produces both files from samples and full data; tests show the validator rejects invented numbers and log lines |
| **M6 — Dashboard, packaging, Day 1 sign-off** | Day 1 extras | `api/server.py` (upload, run, profile, metrics, templates, anomalies, evidence, entities); `web/` dashboard (exploration charts, top templates, anomaly timeline, click-through to raw lines, `entity_id` grouping, early-risk preview, light/dark); `Dockerfile`, `docker-compose.yml`, README; tag `day1-stable` | Dashboard works offline; API tests pass; final report to you: tree, `pytest -q` output, checkpoint contents → **STOP for review** |

Day 1 slide coverage:
- Ingest & Explore → M1, M2, M3
- Parse & Structure → M2
- Key Events & Metrics, trend charts → M3, M6
- Early Anomalies with evidence → M4
- Summarize & feed Day 2 → M5
- Checkpoint answer → `DAY1_CHECKPOINT.md` + dashboard (M5, M6)

## 5. Phase 2 = Day 2 — milestones (outline; detailed after Phase 1 review)

| Milestone | Slide | Builds |
|---|---|---|
| **M7 — Correlate & enrich** | Slide M3 | Correlation agent (Agent 3): entity + temporal-lag correlation, evidence graph with observed / temporal / inferred / label-confirmed edges, event timeline, deterministic skeptic ranking of competing root causes |
| **M8 — Predict & score** | Slide M3 | Prediction agent (Agent 4): leak-free sliding-window HistGradientBoosting on BGL, chronological split, precision/recall/lead time; EWMA + regression time-to-failure with an R² gate; High/Med/Low risk |
| **M9 — Recommend & advise** | Slide M3 | Advisor agent (Agent 5): playbook-bound recommendations with confidence and impact; NL Q&A over read-only tools, grounded |
| **M10 — End-to-end demo** | E2E Demonstration | LangGraph wrapper over the same agent functions; dashboard RCA graph, risk cards, TTF, advisor chat; Docker; ≤5-minute pitch built on the measured lead-time table. Stretch: incident memory over template-sequence similarity |

## 6. Cut order if time slips
Docker polish → HDFS → LLM prose (no-llm still works) → graph interactivity → incident memory.
Never cut: parsing + Parquet, hybrid detection with line citations, benign-spike gate, checkpoint report, dashboard, `--no-llm`.
