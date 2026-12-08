# LogPulse — 5-minute demo script

Setup before the demo: `logpulse serve` (or the preview on :8765), report = "Benchmarks: OpenStack + BGL", log = **BGL**.
Every number below is from `outputs/DAY1_CHECKPOINT.md` (full data, unseen test period). Say the honest parts out loud; they are the strongest part of the pitch.

## 0:00 – 0:30 · The problem
"Logs are millions of lines. Engineers need three answers fast: **what is wrong, why, and what to do** — and they need to know how far to trust each answer."
LogPulse is six agents (parser → detector → correlator → predictor → advisor → reporter) run as a LangGraph graph. Python computes every number; the AI only writes sentences, and a validator rejects any sentence with a number, date or ID that is not in the data.

## 0:30 – 1:30 · What is going on (Summary card)
- Point at **"What we understand from BGL"**: 22% of 4.7 M lines report trouble; the biggest problem is CPU cache/TLB errors (216,225 lines → faulty CPU or memory); the second is jobs started with a wrong path (155,143 lines → user mistakes, *not* a machine fault).
- "Trouble is spread across 35,183 nodes; the top 5 produce only 16% → system-wide, not one bad node."
- Point at the **"What it shows"** line under the volume chart: it reads the chart for you (normal level, worst slot, where flagged periods cluster).

## 1:30 – 2:30 · Detection you can check (Flagged problems → Evidence)
- Click the top flagged problem (4 Jun 2005 07:20). The panel says **what it means**: 510 "job lost its I/O connection" lines, almost never seen otherwise → likely a crashed/rebooted node; **check first** what failed on the same rack just before.
- Scroll: the exact log lines, read back from storage, with ✓ "matches stored line".
- Accuracy card: F1 0.41 vs 0.01 for a fixed error threshold; 192 of 417 incidents caught; 2.2 false alarms/day.

## 2:30 – 3:30 · Why it happened (Incidents & likely origin)
- The graph: KERNEL → HARDWARE is a recurring order (11 incidents, 79% same direction).
- Click the 26 Dec 2005 19:15 incident: kernel memory parity error at 19:15:43, app connection failures 20 s later → **likely origin KERNEL, strong**. The skeptic line says why APP lost.
- Honest: "started first" is not proof; the HARDWARE line in that incident is planned maintenance. There is no root-cause ground truth, and our label proxy shows no edge over picking the noisiest part — we show that on screen.

## 3:30 – 4:15 · Can it predict? (Prediction card)
- Question asked: will an incident start in the next 60 minutes?
- Result on unseen data: warned before 14 of 188 incidents (median 46 min ahead) with 8.4 alarms/day; random alarms with the same pattern would get 10.6 (p = 0.19). **Not reliably better than chance.** Time-to-failure never passed its R² gate, so it says "not estimable" instead of guessing.
- "Most tools would show you a risk gauge. We show you the p-value. On BGL, incidents are not predictable an hour ahead from log counts — that is a real finding, and the system tells you instead of pretending."

## 4:15 – 5:00 · What to do + ask it (Advisor)
- "What should we do?" card: playbook **PB-HW-MEM** (drain and replace nodes with repeated cache/memory errors) covers 27% of BGL trouble; PB-JOB-CFG removes 15% of the noise as user errors. Each action quotes the matched log line.
- Type in **Ask LogPulse**: `what happened on 26 Dec?` → grounded answer + the lines behind it. Then `can it predict failures?` → it repeats the honest verdict.
- Close: upload any `.log` (e.g. the SSH log) → in ~1 minute you get the same report; on SSH it identifies a password-guessing attack (197,587 failed-password lines vs 182 logins) and recommends PB-SEC-BRUTE.

## If asked
- **LLM off?** Everything works with `--no-llm`; only the prose changes.
- **Privacy?** IPs, emails, tokens masked before any LLM call.
- **Scale?** Streaming parse, Parquet + DuckDB; 4.7 M BGL lines on a laptop.
