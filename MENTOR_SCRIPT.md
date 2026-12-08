# LogPulse — Mentor script

**Order:** YOU (opening + architecture) → **[B]** Milestone 1 → **[C]** Milestone 2 → **YOU** Milestone 3 → **[D]** Milestone 4 → **YOU** close
Keep the dashboard open on **BGL**. Replace [B], [C], [D] with names.

---

## Architecture (keep this on screen while YOU open)

```
            RAW LOGS  (OpenStack · BGL · HDFS · Spark · SSH · any upload)
                                   │
 ┌─────────────────────────────────┼──────────────────────────────────┐
 │  LangGraph orchestration        ▼                                  │
 │                                                                    │
 │  1. PARSER        stream 50k lines → detect format → Drain3        │
 │                   message types → Parquet  (queried with DuckDB)   │
 │                                   │                                │
 │  2. DETECTOR      5-min windows → 4 detectors vote:                │
 │                   spike · Isolation Forest · new error · drift     │
 │                   → gate: real problem vs. just busy traffic       │
 │                                   │                                │
 │  3. CORRELATOR    alarms → incidents → who started first           │
 │                   → evidence graph → root cause + skeptic          │
 │                                   │                                │
 │  4. PREDICTOR     "incident in next 60 min?" → risk level          │
 │                   → tested against random alarms (p-value)         │
 │                                   │                                │
 │  5. ADVISOR       11 playbooks matched to real log lines           │
 │                   → action + confidence                            │
 │                                   │                                │
 │  6. REPORTER      plain-English summary                            │
 │                   LLM (Groq → Gemini) writes words only            │
 │                   validator rejects any number/name not in data    │
 │                   PII masked before LLM · works fully offline      │
 └─────────────────────────────────┼──────────────────────────────────┘
                                   ▼
          insights JSON + report  →  FastAPI  →  Dashboard + Ask LogPulse
          (every alarm links back to the exact log line in the file)
```

---

## 1. YOU — Opening + architecture (2 min)

> "Hi, we're [team name]. We built **LogPulse**.
>
> When something breaks in production, the engineer gets millions of log lines and three questions: **what broke, why, and what do I do now?** LogPulse answers those, and it also tells you **how much to trust each answer**.
>
> *[Point at the architecture.]* It's six agents in a chain. The parser reads the logs, the detector finds problems, the correlator finds who started it, the predictor looks ahead, the advisor tells you what to do, and the reporter writes it up. LangGraph runs the whole chain.
>
> One rule we never broke: **Python does all the maths. The AI only writes the sentences.** Every AI sentence goes through a checker. If it has a number or a machine name that's not in our data, it's rejected. So it can't make things up.
>
> [B] will cover Milestone 1, the data. [C] covers Milestone 2, detection. I'll take Milestone 3, root cause and prediction. [D] closes with recommendations and the live demo."

---

## 2. [B] — Milestone 1: data and parsing (1 min)

> "We took two real, labelled datasets. **OpenStack**: about 200,000 lines from a cloud platform, with 4 known faulty VMs. **BGL**: a supercomputer, **4.7 million lines over seven months**, with real alerts marked. BGL is the main one, because the labels let us score ourselves.
>
> We stream the file in chunks, so memory stays low. BGL takes about **two minutes on a laptop**. Drain3 groups those 4.7 million lines into **1,133 message types**. Everything is stored as Parquet, and we query it with DuckDB.
>
> One thing we learnt early: on BGL, **raw error counts overstate real alerts almost 3x**. So a simple 'too many errors' alarm doesn't work. That's why [C] built something smarter."

---

## 3. [C] — Milestone 2: detection (1.5 min)

> "We cut time into 5-minute windows, and **four detectors vote** on each one: a sudden spike, an unusual mix of activity, a brand-new error, and drift.
>
> Then a gate checks one thing: did errors actually go up, or just traffic? If it's only traffic, we don't alert. That alone kept **320 false alarms** away.
>
> We tested only on data the model never saw. We score **F1 0.41; a plain threshold scores 0.01.** That's about **30x better**. We caught **192 of 417 incidents** at about **2 false alarms a day**, and all **4 faulty VMs** on OpenStack.
>
> *[Click a flagged problem.]* Every alarm opens the exact log lines and says in plain English what it means and what to check first.
>
> But detection only tells you *something* broke. [YOU] will show *why*."

---

## 4. YOU — Milestone 3: root cause + prediction (3.5 min) ⭐

> "In a big system, when one thing fails, everything starts shouting at once. The loudest part is usually the victim, not the cause.
>
> So the correlator does what a senior engineer does. It groups alarms into incidents; BGL has **547**. For every part of the system, it finds the moment that part went above *its own* normal. Then it scores each suspect: **who started first, how many followed it, how much evidence it has, and whether it's a new error.**
>
> *[Click 26 Dec 2005, 19:15.]* Here: a kernel memory parity error at 19:15:43, and the applications fail **20 seconds later**. Root cause: **KERNEL, strong confidence.** And across all incidents, **kernel trouble comes before hardware trouble 79% of the time.**
>
> We also built a **skeptic** into this agent. For every call, it says why the runner-up lost, and when two suspects are too close, it says so. In this same incident, it shows the hardware line is planned maintenance on another rack. Started first doesn't mean caused it, and the screen says that.
>
> Now prediction: **will an incident start in the next hour?** We trained on the first 60% of the timeline and tested on the rest.
>
> Our first model scored **0.99 on training. On new data, 0.52.** A coin flip. It had just memorised the past. We fixed that, and then tested it against random alarms a few hundred times.
>
> *[Point at the prediction card.]* It warned before **14 of 188** incidents, about **46 minutes ahead**. Random alarms get **10.6**. The p-value is **0.19**. So it's **not reliably better than chance**, and the dashboard says exactly that.
>
> That's on purpose. A predictor that's right by luck makes engineers stop trusting alarms. **Most tools show you a red gauge. We show you the p-value.** On this data, log counts can't predict failures an hour ahead, and that's a real finding. The same pipeline will show it the day a system *is* predictable.
>
> [D] will show what you actually do about it."

---

## 5. [D] — Milestone 4: advisor + end-to-end demo (2 min)

> "The advisor has **11 playbooks**, and it only picks one when real log lines match it. Its confidence is calculated, not guessed.
>
> *[Show 'What should we do?' on BGL.]* Number one: **replace failing memory and CPU nodes**, which covers 27% of the trouble. Number two: **15% of the errors are users starting jobs with a wrong path.** Not a machine fault, so filter it out of hardware alerts.
>
> *[Type: 'what happened on 26 Dec?']* You can just ask it, and it answers with the log lines behind it.
>
> *[Open the SSH upload.]* End to end: one upload, all six agents. On this SSH server it says straight away: **password-guessing attack, about 198,000 failed logins against 182 successful ones, from over a thousand addresses.** The action: block the top sources and switch to key-only login.
>
> **130 automated tests**, personal data masked before the AI sees anything, and it runs fully offline."

---

## 6. YOU — Close (20 s)

> "So that's LogPulse: **4.7 million lines down to what broke, who started it, what to do, and how much to trust it.** Every number is computed, and every claim is checked. Thank you."
