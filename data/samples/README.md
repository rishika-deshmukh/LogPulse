# Committed samples (real Loghub slices, no synthetic data)

Regenerate with `python scripts/make_samples.py` after `python scripts/download_loghub.py --datasets openstack bgl`.
Exact source line ranges and all counts are in `manifest.json` (computed by the script, not hand-typed).

| File | Source | Lines | Ground truth |
|---|---|---|---|
| `openstack_normal_sample.log` | `openstack_normal1.log` lines 1–4000 | 4,000 | normal run |
| `openstack_abnormal_sample.log` | `openstack_abnormal.log` lines 11001–17400 | 6,400 | contains all 4 labelled anomalous VM instances |
| `openstack_anomaly_labels.txt` | `anomaly_labels.txt` | 4 IDs | instance-level labels |
| `bgl_sample.log` | `BGL.log` lines 12001–22000 | 10,000 | per-line labels: 2,121 alert lines (APPREAD 2,040, KERNDTLB 81) |
| `hdfs_2k.log`, `openssh_2k.log`, `spark_2k.log` | Loghub GitHub 2k samples | ~2,000 each | unlabelled — format detection only |

`line_no` in evidence refers to the sample file; add `line_offset` from the manifest to get the original raw line.

## Facts we verified on the full datasets (for slides)
- **BGL:** 4,747,963 lines, 348,460 alert lines (7.34%), 41 alert types, 2005-06-03 → 2006-01-04 (UTC).
- **OpenStack (Loghub release):** 207,820 lines in 3 files; **only 4 labelled anomalous VM instances**, all in `openstack_abnormal.log` (198 instances total in that file). The "508 / 5,452" figure circulating in the team PDF is from a different, extended dataset and does not apply here.
- **OpenStack abnormal run has 0 ERROR lines** (18,159 INFO, 275 WARNING), while the *normal* runs contain ERROR (25 and 169) and CRITICAL (1 each) lines. Naive error-count detection would be backwards on this dataset.
- **Measurable signal:** labelled anomalous VMs took 29.46–50.72 s to spawn; normal VMs in the normal runs never exceeded 22.56 s (mean ≈ 19.8 s).

## Full-dataset parse results (M2, this laptop, 50k-line chunks)
| Dataset | Lines | Unparsed | Templates | Labelled anomalous | Time | Throughput | Peak RAM | Parquet |
|---|---|---|---|---|---|---|---|---|
| OpenStack | 207,820 | 0 | 53 | 4 instances | 9.0 s | ~23k lines/s | 386 MB | 27 MB |
| BGL | 4,747,963 | 10 (corrupted source lines, kept raw) | 1,133 | 348,460 lines | 111 s | ~43k lines/s | 648 MB | 276 MB |

RAM is set by chunk size, not file size (BGL is 23x bigger than OpenStack and needs under 2x the RAM).

## Exploration findings (M3, full datasets; `logpulse explore <ds>`)
- **OpenStack** (60 s windows, 1,772 non-empty): steady ~132 lines/min (p95 151). Error rate is 0 in the median window; p95 API latency 370 ms (p95 of windows 423 ms, max 2,240 ms). 16 slow API requests (>1 s). 340 slow operations (robust z > 3.5 per operation). The labelled bad VMs build in 37.5 s median vs 20.5 s for normal VMs.
- **OpenStack drift:** template-mix JS divergence vs the normal runs is ~0.02 normally, but jumps to ~0.6 for ~35-line windows on 2017-05-17 when VM traffic stops and only periodic tasks remain. That is a **benign idle period**, not a failure. The M4 spike-vs-anomaly gate must not flag it.
- **BGL** (5 min windows, 14,494 non-empty): extremely bursty. The median window has 6 lines, p95 1,072, max 42,270. 988,481 ERROR/FATAL lines, but only 348,460 labelled alerts: **severity alone over-reports by ~2.8x** (e.g. `generating core` / `instruction cache parity error corrected` are FATAL/INFO noise).
- **BGL drift:** the template mix changes constantly (rolling-baseline JS median 0.61), so on BGL drift is a weak signal by itself and must be combined with volume and error features.

## Detection validation (M4, full datasets; `logpulse detect <ds>`)
**BGL, window level (5 min windows, scored only on held-out windows after 2005-08-05 00:30 UTC; 417 alert incidents = alert episodes separated by ≥60 min quiet):**

| Detector | Precision | Recall | F1 | False alarms/day | Incidents caught (±60 min) | Alert-line recall | Median lead (min) | Early warnings | Expected by chance |
|---|---|---|---|---|---|---|---|---|---|
| static threshold (train p99 of errors) | 0.26 | 0.006 | 0.01 | 0.09 | 2 / 417 | 3% | +12.5 | 2 | 2.2 |
| rolling z-band | 0.33 | 0.20 | 0.25 | 2.04 | 110 / 417 | 66% | −1.8 | 33 | 50 |
| IsolationForest | 0.52 | 0.12 | 0.20 | 0.58 | 70 / 417 | 11% | −3.1 | 5 | 20.5 |
| novel error template | **0.92** | 0.18 | 0.30 | **0.08** | 102 / 417 | 11% | −3.0 | 1 | 16.8 |
| **hybrid (ours)** | 0.46 | **0.36** | **0.41** | 2.2 | **192 / 417** | **70%** | −2.3 | 36 | 65 |

Honest reading:
- Hybrid beats the traditional static threshold by ~30x on F1 and catches 46% of incidents vs 0.5%, covering 70% of alert lines.
- **Day 1 is detection, not prediction.** The hybrid fires ~2 min *after* the first alert line (median), and its 36 "early" hits are *below* the 65 a random alarm schedule of the same rate would get. No early-warning skill is claimed for Day 1. Day 2's predictor has to beat this chance baseline to claim lead time.
- novel_template is the high-precision signal (0.92, 0.08 false alarms/day) and should be weighted up in Day 2 correlation.

**OpenStack, entity level (198 VMs in the abnormal run; thresholds from normal runs only):**

| Detector | Precision | Recall | TP | FP | FN |
|---|---|---|---|---|---|
| robust z (median/MAD, per feature) | 0.80 | 1.00 | 4 | 1 | 0 |
| IsolationForest | 0.67 | 0.50 | 2 | 1 | 2 |
| hybrid (= robust z; IF unstable on 4 positives) | 0.80 | 1.00 | 4 | 1 | 0 |

The single false positive (`d7d68893…`) spawned in 26.69 s, above every normal-run VM (max 22.56 s), so it is a genuine outlier that is just unlabelled. With only 4 labelled positives these numbers are indicative, not statistically strong.

**Sanity samples:** Spark 2k (healthy startup) → 0 real anomalies. OpenSSH 2k → brute-force burst flagged, with `Failed password` lines as evidence.
