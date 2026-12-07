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
