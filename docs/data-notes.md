# Data notes
Facts about the raw CSVs; input to the cleaning and preprocessing tasks.

## original

### Source URL

https://cicresearch.ca/CICDataset/CIC-IDS-2017/ (sign-up form). The user downloaded
`MachineLearningCSV.zip` by hand (235,102,953 bytes, zip CRC test passed) and it
was extracted with `scripts/download.py` on 2026-11-12. An earlier 160 MB copy was
truncated and discarded.

### Files

All under `MachineLearningCVE/`, 79 columns each:

| File | Rows |
|---|---|
| Monday-WorkingHours.pcap_ISCX.csv | 529,918 |
| Tuesday-WorkingHours.pcap_ISCX.csv | 445,909 |
| Wednesday-workingHours.pcap_ISCX.csv | 692,703 |
| Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv | 170,366 |
| Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv | 288,602 |
| Friday-WorkingHours-Morning.pcap_ISCX.csv | 191,033 |
| Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv | 286,467 |
| Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv | 225,745 |

### Total rows

2,830,743 (matches the commonly published figure).

### Header row (repr)

```
' Destination Port', ' Flow Duration', ' Total Fwd Packets', ' Total Backward Packets',
'Total Length of Fwd Packets', ' Total Length of Bwd Packets', ' Fwd Packet Length Max',
' Fwd Packet Length Min', ' Fwd Packet Length Mean', ' Fwd Packet Length Std',
'Bwd Packet Length Max', ' Bwd Packet Length Min', ' Bwd Packet Length Mean',
' Bwd Packet Length Std', 'Flow Bytes/s', ' Flow Packets/s', ' Flow IAT Mean',
' Flow IAT Std', ' Flow IAT Max', ' Flow IAT Min', 'Fwd IAT Total', ' Fwd IAT Mean',
' Fwd IAT Std', ' Fwd IAT Max', ' Fwd IAT Min', 'Bwd IAT Total', ' Bwd IAT Mean',
' Bwd IAT Std', ' Bwd IAT Max', ' Bwd IAT Min', 'Fwd PSH Flags', ' Bwd PSH Flags',
' Fwd URG Flags', ' Bwd URG Flags', ' Fwd Header Length', ' Bwd Header Length',
'Fwd Packets/s', ' Bwd Packets/s', ' Min Packet Length', ' Max Packet Length',
' Packet Length Mean', ' Packet Length Std', ' Packet Length Variance', 'FIN Flag Count',
' SYN Flag Count', ' RST Flag Count', ' PSH Flag Count', ' ACK Flag Count',
' URG Flag Count', ' CWE Flag Count', ' ECE Flag Count', ' Down/Up Ratio',
' Average Packet Size', ' Avg Fwd Segment Size', ' Avg Bwd Segment Size',
' Fwd Header Length.1', 'Fwd Avg Bytes/Bulk', ' Fwd Avg Packets/Bulk',
' Fwd Avg Bulk Rate', ' Bwd Avg Bytes/Bulk', ' Bwd Avg Packets/Bulk',
'Bwd Avg Bulk Rate', 'Subflow Fwd Packets', ' Subflow Fwd Bytes',
' Subflow Bwd Packets', ' Subflow Bwd Bytes', 'Init_Win_bytes_forward',
' Init_Win_bytes_backward', ' act_data_pkt_fwd', ' min_seg_size_forward',
'Active Mean', ' Active Std', ' Active Max', ' Active Min', 'Idle Mean', ' Idle Std',
' Idle Max', ' Idle Min', ' Label'
```

Quirks:
- Leading spaces on most names.
- `Fwd Header Length` appears twice (pandas reads the second copy as `Fwd Header Length.1`). The two are identical on all 2.83M rows.
- `CWE Flag Count` is a typo for CWR.

### Labels with counts

| Label (ascii) | Count |
|---|---|
| BENIGN | 2,273,097 |
| DoS Hulk | 231,073 |
| PortScan | 158,930 |
| DDoS | 128,027 |
| DoS GoldenEye | 10,293 |
| FTP-Patator | 7,938 |
| SSH-Patator | 5,897 |
| DoS slowloris | 5,796 |
| DoS Slowhttptest | 5,499 |
| Bot | 1,966 |
| Web Attack � Brute Force | 1,507 |
| Web Attack � XSS | 652 |
| Infiltration | 36 |
| Web Attack � Sql Injection | 21 |
| Heartbleed | 11 |

The web-attack separator in this copy is the literal U+FFFD replacement character
(UTF-8 bytes `EF BF BD`), not cp1252 `0x96`. Label normalisation must handle both.

### Identifier columns present

Only `Destination Port`. MachineLearningCSV has **no** Flow ID, IP, source port,
timestamp or Protocol columns.

### Encoding

UTF-8 (all 8 files decode). Printing labels to a Windows console needs
`PYTHONIOENCODING=utf-8` or `ascii()`, because of U+FFFD.

### Data quirks (whole dataset)

- Rows with ±inf in any feature: 2,867. Rows with NaN: 1,358 (`Flow Bytes/s`).
- Negative values:
  - `Init_Win_bytes_forward` (1,001,189 rows) and `Init_Win_bytes_backward` (1,441,552 rows): -1 means "not observed".
  - `Flow IAT Min` (2,891 rows), `Flow Duration` / `Flow Packets/s` / `Flow IAT Mean` / `Flow IAT Max` (115 each), `Flow Bytes/s` (85), header lengths and `min_seg_size_forward` (35), `Fwd IAT Min` (17).
- Constant (zero-variance) columns: `Bwd PSH Flags`, `Bwd URG Flags`, and all six `*Avg Bytes/Packets/Bulk Rate` bulk columns.

## Column mapping (original → shared canonical names)

The corrected version's canonical names are the shared names. Original aliases,
after `canonical()`:

| original canonical | shared canonical |
|---|---|
| destination_port | dst_port |
| total_fwd_packets | total_fwd_packet |
| total_backward_packets | total_bwd_packets |
| total_length_of_fwd_packets | total_length_of_fwd_packet |
| total_length_of_bwd_packets | total_length_of_bwd_packet |
| min_packet_length | packet_length_min |
| max_packet_length | packet_length_max |
| cwe_flag_count | cwr_flag_count |
| avg_fwd_segment_size | fwd_segment_size_avg |
| avg_bwd_segment_size | bwd_segment_size_avg |
| fwd_header_length_1 | fwd_header_length (identical duplicate, dropped) |
| fwd_avg_bytes_bulk | fwd_bytes_bulk_avg |
| fwd_avg_packets_bulk | fwd_packet_bulk_avg |
| fwd_avg_bulk_rate | fwd_bulk_rate_avg |
| bwd_avg_bytes_bulk | bwd_bytes_bulk_avg |
| bwd_avg_packets_bulk | bwd_packet_bulk_avg |
| bwd_avg_bulk_rate | bwd_bulk_rate_avg |
| init_win_bytes_forward | fwd_init_win_bytes |
| init_win_bytes_backward | bwd_init_win_bytes |
| act_data_pkt_fwd | fwd_act_data_pkts |
| min_seg_size_forward | fwd_seg_size_min |

Every other original name already equals the corrected canonical name. With this
map, all 76 original features are shared. Corrected-only columns (`protocol`,
`fwd_rst_flags`, `bwd_rst_flags`, `icmp_code`, `icmp_type`, `total_tcp_flow_time`)
are excluded by the intersection. Corrected non-feature columns: `id`, `flow_id`,
`src_ip`, `src_port`, `dst_ip`, `dst_port`, `timestamp`, `label`, `attempted_category`.

## Label mapping (both versions → CLASSES)

| class | original label | corrected label |
|---|---|---|
| benign | BENIGN | BENIGN |
| dos_hulk | DoS Hulk | DoS Hulk |
| dos_goldeneye | DoS GoldenEye | DoS GoldenEye |
| dos_slowloris | DoS slowloris | DoS Slowloris |
| dos_slowhttptest | DoS Slowhttptest | DoS Slowhttptest |
| ddos | DDoS | DDoS |
| portscan | PortScan | Portscan |
| ftp_patator | FTP-Patator | FTP-Patator |
| ssh_patator | SSH-Patator | SSH-Patator |
| bot | Bot | Botnet |
| web_bruteforce | Web Attack � Brute Force | Web Attack - Brute Force |
| web_xss | Web Attack � XSS | Web Attack - XSS |
| web_sqli | Web Attack � Sql Injection | Web Attack - SQL Injection |
| infiltration | Infiltration | Infiltration |
| heartbleed | Heartbleed | Heartbleed |
| portscan (merged, see note) | — | Infiltration - Portscan |

Merged: 88,460 rows across the two labels share identical feature vectors (single-probe scan flows); scanner identity is not a flow feature.

`… - Attempted` labels (corrected only) are handled by `is_attempted`.

## corrected

### Source URL

https://intrusion-detection.distrinet-research.be/CNS2022/Datasets/CICIDS2017_improved.zip
(328 MB zip, last modified 2023-04-27; downloaded 2026-11-12). The release is
Liu, Engelen, Lynar, Essam & Joosen, "Error Prevalence in NIDS datasets: A Case
Study on CIC-IDS-2017 and CSE-CIC-IDS-2018", IEEE CNS 2022. It supersedes
Engelen et al. (WTMC 2021), whose landing page points to this release.

Authors' guidance (Dataset_Download page): "Attempted" flows must never be a
separate ML label; "when in doubt" relabel them Benign (rows where
`Attempted Category` != -1).

### Files

`monday.csv` (371,624 rows), `tuesday.csv` (322,078), `wednesday.csv` (496,641),
`thursday.csv` (362,076), `friday.csv` (547,557). 91 columns each, ~1.15 GB total.

### Total rows

2,099,976. That is ~0.73M fewer than the original's ~2.83M, because the fixed
CICFlowMeter merges flows the original split.

### Header row (repr)

```
'id', 'Flow ID', 'Src IP', 'Src Port', 'Dst IP', 'Dst Port', 'Protocol', 'Timestamp',
'Flow Duration', 'Total Fwd Packet', 'Total Bwd packets', 'Total Length of Fwd Packet',
'Total Length of Bwd Packet', 'Fwd Packet Length Max', 'Fwd Packet Length Min',
'Fwd Packet Length Mean', 'Fwd Packet Length Std', 'Bwd Packet Length Max',
'Bwd Packet Length Min', 'Bwd Packet Length Mean', 'Bwd Packet Length Std',
'Flow Bytes/s', 'Flow Packets/s', 'Flow IAT Mean', 'Flow IAT Std', 'Flow IAT Max',
'Flow IAT Min', 'Fwd IAT Total', 'Fwd IAT Mean', 'Fwd IAT Std', 'Fwd IAT Max',
'Fwd IAT Min', 'Bwd IAT Total', 'Bwd IAT Mean', 'Bwd IAT Std', 'Bwd IAT Max',
'Bwd IAT Min', 'Fwd PSH Flags', 'Bwd PSH Flags', 'Fwd URG Flags', 'Bwd URG Flags',
'Fwd RST Flags', 'Bwd RST Flags', 'Fwd Header Length', 'Bwd Header Length',
'Fwd Packets/s', 'Bwd Packets/s', 'Packet Length Min', 'Packet Length Max',
'Packet Length Mean', 'Packet Length Std', 'Packet Length Variance', 'FIN Flag Count',
'SYN Flag Count', 'RST Flag Count', 'PSH Flag Count', 'ACK Flag Count',
'URG Flag Count', 'CWR Flag Count', 'ECE Flag Count', 'Down/Up Ratio',
'Average Packet Size', 'Fwd Segment Size Avg', 'Bwd Segment Size Avg',
'Fwd Bytes/Bulk Avg', 'Fwd Packet/Bulk Avg', 'Fwd Bulk Rate Avg',
'Bwd Bytes/Bulk Avg', 'Bwd Packet/Bulk Avg', 'Bwd Bulk Rate Avg',
'Subflow Fwd Packets', 'Subflow Fwd Bytes', 'Subflow Bwd Packets',
'Subflow Bwd Bytes', 'FWD Init Win Bytes', 'Bwd Init Win Bytes',
'Fwd Act Data Pkts', 'Fwd Seg Size Min', 'Active Mean', 'Active Std', 'Active Max',
'Active Min', 'Idle Mean', 'Idle Std', 'Idle Max', 'Idle Min', 'ICMP Code',
'ICMP Type', 'Total TCP Flow Time', 'Label', 'Attempted Category'
```

No leading spaces and no duplicated column. Several names differ from the
original (e.g. `Total Fwd Packet`, `Fwd Segment Size Avg`, `FWD Init Win Bytes`),
so aliases are needed once the original header is known. Columns that only this
version has (`Fwd/Bwd RST Flags`, `ICMP Code/Type`, `Total TCP Flow Time`,
probably `Protocol`) drop out at the feature intersection.

### Labels with counts

| Label | Count |
|---|---|
| BENIGN | 1,582,566 |
| Portscan | 159,066 |
| DoS Hulk | 158,468 |
| DDoS | 95,144 |
| Infiltration - Portscan | 71,767 |
| DoS GoldenEye | 7,567 |
| Botnet - Attempted | 4,067 |
| FTP-Patator | 3,972 |
| DoS Slowloris | 3,859 |
| DoS Slowhttptest - Attempted | 3,368 |
| SSH-Patator | 2,961 |
| DoS Slowloris - Attempted | 1,847 |
| DoS Slowhttptest | 1,740 |
| Web Attack - Brute Force - Attempted | 1,292 |
| Botnet | 736 |
| Web Attack - XSS - Attempted | 655 |
| DoS Hulk - Attempted | 581 |
| DoS GoldenEye - Attempted | 80 |
| Web Attack - Brute Force | 73 |
| Infiltration - Attempted | 45 |
| Infiltration | 36 |
| SSH-Patator - Attempted | 27 |
| Web Attack - XSS | 18 |
| Web Attack - SQL Injection | 13 |
| FTP-Patator - Attempted | 12 |
| Heartbleed | 11 |
| Web Attack - SQL Injection - Attempted | 5 |

Attempted total: 11,979 rows. Label spellings differ from the original:
`Portscan`, `Botnet`, `DoS Slowloris`, `Web Attack - …`, `SQL Injection`.
`Infiltration - Portscan` (71,767) has no counterpart in the original; it is
the port scan launched from the infected Vista host.

### Identifier columns present

`id` (row index), `Flow ID`, `Src IP`, `Src Port`, `Dst IP`, `Dst Port`, `Timestamp`.
**`Attempted Category` is label metadata and must never be a feature**: it
leaks the label directly.

### Encoding

UTF-8 (reads with pandas defaults, no decode errors).

## Prepare results (2026-11-12)

All three variants were prepared from the raw CSVs with `scripts/prepare.py` (corrected
was regenerated because label handling changed after its first prepare). Wall times are
for prepare + both splits on the development laptop.

Duplicates are now detected in the shared 76-feature model space for every variant
(the six corrected-only columns and dst_port are ignored when comparing rows), so
corrected rows that differ only in those columns are collapsed; the parquet still
stores all feature columns.

Raw totals match the figures above exactly: original 2,830,743 rows (published ~2.83M),
corrected 2,099,976 rows. No unexpected labels (all 15 classes present; every label
mapped). Conflicting-duplicate rows dropped: 82,458 of 2,827,876 (2.9%) for original,
2,731 of 2,087,992 (0.13%) for corrected and 2,731 of 2,099,971 (0.13%) for
corrected_attempted_benign, all below the 5% alarm threshold.

| Step (rows out) | original | corrected | corrected_attempted_benign |
|---|---|---|---|
| after load | 2,830,743 | 2,099,976 | 2,099,976 |
| non_finite (NaN/inf) | 2,827,876 | 2,099,971 | 2,099,971 |
| attempted | 2,827,876 (none) | 2,087,992 (11,979 dropped) | 2,099,971 (11,979 relabelled benign) |
| conflicting_duplicates | 2,745,418 | 2,085,261 | 2,097,240 |
| exact_duplicates (final) | 2,232,624 | 1,705,006 | 1,714,083 |
| conflicting feature vectors | 270 | 15 | 15 |
| features | 76 | 82 | 82 |
| wall time | 100 s | 85 s | 82 s |

Final class counts:

| class | original | corrected | corrected_attempted_benign |
|---|---|---|---|
| benign | 1,896,402 | 1,423,130 | 1,432,207 |
| dos_hulk | 172,712 | 158,468 | 158,468 |
| ddos | 128,011 | 95,144 | 95,144 |
| portscan | 1,850 | 7,694 | 7,694 |
| dos_goldeneye | 10,286 | 7,567 | 7,567 |
| ftp_patator | 5,931 | 3,972 | 3,972 |
| dos_slowloris | 5,383 | 3,454 | 3,454 |
| dos_slowhttptest | 5,228 | 1,729 | 1,729 |
| ssh_patator | 3,219 | 2,961 | 2,961 |
| web_bruteforce | 1,470 | 73 | 73 |
| bot | 1,412 | 736 | 736 |
| web_xss | 652 | 18 | 18 |
| infiltration | 36 | 36 | 36 |
| web_sqli | 21 | 13 | 13 |
| heartbleed | 11 | 11 | 11 |

Observations:
- The feature count is 76 (original) vs 82 (corrected); the experiments use the 76 shared
  features for every variant.
- Exact-duplicate collapsing removes 18-20% of rows in every variant. It hits original
  PortScan hardest (158,930 raw to 1,850 final: single-probe scan flows are identical
  vectors) and original web attacks (Brute Force 1,507 to 1,470).
- Corrected web attacks shrink to 73 / 18 / 13 rows (Brute Force / XSS / SQLi): most of the
  original "web attack" rows were relabelled benign or Attempted by the authors. These
  classes are too small for reliable per-class metrics; expect high variance there.
- Splits (main train/val/test): original 1,562,836 / 334,894 / 334,894; corrected
  1,193,504 / 255,751 / 255,751; corrected_attempted_benign 1,199,857 / 257,113 / 257,113.

## Training results: notes (2026-11-12)

Full run: 63 runs, 0 failures, 38,596 s (10.7 h) on CPU. Tables, figures and
`results/REPORT.md` are committed; per-run models and predictions in `results/runs/` are not.

Cross-evaluation MLP collapse (binary PR-AUC 0.10 on the corrected test set, below the 0.165
attack-prevalence baseline, while trees keep 0.98+). Checked, not a bug:
- Reloading the saved original MLP reproduces its stored test scores exactly (max abs diff 0).
- The model scores corrected attacks *lower* than corrected benign flows (median score
  4e-35 vs 1e-9): its ranking is inverted, not merely noisy.
- Several shared features are defined differently by the corrected extractor. Benign-flow
  median shift in signed-log space, in units of the original's std: `fwd_seg_size_min` 3.2,
  `subflow_fwd_packets` 1.3, `fwd_header_length` 1.25, `subflow_bwd_packets` 1.2,
  `bwd_packet_length_min` 1.0.
- Trees only compare features against split thresholds, so a shift that keeps rows on the same
  side of a split is harmless; the MLP is a smooth function of every feature and extrapolates.
  This is the feature-definition shift the corrected release was built to fix.
