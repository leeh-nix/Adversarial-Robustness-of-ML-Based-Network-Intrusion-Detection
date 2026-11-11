# Data notes
Facts about the raw CSVs; input to the cleaning and preprocessing tasks.

## original

### Source URL

(filled after download)

### Files

(filled after download)

### Total rows

(filled after download)

### Header row (repr)

(filled after download)

### Labels with counts

(filled after download)

### Identifier columns present

(filled after download)

### Encoding

(filled after download)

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
