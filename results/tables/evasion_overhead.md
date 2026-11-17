The `sample` column names the flows each row uses.

| model | cls | method | sample | budget | n_success | median_add_bytes | median_add_time_us | median_add_packets | share_padding | share_delay | share_extra_packets |
|---|---|---|---|---|---|---|---|---|---|---|---|
| XGBoost | ddos | search | search | 2 | 2 | 426 | 18,533,633 | 12.5 | 1 | 1 | 1 |
| XGBoost | portscan | transfer | full | 0.1 | 3 | 0 | 899,882 | 0 | 0.3333 | 1 | 0 |
| XGBoost | portscan | transfer | full | 0.5 | 13 | 222 | 190,449 | 1 | 0.4615 | 1 | 0.6923 |
| XGBoost | portscan | transfer | full | 2 | 48 | 639 | 28,871 | 3 | 0.5 | 0.9583 | 0.7917 |
| XGBoost | portscan | search | search | 0.1 | 2 | 1 | 34,836 | 1 | 0 | 1 | 1 |
| XGBoost | portscan | search | search | 0.5 | 15 | 275 | 351,869 | 1 | 0.5333 | 1 | 0.9333 |
| XGBoost | portscan | search | search | 2 | 51 | 512 | 1,209,772 | 3 | 0.5098 | 1 | 1 |
| XGBoost | ftp_patator | transfer | full | 0.1 | 2 | 22 | 330,342 | 0 | 0.5 | 1 | 0 |
| XGBoost | ftp_patator | transfer | full | 0.5 | 3 | 12 | 1,651,728 | 0 | 0.6667 | 1 | 0 |
| XGBoost | ftp_patator | transfer | full | 2 | 4 | 896 | 6,606,912 | 0 | 1 | 1 | 0 |
| XGBoost | ftp_patator | search | search | 0.1 | 3 | 38 | 212,370 | 0 | 1 | 1 | 0 |
| XGBoost | ftp_patator | search | search | 0.5 | 3 | 224 | 1,092,278 | 1 | 1 | 1 | 1 |
| XGBoost | ftp_patator | search | search | 2 | 3 | 896 | 5,406,959 | 2 | 1 | 1 | 1 |
| XGBoost | ssh_patator | search | search | 2 | 1 | 937 | 26,390,497 | 37 | 1 | 1 | 1 |
| XGBoost | bot | transfer | full | 2 | 14 | 768 | 352,997 | 0 | 1 | 1 | 0.3571 |
| XGBoost | bot | search | search | 0.5 | 9 | 133 | 108,675 | 0 | 1 | 1 | 0 |
| XGBoost | bot | search | search | 2 | 133 | 299 | 175,756 | 2 | 1 | 1 | 0.9624 |
| XGBoost | all | transfer | full | 0.1 | 5 | 0 | 600,285 | 0 | 0.4 | 1 | 0 |
| XGBoost | all | transfer | full | 0.5 | 16 | 143 | 953,839 | 1 | 0.5 | 1 | 0.5625 |
| XGBoost | all | transfer | full | 2 | 66 | 639 | 345,151 | 2.5 | 0.6364 | 0.9697 | 0.6515 |
| XGBoost | all | search | search | 0.1 | 5 | 24 | 122,232 | 0 | 0.6 | 1 | 0.4 |
| XGBoost | all | search | search | 0.5 | 27 | 166 | 152,055 | 1 | 0.7407 | 1 | 0.6296 |
| XGBoost | all | search | search | 2 | 190 | 314.5 | 205,959 | 2 | 0.8684 | 1 | 0.9737 |
| Random Forest | dos_goldeneye | transfer | full | 0.1 | 2 | 68 | 1,146,950 | 0 | 1 | 1 | 0 |
| Random Forest | dos_goldeneye | transfer | full | 0.5 | 1 | 344 | 5,734,770 | 0 | 1 | 1 | 0 |
| Random Forest | bot | transfer | full | 0.5 | 3 | 192 | 141,185 | 0 | 1 | 1 | 0 |
| Random Forest | bot | transfer | full | 2 | 32 | 768 | 414,845 | 0 | 1 | 1 | 0.1562 |
| Random Forest | bot | search | search | 0.5 | 11 | 192 | 141,185 | 0 | 1 | 0.9091 | 0.4545 |
| Random Forest | bot | search | search | 2 | 36 | 384.5 | 379,300 | 1 | 0.8611 | 1 | 0.9722 |
| Random Forest | all | transfer | full | 0.1 | 2 | 68 | 1,146,950 | 0 | 1 | 1 | 0 |
| Random Forest | all | transfer | full | 0.5 | 4 | 192 | 141,995 | 0 | 1 | 1 | 0 |
| Random Forest | all | transfer | full | 2 | 32 | 768 | 414,845 | 0 | 1 | 1 | 0.1562 |
| Random Forest | all | search | search | 0.5 | 11 | 192 | 141,185 | 0 | 1 | 0.9091 | 0.4545 |
| Random Forest | all | search | search | 2 | 36 | 384.5 | 379,300 | 1 | 0.8611 | 1 | 0.9722 |
| MLP | dos_hulk | pgd | full | 0.5 | 68 | 288 | 184,359 | 2 | 1 | 1 | 0.8824 |
| MLP | dos_hulk | pgd | full | 2 | 2590 | 896 | 319,932 | 6 | 0.9992 | 0.7622 | 0.9046 |
| MLP | dos_hulk | search | search | 0.5 | 31 | 288 | 94,499 | 2 | 1 | 0.9032 | 1 |
| MLP | dos_hulk | search | search | 2 | 854 | 1,024 | 322,063 | 12 | 1 | 0.692 | 0.952 |
| MLP | dos_goldeneye | pgd | full | 0.1 | 16 | 63 | 913,202 | 0 | 0.9375 | 1 | 0 |
| MLP | dos_goldeneye | pgd | full | 0.5 | 78 | 253.5 | 4,969,337 | 1 | 0.9615 | 0.9103 | 0.6026 |
| MLP | dos_goldeneye | pgd | full | 2 | 1280 | 987 | 22,860,816 | 14 | 0.9961 | 0.1648 | 0.932 |
| MLP | dos_goldeneye | search | search | 0.1 | 7 | 64 | 1,246,536 | 0 | 0.8571 | 1 | 0 |
| MLP | dos_goldeneye | search | search | 0.5 | 25 | 248 | 4,393,620 | 1 | 0.96 | 0.96 | 0.56 |
| MLP | dos_goldeneye | search | search | 2 | 426 | 946.5 | 22,893,930 | 14 | 0.9953 | 0.1056 | 0.9671 |
| MLP | dos_slowloris | pgd | full | 2 | 50 | 128 | 2,000 | 2 | 0.04 | 0 | 1 |
| MLP | dos_slowloris | search | search | 2 | 42 | 128 | 2,000 | 2 | 0.02381 | 0.09524 | 1 |
| MLP | dos_slowhttptest | pgd | full | 0.1 | 2 | 26 | 9,999,459 | 0 | 0.5 | 1 | 0 |
| MLP | dos_slowhttptest | pgd | full | 0.5 | 2 | 268 | 9,999,459 | 0 | 1 | 1 | 0 |
| MLP | dos_slowhttptest | pgd | full | 2 | 21 | 2 | 2,000 | 2 | 0.1429 | 0.1429 | 0.8571 |
| MLP | dos_slowhttptest | search | search | 0.1 | 2 | 26 | 9,999,459 | 0 | 0.5 | 1 | 0 |
| MLP | dos_slowhttptest | search | search | 0.5 | 2 | 268 | 9,999,459 | 0 | 1 | 1 | 0 |
| MLP | dos_slowhttptest | search | search | 2 | 21 | 2 | 2,000 | 2 | 0.1429 | 0.1429 | 0.8571 |
| MLP | ddos | pgd | full | 0.5 | 111 | 287 | 1,630,748 | 2 | 1 | 0.7748 | 0.8739 |
| MLP | ddos | pgd | full | 2 | 2661 | 1,024 | 12,292,092 | 12 | 0.9996 | 0.3157 | 0.9369 |
| MLP | ddos | search | search | 0.5 | 61 | 288 | 1,804,258 | 3 | 1 | 0.6393 | 0.9344 |
| MLP | ddos | search | search | 2 | 874 | 1,024 | 13,113,634 | 14 | 1 | 0.1773 | 0.9588 |
| MLP | portscan | pgd | full | 0.1 | 66 | 64 | 38,088 | 1 | 0.4697 | 1 | 0.5303 |
| MLP | portscan | pgd | full | 0.5 | 1617 | 64 | 493 | 1 | 0.04205 | 0.9957 | 0.9623 |
| MLP | portscan | pgd | full | 2 | 2609 | 213 | 1,648 | 1 | 0.08241 | 0.8996 | 0.9601 |
| MLP | portscan | search | search | 0.1 | 9 | 64 | 324,506 | 0 | 0.7778 | 1 | 0.2222 |
| MLP | portscan | search | search | 0.5 | 517 | 64 | 500 | 1 | 0.03868 | 0.9942 | 0.9691 |
| MLP | portscan | search | search | 2 | 804 | 256 | 2,000 | 1 | 0.08706 | 0.8706 | 0.9639 |
| MLP | ftp_patator | pgd | full | 0.1 | 1 | 44 | 330,342 | 0 | 1 | 1 | 0 |
| MLP | ftp_patator | pgd | full | 0.5 | 1783 | 292 | 3,873,073 | 1 | 0.004487 | 1 | 0.9989 |
| MLP | ftp_patator | pgd | full | 2 | 1788 | 1,319 | 8,462,381 | 3 | 0.769 | 0.9944 | 0.9843 |
| MLP | ftp_patator | search | search | 0.1 | 1 | 44 | 330,342 | 0 | 1 | 1 | 0 |
| MLP | ftp_patator | search | search | 0.5 | 900 | 352 | 4,526,813 | 1 | 0.003333 | 1 | 0.9967 |
| MLP | ftp_patator | search | search | 2 | 900 | 1,408 | 18,103,341 | 1 | 0.3578 | 1 | 0.9944 |
| MLP | ssh_patator | pgd | full | 0.1 | 3 | 171 | 1,524,617 | 0 | 1 | 1 | 0 |
| MLP | ssh_patator | pgd | full | 0.5 | 13 | 1,008 | 6,743,772 | 0 | 1 | 1 | 0 |
| MLP | ssh_patator | pgd | full | 2 | 1221 | 4,016 | 24,179,980 | 0 | 0.9885 | 0.9861 | 0.01392 |
| MLP | ssh_patator | search | search | 0.1 | 3 | 209 | 1,524,617 | 0 | 1 | 1 | 0 |
| MLP | ssh_patator | search | search | 0.5 | 14 | 1,046 | 6,725,132 | 0 | 0.9286 | 0.9286 | 0.1429 |
| MLP | ssh_patator | search | search | 2 | 845 | 4,016 | 24,034,479 | 0 | 0.9834 | 0.9811 | 0.02012 |
| MLP | bot | pgd | full | 0.1 | 5 | 38 | 24,790 | 0 | 1 | 1 | 0 |
| MLP | bot | pgd | full | 0.5 | 130 | 160 | 39,610 | 0 | 0.9923 | 1 | 0.05385 |
| MLP | bot | pgd | full | 2 | 326 | 640 | 146,990 | 0 | 0.9632 | 0.9479 | 0.4018 |
| MLP | bot | search | search | 0.1 | 5 | 38 | 24,790 | 0 | 1 | 1 | 0 |
| MLP | bot | search | search | 0.5 | 271 | 160 | 38,600 | 0 | 0.9852 | 0.9926 | 0.02214 |
| MLP | bot | search | search | 2 | 326 | 640 | 150,152 | 0 | 0.9601 | 0.9632 | 0.06135 |
| MLP | all | pgd | full | 0.1 | 93 | 64 | 364,785 | 0 | 0.6022 | 1 | 0.3763 |
| MLP | all | pgd | full | 0.5 | 3802 | 234 | 2,503,890 | 1 | 0.1247 | 0.9897 | 0.9332 |
| MLP | all | pgd | full | 2 | 12546 | 1,024 | 5,957,366 | 4 | 0.7683 | 0.6907 | 0.8377 |
| MLP | all | search | search | 0.1 | 27 | 64 | 500,778 | 0 | 0.8519 | 1 | 0.07407 |
| MLP | all | search | search | 0.5 | 1821 | 352 | 3,996,074 | 1 | 0.2312 | 0.9824 | 0.8281 |
| MLP | all | search | search | 2 | 5092 | 1,024 | 13,284,260 | 1 | 0.7251 | 0.6954 | 0.7522 |
