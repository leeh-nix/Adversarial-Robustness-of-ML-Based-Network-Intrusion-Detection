| variant | step | rows_in | rows_out | attempted_count | attempted_mode | conflicting_vectors | feature_count | final_class_counts |
|---|---|---|---|---|---|---|---|---|
| original | non_finite | 2830743 | 2827876 |  |  |  |  |  |
| original | attempted | 2827876 | 2827876 |  |  |  |  |  |
| original | conflicting_duplicates | 2827876 | 2745418 |  |  |  |  |  |
| original | exact_duplicates | 2745418 | 2232624 |  |  |  |  |  |
| original | (summary) | 2830743 | 2232624 | 0.0 | drop | 270.0 | 76.0 | benign=1896402; dos_hulk=172712; ddos=128011; dos_goldeneye=10286; ftp_patator=5931; dos_slowloris=5383; dos_slowhttptest=5228; ssh_patator=3219; portscan=1850; web_bruteforce=1470; bot=1412; web_xss=652; infiltration=36; web_sqli=21; heartbleed=11 |
| corrected | non_finite | 2099976 | 2099971 |  |  |  |  |  |
| corrected | attempted | 2099971 | 2087992 |  |  |  |  |  |
| corrected | conflicting_duplicates | 2087992 | 2085261 |  |  |  |  |  |
| corrected | exact_duplicates | 2085261 | 1705006 |  |  |  |  |  |
| corrected | (summary) | 2099976 | 1705006 | 11979.0 | drop | 15.0 | 82.0 | benign=1423130; dos_hulk=158468; ddos=95144; portscan=7694; dos_goldeneye=7567; ftp_patator=3972; dos_slowloris=3454; ssh_patator=2961; dos_slowhttptest=1729; bot=736; web_bruteforce=73; infiltration=36; web_xss=18; web_sqli=13; heartbleed=11 |
| corrected_attempted_benign | non_finite | 2099976 | 2099971 |  |  |  |  |  |
| corrected_attempted_benign | attempted_relabelled | 2099971 | 2099971 |  |  |  |  |  |
| corrected_attempted_benign | conflicting_duplicates | 2099971 | 2097240 |  |  |  |  |  |
| corrected_attempted_benign | exact_duplicates | 2097240 | 1714083 |  |  |  |  |  |
| corrected_attempted_benign | (summary) | 2099976 | 1714083 | 11979.0 | benign | 15.0 | 82.0 | benign=1432207; dos_hulk=158468; ddos=95144; portscan=7694; dos_goldeneye=7567; ftp_patator=3972; dos_slowloris=3454; ssh_patator=2961; dos_slowhttptest=1729; bot=736; web_bruteforce=73; infiltration=36; web_xss=18; web_sqli=13; heartbleed=11 |
