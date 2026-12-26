# Stage 2 — E3a/E3b, equal allocation, channel-weighted агрегация

## s2_e3a_equal

| K | agent mean | channel-weighted | calibrated | sqrt |
|---:|---:|---:|---:|---:|
| 1 | 0.1227 | 0.1227 | 0.1227 | 0.1227 |
| 2 | 0.0886 | 0.1148 | 0.1172 | 0.1074 |
| 3 | 0.0933 | 0.1367 | 0.1367 | 0.1264 |
| 4 | 0.0920 | 0.1422 | 0.1460 | 0.1225 |
| 5 | 0.0744 | 0.1067 | 0.1142 | 0.0904 |
| 6 | 0.0575 | 0.0824 | 0.0919 | 0.0684 |
| 7 | 0.0577 | 0.0666 | 0.0719 | 0.0605 |
| 8 | 0.0477 | 0.0477 | 0.0502 | 0.0477 |
- **agent_mean**: K*=1, Q=0.1227; val-K*=1
- **channel_weighted**: K*=4, Q=0.1422; val-K*=4
- **channel_weighted_calibrated**: K*=4, Q=0.1460; val-K*=4
- **sqrt_channel**: K*=3, Q=0.1264; val-K*=1
- paired_weighted_minus_mean_k4: Δ=+0.0503, CI [+0.0370; +0.0667], p=0.0020
- paired_calibrated_minus_mean_k4: Δ=+0.0541, CI [+0.0391; +0.0720], p=0.0020

## s2_e3b_equal

| K | agent mean | channel-weighted | calibrated | sqrt |
|---:|---:|---:|---:|---:|
| 1 | 0.1128 | 0.1128 | 0.1128 | 0.1128 |
| 2 | 0.0920 | 0.1144 | 0.1170 | 0.1127 |
| 3 | 0.1042 | 0.1208 | 0.1226 | 0.1180 |
| 4 | 0.1100 | 0.1347 | 0.1365 | 0.1286 |
| 5 | 0.0698 | 0.1013 | 0.1093 | 0.0851 |
| 6 | 0.0587 | 0.0787 | 0.0869 | 0.0671 |
| 7 | 0.0565 | 0.0675 | 0.0724 | 0.0613 |
| 8 | 0.0487 | 0.0487 | 0.0487 | 0.0487 |
- **agent_mean**: K*=1, Q=0.1128; val-K*=4
- **channel_weighted**: K*=4, Q=0.1347; val-K*=4
- **channel_weighted_calibrated**: K*=4, Q=0.1365; val-K*=4
- **sqrt_channel**: K*=4, Q=0.1286; val-K*=4
- paired_weighted_minus_mean_k4: Δ=+0.0247, CI [+0.0151; +0.0348], p=0.0039
- paired_calibrated_minus_mean_k4: Δ=+0.0265, CI [+0.0147; +0.0400], p=0.0039

