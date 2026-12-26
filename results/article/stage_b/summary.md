# Stage B: Q4 (агрегация), Q6 (типы аномалий), Q8 (validation-выбор)

> Офлайн-анализ сохранённых score Stage A; новых обучений нет.

## Q4 — взвешенная по числу каналов агрегация

### r3_e3a_prop (proportional allocation)

| K | mean | channel-weighted | sqrt-weighted | channel-weighted calibrated |
|---:|---:|---:|---:|---:|
| 1 | 0.1227 | 0.1227 | 0.1227 | 0.1227 |
| 2 | 0.0896 | 0.1078 | 0.1073 | 0.1097 |
| 3 | 0.0936 | 0.1236 | 0.1185 | 0.1282 |
| 4 | 0.0886 | 0.1365 | 0.1181 | 0.1398 |
| 5 | 0.0725 | 0.1031 | 0.0869 | 0.1112 |
| 6 | 0.0551 | 0.0818 | 0.0653 | 0.0906 |
| 7 | 0.0542 | 0.0655 | 0.0583 | 0.0715 |
| 8 | 0.0477 | 0.0477 | 0.0477 | 0.0502 |

- **agent_mean**: K* = 1, Q = 0.1227
- **channel_weighted**: K* = 4, Q = 0.1365
- **sqrt_channel**: K* = 1, Q = 0.1227
- **channel_weighted_calibrated**: K* = 4, Q = 0.1398

### r3_e3b_prop (proportional allocation)

| K | mean | channel-weighted | sqrt-weighted | channel-weighted calibrated |
|---:|---:|---:|---:|---:|
| 1 | 0.1128 | 0.1128 | 0.1128 | 0.1128 |
| 2 | 0.0921 | 0.1133 | 0.1130 | 0.1163 |
| 3 | 0.1058 | 0.1141 | 0.1166 | 0.1178 |
| 4 | 0.1173 | 0.1422 | 0.1339 | 0.1426 |
| 5 | 0.0737 | 0.1057 | 0.0900 | 0.1123 |
| 6 | 0.0601 | 0.0839 | 0.0703 | 0.0918 |
| 7 | 0.0557 | 0.0684 | 0.0609 | 0.0754 |
| 8 | 0.0487 | 0.0487 | 0.0487 | 0.0487 |

- **agent_mean**: K* = 4, Q = 0.1173
- **channel_weighted**: K* = 4, Q = 0.1422
- **sqrt_channel**: K* = 4, Q = 0.1339
- **channel_weighted_calibrated**: K* = 4, Q = 0.1426

### Equal allocation, K=Kc (R2 corr_clusters)

| Клетка | Kc | mean | channel-weighted | Δ | 95% CI | p | calibrated |
|---|---:|---:|---:|---:|---|---:|---:|
| r2_e3a_random | 4 | 0.0920 | 0.1422 | +0.0503 | [+0.0363; +0.0671] | 0.0020 | 0.1460 |
| r2_e3b_random | 4 | 0.1100 | 0.1347 | +0.0247 | [+0.0154; +0.0347] | 0.0039 | 0.1365 |
| r2_e1a_random | 2 | 0.1702 | 0.1702 | +0.0000 | [+0.0000; +0.0000] | 1.0000 | 0.1737 |
| r2_e1b_random | 4 | 0.1329 | 0.1329 | +0.0000 | [+0.0000; +0.0000] | 1.0000 | 0.1337 |
| r2_e1c_random | 8 | 0.1216 | 0.1216 | +0.0000 | [+0.0000; +0.0000] | 1.0000 | 0.1195 |

## Q6 — событийная метрика по типам аномалий

### r5_e1c_k16

Kc=8; строк=160.

| тип | mean: K* | Q(best) | Q(Kc) | channel-weighted: K* | Q(best) | Q(Kc) |
|---|---:|---:|---:|---:|---:|---:|
| point | 2 | 0.2230 | 0.0788 | 6 | 0.0808 | 0.0788 |
| contextual | 4 | 0.0354 | 0.0261 | 3 | 0.0286 | 0.0261 |
| collective | 8 | 0.1101 | 0.1101 | 8 | 0.1101 | 0.1101 |
| macro | 6 | 0.1074 | 0.0717 | 8 | 0.0717 | 0.0717 |

Событий на test-ряд (среднее/минимум):
- point: events 1.9 (min 1), positive points 1.9 (min 1)
- contextual: events 3.3 (min 2), positive points 35.6 (min 18)
- collective: events 4.3 (min 3), positive points 59.3 (min 45)

### r3_e3a_prop

Kc=4; строк=80.

| тип | mean: K* | Q(best) | Q(Kc) | channel-weighted: K* | Q(best) | Q(Kc) |
|---|---:|---:|---:|---:|---:|---:|
| point | 4 | 0.1643 | 0.1643 | 5 | 0.1704 | 0.1262 |
| contextual | 1 | 0.0359 | 0.0294 | 4 | 0.0461 | 0.0461 |
| collective | 1 | 0.1124 | 0.0622 | 1 | 0.1124 | 0.1045 |
| macro | 4 | 0.0853 | 0.0853 | 5 | 0.0927 | 0.0923 |

Событий на test-ряд (среднее/минимум):
- point: events 1.9 (min 1), positive points 1.9 (min 1)
- contextual: events 3.3 (min 2), positive points 35.6 (min 18)
- collective: events 4.3 (min 3), positive points 59.3 (min 45)

### r3_e3b_prop

Kc=4; строк=80.

| тип | mean: K* | Q(best) | Q(Kc) | channel-weighted: K* | Q(best) | Q(Kc) |
|---|---:|---:|---:|---:|---:|---:|
| point | 4 | 0.1383 | 0.1383 | 4 | 0.1189 | 0.1189 |
| contextual | 4 | 0.0378 | 0.0378 | 4 | 0.0404 | 0.0404 |
| collective | 1 | 0.1069 | 0.0871 | 4 | 0.1159 | 0.1159 |
| macro | 4 | 0.0878 | 0.0878 | 4 | 0.0917 | 0.0917 |

Событий на test-ряд (среднее/минимум):
- point: events 1.9 (min 1), positive points 1.9 (min 1)
- contextual: events 3.3 (min 2), positive points 35.6 (min 18)
- collective: events 4.3 (min 3), positive points 59.3 (min 45)

### r2_e1a_random

Kc=2; строк=10.

| тип | mean: K* | Q(best) | Q(Kc) | channel-weighted: K* | Q(best) | Q(Kc) |
|---|---:|---:|---:|---:|---:|---:|
| point | 2 | 0.1622 | 0.1622 | 2 | 0.1622 | 0.1622 |
| contextual | 2 | 0.0605 | 0.0605 | 2 | 0.0605 | 0.0605 |
| collective | 2 | 0.1291 | 0.1291 | 2 | 0.1291 | 0.1291 |
| macro | 2 | 0.1173 | 0.1173 | 2 | 0.1173 | 0.1173 |

Событий на test-ряд (среднее/минимум):
- point: events 1.9 (min 1), positive points 1.9 (min 1)
- contextual: events 3.3 (min 2), positive points 35.6 (min 18)
- collective: events 4.3 (min 3), positive points 59.3 (min 45)

### r2_e1b_random

Kc=4; строк=10.

| тип | mean: K* | Q(best) | Q(Kc) | channel-weighted: K* | Q(best) | Q(Kc) |
|---|---:|---:|---:|---:|---:|---:|
| point | 4 | 0.1439 | 0.1439 | 4 | 0.1439 | 0.1439 |
| contextual | 4 | 0.0483 | 0.0483 | 4 | 0.0483 | 0.0483 |
| collective | 4 | 0.0998 | 0.0998 | 4 | 0.0998 | 0.0998 |
| macro | 4 | 0.0973 | 0.0973 | 4 | 0.0973 | 0.0973 |

Событий на test-ряд (среднее/минимум):
- point: events 1.9 (min 1), positive points 1.9 (min 1)
- contextual: events 3.3 (min 2), positive points 35.6 (min 18)
- collective: events 4.3 (min 3), positive points 59.3 (min 45)

### r2_e1c_random

Kc=8; строк=10.

| тип | mean: K* | Q(best) | Q(Kc) | channel-weighted: K* | Q(best) | Q(Kc) |
|---|---:|---:|---:|---:|---:|---:|
| point | 8 | 0.0788 | 0.0788 | 8 | 0.0788 | 0.0788 |
| contextual | 8 | 0.0261 | 0.0261 | 8 | 0.0261 | 0.0261 |
| collective | 8 | 0.1101 | 0.1101 | 8 | 0.1101 | 0.1101 |
| macro | 8 | 0.0717 | 0.0717 | 8 | 0.0717 | 0.0717 |

Событий на test-ряд (среднее/минимум):
- point: events 1.9 (min 1), positive points 1.9 (min 1)
- contextual: events 3.3 (min 2), positive points 35.6 (min 18)
- collective: events 4.3 (min 3), positive points 59.3 (min 45)

### r2_e3a_random

Kc=4; строк=10.

| тип | mean: K* | Q(best) | Q(Kc) | channel-weighted: K* | Q(best) | Q(Kc) |
|---|---:|---:|---:|---:|---:|---:|
| point | 4 | 0.1661 | 0.1661 | 4 | 0.1189 | 0.1189 |
| contextual | 4 | 0.0289 | 0.0289 | 4 | 0.0481 | 0.0481 |
| collective | 4 | 0.0660 | 0.0660 | 4 | 0.1111 | 0.1111 |
| macro | 4 | 0.0870 | 0.0870 | 4 | 0.0927 | 0.0927 |

Событий на test-ряд (среднее/минимум):
- point: events 1.9 (min 1), positive points 1.9 (min 1)
- contextual: events 3.3 (min 2), positive points 35.6 (min 18)
- collective: events 4.3 (min 3), positive points 59.3 (min 45)

### r2_e3b_random

Kc=4; строк=10.

| тип | mean: K* | Q(best) | Q(Kc) | channel-weighted: K* | Q(best) | Q(Kc) |
|---|---:|---:|---:|---:|---:|---:|
| point | 4 | 0.1383 | 0.1383 | 4 | 0.0729 | 0.0729 |
| contextual | 4 | 0.0346 | 0.0346 | 4 | 0.0399 | 0.0399 |
| collective | 4 | 0.0828 | 0.0828 | 4 | 0.1076 | 0.1076 |
| macro | 4 | 0.0852 | 0.0852 | 4 | 0.0735 | 0.0735 |

Событий на test-ряд (среднее/минимум):
- point: events 1.9 (min 1), positive points 1.9 (min 1)
- contextual: events 3.3 (min 2), positive points 35.6 (min 18)
- collective: events 4.3 (min 3), positive points 59.3 (min 45)

## Q8 — выбор K по validation (ретроспектива на основных 560 строках)

| Клетка | Kc | test-best K | val-best K | val-argmax all: test | 1-vs-Kc: test | always Kc | always monolith | oracle per seed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| e1a_kc2 | 2 | 2 | 2 | 0.1685 | 0.1685 | 0.1702 | 0.1159 | 0.1702 |
| e1b_kc4 | 4 | 4 | 4 | 0.1179 | 0.1219 | 0.1329 | 0.0872 | 0.1401 |
| e1c_kc8 | 8 | 8 | 6 | 0.1033 | 0.1216 | 0.1216 | 0.0692 | 0.1244 |
| e2a_b100k | 4 | 4 | 4 | 0.1258 | 0.1335 | 0.1363 | 0.0939 | 0.1396 |
| e2b_b400k | 4 | 4 | 4 | 0.1230 | 0.1265 | 0.1308 | 0.0976 | 0.1344 |
| e3a_unequal | 4 | 1 | 1 | 0.1056 | 0.1105 | 0.0920 | 0.1227 | 0.1267 |
| e3b_unequal | 4 | 1 | 4 | 0.1176 | 0.1144 | 0.1100 | 0.1128 | 0.1358 |
