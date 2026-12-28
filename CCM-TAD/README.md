# CCM-TAD: адаптация ближайшего конкурента

Рабочая папка для сравнения с **CCM-TAD** (Cluster-Aware Causal Mixer for Time
Series Anomaly Detection, Murad & Yilmaz, ICML 2026, arXiv:2506.00188).

Здесь проверяются два уровня:

1. **Уровень 1 — качество.** КГАВБ при \(K=K_c\) против CCM-TAD при числе
   кластеров \(M=K_c\) на клетках E1a/E1b/E1c (10 зёрен, те же разбиения,
   те же метрики, порог только по validation, бюджет параметров ~230k).
   Основная метрика — `range_auprc` (`evaluation.metrics.range_pr_auc`):
   PR-AUC без existence-терма (точечные доли; 200 квантилей порога); это не событийное сопоставление по IoU.
2. **Уровень 2 — следует ли оптимум за структурой.** Для CCM-TAD число
   кластеров \(M\) перебирается от 1 до 8 при фиксированном суммарном бюджете
   параметров; проверяется, совпадает ли \(M^*=\arg\max_M Q(M)\) с \(K_c=2,4,8\).

## Источник архитектуры

`ccm_tad/model.py` и `ccm_tad/clustering.py` — адаптация официального кода
<https://github.com/Secure-and-Intelligent-Systems-Lab/CCM-TAD>
(MIT, файлы `models/CCM_TAD.py`, `models/CausalLinearLayer.py`,
`utils/feature_clustering.py`; текст лицензии и уведомление сохранены в
`CCM-TAD/LICENSE`). Архитектура и корреляционная кластеризация
сохранены; удалены только зависимости от их загрузчика данных и бенчмарка.
В кластеризации используется стандартное нормированное спектральное вложение
(первые M собственных векторов лапласиана, включая тривиальный). Официальный
код берёт M векторов после пропуска первого; на нашей блочно-разреженной
матрице это подхватывает лишний внутриблочный вектор и дробит истинный блок,
поэтому такой вариант ослабил бы конкурента. Это единственное осознанное
отличие в компоненте кластеризации.

## Отличия протокола (сознательные)

- Окно длины 50, как в нашей работе; CCM-TAD восстанавливает последнюю точку
  окна (`seq_len=50`, `pred_len=1`, причинный режим `causal`).
- Обучение без учителя на `train`, порог по `validation`, оценка на `test`;
  метрики — `evaluation.metrics` (основная: `range_auprc`).
- Оптимизатор и бюджет обучения выровнены с КГАВБ: Adam, lr=1e-3, 50 эпох,
  batch_size=64, MSE. Число параметров удерживается около 230 000 подбором
  `d_model` (num_mix=1, tfactor=1, dfactor=1) для каждого M и зерна.
- Основное сравнение использует сырой квадрат ошибки восстановления как
  аномальный балл. Дополнительно проверена validation-only версия
  последовательной оценки (см. раздел Q7): выбор параметров в официальном коде
  опирается на метки теста, поэтому его результат не используется как честное
  сравнение; наш протокол выбирает порог и параметры только по validation.

## Запуск

Из корня репозитория (после создания `venv` в корне):

```powershell
cd CCM-TAD
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
$env:OMP_NUM_THREADS = "1"
$env:PYTHONPATH = "$PWD\..;$PWD"
..\venv\Scripts\python.exe -m ccm_tad.experiment `
  --cell e1b_kc4 --clusters 1-8 --seeds 0-9 `
  --output results/e1b_kc4/metrics.json
```

Анализ после сбора результатов:

```powershell
$env:PYTHONPATH = "$PWD\..;$PWD"
..\venv\Scripts\python.exe -m ccm_tad.analyze `
  --input results/metrics_all.json `
  --output results/analysis.json --markdown results/analysis.md
```

## Stage A / R5-R3-R2

Новые конфигурации лежат в `../configs/experiments/`:
- `r5_e1c_k16.yaml` — E1c K=1..16;
- `r3_e3a_prop.yaml`, `r3_e3b_prop.yaml` — proportional-бюджет;
- `r2_*_random.yaml` — size-preserving random (`n_random_draws: 5`, `include_oracle: true`).

Запуск на GPU (или через Kaggle-ядра `article-r5-*`, `article-r3-*`, `article-r2-*`):
```powershell
cd CCM-TAD
$env:PYTHONPATH = "$PWD\..;$PWD"
..\venv\Scripts\python.exe -m experiments.h10.run_h10 `
  --config ..\configs\experiments\r5_e1c_k16.yaml `
  --output results/stage_a/r5_e1c_k16/metrics.json `
  --scores-dir results/stage_a/r5_e1c_k16/scores
```

## R7: task-matched full-window CCM-TAD

```powershell
cd CCM-TAD
$env:PYTHONPATH = "$PWD\..;$PWD"
..\venv\Scripts\python.exe -m ccm_tad.experiment `
  --cell e1b_kc4 --clusters 4 --seeds 0-9 --task full_window `
  --output results/r7_full_window/e1b_kc4/metrics.json
```

`--task last` (по умолчанию) — основной протокол статьи; `--task full_window`
восстанавливает всё окно и усредняет ошибку по покрывающим окнам, как в КГАВБ.

## Q7: validation-only проверки CCM-TAD

Все три проверки используют только validation-метки для выбора и не применяют
test-метки; артефакты лежат в `../results/article/r7_full_window/` и
`../results/article/q7_ccm_tuning/`.

1. **Последовательная оценка аномальности** (`../experiments/article/analyze_r7_sequential.py`):
   к сохранённым score R7 применяется кумулятивная статистика
   $\log(\alpha/p_t)$ с эмпирической $p$-value по validation; $\alpha$
   выбирается по validation event-PR-AUC. На E1a/b/c сырой score R7
   `0.0736/0.1024/0.0550` при последовательной оценке даёт
   `0.0596/0.0562/0.0449` (улучшения нет; КГАВБ всё так же выше, $p\le0.004$).
2. **Выбор числа кластеров $M$ по validation**
   (`../experiments/article/analyze_ccm_validation.py`): на исходных 240
   прогонах поштучный validation-выбор даёт $M=K_c$ лишь в 2/3/1 случаях из 10
   на E1a/b/c; глобальный выбор по среднему validation даёт $M=2,4,4$.
   Test-качество не превосходит фиксированное $M=K_c$ значимо и не достигает КГАВБ.
3. **Validation-ориентированный тюнинг гиперпараметров**
   (`ccm_tad/tune.py`, `../experiments/article/analyze_ccm_tuning.py`):
   task-matched полное окно, $M=K_c$, 6 фиксированных кандидатов
   (`lr` $\in\{3\cdot10^{-4},10^{-3},3\cdot10^{-3},5\cdot10^{-3}\}$, dropout
   $0,0.05,0.10$), 10 зёрен, 180 прогонов. По среднему validation выбраны
   dropout 0.10 на E1a/E1c и default на E1b; test `0.0771/0.1024/0.0593`
   против `0.0736/0.1024/0.0550` у default (прирост на E1a/E1c незначим,
   $p=0.92/0.49$), КГАВБ по-прежнему выше на E1a/E1c ($p=0.0039/0.0020$).

Запуск:

```powershell
$env:PYTHONPATH = "$PWD\..;$PWD"
..\venv\Scripts\python.exe -m ccm_tad.tune `
  --cells e1a_kc2,e1b_kc4,e1c_kc8 --seeds 0-9 `
  --output results/q7_ccm_tuning/metrics.json
```

## Полученные результаты (16.12.2026)

Всего 240 прогонов: 3 клетки × 8 значений M × 10 зёрен, 50 эпох.
Бюджет параметров 228.7–230.0 тыс., максимальный недорасход 0.58%.
Полный отчёт — `results/analysis.md`, машинный — `results/analysis.json`,
сырые строки — `results/metrics_all.json`.

**Уровень 1 (\(M=K_c\)).** PR-AUC без слагаемого существования (`range_auprc`; точечная PR-кривая на 200 квантилях порога):

| Клетка | КГАВБ | CCM-TAD | Δ (CCM − КГАВБ) | p Уилкоксона |
|---|---:|---:|---:|---:|
| E1a (K_c=2) | 0.1702 | 0.0908 | −0.0794 | 0.0195 |
| E1b (K_c=4) | 0.1329 | 0.1130 | −0.0199 | 0.2324 |
| E1c (K_c=8) | 0.1216 | 0.0684 | −0.0532 | 0.0039 |

В адаптированном протоколе КГАВБ выше на E1a и E1c, на E1b различие не
обнаружено. В едином замере на Tesla T4 (3 зерна, 50 эпох, медиана) CCM-TAD
быстрее: обучение 19.5, 21.8 и 26.7 с против 27.7, 55.9 и 112.2 с у КГАВБ;
вывод на 1000 тестовых точек 0.025–0.029 с против 0.034–0.109 с. Размер
сопоставим (~900 КБ). Источник замеров: `results/timing_same_gpu.json`
(копия также лежит в `../results/article/timing_same_gpu.json`); таблица
стоимости в `results/analysis.md` строится из него. Важно: КГАВБ
восстанавливает окно целиком (нестрого причинно), а CCM-TAD в нашей
адаптации предсказывает только последнюю точку причинно; это ограничение
сравнения.

**Уровень 2 (перебор M).** При фиксированном бюджете:

- E1a: точка максимума M*=2=K_c, но бутстрэп-интервал [2; 7] широкий;
- E1b: M*=4=K_c, интервал [2; 5];
- E1c: M*=7, а не 8; Q(7)=0.0727 против Q(8)=0.0684, различие
  незначимо (p=1.00, CI [−0.0227; +0.0115]), интервал M* [3; 8] включает 8.

Итог: CCM-TAD воспроизводит соответствие M*=K_c как точечную оценку для
K_c=2 и 4, но при K_c=8 пик неотличим от 7 и неустойчив. Это частичное
подтверждение в адаптированном протоколе, а не независимое доказательство:
CCM-TAD кластеризует каналы только во вложении и использует общий микшер,
то есть не делит бюджет на K независимых агентов, как КГАВБ; validation-only
последовательная оценка, выбор M и ограниченный тюнинг проверены в разделе Q7
и вывода не меняют.
