# Article — оптимальное число агентов при обнаружении аномалий в многомерных временных рядах

Репозиторий статьи **«Влияние межканальных зависимостей и временной структуры шума на оптимальное число агентов при обнаружении аномалий в многомерных временных рядах»** (MJEST, 2026; автор — М. Пивоваров, СГУ им. Н. Г. Чернышевского).

Работа отвечает на вопрос: **сколько локальных агентов (групп каналов) выгодно при фиксированном суммарном бюджете параметров?** Исследуется корреляционно-групповой ансамбль с выровненным бюджетом (КГАВБ): каналы группируются по корреляциям, на каждой группе обучается LSTM-автоэнкодер, оценки аномальности агрегируются. Проверяется, как оптимальное число групп $K^*$ зависит от межканальной корреляции, временной структуры шума, бюджета, размера блоков, весов агрегации и типов аномалий; проводится сравнение с опорными моделями и адаптированным CCM-TAD.

## Готовый текст статьи

- `article_tex/article.pdf` — полная версия статьи.
- `article_tex/article.tex` — исходник полной версии.
- `article_tex/article_short.pdf` — краткая версия с основными результатами.
- `article_tex/article_short.tex` — исходник краткой версии.
- `article_tex/mjest_ru.cls` — класс журнала MJEST.
- `article_tex/references.bib` — библиография.
- `article_tex/article_full.docx`, `article_tex/article_tezisy.docx` — экспортные версии для чтения/передачи.

### Главные результаты (кратко)

- В основном протоколе (равные блоки, белый индивидуальный шум, сильная внутриблочная корреляция $\rho=0.8$) оптимум совпадает с истинным числом блоков: $K^*=K_c$ для $K_c=2,4,8$, точечная PR-AUC на оптимуме — `0.1702 / 0.1329 / 0.1216`.
- Оптимум не зависит от бюджета параметров: при бюджете `100k / 230k / 400k` и $K_c=4$ получается $K^*=4$.
- При ослаблении корреляции в основном протоколе оптимум смещается к монолиту ($K^*=1$): граница находится в зоне $\rho \approx 0.6$–$0.75$; структурные критерии при этом продолжают находить блоки.
- При замене белого индивидуального шума на AR(1) с той же автокорреляцией, что у общего фактора, точечный максимум смещается к монолиту при всех $\rho$. Вывод о следовании оптимума за $K_c$ зависит от временной структуры шума и от метрики (общая точечная PR-AUC и макро-среднее по типам могут расходиться).
- На неравных блоках равные веса агентов ломают оптимум; взвешивание по числу каналов $w_k=d_k/D$ возвращает $K^*=K_c$ и преимущество над монолитом.
- Двухступенчатое правило (кандидат $\hat K$ по структурным критериям, выбор между $\hat K$ и монолитом по validation) даёт выигрыш на равных блоках, но не заменяет проверку на контрольной части.
- Сравнение с адаптированным CCM-TAD частичное: превосходство над оригинальным CCM-TAD не заявляется.

> Основная метрика в артефактах называется `range_auprc` (`evaluation.metrics.range_pr_auc`). Это **точечная PR-AUC / average precision** по 200 квантилям порога, а не событийная range-based метрика с IoU и existence-термом. Историческое имя поля сохранено для совместимости.

## Структура репозитория

```text
.
├── article_tex/              статья: tex, PDF, DOCX, класс журнала, библиография
├── agents/                   ядро метода
│   ├── synthetic.py          генераторы синтетических рядов и аномалий (white / AR(1) шум)
│   ├── data.py               подготовка окон и разбиений train/validation/test
│   ├── selector.py           корреляционная кластеризация, random/oracle-разбиения
│   ├── budget.py             выравнивание бюджета параметров между агентами
│   ├── lstm_agent.py         LSTM-автоэнкодер одного агента
│   ├── grouped_runner.py     обучение и оценка группы агентов
│   ├── aggregator.py         агрегация оценок агентов (mean/max/calibrated, веса)
│   ├── registry.py           реестр агентов/архитектур
│   └── contracts.py, base.py общие контракты и типы
├── evaluation/               метрики, события, статистика
│   ├── metrics.py            PR-AUC, ROC-AUC, F1, пороги
│   ├── events.py             событийные метрики и сопоставление интервалов
│   └── stats.py              Wilcoxon, поправка БХ, bootstrap, агрегаты
├── experiments/
│   ├── common.py             конфиг, RunStore, сборка runner'а
│   ├── h10/run_h10.py        локальный/Kaggle-запуск одной ячейки по сетке K
│   └── article/              анализ результатов, опорные модели, B1, Q6/Q7/Q8, R1, Stage 2
├── configs/
│   ├── article/              7 основных конфигураций E1a–E3b
│   └── experiments/          серии R1, R1-AR1, R2, R3, R5, Stage 2, Q6, latent
├── results/
│   └── article/              сводные JSON/MD по всем экспериментам и анализам
├── scripts/
│   ├── article_kaggle.py     оркестратор Kaggle: dataset, kernels, скачивание, merge
│   ├── build_article_package.py  сборка Kaggle-пакета и ядер
│   ├── run_article_kaggle.ps1    PowerShell-обёртка над article_kaggle.py
│   ├── run_r1_pipeline.py, run_r1_collect.py, run_stage2_pipeline.py,
│   │   run_q6_pipeline.py, run_latent_pipeline.py, run_tune_pipeline.py
│   └── merge_*.py, reset_q6_e1c.py, commit_and_push.py
├── kaggle/article/           локальный Kaggle-пакет
│   ├── kernels/              42 сгенерированных ядра (отслеживаются git)
│   ├── dataset/, _staging/   собранный датасет и staging (генерируются, в git не входят)
│   ├── diplom-code.zip       архив датасета для Kaggle (генерируется)
│   └── outputs/              скачанные результаты ядер (генерируется, в git не входит)
├── CCM-TAD/                  адаптация конкурента CCM-TAD (MIT, отдельный README)
│   ├── ccm_tad/              модель, кластеризация, эксперимент, анализ
│   ├── results/              analysis.{json,md}, metrics_all.json, timing
│   ├── tests/                тесты адаптации
│   └── README.md             подробности по CCM-TAD
├── tests/                    тесты кода, генераторов, метрик и контрактов
├── .github/workflows/ci.yml  CI: CPU-тесты без torch + полные тесты с torch
├── requirements.txt          основные зависимости (Python 3.11, CPU torch)
├── requirements-kaggle.txt   дополнительные зависимости для Kaggle-оркестратора
└── LICENSE                   MIT
```

Каталоги `venv/`, `vendor/`, `logs/`, `kaggle/article/outputs/`, `kaggle/article/dataset/`, `kaggle/article/_staging/`, `kaggle/article/diplom-code.zip` и `.env` игнорируются git. Сырые `*.npz`, `*.pt`, `*.pkl` и `results/**/raw/` в репозиторий не коммитятся.

## Развёртывание

### Требования

- Python **3.11** (так указано в CI и requirements).
- Windows/Linux/macOS.
- Для полного набора тестов и обучения — PyTorch (в `requirements.txt` ставится CPU-сборка с extra-index PyTorch). GPU не обязателен, но основные серии в статье считались на Kaggle GPU (Tesla T4).
- Для сборки PDF — XeLaTeX + BibTeX (TeX Live или MiKTeX с кириллическими шрифтами).
- Для Kaggle-оркестратора — пакет `kaggle` и токен Kaggle (см. ниже).

### Установка

PowerShell (Windows):

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install -r requirements.txt

$env:PYTHONPATH = "$PWD;$PWD\CCM-TAD"
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
```

Linux/macOS:

```bash
python3.11 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

export PYTHONPATH="$PWD:$PWD/CCM-TAD"
export KMP_DUPLICATE_LIB_OK=TRUE
```

`PYTHONPATH` нужен, чтобы импортировались и корневые модули (`agents`, `evaluation`, `experiments`), и `ccm_tad` из `CCM-TAD/`.

### Проверка

Быстрый CPU-набор (как в CI, без тестов, требующих torch):

```powershell
.\venv\Scripts\python.exe -m pytest tests -q `
  --ignore=tests/test_agents_contract.py `
  --ignore=tests/test_budget.py `
  --ignore=tests/test_grouped_runner.py `
  --ignore=tests/test_h9_smoke.py
```

Полный набор (нужен torch):

```powershell
.\venv\Scripts\python.exe -m pytest tests -q
.\venv\Scripts\python.exe -m pytest CCM-TAD\tests -q
```

В Linux-командах замените `.\venv\Scripts\python.exe` на `python`, а `;` в `PYTHONPATH` на `:`.

CI (`.github/workflows/ci.yml`) запускает два job'а на `ubuntu-latest` с Python 3.11:

1. `CPU tests (no torch)` — ставит `numpy scipy scikit-learn PyYAML pytest` и гоняет `tests` с исключениями выше.
2. `Full tests (with torch)` — ставит `requirements.txt`, запускает `tests` и `CCM-TAD/tests`.

## Сборка статьи

Из корня репозитория:

```powershell
cd article_tex
xelatex article.tex
bibtex article
xelatex article.tex
xelatex article.tex
```

Для краткой версии — те же команды с `article_short.tex` (имя `.aux/.bib` при необходимости поправьте под `article_short`). PDF-файлы в репозитории уже собраны; после правок `.tex` пересоберите их заново.

## Как устроен код и поток данных

Типичный прогон одной ячейки:

1. `agents.synthetic.generate_h1_data(config, seed)` генерирует многомерный ряд (общие AR(1)-факторы блоков + индивидуальный шум, режим `noise_mode="white"` или `"ar1"`), хронологически делит его на train/validation/test и добавляет аномалии трёх типов.
2. `agents.selector.ChannelSelector` строит корреляционную матрицу по train и предлагает разбиение каналов на $K$ групп: жадная агломерация по расстоянию $1-|\rho|$, случайное разбиение с сохранением размеров или oracle-блоки.
3. `agents.budget.BudgetMatcher` подбирает размеры скрытого слоя LSTM-агентов так, чтобы суммарное число параметров не превышало бюджет $B$ (равное `equal` или пропорциональное `proportional` распределение).
4. `agents.grouped_runner` обучает по LSTM-автоэнкодеру на группу (окно 50, 50 эпох, MSE) и считает ошибку восстановления.
5. `agents.aggregator` агрегирует баллы агентов (среднее, максимум, калиброванное среднее; веса $1/K$ или $d_k/D$).
6. `evaluation.metrics` / `evaluation.events` / `evaluation.stats` считают PR-AUC, событийные метрики, парные тесты Уилкоксона с BH и bootstrap-интервалы.
7. `experiments/common.py:RunStore` пишет строки результата в `metrics.json` с манифестом конфига/кода; при `--append` несовместимые прогоны отклоняются.

Конфигурации:

- `configs/article/*.yaml` — основные ячейки `E1a, E1b, E1c, E2a, E2b, E3a, E3b` (сетка $K=1..8$, 10 seed'ов, бюджет 100k/230k/400k, равные и неравные блоки).
- `configs/experiments/*.yaml` — контрольные серии: `r1_*` (снижение $\rho$), `r1_ar1_*` (AR(1)-шум), `r2_*_random` (случайное разбиение), `r3_*_prop` (пропорциональный бюджет), `r5_e1c_k16`, `s2_*` (Stage 2), `q6_*` (сбалансированные типы аномалий), `r1_*_z*` (латентная размерность).

## Запуск экспериментов

### Локальный запуск одной ячейки

Из корня репозитория (с заданным `PYTHONPATH`):

```powershell
.\venv\Scripts\python.exe -m experiments.h10.run_h10 `
  --config configs/article/e1b_kc4.yaml `
  --seed-list 0 `
  --epochs 1 `
  --output results/local/e1b_seed0/metrics.json `
  --scores-dir results/local/e1b_seed0/scores
```

- `--epochs 1` и `--seed-list 0` — быстрый smoke; для полноценного результата уберите их (конфиг задаёт 10 seed'ов и 50 эпох).
- `--scores-dir` сохраняет per-seed `.npz` с баллами агентов; они нужны части анализа (механизмы, канальные веса, Stage B). Файлы большие и в git не входят.
- `--random-draws N` переопределяет число случайных перестановок для R2.
- `--append` дописывает строки в существующий `metrics.json`, только если совпадают конфиг/код/seed'ы.
- Полная основная сетка — 7 ячеек × 10 seed'ов × 8 значений $K$ (плюс стратегии), поэтому для реальных серий использовался Kaggle с GPU.

### Kaggle-пакет и оркестратор

Нужен токен Kaggle: `KAGGLE_API_TOKEN` в окружении, `~/.kaggle/kaggle.json` или `.env` в корне (файл `.env` в `.gitignore`; кладите туда `KAGGLE_API_TOKEN=...`, ключ `KAGGLE_API` также поддерживается). Установите зависимости оркестратора:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements-kaggle.txt
```

Сборка пакета (создаёт staging-датасет, `diplom-code.zip` и ядра в `kaggle/article/kernels/`):

```powershell
.\venv\Scripts\python.exe -X utf8 scripts\build_article_package.py
```

Основные команды оркестратора (`scripts/article_kaggle.py`; есть обёртка `scripts/run_article_kaggle.ps1`, пробрасывающая аргументы):

```powershell
# обновить датасет и запустить основную сетку (волна по 2 ядра)
.\venv\Scripts\python.exe -X utf8 scripts\article_kaggle.py --dataset --wave 2

# только smoke-ядро или конкретная ячейка
.\venv\Scripts\python.exe -X utf8 scripts\article_kaggle.py --only smoke
.\venv\Scripts\python.exe -X utf8 scripts\article_kaggle.py --only e1b_kc4

# отдельные серии (push + ожидание + скачивание + merge)
.\venv\Scripts\python.exe -X utf8 scripts\article_kaggle.py --stage-a   # R5, R3, R2
.\venv\Scripts\python.exe -X utf8 scripts\article_kaggle.py --r1        # R1 (снижение rho)
.\venv\Scripts\python.exe -X utf8 scripts\article_kaggle.py --r1-ar1    # R1 с AR(1)-шумом
.\venv\Scripts\python.exe -X utf8 scripts\article_kaggle.py --s2        # Stage 2
.\venv\Scripts\python.exe -X utf8 scripts\article_kaggle.py --q6        # Q6
.\venv\Scripts\python.exe -X utf8 scripts\article_kaggle.py --latent    # латентная ёмкость
.\venv\Scripts\python.exe -X utf8 scripts\article_kaggle.py --r7        # R7: CCM-TAD full-window

# только отправить ядро / только скачать-смерджить уже скачанное
.\venv\Scripts\python.exe -X utf8 scripts\article_kaggle.py --push-only --only e1b_kc4
.\venv\Scripts\python.exe -X utf8 scripts\article_kaggle.py --merge-only --stage-a
.\venv\Scripts\python.exe -X utf8 scripts\article_kaggle.py --r7-merge-only
.\venv\Scripts\python.exe -X utf8 scripts\article_kaggle.py --wait-only article-e1b-kc4
```

Скачанные результаты попадают в `kaggle/article/outputs/<slug>/`, затем сводные `metrics_all.json` и отчёты складываются в `results/article/`. Для длинных серий есть вспомогательные оркестраторы: `scripts/run_r1_pipeline.py`, `run_r1_collect.py`, `run_stage2_pipeline.py`, `run_q6_pipeline.py`, `run_latent_pipeline.py`, `run_tune_pipeline.py`; `scripts/merge_stage_a.py`, `merge_q6.py`, `reset_q6_e1c.py` — служебные merge/сброс. Тест `tests/test_article_kernels.py` проверяет, что сохранённые ядра в `kaggle/article/kernels/` совпадают с выводом генератора.

### Анализ результатов

Все команды — из корня репозитория с `PYTHONPATH=$PWD;$PWD\CCM-TAD`. Большинство скриптов читает готовые JSON из `results/article/` и не требует обучения; скрипты, помеченные «нужны score», читают `kaggle/article/outputs/` (или `--scores-dir`).

| Команда | Что делает | Куда пишет |
|---|---|---|
| `python -m experiments.article.analyze_article` | Основные $Q(K)$, $K^*$, парные тесты, $N_\rho$, агрегаторы, корреляции | `results/article/analysis.{json,md}` |
| `python -m experiments.article.run_baselines` | Обучает 9 опорных моделей (6 с учителем + 3 без учителя) | `results/article/baselines.json` |
| `python -m experiments.article.compare_baselines` | Собирает таблицы сравнения с опорными моделями | `results/article/comparison.{json,md}` |
| `python -m experiments.article.validity_vs_q` | Опыт B1: структурные критерии (силуэт, CH, gap, стабильность) против $Q(K)$ | `results/article/validity_vs_q.{json,md}` |
| `python -m experiments.article.analyze_stage_a` | R5/R3/R2 + R7 | `results/article/stage_a/summary.{json,md}` |
| `python -m experiments.article.analyze_stage_b` | Офлайн Q4/Q6/Q8 по сохранённым score (нужны score) | `results/article/stage_b/summary.{json,md}` |
| `python -m experiments.article.analyze_r1` | R1: $Q(K)$ и $Q(4)-Q(1)$ при разных $\rho$ | `results/article/r1_correlation/summary.{json,md}` |
| `python -m experiments.article.analyze_r1_mechanism` | Механизм R1: контраст, error lift, spillover, корреляция агентов (нужны score) | `results/article/r1_correlation/mechanism.{json,md}` |
| `python -m experiments.article.analyze_r1_boundary` | Граница по $\rho$: bootstrap-ДИ и Wilcoxon+BH | `results/article/r1_correlation/boundary.{json,md}` |
| `python -m experiments.article.analyze_r1_criteria` | Структурные критерии и ARI при разных $\rho$ | `results/article/r1_correlation/criteria.{json,md}` |
| `python -m experiments.article.analyze_r1_ar1` | Сравнение white vs AR(1)-шума | `results/article/r1_ar1/summary.{json,md}` |
| `python -m experiments.article.analyze_r1_ar1_mechanism` | Механизм различия white/AR(1) (нужны score) | `results/article/r1_ar1/mechanism_white_vs_ar1.{json,md}` |
| `python -m experiments.article.analyze_r1_latent` | Вмешательство в латентную размерность $z$ | `results/article/r1_latent/summary.{json,md}` |
| `python -m experiments.article.analyze_stage2` | Stage 2: E3a/E3b, равные/канальные веса, калибровка | `results/article/stage2/summary.{json,md}` |
| `python -m experiments.article.analyze_q6_balanced` | Q6: типы аномалий и макро-метрика | `results/article/q6/summary.{json,md}` |
| `python -m experiments.article.analyze_channel_weighted` | Кривые $Q(K)$ с весами $w_k=d_k/D$ (нужны score) | `results/article/channel_weighted/summary.{json,md}` |
| `python -m experiments.article.analyze_two_stage` | Проверка двухступенчатого правила выбора $K$ | `results/article/two_stage/summary.{json,md}` |
| `python -m experiments.article.analyze_q8_policy` | Ретроспектива выбора $K$ по validation | `results/article/q8_policy.{json,md}` |
| `python -m experiments.article.analyze_ccm_validation` | Q7: выбор $M$ CCM-TAD только по validation | `results/article/r7_full_window/ccm_validation_selection.{json,md}` |
| `python -m experiments.article.analyze_r7_sequential` | Q7: последовательная оценка CCM-TAD только по validation | `results/article/r7_full_window/sequential_summary.{json,md}` |
| `python -m experiments.article.analyze_ccm_tuning` | Q7: перебор гиперпараметров CCM-TAD по validation | `results/article/q7_ccm_tuning/summary.{json,md}` |
| `python -m experiments.article.measure_lstm_time` | Замер времени вывода LSTM на CPU | `results/article/lstm_timing.json` |

Пример полного офлайн-цикла после основных прогонов:

```powershell
.\venv\Scripts\python.exe -m experiments.article.analyze_article
.\venv\Scripts\python.exe -m experiments.article.compare_baselines
.\venv\Scripts\python.exe -m experiments.article.validity_vs_q
.\venv\Scripts\python.exe -m experiments.article.analyze_stage_a
.\venv\Scripts\python.exe -m experiments.article.analyze_two_stage
.\venv\Scripts\python.exe -m experiments.article.analyze_channel_weighted
.\venv\Scripts\python.exe -m experiments.article.analyze_stage2
.\venv\Scripts\python.exe -m experiments.article.analyze_q6_balanced
.\venv\Scripts\python.exe -m experiments.article.analyze_r1
.\venv\Scripts\python.exe -m experiments.article.analyze_r1_ar1
.\venv\Scripts\python.exe -m experiments.article.analyze_r1_latent
.\venv\Scripts\python.exe -m experiments.article.analyze_r7_sequential
.\venv\Scripts\python.exe -m experiments.article.analyze_ccm_validation
.\venv\Scripts\python.exe -m experiments.article.analyze_ccm_tuning
.\venv\Scripts\python.exe -m experiments.article.analyze_q8_policy
```

## CCM-TAD

`CCM-TAD/` — адаптация метода [CCM-TAD](https://github.com/Secure-and-Intelligent-Systems-Lab/CCM-TAD) (Murad & Yilmaz, ICML 2026, arXiv:2506.00188) для честного сравнения. Код адаптации распространяется под MIT, исходное уведомление и ограничения — в `CCM-TAD/LICENSE` и `CCM-TAD/README.md`. Основные отличия протокола: бюджет около 230k, Adam, lr `1e-3`, 50 эпох, batch 64, MSE; в основном протоколе CCM-TAD восстанавливает последнюю точку окна, в серии R7 — всё окно (task-matched). Официальные последовательная оценка и тюнинг используют метки test, поэтому в статье проверяются только validation-only варианты.

Локальный запуск перебора $M=1..8$:

```powershell
cd CCM-TAD
$env:PYTHONPATH = "$PWD\..;$PWD"
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
..\venv\Scripts\python.exe -m ccm_tad.experiment `
  --cell e1b_kc4 --clusters 1-8 --seeds 0-9 `
  --output results/e1b_kc4/metrics.json

..\venv\Scripts\python.exe -m ccm_tad.analyze `
  --input results/metrics_all.json `
  --output results/analysis.json --markdown results/analysis.md
```

Задача полного окна (R7):

```powershell
..\venv\Scripts\python.exe -m ccm_tad.experiment `
  --cell e1b_kc4 --clusters 4 --seeds 0-9 --task full_window `
  --output results/r7_full_window/e1b_kc4/metrics.json
```

По умолчанию `--task last`. Тесты: `python -m pytest CCM-TAD/tests -q`. Подробные команды для Stage A/R5/R3/R2 и Q7 — в `CCM-TAD/README.md`.

## Где лежат результаты

```text
results/article/
├── metrics_all.json        основная таблица 560 прогонов (7 ячеек × 10 seed'ов × K)
├── analysis.{json,md}      Q(K), K*, парные различия, корреляции, агрегаторы
├── baselines.{json,md}     опорные модели (sklearn) и их метрики/время/размер
├── comparison.{json,md}    итоговое сравнение КГАВБ с baselines и CCM-TAD
├── timing_same_gpu.json    замеры КГАВБ и CCM-TAD на одной T4
├── lstm_timing.json        CPU-вывод на 1000 точек
├── validity_vs_q.{json,md} опыт Б1: структурные критерии vs Q(K)
├── q8_policy.{json,md}     ретроспектива выбора K по validation
├── two_stage/summary.*     проверка двухступенчатого правила
├── stage_a/summary.*       R5 (K до 16), R3 (proportional), R2 (random), R7
├── stage_b/summary.*       офлайн Q4/Q6/Q8 по score Stage A
├── r1_correlation/         R1: summary, boundary, mechanism, criteria + metrics_all
├── r1_ar1/                 R1-AR1: summary, mechanism_white_vs_ar1 + metrics_all
├── r1_latent/summary.*     вмешательство latent_dim × rho
├── stage2/summary.*        E3a/E3b, равный/пропорциональный бюджет, веса
├── q6/summary.*            Q6: сбалансированные типы аномалий
├── channel_weighted/summary.*  основные кривые с весами d_k/D
├── q7_ccm_tuning/summary.* Q7: validation-тюнинг CCM-TAD
├── r7_full_window/         R7: task-matched CCM-TAD + Q7-проверки
└── r1_e1b_rho*, r2_*, r3_*, r5_*, s2_*, q6_*_balanced/  локальные metrics.json ячеек
```

Важные файлы:

- `results/article/analysis.md` — основная сводка по $Q(K)$ и статистике.
- `results/article/comparison.md` — сравнение с опорными моделями и CCM-TAD.
- `CCM-TAD/results/analysis.md` — результаты CCM-TAD.
- `results/article/r1_ar1/mechanism_white_vs_ar1.md` — почему white и AR(1) дают разные оптимумы.
- `results/article/r7_full_window/sequential_summary.md`, `ccm_validation_selection.md` — Q7-проверки CCM-TAD.

## Полезные замечания и типичные проблемы

- **`ModuleNotFoundError: No module named numpy/torch`** — зависимости не установлены в выбранный интерпретатор или вы запускаете не тот `python`. Установите `requirements.txt` в тот же `venv`, чьим `python.exe` пользуетесь.
- **`ModuleNotFoundError: No module named agents`** — не задан `PYTHONPATH`. Задайте `$env:PYTHONPATH = "$PWD;$PWD\CCM-TAD"` (Windows) или `export PYTHONPATH="$PWD:$PWD/CCM-TAD"` (Linux/macOS) из корня репозитория.
- **Ошибки OpenMP / дублирование libiomp на Windows** — помогает `$env:KMP_DUPLICATE_LIB_OK = "TRUE"` (именно так запускаются CCM-TAD и оркестраторы).
- **Нет GPU** — основные серии считались на Kaggle T4; локально запускайте smoke (`--epochs 1 --seed-list 0`) или используйте Kaggle-оркестратор. Часть отчётов можно пересчитать офлайн из уже сохранённых `metrics_all.json` без обучения.
- **Анализатор выдаёт пустые блоки или падает на `score`-файлах** — сырые `.npz` с баллами не хранятся в git. Перезапустите ядра с `--scores-dir` (см. `kaggle/article/kernels/`) и положите выходы в `kaggle/article/outputs/<slug>/`, затем повторите анализ. `analyze_article` без score-файлов восстанавливает $Q(K)$, $K^*$ и парные тесты, но оставляет пустыми блоки корреляций/агрегаторов.
- **Kaggle-команды не проходят авторизацию** — проверьте `KAGGLE_API_TOKEN` или `~/.kaggle/kaggle.json`. Файл `.env` в корне предназначен только для локального секрета и не должен коммититься.
- **Изменили ядра вручную** — `tests/test_article_kernels.py` может упасть. Ядра должны генерироваться из `scripts/build_article_package.py`, а не редактироваться по отдельности.
- **Не хватает `vendor/`** — каталог игнорируется git и при необходимости собирается/подкладывается локально для Kaggle-датасета; для обычных локальных импортов он не нужен.
- **Ограничения исследования** — синтетика только с линейной блочно-разреженной структурой (SMD не подключён), структурные критерии не проверялись на неравных блоках, постобработка событий не применялась, бюджет выровнен по числу параметров, а не по вычислениям; сравнение с CCM-TAD ограничено адаптированным протоколом.

## Лицензия

Код репозитория распространяется по MIT — см. `LICENSE`. Адаптированные файлы CCM-TAD сохраняют MIT-уведомление оригинального проекта — см. `CCM-TAD/LICENSE`.
