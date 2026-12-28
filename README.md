# Article — оптимум числа агентов при фиксированном бюджете параметров

Репозиторий статьи «Оптимум числа агентов при фиксированном бюджете параметров следует за структурой блоков каналов» (MJEST).

## Готовый текст

- `article_tex/article.pdf` — собранная версия статьи (12 страниц).
- `article_tex/article.tex` — исходник статьи.
- `article_tex/article_short.pdf` — краткая версия (8 страниц) с основными результатами по вопросам ревьюера.
- `article_tex/article_short.tex` — исходник краткой версии.
- `article_tex/mjest_ru.cls` — класс журнала.
- `article_tex/references.bib` — библиография.

Пересборка PDF (xelatex):

```powershell
cd article_tex
xelatex article.tex
bibtex article
xelatex article.tex
xelatex article.tex
```

## Структура

```text
article_tex/          текст статьи, PDF, класс, библиография
CCM-TAD/              адаптация конкурента CCM-TAD, результаты проверки
  ccm_tad/            код модели, кластеризации, эксперимента и анализа
  results/            analysis.{json,md}, metrics_all.json, timing_same_gpu.json
  tests/test_ccm.py   тесты адаптации CCM-TAD
agents/               синтетика, LSTM-агент, selector, aggregator, budget, grouped runner
evaluation/           метрики, events, stats
experiments/
  common.py           общий запуск и конфигурация
  article/            анализ статьи, опорные модели, B1, замер времени
  h10/run_h10.py      запуск ячеек E1a–E3b (используется Kaggle-ядрами)
configs/article/      конфигурации 7 клеток статьи E1a–E3b (полная сетка K=1..8)
configs/experiments/  конфигурации Stage A: R5 (E1c K=1..16), R3 (proportional),
                      R2 (size-preserving random на K=Kc), R1 (within_corr grid E1b),
                      Stage 2 (E3a/E3b equal full grid), Q6 (balanced anomaly types),
                      R1 latent (`r1_e1b_rho*_z*.yaml`)
results/article/      артефакты статьи: analysis, baselines, comparison, validity_vs_q,
                      metrics_all, timing_same_gpu, lstm_timing;
                      stage_a/ (R5/R3/R2), stage_b/ (Q4/Q6/Q8 offline),
                      r7_full_window/ (task-matched CCM-TAD и Q7-проверки),
                      r1_correlation/ (R1), r1_latent/ (вмешательство в латентную ёмкость),
                      stage2/ (equal allocation + channel-weighted), q6/ (type-balanced),
                      q7_ccm_tuning/ (validation-тюнинг CCM-TAD)
tests/                тесты кода и генератора
scripts/              сборка Kaggle-пакета и оркестратор запусков
kaggle/article/       исходники актуальных Kaggle-ядер
Literature.md         расширенная проверенная база литературы
REVIEWER_STATUS.md    статус ответов на 8 замечаний ревьюера
COMMIT_PLAN.md        последовательность логических коммитов
GIT_UPLOAD.md         инициализация репозитория и push
```

## Основные результаты

- `results/article/analysis.md` — Q(K), K*, парные сравнения, корреляции и агрегаторы.
- `results/article/comparison.md` — сравнение с опорными моделями (генерируется из
  `results/article/baselines.json`, `metrics_all.json` и таймингов).
- `results/article/validity_vs_q.md` — опыт Б1: структурные критерии против
  вспомогательного точечного AUPRC клетки `e1b_kc4`.
- `CCM-TAD/results/analysis.md` — результаты CCM-TAD; таблица стоимости
  пересобрана по `results/article/timing_same_gpu.json` (медианы 3 зёрен на T4).
- `results/article/r1_latent/summary.md` — вмешательство в латентную ёмкость
  (`latent_dim` 8/16/32 при `rho=0.4/0.6`).
- `results/article/r7_full_window/sequential_summary.md` — validation-only
  последовательная оценка CCM-TAD; `ccm_validation_selection.md` — выбор `M`
  только по validation.
- `results/article/q7_ccm_tuning/summary.md` — validation-ориентированный
  перебор гиперпараметров CCM-TAD.

Основная метрика статьи — `range_auprc` (`evaluation.metrics.range_pr_auc`):
PR-AUC без existence-терма (точечные доли; 200 квантилей порога). При полной
сетке порогов она совпадает с `sklearn.metrics.average_precision_score`; это не
взаимно-однозначное событийное сопоставление по IoU и без existence-терма не
штрафует фрагментацию сверх точечной PR-кривой. Событийная F-мера в отчётах —
overlap-вариант (максимальное паросочетание по любому пересечению, не зависящее от порядка интервалов). Точечная `auprc` —
AP по положительным точкам (`sklearn.average_precision_score`).

Сырые Kaggle-снапшоты и `.npz` со score в git не входят (`.gitignore`). Таблицы
`neff` и `aggregation` в `analysis.md`/`analysis.json` требуют повторного запуска
ядер с `--scores-dir` (сохранение `agent_scores_*`), после чего
`python -m experiments.article.analyze_article` пересобирает их; без score-файлов
скрипт восстанавливает Q(K), K*, парные тесты, но оставляет эти два блока пустыми.

## Запуск и проверка

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
$env:PYTHONPATH = "$PWD;$PWD\CCM-TAD"
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
.\venv\Scripts\python.exe -m pytest tests CCM-TAD/tests -q
```

Kaggle-пакет собирается `python scripts/build_article_package.py` (создаёт датасет
и ядра для smoke + 7 клеток статьи), запуск — `scripts/run_article_kaggle.ps1`
или `python scripts/article_kaggle.py`; для оркестраторов нужен
`requirements-kaggle.txt` и токен Kaggle (`KAGGLE_API_TOKEN` или
`~/.kaggle/kaggle.json`). Для ядер `article-baselines-cpu` и
`article-lstm-time-cpu` используются отдельные сохранённые исходники в
`kaggle/article/kernels/`.

## Stage A: минимальные эксперименты пункта 2

Конфигурации лежат в `configs/experiments/`; в `scripts/build_article_package.py`
для них предусмотрены отдельные Kaggle-ядра (`article-r5-*`, `article-r3-*`,
`article-r2-*`). Значения не смешиваются с основными 560 строками статьи:

```powershell
python -X utf8 scripts/build_article_package.py
python -X utf8 scripts/article_kaggle.py --stage-a
# после завершения Stage A:
python -m experiments.article.analyze_stage_a
# результат: results/article/stage_a/summary.json и summary.md
```
Скрипт `experiments/article/analyze_stage_a.py` считает Q(K), K*, bootstrap,
парные Wilcoxon/BH для R5/R3/R2 и (при наличии файла) R7.

Состав Stage A:
- **R5:** `r5_e1c_k16.yaml` — E1c, D=16, K=1..16 (проверка границы K=8);
- **R3:** `r3_e3a_prop.yaml`, `r3_e3b_prop.yaml` — E3a/E3b с `allocation: proportional`;
- **R2:** `r2_{e1a,e1b,e1c,e3a,e3b}_random.yaml` — K=Kc, `n_random_draws: 5`,
  стратегия `random_groups_sized` (сохраняет размеры групп корреляционной
  кластеризации; `include_oracle: true`); для E3a/E3b это группы 1,1,3,3 и 1,2,2,3.
  Для увеличения числа перестановок поменяйте `n_random_draws` или передайте
  `--random-draws` в `run_h10`.

R7 (task-matched CCM-TAD, полное окно) доступен и как отдельное Kaggle-ядро
`article-r7-full-window-ccm`: `python scripts/article_kaggle.py --dataset --r7`
(или `--r7-push-only`, затем `--wait-only article-r7-full-window-ccm` и
`--r7-merge-only`; результаты сливаются в `results/article/r7_full_window/`).
Локально его можно запустить через `ccm_tad.experiment` с
`--task full_window` (по умолчанию `--task last` — основной протокол статьи):

```powershell
cd CCM-TAD
$env:PYTHONPATH = "$PWD\..;$PWD"
..\venv\Scripts\python.exe -m ccm_tad.experiment `
  --cell e1a_kc2 --clusters 2 --seeds 0-9 --task full_window `
  --output results/r7_full_window/e1a_kc2/metrics.json
# аналогично e1b_kc4 --clusters 4 и e1c_kc8 --clusters 8
```

Stage B — офлайн-анализ сохранённых score Stage A (Q4 — channel-weighted
агрегация, Q6 — потиповые событийные метрики, Q8 — ретроспектива
validation-выбора):

```powershell
python -m experiments.article.analyze_stage_b
# результат: results/article/stage_b/summary.json и summary.md
```

R1 (within_corr на E1b) и механизм:

```powershell
python -m experiments.article.analyze_r1
python -m experiments.article.analyze_r1_mechanism
python -m experiments.article.analyze_r1_criteria
# результат: results/article/r1_correlation/{summary,mechanism,criteria}.{json,md}
```

Stage 2 (E3a/E3b, equal allocation, полная сетка K, channel-weighted агрегация)
и Q6 (сбалансированные по типам аномалии):

```powershell
python -m experiments.article.analyze_stage2
python -m experiments.article.analyze_q6_balanced
# результат: results/article/stage2/, results/article/q6/
```

Вмешательство в латентную ёмкость (E1b, `latent_dim` 8/16/32, `rho=0.4/0.6`):

```powershell
python scripts/build_article_package.py
python scripts/article_kaggle.py --dataset --latent
# или фоновый оркестратор: python scripts/run_latent_pipeline.py
python -m experiments.article.analyze_r1_latent
# результат: results/article/r1_latent/{summary.json,summary.md,metrics_all.json}
```

Q7: validation-only проверки CCM-TAD:

```powershell
python -m experiments.article.analyze_r7_sequential
python -m experiments.article.analyze_ccm_validation
python scripts/run_tune_pipeline.py
python -m experiments.article.analyze_ccm_tuning
# результат: results/article/r7_full_window/{sequential_summary,ccm_validation_selection}.*,
#             results/article/q7_ccm_tuning/{summary.*,metrics_all.json}
```

Для Stage A/R7 нужен GPU (локально в текущем окружении CUDA нет) или запуск
через Kaggle; после получения `metrics.json` анализ выполняется теми же
скриптами `experiments/article/analyze_article.py`,
`experiments/article/analyze_stage_a.py`, `experiments/article/analyze_stage_b.py`
и `CCM-TAD/ccm_tad/analyze.py` с указанием новых input/output.

## Лицензия

Код репозитория распространяется по MIT (`LICENSE`). Адаптированные файлы
CCM-TAD сохраняют уведомление MIT оригинального проекта — см. `CCM-TAD/LICENSE`.
