# План коммитов Article

Последовательность логических коммитов для чистого репозитория `Article`.
Перед началом: `git init -b main` (подробности привязки remote — в `GIT_UPLOAD.md`).
Выполнять из корня `Article`.

> Не добавлять в git: `.env`, `kaggle/article/outputs/`, `kaggle/article/dataset/`,
> `kaggle/article/_staging/`, `vendor/`, `**/__pycache__/`, `*.npz`, `*.log`,
> `article_tex/article.aux|log|bbl|blg|out|toc|lof|lot|loa`. Они уже покрыты
> `.gitignore`; после `git add` проверять `git status --short`.

## Коммит 1 — инфраструктура и окружение

```powershell
git add .gitignore .gitattributes requirements.txt requirements-kaggle.txt LICENSE
git commit -m "chore: initialize repository, Python environment and license"
```

## Коммит 2 — ядро MAS-детектора и генератор

Включает `agents/` (включая `random_groups_with_sizes`, `allocation=proportional`,
сохранение score, квоты типов аномалий `anomaly_type_quotas`) и `evaluation/`.

```powershell
git add agents evaluation
git commit -m "feat: add MAS anomaly detector, block generator and metrics"
```

## Коммит 3 — адаптация CCM-TAD

Код и результаты адаптации конкурента, включая режим `task=full_window` для R7.

```powershell
git add CCM-TAD
git commit -m "feat: add CCM-TAD adaptation and evaluation results"
```

## Коммит 4 — конфигурации экспериментов

Базовые клетки статьи, Stage A, R1 (включая `rho070/rho075`), Stage 2 и Q6.

```powershell
git add configs
git commit -m "feat: add article, Stage A, R1, Stage 2 and Q6 configs"
```

## Коммит 5 — эксперименты, анализ и Kaggle-пакеты

```powershell
git add experiments kaggle/article/kernels kaggle/article/dataset-metadata.json 2>$null
# если dataset-metadata.json отсутствует — просто:
# git add experiments kaggle/article/kernels
git commit -m "feat: add experiment runners, analyses and Kaggle kernels"
```

Примечание: `kaggle/article/kernels/` содержит исходники всех ядер, включая
R1, R7, Stage 2 и Q6; каталоги outputs/dataset/staging игнорируются.

## Коммит 6 — скрипты сборки и оркестрации

```powershell
git add scripts
git commit -m "feat: add Kaggle build and experiment orchestration scripts"
```

## Коммит 7 — артефакты Stage A и Stage B

Базовые результаты статьи и серии R5/R3/R2/R7, а также офлайн-анализ Q4/Q6/Q8.

```powershell
git add results/article/metrics_all.json results/article/analysis.* `
        results/article/baselines.* results/article/comparison.* `
        results/article/validity_vs_q.* results/article/timing_same_gpu.json `
        results/article/lstm_timing.json results/article/stage_a results/article/stage_b `
        results/article/r5_e1c_k16 results/article/r3_e3a_prop results/article/r3_e3b_prop `
        results/article/r2_e1a_random results/article/r2_e1b_random results/article/r2_e1c_random `
        results/article/r2_e3a_random results/article/r2_e3b_random `
        results/article/q8_policy.json results/article/q8_policy.md
git commit -m "feat: add base article results and Stage A/B artifacts"
```

## Коммит 8 — результаты R1 (сила корреляции и механизм)

```powershell
git add results/article/r1_correlation results/article/r1_e1b_rho005 `
        results/article/r1_e1b_rho020 results/article/r1_e1b_rho040 `
        results/article/r1_e1b_rho060 results/article/r1_e1b_rho070 `
        results/article/r1_e1b_rho075
git commit -m "feat: add R1 correlation robustness and mechanism results"
```

## Коммит 9 — результаты Stage 2 (неравные блоки и веса агрегации)

```powershell
git add results/article/stage2 results/article/s2_e3a_equal results/article/s2_e3b_equal
git commit -m "feat: add Stage 2 weighted-aggregation results on unequal blocks"
```

## Коммит 10 — результаты Q6 (сбалансированные типы аномалий)

```powershell
git add results/article/q6 results/article/q6_e1a_balanced results/article/q6_e1b_balanced `
        results/article/q6_e1c_balanced
git commit -m "feat: add balanced anomaly-type experiment results"
```

## Коммит 11 — результаты R7 (task-matched CCM-TAD)

```powershell
git add results/article/r7_full_window/metrics_all.json
git commit -m "feat: add task-matched full-window CCM-TAD results"
```

## Коммит 12 — тесты

```powershell
git add tests
git commit -m "test: add unit tests and Stage A/Q6 configuration checks"
```

## Коммит 13 — обновлённая статья и документация

```powershell
git add article_tex/article.tex article_tex/article.pdf `
        README.md REVIEWER_STATUS.md AUDIT_REPORT.md COMMIT_PLAN.md GIT_UPLOAD.md `
        question.md question_plan.md solution_plan.md Literature.md
git commit -m "docs: update article with new results and add experiment documentation"
```

## Коммит 14 — воспроизводимость генератора аномалий (опциональные направления)

Восстановлен исходный поток RNG в обычном (не-квотном) режиме
`inject_anomalies`; квотный режим Q6 не изменён. Добавлен регрессионный тест
`tests/test_synthetic.py`, фиксирующий события/метки для seed 0.

```powershell
git add agents/synthetic.py tests/test_synthetic.py
git commit -m "fix: restore deterministic anomaly stream in normal mode"
```

## Коммит 15 — Q7: validation-only диагностика CCM-TAD

```powershell
git add experiments/article/analyze_r7_sequential.py `
        experiments/article/analyze_ccm_validation.py `
        results/article/r7_full_window/sequential_summary.json `
        results/article/r7_full_window/sequential_summary.md `
        results/article/r7_full_window/ccm_validation_selection.json `
        results/article/r7_full_window/ccm_validation_selection.md
git commit -m "feat: add validation-only CCM-TAD sequential and M-selection analysis"
```

## Коммит 16 — вмешательство в латентную ёмкость (R1 latent)

```powershell
git add configs/experiments/r1_e1b_rho040_z8.yaml `
        configs/experiments/r1_e1b_rho040_z16.yaml `
        configs/experiments/r1_e1b_rho060_z8.yaml `
        experiments/article/analyze_r1_latent.py scripts/run_latent_pipeline.py `
        scripts/article_kaggle.py scripts/build_article_package.py `
        kaggle/article/kernels/article-r1-e1b-rho040-z8 `
        kaggle/article/kernels/article-r1-e1b-rho040-z16 `
        kaggle/article/kernels/article-r1-e1b-rho060-z8 `
        results/article/r1_latent results/article/r1_e1b_rho040_z8 `
        results/article/r1_e1b_rho040_z16 results/article/r1_e1b_rho060_z8
git commit -m "feat: add latent-capacity intervention experiment"
```

## Коммит 17 — validation-ориентированный тюнинг CCM-TAD (Q7)

```powershell
git add CCM-TAD/ccm_tad/experiment.py CCM-TAD/ccm_tad/tune.py `
        experiments/article/analyze_ccm_tuning.py scripts/run_tune_pipeline.py `
        kaggle/article/kernels/article-q7-ccm-tune results/article/q7_ccm_tuning
git commit -m "feat: add validation-only CCM-TAD hyperparameter tuning"
```

## Коммит 18 — обновлённая статья и документация по опциональным направлениям

```powershell
git add article_tex/article.tex article_tex/article.pdf README.md `
        CCM-TAD/README.md REVIEWER_STATUS.md AUDIT_REPORT.md `
        COMMIT_PLAN.md GIT_UPLOAD.md
git commit -m "docs: update article and reports with latent and CCM-TAD validation results"
```

## Проверка после коммитов

```powershell
git status --short          # должно быть пусто (кроме игнорируемых .env и outputs)
git log --oneline --stat -18
git ls-files | Select-String -Pattern "__pycache__|\.npz$|kaggle/article/outputs|\.env$"
```

Тесты перед финальным push:

```powershell
$env:PYTHONPATH = "$PWD;$PWD\CCM-TAD"
.\venv\Scripts\python.exe -m pytest tests CCM-TAD\tests -q
```

Ожидаемый итог: 18 логических коммитов, рабочее дерево чистое, в индексе нет
секретов, выходных данных Kaggle, сырых `.npz` и временных файлов LaTeX.
