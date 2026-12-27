# Загрузка репозитория Article в Git

Папка `Article` готовится к публикации как отдельный Git-репозиторий.
Точная последовательность логических коммитов с командами `git add` приведена
в `COMMIT_PLAN.md` (13 базовых коммитов + 5 коммитов по опциональным
направлениям, всего 18).

## 1. Подготовка репозитория

Открыть PowerShell в папке `Article`:

```powershell
cd C:\Users\andre\Desktop\Article
git init -b main
```

Проверить, что Git видит только нужные файлы (`.env` и крупные артефакты должны
быть проигнорированы через `.gitignore`):

```powershell
git status --short
```

При необходимости указать автора:

```powershell
git config user.name "Михаил Пивоваров"
git config user.email "your-email@example.com"
```

## 2. Коммиты

Выполнять по порядку команды из разделов 1–13 файла `COMMIT_PLAN.md`.
Краткая последовательность сообщений:

1. `chore: initialize repository, Python environment and license`
2. `feat: add MAS anomaly detector, block generator and metrics`
3. `feat: add CCM-TAD adaptation and evaluation results`
4. `feat: add article, Stage A, R1, Stage 2 and Q6 configs`
5. `feat: add experiment runners, analyses and Kaggle kernels`
6. `feat: add Kaggle build and experiment orchestration scripts`
7. `feat: add base article results and Stage A/B artifacts`
8. `feat: add R1 correlation robustness and mechanism results`
9. `feat: add Stage 2 weighted-aggregation results on unequal blocks`
10. `feat: add balanced anomaly-type experiment results`
11. `feat: add task-matched full-window CCM-TAD results`
12. `test: add unit tests and Stage A/Q6 configuration checks`
13. `docs: update article with new results and add experiment documentation`
14. `fix: restore deterministic anomaly stream in normal mode`
15. `feat: add validation-only CCM-TAD sequential and M-selection analysis`
16. `feat: add latent-capacity intervention experiment`
17. `feat: add validation-only CCM-TAD hyperparameter tuning`
18. `docs: update article and reports with latent and CCM-TAD validation results`

## 3. Привязка удалённого репозитория и push

Создать пустой репозиторий на GitHub/GitLab (без README, `.gitignore` и лицензии),
затем выполнить:

```powershell
git remote add origin https://github.com/<USERNAME>/<REPOSITORY>.git
git push -u origin main
```

Если remote уже настроен:

```powershell
git remote set-url origin https://github.com/<USERNAME>/<REPOSITORY>.git
git push -u origin main
```

Если в удалённом репозитории уже есть история (например, README):

```powershell
git pull --rebase origin main
git push -u origin main
```

## 4. Проверка результата

```powershell
git status --short
git log --oneline --stat -18
git ls-files | Select-String -Pattern "__pycache__|\.npz$|kaggle/article/outputs|\.env$"
```

Ожидаемый итог: 18 логических коммитов, чистое рабочее дерево; в индексе нет
`.env`, `kaggle/article/outputs`, `kaggle/article/dataset`, `kaggle/article/_staging`,
`vendor`, `results/**/*.npz`, `__pycache__` и временных файлов LaTeX.
