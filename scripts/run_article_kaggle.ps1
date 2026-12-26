# Запуск Kaggle-пайплайна статьи.
# Использует системный Python 3.11.

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$env:PYTHONUTF8 = "1"
$env:PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION = "python"

py -3.11 scripts/article_kaggle.py @args
