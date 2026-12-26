"""Ядро Каггл (процессор): замер времени вывода нашего метода."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

INPUT = Path("/kaggle/input/diplom-code")
WORK = Path("/kaggle/working/diplom")
OUT = Path("/kaggle/working/results/article")


def prepare_workdir() -> None:
    shutil.rmtree(WORK, ignore_errors=True)
    WORK.mkdir(parents=True, exist_ok=True)
    candidates = [INPUT, *sorted(Path("/kaggle/input").glob("*"))]
    for candidate in candidates:
        if (candidate / "agents").is_dir():
            shutil.copytree(candidate, WORK, dirs_exist_ok=True)
            return
    for agents in Path("/kaggle/input").rglob("agents"):
        if agents.is_dir():
            shutil.copytree(agents.parent, WORK, dirs_exist_ok=True)
            return
    raise FileNotFoundError("diplom-code not found in /kaggle/input")


def main() -> None:
    prepare_workdir()
    OUT.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(WORK)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    command = [sys.executable, "-m", "experiments.article.measure_lstm_time"]
    print("RUN", " ".join(command), flush=True)
    started = time.time()
    subprocess.run(command, cwd=WORK, env=env, check=True)
    print(f"DONE in {(time.time() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
