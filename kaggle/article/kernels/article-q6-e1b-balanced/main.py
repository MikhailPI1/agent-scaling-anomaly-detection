"""Kaggle article q6_e1b_balanced: Article Q6 E1b Balanced."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

INPUT = Path("/kaggle/input/diplom-code")
WORK = Path("/kaggle/working/diplom")
CELL = "q6_e1b_balanced"
OUT = Path("/kaggle/working/results/article") / CELL
CONFIG = "configs/experiments/q6_e1b_balanced.yaml"
SEEDS = "0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19"
EPOCHS = None


def prepare_workdir() -> None:
    shutil.rmtree(WORK, ignore_errors=True)
    WORK.mkdir(parents=True, exist_ok=True)
    candidates = [INPUT, *sorted(Path("/kaggle/input").glob("*"))]
    for candidate in candidates:
        if (candidate / "agents").is_dir():
            print("project root", candidate, flush=True)
            shutil.copytree(candidate, WORK, dirs_exist_ok=True)
            return
    for agents in Path("/kaggle/input").rglob("agents"):
        if agents.is_dir():
            print("project root", agents.parent, flush=True)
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

    import torch

    print("torch", torch.__version__, "cuda", torch.cuda.is_available(), flush=True)
    if torch.cuda.is_available():
        print("gpu", torch.cuda.get_device_name(0), flush=True)
        torch.backends.cudnn.benchmark = True

    command = [
        sys.executable,
        "-m",
        "experiments.h10.run_h10",
        "--config",
        CONFIG,
        "--seed-list",
        SEEDS,
        "--output",
        str(OUT / "metrics.json"),
        "--scores-dir",
        str(OUT / "scores"),
    ]
    if EPOCHS is not None:
        command.extend(["--epochs", str(EPOCHS)])
    print("RUN", " ".join(command), flush=True)
    started = time.time()
    subprocess.run(command, cwd=WORK, env=env, check=True)
    elapsed = time.time() - started
    print(f"DONE {CELL} in {elapsed / 60:.1f} min", flush=True)
    metrics = OUT / "metrics.json"
    print("metrics", metrics.stat().st_size if metrics.exists() else None, flush=True)


if __name__ == "__main__":
    main()
