"""Kaggle article R7: task-matched full-window CCM-TAD on E1a/E1b/E1c."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

INPUT = Path("/kaggle/input/diplom-code")
WORK = Path("/kaggle/working/diplom")
OUT = Path("/kaggle/working/results/article/r7_full_window")
CELLS = (("e1a_kc2", "2"), ("e1b_kc4", "4"), ("e1c_kc8", "8"))
SEEDS = "0,1,2,3,4,5,6,7,8,9"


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
    env["PYTHONPATH"] = os.pathsep.join([str(WORK), str(WORK / "CCM-TAD")])
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"

    import torch

    print("torch", torch.__version__, "cuda", torch.cuda.is_available(), flush=True)
    if torch.cuda.is_available():
        print("gpu", torch.cuda.get_device_name(0), flush=True)
        torch.backends.cudnn.benchmark = True

    started = time.time()
    for cell, clusters in CELLS:
        cell_out = OUT / cell
        cell_out.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable,
            "-m",
            "ccm_tad.experiment",
            "--cell",
            cell,
            "--clusters",
            clusters,
            "--seeds",
            SEEDS,
            "--task",
            "full_window",
            "--output",
            str(cell_out / "metrics.json"),
            "--scores-dir",
            str(cell_out / "scores"),
        ]
        print("RUN", " ".join(command), flush=True)
        subprocess.run(command, cwd=WORK, env=env, check=True)
    print(f"DONE R7 in {(time.time() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
