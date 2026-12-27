"""Kaggle article Q7: validation-only hyperparameter grid for CCM-TAD."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

INPUT = Path("/kaggle/input/diplom-code")
WORK = Path("/kaggle/working/diplom")
OUT = Path("/kaggle/working/results/article/q7_ccm_tuning/metrics.json")
CELLS = "e1a_kc2,e1b_kc4,e1c_kc8"
SEEDS = "0-9"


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
    OUT.parent.mkdir(parents=True, exist_ok=True)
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

    command = [
        sys.executable,
        "-m",
        "ccm_tad.tune",
        "--cells",
        CELLS,
        "--seeds",
        SEEDS,
        "--output",
        str(OUT),
    ]
    print("RUN", " ".join(command), flush=True)
    started = time.time()
    subprocess.run(command, cwd=WORK, env=env, check=True)
    print(f"DONE Q7 tune in {(time.time() - started) / 60:.1f} min", flush=True)
    print("metrics", OUT.stat().st_size if OUT.exists() else None, flush=True)


if __name__ == "__main__":
    main()
