"""Собирает Kaggle-пакет статьи: dataset zip + ядра экспериментов.

Запуск:
    python scripts/build_article_package.py
"""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "kaggle" / "article"
DATASET_DIR = PACKAGE / "dataset"
KERNELS_DIR = PACKAGE / "kernels"
STAGING = PACKAGE / "_staging"

USER = "mikhailpi1"
DATASET_ID = f"{USER}/diplom-code"
DATASET_TITLE = "Diplom code"

CODE_DIRS = [
    "agents",
    "evaluation",
    "experiments",
    "configs",
]
CODE_FILES = [
    "requirements.txt",
    "requirements-kaggle.txt",
]


def build_dataset() -> None:
    if STAGING.exists():
        shutil.rmtree(STAGING)
    STAGING.mkdir(parents=True)
    for name in CODE_DIRS:
        shutil.copytree(
            ROOT / name,
            STAGING / name,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    for name in CODE_FILES:
        source = ROOT / name
        if source.exists():
            shutil.copy2(source, STAGING / name)
    # CCM-TAD нужен ядру R7 (task-matched full-window); кладём только код.
    ccm_source = ROOT / "CCM-TAD" / "ccm_tad"
    if ccm_source.exists():
        shutil.copytree(
            ccm_source,
            STAGING / "CCM-TAD" / "ccm_tad",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )

    # Kaggle монтирует dataset как распакованное дерево, поэтому код кладём
    # в DATASET_DIR напрямую, а не вложенным zip.
    if DATASET_DIR.exists():
        shutil.rmtree(DATASET_DIR)
    shutil.copytree(STAGING, DATASET_DIR)
    (DATASET_DIR / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "title": DATASET_TITLE,
                "id": DATASET_ID,
                "licenses": [{"name": "other"}],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    archive = PACKAGE / "diplom-code.zip"
    if archive.exists():
        archive.unlink()
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(DATASET_DIR.rglob("*")):
            if path.is_file() and path.name != "dataset-metadata.json":
                zf.write(path, path.relative_to(DATASET_DIR).as_posix())
    print(f"dataset: {DATASET_DIR} ({archive.stat().st_size / 1024:.0f} KB zip)")


KERNEL_SPECS = [
    {
        "slug": "article-smoke",
        "title": "Article smoke",
        "config": "configs/article/e1b_kc4.yaml",
        "seeds": "0",
        "epochs": 1,
        "cell": "smoke",
    },
    {
        "slug": "article-e1a-kc2",
        "title": "Article E1a Kc2",
        "config": "configs/article/e1a_kc2.yaml",
        "seeds": "0,1,2,3,4,5,6,7,8,9",
        "epochs": None,
        "cell": "e1a_kc2",
    },
    {
        "slug": "article-e1b-kc4",
        "title": "Article E1b Kc4",
        "config": "configs/article/e1b_kc4.yaml",
        "seeds": "0,1,2,3,4,5,6,7,8,9",
        "epochs": None,
        "cell": "e1b_kc4",
    },
    {
        "slug": "article-e1c-kc8",
        "title": "Article E1c Kc8",
        "config": "configs/article/e1c_kc8.yaml",
        "seeds": "0,1,2,3,4,5,6,7,8,9",
        "epochs": None,
        "cell": "e1c_kc8",
    },
    {
        "slug": "article-e2a-b100k",
        "title": "Article E2a B100k",
        "config": "configs/article/e2a_b100k.yaml",
        "seeds": "0,1,2,3,4,5,6,7,8,9",
        "epochs": None,
        "cell": "e2a_b100k",
    },
    {
        "slug": "article-e2b-b400k",
        "title": "Article E2b B400k",
        "config": "configs/article/e2b_b400k.yaml",
        "seeds": "0,1,2,3,4,5,6,7,8,9",
        "epochs": None,
        "cell": "e2b_b400k",
    },
    {
        "slug": "article-e3a-unequal",
        "title": "Article E3a unequal",
        "config": "configs/article/e3a_unequal.yaml",
        "seeds": "0,1,2,3,4,5,6,7,8,9",
        "epochs": None,
        "cell": "e3a_unequal",
    },
    {
        "slug": "article-e3b-unequal",
        "title": "Article E3b unequal",
        "config": "configs/article/e3b_unequal.yaml",
        "seeds": "0,1,2,3,4,5,6,7,8,9",
        "epochs": None,
        "cell": "e3b_unequal",
    },
]

# Stage A (пункт 2 роадмапа): R5, R3, R2.
STAGE_A_SPECS = [
    {
        "slug": "article-r5-e1c-k16",
        "title": "Article R5 E1c K16",
        "config": "configs/experiments/r5_e1c_k16.yaml",
        "seeds": "0,1,2,3,4,5,6,7,8,9",
        "epochs": None,
        "cell": "r5_e1c_k16",
    },
    {
        "slug": "article-r3-e3a-prop",
        "title": "Article R3 E3a Prop",
        "config": "configs/experiments/r3_e3a_prop.yaml",
        "seeds": "0,1,2,3,4,5,6,7,8,9",
        "epochs": None,
        "cell": "r3_e3a_prop",
    },
    {
        "slug": "article-r3-e3b-prop",
        "title": "Article R3 E3b Prop",
        "config": "configs/experiments/r3_e3b_prop.yaml",
        "seeds": "0,1,2,3,4,5,6,7,8,9",
        "epochs": None,
        "cell": "r3_e3b_prop",
    },
    {
        "slug": "article-r2-e1a-random",
        "title": "Article R2 E1a Random",
        "config": "configs/experiments/r2_e1a_random.yaml",
        "seeds": "0,1,2,3,4,5,6,7,8,9",
        "epochs": None,
        "cell": "r2_e1a_random",
    },
    {
        "slug": "article-r2-e1b-random",
        "title": "Article R2 E1b Random",
        "config": "configs/experiments/r2_e1b_random.yaml",
        "seeds": "0,1,2,3,4,5,6,7,8,9",
        "epochs": None,
        "cell": "r2_e1b_random",
    },
    {
        "slug": "article-r2-e1c-random",
        "title": "Article R2 E1c Random",
        "config": "configs/experiments/r2_e1c_random.yaml",
        "seeds": "0,1,2,3,4,5,6,7,8,9",
        "epochs": None,
        "cell": "r2_e1c_random",
    },
    {
        "slug": "article-r2-e3a-random",
        "title": "Article R2 E3a Random",
        "config": "configs/experiments/r2_e3a_random.yaml",
        "seeds": "0,1,2,3,4,5,6,7,8,9",
        "epochs": None,
        "cell": "r2_e3a_random",
    },
    {
        "slug": "article-r2-e3b-random",
        "title": "Article R2 E3b Random",
        "config": "configs/experiments/r2_e3b_random.yaml",
        "seeds": "0,1,2,3,4,5,6,7,8,9",
        "epochs": None,
        "cell": "r2_e3b_random",
    },
]

R1_SPECS = [
    {
        "slug": f"article-r1-e1b-rho{rho:03d}",
        "title": f"Article R1 E1b Rho{rho:03d}",
        "config": f"configs/experiments/r1_e1b_rho{rho:03d}.yaml",
        "seeds": "0,1,2,3,4,5,6,7,8,9",
        "epochs": None,
        "cell": f"r1_e1b_rho{rho:03d}",
    }
    for rho in (5, 20, 40, 60, 70, 75)
]

R1_AR1_SPECS = [
    {
        "slug": f"article-r1-ar1-e1b-rho{rho:03d}",
        "title": f"Article R1 AR1 E1b Rho{rho:03d}",
        "config": f"configs/experiments/r1_ar1_e1b_rho{rho:03d}.yaml",
        "seeds": "0,1,2,3,4,5,6,7,8,9",
        "epochs": None,
        "cell": f"r1_ar1_e1b_rho{rho:03d}",
    }
    for rho in (5, 20, 40, 60, 70, 75, 80)
]

S2_SPECS = [
    {
        "slug": "article-s2-e3a-equal",
        "title": "Article S2 E3a Equal",
        "config": "configs/experiments/s2_e3a_equal.yaml",
        "seeds": "0,1,2,3,4,5,6,7,8,9",
        "epochs": None,
        "cell": "s2_e3a_equal",
    },
    {
        "slug": "article-s2-e3b-equal",
        "title": "Article S2 E3b Equal",
        "config": "configs/experiments/s2_e3b_equal.yaml",
        "seeds": "0,1,2,3,4,5,6,7,8,9",
        "epochs": None,
        "cell": "s2_e3b_equal",
    },
]

Q6_SPECS = [
    {
        "slug": "article-q6-e1a-balanced",
        "title": "Article Q6 E1a Balanced",
        "config": "configs/experiments/q6_e1a_balanced.yaml",
        "seeds": "0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19",
        "epochs": None,
        "cell": "q6_e1a_balanced",
    },
    {
        "slug": "article-q6-e1b-balanced",
        "title": "Article Q6 E1b Balanced",
        "config": "configs/experiments/q6_e1b_balanced.yaml",
        "seeds": "0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19",
        "epochs": None,
        "cell": "q6_e1b_balanced",
    },
    {
        "slug": "article-q6-e1c-balanced",
        "title": "Article Q6 E1c Balanced",
        "config": "configs/experiments/q6_e1c_balanced.yaml",
        "seeds": "0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19",
        "epochs": None,
        "cell": "q6_e1c_balanced",
    },
]

LATENT_SPECS = [
    {
        "slug": "article-r1-e1b-rho040-z8",
        "title": "Article R1 E1b Rho040 Z8",
        "config": "configs/experiments/r1_e1b_rho040_z8.yaml",
        "seeds": "0,1,2,3,4,5,6,7,8,9",
        "epochs": None,
        "cell": "r1_e1b_rho040_z8",
    },
    {
        "slug": "article-r1-e1b-rho040-z16",
        "title": "Article R1 E1b Rho040 Z16",
        "config": "configs/experiments/r1_e1b_rho040_z16.yaml",
        "seeds": "0,1,2,3,4,5,6,7,8,9",
        "epochs": None,
        "cell": "r1_e1b_rho040_z16",
    },
    {
        "slug": "article-r1-e1b-rho060-z8",
        "title": "Article R1 E1b Rho060 Z8",
        "config": "configs/experiments/r1_e1b_rho060_z8.yaml",
        "seeds": "0,1,2,3,4,5,6,7,8,9",
        "epochs": None,
        "cell": "r1_e1b_rho060_z8",
    },
]

MAIN_TEMPLATE = '''"""Kaggle article {cell}: {title}."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

INPUT = Path("/kaggle/input/diplom-code")
WORK = Path("/kaggle/working/diplom")
CELL = "{cell}"
OUT = Path("/kaggle/working/results/article") / CELL
CONFIG = "{config}"
SEEDS = "{seeds}"
EPOCHS = {epochs}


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
    print(f"DONE {{CELL}} in {{elapsed / 60:.1f}} min", flush=True)
    metrics = OUT / "metrics.json"
    print("metrics", metrics.stat().st_size if metrics.exists() else None, flush=True)


if __name__ == "__main__":
    main()
'''

R7_MAIN_TEMPLATE = '''"""Kaggle article R7: task-matched full-window CCM-TAD on E1a/E1b/E1c."""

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
'''

TUNE_MAIN_TEMPLATE = '''"""Kaggle article Q7: validation-only hyperparameter grid for CCM-TAD."""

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
'''

BASELINES_CPU_TEMPLATE = '''"""Ядро Каггл (процессор): внешние опорные модели для статьи."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

INPUT = Path("/kaggle/input/diplom-code")
WORK = Path("/kaggle/working/diplom")
OUT = Path("/kaggle/working/results/article/baselines")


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

    command = [
        sys.executable,
        "-m",
        "experiments.article.run_baselines",
        "--cells",
        "e1a_kc2,e1b_kc4,e1c_kc8",
        "--seeds",
        "0-9",
        "--output",
        str(OUT / "baselines.json"),
        "--markdown",
        str(OUT / "baselines.md"),
    ]
    print("RUN", " ".join(command), flush=True)
    started = time.time()
    subprocess.run(command, cwd=WORK, env=env, check=True)
    print(f"DONE baselines in {(time.time() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
'''

LSTM_TIME_CPU_TEMPLATE = '''"""Ядро Каггл (процессор): замер времени вывода нашего метода."""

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
'''

CPU_KERNEL_SPECS = [
    {
        "slug": "article-baselines-cpu",
        "title": "Article baselines CPU",
        "kind": "baselines_cpu",
        "enable_gpu": False,
    },
    {
        "slug": "article-lstm-time-cpu",
        "title": "Article LSTM time CPU",
        "kind": "lstm_time_cpu",
        "enable_gpu": False,
    },
]

R7_KERNEL_SPECS = [
    {
        "slug": "article-r7-full-window",
        "title": "Article R7 Full Window",
        "kind": "r7_full_window",
    },
    {
        "slug": "article-r7-full-window-ccm",
        "title": "Article R7 Full Window CCM",
        "kind": "r7_full_window",
    },
]

TUNE_KERNEL_SPECS = [
    {
        "slug": "article-q7-ccm-tune",
        "title": "Article Q7 CCM Tune",
        "kind": "q7_ccm_tune",
    },
]

METADATA_TEMPLATE = {
    "id": "",
    "title": "",
    "code_file": "main.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": "true",
    "enable_gpu": "true",
    "enable_internet": "false",
    "machine_shape": "NvidiaTeslaT4",
    "dataset_sources": [DATASET_ID],
    "competition_sources": [],
    "kernel_sources": [],
    "model_sources": [],
}


def all_kernel_specs() -> list[dict]:
    """Единая таблица всех Kaggle-ядер (код, metadata и режим запуска)."""

    return [
        *KERNEL_SPECS,
        *STAGE_A_SPECS,
        *R1_SPECS,
        *R1_AR1_SPECS,
        *S2_SPECS,
        *Q6_SPECS,
        *LATENT_SPECS,
        *CPU_KERNEL_SPECS,
        *R7_KERNEL_SPECS,
        *TUNE_KERNEL_SPECS,
    ]


def render_kernel(spec: dict) -> tuple[str, str]:
    """RU: Возвращает (main.py, kernel-metadata.json) для спецификации ядра."""

    kind = spec.get("kind", "h10")
    if kind in ("h10",):
        main_code = MAIN_TEMPLATE.format(
            cell=spec["cell"],
            title=spec["title"],
            config=spec["config"],
            seeds=spec["seeds"],
            epochs=repr(spec["epochs"]),
        )
    elif kind == "baselines_cpu":
        main_code = BASELINES_CPU_TEMPLATE
    elif kind == "lstm_time_cpu":
        main_code = LSTM_TIME_CPU_TEMPLATE
    elif kind == "r7_full_window":
        main_code = R7_MAIN_TEMPLATE
    elif kind == "q7_ccm_tune":
        main_code = TUNE_MAIN_TEMPLATE
    else:
        raise ValueError(f"Неизвестный тип Kaggle-ядра: {kind!r}")

    metadata = dict(METADATA_TEMPLATE)
    metadata["id"] = f"{USER}/{spec['slug']}"
    metadata["title"] = spec["title"]
    if spec.get("enable_gpu") is False:
        metadata["enable_gpu"] = "false"
        metadata.pop("machine_shape", None)
    return main_code, json.dumps(metadata, ensure_ascii=False, indent=2)


def build_kernels() -> None:
    KERNELS_DIR.mkdir(parents=True, exist_ok=True)
    for spec in all_kernel_specs():
        folder = KERNELS_DIR / spec["slug"]
        folder.mkdir(parents=True, exist_ok=True)
        main_code, metadata_json = render_kernel(spec)
        (folder / "main.py").write_text(main_code, encoding="utf-8")
        (folder / "kernel-metadata.json").write_text(
            metadata_json,
            encoding="utf-8",
        )
        print(f"kernel: {folder}")


def main() -> None:
    build_dataset()
    build_kernels()
    print("готово: dataset + ядра")


if __name__ == "__main__":
    main()
