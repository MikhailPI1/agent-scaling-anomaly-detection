"""RU: сборка Kaggle-пакета и запуск CCM-TAD (dataset + kernels + merge).

Примеры:
    python CCM-TAD/scripts/kaggle_ccm.py --build
    python CCM-TAD/scripts/kaggle_ccm.py --update-dataset
    python CCM-TAD/scripts/kaggle_ccm.py --only smoke
    python CCM-TAD/scripts/kaggle_ccm.py --wave 2 --skip-smoke
    python CCM-TAD/scripts/kaggle_ccm.py --merge-only
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path

CCM_ROOT = Path(__file__).resolve().parents[1]
ROOT = CCM_ROOT.parent
VENDOR = ROOT / "vendor"
if VENDOR.exists():
    sys.path.insert(0, str(VENDOR))
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")


def load_env_file() -> None:
    env_file = ROOT / ".env"
    if not env_file.exists():
        return
    for raw in env_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key in ("KAGGLE_TOKEN", "KAGGLE_API"):
            key = "KAGGLE_API_TOKEN"
        os.environ.setdefault(key, value)


load_env_file()

import ssl  # noqa: E402

from requests.adapters import HTTPAdapter  # noqa: E402

_ORIGINAL_POOL = HTTPAdapter.init_poolmanager


def _pool_with_tls12(self, connections, maxsize=10, block=False, **kwargs):
    context = ssl.create_default_context()
    context.maximum_version = ssl.TLSVersion.TLSv1_2
    kwargs["ssl_context"] = context
    return _ORIGINAL_POOL(self, connections, maxsize, block, **kwargs)


HTTPAdapter.init_poolmanager = _pool_with_tls12

from kaggle.api.kaggle_api_extended import KaggleApi  # noqa: E402

USER = "mikhailpi1"
DATASET_ID = f"{USER}/diplom-code"
DATASET_TITLE = "Diplom code"
PACKAGE = CCM_ROOT / "kaggle"
DATASET_DIR = PACKAGE / "dataset"
KERNELS_DIR = PACKAGE / "kernels"
OUTPUTS = PACKAGE / "outputs"
RESULTS = CCM_ROOT / "results"

BASE_DIRS = ["agents", "evaluation", "experiments", "configs"]
BASE_FILES = ["requirements.txt", "requirements-kaggle.txt"]

# (slug, cell, clusters, seeds, epochs)
KERNEL_SPECS = [
    {
        "slug": "ccm-tad-smoke",
        "cell": "e1b_kc4",
        "clusters": "4",
        "seeds": "0",
        "epochs": 1,
    },
    {
        "slug": "ccm-tad-e1a-m1-4",
        "cell": "e1a_kc2",
        "clusters": "1-4",
        "seeds": "0-9",
        "epochs": 50,
    },
    {
        "slug": "ccm-tad-e1a-m5-8",
        "cell": "e1a_kc2",
        "clusters": "5-8",
        "seeds": "0-9",
        "epochs": 50,
    },
    {
        "slug": "ccm-tad-e1b-m1-4",
        "cell": "e1b_kc4",
        "clusters": "1-4",
        "seeds": "0-9",
        "epochs": 50,
    },
    {
        "slug": "ccm-tad-e1b-m5-8",
        "cell": "e1b_kc4",
        "clusters": "5-8",
        "seeds": "0-9",
        "epochs": 50,
    },
    {
        "slug": "ccm-tad-e1c-m1-4",
        "cell": "e1c_kc8",
        "clusters": "1-4",
        "seeds": "0-9",
        "epochs": 50,
    },
    {
        "slug": "ccm-tad-e1c-m5-8",
        "cell": "e1c_kc8",
        "clusters": "5-8",
        "seeds": "0-9",
        "epochs": 50,
    },
]
FULL_SLUGS = [spec["slug"] for spec in KERNEL_SPECS if spec["slug"] != "ccm-tad-smoke"]

MAIN_TEMPLATE = '''"""Kaggle CCM-TAD job: {slug}."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

INPUT = Path("/kaggle/input/diplom-code")
WORK = Path("/kaggle/working/diplom")
OUT = Path("/kaggle/working/results/CCM-TAD/{slug}")
CELL = "{cell}"
CLUSTERS = "{clusters}"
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
    env["PYTHONPATH"] = str(WORK) + os.pathsep + str(WORK / "CCM-TAD")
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
        "ccm_tad.experiment",
        "--cell",
        CELL,
        "--clusters",
        CLUSTERS,
        "--seeds",
        SEEDS,
        "--epochs",
        str(EPOCHS),
        "--output",
        str(OUT / "metrics.json"),
        "--scores-dir",
        str(OUT / "scores"),
    ]
    print("RUN", " ".join(command), flush=True)
    started = time.time()
    subprocess.run(command, cwd=WORK, env=env, check=True)
    elapsed = time.time() - started
    print(f"DONE {slug} in {{elapsed / 60:.1f}} min", flush=True)
    metrics = OUT / "metrics.json"
    print("metrics", metrics.stat().st_size if metrics.exists() else None, flush=True)


if __name__ == "__main__":
    main()
'''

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


def build_dataset() -> None:
    staging = PACKAGE / "_staging"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    for name in BASE_DIRS:
        shutil.copytree(
            ROOT / name,
            staging / name,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    ccm_target = staging / "CCM-TAD"
    shutil.copytree(
        CCM_ROOT / "ccm_tad",
        ccm_target / "ccm_tad",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    for name in BASE_FILES:
        source = ROOT / name
        if source.exists():
            shutil.copy2(source, staging / name)

    if DATASET_DIR.exists():
        shutil.rmtree(DATASET_DIR)
    shutil.copytree(staging, DATASET_DIR)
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


def build_kernels() -> None:
    KERNELS_DIR.mkdir(parents=True, exist_ok=True)
    for spec in KERNEL_SPECS:
        folder = KERNELS_DIR / spec["slug"]
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "main.py").write_text(
            MAIN_TEMPLATE.format(**spec), encoding="utf-8"
        )
        metadata = dict(METADATA_TEMPLATE)
        metadata["id"] = f"{USER}/{spec['slug']}"
        metadata["title"] = spec["slug"]
        (folder / "kernel-metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"kernel: {spec['slug']}")


def build() -> None:
    build_dataset()
    build_kernels()
    print("готово: dataset + kernels")


def get_api() -> KaggleApi:
    api = KaggleApi()
    api.authenticate()
    return api


def update_dataset(api: KaggleApi) -> None:
    notes = "CCM-TAD package: model, clustering, budget matching, experiment, kernels"
    try:
        api.dataset_create_version(
            str(DATASET_DIR), version_notes=notes, dir_mode="zip"
        )
        print("dataset: new version", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"dataset version failed ({exc}); trying create_new", flush=True)
        api.dataset_create_new(str(DATASET_DIR), dir_mode="zip")
        print("dataset: created", flush=True)


def kernel_status(api: KaggleApi, slug: str) -> str:
    for attempt in range(5):
        try:
            response = api.kernels_status(f"{USER}/{slug}")
            if hasattr(response, "get"):
                return str(response.get("status", "UNKNOWN"))
            return str(getattr(response, "status", "UNKNOWN"))
        except Exception as exc:  # noqa: BLE001
            print(f"status {slug} attempt {attempt + 1}: {exc}", flush=True)
            time.sleep(10)
    return "UNKNOWN"


def push(api: KaggleApi, slug: str) -> None:
    folder = KERNELS_DIR / slug
    for attempt in range(10):
        try:
            api.kernels_push(str(folder), acc="NvidiaTeslaT4")
            print(f"pushed {slug}", flush=True)
            return
        except Exception as exc:  # noqa: BLE001
            print(f"push {slug} attempt {attempt + 1}: {exc}", flush=True)
            time.sleep(60)
    raise RuntimeError(f"failed to push {slug}")


def wait(api: KaggleApi, slug: str, timeout_seconds: int = 12 * 3600) -> str:
    deadline = time.time() + timeout_seconds
    last = None
    while time.time() < deadline:
        current = kernel_status(api, slug)
        if current != last:
            print(f"{slug}: {current}", flush=True)
            last = current
        if any(token in current for token in ("COMPLETE", "ERROR", "CANCEL")):
            target = OUTPUTS / slug
            target.mkdir(parents=True, exist_ok=True)
            try:
                (target / "log.txt").write_text(
                    api.kernels_logs(f"{USER}/{slug}"), encoding="utf-8"
                )
            except Exception as exc:  # noqa: BLE001
                print(f"log {slug}: {exc}", flush=True)
            if "COMPLETE" in current:
                try:
                    api.kernels_output(
                        f"{USER}/{slug}", path=str(target), force=True, quiet=True
                    )
                except Exception as exc:  # noqa: BLE001
                    print(f"output {slug}: {exc}", flush=True)
            return current
        time.sleep(45)
    return "TIMEOUT"


def push_wait(api: KaggleApi, slug: str) -> str:
    push(api, slug)
    result = wait(api, slug)
    print(f"final {slug}: {result}", flush=True)
    return result


def merge_results() -> None:
    if not OUTPUTS.exists():
        print("outputs: нет каталога", flush=True)
        return
    rows_by_key: dict[tuple[str, int, int], dict] = {}
    for path in sorted(OUTPUTS.rglob("metrics.json")):
        if "CCM-TAD" not in path.parts:
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            print(f"skip {path}: {exc}", flush=True)
            continue
        for row in payload.get("results", []):
            key = (
                str(row["cell"]),
                int(row["seed"]),
                int(row["n_clusters"]),
            )
            rows_by_key[key] = row
    rows = [rows_by_key[key] for key in sorted(rows_by_key)]
    cells = sorted({row["cell"] for row in rows})
    payload = {
        "model": "CCM-TAD",
        "n_results": len(rows),
        "cells": cells,
        "results": rows,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    target = RESULTS / "metrics_all.json"
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"merged {len(rows)} rows -> {target}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--update-dataset", action="store_true")
    parser.add_argument("--only", default=None)
    parser.add_argument("--wave", type=int, default=2)
    parser.add_argument("--skip-smoke", action="store_true")
    parser.add_argument("--merge-only", action="store_true")
    parser.add_argument("--wait-only", default=None)
    parser.add_argument("--status", default=None)
    args = parser.parse_args()

    if args.build:
        build()
        return
    if args.merge_only:
        merge_results()
        return

    load_env_file()
    if not os.environ.get("KAGGLE_API_TOKEN") and not (
        Path.home() / ".kaggle" / "kaggle.json"
    ).exists():
        raise SystemExit(
            "нет KAGGLE_API_TOKEN и ~/.kaggle/kaggle.json; положите токен"
        )
    api = get_api()
    if args.status:
        print(args.status, kernel_status(api, args.status), flush=True)
        return
    if args.wait_only:
        print(wait(api, args.wait_only), flush=True)
        return
    if args.update_dataset:
        update_dataset(api)
        return

    if args.only:
        slugs = [args.only]
        if args.only == "smoke":
            slugs = ["ccm-tad-smoke"]
        elif args.only == "full":
            slugs = list(FULL_SLUGS)
    else:
        slugs = ["ccm-tad-smoke", *FULL_SLUGS]

    if args.skip_smoke:
        slugs = [slug for slug in slugs if slug != "ccm-tad-smoke"]

    if "ccm-tad-smoke" in slugs:
        smoke_result = push_wait(api, "ccm-tad-smoke")
        if "COMPLETE" not in smoke_result:
            raise SystemExit("smoke failed; смотри kaggle/outputs/ccm-tad-smoke/log.txt")
        if args.only == "smoke":
            return
        slugs.remove("ccm-tad-smoke")

    for start in range(0, len(slugs), max(1, args.wave)):
        wave = slugs[start : start + max(1, args.wave)]
        for slug in wave:
            push(api, slug)
        for slug in wave:
            result = wait(api, slug)
            if "COMPLETE" not in result:
                print(f"WARNING: {slug} -> {result}", flush=True)
    merge_results()


if __name__ == "__main__":
    main()
