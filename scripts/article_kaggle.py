"""Оркестратор Kaggle-прогонов статьи (E1/E2/E3).

Требует KAGGLE_API_TOKEN (или ~/.kaggle/kaggle.json).

    python scripts/article_kaggle.py --dataset
    python scripts/article_kaggle.py --only article-smoke
    python scripts/article_kaggle.py --wave 2
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor"
if VENDOR.exists():
    sys.path.insert(0, str(VENDOR))
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")


def load_env_file() -> None:
    """RU: подхватить .env (KAGGLE_TOKEN -> KAGGLE_API_TOKEN), не печатая значения."""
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
    """RU: api.kaggle.com в этой сети рвёт TLS 1.3; фиксируем 1.2."""
    context = ssl.create_default_context()
    context.maximum_version = ssl.TLSVersion.TLSv1_2
    kwargs["ssl_context"] = context
    return _ORIGINAL_POOL(self, connections, maxsize, block, **kwargs)


HTTPAdapter.init_poolmanager = _pool_with_tls12

from kaggle.api.kaggle_api_extended import KaggleApi  # noqa: E402

PACKAGE = ROOT / "kaggle" / "article"
DATASET_DIR = PACKAGE / "dataset"
KERNELS = PACKAGE / "kernels"
OUTPUTS = PACKAGE / "outputs"
RESULTS = ROOT / "results" / "article"
POLL_SECONDS = 60

USER = "mikhailpi1"
DATASET_ID = f"{USER}/diplom-code"

# Явное соответствие: slug Kaggle-ядра -> имя клетки в metrics_all.json.
# Имя клетки должно совпадать с configs/article/<cell>.yaml и analysis-скриптами.
CELL_SLUGS = {
    "e1a_kc2": "article-e1a-kc2",
    "e1b_kc4": "article-e1b-kc4",
    "e1c_kc8": "article-e1c-kc8",
    "e2a_b100k": "article-e2a-b100k",
    "e2b_b400k": "article-e2b-b400k",
    "e3a_unequal": "article-e3a-unequal",
    "e3b_unequal": "article-e3b-unequal",
}
CELLS = list(CELL_SLUGS)

# Stage A (пункт 2 роудмапа): R5 (E1c K=1..16), R3 (proportional E3a/E3b),
# R2 (size-preserving random на K=Kc). Их метрики сливаются в отдельный файл,
# чтобы не менять основные 560 строк статьи.
STAGE_A_CELL_SLUGS = {
    "r5_e1c_k16": "article-r5-e1c-k16",
    "r3_e3a_prop": "article-r3-e3a-prop",
    "r3_e3b_prop": "article-r3-e3b-prop",
    "r2_e1a_random": "article-r2-e1a-random",
    "r2_e1b_random": "article-r2-e1b-random",
    "r2_e1c_random": "article-r2-e1c-random",
    "r2_e3a_random": "article-r2-e3a-random",
    "r2_e3b_random": "article-r2-e3b-random",
}
STAGE_A_OUTPUT = RESULTS / "stage_a" / "metrics_all.json"
R7_SLUG = "article-r7-full-window-ccm"
R7_OUTPUT = RESULTS / "r7_full_window" / "metrics_all.json"
R1_CELL_SLUGS = {
    "r1_e1b_rho005": "article-r1-e1b-rho5",
    "r1_e1b_rho020": "article-r1-e1b-rho020",
    "r1_e1b_rho040": "article-r1-e1b-rho040",
    "r1_e1b_rho060": "article-r1-e1b-rho060",
    "r1_e1b_rho070": "article-r1-e1b-rho070",
    "r1_e1b_rho075": "article-r1-e1b-rho075",
}
R1_OUTPUT = RESULTS / "r1_correlation" / "metrics_all.json"
R1_AR1_CELL_SLUGS = {
    f"r1_ar1_e1b_rho{rho:03d}": f"article-r1-ar1-e1b-rho{rho:03d}"
    for rho in (5, 20, 40, 60, 70, 75, 80)
}
R1_AR1_OUTPUT = RESULTS / "r1_ar1" / "metrics_all.json"
S2_CELL_SLUGS = {
    "s2_e3a_equal": "article-s2-e3a-equal",
    "s2_e3b_equal": "article-s2-e3b-equal",
}
S2_OUTPUT = RESULTS / "stage2" / "metrics_all.json"
Q6_CELL_SLUGS = {
    "q6_e1a_balanced": "article-q6-e1a-balanced",
    "q6_e1b_balanced": "article-q6-e1b-balanced",
    "q6_e1c_balanced": "article-q6-e1c-balanced",
}
Q6_OUTPUT = RESULTS / "q6" / "metrics_all.json"
LATENT_CELL_SLUGS = {
    "r1_e1b_rho040_z8": "article-r1-e1b-rho040-z8",
    "r1_e1b_rho040_z16": "article-r1-e1b-rho040-z16",
    "r1_e1b_rho060_z8": "article-r1-e1b-rho060-z8",
}
LATENT_OUTPUT = RESULTS / "r1_latent" / "metrics_all.json"


def status(api: KaggleApi, kernel: str) -> str:
    for attempt in range(5):
        try:
            response = api.kernels_status(kernel)
            if hasattr(response, "get"):
                return str(response.get("status", "UNKNOWN"))
            return str(getattr(response, "status", "UNKNOWN"))
        except Exception as exc:  # noqa: BLE001
            print(f"status {kernel} attempt {attempt + 1}: {exc}", flush=True)
            time.sleep(10)
    return "UNKNOWN"


def wait(api: KaggleApi, kernel: str, timeout_seconds: int = 12 * 3600) -> str:
    deadline = time.time() + timeout_seconds
    last = None
    while time.time() < deadline:
        current = status(api, kernel)
        if current != last:
            print(f"{kernel}: {current}", flush=True)
            last = current
        if any(token in current for token in ("COMPLETE", "ERROR", "CANCEL")):
            target = OUTPUTS / kernel.split("/")[-1]
            target.mkdir(parents=True, exist_ok=True)
            try:
                (target / "log.txt").write_text(
                    api.kernels_logs(kernel), encoding="utf-8"
                )
            except Exception as exc:  # noqa: BLE001
                print(f"log {kernel}: {exc}", flush=True)
            if "COMPLETE" in current:
                try:
                    api.kernels_output(kernel, path=str(target), force=True, quiet=True)
                except Exception as exc:  # noqa: BLE001
                    print(f"output {kernel}: {exc}", flush=True)
            return current
        time.sleep(POLL_SECONDS)
    return "TIMEOUT"


def _push_error(response: object) -> str | None:
    if response is None:
        return None
    for attr in ("error", "_error"):
        value = getattr(response, attr, None)
        if value:
            return str(value)
    if isinstance(response, dict) and response.get("error"):
        return str(response["error"])
    return None


def push(api: KaggleApi, slug: str) -> None:
    folder = KERNELS / slug
    for attempt in range(120):
        try:
            response = api.kernels_push(str(folder), acc="NvidiaTeslaT4")
        except Exception as exc:  # noqa: BLE001
            print(f"push {slug} attempt {attempt + 1}: {exc}", flush=True)
            time.sleep(60)
            continue
        error = _push_error(response)
        if not error:
            print(f"pushed {slug}", flush=True)
            return
        print(f"push {slug} rejected: {error}", flush=True)
        if "Maximum batch GPU session count" in error:
            time.sleep(60)
            continue
        raise RuntimeError(f"Kaggle rejected kernel {slug}: {error}")
    raise RuntimeError(f"failed to push {slug}")


def update_dataset(api: KaggleApi) -> None:
    notes = "article package: score dump + event metrics + E1/E2/E3 configs"
    try:
        api.dataset_create_version(
            str(DATASET_DIR), version_notes=notes, dir_mode="zip"
        )
        print("dataset: new version", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"dataset version failed ({exc}); trying create_new", flush=True)
        api.dataset_create_new(str(DATASET_DIR), dir_mode="zip")
        print("dataset: created", flush=True)


def merge(
    cells: list[str] | None = None,
    *,
    cell_slugs: dict[str, str] | None = None,
    output_path: Path | None = None,
) -> None:
    mapping = CELL_SLUGS if cell_slugs is None else cell_slugs
    rows: list[dict] = []
    selected = list(mapping) if cells is None else list(cells)
    for cell in selected:
        slug = mapping[cell]
        found = list((OUTPUTS / slug.replace("/", "_")).rglob("metrics.json"))
        if not found:
            print(f"merge: no metrics for {slug}", flush=True)
            continue
        payload = json.loads(found[0].read_text(encoding="utf-8"))
        cell_dir = RESULTS / cell
        cell_dir.mkdir(parents=True, exist_ok=True)
        (cell_dir / "metrics.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        for row in payload.get("results", []):
            row = dict(row)
            row["cell"] = cell
            rows.append(row)
    combined = {
        "n_results": len(rows),
        "cells": selected,
        "results": rows,
    }
    target = output_path or (RESULTS / "metrics_all.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(combined, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"merged {len(rows)} rows -> {target}", flush=True)


def merge_r7() -> None:
    rows: list[dict] = []
    cells: list[str] = []
    for path in sorted((OUTPUTS / R7_SLUG).rglob("metrics.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        cell = str(payload.get("cell") or path.parent.name)
        if cell not in cells:
            cells.append(cell)
        cell_dir = RESULTS / "r7_full_window" / cell
        cell_dir.mkdir(parents=True, exist_ok=True)
        (cell_dir / "metrics.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        for row in payload.get("results", []):
            row = dict(row)
            row["cell"] = cell
            rows.append(row)
    R7_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    R7_OUTPUT.write_text(
        json.dumps(
            {
                "n_results": len(rows),
                "cells": cells,
                "task": "full_window",
                "results": rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"merged R7 {len(rows)} rows -> {R7_OUTPUT}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", action="store_true", help="обновить dataset")
    parser.add_argument(
        "--dataset-only", action="store_true", help="только обновить dataset и выйти"
    )
    parser.add_argument("--only", default=None, help="один slug ядра")
    parser.add_argument("--wave", type=int, default=2, help="сколько ядер параллельно")
    parser.add_argument("--skip-smoke", action="store_true")
    parser.add_argument("--merge-only", action="store_true")
    parser.add_argument(
        "--stage-a",
        action="store_true",
        help="запустить/смерджить эксперименты Stage A (R5, R3, R2) "
        "в results/article/stage_a/metrics_all.json",
    )
    parser.add_argument(
        "--wait-only",
        default=None,
        help="только ждать указанное ядро, не пушить",
    )
    parser.add_argument(
        "--r7",
        action="store_true",
        help="запустить/скачать/смерджить R7 (task-matched full-window CCM-TAD)",
    )
    parser.add_argument(
        "--r1",
        action="store_true",
        help="запустить/смерджить R1 (within_corr grid на E1b)",
    )
    parser.add_argument(
        "--r1-ar1",
        action="store_true",
        help="запустить/смерджить R1 AR1 (within_corr grid с AR(1)-шумом)",
    )
    parser.add_argument(
        "--s2",
        action="store_true",
        help="запустить/смерджить Stage 2 (E3a/E3b equal full grid)",
    )
    parser.add_argument(
        "--q6",
        action="store_true",
        help="запустить/смерджить Q6 (сбалансированные по типам аномалии)",
    )
    parser.add_argument(
        "--latent",
        action="store_true",
        help="запустить/смерджить эксперимент латентной ёмкости (R1 latent)",
    )
    parser.add_argument(
        "--r7-push-only",
        action="store_true",
        help="только отправить ядро R7 без ожидания",
    )
    parser.add_argument(
        "--r7-merge-only",
        action="store_true",
        help="только слить уже скачанные результаты R7",
    )
    parser.add_argument(
        "--push-only",
        action="store_true",
        help="только отправить выбранные ядра, не ожидая",
    )
    args = parser.parse_args()

    load_env_file()
    if not os.environ.get("KAGGLE_API_TOKEN") and not (
        Path.home() / ".kaggle" / "kaggle.json"
    ).exists():
        raise SystemExit(
            "нет KAGGLE_API_TOKEN и ~/.kaggle/kaggle.json; положите токен"
        )
    api = KaggleApi()
    api.authenticate()

    if args.stage_a:
        cell_slugs = STAGE_A_CELL_SLUGS
        output_path = STAGE_A_OUTPUT
    elif args.r1:
        cell_slugs = R1_CELL_SLUGS
        output_path = R1_OUTPUT
    elif args.r1_ar1:
        cell_slugs = R1_AR1_CELL_SLUGS
        output_path = R1_AR1_OUTPUT
    elif args.s2:
        cell_slugs = S2_CELL_SLUGS
        output_path = S2_OUTPUT
    elif args.q6:
        cell_slugs = Q6_CELL_SLUGS
        output_path = Q6_OUTPUT
    elif args.latent:
        cell_slugs = LATENT_CELL_SLUGS
        output_path = LATENT_OUTPUT
    else:
        cell_slugs = CELL_SLUGS
        output_path = None

    if args.merge_only:
        merge(cell_slugs=cell_slugs, output_path=output_path)
        return
    if args.wait_only:
        result = wait(api, f"{USER}/{args.wait_only}")
        print("final", result)
        return
    if args.dataset:
        update_dataset(api)
    if args.dataset_only:
        return

    if args.r7_merge_only:
        merge_r7()
        return
    if args.r7_push_only:
        push(api, R7_SLUG)
        return
    if args.r7:
        push(api, R7_SLUG)
        result = wait(api, f"{USER}/{R7_SLUG}")
        print("r7 final", result, flush=True)
        if "COMPLETE" in result:
            merge_r7()
        else:
            raise SystemExit(f"R7 failed: {result}")
        return

    if args.only:
        if args.only == "smoke":
            smoke_only = True
            slugs: list[str] = []
        elif args.only in cell_slugs:
            smoke_only = False
            slugs = [cell_slugs[args.only]]
        else:
            raise SystemExit(
                f"неизвестное ядро {args.only!r}; доступны: smoke, "
                + ", ".join(cell_slugs)
            )
    else:
        smoke_only = False
        slugs = [cell_slugs[cell] for cell in cell_slugs]
    if args.skip_smoke:
        smoke_only = False

    # Smoke всегда первым и отдельно: если код сломан, не тратим квоту.
    if not smoke_only and not args.skip_smoke:
        push(api, "article-smoke")
        smoke_status = wait(api, f"{USER}/article-smoke")
        if "COMPLETE" not in smoke_status:
            raise SystemExit("smoke failed; see log")
    if smoke_only:
        return
    if args.push_only:
        for slug in slugs:
            push(api, slug)
        return

    for start in range(0, len(slugs), max(1, args.wave)):
        wave = slugs[start : start + max(1, args.wave)]
        for slug in wave:
            push(api, slug)
        for slug in wave:
            result = wait(api, f"{USER}/{slug}")
            if "COMPLETE" not in result:
                print(f"WARNING: {slug} -> {result}; продолжаем", flush=True)
    merge(cell_slugs=cell_slugs, output_path=output_path)


if __name__ == "__main__":
    main()
