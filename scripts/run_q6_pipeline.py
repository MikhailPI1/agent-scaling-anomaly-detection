"""Оркестратор Q6: неблокирующе запускает 3 ядра, скачивает, сливает, анализирует."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import scripts.article_kaggle as ak

SLUGS = ak.Q6_CELL_SLUGS
OUTPUTS = ak.OUTPUTS
Q6_OUTPUT = ak.Q6_OUTPUT
KERNELS = ak.KERNELS


def log(message: str) -> None:
    print(time.strftime("%Y-%m-%d %H:%M:%S"), message, flush=True)


def status_of(api, slug: str) -> str:
    try:
        response = api.kernels_status(f"{ak.USER}/{slug}")
        if hasattr(response, "get"):
            return str(response.get("status", "UNKNOWN"))
        return str(getattr(response, "status", "UNKNOWN"))
    except Exception as exc:  # noqa: BLE001
        return f"ERR:{exc}"


def metrics_ready(slug: str) -> bool:
    return bool(list((OUTPUTS / slug).rglob("metrics.json")))


def download(api, slug: str) -> bool:
    target = OUTPUTS / slug
    target.mkdir(parents=True, exist_ok=True)
    try:
        api.kernels_output(f"{ak.USER}/{slug}", path=str(target), force=True, quiet=True)
        if metrics_ready(slug):
            log(f"downloaded {slug}")
            return True
        log(f"downloaded {slug}, metrics missing")
    except Exception as exc:  # noqa: BLE001
        log(f"download failed {slug}: {exc}")
    return False


def try_push(api, slug: str) -> bool:
    folder = KERNELS / slug
    try:
        response = api.kernels_push(str(folder), acc="NvidiaTeslaT4")
    except Exception as exc:  # noqa: BLE001
        log(f"push {slug} exception: {exc}")
        return False
    error = ak._push_error(response)
    if error:
        log(f"push {slug} rejected: {error[:160]}")
        return False
    log(f"pushed {slug}")
    return True


def merge_and_analyze() -> None:
    rows: list[dict] = []
    counts: dict[str, int] = {}
    for cell, slug in SLUGS.items():
        found = list((OUTPUTS / slug).rglob("metrics.json"))
        if not found:
            log(f"merge: no metrics for {cell}")
            continue
        payload = json.loads(found[0].read_text(encoding="utf-8"))
        cell_rows = list(payload.get("results", []))
        cell_dir = ak.RESULTS / cell
        cell_dir.mkdir(parents=True, exist_ok=True)
        (cell_dir / "metrics.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        for row in cell_rows:
            row = dict(row)
            row["cell"] = cell
            rows.append(row)
        counts[cell] = len(cell_rows)
    Q6_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    Q6_OUTPUT.write_text(
        json.dumps(
            {"n_results": len(rows), "cells": list(SLUGS), "results": rows},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    log(f"merged {len(rows)} rows -> {Q6_OUTPUT}; counts={counts}")
    subprocess.run(
        [sys.executable, "-u", "-X", "utf8", "-m", "experiments.article.analyze_q6_balanced"],
        cwd=ROOT,
        check=False,
    )
    log("analyze_q6_balanced finished")


def main() -> None:
    api = ak.KaggleApi()
    api.authenticate()
    done = {slug for slug in SLUGS.values() if metrics_ready(slug)}
    launched = set()
    log(f"start; already local={sorted(done)}")
    while len(done) < len(SLUGS):
        statuses: dict[str, str] = {}
        for slug in SLUGS.values():
            statuses[slug] = status_of(api, slug)
        active = sum(
            1 for slug, status in statuses.items()
            if any(tag in status for tag in ("RUNNING", "QUEUED", "COMPLETE"))
            and slug not in done
        )
        for slug in SLUGS.values():
            if slug in done:
                continue
            status = statuses[slug]
            if "COMPLETE" in status:
                if download(api, slug):
                    done.add(slug)
                continue
            if any(tag in status for tag in ("ERROR", "CANCEL")) and "Permission" not in status:
                log(f"FAILED {slug}: {status[:160]}")
                continue
            not_created = (
                "Permission" in status or "Not Found" in status or status.startswith("ERR:")
            )
            if not_created and slug not in launched and active < 2:
                if try_push(api, slug):
                    launched.add(slug)
                    active += 1
        log(f"statuses={ {slug: status[:80] for slug, status in statuses.items()} }")
        if len(done) < len(SLUGS):
            time.sleep(60)
    log("all q6 local; merge/analyze")
    merge_and_analyze()


if __name__ == "__main__":
    main()
