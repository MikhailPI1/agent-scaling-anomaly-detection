"""Оркестратор Stage 2: дождаться слотов, запустить E3a/E3b equal, скачать, слить, проанализировать."""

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

SLUGS = ak.S2_CELL_SLUGS
OUTPUTS = ak.OUTPUTS
S2_OUTPUT = ak.S2_OUTPUT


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
        log(f"downloaded {slug}, but metrics.json missing")
    except Exception as exc:  # noqa: BLE001
        log(f"download failed {slug}: {exc}")
    return False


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
    S2_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    S2_OUTPUT.write_text(
        json.dumps(
            {"n_results": len(rows), "cells": list(SLUGS), "results": rows},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    log(f"merged {len(rows)} rows -> {S2_OUTPUT}; counts={counts}")
    subprocess.run(
        [sys.executable, "-u", "-X", "utf8", "-m", "experiments.article.analyze_stage2"],
        cwd=ROOT,
        check=False,
    )
    log("analyze_stage2 finished")


def main() -> None:
    api = ak.KaggleApi()
    api.authenticate()
    done = {slug for slug in SLUGS.values() if metrics_ready(slug)}
    log(f"start; already local={sorted(done)}")

    # Сначала при необходимости создаём и отправляем ядра. push() сам ждёт
    # освобождения GPU-слота при лимите 2 одновременных сессий.
    for cell, slug in SLUGS.items():
        if slug in done:
            continue
        status = status_of(api, slug)
        if "Permission" in status or "Not Found" in status or status.startswith("ERR:"):
            log(f"kernels {slug}: not created yet -> push (may wait for GPU slot)")
            ak.push(api, slug)
            log(f"pushed {slug}")
        else:
            log(f"kernels {slug}: already exists, status={status}")

    slugs = list(SLUGS.values())
    while len(done) < len(slugs):
        for slug in slugs:
            if slug in done:
                continue
            status = status_of(api, slug)
            log(f"{slug}: {status[:120]}")
            if "COMPLETE" in status:
                if download(api, slug):
                    done.add(slug)
            elif any(tag in status for tag in ("ERROR", "CANCEL")):
                log(f"FAILED {slug}: {status[:200]}")
        if len(done) < len(slugs):
            time.sleep(60)
    log("all stage2 local; merge/analyze")
    merge_and_analyze()


if __name__ == "__main__":
    main()
