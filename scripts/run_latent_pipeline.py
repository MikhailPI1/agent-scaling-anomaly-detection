"""Оркестратор эксперимента латентной ёмкости (R1 latent)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import scripts.article_kaggle as ak
from experiments.article import analyze_r1_latent

SLUGS = ak.LATENT_CELL_SLUGS
OUTPUTS = ak.OUTPUTS
LATENT_OUTPUT = ak.LATENT_OUTPUT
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
    except Exception as exc:  # noqa: BLE001
        log(f"download failed {slug}: {exc}")
    return False


def try_push(api, slug: str) -> bool:
    try:
        response = api.kernels_push(str(KERNELS / slug), acc="NvidiaTeslaT4")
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
    LATENT_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    LATENT_OUTPUT.write_text(
        json.dumps(
            {"n_results": len(rows), "cells": list(SLUGS), "results": rows},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    log(f"merged {len(rows)} rows -> {LATENT_OUTPUT}; counts={counts}")
    analyze_r1_latent.main()


def main() -> None:
    api = ak.KaggleApi()
    api.authenticate()
    done = {slug for slug in SLUGS.values() if metrics_ready(slug)}
    launched_at: dict[str, float] = {}
    seen_active: set[str] = set()
    log(f"start; already local={sorted(done)}")
    while len(done) < len(SLUGS):
        statuses = {slug: status_of(api, slug) for slug in SLUGS.values()}
        now = time.time()
        pending = [slug for slug in SLUGS.values() if slug not in done]
        active = sum(1 for slug in pending if slug in launched_at)
        for slug in pending:
            status = statuses[slug]
            if slug not in launched_at:
                if active < 2 and try_push(api, slug):
                    launched_at[slug] = now
                    active += 1
                continue
            if any(tag in status for tag in ("RUNNING", "QUEUED")):
                seen_active.add(slug)
            if "COMPLETE" in status and (
                slug in seen_active or now - launched_at[slug] > 900
            ):
                if download(api, slug):
                    done.add(slug)
            elif "ERROR" in status or "CANCEL" in status:
                log(f"{slug} failed with status {status}")
        log(f"statuses={ {s: st[:90] for s, st in statuses.items()} }")
        if len(done) < len(SLUGS):
            time.sleep(60)
    log("all latent local; merge/analyze")
    merge_and_analyze()


if __name__ == "__main__":
    main()
