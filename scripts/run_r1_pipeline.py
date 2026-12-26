"""Оркестратор R1: дождаться running-ядер, поставить оставшиеся, скачать, слить, проанализировать."""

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

SLUGS = ak.R1_CELL_SLUGS
OUTPUTS = ak.OUTPUTS
R1_OUTPUT = ak.R1_OUTPUT
# rho5 and rho020 were already pushed and are running/queued; rho040/060 are pending.
PENDING = [
    SLUGS["r1_e1b_rho040"],
    SLUGS["r1_e1b_rho060"],
]
ACTIVE = [
    SLUGS["r1_e1b_rho005"],
    SLUGS["r1_e1b_rho020"],
]
DONE: set[str] = set()
PUSHED: set[str] = set(ACTIVE)
FAILED: dict[str, str] = {}


def log(message: str) -> None:
    print(time.strftime("%Y-%m-%d %H:%M:%S"), message, flush=True)


def status_of(api, slug: str) -> str:
    try:
        response = api.kernels_status(f"{ak.USER}/{slug}")
        if hasattr(response, "get"):
            return str(response.get("status", "UNKNOWN"))
        return str(getattr(response, "status", "UNKNOWN"))
    except Exception as exc:  # noqa: BLE001
        return f"ERROR:{exc}"


def download(api, slug: str) -> None:
    target = OUTPUTS / slug
    target.mkdir(parents=True, exist_ok=True)
    try:
        (target / "log.txt").write_text(
            api.kernels_logs(f"{ak.USER}/{slug}"), encoding="utf-8"
        )
    except Exception as exc:  # noqa: BLE001
        log(f"log {slug}: {exc}")
    try:
        api.kernels_output(f"{ak.USER}/{slug}", path=str(target), force=True, quiet=True)
        log(f"downloaded {slug} -> {target}")
    except Exception as exc:  # noqa: BLE001
        log(f"output {slug}: {exc}")


def merge_and_analyze() -> None:
    rows: list[dict] = []
    counts: dict[str, int] = {}
    for cell, slug in SLUGS.items():
        found = list((OUTPUTS / slug).rglob("metrics.json"))
        if not found:
            log(f"merge: no metrics for {cell} ({slug})")
            continue
        payload = json.loads(found[0].read_text(encoding="utf-8"))
        cell_rows = list(payload.get("results", []))
        cell_dir = ak.RESULTS / cell
        cell_dir.mkdir(parents=True, exist_ok=True)
        (cell_dir / "metrics.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        for row in cell_rows:
            row = dict(row)
            row["cell"] = cell
            rows.append(row)
        counts[cell] = len(cell_rows)
    R1_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    R1_OUTPUT.write_text(
        json.dumps(
            {
                "n_results": len(rows),
                "cells": list(SLUGS),
                "results": rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    log(f"merged {len(rows)} rows -> {R1_OUTPUT}; counts={counts}")
    for module in (
        "experiments.article.analyze_r1",
        "experiments.article.analyze_r1_mechanism",
    ):
        subprocess.run(
            [sys.executable, "-u", "-X", "utf8", "-m", module],
            cwd=ROOT,
            check=False,
        )
        log(f"{module} finished")


def main() -> None:
    api = ak.KaggleApi()
    api.authenticate()
    log(f"start active={ACTIVE} pending={PENDING}")
    while len(DONE) + len(FAILED) < len(SLUGS):
        statuses = {slug: status_of(api, slug) for slug in list(ACTIVE) + PENDING}
        log(f"statuses={statuses}")
        # push pending while session slots are available
        active_running = sum(
            1
            for slug in PUSHED
            if slug not in DONE
            and slug not in FAILED
            and any(tag in statuses.get(slug, "") for tag in ("RUNNING", "QUEUED"))
        )
        while PENDING and active_running < 2:
            slug = PENDING.pop(0)
            try:
                ak.push(api, slug)
                PUSHED.add(slug)
                ACTIVE.append(slug)
                active_running += 1
                log(f"pushed pending {slug}")
            except Exception as exc:  # noqa: BLE001
                log(f"push failed {slug}: {exc}")
                PENDING.insert(0, slug)
                break
        for slug in list(ACTIVE):
            if slug in DONE or slug in FAILED:
                continue
            status = statuses.get(slug) or status_of(api, slug)
            if "COMPLETE" in status:
                download(api, slug)
                DONE.add(slug)
            elif any(tag in status for tag in ("ERROR", "CANCEL")):
                log(f"FAILED {slug}: {status}")
                download(api, slug)
                FAILED[slug] = status
            elif "COMPLETE" in status:
                pass
        if len(DONE) + len(FAILED) < len(SLUGS):
            time.sleep(60)
    log(f"finished done={sorted(DONE)} failed={FAILED}")
    if len(DONE) == len(SLUGS):
        merge_and_analyze()


if __name__ == "__main__":
    main()
