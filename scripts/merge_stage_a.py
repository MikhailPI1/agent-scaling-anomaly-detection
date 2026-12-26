"""Merge downloaded Stage A Kaggle outputs into results/article/stage_a."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "kaggle" / "article" / "outputs"
RESULTS = ROOT / "results" / "article"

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


def main() -> None:
    rows: list[dict] = []
    counts: dict[str, int] = {}
    for cell, slug in STAGE_A_CELL_SLUGS.items():
        found = list((OUTPUTS / slug).rglob("metrics.json"))
        if not found:
            print(f"missing metrics for {cell} ({slug})")
            continue
        payload = json.loads(found[0].read_text(encoding="utf-8"))
        cell_rows = list(payload.get("results", []))
        cell_dir = RESULTS / cell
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
    target = RESULTS / "stage_a" / "metrics_all.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(
            {
                "n_results": len(rows),
                "cells": list(STAGE_A_CELL_SLUGS),
                "results": rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print("merged", len(rows), "rows ->", target)
    for cell, count in counts.items():
        print(f"  {cell}: {count}")


if __name__ == "__main__":
    main()
