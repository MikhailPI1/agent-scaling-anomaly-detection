"""Слить доступные результаты Q6 (может быть частично, без e1c при квоте)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "kaggle" / "article" / "outputs"
RESULTS = ROOT / "results" / "article"
MAPPING = {
    "q6_e1a_balanced": "article-q6-e1a-balanced",
    "q6_e1b_balanced": "article-q6-e1b-balanced",
    "q6_e1c_balanced": "article-q6-e1c-balanced",
}


def main() -> None:
    rows: list[dict] = []
    counts: dict[str, int] = {}
    for cell, slug in MAPPING.items():
        found = list((OUTPUTS / slug).rglob("metrics.json"))
        if not found:
            print("missing", cell, slug)
            continue
        payload = json.loads(found[0].read_text(encoding="utf-8"))
        cell_rows = list(payload.get("results", []))
        cell_dir = RESULTS / cell
        cell_dir.mkdir(parents=True, exist_ok=True)
        (cell_dir / "metrics.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        for row in cell_rows:
            row = dict(row)
            row["cell"] = cell
            rows.append(row)
        counts[cell] = len(cell_rows)
    target = RESULTS / "q6" / "metrics_all.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(
            {"n_results": len(rows), "cells": list(MAPPING), "results": rows},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print("merged", len(rows), "rows ->", target, counts)
    subprocess.run(
        [sys.executable, "-u", "-X", "utf8", "-m", "experiments.article.analyze_q6_balanced"],
        cwd=ROOT,
        check=False,
    )


if __name__ == "__main__":
    main()
