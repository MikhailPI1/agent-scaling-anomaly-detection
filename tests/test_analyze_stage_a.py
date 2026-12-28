"""Быстрые тесты analysis Stage A на синтетических строках метрик."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from experiments.article import analyze_stage_a as stage


def _row(cell: str, seed: int, k: int, strategy: str, draw: int, value: float) -> dict:
    return {
        "cell": cell,
        "seed": seed,
        "k": k,
        "strategy": strategy,
        "draw": draw,
        "test": {"range_auprc": value},
        "budget": {"total_parameters": 100000, "target_parameters": 100000},
    }


def _fake_data(n_seeds: int = 4) -> tuple[list[dict], list[dict], list[dict]]:
    rng = np.random.default_rng(0)
    stage_rows: list[dict] = []
    for seed in range(n_seeds):
        for k in range(1, 17):
            value = 0.05 + 0.01 * k if k <= 8 else 0.13 - 0.005 * (k - 8)
            stage_rows.append(
                _row("r5_e1c_k16", seed, k, "corr_clusters", 0, value + rng.normal(0, 0.001))
            )
    for cell in stage.MAIN_CELL_BY_R3:
        for seed in range(n_seeds):
            for k in range(1, 9):
                value = 0.11 if k == 4 else 0.08
                stage_rows.append(
                    _row(cell, seed, k, "corr_clusters", 0, value + rng.normal(0, 0.001))
                )
    for cell, kc in stage.KC_BY_R2.items():
        for seed in range(n_seeds):
            stage_rows.append(_row(cell, seed, kc, "corr_clusters", 0, 0.15 + rng.normal(0, 0.002)))
            stage_rows.append(_row(cell, seed, kc, "oracle", 0, 0.15 + rng.normal(0, 0.002)))
            for draw in range(3):
                stage_rows.append(
                    _row(cell, seed, kc, "random_groups_sized", draw, 0.10 + rng.normal(0, 0.002))
                )
    main_rows: list[dict] = []
    for cell, kc in (
        ("e1a_kc2", 2),
        ("e1b_kc4", 4),
        ("e1c_kc8", 8),
        ("e3a_unequal", 4),
        ("e3b_unequal", 4),
    ):
        for seed in range(n_seeds):
            for k in range(1, 9):
                value = 0.13 if k == kc else 0.08
                main_rows.append(
                    _row(cell, seed, k, "corr_clusters", 0, value + rng.normal(0, 0.001))
                )
    r7_rows = [
        {"cell": cell, "seed": seed, "n_clusters": kc, "test": {"range_auprc": 0.10}}
        for cell, kc in (("e1a_kc2", 2), ("e1b_kc4", 4), ("e1c_kc8", 8))
        for seed in range(n_seeds)
    ]
    return stage_rows, main_rows, r7_rows


def test_analyze_stage_a_end_to_end(tmp_path: Path) -> None:
    stage_rows, main_rows, r7_rows = _fake_data()
    stage_path = tmp_path / "stage_a.json"
    main_path = tmp_path / "main.json"
    r7_path = tmp_path / "r7.json"
    out_path = tmp_path / "summary.json"
    md_path = tmp_path / "summary.md"
    stage_path.write_text(json.dumps({"results": stage_rows}), encoding="utf-8")
    main_path.write_text(json.dumps({"results": main_rows}), encoding="utf-8")
    r7_path.write_text(json.dumps({"results": r7_rows}), encoding="utf-8")

    import sys

    argv = [
        "analyze_stage_a",
        "--stage-a-metrics", str(stage_path),
        "--main-metrics", str(main_path),
        "--r7-metrics", str(r7_path),
        "--output", str(out_path),
        "--markdown", str(md_path),
        "--n-boot", "50",
    ]
    old = sys.argv
    try:
        sys.argv = argv
        stage.main()
    finally:
        sys.argv = old

    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["r5"]["bootstrap_argmax"]["best_k"] == 8
    assert payload["r3"]["cells"]["r3_e3a_prop"]["bootstrap_argmax"]["best_k"] == 4
    assert payload["r2"]["cells"]["r2_e1a_random"]["n_seeds"] == 4
    for cell in stage.KC_BY_R2:
        info = payload["r2"]["cells"][cell]
        assert "p_bh" in info
        assert 0.0 <= info["p_bh"] <= 1.0
        assert info["p_bh"] >= info["p_wilcoxon"] - 1e-12
    markdown = md_path.read_text(encoding="utf-8")
    assert "R5" in markdown
    assert "p(BH)" in markdown
