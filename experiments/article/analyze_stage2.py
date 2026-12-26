"""Stage 2: E3a/E3b equal allocation, full K=1..8, channel-weighted aggregation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from agents.synthetic import generate_h1_data
from evaluation.stats import bootstrap_ci
from experiments.article.analyze_stage_b import (
    calibration_stats,
    fast_range_pr_auc,
    fast_select_threshold,
    weighted_score,
)
from experiments.common import load_config

ROOT = Path(__file__).resolve().parents[2]
STAGE2 = ROOT / "results" / "article" / "stage2" / "metrics_all.json"
OUTPUTS = ROOT / "kaggle" / "article" / "outputs"
OUT_DIR = ROOT / "results" / "article" / "stage2"
CELLS = {
    "s2_e3a_equal": {
        "slug": "article-s2-e3a-equal",
        "config": ROOT / "configs" / "experiments" / "s2_e3a_equal.yaml",
    },
    "s2_e3b_equal": {
        "slug": "article-s2-e3b-equal",
        "config": ROOT / "configs" / "experiments" / "s2_e3b_equal.yaml",
    },
}
SCHEMES = ("agent_mean", "channel_weighted", "channel_weighted_calibrated", "sqrt_channel")


def load_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return list(json.loads(path.read_text(encoding="utf-8")).get("results", []))


def mean_std(values: list[float]) -> tuple[float, float]:
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if arr.size == 0:
        return float("nan"), float("nan")
    return float(arr.mean()), (float(arr.std(ddof=1)) if arr.size > 1 else 0.0)


def paired(left: list[float], right: list[float]) -> dict[str, Any]:
    from scipy.stats import wilcoxon

    x = np.asarray(left, dtype=float)
    y = np.asarray(right, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    d = x[mask] - y[mask]
    if d.size == 0:
        return {"n": 0, "delta": float("nan"), "ci95": [float("nan")] * 2, "p": float("nan")}
    if np.all(np.abs(d) < 1e-15):
        p = 1.0
    else:
        try:
            p = float(wilcoxon(d).pvalue)
        except ValueError:
            p = float("nan")
    ci = bootstrap_ci(d, n_boot=2000, seed=61)
    return {
        "n": int(d.size),
        "delta": float(d.mean()),
        "ci95": [float(ci[0]), float(ci[1])],
        "p": p,
    }


def main() -> None:
    rows = load_rows(STAGE2)
    result: dict[str, Any] = {"metric": "range_auprc", "cells": {}}
    data_cache: dict[tuple[str, int], dict[str, Any]] = {}
    for cell, info in CELLS.items():
        cell_rows = [
            r for r in rows
            if r.get("cell") == cell
            and r.get("strategy", "corr_clusters") == "corr_clusters"
            and int(r.get("draw", 0)) == 0
        ]
        if not cell_rows:
            result["cells"][cell] = {"status": "no data"}
            continue
        config = load_config(info["config"])
        by_scheme: dict[str, dict[str, dict[str, list[float]]]] = {
            scheme: {"test": {}, "validation": {}}
            for scheme in SCHEMES
        }
        seed_values: dict[tuple[int, int], dict[str, float]] = {}
        for row in cell_rows:
            seed = int(row["seed"])
            k = int(row["k"])
            key = (cell, seed)
            if key not in data_cache:
                data_cache[key] = generate_h1_data(config, seed)
            data = data_cache[key]
            y_val = np.asarray(data["validation"]["y"])
            y_test = np.asarray(data["test"]["y"])
            path = (
                OUTPUTS
                / info["slug"]
                / "results"
                / "article"
                / cell
                / "scores"
                / f"seed{seed}_k{k}_corr_clusters_draw0.npz"
            )
            with np.load(path) as payload:
                agent_val = np.asarray(payload["agent_scores_validation"], dtype=float)
                agent_test = np.asarray(payload["agent_scores_test"], dtype=float)
            groups = row["grouping"]["groups"]
            sizes = np.asarray([len(g) for g in groups], dtype=float)
            weights = {
                "agent_mean": np.ones(len(sizes)) / len(sizes),
                "channel_weighted": sizes / sizes.sum(),
                "sqrt_channel": np.sqrt(sizes) / np.sqrt(sizes).sum(),
            }
            cal = calibration_stats(agent_val, y_val)
            scores = {}
            for scheme, weight in weights.items():
                sv = weighted_score(agent_val, weight)
                st = weighted_score(agent_test, weight)
                scores[scheme] = (sv, st)
            sv = weighted_score(agent_val, weights["channel_weighted"], calibration=cal)
            st = weighted_score(agent_test, weights["channel_weighted"], calibration=cal)
            scores["channel_weighted_calibrated"] = (sv, st)
            seed_values.setdefault((seed, k), {})
            for scheme, (sv, st) in scores.items():
                q_test = fast_range_pr_auc(y_test, st)
                q_val = fast_range_pr_auc(y_val, sv)
                by_scheme[scheme]["test"].setdefault(str(k), []).append(q_test)
                by_scheme[scheme]["validation"].setdefault(str(k), []).append(q_val)
                seed_values[(seed, k)][scheme] = q_test
        cell_result: dict[str, Any] = {"schemes": {}}
        for scheme in SCHEMES:
            q_table: dict[str, Any] = {}
            for k, values in sorted(
                by_scheme[scheme]["test"].items(), key=lambda kv: int(kv[0])
            ):
                mean, std = mean_std(values)
                q_table[k] = {"mean": mean, "std": std, "n": len(values)}
            val_table: dict[str, float] = {
                k: mean_std(values)[0]
                for k, values in sorted(
                    by_scheme[scheme]["validation"].items(), key=lambda kv: int(kv[0])
                )
            }
            best_k = max(q_table, key=lambda k: q_table[k]["mean"])
            val_best = max(val_table, key=lambda k: val_table[k])
            cell_result["schemes"][scheme] = {
                "q_by_k": q_table,
                "validation_q_by_k": val_table,
                "best_k": int(best_k),
                "best_q": q_table[best_k]["mean"],
                "validation_best_k": int(val_best),
                "validation_best_q": val_table[val_best],
            }
        seeds = sorted({int(r["seed"]) for r in cell_rows})
        for k in (1, 4):
            left = [seed_values[(s, k)]["channel_weighted"] for s in seeds]
            right = [seed_values[(s, k)]["agent_mean"] for s in seeds]
            cell_result[f"paired_weighted_minus_mean_k{k}"] = paired(left, right)
            left_c = [seed_values[(s, k)]["channel_weighted_calibrated"] for s in seeds]
            cell_result[f"paired_calibrated_minus_mean_k{k}"] = paired(left_c, right)
        result["cells"][cell] = cell_result
        print(f"{cell}: done", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# Stage 2 — E3a/E3b, equal allocation, channel-weighted агрегация",
        "",
    ]
    for cell, info in result["cells"].items():
        if info.get("status"):
            lines += [f"## {cell}: {info['status']}", ""]
            continue
        lines += [f"## {cell}", ""]
        lines += [
            "| K | agent mean | channel-weighted | calibrated | sqrt |",
            "|---:|---:|---:|---:|---:|",
        ]
        ks = sorted(info["schemes"]["agent_mean"]["q_by_k"], key=int)
        for k in ks:
            lines.append(
                "| "
                + k
                + " | "
                + " | ".join(
                    f"{info['schemes'][scheme]['q_by_k'][k]['mean']:.4f}"
                    for scheme in SCHEMES
                )
                + " |"
            )
        for scheme in SCHEMES:
            s = info["schemes"][scheme]
            lines.append(
                f"- **{scheme}**: K*={s['best_k']}, Q={s['best_q']:.4f}; "
                f"val-K*={s['validation_best_k']}"
            )
        for key in ("paired_weighted_minus_mean_k4", "paired_calibrated_minus_mean_k4"):
            p = info[key]
            lines.append(
                f"- {key}: Δ={p['delta']:+.4f}, "
                f"CI [{p['ci95'][0]:+.4f}; {p['ci95'][1]:+.4f}], p={p['p']:.4f}"
            )
        lines.append("")
    (OUT_DIR / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("saved", OUT_DIR / "summary.json", OUT_DIR / "summary.md")


if __name__ == "__main__":
    main()
