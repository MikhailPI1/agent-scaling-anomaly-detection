"""Анализ R1: Q(K) и восстановление блоков при разных within_corr (E1b, Kc=4)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wilcoxon

from evaluation.stats import bootstrap_ci

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "results" / "article" / "r1_correlation" / "metrics_all.json"
DEFAULT_MAIN = ROOT / "results" / "article" / "metrics_all.json"
DEFAULT_OUT = ROOT / "results" / "article" / "r1_correlation" / "summary.json"
DEFAULT_MD = ROOT / "results" / "article" / "r1_correlation" / "summary.md"
METRIC = "range_auprc"
RHO_CELLS = [
    (0.05, "r1_e1b_rho005"),
    (0.2, "r1_e1b_rho020"),
    (0.4, "r1_e1b_rho040"),
    (0.6, "r1_e1b_rho060"),
    (0.7, "r1_e1b_rho070"),
    (0.75, "r1_e1b_rho075"),
    (0.8, "e1b_kc4"),
]
TRUE_LABELS = [0, 0, 1, 1, 2, 2, 3, 3]


def load_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    return list(payload.get("results", []))


def group_ari(groups: list[list[int]]) -> float:
    labels = [0] * 8
    for group_index, group in enumerate(groups):
        for channel in group:
            if 0 <= int(channel) < 8:
                labels[int(channel)] = group_index
    # adjusted Rand index for two partitions of 8 items
    from sklearn.metrics import adjusted_rand_score

    return float(adjusted_rand_score(TRUE_LABELS, labels))


def mean_std(values: list[float]) -> tuple[float, float]:
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if arr.size == 0:
        return float("nan"), float("nan")
    return float(arr.mean()), (float(arr.std(ddof=1)) if arr.size > 1 else 0.0)


def paired(a: list[float], b: list[float]) -> dict[str, Any]:
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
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
    ci = bootstrap_ci(d, n_boot=2000, seed=51)
    return {"n": int(d.size), "delta": float(d.mean()), "ci95": [float(ci[0]), float(ci[1])], "p": p}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--main", default=str(DEFAULT_MAIN))
    parser.add_argument("--output", default=str(DEFAULT_OUT))
    parser.add_argument("--markdown", default=str(DEFAULT_MD))
    args = parser.parse_args()

    r1_rows = load_rows(Path(args.input))
    main_rows = load_rows(Path(args.main))
    rows = r1_rows + main_rows
    cells: dict[str, Any] = {}
    for rho, cell in RHO_CELLS:
        cell_rows = [
            r for r in rows
            if r.get("cell") == cell
            and r.get("strategy", "corr_clusters") == "corr_clusters"
            and int(r.get("draw", 0)) == 0
        ]
        if not cell_rows:
            cells[cell] = {"rho": rho, "status": "no data"}
            continue
        by_k: dict[int, list[float]] = {}
        ari_by_k: dict[int, list[float]] = {}
        preserved_ratio_by_k: dict[int, list[float]] = {}
        for row in cell_rows:
            k = int(row["k"])
            value = row.get("test", {}).get(METRIC)
            if value is not None and np.isfinite(float(value)):
                by_k.setdefault(k, []).append(float(value))
        seed_map: dict[int, dict[int, float]] = {}
        for row in cell_rows:
            k = int(row["k"])
            seed = int(row["seed"])
            value = row.get("test", {}).get(METRIC)
            if value is not None and np.isfinite(float(value)):
                seed_map.setdefault(seed, {})[k] = float(value)
        q_table: dict[str, Any] = {}
        for k, values in sorted(by_k.items()):
            mean, std = mean_std(values)
            q_table[str(k)] = {"mean": mean, "std": std, "n": len(values)}
        for row in cell_rows:
            k = int(row["k"])
            groups = row.get("grouping", {}).get("groups")
            if groups:
                ari_by_k.setdefault(k, []).append(group_ari(groups))
                preserved = row.get("grouping", {}).get("preserved_correlation")
                total = row.get("grouping", {}).get("total_correlation")
                expected = row.get("grouping", {}).get("expected_random_preserved")
                if preserved is not None and total and total > 0:
                    preserved_ratio_by_k.setdefault(k, []).append(
                        float(preserved) / float(total)
                    )
        best_k = max(q_table, key=lambda k: q_table[k]["mean"])
        q1 = q_table.get("1", {}).get("mean")
        q4 = q_table.get("4", {}).get("mean")
        ari4 = mean_std(ari_by_k.get(4, []))[0]
        preserved4 = mean_std(preserved_ratio_by_k.get(4, []))[0]
        cells[cell] = {
            "rho": rho,
            "q_by_k": q_table,
            "best_k": int(best_k),
            "best_q": q_table[best_k]["mean"],
            "q1": q1,
            "q4": q4,
            "delta_kc_minus_monolith": (
                float(q4 - q1) if q1 is not None and q4 is not None else float("nan")
            ),
            "ari_k4": ari4,
            "preserved_share_k4": preserved4,
            "seed_q": {str(s): {str(k): v for k, v in ks.items()} for s, ks in seed_map.items()},
        }

    # paired comparisons vs rho=0.8 at K=4 and K=1
    baseline = cells.get("e1b_kc4", {})
    base_seed = baseline.get("seed_q", {})
    for cell, info in cells.items():
        if "seed_q" not in info:
            continue
        seed_values = info.pop("seed_q")
        # keep seed_q in separate dict below? restore for output
        info["seed_q"] = seed_values
        for k in (1, 4):
            left = []
            right = []
            for seed, vals in seed_values.items():
                other = base_seed.get(seed, {})
                if str(k) in vals and str(k) in other:
                    left.append(vals[str(k)])
                    right.append(other[str(k)])
            if left:
                info[f"vs_rho08_k{k}"] = paired(left, right)

    payload = {"metric": METRIC, "cells": cells}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# R1 — зависимость Q(K) и восстановления блоков от within_corr",
        "",
        "> E1b: Kc=4, D=8, K=1..8, 10 seeds; rho=0.8 — основная клетка статьи.",
        "",
        "| rho | K* | Q(K*) | Q(1) | Q(4) | Q(4)−Q(1) | ARI при K=4 | preserved share при K=4 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rho, cell in RHO_CELLS:
        info = cells.get(cell, {})
        if info.get("status"):
            lines.append(f"| {rho} | — | нет данных | | | | | |")
            continue
        lines.append(
            f"| {rho} | {info['best_k']} | {info['best_q']:.4f} | "
            f"{info['q1']:.4f} | {info['q4']:.4f} | "
            f"{info['delta_kc_minus_monolith']:+.4f} | {info['ari_k4']:.3f} | "
            f"{info['preserved_share_k4']:.3f} |"
        )
    lines += ["", "Парные сравнения с rho=0.8 (по зёрнам):", ""]
    for rho, cell in RHO_CELLS:
        info = cells.get(cell, {})
        if "vs_rho08_k4" in info:
            k4 = info["vs_rho08_k4"]
            lines.append(
                f"- rho={rho}: ΔQ(4)={k4['delta']:+.4f}, "
                f"CI [{k4['ci95'][0]:+.4f}; {k4['ci95'][1]:+.4f}], p={k4['p']:.4f}"
            )
    Path(args.markdown).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("saved", output, args.markdown)


if __name__ == "__main__":
    main()
