"""Сравнение white и AR(1)-шума в серии R1 (E1b, K_c=4)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from evaluation.stats import bh_adjust
from experiments.article._common import load_rows, paired_difference_stats

ROOT = Path(__file__).resolve().parents[2]
WHITE_R1 = ROOT / "results" / "article" / "r1_correlation" / "metrics_all.json"
WHITE_MAIN = ROOT / "results" / "article" / "metrics_all.json"
AR1_R1 = ROOT / "results" / "article" / "r1_ar1" / "metrics_all.json"
OUT_DIR = ROOT / "results" / "article" / "r1_ar1"

AR1_CELL_BY_RHO = {
    0.05: "r1_ar1_e1b_rho005",
    0.2: "r1_ar1_e1b_rho020",
    0.4: "r1_ar1_e1b_rho040",
    0.6: "r1_ar1_e1b_rho060",
    0.7: "r1_ar1_e1b_rho070",
    0.75: "r1_ar1_e1b_rho075",
    0.8: "r1_ar1_e1b_rho080",
}
WHITE_CELL_BY_RHO = {
    0.05: "r1_e1b_rho005",
    0.2: "r1_e1b_rho020",
    0.4: "r1_e1b_rho040",
    0.6: "r1_e1b_rho060",
    0.7: "r1_e1b_rho070",
    0.75: "r1_e1b_rho075",
    0.8: "e1b_kc4",
}


def values_by_seed_k(
    rows: list[dict[str, Any]],
    cell: str,
    metric: str,
) -> dict[int, dict[int, float]]:
    result: dict[int, dict[int, float]] = {}
    for row in rows:
        if row.get("cell") != cell:
            continue
        if row.get("strategy", "corr_clusters") != "corr_clusters":
            continue
        if int(row.get("draw", 0)) != 0:
            continue
        value = row.get("test", {}).get(metric)
        if value is None or not np.isfinite(float(value)):
            continue
        result.setdefault(int(row["k"]), {})[int(row["seed"])] = float(value)
    return result


def summarize_cell(
    rows: list[dict[str, Any]],
    cell: str,
    metric: str,
) -> dict[str, Any]:
    by_k_seed = values_by_seed_k(rows, cell, metric)
    q_by_k: dict[str, dict[str, float]] = {}
    best_k = None
    best_value = float("-inf")
    for k in sorted(by_k_seed):
        vals = list(by_k_seed[k].values())
        mean = float(np.mean(vals))
        std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        q_by_k[str(k)] = {"mean": mean, "std": std, "n": len(vals)}
        if mean > best_value:
            best_value, best_k = mean, k
    q4 = by_k_seed.get(4, {})
    q1 = by_k_seed.get(1, {})
    seeds = sorted(set(q4) & set(q1))
    diff = paired_difference_stats(
        [q4[s] for s in seeds],
        [q1[s] for s in seeds],
        n_boot=2000,
        seed=1001,
        atol=1e-12,
    )
    return {
        "cell": cell,
        "q_by_k": q_by_k,
        "best_k": best_k,
        "best_q": best_value if best_k is not None else float("nan"),
        "q4_minus_q1": diff,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--white-r1", default=str(WHITE_R1))
    parser.add_argument("--white-main", default=str(WHITE_MAIN))
    parser.add_argument("--ar1", default=str(AR1_R1))
    parser.add_argument("--metric", default="range_auprc")
    parser.add_argument("--output-dir", default=str(OUT_DIR))
    args = parser.parse_args()

    white_rows = [
        *load_rows(Path(args.white_r1), missing_ok=True),
        *load_rows(Path(args.white_main), missing_ok=True),
    ]
    ar1_rows = load_rows(Path(args.ar1))
    cases: dict[str, Any] = {}
    for rho in sorted(AR1_CELL_BY_RHO):
        white = summarize_cell(white_rows, WHITE_CELL_BY_RHO[rho], args.metric)
        ar1 = summarize_cell(ar1_rows, AR1_CELL_BY_RHO[rho], args.metric)
        cases[str(rho)] = {"rho": rho, "white": white, "ar1": ar1}
    # BH по семи rho для сравнения Q(4)-Q(1) внутри AR1.
    p_values = [cases[str(r)]["ar1"]["q4_minus_q1"]["p"] for r in sorted(AR1_CELL_BY_RHO)]
    adjusted = bh_adjust(p_values)
    for rho, p_adj in zip(sorted(AR1_CELL_BY_RHO), adjusted):
        cases[str(rho)]["ar1"]["q4_minus_q1"]["p_bh"] = float(p_adj)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "metric": args.metric,
        "cases": cases,
        "note": "AR1 и white — разные реализации генератора; сравнение по matched rho и seed.",
    }
    (out_dir / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    lines = [
        "# R1: white vs AR(1)-шум",
        "",
        "| rho | K* white | K* ar1 | Q(4)-Q(1) white [95% ДИ] | Q(4)-Q(1) ar1 [95% ДИ]; p_BH |",
        "|---:|---:|---:|---|---|",
    ]
    for rho in sorted(AR1_CELL_BY_RHO):
        item = cases[str(rho)]
        w = item["white"]["q4_minus_q1"]
        a = item["ar1"]["q4_minus_q1"]
        lines.append(
            f"| {rho:.2f} | {item['white']['best_k']} | {item['ar1']['best_k']} | "
            f"{w['delta']:+.4f} [{w['ci95'][0]:+.4f};{w['ci95'][1]:+.4f}] | "
            f"{a['delta']:+.4f} [{a['ci95'][0]:+.4f};{a['ci95'][1]:+.4f}]; {a.get('p_bh', float('nan')):.4f} |"
        )
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"сохранено: {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
