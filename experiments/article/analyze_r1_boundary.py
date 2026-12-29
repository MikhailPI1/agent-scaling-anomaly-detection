"""Граница корреляции R1: парная разность Q(4)-Q(1) при каждом rho.

Считает по сохранённым строкам metrics_all.json (без обучения) парные
разности Q(4)-Q(1), bootstrap-ДИ среднего и Wilcoxon; отдельно не смешивает
это с проверкой Q(4) против значения при rho=0.8.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from evaluation.stats import bh_adjust
from experiments.article._common import load_rows, paired_difference_stats

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_R1 = ROOT / "results" / "article" / "r1_correlation" / "metrics_all.json"
DEFAULT_MAIN = ROOT / "results" / "article" / "metrics_all.json"
DEFAULT_OUT = ROOT / "results" / "article" / "r1_correlation" / "boundary.json"
DEFAULT_MD = ROOT / "results" / "article" / "r1_correlation" / "boundary.md"

RHO_BY_CELL = {
    "r1_e1b_rho005": 0.05,
    "r1_e1b_rho020": 0.2,
    "r1_e1b_rho040": 0.4,
    "r1_e1b_rho060": 0.6,
    "r1_e1b_rho070": 0.7,
    "r1_e1b_rho075": 0.75,
}


def _by_seed(
    rows: list[dict[str, Any]],
    cell: str,
    k: int,
    metric: str,
) -> dict[int, float]:
    result: dict[int, float] = {}
    for row in rows:
        if row.get("cell") != cell:
            continue
        if row.get("strategy", "corr_clusters") != "corr_clusters":
            continue
        if int(row.get("draw", 0)) != 0 or int(row.get("k", 0)) != k:
            continue
        value = row.get("test", {}).get(metric)
        if value is not None and np.isfinite(float(value)):
            result[int(row["seed"])] = float(value)
    return result


def analyze(
    r1_rows: list[dict[str, Any]],
    main_rows: list[dict[str, Any]],
    metric: str,
    n_boot: int,
) -> dict[str, Any]:
    cases: list[dict[str, Any]] = []
    for cell, rho in sorted(RHO_BY_CELL.items(), key=lambda item: item[1]):
        q4 = _by_seed(r1_rows, cell, 4, metric)
        q1 = _by_seed(r1_rows, cell, 1, metric)
        seeds = sorted(set(q4) & set(q1))
        left = [q4[s] for s in seeds]
        right = [q1[s] for s in seeds]
        stats = paired_difference_stats(
            left, right, n_boot=n_boot, seed=777, atol=1e-12
        )
        stats.update(
            {
                "rho": rho,
                "cell": cell,
                "q4_mean": float(np.mean(left)) if left else float("nan"),
                "q1_mean": float(np.mean(right)) if right else float("nan"),
                "q4_minus_q1": stats["delta"],
                "n": len(seeds),
                "seeds": seeds,
            }
        )
        cases.append(stats)

    # Базовая точка rho=0.8 из основной клетки E1b.
    q4 = _by_seed(main_rows, "e1b_kc4", 4, metric)
    q1 = _by_seed(main_rows, "e1b_kc4", 1, metric)
    seeds = sorted(set(q4) & set(q1))
    baseline = paired_difference_stats(
        [q4[s] for s in seeds],
        [q1[s] for s in seeds],
        n_boot=n_boot,
        seed=777,
        atol=1e-12,
    )
    baseline.update(
        {
            "rho": 0.8,
            "cell": "e1b_kc4",
            "q4_mean": float(np.mean([q4[s] for s in seeds])),
            "q1_mean": float(np.mean([q1[s] for s in seeds])),
            "q4_minus_q1": baseline["delta"],
            "n": len(seeds),
            "seeds": seeds,
        }
    )
    cases.append(baseline)
    cases.sort(key=lambda item: item["rho"])

    adjusted = bh_adjust([float(item["p"]) for item in cases])
    for item, p_adj in zip(cases, adjusted):
        item["p_bh"] = float(p_adj)
    return {
        "metric": metric,
        "comparison": "Q(4) - Q(1) по matched seeds; test range_auprc",
        "n_boot": n_boot,
        "cases": cases,
    }


def write_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        "# R1: разность Q(4)-Q(1) при фиксированном rho",
        "",
        "> Парные разности по 10 зёрнам; 95% ДИ — перцентильный бутстреп среднего;",
        "> p — двусторонний Wilcoxon; p_BH — BH по семи значениям rho.",
        "",
        "| rho | Q(4) | Q(1) | Δ=Q(4)-Q(1) | 95% ДИ Δ | p | p_BH | n |",
        "|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    for item in payload["cases"]:
        ci = item["ci95"]
        lines.append(
            f"| {item['rho']:.2f} | {item['q4_mean']:.4f} | "
            f"{item['q1_mean']:.4f} | {item['q4_minus_q1']:+.4f} | "
            f"[{ci[0]:+.4f}; {ci[1]:+.4f}] | {item['p']:.4f} | "
            f"{item['p_bh']:.4f} | {item['n']} |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--r1", default=str(DEFAULT_R1))
    parser.add_argument("--main", default=str(DEFAULT_MAIN))
    parser.add_argument("--metric", default="range_auprc")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--output", default=str(DEFAULT_OUT))
    parser.add_argument("--markdown", default=str(DEFAULT_MD))
    args = parser.parse_args()

    payload = analyze(
        load_rows(Path(args.r1)),
        load_rows(Path(args.main)),
        args.metric,
        args.n_boot,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_markdown(payload, Path(args.markdown))
    print(f"сохранено: {output}")


if __name__ == "__main__":
    main()
