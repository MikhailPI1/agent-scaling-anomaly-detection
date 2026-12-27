"""Q7 sensitivity: последовательная оценка CCM-TAD с выбором alpha только по validation.

Применяется к сохранённым score task-matched CCM-TAD (R7, полное окно).
Официальная реализация выбирает alpha по test-меткам; здесь alpha выбирается
по validation event-PR-AUC, после чего score s_t оценивается на test без утечки.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wilcoxon

from agents.synthetic import generate_h1_data
from evaluation.stats import bootstrap_ci
from experiments.article.analyze_r1_mechanism import fast_range_pr_auc
from experiments.common import load_config

ROOT = Path(__file__).resolve().parents[2]
R7_METRICS = ROOT / "results" / "article" / "r7_full_window" / "metrics_all.json"
MAIN_METRICS = ROOT / "results" / "article" / "metrics_all.json"
OUTPUTS = ROOT / "kaggle" / "article" / "outputs"
OUT_JSON = ROOT / "results" / "article" / "r7_full_window" / "sequential_summary.json"
OUT_MD = ROOT / "results" / "article" / "r7_full_window" / "sequential_summary.md"
CELLS = {
    "e1a_kc2": {"m": 2, "config": ROOT / "configs" / "article" / "e1a_kc2.yaml"},
    "e1b_kc4": {"m": 4, "config": ROOT / "configs" / "article" / "e1b_kc4.yaml"},
    "e1c_kc8": {"m": 8, "config": ROOT / "configs" / "article" / "e1c_kc8.yaml"},
}
ALPHAS = (
    0.0001,
    0.0002,
    0.001,
    0.005,
    0.01,
    0.05,
    0.1,
    0.2,
    0.5,
)


def cumsum_fast(scores: np.ndarray, droplimit: int = 5) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    out = np.empty(scores.size, dtype=float)
    prev = 0.0
    count = 0
    for index, score in enumerate(scores):
        if score > 0:
            count = 0
        else:
            count += 1
            if count > droplimit:
                prev = 0.0
        prev = prev + score
        if prev < 0:
            prev = 0.0
        out[index] = prev
    return out


def empirical_p_score(
    target: np.ndarray,
    reference_sorted: np.ndarray,
) -> np.ndarray:
    n = len(reference_sorted)
    greater = n - np.searchsorted(reference_sorted, target, side="right")
    return greater / max(n, 1) + 1e-9


def sequential_score(
    target: np.ndarray,
    reference_sorted: np.ndarray,
    alpha: float,
) -> np.ndarray:
    p_score = empirical_p_score(target, reference_sorted)
    beta = np.log(alpha / p_score)
    return cumsum_fast(beta, droplimit=5)


def paired(left: list[float], right: list[float]) -> dict[str, Any]:
    d = np.asarray(left, dtype=float) - np.asarray(right, dtype=float)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return {"n": 0, "delta": float("nan"), "ci95": [float("nan")] * 2, "p": float("nan")}
    if np.all(np.abs(d) < 1e-12):
        p = 1.0
    else:
        try:
            p = float(wilcoxon(d).pvalue)
        except ValueError:
            p = float("nan")
    ci = bootstrap_ci(d, n_boot=2000, seed=77)
    return {
        "n": int(d.size),
        "delta": float(d.mean()),
        "ci95": [float(ci[0]), float(ci[1])],
        "p": p,
    }


def main() -> None:
    r7_rows = list(json.loads(R7_METRICS.read_text(encoding="utf-8")).get("results", []))
    main_rows = list(json.loads(MAIN_METRICS.read_text(encoding="utf-8")).get("results", []))
    result: dict[str, Any] = {"cells": {}}
    for cell, info in CELLS.items():
        config = load_config(info["config"])
        m = info["m"]
        raw_values: list[float] = []
        seq_values: list[float] = []
        kgawb_values: list[float] = []
        chosen_alphas: list[float] = []
        seeds_used: list[int] = []
        for seed in range(10):
            data = generate_h1_data(config, seed)
            y_val = np.asarray(data["validation"]["y"])
            y_test = np.asarray(data["test"]["y"])
            score_path = (
                OUTPUTS
                / "article-r7-full-window-ccm"
                / "results"
                / "article"
                / "r7_full_window"
                / cell
                / "scores"
                / f"seed{seed}_m{m}.npz"
            )
            with np.load(score_path) as payload:
                val_scores = np.asarray(payload["score_validation"], dtype=float)
                test_scores = np.asarray(payload["score_test"], dtype=float)
            val_finite = val_scores[np.isfinite(val_scores)]
            val_sorted = np.sort(val_finite)
            test_finite_mask = np.isfinite(test_scores)
            # alpha выбирается только по validation
            best_alpha = ALPHAS[0]
            best_val_q = -np.inf
            for alpha in ALPHAS:
                s_val = sequential_score(val_scores, val_sorted, alpha)
                q_val = fast_range_pr_auc(y_val, s_val)
                if np.isfinite(q_val) and q_val > best_val_q:
                    best_val_q = q_val
                    best_alpha = alpha
            s_test = sequential_score(test_scores, val_sorted, best_alpha)
            raw_q = fast_range_pr_auc(y_test, test_scores)
            seq_q = fast_range_pr_auc(y_test, s_test)
            kgawb_row = next(
                row for row in main_rows
                if row.get("cell") == cell
                and int(row.get("seed", -1)) == seed
                and int(row.get("k", 0)) == m
                and row.get("strategy", "corr_clusters") == "corr_clusters"
                and int(row.get("draw", 0)) == 0
            )
            kgawb_q = float(kgawb_row["test"]["range_auprc"])
            raw_values.append(float(raw_q))
            seq_values.append(float(seq_q))
            kgawb_values.append(kgawb_q)
            chosen_alphas.append(float(best_alpha))
            seeds_used.append(seed)
        raw_seq = paired(seq_values, raw_values)
        seq_vs_kgawb = paired(seq_values, kgawb_values)
        result["cells"][cell] = {
            "m": m,
            "seeds": seeds_used,
            "raw_ccm_mean": float(np.mean(raw_values)),
            "seq_ccm_validation_alpha_mean": float(np.mean(seq_values)),
            "kgawb_mean": float(np.mean(kgawb_values)),
            "seq_minus_raw": raw_seq,
            "seq_minus_kgawb": seq_vs_kgawb,
            "alpha_counts": {
                str(a): chosen_alphas.count(a) for a in sorted(set(chosen_alphas))
            },
        }
        print(f"{cell}: done", flush=True)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# Q7: последовательная оценка CCM-TAD (validation-only подбор alpha)",
        "",
        "> Применено к сохранённым score R7 (полное окно). Alpha выбирается по validation",
        "> event-PR-AUC; test-метки не используются.",
        "",
        "| Клетка | M | CCM raw | CCM sequential | КГАВБ | seq−raw [95% CI]; p | seq−КГАВБ [95% CI]; p |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for cell, info in result["cells"].items():
        rr = info["seq_minus_raw"]
        sk = info["seq_minus_kgawb"]
        lines.append(
            f"| {cell} | {info['m']} | {info['raw_ccm_mean']:.4f} | "
            f"{info['seq_ccm_validation_alpha_mean']:.4f} | {info['kgawb_mean']:.4f} | "
            f"{rr['delta']:+.4f} [{rr['ci95'][0]:+.4f};{rr['ci95'][1]:+.4f}]; {rr['p']:.4f} | "
            f"{sk['delta']:+.4f} [{sk['ci95'][0]:+.4f};{sk['ci95'][1]:+.4f}]; {sk['p']:.4f} |"
        )
    lines.append("")
    lines.append("Выбранные alpha по клеткам:")
    for cell, info in result["cells"].items():
        lines.append(f"- {cell}: {info['alpha_counts']}")
    (OUT_MD).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("saved", OUT_JSON, OUT_MD)


if __name__ == "__main__":
    main()
