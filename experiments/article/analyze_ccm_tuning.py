"""Q7: анализ validation-ориентированного перебора гиперпараметров CCM-TAD.

Сетка кандидатов фиксирована заранее (см. ccm_tad/tune.py). Для каждой клетки
кандидат выбирается только по среднему validation range-based PR-AUC, после
чего сравнивается на test с CCM-TAD default и с КГАВБ при K=K_c.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wilcoxon

from evaluation.stats import bootstrap_ci

ROOT = Path(__file__).resolve().parents[2]
TUNE_METRICS = ROOT / "results" / "article" / "q7_ccm_tuning" / "metrics_all.json"
MAIN_METRICS = ROOT / "results" / "article" / "metrics_all.json"
OUT_DIR = ROOT / "results" / "article" / "q7_ccm_tuning"
OUT_JSON = OUT_DIR / "summary.json"
OUT_MD = OUT_DIR / "summary.md"
K_BY_CELL = {"e1a_kc2": 2, "e1b_kc4": 4, "e1c_kc8": 8}


def paired(left: list[float], right: list[float]) -> dict[str, Any]:
    d = np.asarray(left, dtype=float) - np.asarray(right, dtype=float)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return {
            "n": 0,
            "delta": float("nan"),
            "ci95": [float("nan")] * 2,
            "p": float("nan"),
        }
    if np.all(np.abs(d) < 1e-12):
        p = 1.0
    else:
        try:
            p = float(wilcoxon(d).pvalue)
        except ValueError:
            p = float("nan")
    ci = bootstrap_ci(d, n_boot=2000, seed=93)
    return {
        "n": int(d.size),
        "delta": float(d.mean()),
        "ci95": [float(ci[0]), float(ci[1])],
        "p": p,
    }


def main() -> None:
    payload = json.loads(TUNE_METRICS.read_text(encoding="utf-8"))
    rows = list(payload.get("results", []))
    main_rows = list(
        json.loads(MAIN_METRICS.read_text(encoding="utf-8")).get("results", [])
    )
    out: dict[str, Any] = {"cells": {}}
    for cell, kc in K_BY_CELL.items():
        cell_rows = [row for row in rows if row.get("cell") == cell]
        candidates = sorted({str(row.get("candidate", "default")) for row in cell_rows})
        by_cand: dict[str, dict[int, dict[str, Any]]] = {}
        for row in cell_rows:
            by_cand.setdefault(str(row.get("candidate", "default")), {})[
                int(row["seed"])
            ] = row
        candidate_stats: dict[str, Any] = {}
        for candidate in candidates:
            seeds = sorted(by_cand[candidate])
            val = [float(by_cand[candidate][s]["validation"]["range_auprc"]) for s in seeds]
            test = [float(by_cand[candidate][s]["test"]["range_auprc"]) for s in seeds]
            first = by_cand[candidate][seeds[0]]
            candidate_stats[candidate] = {
                "lr": float(first.get("lr", float("nan"))),
                "dropout": float(first.get("dropout", float("nan"))),
                "embedding_dropout": float(
                    first.get("embedding_dropout", float("nan"))
                ),
                "n": len(seeds),
                "val_mean": float(np.mean(val)),
                "val_std": float(np.std(val, ddof=1)) if len(val) > 1 else 0.0,
                "test_mean": float(np.mean(test)),
                "test_std": float(np.std(test, ddof=1)) if len(test) > 1 else 0.0,
            }
        # выбор кандидата по среднему validation (без test)
        selected = max(candidates, key=lambda c: candidate_stats[c]["val_mean"])
        seeds = sorted(by_cand[selected])
        selected_test = [
            float(by_cand[selected][s]["test"]["range_auprc"]) for s in seeds
        ]
        default_test = [
            float(by_cand["default"][s]["test"]["range_auprc"]) for s in seeds
        ]
        kgawb_values = []
        for seed in seeds:
            kgawb_row = next(
                row
                for row in main_rows
                if row.get("cell") == cell
                and int(row.get("seed", -1)) == seed
                and int(row.get("k", 0)) == kc
                and row.get("strategy", "corr_clusters") == "corr_clusters"
                and int(row.get("draw", 0)) == 0
            )
            kgawb_values.append(float(kgawb_row["test"]["range_auprc"]))

        # выбор кандидата отдельно каждым зерном по validation
        per_seed_tests: list[float] = []
        per_seed_choice: list[str] = []
        for seed in sorted(set.intersection(*(set(by_cand[c]) for c in candidates))):
            best = max(
                candidates,
                key=lambda c: float(
                    by_cand[c][seed]["validation"]["range_auprc"]
                ),
            )
            per_seed_choice.append(best)
            per_seed_tests.append(
                float(by_cand[best][seed]["test"]["range_auprc"])
            )

        out["cells"][cell] = {
            "k_c": kc,
            "candidates": candidate_stats,
            "selected_by_validation_mean": selected,
            "selected_test_mean": float(np.mean(selected_test)),
            "default_test_mean": float(np.mean(default_test)),
            "kgawb_mean": float(np.mean(kgawb_values)),
            "selected_minus_default": paired(selected_test, default_test),
            "selected_minus_kgawb": paired(selected_test, kgawb_values),
            "per_seed_choices": {
                c: per_seed_choice.count(c) for c in sorted(set(per_seed_choice))
            },
            "per_seed_validation_test_mean": float(np.mean(per_seed_tests)),
            "per_seed_validation_minus_default": paired(
                per_seed_tests, default_test
            ),
        }
        print(f"{cell}: selected={selected} done", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# Q7: перебор гиперпараметров CCM-TAD (выбор только по validation)",
        "",
        "> Task-matched full-window, M=K_c, 10 зёрен, 50 эпох; кандидат выбирается",
        "> по среднему validation range-based PR-AUC; test-метки при выборе не используются.",
        "",
        "| Клетка | Кандидат | lr | dropout | emb. dropout | val Q | test Q |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for cell, info in out["cells"].items():
        for candidate, stats in info["candidates"].items():
            mark = " *(выбран)*" if candidate == info["selected_by_validation_mean"] else ""
            lines.append(
                f"| {cell} | {candidate}{mark} | {stats['lr']:.0e} | "
                f"{stats['dropout']:.2f} | {stats['embedding_dropout']:.2f} | "
                f"{stats['val_mean']:.4f} | {stats['test_mean']:.4f} |"
            )
    lines += [
        "",
        "| Клетка | Выбранный по val | val Q | test выбр. | test default | КГАВБ | выбр.−default [95% CI]; p |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for cell, info in out["cells"].items():
        sel = info["selected_by_validation_mean"]
        diff = info["selected_minus_default"]
        lines.append(
            f"| {cell} | {sel} | {info['candidates'][sel]['val_mean']:.4f} | "
            f"{info['selected_test_mean']:.4f} | {info['default_test_mean']:.4f} | "
            f"{info['kgawb_mean']:.4f} | "
            f"{diff['delta']:+.4f} [{diff['ci95'][0]:+.4f};{diff['ci95'][1]:+.4f}]; "
            f"{diff['p']:.4f} |"
        )
    lines += [
        "",
        "Выбор по validation отдельно каждым зерном (шумный вариант):",
        "",
        "| Клетка | Выборы по зёрнам | test среднее |",
        "|---|---|---:|",
    ]
    for cell, info in out["cells"].items():
        lines.append(
            f"| {cell} | {info['per_seed_choices']} | "
            f"{info['per_seed_validation_test_mean']:.4f} |"
        )
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("saved", OUT_JSON, OUT_MD)


if __name__ == "__main__":
    main()
