"""Q7: выбор числа кластеров CCM-TAD только по validation (без test-меток).

Использует уже посчитанные 240 прогонов CCM-TAD (M=1..8, E1a/E1b/E1c).
Для каждого зерна M выбирается по validation range-based PR-AUC, после чего
на test берётся качество выбранного M. Дополнительно проверяется глобальный
выбор M по среднему validation и сравнение с фиксированным M=K_c.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wilcoxon

from evaluation.stats import bootstrap_ci

ROOT = Path(__file__).resolve().parents[2]
CCM_METRICS = ROOT / "CCM-TAD" / "results" / "metrics_all.json"
MAIN_METRICS = ROOT / "results" / "article" / "metrics_all.json"
OUT_DIR = ROOT / "results" / "article" / "r7_full_window"
OUT_JSON = OUT_DIR / "ccm_validation_selection.json"
OUT_MD = OUT_DIR / "ccm_validation_selection.md"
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
    ci = bootstrap_ci(d, n_boot=2000, seed=87)
    return {
        "n": int(d.size),
        "delta": float(d.mean()),
        "ci95": [float(ci[0]), float(ci[1])],
        "p": p,
    }


def main() -> None:
    ccm_rows = list(
        json.loads(CCM_METRICS.read_text(encoding="utf-8")).get("results", [])
    )
    main_rows = list(
        json.loads(MAIN_METRICS.read_text(encoding="utf-8")).get("results", [])
    )
    out: dict[str, Any] = {"cells": {}}
    for cell, kc in K_BY_CELL.items():
        rows = [row for row in ccm_rows if row.get("cell") == cell]
        by_seed: dict[int, dict[int, dict[str, Any]]] = {}
        for row in rows:
            by_seed.setdefault(int(row["seed"]), {})[int(row["n_clusters"])] = row
        chosen_m: list[int] = []
        val_chosen: list[float] = []
        test_chosen: list[float] = []
        test_fixed: list[float] = []
        test_oracle: list[float] = []
        kgawb_values: list[float] = []
        val_by_m: dict[int, list[float]] = {}
        test_by_m: dict[int, list[float]] = {}
        for seed in sorted(by_seed):
            per_m = by_seed[seed]
            for m, row in per_m.items():
                val_by_m.setdefault(m, []).append(
                    float(row["validation"]["range_auprc"])
                )
                test_by_m.setdefault(m, []).append(
                    float(row["test"]["range_auprc"])
                )
            best_m = max(
                sorted(per_m),
                key=lambda m: float(per_m[m]["validation"]["range_auprc"]),
            )
            chosen_m.append(int(best_m))
            val_chosen.append(float(per_m[best_m]["validation"]["range_auprc"]))
            test_chosen.append(float(per_m[best_m]["test"]["range_auprc"]))
            test_fixed.append(float(per_m[kc]["test"]["range_auprc"]))
            oracle_m = max(
                sorted(per_m),
                key=lambda m: float(per_m[m]["test"]["range_auprc"]),
            )
            test_oracle.append(float(per_m[oracle_m]["test"]["range_auprc"]))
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

        global_val_m = max(
            sorted(val_by_m),
            key=lambda m: float(np.mean(val_by_m[m])),
        )
        out["cells"][cell] = {
            "k_c": kc,
            "chosen_m_counts": {
                str(m): chosen_m.count(m) for m in sorted(set(chosen_m))
            },
            "share_chosen_kc": float(np.mean([m == kc for m in chosen_m])),
            "val_chosen_mean": float(np.mean(val_chosen)),
            "test_chosen_by_seed_mean": float(np.mean(test_chosen)),
            "test_fixed_kc_mean": float(np.mean(test_fixed)),
            "test_oracle_m_mean": float(np.mean(test_oracle)),
            "kgawb_mean": float(np.mean(kgawb_values)),
            "global_val_selected_m": int(global_val_m),
            "global_val_m_by_m": {
                str(m): {
                    "val_mean": float(np.mean(val_by_m[m])),
                    "test_mean": float(np.mean(test_by_m[m])),
                }
                for m in sorted(val_by_m)
            },
            "chosen_minus_fixed": paired(test_chosen, test_fixed),
            "chosen_minus_kgawb": paired(test_chosen, kgawb_values),
            "fixed_minus_kgawb": paired(test_fixed, kgawb_values),
        }
        print(f"{cell}: done", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# Q7: CCM-TAD, выбор M только по validation",
        "",
        "> Использованы существующие 240 прогонов CCM-TAD (M=1..8, E1a/E1b/E1c).",
        "> M выбирается по validation range-based PR-AUC; test-метки не используются.",
        "",
        "| Клетка | K_c | Выбор M по validation (счёт) | Доля M=K_c | test выбр. M | test M=K_c | test oracle M | КГАВБ | выбр.−K_c [95% CI]; p |",
        "|---|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for cell, info in out["cells"].items():
        diff = info["chosen_minus_fixed"]
        lines.append(
            f"| {cell} | {info['k_c']} | {info['chosen_m_counts']} | "
            f"{info['share_chosen_kc']:.2f} | "
            f"{info['test_chosen_by_seed_mean']:.4f} | "
            f"{info['test_fixed_kc_mean']:.4f} | "
            f"{info['test_oracle_m_mean']:.4f} | "
            f"{info['kgawb_mean']:.4f} | "
            f"{diff['delta']:+.4f} [{diff['ci95'][0]:+.4f};{diff['ci95'][1]:+.4f}]; "
            f"{diff['p']:.4f} |"
        )
    lines += [
        "",
        "Глобальный выбор M по среднему validation:",
        "",
        "| Клетка | M* (val) | test при M* (val) |",
        "|---|---:|---:|",
    ]
    for cell, info in out["cells"].items():
        m = info["global_val_selected_m"]
        lines.append(
            f"| {cell} | {m} | {info['global_val_m_by_m'][str(m)]['test_mean']:.4f} |"
        )
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("saved", OUT_JSON, OUT_MD)


if __name__ == "__main__":
    main()
