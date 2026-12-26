"""Q8: практическое правило выбора K по validation (монолит vs структурный Kc)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MAIN = ROOT / "results" / "article" / "metrics_all.json"
STAGE2 = ROOT / "results" / "article" / "stage2" / "summary.json"
OUT_JSON = ROOT / "results" / "article" / "q8_policy.json"
OUT_MD = ROOT / "results" / "article" / "q8_policy.md"
METRIC = "range_auprc"
CELL_KC = {
    "e1a_kc2": 2,
    "e1b_kc4": 4,
    "e1c_kc8": 8,
    "e2a_b100k": 4,
    "e2b_b400k": 4,
    "e3a_unequal": 4,
    "e3b_unequal": 4,
}
DELTAS = (0.0, 0.005, 0.01, 0.02)


def mean(values: list[float]) -> float:
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    return float(arr.mean()) if arr.size else float("nan")


def main() -> None:
    rows = list(json.loads(MAIN.read_text(encoding="utf-8")).get("results", []))
    cells: dict[str, Any] = {}
    per_cell_selected: dict[str, dict[str, list[float]]] = {}

    for cell, kc in CELL_KC.items():
        cell_rows = [r for r in rows if r.get("cell") == cell]
        if not cell_rows:
            continue
        seeds = sorted({int(r["seed"]) for r in cell_rows})
        by_seed: dict[int, dict[int, dict[str, float]]] = {}
        for row in cell_rows:
            by_seed.setdefault(int(row["seed"]), {})[int(row["k"])] = {
                "val": float(row["validation"][METRIC]),
                "test": float(row["test"][METRIC]),
            }
        ks = sorted({k for seed_map in by_seed.values() for k in seed_map})

        def evaluate(name: str, chooser) -> dict[str, Any]:
            selected_test = []
            selected_val = []
            choices = []
            for seed in seeds:
                available = [k for k in ks if k in by_seed[seed]]
                pick = chooser(seed, available)
                choices.append(pick)
                selected_test.append(by_seed[seed][pick]["test"])
                selected_val.append(by_seed[seed][pick]["val"])
            oracle = [max(by_seed[s][k]["test"] for k in ks if k in by_seed[s]) for s in seeds]
            per_cell_selected.setdefault(cell, {})[name] = selected_test
            return {
                "mean_test": mean(selected_test),
                "mean_validation": mean(selected_val),
                "oracle_mean_test": mean(oracle),
                "choice_frequencies": {
                    str(k): choices.count(k) for k in sorted(set(choices))
                },
                "split_fraction": float(np.mean([c != 1 for c in choices])),
            }

        policies: dict[str, Any] = {}
        policies["always_monolith"] = evaluate("always_monolith", lambda s, a: 1)
        policies["always_kc"] = evaluate("always_kc", lambda s, a: kc)
        policies["validation_argmax_all"] = evaluate(
            "validation_argmax_all",
            lambda s, a: max(a, key=lambda k: by_seed[s][k]["val"]),
        )
        policies["validation_argmax_1_vs_kc"] = evaluate(
            "validation_argmax_1_vs_kc",
            lambda s, a: max(
                [k for k in (1, kc) if k in a],
                key=lambda k: by_seed[s][k]["val"],
            ),
        )
        for delta in DELTAS:
            key = f"threshold_kc_if_delta_gt_{delta:g}"
            policies[key] = evaluate(
                key,
                lambda s, a, d=delta: (
                    kc
                    if by_seed[s][kc]["val"] - by_seed[s][1]["val"] > d
                    else 1
                ),
            )
        policies["oracle_per_seed"] = {
            "mean_test": mean(
                [
                    max(by_seed[s][k]["test"] for k in ks if k in by_seed[s])
                    for s in seeds
                ]
            )
        }
        cells[cell] = {
            "k_c": kc,
            "n_seeds": len(seeds),
            "test_best_fixed_k": int(
                max(ks, key=lambda k: mean([by_seed[s][k]["test"] for s in seeds]))
            ),
            "validation_best_fixed_k": int(
                max(ks, key=lambda k: mean([by_seed[s][k]["val"] for s in seeds]))
            ),
            "policies": policies,
        }

    # Stage 2: validation best K per scheme (mean validation Q across seeds)
    stage2_summary = {}
    if STAGE2.exists():
        s2 = json.loads(STAGE2.read_text(encoding="utf-8"))
        for cell, info in s2.get("cells", {}).items():
            if info.get("status"):
                continue
            stage2_summary[cell] = {
                scheme: {
                    "best_k": scheme_info["best_k"],
                    "validation_best_k": scheme_info["validation_best_k"],
                    "validation_best_q": scheme_info["validation_best_q"],
                }
                for scheme, scheme_info in info["schemes"].items()
            }

    payload = {
        "metric": METRIC,
        "cells": cells,
        "stage2_validation": stage2_summary,
        "note": (
            "Ретроспектива на основных 560 строках. Validation-выбор шумен; "
            "правило с порогом по разности validation Q(Kc)-Q(1) формализует "
            "двухступенчатую рекомендацию."
        ),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Q8 — правило выбора K по validation",
        "",
        "> Ретроспектива на основных 560 строках; тест не используется для выбора.",
        "",
        "| Клетка | Kc | always Kc | always mono | val argmax all | val argmax {1,Kc} | threshold delta=0.01 | oracle/seed |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cell, info in cells.items():
        p = info["policies"]
        lines.append(
            f"| {cell} | {info['k_c']} | "
            f"{p['always_kc']['mean_test']:.4f} | {p['always_monolith']['mean_test']:.4f} | "
            f"{p['validation_argmax_all']['mean_test']:.4f} | "
            f"{p['validation_argmax_1_vs_kc']['mean_test']:.4f} | "
            f"{p['threshold_kc_if_delta_gt_0.01']['mean_test']:.4f} | "
            f"{p['oracle_per_seed']['mean_test']:.4f} |"
        )
    lines += [
        "",
        "Доли выбора split (Kc) в политике threshold delta=0.01: ",
        "; ".join(
            f"{cell}: {info['policies']['threshold_kc_if_delta_gt_0.01']['split_fraction']:.0%}"
            for cell, info in cells.items()
        ),
        "",
        "Stage 2 (E3a/E3b, channel-weighted агрегация): validation-выбор K=4 на обеих клетках.",
        "",
    ]
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("saved", OUT_JSON, OUT_MD)


if __name__ == "__main__":
    main()
