"""Анализ Stage A (пункт 2 роудмапа): R5, R3, R2 и опционально R7.

Читает:
- `results/article/stage_a/metrics_all.json` — результаты R5/R3/R2;
- `results/article/metrics_all.json` — основные 560 прогонов статьи
  (для сравнения и монолита K=1 в R2);
- опционально `results/article/r7_full_window/metrics_all.json` — R7.

Пишет `results/article/stage_a/summary.json` и `summary.md`.
Ничего не обучает: только описательная статистика, парные Wilcoxon/BH,
bootstrap-CI среднего и bootstrap-распределение argmax.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wilcoxon

from evaluation.stats import bh_adjust, bootstrap_ci

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STAGE_A = ROOT / "results" / "article" / "stage_a" / "metrics_all.json"
DEFAULT_MAIN = ROOT / "results" / "article" / "metrics_all.json"
DEFAULT_R7 = ROOT / "results" / "article" / "r7_full_window" / "metrics_all.json"
DEFAULT_OUTPUT = ROOT / "results" / "article" / "stage_a" / "summary.json"
DEFAULT_MARKDOWN = ROOT / "results" / "article" / "stage_a" / "summary.md"
METRIC = "range_auprc"

MAIN_CELL_BY_R3 = {
    "r3_e3a_prop": "e3a_unequal",
    "r3_e3b_prop": "e3b_unequal",
}
MAIN_CELL_BY_R2 = {
    "r2_e1a_random": "e1a_kc2",
    "r2_e1b_random": "e1b_kc4",
    "r2_e1c_random": "e1c_kc8",
    "r2_e3a_random": "e3a_unequal",
    "r2_e3b_random": "e3b_unequal",
}
KC_BY_R2 = {
    "r2_e1a_random": 2,
    "r2_e1b_random": 4,
    "r2_e1c_random": 8,
    "r2_e3a_random": 4,
    "r2_e3b_random": 4,
}


def load_rows(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if "results" in payload:
        return list(payload["results"])
    rows: list[dict[str, Any]] = []
    for item in payload.get("cells", []):
        rows.extend(item.get("results", []))
    return rows


def metric_value(row: dict[str, Any], metric: str = METRIC) -> float | None:
    value = row.get("test", {}).get(metric)
    if value is None:
        return None
    value = float(value)
    return value if np.isfinite(value) else None


def mean_std(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return float("nan"), float("nan")
    std = float(array.std(ddof=1)) if array.size > 1 else 0.0
    return float(array.mean()), std


def paired_stats(
    left: list[float],
    right: list[float],
    *,
    n_boot: int,
    seed: int = 0,
) -> dict[str, Any]:
    if len(left) != len(right) or not left:
        return {"n": 0, "mean_difference": float("nan"), "ci95": [float("nan")] * 2, "p_wilcoxon": float("nan")}
    a = np.asarray(left, dtype=float)
    b = np.asarray(right, dtype=float)
    differences = a - b
    ci = bootstrap_ci(differences, n_boot=n_boot, seed=seed)
    if np.all(np.abs(differences) < 1e-15):
        p_value = 1.0
    else:
        try:
            p_value = float(wilcoxon(differences).pvalue)
        except ValueError:
            p_value = float("nan")
    return {
        "n": int(len(left)),
        "mean_difference": float(differences.mean()),
        "ci95": [float(ci[0]), float(ci[1])],
        "p_wilcoxon": p_value,
    }


def bootstrap_argmax(
    by_k: dict[int, list[float]],
    *,
    n_boot: int,
    seed: int = 13,
) -> dict[str, Any]:
    ks = sorted(by_k)
    if not ks:
        return {"best_k": None, "ci95": [None, None], "prob_best": {}}
    arrays = {k: np.asarray(by_k[k], dtype=float) for k in ks}
    n = min(len(arrays[k]) for k in ks)
    means = {k: float(arrays[k].mean()) for k in ks}
    best_k = max(ks, key=lambda k: means[k])
    rng = np.random.default_rng(seed)
    samples: list[int] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        sample_means = {k: float(arrays[k][idx].mean()) for k in ks}
        samples.append(max(ks, key=lambda k: sample_means[k]))
    counts = collections.Counter(samples)
    return {
        "best_k": int(best_k),
        "best_value": means[best_k],
        "ci95": [
            int(np.percentile(samples, 2.5)),
            int(np.percentile(samples, 97.5)),
        ],
        "prob_best": {str(k): counts[k] / n_boot for k in ks if counts[k]},
    }


def rows_for(rows: list[dict[str, Any]], cell: str, strategy: str | None = None) -> list[dict[str, Any]]:
    result = [row for row in rows if row.get("cell") == cell]
    if strategy is not None:
        result = [row for row in result if row.get("strategy", "corr_clusters") == strategy]
    return result


def values_by_k(
    rows: list[dict[str, Any]],
    *,
    strategy: str = "corr_clusters",
    metric: str = METRIC,
) -> dict[int, list[float]]:
    result: dict[int, list[float]] = {}
    for row in rows:
        if row.get("strategy", "corr_clusters") != strategy:
            continue
        if int(row.get("draw", 0)) != 0:
            continue
        value = metric_value(row, metric)
        if value is None:
            continue
        result.setdefault(int(row["k"]), []).append(value)
    return dict(sorted(result.items()))


def by_seed_values(
    rows: list[dict[str, Any]],
    *,
    k: int,
    strategy: str,
    draw: int | None = None,
    metric: str = METRIC,
) -> dict[int, float]:
    result: dict[int, float] = {}
    for row in rows:
        if int(row.get("k", 0)) != k:
            continue
        if row.get("strategy", "corr_clusters") != strategy:
            continue
        if draw is not None and int(row.get("draw", 0)) != draw:
            continue
        value = metric_value(row, metric)
        if value is not None:
            result[int(row["seed"])] = value
    return result


def per_seed_winners(rows: list[dict[str, Any]]) -> dict[str, int]:
    by_seed: dict[int, list[tuple[int, float]]] = {}
    for row in rows:
        if row.get("strategy", "corr_clusters") != "corr_clusters":
            continue
        if int(row.get("draw", 0)) != 0:
            continue
        value = metric_value(row)
        if value is None:
            continue
        by_seed.setdefault(int(row["seed"]), []).append((int(row["k"]), value))
    counts: collections.Counter[int] = collections.Counter()
    for entries in by_seed.values():
        best_k = max(entries, key=lambda item: item[1])[0]
        counts[best_k] += 1
    return {str(k): counts[k] for k in sorted(counts)}


def analyze_r5(stage_rows: list[dict[str, Any]], main_rows: list[dict[str, Any]], n_boot: int) -> dict[str, Any]:
    cell = "r5_e1c_k16"
    rows = rows_for(stage_rows, cell)
    by_k = values_by_k(rows)
    q_table = {}
    for k, values in by_k.items():
        mean, std = mean_std(values)
        q_table[str(k)] = {"mean": mean, "std": std, "n": len(values)}
    boot = bootstrap_argmax(by_k, n_boot=n_boot)
    tests = []
    reference_k = 8
    if reference_k in by_k:
        keys = sorted(by_k)
        raw_tests = []
        for k in keys:
            if k == reference_k:
                continue
            left, right = [], []
            left_map = by_seed_values(rows, k=k, strategy="corr_clusters", draw=0)
            right_map = by_seed_values(rows, k=reference_k, strategy="corr_clusters", draw=0)
            common = sorted(set(left_map) & set(right_map))
            left = [left_map[s] for s in common]
            right = [right_map[s] for s in common]
            stats = paired_stats(left, right, n_boot=n_boot, seed=17)
            stats.update({"k": k, "reference_k": reference_k})
            raw_tests.append(stats)
        p_values = [t["p_wilcoxon"] for t in raw_tests]
        adjusted = bh_adjust(p_values)
        for test, p_adj in zip(raw_tests, adjusted):
            test["p_bh"] = float(p_adj) if np.isfinite(p_adj) else float("nan")
        tests = raw_tests
    # Сверка с основной клеткой E1c K=1..8 (должны совпадать при том же seed)
    main_by_k = values_by_k(rows_for(main_rows, "e1c_kc8"))
    consistency_max_abs = None
    overlap = sorted(set(by_k) & set(main_by_k))
    if overlap:
        diffs = [
            abs(float(np.mean(by_k[k])) - float(np.mean(main_by_k[k])))
            for k in overlap
        ]
        consistency_max_abs = float(max(diffs))
    peak_k = boot["best_k"]
    best_q = q_table[str(peak_k)]["mean"] if peak_k is not None and str(peak_k) in q_table else float("nan")
    q8 = q_table.get("8", {}).get("mean")
    q16 = q_table.get("16", {}).get("mean")
    decision = "недостаточно данных"
    if peak_k is not None and q8 is not None:
        if q16 is not None and q16 > q8:
            decision = "Q(16)>Q(8): граница K=8 не подтверждена, проверять/менять тезис для D=16"
        elif peak_k == 8:
            decision = "максимум на K=8 и спад к 9..16: в пределах сетки 1..16 оптимум на K=8"
        else:
            decision = f"максимум на K={peak_k} (не 8): требует интерпретации"
    return {
        "cell": cell,
        "metric": METRIC,
        "q_by_k": q_table,
        "bootstrap_argmax": boot,
        "per_seed_winners": per_seed_winners(rows),
        "paired_vs_k8": tests,
        "consistency_with_main_e1c_max_abs": consistency_max_abs,
        "decision": decision,
    }


def analyze_r3(stage_rows: list[dict[str, Any]], main_rows: list[dict[str, Any]], n_boot: int) -> dict[str, Any]:
    result: dict[str, Any] = {"cells": {}}
    for cell, main_cell in MAIN_CELL_BY_R3.items():
        rows = rows_for(stage_rows, cell)
        by_k = values_by_k(rows)
        if not by_k:
            result["cells"][cell] = {"status": "no data"}
            continue
        q_table = {}
        for k, values in by_k.items():
            mean, std = mean_std(values)
            q_table[str(k)] = {"mean": mean, "std": std, "n": len(values)}
        boot = bootstrap_argmax(by_k, n_boot=n_boot)
        tests = []
        for k in sorted(by_k):
            if k == 1:
                continue
            left_map = by_seed_values(rows, k=k, strategy="corr_clusters", draw=0)
            right_map = by_seed_values(rows, k=1, strategy="corr_clusters", draw=0)
            common = sorted(set(left_map) & set(right_map))
            stats = paired_stats(
                [left_map[s] for s in common],
                [right_map[s] for s in common],
                n_boot=n_boot,
                seed=19,
            )
            stats.update({"k": k, "reference_k": 1})
            tests.append(stats)
        adjusted = bh_adjust([t["p_wilcoxon"] for t in tests])
        for test, p_adj in zip(tests, adjusted):
            test["p_bh"] = float(p_adj) if np.isfinite(p_adj) else float("nan")
        # K=4 proportional vs K=4 equal (main)
        left_map = by_seed_values(rows, k=4, strategy="corr_clusters", draw=0)
        right_map = by_seed_values(rows_for(main_rows, main_cell), k=4, strategy="corr_clusters", draw=0)
        common = sorted(set(left_map) & set(right_map))
        compare_k4 = paired_stats(
            [left_map[s] for s in common],
            [right_map[s] for s in common],
            n_boot=n_boot,
            seed=23,
        )
        compare_k4.update({"n_common": len(common)})
        result["cells"][cell] = {
            "main_cell": main_cell,
            "metric": METRIC,
            "q_by_k": q_table,
            "bootstrap_argmax": boot,
            "paired_vs_k1": tests,
            "proportional_k4_minus_equal_k4": compare_k4,
            "decision": (
                "proportional: K=4 лучше K=1"
                if q_table.get("4", {}).get("mean", float("-inf")) > q_table.get("1", {}).get("mean", float("-inf"))
                else "proportional: K=4 не лучше K=1"
            ),
        }
    return result


def analyze_r2(stage_rows: list[dict[str, Any]], main_rows: list[dict[str, Any]], n_boot: int) -> dict[str, Any]:
    result: dict[str, Any] = {"cells": {}}
    for cell, main_cell in MAIN_CELL_BY_R2.items():
        kc = KC_BY_R2[cell]
        rows = rows_for(stage_rows, cell)
        if not rows:
            result["cells"][cell] = {"status": "no data"}
            continue
        corr = by_seed_values(rows, k=kc, strategy="corr_clusters", draw=0)
        oracle = by_seed_values(rows, k=kc, strategy="oracle", draw=0)
        random_by_seed: dict[int, list[float]] = {}
        for row in rows:
            if int(row.get("k", 0)) != kc:
                continue
            if row.get("strategy") != "random_groups_sized":
                continue
            value = metric_value(row)
            if value is not None:
                random_by_seed.setdefault(int(row["seed"]), []).append(value)
        random_mean_by_seed = {s: float(np.mean(v)) for s, v in random_by_seed.items()}
        random_min_by_seed = {s: float(np.min(v)) for s, v in random_by_seed.items()}
        seeds = sorted(set(corr) & set(random_mean_by_seed))
        if not seeds:
            result["cells"][cell] = {"status": "no matched corr/random seeds"}
            continue
        corr_vals = [corr[s] for s in seeds]
        rand_vals = [random_mean_by_seed[s] for s in seeds]
        diff_stats = paired_stats(corr_vals, rand_vals, n_boot=n_boot, seed=29)
        monolith = by_seed_values(rows_for(main_rows, main_cell), k=1, strategy="corr_clusters", draw=0)
        mono_vals = [monolith.get(s) for s in seeds]
        monolith_mean = float(np.mean([v for v in mono_vals if v is not None])) if any(v is not None for v in mono_vals) else float("nan")
        q_corr = float(np.mean(corr_vals))
        q_rand = float(np.mean(rand_vals))
        q_oracle = float(np.mean([oracle[s] for s in seeds if s in oracle])) if any(s in oracle for s in seeds) else float("nan")
        denominator = q_corr - monolith_mean
        gamma = (
            (q_corr - q_rand) / denominator
            if np.isfinite(denominator) and abs(denominator) > 1e-12
            else float("nan")
        )
        result["cells"][cell] = {
            "main_cell": main_cell,
            "k_c": kc,
            "metric": METRIC,
            "n_seeds": len(seeds),
            "n_random_draws_per_seed": {
                str(s): len(random_by_seed[s]) for s in seeds
            },
            "q_corr": q_corr,
            "q_random_mean": q_rand,
            "q_random_average_min": float(np.mean([random_min_by_seed[s] for s in seeds])),
            "q_oracle": q_oracle,
            "q_monolith": monolith_mean,
            "difference_corr_minus_random_mean": diff_stats["mean_difference"],
            "difference_ci95": diff_stats["ci95"],
            "p_wilcoxon": diff_stats["p_wilcoxon"],
            "gamma_share_of_monolith_gain": float(gamma) if np.isfinite(gamma) else float("nan"),
            "decision": (
                "corr_clusters выше random"
                if q_corr > q_rand
                else "corr_clusters не выше random"
            ),
        }
    return result


def analyze_r7(
    r7_path: Path,
    main_rows: list[dict[str, Any]],
    n_boot: int,
) -> dict[str, Any]:
    if not r7_path.exists():
        return {"status": "no file", "path": str(r7_path)}
    r7_rows = load_rows(r7_path)
    cells = sorted({str(row.get("cell")) for row in r7_rows if row.get("cell") in MAIN_CELL_BY_R3.values() or row.get("cell") in ("e1a_kc2", "e1b_kc4", "e1c_kc8")})
    result: dict[str, Any] = {"input": str(r7_path), "cells": {}}
    for cell in cells:
        kc = {"e1a_kc2": 2, "e1b_kc4": 4, "e1c_kc8": 8}.get(cell, 0)
        ccm: dict[int, float] = {}
        for row in r7_rows:
            if row.get("cell") != cell or int(row.get("n_clusters", 0)) != kc:
                continue
            value = metric_value(row)
            if value is not None:
                ccm[int(row["seed"])] = value
        ours = by_seed_values(rows_for(main_rows, cell), k=kc, strategy="corr_clusters", draw=0)
        common = sorted(set(ccm) & set(ours))
        if not common:
            result["cells"][cell] = {"status": "no common seeds"}
            continue
        stats = paired_stats([ccm[s] for s in common], [ours[s] for s in common], n_boot=n_boot, seed=31)
        result["cells"][cell] = {
            "K_c": kc,
            "n": len(common),
            "ccm_full_window_range_auprc": float(np.mean([ccm[s] for s in common])),
            "kgavb_range_auprc": float(np.mean([ours[s] for s in common])),
            "difference_ccm_minus_kgavb": stats["mean_difference"],
            "difference_ci95": stats["ci95"],
            "p_wilcoxon": stats["p_wilcoxon"],
        }
    return result


def write_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        "# Stage A: результаты R5, R3, R2 и R7",
        "",
        f"> Источник Stage A: `{payload['inputs']['stage_a']}`; "
        f"основные результаты: `{payload['inputs']['main']}`.",
        "",
    ]
    r5 = payload.get("r5")
    if r5 and r5.get("q_by_k"):
        lines += [
            "## R5 — E1c, полная сетка K=1..16",
            "",
            f"K* = **{r5['bootstrap_argmax']['best_k']}**, "
            f"bootstrap-интервал argmax = {r5['bootstrap_argmax']['ci95']}, "
            f"победители по зёрнам: {r5['per_seed_winners']}.",
            "",
            f"**Вывод:** {r5['decision']}.",
            "",
            "| K | Q(K) | std | n |",
            "|---:|---:|---:|---:|",
        ]
        for k, item in r5["q_by_k"].items():
            lines.append(f"| {k} | {item['mean']:.4f} | {item['std']:.4f} | {item['n']} |")
        if r5.get("paired_vs_k8"):
            lines += ["", "| K vs K=8 | Δ | 95% CI | p | p(BH) | n |", "|---:|---:|---|---:|---:|---:|"]
            for test in r5["paired_vs_k8"]:
                lines.append(
                    f"| {test['k']} | {test['mean_difference']:+.4f} | "
                    f"[{test['ci95'][0]:+.4f}; {test['ci95'][1]:+.4f}] | "
                    f"{test['p_wilcoxon']:.4f} | {test.get('p_bh', float('nan')):.4f} | {test['n']} |"
                )
        lines.append("")

    r3 = payload.get("r3")
    if r3 and r3.get("cells"):
        lines += ["## R3 — пропорциональный бюджет на E3a/E3b", ""]
        for cell, info in r3["cells"].items():
            if info.get("status"):
                lines += [f"### {cell}: {info['status']}", ""]
                continue
            lines += [
                f"### {cell} (vs {info['main_cell']})",
                "",
                f"K* = **{info['bootstrap_argmax']['best_k']}**; "
                f"{info['decision']}; "
                f"proportional(K=4) − equal(K=4) = "
                f"{info['proportional_k4_minus_equal_k4']['mean_difference']:+.4f} "
                f"(p={info['proportional_k4_minus_equal_k4']['p_wilcoxon']:.4f}).",
                "",
                "| K | Q_prop(K) | std | n |",
                "|---:|---:|---:|---:|",
            ]
            for k, item in info["q_by_k"].items():
                lines.append(f"| {k} | {item['mean']:.4f} | {item['std']:.4f} | {item['n']} |")
            lines.append("")

    r2 = payload.get("r2")
    if r2 and r2.get("cells"):
        lines += [
            "## R2 — случайные разбиения с сохранением размеров групп",
            "",
            "| Клетка | Kc | Q_corr | Q_random (среднее) | Q_oracle | Q_monolith | Δ corr−random | 95% CI | p | γ |",
            "|---|---:|---:|---:|---:|---:|---:|---|---:|---:|",
        ]
        for cell, info in r2["cells"].items():
            if info.get("status"):
                lines.append(f"| {cell} | — | {info['status']} | | | | | | | |")
                continue
            lines.append(
                f"| {cell} | {info['k_c']} | {info['q_corr']:.4f} | "
                f"{info['q_random_mean']:.4f} | {info['q_oracle']:.4f} | "
                f"{info['q_monolith']:.4f} | "
                f"{info['difference_corr_minus_random_mean']:+.4f} | "
                f"[{info['difference_ci95'][0]:+.4f}; {info['difference_ci95'][1]:+.4f}] | "
                f"{info['p_wilcoxon']:.4f} | {info['gamma_share_of_monolith_gain']:.2f} |"
            )
        lines.append("")

    r7 = payload.get("r7")
    if r7 and r7.get("cells"):
        lines += ["## R7 — task-matched full-window CCM-TAD", ""]
        lines += [
            "| Клетка | Kc | CCM full-window | КГАВБ | Δ | 95% CI | p | n |",
            "|---|---:|---:|---:|---:|---|---:|---:|",
        ]
        for cell, info in r7["cells"].items():
            if info.get("status"):
                lines.append(f"| {cell} | — | {info['status']} | | | | | |")
                continue
            lines.append(
                f"| {cell} | {info['K_c']} | {info['ccm_full_window_range_auprc']:.4f} | "
                f"{info['kgavb_range_auprc']:.4f} | "
                f"{info['difference_ccm_minus_kgavb']:+.4f} | "
                f"[{info['difference_ci95'][0]:+.4f}; {info['difference_ci95'][1]:+.4f}] | "
                f"{info['p_wilcoxon']:.4f} | {info['n']} |"
            )
        lines.append("")
    elif r7:
        lines += ["## R7", "", f"Нет данных: {r7.get('status')} ({r7.get('path', '')}).", ""]

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-a-metrics", default=str(DEFAULT_STAGE_A))
    parser.add_argument("--main-metrics", default=str(DEFAULT_MAIN))
    parser.add_argument("--r7-metrics", default=str(DEFAULT_R7))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--markdown", default=str(DEFAULT_MARKDOWN))
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()

    stage_path = Path(args.stage_a_metrics)
    if not stage_path.exists():
        raise SystemExit(f"Нет Stage A метрик: {stage_path}")
    stage_rows = load_rows(stage_path)
    main_rows = load_rows(Path(args.main_metrics)) if Path(args.main_metrics).exists() else []
    payload = {
        "inputs": {
            "stage_a": str(stage_path),
            "main": str(Path(args.main_metrics)),
            "r7": str(Path(args.r7_metrics)),
        },
        "metric": METRIC,
        "r5": analyze_r5(stage_rows, main_rows, args.n_boot),
        "r3": analyze_r3(stage_rows, main_rows, args.n_boot),
        "r2": analyze_r2(stage_rows, main_rows, args.n_boot),
        "r7": analyze_r7(Path(args.r7_metrics), main_rows, args.n_boot),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(payload, Path(args.markdown))
    print(f"сохранено: {output} и {args.markdown}")


if __name__ == "__main__":
    main()
