"""Stage B offline analysis: Q4 (weighted aggregation), Q6 (per-type event metrics), Q8 (validation selection).

Uses Stage A saved scores from kaggle/article/outputs and the main metrics table.
Does not train anything.
"""

from __future__ import annotations

import collections
import json
from pathlib import Path
from typing import Any

import numpy as np

from agents.synthetic import generate_h1_data
from evaluation.stats import bootstrap_ci
from experiments.common import load_config


def fast_range_pr_auc(
    y_true: np.ndarray,
    y_score: np.ndarray,
    max_thresholds: int = 200,
) -> float:
    """Векторизованный аналог evaluation.metrics.range_pr_auc."""
    y_true_arr = np.asarray(y_true)
    y_score_arr = np.asarray(y_score, dtype=float)
    finite = np.isfinite(y_score_arr)
    positive = y_true_arr[finite] > 0
    scores = y_score_arr[finite]
    if scores.size == 0 or not positive.any():
        return float("nan")
    thresholds = np.unique(
        np.quantile(scores, np.linspace(0.0, 1.0, max_thresholds))
    )[::-1]
    total_true = float(positive.sum())
    previous_recall = 0.0
    area = 0.0
    for threshold in thresholds:
        predicted = scores >= threshold
        total_pred = float(predicted.sum())
        tp = float(np.sum(predicted & positive))
        recall = tp / total_true
        if recall > previous_recall:
            precision = tp / total_pred if total_pred > 0 else 0.0
            area += (recall - previous_recall) * precision
            previous_recall = recall
    return float(area)


def fast_select_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
) -> tuple[float, float]:
    """Векторизованный подбор порога по максимальному F1 на validation."""
    labels = np.asarray(y_true).astype(np.int8)
    scores = np.asarray(y_score, dtype=float)
    finite = np.isfinite(scores)
    labels = labels[finite]
    scores = scores[finite]
    if labels.size == 0:
        return float("nan"), float("nan")
    total_pos = int(labels.sum())
    if total_pos == 0:
        return float(scores.max()), 0.0
    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    group_ends = np.r_[
        np.where(np.diff(sorted_scores) != 0)[0],
        sorted_scores.size - 1,
    ]
    tp_cumulative = np.cumsum(sorted_labels)
    best_f1 = -1.0
    best_threshold = float(sorted_scores[0])
    for end in group_ends:
        tp = int(tp_cumulative[end])
        predicted = int(end + 1)
        precision = tp / predicted if predicted else 0.0
        recall = tp / total_pos
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if precision + recall > 0
            else 0.0
        )
        if f1 > best_f1:
            best_f1 = float(f1)
            best_threshold = float(sorted_scores[end])
    return best_threshold, best_f1

ROOT = Path(__file__).resolve().parents[2]
STAGE_A = ROOT / "results" / "article" / "stage_a" / "metrics_all.json"
MAIN = ROOT / "results" / "article" / "metrics_all.json"
OUTPUTS = ROOT / "kaggle" / "article" / "outputs"
OUT_DIR = ROOT / "results" / "article" / "stage_b"

CELL_SLUGS = {
    "r5_e1c_k16": "article-r5-e1c-k16",
    "r3_e3a_prop": "article-r3-e3a-prop",
    "r3_e3b_prop": "article-r3-e3b-prop",
    "r2_e1a_random": "article-r2-e1a-random",
    "r2_e1b_random": "article-r2-e1b-random",
    "r2_e1c_random": "article-r2-e1c-random",
    "r2_e3a_random": "article-r2-e3a-random",
    "r2_e3b_random": "article-r2-e3b-random",
}
CONFIGS = {
    cell: ROOT / "configs" / "experiments" / f"{cell}.yaml"
    for cell in CELL_SLUGS
}
KC = {
    "r5_e1c_k16": 8,
    "r3_e3a_prop": 4,
    "r3_e3b_prop": 4,
    "r2_e1a_random": 2,
    "r2_e1b_random": 4,
    "r2_e1c_random": 8,
    "r2_e3a_random": 4,
    "r2_e3b_random": 4,
}
TYPES = ("point", "contextual", "collective")


def load_rows(path: Path) -> list[dict[str, Any]]:
    return list(json.loads(path.read_text(encoding="utf-8")).get("results", []))


def score_path(row: dict[str, Any]) -> Path:
    cell = str(row["cell"])
    slug = CELL_SLUGS[cell]
    name = (
        f"seed{int(row['seed'])}_k{int(row['k'])}_"
        f"{row['strategy']}_draw{int(row.get('draw', 0))}.npz"
    )
    return (
        OUTPUTS
        / slug
        / "results"
        / "article"
        / cell
        / "scores"
        / name
    )


_DATA_CACHE: dict[tuple[str, int], dict[str, Any]] = {}


def get_data(cell: str, seed: int) -> dict[str, Any]:
    key = (cell, seed)
    if key not in _DATA_CACHE:
        _DATA_CACHE[key] = generate_h1_data(load_config(CONFIGS[cell]), seed)
    return _DATA_CACHE[key]


def weighted_score(
    agent_scores: np.ndarray,
    weights: np.ndarray,
    *,
    calibration: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    values = np.asarray(agent_scores, dtype=float).copy()
    if calibration is not None:
        mean, std = calibration
        values = (values - mean[:, None]) / std[:, None]
    valid = np.isfinite(values)
    weighted = np.where(valid, values * weights[:, None], 0.0)
    denom = np.where(valid, weights[:, None], 0.0).sum(axis=0)
    result = np.full(values.shape[1], np.nan, dtype=float)
    present = denom > 0
    result[present] = weighted.sum(axis=0)[present] / denom[present]
    return result


def calibration_stats(
    agent_val: np.ndarray,
    y_val: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    normal = np.asarray(y_val) == 0
    vals = np.asarray(agent_val, dtype=float)[:, normal]
    mean = np.nanmean(vals, axis=1)
    std = np.nanstd(vals, axis=1)
    mean = np.nan_to_num(mean, nan=0.0)
    std = np.nan_to_num(std, nan=1.0)
    std[std < 1e-9] = 1.0
    return mean, std


def evaluate_schemes(
    row: dict[str, Any],
    payload: dict[str, np.ndarray],
    y_val: np.ndarray,
    y_test: np.ndarray,
) -> dict[str, Any]:
    groups = row["grouping"]["groups"]
    sizes = np.asarray([len(group) for group in groups], dtype=float)
    n_agents = len(sizes)
    d_total = sizes.sum()
    weights = {
        "agent_mean": np.ones(n_agents) / n_agents,
        "channel_weighted": sizes / d_total,
        "sqrt_channel": np.sqrt(sizes) / np.sqrt(sizes).sum(),
    }
    agent_val = np.asarray(payload["agent_scores_validation"], dtype=float)
    agent_test = np.asarray(payload["agent_scores_test"], dtype=float)
    cal = calibration_stats(agent_val, y_val)
    result: dict[str, Any] = {}
    for name, weight in weights.items():
        score_val = weighted_score(agent_val, weight)
        score_test = weighted_score(agent_test, weight)
        threshold, _ = fast_select_threshold(y_val, score_val)
        result[name] = {
            "range_auprc": fast_range_pr_auc(y_test, score_test),
            "threshold": float(threshold),
            "score_test": score_test,
            "score_validation": score_val,
        }
    score_val = weighted_score(agent_val, weights["channel_weighted"], calibration=cal)
    score_test = weighted_score(agent_test, weights["channel_weighted"], calibration=cal)
    threshold, _ = fast_select_threshold(y_val, score_val)
    result["channel_weighted_calibrated"] = {
        "range_auprc": fast_range_pr_auc(y_test, score_test),
        "threshold": float(threshold),
        "score_test": score_test,
        "score_validation": score_val,
    }
    score_val = weighted_score(agent_val, weights["agent_mean"], calibration=cal)
    score_test = weighted_score(agent_test, weights["agent_mean"], calibration=cal)
    threshold, _ = fast_select_threshold(y_val, score_val)
    result["agent_mean_calibrated"] = {
        "range_auprc": fast_range_pr_auc(y_test, score_test),
        "threshold": float(threshold),
    }
    # sanity check against stored equal-agent score
    stored = np.asarray(payload["score_test"], dtype=float)
    result["_stored_equal_max_abs_diff"] = float(
        np.nanmax(np.abs(stored - weighted_score(agent_test, weights["agent_mean"])))
    )
    return result


def masked_type_event_auprc(
    y_score: np.ndarray,
    events: list[dict[str, Any]],
    kind: str,
) -> float:
    y_score = np.asarray(y_score, dtype=float)
    n_steps = len(y_score)
    covered = np.zeros(n_steps, dtype=bool)
    positives = np.zeros(n_steps, dtype=bool)
    for event in events:
        start = max(int(event["start"]), 0)
        stop = min(int(event["stop"]), n_steps)
        if stop <= start:
            continue
        covered[start:stop] = True
        if str(event.get("type")) == kind:
            positives[start:stop] = True
    selected = (positives | ~covered) & np.isfinite(y_score)
    if not positives[selected].any():
        return float("nan")
    return fast_range_pr_auc(positives[selected], y_score[selected])


def per_type_event_metrics(
    y_score: np.ndarray,
    events: list[dict[str, Any]],
) -> dict[str, float]:
    values = {
        kind: masked_type_event_auprc(y_score, events, kind)
        for kind in TYPES
    }
    finite = [value for value in values.values() if np.isfinite(value)]
    values["macro"] = float(np.mean(finite)) if finite else float("nan")
    return values


def event_counts(events: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {}
    for kind in TYPES:
        subset = [e for e in events if str(e.get("type")) == kind]
        result[kind] = {
            "events": float(len(subset)),
            "positive_points": float(
                sum(int(e["stop"]) - int(e["start"]) for e in subset)
            ),
        }
    return result


def mean_std(values: list[float]) -> tuple[float, float]:
    array = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if array.size == 0:
        return float("nan"), float("nan")
    std = float(array.std(ddof=1)) if array.size > 1 else 0.0
    return float(array.mean()), std


def best_k_from_means(by_k: dict[str, dict[str, Any]]) -> dict[str, Any]:
    finite = {int(k): v["mean"] for k, v in by_k.items() if np.isfinite(v["mean"])}
    if not finite:
        return {"best_k": None, "best_value": float("nan"), "q8": float("nan")}
    best = max(finite, key=finite.get)
    return {
        "best_k": int(best),
        "best_value": finite[best],
        "q8": finite.get(8, float("nan")),
        "q16": finite.get(16, float("nan")),
    }


def paired_wilcoxon(left: list[float], right: list[float]) -> dict[str, Any]:
    from scipy.stats import wilcoxon

    diffs = np.asarray(left, dtype=float) - np.asarray(right, dtype=float)
    diffs = diffs[np.isfinite(diffs)]
    if diffs.size == 0:
        return {"n": 0, "mean_difference": float("nan"), "ci95": [float("nan")] * 2, "p": float("nan")}
    if np.all(np.abs(diffs) < 1e-15):
        p = 1.0
    else:
        try:
            p = float(wilcoxon(diffs).pvalue)
        except ValueError:
            p = float("nan")
    ci = bootstrap_ci(diffs, n_boot=2000, seed=42)
    return {
        "n": int(diffs.size),
        "mean_difference": float(diffs.mean()),
        "ci95": [float(ci[0]), float(ci[1])],
        "p": p,
    }


def load_payload(row: dict[str, Any]) -> dict[str, np.ndarray]:
    path = score_path(row)
    with np.load(path) as z:
        return {key: np.asarray(z[key]) for key in z.files}


def analyze_q4(rows: list[dict[str, Any]]) -> dict[str, Any]:
    payload_cache: dict[tuple[str, int, int, str, int], dict[str, Any]] = {}

    def row_scores(row: dict[str, Any], cell_seed_data: dict[tuple[str, int], dict[str, Any]]) -> dict[str, Any]:
        cell = str(row["cell"])
        seed = int(row["seed"])
        data = cell_seed_data.get((cell, seed))
        if data is None:
            data = get_data(cell, seed)
            cell_seed_data[(cell, seed)] = data
        key = (cell, seed, int(row["k"]), str(row["strategy"]), int(row.get("draw", 0)))
        if key not in payload_cache:
            payload = load_payload(row)
            payload_cache[key] = evaluate_schemes(
                row,
                payload,
                np.asarray(data["validation"]["y"]),
                np.asarray(data["test"]["y"]),
            )
        return payload_cache[key]

    data_cache: dict[tuple[str, int], dict[str, Any]] = {}
    result: dict[str, Any] = {"proportional_cells": {}, "equal_k4_cells": {}, "equal_block_sanity": {}}

    # R3: proportional E3a/E3b, full K grid
    for cell in ("r3_e3a_prop", "r3_e3b_prop"):
        cell_rows = [
            r for r in rows
            if r["cell"] == cell and r["strategy"] == "corr_clusters" and int(r.get("draw", 0)) == 0
        ]
        schemes = ("agent_mean", "channel_weighted", "sqrt_channel", "channel_weighted_calibrated")
        by_scheme: dict[str, dict[str, list[float]]] = {s: collections.defaultdict(list) for s in schemes}
        per_seed_scheme: dict[tuple[int, int], dict[str, float]] = {}
        for row in cell_rows:
            scores = row_scores(row, data_cache)
            k = int(row["k"])
            seed = int(row["seed"])
            per_seed_scheme[(seed, k)] = {}
            for scheme in schemes:
                value = scores[scheme]["range_auprc"]
                by_scheme[scheme][str(k)].append(value)
                per_seed_scheme[(seed, k)][scheme] = value
        cell_result: dict[str, Any] = {}
        for scheme in schemes:
            q_table = {}
            for k, values in sorted(by_scheme[scheme].items(), key=lambda kv: int(kv[0])):
                mean, std = mean_std(values)
                q_table[str(k)] = {"mean": mean, "std": std, "n": len(values)}
            cell_result[scheme] = {
                "q_by_k": q_table,
                "best": best_k_from_means(q_table),
            }
        # paired weighted minus mean at K=4 and at best
        ks = sorted({int(r["k"]) for r in cell_rows})
        seeds = sorted({int(r["seed"]) for r in cell_rows})
        for k in (1, 4):
            left = [per_seed_scheme[(s, k)]["channel_weighted"] for s in seeds]
            right = [per_seed_scheme[(s, k)]["agent_mean"] for s in seeds]
            cell_result[f"paired_channel_minus_mean_k{k}"] = paired_wilcoxon(left, right)
            left_c = [per_seed_scheme[(s, k)]["channel_weighted_calibrated"] for s in seeds]
            cell_result[f"paired_calibrated_channel_minus_mean_k{k}"] = paired_wilcoxon(left_c, right)
        result["proportional_cells"][cell] = cell_result
        print(f"Q4 {cell}: done, seeds={len(seeds)}, ks={ks}", flush=True)

    # R2 corr_clusters K=Kc: equal allocation K=4 for E3a/E3b and sanity on E1
    for cell in ("r2_e1a_random", "r2_e1b_random", "r2_e1c_random", "r2_e3a_random", "r2_e3b_random"):
        cell_rows = [
            r for r in rows
            if r["cell"] == cell and r["strategy"] == "corr_clusters" and int(r.get("draw", 0)) == 0
        ]
        kc = KC[cell]
        schemes = ("agent_mean", "channel_weighted", "sqrt_channel", "channel_weighted_calibrated")
        by_scheme: dict[str, list[float]] = {s: [] for s in schemes}
        seed_values: dict[str, dict[int, float]] = {s: {} for s in schemes}
        max_diff = 0.0
        for row in cell_rows:
            scores = row_scores(row, data_cache)
            seed = int(row["seed"])
            max_diff = max(max_diff, scores["_stored_equal_max_abs_diff"])
            for scheme in schemes:
                value = scores[scheme]["range_auprc"]
                by_scheme[scheme].append(value)
                seed_values[scheme][seed] = value
        entry = {
            "k_c": kc,
            "max_abs_diff_vs_stored_equal": max_diff,
            "schemes": {
                scheme: {
                    "mean": mean_std(by_scheme[scheme])[0],
                    "std": mean_std(by_scheme[scheme])[1],
                    "n": len(by_scheme[scheme]),
                }
                for scheme in schemes
            },
        }
        for scheme in schemes:
            if scheme != "agent_mean":
                seed_common = sorted(
                    set(seed_values[scheme]) & set(seed_values["agent_mean"])
                )
                entry[f"paired_{scheme}_minus_mean"] = paired_wilcoxon(
                    [seed_values[scheme][s] for s in seed_common],
                    [seed_values["agent_mean"][s] for s in seed_common],
                )
        if cell.startswith("r2_e1"):
            result["equal_block_sanity"][cell] = entry
        else:
            result["equal_k4_cells"][cell] = entry
        print(f"Q4 {cell}: done", flush=True)
    return result


def analyze_q6(rows: list[dict[str, Any]]) -> dict[str, Any]:
    data_cache: dict[tuple[str, int], dict[str, Any]] = {}
    result: dict[str, Any] = {"cells": {}, "event_counts": {}}
    selected_cells = [
        "r5_e1c_k16",
        "r3_e3a_prop",
        "r3_e3b_prop",
        "r2_e1a_random",
        "r2_e1b_random",
        "r2_e1c_random",
        "r2_e3a_random",
        "r2_e3b_random",
    ]
    for cell in selected_cells:
        if cell.startswith("r2_"):
            cell_rows = [
                r for r in rows
                if r["cell"] == cell and r["strategy"] == "corr_clusters"
                and int(r.get("draw", 0)) == 0
            ]
        else:
            cell_rows = [
                r for r in rows
                if r["cell"] == cell and r["strategy"] == "corr_clusters"
                and int(r.get("draw", 0)) == 0
            ]
        if not cell_rows:
            continue
        by_k_int = {
            scheme: collections.defaultdict(lambda: collections.defaultdict(list))
            for scheme in ("agent_mean", "channel_weighted")
        }
        counts_list = []
        for row in cell_rows:
            seed = int(row["seed"])
            data = data_cache.get((cell, seed))
            if data is None:
                data = get_data(cell, seed)
                data_cache[(cell, seed)] = data
            events = data["test"]["events"]
            counts_list.append(event_counts(events))
            payload = load_payload(row)
            score = np.asarray(payload["score_test"], dtype=float)
            groups = row["grouping"]["groups"]
            sizes = np.asarray([len(group) for group in groups], dtype=float)
            weighted = weighted_score(
                np.asarray(payload["agent_scores_test"], dtype=float),
                sizes / sizes.sum(),
            )
            k = int(row["k"])
            for scheme, values_score in (
                ("agent_mean", score),
                ("channel_weighted", weighted),
            ):
                values = per_type_event_metrics(values_score, events)
                for name, value in values.items():
                    by_k_int[scheme][k][name].append(value)

        cell_result: dict[str, Any] = {"k_c": KC.get(cell), "n_rows": len(cell_rows), "schemes": {}}
        for scheme, by_k in by_k_int.items():
            q_table: dict[str, dict[str, dict[str, float]]] = {}
            best: dict[str, Any] = {}
            for kind in TYPES + ("macro",):
                family = {}
                for k, names in sorted(by_k.items()):
                    vals = names[kind]
                    mean, std = mean_std(vals)
                    family[str(k)] = {
                        "mean": mean,
                        "std": std,
                        "n": int(np.isfinite(vals).sum()),
                        "n_seeds_total": len(vals),
                    }
                q_table[kind] = family
                finite_pairs = {
                    int(k): v["mean"]
                    for k, v in family.items()
                    if np.isfinite(v["mean"])
                }
                kc_key = str(KC.get(cell, ""))
                best[kind] = {
                    "best_k": int(max(finite_pairs, key=finite_pairs.get)) if finite_pairs else None,
                    "best_value": float(max(finite_pairs.values())) if finite_pairs else float("nan"),
                    "value_at_kc": float(family.get(kc_key, {}).get("mean", float("nan"))),
                }
            cell_result["schemes"][scheme] = {
                "q_by_k_and_type": q_table,
                "best_by_type": best,
            }
        count_summary = {
            kind: {
                "mean_events_per_seed": float(
                    np.mean([row[kind]["events"] for row in counts_list])
                ),
                "min_events_per_seed": float(
                    np.min([row[kind]["events"] for row in counts_list])
                ),
                "mean_positive_points_per_seed": float(
                    np.mean([row[kind]["positive_points"] for row in counts_list])
                ),
                "min_positive_points_per_seed": float(
                    np.min([row[kind]["positive_points"] for row in counts_list])
                ),
            }
            for kind in TYPES
        }
        cell_result["event_counts_test"] = count_summary
        result["cells"][cell] = cell_result
        result["event_counts"][cell] = count_summary
        print(f"Q6 {cell}: done ({len(cell_rows)} rows)", flush=True)
    return result


def analyze_q8(rows: list[dict[str, Any]]) -> dict[str, Any]:
    cells = collections.defaultdict(list)
    for row in rows:
        cells[str(row["cell"])].append(row)
    result: dict[str, Any] = {}
    for cell, cell_rows in sorted(cells.items()):
        ks = sorted({int(r["k"]) for r in cell_rows})
        seeds = sorted({int(r["seed"]) for r in cell_rows})
        by_seed: dict[int, dict[int, dict[str, float]]] = collections.defaultdict(dict)
        for row in cell_rows:
            by_seed[int(row["seed"])][int(row["k"])] = {
                "validation": float(row["validation"]["range_auprc"]),
                "test": float(row["test"]["range_auprc"]),
            }
        test_mean_by_k = {
            str(k): mean_std(
                [by_seed[s][k]["test"] for s in seeds if k in by_seed[s]]
            )[0]
            for k in ks
        }
        val_mean_by_k = {
            str(k): mean_std(
                [by_seed[s][k]["validation"] for s in seeds if k in by_seed[s]]
            )[0]
            for k in ks
        }
        # structural Kc from known main cells; infer as test best not honest,
        # so use explicit mapping
        kc_map = {
            "e1a_kc2": 2,
            "e1b_kc4": 4,
            "e1c_kc8": 8,
            "e2a_b100k": 4,
            "e2b_b400k": 4,
            "e3a_unequal": 4,
            "e3b_unequal": 4,
        }
        kc = kc_map.get(cell)
        policies: dict[str, Any] = {}

        def policy_result(name: str, selector, candidates: list[int]) -> None:
            chosen = []
            test_values = []
            oracle_values = []
            frequencies: collections.Counter[int] = collections.Counter()
            for seed in seeds:
                available = [k for k in candidates if k in by_seed[seed]]
                if not available:
                    continue
                pick = selector(seed, available)
                chosen.append(pick)
                frequencies[pick] += 1
                test_values.append(by_seed[seed][pick]["test"])
                oracle_values.append(
                    max(by_seed[seed][k]["test"] for k in ks if k in by_seed[seed])
                )
            policies[name] = {
                "candidates": candidates,
                "choice_frequencies": {str(k): v for k, v in sorted(frequencies.items())},
                "mean_test_selected": mean_std(test_values)[0],
                "mean_test_oracle_per_seed": mean_std(oracle_values)[0],
                "n": len(test_values),
            }

        policy_result(
            "validation_argmax_all",
            lambda s, avail: max(avail, key=lambda k: by_seed[s][k]["validation"]),
            ks,
        )
        if kc is not None:
            policy_result(
                "validation_argmax_1_vs_kc",
                lambda s, avail: max(avail, key=lambda k: by_seed[s][k]["validation"]),
                [k for k in (1, kc) if k in ks],
            )
            policy_result(
                "always_monolith",
                lambda s, avail: 1,
                [k for k in (1,) if k in ks],
            )
            policy_result(
                "always_kc",
                lambda s, avail: kc,
                [k for k in (kc,) if k in ks],
            )
        result[cell] = {
            "k_c": kc,
            "test_mean_by_k": test_mean_by_k,
            "validation_mean_by_k": val_mean_by_k,
            "test_best_k": int(max(test_mean_by_k, key=lambda k: test_mean_by_k[k])),
            "validation_best_k": int(max(val_mean_by_k, key=lambda k: val_mean_by_k[k])),
            "policies": policies,
        }
    return result


def write_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        "# Stage B: Q4 (агрегация), Q6 (типы аномалий), Q8 (validation-выбор)",
        "",
        "> Офлайн-анализ сохранённых score Stage A; новых обучений нет.",
        "",
    ]

    q4 = payload["q4"]
    lines += ["## Q4 — взвешенная по числу каналов агрегация", ""]
    for cell, info in q4["proportional_cells"].items():
        lines += [
            f"### {cell} (proportional allocation)",
            "",
            "| K | mean | channel-weighted | sqrt-weighted | channel-weighted calibrated |",
            "|---:|---:|---:|---:|---:|",
        ]
        schemes = ["agent_mean", "channel_weighted", "sqrt_channel", "channel_weighted_calibrated"]
        ks = sorted({int(k) for s in schemes for k in info[s]["q_by_k"]})
        for k in ks:
            row = [f"| {k}"]
            for scheme in schemes:
                item = info[scheme]["q_by_k"].get(str(k), {})
                row.append(f"{item.get('mean', float('nan')):.4f}")
            lines.append(" | ".join(row) + " |")
        lines += [""]
        for scheme in schemes:
            best = info[scheme]["best"]
            lines.append(f"- **{scheme}**: K* = {best['best_k']}, Q = {best['best_value']:.4f}")
        lines += [""]
    lines += ["### Equal allocation, K=Kc (R2 corr_clusters)", ""]
    lines += [
        "| Клетка | Kc | mean | channel-weighted | Δ | 95% CI | p | calibrated |",
        "|---|---:|---:|---:|---:|---|---:|---:|",
    ]
    for cell, info in {**q4["equal_k4_cells"], **q4["equal_block_sanity"]}.items():
        sm = info["schemes"]
        pair = info.get("paired_channel_weighted_minus_mean", {})
        lines.append(
            f"| {cell} | {info['k_c']} | {sm['agent_mean']['mean']:.4f} | "
            f"{sm['channel_weighted']['mean']:.4f} | "
            f"{pair.get('mean_difference', float('nan')):+.4f} | "
            f"[{pair.get('ci95', [float('nan'), float('nan')])[0]:+.4f}; "
            f"{pair.get('ci95', [float('nan'), float('nan')])[1]:+.4f}] | "
            f"{pair.get('p', float('nan')):.4f} | "
            f"{sm['channel_weighted_calibrated']['mean']:.4f} |"
        )
    lines += [""]

    q6 = payload["q6"]
    lines += ["## Q6 — событийная метрика по типам аномалий", ""]
    for cell, info in q6["cells"].items():
        lines += [
            f"### {cell}",
            "",
            f"Kc={info['k_c']}; строк={info['n_rows']}.",
            "",
            "| тип | mean: K* | Q(best) | Q(Kc) | channel-weighted: K* | Q(best) | Q(Kc) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for kind in TYPES + ("macro",):
            b_mean = info["schemes"]["agent_mean"]["best_by_type"][kind]
            b_w = info["schemes"]["channel_weighted"]["best_by_type"][kind]
            lines.append(
                f"| {kind} | {b_mean['best_k']} | {b_mean['best_value']:.4f} | "
                f"{b_mean['value_at_kc']:.4f} | {b_w['best_k']} | "
                f"{b_w['best_value']:.4f} | {b_w['value_at_kc']:.4f} |"
            )
        lines.append("")
        lines.append("Событий на test-ряд (среднее/минимум):")
        for kind in TYPES:
            cnt = info["event_counts_test"][kind]
            lines.append(
                f"- {kind}: events {cnt['mean_events_per_seed']:.1f} "
                f"(min {cnt['min_events_per_seed']:.0f}), "
                f"positive points {cnt['mean_positive_points_per_seed']:.1f} "
                f"(min {cnt['min_positive_points_per_seed']:.0f})"
            )
        lines.append("")

    q8 = payload["q8"]
    lines += ["## Q8 — выбор K по validation (ретроспектива на основных 560 строках)", ""]
    lines += [
        "| Клетка | Kc | test-best K | val-best K | val-argmax all: test | 1-vs-Kc: test | always Kc | always monolith | oracle per seed |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cell, info in q8.items():
        pol = info["policies"]
        lines.append(
            f"| {cell} | {info['k_c']} | {info['test_best_k']} | "
            f"{info['validation_best_k']} | "
            f"{pol['validation_argmax_all']['mean_test_selected']:.4f} | "
            f"{pol.get('validation_argmax_1_vs_kc', {}).get('mean_test_selected', float('nan')):.4f} | "
            f"{pol.get('always_kc', {}).get('mean_test_selected', float('nan')):.4f} | "
            f"{pol.get('always_monolith', {}).get('mean_test_selected', float('nan')):.4f} | "
            f"{pol['validation_argmax_all']['mean_test_oracle_per_seed']:.4f} |"
        )
    lines += [""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    stage_rows = load_rows(STAGE_A)
    main_rows = load_rows(MAIN)
    print(f"loaded stage A rows={len(stage_rows)}, main rows={len(main_rows)}", flush=True)
    payload = {
        "inputs": {"stage_a": str(STAGE_A), "main": str(MAIN)},
        "q4": analyze_q4(stage_rows),
        "q6": analyze_q6(stage_rows),
        "q8": analyze_q8(main_rows),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    output = OUT_DIR / "summary.json"
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(payload, OUT_DIR / "summary.md")
    print(f"saved {output} and {OUT_DIR / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
