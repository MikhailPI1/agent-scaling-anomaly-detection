"""Механизм R1: почему при слабой корреляции монолит обыгрывает разбиение.

Читает сохранённые score R1-ядер и перегенерирует метки/события по конфигам.
Считает для K=1 и K=4:
- средний score на нормальных/аномальных точках и контраст;
- потиповые событийные метрики;
- вклад каналов (anomaly lift) и переток ошибки на соседние каналы;
- корреляцию score агентов.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from agents.synthetic import generate_h1_data
from experiments.common import load_config

ROOT = Path(__file__).resolve().parents[2]
R1_METRICS = ROOT / "results" / "article" / "r1_correlation" / "metrics_all.json"
OUTPUTS = ROOT / "kaggle" / "article" / "outputs"
OUT_DIR = ROOT / "results" / "article" / "r1_correlation"
TYPES = ("point", "contextual", "collective")
RHOS = [
    (0.05, "r1_e1b_rho005", "article-r1-e1b-rho5", "configs/experiments/r1_e1b_rho005.yaml", (1, 4)),
    (0.2, "r1_e1b_rho020", "article-r1-e1b-rho020", "configs/experiments/r1_e1b_rho020.yaml", (1, 4)),
    (0.4, "r1_e1b_rho040", "article-r1-e1b-rho040", "configs/experiments/r1_e1b_rho040.yaml", (1, 4)),
    (0.6, "r1_e1b_rho060", "article-r1-e1b-rho060", "configs/experiments/r1_e1b_rho060.yaml", (1, 4)),
    (0.7, "r1_e1b_rho070", "article-r1-e1b-rho070", "configs/experiments/r1_e1b_rho070.yaml", (1, 4)),
    (0.75, "r1_e1b_rho075", "article-r1-e1b-rho075", "configs/experiments/r1_e1b_rho075.yaml", (1, 4)),
    (0.8, "r2_e1b_random", "article-r2-e1b-random", "configs/experiments/r2_e1b_random.yaml", (4,)),
]


def fast_range_pr_auc(y_true: np.ndarray, y_score: np.ndarray, max_thresholds: int = 200) -> float:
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
    previous = 0.0
    area = 0.0
    for threshold in thresholds:
        predicted = scores >= threshold
        pred_sum = float(predicted.sum())
        tp = float(np.sum(predicted & positive))
        recall = tp / total_true
        if recall > previous:
            area += (recall - previous) * (tp / pred_sum if pred_sum else 0.0)
            previous = recall
    return float(area)


def masked_type_ap(score: np.ndarray, events: list[dict[str, Any]], kind: str) -> float:
    score = np.asarray(score, dtype=float)
    n = len(score)
    covered = np.zeros(n, dtype=bool)
    pos = np.zeros(n, dtype=bool)
    for event in events:
        start = max(int(event["start"]), 0)
        stop = min(int(event["stop"]), n)
        if stop <= start:
            continue
        covered[start:stop] = True
        if str(event.get("type")) == kind:
            pos[start:stop] = True
    selected = (pos | ~covered) & np.isfinite(score)
    if not pos[selected].any():
        return float("nan")
    return fast_range_pr_auc(pos[selected], score[selected])


def local_metrics(score: np.ndarray, y: np.ndarray, events: list[dict[str, Any]]) -> dict[str, Any]:
    normal = y == 0
    anomaly = y == 1
    normal_values = score[normal & np.isfinite(score)]
    anomaly_values = score[anomaly & np.isfinite(score)]
    normal_mean = float(np.mean(normal_values)) if normal_values.size else float("nan")
    normal_std = float(np.std(normal_values)) if normal_values.size else float("nan")
    anomaly_mean = float(np.mean(anomaly_values)) if anomaly_values.size else float("nan")
    contrast = (
        float((anomaly_mean - normal_mean) / normal_std)
        if np.isfinite(normal_std) and normal_std > 1e-12
        else float("nan")
    )
    type_ap = {kind: masked_type_ap(score, events, kind) for kind in TYPES}
    finite = [v for v in type_ap.values() if np.isfinite(v)]
    type_ap["macro"] = float(np.mean(finite)) if finite else float("nan")
    return {
        "normal_mean": normal_mean,
        "normal_std": normal_std,
        "anomaly_mean": anomaly_mean,
        "contrast_z": contrast,
        "n_anomaly_points": int(anomaly.sum()),
        "type_event_ap": type_ap,
    }


def load_npz(slug: str, cell: str, seed: int, k: int) -> dict[str, np.ndarray]:
    path = (
        OUTPUTS
        / slug
        / "results"
        / "article"
        / cell
        / "scores"
        / f"seed{seed}_k{k}_corr_clusters_draw0.npz"
    )
    with np.load(path) as payload:
        return {key: np.asarray(payload[key]) for key in payload.files}


def main() -> None:
    result: dict[str, Any] = {"by_rho": {}}
    data_cache: dict[tuple[str, int], dict[str, Any]] = {}
    for rho, cell, slug, config_path, ks in RHOS:
        if not (OUTPUTS / slug).exists():
            result["by_rho"][str(rho)] = {"status": "no output"}
            continue
        config = load_config(ROOT / config_path)
        per_k: dict[str, Any] = {}
        for k in ks:
            metrics_list = {"k1": [], "k4": []}
            type_lists: dict[str, list[float]] = {name: [] for name in TYPES + ("macro",)}
            normal_means: list[float] = []
            normal_stds: list[float] = []
            anomaly_means: list[float] = []
            contrasts: list[float] = []
            spillover: list[float] = []
            self_lift: list[float] = []
            agent_corr: list[float] = []
            for seed in range(10):
                key = (cell, seed)
                if key not in data_cache:
                    data_cache[key] = generate_h1_data(config, seed)
                data = data_cache[key]
                y_test = np.asarray(data["test"]["y"])
                events = data["test"]["events"]
                payload = load_npz(slug, cell, seed, k)
                score = np.asarray(payload["score_test"], dtype=float)
                lm = local_metrics(score, y_test, events)
                normal_means.append(lm["normal_mean"])
                normal_stds.append(lm["normal_std"])
                anomaly_means.append(lm["anomaly_mean"])
                contrasts.append(lm["contrast_z"])
                for name, value in lm["type_event_ap"].items():
                    type_lists[name].append(value)
                # channel contributions: anomaly channels vs normal background
                if "contributions_test" in payload:
                    contrib = np.asarray(payload["contributions_test"], dtype=float)
                    if contrib.ndim == 2 and contrib.shape[1] == 8:
                        normal_mask = y_test == 0
                        base = np.nanmean(contrib[normal_mask], axis=0)
                        base_mean = float(np.nanmean(base))
                        self_vals = []
                        spill_vals = []
                        for event in events:
                            start = max(int(event["start"]), 0)
                            stop = min(int(event["stop"]), len(y_test))
                            channels = [int(c) for c in event.get("channels", []) if 0 <= int(c) < 8]
                            if stop <= start or not channels:
                                continue
                            seg = contrib[start:stop]
                            own = float(np.nanmean(seg[:, channels]))
                            others = [c for c in range(8) if c not in channels]
                            other = float(np.nanmean(seg[:, others])) if others else float("nan")
                            self_vals.append(own / max(base_mean, 1e-12))
                            spill_vals.append(other / max(base_mean, 1e-12))
                        if self_vals:
                            self_lift.append(float(np.mean(self_vals)))
                        if spill_vals:
                            spillover.append(float(np.mean(spill_vals)))
                if k > 1 and "agent_scores_test" in payload:
                    agents = np.asarray(payload["agent_scores_test"], dtype=float)
                    normal = y_test == 0
                    valid = agents[:, normal]
                    corr = np.corrcoef(valid)
                    off = corr[~np.eye(corr.shape[0], dtype=bool)]
                    if off.size:
                        agent_corr.append(float(np.nanmean(off)))
            per_k[f"k{k}"] = {
                "normal_mean": float(np.nanmean(normal_means)),
                "normal_std": float(np.nanmean(normal_stds)),
                "anomaly_mean": float(np.nanmean(anomaly_means)),
                "contrast_z": float(np.nanmean(contrasts)),
                "self_channel_lift": float(np.nanmean(self_lift)) if self_lift else float("nan"),
                "spillover_lift": float(np.nanmean(spillover)) if spillover else float("nan"),
                "agent_score_corr": float(np.nanmean(agent_corr)) if agent_corr else float("nan"),
                "type_event_ap": {
                    name: float(np.nanmean(values)) if values else float("nan")
                    for name, values in type_lists.items()
                },
            }
        existing = result["by_rho"].get(str(rho), {})
        if isinstance(existing, dict):
            existing.update(per_k)
            result["by_rho"][str(rho)] = existing
        else:
            result["by_rho"][str(rho)] = per_k
        print(f"rho={rho}: done", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "mechanism.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# R1 — механизм: чем отличается монолит (K=1) и разбиение (K=4)",
        "",
        "| rho | K | normal mean | normal std | anomaly mean | contrast z | own-channel lift | spillover lift | agent score corr | point AP | contextual AP | collective AP | macro AP |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rho, _cell, _slug, _cfg, ks in RHOS:
        item = result["by_rho"].get(str(rho), {})
        if item.get("status") or not item:
            lines.append(f"| {rho} | — | нет данных | | | | | | | | |")
            continue
        for k in ks:
            info = item.get(f"k{k}", {})
            tap = info.get("type_event_ap", {})
            lines.append(
                f"| {rho} | {k} | {info.get('normal_mean', float('nan')):.4g} | "
                f"{info.get('normal_std', float('nan')):.4g} | "
                f"{info.get('anomaly_mean', float('nan')):.4g} | "
                f"{info.get('contrast_z', float('nan')):+.3f} | "
                f"{info.get('self_channel_lift', float('nan')):.3f} | "
                f"{info.get('spillover_lift', float('nan')):.3f} | "
                f"{info.get('agent_score_corr', float('nan')):.3f} | "
                f"{tap.get('point', float('nan')):.4f} | "
                f"{tap.get('contextual', float('nan')):.4f} | "
                f"{tap.get('collective', float('nan')):.4f} | "
                f"{tap.get('macro', float('nan')):.4f} |"
            )
    (OUT_DIR / "mechanism.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("saved", OUT_DIR / "mechanism.json", OUT_DIR / "mechanism.md")


if __name__ == "__main__":
    main()
