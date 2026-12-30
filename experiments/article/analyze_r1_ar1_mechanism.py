"""Механизм R1: сравнение white и AR(1)-шума при rho = 0.05...0.8.

Использует только сохранённые score/contributions; считает контраст аномалии,
переток на соседние каналы, типовые событийные AP и корреляцию агентов при
K=1 и K=4.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from agents.synthetic import generate_h1_data
from experiments.article.analyze_r1_mechanism import local_metrics, load_npz
from experiments.common import load_config

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "results" / "article" / "r1_ar1"

CASES = [
    (0.05, "r1_e1b_rho005", "article-r1-e1b-rho5", "configs/experiments/r1_e1b_rho005.yaml",
     "r1_ar1_e1b_rho005", "article-r1-ar1-e1b-rho005", "configs/experiments/r1_ar1_e1b_rho005.yaml"),
    (0.2, "r1_e1b_rho020", "article-r1-e1b-rho020", "configs/experiments/r1_e1b_rho020.yaml",
     "r1_ar1_e1b_rho020", "article-r1-ar1-e1b-rho020", "configs/experiments/r1_ar1_e1b_rho020.yaml"),
    (0.4, "r1_e1b_rho040", "article-r1-e1b-rho040", "configs/experiments/r1_e1b_rho040.yaml",
     "r1_ar1_e1b_rho040", "article-r1-ar1-e1b-rho040", "configs/experiments/r1_ar1_e1b_rho040.yaml"),
    (0.6, "r1_e1b_rho060", "article-r1-e1b-rho060", "configs/experiments/r1_e1b_rho060.yaml",
     "r1_ar1_e1b_rho060", "article-r1-ar1-e1b-rho060", "configs/experiments/r1_ar1_e1b_rho060.yaml"),
    (0.7, "r1_e1b_rho070", "article-r1-e1b-rho070", "configs/experiments/r1_e1b_rho070.yaml",
     "r1_ar1_e1b_rho070", "article-r1-ar1-e1b-rho070", "configs/experiments/r1_ar1_e1b_rho070.yaml"),
    (0.75, "r1_e1b_rho075", "article-r1-e1b-rho075", "configs/experiments/r1_e1b_rho075.yaml",
     "r1_ar1_e1b_rho075", "article-r1-ar1-e1b-rho075", "configs/experiments/r1_ar1_e1b_rho075.yaml"),
    (0.8, "e1b_kc4", "article-e1b-kc4", "configs/article/e1b_kc4.yaml",
     "r1_ar1_e1b_rho080", "article-r1-ar1-e1b-rho080", "configs/experiments/r1_ar1_e1b_rho080.yaml"),
]


def _score_stats(
    mode: str,
    cell: str,
    slug: str,
    config_path: Path,
    ks: tuple[int, ...],
    data_cache: dict[tuple[str, int], dict[str, Any]],
) -> dict[str, Any]:
    config = load_config(config_path)
    result: dict[str, Any] = {}
    for k in ks:
        contrasts = []
        normal_means = []
        normal_stds = []
        anomaly_means = []
        self_lifts = []
        spillovers = []
        agent_corrs = []
        type_aps: dict[str, list[float]] = {}
        for seed in range(10):
            key = (str(config_path), seed)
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
                type_aps.setdefault(name, []).append(value)
            if "contributions_test" in payload:
                contrib = np.asarray(payload["contributions_test"], dtype=float)
                if contrib.ndim == 2 and contrib.shape[1] == 8:
                    normal_mask = y_test == 0
                    base_mean = float(np.nanmean(np.nanmean(contrib[normal_mask], axis=0)))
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
                        self_lifts.append(float(np.mean(self_vals)))
                    if spill_vals:
                        spillovers.append(float(np.mean(spill_vals)))
            if k > 1 and "agent_scores_test" in payload:
                agents = np.asarray(payload["agent_scores_test"], dtype=float)
                normal = y_test == 0
                valid = agents[:, normal]
                corr = np.corrcoef(valid)
                off = corr[~np.eye(corr.shape[0], dtype=bool)]
                if off.size:
                    agent_corrs.append(float(np.nanmean(off)))
        result[f"k{k}"] = {
            "normal_mean": float(np.nanmean(normal_means)),
            "normal_std": float(np.nanmean(normal_stds)),
            "anomaly_mean": float(np.nanmean(anomaly_means)),
            "contrast_z": float(np.nanmean(contrasts)),
            "self_channel_lift": float(np.nanmean(self_lifts)) if self_lifts else float("nan"),
            "spillover_lift": float(np.nanmean(spillovers)) if spillovers else float("nan"),
            "agent_score_corr": float(np.nanmean(agent_corrs)) if agent_corrs else float("nan"),
            "type_event_ap": {
                name: float(np.nanmean(vals)) if vals else float("nan")
                for name, vals in type_aps.items()
            },
        }
    return result


def main() -> None:
    data_cache: dict[tuple[str, int], dict[str, Any]] = {}
    out: dict[str, Any] = {"cases": {}}
    for rho, w_cell, w_slug, w_cfg, a_cell, a_slug, a_cfg in CASES:
        print(f"rho={rho} ...", flush=True)
        out["cases"][str(rho)] = {
            "white": _score_stats(
                "white", w_cell, w_slug, ROOT / w_cfg, (1, 4), data_cache
            ),
            "ar1": _score_stats(
                "ar1", a_cell, a_slug, ROOT / a_cfg, (1, 4), data_cache
            ),
        }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "mechanism_white_vs_ar1.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# R1-AR1: механизм white vs AR(1)-шум",
        "",
        "| rho | режим | K | normal mean | normal std | anomaly mean | contrast z | self lift | spillover | agent corr | point AP | contextual AP | collective AP | macro AP |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rho, *_ in CASES:
        for mode in ("white", "ar1"):
            for k in (1, 4):
                info = out["cases"][str(rho)][mode][f"k{k}"]
                tap = info["type_event_ap"]
                lines.append(
                    f"| {rho} | {mode} | {k} | {info['normal_mean']:.4g} | "
                    f"{info['normal_std']:.4g} | {info['anomaly_mean']:.4g} | "
                    f"{info['contrast_z']:+.3f} | {info['self_channel_lift']:.3f} | "
                    f"{info['spillover_lift']:.3f} | {info['agent_score_corr']:.3f} | "
                    f"{tap.get('point', float('nan')):.4f} | "
                    f"{tap.get('contextual', float('nan')):.4f} | "
                    f"{tap.get('collective', float('nan')):.4f} | "
                    f"{tap.get('macro', float('nan')):.4f} |"
                )
    (OUT_DIR / "mechanism_white_vs_ar1.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print("saved", OUT_DIR / "mechanism_white_vs_ar1.md")


if __name__ == "__main__":
    main()
