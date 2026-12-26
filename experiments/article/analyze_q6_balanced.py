"""Q6: сбалансированный по типам аномалий анализ (E1a/E1b/E1c, 20 seeds)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from agents.synthetic import generate_h1_data
from experiments.article.analyze_r1_mechanism import masked_type_ap
from experiments.article.analyze_stage_b import weighted_score
from experiments.common import load_config

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "results" / "article" / "q6" / "metrics_all.json"
OUT_DIR = ROOT / "results" / "article" / "q6"
OUTPUTS = ROOT / "kaggle" / "article" / "outputs"
TYPES = ("point", "contextual", "collective")
CELLS = {
    "q6_e1a_balanced": {
        "slug": "article-q6-e1a-balanced",
        "config": ROOT / "configs" / "experiments" / "q6_e1a_balanced.yaml",
        "k_c": 2,
    },
    "q6_e1b_balanced": {
        "slug": "article-q6-e1b-balanced",
        "config": ROOT / "configs" / "experiments" / "q6_e1b_balanced.yaml",
        "k_c": 4,
    },
    "q6_e1c_balanced": {
        "slug": "article-q6-e1c-balanced",
        "config": ROOT / "configs" / "experiments" / "q6_e1c_balanced.yaml",
        "k_c": 8,
    },
}
SCHEMES = ("agent_mean", "channel_weighted")


def mean_std(values: list[float]) -> tuple[float, float]:
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if arr.size == 0:
        return float("nan"), float("nan")
    return float(arr.mean()), (float(arr.std(ddof=1)) if arr.size > 1 else 0.0)


def score_path(cell: str, slug: str, seed: int, k: int) -> Path:
    return (
        OUTPUTS
        / slug
        / "results"
        / "article"
        / cell
        / "scores"
        / f"seed{seed}_k{k}_corr_clusters_draw0.npz"
    )


def main() -> None:
    if not INPUT.exists():
        raise SystemExit(f"Нет файла {INPUT}")
    rows = list(json.loads(INPUT.read_text(encoding="utf-8")).get("results", []))
    payload: dict[str, Any] = {"metric": "range_auprc", "cells": {}}
    data_cache: dict[tuple[str, int], dict[str, Any]] = {}
    for cell, info in CELLS.items():
        cell_rows = [
            r for r in rows
            if r.get("cell") == cell
            and r.get("strategy", "corr_clusters") == "corr_clusters"
            and int(r.get("draw", 0)) == 0
        ]
        if not cell_rows:
            payload["cells"][cell] = {"status": "no data"}
            continue
        config = load_config(info["config"])
        by_scheme: dict[str, dict[int, dict[str, list[float]]]] = {
            scheme: {} for scheme in SCHEMES
        }
        overall_by_k: dict[int, list[float]] = {}
        counts_per_type = {kind: [] for kind in TYPES}
        positive_points = {kind: [] for kind in TYPES}
        for row in cell_rows:
            seed = int(row["seed"])
            k = int(row["k"])
            key = (cell, seed)
            if key not in data_cache:
                data_cache[key] = generate_h1_data(config, seed)
            data = data_cache[key]
            events = data["test"]["events"]
            for kind in TYPES:
                subset = [e for e in events if str(e.get("type")) == kind]
                counts_per_type[kind].append(len(subset))
                positive_points[kind].append(
                    sum(int(e["stop"]) - int(e["start"]) for e in subset)
                )
            path = score_path(cell, info["slug"], seed, k)
            with np.load(path) as z:
                score = np.asarray(z["score_test"], dtype=float)
                agents = np.asarray(z["agent_scores_test"], dtype=float)
            groups = row["grouping"]["groups"]
            sizes = np.asarray([len(g) for g in groups], dtype=float)
            weighted = weighted_score(agents, sizes / sizes.sum())
            overall_by_k.setdefault(k, []).append(
                float(row["test"]["range_auprc"])
            )
            for scheme, score_values in (
                ("agent_mean", score),
                ("channel_weighted", weighted),
            ):
                bucket = by_scheme[scheme].setdefault(k, {n: [] for n in TYPES + ("macro",)})
                type_values = {
                    kind: masked_type_ap(score_values, events, kind)
                    for kind in TYPES
                }
                finite = [v for v in type_values.values() if np.isfinite(v)]
                type_values["macro"] = float(np.mean(finite)) if finite else float("nan")
                for name, value in type_values.items():
                    bucket[name].append(value)

        cell_result: dict[str, Any] = {
            "k_c": info["k_c"],
            "n_rows": len(cell_rows),
            "event_counts": {
                kind: {
                    "mean_events": float(np.mean(counts_per_type[kind])),
                    "min_events": float(np.min(counts_per_type[kind])),
                    "mean_positive_points": float(np.mean(positive_points[kind])),
                    "min_positive_points": float(np.min(positive_points[kind])),
                }
                for kind in TYPES
            },
            "overall_q_by_k": {
                str(k): {
                    "mean": mean_std(values)[0],
                    "std": mean_std(values)[1],
                    "n": len(values),
                }
                for k, values in sorted(overall_by_k.items())
            },
            "schemes": {},
        }
        for scheme in SCHEMES:
            q_table: dict[str, Any] = {}
            best: dict[str, Any] = {}
            for kind in TYPES + ("macro",):
                family = {}
                for k, bucket in sorted(by_scheme[scheme].items()):
                    mean, std = mean_std(bucket[kind])
                    family[str(k)] = {
                        "mean": mean,
                        "std": std,
                        "n": int(np.isfinite(bucket[kind]).sum()),
                    }
                q_table[kind] = family
                finite = {
                    int(k): v["mean"]
                    for k, v in family.items()
                    if np.isfinite(v["mean"])
                }
                kc = str(info["k_c"])
                best[kind] = {
                    "best_k": int(max(finite, key=finite.get)) if finite else None,
                    "best_value": float(max(finite.values())) if finite else float("nan"),
                    "value_at_kc": float(family.get(kc, {}).get("mean", float("nan"))),
                }
            cell_result["schemes"][scheme] = {
                "q_by_k_and_type": q_table,
                "best_by_type": best,
            }
        payload["cells"][cell] = cell_result
        print(f"{cell}: done", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# Q6 — сбалансированный по типам аномалий анализ",
        "",
        "> E1a/E1b/E1c, K=1..8, 20 seeds, по 8 событий каждого типа в validation/test.",
        "",
    ]
    for cell, info in payload["cells"].items():
        if info.get("status"):
            lines += [f"## {cell}: {info['status']}", ""]
            continue
        lines += [f"## {cell} (Kc={info['k_c']})", ""]
        lines += [
            "| тип | mean: K* | Q(best) | Q(Kc) | weighted: K* | Q(best) | Q(Kc) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for kind in TYPES + ("macro",):
            bm = info["schemes"]["agent_mean"]["best_by_type"][kind]
            bw = info["schemes"]["channel_weighted"]["best_by_type"][kind]
            lines.append(
                f"| {kind} | {bm['best_k']} | {bm['best_value']:.4f} | "
                f"{bm['value_at_kc']:.4f} | {bw['best_k']} | "
                f"{bw['best_value']:.4f} | {bw['value_at_kc']:.4f} |"
            )
        lines += ["", "События на test-ряд:"]
        for kind, count in info["event_counts"].items():
            lines.append(
                f"- {kind}: {count['mean_events']:.1f} событий "
                f"(мин. {count['min_events']:.0f}), "
                f"точек {count['mean_positive_points']:.1f}"
            )
        lines.append("")
    (OUT_DIR / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("saved", OUT_DIR / "summary.json", OUT_DIR / "summary.md")


if __name__ == "__main__":
    main()
