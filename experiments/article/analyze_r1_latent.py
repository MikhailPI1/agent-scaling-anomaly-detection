"""Анализ эксперимента латентной ёмкости: latent_dim x K при rho=0.4/0.6."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wilcoxon

from agents.synthetic import generate_h1_data
from evaluation.stats import bootstrap_ci
from experiments.article.analyze_r1_mechanism import (
    fast_range_pr_auc,
    masked_type_ap,
)
from experiments.common import load_config

ROOT = Path(__file__).resolve().parents[2]
LATENT_METRICS = ROOT / "results" / "article" / "r1_latent" / "metrics_all.json"
R1_METRICS = ROOT / "results" / "article" / "r1_correlation" / "metrics_all.json"
OUT_DIR = ROOT / "results" / "article" / "r1_latent"
OUTPUTS = ROOT / "kaggle" / "article" / "outputs"
CASES = {
    ("0.4", "8"): {
        "cell": "r1_e1b_rho040_z8",
        "slug": "article-r1-e1b-rho040-z8",
        "config": ROOT / "configs" / "experiments" / "r1_e1b_rho040_z8.yaml",
        "source": "latent",
    },
    ("0.4", "16"): {
        "cell": "r1_e1b_rho040_z16",
        "slug": "article-r1-e1b-rho040-z16",
        "config": ROOT / "configs" / "experiments" / "r1_e1b_rho040_z16.yaml",
        "source": "latent",
    },
    ("0.4", "32"): {
        "cell": "r1_e1b_rho040",
        "slug": "article-r1-e1b-rho040",
        "config": ROOT / "configs" / "experiments" / "r1_e1b_rho040.yaml",
        "source": "r1",
    },
    ("0.6", "8"): {
        "cell": "r1_e1b_rho060_z8",
        "slug": "article-r1-e1b-rho060-z8",
        "config": ROOT / "configs" / "experiments" / "r1_e1b_rho060_z8.yaml",
        "source": "latent",
    },
    ("0.6", "32"): {
        "cell": "r1_e1b_rho060",
        "slug": "article-r1-e1b-rho060",
        "config": ROOT / "configs" / "experiments" / "r1_e1b_rho060.yaml",
        "source": "r1",
    },
}
TYPES = ("point", "contextual", "collective")


def mean_std(values: list[float]) -> tuple[float, float]:
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if arr.size == 0:
        return float("nan"), float("nan")
    return float(arr.mean()), (float(arr.std(ddof=1)) if arr.size > 1 else 0.0)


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
    ci = bootstrap_ci(d, n_boot=2000, seed=91)
    return {
        "n": int(d.size),
        "delta": float(d.mean()),
        "ci95": [float(ci[0]), float(ci[1])],
        "p": p,
    }


def score_npz(slug: str, cell: str, seed: int, k: int) -> Path:
    return (
        OUTPUTS
        / slug
        / "results"
        / "article"
        / cell
        / "scores"
        / f"seed{seed}_k{k}_corr_clusters_draw0.npz"
    )


def mechanism_for(
    slug: str,
    cell: str,
    config: dict[str, Any],
    k: int,
    data_cache: dict[tuple[str, int], dict[str, Any]],
) -> dict[str, Any]:
    normal_means: list[float] = []
    anomaly_means: list[float] = []
    normal_stds: list[float] = []
    contrasts: list[float] = []
    spill_lifts: list[float] = []
    type_values: dict[str, list[float]] = {name: [] for name in TYPES}
    for seed in range(10):
        key = (cell, seed)
        if key not in data_cache:
            data_cache[key] = generate_h1_data(config, seed)
        data = data_cache[key]
        y_test = np.asarray(data["test"]["y"])
        events = data["test"]["events"]
        with np.load(score_npz(slug, cell, seed, k)) as payload:
            score = np.asarray(payload["score_test"], dtype=float)
            contrib = (
                np.asarray(payload["contributions_test"], dtype=float)
                if "contributions_test" in payload.files
                else None
            )
        normal = y_test == 0
        anomaly = y_test == 1
        nv = score[normal & np.isfinite(score)]
        av = score[anomaly & np.isfinite(score)]
        nm, ns, am = float(nv.mean()), float(nv.std()), float(av.mean())
        normal_means.append(nm)
        normal_stds.append(ns)
        anomaly_means.append(am)
        contrasts.append((am - nm) / ns if ns > 1e-12 else float("nan"))
        for kind in TYPES:
            type_values[kind].append(masked_type_ap(score, events, kind))
        if contrib is not None and contrib.ndim == 2 and contrib.shape[1] == 8:
            base = np.nanmean(contrib[normal], axis=0)
            base_mean = float(np.nanmean(base))
            spills = []
            for event in events:
                start = max(int(event["start"]), 0)
                stop = min(int(event["stop"]), len(y_test))
                channels = [int(c) for c in event.get("channels", [])]
                others = [c for c in range(8) if c not in channels]
                if stop > start and others:
                    spills.append(
                        float(np.nanmean(contrib[start:stop][:, others]))
                        / max(base_mean, 1e-12)
                    )
            if spills:
                spill_lifts.append(float(np.mean(spills)))
    out = {
        "normal_mean": float(np.nanmean(normal_means)),
        "normal_std": float(np.nanmean(normal_stds)),
        "anomaly_mean": float(np.nanmean(anomaly_means)),
        "contrast_z": float(np.nanmean(contrasts)),
        "spillover_lift": float(np.nanmean(spill_lifts)) if spill_lifts else float("nan"),
    }
    out["type_event_ap"] = {
        kind: float(np.nanmean(vals)) for kind, vals in type_values.items()
    }
    out["type_event_ap"]["macro"] = float(
        np.nanmean(list(out["type_event_ap"].values()))
    )
    return out


def main() -> None:
    latent_rows = list(
        json.loads(LATENT_METRICS.read_text(encoding="utf-8")).get("results", [])
    )
    r1_rows = list(
        json.loads(R1_METRICS.read_text(encoding="utf-8")).get("results", [])
    )
    rows_by_cell: dict[str, list[dict]] = {}
    for row in latent_rows + r1_rows:
        rows_by_cell.setdefault(str(row.get("cell")), []).append(row)
    result: dict[str, Any] = {"cases": {}}
    data_cache: dict[tuple[str, int], dict[str, Any]] = {}
    seed_q: dict[tuple[str, str], dict[int, dict[int, float]]] = {}
    for (rho, z), info in CASES.items():
        rows = [
            r for r in rows_by_cell.get(info["cell"], [])
            if r.get("strategy", "corr_clusters") == "corr_clusters"
            and int(r.get("draw", 0)) == 0
        ]
        if not rows:
            result["cases"][f"rho{rho}_z{z}"] = {"status": "no data"}
            continue
        config = load_config(info["config"])
        by_k: dict[int, list[float]] = {}
        seed_map: dict[int, dict[int, float]] = {}
        for row in rows:
            value = row.get("test", {}).get("range_auprc")
            if value is None or not np.isfinite(float(value)):
                continue
            k = int(row["k"])
            seed = int(row["seed"])
            by_k.setdefault(k, []).append(float(value))
            seed_map.setdefault(seed, {})[k] = float(value)
        seed_q[(rho, z)] = seed_map
        q_table = {
            str(k): {
                "mean": mean_std(vals)[0],
                "std": mean_std(vals)[1],
                "n": len(vals),
            }
            for k, vals in sorted(by_k.items())
        }
        best_k = int(max(q_table, key=lambda k: q_table[k]["mean"]))
        mech = {
            f"k{k}": mechanism_for(
                info["slug"], info["cell"], config, k, data_cache
            )
            for k in (1, 4)
        }
        q1_list = [seed_map[s][1] for s in sorted(seed_map) if 1 in seed_map[s]]
        q4_list = [seed_map[s][4] for s in sorted(seed_map) if 4 in seed_map[s]]
        result["cases"][f"rho{rho}_z{z}"] = {
            "rho": float(rho),
            "latent_dim": int(z),
            "q_by_k": q_table,
            "best_k": best_k,
            "best_q": q_table[str(best_k)]["mean"],
            "q4_minus_q1": paired(q4_list, q1_list),
            "mechanism": mech,
        }
        print(f"rho={rho} z={z}: done", flush=True)

    # paired z8/z16 vs z32 at K=1 and K=4
    for (rho, z), info in CASES.items():
        key = f"rho{rho}_z{z}"
        if key not in result["cases"] or "status" in result["cases"][key]:
            continue
        if z == "32":
            continue
        base_key = f"rho{rho}_z32"
        if base_key not in result["cases"] or "status" in result["cases"][base_key]:
            continue
        current = seed_q.get((rho, z), {})
        base = seed_q.get((rho, "32"), {})
        comparisons = {}
        for k in (1, 4):
            seeds = sorted(set(current) & set(base))
            left = [current[s][k] for s in seeds if k in current[s] and k in base[s]]
            right = [base[s][k] for s in seeds if k in current[s] and k in base[s]]
            comparisons[f"k{k}_minus_z32"] = paired(left, right)
        result["cases"][key]["vs_z32"] = comparisons

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# Эксперимент латентной ёмкости (E1b, rho=0.4/0.6)",
        "",
        "| rho | z | K* | Q(K*) | Q(1) | Q(4) | Q(4)−Q(1) [95% CI]; p | contrast z (K=4) | spillover (K=4) |",
        "|---:|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    for key, info in result["cases"].items():
        if info.get("status"):
            continue
        q = info["q_by_k"]
        m = info["mechanism"]
        d = info["q4_minus_q1"]
        lines.append(
            f"| {info['rho']} | {info['latent_dim']} | {info['best_k']} | "
            f"{info['best_q']:.4f} | {q.get('1', {}).get('mean', float('nan')):.4f} | "
            f"{q.get('4', {}).get('mean', float('nan')):.4f} | "
            f"{d['delta']:+.4f} [{d['ci95'][0]:+.4f};{d['ci95'][1]:+.4f}]; {d['p']:.4f} | "
            f"{m['k4']['contrast_z']:+.3f} | {m['k4']['spillover_lift']:.3f} |"
        )
    lines += [
        "",
        "Парные сравнения с latent_dim=32 (10 зёрен):",
        "",
        "| rho | z | ΔQ(1) [95% CI]; p | ΔQ(4) [95% CI]; p |",
        "|---:|---:|---|---|",
    ]
    for key, info in result["cases"].items():
        if info.get("status") or "vs_z32" not in info:
            continue
        d1 = info["vs_z32"]["k1_minus_z32"]
        d4 = info["vs_z32"]["k4_minus_z32"]
        lines.append(
            f"| {info['rho']} | {info['latent_dim']} | "
            f"{d1['delta']:+.4f} [{d1['ci95'][0]:+.4f};{d1['ci95'][1]:+.4f}]; {d1['p']:.4f} | "
            f"{d4['delta']:+.4f} [{d4['ci95'][0]:+.4f};{d4['ci95'][1]:+.4f}]; {d4['p']:.4f} |"
        )
    (OUT_DIR / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("saved", OUT_DIR / "summary.json", OUT_DIR / "summary.md")


if __name__ == "__main__":
    main()
