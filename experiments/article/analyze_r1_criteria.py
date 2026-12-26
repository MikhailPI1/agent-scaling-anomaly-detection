"""R1 structural side: критерии B1 и качество greedy-кластеризации при разных within_corr."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_rand_score

from agents.selector import (
    ChannelSelector,
    correlation_matrix,
    greedy_corr_groups,
    preserved_correlation,
)
from agents.synthetic import generate_block_series
from experiments.article.validity_vs_q import evaluate_cell

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "article" / "r1_correlation"
RHOS = (0.05, 0.2, 0.4, 0.6, 0.7, 0.75, 0.8)
TRUE_LABELS = np.array([0, 0, 1, 1, 2, 2, 3, 3])


def main() -> None:
    result: dict[str, object] = {"n_channels": 8, "k_c": 4, "seeds": list(range(10)), "rhos": {}}
    for rho in RHOS:
        criteria = evaluate_cell(
            k_c=4,
            n_channels=8,
            seeds=list(range(10)),
            n_steps=5000,
            within_corr=rho,
            phi=0.9,
            max_k=8,
            n_boot=10,
            n_ref=5,
        )
        ari_values = []
        preserved_values = []
        for seed in range(10):
            block = generate_block_series(
                n_steps=5000,
                n_channels=8,
                n_groups=4,
                seed=seed,
                within_corr=rho,
                phi=0.9,
            )
            corr = correlation_matrix(block["x"])
            groups = greedy_corr_groups(corr, 4)
            labels = np.zeros(8, dtype=int)
            for gi, group in enumerate(groups):
                for ch in group:
                    labels[ch] = gi
            ari_values.append(float(adjusted_rand_score(TRUE_LABELS, labels)))
            preserved_values.append(
                float(preserved_correlation(corr, groups))
                / float(np.sum(np.triu(corr, k=1) ** 2))
            )
        summary = criteria["summary"]
        result["rhos"][str(rho)] = {
            "criteria": {
                name: {"mode": item["mode"], "share": item["share"]}
                for name, item in summary.items()
            },
            "greedy_ari_mean": float(np.mean(ari_values)),
            "greedy_ari_min": float(np.min(ari_values)),
            "greedy_exact_share": float(np.mean(np.isclose(ari_values, 1.0))),
            "preserved_share_mean": float(np.mean(preserved_values)),
        }
        print(f"rho={rho}: done", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "criteria.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# R1 — структурные критерии и greedy-кластеризация при разных within_corr",
        "",
        "| rho | силуэт | CH | gap max | gap Тибш. | стабильность | дендрограмма | greedy ARI (сред./мин) | greedy точный блок |",
        "|---:|---|---|---|---|---|---|---:|---:|",
    ]
    for rho in RHOS:
        item = result["rhos"][str(rho)]
        c = item["criteria"]

        def fmt(name: str) -> str:
            return f"{c[name]['mode']} ({c[name]['share']:.0%})"

        lines.append(
            f"| {rho} | {fmt('silhouette')} | {fmt('calinski_harabasz')} | "
            f"{fmt('gap_argmax')} | {fmt('gap')} | {fmt('stability')} | "
            f"{fmt('dendrogram')} | {item['greedy_ari_mean']:.2f} / "
            f"{item['greedy_ari_min']:.2f} | {item['greedy_exact_share']:.0%} |"
        )
    (OUT / "criteria.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("saved", OUT / "criteria.json", OUT / "criteria.md")


if __name__ == "__main__":
    main()
