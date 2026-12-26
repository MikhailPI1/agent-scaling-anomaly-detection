"""B1: что выбирают структурные критерии и что выбирает Q(K).

Считает силуэт, Калинского–Харабаша, gap-статистику, стабильность и срез
дендрограммы на генераторе H10 для разных истинных чисел блоков K_c.
Сравнивает выбранное K с ранним сеточным оптимумом Q(K) из H10
(значения Q(K) можно передать через --stats или взять из готового артефакта).

Запуск:
    python -m experiments.article.validity_vs_q
    python -m experiments.article.validity_vs_q --seeds 0-9 --output results/article/validity_vs_q.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_METRICS = ROOT / "results" / "article" / "metrics_all.json"
DEFAULT_OUTPUT = ROOT / "results" / "article" / "validity_vs_q.json"
DEFAULT_MARKDOWN = ROOT / "results" / "article" / "validity_vs_q.md"

# K_c -> (D, комментарий). Блоки держим по 2 канала, кроме K_c=2 (4 канала),
# чтобы K_c=8 не выродился в блоки по одному каналу (M5).
CELLS: dict[int, int] = {2: 8, 4: 8, 8: 16}


def parse_seeds(text: str) -> list[int]:
    """RU: '0-9' или '0,1,2' -> список seed."""
    if "-" in text:
        start, stop = text.split("-", 1)
        return list(range(int(start), int(stop) + 1))
    return [int(item) for item in text.split(",") if item.strip()]


def correlation_distance(x: np.ndarray) -> np.ndarray:
    """RU: d_ij = 1 - |rho_ij|, как в agents/selector.py."""
    rho = np.corrcoef(x, rowvar=False)
    rho = np.nan_to_num(rho, nan=0.0, posinf=0.0, neginf=0.0)
    distance = 1.0 - np.abs(rho)
    distance = (distance + distance.T) / 2.0
    np.fill_diagonal(distance, 0.0)
    return distance


def correlation_features(x: np.ndarray) -> np.ndarray:
    """RU: признаки канала — его корреляции с остальными."""
    rho = np.corrcoef(x, rowvar=False)
    rho = np.nan_to_num(rho, nan=0.0, posinf=0.0, neginf=0.0)
    return rho


def cluster_labels(distance: np.ndarray, k: int) -> np.ndarray:
    """RU: среднее сцепление по корреляционному расстоянию, срез на k групп."""
    condensed = squareform(distance, checks=False)
    tree = linkage(condensed, method="average")
    return fcluster(tree, k, criterion="maxclust") - 1


def safe_silhouette(distance: np.ndarray, labels: np.ndarray, k: int) -> float:
    """RU: средний силуэт по предвычисленному расстоянию (без sklearn)."""
    if len(np.unique(labels)) < k or k < 2 or len(labels) <= k:
        return float("nan")
    n = len(labels)
    scores = []
    for i in range(n):
        same = labels == labels[i]
        same[i] = False
        if not same.any():
            scores.append(0.0)
            continue
        a = float(distance[i, same].mean())
        b = float(
            min(
                distance[i, labels == other].mean()
                for other in np.unique(labels)
                if other != labels[i]
            )
        )
        denom = max(a, b)
        scores.append(0.0 if denom < 1e-12 else (b - a) / denom)
    return float(np.mean(scores))


def _kmeans(
    features: np.ndarray,
    k: int,
    rng: np.random.Generator,
    n_init: int = 10,
    max_iter: int = 100,
) -> tuple[np.ndarray, float]:
    """RU: простой k-means для маленьких матриц (D <= 16)."""
    n = len(features)
    best_labels = np.zeros(n, dtype=int)
    best_inertia = float("inf")
    for _ in range(n_init):
        centers = features[rng.choice(n, size=k, replace=False)].copy()
        labels = np.zeros(n, dtype=int)
        for _ in range(max_iter):
            d2 = ((features[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
            new_labels = d2.argmin(axis=1)
            new_centers = centers.copy()
            for j in range(k):
                members = features[new_labels == j]
                if len(members):
                    new_centers[j] = members.mean(axis=0)
            if np.array_equal(new_labels, labels) and np.allclose(
                new_centers, centers
            ):
                labels = new_labels
                centers = new_centers
                break
            labels, centers = new_labels, new_centers
        d2 = ((features[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        inertia = float(d2.min(axis=1).sum())
        if inertia < best_inertia:
            best_inertia, best_labels = inertia, labels
    return best_labels, best_inertia


def calinski_harabasz(features: np.ndarray, labels: np.ndarray) -> float:
    """RU: индекс Калинского–Харабаша (без sklearn)."""
    n, d = features.shape
    k = len(np.unique(labels))
    if k < 2 or k >= n:
        return float("nan")
    overall = features.mean(axis=0)
    ssb = 0.0
    ssw = 0.0
    for label in np.unique(labels):
        members = features[labels == label]
        center = members.mean(axis=0)
        ssb += len(members) * float(((center - overall) ** 2).sum())
        ssw += float(((members - center) ** 2).sum())
    if ssw < 1e-12:
        return float("nan")
    return float((ssb / (k - 1)) / (ssw / (n - k)))


def adjusted_rand(labels_a: np.ndarray, labels_b: np.ndarray) -> float:
    """RU: adjusted Rand index (без sklearn)."""
    n = len(labels_a)
    if n < 2:
        return 1.0
    _, a = np.unique(labels_a, return_inverse=True)
    _, b = np.unique(labels_b, return_inverse=True)
    table = np.zeros((a.max() + 1, b.max() + 1), dtype=float)
    np.add.at(table, (a, b), 1.0)
    comb = lambda x: x * (x - 1) / 2.0  # noqa: E731
    sum_ij = comb(table).sum()
    sum_a = comb(table.sum(axis=1)).sum()
    sum_b = comb(table.sum(axis=0)).sum()
    total = comb(float(n))
    expected = sum_a * sum_b / total if total else 0.0
    maximum = 0.5 * (sum_a + sum_b)
    denom = maximum - expected
    return 1.0 if abs(denom) < 1e-12 else float((sum_ij - expected) / denom)


def gap_statistic(
    features: np.ndarray,
    k: int,
    rng: np.random.Generator,
    n_ref: int = 10,
) -> tuple[float, float]:
    """RU: gap-статистика Тибширани; возвращает (gap, s_k)."""
    _, inertia = _kmeans(features, k, rng)
    inertia = inertia + 1e-12
    lows = features.min(axis=0)
    highs = features.max(axis=0)
    ref_logs = []
    for _ in range(n_ref):
        reference = rng.uniform(lows, highs, size=features.shape)
        _, ref_inertia = _kmeans(reference, k, rng)
        ref_logs.append(np.log(ref_inertia + 1e-12))
    ref_logs = np.asarray(ref_logs)
    gap = float(ref_logs.mean() - np.log(inertia))
    sd = float(ref_logs.std(ddof=1)) if n_ref > 1 else 0.0
    s_k = sd * np.sqrt(1.0 + 1.0 / n_ref)
    return gap, s_k


def stability_score(
    x: np.ndarray,
    k: int,
    labels_full: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = 20,
) -> float:
    """RU: средний ARI между кластеризацией на бутстрэп-подвыборке и полной."""
    scores = []
    n_steps = len(x)
    for _ in range(n_boot):
        indices = rng.integers(0, n_steps, size=n_steps)
        sample = x[indices]
        distance = correlation_distance(sample)
        labels = cluster_labels(distance, k)
        scores.append(float(adjusted_rand(labels_full, labels)))
    return float(np.mean(scores))


def dendrogram_cut(distance: np.ndarray) -> int:
    """RU: K по максимальному относительному скачку высот слияния."""
    condensed = squareform(distance, checks=False)
    tree = linkage(condensed, method="average")
    heights = tree[:, 2]
    if len(heights) < 2:
        return 1
    ratios = heights[1:] / np.maximum(heights[:-1], 1e-12)
    merge_index = int(np.argmax(ratios)) + 1  # индекс слияния
    n_channels = distance.shape[0]
    return int(n_channels - merge_index)


def evaluate_cell(
    k_c: int,
    n_channels: int,
    seeds: list[int],
    n_steps: int = 5000,
    within_corr: float = 0.8,
    phi: float = 0.9,
    max_k: int = 8,
    n_boot: int = 20,
    n_ref: int = 10,
) -> dict[str, Any]:
    from agents.synthetic import generate_block_series

    k_max = min(max_k, n_channels - 1)
    rows: list[dict[str, Any]] = []

    for seed in seeds:
        block = generate_block_series(
            n_steps=n_steps,
            n_channels=n_channels,
            n_groups=k_c,
            seed=seed,
            within_corr=within_corr,
            phi=phi,
        )
        x = block["x"]
        distance = correlation_distance(x)
        features = correlation_features(x)

        clustered = {
            k: cluster_labels(distance, k) for k in range(2, k_max + 1)
        }
        silhouette = {
            k: safe_silhouette(distance, clustered[k], k)
            for k in range(2, k_max + 1)
        }
        ch = {
            k: calinski_harabasz(features, clustered[k])
            for k in range(2, k_max + 1)
        }
        rng = np.random.default_rng(seed + 7919)
        stability = {
            k: stability_score(x, k, clustered[k], rng, n_boot=n_boot)
            for k in range(2, k_max + 1)
        }
        gaps: dict[int, float] = {}
        gap_s: dict[int, float] = {}
        for k in range(2, k_max + 1):
            gap_value, s_k = gap_statistic(features, k, rng, n_ref=n_ref)
            gaps[k] = gap_value
            gap_s[k] = s_k

        # Правило Тибширани: минимальное k, где gap(k) >= gap(k+1) - s_{k+1}.
        gap_choice = k_max
        for k in range(2, k_max):
            if gaps[k] >= gaps[k + 1] - gap_s[k + 1]:
                gap_choice = k
                break
        gap_argmax = int(max(gaps, key=gaps.get))

        rows.append(
            {
                "seed": seed,
                "silhouette": max(silhouette, key=silhouette.get),
                "calinski_harabasz": max(ch, key=ch.get),
                "gap": gap_choice,
                "gap_argmax": gap_argmax,
                "stability": max(stability, key=stability.get),
                "dendrogram": dendrogram_cut(distance),
                "silhouette_by_k": {str(k): v for k, v in silhouette.items()},
                "ch_by_k": {str(k): v for k, v in ch.items()},
                "gap_by_k": {str(k): v for k, v in gaps.items()},
                "stability_by_k": {str(k): v for k, v in stability.items()},
            }
        )

    criteria = (
        "silhouette",
        "calinski_harabasz",
        "gap",
        "gap_argmax",
        "stability",
        "dendrogram",
    )
    summary: dict[str, Any] = {}
    for criterion in criteria:
        choices = [int(row[criterion]) for row in rows]
        counts = Counter(choices)
        summary[criterion] = {
            "mode": int(counts.most_common(1)[0][0]),
            "share": float(counts.most_common(1)[0][1] / len(choices)),
            "choices": choices,
        }
    return {
        "k_c": k_c,
        "n_channels": n_channels,
        "seeds": seeds,
        "n_steps": n_steps,
        "within_corr": within_corr,
        "max_k": k_max,
        "summary": summary,
        "rows": rows,
    }


def load_q(
    metrics_path: Path,
    cell: str = "e1b_kc4",
    metric: str = "auprc",
    k_values: tuple[int, ...] = (1, 2, 4, 8),
) -> dict[str, Any]:
    """RU: Q(K) из `metrics_all.json` (по умолчанию — вспомогательный
    точечный AUPRC клетки e1b_kc4, а не основная range_auprc)."""
    if not metrics_path.exists():
        raise FileNotFoundError(
            f"Нет {metrics_path}; нужен results/article/metrics_all.json"
        )
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    rows = payload.get("results", [])
    by_k: dict[int, list[float]] = {}
    seeds: set[int] = set()
    for row in rows:
        if row.get("cell") != cell:
            continue
        if row.get("strategy", "corr_clusters") != "corr_clusters":
            continue
        if int(row.get("draw", 0)) != 0:
            continue
        k = int(row.get("k", 0))
        if k not in k_values:
            continue
        value = row.get("test", {}).get(metric)
        if value is None or not np.isfinite(float(value)):
            continue
        by_k.setdefault(k, []).append(float(value))
        seeds.add(int(row.get("seed", 0)))
    missing = [k for k in k_values if k not in by_k]
    if missing:
        raise ValueError(
            f"В {metrics_path} нет значений cell={cell} metric={metric} "
            f"для K={missing}"
        )
    q_by_k = {k: float(np.mean(by_k[k])) for k in k_values}
    best_k = int(max(q_by_k, key=q_by_k.get))
    return {
        "q_by_k": {str(k): q_by_k[k] for k in k_values},
        "best_k": best_k,
        "best_q": q_by_k[best_k],
        "metric": metric,
        "n_seeds": len(seeds),
        "cell": cell,
    }


def write_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        "# B1 — структурные критерии против Q(K)",
        "",
        "> Артефакт `validity_vs_q.json`. Без обучения сети: критерии считаются",
        "> по корреляционной матрице генератора. Q(K) — вспомогательный",
        "> **точечный AUPRC** (`auprc`, не основная `range_auprc`) клетки",
        f"> `{payload['q_cell']}` (K_c=4); основные результаты статьи —",
        "> `results/article/analysis.md`.",
        "",
        "## Q(K) в нашем стенде (точечный AUPRC, клетка e1b_kc4)",
        "",
        "| K | Q(K) |",
        "|---:|---:|",
    ]
    for k, q in payload["q"].items():
        lines.append(f"| {k} | {q:.4f} |")
    lines += [
        "",
        f"Сеточный оптимум: **K = {payload['q_best_k']}**, "
        f"Q = {payload['q_best_q']:.4f}.",
        "",
        "## Что выбирают критерии",
        "",
        "| K_c | D | силуэт | CH | gap (argmax) | gap (Тибширани) | стабильность | дендрограмма |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cell in payload["cells"]:
        summary = cell["summary"]

        def fmt(name: str) -> str:
            item = summary[name]
            return f"{item['mode']} ({item['share']:.0%})"

        lines.append(
            f"| {cell['k_c']} | {cell['n_channels']} | {fmt('silhouette')} | "
            f"{fmt('calinski_harabasz')} | {fmt('gap_argmax')} | "
            f"{fmt('gap')} | {fmt('stability')} | {fmt('dendrogram')} |"
        )
    lines += [
        "",
        "В скобках — доля зёрен, на которых критерий выбрал это K.",
        "",
        "## Как читать",
        "",
        "- Критерии отвечают на вопрос «сколько кластеров описывает структуру», "
        "а не «сколько агентов нужно для детекции».",
        "- При `K_c = 4` все критерии и Q(K) дают 4 — это конфаундер, а не "
        "подтверждение: чтобы разделить механизм и угадывание структуры, нужно "
        "менять `K_c` (E1).",
        "- Сдвиг критериев вслед за `K_c` подтверждает, что они измеряют именно "
        "структуру; это и есть основание для E1.",
        "- На неравных блоках (E3a/E3b) критерии всё ещё видят `K_c=4`, но Q(K) "
        "лучше у монолита `K=1`; поэтому критерии дают кандидата `K_c`, а вопрос "
        "«дробить ли» решает сравнение с монолитом на validation (при отсутствии "
        "меток — осторожный монолит).",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="0-9")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--max-k", type=int, default=8)
    parser.add_argument("--n-boot", type=int, default=20)
    parser.add_argument("--n-ref", type=int, default=10)
    parser.add_argument("--cells", default="2,4,8")
    parser.add_argument("--metrics", default=str(DEFAULT_METRICS))
    parser.add_argument("--q-cell", default="e1b_kc4")
    parser.add_argument("--q-metric", default="auprc")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--markdown", default=str(DEFAULT_MARKDOWN))
    args = parser.parse_args()

    seeds = parse_seeds(args.seeds)
    cells = [int(item) for item in args.cells.split(",")]

    q_payload = load_q(
        Path(args.metrics),
        cell=args.q_cell,
        metric=args.q_metric,
    )
    cell_payloads = [
        evaluate_cell(
            k_c=k_c,
            n_channels=CELLS[k_c],
            seeds=seeds,
            n_steps=args.steps,
            max_k=args.max_k,
            n_boot=args.n_boot,
            n_ref=args.n_ref,
        )
        for k_c in cells
    ]

    payload = {
        "q": q_payload["q_by_k"],
        "q_best_k": q_payload["best_k"],
        "q_best_q": q_payload["best_q"],
        "q_metric": q_payload["metric"],
        "q_cell": q_payload["cell"],
        "q_n_seeds": q_payload["n_seeds"],
        "cells": cell_payloads,
        "note": (
            "Критерии считаются по корреляционной матрице без обучения; "
            "Q(K) — точечный AUPRC (не основная range_auprc) клетки "
            f"{q_payload['cell']} при K_c=4. Вспомогательная иллюстрация; "
            "для неравных блоков (E3) структурные критерии дают K_c, но не "
            "решают вопрос о выгоде дробления — нужно validation-сравнение "
            "с монолитом."
        ),
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_markdown(payload, Path(args.markdown))
    print(f"сохранено: {output}")
    print(f"сводка: {args.markdown}")


if __name__ == "__main__":
    main()
