"""Внешние опорные модели: деревья, лес, бустинг, изолирующий лес, МГК.

Сравнение с нашим методом по качеству, времени обучения/вывода и размеру.
Запуск:
    python -m experiments.article.run_baselines --cells e1a_kc2,e1b_kc4,e1c_kc8
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np

from agents.synthetic import generate_h1_data
from evaluation.metrics import (
    detection_delay,
    range_pr_auc,
    select_threshold,
    summarize,
    threshold_for_alarm_budget,
)
from experiments.common import load_config

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = {
    "e1a_kc2": "configs/article/e1a_kc2.yaml",
    "e1b_kc4": "configs/article/e1b_kc4.yaml",
    "e1c_kc8": "configs/article/e1c_kc8.yaml",
    "e2a_b100k": "configs/article/e2a_b100k.yaml",
}

WINDOW = 50
N_CALIB = 750  # вторая половина validation


def features(x: np.ndarray, window: int = WINDOW) -> np.ndarray:
    """Признаки точки: центрированное окно, 8 статистик на канал."""
    n, d = x.shape
    half = window // 2
    padded = np.pad(x, ((half, window - half - 1), (0, 0)), mode="edge")
    result = np.zeros((n, d * 8), dtype=np.float32)
    for t in range(n):
        seg = padded[t : t + window]  # (window, d)
        mean = seg.mean(axis=0)
        std = seg.std(axis=0)
        mn = seg.min(axis=0)
        mx = seg.max(axis=0)
        first = seg[0]
        last = seg[-1]
        slope = (last - first) / window
        energy = (seg**2).mean(axis=0)
        result[t] = np.concatenate(
            [mean, std, mn, mx, first, last, slope, energy]
        )
    return result


def model_metrics(
    score_calib: np.ndarray,
    y_calib: np.ndarray,
    score_test: np.ndarray,
    y_test: np.ndarray,
) -> dict[str, float]:
    threshold, _ = select_threshold(y_calib, score_calib)
    metrics = summarize(y_test, score_test, threshold)
    from evaluation.metrics import event_f1
    threshold_alarm, alarm_rate = threshold_for_alarm_budget(score_calib, 10.0)
    if np.isfinite(threshold_alarm):
        alarm_metrics = event_f1(y_test, score_test, threshold_alarm)
        delay = detection_delay(y_test, score_test, threshold_alarm)
        metrics["event_recall_at_budget"] = alarm_metrics["event_recall"]
        metrics["event_f1_at_budget"] = alarm_metrics["event_f1"]
        metrics["alarms_per_1000"] = alarm_rate
        metrics["delay_median"] = delay["delay_median"]
    else:
        metrics["event_recall_at_budget"] = 0.0
        metrics["event_f1_at_budget"] = 0.0
        metrics["alarms_per_1000"] = 0.0
        metrics["delay_median"] = float("nan")
    metrics["threshold"] = float(threshold)
    return metrics


def model_size(model: Any) -> dict[str, float]:
    payload = pickle.dumps(model)
    result: dict[str, float] = {"model_bytes": float(len(payload))}
    if hasattr(model, "estimators_"):
        result["n_estimators"] = float(len(model.estimators_))
        try:
            result["n_nodes"] = float(
                sum(est.tree_.node_count for est in model.estimators_)
            )
            result["n_leaves"] = float(
                sum(est.tree_.n_leaves for est in model.estimators_)
            )
        except AttributeError:
            pass
    if hasattr(model, "tree_"):
        result["n_nodes"] = float(model.tree_.node_count)
        result["n_leaves"] = float(model.tree_.n_leaves)
        result["max_depth"] = float(model.tree_.max_depth)
    if hasattr(model, "coef_"):
        result["n_coefficients"] = float(np.asarray(model.coef_).size)
    if hasattr(model, "components_"):
        result["n_components"] = float(model.components_.shape[0])
    return result


def supervised_models() -> dict[str, Any]:
    from sklearn.ensemble import (
        ExtraTreesClassifier,
        HistGradientBoostingClassifier,
        RandomForestClassifier,
    )
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier

    return {
        "дерево решений": DecisionTreeClassifier(
            class_weight="balanced", random_state=0
        ),
        "случайный лес": RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=0, n_jobs=-1
        ),
        "экстремальные деревья": ExtraTreesClassifier(
            n_estimators=200, class_weight="balanced", random_state=0, n_jobs=-1
        ),
        "градиентный бустинг": HistGradientBoostingClassifier(
            max_iter=200, random_state=0
        ),
        "логистическая регрессия": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=500, class_weight="balanced"),
        ),
        "метод k ближайших соседей": make_pipeline(
            StandardScaler(), KNeighborsClassifier(n_neighbors=5, n_jobs=-1)
        ),
    }


def unsupervised_models() -> dict[str, Any]:
    from sklearn.decomposition import PCA
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import StandardScaler

    return {
        "изолирующий лес": IsolationForest(
            n_estimators=200, random_state=0, n_jobs=-1
        ),
        "восстановление по главным компонентам": PCA(n_components=16),
        "масштабированные признаки": StandardScaler(),
    }


def predict_scores(model: Any, name: str, x: np.ndarray) -> np.ndarray:
    if name == "восстановление по главным компонентам":
        recon = model.inverse_transform(model.transform(x))
        return ((x - recon) ** 2).mean(axis=1)
    if name == "масштабированные признаки":
        scaled = model.transform(x)
        return (scaled**2).mean(axis=1)
    if name == "изолирующий лес":
        return -model.score_samples(x)
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(x)
        if probabilities.ndim == 2 and probabilities.shape[1] >= 2:
            return probabilities[:, 1]
        classes = getattr(model, "classes_", np.array([0]))
        if len(classes) == 1 and int(classes[0]) == 1:
            return np.ones(len(x), dtype=float)
        return np.zeros(len(x), dtype=float)
    if hasattr(model, "decision_function"):
        return model.decision_function(x)
    return np.asarray(model.predict(x), dtype=float)


def run_cell(
    api: Any,
    cell: str,
    config_path: Path,
    seeds: list[int],
) -> list[dict[str, Any]]:
    config = load_config(config_path)
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        data = generate_h1_data(config, seed)
        x_train = data["train"]["x"]
        x_val = data["validation"]["x"]
        y_val = data["validation"]["y"]
        x_test = data["test"]["x"]
        y_test = data["test"]["y"]

        f_train = features(x_train)
        f_val = features(x_val)
        f_test = features(x_test)

        # с учителем: метки validation, порог по скользящему контролю (5 блоков)
        from sklearn.model_selection import StratifiedKFold

        n_splits = 5
        for name in supervised_models():
            oof = np.zeros(len(y_val), dtype=float)
            fit_time = 0.0
            predict_time = 0.0
            splitter = StratifiedKFold(
                n_splits=n_splits, shuffle=True, random_state=seed
            )
            for train_idx, calib_idx in splitter.split(f_val, y_val):
                fold_model = supervised_models()[name]
                started = time.perf_counter()
                fold_model.fit(f_val[train_idx], y_val[train_idx])
                fit_time += time.perf_counter() - started
                started = time.perf_counter()
                oof[calib_idx] = predict_scores(
                    fold_model, name, f_val[calib_idx]
                )
                predict_time += time.perf_counter() - started
            model = supervised_models()[name]
            started = time.perf_counter()
            model.fit(f_val, y_val)
            fit_time += time.perf_counter() - started
            started = time.perf_counter()
            score_test = predict_scores(model, name, f_test)
            predict_time += time.perf_counter() - started
            metrics = model_metrics(oof, y_val, score_test, y_test)
            rows.append(
                {
                    "cell": cell,
                    "seed": seed,
                    "model": name,
                    "group": "с учителем",
                    "fit_seconds": fit_time,
                    "predict_seconds": predict_time,
                    "n_features": int(f_test.shape[1]),
                    "n_train": int(len(y_val)),
                    "n_test": int(len(y_test)),
                    **metrics,
                    **model_size(model),
                }
            )

        for name, model in unsupervised_models().items():
            started = time.perf_counter()
            model.fit(f_train)
            fit_time = time.perf_counter() - started
            started = time.perf_counter()
            score_calib = predict_scores(model, name, f_val)
            score_test = predict_scores(model, name, f_test)
            predict_time = time.perf_counter() - started
            metrics = model_metrics(score_calib, y_val, score_test, y_test)
            rows.append(
                {
                    "cell": cell,
                    "seed": seed,
                    "model": name,
                    "group": "без учителя",
                    "fit_seconds": fit_time,
                    "predict_seconds": predict_time,
                    "n_features": int(f_test.shape[1]),
                    "n_train": int(len(f_train)),
                    "n_test": int(len(y_test)),
                    **metrics,
                    **model_size(model),
                }
            )

        print(f"{cell} seed {seed} done", flush=True)
    return rows


def write_markdown(rows: list[dict[str, Any]], path: Path) -> None:
    cells = sorted({row["cell"] for row in rows})
    lines = ["# Внешние опорные модели", ""]
    for cell in cells:
        lines += [
            f"## {cell}",
            "",
            "| модель | группа | range-based PR-AUC | точечная AP | событийная F-мера (overlap) | время обучения, с | время вывода, с | размер, КБ | узлы | параметры |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        names = sorted({row["model"] for row in rows if row["cell"] == cell})
        for name in names:
            subset = [r for r in rows if r["cell"] == cell and r["model"] == name]
            def mean(key: str) -> float:
                vals = [r.get(key) for r in subset if r.get(key) is not None]
                return float(np.mean(vals)) if vals else float("nan")
            lines.append(
                f"| {name} | {subset[0]['group']} | "
                f"{mean('range_auprc'):.4f} | {mean('auprc'):.4f} | "
                f"{mean('event_f1'):.4f} | {mean('fit_seconds'):.4f} | "
                f"{mean('predict_seconds'):.4f} | "
                f"{mean('model_bytes') / 1024:.1f} | "
                f"{mean('n_nodes'):.0f} | {mean('n_coefficients'):.0f} |"
            )
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cells", default="e1a_kc2,e1b_kc4,e1c_kc8")
    parser.add_argument("--seeds", default="0-9")
    parser.add_argument("--output", default="results/article/baselines.json")
    parser.add_argument("--markdown", default="results/article/baselines.md")
    args = parser.parse_args()

    if "-" in args.seeds:
        start, stop = args.seeds.split("-", 1)
        seeds = list(range(int(start), int(stop) + 1))
    else:
        seeds = [int(item) for item in args.seeds.split(",")]

    rows: list[dict[str, Any]] = []
    for cell in [item.strip() for item in args.cells.split(",") if item.strip()]:
        rows.extend(run_cell(None, cell, ROOT / CONFIGS[cell], seeds))

    output = Path(args.output) if Path(args.output).is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps({"n_results": len(rows), "results": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    markdown = Path(args.markdown) if Path(args.markdown).is_absolute() else ROOT / args.markdown
    write_markdown(rows, markdown)
    print("saved", output, markdown)


if __name__ == "__main__":
    main()
