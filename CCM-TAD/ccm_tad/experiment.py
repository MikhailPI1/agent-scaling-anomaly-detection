"""RU: запуск CCM-TAD на клетках статьи E1a/E1b/E1c.

Один прогон = одна клетка, одно зерно, одно число кластеров M.
Сохраняет метрики в том же формате, что и наша работа, с checkpointing.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.synthetic import generate_h1_data  # noqa: E402
from ccm_tad.clustering import cluster_channels, cluster_sizes  # noqa: E402
from ccm_tad.data import (  # noqa: E402
    errors_to_series,
    errors_to_series_full,
    fit_minmax,
    make_full_windows,
    make_prediction_windows,
    transform_minmax,
)
from ccm_tad.model import (  # noqa: E402
    CCMTAD,
    count_state_bytes,
    count_trainable_parameters,
    parameter_count_formula,
)
from evaluation.metrics import (  # noqa: E402
    detection_delay,
    event_f1,
    select_threshold,
    summarize,
    threshold_for_alarm_budget,
)
from experiments.common import load_config  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402

CELL_CONFIG = {
    "e1a_kc2": "configs/article/e1a_kc2.yaml",
    "e1b_kc4": "configs/article/e1b_kc4.yaml",
    "e1c_kc8": "configs/article/e1c_kc8.yaml",
}

DEFAULTS = {
    "window_size": 50,
    "target_parameters": 230000,
    "num_mix": 1,
    "tfactor": 1,
    "dfactor": 1,
    "dropout": 0.05,
    "embedding_dropout": 0.05,
    "input_dropout": 0.0,
    "batch_size": 64,
    "lr": 1e-3,
    "epochs": 50,
}


def parse_int_list(value: str) -> list[int]:
    """RU: '0-9', '1,2,3' или '0-4,7' -> список целых."""
    result: list[int] = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, stop = part.split("-", 1)
            result.extend(range(int(start), int(stop) + 1))
        else:
            result.append(int(part))
    return sorted(dict.fromkeys(result))


def match_budget(
    cluster_ids: Sequence[int],
    n_channels: int,
    seq_len: int,
    target_parameters: int,
    *,
    num_mix: int = 1,
    tfactor: int = 1,
    dfactor: int = 1,
    d_min: int = 48,
    d_max: int = 600,
) -> tuple[int, int]:
    """RU: подбирает наибольший d_model с числом параметров <= target."""
    best_d = None
    best_params = -1
    for d_model in range(d_min, d_max + 1):
        params = parameter_count_formula(
            c_in=n_channels,
            seq_len=seq_len,
            d_model=d_model,
            cluster_ids=cluster_ids,
            num_mix=num_mix,
            tfactor=tfactor,
            dfactor=dfactor,
        )
        if params <= target_parameters and params > best_params:
            best_d, best_params = d_model, params
    if best_d is None:
        raise ValueError(
            f"Не найден d_model <= {d_max} при бюджете {target_parameters}"
        )
    return int(best_d), int(best_params)


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(
    n_channels: int,
    seq_len: int,
    d_model: int,
    cluster_ids: Sequence[int],
    *,
    num_mix: int,
    tfactor: int,
    dfactor: int,
    dropout: float,
    embedding_dropout: float,
    input_dropout: float,
    pred_len: int = 1,
) -> CCMTAD:
    return CCMTAD(
        c_in=n_channels,
        seq_len=seq_len,
        d_model=d_model,
        cluster_ids=cluster_ids,
        pred_len=pred_len,
        num_mix=num_mix,
        tfactor=tfactor,
        dfactor=dfactor,
        dropout=dropout,
        embedding_dropout=embedding_dropout,
        input_dropout=input_dropout,
        mixer_type="causal",
    )


@torch.no_grad()
def score_split(
    model: nn.Module,
    x_scaled: np.ndarray,
    window_size: int,
    device: torch.device,
    batch_size: int = 256,
    task: str = "last",
) -> tuple[np.ndarray, float, int]:
    """RU: score по окну; task='last' — квадрат ошибки последней точки,
    task='full_window' — ошибка всего окна, усреднённая по покрывающим окнам."""
    started = time.perf_counter()
    if task not in ("last", "full_window"):
        raise ValueError(f"Неизвестная задача: {task!r}")
    if task == "full_window":
        windows, targets = make_full_windows(x_scaled, window_size)
    else:
        windows, targets = make_prediction_windows(x_scaled, window_size)
    model.eval()
    tensor_windows = torch.from_numpy(windows)
    if task == "full_window":
        window_errors: list[np.ndarray] = []
        for start in range(0, len(tensor_windows), batch_size):
            batch = tensor_windows[start : start + batch_size].to(device)
            prediction = model(batch).cpu().numpy()
            target = targets[start : start + batch_size]
            window_errors.append(((prediction - target) ** 2).mean(axis=2))
        errors = (
            np.concatenate(window_errors, axis=0)
            if window_errors
            else np.empty((0, window_size))
        )
        series = errors_to_series_full(errors, len(x_scaled), window_size)
    else:
        errors: list[np.ndarray] = []
        for start in range(0, len(tensor_windows), batch_size):
            batch = tensor_windows[start : start + batch_size].to(device)
            prediction = model(batch).squeeze(1).cpu().numpy()
            target = targets[start : start + batch_size]
            errors.append(((prediction - target) ** 2).mean(axis=1))
        point_errors = np.concatenate(errors) if errors else np.empty(0)
        series = errors_to_series(point_errors, len(x_scaled), window_size)
    elapsed = time.perf_counter() - started
    return series, elapsed, int(np.isfinite(series).sum())


def evaluate_scores(
    score_validation: np.ndarray,
    y_validation: np.ndarray,
    score_test: np.ndarray,
    y_test: np.ndarray,
) -> tuple[float, dict[str, Any], dict[str, Any]]:
    """RU: тот же протокол, что в нашей работе: порог только по validation."""
    threshold, _ = select_threshold(y_validation, score_validation)
    validation = summarize(y_validation, score_validation, threshold)
    test = summarize(y_test, score_test, threshold)

    threshold_alarm, alarm_rate = threshold_for_alarm_budget(
        score_validation, 10.0
    )
    if np.isfinite(threshold_alarm):
        alarm_metrics = event_f1(y_test, score_test, threshold_alarm)
        delay = detection_delay(y_test, score_test, threshold_alarm)
        test["event_recall_at_budget"] = alarm_metrics["event_recall"]
        test["event_f1_at_budget"] = alarm_metrics["event_f1"]
        test["alarms_per_1000"] = alarm_rate
        test["delay_median"] = delay["delay_median"]
    else:
        test["event_recall_at_budget"] = 0.0
        test["event_f1_at_budget"] = 0.0
        test["alarms_per_1000"] = 0.0
        test["delay_median"] = float("nan")
    return float(threshold), validation, test


def run_one(
    cell: str,
    config: dict[str, Any],
    seed: int,
    n_clusters: int,
    *,
    epochs: int,
    device: torch.device,
    target_parameters: int = DEFAULTS["target_parameters"],
    scores_dir: Path | None = None,
    task: str = "last",
    lr: float | None = None,
    dropout: float | None = None,
    embedding_dropout: float | None = None,
) -> dict[str, Any]:
    if task not in ("last", "full_window"):
        raise ValueError(f"Неизвестная задача: {task!r}")
    lr = float(DEFAULTS["lr"] if lr is None else lr)
    dropout = float(DEFAULTS["dropout"] if dropout is None else dropout)
    embedding_dropout = float(
        DEFAULTS["embedding_dropout"]
        if embedding_dropout is None
        else embedding_dropout
    )
    window_size = int(config.get("window_size", DEFAULTS["window_size"]))
    n_channels = int(config["n_channels"])
    config_seed = seed

    started_all = time.perf_counter()
    data = generate_h1_data(config, config_seed)
    x_train_raw = np.asarray(data["train"]["x"], dtype=np.float64)
    y_validation = np.asarray(data["validation"]["y"])
    y_test = np.asarray(data["test"]["y"])
    true_groups = data["true_groups"]

    cluster_started = time.perf_counter()
    cluster_ids = cluster_channels(x_train_raw, n_clusters, random_state=42)
    if len(np.unique(cluster_ids)) != n_clusters:
        raise RuntimeError("Число кластеров не совпало с запрошенным")
    sizes = cluster_sizes(cluster_ids)
    true_labels = np.zeros(n_channels, dtype=np.int32)
    for group_index, group in enumerate(true_groups):
        true_labels[list(group)] = group_index
    ari = float(adjusted_rand_score(true_labels, cluster_ids))

    d_model, expected_params = match_budget(
        cluster_ids,
        n_channels,
        window_size,
        target_parameters,
        num_mix=DEFAULTS["num_mix"],
        tfactor=DEFAULTS["tfactor"],
        dfactor=DEFAULTS["dfactor"],
    )
    set_all_seeds(seed)
    model = build_model(
        n_channels=n_channels,
        seq_len=window_size,
        d_model=d_model,
        cluster_ids=cluster_ids,
        num_mix=DEFAULTS["num_mix"],
        tfactor=DEFAULTS["tfactor"],
        dfactor=DEFAULTS["dfactor"],
        dropout=dropout,
        embedding_dropout=embedding_dropout,
        input_dropout=DEFAULTS["input_dropout"],
        pred_len=window_size if task == "full_window" else 1,
    ).to(device)
    actual_params = count_trainable_parameters(model)
    if actual_params != expected_params:
        raise RuntimeError(
            f"Формула параметров не совпала: {expected_params} != {actual_params}"
        )
    if actual_params > target_parameters:
        raise RuntimeError(
            f"Бюджет превышен: {actual_params} > {target_parameters}"
        )
    cluster_seconds = time.perf_counter() - cluster_started

    # Масштабирование fit только на train; val/test — тем же преобразованием.
    minimum, span = fit_minmax(x_train_raw)
    x_train = transform_minmax(x_train_raw, minimum, span)
    x_validation = transform_minmax(data["validation"]["x"], minimum, span)
    x_test = transform_minmax(data["test"]["x"], minimum, span)

    if task == "full_window":
        train_windows, train_targets = make_full_windows(x_train, window_size)
    else:
        train_windows, train_targets = make_prediction_windows(
            x_train, window_size
        )
    generator = torch.Generator()
    generator.manual_seed(seed)
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(train_windows),
            torch.from_numpy(train_targets),
        ),
        batch_size=DEFAULTS["batch_size"],
        shuffle=True,
        generator=generator,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    train_started = time.perf_counter()
    loss_history: list[float] = []
    model.train()
    for _ in range(epochs):
        epoch_loss = 0.0
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(batch_x)
            if task == "full_window":
                loss = loss_fn(prediction, batch_y)
            else:
                loss = loss_fn(prediction, batch_y.unsqueeze(1))
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach()) * batch_x.size(0)
        loss_history.append(epoch_loss / len(loader.dataset))
    train_seconds = time.perf_counter() - train_started

    score_validation, predict_validation, valid_validation = score_split(
        model, x_validation, window_size, device, task=task
    )
    score_test, predict_test, valid_test = score_split(
        model, x_test, window_size, device, task=task
    )
    predict_seconds = predict_validation + predict_test
    threshold, validation, test = evaluate_scores(
        score_validation, y_validation, score_test, y_test
    )
    fit_seconds = cluster_seconds + train_seconds

    after_scoring = time.perf_counter()
    if scores_dir is not None:
        scores_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            scores_dir / f"seed{seed}_m{n_clusters}.npz",
            score_validation=score_validation.astype(np.float32),
            score_test=score_test.astype(np.float32),
            cluster_ids=cluster_ids.astype(np.int32),
        )

    row: dict[str, Any] = {
        "cell": cell,
        "seed": int(seed),
        "model": "CCM-TAD",
        "group": "без учителя",
        "task": task,
        "n_clusters": int(n_clusters),
        "k": int(n_clusters),
        "cluster_ids": [int(v) for v in cluster_ids],
        "cluster_sizes": sizes,
        "cluster_ari_vs_true": ari,
        "d_model": int(d_model),
        "num_mix": int(DEFAULTS["num_mix"]),
        "tfactor": int(DEFAULTS["tfactor"]),
        "dfactor": int(DEFAULTS["dfactor"]),
        "dropout": dropout,
        "embedding_dropout": embedding_dropout,
        "input_dropout": float(DEFAULTS["input_dropout"]),
        "lr": lr,
        "batch_size": int(DEFAULTS["batch_size"]),
        "epochs": int(epochs),
        "window_size": int(window_size),
        "target_parameters": int(target_parameters),
        "params": int(actual_params),
        "model_bytes": float(actual_params * 4),
        "state_bytes": float(count_state_bytes(model)),
        "budget_slack": int(target_parameters - actual_params),
        "budget_slack_fraction": float(
            (target_parameters - actual_params) / target_parameters
        ),
        "fit_seconds": float(fit_seconds),
        "cluster_seconds": float(cluster_seconds),
        "train_seconds": float(train_seconds),
        "predict_seconds": float(predict_seconds),
        "inference_seconds_per_1000": float(
            predict_seconds
            / max(valid_validation + valid_test, 1)
            * 1000.0
        ),
        "n_train_windows": int(len(train_windows)),
        "n_valid_points": int(valid_validation),
        "n_test_points": int(valid_test),
        "final_train_loss": float(loss_history[-1]) if loss_history else None,
        "threshold": float(threshold),
        "validation": validation,
        "test": test,
        "wall_seconds": float(after_scoring - started_all),
    }
    return row


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def load_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    return list(payload.get("results", []))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell", required=True, choices=sorted(CELL_CONFIG))
    parser.add_argument("--clusters", default="1-8")
    parser.add_argument("--seeds", default="0-9")
    parser.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    parser.add_argument("--output", required=True)
    parser.add_argument("--scores-dir", default=None)
    parser.add_argument("--append", action="store_true")
    parser.add_argument(
        "--task",
        choices=("last", "full_window"),
        default="last",
        help="last — восстановление последней точки (основной протокол); "
        "full_window — task-matched восстановление всего окна (R7).",
    )
    parser.add_argument(
        "--target-parameters", type=int, default=DEFAULTS["target_parameters"]
    )
    parser.add_argument("--lr", type=float, default=DEFAULTS["lr"])
    parser.add_argument("--dropout", type=float, default=DEFAULTS["dropout"])
    parser.add_argument(
        "--embedding-dropout",
        type=float,
        default=DEFAULTS["embedding_dropout"],
    )
    args = parser.parse_args()

    config_path = ROOT / CELL_CONFIG[args.cell]
    config = load_config(config_path)
    clusters = parse_int_list(args.clusters)
    seeds = parse_int_list(args.seeds)
    output = Path(args.output)
    scores_dir = Path(args.scores_dir) if args.scores_dir else None

    rows = load_rows(output) if args.append else []
    seen = {
        (
            int(row["cell"]),
            int(row["seed"]),
            int(row["n_clusters"]),
            str(row.get("task", "last")),
            round(float(row.get("lr", 0.0)), 10),
            round(float(row.get("dropout", 0.0)), 10),
            round(float(row.get("embedding_dropout", 0.0)), 10),
        )
        for row in rows
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"device={device} cuda={torch.cuda.is_available()} "
        f"cell={args.cell} clusters={clusters} seeds={seeds} epochs={args.epochs} "
        f"target_params={args.target_parameters} task={args.task}",
        flush=True,
    )
    if torch.cuda.is_available():
        print("gpu", torch.cuda.get_device_name(0), flush=True)
        torch.backends.cudnn.benchmark = True

    for seed in seeds:
        for n_clusters in clusters:
            key = (
                args.cell,
                int(seed),
                int(n_clusters),
                args.task,
                round(args.lr, 10),
                round(args.dropout, 10),
                round(args.embedding_dropout, 10),
            )
            if key in seen:
                print(f"skip {key}", flush=True)
                continue
            run_started = time.perf_counter()
            row = run_one(
                args.cell,
                config,
                seed,
                n_clusters,
                epochs=args.epochs,
                device=device,
                target_parameters=args.target_parameters,
                scores_dir=scores_dir,
                task=args.task,
                lr=args.lr,
                dropout=args.dropout,
                embedding_dropout=args.embedding_dropout,
            )
            rows.append(row)
            seen.add(key)
            payload = {
                "config": config,
                "model": "CCM-TAD",
                "cell": args.cell,
                "task": args.task,
                "epochs": args.epochs,
                "target_parameters": args.target_parameters,
                "n_results": len(rows),
                "results": rows,
            }
            atomic_write_json(output, payload)
            elapsed = time.perf_counter() - run_started
            print(
                f"{args.cell} seed={seed} M={n_clusters} "
                f"task={args.task} d={row['d_model']} "
                f"params={row['params']} "
                f"range_auprc={row['test']['range_auprc']:.4f} "
                f"auprc={row['test']['auprc']:.4f} "
                f"fit={row['fit_seconds']:.1f}s "
                f"pred={row['predict_seconds']:.2f}s "
                f"ari={row['cluster_ari_vs_true']:.3f} "
                f"done in {elapsed:.1f}s",
                flush=True,
            )
    print(f"saved {output} ({len(rows)} rows)", flush=True)


if __name__ == "__main__":
    main()
