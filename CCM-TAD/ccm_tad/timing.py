"""RU: единый замер обучения и вывода КГАВБ и CCM-TAD на одном устройстве."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.budget import BudgetMatcher  # noqa: E402
from agents.lstm_agent import LSTMAgent  # noqa: E402
from agents.selector import ChannelSelector  # noqa: E402
from agents.synthetic import generate_h1_data  # noqa: E402
from ccm_tad.clustering import cluster_channels  # noqa: E402
from ccm_tad.data import (  # noqa: E402
    fit_minmax,
    make_prediction_windows,
    transform_minmax,
)
from ccm_tad.experiment import (  # noqa: E402
    CELL_CONFIG,
    DEFAULTS,
    build_model,
    match_budget,
    set_all_seeds,
)
from experiments.common import load_config, resolve_hidden_grid  # noqa: E402


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def median_call(
    function: Callable[[], Any],
    device: torch.device,
    repeats: int = 5,
) -> tuple[float, Any]:
    function()  # прогрев
    sync(device)
    timings: list[float] = []
    result = None
    for _ in range(repeats):
        sync(device)
        started = time.perf_counter()
        result = function()
        sync(device)
        timings.append(time.perf_counter() - started)
    return float(statistics.median(timings)), result


def train_kgawb(
    config: dict[str, Any],
    data: dict[str, Any],
    seed: int,
    epochs: int,
    device: torch.device,
) -> tuple[list[LSTMAgent], list[tuple[int, ...]], int, float]:
    k = int(config["n_groups"])
    started = time.perf_counter()
    selector = ChannelSelector(oracle_groups=data["true_groups"]).fit(
        data["train"]["x"]
    )
    grouping = selector.select(k, "corr_clusters")
    groups = [tuple(group) for group in grouping.groups]
    matcher = BudgetMatcher(
        hidden_grid=resolve_hidden_grid(config),
        latent_dim=int(config["latent_dim"]),
        num_layers=int(config["num_layers"]),
        allocation=str(config.get("allocation", "equal")),
    )
    plan = matcher.plan(
        [len(group) for group in groups],
        int(config["target_parameters"]),
    )
    agents: list[LSTMAgent] = []
    for agent_index, group in enumerate(groups):
        agent = LSTMAgent(
            n_channels=len(group),
            window_size=int(config["window_size"]),
            hidden_dim=int(plan.hidden_dims[agent_index]),
            latent_dim=int(config["latent_dim"]),
            num_layers=int(config["num_layers"]),
            lr=float(config["lr"]),
            seed=seed + agent_index,
            device=str(device),
            score_aggregation=str(config.get("score_aggregation", "mean")),
        )
        agent.fit(
            data["train"]["x"][:, list(group)],
            epochs=epochs,
            batch_size=int(config["batch_size"]),
        )
        agents.append(agent)
    sync(device)
    elapsed = time.perf_counter() - started
    params = int(sum(agent.parameter_count() for agent in agents))
    return agents, groups, params, float(elapsed)


def score_kgawb(
    agents: list[LSTMAgent],
    groups: list[tuple[int, ...]],
    x_test: np.ndarray,
) -> np.ndarray:
    scores = []
    for agent, group in zip(agents, groups):
        result = agent.score_series(x_test[:, list(group)])
        scores.append(np.asarray(result["score"], dtype=float))
    return np.nanmean(np.vstack(scores), axis=0)


def train_ccm(
    config: dict[str, Any],
    data: dict[str, Any],
    seed: int,
    epochs: int,
    device: torch.device,
) -> tuple[nn.Module, np.ndarray, np.ndarray, np.ndarray, int, float]:
    started = time.perf_counter()
    window_size = int(config["window_size"])
    n_channels = int(config["n_channels"])
    m = int(config["n_groups"])
    x_train_raw = np.asarray(data["train"]["x"], dtype=np.float64)
    cluster_ids = cluster_channels(x_train_raw, m, random_state=42)
    d_model, _ = match_budget(
        cluster_ids,
        n_channels,
        window_size,
        int(config.get("target_parameters", DEFAULTS["target_parameters"])),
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
        dropout=DEFAULTS["dropout"],
        embedding_dropout=DEFAULTS["embedding_dropout"],
        input_dropout=DEFAULTS["input_dropout"],
    ).to(device)
    minimum, span = fit_minmax(x_train_raw)
    x_train = transform_minmax(x_train_raw, minimum, span)
    windows, targets = make_prediction_windows(x_train, window_size)
    generator = torch.Generator()
    generator.manual_seed(seed)
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(windows),
            torch.from_numpy(targets),
        ),
        batch_size=DEFAULTS["batch_size"],
        shuffle=True,
        generator=generator,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=DEFAULTS["lr"])
    loss_fn = nn.MSELoss()
    model.train()
    for _ in range(epochs):
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(batch_x)
            loss = loss_fn(prediction, batch_y.unsqueeze(1))
            loss.backward()
            optimizer.step()
    sync(device)
    elapsed = time.perf_counter() - started
    params = int(
        sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        )
    )
    return model, minimum, span, cluster_ids, params, float(elapsed)


def score_ccm(
    model: nn.Module,
    minimum: np.ndarray,
    span: np.ndarray,
    x_test: np.ndarray,
    window_size: int,
    device: torch.device,
) -> np.ndarray:
    x_scaled = transform_minmax(x_test, minimum, span)
    windows, targets = make_prediction_windows(x_scaled, window_size)
    series = np.full(len(x_test), np.nan, dtype=np.float64)
    errors: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        tensor_windows = torch.from_numpy(windows)
        for start in range(0, len(tensor_windows), 256):
            batch = tensor_windows[start : start + 256].to(device)
            prediction = model(batch).squeeze(1).cpu().numpy()
            target = targets[start : start + 256]
            errors.append(((prediction - target) ** 2).mean(axis=1))
    series[window_size - 1 :] = np.concatenate(errors)
    return series


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", required=True)
    parser.add_argument("--cell", default="all")
    args = parser.parse_args()

    seeds = [int(item) for item in args.seeds.split(",") if item.strip()]
    cells = (
        list(CELL_CONFIG)
        if args.cell == "all"
        else [item.strip() for item in args.cell.split(",") if item.strip()]
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"device={device} name="
        f"{torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'} "
        f"seeds={seeds} epochs={args.epochs}",
        flush=True,
    )
    rows: list[dict[str, Any]] = []
    for cell in cells:
        config = load_config(ROOT / CELL_CONFIG[cell])
        kgawb_fit: list[float] = []
        ccm_fit: list[float] = []
        kgawb_params = 0
        ccm_params = 0
        kgawb_inference = float("nan")
        ccm_inference = float("nan")
        for index, seed in enumerate(seeds):
            data = generate_h1_data(config, seed)
            agents, groups, params, elapsed = train_kgawb(
                config, data, seed, args.epochs, device
            )
            kgawb_fit.append(elapsed)
            kgawb_params = params
            if index == 0:
                x_test = data["test"]["x"]
                kgawb_inference, _ = median_call(
                    lambda: score_kgawb(agents, groups, x_test),
                    device,
                    repeats=args.repeats,
                )
            del agents
            if device.type == "cuda":
                torch.cuda.empty_cache()

            model, minimum, span, _, params, elapsed = train_ccm(
                config, data, seed, args.epochs, device
            )
            ccm_fit.append(elapsed)
            ccm_params = params
            if index == 0:
                x_test = data["test"]["x"]
                window_size = int(config["window_size"])
                ccm_inference, _ = median_call(
                    lambda: score_ccm(
                        model,
                        minimum,
                        span,
                        x_test,
                        window_size,
                        device,
                    ),
                    device,
                    repeats=args.repeats,
                )
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print(
                f"{cell} seed={seed} "
                f"kgawb_fit={kgawb_fit[-1]:.2f}s "
                f"ccm_fit={ccm_fit[-1]:.2f}s",
                flush=True,
            )
        n_test = len(data["test"]["x"])
        row = {
            "cell": cell,
            "Kc": int(config["n_groups"]),
            "seeds": seeds,
            "epochs": int(args.epochs),
            "device": str(device),
            "device_name": torch.cuda.get_device_name(0)
            if device.type == "cuda"
            else "cpu",
            "kgawb_fit_seconds": kgawb_fit,
            "kgawb_fit_median": float(statistics.median(kgawb_fit)),
            "kgawb_fit_mean": float(statistics.mean(kgawb_fit)),
            "ccm_fit_seconds": ccm_fit,
            "ccm_fit_median": float(statistics.median(ccm_fit)),
            "ccm_fit_mean": float(statistics.mean(ccm_fit)),
            "kgawb_params": int(kgawb_params),
            "ccm_params": int(ccm_params),
            "n_test": int(n_test),
            "kgawb_inference_seconds_test": float(kgawb_inference),
            "ccm_inference_seconds_test": float(ccm_inference),
            "kgawb_inference_seconds_per_1000": float(
                kgawb_inference * 1000.0 / n_test
            ),
            "ccm_inference_seconds_per_1000": float(
                ccm_inference * 1000.0 / n_test
            ),
            "repeats": int(args.repeats),
        }
        rows.append(row)
        print(
            f"{cell} DONE median fit: kgawb={row['kgawb_fit_median']:.2f}s "
            f"ccm={row['ccm_fit_median']:.2f}s; "
            f"inference/1000: kgawb="
            f"{row['kgawb_inference_seconds_per_1000']:.3f}s ccm="
            f"{row['ccm_inference_seconds_per_1000']:.3f}s",
            flush=True,
        )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "device": str(device),
                "device_name": torch.cuda.get_device_name(0)
                if device.type == "cuda"
                else "cpu",
                "note": "Единый замер КГАВБ и CCM-TAD на одном устройстве; "
                "обучение — группировка/подбор бюджета + 50 эпох, "
                "вывод — скоринг test из 3000 точек (медиана повторов).",
                "n_results": len(rows),
                "results": rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print("saved", output, flush=True)


if __name__ == "__main__":
    main()
