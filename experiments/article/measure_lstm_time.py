"""Измерить время вывода и размер нашего метода (без обучения)."""

from __future__ import annotations

import json
import time
from pathlib import Path

from agents.budget import BudgetMatcher
from agents.lstm_agent import LSTMAgent
from agents.synthetic import generate_h1_data
from experiments.common import load_config, resolve_hidden_grid

ROOT = Path(__file__).resolve().parents[2]
CELLS = [
    ("e1a_kc2", "configs/article/e1a_kc2.yaml", 2),
    ("e1b_kc4", "configs/article/e1b_kc4.yaml", 4),
    ("e1c_kc8", "configs/article/e1c_kc8.yaml", 8),
]


def main() -> None:
    rows = []
    for cell, config_path, k in CELLS:
        config = load_config(ROOT / config_path)
        data = generate_h1_data(config, 0)
        groups = [tuple(g) for g in data["true_groups"]]
        x_train = data["train"]["x"]
        x_test = data["test"]["x"]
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
        inference = 0.0
        params = 0
        for index, group in enumerate(groups):
            agent = LSTMAgent(
                n_channels=len(group),
                window_size=int(config["window_size"]),
                hidden_dim=int(plan.hidden_dims[index]),
                latent_dim=int(config["latent_dim"]),
                num_layers=int(config["num_layers"]),
                lr=float(config["lr"]),
                seed=0,
                score_aggregation=str(config.get("score_aggregation", "mean")),
            )
            agent.set_scaler(x_train[:, list(group)])
            started = time.perf_counter()
            agent.score_series(x_test[:, list(group)])
            inference += time.perf_counter() - started
            params += agent.parameter_count()
        rows.append(
            {
                "cell": cell,
                "k": k,
                "params": params,
                "model_bytes": params * 4,
                "inference_seconds_test": inference,
                "inference_seconds_per_1000": inference * 1000 / len(x_test),
                "n_test": len(x_test),
            }
        )
        print(cell, rows[-1], flush=True)

    output = ROOT / "results" / "article" / "lstm_timing.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps({"results": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("saved", output)


if __name__ == "__main__":
    main()
