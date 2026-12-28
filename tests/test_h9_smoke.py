"""Дымовой тест H9: данные → LSTM-агент → метрики."""

from __future__ import annotations

import numpy as np

from agents.lstm_agent import LSTMAgent
from agents.synthetic import generate_h9_independent_data
from evaluation.metrics import select_threshold, summarize


def test_h9_smoke() -> None:
    """RU: Запускает дымовой тест H9.

    EN: Run a small end-to-end H9 smoke test.
    """
    config = {
        "n_channels": 3,
        "n_steps_train": 120,
        "n_steps_val": 80,
        "n_steps_test": 80,
        "window_size": 20,
        "hidden_dim": 8,
        "latent_dim": 4,
        "num_layers": 1,
        "epochs": 1,
        "finetune_epochs": 1,
        "batch_size": 16,
        "lr": 0.001,
        "anomaly_rate": 0.05,
        "anomaly_scale": 0.8,
        "anomaly_types": ("point", "contextual", "collective"),
    }
    data = generate_h9_independent_data(config, seed=0)
    agent = LSTMAgent(
        n_channels=config["n_channels"],
        window_size=config["window_size"],
        hidden_dim=config["hidden_dim"],
        latent_dim=config["latent_dim"],
        seed=0,
    )
    agent.fit(data["train"]["x"], epochs=1, batch_size=16)
    validation_scores = agent.score_series(data["validation"]["x"])
    test_scores = agent.score_series(data["test"]["x"])

    assert test_scores["score"].shape == (config["n_steps_test"],)
    assert np.isfinite(test_scores["score"]).any()
    assert test_scores["contributions"].shape == (
        config["n_steps_test"],
        config["n_channels"],
    )

    # Протокол H9: порог выбирается только на validation, test — один раз.
    threshold, _ = select_threshold(
        data["validation"]["y"],
        validation_scores["score"],
    )
    metrics = summarize(data["test"]["y"], test_scores["score"], threshold)
    assert 0.0 <= metrics["auprc"] <= 1.0
    print("H9 smoke OK:", {key: round(value, 4) for key, value in metrics.items()})


if __name__ == "__main__":
    test_h9_smoke()
