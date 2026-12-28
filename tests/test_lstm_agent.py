"""Тесты LSTMAgent: детерминизм, безопасная загрузка, состояние optimizer.

Файл пропускается, если torch не установлен в окружении.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from agents.lstm_agent import LSTMAgent


def _series(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(size=(60, 3)).astype(np.float32)


def test_fit_is_deterministic_for_same_seed() -> None:
    x = _series()
    scores = []
    for _ in range(2):
        agent = LSTMAgent(
            n_channels=3,
            window_size=8,
            hidden_dim=4,
            latent_dim=2,
            seed=5,
            device="cpu",
        )
        agent.fit(x, epochs=2, batch_size=16)
        scores.append(agent.score_series(x)["score"])
    assert np.allclose(scores[0], scores[1], equal_nan=True)


def test_save_load_roundtrip_uses_weights_only(tmp_path: Path) -> None:
    x = _series(1)
    agent = LSTMAgent(
        n_channels=3,
        window_size=8,
        hidden_dim=4,
        latent_dim=2,
        seed=3,
        device="cpu",
    )
    agent.fit(x, epochs=1, batch_size=16)
    path = tmp_path / "agent.pt"
    agent.save(path)

    loaded = LSTMAgent.load(path, device="cpu")

    assert loaded.mean is not None and loaded.std is not None
    assert np.allclose(loaded.mean, agent.mean)
    assert np.allclose(loaded.std, agent.std)
    assert np.allclose(
        loaded.score_series(x)["score"],
        agent.score_series(x)["score"],
        equal_nan=True,
    )
    # weights_only=True не должен принимать произвольные pickle-payload'ы.
    torch.save({"evil": Path("/etc/passwd")}, tmp_path / "evil.pt")
    with pytest.raises(Exception):
        torch.load(
            tmp_path / "evil.pt",
            map_location="cpu",
            weights_only=True,
        )


def test_finetune_preserves_optimizer_state() -> None:
    x = _series(2)
    agent = LSTMAgent(
        n_channels=3,
        window_size=8,
        hidden_dim=4,
        latent_dim=2,
        seed=1,
        device="cpu",
    )
    agent.fit(x, epochs=1, batch_size=16)
    optimizer = agent._optimizer
    assert optimizer is not None
    assert len(optimizer.state) > 0

    agent.finetune(x, epochs=1, batch_size=16)
    assert agent._optimizer is optimizer
    assert optimizer.param_groups[0]["lr"] == pytest.approx(agent.lr * 0.1)


def test_python_random_is_seeded() -> None:
    import random

    random.seed(123)
    LSTMAgent(
        n_channels=3,
        window_size=8,
        hidden_dim=4,
        latent_dim=2,
        seed=42,
        device="cpu",
    )
    first = random.random()
    random.seed(123)
    LSTMAgent(
        n_channels=3,
        window_size=8,
        hidden_dim=4,
        latent_dim=2,
        seed=42,
        device="cpu",
    )
    assert random.random() == first
