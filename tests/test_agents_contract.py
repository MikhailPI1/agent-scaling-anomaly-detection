"""Контрактный тест агентов."""

from __future__ import annotations

import numpy as np

from agents import (
    AgentRegistry,
    AgentRequest,
    AgentStatus,
    LSTMAgent,
)


def test_agents_contract() -> None:
    """RU: Запускает контрактный тест агентов.

    EN: Run the agent contract smoke test.
    """
    rng = np.random.default_rng(0)
    x = rng.normal(size=(120, 4)).astype(np.float32)
    window_size = 20

    lstm = LSTMAgent(n_channels=4, window_size=window_size, hidden_dim=8, latent_dim=4, seed=0)
    lstm.fit(x, epochs=1, batch_size=16)
    response = lstm.run(AgentRequest(window=x[:window_size]))
    assert response.status is AgentStatus.OK
    assert response.score is not None
    assert response.contributions is not None
    assert response.contributions.shape == (4,)
    assert response.metadata["version"] == lstm.version

    bad = lstm.run(AgentRequest(window=x[: window_size - 1]))
    assert bad.status is AgentStatus.ERROR
    assert bad.error

    registry = AgentRegistry()
    registry.register(lstm)
    assert registry.names() == ["lstm_agent"]
    assert len(registry.healthcheck()) == 1

    print("agents contract OK")


if __name__ == "__main__":
    test_agents_contract()
