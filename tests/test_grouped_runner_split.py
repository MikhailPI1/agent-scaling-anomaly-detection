"""CPU-тесты разделённых этапов GroupedRunner (без обучения LSTM)."""

from __future__ import annotations

import numpy as np

from agents.grouped_runner import FittedAgents, GroupedRunner
from agents.selector import Grouping


class _FakeAgent:
    def __init__(self, name: str, weight: float) -> None:
        self.name = name
        self.weight = weight

    def score_series(self, x: np.ndarray) -> dict[str, np.ndarray]:
        score = x.mean(axis=1) * self.weight
        contributions = x * self.weight
        confidence = 1.0 / (1.0 + np.abs(score))
        return {
            "score": score,
            "contributions": contributions,
            "confidence": confidence,
        }

    def parameter_count(self) -> int:
        return 10


def _runner() -> GroupedRunner:
    return GroupedRunner(
        window_size=4,
        hidden_dim=4,
        latent_dim=2,
        epochs=1,
        batch_size=2,
        seed=0,
        target_parameters=None,
    )


def _grouping() -> Grouping:
    return Grouping(
        groups=((0, 1), (2,)),
        strategy="manual",
        n_channels=3,
        n_groups=2,
        preserved_correlation=1.0,
        total_correlation=1.0,
        p_k=1.0 / 3.0,
        expected_random_preserved=1.0 / 3.0,
    )


def _fitted(runner: GroupedRunner) -> FittedAgents:
    plan = runner.budget_matcher.plan_fixed([2, 1], 4)
    return FittedAgents(
        groups=((0, 1), (2,)),
        plan=plan,
        agents=(_FakeAgent("a0", 1.0), _FakeAgent("a1", 2.0)),
        agent_names=("a0", "a1"),
        parameter_counts=(10, 10),
    )


def test_score_aggregates_fake_agents_like_run_components() -> None:
    runner = _runner()
    fitted = _fitted(runner)
    x = np.arange(18, dtype=float).reshape(6, 3)
    scored = runner.score(fitted, x)

    expected_local_0 = x[:, :2].mean(axis=1)
    expected_local_1 = x[:, 2] * 2.0
    assert np.allclose(
        scored.score, (expected_local_0 + expected_local_1) / 2.0
    )
    assert scored.agent_scores.shape == (2, 6)
    assert scored.contributions is not None
    assert scored.contributions.shape == (6, 3)


def test_evaluate_selects_threshold_and_metrics() -> None:
    runner = _runner()
    y_val = np.array([0, 0, 1, 1], dtype=np.int8)
    score_val = np.array([0.0, 0.1, 0.8, 0.9])
    y_test = np.array([0, 1, 1, 0], dtype=np.int8)
    score_test = np.array([0.1, 0.9, 0.7, 0.2])

    evaluated = runner.evaluate(y_val, score_val, y_test, score_test)

    assert evaluated.threshold == 0.8
    assert evaluated.validation_f1 == 1.0
    assert evaluated.validation["auprc"] == 1.0
    assert evaluated.test["auprc"] == 1.0
    assert evaluated.test_per_type is None


def test_run_delegates_to_fit_score_evaluate(monkeypatch) -> None:
    runner = _runner()
    fitted = _fitted(runner)
    calls: list[str] = []

    def fake_fit(grouping, x_train):
        calls.append("fit")
        return fitted

    original_score = runner.score
    original_evaluate = runner.evaluate

    def tracked_score(fitted_arg, x):
        calls.append("score")
        return original_score(fitted_arg, x)

    def tracked_evaluate(*args, **kwargs):
        calls.append("evaluate")
        return original_evaluate(*args, **kwargs)

    runner.fit_agents = fake_fit  # type: ignore[method-assign]
    runner.score = tracked_score  # type: ignore[method-assign]
    runner.evaluate = tracked_evaluate  # type: ignore[method-assign]

    x_train = np.zeros((8, 3))
    x_val = np.zeros((5, 3))
    x_test = np.zeros((5, 3))
    y = np.array([0, 0, 1, 1, 0], dtype=np.int8)
    result = runner.run(
        _grouping(), x_train, x_val, y, x_test, y, events_test=None
    )

    assert calls == ["fit", "score", "score", "evaluate"]
    assert result.budget is fitted.plan
    assert result.agent_parameter_counts == (10, 10)
    assert result.score_validation.shape == (5,)
    assert result.agent_scores_test.shape == (2, 5)
    assert result.metadata["n_agents"] == 2
