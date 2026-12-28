"""Тесты агрегаторов свидетельств MAS."""

from __future__ import annotations

import json

import numpy as np

from agents.aggregator import (
    AggregationResult,
    MaxAggregator,
    MeanAggregator,
    aggregate_fast_arrays,
    aggregate_timestep_arrays,
    make_aggregator,
)
from agents.contracts import AgentResponse, AgentStatus


def _response(
    agent: str,
    score: float | None,
    *,
    status: AgentStatus = AgentStatus.OK,
    confidence: float | None = None,
    contributions: list[float] | None = None,
    error: str | None = None,
) -> AgentResponse:
    return AgentResponse(
        agent=agent,
        status=status,
        score=score,
        confidence=confidence,
        contributions=(
            None if contributions is None else np.asarray(contributions, dtype=float)
        ),
        error=error,
    )


def test_mean_aggregates_ok_responses() -> None:
    responses = [
        _response("a", 1.0, confidence=0.2, contributions=[1.0, 2.0]),
        _response("b", 2.0, confidence=0.4, contributions=[3.0, 4.0]),
        _response("c", 3.0, confidence=0.6, contributions=[5.0, 6.0]),
    ]
    result = MeanAggregator().aggregate(responses)

    assert result.status is AgentStatus.OK
    assert result.score == 2.0
    assert np.isclose(result.confidence, 0.4)
    assert result.used_agents == ("a", "b", "c")
    assert not result.discarded
    assert np.allclose(result.contributions, [3.0, 4.0])
    assert result.metadata["contributions_scope"] == "local"


def test_max_selects_winner_and_contributions() -> None:
    responses = [
        _response("a", 1.0, confidence=0.2, contributions=[1.0, 2.0]),
        _response("b", 5.0, confidence=0.9, contributions=[10.0, 20.0]),
        _response("c", 3.0, confidence=0.5, contributions=[5.0, 6.0]),
    ]
    result = MaxAggregator().aggregate(responses)

    assert result.score == 5.0
    assert result.confidence == 0.9
    assert result.metadata["winner"] == "b"
    assert np.allclose(result.contributions, [10.0, 20.0])


def test_filters_invalid_statuses_and_scores() -> None:
    responses = [
        _response("error", None, status=AgentStatus.ERROR, error="boom"),
        _response("abstain", None, status=AgentStatus.ABSTAIN),
        _response("timeout", None, status=AgentStatus.TIMEOUT),
        _response("discarded", None, status=AgentStatus.DISCARDED),
        _response("missing", None),
        _response("nan", float("nan")),
        _response("ok", 4.0),
    ]
    result = MeanAggregator().aggregate(responses)

    assert result.score == 4.0
    assert result.used_agents == ("ok",)
    assert len(result.discarded) == 6
    reasons = {item.agent: item.reason for item in result.discarded}
    assert reasons["error"] == "boom"
    assert reasons["missing"] == "missing_or_nonfinite_score"
    assert reasons["nan"] == "missing_or_nonfinite_score"


def test_all_invalid_returns_abstain() -> None:
    responses = [
        _response("a", None, status=AgentStatus.ERROR, error="x"),
        _response("b", None),
    ]
    result = MeanAggregator().aggregate(responses)

    assert result.status is AgentStatus.ABSTAIN
    assert result.score is None
    assert result.used_agents == ()
    assert result.contributions is None
    assert result.confidence is None
    assert len(result.discarded) == 2


def test_global_contributions_with_channel_groups() -> None:
    responses = [
        _response("a", 2.0, contributions=[1.0, 2.0]),
        _response("b", 4.0, contributions=[3.0, 4.0]),
    ]
    groups = [[0, 1], [2, 3]]

    mean_result = MeanAggregator().aggregate(
        responses,
        channel_groups=groups,
        n_channels=4,
    )
    assert np.allclose(mean_result.contributions, [1.0, 2.0, 3.0, 4.0])
    assert mean_result.metadata["contributions_scope"] == "global"

    max_result = MaxAggregator().aggregate(
        responses,
        channel_groups=groups,
        n_channels=4,
    )
    assert max_result.metadata["winner"] == "b"
    assert np.allclose(
        max_result.contributions,
        [np.nan, np.nan, 3.0, 4.0],
        equal_nan=True,
    )


def test_mean_global_averages_overlapping_groups() -> None:
    responses = [
        _response("a", 1.0, contributions=[2.0, 4.0]),
        _response("b", 1.0, contributions=[4.0, 8.0]),
    ]
    result = MeanAggregator().aggregate(
        responses,
        channel_groups=[[0, 1], [0, 1]],
        n_channels=2,
    )
    assert np.allclose(result.contributions, [3.0, 6.0])


def test_mismatched_contribution_shapes_without_groups() -> None:
    responses = [
        _response("a", 1.0, contributions=[1.0, 2.0]),
        _response("b", 2.0, contributions=[3.0, 4.0, 5.0]),
    ]
    result = MeanAggregator().aggregate(responses)
    assert result.contributions is None


def test_channel_groups_must_match_responses() -> None:
    responses = [_response("a", 1.0, contributions=[1.0])]
    try:
        MeanAggregator().aggregate(responses, channel_groups=[[0], [1]])
    except ValueError:
        pass
    else:
        raise AssertionError("Ожидалась ошибка длины channel_groups")


def test_n_channels_validation() -> None:
    responses = [_response("a", 1.0, contributions=[1.0, 2.0])]
    try:
        MeanAggregator().aggregate(
            responses,
            channel_groups=[[0, 1]],
            n_channels=1,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Ожидалась ошибка индекса канала")


def test_factory_and_metadata() -> None:
    assert make_aggregator("mean").name == "mean_aggregator"
    assert make_aggregator("max").name == "max_aggregator"
    try:
        make_aggregator("ds")
    except ValueError:
        pass
    else:
        raise AssertionError("Ожидалась ошибка неизвестной стратегии")

    aggregator = MeanAggregator()
    assert aggregator.describe()["aggregator"] == "mean_aggregator"
    assert aggregator.healthcheck()["status"] == "ok"


def test_to_dict_is_json_serializable() -> None:
    result = MeanAggregator().aggregate(
        [
            _response("a", 1.0, confidence=0.5, contributions=[1.0, 2.0]),
            _response("b", 2.0, status=AgentStatus.ERROR, error="x"),
        ],
        channel_groups=[[0, 1], [0, 1]],
        n_channels=2,
    )
    payload = result.to_dict()
    json.dumps(payload)
    assert payload["status"] == "OK"
    assert payload["used_agents"] == ["a"]
    assert payload["discarded"][0]["status"] == "ERROR"
    assert isinstance(payload["contributions"], list)


def test_result_to_dict_for_abstain() -> None:
    result = MeanAggregator().aggregate([])
    assert result.status is AgentStatus.ABSTAIN
    assert result.to_dict()["score"] is None
    assert result.to_dict()["contributions"] is None


def test_fast_and_timestep_aggregation_match_with_nans() -> None:
    groups = [[0, 1], [2], [3, 4]]
    n_channels = 5
    names = ["agent0", "agent1", "agent2"]
    rng = np.random.default_rng(4)
    for aggregator_cls in (MeanAggregator, MaxAggregator):
        for _ in range(5):
            n_steps = 15
            local_scores = []
            local_contributions = []
            confidences = []
            for group in groups:
                scores = rng.normal(size=n_steps)
                scores[rng.random(n_steps) < 0.25] = np.nan
                contributions = rng.normal(size=(n_steps, len(group)))
                contributions[rng.random(contributions.shape) < 0.2] = np.nan
                confidence = rng.random(n_steps)
                confidence[rng.random(n_steps) < 0.2] = np.nan
                local_scores.append(scores)
                local_contributions.append(contributions)
                confidences.append(confidence)
            # Полностью невалидный момент времени.
            for scores in local_scores:
                scores[0] = np.nan

            score_dicts = [
                {
                    "score": local_scores[index],
                    "contributions": local_contributions[index],
                    "confidence": confidences[index],
                }
                for index in range(len(groups))
            ]
            aggregator = aggregator_cls()
            fast_score, fast_contrib = aggregate_fast_arrays(
                aggregator, score_dicts, groups, n_channels
            )
            ref_score, ref_contrib = aggregate_timestep_arrays(
                aggregator, score_dicts, groups, n_channels, names
            )

            assert np.allclose(fast_score, ref_score, equal_nan=True)
            if ref_contrib is None:
                assert fast_contrib is None
            else:
                assert fast_contrib is not None
                assert np.allclose(fast_contrib, ref_contrib, equal_nan=True)


def test_fast_aggregation_rejects_custom_aggregator() -> None:
    try:
        aggregate_fast_arrays(
            object(),  # type: ignore[arg-type]
            [{"score": np.array([1.0]), "contributions": np.array([[1.0]])}],
            [[0]],
            1,
        )
    except TypeError:
        pass
    else:
        raise AssertionError("Ожидалась TypeError для нестандартного агрегатора")


def _run_all() -> None:
    for name, value in sorted(globals().items()):
        if name.startswith("test_") and callable(value):
            value()
            print(f"OK {name}")


if __name__ == "__main__":
    _run_all()
