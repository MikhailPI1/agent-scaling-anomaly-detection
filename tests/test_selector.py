"""Тесты selector групп каналов."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_rand_score

from agents.selector import (
    ChannelSelector,
    Grouping,
    correlation_matrix,
    p_k,
    per_channel_groups,
    preserved_correlation,
    random_groups,
    random_groups_with_sizes,
    group_pair_probability,
    total_pair_correlation,
)
from agents.synthetic import generate_block_series


def _labels(groups: tuple[tuple[int, ...], ...], n_channels: int) -> np.ndarray:
    labels = np.empty(n_channels, dtype=np.int64)
    for label, group in enumerate(groups):
        for channel in group:
            labels[channel] = label
    return labels


def test_recovers_known_blocks() -> None:
    data = generate_block_series(
        n_steps=4000,
        n_channels=8,
        n_groups=4,
        seed=0,
        within_corr=0.85,
    )
    selector = ChannelSelector().fit(data["x"])
    grouping = selector.select(4, strategy="corr_clusters")

    true_labels = _labels(data["groups"], 8)
    predicted_labels = _labels(grouping.groups, 8)
    ari = adjusted_rand_score(true_labels, predicted_labels)
    assert ari >= 0.99, f"ARI={ari:.3f}, groups={grouping.groups}"


def test_groups_cover_all_channels() -> None:
    data = generate_block_series(2000, 8, 4, seed=1, within_corr=0.7)
    selector = ChannelSelector().fit(data["x"])
    for n_groups in (1, 2, 4, 8):
        grouping = selector.select(n_groups)
        grouping.validate()
        assert grouping.channel_indices == tuple(range(8))
        assert sum(grouping.sizes) == 8
        assert grouping.n_groups == n_groups


def test_random_groups_deterministic_and_balanced() -> None:
    first = random_groups(8, 4, seed=7)
    second = random_groups(8, 4, seed=7)
    assert first == second
    assert sum(len(group) for group in first) == 8
    assert sorted(len(group) for group in first) == [2, 2, 2, 2]


def test_per_channel() -> None:
    assert per_channel_groups(4) == ((0,), (1,), (2,), (3,))
    data = generate_block_series(500, 4, 2, seed=2, within_corr=0.6)
    selector = ChannelSelector().fit(data["x"])
    grouping = selector.select(4, strategy="per_channel")
    assert grouping.groups == ((0,), (1,), (2,), (3,))
    assert grouping.preserved_correlation == 0.0


def test_p_k_values() -> None:
    assert p_k(8, 1) == 1.0
    assert p_k(8, 8) == 0.0
    assert abs(p_k(8, 4) - 1.0 / 7.0) < 1e-12
    assert abs(p_k(8, 2) - 3.0 / 7.0) < 1e-12


def test_group_pair_probability_unequal_sizes() -> None:
    assert abs(group_pair_probability(((0, 1, 2), (3, 4, 5), (6,), (7,))) - 6.0 / 28.0) < 1e-12
    assert abs(group_pair_probability(((0, 1, 2), (3, 4, 5), (6, 7))) - 0.25) < 1e-12
    assert abs(group_pair_probability(random_groups(8, 4, seed=0)) - 1.0 / 7.0) < 1e-12
    assert group_pair_probability(((0, 1, 2, 3, 4, 5, 6, 7),)) == 1.0
    assert group_pair_probability(tuple((i,) for i in range(8))) == 0.0
    # Инвариантность к порядку групп и каналов.
    assert group_pair_probability(((7,), (6,), (3, 4, 5), (0, 1, 2))) == group_pair_probability(
        ((0, 1, 2), (3, 4, 5), (6,), (7,))
    )


def test_expected_random_preserved_uses_actual_group_sizes() -> None:
    data = generate_block_series(
        n_steps=1500,
        n_channels=8,
        n_groups=4,
        seed=9,
        within_corr=0.8,
        group_sizes=[1, 1, 3, 3],
    )
    selector = ChannelSelector().fit(data["x"])
    corr = selector.select(4, strategy="corr_clusters")
    sized = selector.select(4, strategy="random_groups_sized", seed=3)
    assert sorted(sized.sizes) == [1, 1, 3, 3]
    assert abs(sized.p_k - 6.0 / 28.0) < 1e-12
    assert abs(sized.expected_random_preserved - sized.p_k * sized.total_correlation) < 1e-9
    if sorted(corr.sizes) == [1, 1, 3, 3]:
        assert abs(corr.p_k - 6.0 / 28.0) < 1e-12


def test_preserved_correlation_and_expectation() -> None:
    data = generate_block_series(3000, 8, 4, seed=3, within_corr=0.8)
    corr = correlation_matrix(data["x"])
    total = total_pair_correlation(corr)

    groups = random_groups(8, 4, seed=3)
    selector = ChannelSelector().fit(data["x"])
    random_grouping = selector.select(4, strategy="random_groups", seed=3)
    corr_grouping = selector.select(4, strategy="corr_clusters")

    assert random_grouping.preserved_correlation == preserved_correlation(corr, groups)
    assert corr_grouping.preserved_correlation > random_grouping.preserved_correlation
    assert abs(corr_grouping.expected_random_preserved - corr_grouping.p_k * total) < 1e-9


def test_invalid_inputs() -> None:
    data = generate_block_series(100, 4, 2, seed=4, within_corr=0.5)
    selector = ChannelSelector().fit(data["x"])

    for n_groups in (0, 5):
        try:
            selector.select(n_groups)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Ожидалась ошибка для K={n_groups}")

    try:
        selector.select(2, strategy="per_channel")
    except ValueError:
        pass
    else:
        raise AssertionError("Ожидалась ошибка per_channel с K != D")


def test_oracle_groups() -> None:
    data = generate_block_series(1000, 8, 4, seed=5, within_corr=0.7)
    selector = ChannelSelector(oracle_groups=data["groups"]).fit(data["x"])
    grouping = selector.select(4, strategy="oracle")
    assert grouping.groups == data["groups"]


def test_constant_channel() -> None:
    rng = np.random.default_rng(6)
    x = rng.normal(size=(100, 4))
    x[:, 2] = 5.0
    corr = correlation_matrix(x)
    assert np.isfinite(corr).all()
    assert np.allclose(np.diag(corr), 1.0)
    assert np.allclose(corr[2, [0, 1, 3]], 0.0)

    selector = ChannelSelector().fit(x)
    grouping = selector.select(2)
    grouping.validate()


def test_save_load_and_json() -> None:
    data = generate_block_series(1000, 8, 4, seed=7, within_corr=0.75)
    selector = ChannelSelector().fit(data["x"])
    expected = selector.select(4, strategy="corr_clusters")

    payload = expected.to_dict()
    restored = Grouping.from_dict(json.loads(json.dumps(payload)))
    assert restored.groups == expected.groups
    assert restored.strategy == expected.strategy

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "selector.json"
        selector.save(path)
        loaded = ChannelSelector.load(path)
        actual = loaded.select(4, strategy="corr_clusters")
        assert actual.groups == expected.groups


def test_random_groups_with_sizes_preserves_sizes_and_coverage() -> None:
    groups = random_groups_with_sizes(8, [1, 1, 3, 3], seed=11)
    assert sorted(len(group) for group in groups) == [1, 1, 3, 3]
    assert sorted(index for group in groups for index in group) == list(range(8))
    assert groups == random_groups_with_sizes(8, [1, 1, 3, 3], seed=11)
    assert groups != random_groups_with_sizes(8, [1, 1, 3, 3], seed=12)

    groups2 = random_groups_with_sizes(8, [1, 2, 2, 3], seed=5)
    assert sorted(len(group) for group in groups2) == [1, 2, 2, 3]
    assert sorted(index for group in groups2 for index in group) == list(range(8))


def test_random_groups_with_sizes_rejects_bad_sizes() -> None:
    for sizes in ([], [1, 1, 3], [1, 0, 7]):
        try:
            random_groups_with_sizes(8, sizes, seed=0)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Ожидалась ошибка для sizes={sizes}")


def test_random_groups_sized_matches_corr_sizes() -> None:
    data = generate_block_series(
        n_steps=1000,
        n_channels=8,
        n_groups=4,
        seed=8,
        within_corr=0.8,
        group_sizes=[1, 1, 3, 3],
    )
    selector = ChannelSelector().fit(data["x"])
    corr = selector.select(4, strategy="corr_clusters")
    sized = selector.select(4, strategy="random_groups_sized", seed=3)
    assert sorted(sized.sizes) == sorted(corr.sizes)
    assert sorted(sized.channel_indices) == list(range(8))
    balanced = selector.select(4, strategy="random_groups", seed=3)
    assert sorted(balanced.sizes) == [2, 2, 2, 2]


def test_monolith_is_one_group() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(100, 4))
    selector = ChannelSelector().fit(x)
    grouping = selector.select(1, "monolith")
    assert grouping.groups == ((0, 1, 2, 3),)
    assert grouping.n_groups == 1


def _run_all() -> None:
    for name, value in sorted(globals().items()):
        if name.startswith("test_") and callable(value):
            value()
            print(f"OK {name}")


if __name__ == "__main__":
    _run_all()
