"""Тесты генератора с неравными блоками (E3)."""

from __future__ import annotations

import numpy as np
import pytest

from agents.synthetic import generate_block_series


def test_group_sizes_define_groups() -> None:
    block = generate_block_series(
        n_steps=200,
        n_channels=8,
        n_groups=4,
        seed=0,
        group_sizes=[1, 1, 3, 3],
    )

    assert block["groups"] == ((0,), (1,), (2, 3, 4), (5, 6, 7))


def test_group_sizes_sum_must_match_channels() -> None:
    with pytest.raises(ValueError):
        generate_block_series(
            n_steps=100,
            n_channels=8,
            n_groups=4,
            seed=0,
            group_sizes=[1, 1, 3],
        )


def test_group_sizes_length_must_match_groups() -> None:
    with pytest.raises(ValueError):
        generate_block_series(
            n_steps=100,
            n_channels=8,
            n_groups=3,
            seed=0,
            group_sizes=[1, 1, 3, 3],
        )


def test_within_block_correlation_is_high() -> None:
    block = generate_block_series(
        n_steps=3000,
        n_channels=8,
        n_groups=4,
        seed=0,
        group_sizes=[1, 1, 3, 3],
        within_corr=0.8,
    )
    x = block["x"]
    rho = np.corrcoef(x, rowvar=False)

    assert rho[2, 3] > 0.6
    assert rho[5, 7] > 0.6
    assert abs(rho[0, 1]) < 0.2
