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


def test_ar1_noise_decouples_temporal_autocorr_from_rho() -> None:
    autocorr: dict[float, float] = {}
    for rho in (0.2, 0.8):
        block = generate_block_series(
            n_steps=4000,
            n_channels=8,
            n_groups=2,
            seed=3,
            within_corr=rho,
            phi=0.9,
            noise_mode="ar1",
        )
        x = block["x"]
        values = [
            float(np.corrcoef(x[:-1, channel], x[1:, channel])[0, 1])
            for channel in range(x.shape[1])
        ]
        autocorr[rho] = float(np.mean(values))
        correlation = np.corrcoef(x, rowvar=False)
        assert abs(autocorr[rho] - 0.9) < 0.08
        assert abs(correlation[0, 1] - rho) < 0.1
    # При AR(1)-шуме временная автокорреляция каналов не зависит от rho.
    assert abs(autocorr[0.2] - autocorr[0.8]) < 0.05

    # В старом режиме белого шума временная автокорреляция падает с rho.
    white_low = generate_block_series(
        4000, 8, 2, seed=3, within_corr=0.2, phi=0.9, noise_mode="white"
    )["x"]
    white_high = generate_block_series(
        4000, 8, 2, seed=3, within_corr=0.8, phi=0.9, noise_mode="white"
    )["x"]
    low_ac = float(np.mean([
        np.corrcoef(white_low[:-1, c], white_low[1:, c])[0, 1]
        for c in range(8)
    ]))
    high_ac = float(np.mean([
        np.corrcoef(white_high[:-1, c], white_high[1:, c])[0, 1]
        for c in range(8)
    ]))
    assert high_ac - low_ac > 0.3


def test_invalid_noise_mode_rejected() -> None:
    with pytest.raises(ValueError, match="noise_mode"):
        generate_block_series(
            100, 4, 2, seed=0, within_corr=0.5, noise_mode="bogus"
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
