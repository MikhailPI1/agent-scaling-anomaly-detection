"""RU: локальные проверки адаптации CCM-TAD (CPU, без обучения)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parents[2]
CCM_ROOT = ROOT / "CCM-TAD"
for path in (ROOT, CCM_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from agents.synthetic import generate_h1_data  # noqa: E402
from ccm_tad.clustering import cluster_channels, cluster_sizes  # noqa: E402
from ccm_tad.data import (  # noqa: E402
    errors_to_series,
    errors_to_series_full,
    fit_minmax,
    make_full_windows,
    make_prediction_windows,
    transform_minmax,
)
from ccm_tad.experiment import (  # noqa: E402
    CELL_CONFIG,
    build_model,
    match_budget,
)
from ccm_tad.model import (  # noqa: E402
    count_trainable_parameters,
    parameter_count_formula,
)
from experiments.common import load_config  # noqa: E402


def true_labels(data: dict) -> np.ndarray:
    groups = data["true_groups"]
    labels = np.zeros(data["n_channels"], dtype=np.int32)
    for index, group in enumerate(groups):
        labels[list(group)] = index
    return labels


def test_formula_matches_model() -> None:
    for n_channels, n_clusters in ((8, 2), (8, 4), (8, 8), (16, 8)):
        ids = np.arange(n_channels, dtype=np.int32) % n_clusters
        d_model, expected = match_budget(ids, n_channels, 50, 230000)
        model = build_model(
            n_channels=n_channels,
            seq_len=50,
            d_model=d_model,
            cluster_ids=ids,
            num_mix=1,
            tfactor=1,
            dfactor=1,
            dropout=0.05,
            embedding_dropout=0.05,
            input_dropout=0.0,
        )
        actual = count_trainable_parameters(model)
        assert actual == expected, (actual, expected)
        assert actual <= 230000
        formula = parameter_count_formula(
            n_channels, 50, d_model, ids, num_mix=1, tfactor=1, dfactor=1
        )
        assert formula == actual
        assert 0.0 <= (230000 - actual) / 230000 < 0.01


def test_forward_and_loss() -> None:
    ids = np.asarray([0, 0, 1, 1, 2, 2, 3, 3], dtype=np.int32)
    model = build_model(
        n_channels=8,
        seq_len=50,
        d_model=64,
        cluster_ids=ids,
        num_mix=1,
        tfactor=1,
        dfactor=1,
        dropout=0.05,
        embedding_dropout=0.05,
        input_dropout=0.0,
    )
    x = torch.randn(4, 50, 8)
    target = x[:, -1:, :]
    prediction = model(x)
    assert prediction.shape == (4, 1, 8)
    loss = ((prediction - target) ** 2).mean()
    loss.backward()
    assert torch.isfinite(loss)

    full_model = build_model(
        n_channels=8,
        seq_len=50,
        d_model=64,
        cluster_ids=ids,
        num_mix=1,
        tfactor=1,
        dfactor=1,
        dropout=0.05,
        embedding_dropout=0.05,
        input_dropout=0.0,
        pred_len=50,
    )
    assert count_trainable_parameters(full_model) == count_trainable_parameters(model)
    full_prediction = full_model(x)
    assert full_prediction.shape == (4, 50, 8)
    full_loss = ((full_prediction - x) ** 2).mean()
    full_loss.backward()
    assert torch.isfinite(full_loss)


def test_clustering_cells() -> None:
    cases = (("e1a_kc2", 2), ("e1b_kc4", 4), ("e1c_kc8", 8))
    for cell, kc in cases:
        config = load_config(ROOT / CELL_CONFIG[cell])
        data = generate_h1_data(config, 0)
        x = data["train"]["x"]
        for n_clusters in range(1, 9):
            ids = cluster_channels(x, n_clusters)
            assert len(ids) == config["n_channels"]
            assert len(np.unique(ids)) == n_clusters, (cell, n_clusters, ids)
            assert sum(cluster_sizes(ids)) == config["n_channels"]
        ids_kc = cluster_channels(x, kc)
        ari = adjusted_rand_score(true_labels(data), ids_kc)
        assert ari > 0.999, (cell, ari)


def test_data_windows_and_errors() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(120, 4)).astype(np.float32)
    minimum, span = fit_minmax(x[:80])
    scaled = transform_minmax(x, minimum, span)
    windows, targets = make_prediction_windows(scaled, 50)
    assert windows.shape == (71, 50, 4)
    assert targets.shape == (71, 4)
    assert np.allclose(windows[:, -1, :], targets)
    series = errors_to_series(np.arange(71.0), 120, 50)
    assert np.isnan(series[:49]).all()
    assert np.isfinite(series[49:]).all()

    full_windows, full_targets = make_full_windows(scaled, 50)
    assert full_windows.shape == (71, 50, 4)
    assert full_targets.shape == (71, 50, 4)
    assert np.allclose(full_windows, full_targets)
    full_series = errors_to_series_full(np.ones((71, 50)), 120, 50)
    assert full_series.shape == (120,)
    assert np.isfinite(full_series).all()
    assert np.allclose(full_series[50:70], 1.0)


if __name__ == "__main__":
    test_formula_matches_model()
    test_forward_and_loss()
    test_clustering_cells()
    test_data_windows_and_errors()
    print("OK: all local CCM-TAD tests passed")
