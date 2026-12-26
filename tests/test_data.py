"""Тесты общего слоя данных и H1-генератора."""

from __future__ import annotations

import numpy as np

from agents.data import DatasetSplit, split_series
from agents.synthetic import generate_h1_data, inject_anomalies


def test_split_series_is_chronological_and_clips_events() -> None:
    x = np.arange(20, dtype=float).reshape(10, 2)
    y = np.zeros(10, dtype=np.int8)
    events = [
        {"type": "point", "start": 3, "stop": 7, "channels": [0]},
        {"type": "contextual", "start": 8, "stop": 10, "channels": [1]},
    ]
    train, validation, test = split_series(
        x,
        y,
        events,
        train_size=5,
        validation_size=3,
        test_size=2,
    )

    assert isinstance(train, DatasetSplit)
    assert len(train) == 5
    assert len(validation) == 3
    assert len(test) == 2
    assert train.x[0, 0] == 0.0
    assert validation.x[0, 0] == 10.0
    assert test.x[0, 0] == 16.0

    assert len(train.events) == 1
    assert train.events[0]["start"] == 3
    assert train.events[0]["stop"] == 5

    assert len(validation.events) == 1
    assert validation.events[0]["start"] == 0
    assert validation.events[0]["stop"] == 2

    assert len(test.events) == 1
    assert test.events[0]["start"] == 0
    assert test.events[0]["stop"] == 2


def test_split_series_rejects_wrong_sizes() -> None:
    x = np.zeros((10, 2))
    try:
        split_series(x, None, (), train_size=4, validation_size=3, test_size=2)
    except ValueError:
        pass
    else:
        raise AssertionError("Ожидалась ошибка суммы split'ов")


def test_generate_h1_data_has_normal_train_and_anomalies_in_val_test() -> None:
    config = {
        "n_channels": 4,
        "n_groups": 2,
        "n_steps_train": 300,
        "n_steps_val": 100,
        "n_steps_test": 100,
        "within_corr": 0.8,
        "anomaly_rate": 0.05,
        "anomaly_types": ("point", "contextual"),
        "anomaly_scale": 1.0,
    }
    data = generate_h1_data(config, seed=0)

    assert data["train"]["x"].shape == (300, 4)
    assert data["validation"]["x"].shape == (100, 4)
    assert data["test"]["x"].shape == (100, 4)
    assert int(np.sum(data["train"]["y"])) == 0
    assert data["train"]["events"] == []
    assert len(data["validation"]["events"]) > 0
    assert len(data["test"]["events"]) > 0
    assert data["true_groups"] == data["groups"]
    assert len(data["true_groups"]) == 2

    for split_name in ("validation", "test"):
        events = data[split_name]["events"]
        for event in events:
            assert 0 <= event["start"] < event["stop"] <= 100
            assert event["type"] in ("point", "contextual")


def test_generate_h1_data_is_reproducible() -> None:
    config = {
        "n_channels": 4,
        "n_groups": 2,
        "n_steps_train": 120,
        "n_steps_val": 80,
        "n_steps_test": 80,
        "within_corr": 0.7,
        "anomaly_rate": 0.05,
        "anomaly_types": ("point", "contextual", "collective"),
    }
    first = generate_h1_data(config, seed=3)
    second = generate_h1_data(config, seed=3)

    for split_name in ("train", "validation", "test"):
        assert np.allclose(first[split_name]["x"], second[split_name]["x"])
        assert np.array_equal(first[split_name]["y"], second[split_name]["y"])
        assert first[split_name]["events"] == second[split_name]["events"]


def test_inject_anomalies_accepts_train_std() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(100, 2))
    train_std = np.array([0.1, 10.0])
    injected, labels, events = inject_anomalies(
        x,
        rng,
        anomaly_rate=0.1,
        anomaly_types=("point",),
        channel_std=train_std,
    )
    assert injected.shape == x.shape
    assert labels.shape == (100,)
    assert len(events) > 0
    # Амплитуда для канала 1 должна быть заметно больше, чем для канала 0.
    delta = np.abs(injected - x)
    assert delta[:, 1].max() > delta[:, 0].max()


def _run_all() -> None:
    for name, value in sorted(globals().items()):
        if name.startswith("test_") and callable(value):
            value()
            print(f"OK {name}")


if __name__ == "__main__":
    _run_all()
