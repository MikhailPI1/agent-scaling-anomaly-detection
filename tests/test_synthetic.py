"""Регрессионные проверки генератора аномалий.

Обычный (не-квотный) режим должен воспроизводить исходный поток случайных
чисел: иначе меняются метки и события, а сохранённые ранее score становятся
несопоставимыми с заново сгенерированными данными.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from agents.synthetic import generate_h1_data, inject_anomalies
from experiments.common import load_config

ROOT = Path(__file__).resolve().parents[1]


def test_normal_mode_event_stream_is_stable() -> None:
    config = load_config(ROOT / "configs" / "article" / "e1b_kc4.yaml")
    data = generate_h1_data(config, 0)
    validation = [
        (e["type"], e["start"], e["stop"], e["channels"])
        for e in data["validation"]["events"]
    ]
    test = [
        (e["type"], e["start"], e["stop"], e["channels"])
        for e in data["test"]["events"]
    ]
    assert validation == [
        ("contextual", 1413, 1426, [4]),
        ("collective", 1293, 1305, [3, 1, 4, 6]),
        ("collective", 489, 507, [7, 3, 2, 0]),
        ("point", 393, 394, [4]),
        ("point", 727, 728, [3]),
    ]
    assert test == [
        ("collective", 893, 902, [4, 2, 7, 0]),
        ("point", 825, 826, [4]),
        ("contextual", 2243, 2249, [2]),
        ("collective", 1893, 1903, [2, 4, 5, 6, 0, 3]),
        ("collective", 2711, 2723, [1, 7, 6, 4, 0, 2]),
        ("contextual", 1926, 1937, [6]),
        ("contextual", 1410, 1421, [6]),
        ("contextual", 1836, 1845, [7]),
        ("contextual", 171, 181, [6]),
        ("contextual", 2099, 2109, [0]),
        ("collective", 1324, 1342, [4, 5, 6, 3]),
    ]


def test_event_quotas_respected() -> None:
    rng = np.random.default_rng(3)
    x = np.zeros((1000, 8), dtype=float)
    _, labels, events = inject_anomalies(
        x,
        rng,
        anomaly_rate=0.0,
        anomaly_types=(),
        event_quotas={"point": 2, "contextual": 3, "collective": 2},
    )
    counts: dict[str, int] = {}
    for event in events:
        counts[event["type"]] = counts.get(event["type"], 0) + 1
    assert counts == {"point": 2, "contextual": 3, "collective": 2}
    assert int(labels.sum()) == sum(
        int(event["stop"]) - int(event["start"]) for event in events
    )
