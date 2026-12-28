"""Тесты общих утилит запуска: манифест и воспроизводимость RunStore."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from experiments.common import (
    RunStore,
    atomic_write_json,
    code_fingerprint,
    config_fingerprint,
)


def _row(seed: int, k: int = 4) -> dict[str, object]:
    return {
        "seed": seed,
        "k": k,
        "strategy": "corr_clusters",
        "draw": 0,
        "test": {"auprc": 0.5 + seed / 100.0},
    }


def _store(
    output: Path,
    *,
    append: bool,
    seeds: list[int],
    config: dict[str, object] | None = None,
    n_random_draws: int = 1,
    k_grid: list[int] | None = None,
) -> RunStore:
    return RunStore(
        output,
        append=append,
        seeds=seeds,
        n_random_draws=n_random_draws,
        config=config or {"window_size": 50, "lr": 0.001},
        k_grid=k_grid or [4],
    )


def test_run_store_appends_new_seed_without_mixing_rows(tmp_path: Path) -> None:
    output = tmp_path / "metrics.json"
    store = _store(output, append=False, seeds=[0])
    old_key = RunStore.key(0, "corr_clusters", 0, k=4)
    store.add(old_key, _row(0))
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["manifest"]["run_id"] == store.run_id
    assert payload["manifest"]["config_hash"] == store.config_hash
    assert payload["manifest"]["code_hash"] == store.code_hash

    resumed = _store(output, append=True, seeds=[0, 1])
    assert resumed.seeds == [0, 1]
    assert resumed.has(old_key)
    assert len(resumed.rows) == 1
    assert resumed.run_id == store.run_id

    new_key = RunStore.key(1, "corr_clusters", 0, k=4)
    resumed.add(new_key, _row(1))
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["n_results"] == 2
    assert [row["seed"] for row in payload["results"]] == [0, 1]
    assert payload["seeds"] == [0, 1]


def test_run_store_rejects_config_change_on_append(tmp_path: Path) -> None:
    output = tmp_path / "metrics.json"
    store = _store(output, append=False, seeds=[0])
    store.add(RunStore.key(0, "corr_clusters", 0, k=4), _row(0))
    original = output.read_text(encoding="utf-8")

    with pytest.raises(RuntimeError, match="несовместимый манифест"):
        _store(
            output,
            append=True,
            seeds=[1],
            config={"window_size": 64, "lr": 0.001},
        )
    assert output.read_text(encoding="utf-8") == original

    for kwargs in (
        {"n_random_draws": 2},
        {"k_grid": [8]},
    ):
        with pytest.raises(RuntimeError, match="несовместимый манифест"):
            _store(output, append=True, seeds=[1], **kwargs)


def test_run_store_rejects_legacy_payload_without_manifest(tmp_path: Path) -> None:
    output = tmp_path / "legacy.json"
    legacy_payload = {
        "config": {"window_size": 50},
        "seeds": [0],
        "n_random_draws": 1,
        "n_results": 1,
        "results": [_row(0)],
    }
    output.write_text(json.dumps(legacy_payload), encoding="utf-8")

    with pytest.raises(RuntimeError, match="без манифеста"):
        _store(output, append=True, seeds=[0])

    # Без append старый файл перезаписывается новым форматом.
    fresh = _store(output, append=False, seeds=[1])
    fresh.add(RunStore.key(1, "corr_clusters", 0, k=4), _row(1))
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["manifest"]["run_id"] == fresh.run_id
    assert payload["seeds"] == [1]
    assert payload["n_results"] == 1


def test_atomic_write_json_replaces_payload(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "result.json"
    atomic_write_json(target, {"value": 1, "text": "тест"})
    assert json.loads(target.read_text(encoding="utf-8")) == {
        "value": 1,
        "text": "тест",
    }
    atomic_write_json(target, {"value": 2})
    assert json.loads(target.read_text(encoding="utf-8")) == {"value": 2}
    assert not (target.parent / (target.name + ".tmp")).exists()


def test_fingerprints_are_stable_and_sensitive(tmp_path: Path) -> None:
    first = config_fingerprint(
        {"window_size": 50, "lr": 0.001},
        n_random_draws=1,
        k_grid=[4],
    )
    reordered = config_fingerprint(
        {"lr": 0.001, "window_size": 50},
        n_random_draws=1,
        k_grid=[4],
    )
    assert first == reordered
    assert first != config_fingerprint(
        {"window_size": 64, "lr": 0.001},
        n_random_draws=1,
        k_grid=[4],
    )
    assert first != config_fingerprint(
        {"window_size": 50, "lr": 0.001},
        n_random_draws=2,
        k_grid=[4],
    )

    source = tmp_path / "module.py"
    source.write_text("VALUE = 1\n", encoding="utf-8")
    code_before = code_fingerprint([source])
    assert len(code_before) == 64
    assert code_before == code_fingerprint([source])
    source.write_text("VALUE = 2\n", encoding="utf-8")
    assert code_before != code_fingerprint([source])
