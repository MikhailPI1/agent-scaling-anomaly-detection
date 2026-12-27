"""RU: validation-ориентированный перебор гиперпараметров CCM-TAD.

Сетка фиксирована заранее; для каждой клетки при M=K_c и task=full_window
обучаются все кандидаты на тех же 10 зёрнах. Выбор кандидата выполняется
отдельным анализом только по validation range-based PR-AUC, без test-меток.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

from ccm_tad.experiment import (
    CELL_CONFIG,
    DEFAULTS,
    atomic_write_json,
    load_rows,
    parse_int_list,
    run_one,
)
from experiments.common import load_config

K_BY_CELL = {"e1a_kc2": 2, "e1b_kc4": 4, "e1c_kc8": 8}
CANDIDATES: list[dict[str, Any]] = [
    {
        "name": "default",
        "lr": 1e-3,
        "dropout": 0.05,
        "embedding_dropout": 0.05,
    },
    {
        "name": "lr_low",
        "lr": 3e-4,
        "dropout": 0.05,
        "embedding_dropout": 0.05,
    },
    {
        "name": "lr_high",
        "lr": 3e-3,
        "dropout": 0.05,
        "embedding_dropout": 0.05,
    },
    {
        "name": "lr_official",
        "lr": 5e-3,
        "dropout": 0.05,
        "embedding_dropout": 0.05,
    },
    {
        "name": "dropout_zero",
        "lr": 1e-3,
        "dropout": 0.0,
        "embedding_dropout": 0.0,
    },
    {
        "name": "dropout_high",
        "lr": 1e-3,
        "dropout": 0.10,
        "embedding_dropout": 0.10,
    },
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cells", default="e1a_kc2,e1b_kc4,e1c_kc8")
    parser.add_argument("--seeds", default="0-9")
    parser.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    parser.add_argument(
        "--candidates",
        default=None,
        help="подмножество имён кандидатов через запятую (по умолчанию все)",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--append", action="store_true")
    args = parser.parse_args()

    candidates = CANDIDATES
    if args.candidates:
        selected_names = {
            part.strip() for part in args.candidates.split(",") if part.strip()
        }
        known = {c["name"] for c in CANDIDATES}
        unknown = sorted(selected_names - known)
        if unknown:
            raise SystemExit(f"неизвестные кандидаты: {unknown}")
        candidates = [c for c in CANDIDATES if c["name"] in selected_names]
    cells = [part.strip() for part in args.cells.split(",") if part.strip()]
    for cell in cells:
        if cell not in CELL_CONFIG:
            raise SystemExit(f"неизвестная клетка {cell!r}")
    seeds = parse_int_list(args.seeds)
    output = Path(args.output)
    rows = load_rows(output) if args.append else []
    seen = {
        (
            str(row["cell"]),
            int(row["seed"]),
            str(row.get("candidate", "default")),
        )
        for row in rows
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"device={device} cuda={torch.cuda.is_available()} cells={cells} "
        f"seeds={seeds} epochs={args.epochs} candidates={[c['name'] for c in candidates]}",
        flush=True,
    )
    if torch.cuda.is_available():
        print("gpu", torch.cuda.get_device_name(0), flush=True)
        torch.backends.cudnn.benchmark = True

    for cell in cells:
        config = load_config(Path(CELL_CONFIG[cell]).resolve())
        for seed in seeds:
            for candidate in candidates:
                key = (cell, int(seed), str(candidate["name"]))
                if key in seen:
                    print(f"skip {key}", flush=True)
                    continue
                started = time.perf_counter()
                row = run_one(
                    cell,
                    config,
                    int(seed),
                    K_BY_CELL[cell],
                    epochs=args.epochs,
                    device=device,
                    task="full_window",
                    lr=float(candidate["lr"]),
                    dropout=float(candidate["dropout"]),
                    embedding_dropout=float(candidate["embedding_dropout"]),
                )
                row["candidate"] = str(candidate["name"])
                rows.append(row)
                seen.add(key)
                atomic_write_json(
                    output,
                    {
                        "model": "CCM-TAD",
                        "task": "full_window",
                        "epochs": args.epochs,
                        "target_parameters": DEFAULTS["target_parameters"],
                        "candidates": CANDIDATES,
                        "n_results": len(rows),
                        "results": rows,
                    },
                )
                elapsed = time.perf_counter() - started
                print(
                    f"{cell} seed={seed} cand={candidate['name']} "
                    f"val={row['validation']['range_auprc']:.4f} "
                    f"test={row['test']['range_auprc']:.4f} "
                    f"fit={row['fit_seconds']:.1f}s done in {elapsed:.1f}s",
                    flush=True,
                )
    print(f"saved {output} ({len(rows)} rows)", flush=True)


if __name__ == "__main__":
    main()
