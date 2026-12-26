"""H10: Q(K) для corr/random/oracle при фиксированном бюджете B."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agents.selector import ChannelSelector
from agents.synthetic import generate_h1_data
from experiments.common import (
    RunStore,
    build_runner,
    load_config,
    parse_seeds,
    resolve_hidden_grid,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/h10.yaml")
    parser.add_argument("--seed-list", default=None)
    parser.add_argument("--random-draws", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--output", default="results/h10/metrics.json")
    parser.add_argument(
        "--scores-dir",
        default=None,
        help="RU: каталог для npz со score каждого агента (по прогону).",
    )
    parser.add_argument("--append", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    seeds = parse_seeds(args.seed_list) or [
        int(seed) for seed in config["seeds"]
    ]
    n_random_draws = int(
        args.random_draws
        if args.random_draws is not None
        else config.get("n_random_draws", 3)
    )
    epochs = int(args.epochs if args.epochs is not None else config["epochs"])
    k_grid = [int(k) for k in config["k_grid"]]
    n_channels = int(config["n_channels"])
    true_k = int(config["n_groups"])
    output = Path(args.output)
    hidden_grid = resolve_hidden_grid(config)
    scores_dir = Path(args.scores_dir) if args.scores_dir else None
    if scores_dir is not None:
        scores_dir.mkdir(parents=True, exist_ok=True)

    store = RunStore(
        output,
        append=args.append,
        seeds=seeds,
        n_random_draws=n_random_draws,
        config=config,
        k_grid=k_grid,
    )

    for seed in store.seeds:
        data = generate_h1_data(config, seed)
        selector = ChannelSelector(oracle_groups=data["true_groups"]).fit(
            data["train"]["x"]
        )
        runner = build_runner(
            config,
            epochs=epochs,
            hidden_grid=hidden_grid,
            seed=seed,
        )

        for k in k_grid:
            plans: list[tuple[str, int, object]] = [
                ("corr_clusters", 0, selector.select(k, "corr_clusters")),
            ]
            random_strategy = str(
                config.get("random_strategy", "random_groups")
            )
            for draw in range(n_random_draws):
                plans.append(
                    (
                        random_strategy,
                        draw,
                        selector.select(
                            k,
                            random_strategy,
                            seed=seed * 1000 + k * 100 + draw,
                        ),
                    )
                )
            if k == true_k and config.get("include_oracle", True):
                plans.append(("oracle", 0, selector.select(k, "oracle")))

            for strategy, draw, grouping in plans:
                key = RunStore.key(seed, strategy, draw, k=k)
                if store.has(key):
                    continue
                result = runner.run(
                    grouping,
                    data["train"]["x"],
                    data["validation"]["x"],
                    data["validation"]["y"],
                    data["test"]["x"],
                    data["test"]["y"],
                    events_test=data["test"]["events"],
                )
                row = result.to_summary_dict()
                if scores_dir is not None:
                    result.save_arrays(
                        scores_dir
                        / f"seed{seed}_k{k}_{strategy}_draw{draw}.npz"
                    )
                row.update(
                    {
                        "cell": str(config.get("cell", "")),
                        "seed": seed,
                        "k": k,
                        "strategy": strategy,
                        "draw": draw,
                    }
                )
                store.add(key, row)
                print(
                    f"seed={seed} K={k} strategy={strategy} draw={draw} "
                    f"AUPRC={result.test['auprc']:.4f} "
                    f"params={result.budget.total_parameters} (checkpoint)"
                )

    store.save()
    print(f"Сохранено: {output}")


if __name__ == "__main__":
    main()
