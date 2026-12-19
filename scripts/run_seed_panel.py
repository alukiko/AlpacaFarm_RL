"""Repeat both orders with the same five explicit seeds on the common 50 pairs."""

import argparse

from run_trials import ROOT, Local, collect, sample

SEEDS = (11, 23, 42, 43, 101)
TEMPS = (0.7, 1.2)
MODELS = ("q4", "vl2")
STRATEGIES = ("direct", "rubric")
SIZE = 50
CONTROL_SEED = 42
DEST = ROOT / "data" / "seed_panel"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument(
        "--repeat-control",
        action="store_true",
        help="Repeat the seed 42 runs in separate journals",
    )
    args = parser.parse_args()
    pairs = sample()[:SIZE]
    for model in args.models:
        for i, seed in enumerate(SEEDS):
            if args.repeat_control and seed != CONTROL_SEED:
                continue
            folder = f"repeat_{seed}" if args.repeat_control else str(seed)
            backend = Local(model, fixed_seed=seed)
            backend.meta["fixed_seed"] = seed
            try:
                # Alternate execution order to distribute any runtime drift.
                for temperature in TEMPS if i % 2 == 0 else TEMPS[::-1]:
                    for strategy in STRATEGIES if i % 2 == 0 else STRATEGIES[::-1]:
                        print(f"{model} seed={seed}, T={temperature}, {strategy}")
                        collect(
                            backend,
                            pairs,
                            model,
                            temperature,
                            strategy,
                            SIZE,
                            0,
                            destination=DEST / folder,
                        )
            finally:
                backend.client.close()


if __name__ == "__main__":
    main()
