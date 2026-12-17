"""Collect an isolated GigaChat Ultra panel without altering the pilot data."""

import argparse
from pathlib import Path

from run_trials import ROOT, Giga, collect, sample

DATA = ROOT / "data" / "ultra_panel"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path)
    args = parser.parse_args()
    pairs = sample()
    backend = Giga("ultra", args.env_file)
    try:
        # Save complete triplets even if the quota ends partway through.
        collect(
            backend,
            pairs,
            "ultra",
            0.0,
            "direct",
            len(pairs),
            len(pairs),
            destination=DATA,
        )
    finally:
        backend.client.close()


if __name__ == "__main__":
    main()
