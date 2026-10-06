"""Run the local state-complexity pilot without changing PAWM 1.0 experiments."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pawm.regularization_experiment import run_pilot


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/state_regularization"))
    parser.add_argument("--sample-sizes", type=int, nargs="+", default=[100, 300, 1000])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    parser.add_argument("--validation-size", type=int, default=500)
    parser.add_argument("--test-size", type=int, default=2000)
    arguments = parser.parse_args()
    protocol = run_pilot(**vars(arguments))
    print(f"Completed {protocol['condition_count']} controlled conditions in {arguments.output_dir}")


if __name__ == "__main__":
    main()
