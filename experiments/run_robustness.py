"""Run the frozen local robustness matrix without changing existing results."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pawm.robustness_experiment import DEFAULT_PROTOCOL, ROOT, run_study


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/robustness")
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    arguments = parser.parse_args()
    protocol = json.loads(arguments.protocol.read_text(encoding="utf-8"))
    result = run_study(arguments.output_dir, protocol)
    print(f"Completed {result['fitted_condition_count']} fitted and "
          f"{result['evaluated_condition_count']} evaluated conditions in {arguments.output_dir}")


if __name__ == "__main__":
    main()
