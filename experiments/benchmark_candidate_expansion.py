"""Measure the fixed local runtime matrix separately from population-risk analysis."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pawm.expansion_benchmark import DEFAULT_PROTOCOL, ROOT, run_benchmark


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/candidate_expansion_runtime")
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    arguments = parser.parse_args()
    result = run_benchmark(arguments.output_dir, json.loads(arguments.protocol.read_text(encoding="utf-8")))
    print(f"Completed {result['measured_run_count']} measured runs in {arguments.output_dir}")


if __name__ == "__main__":
    main()
