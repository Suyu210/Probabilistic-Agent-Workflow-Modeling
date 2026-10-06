"""Run the frozen local confidence-regularization runtime matrix."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pawm.confidence_benchmark import DEFAULT_PROTOCOL, ROOT, run_benchmark


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/confidence_runtime")
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    args = parser.parse_args()
    result = run_benchmark(args.output_dir, json.loads(args.protocol.read_text(encoding="utf-8")))
    print(f"Completed {result['measured_run_count']} measured runs in {args.output_dir}")


if __name__ == "__main__":
    main()
