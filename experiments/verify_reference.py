"""Compare an offline run with the reviewed reference, without private inputs."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


def compare(expected, actual, location):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or expected.keys() != actual.keys():
            raise ValueError(f"{location}: fields differ")
        for key in expected:
            compare(expected[key], actual[key], f"{location}.{key}")
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(expected) != len(actual):
            raise ValueError(f"{location}: row count differs")
        for index, (left, right) in enumerate(zip(expected, actual)):
            compare(left, right, f"{location}[{index}]")
    else:
        try:
            left, right = float(expected), float(actual)
        except (TypeError, ValueError):
            if expected != actual:
                raise ValueError(f"{location}: {expected!r} != {actual!r}")
        else:
            if not math.isclose(left, right, rel_tol=1e-10, abs_tol=1e-12):
                raise ValueError(f"{location}: {left} != {right}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    reference = Path(__file__).resolve().parents[1] / "reports"
    tables = sorted((reference / "tables").glob("*.csv"))
    if not tables:
        raise ValueError("No reference tables found")
    for path in tables:
        with path.open(encoding="utf-8", newline="") as handle:
            expected = list(csv.DictReader(handle))
        with (args.output_dir / "tables" / path.name).open(encoding="utf-8", newline="") as handle:
            actual = list(csv.DictReader(handle))
        compare(expected, actual, path.name)
    compare(
        json.loads((reference / "tables/predictions.json").read_text(encoding="utf-8")),
        json.loads((args.output_dir / "tables/predictions.json").read_text(encoding="utf-8")),
        "predictions.json",
    )
    figures = sorted((reference / "figures").glob("*.png"))
    for figure in figures:
        path = args.output_dir / "figures" / figure.name
        if not path.is_file() or path.stat().st_size < 1000:
            raise ValueError(f"Missing or unexpectedly small figure: {path}")
    for filename in ["report.md", "increments/dag_model_report.md",
                     "increments/dag_workflow_reuse_e2e_report.md",
                     "increments/unified_probabilistic_workflow_graph_report.md"]:
        if not (args.output_dir / filename).is_file():
            raise ValueError(f"Missing report: {filename}")
    print(f"PASS: {len(tables)} CSV tables, all-model predictions, {len(figures)} figures, and 4 reports")
    print("Numeric tolerance: rtol=1e-10, atol=1e-12. PNG identity is not required.")


if __name__ == "__main__":
    main()
