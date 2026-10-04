"""Compare an offline run with the reviewed reference, without private inputs."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from PIL import Image


REFERENCE = Path(__file__).resolve().parents[1] / "reports"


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


def require_inventory(root: Path, folder: str, expected: set[str]) -> None:
    actual = {path.relative_to(root).as_posix() for path in (root / folder).iterdir() if path.is_file()}
    if actual != expected:
        raise ValueError(
            f"{root / folder}: artifact inventory differs; "
            f"missing={sorted(expected - actual)}, unexpected={sorted(actual - expected)}"
        )


def read_table(path: Path, fields: list[str]) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != fields:
            raise ValueError(f"{path}: CSV header differs from the artifact contract")
        return list(reader)


def verify_png(path: Path) -> None:
    try:
        with Image.open(path) as picture:
            if picture.format != "PNG":
                raise ValueError(f"{path}: expected PNG format")
            picture.verify()
        with Image.open(path) as picture:
            picture.load()
    except (OSError, SyntaxError) as exc:
        raise ValueError(f"{path}: invalid PNG") from exc


def verify_report(path: Path, required_sections: list[str]) -> None:
    content = path.read_text(encoding="utf-8").strip()
    if not content.startswith("# ") or "\ufffd" in content:
        raise ValueError(f"{path}: empty or invalid report")
    sections = {}
    current = None
    for line in content.splitlines():
        if line.startswith("## "):
            current = line[3:].strip()
            sections[current] = []
        elif current is not None:
            sections[current].append(line)
    for heading in required_sections:
        if not "\n".join(sections.get(heading, [])).strip():
            raise ValueError(f"{path}: missing or empty report section {heading!r}")


def verify_run(output_dir: Path, reference: Path = REFERENCE) -> tuple[int, int, int]:
    manifest = json.loads((reference / "reference_run.json").read_text(encoding="utf-8"))
    contract = manifest["artifacts"]
    tables, figures, reports = contract["csv_tables"], contract["figures"], contract["reports"]
    prediction_file = contract["prediction_json"]
    for name, size in [("csv_tables", len(tables)), ("figures", len(figures)),
                       ("generated_reports", len(reports))]:
        if manifest["validation"][name] != size:
            raise ValueError(f"Artifact contract count differs: {name}")

    for root in [reference, output_dir]:
        require_inventory(root, "tables", set(tables) | {prediction_file})
        require_inventory(root, "figures", set(figures))
        for filename in figures:
            verify_png(root / filename)
    for filename, fields in tables.items():
        compare(read_table(reference / filename, fields), read_table(output_dir / filename, fields), filename)

    expected_predictions = json.loads((reference / prediction_file).read_text(encoding="utf-8"))
    if set(expected_predictions) != set(manifest["models"]) or any(
        len(rows) != manifest["test_examples"] for rows in expected_predictions.values()
    ):
        raise ValueError("Reference predictions differ from manifest models or test-step count")
    compare(expected_predictions, json.loads((output_dir / prediction_file).read_text(encoding="utf-8")), prediction_file)

    actual_reports = {path.relative_to(output_dir).as_posix() for pattern in ["*.md", "increments/*.md"]
                      for path in output_dir.glob(pattern) if path.is_file()}
    if actual_reports != set(reports):
        raise ValueError("Generated report inventory differs from the artifact contract")
    for filename, sections in reports.items():
        verify_report(output_dir / filename, sections)
    return len(tables), len(figures), len(reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    table_count, figure_count, report_count = verify_run(args.output_dir)
    print(f"PASS: {table_count} CSV tables, all-model predictions, {figure_count} figures, and {report_count} reports")
    print("Verified artifact inventory, CSV headers, PNG decoding, and report sections.")
    print("Numeric tolerance: rtol=1e-10, atol=1e-12. PNG identity is not required.")


if __name__ == "__main__":
    main()
