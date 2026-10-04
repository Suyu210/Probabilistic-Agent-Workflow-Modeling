import importlib.util
import json
from pathlib import Path

from PIL import Image
import pytest


spec = importlib.util.spec_from_file_location(
    "reference_verifier", Path(__file__).resolve().parents[1] / "experiments/verify_reference.py"
)
verifier = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verifier)


@pytest.fixture
def reference_run(tmp_path):
    reference, output = tmp_path / "reference", tmp_path / "output"
    for root in [reference, output]:
        (root / "tables").mkdir(parents=True)
        (root / "figures").mkdir()
        (root / "tables/metrics.csv").write_text("model,accuracy\nstate,0.75\n", encoding="utf-8")
        (root / "tables/predictions.json").write_text(
            json.dumps({"state": [{"confidence": 0.75}]}), encoding="utf-8"
        )
        Image.new("RGB", (40, 30), "white").save(root / "figures/accuracy.png")
    (output / "report.md").write_text("# Results\n\n## Comparison\n\nAccuracy: 0.75.\n", encoding="utf-8")
    (reference / "reference_run.json").write_text(json.dumps({
        "models": ["state"], "test_examples": 1,
        "validation": {"csv_tables": 1, "figures": 1, "generated_reports": 1},
        "artifacts": {
            "csv_tables": {"tables/metrics.csv": ["model", "accuracy"]},
            "prediction_json": "tables/predictions.json",
            "figures": ["figures/accuracy.png"],
            "reports": {"report.md": ["Comparison"]},
        },
    }), encoding="utf-8")
    return reference, output


def test_valid_run_retains_numeric_tolerance(reference_run):
    reference, output = reference_run
    (output / "tables/metrics.csv").write_text("model,accuracy\nstate,0.750000000001\n", encoding="utf-8")
    assert verifier.verify_run(output, reference) == (1, 1, 1)


@pytest.mark.parametrize("side,filename", [
    (0, "tables/metrics.csv"), (0, "figures/accuracy.png"),
    (1, "tables/metrics.csv"), (1, "figures/accuracy.png"),
])
def test_missing_artifact_cannot_shrink_the_verification_target(reference_run, side, filename):
    reference, output = reference_run
    reference_run[side].joinpath(filename).unlink()
    with pytest.raises(ValueError, match="artifact inventory differs"):
        verifier.verify_run(output, reference)


def test_unexpected_artifact_is_reported(reference_run):
    reference, output = reference_run
    (output / "tables/stale.csv").write_text("old\n1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unexpected=.*stale.csv"):
        verifier.verify_run(output, reference)


def test_empty_csv_still_has_an_independent_schema(reference_run):
    reference, output = reference_run
    for root in [reference, output]:
        (root / "tables/metrics.csv").write_text("accuracy,model\n", encoding="utf-8")
    with pytest.raises(ValueError, match="CSV header differs"):
        verifier.verify_run(output, reference)


def test_large_fake_png_is_rejected(reference_run):
    reference, output = reference_run
    (output / "figures/accuracy.png").write_bytes(b"not a PNG" + b"0" * 1100)
    with pytest.raises(ValueError, match="invalid PNG"):
        verifier.verify_run(output, reference)


@pytest.mark.parametrize("content", ["", "# Results\n\n## Comparison\n"])
def test_empty_or_heading_only_report_is_rejected(reference_run, content):
    reference, output = reference_run
    (output / "report.md").write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match="report"):
        verifier.verify_run(output, reference)


def test_changed_prediction_is_rejected(reference_run):
    reference, output = reference_run
    (output / "tables/predictions.json").write_text(
        json.dumps({"state": [{"confidence": 0.5}]}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="predictions.json.*confidence"):
        verifier.verify_run(output, reference)
