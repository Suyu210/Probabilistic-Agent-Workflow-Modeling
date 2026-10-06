"""Run the frozen probability-mechanism invariance supplement."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pawm.tradeoff_mechanism import DEFAULT_PROTOCOL, ROOT, run_study

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/tradeoff_mechanism")
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    args = parser.parse_args()
    result = run_study(args.output_dir, json.loads(args.protocol.read_text(encoding="utf-8")))
    print(f"Completed {result['fitted_condition_count']} fits and {result['metrics_row_count']} mechanism rows in {args.output_dir}")
