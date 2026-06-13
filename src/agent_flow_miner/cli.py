from __future__ import annotations

import argparse
import json

from .experiment import run_experiment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agent-flow-miner")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser("run", help="Run the full offline experiment pipeline.")
    run.add_argument("--raw-path", default=None, help="Optional CSV/JSONL trajectory file.")
    run.add_argument("--output-dir", default="outputs", help="Directory for tables, figures, and report.")
    run.add_argument("--data-dir", default="data", help="Directory for raw/processed data.")
    run.add_argument("--n-traces", type=int, default=240, help="Synthetic traces when --raw-path is omitted.")
    run.add_argument("--seed", type=int, default=13, help="Random seed for synthetic traces.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        summary = run_experiment(
            raw_path=args.raw_path,
            output_dir=args.output_dir,
            data_dir=args.data_dir,
            n_traces=args.n_traces,
            seed=args.seed,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

