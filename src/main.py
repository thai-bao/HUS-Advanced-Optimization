"""CLI entrypoint for advanced optimization experiments."""

from __future__ import annotations

import argparse

from src.experiments.guided_workflow import print_guided_summary, run_guided_workflow
from src.experiments.runner import print_summary, run_experiments


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run optimization experiments on CVSS data")
    parser.add_argument(
        "--config",
        type=str,
        default="config/settings.yaml",
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--workflow",
        type=str,
        default="default",
        choices=["default", "guided"],
        help="Execution mode: default benchmark or guided practicum workflow.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.workflow == "guided":
        artifacts = run_guided_workflow(args.config)
        print_guided_summary(artifacts)
    else:
        artifacts = run_experiments(args.config)
        print_summary(artifacts)


if __name__ == "__main__":
    main()
