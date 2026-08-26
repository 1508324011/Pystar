# /// script
# requires-python = ">=3.9"
# ///

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from pystar.infrastructure import load_config
from pystar.sample_scheduler import (
    preflight_samples as run_sample_preflight,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PyStar sample input preflight")
    parser.add_argument(
        "--config", required=True, help="Path to experiment_config.yaml"
    )
    parser.add_argument("--sample", help="Preflight one declared sample")
    parser.add_argument(
        "--recalibrate",
        action="store_true",
        help="Replace reusable sample normalization bounds after validation",
    )
    return parser


def main() -> int:
    """Prepare sample artifacts and report the deterministic worker count."""
    args = _build_parser().parse_args()
    try:
        config = load_config(args.config)
        result = run_sample_preflight(
            config, sample_id=args.sample, recalibrate=args.recalibrate
        )
    except (FileNotFoundError, KeyError, OSError, TypeError, ValueError) as exc:
        print(f"Sample preflight failed: {exc}", file=sys.stderr)
        return 1

    selection = "all" if args.sample is None else args.sample
    print(
        "SAMPLE_PREFLIGHT "
        f"samples={len(result.samples)} "
        f"tasks={len(result.tasks)} "
        f"selection={selection} "
        f"recalibrate={int(args.recalibrate)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
