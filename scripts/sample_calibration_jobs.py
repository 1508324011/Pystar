#!/usr/bin/env python

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Literal

sys.path.append(str(Path(__file__).resolve().parents[1]))

if TYPE_CHECKING:
    from pystar._sample_artifacts import NormalizationBoundsGroupKey
    from pystar._sample_calibration_plan import SampleCalibrationPlan
    from pystar.infrastructure import ExperimentConfig, SampleTask


Action = Literal["calibrate", "reuse"]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PyStar sample calibration jobs")
    subparsers = parser.add_subparsers(dest="command", required=True)
    _add_plan_parser(subparsers)
    _add_shard_parser(subparsers)
    _add_reduce_parser(subparsers)
    return parser


def _add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", required=True, help="Path to experiment config")
    parser.add_argument("--run-id", required=True, help="Opaque calibration run id")
    parser.add_argument(
        "--positions-per-shard",
        required=True,
        type=_positive_int,
        help="Number of sample positions per calibration shard",
    )


def _add_plan_parser(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    parser = subparsers.add_parser("plan", help="Print strict TSV job plan")
    _add_common_arguments(parser)
    parser.add_argument("--sample", help="Selected sample id")
    parser.add_argument(
        "--recalibrate",
        action="store_true",
        help="Force sample calibration even when a release marker exists",
    )


def _add_shard_parser(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    parser = subparsers.add_parser("shard", help="Run one sample calibration shard")
    _add_common_arguments(parser)
    parser.add_argument(
        "--sample",
        required=True,
        help="Sample id to calibrate",
    )
    parser.add_argument(
        "--shard-id",
        required=True,
        type=_positive_int,
        help="1-based shard id from the sample plan",
    )


def _add_reduce_parser(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    parser = subparsers.add_parser("reduce", help="Reduce sample calibration shards")
    _add_common_arguments(parser)
    parser.add_argument(
        "--sample",
        required=True,
        help="Sample id to reduce",
    )
    parser.add_argument(
        "--recalibrate",
        action="store_true",
        help="Accepted for controller symmetry; run-id determines publication",
    )


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _run_plan(args: argparse.Namespace) -> int:
    if not Path(args.config).is_file():
        raise FileNotFoundError(args.config)
    from pystar.infrastructure import load_config

    config = load_config(args.config)
    from pystar._sample_calibration import normalization_spec
    from pystar.sample_scheduler import preflight_samples, resolve_scheduled_tasks

    normalizer = normalization_spec(config)
    scope = "none" if normalizer is None else normalizer.scope
    tasks = resolve_scheduled_tasks(config, args.sample)
    sample_ids = tuple(dict.fromkeys(task.sample_id for task in tasks))
    if scope in {"none", "position"}:
        result = preflight_samples(
            config, sample_id=args.sample, recalibrate=bool(args.recalibrate)
        )
        print(f"PLAN\t1\t{scope}\t{len(result.tasks)}\t{len(result.samples)}")
        return 0

    plan_lines = [f"PLAN\t1\tsample\t{len(tasks)}\t{len(sample_ids)}"]
    for sample_id in sample_ids:
        sample_tasks = tuple(task for task in tasks if task.sample_id == sample_id)
        plan = _sample_plan(config, sample_id, sample_tasks, args)
        action = _sample_action(config, plan, recalibrate=bool(args.recalibrate))
        plan_lines.append(
            "\t".join(
                (
                    "SAMPLE",
                    sample_id,
                    str(len(plan.tasks)),
                    str(len(plan.shards)),
                    action,
                )
            )
        )
    print("\n".join(plan_lines))
    return 0


def _sample_plan(
    config: ExperimentConfig,
    sample_id: str,
    tasks: tuple[SampleTask, ...],
    args: argparse.Namespace,
) -> SampleCalibrationPlan:
    from pystar._sample_calibration_plan import build_sample_calibration_plan

    return build_sample_calibration_plan(
        config,
        sample_id=sample_id,
        tasks=tasks,
        run_id=args.run_id,
        positions_per_shard=args.positions_per_shard,
    )


def _sample_action(
    config: ExperimentConfig, plan: SampleCalibrationPlan, *, recalibrate: bool
) -> Action:
    from pystar._io_paths import get_sample_calibration_marker_path
    from pystar._sample_artifacts import SampleArtifactValidationError
    from pystar._sample_calibration_release import (
        load_sample_calibration_release_artifacts,
    )

    if recalibrate:
        return "calibrate"
    output_root = Path(config.pipeline.output.directory)
    marker_path = get_sample_calibration_marker_path(output_root, plan.sample_id)
    if not marker_path.exists():
        return "calibrate"
    try:
        load_sample_calibration_release_artifacts(
            output_root, plan.sample_id, _required_groups(plan)
        )
    except (SampleArtifactValidationError, OSError, ValueError) as exc:
        raise ValueError(
            f"sample {plan.sample_id} has an invalid reusable calibration release: {exc}"
        ) from exc
    return "reuse"


def _required_groups(
    plan: SampleCalibrationPlan,
) -> tuple[NormalizationBoundsGroupKey, ...]:
    from pystar._sample_artifacts import NormalizationBoundsGroupKey

    return tuple(
        NormalizationBoundsGroupKey(round_id=round_id, channel_id=channel_id)
        for round_id, channel_id in plan.required_groups
    )


def _run_shard(args: argparse.Namespace) -> int:
    from pystar._sample_calibration_shards import run_sample_calibration_shard

    config, plan = _load_sample_plan(args)
    shard_id = int(args.shard_id)
    if shard_id > len(plan.shards):
        raise ValueError(
            f"shard id {shard_id} is outside 1..{len(plan.shards)} for {plan.sample_id}"
        )
    run_sample_calibration_shard(config, plan, plan.shards[shard_id - 1])
    return 0


def _run_reduce(args: argparse.Namespace) -> int:
    from pystar._sample_calibration import normalization_spec
    from pystar._sample_calibration_reducer import reduce_sample_calibration_partials

    config, plan = _load_sample_plan(args)
    normalizer = normalization_spec(config)
    if normalizer is None or normalizer.scope != "sample":
        raise ValueError("reduce requires sample-scope normalization")
    reduce_sample_calibration_partials(config, plan, normalizer)
    return 0


def _load_sample_plan(
    args: argparse.Namespace,
) -> tuple[ExperimentConfig, SampleCalibrationPlan]:
    if not Path(args.config).is_file():
        raise FileNotFoundError(args.config)
    from pystar.infrastructure import load_config

    config = load_config(args.config)
    from pystar._sample_calibration import normalization_spec
    from pystar.sample_scheduler import resolve_scheduled_tasks

    normalizer = normalization_spec(config)
    if normalizer is None or normalizer.scope != "sample":
        raise ValueError(f"{args.command} requires sample-scope normalization")
    tasks = resolve_scheduled_tasks(config, args.sample)
    return config, _sample_plan(config, args.sample, tasks, args)


def main(argv: Sequence[str] | None = None) -> int:
    parsed_argv = list(sys.argv[1:] if argv is None else argv)
    args = _build_parser().parse_args(parsed_argv)
    try:
        if args.command == "plan":
            return _run_plan(args)
        if args.command == "shard":
            return _run_shard(args)
        if args.command == "reduce":
            return _run_reduce(args)
    except (FileNotFoundError, KeyError, OSError, TypeError, ValueError) as exc:
        print(f"sample calibration job failed: {exc}", file=sys.stderr)
        return 1
    print(f"unknown command: {args.command}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
