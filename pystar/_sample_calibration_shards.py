from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tifffile

from ._io_image_loader import ImageLoader
from ._sample_artifacts import NormalizationBoundsGroupKey
from ._sample_calibration import HistogramObservation, histogram_for_pixels
from ._sample_calibration_partials import (
    SAMPLE_CALIBRATION_PARTIAL_SCHEMA,
    SAMPLE_CALIBRATION_PARTIAL_SCHEMA_VERSION,
    SampleCalibrationPartial,
    SampleCalibrationPartialGroup,
    SampleCalibrationPartialVolume,
    write_sample_calibration_partial,
)
from ._sample_calibration_plan import SampleCalibrationPlan, SampleCalibrationShard
from .infrastructure import ExperimentConfig, SampleTask


@dataclass(frozen=True, slots=True)
class SampleCalibrationShardError(ValueError):
    sample_id: str
    shard_id: int
    reason: str

    def __str__(self) -> str:
        return (
            f"Sample calibration shard {self.shard_id} failed for "
            f"{self.sample_id}: {self.reason}"
        )


def run_sample_calibration_shard(
    config: ExperimentConfig,
    plan: SampleCalibrationPlan,
    shard: SampleCalibrationShard,
) -> SampleCalibrationPartial:
    output_root = Path(config.pipeline.output.directory)
    path = plan.partial_path(output_root, shard)
    loader = ImageLoader(config)
    volumes: list[SampleCalibrationPartialVolume] = []
    observations: list[HistogramObservation] = []
    failures: list[str] = []
    for task in _tasks_for_shard(plan, shard):
        for round_id, channel_id in plan.required_groups:
            _record_shard_volume(
                loader,
                task,
                round_id,
                channel_id,
                volumes,
                observations,
                failures,
            )
    try:
        partial = _build_partial(plan, shard, volumes, observations, failures)
    except ValueError as exc:
        partial = SampleCalibrationPartial(
            schema_name=SAMPLE_CALIBRATION_PARTIAL_SCHEMA,
            schema_version=SAMPLE_CALIBRATION_PARTIAL_SCHEMA_VERSION,
            run_id=plan.run_id,
            sample_id=plan.sample_id,
            shard_id=shard.shard_id,
            position_ids=shard.position_ids,
            status="failed",
            error=str(exc),
            volumes=tuple(volumes),
            groups=(),
        )
    write_sample_calibration_partial(path, partial)
    if partial.status == "failed":
        raise SampleCalibrationShardError(plan.sample_id, shard.shard_id, partial.error)
    return partial


def _tasks_for_shard(
    plan: SampleCalibrationPlan, shard: SampleCalibrationShard
) -> tuple[SampleTask, ...]:
    selected = set(shard.position_ids)
    return tuple(task for task in plan.tasks if int(task.position_id) in selected)


def _record_shard_volume(
    loader: ImageLoader,
    task: SampleTask,
    round_id: int,
    channel_id: int,
    volumes: list[SampleCalibrationPartialVolume],
    observations: list[HistogramObservation],
    failures: list[str],
) -> None:
    try:
        source_path = loader._get_path(task.fov_id, round_id, channel_id)
    except FileNotFoundError as exc:
        _append_failed_volume(
            task, round_id, channel_id, "missing", "", 0, str(exc), volumes, failures
        )
        return
    except ValueError as exc:
        _append_failed_volume(
            task, round_id, channel_id, "ambiguous", "", 0, str(exc), volumes, failures
        )
        return
    except (IndexError, KeyError, TypeError) as exc:
        _append_failed_volume(
            task,
            round_id,
            channel_id,
            "invalid_pattern",
            "",
            0,
            str(exc),
            volumes,
            failures,
        )
        return

    try:
        pixels = np.asarray(tifffile.imread(source_path))
        dtype, histogram, pixel_count = histogram_for_pixels(pixels)
    except ValueError as exc:
        dtype_text = str(pixels.dtype) if "pixels" in locals() else ""
        count = int(pixels.size) if "pixels" in locals() else 0
        status = "unsupported_dtype" if count else "unreadable"
        _append_failed_volume(
            task,
            round_id,
            channel_id,
            status,
            dtype_text,
            count,
            str(exc),
            volumes,
            failures,
            source_path,
        )
        return
    except (OSError, tifffile.TiffFileError) as exc:
        _append_failed_volume(
            task,
            round_id,
            channel_id,
            "unreadable",
            "",
            0,
            str(exc),
            volumes,
            failures,
            source_path,
        )
        return

    volumes.append(
        SampleCalibrationPartialVolume(
            sample_id=task.sample_id,
            position_id=task.position_id,
            round_id=round_id,
            channel_id=channel_id,
            source_path=str(source_path),
            status="readable",
            dtype=dtype,
            pixel_count=pixel_count,
            error="",
        )
    )
    observations.append(
        HistogramObservation(
            key=NormalizationBoundsGroupKey(round_id=round_id, channel_id=channel_id),
            dtype=dtype,
            histogram=histogram,
            pixel_count=pixel_count,
        )
    )


def _append_failed_volume(
    task: SampleTask,
    round_id: int,
    channel_id: int,
    status: str,
    dtype: str,
    pixel_count: int,
    error: str,
    volumes: list[SampleCalibrationPartialVolume],
    failures: list[str],
    source_path: Path | str = "",
) -> None:
    volumes.append(
        SampleCalibrationPartialVolume(
            sample_id=task.sample_id,
            position_id=task.position_id,
            round_id=round_id,
            channel_id=channel_id,
            source_path=str(source_path),
            status=status,
            dtype=dtype,
            pixel_count=pixel_count,
            error=error,
        )
    )
    failures.append(error)


def _build_partial(
    plan: SampleCalibrationPlan,
    shard: SampleCalibrationShard,
    volumes: list[SampleCalibrationPartialVolume],
    observations: list[HistogramObservation],
    failures: list[str],
) -> SampleCalibrationPartial:
    if failures:
        return SampleCalibrationPartial(
            schema_name=SAMPLE_CALIBRATION_PARTIAL_SCHEMA,
            schema_version=SAMPLE_CALIBRATION_PARTIAL_SCHEMA_VERSION,
            run_id=plan.run_id,
            sample_id=plan.sample_id,
            shard_id=shard.shard_id,
            position_ids=shard.position_ids,
            status="failed",
            error=failures[0],
            volumes=tuple(volumes),
            groups=(),
        )
    return SampleCalibrationPartial(
        schema_name=SAMPLE_CALIBRATION_PARTIAL_SCHEMA,
        schema_version=SAMPLE_CALIBRATION_PARTIAL_SCHEMA_VERSION,
        run_id=plan.run_id,
        sample_id=plan.sample_id,
        shard_id=shard.shard_id,
        position_ids=shard.position_ids,
        status="complete",
        error="",
        volumes=tuple(volumes),
        groups=_partial_groups(tuple(observations)),
    )


def _partial_groups(
    observations: tuple[HistogramObservation, ...],
) -> tuple[SampleCalibrationPartialGroup, ...]:
    pooled: dict[tuple[int, int], tuple[str, np.ndarray, int]] = {}
    for observation in observations:
        key = (observation.key.round_id, observation.key.channel_id)
        existing = pooled.get(key)
        if existing is None:
            pooled[key] = (
                observation.dtype,
                observation.histogram.copy(),
                observation.pixel_count,
            )
            continue
        dtype, histogram, pixel_count = existing
        if dtype != observation.dtype:
            raise ValueError(f"mixed dtype in group (round={key[0]}, channel={key[1]})")
        histogram += observation.histogram
        pooled[key] = (dtype, histogram, pixel_count + observation.pixel_count)
    return tuple(
        SampleCalibrationPartialGroup(
            key=NormalizationBoundsGroupKey(round_id=round_id, channel_id=channel_id),
            dtype=dtype,
            bins=tuple(int(value) for value in histogram.tolist()),
            pixel_count=pixel_count,
        )
        for (round_id, channel_id), (dtype, histogram, pixel_count) in pooled.items()
    )
