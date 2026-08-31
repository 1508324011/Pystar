from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import BinaryIO

import numpy as np
import tifffile

from ._io_image_loader import ImageLoader
from ._sample_artifacts import NormalizationBoundsGroupKey
from ._sample_calibration import (
    HistogramCalibrationError,
    HistogramDtype,
    HistogramObservation,
    histogram_for_pixels,
)
from ._sample_calibration_partials import (
    SAMPLE_CALIBRATION_DTYPE_CODES,
    SAMPLE_CALIBRATION_PARTIAL_SCHEMA_VERSION,
)
from ._sample_calibration_plan import (
    SampleCalibrationPartial,
    SampleCalibrationPartialGroup,
    SampleCalibrationPathRecord,
    SampleCalibrationPlan,
    SampleCalibrationShard,
)
from .infrastructure import ExperimentConfig, SampleTask


SequencingGroup = tuple[int, int]


@dataclass(frozen=True, slots=True)
class SampleCalibrationShardError(ValueError):
    sample_id: str
    shard_id: int
    position_id: int
    round_id: int
    channel_id: int
    reason: str

    def __str__(self) -> str:
        return (
            f"Sample calibration shard {self.shard_id} failed for {self.sample_id} "
            f"at position {self.position_id} round {self.round_id} "
            f"channel {self.channel_id}: {self.reason}"
        )


@dataclass(frozen=True, slots=True)
class ShardReadContext:
    loader: ImageLoader
    plan: SampleCalibrationPlan
    shard: SampleCalibrationShard


def run_sample_calibration_shard(
    config: ExperimentConfig,
    plan: SampleCalibrationPlan,
    shard: SampleCalibrationShard,
) -> SampleCalibrationPartial:
    output_root = Path(config.pipeline.output.directory)
    partial_path = plan.partial_path(output_root, shard)
    partial_path.unlink(missing_ok=True)
    context = ShardReadContext(ImageLoader(config), plan, shard)
    observations: list[HistogramObservation] = []
    path_records: list[SampleCalibrationPathRecord] = []
    group_dtypes: dict[SequencingGroup, HistogramDtype] = {}
    for task in _tasks_for_shard(plan, shard):
        for group in plan.required_groups:
            observation, path_record = _read_required_volume(context, task, group)
            existing_dtype = group_dtypes.get(group)
            if existing_dtype is None:
                group_dtypes[group] = observation.dtype
            elif existing_dtype != observation.dtype:
                raise _shard_error(
                    context,
                    task,
                    group,
                    f"mixed dtype in group (round={group[0]}, channel={group[1]})",
                )
            observations.append(observation)
            path_records.append(path_record)
    partial = SampleCalibrationPartial(
        invocation_id=plan.invocation_id,
        sample_id=plan.sample_id,
        shard_id=shard.shard_id,
        position_ids=shard.position_ids,
        groups=_partial_groups(plan.required_groups, tuple(observations)),
        paths=tuple(path_records),
    )
    _write_sample_calibration_partial(partial_path, partial)
    return partial


def _tasks_for_shard(
    plan: SampleCalibrationPlan, shard: SampleCalibrationShard
) -> tuple[SampleTask, ...]:
    tasks_by_position = {int(task.position_id): task for task in plan.tasks}
    return tuple(tasks_by_position[position_id] for position_id in shard.position_ids)


def _read_required_volume(
    context: ShardReadContext, task: SampleTask, group: SequencingGroup
) -> tuple[HistogramObservation, SampleCalibrationPathRecord]:
    round_id, channel_id = group
    try:
        source_path = context.loader._get_path(task.fov_id, round_id, channel_id)
    except FileNotFoundError as exc:
        raise _shard_error(context, task, group, str(exc)) from exc
    except ValueError as exc:
        raise _shard_error(context, task, group, str(exc)) from exc
    except (IndexError, KeyError, TypeError) as exc:
        raise _shard_error(context, task, group, str(exc)) from exc

    try:
        if source_path.stat().st_size == 0:
            raise _shard_error(context, task, group, "raw TIFF file is empty")
    except OSError as exc:
        raise _shard_error(context, task, group, str(exc)) from exc

    try:
        pixels = np.asarray(tifffile.imread(source_path))
        dtype, histogram, pixel_count = histogram_for_pixels(pixels)
    except HistogramCalibrationError as exc:
        raise _shard_error(context, task, group, exc.reason) from exc
    except (OSError, tifffile.TiffFileError) as exc:
        raise _shard_error(context, task, group, str(exc)) from exc
    return (
        HistogramObservation(
            key=NormalizationBoundsGroupKey(round_id=round_id, channel_id=channel_id),
            dtype=dtype,
            histogram=histogram,
            pixel_count=pixel_count,
        ),
        SampleCalibrationPathRecord(
            position_id=int(task.position_id),
            round_id=round_id,
            channel_id=channel_id,
            source_path=str(source_path.resolve()),
        ),
    )


def _shard_error(
    context: ShardReadContext,
    task: SampleTask,
    group: SequencingGroup,
    reason: str,
) -> SampleCalibrationShardError:
    round_id, channel_id = group
    return SampleCalibrationShardError(
        context.plan.sample_id,
        context.shard.shard_id,
        int(task.position_id),
        round_id,
        channel_id,
        reason,
    )


def _partial_groups(
    required_groups: tuple[SequencingGroup, ...],
    observations: tuple[HistogramObservation, ...],
) -> tuple[SampleCalibrationPartialGroup, ...]:
    pooled: dict[SequencingGroup, tuple[HistogramDtype, np.ndarray]] = {}
    for observation in observations:
        key = (observation.key.round_id, observation.key.channel_id)
        existing = pooled.get(key)
        if existing is None:
            pooled[key] = (
                observation.dtype,
                observation.histogram.astype(np.int64, copy=True),
            )
            continue
        dtype, histogram = existing
        if dtype != observation.dtype:
            raise ValueError(f"mixed dtype in group (round={key[0]}, channel={key[1]})")
        histogram += observation.histogram
    return tuple(
        SampleCalibrationPartialGroup(
            key=NormalizationBoundsGroupKey(round_id=round_id, channel_id=channel_id),
            dtype=pooled[(round_id, channel_id)][0],
            histogram=pooled[(round_id, channel_id)][1],
        )
        for round_id, channel_id in required_groups
    )


def _write_sample_calibration_partial(
    path: Path, partial: SampleCalibrationPartial
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    owned_temporary_path: Path | None = None
    try:
        with NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            owned_temporary_path = Path(stream.name)
            _write_npz_payload(stream, partial)
            stream.flush()
            os.fsync(stream.fileno())
        owned_temporary_path.replace(path)
        owned_temporary_path = None
    finally:
        if owned_temporary_path is not None:
            owned_temporary_path.unlink(missing_ok=True)


def _write_npz_payload(stream: BinaryIO, partial: SampleCalibrationPartial) -> None:
    histograms = tuple(
        group.histogram.astype(np.int64, copy=False) for group in partial.groups
    )
    np.savez_compressed(
        stream,
        schema_version=np.asarray(
            SAMPLE_CALIBRATION_PARTIAL_SCHEMA_VERSION, dtype=np.int16
        ),
        invocation_id=np.asarray(partial.invocation_id),
        sample_id=np.asarray(partial.sample_id),
        shard_id=np.asarray(partial.shard_id, dtype=np.int32),
        position_ids=np.asarray(partial.position_ids, dtype=np.int32),
        group_round_ids=np.asarray(
            [group.key.round_id for group in partial.groups], dtype=np.int32
        ),
        group_channel_ids=np.asarray(
            [group.key.channel_id for group in partial.groups], dtype=np.int32
        ),
        group_dtype_codes=np.asarray(
            [SAMPLE_CALIBRATION_DTYPE_CODES[group.dtype] for group in partial.groups],
            dtype=np.uint8,
        ),
        histogram_offsets=np.asarray(
            [0, *np.cumsum([histogram.size for histogram in histograms])],
            dtype=np.int64,
        ),
        histogram_bins=np.concatenate(histograms).astype(np.int64, copy=False),
        path_position_ids=np.asarray(
            [record.position_id for record in partial.paths], dtype=np.int32
        ),
        path_round_ids=np.asarray(
            [record.round_id for record in partial.paths], dtype=np.int32
        ),
        path_channel_ids=np.asarray(
            [record.channel_id for record in partial.paths], dtype=np.int32
        ),
        source_paths=np.asarray(
            [record.source_path for record in partial.paths], dtype=np.str_
        ),
    )
