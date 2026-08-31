from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ._io_paths import get_sample_calibration_partial_path
from ._sample_artifacts import NormalizationBoundsGroupKey
from ._sample_calibration import HistogramDtype, sequencing_volumes
from .infrastructure import ExperimentConfig, SampleTask


@dataclass(frozen=True, slots=True)
class SampleCalibrationShard:
    shard_id: int
    position_ids: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class SampleCalibrationPathRecord:
    position_id: int
    round_id: int
    channel_id: int
    source_path: str


@dataclass(frozen=True, slots=True)
class SampleCalibrationPartialGroup:
    key: NormalizationBoundsGroupKey
    dtype: HistogramDtype
    histogram: np.ndarray


@dataclass(frozen=True, slots=True)
class SampleCalibrationPartial:
    invocation_id: str
    sample_id: str
    shard_id: int
    position_ids: tuple[int, ...]
    groups: tuple[SampleCalibrationPartialGroup, ...]
    paths: tuple[SampleCalibrationPathRecord, ...]


@dataclass(frozen=True, slots=True)
class SampleCalibrationPartialExpectation:
    invocation_id: str
    sample_id: str
    shard_id: int
    position_ids: tuple[int, ...]
    groups: tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class SampleCalibrationPlan:
    sample_id: str
    invocation_id: str
    tasks: tuple[SampleTask, ...]
    shards: tuple[SampleCalibrationShard, ...]
    required_groups: tuple[tuple[int, int], ...]

    def partial_path(self, output_root: Path, shard: SampleCalibrationShard) -> Path:
        return get_sample_calibration_partial_path(
            output_root, self.sample_id, self.invocation_id, shard.shard_id
        )


def build_sample_calibration_plan(
    config: ExperimentConfig,
    *,
    sample_id: str,
    tasks: tuple[SampleTask, ...],
    invocation_id: str,
    positions_per_shard: int,
) -> SampleCalibrationPlan:
    if positions_per_shard <= 0:
        raise ValueError("positions_per_shard must be positive")
    if not tasks:
        raise ValueError("sample calibration plan requires tasks")
    if any(task.sample_id != sample_id for task in tasks):
        raise ValueError("sample calibration plan tasks must belong to one sample")
    required_groups = sequencing_volumes(config)
    if not required_groups:
        raise ValueError("sample calibration plan requires sequencing groups")

    ordered_positions = tuple(sorted({int(task.position_id) for task in tasks}))
    shards = tuple(
        SampleCalibrationShard(
            shard_id=index + 1,
            position_ids=ordered_positions[start : start + positions_per_shard],
        )
        for index, start in enumerate(
            range(0, len(ordered_positions), positions_per_shard)
        )
    )
    return SampleCalibrationPlan(
        sample_id=sample_id,
        invocation_id=invocation_id,
        tasks=tuple(tasks),
        shards=shards,
        required_groups=required_groups,
    )
