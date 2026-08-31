from __future__ import annotations

from pathlib import Path
import shutil

import numpy as np

from ._io_paths import get_sample_calibration_invocation_dir, get_sample_shared_path
from ._sample_artifacts import (
    NormalizationBoundsGroup,
    SAMPLE_SHARED_SCHEMA,
    SAMPLE_SHARED_SCHEMA_VERSION,
    SampleSharedArtifact,
    SampleSharedPosition,
    SampleSharedVolume,
    write_sample_shared_artifact,
)
from ._sample_calibration import (
    HistogramObservation,
    NormalizationSpec,
    calibrate_histograms,
)
from ._sample_calibration_partials import (
    load_sample_calibration_partial,
)
from ._sample_calibration_plan import (
    SampleCalibrationPartial,
    SampleCalibrationPartialExpectation,
    SampleCalibrationPathRecord,
    SampleCalibrationPlan,
)
from .infrastructure import ExperimentConfig


def reduce_sample_calibration_partials(
    config: ExperimentConfig,
    plan: SampleCalibrationPlan,
    normalizer: NormalizationSpec,
) -> SampleSharedArtifact:
    output_root = Path(config.pipeline.output.directory)
    workspace = get_sample_calibration_invocation_dir(
        output_root, plan.sample_id, plan.invocation_id
    )
    try:
        partials = tuple(
            _load_expected_partial(output_root, plan, shard_id)
            for shard_id in range(1, len(plan.shards) + 1)
        )
        bounds = calibrate_histograms(
            _observations_from_partials(partials),
            _normalizer_min_percentile(normalizer),
            _normalizer_max_percentile(normalizer),
        )
        artifact = _shared_artifact_from_partials(plan, partials, bounds.groups)
        write_sample_shared_artifact(
            get_sample_shared_path(output_root, plan.sample_id), artifact
        )
        return artifact
    finally:
        _remove_invocation_workspace(workspace)


def _load_expected_partial(
    output_root: Path, plan: SampleCalibrationPlan, shard_id: int
) -> SampleCalibrationPartial:
    shard = plan.shards[shard_id - 1]
    expectation = SampleCalibrationPartialExpectation(
        invocation_id=plan.invocation_id,
        sample_id=plan.sample_id,
        shard_id=shard.shard_id,
        position_ids=shard.position_ids,
        groups=plan.required_groups,
    )
    return load_sample_calibration_partial(
        plan.partial_path(output_root, shard), expectation
    )


def _normalizer_min_percentile(normalizer: NormalizationSpec) -> float:
    value = getattr(normalizer, "min_percentile", None)
    if value is None:
        value = normalizer.params["min_percentile"]
    return float(value)


def _normalizer_max_percentile(normalizer: NormalizationSpec) -> float:
    value = getattr(normalizer, "max_percentile", None)
    if value is None:
        value = normalizer.params["max_percentile"]
    return float(value)


def _observations_from_partials(
    partials: tuple[SampleCalibrationPartial, ...],
) -> tuple[HistogramObservation, ...]:
    return tuple(
        HistogramObservation(
            key=group.key,
            dtype=group.dtype,
            histogram=group.histogram.astype(np.int64, copy=False),
            pixel_count=int(group.histogram.sum()),
        )
        for partial in partials
        for group in partial.groups
    )


def _shared_artifact_from_partials(
    plan: SampleCalibrationPlan,
    partials: tuple[SampleCalibrationPartial, ...],
    groups: tuple[NormalizationBoundsGroup, ...],
) -> SampleSharedArtifact:
    bounds_by_key = {
        (int(group.key.round_id), int(group.key.channel_id)): group for group in groups
    }
    paths_by_key = {
        (record.position_id, record.round_id, record.channel_id): record
        for partial in partials
        for record in partial.paths
    }
    positions: list[SampleSharedPosition] = []
    for position_id in tuple(
        dict.fromkeys(int(task.position_id) for task in plan.tasks)
    ):
        positions.append(
            SampleSharedPosition(
                position_id=position_id,
                volumes=tuple(
                    _shared_volume(
                        paths_by_key[(position_id, round_id, channel_id)], bounds_by_key
                    )
                    for round_id, channel_id in plan.required_groups
                ),
            )
        )
    return SampleSharedArtifact(
        schema_name=SAMPLE_SHARED_SCHEMA,
        schema_version=SAMPLE_SHARED_SCHEMA_VERSION,
        sample_id=plan.sample_id,
        positions=tuple(positions),
    )


def _shared_volume(
    record: SampleCalibrationPathRecord,
    bounds_by_key: dict[tuple[int, int], NormalizationBoundsGroup],
) -> SampleSharedVolume:
    group = bounds_by_key[(record.round_id, record.channel_id)]
    return SampleSharedVolume(
        round_id=record.round_id,
        channel_id=record.channel_id,
        source_path=Path(record.source_path),
        dtype=group.dtype,
        lower=float(group.lower),
        upper=float(group.upper),
    )


def _remove_invocation_workspace(workspace: Path) -> None:
    if workspace.is_symlink():
        workspace.unlink()
        return
    if workspace.exists():
        shutil.rmtree(workspace)
