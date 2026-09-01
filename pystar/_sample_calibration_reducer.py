from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ._sample_calibration import (
    HistogramObservation,
    NormalizationSpec,
    SampleManifest,
    SampleManifestVolume,
    calibrate_histograms,
)
from ._sample_calibration_partials import (
    SampleCalibrationPartial,
    SampleCalibrationPartialVolume,
    load_sample_calibration_partial,
)
from ._sample_calibration_plan import SampleCalibrationPlan
from ._sample_calibration_publication import (
    SampleCalibrationRelease,
    publish_sample_calibration_release,
)


@dataclass(frozen=True, slots=True)
class SampleCalibrationPartialDirectoryError(ValueError):
    partial_dir: Path

    def __str__(self) -> str:
        return f"sample calibration partial directory is invalid: {self.partial_dir}"


@dataclass(frozen=True, slots=True)
class UnexpectedSampleCalibrationPartialEntryError(ValueError):
    partial_dir: Path
    entry_names: tuple[str, ...]

    def __str__(self) -> str:
        return (
            "unexpected sample calibration partial artifacts in "
            f"{self.partial_dir}: {', '.join(self.entry_names)}"
        )


@dataclass(frozen=True, slots=True)
class ExpectedSampleCalibrationPartialEntryError(ValueError):
    path: Path

    def __str__(self) -> str:
        return f"sample calibration partial is not a regular file: {self.path}"


def reduce_sample_calibration_partials(
    config,
    plan: SampleCalibrationPlan,
    normalizer: NormalizationSpec,
) -> SampleCalibrationRelease:
    output_root = Path(config.pipeline.output.directory)
    _reject_unexpected_partial_artifacts(output_root, plan)
    partials = tuple(
        _load_expected_partial(output_root, plan, shard_id)
        for shard_id in range(1, len(plan.shards) + 1)
    )
    volumes = _ordered_volumes(plan, partials)
    manifest = _manifest_from_volumes(plan, volumes)
    bounds = calibrate_histograms(
        _observations_from_partials(partials),
        _normalizer_min_percentile(normalizer),
        _normalizer_max_percentile(normalizer),
    )
    return publish_sample_calibration_release(
        output_root, plan, manifest, bounds, tuple(volumes)
    )


def _reject_unexpected_partial_artifacts(
    output_root: Path, plan: SampleCalibrationPlan
) -> None:
    expected_paths = tuple(
        plan.partial_path(output_root, shard) for shard in plan.shards
    )
    expected_set = frozenset(expected_paths)
    partial_dir = expected_paths[0].parent
    if partial_dir.is_symlink() or not partial_dir.is_dir():
        raise SampleCalibrationPartialDirectoryError(partial_dir=partial_dir)
    direct_entries = tuple(partial_dir.iterdir())
    unexpected_names = tuple(
        path.name
        for path in sorted(direct_entries, key=lambda entry: entry.name)
        if path not in expected_set
    )
    if unexpected_names:
        raise UnexpectedSampleCalibrationPartialEntryError(
            partial_dir=partial_dir, entry_names=unexpected_names
        )
    for path in expected_paths:
        if path.is_symlink() or not path.is_file():
            raise ExpectedSampleCalibrationPartialEntryError(path=path)


def _load_expected_partial(
    output_root: Path, plan: SampleCalibrationPlan, shard_id: int
) -> SampleCalibrationPartial:
    shard = plan.shards[shard_id - 1]
    partial = load_sample_calibration_partial(plan.partial_path(output_root, shard))
    if partial.run_id != plan.run_id or partial.sample_id != plan.sample_id:
        raise ValueError("sample calibration partial does not match plan")
    if partial.shard_id != shard.shard_id:
        raise ValueError("sample calibration partial shard_id does not match plan")
    if partial.position_ids != shard.position_ids:
        raise ValueError("sample calibration partial positions do not match plan")
    if partial.status != "complete":
        raise ValueError("sample calibration partial is not complete")
    group_keys = tuple(
        (group.key.round_id, group.key.channel_id) for group in partial.groups
    )
    if group_keys != plan.required_groups:
        raise ValueError("sample calibration partial groups do not match plan")
    return partial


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


def _ordered_volumes(
    plan: SampleCalibrationPlan,
    partials: tuple[SampleCalibrationPartial, ...],
) -> tuple[SampleCalibrationPartialVolume, ...]:
    by_key = {
        (volume.position_id, volume.round_id, volume.channel_id): volume
        for partial in partials
        for volume in partial.volumes
    }
    ordered: list[SampleCalibrationPartialVolume] = []
    for task in plan.tasks:
        for round_id, channel_id in plan.required_groups:
            key = (task.position_id, round_id, channel_id)
            try:
                volume = by_key[key]
            except KeyError as exc:
                raise ValueError(
                    "sample calibration partial volumes are incomplete"
                ) from exc
            if volume.status != "readable":
                raise ValueError(
                    "sample calibration partial contains unreadable volume"
                )
            ordered.append(volume)
    if len(ordered) != len(by_key):
        raise ValueError(
            "sample calibration partial volumes contain unexpected entries"
        )
    return tuple(ordered)


def _manifest_from_volumes(
    plan: SampleCalibrationPlan,
    volumes: tuple[SampleCalibrationPartialVolume, ...],
) -> SampleManifest:
    return SampleManifest(
        schema_name="pystar.sample_manifest",
        schema_version=1,
        sample_id=plan.sample_id,
        volumes=tuple(
            SampleManifestVolume(
                sample_id=volume.sample_id,
                position_id=volume.position_id,
                round_id=volume.round_id,
                channel_id=volume.channel_id,
                source_path=volume.source_path,
            )
            for volume in volumes
        ),
    )


def _observations_from_partials(
    partials: tuple[SampleCalibrationPartial, ...],
) -> tuple[HistogramObservation, ...]:
    return tuple(
        HistogramObservation(
            key=group.key,
            dtype=group.dtype,
            histogram=np.asarray(group.bins, dtype=np.int64),
            pixel_count=group.pixel_count,
        )
        for partial in partials
        for group in partial.groups
    )
