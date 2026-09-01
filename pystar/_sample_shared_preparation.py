"""Private sample_shared preparation for the public scheduler."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ._io_image_loader import ImageLoader as _ImageLoader
from ._io_image_loader import tifffile as _tifffile
from ._io_paths import get_sample_shared_path
from ._sample_artifacts import (
    NormalizationBoundsGroup,
    NormalizationBoundsGroupKey,
    SAMPLE_SHARED_SCHEMA,
    SAMPLE_SHARED_SCHEMA_VERSION,
    SampleSharedArtifact,
    SampleSharedPosition,
    SampleSharedVolume,
    write_sample_shared_artifact,
)
from ._sample_calibration import (
    HistogramCalibrationError,
    HistogramObservation,
    NormalizationConfigurationError,
    NormalizationSpec,
    calibrate_histograms,
    histogram_for_pixels,
    normalization_spec,
    sequencing_volumes,
)
from .infrastructure import ExperimentConfig, SampleTask


ImageLoader = _ImageLoader


class SamplePreflightError(ValueError):
    """A sample cannot be safely handed to a processing worker."""

    __slots__ = ("sample_id", "reason")

    def __init__(self, sample_id: str, reason: str) -> None:
        super().__init__(sample_id, reason)
        self.sample_id = sample_id
        self.reason = reason

    def __str__(self) -> str:
        return f"Sample preflight failed for {self.sample_id}: {self.reason}"


@dataclass(frozen=True, slots=True)
class SampleSourceVolume:
    sample_id: str
    position_id: int
    round_id: int
    channel_id: int
    source_path: Path


@dataclass(frozen=True, slots=True)
class SampleSourceSet:
    sample_id: str
    volumes: tuple[SampleSourceVolume, ...]


def preflight_one_sample(
    config: ExperimentConfig,
    sample_id: str,
    tasks: tuple[SampleTask, ...],
) -> None:
    if not tasks:
        raise SamplePreflightError(sample_id, "sample has no scheduled tasks")
    try:
        normalizer = normalization_spec(config)
    except NormalizationConfigurationError as exc:
        raise SamplePreflightError("configuration", str(exc)) from exc

    if normalizer is None:
        return

    if normalizer.scope == "position":
        return
    _prepare_sample_shared_artifact(config, sample_id, tasks, normalizer)


def _prepare_sample_shared_artifact(
    config: ExperimentConfig,
    sample_id: str,
    tasks: tuple[SampleTask, ...],
    normalizer: NormalizationSpec,
) -> None:
    try:
        sources = _resolve_sample_sources(config, sample_id, tasks)
        observations = _read_histogram_observations(config, sources)
        bounds = calibrate_histograms(
            observations, normalizer.min_percentile, normalizer.max_percentile
        )
        artifact = _shared_artifact_from_sources(sources, bounds.groups)
    except SamplePreflightError:
        raise
    except (FileNotFoundError, ValueError, HistogramCalibrationError) as exc:
        raise SamplePreflightError(sample_id, str(exc)) from exc
    write_sample_shared_artifact(
        get_sample_shared_path(Path(config.pipeline.output.directory), sample_id),
        artifact,
    )


def _resolve_sample_sources(
    config: ExperimentConfig,
    sample_id: str,
    tasks: tuple[SampleTask, ...],
) -> SampleSourceSet:
    loader = ImageLoader(config)
    return SampleSourceSet(
        sample_id=sample_id,
        volumes=tuple(
            SampleSourceVolume(
                sample_id=task.sample_id,
                position_id=int(task.position_id),
                round_id=int(round_id),
                channel_id=int(channel_id),
                source_path=loader._get_path(
                    int(task.position_id), int(round_id), int(channel_id)
                ).resolve(),
            )
            for task in tasks
            for round_id, channel_id in sequencing_volumes(config)
        ),
    )


def _read_histogram_observations(
    config: ExperimentConfig,
    sources: SampleSourceSet,
) -> tuple[HistogramObservation, ...]:
    observations: list[HistogramObservation] = []
    for volume in sources.volumes:
        pixels = _tifffile.imread(volume.source_path)
        if pixels.size <= 0:
            raise SamplePreflightError(
                sources.sample_id,
                _volume_error_context(volume) + ": raw image must not be empty",
            )
        try:
            dtype, histogram, pixel_count = histogram_for_pixels(pixels)
        except HistogramCalibrationError as exc:
            raise SamplePreflightError(
                sources.sample_id, _volume_error_context(volume) + f": {exc.reason}"
            ) from exc
        observations.append(
            HistogramObservation(
                key=NormalizationBoundsGroupKey(
                    round_id=volume.round_id, channel_id=volume.channel_id
                ),
                dtype=dtype,
                histogram=histogram,
                pixel_count=pixel_count,
            )
        )
    _validate_source_coverage(config, sources)
    return tuple(observations)


def _shared_artifact_from_sources(
    sources: SampleSourceSet,
    groups: tuple[NormalizationBoundsGroup, ...],
) -> SampleSharedArtifact:
    group_by_key: dict[tuple[int, int], NormalizationBoundsGroup] = {
        (int(group.key.round_id), int(group.key.channel_id)): group for group in groups
    }
    positions: list[SampleSharedPosition] = []
    for position_id in tuple(
        dict.fromkeys(volume.position_id for volume in sources.volumes)
    ):
        volumes = tuple(
            volume for volume in sources.volumes if volume.position_id == position_id
        )
        positions.append(
            SampleSharedPosition(
                position_id=position_id,
                volumes=tuple(
                    _shared_volume(volume, group_by_key) for volume in volumes
                ),
            )
        )
    return SampleSharedArtifact(
        schema_name=SAMPLE_SHARED_SCHEMA,
        schema_version=SAMPLE_SHARED_SCHEMA_VERSION,
        sample_id=sources.sample_id,
        positions=tuple(positions),
    )


def _shared_volume(
    volume: SampleSourceVolume,
    group_by_key: dict[tuple[int, int], NormalizationBoundsGroup],
) -> SampleSharedVolume:
    group = group_by_key[(volume.round_id, volume.channel_id)]
    return SampleSharedVolume(
        round_id=volume.round_id,
        channel_id=volume.channel_id,
        source_path=volume.source_path,
        dtype=group.dtype,
        lower=float(group.lower),
        upper=float(group.upper),
    )


def _validate_source_coverage(
    config: ExperimentConfig, sources: SampleSourceSet
) -> None:
    expected_positions = tuple(
        int(task.position_id)
        for task in config.dataset.tasks_for_sample(sources.sample_id)
    )
    expected_groups = sequencing_volumes(config)
    expected = tuple(
        (position_id, round_id, channel_id)
        for position_id in expected_positions
        for round_id, channel_id in expected_groups
    )
    observed = tuple(
        (volume.position_id, volume.round_id, volume.channel_id)
        for volume in sources.volumes
    )
    if observed != expected:
        raise SamplePreflightError(
            sources.sample_id, "sample source coverage does not match"
        )


def _volume_error_context(volume: SampleSourceVolume) -> str:
    return (
        f"position {volume.position_id} round {volume.round_id} "
        f"channel {volume.channel_id}"
    )
