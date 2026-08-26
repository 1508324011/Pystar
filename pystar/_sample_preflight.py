"""Private one-sample preflight assembly for the public scheduler."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal, TypeAlias
from uuid import uuid4

from pydantic import ValidationError

from ._io_image_loader import ImageLoader as _ImageLoader
from ._io_paths import (
    get_sample_calibration_marker_path,
    get_sample_input_qc_path,
)
from ._sample_artifacts import (
    NormalizationBounds,
    NormalizationBoundsGroupKey,
    SampleArtifactValidationError,
    SampleInputQcTable,
    write_sample_input_qc_tsv,
)
from ._sample_calibration import (
    HistogramCalibrationError,
    NormalizationConfigurationError,
    NormalizationSpec,
    SampleManifest,
    SampleManifestDeferredPath,
    SampleManifestVolume,
    normalization_spec,
    sequencing_volumes,
)
from ._sample_calibration_partials import load_sample_calibration_partial
from ._sample_calibration_plan import (
    SampleCalibrationPlan,
    build_sample_calibration_plan,
)
from ._sample_calibration_reducer import reduce_sample_calibration_partials
from ._sample_calibration_release import load_sample_calibration_release_artifacts
from ._sample_calibration_shards import (
    SampleCalibrationShardError,
    run_sample_calibration_shard,
)
from ._sample_preflight_artifacts import (
    remove_sample_artifacts,
    replace_with_position_manifest,
)
from ._sample_input_preflight import QC_COLUMNS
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
class SamplePreflightResult:
    """Persisted artifacts and resolved inputs for one declared sample."""

    sample_id: str
    tasks: tuple[SampleTask, ...]
    manifest_path: Path | None
    qc_path: Path | None
    bounds_path: Path | None
    manifest: SampleManifest | None
    bounds: NormalizationBounds | None


@dataclass(frozen=True, slots=True)
class PreflightResult:
    """Ordered preflight results for the whole configuration or one sample."""

    samples: tuple[SamplePreflightResult, ...]

    @property
    def tasks(self) -> tuple[SampleTask, ...]:
        """Return the selected tasks in their deterministic execution order."""
        return tuple(task for sample in self.samples for task in sample.tasks)


@dataclass(frozen=True, slots=True)
class NoNormalizerPreparation:
    kind: Literal["none"]

    def run(
        self,
        config: ExperimentConfig,
        sample_id: str,
        tasks: tuple[SampleTask, ...],
        recalibrate: bool,
    ) -> SamplePreflightResult:
        return _preflight_no_normalizer(config, sample_id, tasks)


@dataclass(frozen=True, slots=True)
class PositionPreparation:
    kind: Literal["position"]
    normalizer: NormalizationSpec

    def run(
        self,
        config: ExperimentConfig,
        sample_id: str,
        tasks: tuple[SampleTask, ...],
        recalibrate: bool,
    ) -> SamplePreflightResult:
        return _preflight_position_manifest(config, sample_id, tasks)


@dataclass(frozen=True, slots=True)
class SampleCalibrationPreparation:
    kind: Literal["sample"]
    normalizer: NormalizationSpec

    def run(
        self,
        config: ExperimentConfig,
        sample_id: str,
        tasks: tuple[SampleTask, ...],
        recalibrate: bool,
    ) -> SamplePreflightResult:
        return _preflight_sample_calibration(
            config, sample_id, tasks, self.normalizer, recalibrate
        )


SamplePreparationMode: TypeAlias = (
    NoNormalizerPreparation | PositionPreparation | SampleCalibrationPreparation
)
_PreparationFactory: TypeAlias = Callable[[NormalizationSpec], SamplePreparationMode]


def _position_preparation(normalizer: NormalizationSpec) -> SamplePreparationMode:
    return PositionPreparation(kind="position", normalizer=normalizer)


def _sample_preparation(normalizer: NormalizationSpec) -> SamplePreparationMode:
    return SampleCalibrationPreparation(kind="sample", normalizer=normalizer)


_NORMALIZED_PREPARATION_BY_SCOPE: dict[str, _PreparationFactory] = {
    "position": _position_preparation,
    "sample": _sample_preparation,
}


def load_sample_manifest(path: Path) -> SampleManifest:
    """Load and structurally validate a worker-facing sample manifest."""
    try:
        return SampleManifest.model_validate_json(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, ValidationError) as exc:
        raise SamplePreflightError(path.stem, str(exc)) from exc


def preflight_one_sample(
    config: ExperimentConfig,
    sample_id: str,
    tasks: tuple[SampleTask, ...],
    recalibrate: bool,
) -> SamplePreflightResult:
    if not tasks:
        raise SamplePreflightError(sample_id, "sample has no scheduled tasks")
    try:
        mode = _preparation_mode(config)
    except NormalizationConfigurationError as exc:
        raise SamplePreflightError("configuration", str(exc)) from exc

    return mode.run(config, sample_id, tasks, recalibrate)


def _preparation_mode(config: ExperimentConfig) -> SamplePreparationMode:
    normalizer = normalization_spec(config)
    if normalizer is None:
        return NoNormalizerPreparation(kind="none")

    return _NORMALIZED_PREPARATION_BY_SCOPE[normalizer.scope](normalizer)


def _preflight_no_normalizer(
    config: ExperimentConfig,
    sample_id: str,
    tasks: tuple[SampleTask, ...],
) -> SamplePreflightResult:
    output_root = Path(config.pipeline.output.directory)
    remove_sample_artifacts(output_root, sample_id)
    return SamplePreflightResult(
        sample_id=sample_id,
        tasks=tasks,
        manifest_path=None,
        qc_path=None,
        bounds_path=None,
        manifest=None,
        bounds=None,
    )


def _preflight_position_manifest(
    config: ExperimentConfig,
    sample_id: str,
    tasks: tuple[SampleTask, ...],
) -> SamplePreflightResult:
    output_root = Path(config.pipeline.output.directory)
    manifest = _deferred_sample_manifest(config, sample_id, tasks)
    manifest_path = replace_with_position_manifest(output_root, sample_id, manifest)
    return SamplePreflightResult(
        sample_id=sample_id,
        tasks=tasks,
        manifest_path=manifest_path,
        qc_path=None,
        bounds_path=None,
        manifest=manifest,
        bounds=None,
    )


def _preflight_sample_calibration(
    config: ExperimentConfig,
    sample_id: str,
    tasks: tuple[SampleTask, ...],
    normalizer: NormalizationSpec,
    recalibrate: bool,
) -> SamplePreflightResult:
    output_root = Path(config.pipeline.output.directory)
    marker_path = get_sample_calibration_marker_path(output_root, sample_id)
    required_groups = tuple(
        NormalizationBoundsGroupKey(round_id=round_id, channel_id=channel_id)
        for round_id, channel_id in sequencing_volumes(config)
    )
    if marker_path.exists() and not recalibrate:
        try:
            release_artifacts = load_sample_calibration_release_artifacts(
                output_root, sample_id, required_groups
            )
        except (SampleArtifactValidationError, OSError, ValueError) as exc:
            raise SamplePreflightError(sample_id, str(exc)) from exc
        return SamplePreflightResult(
            sample_id=sample_id,
            tasks=tasks,
            manifest_path=Path(release_artifacts.marker.manifest_path),
            qc_path=Path(release_artifacts.marker.qc_path),
            bounds_path=Path(release_artifacts.marker.bounds_path),
            manifest=release_artifacts.manifest,
            bounds=release_artifacts.bounds,
        )

    plan = build_sample_calibration_plan(
        config,
        sample_id=sample_id,
        tasks=tasks,
        run_id=f"local-{uuid4().hex}",
        positions_per_shard=1,
    )
    for shard in plan.shards:
        try:
            _ = run_sample_calibration_shard(config, plan, shard)
        except SampleCalibrationShardError as exc:
            _write_failed_partial_qc(output_root, plan, shard.shard_id)
            raise SamplePreflightError(sample_id, exc.reason) from exc
    try:
        release = reduce_sample_calibration_partials(config, plan, normalizer)
    except (
        SampleArtifactValidationError,
        OSError,
        HistogramCalibrationError,
        ValueError,
    ) as exc:
        raise SamplePreflightError(sample_id, str(exc)) from exc
    return SamplePreflightResult(
        sample_id=sample_id,
        tasks=tasks,
        manifest_path=release.manifest_path,
        qc_path=release.qc_path,
        bounds_path=release.bounds_path,
        manifest=release.manifest,
        bounds=release.bounds,
    )


def _write_failed_partial_qc(
    output_root: Path, plan: SampleCalibrationPlan, shard_id: int
) -> None:
    shard = plan.shards[shard_id - 1]
    partial = load_sample_calibration_partial(plan.partial_path(output_root, shard))
    rows = tuple(
        (
            volume.sample_id,
            str(volume.position_id),
            str(volume.round_id),
            str(volume.channel_id),
            volume.source_path,
            volume.status,
            volume.dtype,
            str(volume.pixel_count),
            volume.error,
        )
        for volume in partial.volumes
    )
    write_sample_input_qc_tsv(
        get_sample_input_qc_path(output_root, plan.sample_id),
        SampleInputQcTable(columns=QC_COLUMNS, rows=rows),
    )


def _deferred_sample_manifest(
    config: ExperimentConfig,
    sample_id: str,
    tasks: tuple[SampleTask, ...],
) -> SampleManifest:
    deferred_path = SampleManifestDeferredPath(kind="dataset_pattern")
    return SampleManifest(
        schema_name="pystar.sample_manifest",
        schema_version=1,
        sample_id=sample_id,
        volumes=tuple(
            SampleManifestVolume(
                sample_id=task.sample_id,
                position_id=task.position_id,
                round_id=round_id,
                channel_id=channel_id,
                deferred_path=deferred_path,
            )
            for task in tasks
            for round_id, channel_id in sequencing_volumes(config)
        ),
    )
