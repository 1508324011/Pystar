from __future__ import annotations

from pathlib import Path

from ._io_paths import (
    get_sample_manifest_path,
)
from ._sample_artifacts import (
    NormalizationBoundsGroupKey,
    SampleArtifactValidationError,
)
from ._sample_calibration import (
    NormalizationConfigurationError,
    SampleManifest,
    SampleManifestVolume,
    normalization_spec,
    sequencing_volumes,
)
from ._sample_calibration_release import load_sample_calibration_release_artifacts
from .infrastructure import ExperimentConfig, SampleTask
from .io import ImageLoader
from .preprocessing import NativeVolumeKey, SamplePreprocessingContext
from .sample_scheduler import (
    SamplePreflightError,
    load_sample_manifest,
    resolve_scheduled_tasks,
    validate_sample_manifest_complete,
)


def _resolve_worker_task(
    cfg: ExperimentConfig,
    task_id: int,
    sample_id: str | None,
) -> tuple[SampleTask, int]:
    tasks = resolve_scheduled_tasks(cfg, sample_id=sample_id)
    if not 1 <= task_id <= len(tasks):
        raise ValueError(f"Task ID {task_id} is out of range [1, {len(tasks)}]")
    return tasks[task_id - 1], len(tasks)


def _validate_sample_context_complete(
    context: SamplePreprocessingContext,
    required_groups: tuple[NormalizationBoundsGroupKey, ...],
    *,
    require_bounds: bool,
) -> None:
    for group in required_groups:
        key = NativeVolumeKey(round_id=group.round_id, channel_id=group.channel_id)
        _ = context.raw_path_for(key)
        if require_bounds:
            _ = context.sample_bound_for(key)


def _worker_volume_context(
    task: SampleTask,
    round_id: int,
    channel_id: int,
) -> str:
    return (
        f"sample {task.sample_id!r} position {task.position_id} "
        f"round {round_id} channel {channel_id}"
    )


def _resolve_deferred_manifest_paths(
    cfg: ExperimentConfig,
    task: SampleTask,
    manifest: SampleManifest,
) -> SampleManifest:
    loader: ImageLoader | None = None
    resolved_volumes: list[SampleManifestVolume] = []
    for volume in manifest.volumes:
        if volume.position_id != task.position_id or volume.source_path is not None:
            resolved_volumes.append(volume)
            continue
        if loader is None:
            loader = ImageLoader(cfg)
        try:
            source_path = loader._get_path(
                int(volume.position_id), int(volume.round_id), int(volume.channel_id)
            )
        except (FileNotFoundError, ValueError, IndexError, KeyError, TypeError) as exc:
            raise SamplePreflightError(
                task.sample_id,
                f"{_worker_volume_context(task, int(volume.round_id), int(volume.channel_id))}: {exc}",
            ) from exc
        resolved_volumes.append(
            SampleManifestVolume(
                sample_id=volume.sample_id,
                position_id=int(volume.position_id),
                round_id=int(volume.round_id),
                channel_id=int(volume.channel_id),
                source_path=str(source_path),
            )
        )
    return manifest.model_copy(update={"volumes": tuple(resolved_volumes)})


def _sample_preprocessing_context_for_task(
    cfg: ExperimentConfig,
    task: SampleTask,
) -> SamplePreprocessingContext | None:
    try:
        normalizer = normalization_spec(cfg)
    except NormalizationConfigurationError as exc:
        raise SamplePreflightError("configuration", str(exc)) from exc
    if normalizer is None:
        return None

    output_root = Path(cfg.pipeline.output.directory)
    bounds = None
    required_groups = tuple(
        NormalizationBoundsGroupKey(round_id=round_id, channel_id=channel_id)
        for round_id, channel_id in sequencing_volumes(cfg)
    )
    try:
        if normalizer.scope == "position":
            manifest = load_sample_manifest(
                get_sample_manifest_path(output_root, task.sample_id)
            )
            validate_sample_manifest_complete(cfg, task.sample_id, manifest)
            manifest = _resolve_deferred_manifest_paths(cfg, task, manifest)
        else:
            release_artifacts = load_sample_calibration_release_artifacts(
                output_root,
                task.sample_id,
                required_groups,
            )
            manifest = release_artifacts.manifest
            validate_sample_manifest_complete(cfg, task.sample_id, manifest)
            bounds = release_artifacts.bounds
        context = SamplePreprocessingContext.from_sample_artifacts(
            sample_id=task.sample_id,
            position_id=task.position_id,
            manifest=manifest,
            bounds=bounds,
        )
        _validate_sample_context_complete(
            context,
            required_groups,
            require_bounds=normalizer.scope == "sample",
        )
    except SamplePreflightError:
        raise
    except (OSError, SampleArtifactValidationError, ValueError) as exc:
        raise SamplePreflightError(task.sample_id, str(exc)) from exc
    return context
