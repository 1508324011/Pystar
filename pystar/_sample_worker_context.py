from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ._io_paths import get_sample_shared_path
from ._sample_artifacts import (
    SampleSharedArtifact,
    SampleSharedArtifactValidationError,
    SampleSharedExpectation,
    SampleSharedGroupKey,
    SampleSharedPosition,
    load_sample_shared_artifact,
)
from ._sample_calibration import (
    NormalizationConfigurationError,
    normalization_spec,
    sequencing_volumes,
)
from .infrastructure import ExperimentConfig, SampleTask
from .preprocessing import (
    NativeVolumeKey,
    SampleNormalizationBoundBinding,
    SamplePreprocessingContext,
    SampleRawPathBinding,
)
from .sample_scheduler import (
    SamplePreflightError,
    resolve_scheduled_tasks,
)


@dataclass(frozen=True, slots=True)
class SampleWorkerInput:
    task: SampleTask
    total_tasks: int
    preprocessing_context: SamplePreprocessingContext | None


def resolve_sample_worker_input(
    cfg: ExperimentConfig,
    task_id: int,
    sample_id: str | None,
) -> SampleWorkerInput:
    task, total_tasks = _resolve_worker_task(cfg, task_id, sample_id)
    return SampleWorkerInput(
        task=task,
        total_tasks=total_tasks,
        preprocessing_context=_sample_preprocessing_context_for_task(cfg, task),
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


def _sample_shared_expectation(
    cfg: ExperimentConfig,
    sample_id: str,
) -> SampleSharedExpectation:
    return SampleSharedExpectation(
        sample_id=sample_id,
        position_ids=tuple(
            int(task.position_id) for task in cfg.dataset.tasks_for_sample(sample_id)
        ),
        sequencing_groups=tuple(
            SampleSharedGroupKey(round_id=int(round_id), channel_id=int(channel_id))
            for round_id, channel_id in sequencing_volumes(cfg)
        ),
    )


def _position_from_shared_artifact(
    artifact: SampleSharedArtifact,
    task: SampleTask,
) -> SampleSharedPosition:
    for position in artifact.positions:
        if int(position.position_id) == int(task.position_id):
            return position
    raise SamplePreflightError(
        task.sample_id,
        f"sample shared artifact is missing position {int(task.position_id)}",
    )


def _context_from_shared_position(
    task: SampleTask,
    position: SampleSharedPosition,
) -> SamplePreprocessingContext:
    raw_paths: list[SampleRawPathBinding] = []
    sample_bounds: list[SampleNormalizationBoundBinding] = []
    for volume in position.volumes:
        key = NativeVolumeKey(
            round_id=int(volume.round_id),
            channel_id=int(volume.channel_id),
        )
        raw_paths.append(SampleRawPathBinding(key=key, path=volume.source_path))
        sample_bounds.append(
            SampleNormalizationBoundBinding(
                key=key,
                dtype=volume.dtype,
                lower=float(volume.lower),
                upper=float(volume.upper),
            )
        )
    return SamplePreprocessingContext(
        sample_id=task.sample_id,
        position_id=int(task.position_id),
        raw_paths=tuple(raw_paths),
        sample_bounds=tuple(sample_bounds),
    )


def _load_sample_preprocessing_context(
    cfg: ExperimentConfig,
    task: SampleTask,
) -> SamplePreprocessingContext:
    output_root = Path(cfg.pipeline.output.directory)
    artifact = load_sample_shared_artifact(
        get_sample_shared_path(output_root, task.sample_id),
        _sample_shared_expectation(cfg, task.sample_id),
    )
    return _context_from_shared_position(
        task,
        _position_from_shared_artifact(artifact, task),
    )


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
    if normalizer.scope == "position":
        return None
    try:
        return _load_sample_preprocessing_context(cfg, task)
    except SamplePreflightError:
        raise
    except (OSError, SampleSharedArtifactValidationError, ValueError) as exc:
        raise SamplePreflightError(task.sample_id, str(exc)) from exc
