"""Public deterministic sample task resolution and local preparation."""

from __future__ import annotations

from dataclasses import dataclass

from ._sample_shared_preparation import SamplePreflightError, preflight_one_sample
from .infrastructure import ExperimentConfig, SampleTask


@dataclass(frozen=True, slots=True)
class SamplePreparationResult:
    """Resolved local worker tasks and selected sample IDs."""

    tasks: tuple[SampleTask, ...]
    sample_ids: tuple[str, ...]

    @property
    def samples(self) -> tuple[str, ...]:
        return self.sample_ids


def resolve_scheduled_tasks(
    config: ExperimentConfig,
    sample_id: str | None = None,
) -> tuple[SampleTask, ...]:
    """Resolve whole-config or selected-sample tasks without changing declaration order."""
    if sample_id is None:
        return tuple(config.dataset.sample_tasks)
    try:
        return tuple(config.dataset.tasks_for_sample(sample_id))
    except KeyError as exc:
        raise SamplePreflightError(sample_id, "sample is not declared") from exc


def prepare_sample_inputs(
    config: ExperimentConfig,
    sample_id: str | None = None,
) -> SamplePreparationResult:
    """Resolve tasks and publish sample-scope shared input data when configured."""
    tasks = resolve_scheduled_tasks(config, sample_id)
    sample_ids = tuple(dict.fromkeys(task.sample_id for task in tasks))
    for current_sample_id in sample_ids:
        preflight_one_sample(
            config,
            sample_id=current_sample_id,
            tasks=tuple(task for task in tasks if task.sample_id == current_sample_id),
        )
    return SamplePreparationResult(tasks=tasks, sample_ids=sample_ids)


def preflight_samples(
    config: ExperimentConfig,
    sample_id: str | None = None,
) -> SamplePreparationResult:
    """Resolve tasks and prepare local sample inputs for worker execution."""
    return prepare_sample_inputs(config, sample_id=sample_id)


def preflight_sample(
    config: ExperimentConfig,
    sample_id: str,
) -> SamplePreparationResult:
    """Resolve and prepare one declared sample."""
    return prepare_sample_inputs(config, sample_id=sample_id)


__all__ = [
    "SamplePreparationResult",
    "SamplePreflightError",
    "prepare_sample_inputs",
    "preflight_sample",
    "preflight_samples",
    "resolve_scheduled_tasks",
]
