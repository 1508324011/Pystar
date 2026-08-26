"""Public sample task resolution and raw-input calibration preflight."""

from __future__ import annotations

from ._sample_calibration import SampleManifest, sequencing_volumes
from ._sample_preflight import (
    PreflightResult,
    SamplePreflightError,
    SamplePreflightResult,
    load_sample_manifest,
    preflight_one_sample,
)
from .infrastructure import ExperimentConfig, SampleTask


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


def preflight_samples(
    config: ExperimentConfig,
    sample_id: str | None = None,
    recalibrate: bool = False,
) -> PreflightResult:
    """Resolve and validate every selected sample before worker execution."""
    tasks = resolve_scheduled_tasks(config, sample_id)
    sample_ids = tuple(dict.fromkeys(task.sample_id for task in tasks))
    return PreflightResult(
        samples=tuple(
            preflight_one_sample(
                config,
                sample_id=current_sample_id,
                tasks=tuple(
                    task for task in tasks if task.sample_id == current_sample_id
                ),
                recalibrate=recalibrate,
            )
            for current_sample_id in sample_ids
        )
    )


def preflight_sample(
    config: ExperimentConfig,
    sample_id: str,
    recalibrate: bool = False,
) -> SamplePreflightResult:
    """Preflight one declared sample and return its persisted artifact record."""
    result = preflight_samples(config, sample_id=sample_id, recalibrate=recalibrate)
    return result.samples[0]


def _format_manifest_key(key: tuple[int, int, int]) -> str:
    position_id, round_id, channel_id = key
    return f"position {position_id} round {round_id} channel {channel_id}"


def validate_sample_manifest_complete(
    config: ExperimentConfig,
    sample_id: str,
    manifest: SampleManifest,
) -> None:
    if manifest.sample_id != sample_id:
        raise SamplePreflightError(
            sample_id,
            f"manifest sample_id {manifest.sample_id!r} does not match selected sample {sample_id!r}",
        )

    try:
        sample_tasks = tuple(config.dataset.tasks_for_sample(sample_id))
    except KeyError as exc:
        raise SamplePreflightError(sample_id, "sample is not declared") from exc

    declared_positions = tuple(
        int(sample_task.position_id) for sample_task in sample_tasks
    )
    declared_position_set = set(declared_positions)
    required_groups = sequencing_volumes(config)
    required_group_set = set(required_groups)
    expected_counts = {
        (position_id, round_id, channel_id): 0
        for position_id in declared_positions
        for round_id, channel_id in required_groups
    }
    invalid_records: list[str] = []

    for volume in manifest.volumes:
        volume_key = (
            int(volume.position_id),
            int(volume.round_id),
            int(volume.channel_id),
        )
        if volume.sample_id != sample_id:
            invalid_records.append(
                f"{_format_manifest_key(volume_key)} has sample_id {volume.sample_id!r}"
            )
            continue
        if int(volume.position_id) not in declared_position_set:
            invalid_records.append(
                f"{_format_manifest_key(volume_key)} is not declared for sample {sample_id!r}"
            )
            continue
        if (int(volume.round_id), int(volume.channel_id)) not in required_group_set:
            invalid_records.append(
                f"{_format_manifest_key(volume_key)} is not part of the configured sequencing groups"
            )
            continue
        expected_counts[volume_key] += 1

    missing_keys = tuple(key for key, count in expected_counts.items() if count == 0)
    duplicate_keys = tuple(key for key, count in expected_counts.items() if count > 1)
    if invalid_records:
        raise SamplePreflightError(
            sample_id,
            "manifest records do not match selected sample: "
            + "; ".join(invalid_records),
        )
    if missing_keys:
        raise SamplePreflightError(
            sample_id,
            "manifest is missing required source paths: "
            + ", ".join(_format_manifest_key(key) for key in missing_keys),
        )
    if duplicate_keys:
        raise SamplePreflightError(
            sample_id,
            "manifest has duplicate source paths: "
            + ", ".join(_format_manifest_key(key) for key in duplicate_keys),
        )


__all__ = [
    "PreflightResult",
    "SampleManifest",
    "SamplePreflightError",
    "SamplePreflightResult",
    "load_sample_manifest",
    "preflight_sample",
    "preflight_samples",
    "resolve_scheduled_tasks",
    "validate_sample_manifest_complete",
]
