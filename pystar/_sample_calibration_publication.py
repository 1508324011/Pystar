from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

from ._io_paths import (
    get_sample_calibration_marker_path,
    get_sample_calibration_release_bounds_path,
    get_sample_calibration_release_manifest_path,
    get_sample_calibration_release_qc_path,
    get_sample_input_qc_path,
    get_sample_manifest_path,
    get_sample_normalization_bounds_path,
)
from ._sample_artifacts import (
    NormalizationBounds,
    SampleInputQcTable,
    write_normalization_bounds,
    write_sample_input_qc_tsv,
)
from ._sample_calibration import SampleManifest, write_sample_manifest
from ._sample_calibration_partials import SampleCalibrationPartialVolume
from ._sample_calibration_plan import SampleCalibrationPlan
from ._sample_calibration_release import (
    SAMPLE_CALIBRATION_MARKER_SCHEMA,
    SAMPLE_CALIBRATION_MARKER_SCHEMA_VERSION,
    SampleCalibrationMarker,
    load_sample_calibration_marker,
    write_sample_calibration_marker,
)
from ._sample_input_preflight import QC_COLUMNS


PathPayload: TypeAlias = tuple[Path, bytes | None]


@dataclass(frozen=True, slots=True)
class SampleCalibrationRelease:
    marker_path: Path
    manifest_path: Path
    qc_path: Path
    bounds_path: Path
    manifest: SampleManifest
    bounds: NormalizationBounds
    marker: SampleCalibrationMarker


@dataclass(frozen=True, slots=True)
class SampleCalibrationRunAlreadyAuthoritativeError(ValueError):
    sample_id: str
    run_id: str
    marker_path: Path

    def __str__(self) -> str:
        return (
            "sample calibration run is already authoritative: "
            f"sample_id={self.sample_id}, run_id={self.run_id}, marker={self.marker_path}"
        )


def publish_sample_calibration_release(
    output_root: Path,
    plan: SampleCalibrationPlan,
    manifest: SampleManifest,
    bounds: NormalizationBounds,
    volumes: tuple[SampleCalibrationPartialVolume, ...],
) -> SampleCalibrationRelease:
    manifest_path = get_sample_calibration_release_manifest_path(
        output_root, plan.sample_id, plan.run_id
    )
    qc_path = get_sample_calibration_release_qc_path(
        output_root, plan.sample_id, plan.run_id
    )
    bounds_path = get_sample_calibration_release_bounds_path(
        output_root, plan.sample_id, plan.run_id
    )
    marker_path = get_sample_calibration_marker_path(output_root, plan.sample_id)
    _reject_authoritative_run(output_root, plan, marker_path)
    marker = _release_marker(plan, manifest_path, qc_path, bounds_path)
    flat_paths = _flat_artifact_paths(output_root, plan.sample_id)
    snapshots = _path_payloads((*flat_paths, marker_path))
    try:
        write_sample_manifest(manifest_path, manifest)
        write_sample_input_qc_tsv(qc_path, _qc_table(volumes))
        write_normalization_bounds(bounds_path, bounds)
        _mirror_flat_artifacts(output_root, plan.sample_id, manifest, volumes, bounds)
        write_sample_calibration_marker(marker_path, marker)
    except OSError:
        _restore_paths(snapshots)
        _remove_release_artifacts((manifest_path, qc_path, bounds_path))
        raise
    return SampleCalibrationRelease(
        marker_path=marker_path,
        manifest_path=manifest_path,
        qc_path=qc_path,
        bounds_path=bounds_path,
        manifest=manifest,
        bounds=bounds,
        marker=marker,
    )


def _reject_authoritative_run(
    output_root: Path, plan: SampleCalibrationPlan, marker_path: Path
) -> None:
    if not marker_path.exists():
        return
    current_marker = load_sample_calibration_marker(output_root, plan.sample_id)
    if current_marker.run_id == plan.run_id:
        raise SampleCalibrationRunAlreadyAuthoritativeError(
            sample_id=plan.sample_id,
            run_id=plan.run_id,
            marker_path=marker_path,
        )


def _release_marker(
    plan: SampleCalibrationPlan,
    manifest_path: Path,
    qc_path: Path,
    bounds_path: Path,
) -> SampleCalibrationMarker:
    return SampleCalibrationMarker(
        schema_name=SAMPLE_CALIBRATION_MARKER_SCHEMA,
        schema_version=SAMPLE_CALIBRATION_MARKER_SCHEMA_VERSION,
        sample_id=plan.sample_id,
        run_id=plan.run_id,
        status="complete",
        shard_count=len(plan.shards),
        manifest_path=str(manifest_path),
        qc_path=str(qc_path),
        bounds_path=str(bounds_path),
    )


def _qc_table(
    volumes: tuple[SampleCalibrationPartialVolume, ...],
) -> SampleInputQcTable:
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
        for volume in volumes
    )
    return SampleInputQcTable(columns=QC_COLUMNS, rows=rows)


def _mirror_flat_artifacts(
    output_root: Path,
    sample_id: str,
    manifest: SampleManifest,
    volumes: tuple[SampleCalibrationPartialVolume, ...],
    bounds: NormalizationBounds,
) -> None:
    write_sample_manifest(get_sample_manifest_path(output_root, sample_id), manifest)
    write_sample_input_qc_tsv(
        get_sample_input_qc_path(output_root, sample_id), _qc_table(volumes)
    )
    write_normalization_bounds(
        get_sample_normalization_bounds_path(output_root, sample_id), bounds
    )


def _flat_artifact_paths(output_root: Path, sample_id: str) -> tuple[Path, Path, Path]:
    return (
        get_sample_manifest_path(output_root, sample_id),
        get_sample_input_qc_path(output_root, sample_id),
        get_sample_normalization_bounds_path(output_root, sample_id),
    )


def _path_payloads(paths: tuple[Path, ...]) -> tuple[PathPayload, ...]:
    return tuple((path, path.read_bytes() if path.exists() else None) for path in paths)


def _restore_paths(payloads: tuple[PathPayload, ...]) -> None:
    for path, payload in payloads:
        if payload is None:
            path.unlink(missing_ok=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)


def _remove_release_artifacts(paths: tuple[Path, Path, Path]) -> None:
    for path in paths:
        path.unlink(missing_ok=True)
    try:
        paths[0].parent.rmdir()
    except OSError:
        return
