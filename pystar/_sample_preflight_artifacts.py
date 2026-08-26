from __future__ import annotations

from pathlib import Path
from typing import TypeAlias

from ._io_paths import (
    get_sample_calibration_marker_path,
    get_sample_input_qc_path,
    get_sample_manifest_path,
    get_sample_normalization_bounds_path,
)
from ._sample_calibration import SampleManifest, write_sample_manifest


ArtifactPayloads: TypeAlias = tuple[bytes | None, ...]
ArtifactPaths: TypeAlias = tuple[Path, ...]


def _sample_artifact_paths(output_root: Path, sample_id: str) -> ArtifactPaths:
    return (
        get_sample_manifest_path(output_root, sample_id),
        get_sample_input_qc_path(output_root, sample_id),
        get_sample_normalization_bounds_path(output_root, sample_id),
        get_sample_calibration_marker_path(output_root, sample_id),
    )


def _artifact_payloads(paths: ArtifactPaths) -> ArtifactPayloads:
    return tuple(path.read_bytes() if path.exists() else None for path in paths)


def _restore_artifacts(paths: ArtifactPaths, payloads: ArtifactPayloads) -> None:
    for path, payload in zip(paths, payloads):
        if payload is None:
            path.unlink(missing_ok=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)


def remove_sample_artifacts(output_root: Path, sample_id: str) -> None:
    for path in _sample_artifact_paths(output_root, sample_id):
        path.unlink(missing_ok=True)


def replace_with_position_manifest(
    output_root: Path,
    sample_id: str,
    manifest: SampleManifest,
) -> Path:
    manifest_path, qc_path, bounds_path, marker_path = _sample_artifact_paths(
        output_root, sample_id
    )
    paths = (manifest_path, qc_path, bounds_path, marker_path)
    payloads = _artifact_payloads(paths)
    try:
        write_sample_manifest(manifest_path, manifest)
        qc_path.unlink(missing_ok=True)
        bounds_path.unlink(missing_ok=True)
        marker_path.unlink(missing_ok=True)
    except OSError:
        _restore_artifacts(paths, payloads)
        raise
    return manifest_path
