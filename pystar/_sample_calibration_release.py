from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal, Final

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ._io_paths import (
    get_sample_calibration_marker_path,
    get_sample_calibration_release_bounds_path,
    get_sample_calibration_release_manifest_path,
    get_sample_calibration_release_qc_path,
)
from ._sample_artifacts import (
    NormalizationBounds,
    NormalizationBoundsGroupKey,
    load_reusable_normalization_bounds,
)
from ._sample_calibration import SampleManifest


SAMPLE_CALIBRATION_MARKER_SCHEMA: Final = "pystar.sample_calibration_marker"
SAMPLE_CALIBRATION_MARKER_SCHEMA_VERSION: Final = 1


class SampleCalibrationMarker(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)

    schema_name: Literal["pystar.sample_calibration_marker"] = Field(alias="schema")
    schema_version: Literal[1]
    sample_id: str
    run_id: str
    status: Literal["complete"]
    shard_count: int = Field(strict=True, gt=0)
    manifest_path: str
    qc_path: str
    bounds_path: str


@dataclass(frozen=True, slots=True)
class SampleCalibrationReleaseArtifacts:
    marker: SampleCalibrationMarker
    manifest: SampleManifest
    bounds: NormalizationBounds


def write_sample_calibration_marker(
    path: Path, marker: SampleCalibrationMarker
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(marker.model_dump_json(indent=2, by_alias=True))
            temporary_file.write("\n")
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        temporary_path.replace(path)
    except OSError:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


def load_sample_calibration_marker(
    output_root: Path, sample_id: str
) -> SampleCalibrationMarker:
    marker_path = get_sample_calibration_marker_path(output_root, sample_id)
    try:
        marker = SampleCalibrationMarker.model_validate_json(
            marker_path.read_text(encoding="utf-8")
        )
    except (UnicodeDecodeError, ValidationError) as exc:
        raise ValueError(
            f"sample calibration marker at {marker_path} is invalid: {exc}"
        ) from exc
    if marker.sample_id != sample_id:
        raise ValueError("sample calibration marker sample_id does not match")
    _validate_marker_paths(output_root, sample_id, marker)
    return marker


def load_sample_calibration_release_artifacts(
    output_root: Path,
    sample_id: str,
    required_groups: tuple[NormalizationBoundsGroupKey, ...],
) -> SampleCalibrationReleaseArtifacts:
    marker = load_sample_calibration_marker(output_root, sample_id)
    manifest_path = Path(marker.manifest_path)
    bounds_path = Path(marker.bounds_path)
    try:
        manifest = SampleManifest.model_validate_json(
            manifest_path.read_text(encoding="utf-8")
        )
    except (UnicodeDecodeError, ValidationError) as exc:
        raise ValueError(
            f"sample calibration release manifest is invalid: {exc}"
        ) from exc
    bounds = load_reusable_normalization_bounds(bounds_path, required_groups)
    if not Path(marker.qc_path).exists():
        raise ValueError("sample calibration release QC artifact is missing")
    return SampleCalibrationReleaseArtifacts(
        marker=marker, manifest=manifest, bounds=bounds
    )


def _validate_marker_paths(
    output_root: Path, sample_id: str, marker: SampleCalibrationMarker
) -> None:
    expected_manifest = get_sample_calibration_release_manifest_path(
        output_root, sample_id, marker.run_id
    )
    expected_qc = get_sample_calibration_release_qc_path(
        output_root, sample_id, marker.run_id
    )
    expected_bounds = get_sample_calibration_release_bounds_path(
        output_root, sample_id, marker.run_id
    )
    if Path(marker.manifest_path) != expected_manifest:
        raise ValueError("sample calibration marker manifest path is not canonical")
    if Path(marker.qc_path) != expected_qc:
        raise ValueError("sample calibration marker QC path is not canonical")
    if Path(marker.bounds_path) != expected_bounds:
        raise ValueError("sample calibration marker bounds path is not canonical")
