"""Canonical per-position and sample output path helpers for the PyStar I/O facade.

This module owns the concrete path construction logic for the stable
``pystar.io`` facade. Userspace should keep importing these helpers from
``pystar.io``; this private module exists only to reduce ``io.py`` coupling
without changing any path or filename contract.
"""

from dataclasses import dataclass
from pathlib import Path
import re


_SAMPLE_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
_RUN_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
_INVOCATION_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


@dataclass(frozen=True, slots=True)
class SampleIdentifierPathError(ValueError):
    sample_id: str

    def __str__(self) -> str:
        return "sample_id must match the configured sample identifier safety rules"


def _validated_sample_id(sample_id: str) -> str:
    if _SAMPLE_ID_PATTERN.fullmatch(sample_id) is None:
        raise SampleIdentifierPathError(sample_id)
    return sample_id


def _validated_run_id(run_id: str) -> str:
    if _RUN_ID_PATTERN.fullmatch(run_id) is None:
        raise ValueError("run_id must match sample calibration path safety rules")
    return run_id


def _validated_invocation_id(invocation_id: str) -> str:
    if _INVOCATION_ID_PATTERN.fullmatch(invocation_id) is None:
        raise ValueError(
            "invocation_id must match sample calibration path safety rules"
        )
    return invocation_id


def _sample_artifact_path(
    output_root: Path, sample_id: str, filename_suffix: str
) -> Path:
    return output_root / f"sample_{_validated_sample_id(sample_id)}_{filename_suffix}"


def _build_fov_output_paths(base_dir: Path, fov_id: int) -> dict[str, Path]:
    """Return canonical per-FOV output paths without mutating the filesystem."""

    fov_root = base_dir / f"Position{fov_id}" / "output_pystar"
    return {
        "root": fov_root,
        "transforms": fov_root / "transforms",
        "spots": fov_root / "spots",
        "extraction": fov_root / "extraction",
        "decoded": fov_root / "decoded",
        "qc": fov_root / "qc_reports",
        "cleaned": fov_root / "clean_data",
    }


def get_fov_output_structure(base_dir: Path, fov_id: int) -> dict[str, Path]:
    """
    统一管理目录结构的逻辑。
    Good Taste: 如果你想改文件夹名，只改这里一行，全项目生效。
    """
    dirs = _build_fov_output_paths(base_dir, fov_id)

    for p in dirs.values():
        try:
            p.mkdir(parents=True, exist_ok=True)
        except FileExistsError:
            # Benchmark/replay bundles may intentionally replace canonical stage
            # directories (for example clean_data/) with symlinks to frozen bundle
            # inputs. Treat an existing symlink-to-directory as satisfying the
            # path contract instead of crashing while touching unrelated sibling
            # paths such as transforms/.
            if p.is_symlink() and p.exists() and p.is_dir():
                continue
            raise

    return dirs


def get_transform_manifest_path(base_dir: Path, fov_id: int) -> Path:
    paths = _build_fov_output_paths(base_dir, fov_id)
    return paths["transforms"] / f"transforms_fov_{fov_id}.npy"


def get_provenance_summary_path(base_dir: Path, fov_id: int) -> Path:
    paths = _build_fov_output_paths(base_dir, fov_id)
    return paths["qc"] / "provenance_summary.md"


def get_flow_3d_sidecar_filename(fov_id: int, round_id: int) -> str:
    return f"transforms_fov_{fov_id}_round_{round_id}_flow_3d.npy"


def get_sample_manifest_path(output_root: Path, sample_id: str) -> Path:
    return _sample_artifact_path(output_root, sample_id, "manifest.json")


def get_sample_normalization_bounds_path(output_root: Path, sample_id: str) -> Path:
    return _sample_artifact_path(output_root, sample_id, "normalization_bounds.json")


def get_sample_input_qc_path(output_root: Path, sample_id: str) -> Path:
    return _sample_artifact_path(output_root, sample_id, "input_qc.tsv")


def get_sample_shared_path(output_root: Path, sample_id: str) -> Path:
    return output_root / "sample_shared" / f"{_validated_sample_id(sample_id)}.json"


def get_sample_calibration_run_dir(
    output_root: Path, sample_id: str, run_id: str
) -> Path:
    return (
        output_root
        / "sample_calibration_runs"
        / f"sample_{_validated_sample_id(sample_id)}"
        / _validated_run_id(run_id)
    )


def get_sample_calibration_invocation_dir(
    output_root: Path, sample_id: str, invocation_id: str
) -> Path:
    return (
        output_root
        / "sample_calibration_work"
        / _validated_invocation_id(invocation_id)
        / f"sample_{_validated_sample_id(sample_id)}"
    )


def get_sample_calibration_partial_path(
    output_root: Path, sample_id: str, invocation_id: str, shard_id: int
) -> Path:
    if shard_id <= 0:
        raise ValueError("shard_id must be positive")
    return (
        get_sample_calibration_invocation_dir(output_root, sample_id, invocation_id)
        / f"shard_{shard_id:04d}.npz"
    )


def get_sample_calibration_release_manifest_path(
    output_root: Path, sample_id: str, run_id: str
) -> Path:
    return _sample_artifact_path(
        get_sample_calibration_run_dir(output_root, sample_id, run_id) / "release",
        sample_id,
        "manifest.json",
    )


def get_sample_calibration_release_bounds_path(
    output_root: Path, sample_id: str, run_id: str
) -> Path:
    return _sample_artifact_path(
        get_sample_calibration_run_dir(output_root, sample_id, run_id) / "release",
        sample_id,
        "normalization_bounds.json",
    )


def get_sample_calibration_release_qc_path(
    output_root: Path, sample_id: str, run_id: str
) -> Path:
    return _sample_artifact_path(
        get_sample_calibration_run_dir(output_root, sample_id, run_id) / "release",
        sample_id,
        "input_qc.tsv",
    )


def get_sample_calibration_marker_path(output_root: Path, sample_id: str) -> Path:
    return _sample_artifact_path(output_root, sample_id, "calibration_complete.json")
