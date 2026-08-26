from __future__ import annotations

import json
from pathlib import Path

import pytest

from pystar._io_paths import (
    get_sample_calibration_marker_path,
    get_sample_input_qc_path,
    get_sample_manifest_path,
    get_sample_normalization_bounds_path,
)
from pystar.sample_scheduler import preflight_samples

from sample_scheduler_helpers import config, normalizer, write_raw


def _write_sample_scope_raw_inputs(cfg) -> None:
    for task in cfg.dataset.sample_tasks:
        write_raw(cfg, task.position_id, 1, 0, [0, 10, 20, 30], "uint8")
        write_raw(cfg, task.position_id, 2, 0, [0, 100, 200, 300], "uint16")


def _sample_artifact_paths(
    output_root: Path, sample_id: str
) -> tuple[Path, Path, Path, Path]:
    return (
        get_sample_manifest_path(output_root, sample_id),
        get_sample_input_qc_path(output_root, sample_id),
        get_sample_normalization_bounds_path(output_root, sample_id),
        get_sample_calibration_marker_path(output_root, sample_id),
    )


def _artifact_payloads(paths: tuple[Path, ...]) -> tuple[bytes, ...]:
    return tuple(path.read_bytes() for path in paths)


def test_no_normalizer_preflight_removes_selected_sample_stale_artifacts_only(
    tmp_path: Path,
) -> None:
    samples = (("sample_a", (1,)), ("sample_b", (2,)))
    sample_cfg = config(tmp_path, samples=samples, sequence=(normalizer("sample"),))
    _write_sample_scope_raw_inputs(sample_cfg)
    _ = preflight_samples(sample_cfg)
    output_root = tmp_path / "output"
    sample_a_paths = _sample_artifact_paths(output_root, "sample_a")
    sample_b_paths = _sample_artifact_paths(output_root, "sample_b")
    sample_b_payloads = _artifact_payloads(sample_b_paths)

    no_normalizer_cfg = config(tmp_path, samples=samples, sequence=())
    result = preflight_samples(no_normalizer_cfg, sample_id="sample_a").samples[0]

    assert result.manifest_path is None
    assert result.qc_path is None
    assert result.bounds_path is None
    assert all(not path.exists() for path in sample_a_paths)
    assert _artifact_payloads(sample_b_paths) == sample_b_payloads


def test_position_preflight_removes_selected_sample_stale_qc_and_bounds_only(
    tmp_path: Path,
) -> None:
    samples = (("sample_a", (1,)), ("sample_b", (2,)))
    sample_cfg = config(tmp_path, samples=samples, sequence=(normalizer("sample"),))
    _write_sample_scope_raw_inputs(sample_cfg)
    _ = preflight_samples(sample_cfg)
    output_root = tmp_path / "output"
    (
        sample_a_manifest_path,
        sample_a_qc_path,
        sample_a_bounds_path,
        sample_a_marker_path,
    ) = _sample_artifact_paths(output_root, "sample_a")
    sample_b_paths = _sample_artifact_paths(output_root, "sample_b")
    sample_b_payloads = _artifact_payloads(sample_b_paths)

    position_cfg = config(tmp_path, samples=samples, sequence=(normalizer("position"),))
    result = preflight_samples(position_cfg, sample_id="sample_a").samples[0]
    manifest_payload = json.loads(sample_a_manifest_path.read_text(encoding="utf-8"))

    assert result.manifest_path == sample_a_manifest_path
    assert result.qc_path is None
    assert result.bounds_path is None
    assert sample_a_manifest_path.exists()
    assert not sample_a_qc_path.exists()
    assert not sample_a_bounds_path.exists()
    assert not sample_a_marker_path.exists()
    assert all("source_path" not in entry for entry in manifest_payload["volumes"])
    assert all(
        entry["deferred_path"] == {"kind": "dataset_pattern"}
        for entry in manifest_payload["volumes"]
    )
    assert _artifact_payloads(sample_b_paths) == sample_b_payloads


def test_failed_position_preflight_preserves_existing_artifacts_byte_for_byte(
    tmp_path: Path,
) -> None:
    samples = (("sample_a", (1,)), ("sample_b", (2,)))
    sample_cfg = config(tmp_path, samples=samples, sequence=(normalizer("sample"),))
    _write_sample_scope_raw_inputs(sample_cfg)
    _ = preflight_samples(sample_cfg)
    output_root = tmp_path / "output"
    sample_a_paths = _sample_artifact_paths(output_root, "sample_a")
    sample_b_paths = _sample_artifact_paths(output_root, "sample_b")
    sample_a_payloads = _artifact_payloads(sample_a_paths)
    sample_b_payloads = _artifact_payloads(sample_b_paths)

    invalid_position_cfg = config(
        tmp_path, samples=samples, sequence=(normalizer("position"),)
    )
    invalid_position_cfg.dataset.channel_roles[0] = "aux"
    with pytest.raises(ValueError):
        _ = preflight_samples(invalid_position_cfg, sample_id="sample_a")

    assert _artifact_payloads(sample_a_paths) == sample_a_payloads
    assert _artifact_payloads(sample_b_paths) == sample_b_payloads

    valid_position_cfg = config(
        tmp_path, samples=samples, sequence=(normalizer("position"),)
    )
    result = preflight_samples(valid_position_cfg, sample_id="sample_a").samples[0]
    manifest_payload = json.loads(sample_a_paths[0].read_text(encoding="utf-8"))

    assert result.manifest_path == sample_a_paths[0]
    assert result.qc_path is None
    assert result.bounds_path is None
    assert sample_a_paths[0].exists()
    assert not sample_a_paths[1].exists()
    assert not sample_a_paths[2].exists()
    assert not sample_a_paths[3].exists()
    assert all("source_path" not in entry for entry in manifest_payload["volumes"])
    assert all(
        entry["deferred_path"] == {"kind": "dataset_pattern"}
        for entry in manifest_payload["volumes"]
    )
    assert _artifact_payloads(sample_b_paths) == sample_b_payloads
