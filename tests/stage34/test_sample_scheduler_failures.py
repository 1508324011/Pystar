from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tifffile

from pystar.sample_scheduler import SamplePreflightError, preflight_samples

from sample_scheduler_helpers import config, normalizer, write_raw
from sample_shared_contract_helpers import (
    output_files,
    sample_a_contract,
    shared_temp_files,
    write_initial_sample_raw,
)


def test_sample_scope_rejects_unsupported_dtype_without_authoritative_json_or_artifacts(
    tmp_path: Path,
) -> None:
    # Given
    cfg = config(
        tmp_path, samples=(("sample_a", (1,)),), sequence=(normalizer("sample"),)
    )
    write_raw(cfg, 1, 1, 0, [0, 1, 2, 3], "float32")
    write_raw(cfg, 1, 2, 0, [0, 10, 20, 30], "uint8")
    output_root = Path(cfg.pipeline.output.directory)
    contract = sample_a_contract(output_root)

    # When / Then
    with pytest.raises(SamplePreflightError):
        _ = preflight_samples(cfg)
    assert not contract.path.exists()
    assert shared_temp_files(contract.path) == ()
    assert output_files(output_root) == ()


def test_sample_scope_rejects_missing_raw_without_authoritative_json_or_artifacts(
    tmp_path: Path,
) -> None:
    # Given
    cfg = config(
        tmp_path, samples=(("sample_a", (1,)),), sequence=(normalizer("sample"),)
    )
    write_raw(cfg, 1, 1, 0, [0, 10, 20, 30], "uint8")
    output_root = Path(cfg.pipeline.output.directory)
    contract = sample_a_contract(output_root)

    # When / Then
    with pytest.raises(SamplePreflightError):
        _ = preflight_samples(cfg)
    assert not contract.path.exists()
    assert shared_temp_files(contract.path) == ()
    assert output_files(output_root) == ()


def test_sample_scope_rejects_ambiguous_raw_without_authoritative_json_or_artifacts(
    tmp_path: Path,
) -> None:
    # Given
    cfg = config(
        tmp_path,
        samples=(("sample_a", (1,)),),
        sequence=(normalizer("sample"),),
        filename_pattern="round{round:03d}/Position{fov}/*ch{ch}.tif",
    )
    write_raw(cfg, 1, 1, 0, [0, 10, 20, 30], "uint8")
    write_raw(cfg, 1, 2, 0, [0, 100, 200, 300], "uint16")
    ambiguous = cfg.dataset.raw_data_path / "round001" / "Position1" / "other_ch0.tif"
    tifffile.imwrite(ambiguous, np.zeros((1, 2, 2), dtype=np.uint8))
    output_root = Path(cfg.pipeline.output.directory)
    contract = sample_a_contract(output_root)

    # When / Then
    with pytest.raises(SamplePreflightError):
        _ = preflight_samples(cfg)
    assert not contract.path.exists()
    assert shared_temp_files(contract.path) == ()
    assert output_files(output_root) == ()


def test_sample_scope_rejects_mixed_dtype_without_authoritative_json_or_artifacts(
    tmp_path: Path,
) -> None:
    # Given
    cfg = config(
        tmp_path, samples=(("sample_a", (1, 2)),), sequence=(normalizer("sample"),)
    )
    write_raw(cfg, 1, 1, 0, [0, 10, 20, 30], "uint8")
    write_raw(cfg, 2, 1, 0, [0, 100, 200, 300], "uint16")
    write_raw(cfg, 1, 2, 0, [0, 10, 20, 30], "uint8")
    write_raw(cfg, 2, 2, 0, [0, 100, 200, 300], "uint16")
    output_root = Path(cfg.pipeline.output.directory)
    contract = sample_a_contract(output_root)

    # When / Then
    with pytest.raises(SamplePreflightError):
        _ = preflight_samples(cfg)
    assert not contract.path.exists()
    assert shared_temp_files(contract.path) == ()
    assert output_files(output_root) == ()


def test_first_run_publication_failure_creates_no_authoritative_json(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Given
    cfg = config(
        tmp_path, samples=(("sample_a", (1, 2)),), sequence=(normalizer("sample"),)
    )
    _ = write_initial_sample_raw(cfg)
    output_root = Path(cfg.pipeline.output.directory)
    contract = sample_a_contract(output_root)
    original_replace = Path.replace

    def fail_shared_replace(source: Path, target: str | Path) -> Path:
        if Path(target) == contract.path:
            raise OSError("injected sample_shared publication failure")
        return original_replace(source, target)

    monkeypatch.setattr(Path, "replace", fail_shared_replace)

    # When
    publication_failed = False
    try:
        _ = preflight_samples(cfg)
    except OSError:
        publication_failed = True

    # Then
    assert publication_failed
    assert not contract.path.exists()
    assert shared_temp_files(contract.path) == ()
