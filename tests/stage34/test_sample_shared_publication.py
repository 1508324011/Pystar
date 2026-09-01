from __future__ import annotations

import json
from pathlib import Path

import pytest

from pystar.sample_scheduler import preflight_samples

from sample_scheduler_helpers import config, normalizer
from sample_shared_contract_helpers import (
    expected_two_position_payload,
    output_files,
    sample_a_contract,
    shared_temp_files,
    write_initial_sample_raw,
    write_malformed_shared_payload,
    rewrite_round_one_with_new_values,
)


def test_sample_scope_recomputes_authoritative_json_after_tiff_content_changes(
    tmp_path: Path,
) -> None:
    # Given
    cfg = config(
        tmp_path, samples=(("sample_a", (1, 2)),), sequence=(normalizer("sample"),)
    )
    source_paths = write_initial_sample_raw(cfg)
    output_root = Path(cfg.pipeline.output.directory)
    contract = sample_a_contract(output_root)

    # When
    preflight_samples(cfg)
    assert contract.path.is_file()
    first_payload = json.loads(contract.path.read_text(encoding="utf-8"))
    rewrite_round_one_with_new_values(cfg)
    preflight_samples(cfg)

    # Then
    assert first_payload == expected_two_position_payload(
        source_paths, (7.5, 42.5), (75.0, 425.0)
    )
    assert json.loads(contract.path.read_text(encoding="utf-8")) == (
        expected_two_position_payload(source_paths, (75.0, 220.0), (75.0, 425.0))
    )


def test_overwrite_failure_preserves_prior_authoritative_json_and_removes_temp(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Given
    cfg = config(
        tmp_path, samples=(("sample_a", (1, 2)),), sequence=(normalizer("sample"),)
    )
    source_paths = write_initial_sample_raw(cfg)
    output_root = Path(cfg.pipeline.output.directory)
    contract = sample_a_contract(output_root)
    preflight_samples(cfg)
    assert contract.path.is_file()
    assert json.loads(contract.path.read_text(encoding="utf-8")) == (
        expected_two_position_payload(source_paths, (7.5, 42.5), (75.0, 425.0))
    )
    original_bytes = contract.path.read_bytes()
    rewrite_round_one_with_new_values(cfg)
    original_replace = Path.replace

    def fail_shared_replace(source: Path, target: str | Path) -> Path:
        if Path(target) == contract.path:
            raise OSError("injected sample_shared overwrite failure")
        return original_replace(source, target)

    monkeypatch.setattr(Path, "replace", fail_shared_replace)

    # When / Then
    with pytest.raises(OSError):
        _ = preflight_samples(cfg)
    assert contract.path.read_bytes() == original_bytes
    assert shared_temp_files(contract.path) == ()


def test_none_and_position_ignore_existing_sample_shared_payload(
    tmp_path: Path,
) -> None:
    # Given
    none_cfg = config(tmp_path, samples=(("sample_a", (1,)),), sequence=())
    output_root = Path(none_cfg.pipeline.output.directory)
    contract = sample_a_contract(output_root)
    write_malformed_shared_payload(contract.path)
    original_bytes = contract.path.read_bytes()
    position_cfg = config(
        tmp_path, samples=(("sample_a", (1,)),), sequence=(normalizer("position"),)
    )

    # When
    preflight_samples(none_cfg)
    preflight_samples(position_cfg)

    # Then
    assert contract.path.read_bytes() == original_bytes


def test_none_and_position_create_no_sample_state_when_no_prior_artifact(
    tmp_path: Path,
) -> None:
    # Given
    none_cfg = config(tmp_path, samples=(("sample_a", (1,)),), sequence=())
    position_cfg = config(
        tmp_path, samples=(("sample_a", (1,)),), sequence=(normalizer("position"),)
    )
    output_root = Path(none_cfg.pipeline.output.directory)

    # When
    preflight_samples(none_cfg)
    preflight_samples(position_cfg)

    # Then
    assert output_files(output_root) == ()
