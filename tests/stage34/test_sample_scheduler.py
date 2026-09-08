from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import tifffile

from pystar.sample_scheduler import preflight_samples, resolve_scheduled_tasks

from sample_scheduler_helpers import config, normalizer, write_raw
from sample_shared_contract_helpers import (
    expected_one_position_payload,
    expected_two_position_payload,
    install_tiff_read_counter,
    one_position_contract,
    output_files,
    sample_a_contract,
    write_initial_sample_raw,
)


def test_resolve_scheduled_tasks_preserves_sample_and_selected_order(
    tmp_path: Path,
) -> None:
    # Given
    cfg = config(tmp_path)

    # When
    all_tasks = resolve_scheduled_tasks(cfg)
    selected_tasks = resolve_scheduled_tasks(cfg, "sample_b")

    # Then
    assert [(task.sample_id, task.position_id) for task in all_tasks] == [
        ("sample_a", 1),
        ("sample_a", 2),
        ("sample_b", 3),
    ]
    assert [(task.sample_id, task.position_id) for task in selected_tasks] == [
        ("sample_b", 3)
    ]


def test_no_normalizer_preflight_returns_tasks_without_raw_io_or_sample_state(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Given
    cfg = config(tmp_path, samples=(("sample_a", (1,)),), sequence=())
    read_paths = install_tiff_read_counter(monkeypatch)
    output_root = Path(cfg.pipeline.output.directory)

    # When
    preflight_samples(cfg)

    # Then
    assert read_paths == []
    assert not sample_a_contract(output_root).path.exists()
    assert output_files(output_root) == ()


def test_position_scope_preflight_returns_tasks_without_raw_io_or_sample_state(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Given
    cfg = config(
        tmp_path, samples=(("sample_a", (2, 1)),), sequence=(normalizer("position"),)
    )
    read_paths = install_tiff_read_counter(monkeypatch)
    output_root = Path(cfg.pipeline.output.directory)

    # When
    preflight_samples(cfg)

    # Then
    assert read_paths == []
    assert output_files(output_root) == ()


def test_sample_scope_publishes_one_authoritative_json_with_exact_paths_and_bounds(
    tmp_path: Path,
) -> None:
    # Given
    cfg = config(
        tmp_path,
        samples=(("sample_a", (1, 2)),),
        sequence=(normalizer("sample"),),
        filename_pattern="round{round:03d}/Position{fov}/*ch{ch}.tif",
    )
    source_paths = write_initial_sample_raw(cfg)
    expected = expected_two_position_payload(source_paths, (7.5, 42.5), (75.0, 425.0))
    output_root = Path(cfg.pipeline.output.directory)

    # When
    preflight_samples(cfg)
    tifffile.imwrite(
        source_paths[0].with_name("later_ambiguous_ch0.tif"),
        np.zeros((1, 2, 2), dtype=np.uint8),
    )

    # Then
    assert output_files(output_root) == ("sample_shared/sample_a.json",)
    assert (
        json.loads(sample_a_contract(output_root).path.read_text(encoding="utf-8"))
        == expected
    )


def test_sample_scope_pins_the_selected_path_before_later_glob_matches(
    tmp_path: Path,
) -> None:
    # Given
    cfg = config(
        tmp_path,
        samples=(("sample_a", (1,)),),
        sequence=(normalizer("sample"),),
        filename_pattern="round{round:03d}/Position{fov}/*ch{ch}.tif",
    )
    source_paths = (
        write_raw(cfg, 1, 1, 0, [0, 10, 20, 30], "uint8"),
        write_raw(cfg, 1, 2, 0, [0, 100, 200, 300], "uint16"),
    )
    output_root = Path(cfg.pipeline.output.directory)

    # When
    preflight_samples(cfg)
    tifffile.imwrite(
        source_paths[0].with_name("later_ambiguous_ch0.tif"),
        np.full((1, 2, 2), 255, dtype=np.uint8),
    )

    # Then
    assert one_position_contract(output_root).path.is_file()
    assert json.loads(
        one_position_contract(output_root).path.read_text(encoding="utf-8")
    ) == (expected_one_position_payload(source_paths))
