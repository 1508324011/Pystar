from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest

from pystar._io_paths import (
    get_sample_input_qc_path,
    get_sample_manifest_path,
    get_sample_normalization_bounds_path,
)

from preflight_cli_helpers import build_fixture, run_preflight, write_raw


def test_preflight_cli_help_is_available() -> None:
    result = subprocess.run(
        [
            sys.executable,
            str(
                Path(__file__).resolve().parents[2] / "scripts" / "preflight_samples.py"
            ),
            "--help",
        ],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert "--config" in result.stdout


def test_preflight_cli_writes_artifacts_and_reports_full_task_count(
    tmp_path: Path,
) -> None:
    fixture = build_fixture(tmp_path)
    write_raw(fixture, (1, 2, 3))

    result = run_preflight(fixture)

    assert result.returncode == 0
    assert "tasks=3" in result.stdout
    assert "selection=all" in result.stdout
    for sample_id in ("sample_a", "sample_b"):
        assert get_sample_manifest_path(fixture.output_root, sample_id).exists()
        assert get_sample_input_qc_path(fixture.output_root, sample_id).exists()
        assert get_sample_normalization_bounds_path(
            fixture.output_root, sample_id
        ).exists()


def test_preflight_cli_selected_sample_limits_artifacts_and_task_count(
    tmp_path: Path,
) -> None:
    fixture = build_fixture(tmp_path)
    write_raw(fixture, (1, 2, 3))

    result = run_preflight(fixture, "--sample", "sample_b")

    assert result.returncode == 0
    assert "tasks=1" in result.stdout
    assert "selection=sample_b" in result.stdout
    assert get_sample_manifest_path(fixture.output_root, "sample_b").exists()
    assert not get_sample_manifest_path(fixture.output_root, "sample_a").exists()


def test_preflight_cli_rejects_unknown_sample(tmp_path: Path) -> None:
    fixture = build_fixture(tmp_path)

    result = run_preflight(fixture, "--sample", "missing_sample")

    assert result.returncode != 0
    assert "missing_sample" in result.stderr


@pytest.mark.parametrize("failure_kind", ("missing", "ambiguous", "unsupported"))
def test_preflight_cli_rejects_invalid_raw_input(
    tmp_path: Path, failure_kind: str
) -> None:
    pattern = (
        "round{round:03d}/Position{fov}/*ch{ch}.tif"
        if failure_kind == "ambiguous"
        else "round{round:03d}/Position{fov}/image_ch{ch}.tif"
    )
    fixture = build_fixture(
        tmp_path, samples={"sample_a": [1]}, scope="sample", filename_pattern=pattern
    )
    if failure_kind == "ambiguous":
        write_raw(fixture, (1,))
        (fixture.raw_root / "round001" / "Position1" / "other_ch0.tif").write_bytes(
            (fixture.raw_root / "round001" / "Position1" / "image_ch0.tif").read_bytes()
        )
    elif failure_kind == "unsupported":
        write_raw(fixture, (1,), dtype="float32", values=(0.0, 1.0, 2.0, 3.0))
    else:
        fixture.raw_root.mkdir(parents=True, exist_ok=True)
        write_raw(fixture, (1,))
        (fixture.raw_root / "round002" / "Position1" / "image_ch0.tif").unlink()

    result = run_preflight(fixture)

    assert result.returncode != 0


def test_position_scope_writes_declaration_manifest_without_qc_or_bounds(
    tmp_path: Path,
) -> None:
    fixture = build_fixture(tmp_path, samples={"sample_a": [1]}, scope="position")

    result = run_preflight(fixture)

    assert result.returncode == 0
    assert get_sample_manifest_path(fixture.output_root, "sample_a").exists()
    assert not get_sample_input_qc_path(fixture.output_root, "sample_a").exists()
    assert not get_sample_normalization_bounds_path(
        fixture.output_root, "sample_a"
    ).exists()


def test_no_normalizer_reports_tasks_without_sample_artifacts_for_float_input(
    tmp_path: Path,
) -> None:
    fixture = build_fixture(tmp_path, samples={"sample_a": [1]}, scope=None)
    write_raw(fixture, (1,), dtype="float32", values=(0.0, 1.0, 2.0, 3.0))

    result = run_preflight(fixture)

    assert result.returncode == 0
    assert "tasks=1" in result.stdout
    assert not get_sample_manifest_path(fixture.output_root, "sample_a").exists()
    assert not get_sample_input_qc_path(fixture.output_root, "sample_a").exists()
    assert not get_sample_normalization_bounds_path(
        fixture.output_root, "sample_a"
    ).exists()


def test_recalibrate_replaces_existing_bounds(tmp_path: Path) -> None:
    fixture = build_fixture(tmp_path, samples={"sample_a": [1]})
    write_raw(fixture, (1,))
    first = run_preflight(fixture)
    assert first.returncode == 0
    bounds_path = get_sample_normalization_bounds_path(fixture.output_root, "sample_a")
    original = bounds_path.read_text(encoding="utf-8")
    write_raw(fixture, (1,), values=(0, 100, 200, 250))

    reused = run_preflight(fixture)
    recalibrated = run_preflight(fixture, "--recalibrate")

    assert first.returncode == reused.returncode == recalibrated.returncode == 0
    assert bounds_path.read_text(encoding="utf-8") != original
