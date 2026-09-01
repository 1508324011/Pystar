from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest

from preflight_cli_helpers import (
    build_fixture,
    load_sample_shared,
    sample_shared_files,
    sample_shared_path,
    run_preflight,
    write_existing_sample_shared,
    write_raw,
)


def test_preflight_cli_help_exits_zero() -> None:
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
        timeout=60,
    )

    assert result.returncode == 0


def test_sample_preflight_writes_one_sample_shared_json_per_selected_sample(
    tmp_path: Path,
) -> None:
    fixture = build_fixture(tmp_path)
    write_raw(fixture, (1, 2, 3))

    result = run_preflight(fixture)

    assert result.returncode == 0
    assert sample_shared_files(fixture) == [
        sample_shared_path(fixture, "sample_a"),
        sample_shared_path(fixture, "sample_b"),
    ]
    assert load_sample_shared(fixture, "sample_a")["sample_id"] == "sample_a"
    assert load_sample_shared(fixture, "sample_b")["sample_id"] == "sample_b"


def test_selected_sample_preflight_limits_sample_shared_outputs(tmp_path: Path) -> None:
    fixture = build_fixture(tmp_path)
    write_raw(fixture, (1, 2, 3))

    result = run_preflight(fixture, "--sample", "sample_b")

    assert result.returncode == 0
    assert sample_shared_files(fixture) == [sample_shared_path(fixture, "sample_b")]


def test_sample_preflight_recomputes_existing_sample_shared_without_flag(
    tmp_path: Path,
) -> None:
    fixture = build_fixture(tmp_path, samples={"sample_a": [1]})
    write_raw(fixture, (1,))
    first = run_preflight(fixture)
    assert first.returncode == 0
    shared_path = sample_shared_path(fixture, "sample_a")
    assert shared_path.exists()
    original = shared_path.read_text(encoding="utf-8")
    write_raw(fixture, (1,), values=(0, 100, 200, 250))

    second = run_preflight(fixture)

    assert second.returncode == 0
    assert shared_path.read_text(encoding="utf-8") != original


def test_preflight_rejects_removed_recalibrate_flag(tmp_path: Path) -> None:
    fixture = build_fixture(tmp_path, samples={"sample_a": [1]})
    write_raw(fixture, (1,))

    result = run_preflight(fixture, "--recalibrate")

    assert result.returncode != 0


@pytest.mark.parametrize("scope", (None, "position"))
def test_none_and_position_scopes_do_not_create_sample_shared(
    tmp_path: Path,
    scope: str | None,
) -> None:
    fixture = build_fixture(tmp_path, samples={"sample_a": [1]}, scope=scope)
    write_existing_sample_shared(fixture, "sample_a")

    result = run_preflight(fixture)

    assert result.returncode == 0
    assert load_sample_shared(fixture, "sample_a") == {
        "schema": "pystar.sample_shared",
        "schema_version": 1,
        "sample_id": "sample_a",
        "positions": [],
    }


def test_preflight_rejects_unknown_sample_without_message_contract(
    tmp_path: Path,
) -> None:
    fixture = build_fixture(tmp_path)

    result = run_preflight(fixture, "--sample", "missing_sample")

    assert result.returncode != 0
    assert sample_shared_files(fixture) == []


@pytest.mark.parametrize("failure_kind", ("missing", "ambiguous", "unsupported"))
def test_preflight_rejects_invalid_raw_input_before_sample_shared(
    tmp_path: Path,
    failure_kind: str,
) -> None:
    pattern = (
        "round{round:03d}/Position{fov}/*ch{ch}.tif"
        if failure_kind == "ambiguous"
        else "round{round:03d}/Position{fov}/image_ch{ch}.tif"
    )
    fixture = build_fixture(
        tmp_path,
        samples={"sample_a": [1]},
        scope="sample",
        filename_pattern=pattern,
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
    assert sample_shared_files(fixture) == []
