from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest

from preflight_cli_helpers import (
    PROJECT_ROOT,
    build_fixture,
    load_sample_shared,
    sample_shared_files,
    write_raw,
)

CALIBRATION_CLI = PROJECT_ROOT / "scripts" / "sample_calibration_jobs.py"


def _run_cli(config_path: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(CALIBRATION_CLI),
            *args,
            "--config",
            str(config_path),
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


def _plan(config_path: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return _run_cli(
        config_path,
        "plan",
        "--invocation-id",
        "cli-invocation",
        "--positions-per-shard",
        "2",
        *args,
    )


def _records(stdout: str) -> list[list[str]]:
    return [line.split("\t") for line in stdout.splitlines() if line]


def test_plan_reports_none_scope_without_sample_calibration_rows(
    tmp_path: Path,
) -> None:
    fixture = build_fixture(tmp_path, scope=None)

    result = _plan(fixture.config_path)
    records = _records(result.stdout)

    assert result.returncode == 0
    assert records == [["PLAN", "1", "none", "3", "2"]]
    assert sample_shared_files(fixture) == []


def test_plan_reports_position_scope_without_sample_calibration_rows(
    tmp_path: Path,
) -> None:
    fixture = build_fixture(tmp_path, samples={"sample_a": [1]}, scope="position")

    result = _plan(fixture.config_path, "--sample", "sample_a")
    records = _records(result.stdout)

    assert result.returncode == 0
    assert records == [["PLAN", "1", "position", "1", "1"]]
    assert sample_shared_files(fixture) == []


def test_sample_plan_emits_current_records_without_action_column(
    tmp_path: Path,
) -> None:
    fixture = build_fixture(tmp_path)

    result = _plan(fixture.config_path)
    records = _records(result.stdout)

    assert result.returncode == 0
    assert records == [
        ["PLAN", "1", "sample", "3", "2"],
        ["SAMPLE", "sample_a", "2", "1"],
        ["SAMPLE", "sample_b", "1", "1"],
    ]


@pytest.mark.parametrize(
    "removed_args",
    (("--recalibrate",), ("--run-id", "legacy-run")),
)
def test_plan_rejects_removed_options(
    tmp_path: Path,
    removed_args: tuple[str, ...],
) -> None:
    fixture = build_fixture(tmp_path)

    result = _plan(fixture.config_path, *removed_args)

    assert result.returncode != 0


def test_cleanup_removes_invocation_workspace(tmp_path: Path) -> None:
    fixture = build_fixture(tmp_path)
    workspace = (
        fixture.output_root
        / "sample_calibration_work"
        / "cli-invocation"
        / "sample_sample_a"
    )
    workspace.mkdir(parents=True)
    (workspace / "partial.npz").write_bytes(b"partial")

    result = _run_cli(
        fixture.config_path,
        "cleanup",
        "--sample",
        "sample_a",
        "--invocation-id",
        "cli-invocation",
    )

    assert result.returncode == 0
    assert not workspace.exists()


def test_shard_reduce_publish_one_sample_shared_json(tmp_path: Path) -> None:
    fixture = build_fixture(tmp_path, samples={"sample_a": [1, 2]})
    write_raw(fixture, (1, 2))
    for shard_id in (1, 2):
        shard_result = _run_cli(
            fixture.config_path,
            "shard",
            "--sample",
            "sample_a",
            "--invocation-id",
            "cli-invocation",
            "--positions-per-shard",
            "1",
            "--shard-id",
            str(shard_id),
        )
        assert shard_result.returncode == 0

    reduce_result = _run_cli(
        fixture.config_path,
        "reduce",
        "--sample",
        "sample_a",
        "--invocation-id",
        "cli-invocation",
        "--positions-per-shard",
        "1",
    )

    assert reduce_result.returncode == 0
    assert sample_shared_files(fixture) == [
        fixture.output_root / "sample_shared" / "sample_a.json"
    ]
    payload = load_sample_shared(fixture, "sample_a")
    assert payload["schema"] == "pystar.sample_shared"
    assert payload["sample_id"] == "sample_a"


def test_cli_errors_exit_nonzero_without_message_contract(tmp_path: Path) -> None:
    fixture = build_fixture(tmp_path)

    result = _plan(fixture.config_path, "--sample", "missing_sample")

    assert result.returncode != 0
    assert sample_shared_files(fixture) == []
