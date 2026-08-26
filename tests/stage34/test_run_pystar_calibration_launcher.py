from __future__ import annotations

from pathlib import Path

import pytest

from launcher_test_helpers import (
    build_launcher_fixture,
    run_launcher,
    run_preparation,
    split_logged_argv,
)


PLAN_NONE = "PLAN\t1\tnone\t3\t2"
PLAN_POSITION = "PLAN\t1\tposition\t3\t2"
PLAN_ONE_CALIBRATE = "\n".join(
    ("PLAN\t1\tsample\t2\t1", "SAMPLE\tsample_a\t2\t2\tcalibrate")
)
PLAN_TWO_CALIBRATE = "\n".join(
    (
        "PLAN\t1\tsample\t3\t2",
        "SAMPLE\tsample_a\t2\t2\tcalibrate",
        "SAMPLE\tsample_b\t1\t1\tcalibrate",
    )
)
PLAN_MIXED = "\n".join(
    (
        "PLAN\t1\tsample\t3\t2",
        "SAMPLE\tsample_a\t2\t2\treuse",
        "SAMPLE\tsample_b\t1\t1\tcalibrate",
    )
)
PLAN_ALL_REUSE = "\n".join(
    (
        "PLAN\t1\tsample\t3\t2",
        "SAMPLE\tsample_a\t2\t2\treuse",
        "SAMPLE\tsample_b\t1\t1\treuse",
    )
)


def _prepare_with_plan(
    tmp_path: Path,
    plan_output: str,
    *args: str,
    sbatch_fail_on: int = 0,
    sbatch_invalid_on: int = 0,
):
    fixture = build_launcher_fixture(tmp_path)
    launch = run_launcher(fixture, *args, plan_output=plan_output)
    assert launch.returncode == 0
    result = run_preparation(
        fixture,
        plan_output=plan_output,
        sbatch_fail_on=sbatch_fail_on,
        sbatch_invalid_on=sbatch_invalid_on,
    )
    return fixture, result


def _sbatch_argvs(fixture) -> list[list[str]]:
    return [
        split_logged_argv(line)
        for line in fixture.sbatch_log.read_text(encoding="utf-8").splitlines()
    ]


def _pixi_argvs(fixture) -> list[list[str]]:
    return [
        split_logged_argv(line)
        for line in fixture.call_log.read_text(encoding="utf-8").splitlines()
    ]


def _submission(fixture, index: int) -> str:
    return (fixture.submissions / f"submission-{index}.sh").read_text(encoding="utf-8")


@pytest.mark.parametrize("plan_output", (PLAN_NONE, PLAN_POSITION, PLAN_ALL_REUSE))
def test_controller_submits_only_worker_for_non_sample_or_all_reuse(
    tmp_path: Path, plan_output: str
) -> None:
    fixture, result = _prepare_with_plan(tmp_path, plan_output)

    assert result.returncode == 0
    assert len(_sbatch_argvs(fixture)) == 2
    assert "#SBATCH --array=1-3%128" in _submission(fixture, 2)
    assert "--dependency=afterok:81001" in _sbatch_argvs(fixture)[1]
    assert "sample_calibration_jobs.py shard" not in _submission(fixture, 2)


def test_controller_submits_one_calibration_array_reducer_then_worker(
    tmp_path: Path,
) -> None:
    fixture, result = _prepare_with_plan(tmp_path, PLAN_ONE_CALIBRATE)

    assert result.returncode == 0
    argvs = _sbatch_argvs(fixture)
    assert len(argvs) == 4
    assert "--dependency=afterok:81001" in argvs[1]
    assert "--dependency=afterok:81002" in argvs[2]
    assert "--dependency=afterok:81001:81003" in argvs[3]
    assert "#SBATCH --array=1-2%4" in _submission(fixture, 2)
    assert '--shard-id "$SLURM_ARRAY_TASK_ID"' in _submission(fixture, 2)
    assert "sample_calibration_jobs.py reduce" in _submission(fixture, 3)
    assert "scripts/batch_pystar.py" in _submission(fixture, 4)


def test_controller_preserves_config_order_for_multiple_calibrations(
    tmp_path: Path,
) -> None:
    fixture, result = _prepare_with_plan(tmp_path, PLAN_TWO_CALIBRATE)

    assert result.returncode == 0
    argvs = _sbatch_argvs(fixture)
    assert len(argvs) == 6
    assert "--dependency=afterok:81001" in argvs[1]
    assert "--dependency=afterok:81002" in argvs[2]
    assert "--dependency=afterok:81001" in argvs[3]
    assert "--dependency=afterok:81004" in argvs[4]
    assert "--dependency=afterok:81001:81003:81005" in argvs[5]
    assert "--sample sample_a" in _submission(fixture, 2)
    assert "--sample sample_b" in _submission(fixture, 4)


def test_controller_mixed_reuse_depends_only_on_actual_reducers(tmp_path: Path) -> None:
    fixture, result = _prepare_with_plan(tmp_path, PLAN_MIXED)

    assert result.returncode == 0
    argvs = _sbatch_argvs(fixture)
    assert len(argvs) == 4
    assert "--dependency=afterok:81001:81003" in argvs[3]
    assert "--sample sample_b" in _submission(fixture, 2)
    assert "--sample sample_a" not in _submission(fixture, 2)


def test_selected_sample_and_recalibrate_are_forwarded(tmp_path: Path) -> None:
    fixture = build_launcher_fixture(tmp_path)
    launch = run_launcher(
        fixture,
        "--sample",
        "sample_b",
        "--recalibrate",
        plan_output="PLAN\t1\tsample\t1\t1\nSAMPLE\tsample_b\t1\t1\tcalibrate",
    )
    assert launch.returncode == 0
    result = run_preparation(
        fixture,
        plan_output="PLAN\t1\tsample\t1\t1\nSAMPLE\tsample_b\t1\t1\tcalibrate",
    )

    assert result.returncode == 0
    plan_call = next(call for call in _pixi_argvs(fixture) if "plan" in call)
    assert "--sample" in plan_call
    assert "sample_b" in plan_call
    assert "--recalibrate" in plan_call
    assert "--sample sample_b" in _submission(fixture, 2)
    assert "--recalibrate" in _submission(fixture, 3)
    assert "--sample sample_b" in _submission(fixture, 4)


def test_calibration_resource_controls_are_separate_from_worker_controls(
    tmp_path: Path,
) -> None:
    fixture = build_launcher_fixture(tmp_path)
    launch = run_launcher(
        fixture,
        "--calibration-cpus-per-task",
        "2",
        "--calibration-positions-per-shard",
        "3",
        "--calibration-max-concurrent-per-sample",
        "5",
        plan_output="PLAN\t1\tsample\t9\t1\nSAMPLE\tsample_a\t9\t3\tcalibrate",
    )
    assert launch.returncode == 0
    result = run_preparation(
        fixture,
        plan_output="PLAN\t1\tsample\t9\t1\nSAMPLE\tsample_a\t9\t3\tcalibrate",
    )

    assert result.returncode == 0
    assert "#SBATCH --cpus-per-task=2" in _submission(fixture, 2)
    assert "#SBATCH --array=1-3%5" in _submission(fixture, 2)
    assert "--positions-per-shard 3" in _submission(fixture, 2)
    assert "#SBATCH --cpus-per-task=2" in _submission(fixture, 3)
    assert "#SBATCH --cpus-per-task=4" in _submission(fixture, 4)
    assert "#SBATCH --array=1-9%128" in _submission(fixture, 4)


@pytest.mark.parametrize("plan_output", ("bad", "PLAN\t1\tsample\t3\t1"))
def test_controller_rejects_malformed_plan_before_codebook_or_children(
    tmp_path: Path, plan_output: str
) -> None:
    fixture, result = _prepare_with_plan(tmp_path, plan_output)

    assert result.returncode != 0
    assert "preflight_codebook.py" not in fixture.call_log.read_text(encoding="utf-8")
    assert len(_sbatch_argvs(fixture)) == 1


def test_controller_stops_before_children_on_plan_or_codebook_failure(
    tmp_path: Path,
) -> None:
    fixture = build_launcher_fixture(tmp_path)
    assert run_launcher(fixture).returncode == 0
    plan_failed = run_preparation(fixture, plan_status=8)
    assert plan_failed.returncode != 0
    assert len(_sbatch_argvs(fixture)) == 1

    codebook_root = tmp_path / "codebook"
    codebook_root.mkdir()
    fixture = build_launcher_fixture(codebook_root)
    assert run_launcher(fixture).returncode == 0
    codebook_failed = run_preparation(fixture, codebook_status=9)
    assert codebook_failed.returncode != 0
    assert len(_sbatch_argvs(fixture)) == 1


@pytest.mark.parametrize(
    ("failing_call", "expected_submissions"),
    ((2, 2), (3, 3), (4, 4)),
)
def test_controller_stops_on_child_sbatch_failure(
    tmp_path: Path, failing_call: int, expected_submissions: int
) -> None:
    fixture, result = _prepare_with_plan(
        tmp_path, PLAN_ONE_CALIBRATE, sbatch_fail_on=failing_call
    )

    assert result.returncode != 0
    assert len(_sbatch_argvs(fixture)) == expected_submissions


@pytest.mark.parametrize("invalid_call", (2, 3, 4))
def test_controller_rejects_invalid_child_job_id(
    tmp_path: Path, invalid_call: int
) -> None:
    fixture, result = _prepare_with_plan(
        tmp_path, PLAN_ONE_CALIBRATE, sbatch_invalid_on=invalid_call
    )

    assert result.returncode != 0
    assert "unusable" in result.stdout or "unusable" in result.stderr


def test_quoted_config_path_is_preserved_as_single_argument(tmp_path: Path) -> None:
    fixture = build_launcher_fixture(
        tmp_path, config_name="nested config/experiment file.yaml"
    )
    launch = run_launcher(fixture, plan_output=PLAN_NONE)
    assert launch.returncode == 0
    result = run_preparation(fixture, plan_output=PLAN_NONE)

    assert result.returncode == 0
    plan_call = next(call for call in _pixi_argvs(fixture) if "plan" in call)
    assert str(fixture.config_path.resolve()) in plan_call
