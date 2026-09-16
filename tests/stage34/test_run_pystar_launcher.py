from __future__ import annotations

from pathlib import Path

from launcher_test_helpers import (
    build_launcher_fixture,
    run_launcher,
    run_preparation,
    split_logged_argv,
)

PLAN_NONE = "PLAN\t1\tnone\t3\t2"
PLAN_SAMPLE_B = "PLAN\t1\tsample\t1\t1\nSAMPLE\tsample_b\t1\t1"


def _logged_calls(fixture) -> list[list[str]]:
    return [
        split_logged_argv(line)
        for line in fixture.call_log.read_text(encoding="utf-8").splitlines()
    ]


def _sbatch_lines(fixture) -> list[list[str]]:
    return [
        split_logged_argv(line)
        for line in fixture.sbatch_log.read_text(encoding="utf-8").splitlines()
    ]


def _submission(fixture, index: int) -> str:
    return (fixture.submissions / f"submission-{index}.sh").read_text(encoding="utf-8")


def test_launcher_submits_compute_preparation_without_login_preflight(
    tmp_path: Path,
) -> None:
    fixture = build_launcher_fixture(tmp_path)

    result = run_launcher(fixture)

    assert result.returncode == 0
    assert not fixture.call_log.exists()
    assert split_logged_argv(
        fixture.sbatch_log.read_text(encoding="utf-8").strip()
    ) == [
        "sbatch",
        "--parsable",
        "--kill-on-invalid-dep=yes",
    ]
    preparation = _submission(fixture, 1)
    assert "#SBATCH -J pystar_prepare" in preparation
    assert "#SBATCH --no-requeue" in preparation
    assert "scripts/prepare_pystar_slurm.sh" in preparation
    assert "scripts/preflight_samples.py" not in preparation
    assert "scripts/batch_pystar.py" not in preparation
    assert "PREPARATION_JOB_ID=81001" in result.stdout


def test_preparation_runs_plan_codebook_then_dependent_worker_array_for_none_scope(
    tmp_path: Path,
) -> None:
    fixture = build_launcher_fixture(tmp_path)
    launch_result = run_launcher(fixture, plan_output=PLAN_NONE)

    assert launch_result.returncode == 0
    result = run_preparation(fixture, plan_output=PLAN_NONE)

    assert result.returncode == 0
    calls = _logged_calls(fixture)
    plan_index = next(
        index
        for index, call in enumerate(calls)
        if any(arg.endswith("sample_calibration_jobs.py") for arg in call)
    )
    codebook_index = next(
        index
        for index, call in enumerate(calls)
        if any(arg.endswith("preflight_codebook.py") for arg in call)
    )
    assert plan_index < codebook_index
    assert len(_sbatch_lines(fixture)) == 2
    assert "--dependency=afterok:81001" in _sbatch_lines(fixture)[1]
    assert "#SBATCH --array=1-3%128" in _submission(fixture, 2)
    assert '--task_id "$SLURM_ARRAY_TASK_ID"' in _submission(fixture, 2)


def test_preparation_schedules_sample_calibration_before_worker_array(
    tmp_path: Path,
) -> None:
    fixture = build_launcher_fixture(tmp_path)
    launch_result = run_launcher(
        fixture, "--sample", "sample_b", plan_output=PLAN_SAMPLE_B
    )

    assert launch_result.returncode == 0
    result = run_preparation(fixture, plan_output=PLAN_SAMPLE_B)

    assert result.returncode == 0
    calls = _logged_calls(fixture)
    plan_call = next(call for call in calls if "plan" in call)
    assert "--sample" in plan_call
    assert "sample_b" in plan_call
    argvs = _sbatch_lines(fixture)
    assert len(argvs) == 6
    assert "--dependency=afterok:81001" in argvs[1]
    assert "--dependency=afternotok:81002" in argvs[2]
    assert "--dependency=afterok:81002" in argvs[3]
    assert "--dependency=afterany:81004" in argvs[4]
    assert "--dependency=afterok:81001:81004" in argvs[5]
    assert "--sample sample_b" in _submission(fixture, 2)
    assert "#SBATCH -J pystar_calib_clean" in _submission(fixture, 3)
    assert "sample_calibration_jobs.py cleanup" in _submission(fixture, 3)
    assert "--sample sample_b" in _submission(fixture, 3)
    assert "--invocation-id slurm-81001" in _submission(fixture, 3)
    assert "--sample sample_b" in _submission(fixture, 4)
    assert "sample_calibration_jobs.py cleanup" in _submission(fixture, 5)
    assert "--sample sample_b" in _submission(fixture, 6)


def test_preparation_stops_before_worker_submission_when_sample_plan_fails(
    tmp_path: Path,
) -> None:
    fixture = build_launcher_fixture(tmp_path)

    launch_result = run_launcher(fixture)
    result = run_preparation(fixture, plan_status=7)

    assert launch_result.returncode == 0
    assert result.returncode != 0
    assert "preflight_codebook.py" not in fixture.call_log.read_text(encoding="utf-8")
    assert len(fixture.sbatch_log.read_text(encoding="utf-8").splitlines()) == 1


def test_launcher_rejects_removed_recalibrate_flag(tmp_path: Path) -> None:
    fixture = build_launcher_fixture(tmp_path)

    result = run_launcher(fixture, "--recalibrate", plan_output=PLAN_NONE)

    assert result.returncode != 0


def test_launcher_rejects_unusable_preparation_job_id(tmp_path: Path) -> None:
    fixture = build_launcher_fixture(tmp_path)

    result = run_launcher(fixture, preparation_sbatch_output="not-a-job-id")

    assert result.returncode != 0
    assert len(fixture.sbatch_log.read_text(encoding="utf-8").splitlines()) == 1
