from __future__ import annotations

from pathlib import Path

from launcher_test_helpers import (
    build_launcher_fixture,
    run_launcher,
    run_preparation,
    split_logged_argv,
)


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
    preparation = (fixture.submissions / "submission-1.sh").read_text(encoding="utf-8")
    assert "#SBATCH -J pystar_prepare" in preparation
    assert "#SBATCH --no-requeue" in preparation
    assert "scripts/prepare_pystar_slurm.sh" in preparation
    assert "scripts/preflight_samples.py" not in preparation
    assert "scripts/batch_pystar.py" not in preparation
    assert "PREPARATION_JOB_ID=81001" in result.stdout


def test_preparation_runs_preflights_then_submits_dependent_worker_array(
    tmp_path: Path,
) -> None:
    fixture = build_launcher_fixture(tmp_path)
    plan_output = "PLAN\t1\tsample\t1\t1\nSAMPLE\tsample_b\t1\t1\treuse"

    launch_result = run_launcher(
        fixture,
        "--sample",
        "sample_b",
        "--recalibrate",
        plan_output=plan_output,
    )

    assert launch_result.returncode == 0
    result = run_preparation(fixture, plan_output=plan_output)

    assert result.returncode == 0
    calls = [
        split_logged_argv(line)
        for line in fixture.call_log.read_text(encoding="utf-8").splitlines()
    ]
    plan_index = next(
        index
        for index, call in enumerate(calls)
        if any(arg.endswith("sample_calibration_jobs.py") for arg in call)
    )
    codebook_preflight_index = next(
        index
        for index, call in enumerate(calls)
        if any(arg.endswith("preflight_codebook.py") for arg in call)
    )
    assert "--sample" in calls[plan_index]
    assert "sample_b" in calls[plan_index]
    assert "--recalibrate" in calls[plan_index]
    assert plan_index < codebook_preflight_index
    submission = (fixture.submissions / "submission-2.sh").read_text(encoding="utf-8")
    assert "#SBATCH --array=1-1%128" in submission
    assert "--dependency=afterok:81001" in fixture.sbatch_log.read_text(
        encoding="utf-8"
    )
    assert "--kill-on-invalid-dep=yes" in fixture.sbatch_log.read_text(encoding="utf-8")
    assert "--sample sample_b" in submission
    assert "--recalibrate" in submission
    assert '--task_id "$SLURM_ARRAY_TASK_ID"' in submission
    assert "WORKER_JOB_ID=81002" in result.stdout


def test_preparation_stops_before_worker_submission_when_sample_preflight_fails(
    tmp_path: Path,
) -> None:
    fixture = build_launcher_fixture(tmp_path)

    launch_result = run_launcher(fixture)
    result = run_preparation(fixture, plan_status=7)

    assert launch_result.returncode == 0
    assert result.returncode != 0
    assert "preflight_codebook.py" not in fixture.call_log.read_text(encoding="utf-8")
    assert len(fixture.sbatch_log.read_text(encoding="utf-8").splitlines()) == 1


def test_launcher_rejects_unusable_preparation_job_id(tmp_path: Path) -> None:
    fixture = build_launcher_fixture(tmp_path)

    result = run_launcher(fixture, preparation_sbatch_output="not-a-job-id")

    assert result.returncode != 0
    assert len(fixture.sbatch_log.read_text(encoding="utf-8").splitlines()) == 1
