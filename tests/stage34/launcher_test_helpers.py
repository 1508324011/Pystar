from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
from typing import Final

from launcher_stub_scripts import pixi_stub, sbatch_stub
from preflight_cli_helpers import PROJECT_ROOT, build_fixture


LAUNCHER: Final = PROJECT_ROOT / "scripts" / "run_pystar.sh"
ARG_DELIMITER: Final = "\x1f"


@dataclass(frozen=True, slots=True)
class LauncherFixture:
    workspace: Path
    config_path: Path
    call_log: Path
    sbatch_log: Path
    submissions: Path


def build_launcher_fixture(
    tmp_path: Path,
    *,
    config_name: str = "experiment.yaml",
) -> LauncherFixture:
    config_fixture = build_fixture(tmp_path)
    config_path = tmp_path / config_name
    if config_path != config_fixture.config_path:
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_bytes(config_fixture.config_path.read_bytes())
    workspace = tmp_path / "launcher-workspace"
    (workspace / "scripts").mkdir(parents=True)
    (workspace / "env").mkdir()
    _link_workspace_scripts(workspace)
    (workspace / "env" / "pixi.toml").symlink_to(PROJECT_ROOT / "env" / "pixi.toml")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    call_log = tmp_path / "pixi_calls.log"
    sbatch_log = tmp_path / "sbatch_calls.log"
    submissions = tmp_path / "submissions"
    submissions.mkdir()
    (bin_dir / "pixi").write_text(pixi_stub(), encoding="utf-8")
    (bin_dir / "pixi").chmod(0o755)
    (bin_dir / "sbatch").write_text(sbatch_stub(), encoding="utf-8")
    (bin_dir / "sbatch").chmod(0o755)
    return LauncherFixture(workspace, config_path, call_log, sbatch_log, submissions)


def _link_workspace_scripts(workspace: Path) -> None:
    for script_name in (
        "preflight_samples.py",
        "preflight_codebook.py",
        "batch_pystar.py",
        "prepare_pystar_slurm.sh",
        "sample_calibration_jobs.py",
    ):
        (workspace / "scripts" / script_name).symlink_to(
            PROJECT_ROOT / "scripts" / script_name
        )


def run_launcher(
    fixture: LauncherFixture,
    *args: str,
    preflight_status: int = 0,
    summary: str | None = None,
    preparation_sbatch_output: str = "81001;mock-cluster",
    worker_sbatch_output: str = "",
    plan_status: int = 0,
    plan_output: str = "PLAN\t1\tnone\t3\t2",
    codebook_status: int = 0,
    shard_status: int = 0,
    reduce_status: int = 0,
    sbatch_fail_on: int = 0,
    sbatch_fail_status: int = 17,
    sbatch_invalid_on: int = 0,
) -> subprocess.CompletedProcess[str]:
    environment = _fake_environment(
        fixture,
        preflight_status=preflight_status,
        summary=summary,
        preparation_sbatch_output=preparation_sbatch_output,
        worker_sbatch_output=worker_sbatch_output,
        plan_status=plan_status,
        plan_output=plan_output,
        codebook_status=codebook_status,
        shard_status=shard_status,
        reduce_status=reduce_status,
        sbatch_fail_on=sbatch_fail_on,
        sbatch_fail_status=sbatch_fail_status,
        sbatch_invalid_on=sbatch_invalid_on,
    )
    return subprocess.run(
        ["bash", str(LAUNCHER), str(fixture.config_path), *args],
        cwd=fixture.workspace,
        capture_output=True,
        text=True,
        check=False,
        env=environment,
        timeout=60,
    )


def run_preparation(
    fixture: LauncherFixture,
    *,
    preflight_status: int = 0,
    summary: str | None = None,
    worker_sbatch_output: str = "",
    plan_status: int = 0,
    plan_output: str = "PLAN\t1\tnone\t3\t2",
    codebook_status: int = 0,
    shard_status: int = 0,
    reduce_status: int = 0,
    sbatch_fail_on: int = 0,
    sbatch_fail_status: int = 17,
    sbatch_invalid_on: int = 0,
) -> subprocess.CompletedProcess[str]:
    environment = _fake_environment(
        fixture,
        preflight_status=preflight_status,
        summary=summary,
        preparation_sbatch_output="81001;mock-cluster",
        worker_sbatch_output=worker_sbatch_output,
        plan_status=plan_status,
        plan_output=plan_output,
        codebook_status=codebook_status,
        shard_status=shard_status,
        reduce_status=reduce_status,
        sbatch_fail_on=sbatch_fail_on,
        sbatch_fail_status=sbatch_fail_status,
        sbatch_invalid_on=sbatch_invalid_on,
    )
    environment["SLURM_JOB_ID"] = "81001"
    return subprocess.run(
        ["bash", str(fixture.submissions / "submission-1.sh")],
        cwd=fixture.workspace,
        capture_output=True,
        text=True,
        check=False,
        env=environment,
        timeout=60,
    )


def _fake_environment(
    fixture: LauncherFixture,
    *,
    preflight_status: int,
    summary: str | None,
    preparation_sbatch_output: str,
    worker_sbatch_output: str,
    plan_status: int,
    plan_output: str,
    codebook_status: int,
    shard_status: int,
    reduce_status: int,
    sbatch_fail_on: int,
    sbatch_fail_status: int,
    sbatch_invalid_on: int,
) -> dict[str, str]:
    environment = os.environ.copy()
    environment["PATH"] = f"{fixture.workspace.parent / 'bin'}:{environment['PATH']}"
    environment["CALL_LOG"] = str(fixture.call_log)
    environment["SBATCH_LOG"] = str(fixture.sbatch_log)
    environment["SUBMISSIONS"] = str(fixture.submissions)
    environment["PREFLIGHT_STATUS"] = str(preflight_status)
    environment["PREFLIGHT_SUMMARY"] = (
        summary or "SAMPLE_PREFLIGHT samples=2 tasks=3 selection=all"
    )
    environment["PREPARATION_SBATCH_OUTPUT"] = preparation_sbatch_output
    environment["WORKER_SBATCH_OUTPUT"] = worker_sbatch_output
    environment["PLAN_STATUS"] = str(plan_status)
    environment["PLAN_OUTPUT"] = plan_output
    environment["CODEBOOK_STATUS"] = str(codebook_status)
    environment["SHARD_STATUS"] = str(shard_status)
    environment["REDUCE_STATUS"] = str(reduce_status)
    environment["SBATCH_FAIL_ON"] = str(sbatch_fail_on)
    environment["SBATCH_FAIL_STATUS"] = str(sbatch_fail_status)
    environment["SBATCH_INVALID_ON"] = str(sbatch_invalid_on)
    return environment


def split_logged_argv(line: str) -> list[str]:
    return line.split(ARG_DELIMITER)
