from __future__ import annotations

from pathlib import Path

import pytest

from batch_worker_helpers import (
    cfg,
    install_worker_fakes,
    position_scope_cfg,
    run_main,
    sample_scope_cfg,
)
from batch_worker_raw_helpers import (
    clean_output_files,
    output_files,
    write_corrupt_worker_raw,
    write_worker_raw,
)
from batch_worker_sample_shared_helpers import (
    sample_shared_path,
    write_malformed_sample_shared,
    write_sample_shared,
)


EXPECTED_STAGE_ORDER = [
    "preprocessing",
    "registration",
    "spot_finding",
    "signal_extraction",
    "decoding",
]


def test_downstream_stages_run_once_in_order_with_numeric_position(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config = cfg(tmp_path)
    recorder = install_worker_fakes(monkeypatch, config)

    exit_code = run_main(monkeypatch, ["--task_id", "2"])

    assert exit_code == 0
    assert recorder.stages == [(stage, 7) for stage in EXPECTED_STAGE_ORDER]
    assert (Path(config.pipeline.output.directory) / "worker-telemetry.json").exists()


def test_selected_sample_task_id_uses_sample_local_position_order(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config = cfg(tmp_path)
    recorder = install_worker_fakes(monkeypatch, config)

    exit_code = run_main(monkeypatch, ["--sample", "sample_b", "--task_id", "2"])

    assert exit_code == 0
    assert recorder.stages == [(stage, 10) for stage in EXPECTED_STAGE_ORDER]


def test_worker_rejects_removed_recalibrate_flag(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config = cfg(tmp_path)
    recorder = install_worker_fakes(monkeypatch, config)

    exit_code = run_main(monkeypatch, ["--recalibrate", "--task_id", "1"])

    assert exit_code != 0
    assert recorder.stages == []


@pytest.mark.parametrize(
    "worker_args",
    (
        ["--sample", "missing_sample", "--task_id", "1"],
        ["--task_id", "0"],
        ["--sample", "sample_b", "--task_id", "3"],
    ),
)
def test_worker_rejects_unresolvable_task_before_stage_setup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    worker_args: list[str],
) -> None:
    config = cfg(tmp_path)
    recorder = install_worker_fakes(monkeypatch, config)

    exit_code = run_main(monkeypatch, worker_args)

    assert exit_code != 0
    assert recorder.stages == []
    assert output_files(config) == []


@pytest.mark.parametrize(
    "case_name",
    ("missing", "malformed", "incomplete"),
)
def test_sample_scope_requires_strict_sample_shared_before_preprocessing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    case_name: str,
) -> None:
    config = sample_scope_cfg(tmp_path)
    if case_name == "malformed":
        write_malformed_sample_shared(config, "sample_b")
    if case_name == "incomplete":
        write_sample_shared(config, "sample_b", (9, 10), include_round_2=False)
    recorder = install_worker_fakes(monkeypatch, config)

    exit_code = run_main(monkeypatch, ["--sample", "sample_b", "--task_id", "1"])

    assert exit_code != 0
    assert recorder.stages == []


def test_sample_scope_uses_valid_sample_shared(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config = sample_scope_cfg(tmp_path)
    write_sample_shared(config, "sample_b", (9, 10))
    recorder = install_worker_fakes(monkeypatch, config)

    exit_code = run_main(monkeypatch, ["--sample", "sample_b", "--task_id", "1"])

    assert exit_code == 0
    assert recorder.stages == [(stage, 9) for stage in EXPECTED_STAGE_ORDER]


def test_none_scope_does_not_require_sample_shared(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config = cfg(tmp_path)
    write_malformed_sample_shared(config, "sample_b")
    recorder = install_worker_fakes(monkeypatch, config)

    exit_code = run_main(monkeypatch, ["--sample", "sample_b", "--task_id", "1"])

    assert exit_code == 0
    assert recorder.stages == [(stage, 9) for stage in EXPECTED_STAGE_ORDER]


def test_position_scope_uses_raw_tiffs_without_persisted_sample_state(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config = position_scope_cfg(tmp_path)
    write_worker_raw(config, 9, 1)
    write_worker_raw(config, 9, 2)
    recorder = install_worker_fakes(monkeypatch, config, real_preprocessing=True)

    assert not sample_shared_path(config, "sample_b").exists()

    exit_code = run_main(monkeypatch, ["--sample", "sample_b", "--task_id", "1"])

    assert exit_code == 0
    assert recorder.stages == [(stage, 9) for stage in EXPECTED_STAGE_ORDER]
    assert not sample_shared_path(config, "sample_b").exists()


@pytest.mark.parametrize(
    "failure_kind",
    ("missing", "ambiguous", "corrupt", "unsupported"),
)
def test_position_scope_rejects_invalid_raw_input_before_downstream_stages(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    failure_kind: str,
) -> None:
    config = position_scope_cfg(tmp_path)
    if failure_kind == "missing":
        write_worker_raw(config, 9, 1)
    elif failure_kind == "ambiguous":
        write_worker_raw(config, 9, 1)
        write_worker_raw(config, 9, 1, stem="other")
        write_worker_raw(config, 9, 2)
    elif failure_kind == "corrupt":
        write_corrupt_worker_raw(config, 9, 1)
        write_worker_raw(config, 9, 2)
    else:
        write_worker_raw(
            config,
            9,
            1,
            dtype="float32",
            values=(0.0, 1.0, 2.0, 3.0),
        )
        write_worker_raw(config, 9, 2)
    recorder = install_worker_fakes(monkeypatch, config, real_preprocessing=True)

    assert not sample_shared_path(config, "sample_b").exists()

    exit_code = run_main(monkeypatch, ["--sample", "sample_b", "--task_id", "1"])

    assert exit_code != 0
    assert recorder.stages == []
    assert clean_output_files(config, 9) == []
    assert not sample_shared_path(config, "sample_b").exists()


def test_explicit_matlab_configuration_invokes_shared_provider_seam(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config = cfg(tmp_path)
    recorder = install_worker_fakes(monkeypatch, config, matlab_enabled=True)

    exit_code = run_main(monkeypatch, ["--task_id", "1"])

    assert exit_code == 0
    assert recorder.matlab_owner_events == [
        ("from_config", 5),
        ("enter", None),
        ("exit", None),
    ]
    assert recorder.provider_owner_by_stage == [
        ("preprocessing", "fake-matlab-owner"),
        ("registration", "fake-matlab-owner"),
        ("spot_finding", "fake-matlab-owner"),
        ("signal_extraction", "fake-matlab-owner"),
    ]


def test_matlab_provider_failure_does_not_fall_back_to_native_stages(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config = cfg(tmp_path)
    recorder = install_worker_fakes(
        monkeypatch, config, matlab_enabled=True, matlab_failure=True
    )

    exit_code = run_main(monkeypatch, ["--task_id", "1"])

    assert exit_code != 0
    assert recorder.matlab_owner_events == [("from_config", 5)]
    assert recorder.stages == []
