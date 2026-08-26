from __future__ import annotations

from pathlib import Path

import pytest

from pystar._io_paths import (
    get_sample_calibration_release_manifest_path,
    get_sample_manifest_path,
)
from pystar._sample_calibration_release import load_sample_calibration_marker
from pystar._sample_calibration import write_sample_manifest
from pystar.preprocessing import SamplePreprocessingContext
from pystar.sample_scheduler import load_sample_manifest

from batch_worker_helpers import (
    cfg,
    install_worker_fakes,
    position_scope_cfg,
    run_main,
    sample_scope_cfg,
    write_sample_artifacts,
)


def test_downstream_stage_order_and_numeric_task_id_are_preserved(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Given: a controlled worker seam and a 1-based task ID selecting position 7.
    config = cfg(tmp_path)
    calls, contexts = install_worker_fakes(monkeypatch, config)

    # When: the current batch worker processes task 2.
    exit_code = run_main(monkeypatch, ["--task_id", "2"])

    # Then: all downstream stages see the same numeric position in order.
    assert exit_code == 0
    assert calls == [
        ("sanitize", 7, None),
        ("load", 7, None),
        ("register:loaded-7", 7, None),
        ("spot", 7, None),
        ("mine", 7, None),
        ("decode", 7, None),
    ]
    assert contexts == [None]


def test_full_mode_task_id_crosses_to_next_sample_with_context(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Given: full-mode task 3 is sample_b position 9 and artifacts are persisted.
    config = sample_scope_cfg(tmp_path)
    write_sample_artifacts(config, "sample_b", (9, 10))
    calls, contexts = install_worker_fakes(monkeypatch, config)

    # When: the batch worker resolves task 3 without --sample.
    exit_code = run_main(monkeypatch, ["--task_id", "3"])

    # Then: sample_b context is passed to the real DataSanitizer seam.
    assert exit_code == 0
    assert calls[0] == ("sanitize", 9, "sample_b")
    assert [call[1] for call in calls] == [9, 9, 9, 9, 9, 9]
    assert isinstance(contexts[0], SamplePreprocessingContext)
    assert contexts[0].sample_id == "sample_b"
    assert contexts[0].position_id == 9
    assert [binding.key.round_id for binding in contexts[0].raw_paths] == [1, 2]


def test_selected_sample_task_id_uses_local_order(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Given: sample_b local task 2 maps to global position 10.
    config = sample_scope_cfg(tmp_path)
    write_sample_artifacts(config, "sample_b", (9, 10))
    calls, contexts = install_worker_fakes(monkeypatch, config)

    # When: --sample narrows task indexing to that sample.
    exit_code = run_main(monkeypatch, ["--sample", "sample_b", "--task_id", "2"])

    # Then: the selected local order is used.
    assert exit_code == 0
    assert calls[0] == ("sanitize", 10, "sample_b")
    assert contexts[0].position_id == 10


def test_no_normalizer_worker_ignores_stale_sample_artifacts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Given: stale sample artifacts exist, but the selected config has no raw normalizer.
    config = cfg(tmp_path)
    write_sample_artifacts(config, "sample_b", (9, 10))
    manifest_path = get_sample_manifest_path(
        Path(config.pipeline.output.directory), "sample_b"
    )
    manifest_path.write_text("{not-json", encoding="utf-8")
    calls, contexts = install_worker_fakes(monkeypatch, config)

    # When: the worker runs without clip_percentile_normalize.
    exit_code = run_main(monkeypatch, ["--sample", "sample_b", "--task_id", "1"])

    # Then: stale sample artifacts are not consumed.
    assert exit_code == 0
    assert calls[0] == ("sanitize", 9, None)
    assert contexts == [None]


def test_position_scope_worker_ignores_stale_sample_bounds(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Given: a position-scope worker has a valid manifest and stale invalid bounds.
    config = position_scope_cfg(tmp_path)
    write_sample_artifacts(config, "sample_b", (9, 10))
    bounds_path = Path(config.pipeline.output.directory) / (
        "sample_sample_b_normalization_bounds.json"
    )
    bounds_path.write_text("{not-json", encoding="utf-8")
    calls, contexts = install_worker_fakes(monkeypatch, config)

    # When: the worker prepares a position-scope context.
    exit_code = run_main(monkeypatch, ["--sample", "sample_b", "--task_id", "1"])

    # Then: stale sample bounds are ignored and no sample bounds enter context.
    assert exit_code == 0
    assert calls[0] == ("sanitize", 9, "sample_b")
    assert contexts[0].sample_id == "sample_b"
    assert contexts[0].sample_bounds == ()


def test_unknown_selected_sample_fails_before_downstream(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Given: a valid config with no declared sample named missing_sample.
    config = sample_scope_cfg(tmp_path)
    calls, _contexts = install_worker_fakes(monkeypatch, config)

    # When: the selected sample is unknown.
    exit_code = run_main(monkeypatch, ["--sample", "missing_sample", "--task_id", "1"])

    # Then: no downstream stage starts.
    assert exit_code == 1
    assert calls == []


@pytest.mark.parametrize("task_id", ("0", "3"))
def test_selected_sample_task_id_range_fails_before_downstream(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    task_id: str,
) -> None:
    # Given: sample_b has exactly two local tasks.
    config = sample_scope_cfg(tmp_path)
    calls, _contexts = install_worker_fakes(monkeypatch, config)

    # When: the local task ID is zero or out of range.
    exit_code = run_main(monkeypatch, ["--sample", "sample_b", "--task_id", task_id])

    # Then: invalid local indexing is rejected before preprocessing.
    assert exit_code == 1
    assert calls == []


def test_missing_sample_artifacts_fail_before_downstream(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Given: sample-scope normalization is configured but artifacts are absent.
    config = sample_scope_cfg(tmp_path)
    calls, _contexts = install_worker_fakes(monkeypatch, config)

    # When: a task requiring sample artifacts is selected.
    exit_code = run_main(monkeypatch, ["--sample", "sample_b", "--task_id", "1"])

    # Then: artifact preflight fails before any downstream stage starts.
    assert exit_code == 1
    assert calls == []


def test_incomplete_sample_manifest_fails_before_downstream(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Given: the persisted manifest is missing round 2 for sample_b positions.
    config = sample_scope_cfg(tmp_path)
    write_sample_artifacts(config, "sample_b", (9, 10), include_round_2=False)
    calls, _contexts = install_worker_fakes(monkeypatch, config)

    # When: the worker tries to prepare sample context.
    exit_code = run_main(monkeypatch, ["--sample", "sample_b", "--task_id", "1"])

    # Then: incomplete manifest data is rejected before stage execution.
    assert exit_code == 1
    assert calls == []


@pytest.mark.parametrize(
    "worker_args",
    (["--task_id", "3"], ["--sample", "sample_b", "--task_id", "1"]),
)
def test_later_position_manifest_gap_fails_before_downstream(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    worker_args: list[str],
) -> None:
    # Given: current position 9 is complete, but later declared position 10 lost round 2.
    config = sample_scope_cfg(tmp_path)
    write_sample_artifacts(config, "sample_b", (9, 10))
    marker = load_sample_calibration_marker(
        Path(config.pipeline.output.directory), "sample_b"
    )
    manifest_path = get_sample_calibration_release_manifest_path(
        Path(config.pipeline.output.directory),
        "sample_b",
        marker.run_id,
    )
    manifest = load_sample_manifest(manifest_path)
    write_sample_manifest(
        manifest_path,
        manifest.model_copy(
            update={
                "volumes": tuple(
                    volume
                    for volume in manifest.volumes
                    if not (
                        volume.position_id == 10
                        and volume.round_id == 2
                        and volume.channel_id == 0
                    )
                )
            }
        ),
    )
    calls, _contexts = install_worker_fakes(monkeypatch, config)

    # When: the worker starts a task whose own manifest rows still look complete.
    exit_code = run_main(monkeypatch, worker_args)

    # Then: selected-sample manifest completeness is enforced before stage execution.
    assert exit_code == 1
    assert calls == []
