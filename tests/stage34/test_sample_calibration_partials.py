from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pystar._sample_calibration_plan import build_sample_calibration_plan
from pystar._sample_calibration_shards import SampleCalibrationShardError
from pystar._sample_calibration_shards import run_sample_calibration_shard
from pystar.sample_scheduler import preflight_samples

from sample_calibration_distributed_contract_helpers import (
    DTYPE_CODES,
    EXPECTED_NPZ_KEYS,
    INVOCATION_ID,
    SAMPLE_GROUPS,
    SAMPLE_ID,
    SAMPLE_POSITION_IDS,
    assert_only_shared_json,
    expected_bounds,
    expected_partial_path,
    expected_shared_payload,
    external_legacy_partial_dir,
    invocation_workspace,
    read_json,
    raw_path,
    sample_config,
    sample_plan,
    sample_tasks,
    shared_json_path,
    write_serial_raw_inputs,
)
from sample_scheduler_helpers import config, normalizer, write_raw


def test_calibration_plan_uses_deterministic_npz_filenames_and_group_order(
    tmp_path: Path,
) -> None:
    cfg = config(
        tmp_path,
        samples=(("sample_a", (3, 1, 2)), ("sample_b", (9,))),
        sequence=(normalizer("sample"),),
    )

    plan = build_sample_calibration_plan(
        cfg,
        sample_id=SAMPLE_ID,
        tasks=sample_tasks(cfg),
        invocation_id=INVOCATION_ID,
        positions_per_shard=2,
    )

    assert [task.position_id for task in plan.tasks] == [3, 1, 2]
    assert [(shard.shard_id, shard.position_ids) for shard in plan.shards] == [
        (1, (1, 2)),
        (2, (3,)),
    ]
    assert [
        expected_partial_path(tmp_path / "output", shard).relative_to(
            invocation_workspace(tmp_path / "output")
        )
        for shard in plan.shards
    ] == [Path("shard_0001.npz"), Path("shard_0002.npz")]
    assert plan.required_groups == SAMPLE_GROUPS


def test_complete_shard_writes_compact_invocation_private_success_npz(
    tmp_path: Path,
) -> None:
    cfg = sample_config(tmp_path)
    write_serial_raw_inputs(cfg)
    output_root = Path(cfg.pipeline.output.directory)
    plan = sample_plan(cfg)

    _ = run_sample_calibration_shard(cfg, plan, plan.shards[0])
    partial_path = expected_partial_path(output_root, plan.shards[0])

    assert partial_path.exists()
    with np.load(partial_path, allow_pickle=False) as arrays:
        assert tuple(arrays.files) == EXPECTED_NPZ_KEYS
        assert all(not arrays[name].dtype.hasobject for name in arrays.files)
        assert arrays["invocation_id"].item() == INVOCATION_ID
        assert arrays["sample_id"].item() == SAMPLE_ID
        assert arrays["shard_id"].item() == 1
        assert arrays["position_ids"].tolist() == [1]
        assert arrays["group_round_ids"].tolist() == [1, 2]
        assert arrays["group_channel_ids"].tolist() == [0, 0]
        assert arrays["group_dtype_codes"].tolist() == [
            DTYPE_CODES["uint8"],
            DTYPE_CODES["uint16"],
        ]
        assert arrays["histogram_offsets"].tolist() == [0, 256, 65_792]
        assert int(arrays["histogram_bins"].sum()) == 8
        assert arrays["path_position_ids"].tolist() == [1, 1]
        assert arrays["path_round_ids"].tolist() == [1, 2]
        assert arrays["path_channel_ids"].tolist() == [0, 0]
        assert len(arrays["source_paths"].tolist()) == 2
        assert not {"status", "error", "qc", "volumes", "pixel_count"}.intersection(
            arrays.files
        )
    assert not external_legacy_partial_dir(output_root).exists()


def test_shard_failure_raises_without_writing_failed_partial_artifact(
    tmp_path: Path,
) -> None:
    cfg = config(
        tmp_path,
        samples=(("sample_a", (1,)),),
        sequence=(normalizer("sample"),),
    )
    write_raw(cfg, 1, 1, 0, [0, 1, 2, 3], "float32")
    write_raw(cfg, 1, 2, 0, [0, 100, 200, 300], "uint16")
    output_root = Path(cfg.pipeline.output.directory)
    plan = sample_plan(cfg)

    with pytest.raises(SampleCalibrationShardError):
        _ = run_sample_calibration_shard(cfg, plan, plan.shards[0])

    assert not expected_partial_path(output_root, plan.shards[0]).exists()
    assert not external_legacy_partial_dir(output_root).exists()


def test_shard_rejects_empty_tiff_with_position_round_channel_context(
    tmp_path: Path,
) -> None:
    cfg = sample_config(tmp_path)
    write_serial_raw_inputs(cfg)
    output_root = Path(cfg.pipeline.output.directory)
    plan = sample_plan(cfg)
    raw_path(cfg, 1, 1).write_bytes(b"")

    with pytest.raises(SampleCalibrationShardError) as caught:
        _ = run_sample_calibration_shard(cfg, plan, plan.shards[0])

    error = caught.value
    assert error.sample_id == SAMPLE_ID
    assert error.shard_id == 1
    assert error.position_id == 1
    assert error.round_id == 1
    assert error.channel_id == 0
    assert "raw TIFF file is empty" in str(error)
    assert not expected_partial_path(output_root, plan.shards[0]).exists()


def test_failed_same_invocation_shard_retry_removes_stale_success_partial(
    tmp_path: Path,
) -> None:
    cfg = sample_config(tmp_path)
    write_serial_raw_inputs(cfg)
    output_root = Path(cfg.pipeline.output.directory)
    plan = sample_plan(cfg)
    partial_path = expected_partial_path(output_root, plan.shards[0])
    _ = run_sample_calibration_shard(cfg, plan, plan.shards[0])
    raw_path(cfg, 1, 1).write_bytes(b"")

    with pytest.raises(SampleCalibrationShardError):
        _ = run_sample_calibration_shard(cfg, plan, plan.shards[0])

    assert not partial_path.exists()


def test_shard_wraps_same_group_mixed_dtype_as_typed_shard_error(
    tmp_path: Path,
) -> None:
    cfg = sample_config(tmp_path)
    write_serial_raw_inputs(cfg)
    write_raw(cfg, 2, 1, 0, [0, 40, 50, 60], "uint16")
    output_root = Path(cfg.pipeline.output.directory)
    plan = build_sample_calibration_plan(
        cfg,
        sample_id=SAMPLE_ID,
        tasks=sample_tasks(cfg),
        invocation_id=INVOCATION_ID,
        positions_per_shard=2,
    )

    with pytest.raises(SampleCalibrationShardError) as caught:
        _ = run_sample_calibration_shard(cfg, plan, plan.shards[0])

    error = caught.value
    assert error.position_id == 2
    assert error.round_id == 1
    assert error.channel_id == 0
    assert "mixed dtype in group" in str(error)
    assert not expected_partial_path(output_root, plan.shards[0]).exists()


def test_local_sample_calibration_publishes_shared_json_without_partial_io(
    tmp_path: Path,
) -> None:
    cfg = sample_config(tmp_path)
    write_serial_raw_inputs(cfg)
    output_root = Path(cfg.pipeline.output.directory)

    _ = preflight_samples(cfg)
    shared_path = shared_json_path(output_root)

    assert read_json(shared_path) == expected_shared_payload(cfg)
    assert not (output_root / "sample_calibration_work").exists()
    assert not (output_root / "sample_calibration_runs").exists()
    assert_only_shared_json(output_root)
    assert [
        (record.round_id, record.channel_id, record.lower, record.upper, record.dtype)
        for record in expected_bounds(SAMPLE_POSITION_IDS)
    ] == [(1, 0, 7.5, 42.5, "uint8"), (2, 0, 75.0, 425.0, "uint16")]
