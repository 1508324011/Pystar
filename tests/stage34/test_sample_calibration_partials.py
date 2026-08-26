from __future__ import annotations

import json
from pathlib import Path

import pytest

from pystar._io_paths import get_sample_calibration_partial_path
from pystar._sample_calibration_partials import load_sample_calibration_partial
from pystar._sample_calibration_plan import build_sample_calibration_plan
from pystar._sample_calibration_shards import (
    SampleCalibrationShardError,
    run_sample_calibration_shard,
)
from pystar.sample_scheduler import resolve_scheduled_tasks

from sample_scheduler_helpers import config, normalizer, write_raw


def _write_uint_raw_inputs(cfg) -> None:
    for task in cfg.dataset.sample_tasks:
        write_raw(cfg, task.position_id, 1, 0, [0, 10, 20, 30], "uint8")
        write_raw(cfg, task.position_id, 2, 0, [0, 100, 200, 300], "uint16")


def test_sample_calibration_plan_is_deterministic_and_sample_isolated(
    tmp_path: Path,
) -> None:
    cfg = config(
        tmp_path,
        samples=(("sample_a", (3, 1, 2)), ("sample_b", (9,))),
        sequence=(normalizer("sample"),),
    )

    plan = build_sample_calibration_plan(
        cfg,
        sample_id="sample_a",
        tasks=tuple(
            task
            for task in resolve_scheduled_tasks(cfg)
            if task.sample_id == "sample_a"
        ),
        run_id="opaque-run",
        positions_per_shard=2,
    )

    assert [task.position_id for task in plan.tasks] == [3, 1, 2]
    assert [(shard.shard_id, shard.position_ids) for shard in plan.shards] == [
        (1, (1, 2)),
        (2, (3,)),
    ]
    assert plan.required_groups == ((1, 0), (2, 0))
    assert plan.sample_id == "sample_a"


def test_complete_shard_writes_exact_histograms_without_raw_pixels(
    tmp_path: Path,
) -> None:
    cfg = config(
        tmp_path,
        samples=(("sample_a", (1, 2)),),
        sequence=(normalizer("sample"),),
    )
    _write_uint_raw_inputs(cfg)
    plan = build_sample_calibration_plan(
        cfg,
        sample_id="sample_a",
        tasks=resolve_scheduled_tasks(cfg, "sample_a"),
        run_id="opaque-run",
        positions_per_shard=1,
    )

    partial = run_sample_calibration_shard(cfg, plan, plan.shards[0])
    partial_path = get_sample_calibration_partial_path(
        tmp_path / "output", "sample_a", "opaque-run", 1
    )
    payload = json.loads(partial_path.read_text(encoding="utf-8"))

    assert partial.status == "complete"
    assert partial.position_ids == (1,)
    assert [(group.key.round_id, group.key.channel_id) for group in partial.groups] == [
        (1, 0),
        (2, 0),
    ]
    assert len(partial.groups[0].bins) == 256
    assert len(partial.groups[1].bins) == 65536
    assert sum(partial.groups[0].bins) == partial.groups[0].pixel_count
    assert sum(partial.groups[1].bins) == partial.groups[1].pixel_count
    assert "raw_pixels" not in payload


def test_partial_loader_rejects_malformed_histogram_bins(tmp_path: Path) -> None:
    partial_path = get_sample_calibration_partial_path(
        tmp_path / "output", "sample_a", "opaque-run", 1
    )
    partial_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path.write_text(
        json.dumps(
            {
                "schema": "pystar.sample_calibration_partial",
                "schema_version": 1,
                "run_id": "opaque-run",
                "sample_id": "sample_a",
                "shard_id": 1,
                "position_ids": [1],
                "status": "complete",
                "error": "",
                "volumes": [
                    {
                        "sample_id": "sample_a",
                        "position_id": 1,
                        "round_id": 1,
                        "channel_id": 0,
                        "source_path": "/tmp/source.tif",
                        "status": "readable",
                        "dtype": "uint8",
                        "pixel_count": 4,
                        "error": "",
                    }
                ],
                "groups": [
                    {
                        "key": {"round_id": 1, "channel_id": 0},
                        "dtype": "uint8",
                        "bins": [4],
                        "pixel_count": 4,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        _ = load_sample_calibration_partial(partial_path)


def test_failed_shard_writes_failed_partial_without_groups(tmp_path: Path) -> None:
    cfg = config(
        tmp_path,
        samples=(("sample_a", (1,)),),
        sequence=(normalizer("sample"),),
    )
    write_raw(cfg, 1, 1, 0, [0, 1, 2, 3], "float32")
    write_raw(cfg, 1, 2, 0, [0, 100, 200, 300], "uint16")
    plan = build_sample_calibration_plan(
        cfg,
        sample_id="sample_a",
        tasks=resolve_scheduled_tasks(cfg, "sample_a"),
        run_id="opaque-run",
        positions_per_shard=1,
    )

    with pytest.raises(SampleCalibrationShardError):
        _ = run_sample_calibration_shard(cfg, plan, plan.shards[0])
    failed = load_sample_calibration_partial(
        get_sample_calibration_partial_path(
            tmp_path / "output", "sample_a", "opaque-run", 1
        )
    )

    assert failed.status == "failed"
    assert failed.error
    assert failed.groups == ()
