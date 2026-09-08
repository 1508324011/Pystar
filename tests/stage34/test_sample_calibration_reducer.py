from __future__ import annotations

from pathlib import Path

import pytest

from pystar._sample_calibration_reducer import reduce_sample_calibration_partials

from sample_calibration_distributed_contract_helpers import (
    assert_only_shared_json,
    expected_partial_path,
    expected_shared_payload,
    invocation_workspace,
    read_json,
    sample_config,
    sample_normalization_spec,
    sample_plan,
    shared_json_path,
    write_serial_raw_inputs,
)
from sample_calibration_npz_contract_helpers import (
    NpzFixture,
    write_contract_npz_partial,
)


def test_reducer_publishes_one_shared_json_equal_to_independent_serial_math(
    tmp_path: Path,
) -> None:
    cfg = sample_config(tmp_path)
    write_serial_raw_inputs(cfg)
    output_root = Path(cfg.pipeline.output.directory)
    plan = sample_plan(cfg)
    fixture = NpzFixture(cfg=cfg, output_root=output_root, plan=plan)
    for shard in reversed(plan.shards):
        _ = write_contract_npz_partial(fixture, shard)

    _ = reduce_sample_calibration_partials(cfg, plan, sample_normalization_spec(cfg))

    shared_path = shared_json_path(output_root)
    assert shared_path.exists()
    assert read_json(shared_path) == expected_shared_payload(cfg)
    assert_only_shared_json(output_root)
    assert not invocation_workspace(output_root).exists()


def test_reducer_ignores_unrelated_entries_and_reads_only_expected_shards(
    tmp_path: Path,
) -> None:
    cfg = sample_config(tmp_path)
    write_serial_raw_inputs(cfg)
    output_root = Path(cfg.pipeline.output.directory)
    plan = sample_plan(cfg)
    fixture = NpzFixture(cfg=cfg, output_root=output_root, plan=plan)
    for shard in plan.shards:
        _ = write_contract_npz_partial(fixture, shard)
    unrelated_dir = output_root / "unrelated" / "partial-cache"
    unrelated_dir.mkdir(parents=True, exist_ok=True)
    unrelated_path = unrelated_dir / "unrelated.tmp"
    unrelated_path.write_text("ignored", encoding="utf-8")

    _ = reduce_sample_calibration_partials(cfg, plan, sample_normalization_spec(cfg))

    shared_path = shared_json_path(output_root)
    assert shared_path.exists()
    assert read_json(shared_path) == expected_shared_payload(cfg)
    assert unrelated_path.read_text(encoding="utf-8") == "ignored"
    assert not invocation_workspace(output_root).exists()


def test_reducer_missing_expected_npz_shard_fails_without_publication(
    tmp_path: Path,
) -> None:
    cfg = sample_config(tmp_path)
    write_serial_raw_inputs(cfg)
    output_root = Path(cfg.pipeline.output.directory)
    plan = sample_plan(cfg)
    fixture = NpzFixture(cfg=cfg, output_root=output_root, plan=plan)
    _ = write_contract_npz_partial(fixture, plan.shards[0])

    with pytest.raises((OSError, ValueError)):
        _ = reduce_sample_calibration_partials(
            cfg, plan, sample_normalization_spec(cfg)
        )

    assert not shared_json_path(output_root).exists()
    assert not expected_partial_path(output_root, plan.shards[0]).exists()
    assert not invocation_workspace(output_root).exists()
