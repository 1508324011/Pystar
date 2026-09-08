from __future__ import annotations

import json
from pathlib import Path

import pytest

from pystar._sample_calibration_reducer import reduce_sample_calibration_partials

from sample_calibration_distributed_contract_helpers import (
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


def test_reducer_failure_cleans_workspace_and_creates_no_first_run_json(
    tmp_path: Path,
) -> None:
    cfg = sample_config(tmp_path)
    write_serial_raw_inputs(cfg)
    output_root = Path(cfg.pipeline.output.directory)
    plan = sample_plan(cfg)
    fixture = NpzFixture(cfg=cfg, output_root=output_root, plan=plan)
    _ = write_contract_npz_partial(fixture, plan.shards[0], "negative_bins")
    _ = write_contract_npz_partial(fixture, plan.shards[1])

    with pytest.raises((OSError, ValueError)):
        _ = reduce_sample_calibration_partials(
            cfg, plan, sample_normalization_spec(cfg)
        )

    assert not shared_json_path(output_root).exists()
    assert not invocation_workspace(output_root).exists()


def test_reducer_failure_preserves_existing_shared_json_byte_for_byte(
    tmp_path: Path,
) -> None:
    cfg = sample_config(tmp_path)
    write_serial_raw_inputs(cfg)
    output_root = Path(cfg.pipeline.output.directory)
    plan = sample_plan(cfg)
    shared_path = shared_json_path(output_root)
    shared_path.parent.mkdir(parents=True, exist_ok=True)
    old_payload = expected_shared_payload(cfg)
    shared_path.write_text(json.dumps(old_payload, sort_keys=True), encoding="utf-8")
    old_bytes = shared_path.read_bytes()
    fixture = NpzFixture(cfg=cfg, output_root=output_root, plan=plan)
    _ = write_contract_npz_partial(fixture, plan.shards[0], "wrong_sample")
    _ = write_contract_npz_partial(fixture, plan.shards[1])

    with pytest.raises((OSError, ValueError)):
        _ = reduce_sample_calibration_partials(
            cfg, plan, sample_normalization_spec(cfg)
        )

    assert shared_path.read_bytes() == old_bytes
    assert read_json(shared_path) == old_payload
    assert not invocation_workspace(output_root).exists()
