from __future__ import annotations

from pathlib import Path

import pytest

from pystar._sample_calibration_partials import SampleCalibrationPartialReadError
from pystar._sample_calibration_reducer import reduce_sample_calibration_partials

from sample_calibration_distributed_contract_helpers import (
    invocation_workspace,
    sample_config,
    sample_normalization_spec,
    sample_plan,
    shared_json_path,
    write_serial_raw_inputs,
)
from sample_calibration_npz_contract_helpers import (
    FaultKind,
    NpzFixture,
    write_contract_npz_partial,
    write_truncated_npz_partial,
)


@pytest.mark.parametrize(
    "fault",
    (
        "malformed_shape",
        "negative_bins",
        "mixed_dtype",
        "wrong_invocation",
        "wrong_sample",
        "wrong_shard",
        "missing_schema_version",
        "extra_field",
        "schema_version_2",
        "float_shard_id",
        "scalar_group_round_ids",
        "float_group_round_ids",
        "short_group_channel_ids",
        "bad_offsets_start",
        "descending_offsets",
        "oversized_offsets",
        "short_uint8_histogram",
        "zero_pixel_histogram",
        "unknown_dtype_code",
        "scalar_source_paths",
        "short_source_paths",
        "object_source_paths",
        "non_utf8_source_path",
        "relative_source_path",
        "unresolved_source_path",
        "wrong_position_coverage",
        "wrong_path_round",
    ),
)
def test_reducer_rejects_malformed_npz_at_persisted_boundary(
    tmp_path: Path,
    fault: FaultKind,
) -> None:
    cfg = sample_config(tmp_path)
    write_serial_raw_inputs(cfg)
    output_root = Path(cfg.pipeline.output.directory)
    plan = sample_plan(cfg)
    fixture = NpzFixture(cfg=cfg, output_root=output_root, plan=plan)
    for shard in plan.shards:
        selected_fault = fault if shard.shard_id == 1 else "none"
        _ = write_contract_npz_partial(fixture, shard, selected_fault)

    with pytest.raises(SampleCalibrationPartialReadError):
        _ = reduce_sample_calibration_partials(
            cfg, plan, sample_normalization_spec(cfg)
        )

    assert not shared_json_path(output_root).exists()
    assert not invocation_workspace(output_root).exists()


def test_reducer_normalizes_truncated_npz_as_partial_read_error(
    tmp_path: Path,
) -> None:
    cfg = sample_config(tmp_path)
    write_serial_raw_inputs(cfg)
    output_root = Path(cfg.pipeline.output.directory)
    plan = sample_plan(cfg)
    fixture = NpzFixture(cfg=cfg, output_root=output_root, plan=plan)
    _ = write_truncated_npz_partial(fixture, plan.shards[0])
    _ = write_contract_npz_partial(fixture, plan.shards[1])

    with pytest.raises(SampleCalibrationPartialReadError):
        _ = reduce_sample_calibration_partials(
            cfg, plan, sample_normalization_spec(cfg)
        )

    assert not shared_json_path(output_root).exists()
    assert not invocation_workspace(output_root).exists()
