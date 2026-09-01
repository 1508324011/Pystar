from __future__ import annotations

from pathlib import Path

import pytest

from pystar._io_paths import (
    get_sample_calibration_marker_path,
    get_sample_calibration_release_bounds_path,
    get_sample_calibration_release_manifest_path,
)
from pystar._sample_artifacts import (
    NormalizationBoundsGroupKey,
    load_reusable_normalization_bounds,
)
from pystar._sample_calibration import (
    HistogramObservation,
    calibrate_histograms,
    histogram_for_pixels,
)
from pystar._sample_calibration_plan import build_sample_calibration_plan
from pystar._sample_calibration_reducer import reduce_sample_calibration_partials
from pystar._sample_calibration_release import load_sample_calibration_marker
from pystar._sample_calibration_shards import run_sample_calibration_shard
from pystar.sample_scheduler import resolve_scheduled_tasks

from sample_scheduler_helpers import config, normalizer, write_raw


def _write_serial_inputs(cfg) -> None:
    write_raw(cfg, 1, 1, 0, [0, 10, 20, 30], "uint8")
    write_raw(cfg, 2, 1, 0, [0, 40, 50, 60], "uint8")
    write_raw(cfg, 1, 2, 0, [0, 100, 200, 300], "uint16")
    write_raw(cfg, 2, 2, 0, [0, 400, 500, 600], "uint16")


def _expected_serial_bounds(cfg):
    observations: list[HistogramObservation] = []
    for position_id in (1, 2):
        for round_id, dtype in ((1, "uint8"), (2, "uint16")):
            values = (
                [0, 10, 20, 30]
                if (position_id, round_id) == (1, 1)
                else [0, 40, 50, 60]
                if (position_id, round_id) == (2, 1)
                else [0, 100, 200, 300]
                if (position_id, round_id) == (1, 2)
                else [0, 400, 500, 600]
            )
            import numpy as np

            histogram_dtype, histogram, pixel_count = histogram_for_pixels(
                np.asarray(values, dtype=dtype).reshape(1, 2, 2)
            )
            observations.append(
                HistogramObservation(
                    key=NormalizationBoundsGroupKey(round_id=round_id, channel_id=0),
                    dtype=histogram_dtype,
                    histogram=histogram,
                    pixel_count=pixel_count,
                )
            )
    return calibrate_histograms(tuple(observations), 25.0, 75.0)


def test_reducer_publishes_marker_backed_release_equal_to_serial(
    tmp_path: Path,
) -> None:
    cfg = config(
        tmp_path,
        samples=(("sample_a", (1, 2)),),
        sequence=(normalizer("sample"),),
    )
    _write_serial_inputs(cfg)
    plan = build_sample_calibration_plan(
        cfg,
        sample_id="sample_a",
        tasks=resolve_scheduled_tasks(cfg, "sample_a"),
        run_id="opaque-run",
        positions_per_shard=1,
    )
    for shard in reversed(plan.shards):
        _ = run_sample_calibration_shard(cfg, plan, shard)

    release = reduce_sample_calibration_partials(cfg, plan, normalizer("sample"))
    bounds = load_reusable_normalization_bounds(
        get_sample_calibration_release_bounds_path(
            tmp_path / "output", "sample_a", "opaque-run"
        ),
        required_groups=(
            NormalizationBoundsGroupKey(round_id=1, channel_id=0),
            NormalizationBoundsGroupKey(round_id=2, channel_id=0),
        ),
    )
    expected = _expected_serial_bounds(cfg)

    assert release.marker_path == get_sample_calibration_marker_path(
        tmp_path / "output", "sample_a"
    )
    assert get_sample_calibration_release_manifest_path(
        tmp_path / "output", "sample_a", "opaque-run"
    ).exists()
    assert [
        (group.lower, group.upper, group.dtype, group.pixel_count)
        for group in bounds.groups
    ] == [
        (group.lower, group.upper, group.dtype, group.pixel_count)
        for group in expected.groups
    ]
    marker = load_sample_calibration_marker(tmp_path / "output", "sample_a")
    assert marker.sample_id == "sample_a"
    assert marker.run_id == "opaque-run"
    assert marker.shard_count == 2
    assert marker.status == "complete"


def test_reducer_rejects_missing_expected_partial(tmp_path: Path) -> None:
    cfg = config(
        tmp_path,
        samples=(("sample_a", (1, 2)),),
        sequence=(normalizer("sample"),),
    )
    _write_serial_inputs(cfg)
    plan = build_sample_calibration_plan(
        cfg,
        sample_id="sample_a",
        tasks=resolve_scheduled_tasks(cfg, "sample_a"),
        run_id="opaque-run",
        positions_per_shard=1,
    )
    _ = run_sample_calibration_shard(cfg, plan, plan.shards[0])

    with pytest.raises(ValueError):
        _ = reduce_sample_calibration_partials(cfg, plan, normalizer("sample"))


def test_reducer_failure_keeps_prior_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = config(
        tmp_path,
        samples=(("sample_a", (1, 2)),),
        sequence=(normalizer("sample"),),
    )
    _write_serial_inputs(cfg)
    plan = build_sample_calibration_plan(
        cfg,
        sample_id="sample_a",
        tasks=resolve_scheduled_tasks(cfg, "sample_a"),
        run_id="opaque-run",
        positions_per_shard=2,
    )
    _ = run_sample_calibration_shard(cfg, plan, plan.shards[0])
    _ = reduce_sample_calibration_partials(cfg, plan, normalizer("sample"))
    marker_path = get_sample_calibration_marker_path(tmp_path / "output", "sample_a")
    old_marker = marker_path.read_bytes()

    bad_plan = build_sample_calibration_plan(
        cfg,
        sample_id="sample_a",
        tasks=resolve_scheduled_tasks(cfg, "sample_a"),
        run_id="bad-run",
        positions_per_shard=2,
    )
    _ = run_sample_calibration_shard(cfg, bad_plan, bad_plan.shards[0])

    def fail_marker(*_args, **_kwargs) -> None:
        raise OSError("marker write failed")

    import pystar._sample_calibration_publication as publication_module

    monkeypatch.setattr(
        publication_module, "write_sample_calibration_marker", fail_marker
    )
    with pytest.raises(OSError):
        _ = reduce_sample_calibration_partials(cfg, bad_plan, normalizer("sample"))

    assert marker_path.read_bytes() == old_marker
