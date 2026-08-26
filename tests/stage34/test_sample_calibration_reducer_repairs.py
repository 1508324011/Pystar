from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest

from pystar._io_paths import (
    get_sample_calibration_marker_path,
    get_sample_calibration_partial_path,
    get_sample_calibration_release_bounds_path,
    get_sample_calibration_release_manifest_path,
    get_sample_calibration_release_qc_path,
)
from pystar._sample_artifacts import NormalizationBoundsGroupKey
from pystar._sample_calibration_plan import build_sample_calibration_plan
from pystar._sample_calibration_reducer import reduce_sample_calibration_partials
from pystar._sample_calibration_release import (
    load_sample_calibration_marker,
    load_sample_calibration_release_artifacts,
)
from pystar._sample_calibration_shards import run_sample_calibration_shard
from pystar.sample_scheduler import resolve_scheduled_tasks

from sample_scheduler_helpers import config, normalizer, write_raw


@dataclass(frozen=True, slots=True)
class ReleaseSnapshot:
    marker: bytes
    manifest: bytes
    qc: bytes
    bounds: bytes


def _write_reducer_inputs(cfg) -> None:
    write_raw(cfg, 1, 1, 0, [0, 10, 20, 30], "uint8")
    write_raw(cfg, 2, 1, 0, [0, 40, 50, 60], "uint8")
    write_raw(cfg, 1, 2, 0, [0, 100, 200, 300], "uint16")
    write_raw(cfg, 2, 2, 0, [0, 400, 500, 600], "uint16")


def _complete_plan(tmp_path: Path, run_id: str, positions_per_shard: int) -> tuple:
    cfg = config(
        tmp_path,
        samples=(("sample_a", (1, 2)),),
        sequence=(normalizer("sample"),),
    )
    _write_reducer_inputs(cfg)
    plan = build_sample_calibration_plan(
        cfg,
        sample_id="sample_a",
        tasks=resolve_scheduled_tasks(cfg, "sample_a"),
        run_id=run_id,
        positions_per_shard=positions_per_shard,
    )
    for shard in plan.shards:
        _ = run_sample_calibration_shard(cfg, plan, shard)
    return cfg, plan


def _snapshot_release(
    output_root: Path, sample_id: str, run_id: str
) -> ReleaseSnapshot:
    return ReleaseSnapshot(
        marker=get_sample_calibration_marker_path(output_root, sample_id).read_bytes(),
        manifest=get_sample_calibration_release_manifest_path(
            output_root, sample_id, run_id
        ).read_bytes(),
        qc=get_sample_calibration_release_qc_path(
            output_root, sample_id, run_id
        ).read_bytes(),
        bounds=get_sample_calibration_release_bounds_path(
            output_root, sample_id, run_id
        ).read_bytes(),
    )


def _assert_release_snapshot(
    output_root: Path, sample_id: str, run_id: str, snapshot: ReleaseSnapshot
) -> None:
    assert (
        get_sample_calibration_marker_path(output_root, sample_id).read_bytes()
        == snapshot.marker
    )
    assert (
        get_sample_calibration_release_manifest_path(
            output_root, sample_id, run_id
        ).read_bytes()
        == snapshot.manifest
    )
    assert (
        get_sample_calibration_release_qc_path(
            output_root, sample_id, run_id
        ).read_bytes()
        == snapshot.qc
    )
    assert (
        get_sample_calibration_release_bounds_path(
            output_root, sample_id, run_id
        ).read_bytes()
        == snapshot.bounds
    )
    marker = load_sample_calibration_marker(output_root, sample_id)
    assert marker.run_id == run_id
    _ = load_sample_calibration_release_artifacts(
        output_root,
        sample_id,
        (
            NormalizationBoundsGroupKey(round_id=1, channel_id=0),
            NormalizationBoundsGroupKey(round_id=2, channel_id=0),
        ),
    )


def _assert_new_run_not_authoritative(
    output_root: Path, sample_id: str, run_id: str
) -> None:
    marker = load_sample_calibration_marker(output_root, sample_id)
    assert marker.run_id != run_id


def test_reducer_rejects_unexpected_partial_file_before_publish(tmp_path: Path) -> None:
    cfg, plan = _complete_plan(tmp_path, "new-run", 1)
    output_root = Path(cfg.pipeline.output.directory)
    source = get_sample_calibration_partial_path(output_root, "sample_a", "new-run", 1)
    unexpected = get_sample_calibration_partial_path(
        output_root, "sample_a", "new-run", 4
    )
    unexpected.write_bytes(source.read_bytes())

    with pytest.raises(ValueError, match="unexpected sample calibration partial"):
        _ = reduce_sample_calibration_partials(cfg, plan, normalizer("sample"))

    assert not get_sample_calibration_marker_path(output_root, "sample_a").exists()
    assert not get_sample_calibration_release_manifest_path(
        output_root, "sample_a", "new-run"
    ).exists()


@pytest.mark.parametrize(
    "failure_stage",
    (
        "release_manifest",
        "release_qc",
        "release_bounds",
        "flat_manifest",
        "flat_qc",
        "flat_bounds",
        "marker",
    ),
)
def test_publish_failure_preserves_old_marker_and_release(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_stage: str,
) -> None:
    cfg, old_plan = _complete_plan(tmp_path, "old-run", 2)
    output_root = Path(cfg.pipeline.output.directory)
    _ = reduce_sample_calibration_partials(cfg, old_plan, normalizer("sample"))
    snapshot = _snapshot_release(output_root, "sample_a", "old-run")
    _install_publication_failure(monkeypatch, failure_stage)
    bad_plan = build_sample_calibration_plan(
        cfg,
        sample_id="sample_a",
        tasks=resolve_scheduled_tasks(cfg, "sample_a"),
        run_id="new-run",
        positions_per_shard=2,
    )
    for shard in bad_plan.shards:
        _ = run_sample_calibration_shard(cfg, bad_plan, shard)

    with pytest.raises(OSError, match=failure_stage):
        _ = reduce_sample_calibration_partials(cfg, bad_plan, normalizer("sample"))

    _assert_release_snapshot(output_root, "sample_a", "old-run", snapshot)
    _assert_new_run_not_authoritative(output_root, "sample_a", "new-run")
    assert not get_sample_calibration_release_manifest_path(
        output_root, "sample_a", "new-run"
    ).exists()
    assert not get_sample_calibration_release_qc_path(
        output_root, "sample_a", "new-run"
    ).exists()
    assert not get_sample_calibration_release_bounds_path(
        output_root, "sample_a", "new-run"
    ).exists()


def _install_publication_failure(
    monkeypatch: pytest.MonkeyPatch, failure_stage: str
) -> None:
    import pystar._sample_calibration_publication as publication_module

    call_counts = {"manifest": 0, "qc": 0, "bounds": 0}

    def fail(stage: str) -> None:
        raise OSError(stage)

    original_manifest: Callable[..., None] = publication_module.write_sample_manifest
    original_qc: Callable[..., None] = publication_module.write_sample_input_qc_tsv
    original_bounds: Callable[..., None] = publication_module.write_normalization_bounds
    original_marker: Callable[..., None] = (
        publication_module.write_sample_calibration_marker
    )

    def write_manifest(*args, **kwargs) -> None:
        call_counts["manifest"] += 1
        if failure_stage == "release_manifest" and call_counts["manifest"] == 1:
            fail(failure_stage)
        if failure_stage == "flat_manifest" and call_counts["manifest"] == 2:
            fail(failure_stage)
        original_manifest(*args, **kwargs)

    def write_qc(*args, **kwargs) -> None:
        call_counts["qc"] += 1
        if failure_stage == "release_qc" and call_counts["qc"] == 1:
            fail(failure_stage)
        if failure_stage == "flat_qc" and call_counts["qc"] == 2:
            fail(failure_stage)
        original_qc(*args, **kwargs)

    def write_bounds(*args, **kwargs) -> None:
        call_counts["bounds"] += 1
        if failure_stage == "release_bounds" and call_counts["bounds"] == 1:
            fail(failure_stage)
        if failure_stage == "flat_bounds" and call_counts["bounds"] == 2:
            fail(failure_stage)
        original_bounds(*args, **kwargs)

    def write_marker(*args, **kwargs) -> None:
        if failure_stage == "marker":
            fail(failure_stage)
        original_marker(*args, **kwargs)

    monkeypatch.setattr(publication_module, "write_sample_manifest", write_manifest)
    monkeypatch.setattr(publication_module, "write_sample_input_qc_tsv", write_qc)
    monkeypatch.setattr(publication_module, "write_normalization_bounds", write_bounds)
    monkeypatch.setattr(
        publication_module, "write_sample_calibration_marker", write_marker
    )
