from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from pystar._io_paths import (
    get_sample_calibration_marker_path,
    get_sample_calibration_release_bounds_path,
    get_sample_calibration_release_manifest_path,
    get_sample_calibration_release_qc_path,
)
from pystar._sample_artifacts import NormalizationBoundsGroupKey
from pystar._sample_calibration_plan import (
    SampleCalibrationPlan,
    build_sample_calibration_plan,
)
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


@dataclass(frozen=True, slots=True)
class CandidatePublication:
    cfg: SimpleNamespace
    output_root: Path
    plan: SampleCalibrationPlan
    prior_snapshot: ReleaseSnapshot


def _write_reducer_inputs(cfg: SimpleNamespace) -> None:
    write_raw(cfg, 1, 1, 0, [0, 10, 20, 30], "uint8")
    write_raw(cfg, 2, 1, 0, [0, 40, 50, 60], "uint8")
    write_raw(cfg, 1, 2, 0, [0, 100, 200, 300], "uint16")
    write_raw(cfg, 2, 2, 0, [0, 400, 500, 600], "uint16")


def _run_complete_plan(
    cfg: SimpleNamespace, run_id: str, positions_per_shard: int
) -> SampleCalibrationPlan:
    plan = build_sample_calibration_plan(
        cfg,
        sample_id="sample_a",
        tasks=resolve_scheduled_tasks(cfg, "sample_a"),
        run_id=run_id,
        positions_per_shard=positions_per_shard,
    )
    for shard in plan.shards:
        _ = run_sample_calibration_shard(cfg, plan, shard)
    return plan


def _candidate_publication(tmp_path: Path, run_id: str) -> CandidatePublication:
    cfg = config(
        tmp_path,
        samples=(("sample_a", (1, 2)),),
        sequence=(normalizer("sample"),),
    )
    _write_reducer_inputs(cfg)
    output_root = Path(cfg.pipeline.output.directory)
    old_plan = _run_complete_plan(cfg, "old-run", 2)
    _ = reduce_sample_calibration_partials(cfg, old_plan, normalizer("sample"))
    candidate_plan = _run_complete_plan(cfg, run_id, 2)
    return CandidatePublication(
        cfg=cfg,
        output_root=output_root,
        plan=candidate_plan,
        prior_snapshot=_snapshot_release(output_root, "old-run"),
    )


def _snapshot_release(output_root: Path, run_id: str) -> ReleaseSnapshot:
    return ReleaseSnapshot(
        marker=get_sample_calibration_marker_path(output_root, "sample_a").read_bytes(),
        manifest=get_sample_calibration_release_manifest_path(
            output_root, "sample_a", run_id
        ).read_bytes(),
        qc=get_sample_calibration_release_qc_path(
            output_root, "sample_a", run_id
        ).read_bytes(),
        bounds=get_sample_calibration_release_bounds_path(
            output_root, "sample_a", run_id
        ).read_bytes(),
    )


def _assert_release_snapshot(output_root: Path, snapshot: ReleaseSnapshot) -> None:
    assert (
        get_sample_calibration_marker_path(output_root, "sample_a").read_bytes()
        == snapshot.marker
    )
    assert (
        get_sample_calibration_release_manifest_path(
            output_root, "sample_a", "old-run"
        ).read_bytes()
        == snapshot.manifest
    )
    assert (
        get_sample_calibration_release_qc_path(
            output_root, "sample_a", "old-run"
        ).read_bytes()
        == snapshot.qc
    )
    assert (
        get_sample_calibration_release_bounds_path(
            output_root, "sample_a", "old-run"
        ).read_bytes()
        == snapshot.bounds
    )
    marker = load_sample_calibration_marker(output_root, "sample_a")
    assert marker.run_id == "old-run"
    _ = load_sample_calibration_release_artifacts(
        output_root, "sample_a", _required_groups()
    )


def _assert_candidate_release_absent(output_root: Path, run_id: str) -> None:
    assert not get_sample_calibration_release_manifest_path(
        output_root, "sample_a", run_id
    ).exists()
    assert not get_sample_calibration_release_qc_path(
        output_root, "sample_a", run_id
    ).exists()
    assert not get_sample_calibration_release_bounds_path(
        output_root, "sample_a", run_id
    ).exists()


def _required_groups() -> tuple[NormalizationBoundsGroupKey, ...]:
    return (
        NormalizationBoundsGroupKey(round_id=1, channel_id=0),
        NormalizationBoundsGroupKey(round_id=2, channel_id=0),
    )


def _partial_dir(output_root: Path, plan: SampleCalibrationPlan) -> Path:
    return plan.partial_path(output_root, plan.shards[0]).parent


@pytest.mark.parametrize(
    ("entry_name", "make_entry"),
    (
        ("stale.tmp", lambda path: path.write_text("stale", encoding="utf-8")),
        ("unexpected.json", lambda path: path.write_text("{}", encoding="utf-8")),
        ("unexpected_dir", lambda path: path.mkdir()),
    ),
)
def test_reducer_rejects_unexpected_direct_partial_directory_entry(
    tmp_path: Path,
    entry_name: str,
    make_entry: Callable[[Path], None],
) -> None:
    publication = _candidate_publication(tmp_path, f"bad-{entry_name}")
    make_entry(_partial_dir(publication.output_root, publication.plan) / entry_name)

    with pytest.raises(ValueError, match="unexpected sample calibration partial"):
        _ = reduce_sample_calibration_partials(
            publication.cfg, publication.plan, normalizer("sample")
        )

    _assert_release_snapshot(publication.output_root, publication.prior_snapshot)
    _assert_candidate_release_absent(publication.output_root, publication.plan.run_id)


def test_reducer_rejects_unexpected_direct_partial_symlink(tmp_path: Path) -> None:
    publication = _candidate_publication(tmp_path, "bad-symlink")
    partial_dir = _partial_dir(publication.output_root, publication.plan)
    source = publication.plan.partial_path(
        publication.output_root, publication.plan.shards[0]
    )
    try:
        (partial_dir / "unexpected_link").symlink_to(source)
    except OSError as exc:
        pytest.skip(f"symlink unsupported: {exc}")

    with pytest.raises(ValueError, match="unexpected sample calibration partial"):
        _ = reduce_sample_calibration_partials(
            publication.cfg, publication.plan, normalizer("sample")
        )

    _assert_release_snapshot(publication.output_root, publication.prior_snapshot)
    _assert_candidate_release_absent(publication.output_root, publication.plan.run_id)


def test_reducer_rejects_unexpected_direct_broken_partial_symlink(
    tmp_path: Path,
) -> None:
    publication = _candidate_publication(tmp_path, "bad-broken-symlink")
    partial_dir = _partial_dir(publication.output_root, publication.plan)
    try:
        (partial_dir / "broken_link").symlink_to(partial_dir / "missing_target")
    except OSError as exc:
        pytest.skip(f"symlink unsupported: {exc}")

    with pytest.raises(ValueError, match="unexpected sample calibration partial"):
        _ = reduce_sample_calibration_partials(
            publication.cfg, publication.plan, normalizer("sample")
        )

    _assert_release_snapshot(publication.output_root, publication.prior_snapshot)
    _assert_candidate_release_absent(publication.output_root, publication.plan.run_id)


def test_reducer_rejects_expected_partial_symlink(tmp_path: Path) -> None:
    publication = _candidate_publication(tmp_path, "bad-expected-symlink")
    expected = publication.plan.partial_path(
        publication.output_root, publication.plan.shards[0]
    )
    copy_path = tmp_path / "expected-copy.json"
    copy_path.write_bytes(expected.read_bytes())
    expected.unlink()
    try:
        expected.symlink_to(copy_path)
    except OSError as exc:
        pytest.skip(f"symlink unsupported: {exc}")

    with pytest.raises(ValueError, match="sample calibration partial"):
        _ = reduce_sample_calibration_partials(
            publication.cfg, publication.plan, normalizer("sample")
        )

    _assert_release_snapshot(publication.output_root, publication.prior_snapshot)
    _assert_candidate_release_absent(publication.output_root, publication.plan.run_id)


def test_reducer_rejects_already_authoritative_run_before_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = config(
        tmp_path,
        samples=(("sample_a", (1, 2)),),
        sequence=(normalizer("sample"),),
    )
    _write_reducer_inputs(cfg)
    output_root = Path(cfg.pipeline.output.directory)
    plan = _run_complete_plan(cfg, "same-run", 2)
    _ = reduce_sample_calibration_partials(cfg, plan, normalizer("sample"))
    snapshot = _snapshot_release(output_root, "same-run")
    write_attempts = {"manifest": 0}

    def fail_if_called(*_args, **_kwargs) -> None:
        write_attempts["manifest"] += 1
        raise OSError("same-run write should not be called")

    import pystar._sample_calibration_publication as publication_module

    monkeypatch.setattr(publication_module, "write_sample_manifest", fail_if_called)

    with pytest.raises(Exception) as exc_info:
        _ = reduce_sample_calibration_partials(cfg, plan, normalizer("sample"))

    assert exc_info.type.__name__ == "SampleCalibrationRunAlreadyAuthoritativeError"
    assert write_attempts["manifest"] == 0
    assert (
        get_sample_calibration_marker_path(output_root, "sample_a").read_bytes()
        == snapshot.marker
    )
    assert (
        get_sample_calibration_release_manifest_path(
            output_root, "sample_a", "same-run"
        ).read_bytes()
        == snapshot.manifest
    )
    assert (
        get_sample_calibration_release_qc_path(
            output_root, "sample_a", "same-run"
        ).read_bytes()
        == snapshot.qc
    )
    assert (
        get_sample_calibration_release_bounds_path(
            output_root, "sample_a", "same-run"
        ).read_bytes()
        == snapshot.bounds
    )
    _ = load_sample_calibration_release_artifacts(
        output_root, "sample_a", _required_groups()
    )
