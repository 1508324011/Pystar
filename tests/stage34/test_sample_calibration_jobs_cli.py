from __future__ import annotations

from pathlib import Path
import subprocess
import sys
from typing import TYPE_CHECKING

from preflight_cli_helpers import PROJECT_ROOT, build_fixture

sys.path.insert(0, str(PROJECT_ROOT))

if TYPE_CHECKING:
    from pystar._sample_artifacts import NormalizationBoundsGroupKey


CALIBRATION_CLI = PROJECT_ROOT / "scripts" / "sample_calibration_jobs.py"


def _run_cli(config_path: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(CALIBRATION_CLI),
            *args,
            "--config",
            str(config_path),
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def _plan(config_path: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return _run_cli(
        config_path,
        "plan",
        "--run-id",
        "cli-run",
        "--positions-per-shard",
        "2",
        *args,
    )


def _required_groups() -> tuple[NormalizationBoundsGroupKey, ...]:
    from pystar._sample_artifacts import NormalizationBoundsGroupKey

    return (
        NormalizationBoundsGroupKey(round_id=1, channel_id=0),
        NormalizationBoundsGroupKey(round_id=2, channel_id=0),
    )


def _write_reusable_release(fixture, sample_id: str = "sample_a") -> None:
    from pystar._io_paths import (
        get_sample_calibration_marker_path,
        get_sample_calibration_release_bounds_path,
        get_sample_calibration_release_manifest_path,
        get_sample_calibration_release_qc_path,
    )
    from pystar._sample_artifacts import (
        NormalizationBounds,
        NormalizationBoundsGroup,
        NormalizationBoundsGroupKey,
        SampleInputQcTable,
        write_normalization_bounds,
        write_sample_input_qc_tsv,
    )
    from pystar._sample_calibration import (
        SampleManifest,
        SampleManifestVolume,
        write_sample_manifest,
    )
    from pystar._sample_calibration_release import (
        SampleCalibrationMarker,
        write_sample_calibration_marker,
    )

    run_id = "cli-run"
    manifest_path = get_sample_calibration_release_manifest_path(
        fixture.output_root, sample_id, run_id
    )
    qc_path = get_sample_calibration_release_qc_path(
        fixture.output_root, sample_id, run_id
    )
    bounds_path = get_sample_calibration_release_bounds_path(
        fixture.output_root, sample_id, run_id
    )
    manifest = SampleManifest(
        schema_name="pystar.sample_manifest",
        schema_version=1,
        sample_id=sample_id,
        volumes=(
            SampleManifestVolume(
                sample_id=sample_id,
                position_id=1,
                round_id=1,
                channel_id=0,
                source_path="/tmp/sample_a_round1_ch0.tif",
            ),
            SampleManifestVolume(
                sample_id=sample_id,
                position_id=1,
                round_id=2,
                channel_id=0,
                source_path="/tmp/sample_a_round2_ch0.tif",
            ),
        ),
    )
    bounds = NormalizationBounds(
        schema_name="pystar.sample_normalization_bounds",
        schema_version=1,
        algorithm="integer_histogram_linear_v1",
        groups=(
            NormalizationBoundsGroup(
                key=NormalizationBoundsGroupKey(round_id=1, channel_id=0),
                dtype="uint8",
                lower=0.0,
                upper=1.0,
                pixel_count=4,
            ),
            NormalizationBoundsGroup(
                key=NormalizationBoundsGroupKey(round_id=2, channel_id=0),
                dtype="uint8",
                lower=0.0,
                upper=1.0,
                pixel_count=4,
            ),
        ),
    )
    write_sample_manifest(manifest_path, manifest)
    write_sample_input_qc_tsv(
        qc_path,
        SampleInputQcTable(
            columns=("sample_id", "position_id", "round_id", "channel_id"),
            rows=((sample_id, "1", "1", "0"),),
        ),
    )
    write_normalization_bounds(bounds_path, bounds)
    write_sample_calibration_marker(
        get_sample_calibration_marker_path(fixture.output_root, sample_id),
        SampleCalibrationMarker(
            schema_name="pystar.sample_calibration_marker",
            schema_version=1,
            sample_id=sample_id,
            run_id=run_id,
            status="complete",
            shard_count=1,
            manifest_path=str(manifest_path),
            qc_path=str(qc_path),
            bounds_path=str(bounds_path),
        ),
    )


def test_plan_reports_none_scope_without_tiff_reads(tmp_path: Path) -> None:
    fixture = build_fixture(tmp_path, scope=None)

    result = _plan(fixture.config_path)

    assert result.returncode == 0
    assert result.stdout == "PLAN\t1\tnone\t3\t2\n"
    assert result.stderr == ""


def test_plan_reports_position_scope_without_tiff_reads(tmp_path: Path) -> None:
    fixture = build_fixture(tmp_path, samples={"sample_a": [1]}, scope="position")

    result = _plan(fixture.config_path, "--sample", "sample_a")

    assert result.returncode == 0
    assert result.stdout == "PLAN\t1\tposition\t1\t1\n"
    assert result.stderr == ""


def test_sample_plan_calculates_counts_without_calibrating(tmp_path: Path) -> None:
    fixture = build_fixture(tmp_path)

    result = _plan(fixture.config_path)

    partial_root = fixture.output_root / "sample_calibration_runs"

    assert result.returncode == 0
    assert result.stdout.splitlines() == [
        "PLAN\t1\tsample\t3\t2",
        "SAMPLE\tsample_a\t2\t1\tcalibrate",
        "SAMPLE\tsample_b\t1\t1\tcalibrate",
    ]
    assert not partial_root.exists()


def test_sample_plan_reports_reuse_only_for_valid_marker_release(
    tmp_path: Path,
) -> None:
    fixture = build_fixture(tmp_path)
    _write_reusable_release(fixture)
    _write_reusable_release(fixture, "sample_b")

    result = _plan(fixture.config_path)

    assert result.returncode == 0
    assert result.stdout.splitlines() == [
        "PLAN\t1\tsample\t3\t2",
        "SAMPLE\tsample_a\t2\t1\treuse",
        "SAMPLE\tsample_b\t1\t1\treuse",
    ]


def test_sample_plan_fails_for_stale_reusable_marker(tmp_path: Path) -> None:
    fixture = build_fixture(tmp_path, samples={"sample_a": [1]})
    marker = fixture.output_root / "sample_sample_a_calibration_complete.json"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("{not-json", encoding="utf-8")

    result = _plan(fixture.config_path)

    assert result.returncode != 0
    assert result.stdout == ""


def test_shard_and_reduce_invoke_calibration_primitives_when_called(
    tmp_path: Path,
) -> None:
    from pystar._io_paths import get_sample_calibration_partial_path
    from pystar._sample_calibration_release import (
        load_sample_calibration_release_artifacts,
    )
    from preflight_cli_helpers import write_raw

    fixture = build_fixture(tmp_path, samples={"sample_a": [1, 2]})
    write_raw(fixture, (1, 2))
    for shard_id in (1, 2):
        shard_result = _run_cli(
            fixture.config_path,
            "shard",
            "--sample",
            "sample_a",
            "--run-id",
            "cli-run",
            "--positions-per-shard",
            "1",
            "--shard-id",
            str(shard_id),
        )
        assert shard_result.returncode == 0
        assert get_sample_calibration_partial_path(
            fixture.output_root, "sample_a", "cli-run", shard_id
        ).exists()

    reduce_result = _run_cli(
        fixture.config_path,
        "reduce",
        "--sample",
        "sample_a",
        "--run-id",
        "cli-run",
        "--positions-per-shard",
        "1",
    )

    assert reduce_result.returncode == 0
    release = load_sample_calibration_release_artifacts(
        fixture.output_root, "sample_a", _required_groups()
    )
    assert release.marker.run_id == "cli-run"
