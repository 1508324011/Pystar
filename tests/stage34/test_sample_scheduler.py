from __future__ import annotations

import json
from pathlib import Path

import pytest

from pystar._io_paths import (
    get_sample_input_qc_path,
    get_sample_manifest_path,
    get_sample_normalization_bounds_path,
)
from pystar._sample_artifacts import (
    NormalizationBoundsGroupKey,
    load_reusable_normalization_bounds,
)
import pystar._sample_preflight as sample_preflight_module
import pystar._sample_input_preflight as sample_input_preflight_module
from pystar.sample_scheduler import preflight_samples, resolve_scheduled_tasks

from sample_scheduler_helpers import config, normalizer, write_raw


def test_resolve_scheduled_tasks_preserves_sample_and_selected_order(
    tmp_path: Path,
) -> None:
    cfg = config(tmp_path)

    assert [
        (task.sample_id, task.position_id) for task in resolve_scheduled_tasks(cfg)
    ] == [
        ("sample_a", 1),
        ("sample_a", 2),
        ("sample_b", 3),
    ]
    assert [
        (task.sample_id, task.position_id)
        for task in resolve_scheduled_tasks(cfg, "sample_b")
    ] == [
        ("sample_b", 3),
    ]


def test_preflight_writes_exact_manifest_qc_and_pooled_integer_bounds(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cfg = config(
        tmp_path, samples=(("sample_a", (1, 2)),), sequence=(normalizer("sample"),)
    )
    source_paths: list[Path] = []
    for position_id, values in ((1, [0, 10, 20, 30]), (2, [0, 40, 50, 60])):
        source_paths.append(write_raw(cfg, position_id, 1, 0, values, "uint8"))
        write_raw(
            cfg,
            position_id,
            2,
            0,
            [0, 100, 200, 300] if position_id == 1 else [0, 400, 500, 600],
            "uint16",
        )

    read_paths: list[Path] = []
    real_imread = sample_input_preflight_module.tifffile.imread

    def recording_imread(path: str | Path):
        read_paths.append(Path(path))
        return real_imread(path)

    monkeypatch.setattr(
        sample_input_preflight_module.tifffile, "imread", recording_imread
    )

    result = preflight_samples(cfg)
    manifest = json.loads(result.samples[0].manifest_path.read_text(encoding="utf-8"))
    assert [entry["source_path"] for entry in manifest["volumes"]] == [
        str(source_paths[0]),
        str(
            source_paths[0].parent.parent.parent
            / "round002"
            / "Position1"
            / "image_ch0.tif"
        ),
        str(source_paths[1]),
        str(
            source_paths[1].parent.parent.parent
            / "round002"
            / "Position2"
            / "image_ch0.tif"
        ),
    ]
    assert manifest["sample_id"] == "sample_a"
    assert manifest["schema"] == "pystar.sample_manifest"
    assert len(result.samples[0].qc_path.read_text(encoding="utf-8").splitlines()) == 5
    assert read_paths == [Path(entry["source_path"]) for entry in manifest["volumes"]]

    bounds = load_reusable_normalization_bounds(
        result.samples[0].bounds_path,
        required_groups=(
            NormalizationBoundsGroupKey(round_id=1, channel_id=0),
            NormalizationBoundsGroupKey(round_id=2, channel_id=0),
        ),
    )
    assert [
        (group.lower, group.upper, group.dtype, group.pixel_count)
        for group in bounds.groups
    ] == [
        (7.5, 42.5, "uint8", 8),
        (75.0, 425.0, "uint16", 8),
    ]


def test_preflight_reuses_bounds_then_recalibrates_atomically(tmp_path: Path) -> None:
    cfg = config(
        tmp_path, samples=(("sample_a", (1, 2)),), sequence=(normalizer("sample"),)
    )
    for position_id in (1, 2):
        write_raw(
            cfg,
            position_id,
            1,
            0,
            [0, 10, 20, 30] if position_id == 1 else [0, 40, 50, 60],
            "uint8",
        )
        write_raw(
            cfg,
            position_id,
            2,
            0,
            [0, 100, 200, 300] if position_id == 1 else [0, 400, 500, 600],
            "uint16",
        )

    first = preflight_samples(cfg).samples[0]
    original = first.bounds_path.read_text(encoding="utf-8")
    write_raw(cfg, 1, 1, 0, [0, 100, 200, 250], "uint8")
    write_raw(cfg, 2, 1, 0, [0, 110, 210, 255], "uint8")

    reused = preflight_samples(cfg).samples[0]
    assert reused.bounds_path.read_text(encoding="utf-8") == original
    recalibrated = preflight_samples(cfg, recalibrate=True).samples[0]
    assert recalibrated.bounds_path.read_text(encoding="utf-8") != original
    assert (
        list(
            recalibrated.bounds_path.parent.glob(
                ".sample_a_normalization_bounds.json.*.tmp"
            )
        )
        == []
    )


def test_no_normalizer_preflight_returns_tasks_without_artifacts_or_raw_io(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cfg = config(tmp_path, samples=(("sample_a", (1,)),), sequence=())

    class ImageLoaderTripwire:
        def __init__(self, *_args, **_kwargs) -> None:
            raise AssertionError(
                "no-normalizer preflight must not construct ImageLoader"
            )

    read_paths: list[Path] = []

    def failing_imread(path: str | Path):
        read_paths.append(Path(path))
        raise AssertionError("no-normalizer preflight must not read TIFFs")

    monkeypatch.setattr(sample_preflight_module, "ImageLoader", ImageLoaderTripwire)
    monkeypatch.setattr(
        sample_input_preflight_module.tifffile, "imread", failing_imread
    )

    result = preflight_samples(cfg).samples[0]

    assert [(task.sample_id, task.position_id) for task in result.tasks] == [
        ("sample_a", 1)
    ]
    assert result.manifest_path is None
    assert result.qc_path is None
    assert result.bounds_path is None
    assert read_paths == []
    assert not get_sample_manifest_path(tmp_path / "output", "sample_a").exists()
    assert not get_sample_input_qc_path(tmp_path / "output", "sample_a").exists()
    assert not get_sample_normalization_bounds_path(
        tmp_path / "output", "sample_a"
    ).exists()


def test_position_scope_preflight_writes_deferred_manifest_without_raw_io_or_qc(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cfg = config(
        tmp_path, samples=(("sample_a", (2, 1)),), sequence=(normalizer("position"),)
    )

    class ImageLoaderTripwire:
        def __init__(self, *_args, **_kwargs) -> None:
            raise AssertionError("position preflight must not construct ImageLoader")

    read_paths: list[Path] = []

    def failing_imread(path: str | Path):
        read_paths.append(Path(path))
        raise AssertionError("position preflight must not read TIFFs")

    monkeypatch.setattr(sample_preflight_module, "ImageLoader", ImageLoaderTripwire)
    monkeypatch.setattr(
        sample_input_preflight_module.tifffile, "imread", failing_imread
    )

    result = preflight_samples(cfg).samples[0]
    manifest_payload = json.loads(result.manifest_path.read_text(encoding="utf-8"))

    assert [(task.sample_id, task.position_id) for task in result.tasks] == [
        ("sample_a", 2),
        ("sample_a", 1),
    ]
    assert result.manifest_path.exists()
    assert result.qc_path is None
    assert result.bounds_path is None
    assert read_paths == []
    assert not get_sample_input_qc_path(tmp_path / "output", "sample_a").exists()
    assert not get_sample_normalization_bounds_path(
        tmp_path / "output", "sample_a"
    ).exists()
    assert [
        (entry["position_id"], entry["round_id"], entry["channel_id"])
        for entry in manifest_payload["volumes"]
    ] == [(2, 1, 0), (2, 2, 0), (1, 1, 0), (1, 2, 0)]
    assert all("source_path" not in entry for entry in manifest_payload["volumes"])
    assert all(
        entry["deferred_path"] == {"kind": "dataset_pattern"}
        for entry in manifest_payload["volumes"]
    )
    assert all("dtype" not in entry for entry in manifest_payload["volumes"])
    assert all("pixel_count" not in entry for entry in manifest_payload["volumes"])


def test_no_normalizer_records_unsupported_dtype_without_calibration_failure(
    tmp_path: Path,
) -> None:
    cfg = config(tmp_path, samples=(("sample_a", (1,)),))
    write_raw(cfg, 1, 1, 0, [0, 1, 2, 3], "float32")
    write_raw(cfg, 1, 2, 0, [0, 10, 20, 30], "uint8")

    result = preflight_samples(cfg).samples[0]

    assert result.manifest_path is None
    assert result.qc_path is None
    assert result.bounds_path is None
    assert not get_sample_manifest_path(tmp_path / "output", "sample_a").exists()
    assert not get_sample_input_qc_path(tmp_path / "output", "sample_a").exists()
