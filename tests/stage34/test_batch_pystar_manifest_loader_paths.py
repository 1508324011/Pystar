from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tifffile

from clip_normalize_datasanitizer_helpers import config, normalizer, write_raw
from pystar.io import ImageLoader
from pystar.preprocessing import DataSanitizer
from pystar.sample_scheduler import preflight_sample
import scripts.batch_pystar as batch_pystar


class FakeLogger:
    def __init__(self) -> None:
        self.messages: list[tuple[str, str]] = []

    def info(self, message: str) -> None:
        self.messages.append(("info", message))

    def error(self, message: str) -> None:
        self.messages.append(("error", message))


def _run_main(monkeypatch: pytest.MonkeyPatch, args: list[str]) -> int:
    monkeypatch.setattr(sys, "argv", ["batch_pystar.py", *args])
    try:
        batch_pystar.main()
    except SystemExit as exc:
        return int(exc.code or 0)
    return 0


def test_worker_image_loader_uses_manifest_path_after_preflight_ambiguity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Given: preflight captured one raw TIFF before a second glob match appears.
    cfg = config(
        tmp_path,
        sequence=[normalizer("sample")],
        dimensions={"z": 2, "height": 2, "width": 2},
    )
    selected_raw = np.array(
        [[[10, 20], [30, 40]], [[50, 60], [70, 80]]],
        dtype=np.uint8,
    )
    competing_raw = np.array(
        [[[80, 70], [60, 50]], [[40, 30], [20, 10]]],
        dtype=np.uint8,
    )
    write_raw(cfg, selected_raw, stem="selected")
    _ = preflight_sample(cfg, "sample_a", recalibrate=True)
    write_raw(cfg, competing_raw, stem="ambiguous")

    calls: list[tuple[str, int]] = []
    registered_pixels: list[np.ndarray] = []

    class RecordingRegistrationEngine:
        def __init__(self, config: Any, matlab_session_owner: Any = None) -> None:
            self.config = config

        def register_fov(self, data_xr: Any, fov_id: int) -> None:
            registered_pixels.append(np.asarray(data_xr.sel(round=1, channel=0).values))
            calls.append(("register", fov_id))

    class RecordingSpotFinder:
        def __init__(self, config: Any, matlab_session_owner: Any = None) -> None:
            self.config = config

        def find_spots_in_fov(self, fov_id: int) -> None:
            calls.append(("spot", fov_id))

    class RecordingSignalMiner:
        def __init__(self, config: Any, matlab_session_owner: Any = None) -> None:
            self.config = config

        def mine_fov(self, fov_id: int) -> None:
            calls.append(("mine", fov_id))

    class RecordingDecoder:
        def __init__(self, config: Any) -> None:
            self.config = config

        def decode_fov(self, fov_id: int) -> None:
            calls.append(("decode", fov_id))

    monkeypatch.setattr(batch_pystar, "setup_logger", lambda _fov, _root: FakeLogger())
    monkeypatch.setattr(
        batch_pystar,
        "should_use_shared_matlab_session",
        lambda _config: False,
    )
    monkeypatch.setattr(batch_pystar, "RegistrationEngine", RecordingRegistrationEngine)
    monkeypatch.setattr(batch_pystar, "SpotFinder", RecordingSpotFinder)
    monkeypatch.setattr(batch_pystar, "SignalMiner", RecordingSignalMiner)
    monkeypatch.setattr(batch_pystar, "Decoder", RecordingDecoder)
    monkeypatch.setattr(
        batch_pystar,
        "write_performance_telemetry",
        lambda **_kwargs: Path(cfg.pipeline.output.directory) / "telemetry.json",
    )

    # When: the real worker reaches registration after the raw glob became ambiguous.
    exit_code = _run_main(
        monkeypatch,
        [
            "--config",
            str(tmp_path / "config.yaml"),
            "--sample",
            "sample_a",
            "--task_id",
            "1",
        ],
    )

    # Then: the manifest-selected TIFF feeds both preprocessing and registration.
    assert exit_code == 0
    assert calls == [("register", 1), ("spot", 1), ("mine", 1), ("decode", 1)]
    np.testing.assert_array_equal(registered_pixels[0], selected_raw)
    clean_path = ImageLoader(cfg).get_clean_path(1, 1, 0)
    np.testing.assert_array_equal(
        tifffile.imread(clean_path),
        np.array(
            [[[0, 36], [73, 109]], [[146, 182], [219, 255]]],
            dtype=np.uint8,
        ),
    )


def _assert_worker_context(text: str) -> None:
    assert "sample_a" in text
    assert "position 1" in text
    assert "round 1" in text
    assert "channel 0" in text


def test_position_deferred_manifest_missing_raw_fails_in_worker_context(
    tmp_path: Path,
) -> None:
    # Given: position preflight publishes a declaration without checking raw TIFFs.
    cfg = config(tmp_path, sequence=[normalizer("position")])
    _ = preflight_sample(cfg, "sample_a", recalibrate=True)

    # When/Then: the worker resolves the declaration and owns the missing-input error.
    with pytest.raises(ValueError) as exc_info:
        _ = batch_pystar._sample_preprocessing_context_for_task(
            cfg, cfg.dataset.sample_tasks[0]
        )
    text = str(exc_info.value)
    _assert_worker_context(text)
    assert "Data missing" in text


def test_position_deferred_manifest_ambiguous_raw_fails_in_worker_context(
    tmp_path: Path,
) -> None:
    # Given: two raw TIFFs match the deferred declaration.
    cfg = config(tmp_path, sequence=[normalizer("position")])
    write_raw(cfg, np.array([[[10, 20], [30, 40]]], dtype=np.uint8), stem="first")
    write_raw(cfg, np.array([[[40, 30], [20, 10]]], dtype=np.uint8), stem="second")
    _ = preflight_sample(cfg, "sample_a", recalibrate=True)

    # When/Then: ambiguity is raised by the consuming worker, before any stage runs.
    with pytest.raises(ValueError) as exc_info:
        _ = batch_pystar._sample_preprocessing_context_for_task(
            cfg, cfg.dataset.sample_tasks[0]
        )
    text = str(exc_info.value)
    _assert_worker_context(text)
    assert "Ambiguous pattern" in text


def test_position_deferred_manifest_corrupt_raw_fails_before_clean_output(
    tmp_path: Path,
) -> None:
    # Given: the deferred declaration resolves to one corrupt TIFF path.
    cfg = config(tmp_path, sequence=[normalizer("position")])
    raw_path = (
        Path(cfg.dataset.raw_data_path) / "round001" / "Position1" / "source_ch0.tif"
    )
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_bytes(b"not a tiff")
    _ = preflight_sample(cfg, "sample_a", recalibrate=True)
    context = batch_pystar._sample_preprocessing_context_for_task(
        cfg, cfg.dataset.sample_tasks[0]
    )

    # When/Then: the worker read fails with sample/volume context before output.
    sanitizer = DataSanitizer(cfg, preprocessing_context=context)
    with pytest.raises(ValueError) as exc_info:
        _ = sanitizer.sanitize_fov(1)
    text = str(exc_info.value)
    _assert_worker_context(text)
    assert str(raw_path) in text
    assert not sanitizer.get_clean_path(1, 1, 0).exists()


def test_position_deferred_manifest_unsupported_dtype_fails_before_clean_output(
    tmp_path: Path,
) -> None:
    # Given: the deferred declaration resolves to a float TIFF.
    cfg = config(tmp_path, sequence=[normalizer("position")])
    raw_path = write_raw(
        cfg,
        np.array([[[0.0, 0.5], [1.0, 2.0]]], dtype=np.float32),
    )
    _ = preflight_sample(cfg, "sample_a", recalibrate=True)
    context = batch_pystar._sample_preprocessing_context_for_task(
        cfg, cfg.dataset.sample_tasks[0]
    )

    # When/Then: unsupported dtype is worker-local and no clean TIFF is emitted.
    sanitizer = DataSanitizer(cfg, preprocessing_context=context)
    with pytest.raises(ValueError) as exc_info:
        _ = sanitizer.sanitize_fov(1)
    text = str(exc_info.value)
    _assert_worker_context(text)
    assert str(raw_path) in text
    assert "uint8" in text and "uint16" in text
    assert not sanitizer.get_clean_path(1, 1, 0).exists()
