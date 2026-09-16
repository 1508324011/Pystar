from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tifffile
from clip_normalize_datasanitizer_helpers import config, normalizer, write_raw

import scripts.batch_pystar as batch_pystar
from pystar.io import ImageLoader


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


def _write_single_position_sample_shared(cfg: Any, source_path: Path) -> Path:
    shared_path = (
        Path(cfg.pipeline.output.directory) / "sample_shared" / "sample_a.json"
    )
    shared_path.parent.mkdir(parents=True, exist_ok=True)
    shared_path.write_text(
        json.dumps(
            {
                "schema": "pystar.sample_shared",
                "schema_version": 1,
                "sample_id": "sample_a",
                "positions": [
                    {
                        "position_id": 1,
                        "volumes": [
                            {
                                "round_id": 1,
                                "channel_id": 0,
                                "source_path": str(source_path.resolve()),
                                "dtype": "uint8",
                                "lower": 10.0,
                                "upper": 80.0,
                            }
                        ],
                    }
                ],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return shared_path


def test_sample_shared_exact_path_pins_preprocessing_and_registration_after_new_glob_candidate(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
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
    selected_path = write_raw(cfg, selected_raw, stem="selected")
    _write_single_position_sample_shared(cfg, selected_path)
    write_raw(cfg, competing_raw, stem="ambiguous")
    stages: list[tuple[str, int]] = []
    registered_pixels: list[np.ndarray] = []

    class RecordingRegistrationEngine:
        def __init__(self, config: Any, matlab_session_owner: Any = None) -> None:
            self.config = config

        def register_fov(self, fov_id: int) -> None:
            clean_path = ImageLoader(self.config).get_clean_path(fov_id, 1, 0)
            registered_pixels.append(tifffile.imread(clean_path))
            stages.append(("registration", fov_id))

    class RecordingSpotFinder:
        def __init__(self, config: Any, matlab_session_owner: Any = None) -> None:
            self.config = config

        def find_spots_in_fov(self, fov_id: int) -> None:
            stages.append(("spot_finding", fov_id))

    class RecordingSignalMiner:
        def __init__(self, config: Any, matlab_session_owner: Any = None) -> None:
            self.config = config

        def mine_fov(self, fov_id: int) -> None:
            stages.append(("signal_extraction", fov_id))

    class RecordingDecoder:
        def __init__(self, config: Any) -> None:
            self.config = config

        def decode_fov(self, fov_id: int) -> None:
            stages.append(("decoding", fov_id))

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

    assert exit_code == 0
    assert stages == [
        ("registration", 1),
        ("spot_finding", 1),
        ("signal_extraction", 1),
        ("decoding", 1),
    ]
    clean_path = ImageLoader(cfg).get_clean_path(1, 1, 0)
    expected_clean = np.array(
        [[[0, 36], [73, 109]], [[146, 182], [219, 255]]],
        dtype=np.uint8,
    )
    np.testing.assert_array_equal(registered_pixels[0], expected_clean)
    np.testing.assert_array_equal(tifffile.imread(clean_path), expected_clean)
