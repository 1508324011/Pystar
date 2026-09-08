from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from pystar.infrastructure import ExperimentConfig, SampleTask

import scripts.batch_pystar as batch_pystar


class WorkerDataset:
    def __init__(
        self,
        tasks: tuple[SampleTask, ...],
        *,
        raw_data_path: Path,
        filename_pattern: str,
    ) -> None:
        self.sample_tasks = tasks
        self.parsed_fovs = [task.fov_id for task in tasks]
        self.raw_data_path = raw_data_path
        self.filename_pattern = filename_pattern
        self.dimensions = {"z": 1, "height": 2, "width": 2}
        self.io_chunk_size = {"z": 1, "y": 2, "x": 2}
        self.pixel_size_xy_nm = 100.0
        self.pixel_size_z_nm = 300.0
        self.round_structure = {1: [0], 2: [0]}
        self.channel_roles = {0: "seq"}

    def tasks_for_sample(self, sample_id: str) -> list[SampleTask]:
        tasks = [task for task in self.sample_tasks if task.sample_id == sample_id]
        if not tasks:
            raise KeyError(sample_id)
        return tasks


class FakeLogger:
    def __init__(self) -> None:
        self.messages: list[tuple[str, str]] = []

    def info(self, message: str) -> None:
        self.messages.append(("info", message))

    def error(self, message: str) -> None:
        self.messages.append(("error", message))


class WorkerRecorder:
    def __init__(self) -> None:
        self.stages: list[tuple[str, int]] = []
        self.provider_owner_by_stage: list[tuple[str, str | None]] = []
        self.matlab_owner_events: list[tuple[str, int | None]] = []
        self.loader_override_keys: list[tuple[tuple[int, int, int], ...]] = []


class WorkerPipeline(SimpleNamespace):
    def preprocessing_providers_used(self) -> set[str]:
        return {step.provider for step in self.preprocessing.sequence} or {"native"}

    def preprocessing_provider_mode(self) -> str:
        return "native"


def cfg(tmp_path: Path) -> SimpleNamespace:
    tasks = (
        SampleTask(sample_id="sample_a", position_id=5),
        SampleTask(sample_id="sample_a", position_id=7),
        SampleTask(sample_id="sample_b", position_id=9),
        SampleTask(sample_id="sample_b", position_id=10),
    )
    return SimpleNamespace(
        dataset=WorkerDataset(
            tasks,
            raw_data_path=tmp_path / "raw",
            filename_pattern="round{round:03d}/Position{fov}/*_ch{ch}.tif",
        ),
        pipeline=WorkerPipeline(
            output=SimpleNamespace(directory=str(tmp_path / "output")),
            preprocessing=SimpleNamespace(sequence=[]),
        ),
    )


def sample_scope_cfg(tmp_path: Path) -> SimpleNamespace:
    config = cfg(tmp_path)
    config.pipeline.preprocessing.sequence = [
        SimpleNamespace(
            method="clip_percentile_normalize",
            provider="native",
            params={
                "scope": "sample",
                "min_percentile": 25.0,
                "max_percentile": 75.0,
            },
        )
    ]
    return config


def position_scope_cfg(tmp_path: Path) -> SimpleNamespace:
    config = cfg(tmp_path)
    config.pipeline.preprocessing.sequence = [
        SimpleNamespace(
            method="clip_percentile_normalize",
            provider="native",
            params={
                "scope": "position",
                "min_percentile": 25.0,
                "max_percentile": 75.0,
            },
        )
    ]
    return config


def install_worker_fakes(
    monkeypatch: pytest.MonkeyPatch,
    config: SimpleNamespace,
    *,
    matlab_enabled: bool = False,
    matlab_failure: bool = False,
    real_preprocessing: bool = False,
) -> WorkerRecorder:
    recorder = WorkerRecorder()
    real_data_sanitizer = batch_pystar.DataSanitizer

    class FakeMatlabOwner:
        label = "fake-matlab-owner"

        @classmethod
        def from_config(
            cls, _config: SimpleNamespace, *, fov_id: int
        ) -> FakeMatlabOwner:
            recorder.matlab_owner_events.append(("from_config", fov_id))
            if matlab_failure:
                raise RuntimeError("fake MATLAB provider failure")
            return cls()

        def __enter__(self) -> FakeMatlabOwner:
            recorder.matlab_owner_events.append(("enter", None))
            return self

        def __exit__(self, exc_type, exc_value, traceback) -> None:
            recorder.matlab_owner_events.append(("exit", None))

    def owner_label(owner) -> str | None:
        return None if owner is None else owner.label

    class RecordingSanitizer:
        def __init__(
            self,
            config: SimpleNamespace,
            matlab_session_owner=None,
            preprocessing_context=None,
        ) -> None:
            self.config = config
            self.matlab_session_owner = matlab_session_owner
            self.preprocessing_context = preprocessing_context

        def sanitize_fov(self, fov_id: int):
            recorder.provider_owner_by_stage.append(
                ("preprocessing", owner_label(self.matlab_session_owner))
            )
            recorder.stages.append(("preprocessing", fov_id))
            return {}

    class RecordingRealSanitizer:
        def __init__(
            self,
            config: SimpleNamespace,
            matlab_session_owner=None,
            preprocessing_context=None,
        ) -> None:
            self.matlab_session_owner = matlab_session_owner
            self._inner = real_data_sanitizer(
                cast(ExperimentConfig, config),
                matlab_session_owner=matlab_session_owner,
                preprocessing_context=preprocessing_context,
            )

        def sanitize_fov(self, fov_id: int):
            result = self._inner.sanitize_fov(fov_id)
            recorder.provider_owner_by_stage.append(
                ("preprocessing", owner_label(self.matlab_session_owner))
            )
            recorder.stages.append(("preprocessing", fov_id))
            return result

    class RecordingImageLoader:
        def __init__(
            self,
            config: SimpleNamespace,
            *,
            raw_path_overrides=None,
        ) -> None:
            self.config = config
            self.raw_path_overrides = raw_path_overrides or {}
            recorder.loader_override_keys.append(tuple(sorted(self.raw_path_overrides)))

        def load_fov(self, fov_id: int) -> str:
            return f"loaded-{fov_id}"

    class RecordingRegistrationEngine:
        def __init__(self, config: SimpleNamespace, matlab_session_owner=None) -> None:
            self.config = config
            self.matlab_session_owner = matlab_session_owner

        def register_fov(self, data_xr: str, fov_id: int) -> None:
            recorder.provider_owner_by_stage.append(
                ("registration", owner_label(self.matlab_session_owner))
            )
            recorder.stages.append(("registration", fov_id))

    class RecordingSpotFinder:
        def __init__(self, config: SimpleNamespace, matlab_session_owner=None) -> None:
            self.config = config
            self.matlab_session_owner = matlab_session_owner

        def find_spots_in_fov(self, fov_id: int) -> None:
            recorder.provider_owner_by_stage.append(
                ("spot_finding", owner_label(self.matlab_session_owner))
            )
            recorder.stages.append(("spot_finding", fov_id))

    class RecordingSignalMiner:
        def __init__(self, config: SimpleNamespace, matlab_session_owner=None) -> None:
            self.config = config
            self.matlab_session_owner = matlab_session_owner

        def mine_fov(self, fov_id: int) -> None:
            recorder.provider_owner_by_stage.append(
                ("signal_extraction", owner_label(self.matlab_session_owner))
            )
            recorder.stages.append(("signal_extraction", fov_id))

    class RecordingDecoder:
        def __init__(self, config: SimpleNamespace) -> None:
            self.config = config

        def decode_fov(self, fov_id: int) -> None:
            recorder.stages.append(("decoding", fov_id))

    def write_telemetry(**kwargs) -> Path:
        path = Path(config.pipeline.output.directory) / "worker-telemetry.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "fov_id": kwargs["fov_id"],
                    "stage_ids": [item["stage_id"] for item in kwargs["stage_timings"]],
                },
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        return path

    monkeypatch.setattr(batch_pystar, "load_config", lambda _config_path: config)
    monkeypatch.setattr(batch_pystar, "setup_logger", lambda _fov, _root: FakeLogger())
    monkeypatch.setattr(
        batch_pystar, "should_use_shared_matlab_session", lambda _cfg: matlab_enabled
    )
    monkeypatch.setattr(batch_pystar, "MatlabSharedSessionOwner", FakeMatlabOwner)
    if real_preprocessing:
        monkeypatch.setattr(batch_pystar, "DataSanitizer", RecordingRealSanitizer)
    else:
        monkeypatch.setattr(batch_pystar, "DataSanitizer", RecordingSanitizer)
    monkeypatch.setattr(batch_pystar, "ImageLoader", RecordingImageLoader)
    monkeypatch.setattr(batch_pystar, "RegistrationEngine", RecordingRegistrationEngine)
    monkeypatch.setattr(batch_pystar, "SpotFinder", RecordingSpotFinder)
    monkeypatch.setattr(batch_pystar, "SignalMiner", RecordingSignalMiner)
    monkeypatch.setattr(batch_pystar, "Decoder", RecordingDecoder)
    monkeypatch.setattr(batch_pystar, "write_performance_telemetry", write_telemetry)
    return recorder


def run_main(monkeypatch: pytest.MonkeyPatch, args: list[str]) -> int:
    monkeypatch.setattr(
        sys,
        "argv",
        ["batch_pystar.py", "--config", "config.yaml", *args],
    )
    try:
        batch_pystar.main()
    except SystemExit as exc:
        return int(exc.code or 0)
    return 0
