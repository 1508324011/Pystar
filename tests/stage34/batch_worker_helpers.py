from __future__ import annotations

from collections.abc import Mapping
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from pystar._io_paths import (
    get_sample_calibration_marker_path,
    get_sample_calibration_release_bounds_path,
    get_sample_calibration_release_manifest_path,
    get_sample_calibration_release_qc_path,
    get_sample_input_qc_path,
    get_sample_manifest_path,
    get_sample_normalization_bounds_path,
)
from pystar._sample_artifacts import (
    INTEGER_HISTOGRAM_LINEAR_ALGORITHM,
    SAMPLE_NORMALIZATION_BOUNDS_SCHEMA,
    SAMPLE_NORMALIZATION_BOUNDS_SCHEMA_VERSION,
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
    SAMPLE_CALIBRATION_MARKER_SCHEMA,
    SAMPLE_CALIBRATION_MARKER_SCHEMA_VERSION,
    SampleCalibrationMarker,
    write_sample_calibration_marker,
)
from pystar.infrastructure import SampleTask
from pystar.preprocessing import DataSanitizer, SamplePreprocessingContext
import pystar._sample_worker_context as sample_worker_context_module
import pystar.preprocessing as preprocessing_module

import scripts.batch_pystar as batch_pystar


class WorkerDataset:
    def __init__(self, tasks: tuple[SampleTask, ...]) -> None:
        self.sample_tasks = tasks
        self.parsed_fovs = [task.fov_id for task in tasks]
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


def cfg(tmp_path: Path) -> SimpleNamespace:
    tasks = (
        SampleTask(sample_id="sample_a", position_id=5),
        SampleTask(sample_id="sample_a", position_id=7),
        SampleTask(sample_id="sample_b", position_id=9),
        SampleTask(sample_id="sample_b", position_id=10),
    )
    return SimpleNamespace(
        dataset=WorkerDataset(tasks),
        pipeline=SimpleNamespace(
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


def write_sample_artifacts(
    config: SimpleNamespace,
    sample_id: str,
    positions: tuple[int, ...],
    *,
    include_round_2: bool = True,
    publish_marker: bool = True,
) -> None:
    output_root = Path(config.pipeline.output.directory)
    run_id = f"fixture-{sample_id}"
    round_ids = (1, 2) if include_round_2 else (1,)
    volumes = tuple(
        SampleManifestVolume(
            sample_id=sample_id,
            position_id=position_id,
            round_id=round_id,
            channel_id=0,
            source_path=str(
                Path(config.pipeline.output.directory).parent
                / "raw-authoritative"
                / sample_id
                / f"Position{position_id}"
                / f"round{round_id:03d}_ch0.tif"
            ),
        )
        for position_id in positions
        for round_id in round_ids
    )
    manifest = SampleManifest(
        schema_name="pystar.sample_manifest",
        schema_version=1,
        sample_id=sample_id,
        volumes=volumes,
    )
    bounds = NormalizationBounds(
        schema_name=SAMPLE_NORMALIZATION_BOUNDS_SCHEMA,
        schema_version=SAMPLE_NORMALIZATION_BOUNDS_SCHEMA_VERSION,
        algorithm=INTEGER_HISTOGRAM_LINEAR_ALGORITHM,
        groups=(
            NormalizationBoundsGroup(
                key=NormalizationBoundsGroupKey(round_id=1, channel_id=0),
                dtype="uint16",
                lower=10.0,
                upper=100.0,
                pixel_count=16,
            ),
            NormalizationBoundsGroup(
                key=NormalizationBoundsGroupKey(round_id=2, channel_id=0),
                dtype="uint16",
                lower=20.0,
                upper=200.0,
                pixel_count=16,
            ),
        ),
    )
    qc_rows = tuple(
        (
            volume.sample_id,
            str(volume.position_id),
            str(volume.round_id),
            str(volume.channel_id),
            str(volume.source_path),
            "readable",
            "uint16",
            "16",
            "",
        )
        for volume in volumes
    )
    qc_table = SampleInputQcTable(
        columns=(
            "sample_id",
            "position_id",
            "round_id",
            "channel_id",
            "source_path",
            "status",
            "dtype",
            "pixel_count",
            "error",
        ),
        rows=qc_rows,
    )
    release_manifest_path = get_sample_calibration_release_manifest_path(
        output_root, sample_id, run_id
    )
    release_qc_path = get_sample_calibration_release_qc_path(
        output_root, sample_id, run_id
    )
    release_bounds_path = get_sample_calibration_release_bounds_path(
        output_root, sample_id, run_id
    )
    write_sample_manifest(release_manifest_path, manifest)
    write_sample_input_qc_tsv(release_qc_path, qc_table)
    write_normalization_bounds(release_bounds_path, bounds)
    if publish_marker:
        write_sample_calibration_marker(
            get_sample_calibration_marker_path(output_root, sample_id),
            SampleCalibrationMarker(
                schema_name=SAMPLE_CALIBRATION_MARKER_SCHEMA,
                schema_version=SAMPLE_CALIBRATION_MARKER_SCHEMA_VERSION,
                sample_id=sample_id,
                run_id=run_id,
                status="complete",
                shard_count=1,
                manifest_path=str(release_manifest_path),
                qc_path=str(release_qc_path),
                bounds_path=str(release_bounds_path),
            ),
        )
    write_sample_manifest(
        get_sample_manifest_path(output_root, sample_id),
        manifest,
    )
    write_sample_input_qc_tsv(
        get_sample_input_qc_path(output_root, sample_id), qc_table
    )
    write_normalization_bounds(
        get_sample_normalization_bounds_path(output_root, sample_id),
        bounds,
    )


def install_worker_fakes(monkeypatch: pytest.MonkeyPatch, config: SimpleNamespace):
    calls: list[tuple[str, int, str | None]] = []
    contexts: list[SamplePreprocessingContext | None] = []

    class RecordingSanitizer(DataSanitizer):
        def __init__(
            self,
            config: SimpleNamespace,
            matlab_session_owner=None,
            preprocessing_context: SamplePreprocessingContext | None = None,
        ) -> None:
            super().__init__(
                config,
                matlab_session_owner=matlab_session_owner,
                preprocessing_context=preprocessing_context,
            )
            contexts.append(self._preprocessing_context)

        def sanitize_fov(self, fov_id: int):
            context = self._preprocessing_context
            calls.append(
                (
                    "sanitize",
                    fov_id,
                    None if context is None else context.sample_id,
                )
            )
            return {}

    class RecordingImageLoader:
        def __init__(
            self,
            config: SimpleNamespace,
            *,
            raw_path_overrides: Mapping[tuple[int, int, int], Path] | None = None,
        ) -> None:
            self.config = config
            self.raw_path_overrides = raw_path_overrides

        def load_fov(self, fov_id: int) -> str:
            calls.append(("load", fov_id, None))
            return f"loaded-{fov_id}"

    class ConstructorOnlyImageLoader:
        def __init__(self, config: SimpleNamespace) -> None:
            self.config = config

    class RecordingRegistrationEngine:
        def __init__(self, config: SimpleNamespace, matlab_session_owner=None) -> None:
            self.config = config

        def register_fov(self, data_xr: str, fov_id: int) -> None:
            calls.append((f"register:{data_xr}", fov_id, None))

    class RecordingSpotFinder:
        def __init__(self, config: SimpleNamespace, matlab_session_owner=None) -> None:
            self.config = config

        def find_spots_in_fov(self, fov_id: int) -> None:
            calls.append(("spot", fov_id, None))

    class RecordingSignalMiner:
        def __init__(self, config: SimpleNamespace, matlab_session_owner=None) -> None:
            self.config = config

        def mine_fov(self, fov_id: int) -> None:
            calls.append(("mine", fov_id, None))

    class RecordingDecoder:
        def __init__(self, config: SimpleNamespace) -> None:
            self.config = config

        def decode_fov(self, fov_id: int) -> None:
            calls.append(("decode", fov_id, None))

    monkeypatch.setattr(batch_pystar, "load_config", lambda _config_path: config)
    monkeypatch.setattr(batch_pystar, "setup_logger", lambda _fov, _root: FakeLogger())
    monkeypatch.setattr(
        batch_pystar, "should_use_shared_matlab_session", lambda _cfg: False
    )
    monkeypatch.setattr(batch_pystar, "DataSanitizer", RecordingSanitizer)
    monkeypatch.setattr(batch_pystar, "ImageLoader", RecordingImageLoader)
    monkeypatch.setattr(
        sample_worker_context_module, "ImageLoader", ConstructorOnlyImageLoader
    )
    monkeypatch.setattr(preprocessing_module, "ImageLoader", ConstructorOnlyImageLoader)
    monkeypatch.setattr(batch_pystar, "RegistrationEngine", RecordingRegistrationEngine)
    monkeypatch.setattr(batch_pystar, "SpotFinder", RecordingSpotFinder)
    monkeypatch.setattr(batch_pystar, "SignalMiner", RecordingSignalMiner)
    monkeypatch.setattr(batch_pystar, "Decoder", RecordingDecoder)
    monkeypatch.setattr(
        batch_pystar,
        "write_performance_telemetry",
        lambda **_kwargs: Path(config.pipeline.output.directory) / "telemetry.json",
    )
    return calls, contexts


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
