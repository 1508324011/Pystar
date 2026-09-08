from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import tifffile

from pystar.infrastructure import ExperimentConfig, SampleTask


@dataclass(frozen=True, slots=True)
class FakeDataset:
    raw_data_path: Path
    filename_pattern: str
    dimensions: dict[str, int]
    io_chunk_size: dict[str, int]
    sample_tasks: tuple[SampleTask, ...]
    round_structure: dict[int, list[int]]
    channel_roles: dict[int, str]

    def tasks_for_sample(self, sample_id: str) -> list[SampleTask]:
        return [task for task in self.sample_tasks if task.sample_id == sample_id]


def config(
    tmp_path: Path,
    *,
    samples: tuple[tuple[str, tuple[int, ...]], ...] = (
        ("sample_a", (1, 2)),
        ("sample_b", (3,)),
    ),
    sequence: tuple[SimpleNamespace, ...] = (),
    filename_pattern: str = "round{round:03d}/Position{fov}/image_ch{ch}.tif",
) -> ExperimentConfig:
    tasks = tuple(
        SampleTask(sample_id=sample_id, position_id=position_id)
        for sample_id, positions in samples
        for position_id in positions
    )
    dataset = FakeDataset(
        raw_data_path=tmp_path / "raw",
        filename_pattern=filename_pattern,
        dimensions={"z": 1, "height": 2, "width": 2},
        io_chunk_size={"z": 1, "y": 2, "x": 2},
        sample_tasks=tasks,
        round_structure={1: [0, 1], 2: [0]},
        channel_roles={0: "seq", 1: "aux"},
    )
    return cast(
        ExperimentConfig,
        SimpleNamespace(
            dataset=dataset,
            pipeline=SimpleNamespace(
                output=SimpleNamespace(directory=str(tmp_path / "output")),
                preprocessing=SimpleNamespace(sequence=sequence),
            ),
        ),
    )


def normalizer(scope: str) -> SimpleNamespace:
    return SimpleNamespace(
        method="clip_percentile_normalize",
        provider="native",
        params={"scope": scope, "min_percentile": 25.0, "max_percentile": 75.0},
    )


def write_raw(
    cfg: ExperimentConfig,
    position_id: int,
    round_id: int,
    channel_id: int,
    values: list[int],
    dtype: str,
) -> Path:
    path = (
        cfg.dataset.raw_data_path
        / f"round{round_id:03d}"
        / f"Position{position_id}"
        / f"image_ch{channel_id}.tif"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(path, np.asarray(values, dtype=dtype).reshape(1, 2, 2))
    return path
