from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import tifffile


def write_worker_raw(
    config: SimpleNamespace,
    position_id: int,
    round_id: int,
    *,
    dtype: str = "uint8",
    values: Sequence[int | float] = (0, 10, 20, 30),
    stem: str = "image",
) -> Path:
    path = (
        Path(config.dataset.raw_data_path)
        / f"round{round_id:03d}"
        / f"Position{position_id}"
        / f"{stem}_ch0.tif"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(path, np.asarray(values, dtype=dtype).reshape(1, 2, 2))
    return path


def write_corrupt_worker_raw(
    config: SimpleNamespace,
    position_id: int,
    round_id: int,
    *,
    stem: str = "image",
) -> Path:
    path = (
        Path(config.dataset.raw_data_path)
        / f"round{round_id:03d}"
        / f"Position{position_id}"
        / f"{stem}_ch0.tif"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"not a tiff")
    return path


def clean_output_files(config: SimpleNamespace, position_id: int) -> list[Path]:
    clean_root = (
        Path(config.pipeline.output.directory)
        / f"Position{position_id}"
        / "output_pystar"
        / "clean_data"
    )
    if not clean_root.exists():
        return []
    return sorted(path for path in clean_root.rglob("*") if path.is_file())


def output_files(config: SimpleNamespace) -> list[Path]:
    output_root = Path(config.pipeline.output.directory)
    if not output_root.exists():
        return []
    return sorted(path for path in output_root.rglob("*") if path.is_file())
