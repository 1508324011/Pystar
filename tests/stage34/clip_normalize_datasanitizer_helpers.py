from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Optional

import numpy as np
import tifffile
import yaml

from pystar import preprocessing as preprocessing_module
from pystar._sample_artifacts import (
    NormalizationBounds,
    NormalizationBoundsGroup,
    NormalizationBoundsGroupKey,
)
from pystar._sample_calibration import SampleManifest, SampleManifestVolume
from pystar.infrastructure import load_config


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def config(
    tmp_path: Path,
    sequence: list[dict[str, Any]],
    *,
    samples: Optional[dict[str, list[int]]] = None,
    dimensions: Optional[dict[str, int]] = None,
) -> Any:
    payload = copy.deepcopy(
        yaml.safe_load(
            (PROJECT_ROOT / "config" / "experiment_config.yaml").read_text(
                encoding="utf-8"
            )
        )
    )
    dataset = payload["dataset"]
    dataset["raw_data_path"] = str(tmp_path / "raw")
    dataset["filename_pattern"] = "round{round:03d}/Position{fov}/*_ch{ch}.tif"
    dataset["dimensions"] = (
        {"z": 1, "height": 2, "width": 2} if dimensions is None else dimensions
    )
    dataset["io_chunk_size"] = {"z": 1, "y": 2, "x": 2}
    selected_samples = {"sample_a": [1]} if samples is None else samples
    dataset["samples"] = {
        sample_id: {"positions": positions}
        for sample_id, positions in selected_samples.items()
    }
    dataset["round_structure"] = {1: [0]}
    dataset["channel_roles"] = {0: "seq"}
    payload["codebook"]["gene_list"] = str(tmp_path / "genes.csv")
    payload["pipeline"]["preprocessing"]["native_volume_workers"] = 1
    payload["pipeline"]["preprocessing"]["sequence"] = sequence
    payload["pipeline"]["output"]["directory"] = str(tmp_path / "output")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return load_config(str(config_path))


def write_raw(
    cfg: Any,
    values: np.ndarray,
    *,
    position_id: int = 1,
    round_id: int = 1,
    channel_id: int = 0,
    stem: str = "source",
) -> Path:
    path = (
        Path(cfg.dataset.raw_data_path)
        / f"round{round_id:03d}"
        / f"Position{position_id}"
        / f"{stem}_ch{channel_id}.tif"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(path, values)
    return path


def normalizer(scope: str) -> dict[str, Any]:
    return {
        "method": "clip_percentile_normalize",
        "provider": "native",
        "params": {
            "scope": scope,
            "min_percentile": 0.0,
            "max_percentile": 100.0,
        },
    }


def sample_context(preflight: Any, position_id: int) -> Any:
    return preprocessing_module.SamplePreprocessingContext.from_sample_preflight(
        preflight,
        position_id=position_id,
    )


def manual_context(source_path: Path, bounds_dtype: str = "uint16") -> Any:
    manifest = SampleManifest(
        schema_name="pystar.sample_manifest",
        schema_version=1,
        sample_id="sample_a",
        volumes=(
            SampleManifestVolume(
                sample_id="sample_a",
                position_id=1,
                round_id=1,
                channel_id=0,
                source_path=str(source_path),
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
                dtype=bounds_dtype,
                lower=100.0,
                upper=1600.0,
                pixel_count=4,
            ),
        ),
    )
    return preprocessing_module.SamplePreprocessingContext.from_sample_artifacts(
        sample_id="sample_a",
        position_id=1,
        manifest=manifest,
        bounds=bounds,
    )
