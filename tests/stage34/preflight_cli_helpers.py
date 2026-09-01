from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys
from typing import Sequence

import numpy as np
import tifffile
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PREFLIGHT_SCRIPT = PROJECT_ROOT / "scripts" / "preflight_samples.py"


@dataclass(frozen=True, slots=True)
class CliFixture:
    config_path: Path
    raw_root: Path
    output_root: Path


def build_fixture(
    tmp_path: Path,
    *,
    samples: dict[str, list[int]] | None = None,
    scope: str | None = "sample",
    filename_pattern: str = "round{round:03d}/Position{fov}/image_ch{ch}.tif",
) -> CliFixture:
    payload = yaml.safe_load(
        (PROJECT_ROOT / "config" / "experiment_config.yaml").read_text(encoding="utf-8")
    )
    raw_root = tmp_path / "raw"
    output_root = tmp_path / "output"
    dataset = payload["dataset"]
    dataset["raw_data_path"] = str(raw_root)
    dataset["filename_pattern"] = filename_pattern
    dataset["samples"] = {
        sample_id: {"positions": positions}
        for sample_id, positions in (
            samples or {"sample_a": [1, 2], "sample_b": [3]}
        ).items()
    }
    dataset["dimensions"] = {"z": 1, "height": 2, "width": 2}
    dataset["io_chunk_size"] = {"z": 1, "y": 2, "x": 2}
    dataset["round_structure"] = {1: [0], 2: [0]}
    dataset["channel_roles"] = {0: "seq"}
    payload["codebook"]["gene_list"] = str(tmp_path / "genes.csv")
    payload["pipeline"]["output"]["directory"] = str(output_root)
    payload["pipeline"]["preprocessing"]["sequence"] = (
        []
        if scope is None
        else [
            {
                "method": "clip_percentile_normalize",
                "provider": "native",
                "params": {
                    "scope": scope,
                    "min_percentile": 25.0,
                    "max_percentile": 75.0,
                },
            }
        ]
    )
    config_path = tmp_path / "experiment.yaml"
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    (tmp_path / "genes.csv").write_text("GeneA,AA\n", encoding="utf-8")
    return CliFixture(config_path, raw_root, output_root)


def write_raw(
    fixture: CliFixture,
    positions: Sequence[int],
    *,
    dtype: str = "uint8",
    values: Sequence[int | float] = (0, 10, 20, 30),
) -> None:
    for position_id in positions:
        for round_id in (1, 2):
            path = (
                fixture.raw_root
                / f"round{round_id:03d}"
                / f"Position{position_id}"
                / "image_ch0.tif"
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            tifffile.imwrite(path, np.asarray(values, dtype=dtype).reshape(1, 2, 2))


def sample_shared_path(fixture: CliFixture, sample_id: str) -> Path:
    return fixture.output_root / "sample_shared" / f"{sample_id}.json"


def sample_shared_files(fixture: CliFixture) -> list[Path]:
    shared_root = fixture.output_root / "sample_shared"
    if not shared_root.exists():
        return []
    return sorted(shared_root.glob("*.json"))


def load_sample_shared(fixture: CliFixture, sample_id: str):
    return json.loads(
        sample_shared_path(fixture, sample_id).read_text(encoding="utf-8")
    )


def write_existing_sample_shared(fixture: CliFixture, sample_id: str) -> Path:
    path = sample_shared_path(fixture, sample_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "schema": "pystar.sample_shared",
                "schema_version": 1,
                "sample_id": sample_id,
                "positions": [],
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def run_preflight(fixture: CliFixture, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(PREFLIGHT_SCRIPT),
            "--config",
            str(fixture.config_path),
            *args,
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
