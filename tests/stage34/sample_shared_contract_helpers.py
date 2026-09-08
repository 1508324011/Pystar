from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

import pytest
import tifffile
from sample_scheduler_helpers import write_raw

from pystar._io_paths import get_sample_shared_path
from pystar._sample_artifacts import SAMPLE_SHARED_SCHEMA, SAMPLE_SHARED_SCHEMA_VERSION
from pystar.infrastructure import ExperimentConfig

JsonScalar: TypeAlias = str | int | float | bool | None
JsonValue: TypeAlias = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]
JsonObject: TypeAlias = dict[str, JsonValue]


@dataclass(frozen=True, slots=True)
class SampleSharedArtifact:
    path: Path


def sample_shared_path(output_root: Path, sample_id: str) -> Path:
    return get_sample_shared_path(output_root, sample_id)


def sample_a_contract(output_root: Path) -> SampleSharedArtifact:
    return SampleSharedArtifact(path=sample_shared_path(output_root, "sample_a"))


def one_position_contract(output_root: Path) -> SampleSharedArtifact:
    return SampleSharedArtifact(path=sample_shared_path(output_root, "sample_a"))


def output_files(output_root: Path) -> tuple[str, ...]:
    if not output_root.exists():
        return ()
    return tuple(
        sorted(
            path.relative_to(output_root).as_posix()
            for path in output_root.rglob("*")
            if path.is_file()
        )
    )


def shared_temp_files(path: Path) -> tuple[str, ...]:
    if not path.parent.exists():
        return ()
    return tuple(sorted(temp.name for temp in path.parent.glob(f".{path.name}.*.tmp")))


def write_initial_sample_raw(cfg: ExperimentConfig) -> tuple[Path, Path, Path, Path]:
    return (
        write_raw(cfg, 1, 1, 0, [0, 10, 20, 30], "uint8"),
        write_raw(cfg, 1, 2, 0, [0, 100, 200, 300], "uint16"),
        write_raw(cfg, 2, 1, 0, [0, 40, 50, 60], "uint8"),
        write_raw(cfg, 2, 2, 0, [0, 400, 500, 600], "uint16"),
    )


def rewrite_round_one_with_new_values(cfg: ExperimentConfig) -> tuple[Path, Path]:
    return (
        write_raw(cfg, 1, 1, 0, [0, 100, 200, 250], "uint8"),
        write_raw(cfg, 2, 1, 0, [0, 110, 210, 255], "uint8"),
    )


def expected_two_position_payload(
    source_paths: tuple[Path, Path, Path, Path],
    round_one_bounds: tuple[float, float],
    round_two_bounds: tuple[float, float],
) -> JsonObject:
    return {
        "schema": SAMPLE_SHARED_SCHEMA,
        "schema_version": SAMPLE_SHARED_SCHEMA_VERSION,
        "sample_id": "sample_a",
        "positions": [
            {
                "position_id": 1,
                "volumes": [
                    {
                        "round_id": 1,
                        "channel_id": 0,
                        "source_path": str(source_paths[0].resolve()),
                        "dtype": "uint8",
                        "lower": round_one_bounds[0],
                        "upper": round_one_bounds[1],
                    },
                    {
                        "round_id": 2,
                        "channel_id": 0,
                        "source_path": str(source_paths[1].resolve()),
                        "dtype": "uint16",
                        "lower": round_two_bounds[0],
                        "upper": round_two_bounds[1],
                    },
                ],
            },
            {
                "position_id": 2,
                "volumes": [
                    {
                        "round_id": 1,
                        "channel_id": 0,
                        "source_path": str(source_paths[2].resolve()),
                        "dtype": "uint8",
                        "lower": round_one_bounds[0],
                        "upper": round_one_bounds[1],
                    },
                    {
                        "round_id": 2,
                        "channel_id": 0,
                        "source_path": str(source_paths[3].resolve()),
                        "dtype": "uint16",
                        "lower": round_two_bounds[0],
                        "upper": round_two_bounds[1],
                    },
                ],
            },
        ],
    }


def expected_one_position_payload(source_paths: tuple[Path, Path]) -> JsonObject:
    return {
        "schema": SAMPLE_SHARED_SCHEMA,
        "schema_version": SAMPLE_SHARED_SCHEMA_VERSION,
        "sample_id": "sample_a",
        "positions": [
            {
                "position_id": 1,
                "volumes": [
                    {
                        "round_id": 1,
                        "channel_id": 0,
                        "source_path": str(source_paths[0].resolve()),
                        "dtype": "uint8",
                        "lower": 7.5,
                        "upper": 22.5,
                    },
                    {
                        "round_id": 2,
                        "channel_id": 0,
                        "source_path": str(source_paths[1].resolve()),
                        "dtype": "uint16",
                        "lower": 75.0,
                        "upper": 225.0,
                    },
                ],
            }
        ],
    }


def install_tiff_read_counter(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    read_paths: list[Path] = []
    real_imread = tifffile.imread

    def recording_imread(path: str | Path):
        read_paths.append(Path(path))
        return real_imread(path)

    monkeypatch.setattr(tifffile, "imread", recording_imread)
    return read_paths


def write_shared_payload(path: Path, payload: JsonObject) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, allow_nan=True), encoding="utf-8")


def write_malformed_shared_payload(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not-json", encoding="utf-8")
