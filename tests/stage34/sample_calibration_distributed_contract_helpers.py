from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Final, TypeAlias

import numpy as np

from pystar._sample_calibration import NormalizationSpec, normalization_spec
from pystar._sample_calibration_plan import (
    SampleCalibrationPlan,
    SampleCalibrationShard,
)
from pystar.infrastructure import SampleTask
from pystar.sample_scheduler import resolve_scheduled_tasks

from sample_scheduler_helpers import config, normalizer, write_raw


JsonScalar: TypeAlias = str | int | float | bool | None
JsonValue: TypeAlias = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]
JsonObject: TypeAlias = dict[str, JsonValue]
SequencingGroup: TypeAlias = tuple[int, int]

SAMPLE_ID: Final = "sample_a"
SAMPLE_POSITION_IDS: Final = (1, 2)
SAMPLE_GROUPS: Final[tuple[SequencingGroup, ...]] = ((1, 0), (2, 0))
INVOCATION_ID: Final = "invocation-0001"
DTYPE_CODES: Final[dict[str, int]] = {"uint8": 1, "uint16": 2}
HISTOGRAM_LENGTHS: Final[dict[str, int]] = {"uint8": 256, "uint16": 65_536}
EXPECTED_NPZ_KEYS: Final[tuple[str, ...]] = (
    "schema_version",
    "invocation_id",
    "sample_id",
    "shard_id",
    "position_ids",
    "group_round_ids",
    "group_channel_ids",
    "group_dtype_codes",
    "histogram_offsets",
    "histogram_bins",
    "path_position_ids",
    "path_round_ids",
    "path_channel_ids",
    "source_paths",
)


@dataclass(frozen=True, slots=True)
class BoundsRecord:
    round_id: int
    channel_id: int
    dtype: str
    lower: float
    upper: float
    pixel_count: int


def sample_config(
    tmp_path: Path, *, positions: tuple[int, ...] = (1, 2)
) -> SimpleNamespace:
    return config(
        tmp_path,
        samples=((SAMPLE_ID, positions),),
        sequence=(normalizer("sample"),),
    )


def sample_tasks(cfg: SimpleNamespace) -> tuple[SampleTask, ...]:
    return resolve_scheduled_tasks(cfg, SAMPLE_ID)


def sample_plan(
    cfg: SimpleNamespace, *, invocation_id: str = INVOCATION_ID
) -> SampleCalibrationPlan:
    tasks = sample_tasks(cfg)
    position_ids = tuple(int(task.position_id) for task in tasks)
    return SampleCalibrationPlan(
        SAMPLE_ID,
        invocation_id,
        tasks,
        shards_for_positions(position_ids, positions_per_shard=1),
        SAMPLE_GROUPS,
    )


def sample_normalization_spec(cfg: SimpleNamespace) -> NormalizationSpec:
    spec = normalization_spec(cfg)
    assert spec is not None
    assert spec.scope == "sample"
    return spec


def shards_for_positions(
    position_ids: tuple[int, ...], *, positions_per_shard: int
) -> tuple[SampleCalibrationShard, ...]:
    ordered_positions = tuple(sorted(position_ids))
    return tuple(
        SampleCalibrationShard(
            shard_id=index + 1,
            position_ids=ordered_positions[start : start + positions_per_shard],
        )
        for index, start in enumerate(
            range(0, len(ordered_positions), positions_per_shard)
        )
    )


def write_serial_raw_inputs(cfg: SimpleNamespace) -> None:
    for task in cfg.dataset.sample_tasks:
        for round_id in (1, 2):
            write_raw(
                cfg,
                int(task.position_id),
                round_id,
                0,
                list(raw_values(int(task.position_id), round_id)),
                dtype_for_round(round_id),
            )


def raw_values(position_id: int, round_id: int) -> tuple[int, int, int, int]:
    values_by_key = {
        (1, 1): (0, 10, 20, 30),
        (2, 1): (0, 40, 50, 60),
        (1, 2): (0, 100, 200, 300),
        (2, 2): (0, 400, 500, 600),
    }
    return values_by_key[(position_id, round_id)]


def dtype_for_round(round_id: int) -> str:
    return "uint8" if round_id == 1 else "uint16"


def shared_json_path(output_root: Path, sample_id: str = SAMPLE_ID) -> Path:
    return output_root / "sample_shared" / f"{sample_id}.json"


def invocation_workspace(output_root: Path) -> Path:
    return (
        output_root / "sample_calibration_work" / INVOCATION_ID / f"sample_{SAMPLE_ID}"
    )


def expected_partial_path(
    output_root: Path,
    shard: SampleCalibrationShard,
) -> Path:
    return invocation_workspace(output_root) / f"shard_{shard.shard_id:04d}.npz"


def assert_only_shared_json(output_root: Path, sample_id: str = SAMPLE_ID) -> None:
    files = sorted(
        path.relative_to(output_root).as_posix()
        for path in output_root.rglob("*")
        if path.is_file()
    )
    assert files == [f"sample_shared/{sample_id}.json"]


def expected_shared_payload(cfg: SimpleNamespace) -> JsonObject:
    bounds_by_group = {
        (record.round_id, record.channel_id): record
        for record in expected_bounds(SAMPLE_POSITION_IDS)
    }
    positions: list[JsonObject] = []
    for position_id in SAMPLE_POSITION_IDS:
        volumes: list[JsonObject] = []
        for round_id, channel_id in SAMPLE_GROUPS:
            bounds = bounds_by_group[(round_id, channel_id)]
            volumes.append(
                {
                    "round_id": round_id,
                    "channel_id": channel_id,
                    "source_path": str(raw_path(cfg, position_id, round_id).resolve()),
                    "dtype": bounds.dtype,
                    "lower": bounds.lower,
                    "upper": bounds.upper,
                }
            )
        positions.append({"position_id": position_id, "volumes": volumes})
    return {
        "schema": "pystar.sample_shared",
        "schema_version": 1,
        "sample_id": SAMPLE_ID,
        "positions": positions,
    }


def raw_path(cfg: SimpleNamespace, position_id: int, round_id: int) -> Path:
    return (
        cfg.dataset.raw_data_path
        / f"round{round_id:03d}"
        / f"Position{position_id}"
        / "image_ch0.tif"
    )


def expected_bounds(position_ids: tuple[int, ...]) -> tuple[BoundsRecord, ...]:
    records: list[BoundsRecord] = []
    for round_id in (1, 2):
        dtype = dtype_for_round(round_id)
        histogram = np.zeros(HISTOGRAM_LENGTHS[dtype], dtype=np.int64)
        for position_id in position_ids:
            histogram += expected_histogram(position_id, round_id)
        records.append(
            BoundsRecord(
                round_id=round_id,
                channel_id=0,
                dtype=dtype,
                lower=quantile_from_counts(histogram, 0.25),
                upper=quantile_from_counts(histogram, 0.75),
                pixel_count=int(histogram.sum()),
            )
        )
    return tuple(records)


def expected_histogram(position_id: int, round_id: int) -> np.ndarray:
    dtype = dtype_for_round(round_id)
    pixels = np.asarray(raw_values(position_id, round_id), dtype=dtype)
    return np.bincount(pixels, minlength=HISTOGRAM_LENGTHS[dtype]).astype(np.int64)


def quantile_from_counts(histogram: np.ndarray, quantile: float) -> float:
    total = int(histogram.sum())
    rank = (total - 1) * quantile
    lower_rank = int(np.floor(rank))
    upper_rank = int(np.ceil(rank))
    cumulative = np.cumsum(histogram)
    lower_value = int(np.searchsorted(cumulative, lower_rank + 1, side="left"))
    upper_value = int(np.searchsorted(cumulative, upper_rank + 1, side="left"))
    return (1.0 - (rank - lower_rank)) * lower_value + (rank - lower_rank) * upper_value


def read_json(path: Path) -> JsonObject:
    return json.loads(path.read_text(encoding="utf-8"))
