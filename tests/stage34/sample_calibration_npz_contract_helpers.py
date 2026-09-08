from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

import numpy as np

from pystar._sample_calibration_plan import (
    SampleCalibrationPlan,
    SampleCalibrationShard,
)
from pystar.infrastructure import ExperimentConfig

from sample_calibration_distributed_contract_helpers import (
    DTYPE_CODES,
    HISTOGRAM_LENGTHS,
    INVOCATION_ID,
    SAMPLE_GROUPS,
    SAMPLE_ID,
    dtype_for_round,
    expected_histogram,
    expected_partial_path,
    raw_path,
)


FaultKind = Literal[
    "none",
    "malformed_shape",
    "negative_bins",
    "mixed_dtype",
    "wrong_invocation",
    "wrong_sample",
    "wrong_shard",
    "missing_schema_version",
    "extra_field",
    "schema_version_2",
    "float_shard_id",
    "scalar_group_round_ids",
    "float_group_round_ids",
    "short_group_channel_ids",
    "bad_offsets_start",
    "descending_offsets",
    "oversized_offsets",
    "short_uint8_histogram",
    "zero_pixel_histogram",
    "unknown_dtype_code",
    "scalar_source_paths",
    "short_source_paths",
    "object_source_paths",
    "non_utf8_source_path",
    "relative_source_path",
    "unresolved_source_path",
    "wrong_position_coverage",
    "wrong_path_round",
]
PartialArrays = dict[str, np.ndarray]
FaultMutator = Callable[[PartialArrays], None]


@dataclass(frozen=True, slots=True)
class NpzFixture:
    cfg: ExperimentConfig
    output_root: Path
    plan: SampleCalibrationPlan
    invocation_id: str = INVOCATION_ID
    sample_id: str = SAMPLE_ID


def write_contract_npz_partial(
    fixture: NpzFixture,
    shard: SampleCalibrationShard,
    fault: FaultKind = "none",
) -> Path:
    path = expected_partial_path(fixture.output_root, shard)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = _partial_arrays(fixture, shard)
    for mutate in FAULT_MUTATORS[fault]:
        mutate(arrays)
    np.savez_compressed(path, **arrays)
    return path


def write_truncated_npz_partial(
    fixture: NpzFixture,
    shard: SampleCalibrationShard,
) -> Path:
    path = expected_partial_path(fixture.output_root, shard)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"PK\x03\x04truncated sample calibration partial")
    return path


def _partial_arrays(
    fixture: NpzFixture, shard: SampleCalibrationShard
) -> PartialArrays:
    histograms = tuple(
        sum_histograms(shard.position_ids, round_id)
        for round_id, _channel_id in SAMPLE_GROUPS
    )
    bins = np.concatenate(histograms).astype(np.int64, copy=False)
    return {
        "schema_version": np.asarray(1, dtype=np.int16),
        "invocation_id": np.asarray(fixture.invocation_id),
        "sample_id": np.asarray(fixture.sample_id),
        "shard_id": np.asarray(shard.shard_id, dtype=np.int32),
        "position_ids": np.asarray(shard.position_ids, dtype=np.int32),
        "group_round_ids": np.asarray(
            [key[0] for key in SAMPLE_GROUPS], dtype=np.int32
        ),
        "group_channel_ids": np.asarray(
            [key[1] for key in SAMPLE_GROUPS], dtype=np.int32
        ),
        "group_dtype_codes": np.asarray(
            [DTYPE_CODES[dtype_for_round(round_id)] for round_id, _ in SAMPLE_GROUPS],
            dtype=np.uint8,
        ),
        "histogram_offsets": np.asarray(
            [0, *np.cumsum([histogram.size for histogram in histograms])],
            dtype=np.int64,
        ),
        "histogram_bins": bins,
        "path_position_ids": np.asarray(path_position_ids(shard), dtype=np.int32),
        "path_round_ids": np.asarray(path_round_ids(shard), dtype=np.int32),
        "path_channel_ids": np.asarray(path_channel_ids(shard), dtype=np.int32),
        "source_paths": np.asarray(source_paths(fixture, shard), dtype=np.str_),
    }


def _set(name: str, value: np.ndarray) -> FaultMutator:
    def mutate(arrays: PartialArrays) -> None:
        arrays[name] = value

    return mutate


def _drop(name: str) -> FaultMutator:
    def mutate(arrays: PartialArrays) -> None:
        del arrays[name]

    return mutate


def _set_item(name: str, index: int, value: int | str) -> FaultMutator:
    def mutate(arrays: PartialArrays) -> None:
        array = arrays[name].copy()
        array[index] = value
        arrays[name] = array

    return mutate


def _add_item(name: str, index: int, value: int) -> FaultMutator:
    def mutate(arrays: PartialArrays) -> None:
        array = arrays[name].copy()
        array[index] = array[index] + value
        arrays[name] = array

    return mutate


def _trim(name: str) -> FaultMutator:
    def mutate(arrays: PartialArrays) -> None:
        arrays[name] = arrays[name][:-1]

    return mutate


def _zero_first_histogram(arrays: PartialArrays) -> None:
    bins = arrays["histogram_bins"].copy()
    offsets = arrays["histogram_offsets"]
    bins[int(offsets[0]) : int(offsets[1])] = 0
    arrays["histogram_bins"] = bins


def _non_utf8_source_path(arrays: PartialArrays) -> None:
    source_paths = arrays["source_paths"].tolist()
    arrays["source_paths"] = np.asarray([b"\xff", *source_paths[1:]], dtype=np.bytes_)


FAULT_MUTATORS: Final[dict[FaultKind, tuple[FaultMutator, ...]]] = {
    "none": (),
    "malformed_shape": (_set("histogram_offsets", np.asarray([[0, 256, 65_792]])),),
    "negative_bins": (_set_item("histogram_bins", 0, -1),),
    "mixed_dtype": (_set_item("group_dtype_codes", 0, DTYPE_CODES["uint16"]),),
    "wrong_invocation": (_set("invocation_id", np.asarray("other-invocation")),),
    "wrong_sample": (_set("sample_id", np.asarray("other_sample")),),
    "wrong_shard": (_set("shard_id", np.asarray(101, dtype=np.int32)),),
    "missing_schema_version": (_drop("schema_version"),),
    "extra_field": (_set("unexpected", np.asarray(1, dtype=np.int16)),),
    "schema_version_2": (_set("schema_version", np.asarray(2, dtype=np.int16)),),
    "float_shard_id": (_set("shard_id", np.asarray(1.5, dtype=np.float64)),),
    "scalar_group_round_ids": (_set("group_round_ids", np.asarray(1, dtype=np.int32)),),
    "float_group_round_ids": (
        _set("group_round_ids", np.asarray([1.0, 2.0], dtype=np.float64)),
    ),
    "short_group_channel_ids": (_trim("group_channel_ids"),),
    "bad_offsets_start": (_set_item("histogram_offsets", 0, 1),),
    "descending_offsets": (_set_item("histogram_offsets", 1, -1),),
    "oversized_offsets": (_set_item("histogram_offsets", 2, 65_793),),
    "short_uint8_histogram": (
        _set("histogram_offsets", np.asarray([0, 128, 65_792], dtype=np.int64)),
    ),
    "zero_pixel_histogram": (_zero_first_histogram,),
    "unknown_dtype_code": (_set_item("group_dtype_codes", 0, 99),),
    "scalar_source_paths": (
        _set("source_paths", np.asarray("/pystar-fixture/source.tif")),
    ),
    "short_source_paths": (_trim("source_paths"),),
    "object_source_paths": (
        _set(
            "source_paths",
            np.asarray(["/pystar-fixture/source.tif"], dtype=object),
        ),
    ),
    "non_utf8_source_path": (_non_utf8_source_path,),
    "relative_source_path": (_set_item("source_paths", 0, "relative.tif"),),
    "unresolved_source_path": (
        _set_item(
            "source_paths",
            0,
            "/pystar-fixture/../pystar-fixture/unresolved.tif",
        ),
    ),
    "wrong_position_coverage": (
        _set("position_ids", np.asarray([999], dtype=np.int32)),
    ),
    "wrong_path_round": (_add_item("path_round_ids", 0, 10),),
}


def sum_histograms(position_ids: tuple[int, ...], round_id: int) -> np.ndarray:
    dtype = dtype_for_round(round_id)
    histogram = np.zeros(HISTOGRAM_LENGTHS[dtype], dtype=np.int64)
    for position_id in position_ids:
        histogram += expected_histogram(position_id, round_id)
    return histogram


def path_position_ids(shard: SampleCalibrationShard) -> tuple[int, ...]:
    return tuple(
        int(position_id)
        for position_id in shard.position_ids
        for _round_id, _channel_id in SAMPLE_GROUPS
    )


def path_round_ids(shard: SampleCalibrationShard) -> tuple[int, ...]:
    return tuple(
        round_id
        for _position_id in shard.position_ids
        for round_id, _channel_id in SAMPLE_GROUPS
    )


def path_channel_ids(shard: SampleCalibrationShard) -> tuple[int, ...]:
    return tuple(
        channel_id
        for _position_id in shard.position_ids
        for _round_id, channel_id in SAMPLE_GROUPS
    )


def source_paths(fixture: NpzFixture, shard: SampleCalibrationShard) -> tuple[str, ...]:
    return tuple(
        str(
            raw_path(fixture.cfg, int(position_id), int(round_id))
            .with_name(f"image_ch{channel_id}.tif")
            .resolve()
        )
        for position_id in shard.position_ids
        for round_id, channel_id in SAMPLE_GROUPS
    )
