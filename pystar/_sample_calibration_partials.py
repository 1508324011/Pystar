from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final
from zipfile import BadZipFile

import numpy as np

from ._sample_artifacts import NormalizationBoundsGroupKey
from ._sample_calibration import HISTOGRAM_LENGTHS, HistogramDtype
from ._sample_calibration_plan import (
    SampleCalibrationPartial,
    SampleCalibrationPartialExpectation,
    SampleCalibrationPartialGroup,
    SampleCalibrationPathRecord,
)


SAMPLE_CALIBRATION_PARTIAL_SCHEMA_VERSION: Final = 1
SAMPLE_CALIBRATION_PARTIAL_KEYS: Final[tuple[str, ...]] = (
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
SAMPLE_CALIBRATION_DTYPE_CODES: Final[dict[HistogramDtype, int]] = {
    "uint8": 1,
    "uint16": 2,
}
_DTYPES_BY_CODE: Final[dict[int, HistogramDtype]] = {1: "uint8", 2: "uint16"}
_READ_ERRORS: Final[tuple[type[Exception], ...]] = (
    BadZipFile,
    EOFError,
    IndexError,
    KeyError,
    OSError,
    TypeError,
    UnicodeDecodeError,
    ValueError,
)


@dataclass(frozen=True, slots=True)
class SampleCalibrationPartialReadError(ValueError):
    path: Path
    reason: str

    def __str__(self) -> str:
        return f"sample calibration partial at {self.path} is invalid: {self.reason}"


def load_sample_calibration_partial(
    path: Path, expectation: SampleCalibrationPartialExpectation
) -> SampleCalibrationPartial:
    try:
        with np.load(path, allow_pickle=False) as arrays:
            _expect(
                path,
                tuple(arrays.files) == SAMPLE_CALIBRATION_PARTIAL_KEYS,
                "unexpected NPZ fields",
            )
            loaded = {name: arrays[name] for name in SAMPLE_CALIBRATION_PARTIAL_KEYS}
        partial = _parse_partial(path, loaded)
        _validate_partial(path, partial, expectation)
    except SampleCalibrationPartialReadError:
        raise
    except _READ_ERRORS as exc:
        raise SampleCalibrationPartialReadError(path, str(exc)) from exc
    return partial


def _parse_partial(
    path: Path, arrays: dict[str, np.ndarray]
) -> SampleCalibrationPartial:
    _reject_object_arrays(path, arrays)
    _expect(
        path,
        _int(path, arrays, "schema_version")
        == SAMPLE_CALIBRATION_PARTIAL_SCHEMA_VERSION,
        "schema_version does not match",
    )
    return SampleCalibrationPartial(
        invocation_id=_text(path, arrays, "invocation_id"),
        sample_id=_text(path, arrays, "sample_id"),
        shard_id=_int(path, arrays, "shard_id"),
        position_ids=_ints(path, arrays, "position_ids"),
        groups=_groups(path, arrays),
        paths=_paths(path, arrays),
    )


def _groups(
    path: Path, arrays: dict[str, np.ndarray]
) -> tuple[SampleCalibrationPartialGroup, ...]:
    round_ids = _ints(path, arrays, "group_round_ids")
    channel_ids = _ints(path, arrays, "group_channel_ids")
    dtype_codes = _ints(path, arrays, "group_dtype_codes")
    offsets = _ints(path, arrays, "histogram_offsets")
    bins = _int_array(path, arrays, "histogram_bins")
    group_count = len(round_ids)
    _expect(
        path,
        len(channel_ids) == group_count and len(dtype_codes) == group_count,
        "group arrays have mismatched lengths",
    )
    _expect(
        path,
        len(offsets) == group_count + 1 and offsets[:1] == (0,),
        "histogram offsets are invalid",
    )
    _expect(
        path,
        offsets[-1] == int(bins.size)
        and all(left <= right for left, right in zip(offsets, offsets[1:])),
        "histogram offsets do not match bins",
    )
    _expect(path, not bool(np.any(bins < 0)), "histogram bins must be nonnegative")

    groups: list[SampleCalibrationPartialGroup] = []
    for index, (dtype_code, start, stop) in enumerate(
        zip(dtype_codes, offsets, offsets[1:])
    ):
        dtype = _dtype(path, dtype_code)
        histogram = bins[start:stop].astype(np.int64, copy=True)
        _expect(
            path,
            histogram.size == HISTOGRAM_LENGTHS[dtype],
            "histogram width does not match dtype",
        )
        _expect(
            path, int(histogram.sum()) > 0, "histogram pixel count must be positive"
        )
        groups.append(
            SampleCalibrationPartialGroup(
                key=NormalizationBoundsGroupKey(
                    round_id=round_ids[index], channel_id=channel_ids[index]
                ),
                dtype=dtype,
                histogram=histogram,
            )
        )
    return tuple(groups)


def _paths(
    path: Path, arrays: dict[str, np.ndarray]
) -> tuple[SampleCalibrationPathRecord, ...]:
    position_ids = _ints(path, arrays, "path_position_ids")
    round_ids = _ints(path, arrays, "path_round_ids")
    channel_ids = _ints(path, arrays, "path_channel_ids")
    source_paths = _texts(path, arrays, "source_paths")
    _expect(
        path,
        len(position_ids) == len(round_ids) == len(channel_ids) == len(source_paths),
        "source path arrays have mismatched lengths",
    )
    return tuple(
        SampleCalibrationPathRecord(position_id, round_id, channel_id, source_path)
        for position_id, round_id, channel_id, source_path in zip(
            position_ids, round_ids, channel_ids, source_paths
        )
    )


def _validate_partial(
    path: Path,
    partial: SampleCalibrationPartial,
    expectation: SampleCalibrationPartialExpectation,
) -> None:
    expected = expectation
    checks = (
        (partial.invocation_id, expected.invocation_id, "invocation_id does not match"),
        (partial.sample_id, expected.sample_id, "sample_id does not match"),
        (partial.shard_id, expected.shard_id, "shard_id does not match"),
        (
            partial.position_ids,
            expected.position_ids,
            "position coverage does not match",
        ),
    )
    for actual, expected, reason in checks:
        _expect(path, actual == expected, reason)
    group_keys = tuple(
        (group.key.round_id, group.key.channel_id) for group in partial.groups
    )
    _expect(path, group_keys == expectation.groups, "group coverage does not match")
    expected_paths = tuple(
        (position_id, round_id, channel_id)
        for position_id in expectation.position_ids
        for round_id, channel_id in expectation.groups
    )
    actual_paths = tuple(
        (record.position_id, record.round_id, record.channel_id)
        for record in partial.paths
    )
    _expect(path, actual_paths == expected_paths, "source path coverage does not match")
    for record in partial.paths:
        source_path = Path(record.source_path)
        _expect(
            path,
            source_path.is_absolute() and source_path == source_path.resolve(),
            "source paths must be absolute and resolved",
        )


def _reject_object_arrays(path: Path, arrays: dict[str, np.ndarray]) -> None:
    for name, array in arrays.items():
        _expect(path, not array.dtype.hasobject, f"{name} uses object dtype")


def _int(path: Path, arrays: dict[str, np.ndarray], name: str) -> int:
    array = arrays[name]
    _expect(
        path,
        array.ndim == 0 and array.dtype.kind in "iu",
        f"{name} has invalid shape or dtype",
    )
    return int(array.item())


def _text(path: Path, arrays: dict[str, np.ndarray], name: str) -> str:
    array = arrays[name]
    _expect(
        path,
        array.ndim == 0 and array.dtype.kind in "US",
        f"{name} has invalid shape or dtype",
    )
    return _text_value(path, name, array.item())


def _ints(path: Path, arrays: dict[str, np.ndarray], name: str) -> tuple[int, ...]:
    return tuple(int(value) for value in _int_array(path, arrays, name).tolist())


def _int_array(path: Path, arrays: dict[str, np.ndarray], name: str) -> np.ndarray:
    array = arrays[name]
    _expect(
        path,
        array.ndim == 1 and array.dtype.kind in "iu",
        f"{name} has invalid shape or dtype",
    )
    return array.astype(np.int64, copy=False)


def _texts(path: Path, arrays: dict[str, np.ndarray], name: str) -> tuple[str, ...]:
    array = arrays[name]
    _expect(
        path,
        array.ndim == 1 and array.dtype.kind in "US",
        f"{name} has invalid shape or dtype",
    )
    return tuple(_text_value(path, name, value) for value in array.tolist())


def _text_value(path: Path, name: str, value: str | bytes) -> str:
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise SampleCalibrationPartialReadError(
                path, f"{name} is not UTF-8"
            ) from exc
    return value


def _dtype(path: Path, code: int) -> HistogramDtype:
    try:
        return _DTYPES_BY_CODE[code]
    except KeyError as exc:
        raise SampleCalibrationPartialReadError(path, "unknown dtype code") from exc


def _expect(path: Path, condition: bool, reason: str) -> None:
    if not condition:
        raise SampleCalibrationPartialReadError(path, reason)
