"""Exact raw-integer percentile normalization primitives."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real
from typing import cast, Final, Literal

import numpy as np
from numpy.typing import NDArray
from skimage.util import img_as_ubyte


IntegerHistogramDtype = Literal["uint8", "uint16"]
INTEGER_HISTOGRAM_LENGTHS: Final[dict[IntegerHistogramDtype, int]] = {
    "uint8": 256,
    "uint16": 65536,
}


@dataclass(frozen=True, slots=True)
class IntegerPercentileRange:
    min_percentile: float
    max_percentile: float


@dataclass(frozen=True, slots=True)
class IntegerHistogram:
    dtype: IntegerHistogramDtype
    bins: NDArray[np.int64]
    pixel_count: int


@dataclass(frozen=True, slots=True)
class GroupedIntegerHistogram:
    group_key: tuple[int, int]
    histogram: IntegerHistogram


@dataclass(frozen=True, slots=True)
class GroupedIntegerHistogramBounds:
    group_key: tuple[int, int]
    dtype: IntegerHistogramDtype
    lower: float
    upper: float
    pixel_count: int


class IntegerNormalizationError(ValueError):
    __slots__ = ("reason",)

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason

    def __str__(self) -> str:
        return f"Integer percentile normalization is invalid: {self.reason}"


def _require_supported_integer_image(
    image: NDArray[np.generic],
) -> IntegerHistogramDtype:
    if image.dtype == np.dtype(np.uint8):
        return "uint8"
    if image.dtype == np.dtype(np.uint16):
        return "uint16"
    raise IntegerNormalizationError(
        f"raw dtype must be uint8 or uint16; got {image.dtype}"
    )


def _require_numeric(value: float, *, label: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise IntegerNormalizationError(f"{label} must be a finite numeric value")
    numeric_value = float(value)
    if not math.isfinite(numeric_value):
        raise IntegerNormalizationError(f"{label} must be a finite numeric value")
    return numeric_value


def _require_percentile_pair(
    min_percentile: float,
    max_percentile: float,
) -> IntegerPercentileRange:
    values = (min_percentile, max_percentile)
    if any(isinstance(value, (bool, np.bool_)) for value in values):
        raise IntegerNormalizationError(
            "percentiles must be finite numeric percentages"
        )
    if any(not isinstance(value, Real) for value in values):
        raise IntegerNormalizationError(
            "percentiles must be finite numeric percentages"
        )
    if not all(math.isfinite(float(value)) for value in values):
        raise IntegerNormalizationError(
            "percentiles must be finite numeric percentages"
        )
    if not 0.0 <= float(min_percentile) < float(max_percentile) <= 100.0:
        raise IntegerNormalizationError(
            "percentiles must satisfy 0 <= min_percentile < max_percentile <= 100"
        )
    return IntegerPercentileRange(float(min_percentile), float(max_percentile))


def integer_percentile_range(
    *,
    min_percentile: float,
    max_percentile: float,
) -> IntegerPercentileRange:
    return _require_percentile_pair(min_percentile, max_percentile)


def _require_percentile(percentile: float) -> float:
    percentile_value = _require_numeric(percentile, label="percentile")
    if not 0.0 <= percentile_value <= 100.0:
        raise IntegerNormalizationError(
            "percentile must satisfy 0 <= percentile <= 100"
        )
    return percentile_value


def integer_histogram_for_image(image: NDArray[np.generic]) -> IntegerHistogram:
    histogram_dtype = _require_supported_integer_image(image)
    histogram = np.bincount(
        image.reshape(-1), minlength=INTEGER_HISTOGRAM_LENGTHS[histogram_dtype]
    ).astype(np.int64, copy=False)
    return IntegerHistogram(
        dtype=histogram_dtype,
        bins=histogram,
        pixel_count=int(image.size),
    )


def _histogram_linear_percentile(
    cumulative_histogram: NDArray[np.int64],
    pixel_count: int,
    percentile: float,
) -> float:
    rank = (pixel_count - 1) * percentile / 100.0
    rank_below = math.floor(rank)
    rank_above = math.ceil(rank)
    value_below = int(np.searchsorted(cumulative_histogram, rank_below, side="right"))
    value_above = int(np.searchsorted(cumulative_histogram, rank_above, side="right"))
    fraction = rank - rank_below
    return float(value_below + fraction * (value_above - value_below))


def integer_histogram_percentile(
    histogram: IntegerHistogram,
    percentile: float,
) -> float:
    percentile_value = _require_percentile(percentile)
    histogram_pixel_count = int(histogram.bins.sum())
    if histogram_pixel_count <= 0:
        raise IntegerNormalizationError("a calibration group contains no pixels")
    cumulative = np.cumsum(histogram.bins, dtype=np.int64)
    return _histogram_linear_percentile(
        cumulative,
        histogram_pixel_count,
        percentile_value,
    )


def integer_histogram_bounds(
    histogram: IntegerHistogram,
    percentiles: IntegerPercentileRange,
) -> tuple[float, float]:
    lower = integer_histogram_percentile(histogram, percentiles.min_percentile)
    upper = integer_histogram_percentile(histogram, percentiles.max_percentile)
    if upper <= lower:
        raise IntegerNormalizationError(
            "selected percentiles must resolve to distinct lower and upper bounds"
        )
    return lower, upper


def pool_integer_histogram_bounds(
    observations: tuple[GroupedIntegerHistogram, ...],
    percentiles: IntegerPercentileRange,
) -> tuple[GroupedIntegerHistogramBounds, ...]:
    pooled: dict[tuple[int, int], IntegerHistogram] = {}
    for observation in observations:
        group_key = observation.group_key
        histogram = observation.histogram
        existing = pooled.get(group_key)
        if existing is None:
            pooled[group_key] = IntegerHistogram(
                dtype=histogram.dtype,
                bins=histogram.bins.copy(),
                pixel_count=histogram.pixel_count,
            )
            continue
        if existing.dtype != histogram.dtype:
            raise IntegerNormalizationError(
                f"mixed dtype in group (round={group_key[0]}, channel={group_key[1]})"
            )
        pooled[group_key] = IntegerHistogram(
            dtype=existing.dtype,
            bins=existing.bins + histogram.bins,
            pixel_count=existing.pixel_count + histogram.pixel_count,
        )

    if not pooled:
        raise IntegerNormalizationError(
            "no sequencing-channel histograms were collected"
        )

    bounds: list[GroupedIntegerHistogramBounds] = []
    for group_key, histogram in pooled.items():
        lower, upper = integer_histogram_bounds(histogram, percentiles)
        bounds.append(
            GroupedIntegerHistogramBounds(
                group_key=group_key,
                dtype=histogram.dtype,
                lower=lower,
                upper=upper,
                pixel_count=histogram.pixel_count,
            )
        )
    return tuple(bounds)


def integer_histogram_percentile_bounds(
    image: NDArray[np.generic],
    *,
    min_percentile: float,
    max_percentile: float,
) -> tuple[float, float]:
    """Compute exact empirical linear percentiles from a uint8/uint16 histogram."""

    percentiles = integer_percentile_range(
        min_percentile=min_percentile,
        max_percentile=max_percentile,
    )
    if image.size == 0:
        raise IntegerNormalizationError("raw image must not be empty")

    histogram = integer_histogram_for_image(image)
    return integer_histogram_bounds(histogram, percentiles)


def clip_percentile_normalize(
    image: NDArray[np.generic],
    *,
    lower: float,
    upper: float,
) -> NDArray[np.float32]:
    """Clip raw integer values to bounds and affinely normalize them to [0, 1]."""

    _require_supported_integer_image(image)
    lower_value = _require_numeric(lower, label="lower bound")
    upper_value = _require_numeric(upper, label="upper bound")
    if upper_value <= lower_value:
        raise IntegerNormalizationError("upper bound must be greater than lower bound")

    result = image.astype(np.float32)
    np.clip(result, lower_value, upper_value, out=result)
    np.subtract(result, lower_value, out=result)
    np.divide(result, upper_value - lower_value, out=result)
    return result


def normalized_float_to_uint8(image: NDArray[np.generic]) -> NDArray[np.uint8]:
    return cast(NDArray[np.uint8], img_as_ubyte(np.clip(image, 0, 1)))
