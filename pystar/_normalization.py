"""Exact raw-integer percentile normalization primitives."""

from __future__ import annotations

import math
from numbers import Real
from typing import Tuple

import numpy as np
from numpy.typing import NDArray


class IntegerNormalizationError(ValueError):
    __slots__ = ("reason",)

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason

    def __str__(self) -> str:
        return f"Integer percentile normalization is invalid: {self.reason}"


def _require_supported_integer_image(image: NDArray[np.generic]) -> None:
    if image.dtype not in (np.dtype(np.uint8), np.dtype(np.uint16)):
        raise IntegerNormalizationError(
            f"raw dtype must be uint8 or uint16; got {image.dtype}"
        )


def _require_percentile_pair(
    min_percentile: float,
    max_percentile: float,
) -> None:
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


def integer_histogram_percentile_bounds(
    image: NDArray[np.generic],
    *,
    min_percentile: float,
    max_percentile: float,
) -> Tuple[float, float]:
    """Compute exact empirical linear percentiles from a uint8/uint16 histogram."""

    _require_supported_integer_image(image)
    _require_percentile_pair(min_percentile, max_percentile)
    if image.size == 0:
        raise IntegerNormalizationError("raw image must not be empty")

    value_count = int(np.iinfo(image.dtype).max) + 1
    histogram = np.bincount(image.reshape(-1), minlength=value_count)
    cumulative = np.cumsum(histogram, dtype=np.int64)
    pixel_count = int(image.size)
    lower = _histogram_linear_percentile(
        cumulative,
        pixel_count,
        float(min_percentile),
    )
    upper = _histogram_linear_percentile(
        cumulative,
        pixel_count,
        float(max_percentile),
    )
    if upper <= lower:
        raise IntegerNormalizationError(
            "selected percentiles must resolve to distinct lower and upper bounds"
        )
    return lower, upper


def clip_percentile_normalize(
    image: NDArray[np.generic],
    *,
    lower: float,
    upper: float,
) -> NDArray[np.float32]:
    """Clip raw integer values to bounds and affinely normalize them to [0, 1]."""

    _require_supported_integer_image(image)
    if not math.isfinite(lower) or not math.isfinite(upper):
        raise IntegerNormalizationError("lower and upper bounds must be finite")
    if upper <= lower:
        raise IntegerNormalizationError("upper bound must be greater than lower bound")

    result = image.astype(np.float32)
    np.clip(result, lower, upper, out=result)
    np.subtract(result, lower, out=result)
    np.divide(result, upper - lower, out=result)
    return result
