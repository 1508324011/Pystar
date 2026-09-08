"""Private integer-histogram calibration primitives for sample preflight."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from ._normalization import (
    INTEGER_HISTOGRAM_LENGTHS,
    GroupedIntegerHistogram,
    GroupedIntegerHistogramBounds,
    IntegerHistogram,
    IntegerHistogramDtype,
    IntegerNormalizationError,
    integer_histogram_for_image,
    integer_histogram_percentile,
    integer_percentile_range,
    pool_integer_histogram_bounds,
)
from .infrastructure import ExperimentConfig


HistogramDtype = IntegerHistogramDtype
HISTOGRAM_LENGTHS = INTEGER_HISTOGRAM_LENGTHS


@dataclass(frozen=True, slots=True)
class NormalizationConfigurationError(ValueError):
    """Raised when the configured unified normalizer cannot be calibrated."""

    reason: str

    def __str__(self) -> str:
        return f"Normalization configuration is invalid: {self.reason}"


@dataclass(frozen=True, slots=True)
class NormalizationSpec:
    scope: Literal["position", "sample"]
    min_percentile: float
    max_percentile: float


def normalization_spec(config: ExperimentConfig) -> NormalizationSpec | None:
    sequence = config.pipeline.preprocessing.sequence
    normalizers = tuple(
        step for step in sequence if step.method == "clip_percentile_normalize"
    )
    if not normalizers:
        return None
    if len(normalizers) != 1:
        raise NormalizationConfigurationError(
            "clip_percentile_normalize must occur once"
        )

    step = normalizers[0]
    if step.provider != "native":
        raise NormalizationConfigurationError(
            "clip_percentile_normalize requires provider='native'"
        )
    params = step.params
    scope_value = params.get("scope", "position")
    if scope_value == "position":
        scope: Literal["position", "sample"] = "position"
    elif scope_value == "sample":
        scope = "sample"
    else:
        raise NormalizationConfigurationError(
            "normalization scope must be position or sample"
        )
    min_value = params.get("min_percentile", 0.1)
    max_value = params.get("max_percentile", 99.9)
    if isinstance(min_value, bool) or not isinstance(min_value, (int, float)):
        raise NormalizationConfigurationError("min_percentile must be numeric")
    if isinstance(max_value, bool) or not isinstance(max_value, (int, float)):
        raise NormalizationConfigurationError("max_percentile must be numeric")
    try:
        min_percentile = float(min_value)
        max_percentile = float(max_value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise NormalizationConfigurationError(
            "normalization percentiles must be finite numeric values"
        ) from exc
    if not 0.0 <= min_percentile < max_percentile <= 100.0:
        raise NormalizationConfigurationError(
            "percentiles must satisfy 0 <= min_percentile < max_percentile <= 100"
        )
    return NormalizationSpec(scope, min_percentile, max_percentile)


def sequencing_volumes(config: ExperimentConfig) -> tuple[tuple[int, int], ...]:
    return tuple(
        (round_id, channel_id)
        for round_id in sorted(config.dataset.round_structure)
        for channel_id in sorted(config.dataset.round_structure[round_id])
        if config.dataset.channel_roles.get(channel_id) == "seq"
    )


@dataclass(frozen=True, slots=True)
class HistogramObservation:
    """One raw volume's exact integer histogram for a calibration group."""

    group_key: tuple[int, int]
    dtype: HistogramDtype
    histogram: np.ndarray
    pixel_count: int


class HistogramCalibrationError(ValueError):
    """Raised when raw histograms cannot produce valid reusable bounds."""

    __slots__ = ("reason",)

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason

    def __str__(self) -> str:
        return f"Integer histogram calibration failed: {self.reason}"


def histogram_for_pixels(pixels: np.ndarray) -> tuple[HistogramDtype, np.ndarray, int]:
    """Return an exact fixed-width histogram without concatenating raw volumes."""
    try:
        histogram = integer_histogram_for_image(pixels)
    except IntegerNormalizationError as exc:
        raise HistogramCalibrationError(exc.reason) from exc
    return histogram.dtype, histogram.bins, histogram.pixel_count


def quantile_from_histogram(histogram: np.ndarray, quantile: float) -> float:
    """Compute a rank-interpolated quantile from an integer histogram."""
    try:
        return integer_histogram_percentile(
            IntegerHistogram(
                dtype="uint16"
                if len(histogram) == HISTOGRAM_LENGTHS["uint16"]
                else "uint8",
                bins=histogram.astype(np.int64, copy=False),
                pixel_count=int(histogram.sum()),
            ),
            quantile * 100.0,
        )
    except IntegerNormalizationError as exc:
        raise HistogramCalibrationError(exc.reason) from exc


def calibrate_histograms(
    observations: tuple[HistogramObservation, ...],
    min_percentile: float,
    max_percentile: float,
) -> tuple[GroupedIntegerHistogramBounds, ...]:
    """Pool group histograms and return validated normalization bounds."""
    try:
        percentile_range = integer_percentile_range(
            min_percentile=min_percentile,
            max_percentile=max_percentile,
        )
        return pool_integer_histogram_bounds(
            tuple(
                GroupedIntegerHistogram(
                    group_key=observation.group_key,
                    histogram=IntegerHistogram(
                        dtype=observation.dtype,
                        bins=observation.histogram,
                        pixel_count=observation.pixel_count,
                    ),
                )
                for observation in observations
            ),
            percentile_range,
        )
    except IntegerNormalizationError as exc:
        raise HistogramCalibrationError(exc.reason) from exc
