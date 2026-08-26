from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
import pytest

from pystar._sample_artifacts import NormalizationBoundsGroupKey
from pystar._sample_calibration import (
    HistogramCalibrationError,
    HistogramObservation,
    calibrate_histograms,
    histogram_for_pixels,
)


def _observation_for(
    key: NormalizationBoundsGroupKey,
    pixels: NDArray[np.uint8] | NDArray[np.uint16],
) -> HistogramObservation:
    dtype, histogram, pixel_count = histogram_for_pixels(pixels)
    return HistogramObservation(
        key=key,
        dtype=dtype,
        histogram=histogram,
        pixel_count=pixel_count,
    )


def test_sample_pooled_uint8_histogram_bounds_match_concatenated_raw_math() -> None:
    # Given: two uint8 raw volumes in the same round/channel group.
    key = NormalizationBoundsGroupKey(round_id=1, channel_id=0)
    observations = (
        _observation_for(key, np.array([0, 10, 20, 30], dtype=np.uint8)),
        _observation_for(key, np.array([40, 50, 60, 70], dtype=np.uint8)),
    )

    # When: the sample calibration path pools the histograms.
    bounds = calibrate_histograms(observations, 25.0, 75.0)

    # Then: bounds match sorting the concatenated raw values directly.
    group = bounds.groups[0]
    assert group.dtype == "uint8"
    assert group.lower == 17.5
    assert group.upper == 52.5
    assert group.pixel_count == 8


def test_sample_pooled_uint16_histogram_bounds_match_task2_oracle_math() -> None:
    # Given: two uint16 raw volumes matching the Task 2 independent oracle shape.
    key = NormalizationBoundsGroupKey(round_id=2, channel_id=0)
    observations = (
        _observation_for(key, np.array([0, 100, 300, 500], dtype=np.uint16)),
        _observation_for(key, np.array([0, 200, 400, 600], dtype=np.uint16)),
    )

    # When: the sample calibration path pools the histograms.
    bounds = calibrate_histograms(observations, 25.0, 75.0)

    # Then: rank interpolation matches the independent serial percentile oracle.
    group = bounds.groups[0]
    assert group.dtype == "uint16"
    assert group.lower == 75.0
    assert group.upper == 425.0
    assert group.pixel_count == 8


def test_sample_pooled_all_zero_histogram_rejects_constant_bounds() -> None:
    # Given: two all-zero uint8 volumes in one sample group.
    key = NormalizationBoundsGroupKey(round_id=1, channel_id=0)
    observations = (
        _observation_for(key, np.zeros((2, 2), dtype=np.uint8)),
        _observation_for(key, np.zeros((2, 2), dtype=np.uint8)),
    )

    # When/Then: pooled sample calibration fails before reusable bounds exist.
    with pytest.raises(HistogramCalibrationError) as exc_info:
        _ = calibrate_histograms(observations, 0.0, 100.0)
    assert (
        exc_info.value.reason
        == "selected percentiles must resolve to distinct lower and upper bounds"
    )
