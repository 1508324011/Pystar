from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from pystar import preprocessing as preprocessing_module
from pystar._normalization import IntegerNormalizationError


def test_existing_native_persistence_keeps_uint8_rounding(tmp_path: Path) -> None:
    sanitizer = preprocessing_module.DataSanitizer.__new__(
        preprocessing_module.DataSanitizer
    )
    item = preprocessing_module.NativeVolumeWorkItem(
        order_index=0,
        key=preprocessing_module.NativeVolumeKey(round_id=1, channel_id=0),
        input_path=tmp_path / "raw.tif",
        planned_output_path=tmp_path / "clean.tif",
        calibration_steps=(),
        extraction_steps=(),
        inter_round_reference_key=None,
        intra_round_reference_key=None,
        produces_inter_round_reference=False,
        produces_intra_round_reference=False,
    )
    written: list[NDArray[np.uint8]] = []

    def writer(image: NDArray[np.uint8], round_id: int, channel_id: int) -> Path:
        assert (round_id, channel_id) == (1, 0)
        written.append(image.copy())
        return tmp_path / "clean.tif"

    result = sanitizer._run_native_volume_work_item(
        item=item,
        raw_vol=np.array([0.0, 0.5, 1.0, 1.0 / 255.0], dtype=np.float32),
        output_writer=writer,
        reference_images={},
        load_ms=0.0,
        volume_started=time.perf_counter(),
    )
    assert result.output_path == tmp_path / "clean.tif"
    np.testing.assert_array_equal(
        written[0],
        np.array([0, 128, 255, 1], dtype=np.uint8),
    )


def test_integer_histogram_rank_interpolation_is_exact_with_duplicates() -> None:
    lower, upper = preprocessing_module.integer_histogram_percentile_bounds(
        np.array([0, 0, 10, 20], dtype=np.uint8),
        min_percentile=50.0,
        max_percentile=75.0,
    )
    assert lower == 5.0
    assert upper == 12.5


@pytest.mark.parametrize(
    ("image", "min_percentile", "max_percentile", "expected"),
    (
        (np.array([0, 10, 20, 30, 40], dtype=np.uint8), 12.5, 62.5, (5.0, 25.0)),
        (
            np.array([1000, 2000, 3000, 4000], dtype=np.uint16),
            25.0,
            75.0,
            (1750.0, 3250.0),
        ),
    ),
)
def test_integer_histogram_bounds_support_uint8_and_uint16(
    image: NDArray[np.uint8] | NDArray[np.uint16],
    min_percentile: float,
    max_percentile: float,
    expected: tuple[float, float],
) -> None:
    assert (
        preprocessing_module.integer_histogram_percentile_bounds(
            image,
            min_percentile=min_percentile,
            max_percentile=max_percentile,
        )
        == expected
    )


def test_raw_affine_normalization_clips_boundaries_and_supports_lower_above_zero() -> (
    None
):
    result = preprocessing_module.clip_percentile_normalize(
        np.array([0, 10, 20, 30, 40], dtype=np.uint16),
        lower=10.0,
        upper=30.0,
    )
    np.testing.assert_array_equal(
        result,
        np.array([0.0, 0.0, 0.5, 1.0, 1.0], dtype=np.float32),
    )
    assert result.dtype == np.float32


def test_lower_zero_affine_matches_xt18_upper_only_formula() -> None:
    image = np.array([0, 5, 10, 20], dtype=np.uint8)
    result = preprocessing_module.clip_percentile_normalize(
        image,
        lower=0.0,
        upper=10.0,
    )
    expected = np.minimum(image.astype(np.float32), 10.0) / 10.0
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    "image",
    (
        np.array([0.0, 1.0], dtype=np.float32),
        np.array([0, 1], dtype=np.int16),
        np.array([False, True], dtype=np.bool_),
    ),
)
def test_integer_histogram_and_affine_reject_unsupported_raw_dtype(
    image: NDArray[Any],
) -> None:
    expected_reason = f"raw dtype must be uint8 or uint16; got {image.dtype}"
    with pytest.raises(IntegerNormalizationError) as histogram_error:
        _ = preprocessing_module.integer_histogram_percentile_bounds(
            image,
            min_percentile=0.0,
            max_percentile=100.0,
        )
    assert histogram_error.value.reason == expected_reason

    with pytest.raises(IntegerNormalizationError) as normalize_error:
        _ = preprocessing_module.clip_percentile_normalize(
            image,
            lower=0.0,
            upper=1.0,
        )
    assert normalize_error.value.reason == expected_reason


@pytest.mark.parametrize(
    ("lower", "upper", "expected_reason"),
    (
        (1.0, 1.0, "upper bound must be greater than lower bound"),
        (2.0, 1.0, "upper bound must be greater than lower bound"),
        (float("nan"), 1.0, "lower bound must be a finite numeric value"),
        (0.0, float("inf"), "upper bound must be a finite numeric value"),
    ),
)
def test_raw_affine_rejects_invalid_or_non_finite_bounds(
    lower: float,
    upper: float,
    expected_reason: str,
) -> None:
    with pytest.raises(IntegerNormalizationError) as exc_info:
        _ = preprocessing_module.clip_percentile_normalize(
            np.array([0, 1], dtype=np.uint8),
            lower=lower,
            upper=upper,
        )
    assert exc_info.value.reason == expected_reason


def test_integer_histogram_rejects_empty_input() -> None:
    with pytest.raises(IntegerNormalizationError) as exc_info:
        _ = preprocessing_module.integer_histogram_percentile_bounds(
            np.array([], dtype=np.uint8),
            min_percentile=0.0,
            max_percentile=100.0,
        )
    assert exc_info.value.reason == "raw image must not be empty"


def test_integer_histogram_rejects_constant_input() -> None:
    with pytest.raises(IntegerNormalizationError) as exc_info:
        _ = preprocessing_module.integer_histogram_percentile_bounds(
            np.full((2, 3), 17, dtype=np.uint16),
            min_percentile=0.0,
            max_percentile=100.0,
        )
    assert (
        exc_info.value.reason
        == "selected percentiles must resolve to distinct lower and upper bounds"
    )


def test_processor_map_position_scope_uses_new_primitive_without_legacy_fallback() -> (
    None
):
    operation = preprocessing_module.PROCESSOR_MAP["clip_percentile_normalize"]
    result = operation(
        np.array([0, 10, 20, 30, 40], dtype=np.uint8),
        {"scope": "position", "min_percentile": 0.0, "max_percentile": 50.0},
        {},
    )
    np.testing.assert_array_equal(
        result,
        np.array([0.0, 0.5, 1.0, 1.0, 1.0], dtype=np.float32),
    )
    assert operation is preprocessing_module.op_clip_percentile_normalize


def test_processor_map_sample_scope_fails_without_scheduler_bounds_handoff() -> None:
    operation = preprocessing_module.PROCESSOR_MAP["clip_percentile_normalize"]
    with pytest.raises(IntegerNormalizationError) as exc_info:
        _ = operation(
            np.array([0, 10, 20], dtype=np.uint8),
            {"scope": "sample", "min_percentile": 0.0, "max_percentile": 100.0},
            {},
        )
    assert (
        exc_info.value.reason
        == "sample scope requires scheduler-provided bounds; no fallback is allowed"
    )
