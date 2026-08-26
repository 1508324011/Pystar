from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from pystar._sample_artifacts import INTEGER_HISTOGRAM_LINEAR_ALGORITHM
from pystar.infrastructure import (
    SUPPORTED_MATLAB_PREPROCESSING_METHODS,
    SUPPORTED_NATIVE_PREPROCESSING_METHODS,
    SUPPORTED_PREPROCESSING_METHODS,
    PreprocessingConfig,
    PreprocessingStep,
)
from pystar import preprocessing as preprocessing_module


def _unified_step(
    *,
    scope: str = "position",
    min_percentile: float = 0.0,
    max_percentile: float = 100.0,
    provider: str = "native",
    extra_params: dict[str, Any] | None = None,
) -> PreprocessingStep:
    params: dict[str, Any] = {
        "scope": scope,
        "min_percentile": min_percentile,
        "max_percentile": max_percentile,
    }
    if extra_params is not None:
        params.update(extra_params)
    return PreprocessingStep(
        method="clip_percentile_normalize",
        provider=provider,
        params=params,
    )


def test_legacy_clip_percentile_keeps_clip_only_behavior() -> None:
    image = np.array([0.0, 1.0, 2.0, 100.0], dtype=np.float32)
    result = preprocessing_module.op_clip_percentile(
        image,
        {"min_percentile": 25.0, "max_percentile": 75.0},
        {},
    )
    expected = np.clip(image, 0.75, 26.5)
    np.testing.assert_array_equal(result, expected)
    assert result.max() == pytest.approx(26.5)


def test_legacy_min_max_normalize_keeps_affine_and_constant_behavior() -> None:
    varying = np.array([2.0, 4.0, 6.0], dtype=np.float32)
    constant = np.full((2, 2), 7.0, dtype=np.float32)
    varying_result = preprocessing_module.op_min_max_normalize(varying, {}, {})
    constant_result = preprocessing_module.op_min_max_normalize(constant, {}, {})
    np.testing.assert_array_equal(
        varying_result,
        np.array([0.0, 0.5, 1.0], dtype=np.float32),
    )
    np.testing.assert_array_equal(constant_result, np.zeros_like(constant))


def test_unified_method_is_general_native_only_and_freezes_algorithm_label() -> None:
    assert "clip_percentile_normalize" in SUPPORTED_PREPROCESSING_METHODS
    assert "clip_percentile_normalize" in SUPPORTED_NATIVE_PREPROCESSING_METHODS
    assert "clip_percentile_normalize" not in SUPPORTED_MATLAB_PREPROCESSING_METHODS
    assert INTEGER_HISTOGRAM_LINEAR_ALGORITHM == "integer_histogram_linear_v1"


@pytest.mark.parametrize("scope", ("position", "sample"))
def test_unified_method_accepts_valid_first_native_configuration(scope: str) -> None:
    step = _unified_step(scope=scope, min_percentile=0.25, max_percentile=99.75)
    config = PreprocessingConfig(
        sequence=[step, PreprocessingStep(method="median_filter")]
    )
    assert config.sequence[0] == step
    assert config.sequence[0].params["scope"] == scope


@pytest.mark.parametrize(
    ("min_percentile", "max_percentile"),
    (
        (-0.01, 99.0),
        (0.0, 100.01),
        (50.0, 50.0),
        (75.0, 25.0),
        (float("nan"), 99.0),
        (0.0, float("inf")),
        (float("-inf"), 100.0),
    ),
)
def test_unified_method_rejects_invalid_percent_units_order_and_finiteness(
    min_percentile: float,
    max_percentile: float,
) -> None:
    with pytest.raises(ValidationError, match="percentiles must"):
        _ = _unified_step(
            min_percentile=min_percentile,
            max_percentile=max_percentile,
        )


@pytest.mark.parametrize(
    "params",
    (
        {"min_percentile": 0.0, "max_percentile": 100.0},
        {"scope": "position", "max_percentile": 100.0},
        {"scope": "position", "min_percentile": 0.0},
        {"scope": "position", "min_percentile": "0", "max_percentile": 100.0},
        {"scope": "position", "min_percentile": False, "max_percentile": 100.0},
        {
            "scope": "position",
            "min_percentile": 0.0,
            "max_percentile": 100.0,
            "algorithm": "integer_histogram_linear_v1",
        },
    ),
)
def test_unified_method_rejects_malformed_params(params: dict[str, Any]) -> None:
    with pytest.raises(
        ValidationError,
        match="params must contain exactly|percentiles must",
    ):
        _ = PreprocessingStep(
            method="clip_percentile_normalize",
            provider="native",
            params=params,
        )


def test_unified_method_rejects_unsupported_scope_and_matlab_provider() -> None:
    with pytest.raises(ValidationError, match="scope"):
        _ = _unified_step(scope="round")
    with pytest.raises(ValidationError, match="matlab"):
        _ = _unified_step(provider="matlab")


def test_unified_method_rejects_duplicate_misplaced_and_legacy_normalizers() -> None:
    unified = _unified_step()
    with pytest.raises(ValidationError, match="first"):
        _ = PreprocessingConfig(
            sequence=[PreprocessingStep(method="median_filter"), unified]
        )
    with pytest.raises(ValidationError, match="at most once"):
        _ = PreprocessingConfig(sequence=[unified, unified])
    for legacy_method in ("clip_percentile", "min_max_normalize"):
        with pytest.raises(ValidationError, match=legacy_method):
            _ = PreprocessingConfig(
                sequence=[unified, PreprocessingStep(method=legacy_method)]
            )
