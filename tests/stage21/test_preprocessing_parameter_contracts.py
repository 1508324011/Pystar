"""Reject misspelled or invalid algorithm parameters before opening images."""

import pytest

from pystar.infrastructure import SUPPORTED_PREPROCESSING_METHODS, PreprocessingStep


@pytest.mark.parametrize("method", sorted(SUPPORTED_PREPROCESSING_METHODS))
def test_unknown_preprocessing_parameter_is_rejected(method: str) -> None:
    with pytest.raises(ValueError):
        PreprocessingStep(method=method, params={"sigam": 2})


@pytest.mark.parametrize(
    ("method", "params"),
    [
        ("gaussian_blur", {"sigma": -1}),
        ("gaussian_blur", {"sigma": float("nan")}),
        ("gaussian_blur", {"sigma": "2"}),
        ("gaussian_blur", {"sigma": True}),
        ("median_filter", {"kernel_size": 2.5}),
        ("histogram_match", {"scope": "inter_roun"}),
        ("gamma_correction", {"gamma": -1}),
        ("difference_of_gaussians", {"bg_sigma": 0}),
        ("clip_percentile", {"min_percentile": 99, "max_percentile": 1}),
        ("clahe", {"nbins": 0}),
        ("morpho_reconstruction_contrast", {"workers": True}),
        ("morpho_reconstruction_contrast", {"downsample_factor": 0}),
    ],
)
def test_invalid_parameter_values_fail_at_configuration_load(
    method: str, params: dict
) -> None:
    with pytest.raises(ValueError):
        PreprocessingStep(method=method, params=params)


def test_provider_specific_morphology_parameters() -> None:
    native = {"radius": 2.5, "downsample_factor": 0.5, "workers": 2}
    matlab = {"radius": 3, "height": 1}
    assert (
        PreprocessingStep(method="morpho_reconstruction_contrast", params=native).params
        == native
    )
    assert (
        PreprocessingStep(
            method="morpho_reconstruction_contrast", provider="matlab", params=matlab
        ).params
        == matlab
    )
    with pytest.raises(ValueError):
        PreprocessingStep(method="morpho_reconstruction_contrast", params={"height": 1})
    with pytest.raises(ValueError):
        PreprocessingStep(
            method="morpho_reconstruction_contrast",
            provider="matlab",
            params={"workers": 2},
        )


def test_omitted_optional_parameters_keep_existing_defaults() -> None:
    assert PreprocessingStep(method="gaussian_blur").params == {}
    assert PreprocessingStep(method="histogram_match").params == {}
