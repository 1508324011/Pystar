"""Method-specific validation at the preprocessing configuration boundary."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class NoParameters(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class MedianParameters(NoParameters):
    kernel_size: int = Field(default=3, ge=1)


class GaussianParameters(NoParameters):
    sigma: float = Field(default=1.0, gt=0)


class HistogramParameters(NoParameters):
    scope: Literal["none", "inter_round", "intra_round"] = "none"


class MatlabHistogramParameters(NoParameters):
    scope: Literal["inter_round", "intra_round"]


class GammaParameters(NoParameters):
    gamma: float = Field(default=1.0, gt=0)


class DifferenceOfGaussiansParameters(NoParameters):
    spot_sigma: float = Field(default=1.0, gt=0)
    bg_sigma: float = Field(default=5.0, gt=0)


class PercentileParameters(NoParameters):
    min_percentile: float = Field(default=0.1, ge=0, le=100)
    max_percentile: float = Field(default=99.9, ge=0, le=100)

    @model_validator(mode="after")
    def validate_order(self) -> "PercentileParameters":
        if self.min_percentile >= self.max_percentile:
            raise ValueError("percentiles must satisfy min_percentile < max_percentile")
        return self


class ClaheParameters(NoParameters):
    clip_limit: float = Field(default=0.01, ge=0, le=1)
    nbins: int = Field(default=256, ge=1)


class MorphologyParameters(NoParameters):
    radius: float = Field(default=10.0, gt=0)
    downsample_factor: float = Field(default=0.25, gt=0)
    workers: int = Field(default=1, ge=1)


class MatlabMorphologyParameters(NoParameters):
    # Validation only; omitted values come from providers.matlab.preprocessing.morphology.
    radius: int = Field(default=1, ge=1)
    height: int = Field(default=1, ge=1)


PARAMETER_MODELS: dict[str, type[BaseModel]] = {
    "median_filter": MedianParameters,
    "gaussian_blur": GaussianParameters,
    "histogram_match": HistogramParameters,
    "gamma_correction": GammaParameters,
    "difference_of_gaussians": DifferenceOfGaussiansParameters,
    "clip_percentile": PercentileParameters,
    "clahe": ClaheParameters,
    "morpho_reconstruction_contrast": MorphologyParameters,
    "min_max_normalize": NoParameters,
    "none": NoParameters,
}
MATLAB_PARAMETER_MODELS: dict[str, type[BaseModel]] = {
    "histogram_match": MatlabHistogramParameters,
    "morpho_reconstruction_contrast": MatlabMorphologyParameters,
    "min_max_normalize": NoParameters,
    "none": NoParameters,
}
