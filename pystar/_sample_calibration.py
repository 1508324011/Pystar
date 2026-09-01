"""Private integer-histogram calibration primitives for sample preflight."""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Final, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ._sample_artifacts import (
    INTEGER_HISTOGRAM_LINEAR_ALGORITHM,
    NormalizationBounds,
    NormalizationBoundsGroup,
    NormalizationBoundsGroupKey,
    SAMPLE_NORMALIZATION_BOUNDS_SCHEMA,
    SAMPLE_NORMALIZATION_BOUNDS_SCHEMA_VERSION,
)
from .infrastructure import ExperimentConfig


HistogramDtype = Literal["uint8", "uint16"]
HISTOGRAM_LENGTHS: Final[dict[HistogramDtype, int]] = {"uint8": 256, "uint16": 65536}


@dataclass(frozen=True, slots=True)
class SampleManifestVolumeError(ValueError):
    reason: str

    def __str__(self) -> str:
        return f"Sample manifest volume is invalid: {self.reason}"


class SampleManifestDeferredPath(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["dataset_pattern"]


class SampleManifestVolume(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    sample_id: str
    position_id: int = Field(strict=True, gt=0)
    round_id: int = Field(strict=True, gt=0)
    channel_id: int = Field(strict=True, ge=0)
    source_path: str | None = None
    deferred_path: SampleManifestDeferredPath | None = None

    @model_validator(mode="after")
    def validate_path_choice(self) -> SampleManifestVolume:
        has_exact_path = self.source_path is not None
        has_deferred_path = self.deferred_path is not None
        if has_exact_path == has_deferred_path:
            raise SampleManifestVolumeError(
                "exact source_path or deferred_path must be provided, but not both"
            )
        if self.source_path is not None and not self.source_path.strip():
            raise SampleManifestVolumeError("source_path must not be empty")
        return self


class SampleManifest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)

    schema_name: Literal["pystar.sample_manifest"] = Field(alias="schema")
    schema_version: Literal[1]
    sample_id: str
    volumes: tuple[SampleManifestVolume, ...] = Field(min_length=1)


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
        step
        for step in sequence
        if getattr(step, "method", None) == "clip_percentile_normalize"
    )
    if not normalizers:
        return None
    if len(normalizers) != 1:
        raise NormalizationConfigurationError(
            "clip_percentile_normalize must occur once"
        )

    step = normalizers[0]
    if getattr(step, "provider", "native") != "native":
        raise NormalizationConfigurationError(
            "clip_percentile_normalize requires provider='native'"
        )
    params = step.params
    scope = params.get("scope", "position")
    if not isinstance(scope, str) or scope not in {"position", "sample"}:
        raise NormalizationConfigurationError(
            "normalization scope must be position or sample"
        )
    min_value = params.get("min_percentile", 0.1)
    max_value = params.get("max_percentile", 99.9)
    if isinstance(min_value, bool) or not isinstance(min_value, (int, float)):
        raise NormalizationConfigurationError("min_percentile must be numeric")
    if isinstance(max_value, bool) or not isinstance(max_value, (int, float)):
        raise NormalizationConfigurationError("max_percentile must be numeric")
    min_percentile = float(min_value)
    max_percentile = float(max_value)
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


def write_sample_manifest(path: Path, manifest: SampleManifest) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(
                manifest.model_dump_json(indent=2, by_alias=True, exclude_none=True)
            )
            temporary_file.write("\n")
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        temporary_path.replace(path)
    except OSError:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


@dataclass(frozen=True, slots=True)
class HistogramObservation:
    """One raw volume's exact integer histogram for a calibration group."""

    key: NormalizationBoundsGroupKey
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
    dtype = pixels.dtype
    if dtype == np.dtype("uint8"):
        histogram_dtype: HistogramDtype = "uint8"
    elif dtype == np.dtype("uint16"):
        histogram_dtype = "uint16"
    else:
        raise HistogramCalibrationError(f"unsupported dtype {dtype}")

    histogram = np.bincount(
        pixels.reshape(-1), minlength=HISTOGRAM_LENGTHS[histogram_dtype]
    ).astype(np.int64, copy=False)
    return histogram_dtype, histogram, int(pixels.size)


def quantile_from_histogram(histogram: np.ndarray, quantile: float) -> float:
    """Compute a rank-interpolated quantile from an integer histogram."""
    total = int(histogram.sum())
    if total <= 0:
        raise HistogramCalibrationError("a calibration group contains no pixels")

    rank = (total - 1) * quantile
    lower_rank = math.floor(rank)
    upper_rank = math.ceil(rank)
    cumulative = np.cumsum(histogram)
    lower_value = int(np.searchsorted(cumulative, lower_rank + 1, side="left"))
    upper_value = int(np.searchsorted(cumulative, upper_rank + 1, side="left"))
    fraction = rank - lower_rank
    return (1.0 - fraction) * lower_value + fraction * upper_value


def calibrate_histograms(
    observations: tuple[HistogramObservation, ...],
    min_percentile: float,
    max_percentile: float,
) -> NormalizationBounds:
    """Pool group histograms and construct validated reusable normalization bounds."""
    if not 0.0 <= min_percentile < max_percentile <= 100.0:
        raise HistogramCalibrationError(
            "percentiles must satisfy 0 <= min_percentile < max_percentile <= 100"
        )

    pooled: dict[tuple[int, int], tuple[HistogramDtype, np.ndarray, int]] = {}
    for observation in observations:
        group_key = (observation.key.round_id, observation.key.channel_id)
        existing = pooled.get(group_key)
        if existing is None:
            pooled[group_key] = (
                observation.dtype,
                observation.histogram.copy(),
                observation.pixel_count,
            )
            continue
        dtype, histogram, pixel_count = existing
        if dtype != observation.dtype:
            raise HistogramCalibrationError(
                "mixed dtype in group "
                f"(round={observation.key.round_id}, channel={observation.key.channel_id})"
            )
        histogram += observation.histogram
        pooled[group_key] = (dtype, histogram, pixel_count + observation.pixel_count)

    groups: list[NormalizationBoundsGroup] = []
    for (round_id, channel_id), (dtype, histogram, pixel_count) in pooled.items():
        lower = quantile_from_histogram(histogram, min_percentile / 100.0)
        upper = quantile_from_histogram(histogram, max_percentile / 100.0)
        try:
            groups.append(
                NormalizationBoundsGroup(
                    key=NormalizationBoundsGroupKey(
                        round_id=round_id,
                        channel_id=channel_id,
                    ),
                    dtype=dtype,
                    lower=lower,
                    upper=upper,
                    pixel_count=pixel_count,
                )
            )
        except ValueError as exc:
            raise HistogramCalibrationError(str(exc)) from exc

    if not groups:
        raise HistogramCalibrationError(
            "no sequencing-channel histograms were collected"
        )
    return NormalizationBounds(
        schema_name=SAMPLE_NORMALIZATION_BOUNDS_SCHEMA,
        schema_version=SAMPLE_NORMALIZATION_BOUNDS_SCHEMA_VERSION,
        algorithm=INTEGER_HISTOGRAM_LINEAR_ALGORITHM,
        groups=tuple(groups),
    )
