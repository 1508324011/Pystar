from __future__ import annotations

import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal, Final

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from ._sample_artifacts import NormalizationBoundsGroupKey
from ._sample_calibration import HISTOGRAM_LENGTHS, HistogramDtype


SAMPLE_CALIBRATION_PARTIAL_SCHEMA: Final = "pystar.sample_calibration_partial"
SAMPLE_CALIBRATION_PARTIAL_SCHEMA_VERSION: Final = 1
PartialStatus = Literal["complete", "failed"]
VolumeStatus = Literal[
    "readable",
    "missing",
    "ambiguous",
    "invalid_pattern",
    "unreadable",
    "unsupported_dtype",
]


class SampleCalibrationPartialVolume(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    sample_id: str
    position_id: int = Field(strict=True, gt=0)
    round_id: int = Field(strict=True, gt=0)
    channel_id: int = Field(strict=True, ge=0)
    source_path: str
    status: VolumeStatus
    dtype: str
    pixel_count: int = Field(strict=True, ge=0)
    error: str


class SampleCalibrationPartialGroup(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    key: NormalizationBoundsGroupKey
    dtype: HistogramDtype
    bins: tuple[int, ...] = Field(min_length=1)
    pixel_count: int = Field(strict=True, gt=0)

    @model_validator(mode="after")
    def validate_bins(self) -> SampleCalibrationPartialGroup:
        if len(self.bins) != HISTOGRAM_LENGTHS[self.dtype]:
            raise ValueError("histogram bin count does not match dtype")
        if any(value < 0 for value in self.bins):
            raise ValueError("histogram bins must be nonnegative")
        if sum(self.bins) != self.pixel_count:
            raise ValueError("histogram bin sum does not match pixel_count")
        return self


class SampleCalibrationPartial(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)

    schema_name: Literal["pystar.sample_calibration_partial"] = Field(alias="schema")
    schema_version: Literal[1]
    run_id: str
    sample_id: str
    shard_id: int = Field(strict=True, gt=0)
    position_ids: tuple[int, ...] = Field(min_length=1)
    status: PartialStatus
    error: str
    volumes: tuple[SampleCalibrationPartialVolume, ...]
    groups: tuple[SampleCalibrationPartialGroup, ...]

    @model_validator(mode="after")
    def validate_status_payload(self) -> SampleCalibrationPartial:
        if len(set(self.position_ids)) != len(self.position_ids):
            raise ValueError("partial position_ids must be unique")
        if self.status == "complete":
            if self.error:
                raise ValueError("complete partial must not have an error")
            if not self.groups:
                raise ValueError("complete partial must contain histogram groups")
            if any(volume.status != "readable" for volume in self.volumes):
                raise ValueError("complete partial volumes must all be readable")
        else:
            if not self.error:
                raise ValueError("failed partial must include an error")
            if self.groups:
                raise ValueError("failed partial must not contain histogram groups")
        keys = tuple(
            (group.key.round_id, group.key.channel_id) for group in self.groups
        )
        if len(set(keys)) != len(keys):
            raise ValueError("partial groups must be unique")
        return self


def write_sample_calibration_partial(
    path: Path, partial: SampleCalibrationPartial
) -> None:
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
            temporary_file.write(partial.model_dump_json(indent=2, by_alias=True))
            temporary_file.write("\n")
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        temporary_path.replace(path)
    except OSError:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


def load_sample_calibration_partial(path: Path) -> SampleCalibrationPartial:
    try:
        return SampleCalibrationPartial.model_validate_json(
            path.read_text(encoding="utf-8")
        )
    except (OSError, UnicodeDecodeError, ValidationError) as exc:
        raise ValueError(
            f"sample calibration partial at {path} is invalid: {exc}"
        ) from exc
