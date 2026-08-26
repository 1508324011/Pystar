"""Private persistence contracts for flat sample-level artifacts."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


SAMPLE_NORMALIZATION_BOUNDS_SCHEMA: Final = "pystar.sample_normalization_bounds"
SAMPLE_NORMALIZATION_BOUNDS_SCHEMA_VERSION: Final = 1
INTEGER_HISTOGRAM_LINEAR_ALGORITHM: Final = "integer_histogram_linear_v1"
IntegerHistogramDtype = Literal["uint8", "uint16"]


@dataclass(frozen=True, slots=True)
class SampleArtifactValidationError(ValueError):
    path: Path
    reason: str

    def __str__(self) -> str:
        return f"Sample normalization bounds artifact at {self.path} is invalid: {self.reason}"


@dataclass(frozen=True, slots=True)
class SampleInputQcTableError(ValueError):
    reason: str

    def __str__(self) -> str:
        return f"Sample input QC table is invalid: {self.reason}"


@dataclass(frozen=True, slots=True)
class _NormalizationBoundsStructureError(ValueError):
    reason: str

    def __str__(self) -> str:
        return f"Sample normalization bounds structure is invalid: {self.reason}"


class NormalizationBoundsGroupKey(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    round_id: int = Field(strict=True, gt=0)
    channel_id: int = Field(strict=True, ge=0)


class NormalizationBoundsGroup(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    key: NormalizationBoundsGroupKey
    dtype: IntegerHistogramDtype
    lower: float = Field(strict=True)
    upper: float = Field(strict=True)
    pixel_count: int = Field(strict=True, gt=0)

    @model_validator(mode="after")
    def validate_ordered_bounds(self) -> NormalizationBoundsGroup:
        if not math.isfinite(self.lower) or not math.isfinite(self.upper):
            raise _NormalizationBoundsStructureError("lower and upper must be finite")
        if self.upper <= self.lower:
            raise _NormalizationBoundsStructureError("upper must be greater than lower")
        return self


class NormalizationBounds(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)

    schema_name: Literal["pystar.sample_normalization_bounds"] = Field(alias="schema")
    schema_version: Literal[1]
    algorithm: Literal["integer_histogram_linear_v1"]
    groups: tuple[NormalizationBoundsGroup, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_unique_groups(self) -> NormalizationBounds:
        keys = tuple(
            (group.key.round_id, group.key.channel_id) for group in self.groups
        )
        if len(set(keys)) != len(keys):
            raise _NormalizationBoundsStructureError(
                "groups must not contain duplicate round/channel keys"
            )
        return self


@dataclass(frozen=True, slots=True)
class SampleInputQcTable:
    columns: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]

    def __post_init__(self) -> None:
        if not self.columns:
            raise SampleInputQcTableError("columns must not be empty")
        if len(set(self.columns)) != len(self.columns):
            raise SampleInputQcTableError("columns must be unique")
        for index, row in enumerate(self.rows, start=1):
            if len(row) != len(self.columns):
                raise SampleInputQcTableError(
                    f"row {index} has {len(row)} values for {len(self.columns)} columns"
                )


def write_normalization_bounds(path: Path, bounds: NormalizationBounds) -> None:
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
            temporary_file.write(bounds.model_dump_json(indent=2, by_alias=True))
            temporary_file.write("\n")
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        temporary_path.replace(path)
    except OSError:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


def load_reusable_normalization_bounds(
    path: Path,
    required_groups: tuple[NormalizationBoundsGroupKey, ...],
) -> NormalizationBounds:
    try:
        bounds = NormalizationBounds.model_validate_json(
            path.read_text(encoding="utf-8")
        )
    except (UnicodeDecodeError, ValidationError) as exc:
        raise SampleArtifactValidationError(path, str(exc)) from exc

    available_groups = tuple(group.key for group in bounds.groups)
    missing_groups = tuple(
        group for group in required_groups if group not in available_groups
    )
    if missing_groups:
        missing_text = ", ".join(
            f"(round={group.round_id}, channel={group.channel_id})"
            for group in missing_groups
        )
        raise SampleArtifactValidationError(
            path, f"missing required groups: {missing_text}"
        )
    return bounds


def write_sample_input_qc_tsv(path: Path, table: SampleInputQcTable) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
            writer.writerow(table.columns)
            writer.writerows(table.rows)
            stream.flush()
            os.fsync(stream.fileno())
        temporary_path.replace(path)
    except OSError:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise
