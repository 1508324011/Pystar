"""Private persistence contracts for sample_shared artifacts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from ._atomic_text import write_atomic_text


SAMPLE_SHARED_SCHEMA: Final = "pystar.sample_shared"
SAMPLE_SHARED_SCHEMA_VERSION: Final = 1
SampleSharedDtype = Literal["uint8", "uint16"]


@dataclass(frozen=True, slots=True)
class SampleSharedArtifactValidationError(ValueError):
    path: Path
    reason: str

    def __str__(self) -> str:
        return f"Sample shared artifact at {self.path} is invalid: {self.reason}"


@dataclass(frozen=True, slots=True)
class SampleSharedStructureError(ValueError):
    reason: str

    def __str__(self) -> str:
        return f"Sample shared artifact structure is invalid: {self.reason}"


@dataclass(frozen=True, slots=True)
class SampleSharedGroupKey:
    round_id: int
    channel_id: int


@dataclass(frozen=True, slots=True)
class SampleSharedExpectation:
    sample_id: str
    position_ids: tuple[int, ...]
    sequencing_groups: tuple[SampleSharedGroupKey, ...]


class SampleSharedVolume(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    round_id: int = Field(strict=True, gt=0)
    channel_id: int = Field(strict=True, ge=0)
    source_path: Path
    dtype: SampleSharedDtype
    lower: float = Field(strict=True, allow_inf_nan=False)
    upper: float = Field(strict=True, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_volume(self) -> SampleSharedVolume:
        if not self.source_path.is_absolute():
            raise SampleSharedStructureError("source_path must be absolute")
        if self.source_path != self.source_path.resolve():
            raise SampleSharedStructureError("source_path must be resolved")
        if self.lower >= self.upper:
            raise SampleSharedStructureError("lower must be less than upper")
        return self


class SampleSharedPosition(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    position_id: int = Field(strict=True, gt=0)
    volumes: tuple[SampleSharedVolume, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_unique_groups(self) -> SampleSharedPosition:
        keys = tuple((volume.round_id, volume.channel_id) for volume in self.volumes)
        if len(set(keys)) != len(keys):
            raise SampleSharedStructureError("volumes contain duplicate groups")
        return self


class SampleSharedArtifact(BaseModel):
    model_config = ConfigDict(
        frozen=True, extra="forbid", populate_by_name=True, strict=True
    )

    schema_name: Literal["pystar.sample_shared"] = Field(alias="schema")
    schema_version: Literal[1]
    sample_id: str = Field(min_length=1)
    positions: tuple[SampleSharedPosition, ...] = Field(min_length=1)

    @field_validator("schema_version", mode="before")
    @classmethod
    def validate_schema_version_type(
        cls, value: int | float | bool | str | None
    ) -> int | float | bool | str | None:
        if type(value) is not int:
            raise SampleSharedStructureError("schema_version must be integer 1")
        return value

    @model_validator(mode="after")
    def validate_unique_positions(self) -> SampleSharedArtifact:
        position_ids = tuple(position.position_id for position in self.positions)
        if len(set(position_ids)) != len(position_ids):
            raise SampleSharedStructureError("positions contain duplicate ids")
        reference_position = self.positions[0]
        reference_groups = tuple(
            (volume.round_id, volume.channel_id)
            for volume in reference_position.volumes
        )
        reference_facts = {
            (volume.round_id, volume.channel_id): (
                volume.dtype,
                volume.lower,
                volume.upper,
            )
            for volume in reference_position.volumes
        }
        for position in self.positions[1:]:
            groups = tuple(
                (volume.round_id, volume.channel_id) for volume in position.volumes
            )
            if groups != reference_groups:
                raise SampleSharedStructureError(
                    "positions must share identical round/channel groups"
                )
            for volume in position.volumes:
                group = (volume.round_id, volume.channel_id)
                if (volume.dtype, volume.lower, volume.upper) != reference_facts[group]:
                    raise SampleSharedStructureError(
                        "shared dtype and bounds must match across positions"
                    )
        return self


def load_sample_shared_artifact(
    path: Path, expected: SampleSharedExpectation
) -> SampleSharedArtifact:
    try:
        artifact = SampleSharedArtifact.model_validate_json(
            path.read_text(encoding="utf-8")
        )
    except (OSError, UnicodeDecodeError, ValidationError) as exc:
        raise SampleSharedArtifactValidationError(path, str(exc)) from exc
    if artifact.sample_id != expected.sample_id:
        raise SampleSharedArtifactValidationError(path, "sample_id does not match")
    _validate_sample_shared_coverage(path, artifact, expected)
    return artifact


def write_sample_shared_artifact(path: Path, artifact: SampleSharedArtifact) -> None:
    write_atomic_text(path, artifact.model_dump_json(indent=2, by_alias=True))


def _validate_sample_shared_coverage(
    path: Path,
    artifact: SampleSharedArtifact,
    expected: SampleSharedExpectation,
) -> None:
    position_ids = tuple(position.position_id for position in artifact.positions)
    if position_ids != expected.position_ids:
        raise SampleSharedArtifactValidationError(
            path, "position coverage does not match"
        )
    for position in artifact.positions:
        groups = tuple(
            (volume.round_id, volume.channel_id) for volume in position.volumes
        )
        expected_groups = tuple(
            (group.round_id, group.channel_id) for group in expected.sequencing_groups
        )
        if groups != expected_groups:
            raise SampleSharedArtifactValidationError(
                path, "group coverage does not match"
            )
