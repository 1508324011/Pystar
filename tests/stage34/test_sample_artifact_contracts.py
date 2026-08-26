from __future__ import annotations

import os
from pathlib import Path

import pytest

from pystar._io_paths import get_fov_output_structure, get_sample_shared_path
from pystar._sample_artifacts import (
    SAMPLE_SHARED_SCHEMA,
    SAMPLE_SHARED_SCHEMA_VERSION,
    SampleSharedArtifact,
    SampleSharedArtifactValidationError,
    SampleSharedExpectation,
    SampleSharedGroupKey,
    SampleSharedPosition,
    SampleSharedVolume,
    load_sample_shared_artifact,
    write_sample_shared_artifact,
)

from sample_shared_contract_helpers import (
    JsonObject,
    sample_shared_path,
    shared_temp_files,
    write_malformed_shared_payload,
    write_shared_payload,
)


SAMPLE_ID = "sample_b"
SAMPLE_POSITIONS = (9, 10)
ROUND_IDS = (1, 2)
CHANNEL_ID = 0


def test_canonical_position_output_structure_remains_unchanged(tmp_path: Path) -> None:
    # Given
    output_root = tmp_path / "output"

    # When
    paths = get_fov_output_structure(output_root, 7)

    # Then
    expected_root = output_root / "Position7" / "output_pystar"
    assert paths == {
        "root": expected_root,
        "transforms": expected_root / "transforms",
        "spots": expected_root / "spots",
        "extraction": expected_root / "extraction",
        "decoded": expected_root / "decoded",
        "qc": expected_root / "qc_reports",
        "cleaned": expected_root / "clean_data",
    }
    assert all(path.is_dir() for path in paths.values())


def _source_path(tmp_path: Path, position_id: int, round_id: int) -> str:
    path = (
        tmp_path
        / "raw-authoritative"
        / SAMPLE_ID
        / f"Position{position_id}"
        / f"round{round_id:03d}_ch{CHANNEL_ID}.tif"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"fixture path marker")
    return str(path.resolve())


def _sample_shared_payload(
    tmp_path: Path, *, include_round_two: bool = True
) -> JsonObject:
    round_ids = ROUND_IDS if include_round_two else (ROUND_IDS[0],)
    return {
        "schema": SAMPLE_SHARED_SCHEMA,
        "schema_version": SAMPLE_SHARED_SCHEMA_VERSION,
        "sample_id": SAMPLE_ID,
        "positions": [
            {
                "position_id": position_id,
                "volumes": [
                    {
                        "round_id": round_id,
                        "channel_id": CHANNEL_ID,
                        "source_path": _source_path(tmp_path, position_id, round_id),
                        "dtype": "uint16",
                        "lower": float(round_id * 10),
                        "upper": float(round_id * 100),
                    }
                    for round_id in round_ids
                ],
            }
            for position_id in SAMPLE_POSITIONS
        ],
    }


def _sample_shared_expectation() -> SampleSharedExpectation:
    return SampleSharedExpectation(
        sample_id=SAMPLE_ID,
        position_ids=SAMPLE_POSITIONS,
        sequencing_groups=tuple(
            SampleSharedGroupKey(round_id, CHANNEL_ID) for round_id in ROUND_IDS
        ),
    )


def test_sample_shared_path_uses_final_authoritative_location(tmp_path: Path) -> None:
    # Given
    output_root = tmp_path / "output"

    # When
    path = get_sample_shared_path(output_root, SAMPLE_ID)

    # Then
    assert path == output_root / "sample_shared" / f"{SAMPLE_ID}.json"


def test_reader_rejects_malformed_sample_shared_json(tmp_path: Path) -> None:
    # Given
    path = sample_shared_path(tmp_path / "output", SAMPLE_ID)
    write_malformed_shared_payload(path)

    # When / Then
    with pytest.raises(SampleSharedArtifactValidationError):
        load_sample_shared_artifact(path, _sample_shared_expectation())


def test_reader_rejects_incomplete_sample_shared_coverage(tmp_path: Path) -> None:
    # Given
    path = sample_shared_path(tmp_path / "output", SAMPLE_ID)
    write_shared_payload(
        path, _sample_shared_payload(tmp_path, include_round_two=False)
    )

    # When / Then
    with pytest.raises(SampleSharedArtifactValidationError):
        load_sample_shared_artifact(path, _sample_shared_expectation())


def test_reader_rejects_extra_sample_shared_fields(tmp_path: Path) -> None:
    # Given
    path = sample_shared_path(tmp_path / "output", SAMPLE_ID)
    payload = _sample_shared_payload(tmp_path)
    payload["unexpected"] = "extra"
    write_shared_payload(path, payload)

    # When / Then
    with pytest.raises(SampleSharedArtifactValidationError):
        load_sample_shared_artifact(path, _sample_shared_expectation())


@pytest.mark.parametrize("positions", [(9, 9), (10, 9)])
def test_reader_rejects_duplicate_or_reordered_positions(
    tmp_path: Path, positions: tuple[int, int]
) -> None:
    # Given
    path = sample_shared_path(tmp_path / "output", SAMPLE_ID)
    payload = _sample_shared_payload(tmp_path)
    source_positions = payload["positions"]
    assert isinstance(source_positions, list)
    position_by_id = {
        position["position_id"]: position
        for position in source_positions
        if isinstance(position, dict)
    }
    payload["positions"] = [position_by_id[position_id] for position_id in positions]
    write_shared_payload(path, payload)

    # When / Then
    with pytest.raises(SampleSharedArtifactValidationError):
        load_sample_shared_artifact(path, _sample_shared_expectation())


def test_reader_rejects_unexpected_positions(tmp_path: Path) -> None:
    # Given
    path = sample_shared_path(tmp_path / "output", SAMPLE_ID)
    payload = _sample_shared_payload(tmp_path)
    source_positions = payload["positions"]
    assert isinstance(source_positions, list)
    first_position = source_positions[0]
    assert isinstance(first_position, dict)
    payload["positions"] = [*source_positions, {**first_position, "position_id": 11}]
    write_shared_payload(path, payload)

    # When / Then
    with pytest.raises(SampleSharedArtifactValidationError):
        load_sample_shared_artifact(path, _sample_shared_expectation())


def test_reader_rejects_duplicate_groups(tmp_path: Path) -> None:
    # Given
    path = sample_shared_path(tmp_path / "output", SAMPLE_ID)
    payload = _sample_shared_payload(tmp_path)
    positions = payload["positions"]
    assert isinstance(positions, list)
    first_position = positions[0]
    assert isinstance(first_position, dict)
    volumes = first_position["volumes"]
    assert isinstance(volumes, list)
    volumes.append(volumes[0])
    write_shared_payload(path, payload)

    # When / Then
    with pytest.raises(SampleSharedArtifactValidationError):
        load_sample_shared_artifact(path, _sample_shared_expectation())


def test_reader_rejects_unexpected_groups(tmp_path: Path) -> None:
    # Given
    path = sample_shared_path(tmp_path / "output", SAMPLE_ID)
    payload = _sample_shared_payload(tmp_path)
    positions = payload["positions"]
    assert isinstance(positions, list)
    first_position = positions[0]
    assert isinstance(first_position, dict)
    volumes = first_position["volumes"]
    assert isinstance(volumes, list)
    first_volume = volumes[0]
    assert isinstance(first_volume, dict)
    volumes.append({**first_volume, "round_id": ROUND_IDS[-1] + 1})
    write_shared_payload(path, payload)

    # When / Then
    with pytest.raises(SampleSharedArtifactValidationError):
        load_sample_shared_artifact(path, _sample_shared_expectation())


@pytest.mark.parametrize(
    "field, value",
    [("dtype", "float32"), ("lower", float("nan")), ("upper", float("inf"))],
)
def test_reader_rejects_unsupported_dtype_and_nonfinite_bounds(
    tmp_path: Path, field: str, value: str | float
) -> None:
    # Given
    path = sample_shared_path(tmp_path / "output", SAMPLE_ID)
    payload = _sample_shared_payload(tmp_path)
    positions = payload["positions"]
    assert isinstance(positions, list)
    first_position = positions[0]
    assert isinstance(first_position, dict)
    volumes = first_position["volumes"]
    assert isinstance(volumes, list)
    first_volume = volumes[0]
    assert isinstance(first_volume, dict)
    first_volume[field] = value
    write_shared_payload(path, payload)

    # When / Then
    with pytest.raises(SampleSharedArtifactValidationError):
        load_sample_shared_artifact(path, _sample_shared_expectation())


def test_reader_rejects_reversed_bounds(tmp_path: Path) -> None:
    # Given
    path = sample_shared_path(tmp_path / "output", SAMPLE_ID)
    payload = _sample_shared_payload(tmp_path)
    positions = payload["positions"]
    assert isinstance(positions, list)
    first_position = positions[0]
    assert isinstance(first_position, dict)
    volumes = first_position["volumes"]
    assert isinstance(volumes, list)
    first_volume = volumes[0]
    assert isinstance(first_volume, dict)
    first_volume["lower"] = 2.0
    first_volume["upper"] = 1.0
    write_shared_payload(path, payload)

    # When / Then
    with pytest.raises(SampleSharedArtifactValidationError):
        load_sample_shared_artifact(path, _sample_shared_expectation())


def _artifact_from_payload(payload: JsonObject) -> SampleSharedArtifact:
    return SampleSharedArtifact.model_validate(payload)


def _constructed_invalid_artifact(source_path: Path) -> SampleSharedArtifact:
    volume = SampleSharedVolume.model_construct(
        round_id=1,
        channel_id=CHANNEL_ID,
        source_path=source_path.resolve(),
        dtype="uint8",
        lower=2.0,
        upper=1.0,
    )
    position = SampleSharedPosition.model_construct(position_id=1, volumes=(volume,))
    return SampleSharedArtifact.model_construct(
        schema_name=SAMPLE_SHARED_SCHEMA,
        schema_version=SAMPLE_SHARED_SCHEMA_VERSION,
        sample_id=SAMPLE_ID,
        positions=(position,),
    )


def test_writer_validates_payload_before_touching_first_run_path(
    tmp_path: Path,
) -> None:
    # Given
    path = sample_shared_path(tmp_path / "output", SAMPLE_ID)
    source_path = tmp_path / "raw" / "image.tif"
    source_path.parent.mkdir(parents=True, exist_ok=True)
    source_path.write_bytes(b"fixture")

    # When / Then
    with pytest.raises(SampleSharedArtifactValidationError):
        write_sample_shared_artifact(path, _constructed_invalid_artifact(source_path))
    assert not path.exists()
    assert not path.parent.exists()


def test_writer_preserves_previous_json_when_replace_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Given
    path = sample_shared_path(tmp_path / "output", SAMPLE_ID)
    artifact = _artifact_from_payload(_sample_shared_payload(tmp_path))
    write_sample_shared_artifact(path, artifact)
    previous_bytes = path.read_bytes()

    def fail_replace(self: Path, target: str | os.PathLike[str]) -> Path:
        if self.name.startswith(f".{path.name}.") and Path(target) == path:
            raise OSError("blocked replace")
        return original_replace(self, target)

    original_replace = Path.replace
    monkeypatch.setattr(Path, "replace", fail_replace)

    # When / Then
    with pytest.raises(OSError):
        write_sample_shared_artifact(path, artifact)
    assert path.read_bytes() == previous_bytes
    assert shared_temp_files(path) == ()
