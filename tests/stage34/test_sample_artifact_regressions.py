from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import pytest
from sample_shared_contract_helpers import (
    JsonObject,
    JsonValue,
    expected_two_position_payload,
    output_files,
    sample_a_contract,
    shared_temp_files,
    write_initial_sample_raw,
    write_shared_payload,
)

from pystar._sample_artifacts import (
    SampleSharedArtifact,
    SampleSharedArtifactValidationError,
    SampleSharedExpectation,
    SampleSharedGroupKey,
    load_sample_shared_artifact,
    write_sample_shared_artifact,
)


class _CustomReplaceInterruption(BaseException):
    pass


@dataclass(frozen=True, slots=True)
class _InterruptedReplaceCase:
    exception_type: type[BaseException]
    has_existing_target: bool
    repeat_index: int


def _artifact_from_payload(payload: JsonObject) -> SampleSharedArtifact:
    return SampleSharedArtifact.model_validate_json(json.dumps(payload))


def _sample_a_expectation() -> SampleSharedExpectation:
    return SampleSharedExpectation(
        sample_id="sample_a",
        position_ids=(1, 2),
        sequencing_groups=(SampleSharedGroupKey(1, 0), SampleSharedGroupKey(2, 0)),
    )


def test_writer_leaves_only_authoritative_json(
    tmp_path: Path,
) -> None:
    # Given
    from sample_scheduler_helpers import config

    cfg = config(tmp_path, samples=(("sample_a", (1, 2)),))
    source_paths = write_initial_sample_raw(cfg)
    output_root = Path(cfg.pipeline.output.directory)
    contract = sample_a_contract(output_root)
    artifact = _artifact_from_payload(
        expected_two_position_payload(source_paths, (7.5, 42.5), (75.0, 425.0))
    )

    # When
    write_sample_shared_artifact(contract.path, artifact)

    # Then
    assert output_files(output_root) == ("sample_shared/sample_a.json",)


def test_written_json_contains_only_current_schema_paths_and_bounds(
    tmp_path: Path,
) -> None:
    # Given
    from sample_scheduler_helpers import config

    cfg = config(tmp_path, samples=(("sample_a", (1, 2)),))
    source_paths = write_initial_sample_raw(cfg)
    output_root = Path(cfg.pipeline.output.directory)
    contract = sample_a_contract(output_root)
    expected_payload = expected_two_position_payload(
        source_paths, (7.5, 42.5), (75.0, 425.0)
    )
    artifact = _artifact_from_payload(expected_payload)
    expectation = _sample_a_expectation()

    # When
    write_sample_shared_artifact(contract.path, artifact)
    loaded = load_sample_shared_artifact(contract.path, expectation)
    assert contract.path.is_file()
    payload = json.loads(contract.path.read_text(encoding="utf-8"))

    # Then
    assert loaded == artifact
    assert payload == expected_payload
    assert set(payload) == {"schema", "schema_version", "sample_id", "positions"}
    for position in payload["positions"]:
        assert set(position) == {"position_id", "volumes"}
        for volume in position["volumes"]:
            assert set(volume) == {
                "round_id",
                "channel_id",
                "source_path",
                "dtype",
                "lower",
                "upper",
            }


@pytest.mark.parametrize("schema_version", [True, 1.0])
def test_reader_rejects_non_integer_sample_shared_schema_versions(
    tmp_path: Path, schema_version: bool | float
) -> None:
    # Given
    from sample_scheduler_helpers import config

    cfg = config(tmp_path, samples=(("sample_a", (1, 2)),))
    source_paths = write_initial_sample_raw(cfg)
    output_root = Path(cfg.pipeline.output.directory)
    contract = sample_a_contract(output_root)
    payload = expected_two_position_payload(source_paths, (7.5, 42.5), (75.0, 425.0))
    payload["schema_version"] = schema_version
    write_shared_payload(contract.path, payload)

    # When / Then
    with pytest.raises(SampleSharedArtifactValidationError):
        load_sample_shared_artifact(contract.path, _sample_a_expectation())


@pytest.mark.parametrize(
    ("bound_name", "bound_value"), [("lower", "7.5"), ("upper", "42.5")]
)
def test_reader_rejects_string_sample_shared_bounds(
    tmp_path: Path, bound_name: str, bound_value: str
) -> None:
    # Given
    from sample_scheduler_helpers import config

    cfg = config(tmp_path, samples=(("sample_a", (1, 2)),))
    source_paths = write_initial_sample_raw(cfg)
    output_root = Path(cfg.pipeline.output.directory)
    contract = sample_a_contract(output_root)
    payload = expected_two_position_payload(source_paths, (7.5, 42.5), (75.0, 425.0))
    positions = payload["positions"]
    assert isinstance(positions, list)
    first_position = positions[0]
    assert isinstance(first_position, dict)
    volumes = first_position["volumes"]
    assert isinstance(volumes, list)
    first_volume = volumes[0]
    assert isinstance(first_volume, dict)
    first_volume[bound_name] = bound_value
    write_shared_payload(contract.path, payload)

    # When / Then
    with pytest.raises(SampleSharedArtifactValidationError):
        load_sample_shared_artifact(contract.path, _sample_a_expectation())


@pytest.mark.parametrize(
    "volume_update",
    [
        {"dtype": "uint16"},
        {"lower": 8.5},
        {"upper": 43.5},
    ],
)
def test_reader_rejects_position_divergent_sample_shared_dtype_and_bounds(
    tmp_path: Path, volume_update: Mapping[str, JsonValue]
) -> None:
    # Given
    from sample_scheduler_helpers import config

    cfg = config(tmp_path, samples=(("sample_a", (1, 2)),))
    source_paths = write_initial_sample_raw(cfg)
    output_root = Path(cfg.pipeline.output.directory)
    contract = sample_a_contract(output_root)
    payload = expected_two_position_payload(source_paths, (7.5, 42.5), (75.0, 425.0))
    positions = payload["positions"]
    assert isinstance(positions, list)
    second_position = positions[1]
    assert isinstance(second_position, dict)
    volumes = second_position["volumes"]
    assert isinstance(volumes, list)
    first_volume = volumes[0]
    assert isinstance(first_volume, dict)
    first_volume.update(volume_update)
    write_shared_payload(contract.path, payload)

    # When / Then
    with pytest.raises(SampleSharedArtifactValidationError):
        load_sample_shared_artifact(contract.path, _sample_a_expectation())


INTERRUPTED_REPLACE_CASES = tuple(
    _InterruptedReplaceCase(exception_type, has_existing_target, repeat_index)
    for exception_type in (OSError, KeyboardInterrupt, _CustomReplaceInterruption)
    for has_existing_target in (False, True)
    for repeat_index in range(3)
)


@pytest.mark.parametrize("replace_case", INTERRUPTED_REPLACE_CASES)
def test_writer_preserves_atomic_outputs_when_replace_is_interrupted(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    replace_case: _InterruptedReplaceCase,
) -> None:
    # Given
    from sample_scheduler_helpers import config

    cfg = config(tmp_path, samples=(("sample_a", (1, 2)),))
    source_paths = write_initial_sample_raw(cfg)
    output_root = Path(cfg.pipeline.output.directory)
    contract = sample_a_contract(output_root)
    artifact = _artifact_from_payload(
        expected_two_position_payload(source_paths, (7.5, 42.5), (75.0, 425.0))
    )
    existing_bytes = b'{"schema":"previous"}\n'
    contract.path.parent.mkdir(parents=True, exist_ok=True)
    if replace_case.has_existing_target:
        contract.path.write_bytes(existing_bytes)
    foreign_temp = contract.path.parent / f".{contract.path.name}.foreign.tmp"
    foreign_temp.write_text(f"foreign-{replace_case.repeat_index}", encoding="utf-8")

    def interrupt_replace(self: Path, target: str | os.PathLike[str]) -> Path:
        if (
            self.name.startswith(f".{contract.path.name}.")
            and Path(target) == contract.path
        ):
            raise replace_case.exception_type("replace interrupted")
        return original_replace(self, target)

    original_replace = Path.replace
    monkeypatch.setattr(Path, "replace", interrupt_replace)

    # When / Then
    with pytest.raises(replace_case.exception_type):
        write_sample_shared_artifact(contract.path, artifact)
    if replace_case.has_existing_target:
        assert contract.path.read_bytes() == existing_bytes
    else:
        assert not contract.path.exists()
    assert (
        foreign_temp.read_text(encoding="utf-8")
        == f"foreign-{replace_case.repeat_index}"
    )
    assert shared_temp_files(contract.path) == (foreign_temp.name,)
