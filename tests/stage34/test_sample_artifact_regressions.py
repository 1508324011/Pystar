from __future__ import annotations

import json
from pathlib import Path

from pystar._sample_artifacts import (
    SampleSharedArtifact,
    SampleSharedExpectation,
    SampleSharedGroupKey,
    load_sample_shared_artifact,
    write_sample_shared_artifact,
)

from sample_shared_contract_helpers import (
    expected_two_position_payload,
    output_files,
    sample_a_contract,
    write_initial_sample_raw,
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
    artifact = SampleSharedArtifact.model_validate(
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
    artifact = SampleSharedArtifact.model_validate(expected_payload)
    expectation = SampleSharedExpectation(
        sample_id="sample_a",
        position_ids=(1, 2),
        sequencing_groups=(SampleSharedGroupKey(1, 0), SampleSharedGroupKey(2, 0)),
    )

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
