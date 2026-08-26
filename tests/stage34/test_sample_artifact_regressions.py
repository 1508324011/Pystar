import json
from pathlib import Path

import pytest

from pystar._io_paths import SampleIdentifierPathError, get_sample_manifest_path
from pystar._sample_artifacts import (
    INTEGER_HISTOGRAM_LINEAR_ALGORITHM,
    SAMPLE_NORMALIZATION_BOUNDS_SCHEMA,
    SAMPLE_NORMALIZATION_BOUNDS_SCHEMA_VERSION,
    NormalizationBounds,
    NormalizationBoundsGroup,
    NormalizationBoundsGroupKey,
    SampleArtifactValidationError,
    SampleInputQcTable,
    load_reusable_normalization_bounds,
    write_normalization_bounds,
    write_sample_input_qc_tsv,
)


def _valid_bounds() -> NormalizationBounds:
    return NormalizationBounds(
        schema_name=SAMPLE_NORMALIZATION_BOUNDS_SCHEMA,
        schema_version=SAMPLE_NORMALIZATION_BOUNDS_SCHEMA_VERSION,
        algorithm=INTEGER_HISTOGRAM_LINEAR_ALGORITHM,
        groups=(
            NormalizationBoundsGroup(
                key=NormalizationBoundsGroupKey(round_id=1, channel_id=0),
                dtype="uint16",
                lower=12.5,
                upper=240.5,
                pixel_count=64,
            ),
        ),
    )


def test_input_qc_tsv_writer_serializes_tabular_rows(tmp_path: Path) -> None:
    # Given
    qc_path = tmp_path / "sample_tumor_A_input_qc.tsv"
    table = SampleInputQcTable(
        columns=("sample_id", "position_id", "status"),
        rows=(("tumor_A", "7", "readable"),),
    )

    # When
    write_sample_input_qc_tsv(qc_path, table)

    # Then
    assert (
        qc_path.read_text(encoding="utf-8")
        == "sample_id\tposition_id\tstatus\ntumor_A\t7\treadable\n"
    )


def test_failed_qc_publication_preserves_old_artifact_and_removes_temp_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    qc_path = tmp_path / "sample_tumor_A_input_qc.tsv"
    original = SampleInputQcTable(
        columns=("sample_id", "status"),
        rows=(("tumor_A", "readable"),),
    )
    replacement = SampleInputQcTable(
        columns=("sample_id", "status"),
        rows=(("tumor_A", "unreadable"),),
    )
    write_sample_input_qc_tsv(qc_path, original)
    original_contents = qc_path.read_text(encoding="utf-8")

    def reject_publication(source: Path, target: Path) -> Path:
        _ = source, target
        raise OSError("injected publication failure")

    monkeypatch.setattr(Path, "replace", reject_publication)

    with pytest.raises(OSError, match="injected publication failure"):
        write_sample_input_qc_tsv(qc_path, replacement)

    assert qc_path.read_text(encoding="utf-8") == original_contents
    assert list(qc_path.parent.glob(f".{qc_path.name}.*.tmp")) == []


@pytest.mark.parametrize("missing_field", ("schema", "schema_version", "algorithm"))
def test_reusable_bounds_rejects_incomplete_envelope(
    tmp_path: Path, missing_field: str
) -> None:
    # Given
    bounds_path = tmp_path / "sample_tumor_A_normalization_bounds.json"
    payload = _valid_bounds().model_dump(by_alias=True)
    del payload[missing_field]
    bounds_path.write_text(json.dumps(payload), encoding="utf-8")

    # When / Then
    with pytest.raises(SampleArtifactValidationError, match=missing_field):
        _ = load_reusable_normalization_bounds(
            bounds_path,
            required_groups=(NormalizationBoundsGroupKey(round_id=1, channel_id=0),),
        )


def test_reusable_bounds_rejects_non_finite_group_bounds(tmp_path: Path) -> None:
    # Given
    bounds_path = tmp_path / "sample_tumor_A_normalization_bounds.json"
    payload = _valid_bounds().model_dump(by_alias=True)
    payload["groups"][0]["lower"] = float("nan")
    bounds_path.write_text(json.dumps(payload), encoding="utf-8")

    # When / Then
    with pytest.raises(SampleArtifactValidationError, match="finite"):
        _ = load_reusable_normalization_bounds(
            bounds_path,
            required_groups=(NormalizationBoundsGroupKey(round_id=1, channel_id=0),),
        )


def test_failed_bounds_publication_preserves_old_artifact_and_removes_temp_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given
    bounds_path = tmp_path / "sample_tumor_A_normalization_bounds.json"
    original = _valid_bounds()
    replacement = original.model_copy(
        update={
            "groups": (
                NormalizationBoundsGroup(
                    key=NormalizationBoundsGroupKey(round_id=2, channel_id=1),
                    dtype="uint8",
                    lower=1.0,
                    upper=2.0,
                    pixel_count=2,
                ),
            )
        }
    )
    write_normalization_bounds(bounds_path, original)
    original_contents = bounds_path.read_text(encoding="utf-8")

    def reject_publication(source: Path, target: Path) -> Path:
        _ = source, target
        raise OSError("injected publication failure")

    monkeypatch.setattr(Path, "replace", reject_publication)

    # When / Then
    with pytest.raises(OSError, match="injected publication failure"):
        write_normalization_bounds(bounds_path, replacement)

    assert bounds_path.read_text(encoding="utf-8") == original_contents
    assert list(bounds_path.parent.glob(f".{bounds_path.name}.*.tmp")) == []


@pytest.mark.parametrize(
    "sample_id", ("sample id", " sample", "sample\tname", "sample\nname")
)
def test_sample_artifact_paths_reject_config_unsafe_whitespace_ids(
    tmp_path: Path, sample_id: str
) -> None:
    # Given
    output_root = tmp_path / "configured-output"

    # When / Then
    with pytest.raises(SampleIdentifierPathError, match="sample_id"):
        _ = get_sample_manifest_path(output_root, sample_id)
