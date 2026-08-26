import json
from pathlib import Path

import pytest

from pystar._io_paths import get_fov_output_structure
from pystar._io_paths import (
    SampleIdentifierPathError,
    get_sample_input_qc_path,
    get_sample_manifest_path,
    get_sample_normalization_bounds_path,
)
from pystar._sample_artifacts import (
    INTEGER_HISTOGRAM_LINEAR_ALGORITHM,
    SAMPLE_NORMALIZATION_BOUNDS_SCHEMA,
    SAMPLE_NORMALIZATION_BOUNDS_SCHEMA_VERSION,
    IntegerHistogramDtype,
    NormalizationBounds,
    NormalizationBoundsGroup,
    NormalizationBoundsGroupKey,
    SampleArtifactValidationError,
    SampleInputQcTable,
    SampleInputQcTableError,
    load_reusable_normalization_bounds,
    write_normalization_bounds,
)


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


def _bounds(*groups: NormalizationBoundsGroup) -> NormalizationBounds:
    return NormalizationBounds(
        schema_name=SAMPLE_NORMALIZATION_BOUNDS_SCHEMA,
        schema_version=SAMPLE_NORMALIZATION_BOUNDS_SCHEMA_VERSION,
        algorithm=INTEGER_HISTOGRAM_LINEAR_ALGORITHM,
        groups=groups,
    )


def _group(
    *,
    round_id: int,
    channel_id: int,
    dtype: IntegerHistogramDtype = "uint16",
) -> NormalizationBoundsGroup:
    return NormalizationBoundsGroup(
        key=NormalizationBoundsGroupKey(round_id=round_id, channel_id=channel_id),
        dtype=dtype,
        lower=12.5,
        upper=240.5,
        pixel_count=64,
    )


def test_sample_artifact_paths_use_the_configured_output_root(tmp_path: Path) -> None:
    # Given
    output_root = tmp_path / "configured-output"

    # When
    paths = (
        get_sample_manifest_path(output_root, "tumor_A"),
        get_sample_normalization_bounds_path(output_root, "tumor_A"),
        get_sample_input_qc_path(output_root, "tumor_A"),
    )

    # Then
    assert paths == (
        output_root / "sample_tumor_A_manifest.json",
        output_root / "sample_tumor_A_normalization_bounds.json",
        output_root / "sample_tumor_A_input_qc.tsv",
    )
    assert all(not path.exists() for path in paths)


@pytest.mark.parametrize(
    "sample_id", ("../escape", "nested/sample", r"nested\sample", ".", "")
)
def test_sample_artifact_paths_reject_unsafe_sample_ids(
    tmp_path: Path, sample_id: str
) -> None:
    # Given
    output_root = tmp_path / "configured-output"

    # When / Then
    with pytest.raises(SampleIdentifierPathError, match="sample_id"):
        _ = get_sample_manifest_path(output_root, sample_id)


def test_normalization_bounds_replacement_is_atomic_and_leaves_no_temp_file(
    tmp_path: Path,
) -> None:
    # Given
    bounds_path = tmp_path / "sample_tumor_A_normalization_bounds.json"
    original = _bounds(_group(round_id=1, channel_id=0, dtype="uint8"))
    replacement = _bounds(_group(round_id=2, channel_id=1))
    write_normalization_bounds(bounds_path, original)

    # When
    write_normalization_bounds(bounds_path, replacement)

    # Then
    assert (
        load_reusable_normalization_bounds(
            bounds_path,
            required_groups=(NormalizationBoundsGroupKey(round_id=2, channel_id=1),),
        )
        == replacement
    )
    assert list(bounds_path.parent.glob(f".{bounds_path.name}.*.tmp")) == []


def test_reusable_bounds_load_preserves_valid_group_records(tmp_path: Path) -> None:
    # Given
    bounds_path = tmp_path / "sample_tumor_A_normalization_bounds.json"
    persisted = _bounds(
        _group(round_id=1, channel_id=0, dtype="uint8"),
        _group(round_id=2, channel_id=3),
    )
    write_normalization_bounds(bounds_path, persisted)

    # When
    loaded = load_reusable_normalization_bounds(
        bounds_path,
        required_groups=(
            NormalizationBoundsGroupKey(round_id=1, channel_id=0),
            NormalizationBoundsGroupKey(round_id=2, channel_id=3),
        ),
    )

    # Then
    assert loaded == persisted
    assert loaded.groups[0].dtype == "uint8"
    assert loaded.groups[1].key == NormalizationBoundsGroupKey(round_id=2, channel_id=3)


@pytest.mark.parametrize(
    ("payload", "match"),
    (
        ("{not-json", "invalid"),
        (
            json.dumps(
                {
                    "schema": "unsupported-schema",
                    "schema_version": 1,
                    "algorithm": "integer_histogram_linear_v1",
                    "groups": [],
                }
            ),
            "schema",
        ),
        (
            json.dumps(
                {
                    "schema": "pystar.sample_normalization_bounds",
                    "schema_version": 2,
                    "algorithm": "integer_histogram_linear_v1",
                    "groups": [],
                }
            ),
            "schema_version",
        ),
        (
            json.dumps(
                {
                    "schema": "pystar.sample_normalization_bounds",
                    "schema_version": 1,
                    "algorithm": "unsupported_algorithm",
                    "groups": [],
                }
            ),
            "algorithm",
        ),
        (
            json.dumps(
                {
                    "schema": "pystar.sample_normalization_bounds",
                    "schema_version": 1,
                    "algorithm": "integer_histogram_linear_v1",
                    "groups": [
                        {
                            "key": {"round_id": 1, "channel_id": 0},
                            "dtype": "float32",
                            "lower": 1.0,
                            "upper": 2.0,
                            "pixel_count": 2,
                        }
                    ],
                }
            ),
            "dtype",
        ),
        (
            json.dumps(
                {
                    "schema": "pystar.sample_normalization_bounds",
                    "schema_version": 1,
                    "algorithm": "integer_histogram_linear_v1",
                    "groups": [
                        {
                            "key": {"round_id": 1, "channel_id": 0},
                            "dtype": "uint8",
                            "lower": 1.0,
                            "upper": 2.0,
                            "pixel_count": 2,
                        },
                        {
                            "key": {"round_id": 1, "channel_id": 0},
                            "dtype": "uint8",
                            "lower": 3.0,
                            "upper": 4.0,
                            "pixel_count": 2,
                        },
                    ],
                }
            ),
            "duplicate",
        ),
        (
            json.dumps(
                {
                    "schema": "pystar.sample_normalization_bounds",
                    "schema_version": 1,
                    "algorithm": "integer_histogram_linear_v1",
                    "groups": [
                        {
                            "key": {"round_id": 1, "channel_id": 0},
                            "dtype": "uint8",
                            "lower": 2.0,
                            "upper": 2.0,
                            "pixel_count": 2,
                        }
                    ],
                }
            ),
            "upper",
        ),
    ),
)
def test_reusable_bounds_reject_malformed_or_unsupported_structure(
    tmp_path: Path,
    payload: str,
    match: str,
) -> None:
    # Given
    bounds_path = tmp_path / "sample_tumor_A_normalization_bounds.json"
    bounds_path.write_text(payload, encoding="utf-8")

    # When / Then
    with pytest.raises(SampleArtifactValidationError, match=match):
        _ = load_reusable_normalization_bounds(
            bounds_path,
            required_groups=(NormalizationBoundsGroupKey(round_id=1, channel_id=0),),
        )


def test_reusable_bounds_reject_missing_required_group(tmp_path: Path) -> None:
    # Given
    bounds_path = tmp_path / "sample_tumor_A_normalization_bounds.json"
    write_normalization_bounds(bounds_path, _bounds(_group(round_id=1, channel_id=0)))

    # When / Then
    with pytest.raises(
        SampleArtifactValidationError,
        match=r"missing required groups.*round=2.*channel=0",
    ):
        _ = load_reusable_normalization_bounds(
            bounds_path,
            required_groups=(NormalizationBoundsGroupKey(round_id=2, channel_id=0),),
        )


def test_input_qc_tsv_writer_rejects_ragged_rows() -> None:
    # Given / When / Then
    with pytest.raises(SampleInputQcTableError, match="row 1"):
        _ = SampleInputQcTable(columns=("sample_id", "status"), rows=(("tumor_A",),))
