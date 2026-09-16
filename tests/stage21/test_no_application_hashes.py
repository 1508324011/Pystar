"""Application contracts record facts, not content digests."""

from pathlib import Path

import pytest

from pystar import _artifact_schemas
from pystar._artifact_schemas import (
    build_intensity_matrix_metadata_payload,
    build_intensity_matrix_spec,
)

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("directory", ["pystar", "scripts"])
def test_application_sources_do_not_compute_or_record_hashes(directory: str) -> None:
    offenders = [
        str(path.relative_to(ROOT))
        for path in sorted((ROOT / directory).rglob("*.py"))
        if any(
            token in path.read_text(encoding="utf-8").lower()
            for token in ("hashlib", "sha256", "sha_256")
        )
    ]
    assert not offenders, offenders


def test_matrix_metadata_records_only_shape_and_axis_order() -> None:
    spec = build_intensity_matrix_spec(fov_id=7, n_spots=3, rounds=[2, 1], channels=[0])
    payload = build_intensity_matrix_metadata_payload(spec)
    assert set(payload) == {
        "schema_name",
        "schema_version",
        "fov_id",
        "n_spots",
        "round_order",
        "channel_order",
        "matrix_shape",
    }
    assert payload["round_order"] == [2, 1]
    assert not hasattr(_artifact_schemas, "build_spot_row_lineage")
