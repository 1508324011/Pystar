from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import tifffile

from pystar._sample_calibration import SampleManifest, SampleManifestVolume
from pystar.sample_scheduler import (
    SamplePreflightError,
    preflight_samples,
    validate_sample_manifest_complete,
)

from sample_scheduler_helpers import config, normalizer, write_raw


@pytest.mark.parametrize(("scope", "dtype"), (("sample", "float32"),))
def test_preflight_rejects_unsupported_dtype_and_keeps_readable_qc_row(
    tmp_path: Path, scope: str, dtype: str
) -> None:
    cfg = config(tmp_path, samples=(("sample_a", (1,)),), sequence=(normalizer(scope),))
    write_raw(cfg, 1, 1, 0, [0, 1, 2, 3], dtype)
    write_raw(cfg, 1, 2, 0, [0, 10, 20, 30], "uint8")

    with pytest.raises(SamplePreflightError, match="unsupported dtype"):
        preflight_samples(cfg)

    qc_text = (tmp_path / "output" / "sample_sample_a_input_qc.tsv").read_text(
        encoding="utf-8"
    )
    assert "unsupported_dtype" in qc_text
    assert "float32" in qc_text


def test_preflight_rejects_mixed_dtype_constant_and_incomplete_reuse(
    tmp_path: Path,
) -> None:
    cfg = config(
        tmp_path, samples=(("sample_a", (1, 2)),), sequence=(normalizer("sample"),)
    )
    write_raw(cfg, 1, 1, 0, [0, 10, 20, 30], "uint8")
    write_raw(cfg, 2, 1, 0, [0, 100, 200, 300], "uint16")
    write_raw(cfg, 1, 2, 0, [0, 10, 20, 30], "uint8")
    write_raw(cfg, 2, 2, 0, [0, 100, 200, 300], "uint16")

    with pytest.raises(SamplePreflightError, match="mixed dtype"):
        preflight_samples(cfg)

    cfg = config(
        cfg.dataset.raw_data_path.parent,
        samples=(("sample_a", (1,)),),
        sequence=(normalizer("sample"),),
    )
    write_raw(cfg, 1, 1, 0, [5, 5, 5, 5], "uint8")
    write_raw(cfg, 1, 2, 0, [0, 10, 20, 30], "uint8")
    with pytest.raises(SamplePreflightError, match="upper must be greater"):
        preflight_samples(cfg)


def test_preflight_rejects_missing_and_ambiguous_raw_matches(tmp_path: Path) -> None:
    cfg = config(
        tmp_path, samples=(("sample_a", (1,)),), sequence=(normalizer("sample"),)
    )
    write_raw(cfg, 1, 1, 0, [0, 10, 20, 30], "uint8")

    with pytest.raises(SamplePreflightError, match="Data missing"):
        preflight_samples(cfg)
    missing_qc = tmp_path / "output" / "sample_sample_a_input_qc.tsv"
    assert "missing" in missing_qc.read_text(encoding="utf-8")

    cfg = config(
        tmp_path,
        samples=(("sample_a", (1,)),),
        sequence=(normalizer("sample"),),
        filename_pattern="round{round:03d}/Position{fov}/*ch{ch}.tif",
    )
    write_raw(cfg, 1, 2, 0, [0, 10, 20, 30], "uint8")
    ambiguous = cfg.dataset.raw_data_path / "round001" / "Position1" / "other_ch0.tif"
    tifffile.imwrite(ambiguous, np.zeros((1, 2, 2), dtype="uint8"))

    with pytest.raises(SamplePreflightError, match="Ambiguous pattern"):
        preflight_samples(cfg)


def test_failed_calibration_does_not_publish_partial_bounds(tmp_path: Path) -> None:
    cfg = config(
        tmp_path, samples=(("sample_a", (1,)),), sequence=(normalizer("sample"),)
    )
    write_raw(cfg, 1, 1, 0, [0, 0, 0, 0], "uint8")
    write_raw(cfg, 1, 2, 0, [1, 2, 3, 4], "uint8")

    with pytest.raises(SamplePreflightError, match="upper must be greater"):
        preflight_samples(cfg)

    bounds_path = tmp_path / "output" / "sample_sample_a_normalization_bounds.json"
    assert not bounds_path.exists()
    assert list(bounds_path.parent.glob(f".{bounds_path.name}.*.tmp")) == []


def test_incomplete_reusable_bounds_fail_closed(tmp_path: Path) -> None:
    cfg = config(
        tmp_path, samples=(("sample_a", (1,)),), sequence=(normalizer("sample"),)
    )
    write_raw(cfg, 1, 1, 0, [0, 10, 20, 30], "uint8")
    write_raw(cfg, 1, 2, 0, [0, 100, 200, 300], "uint16")
    first = preflight_samples(cfg).samples[0]
    payload = json.loads(first.bounds_path.read_text(encoding="utf-8"))
    payload["groups"] = payload["groups"][:1]
    first.bounds_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(SamplePreflightError, match="missing required groups"):
        preflight_samples(cfg)


def test_manifest_rejects_volume_outside_configured_sequencing_groups(
    tmp_path: Path,
) -> None:
    cfg = config(tmp_path, samples=(("sample_a", (1,)),))
    manifest = SampleManifest(
        schema_name="pystar.sample_manifest",
        schema_version=1,
        sample_id="sample_a",
        volumes=(
            SampleManifestVolume(
                sample_id="sample_a",
                position_id=1,
                round_id=1,
                channel_id=0,
                source_path="round001/Position1/image_ch0.tif",
            ),
            SampleManifestVolume(
                sample_id="sample_a",
                position_id=1,
                round_id=2,
                channel_id=0,
                source_path="round002/Position1/image_ch0.tif",
            ),
            SampleManifestVolume(
                sample_id="sample_a",
                position_id=1,
                round_id=1,
                channel_id=1,
                source_path="round001/Position1/image_ch1.tif",
            ),
        ),
    )

    with pytest.raises(SamplePreflightError, match="configured sequencing groups"):
        validate_sample_manifest_complete(cfg, "sample_a", manifest)
