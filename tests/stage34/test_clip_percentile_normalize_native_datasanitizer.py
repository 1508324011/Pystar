from __future__ import annotations

from pathlib import Path

import numpy as np
import tifffile

from pystar.preprocessing import DataSanitizer
from pystar.sample_scheduler import preflight_sample

from clip_normalize_datasanitizer_helpers import (
    config,
    normalizer,
    sample_context,
    write_raw,
)


def test_legacy_native_sequence_without_integer_normalizer_preserves_clean_tiff(
    tmp_path: Path,
) -> None:
    # Given: a real uint8 raw TIFF and a legacy native sequence.
    raw = np.array([[[0, 64], [128, 255]]], dtype=np.uint8)
    cfg = config(
        tmp_path,
        sequence=[{"method": "none", "provider": "native", "params": {}}],
    )
    write_raw(cfg, raw)

    # When: the actual DataSanitizer surface runs the FOV.
    sanitizer = DataSanitizer(cfg)
    provenance = sanitizer.sanitize_fov(1)

    # Then: canonical clean TIFF output stays uint8 and preserves pixels.
    clean_path = sanitizer.get_clean_path(1, 1, 0)
    assert provenance["output_files"] == [str(clean_path)]
    result = tifffile.imread(clean_path)
    assert result.dtype == np.dtype("uint8")
    np.testing.assert_array_equal(result, raw[0])


def test_position_scope_normalizer_runs_before_legacy_float_conversion(
    tmp_path: Path,
) -> None:
    # Given: a real uint8 raw TIFF and a normalizer-only position sequence.
    raw = np.array([[[10, 20], [30, 40]]], dtype=np.uint8)
    cfg = config(tmp_path, sequence=[normalizer("position")])
    write_raw(cfg, raw)

    # When: the actual DataSanitizer surface runs the FOV.
    sanitizer = DataSanitizer(cfg)
    provenance = sanitizer.sanitize_fov(1)

    # Then: raw integer bounds are applied before float conversion.
    clean_path = sanitizer.get_clean_path(1, 1, 0)
    assert provenance["output_files"] == [str(clean_path)]
    result = tifffile.imread(clean_path)
    assert result.dtype == np.dtype("uint8")
    np.testing.assert_array_equal(
        result,
        np.array([[0, 85], [170, 255]], dtype=np.uint8),
    )


def test_sample_scope_normalizer_uses_preflight_bounds_and_manifest_path(
    tmp_path: Path,
) -> None:
    # Given: scheduler preflight artifacts with uint16 sample bounds.
    cfg = config(
        tmp_path,
        sequence=[normalizer("sample")],
        samples={"sample_a": [1, 2]},
    )
    raw = np.array([[[100, 600], [1100, 1600]]], dtype=np.uint16)
    write_raw(cfg, raw, position_id=1)
    write_raw(
        cfg,
        np.array([[[100, 100], [1600, 1600]]], dtype=np.uint16),
        position_id=2,
    )
    preflight = preflight_sample(cfg, "sample_a", recalibrate=True)
    context = sample_context(preflight, position_id=1)

    # When: the DataSanitizer runs with the selected sample context.
    sanitizer = DataSanitizer(cfg, preprocessing_context=context)
    provenance = sanitizer.sanitize_fov(1)

    # Then: shared sample bounds produce the expected canonical uint8 TIFF.
    clean_path = sanitizer.get_clean_path(1, 1, 0)
    assert provenance["output_files"] == [str(clean_path)]
    result = tifffile.imread(clean_path)
    assert result.dtype == np.dtype("uint8")
    np.testing.assert_array_equal(
        result,
        np.array([[0, 85], [170, 255]], dtype=np.uint8),
    )


def test_manifest_path_remains_authoritative_after_glob_becomes_ambiguous(
    tmp_path: Path,
) -> None:
    # Given: preflight captured one exact raw path before another glob match appears.
    raw = np.array([[[10, 20], [30, 40]]], dtype=np.uint8)
    cfg = config(tmp_path, sequence=[normalizer("sample")])
    write_raw(cfg, raw, stem="selected")
    preflight = preflight_sample(cfg, "sample_a", recalibrate=True)
    context = sample_context(preflight, position_id=1)
    write_raw(
        cfg,
        np.array([[[40, 30], [20, 10]]], dtype=np.uint8),
        stem="ambiguous",
    )

    # When: preprocessing runs after the glob surface changed.
    sanitizer = DataSanitizer(cfg, preprocessing_context=context)
    _ = sanitizer.sanitize_fov(1)

    # Then: the original manifest path determines the pixels.
    result = tifffile.imread(sanitizer.get_clean_path(1, 1, 0))
    np.testing.assert_array_equal(
        result,
        np.array([[0, 85], [170, 255]], dtype=np.uint8),
    )
