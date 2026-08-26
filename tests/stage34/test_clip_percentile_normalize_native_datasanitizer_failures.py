from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pystar import preprocessing as preprocessing_module
from pystar.preprocessing import DataSanitizer

from clip_normalize_datasanitizer_helpers import (
    config,
    manual_context,
    normalizer,
    write_raw,
)


def test_missing_exact_manifest_path_fails_before_clean_output(tmp_path: Path) -> None:
    # Given: a position-scope context with no manifest path for the work item.
    cfg = config(tmp_path, sequence=[normalizer("position")])
    context = preprocessing_module.SamplePreprocessingContext(
        sample_id="sample_a",
        position_id=1,
        raw_paths=(),
        sample_bounds=(),
    )

    # When/Then: preprocessing fails before any clean TIFF is written.
    sanitizer = DataSanitizer(cfg, preprocessing_context=context)
    with pytest.raises(ValueError, match="manifest.*path|raw path"):
        _ = sanitizer.sanitize_fov(1)
    assert not sanitizer.get_clean_path(1, 1, 0).exists()


def test_missing_sample_group_bound_fails_without_position_fallback(
    tmp_path: Path,
) -> None:
    # Given: sample scope has an exact raw path but no sample bound.
    cfg = config(tmp_path, sequence=[normalizer("sample")])
    source_path = write_raw(
        cfg,
        np.array([[[100, 600], [1100, 1600]]], dtype=np.uint16),
    )
    context = manual_context(source_path)
    context_without_bounds = preprocessing_module.SamplePreprocessingContext(
        sample_id="sample_a",
        position_id=1,
        raw_paths=context.raw_paths,
        sample_bounds=(),
    )

    # When/Then: preprocessing fails before position bounds can be computed.
    sanitizer = DataSanitizer(cfg, preprocessing_context=context_without_bounds)
    with pytest.raises(ValueError, match="sample.*bound"):
        _ = sanitizer.sanitize_fov(1)
    assert not sanitizer.get_clean_path(1, 1, 0).exists()


@pytest.mark.parametrize("scope", ["position", "sample"])
def test_float_raw_tiff_fails_before_clean_output(
    tmp_path: Path,
    scope: str,
) -> None:
    # Given: an unsupported float raw TIFF for the requested scope.
    cfg = config(tmp_path, sequence=[normalizer(scope)])
    source_path = write_raw(
        cfg,
        np.array([[[0.0, 0.5], [1.0, 2.0]]], dtype=np.float32),
    )
    context = None if scope == "position" else manual_context(source_path)

    # When/Then: the sanitizer fails before a clean output exists.
    sanitizer = DataSanitizer(cfg, preprocessing_context=context)
    with pytest.raises(ValueError, match="uint8.*uint16"):
        _ = sanitizer.sanitize_fov(1)
    assert not sanitizer.get_clean_path(1, 1, 0).exists()


def test_legacy_non_normalization_sequence_still_uses_loader_glob_behavior(
    tmp_path: Path,
) -> None:
    # Given: the legacy sequence has no raw normalizer and the raw glob is ambiguous.
    cfg = config(
        tmp_path,
        sequence=[{"method": "none", "provider": "native", "params": {}}],
    )
    write_raw(cfg, np.array([[[0, 64], [128, 255]]], dtype=np.uint8))
    write_raw(
        cfg,
        np.array([[[255, 128], [64, 0]]], dtype=np.uint8),
        stem="ambiguous",
    )

    # When/Then: the old loader path still raises on ambiguity.
    sanitizer = DataSanitizer(cfg)
    with pytest.raises(ValueError, match="Ambiguous pattern"):
        _ = sanitizer.sanitize_fov(1)
    assert not sanitizer.get_clean_path(1, 1, 0).exists()
