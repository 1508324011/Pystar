from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from pystar.infrastructure import (
    DecodingConfig,
    PipelineConfig,
    PreprocessingConfig,
    SpotFindingConfig,
    load_config,
)

ROOT = Path(__file__).resolve().parents[2]


def test_public_config_only_exposes_effective_pipeline_controls() -> None:
    assert SpotFindingConfig().method == "per_channel_concat"
    assert "smooth_sigma" not in SpotFindingConfig.model_fields
    assert "enable" not in PreprocessingConfig.model_fields
    assert "qc" not in PipelineConfig.model_fields
    for field in ("rules", "max_soft_penalty", "round_channel_bias", "weighted_rescue"):
        assert field not in DecodingConfig.model_fields

    with pytest.raises(ValidationError, match="method"):
        SpotFindingConfig.model_validate({"method": "max_intensity"})
    with pytest.raises(ValidationError, match="smooth_sigma"):
        SpotFindingConfig.model_validate({"smooth_sigma": 2.0})
    with pytest.raises(ValidationError, match="enable"):
        PreprocessingConfig.model_validate({"enable": False})
    with pytest.raises(ValidationError, match="rules"):
        DecodingConfig.model_validate({"rules": []})


@pytest.mark.parametrize(
    "name", ["experiment_config.yaml", "experiment_config_matlab_provider.yaml"]
)
def test_shipped_configs_keep_expected_default_behavior(name: str) -> None:
    config = load_config(str(ROOT / "config" / name))
    assert config.pipeline.spot_finding.method == "per_channel_concat"
    assert config.pipeline.decoding.quality_threshold == 0.5
    assert config.pipeline.decoding.gating_mode == "pattern_first"
    assert config.pipeline.output.save_qc_images is (name == "experiment_config.yaml")
    assert config.pipeline.qc_images_enabled() is config.pipeline.output.save_qc_images
