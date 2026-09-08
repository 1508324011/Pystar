from __future__ import annotations

import importlib

import pytest


REMOVED_SAMPLE_COMPATIBILITY_MODULES = (
    "pystar._sample_calibration_publication",
    "pystar._sample_calibration_release",
    "pystar._sample_input_preflight",
    "pystar._sample_preflight",
    "pystar._sample_preflight_artifacts",
)


@pytest.mark.parametrize("module_name", REMOVED_SAMPLE_COMPATIBILITY_MODULES)
def test_removed_sample_compatibility_modules_are_not_importable(
    module_name: str,
) -> None:
    with pytest.raises(ModuleNotFoundError) as caught:
        importlib.import_module(module_name)
    assert caught.value.name == module_name
