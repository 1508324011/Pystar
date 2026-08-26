from __future__ import annotations

from types import SimpleNamespace

from pystar.infrastructure import SampleTask
from scripts.profile_native_preprocessing_calibration import _normalize_fov_ids


def test_profile_default_fov_uses_first_ordered_sample_task() -> None:
    config = SimpleNamespace(
        dataset=SimpleNamespace(
            sample_tasks=[
                SampleTask(sample_id="sample_b", position_id=7),
                SampleTask(sample_id="sample_a", position_id=3),
            ]
        )
    )

    assert _normalize_fov_ids(None, config) == (7,)
