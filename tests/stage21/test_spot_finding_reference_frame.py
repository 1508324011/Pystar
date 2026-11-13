"""The selected detection round is sampled on the registration reference grid."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import tifffile

from pystar.io import get_fov_output_structure, get_transform_manifest_path
from pystar.spot_finding import SpotFinder, _detect_max3d_regional_maxima


@pytest.mark.parametrize("provider", ["native", "matlab"])
@pytest.mark.parametrize("local_flow", ["none", "2d", "3d"])
@pytest.mark.parametrize("tile_scope", [False, True])
def test_detection_round_is_warped_before_finding_spots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    local_flow: str,
    tile_scope: bool,
) -> None:
    volume = np.zeros((9, 13, 15), dtype=np.uint8)
    volume[3, 6, 7] = 200
    # This peak must remain below the uint8 threshold even after resampling.
    volume[6, 3, 3] = 20
    if tile_scope:
        volume[3, 2, 12] = 150  # Outside the registered region after warping.
    volume_path = tmp_path / "round2.tif"
    tifffile.imwrite(volume_path, volume, photometric="minisblack")
    paths = get_fov_output_structure(tmp_path, 7)
    manifest_path = get_transform_manifest_path(tmp_path, 7)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    spatial_shape = (6, 7, 7) if tile_scope else volume.shape
    flow = np.zeros((3, *spatial_shape), dtype=np.float32)
    flow[1] = 1.0
    scope_metadata = {
        "_scope": {
            "coverage_mode": "tile_local" if tile_scope else "full_fov",
            "region_origin_zyx": [1, 3, 4] if tile_scope else [0, 0, 0],
            "region_shape_zyx": list(spatial_shape),
            "full_volume_shape_zyx": list(volume.shape),
            **({"tile_grid_shape_yx": [2, 2], "tile_index": 1} if tile_scope else {}),
        }
    }
    np.save(
        manifest_path,
        np.array(
            {
                2: {
                    "global_shift_3d": np.array([1.0, 2.0, -1.0]),
                    "is_reference_round": False,
                    "flow_2d": flow[1:, 0] if local_flow == "2d" else None,
                    "flow_3d": flow if local_flow == "3d" else None,
                    **scope_metadata,
                }
            },
            dtype=object,
        ),
    )
    spot_cfg = SimpleNamespace(
        provider=provider,
        algorithm="peak_local_max",
        reference_round=2,
        peak_local_max=SimpleNamespace(
            threshold_rel=0.1, min_distance=1, exclude_border=False
        ),
    )
    cfg = SimpleNamespace(
        dataset=SimpleNamespace(channel_roles={0: "seq"}),
        pipeline=SimpleNamespace(
            output=SimpleNamespace(directory=tmp_path),
            registration=SimpleNamespace(
                reference_round=1, enable_local=local_flow != "none"
            ),
            spot_finding=spot_cfg,
            qc_images_enabled=lambda: False,
        ),
    )
    finder = SpotFinder.__new__(SpotFinder)
    finder.cfg = cfg
    finder.spot_cfg = spot_cfg
    monkeypatch.setattr(
        finder,
        "loader",
        SimpleNamespace(load_clean_image=lambda *args: tifffile.imread(volume_path)),
        raising=False,
    )
    finder._matlab_backend = None
    seen_volumes = []

    def matlab_detector(image, **kwargs):
        seen_volumes.append(image.copy())
        return _detect_max3d_regional_maxima(
            image, 0.1, min_distance=1, exclude_border=False
        ), None

    if provider == "matlab":
        monkeypatch.setattr(finder, "_run_matlab_spot_finding", matlab_detector)

    result = finder.find_spots_in_fov(7)

    expected = np.array([[4.0, 8.0 if local_flow == "none" else 7.0, 6.0]])
    np.testing.assert_array_equal(result[["z", "y", "x"]].to_numpy(), expected)
    assert result[["z", "y", "x"]].to_numpy().dtype == np.float32
    assert result["intensity"].tolist() == [200.0]
    saved = pd.read_csv(paths["spots"] / "spots_fov_7.csv")
    np.testing.assert_array_equal(saved[["z", "y", "x"]].to_numpy(), expected)
    if provider == "matlab":
        assert len(seen_volumes) == 1
        offset = np.array([1, 3, 4]) if tile_scope else np.zeros(3, dtype=int)
        assert seen_volumes[0][tuple(expected[0].astype(int) - offset)] == 200


def test_reference_round_preserves_float32_plateau_coordinates_and_csv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    volume = np.zeros((3, 5, 6), dtype=np.uint8)
    volume[1, 1, 1:4] = 200
    volume[1, 2, 1:3] = 200
    expected = _detect_max3d_regional_maxima(
        volume, 0.1, min_distance=1, exclude_border=False
    )
    spot_cfg = SimpleNamespace(
        provider="native",
        algorithm="peak_local_max",
        reference_round=1,
        peak_local_max=SimpleNamespace(
            threshold_rel=0.1, min_distance=1, exclude_border=False
        ),
    )
    finder = SpotFinder.__new__(SpotFinder)
    finder.cfg = SimpleNamespace(
        dataset=SimpleNamespace(channel_roles={0: "seq"}),
        pipeline=SimpleNamespace(
            output=SimpleNamespace(directory=tmp_path),
            registration=SimpleNamespace(reference_round=1),
            spot_finding=spot_cfg,
            qc_images_enabled=lambda: False,
        ),
    )
    finder.spot_cfg = spot_cfg
    monkeypatch.setattr(
        finder,
        "loader",
        SimpleNamespace(load_clean_image=lambda *args: volume),
        raising=False,
    )
    finder._matlab_backend = None
    result = finder.find_spots_in_fov(7)
    assert result[["z", "y", "x"]].to_numpy().dtype == np.float32
    expected["channel"] = 0
    expected["fov"] = 7
    expected["algo"] = "peak_local_max"
    path = get_fov_output_structure(tmp_path, 7)["spots"] / "spots_fov_7.csv"
    assert path.read_text() == expected.to_csv(index=False)
