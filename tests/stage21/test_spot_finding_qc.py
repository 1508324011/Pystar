"""QC backgrounds and spot overlays must share the reference Z coordinate."""

from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from pystar.io import get_fov_output_structure
from pystar.spot_finding import SpotFinder


@pytest.mark.parametrize("depth", [45, 1])
def test_qc_middle_plane_matches_spots_and_preserves_csv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, depth: int
) -> None:
    mid = depth // 2
    volume = np.zeros((depth, 32, 32), dtype=np.uint8)
    volume[mid, 16, 16] = 200
    spots = pd.DataFrame(
        {
            "z": [mid, mid - 1, mid + 1, mid - 1.1, mid + 1.1, 0],
            "y": [16] * 6,
            "x": [16, 12, 20, 8, 24, 4],
            "intensity": [200.0] * 6,
        }
    )
    if depth == 1:
        spots = spots.iloc[[0]].copy()
    spot_cfg = SimpleNamespace(
        provider="native",
        algorithm="peak_local_max",
        reference_round=1,
        peak_local_max=SimpleNamespace(threshold_rel=0.1),
    )
    finder = SpotFinder.__new__(SpotFinder)
    finder.spot_cfg = spot_cfg
    finder.cfg = SimpleNamespace(
        dataset=SimpleNamespace(channel_roles={0: "seq"}),
        pipeline=SimpleNamespace(
            output=SimpleNamespace(directory=tmp_path),
            registration=SimpleNamespace(reference_round=1),
            spot_finding=spot_cfg,
            qc_images_enabled=lambda: True,
        ),
    )
    monkeypatch.setattr(
        finder,
        "loader",
        SimpleNamespace(load_clean_image=lambda *args: volume),
        raising=False,
    )
    monkeypatch.setattr(
        finder, "_run_spot_finding_route", lambda *a, **kw: (spots.copy(), None)
    )
    figures = []
    original_savefig = plt.savefig

    def capture_figure(*args, **kwargs):
        figures.append(plt.gcf())
        original_savefig(*args, **kwargs)

    monkeypatch.setattr(plt, "savefig", capture_figure)
    result = finder.find_spots_in_fov(7)
    paths = get_fov_output_structure(tmp_path, 7)
    png = paths["qc"] / "spot_finding_qc_fov_7.png"
    assert png.stat().st_size > 0
    assert plt.imread(png).ndim == 3
    saved = pd.read_csv(
        paths["spots"] / "spots_fov_7.csv",
        dtype={"z": np.float32, "y": np.float32, "x": np.float32},
    )
    np.testing.assert_array_equal(saved[["z", "y", "x"]], result[["z", "y", "x"]])
    np.testing.assert_array_equal(result["z"], spots["z"].astype(np.float32))
    ax = figures[0].axes[0]
    np.testing.assert_array_equal(ax.images[0].get_array(), volume[mid])
    np.testing.assert_array_equal(ax.collections[0].get_offsets(), [[16, 16]])
    expected_neighbors = [[12, 16], [20, 16]] if depth > 1 else np.empty((0, 2))
    np.testing.assert_array_equal(ax.collections[1].get_offsets(), expected_neighbors)
    assert f"Z={mid}" in ax.get_title()
    assert f"Z={mid}" in figures[0].get_suptitle()
