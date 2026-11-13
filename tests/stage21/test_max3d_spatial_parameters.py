"""Native Max3D spatial parameters act on whole regional-maxima plateaus."""

from types import SimpleNamespace

import numpy as np
import pytest

from pystar.spot_finding import SpotFinder, detect_spots_max3d


def detect(volume, distance=3, border=False):
    finder = SpotFinder.__new__(SpotFinder)
    finder.spot_cfg = SimpleNamespace(
        peak_local_max=SimpleNamespace(
            threshold_rel=0.15, min_distance=distance, exclude_border=border
        )
    )
    return finder._run_peak_local_max(volume)


def test_distance_is_strict_euclidean_and_intensity_prioritized():
    volume = np.zeros((15, 15, 15), dtype=np.uint8)
    volume[5, 5, 5] = 100
    volume[5, 5, 7] = 200
    volume[5, 8, 7] = 150  # Exactly distance 3: retained.
    volume[5, 7, 9] = 120  # sqrt(8) from strongest: suppressed.
    result = detect(volume)
    assert result[["z", "y", "x"]].values.tolist() == [[5, 5, 7], [5, 8, 7]]
    assert result.intensity.tolist() == [200, 150]


def test_equal_intensity_ties_use_zyx_and_only_retained_peaks_suppress():
    volume = np.zeros((11, 11, 11), dtype=np.uint8)
    volume[5, 5, [3, 5, 7]] = 200
    result = detect(volume)
    assert result.x.tolist() == [3, 7]


def test_z_faces_are_not_excluded_by_xy_border_filter():
    volume = np.zeros((11, 15, 15), dtype=np.uint8)
    volume[0, 7, 7] = 200
    volume[-1, 7, 7] = 180
    result = detect(volume, distance=3, border=True)
    assert result[["z", "y", "x"]].values.tolist() == [[0, 7, 7], [10, 7, 7]]
    helper_result = detect_spots_max3d(
        volume, threshold=0.15, min_dist=3, exclude_border=True
    )
    assert helper_result.z.tolist() == [0, 10]


def test_one_z_plane_can_keep_spots_when_xy_is_interior():
    volume = np.zeros((1, 15, 15), dtype=np.uint8)
    volume[0, 7, 7] = 200
    assert detect(volume, distance=3, border=True).z.tolist() == [0]


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("upper", [False, True])
def test_border_removes_xy_plateau_before_distance_suppression(axis, upper):
    volume = np.zeros((15, 15, 15), dtype=np.uint8)
    index: list[int | slice] = [7, 7, 7]
    index[axis] = slice(10, 13) if upper else slice(2, 5)
    volume[tuple(index)] = 200  # Centroid inside, but plateau touches border band.
    interior = [7, 7, 7]
    interior[axis] = 8 if upper else 6
    volume[tuple(interior)] = 100
    result = detect(volume, distance=3, border=True)
    if axis == 0:
        # A Z-touching plateau remains, even when its centroid lies near Z edge.
        assert len(result) == 2
    else:
        assert result[["z", "y", "x"]].values.tolist() == [interior]
    assert len(detect(volume, distance=3, border=False)) == 2


def test_border_false_preserves_outer_plane_and_threshold_is_strict():
    volume = np.zeros((9, 9, 9), dtype=np.uint8)
    volume[4, 4, 0] = 39
    volume[4, 4, 4] = 38
    assert detect(volume).x.tolist() == [0]
    assert detect(volume, border=True).empty


def test_helper_honors_distance_and_explicit_border():
    volume = np.zeros((11, 11, 11), dtype=np.uint8)
    volume[0, 5, 5] = 220
    volume[5, 5, 5] = 200
    volume[5, 5, 7] = 100
    volume[5, 0, 5] = 180
    result = detect_spots_max3d(volume, threshold=0.15, min_dist=3)
    assert result.z.tolist() == [0, 5]
    assert result.y.tolist() == [5, 5]
    result = detect_spots_max3d(
        volume, threshold=0.15, min_dist=3, exclude_border=False
    )
    assert result.z.tolist() == [0, 5, 5]
    assert result.y.tolist() == [5, 5, 0]


@pytest.mark.parametrize("distance", [0, -1, 1.5, True])
def test_invalid_distance_is_rejected_by_config_and_helper(distance):
    from pydantic import ValidationError

    from pystar.infrastructure import PeakLocalMaxConfig

    with pytest.raises(ValidationError):
        PeakLocalMaxConfig(min_distance=distance)
    with pytest.raises(ValueError, match="positive integer"):
        detect_spots_max3d(np.zeros((3, 3, 3), dtype=np.uint8), min_dist=distance)


def test_plateau_centroid_is_preserved_and_thin_volume_has_no_interior():
    volume = np.zeros((9, 9, 9), dtype=np.uint8)
    volume[4, 4, 3:5] = 200
    result = detect(volume, distance=2, border=True)
    assert result[["z", "y", "x"]].values.tolist() == [[4, 4, 3.5]]
    assert result[["z", "y", "x"]].values.dtype == np.float32
    assert detect(volume, distance=5, border=True).empty
