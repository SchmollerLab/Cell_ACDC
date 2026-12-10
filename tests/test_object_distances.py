"""Distances between objects and from points to the nearest object."""
import numpy as np
import pytest

from cellacdc.core import labels as core_labels
from cellacdc import whitelist

pytestmark = pytest.mark.core


@pytest.mark.parametrize('max_dist, expected', [(5, 3), (4, 3), (3, 0)])
def test_nearest_nonzero_2D_max_dist_is_a_distance(max_dist, expected):
    lab = np.zeros((10, 10), dtype=np.uint16)
    lab[0, 5] = 3

    # The object is 4 pixels away (squared distance 16)
    assert core_labels.nearest_nonzero_2D(
        lab, 0, 1, max_dist=max_dist
    ) == expected


def test_nearest_ID_to_centroid_in_2D():
    lab = np.zeros((20, 20), dtype=np.uint16)
    lab[5:10, 5:10] = 4

    assert whitelist.nearest_ID_to_centroid(lab, 7, 8) == 4
    assert whitelist.nearest_ID_to_centroid(lab, 7, 18) is None


def test_nearest_ID_to_centroid_in_3D():
    # The whitelist passes (z, y, x) centroids of 3D segmentations
    lab = np.zeros((5, 20, 20), dtype=np.uint16)
    lab[1:4, 5:10, 5:10] = 4
    lab[1:4, 12:17, 12:17] = 6

    assert whitelist.nearest_ID_to_centroid(lab, 2, 7, 8) == 4
    assert whitelist.nearest_ID_to_centroid(lab, 2, 14, 14) == 6


def test_nearest_ID_to_centroid_needs_one_coordinate_per_axis():
    lab = np.zeros((5, 20, 20), dtype=np.uint16)

    with pytest.raises(ValueError, match='Expected 3 coordinates'):
        whitelist.nearest_ID_to_centroid(lab, 7, 8)
