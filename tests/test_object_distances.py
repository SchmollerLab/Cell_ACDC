"""Distances between objects and from points to the nearest object."""
import numpy as np
import pytest
import skimage.measure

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
    rp = skimage.measure.regionprops(lab)

    assert whitelist.nearest_ID_to_centroid(rp, 7, 8) == 4
    assert whitelist.nearest_ID_to_centroid(rp, 7, 18) is None
    assert whitelist.nearest_ID_to_centroid([], 7, 8) is None


def test_whitelist_adds_the_new_IDs_of_3D_segmentations(monkeypatch):
    frame_0 = np.zeros((5, 40, 40), dtype=np.uint16)
    frame_0[1:4, 5:10, 5:10] = 4
    # New object 6 is an L, whose bbox center is 8 pixels from its centroid
    frame_1 = frame_0.copy()
    frame_1[1:4, 12:40, 12:16] = 6
    frame_1[1:4, 36:40, 12:40] = 6
    # New object 7 is no longer in the current labels
    original_frame_1 = frame_1.copy()
    original_frame_1[1:4, :3, 30:33] = 7
    wl = whitelist.Whitelist(total_frames=2)
    wl.originalLabs = np.stack([frame_0, original_frame_1])
    wl.originalLabsIDs = [{4}, {4, 6, 7}]
    wl.create_new_centroids()
    propagated = {}
    monkeypatch.setattr(wl, 'propagateIDs', lambda **kwargs: (
        propagated.update(kwargs)
    ))

    wl.addNewIDs(frame_i=1, allData_li=[{}, {'labels': frame_1}])

    assert propagated['IDs_to_add'] == {6}
