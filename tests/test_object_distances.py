"""Distances between objects and from points to the nearest object."""
import numpy as np
import pytest
import scipy.spatial
import skimage.measure

from cellacdc.core import labels as core_labels
from cellacdc import whitelist
from cellacdc.regionprops import acdcRegionprops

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



def test_new_frames_keep_whitelisted_IDs_the_frame_does_not_have():
    """A whitelisted cell that the tracker gives a new ID on the next frame
    emptied that frame's whitelist (found in manual testing of #1419): its
    ID stays whitelisted on that frame (an Edit ID back shows the cell),
    then it is dropped (else every ID lost by the tracker stayed)."""
    wl = whitelist.Whitelist(total_frames=4)
    wl.whitelistIDs = {0: {2}}
    wl.initialized_i = {0}
    wl.originalLabsIDs = [{1, 2}, {1, 2}, {3, 4}, {3, 4}]

    wl.initNewFrames(frame_i=2)
    wl.whitelistIDs[2].add(4)  # the new ID of cell 2 (`addNewIDs`)
    wl.initNewFrames(frame_i=3)

    assert wl.whitelistIDs[1] == {2}
    assert wl.whitelistIDs[2] == {2, 4}
    assert wl.whitelistIDs[3] == {4}


def test_kept_ID_the_frame_does_not_have_stays_after_an_edit():
    """After an edit of the frame, the propagation on the next frame
    change (`allow_only_current_IDs`) removed the kept ID."""
    wl = whitelist.Whitelist(total_frames=3)
    wl.whitelistIDs = {0: {2}, 1: {2}, 2: {2, 4}}
    wl.initialized_i = {0, 1, 2}
    wl.originalLabsIDs = [{1, 2}, {1, 2}, {3, 4}]

    wl.propagateIDs(
        frame_i=2, allData_li=None, IDs_curr={3, 4}, curr_frame_only=True
    )

    assert wl.whitelistIDs[2] == {2, 4}


def _moved_cells_whitelist():
    """Cells 2 (whitelisted) and 1 move too much for the tracker between
    frames 0 and 1, keeping their IDs in the file; tracking gives them the
    IDs 7 and 8, and splits 7 in two pieces (7 and 9)."""
    frame_0 = np.zeros((3, 30, 60), dtype=np.uint16)
    frame_0[1:3, 5:10, 2:7] = 2
    frame_0[1:3, 20:25, 2:7] = 1
    frame_1 = np.zeros_like(frame_0)
    frame_1[1:3, 5:10, 6:25] = 2  # overlaps 2 of frame 0 by 0.2 < 0.4
    frame_1[1:3, 20:25, 6:25] = 1
    tracked_frame_1 = frame_1.copy()
    tracked_frame_1[tracked_frame_1 == 2] = 7
    tracked_frame_1[1:3, 5:10, 20:25] = 9
    tracked_frame_1[tracked_frame_1 == 1] = 8
    wl = whitelist.Whitelist(total_frames=2)
    wl.whitelistIDs = {0: {2}}
    wl.originalLabs = np.stack([frame_0, frame_1])
    wl.originalLabsIDs = [{1, 2}, {1, 2}]
    wl.create_new_centroids()
    return wl, tracked_frame_1


def test_whitelist_adds_the_whitelisted_cells_that_the_tracker_loses(
        monkeypatch
    ):
    """"Add new IDs" found the new cells only by the IDs of the
    segmentation file: a whitelisted cell that moved too much for the
    tracker keeps its ID in the file but gets a new ID, and was hidden.
    Cells not whitelisted stay hidden, also when the tracker loses them."""
    wl, tracked_frame_1 = _moved_cells_whitelist()
    assert not wl.new_centroids[1]  # not new by the file IDs
    propagated = {}
    monkeypatch.setattr(wl, 'propagateIDs', lambda **kwargs: (
        propagated.update(kwargs)
    ))

    wl.addNewIDs(frame_i=1, allData_li=[{}, {'labels': tracked_frame_1}])

    assert propagated['IDs_to_add'] == {7, 9}
    assert wl.lost_whitelisted_IDs(0, tracked_frame_1) == set()


def _objs(lab, IDs):
    """Regionprops objects of `lab` in the order of `IDs`."""
    rp = acdcRegionprops(lab, precache_centroids=False)
    return [rp.get_obj_from_ID(ID) for ID in IDs]


def _lab(shape, boxes):
    lab = np.zeros(shape, dtype=np.uint16)
    for ID, box in boxes.items():
        lab[box] = ID
    return lab


def test_object_distances_are_labelled_by_the_objects():
    lab = _lab((20, 20), {
        3: np.s_[0:2, 0:2], 1: np.s_[10:12, 0:2], 2: np.s_[0:2, 15:17],
    })

    dist = core_labels.object_distances(
        _objs(lab, [3, 1]), _objs(lab, [2])
    )

    assert dist.index.tolist() == [3, 1]
    assert dist.columns.tolist() == [2]
    assert dist.at[3, 2] == 15
    assert dist.at[1, 2] == pytest.approx(np.hypot(10, 15))


def test_object_distances_between_two_frames_sharing_IDs():
    prev_lab = _lab((20, 20), {1: np.s_[0:2, 0:2], 2: np.s_[10:12, 10:12]})
    lab = _lab((20, 20), {1: np.s_[3:5, 0:2]})

    dist = core_labels.object_distances(
        _objs(prev_lab, [1, 2]), _objs(lab, [1])
    )

    assert dist[1].tolist() == pytest.approx([3, np.hypot(7, 10)])


def test_object_distances_refuse_repeated_IDs():
    lab = _lab((20, 20), {1: np.s_[0:2, 0:2]})
    obj = _objs(lab, [1])[0]

    with pytest.raises(ValueError, match='Repeated object IDs'):
        core_labels.object_distances([obj, obj], [obj])


@pytest.mark.parametrize('spacing', [None, (2.0, 0.5, 0.5)])
def test_centroid_distances_in_3D_equal_the_trackers_formula(spacing):
    lab = _lab((6, 20, 20), {
        1: np.s_[0:2, 0:3, 0:2], 2: np.s_[3:6, 10:12, 4:9],
        3: np.s_[1:4, 15:20, 15:17],
    })
    rows, cols = _objs(lab, [1, 2]), _objs(lab, [3, 2])

    dist = core_labels.object_distances(rows, cols, spacing=spacing)

    # The trackers' second step before object_distances
    diff = (
        np.array([obj.centroid for obj in rows])[:, np.newaxis]
        - np.array([obj.centroid for obj in cols])
    )
    if spacing is not None:
        diff = diff * spacing
    assert (dist.to_numpy() == np.linalg.norm(diff, axis=2)).all()


def test_contour_distances_are_the_minimum_pixel_distances():
    # An L-shaped (concave) object and two objects in its corner and outside
    lab = _lab((30, 30), {
        1: np.s_[2:20, 2:6], 2: np.s_[12:16, 9:13], 3: np.s_[25:28, 20:28],
    })
    lab[16:20, 2:16] = 1
    rows, cols = _objs(lab, [1, 2]), _objs(lab, [2, 3])

    dist = core_labels.object_distances(rows, cols, metric='contour')

    for row in rows:
        for col in cols:
            if row.label == col.label:
                expected = 0
            else:
                expected = scipy.spatial.distance.cdist(
                    row.coords, col.coords
                ).min()
            assert np.isclose(dist.at[row.label, col.label], expected)


def test_contour_distances_refuse_3D_objects_and_spacing():
    objs_3D = _objs(_lab((3, 10, 10), {1: np.s_[0:2, 0:2, 0:2]}), [1])
    objs_2D = _objs(_lab((10, 10), {1: np.s_[0:2, 0:2]}), [1])

    with pytest.raises(ValueError, match='only 2D objects'):
        core_labels.object_distances(objs_3D, objs_3D, metric='contour')
    with pytest.raises(ValueError, match='spacing'):
        core_labels.object_distances(
            objs_2D, objs_2D, metric='contour', spacing=(1, 1)
        )


@pytest.mark.parametrize('metric', ['centroid', 'contour'])
def test_object_distances_of_empty_groups(metric):
    lab = _lab((10, 10), {1: np.s_[0:2, 0:2], 2: np.s_[5:7, 5:7]})
    objs = _objs(lab, [1, 2])

    assert core_labels.object_distances(objs, [], metric=metric).shape == (
        (2, 0)
    )
    assert core_labels.object_distances([], objs, metric=metric).shape == (
        (0, 2)
    )
