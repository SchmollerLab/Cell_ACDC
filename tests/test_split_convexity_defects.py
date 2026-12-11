import numpy as np
import pandas as pd
import pytest

from cellacdc.regionprops import acdcRegionprops
from cellacdc.core.split_ids import (
    _convexity_defect_plane_3D,
    _cut_side_mask,
    convexity_defects,
    split_along_convexity_defects,
    split_along_convexity_defects_3D,
    split_along_convexity_defects_slice_by_slice,
    split_connected_components,
    split_cut_components,
    split_segm_masks_mother_bud_line,
    track_split_slice,
)

pytestmark = pytest.mark.core


def _dumbbell_mask(shape=(40, 40)):
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    return (
        ((yy - 20)**2 + (xx - 13)**2 <= 9**2)
        | ((yy - 20)**2 + (xx - 27)**2 <= 9**2)
    )


def test_split_along_convexity_defects_preserves_pixels_and_assigns_two_ids():
    lab = np.zeros((40, 40), dtype=np.uint32)
    lab[_dumbbell_mask()] = 7
    original_mask = lab > 0

    result, success, split_ids = split_along_convexity_defects(
        7, lab, max_ID=7
    )

    assert success
    assert set(split_ids) == {7, 8}
    assert set(np.unique(result)) == {0, 7, 8}
    np.testing.assert_array_equal(result > 0, original_mask)


def test_split_along_convexity_defects_uses_deepest_two_when_more_are_reported(
        monkeypatch,
    ):
    mask = _dumbbell_mask()
    contour, defects = convexity_defects(mask, 0.01)
    defects = np.asarray(defects).reshape(-1, 4)
    extra_defect = defects[0].copy()
    extra_defect[2] = 0
    extra_defect[3] = 0
    reported_defects = np.vstack((defects, extra_defect))
    monkeypatch.setattr(
        'cellacdc.core.split_ids.convexity_defects',
        lambda img, eps_percent: (contour, reported_defects),
    )

    lab = np.zeros(mask.shape, dtype=np.uint32)
    lab[mask] = 7
    result, success, split_ids = split_along_convexity_defects(
        7, lab, max_ID=7
    )

    assert success
    assert set(split_ids) == {7, 8}
    np.testing.assert_array_equal(result > 0, mask)


def test_split_along_convexity_defects_skips_self_intersecting_contour():
    mask = np.array([
        [1, 0, 0, 0, 0],
        [1, 0, 1, 1, 1],
        [1, 1, 0, 1, 1],
        [1, 0, 0, 0, 0],
        [0, 1, 0, 0, 0],
        [1, 0, 0, 0, 0],
        [0, 1, 0, 0, 0],
        [0, 0, 1, 0, 0],
    ], dtype=bool)
    lab = np.zeros(mask.shape, dtype=np.uint32)
    lab[mask] = 7

    result, success, split_ids = split_along_convexity_defects(
        7, lab, max_ID=7
    )

    assert not success
    assert split_ids == []
    np.testing.assert_array_equal(result, lab)


def test_split_along_convexity_defects_3d_propagates_split_through_volume():
    lab_2d = np.zeros((40, 40), dtype=np.uint32)
    lab_2d[_dumbbell_mask()] = 7
    lab = np.repeat(lab_2d[np.newaxis], 5, axis=0)
    original_mask = lab > 0

    result, success, split_ids = split_along_convexity_defects_3D(
        7, lab, max_ID=7
    )

    assert success
    assert set(split_ids) == {7, 8}
    assert set(np.unique(result)) == {0, 7, 8}
    assert np.all(np.any(result == 7, axis=(1, 2)))
    assert np.all(np.any(result == 8, axis=(1, 2)))
    np.testing.assert_array_equal(result > 0, original_mask)


def test_split_slice_by_slice_reuses_new_id_and_preserves_other_objects():
    lab_2d = np.zeros((40, 40), dtype=np.uint32)
    lab_2d[_dumbbell_mask()] = 7
    lab_2d[2:5, 2:5] = 3
    lab = np.repeat(lab_2d[np.newaxis], 3, axis=0)
    original_mask = lab > 0

    result, success, split_ids = split_along_convexity_defects_slice_by_slice(
        7, lab, max_ID=7
    )

    assert success
    assert set(split_ids) == {7, 8}
    assert set(np.unique(result)) == {0, 3, 7, 8}
    assert np.all(np.any(result == 8, axis=(1, 2)))
    assert np.all(result[:, 2:5, 2:5] == 3)
    np.testing.assert_array_equal(result > 0, original_mask)


def test_slice_by_slice_split_ignores_other_2d_islands_when_cutting():
    base_mask = _dumbbell_mask()
    lab = np.zeros((3, 40, 40), dtype=np.uint32)
    lab[0, base_mask] = 7
    lab[1, np.roll(base_mask, 1, axis=1)] = 7
    lab[2, base_mask] = 7
    # This pixel is separate in the middle slice, but touches the main
    # component diagonally across z, so the volume remains one 3D object.
    lab[1, 20, 3] = 7
    original_mask = lab == 7

    result, success, split_ids = split_along_convexity_defects_slice_by_slice(
        7, lab, max_ID=7, split_disconnected=False
    )

    assert success
    assert set(split_ids) == {7, 8}
    assert result[1, 20, 3] == 7
    np.testing.assert_array_equal(result > 0, original_mask)

def test_split_slice_by_slice_uses_external_regionprops():
    lab_2d = np.zeros((40, 40), dtype=np.uint32)
    lab_2d[_dumbbell_mask()] = 7
    lab = np.repeat(lab_2d[np.newaxis], 3, axis=0)
    rp = acdcRegionprops(lab)

    result, success, split_ids = split_along_convexity_defects_slice_by_slice(
        7, lab, max_ID=7, rp=rp
    )

    assert success
    assert set(split_ids) == {7, 8}
    assert set(np.unique(result)) == {0, 7, 8}


def test_split_slice_by_slice_does_not_split_slice_only_discontinuity():
    lab = np.zeros((3, 30, 30), dtype=np.uint32)
    lab[:, 8:12, 5:9] = 7
    lab[:, 8:12, 21:25] = 7
    lab[1, 8:12, 9:21] = 7

    result, success, split_ids = split_along_convexity_defects_slice_by_slice(
        7, lab, max_ID=7
    )

    assert not success
    assert split_ids == []
    assert set(np.unique(result)) == {0, 7}


def test_split_slice_by_slice_does_not_split_disconnected_2d_regions():
    lab = np.zeros((3, 30, 30), dtype=np.uint32)
    lab[:, 8:12, 5:9] = 7
    lab[:, 8:12, 21:25] = 7
    lab[1, 8:12, 9:21] = 7
    original_lab = lab.copy()

    result, success, split_ids = split_along_convexity_defects_slice_by_slice(
        7, lab, max_ID=7, split_disconnected=True
    )

    assert not success
    assert split_ids == []
    np.testing.assert_array_equal(result, original_lab)


def test_split_slice_by_slice_splits_disconnected_3d_components_first():
    lab = np.zeros((3, 30, 30), dtype=np.uint32)
    lab[:, 3:8, 3:8] = 7
    lab[:, 20:27, 20:27] = 7

    result, success, split_ids = split_along_convexity_defects_slice_by_slice(
        7, lab, max_ID=10, split_disconnected=True
    )

    assert success
    assert split_ids == [7, 11]
    assert set(np.unique(result)) == {0, 7, 11}


def test_split_slice_by_slice_skips_3d_components_when_disabled():
    lab = np.zeros((3, 30, 30), dtype=np.uint32)
    lab[:, 3:8, 3:8] = 7
    lab[:, 20:27, 20:27] = 7
    original_lab = lab.copy()

    result, success, split_ids = split_along_convexity_defects_slice_by_slice(
        7, lab, max_ID=10, split_disconnected=False
    )

    assert not success
    assert split_ids == []
    np.testing.assert_array_equal(result, original_lab)


def test_split_slice_by_slice_returns_after_disconnected_components_and_avoids_id_reuse(
        monkeypatch,
    ):
    lab = np.zeros((5, 20, 20), dtype=np.uint32)
    lab[1:4, 2:6, 2:6] = 7
    lab[1:4, 12:18, 12:18] = 7
    lab[:, 1:2, 18:19] = 9

    def unexpected_slice_split(*args, **kwargs):
        raise AssertionError('Slice splitting should not run after component separation.')

    monkeypatch.setattr(
        'cellacdc.core.split_ids.split_along_convexity_defects',
        unexpected_slice_split,
    )
    result, success, split_ids = split_along_convexity_defects_slice_by_slice(
        7, lab, max_ID=7, split_disconnected=True
    )

    assert success
    assert split_ids == [7, 10]
    assert set(np.unique(result)) == {0, 7, 9, 10}
    assert np.all(result[:, 1:2, 18:19] == 9)


def test_split_slice_by_slice_returns_after_separating_disconnected_components():
    yy, xx = np.ogrid[:40, :40]
    dumbbell = (
        ((yy - 20)**2 + (xx - 13)**2 <= 9**2)
        | ((yy - 20)**2 + (xx - 27)**2 <= 9**2)
    )
    lab = np.zeros((5, 60, 60), dtype=np.uint32)
    lab[:, 5:45, 5:45][:, dumbbell] = 7
    largest_component = np.zeros_like(lab, dtype=bool)
    largest_component[:, 5:45, 5:45] = dumbbell
    lab[:, 5:10, 50:55] = 7
    smaller_component = lab == 7
    smaller_component[largest_component] = False
    original_mask = lab == 7

    result, success, split_ids = split_along_convexity_defects_slice_by_slice(
        7, lab, max_ID=7, split_disconnected=True
    )

    assert success
    assert set(split_ids) == {7, 8}
    assert 7 in np.unique(result[largest_component])
    assert 8 not in np.unique(result[largest_component])
    assert np.all(result[smaller_component] == 8)
    np.testing.assert_array_equal(result > 0, original_mask)


def test_split_connected_components_keeps_original_id_on_largest_component():
    lab = np.zeros((30, 30), dtype=np.uint32)
    lab[2:14, 2:14] = 4
    lab[3:7, 3:7] = 0
    lab[20:25, 20:25] = 4
    lab[2:14, 20:24] = 9
    original_ID_mask = lab == 4
    other_object_mask = lab == 9

    split = split_connected_components(lab, max_ID=9)

    assert split
    assert set(np.unique(lab)) == {0, 4, 9, 10}
    assert np.count_nonzero(lab == 4) > np.count_nonzero(lab == 10)
    assert np.all(lab[original_ID_mask] > 0)
    np.testing.assert_array_equal(lab[other_object_mask], 9)


def test_split_along_convexity_defects_3d_splits_diagonal_touching_spheres():
    zz, yy, xx = np.ogrid[:60, :60, :60]
    sphere_1 = (
        (zz - 23)**2 + (yy - 25)**2 + (xx - 26)**2 <= 10**2
    )
    sphere_2 = (
        (zz - 37)**2 + (yy - 35)**2 + (xx - 34)**2 <= 10**2
    )
    lab = np.zeros((60, 60, 60), dtype=np.uint32)
    lab[sphere_1 | sphere_2] = 7

    result, success, split_ids = split_along_convexity_defects_3D(
        7, lab, max_ID=7
    )

    assert success
    assert set(split_ids) == {7, 8}
    split_1 = result == split_ids[0]
    split_2 = result == split_ids[1]
    correctly_assigned = max(
        np.count_nonzero(split_1 & sphere_1)
        + np.count_nonzero(split_2 & sphere_2),
        np.count_nonzero(split_1 & sphere_2)
        + np.count_nonzero(split_2 & sphere_1),
    )
    assert correctly_assigned / np.count_nonzero(lab) > 0.99
    np.testing.assert_array_equal(result > 0, lab > 0)


def test_convexity_defect_plane_3d_passes_through_sphere_neck():
    zz, yy, xx = np.ogrid[:60, :60, :60]
    sphere_1 = (
        (zz - 23)**2 + (yy - 25)**2 + (xx - 26)**2 <= 10**2
    )
    sphere_2 = (
        (zz - 37)**2 + (yy - 35)**2 + (xx - 34)**2 <= 10**2
    )

    plane_origin, plane_normal = _convexity_defect_plane_3D(
        sphere_1 | sphere_2, spacing=np.ones(3)
    )
    expected_neck = np.array([30, 30, 30])

    assert abs((expected_neck - plane_origin) @ plane_normal) < 1.0


def test_split_cut_components_preserves_unaffected_disconnected_regions():
    previous_lab = np.zeros((10, 16), dtype=np.uint32)
    previous_lab[1:8, 1:8] = 4
    previous_lab[2:6, 11:15] = 9
    cut_lab = previous_lab.copy()
    cut_lab[4, 1:8] = 0

    result, max_ID, new_IDs = split_cut_components(
        previous_lab, cut_lab, (np.array([4]), np.arange(1, 8)),
        np.full(16, 4), np.arange(16), max_ID=10,
        bbox=(1, 1, 8, 8)
    )

    assert new_IDs == [11]
    assert max_ID == 11
    assert set(np.unique(result)) == {0, 4, 9, 11}
    assert np.all(result[2:6, 11:15] == 9)


def test_cut_side_mask_follows_curve_and_extends_endpoint_line_to_edges():
    side_mask = _cut_side_mask(
        (7, 7),
        np.array([3, 0, 3]),
        np.array([0, 3, 6]),
    )

    assert side_mask[0, 3]
    assert side_mask[1, 3]
    assert not side_mask[0, 0]
    assert not side_mask[0, 6]


def test_split_cut_components_splits_multiple_ids_and_tracks_slice_IDs():
    previous_lab = np.zeros((8, 12), dtype=np.uint32)
    previous_lab[1:7, 1:5] = 7
    previous_lab[1:7, 7:11] = 9
    cut_lab = previous_lab.copy()
    cut_lab[4, :] = 0
    result, max_ID, new_IDs = split_cut_components(
        previous_lab, cut_lab, (np.array([4, 4]), np.array([2, 8])),
        np.full(12, 4), np.arange(12), max_ID=14, split_IDs=[12, 14],
    )

    assert set(np.unique(result)) == {0, 7, 9, 12, 14}
    assert new_IDs == []
    assert max_ID == 14
    assert result[2, 2] == 7
    assert result[5, 2] == 12
    assert result[2, 8] == 9
    assert result[5, 8] == 14


def test_track_split_slice_chooses_neighbor_with_more_successful_tracks():
    current_lab = np.zeros((20, 20), dtype=np.uint32)
    current_lab[2:8, 2:8] = 10
    current_lab[12:18, 12:18] = 11

    one_match_lab = np.zeros_like(current_lab)
    one_match_lab[2:8, 2:8] = 3

    two_matches_lab = np.zeros_like(current_lab)
    two_matches_lab[2:8, 2:8] = 3
    two_matches_lab[12:18, 12:18] = 4

    tracked_lab, track_count = track_split_slice(
        current_lab, [one_match_lab, two_matches_lab], unique_ID=20
    )

    assert track_count == 2
    assert tracked_lab[4, 4] == 3
    assert tracked_lab[14, 14] == 4


def test_split_along_convexity_defects_3d_labels_disconnected_components():
    lab = np.zeros((5, 20, 20), dtype=np.uint32)
    lab[1:4, 2:6, 2:6] = 4
    lab[1:4, 12:18, 12:18] = 4
    original_mask = lab > 0

    result, success, split_ids = split_along_convexity_defects_3D(
        4, lab, max_ID=10
    )

    assert success
    assert split_ids == [4, 11]
    assert set(np.unique(result)) == {0, 4, 11}
    assert np.count_nonzero(result == 4) > np.count_nonzero(result == 11)
    np.testing.assert_array_equal(result > 0, original_mask)


def test_split_along_convexity_defects_3d_rejects_2d_input():
    with pytest.raises(ValueError, match='Expected a 3D label image'):
        split_along_convexity_defects_3D(
            1, np.ones((5, 5), dtype=np.uint32), max_ID=1
        )


def test_mother_bud_line_split_is_perpendicular_to_the_mother_bud_axis():
    yy, xx = np.ogrid[:40, :40]
    cells = np.zeros((1, 40, 40), dtype=np.uint16)
    cells[0][(yy - 14)**2 + (xx - 18)**2 <= 7**2] = 1
    cells[0][(yy - 24)**2 + (xx - 28)**2 <= 3**2] = 2
    acdc_df = pd.DataFrame({
        'frame_i': [0, 0],
        'Cell_ID': [1, 2],
        'cell_cycle_stage': ['S', 'S'],
        'relationship': ['mother', 'bud'],
        'relative_ID': [2, 1],
    })

    close, away = split_segm_masks_mother_bud_line(
        cells, cells[:, np.newaxis], acdc_df
    )

    # The mother-bud axis has slope 1, so the line through the mother's
    # centroid perpendicular to it has slope -1
    side = np.broadcast_to((xx - 18) + (yy - 14), (40, 40))
    assert (side[close[0, 0] == 1] >= 0).all()
    assert (side[away[0, 0] == 1] <= 0).all()
    assert (close[0, 0] == 1).sum() + (away[0, 0] == 1).sum() == (
        (cells[0] == 1).sum()
    )
