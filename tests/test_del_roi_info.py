"""Saving and loading the deletion ROIs of a Position
(`loadData.saveROIInfo` / `loadData.loadROIInfo`)."""
from types import SimpleNamespace

import numpy as np
import pytest

from cellacdc import load

pytestmark = pytest.mark.core

_unpickled = []


def _mark_unpickled():
    _unpickled.append(True)
    return np.ones((2, 2), dtype=bool)


class _Planted:
    """Runs `_mark_unpickled` when unpickled (stands for any code)."""
    def __reduce__(self):
        return (_mark_unpickled, ())


def _pos_data(tmp_path):
    posData = object.__new__(load.loadData)
    posData.segm_npz_path = str(tmp_path / 'test_segm.npz')
    posData.SizeT = 1
    posData.allData_li = [{}]
    return posData


def _save_one_roi(tmp_path, mask):
    posData = _pos_data(tmp_path)
    posData.allData_li[0]['delROIs_info'] = {
        'rois': [SimpleNamespace(key='roi1')],
        'delIDsROI': [[5]],
        'delMasks': [[mask]],
        'delMasksCoords': [[(slice(0, 2), slice(1, 3))]],
        'state': [{'pos': [1.0, 2.0], 'size': [3.0, 4.0], 'angle': 0.0}],
    }
    posData.saveROIInfo()
    return posData


def test_saved_del_rois_load_back(tmp_path):
    mask = np.array([[True, False], [True, True]])
    _save_one_roi(tmp_path, mask)

    posData = _pos_data(tmp_path)
    assert posData.loadROIInfo() == {'roi1': [0]}
    delROIs_info = posData.allData_li[0]['delROIs_info']
    assert delROIs_info['delIDsROI'] == [[5]]
    np.testing.assert_array_equal(delROIs_info['delMasks'][0][0], mask)


def test_pickled_cutouts_file_runs_no_code(tmp_path):
    """A planted cutouts file must not run code while the Position loads
    (#1350 item 2)."""
    posData = _save_one_roi(tmp_path, np.ones((2, 2), dtype=bool))
    key = '0;;roi1;;5'
    np.savez_compressed(
        posData.delROIs_cutout_path,
        **{key: np.array([_Planted()], dtype=object)}
    )
    _unpickled.clear()

    with pytest.raises(ValueError, match='allow_pickle'):
        _pos_data(tmp_path).loadROIInfo()
    assert not _unpickled
