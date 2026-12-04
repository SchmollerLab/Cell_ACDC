"""Object counts of a time-lapse without the GUI's frame cache.

`loadData.countObjectsInSegmTimelapse` read `allData_li`, which only the GUI
(and `ComputeMetricsWorker.emitSigComputeVolume`) builds, so `acdc -p` with
"Save object counts table" and the Count objects utility crashed on
time-lapses. Without the cache every frame counts from `segm_data`, as the
GUI already did for frames it never showed.
"""
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import skimage.io
import skimage.measure
from qtpy.QtWidgets import QApplication

from cellacdc import load
from cellacdc.myutils import table_utils
from cellacdc.utils import countObjects as utils_countObjects

pytestmark = pytest.mark.core

ALL_CATEGORIES = [
    'In current frame',
    'In all visited frames',
    'In entire video',
    'Unique objects in all visited frames',
    'Unique objects in entire video',
]


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def _video():
    """IDs 1 and 2 in frames 0 to 2, ID 3 only in frame 1, frame 3 empty."""
    segm = np.zeros((4, 16, 16), dtype=np.uint32)
    segm[:3, 1:4, 1:4] = 1
    segm[:3, 6:9, 6:9] = 2
    segm[1, 11:14, 11:14] = 3
    return segm


PER_FRAME = {0: 2, 1: 3, 2: 2, 3: 0}


def _posData(segm):
    posData = load.loadData.__new__(load.loadData)
    posData.SizeT = len(segm)
    posData.segm_data = segm
    return posData


def _gui_cache(segm, visited):
    """`allData_li` as the GUI keeps it: data of visited frames only."""
    cache = []
    for frame_i, lab in enumerate(segm):
        data = table_utils.get_empty_stored_data_dict()
        if frame_i in visited:
            data['labels'] = lab
            data['regionprops'] = skimage.measure.regionprops(lab)
        cache.append(data)
    return cache


def test_timelapse_counts_without_gui_cache():
    countMapper, numObjsPerFrame = _posData(_video()).countObjectsInSegm()

    assert countMapper['In entire video'] == 7
    assert numObjsPerFrame == PER_FRAME


def test_stop_frame_n_limits_the_counted_frames():
    countMapper, numObjsPerFrame = _posData(_video()).countObjectsInSegm(
        stop_frame_n=2
    )

    assert countMapper['In entire video'] == 5
    assert numObjsPerFrame == {0: 2, 1: 3}


def test_no_frame_is_visited_without_gui_cache():
    countMapper, _ = _posData(_video()).countObjectsInSegmTimelapse(
        ALL_CATEGORIES
    )

    assert np.isnan(countMapper['In current frame'])
    assert countMapper['In entire video'] == 7
    assert countMapper['Unique objects in entire video'] == 3
    assert countMapper['In all visited frames'] == 0
    assert countMapper['Unique objects in all visited frames'] == 0


@pytest.mark.parametrize('cached', [False, True])
def test_unique_count_without_the_total(cached):
    """Unvisited frames were counted only when 'In entire video' was asked."""
    segm = _video()
    posData = _posData(segm)
    if cached:
        posData.allData_li = _gui_cache(segm, visited={0})

    countMapper, numObjsPerFrame = posData.countObjectsInSegmTimelapse(
        ['Unique objects in entire video']
    )

    assert countMapper['Unique objects in entire video'] == 3
    assert numObjsPerFrame == PER_FRAME


@pytest.mark.parametrize('visited', [range(4), {0, 2}, set()])
def test_counts_match_the_gui_cache(visited):
    segm = _video()
    headless = _posData(segm).countObjectsInSegmTimelapse(ALL_CATEGORIES)
    posData = _posData(segm)
    posData.allData_li = _gui_cache(segm, visited)
    gui = posData.countObjectsInSegmTimelapse(ALL_CATEGORIES)

    for category in ('In entire video', 'Unique objects in entire video'):
        assert gui[0][category] == headless[0][category]
    assert gui[1] == headless[1]


def test_count_objects_utility_on_a_2D_timelapse(tmp_path, monkeypatch, app):
    exp_path = tmp_path / 'exp'
    images_path = exp_path / 'Position_1' / 'Images'
    os.makedirs(images_path)
    basename = 'exp_s01_'
    segm = _video()
    skimage.io.imsave(
        images_path / f'{basename}phase.tif',
        np.zeros(segm.shape, dtype=np.uint16), check_contrast=False
    )
    np.savez_compressed(images_path / f'{basename}segm.npz', segm)
    pd.DataFrame({
        'Description': ['SizeT', 'SizeZ', 'basename'],
        'values': [len(segm), 1, basename],
    }).to_csv(images_path / f'{basename}metadata.csv', index=False)

    mainWin = SimpleNamespace(
        expPaths={str(exp_path): ['Position_1']}, endFilenameSegm='segm'
    )
    worker = utils_countObjects.CountObjectsInSegm(mainWin)
    monkeypatch.setattr(worker, 'emitSelectSegmFiles', lambda *args: False)
    criticals = []
    worker.signals.critical.connect(criticals.append)
    worker.run()

    assert not criticals
    df = pd.read_csv(images_path / f'{basename}acdc_objects_count.csv')
    assert df['In entire video'].tolist() == [7]


def test_saving_counts_into_acdc_output_keeps_empty_cells(tmp_path):
    """Empty cells (e.g., the speed on the first frame) of a table with
    cell cycle columns must stay empty: reading it with the loading
    normalization wrote 0 into them (#1350, item 23)."""
    acdc_csv = tmp_path / 'exp_acdc_output.csv'
    df = pd.DataFrame({'frame_i': [0, 1], 'Cell_ID': [1, 1]})
    for col in load.cca_df_colnames:
        df[col] = 0
    df['cell_cycle_stage'] = 'G1'
    df['velocity_pixel'] = [np.nan, 2.0]
    df.to_csv(acdc_csv, index=False)
    posData = load.loadData.__new__(load.loadData)
    posData.basename = 'exp_'
    posData.images_path = str(tmp_path)
    posData.segm_npz_path = str(tmp_path / 'exp_segm.npz')
    posData.acdc_output_csv_path = str(acdc_csv)

    posData.saveObjCounts(
        {'In entire video': 2}, {0: 1, 1: 1}, saveToAcdcDf=True
    )

    saved = pd.read_csv(acdc_csv)
    assert saved['velocity_pixel'].isna().tolist() == [True, False]
    assert saved['number_of_objects_per_frame'].tolist() == [1, 1]
    assert saved['number_of_objects_in_entire_video'].tolist() == [2, 2]
