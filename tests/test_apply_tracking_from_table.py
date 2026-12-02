"""The "Apply tracking info from table" utility (launcher, Utilities).

`ApplyTrackingInfoFromTableUtil.run` asks for the segmentation file, the
table and its columns, then `ApplyTrackInfoWorker` renames the mask IDs to
the tracked IDs (`core.tracking.apply_tracking_from_table`), applies the
same renaming to the existing acdc_output table
(`apply_trackedIDs_mapper_to_acdc_df`) and optionally builds lineage
columns from a parent ID column (`core.lineage.add_cca_info_from_parentID_col`).
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import pytest
import skimage.io
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QApplication

from cellacdc.shared.dialogs import generic as dialogs_generic
from cellacdc.utils import applyTrackFromTable as utils_applyTrackFromTable
from cellacdc.utils import base as utils_base
from cellacdc.utils import segm_workers

pytestmark = pytest.mark.core

BASENAME = 'exp_s01_'
COLUMNS = {
    'frameIndexCol': 'frame', 'trackIDsCol': 'track_id',
    'maskIDsCol': 'mask_id', 'xCentroidCol': 'None', 'yCentroidCol': 'None',
    'parentIDcol': 'None', 'isFirstFrameOne': False,
    'deleteUntrackedIDs': False,
}


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def _segm():
    """Mother mask ID 1 and bud mask ID 2 in two frames."""
    lab = np.zeros((10, 10), dtype=np.uint16)
    lab[1:5, 1:5] = 1
    lab[6:9, 6:9] = 2
    return np.array([lab, lab])


def _make_position(tmp_path):
    images_path = tmp_path / 'Position_1' / 'Images'
    os.makedirs(images_path)
    segm = _segm()
    skimage.io.imsave(
        images_path / f'{BASENAME}phase.tif',
        np.zeros(segm.shape, dtype=np.uint16), check_contrast=False
    )
    np.savez_compressed(images_path / f'{BASENAME}segm.npz', segm)
    # Cell cycle annotations: 1 is the mother of bud 2
    pd.DataFrame({
        'frame_i': [0, 0, 1, 1],
        'Cell_ID': [1, 2, 1, 2],
        'cell_cycle_stage': ['S']*4,
        'generation_num': [1, 0, 1, 0],
        'relative_ID': [2, 1, 2, 1],
        'relationship': ['mother', 'bud']*2,
    }).to_csv(images_path / f'{BASENAME}acdc_output.csv', index=False)
    # The tracker swapped the two IDs
    table_path = tmp_path / 'tracks.csv'
    pd.DataFrame({
        'frame': [0, 0, 1, 1],
        'track_id': [2, 1, 2, 1],
        'mask_id': [1, 2, 1, 2],
    }).to_csv(table_path, index=False)
    return str(tmp_path / 'Position_1'), str(table_path), images_path


def _record_error_dialogs(monkeypatch):
    errors = []
    monkeypatch.setattr(
        utils_base, '_critical_exception_gui',
        lambda win, func_name: errors.append((sys.exc_info()[1], func_name))
    )
    return errors


def _wait_for_worker(win, errors):
    deadline = time.monotonic() + 20
    while win.worker is not None and not errors:
        assert time.monotonic() < deadline, 'worker did not finish'
        QTest.qWait(10)


@pytest.mark.slow
def test_overwrite_renames_ids_in_masks(
        app, tmp_path, monkeypatch, _auto_answer_blocking_dialogs
    ):
    # The real worker thread runs: keep the watchdog off the progress window
    _auto_answer_blocking_dialogs.stop()
    pos_path, table_path, images_path = _make_position(tmp_path)
    errors = _record_error_dialogs(monkeypatch)
    win = utils_applyTrackFromTable.ApplyTrackingInfoFromTableUtil(
        app, 'Apply tracking info', 'info'
    )
    win.worker = segm_workers.ApplyTrackInfoWorker(
        win, 'segm', table_path, '', COLUMNS, pos_path
    )
    win.runWorker(win.worker)
    _wait_for_worker(win, errors)
    assert not errors

    segm = np.load(images_path / f'{BASENAME}segm.npz')['arr_0']
    assert (segm[:, 2, 2] == 2).all() and (segm[:, 7, 7] == 1).all()
    win.close()


def test_worker_error_shows_dialog_and_closes_progress_window(
        app, monkeypatch
    ):
    errors = _record_error_dialogs(monkeypatch)
    win = utils_applyTrackFromTable.ApplyTrackingInfoFromTableUtil(
        app, 'Apply tracking info', 'info'
    )
    win.progressWin = dialogs_generic.QDialogWorkerProgress(
        title='Apply tracking info', parent=win
    )
    win.progressWin.show(app)
    error = ValueError('broken table')
    # As `worker_exception_handler` emits it
    win.workerCritical((win.worker, error))
    assert errors == [(error, 'Apply tracking info utility')]
    assert not win.progressWin.isVisible()
    win.close()
