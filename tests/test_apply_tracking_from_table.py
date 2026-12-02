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
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import skimage.io
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QApplication

from cellacdc.myutils import app_info
from cellacdc.core import lineage as core_lineage
from cellacdc.core import tracking as core_tracking
from cellacdc.shared.dialogs import file_selection as dialogs_file_selection
from cellacdc.shared.dialogs import generic as dialogs_generic
from cellacdc.shared.widgets import message_box as widgets_message_box
from cellacdc.utils import applyTrackFromTable as utils_applyTrackFromTable
from cellacdc.utils import base as utils_base

pytestmark = pytest.mark.core

BASENAME = 'exp_s01_'


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _no_system_info_log(monkeypatch):
    # The utility's logger logs the git branch etc. (git subprocesses, ~1 s)
    monkeypatch.setattr(
        app_info, '_log_system_info', lambda *args, **kwargs: None
    )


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


def _patch_dialogs(monkeypatch, table_path, filename=''):
    """`filename` of the tracked masks, '' to overwrite the existing ones."""
    monkeypatch.setattr(
        widgets_message_box.myMessageBox, 'information',
        lambda self, *args, **kwargs: setattr(self, 'cancel', False)
    )
    monkeypatch.setattr(
        utils_applyTrackFromTable, 'QFileDialog',
        SimpleNamespace(getOpenFileName=lambda *args: (table_path, ''))
    )
    columns = SimpleNamespace(
        cancel=False, exec_=lambda: None, frameIndexCol='frame',
        trackedIDsCol='track_id', maskIDsCol='mask_id', xCentroidCol='None',
        yCentroidCol='None', parentIDcol='None', isFirstFrameOne=False,
        deleteUntrackedIDs=False
    )
    monkeypatch.setattr(
        utils_applyTrackFromTable, 'ApplyTrackTableSelectColumnsDialog',
        lambda *args, **kwargs: columns
    )

    class FilenameDialog:
        def __init__(self, additionalButtons=(), **kwargs):
            self.cancel = True
            self.additionalButtons = additionalButtons

        def exec_(self):
            if filename:
                self.cancel, self.filename = False, filename
            else:
                # "Overwrite existing segmentation file"
                self.additionalButtons[0].click()

        def close(self):
            pass

    monkeypatch.setattr(dialogs_file_selection, 'filenameDialog', FilenameDialog)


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


def _run_utility(app, monkeypatch, pos_path, table_path, filename=''):
    _patch_dialogs(monkeypatch, table_path, filename=filename)
    errors = _record_error_dialogs(monkeypatch)
    win = utils_applyTrackFromTable.ApplyTrackingInfoFromTableUtil(
        app, 'Apply tracking info', 'info'
    )
    # Undecorated: an error raises here instead of opening a dialog
    run = utils_applyTrackFromTable.ApplyTrackingInfoFromTableUtil.run
    assert run.__wrapped__(win, pos_path)
    _wait_for_worker(win, errors)
    win.close()
    assert not errors


def _assert_ids_swapped(segm_path):
    segm = np.load(segm_path)['arr_0']
    assert (segm[:, 2, 2] == 2).all() and (segm[:, 7, 7] == 1).all()


def test_overwrite_renames_ids_in_masks_and_cca_table(
        app, tmp_path, monkeypatch, _auto_answer_blocking_dialogs
    ):
    # The real worker thread runs: keep the watchdog off the progress window
    _auto_answer_blocking_dialogs.stop()
    pos_path, table_path, images_path = _make_position(tmp_path)
    _run_utility(app, monkeypatch, pos_path, table_path)

    _assert_ids_swapped(images_path / f'{BASENAME}segm.npz')
    df = pd.read_csv(
        images_path / f'{BASENAME}acdc_output.csv',
        index_col=['frame_i', 'Cell_ID']
    )
    for frame_i in (0, 1):
        assert df.at[(frame_i, 2), 'relationship'] == 'mother'
        assert df.at[(frame_i, 2), 'relative_ID'] == 1
        assert df.at[(frame_i, 1), 'relationship'] == 'bud'
        assert df.at[(frame_i, 1), 'relative_ID'] == 2
    assert not [f for f in os.listdir(images_path) if 'acdc_output.' in f
                and not f.endswith('.csv')]


def test_new_masks_file_gets_its_own_table(
        app, tmp_path, monkeypatch, _auto_answer_blocking_dialogs
    ):
    _auto_answer_blocking_dialogs.stop()
    pos_path, table_path, images_path = _make_position(tmp_path)
    _run_utility(
        app, monkeypatch, pos_path, table_path,
        filename=f'{BASENAME}segm_tracked.npz'
    )

    _assert_ids_swapped(images_path / f'{BASENAME}segm_tracked.npz')
    df = pd.read_csv(
        images_path / f'{BASENAME}acdc_output_tracked.csv',
        index_col=['frame_i', 'Cell_ID']
    )
    assert df.index.tolist() == [(0, 1), (0, 2), (1, 1), (1, 2)]
    assert not (images_path / f'{BASENAME}acdc_output_tracked.npz').exists()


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


def test_relative_ids_follow_both_renaming_passes():
    acdc_df = pd.DataFrame({
        'frame_i': [0, 0],
        'Cell_ID': [1, 2],
        'relative_ID': [2, 1],
    }).set_index(['frame_i', 'Cell_ID'])
    # IDs 1 and 2 swapped: first moved to the free IDs 3 and 4
    mapper = {'0': {
        'first_pass': {'2': 3, '1': 4}, 'second_pass': {'4': 2, '3': 1}
    }}
    df = core_tracking.apply_trackedIDs_mapper_to_acdc_df(mapper, {}, acdc_df)
    assert df.loc[0, 'relative_ID'].to_dict() == {1: 2, 2: 1}


def test_daughters_of_cell_1_get_their_parent():
    src_df = pd.DataFrame({
        'frame': [0, 1, 1],
        'track_id': [1, 2, 3],
        'parent_id': [-1, 1, 1],
    })
    acdc_df = pd.DataFrame({
        'frame_i': [0, 1, 1],
        'Cell_ID': [1, 2, 3],
    }).set_index(['frame_i', 'Cell_ID'])
    df = core_lineage.add_cca_info_from_parentID_col(
        src_df, acdc_df, 'frame', 'track_id', 'parent_id', 2,
        signal=SimpleNamespace(emit=lambda *args: None)
    )
    daughters = df.loc[1]
    assert daughters['parent_ID_tree'].tolist() == [1, 1]
    assert daughters['sister_ID_tree'].tolist() == [3, 2]
    assert daughters['is_history_known'].tolist() == [True, True]
    assert daughters['generation_num_tree'].tolist() == [2, 2]
