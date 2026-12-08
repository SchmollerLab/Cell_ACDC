"""Regression tests for removing the data of later frames after editing the
segmentation in the main GUI (`guiWin.warnEditingWithCca_df` -> "Remove ...
from frame n. k to the end", `guiWin.removeDataFromFrame`, lineage tree
annotations via `guiWin.resetLin_tree_future`), for the "Do not remove"
answers remembered for the session (`guiWin.isDataKeptFromFrame`), for
Repeat segmentation / Repeat tracking on the video and for the Merge IDs
back-propagation to past frames.

The tests run the real `gui.guiWin` methods on a minimal host holding
synthetic per-frame tables (6 frames, ID 1 divides symmetrically into 3 and
4 at frame 2, new cell 5 at frame 4); the widgets are stubs and the message
boxes are answered by the tests.
"""
import logging
import types
from collections import defaultdict
from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from qtpy.QtWidgets import QAction, QApplication

from cellacdc import cli, load
from cellacdc.gui import helpers as gui_helpers
from cellacdc.gui.dialogs import segmentation as gui_dialogs_segmentation
from cellacdc.gui.main_window import window as gui_window
from cellacdc.gui.workers import loading_saving as gui_workers_loading_saving
from cellacdc.myutils import segm_models, table_utils
from cellacdc.shared.dialogs import generic as dialogs_generic
from cellacdc.shared.widgets import message_box as widgets_message_box
from cellacdc import base_cca_dict, cca_df_colnames, cca_df_colnames_with_tree
from cellacdc.regionprops import acdcRegionprops
from cellacdc.trackers.CellACDC_normal_division.CellACDC_normal_division_tracker import (
    LINEAGE_TREE_SHARED_CCA_COLS, has_lineage_tree_values, lineage_tree_columns,
    normal_division_lineage_tree, tracker as NormalDivisionTracker
)

pytestmark = pytest.mark.gui

G = gui_window.guiWin
SEGM = 'Segmentation and Tracking'
LIN = 'Normal division: Lineage tree'

EDIT_TITLE = 'Edited segmentation with annotations!'
REMOVE, KEEP = 1, 2
REPEAT_TRACKING_TITLE = 'Repating tracking with annotations!'
NO, YES = 0, 1

SHAPE = (24, 40)
SIZE_T = 6
_BOX_1 = (0, 10, 0, 10)
_BOX_2 = (12, 22, 20, 30)
_BOX_3 = (0, 5, 0, 10)
_BOX_4 = (5, 10, 0, 10)
_BOX_5 = (12, 22, 0, 10)
FRAMES_BOXES = (
    {1: _BOX_1, 2: _BOX_2},
    {1: _BOX_1, 2: _BOX_2},
    {3: _BOX_3, 4: _BOX_4, 2: _BOX_2},
    {3: _BOX_3, 4: _BOX_4, 2: _BOX_2},
    {3: _BOX_3, 4: _BOX_4, 2: _BOX_2, 5: _BOX_5},
    {3: _BOX_3, 4: _BOX_4, 2: _BOX_2, 5: _BOX_5},
)
# ID: (generation, parent, root, sister, emerged at frame, history known)
LINEAGE = {
    1: (1, -1, 1, -1, 0, False),
    2: (1, -1, 2, -1, 0, False),
    3: (2, 1, 1, 4, 2, True),
    4: (2, 1, 1, 3, 2, True),
    5: (1, -1, 5, -1, 4, False),
}

REAL_METHODS = (
    'warnEditingWithCca_df',
    '_askRemoveDataFromFrame', 'askRemoveCcaFirstFrame',
    'dataFamiliesFromFrame', 'hasDataFromFrame',
    'isDataKeptFromFrame', '_forgetKeptData',
    'removeDataFromFrame', '_removeCcaFromFrame', '_clearUndoCcaFromFrame',
    'resetSingleMotherBudPairsCcaInfo',
    'updateSingleMotherBudPairLastAnnotatedFrame',
    '_get_data_unvisited', 'get_labels_array',
    'apply_manual_edits_to_lab_if_needed', '_get_editID_info',
    'warnEditingWithAnnotActionTriggered',
    'resetLin_tree_future', '_blankLinTreeLoadedAcdcDf',
    '_removeLinTreeFrames', 'clearLineageTreeBackup',
    'resetCcaFuture', 'resetFutureCcaColCurrentFrame',
    'removeCcaAnnotationsCurrentFrame', 'resetWillDivideInfo',
    'getConcatCcaDf', 'storeFromConcatCcaDf', 'ccaCheckerStopChecking',
    'setNavigateScrollBarMaximum', 'get_cca_df', 'store_cca_df',
    'store_cca_df_checker', 'addMissingIDs_cca_df', 'getBaseCca_df',
    'update_cca_df_deletedIDs', 'updateCcaDfDeletedIDsTimelapse',
    'update_rp_metadata', 'isFrameCcaAnnotated', 'getLastAnnotatedFrames',
    'get_last_cca_frame_i',
    'get_last_lin_tree_frame_i', 'askRemoveAnnotationsRepeatTrackingVideo',
    'getTrackerExecution',
    'warnRepeatTrackingVideoWithAnnotations', 'segmWorkerFinished',
    'mergeSelectedIDs', 'fixCcaDfAfterEdit', 'update_cca_df_snapshots',
    'update_cca_df_newIDs', 'addIDBaseCca_df',
)
# Decorated with `exception_handler`: unwrap so that errors surface
UNWRAPPED_METHODS = ('store_data', 'repeatTrackingVideo')


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


class _MessageBox:
    """Replaces `widgets.myMessageBox`: records every message and clicks
    the button with index `answers[title]` (default 0, None cancels)."""
    answers = {}
    remember = False
    log = []

    def __init__(self, *args, **kwargs):
        self.cancel = False
        self.clickedButton = None

    def _show(
            self, parent, title, txt='', buttonsTexts=None, widgets=None,
            **kwargs
        ):
        buttons = tuple(
            SimpleNamespace(text=text) for text in (buttonsTexts or ('Ok',))
        )
        type(self).log.append(SimpleNamespace(title=title, txt=txt))
        if widgets is not None and type(self).remember:
            widgets.setChecked(True)
        index = type(self).answers.get(title, 0)
        if index is None:
            self.cancel = True
        else:
            self.clickedButton = buttons[index]
        return buttons

    warning = critical = question = information = _show

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


@pytest.fixture
def prompts(monkeypatch):
    class Prompts(_MessageBox):
        answers = {}
        remember = False
        log = []

    monkeypatch.setattr(widgets_message_box, 'myMessageBox', Prompts)
    return Prompts


def _edit_prompts(prompts):
    return [p for p in prompts.log if p.title == EDIT_TITLE]


class _Mode:
    def __init__(self, text):
        self.text = text

    def currentText(self):
        return self.text


class _Bar:
    def __init__(self):
        self.max = None

    def setMaximum(self, value):
        self.max = value

    def maximum(self):
        return self.max


class _Unchecked:
    def isChecked(self):
        return False


def _lab(boxes):
    lab = np.zeros(SHAPE, np.uint32)
    for ID, (r0, r1, c0, c1) in boxes.items():
        lab[r0:r1, c0:c1] = ID
    return lab


def _frame_acdc_df(boxes, with_lineage=True, with_cca=False):
    IDs = list(boxes)
    df = pd.DataFrame({
        'Cell_ID': IDs,
        'is_cell_dead': False,
        'is_cell_excluded': False,
        'x_centroid': 0,
        'y_centroid': 0,
        'was_manually_edited': 0,
    }).set_index('Cell_ID')
    if with_cca:
        for col, value in base_cca_dict.items():
            df[col] = value
    if with_lineage:
        values = [LINEAGE[ID] for ID in IDs]
        df['Cell_ID_tree'] = IDs
        df['generation_num_tree'] = [v[0] for v in values]
        df['parent_ID_tree'] = [v[1] for v in values]
        df['root_ID_tree'] = [v[2] for v in values]
        df['sister_ID_tree'] = [v[3] for v in values]
        # Extra sister column of the lineage tree (`max_daughters_added`)
        df['sister_ID_tree_0'] = [v[3] for v in values]
        df['emerg_frame_i'] = [v[4] for v in values]
        df['division_frame_i'] = [v[4] for v in values]
        df['is_history_known'] = [v[5] for v in values]
    return df


class _Host:
    """Main-GUI host running the real `guiWin` methods of `REAL_METHODS`
    on synthetic data, every frame already visited (`allData_li`) and the
    table loaded from file in `posData.acdc_df`."""

    def __init__(self, with_lineage=True, with_cca=False, mode=SEGM):
        posData = SimpleNamespace()
        posData.allData_li = []
        frames_dfs = []
        for boxes in FRAMES_BOXES:
            data_dict = table_utils.get_empty_stored_data_dict()
            lab = _lab(boxes)
            data_dict['labels'] = lab
            data_dict['regionprops'] = acdcRegionprops(
                lab, precache_centroids=False
            )
            df = _frame_acdc_df(
                boxes, with_lineage=with_lineage, with_cca=with_cca
            )
            data_dict['acdc_df'] = df.copy()
            posData.allData_li.append(data_dict)
            frames_dfs.append(df)
        posData.acdc_df = pd.concat(
            frames_dfs, keys=range(SIZE_T), names=['frame_i']
        )
        posData.segm_data = np.array([d['labels'] for d in posData.allData_li])
        posData.frame_i = 0
        posData.SizeT = SIZE_T
        posData.segmSizeT = SIZE_T
        posData.SizeZ = 1
        posData.last_tracked_i = SIZE_T - 1
        posData.cca_df = None
        posData.lab = None
        posData.rp = None
        posData.IDs = []
        posData.binnedIDs = set()
        posData.ripIDs = set()
        posData.editID_info = []
        posData.manualBackgroundLab = None
        posData.segmInfo_df = None
        self.data = [posData]
        self.pos_i = 0
        self.isSnapshot = False
        self.isSegm3D = False
        self.lineage_tree = None
        self.original_df_lin_tree = None
        self.original_df_lin_tree_i = None
        self.modeComboBox = _Mode(mode)
        self.manualAnnotPastButton = _Unchecked()
        self.annotateSingleMotherBudPairButton = _Unchecked()
        self.ccaTableWin = None
        self.ccaCheckerRunning = False
        self.cca_df_colnames = cca_df_colnames
        self.cca_df_default_values = list(base_cca_dict.values())
        self.cca_df_int_cols = [
            col for col in cca_df_colnames
            if type(base_cca_dict[col]) == int
        ]
        self._acdcRegionProps = acdcRegionprops
        self.navigateScrollBar = _Bar()
        self.navSpinBox = _Bar()
        self.lastTrackedFrameLabel = MagicMock()
        self.titleLabel = MagicMock()
        self.titleColor = 'w'
        self.last_cca_frame_i = SIZE_T - 1 if with_cca else 0
        self.logger = logging.getLogger('test_lineage_tree_reset')
        self.app = None
        self.warnEditingWithAnnotActions = {}
        self.customAnnotDict = {}
        for key in ('Delete ID', 'Merge IDs'):
            # As in `guiWin.gui_populateToolSettingsMenu` (Settings > Warnings)
            action = QAction()
            action.setCheckable(True)
            action.setChecked(True)
            action.removeAnnot = False
            action.triggered.connect(
                partial(self.warnEditingWithAnnotActionTriggered, action)
            )
            self.warnEditingWithAnnotActions[key] = action
        self.calls = []

    @property
    def posData(self):
        return self.data[0]

    # Widget stubs
    def updateAllImages(self, *args, **kwargs):
        self.calls.append('updateAllImages')

    def pointsLayerDataToDf(self, *args, **kwargs):
        pass

    def enqAutosave(self, *args, **kwargs):
        pass

    def enqCcaIntegrityChecker(self, *args, **kwargs):
        pass

    def updateLastCheckedFrameWidgets(self, *args, **kwargs):
        pass

    def storeUndoRedoCca(self, *args, **kwargs):
        pass

    def setDisabled(self, *args, **kwargs):
        pass

    def activateWindow(self, *args, **kwargs):
        pass

    def setManualBackgroundLab(self, *args, **kwargs):
        pass


for _name in REAL_METHODS:
    setattr(_Host, _name, getattr(G, _name))
for _name in UNWRAPPED_METHODS:
    setattr(_Host, _name, getattr(G, _name).__wrapped__)


def _go_to(host, frame_i):
    """Show a visited frame, like `get_data` (`_get_data_visited`)."""
    posData = host.posData
    posData.frame_i = frame_i
    data_dict = posData.allData_li[frame_i]
    posData.lab = data_dict['labels'].copy()
    posData.rp = data_dict['regionprops']
    posData.IDs = posData.rp.IDs
    host.update_rp_metadata(draw=False)
    host.get_cca_df()


def _delete_ID(host, ID):
    """Delete ID like the Delete ID tool: edit, store, then warn."""
    posData = host.posData
    posData.lab[posData.lab == ID] = 0
    posData.rp = acdcRegionprops(posData.lab, precache_centroids=False)
    posData.IDs = posData.rp.IDs
    host.update_rp_metadata(draw=False)
    host.store_data(autosave=False)
    return host.warnEditingWithCca_df('Delete ID', update_images=False)


def _frame_df(host, frame_i):
    return host.posData.allData_li[frame_i]['acdc_df']


def _has_cca(host, frame_i):
    return 'cell_cycle_stage' in _frame_df(host, frame_i).columns


def _lineage_and_shared_cols(df):
    return lineage_tree_columns(df) + [
        col for col in LINEAGE_TREE_SHARED_CCA_COLS if col in df.columns
    ]


def _assert_lineage_removed_from(host, from_frame_i, original):
    for frame_i in range(SIZE_T):
        df = _frame_df(host, frame_i)
        if frame_i < from_frame_i:
            pd.testing.assert_frame_equal(df, original[frame_i])
            continue
        assert lineage_tree_columns(df) == [], frame_i
        if not _has_cca(host, frame_i):
            assert not set(LINEAGE_TREE_SHARED_CCA_COLS) & set(df.columns)


def _visited_dfs(host):
    return [_frame_df(host, i).copy() for i in range(SIZE_T)]


def test_remove_clears_lineage_from_edited_frame_everywhere(app, prompts):
    host = _Host()
    original = _visited_dfs(host)
    loaded = host.posData.acdc_df.copy()
    prompts.answers[EDIT_TITLE] = REMOVE
    _go_to(host, 3)

    assert _delete_ID(host, 2) is True

    edit_prompts = _edit_prompts(prompts)
    assert len(edit_prompts) == 1
    assert 'lineage tree annotations' in edit_prompts[0].txt
    assert 'cell cycle' not in edit_prompts[0].txt
    # Visited frames: lineage tree, extra sister and shared columns gone
    _assert_lineage_removed_from(host, 3, original)
    assert not any(_has_cca(host, i) for i in range(SIZE_T))
    # Table loaded from file (read for unvisited frames): values blanked,
    # rows and other columns kept
    acdc_df = host.posData.acdc_df
    assert acdc_df.index.equals(loaded.index)
    cols = _lineage_and_shared_cols(loaded)
    assert 'sister_ID_tree_0' in cols
    assert acdc_df.loc[3:, cols].isna().all(axis=None)
    pd.testing.assert_frame_equal(
        acdc_df.loc[:2, cols].astype(float), loaded.loc[:2, cols].astype(float)
    )
    pd.testing.assert_frame_equal(
        acdc_df.drop(columns=cols), loaded.drop(columns=cols)
    )


def test_remove_on_mixed_table_clears_cell_cycle_and_lineage(app, prompts):
    host = _Host(with_cca=True)
    prompts.answers[EDIT_TITLE] = REMOVE
    _go_to(host, 3)

    _delete_ID(host, 2)

    txt = _edit_prompts(prompts)[0].txt
    assert 'cell cycle annotations' in txt
    assert 'lineage tree annotations' in txt
    assert 'from frame n. 4 on' in txt
    assert 'measurements' not in txt
    for frame_i in range(3):
        assert _has_cca(host, frame_i)
        assert 'parent_ID_tree' in _frame_df(host, frame_i).columns
    for frame_i in range(3, SIZE_T):
        df = _frame_df(host, frame_i)
        assert not set(cca_df_colnames) & set(df.columns), frame_i
        assert lineage_tree_columns(df) == [], frame_i
    lineage_cols = lineage_tree_columns(host.posData.acdc_df)
    assert host.posData.acdc_df.loc[3:, lineage_cols].isna().all(axis=None)


def test_do_not_remove_adds_no_cell_cycle_table_then_remove_works(
        app, prompts
    ):
    host = _Host()
    original = _visited_dfs(host)
    _go_to(host, 3)

    prompts.answers[EDIT_TITLE] = KEEP
    _delete_ID(host, 2)

    assert not _has_cca(host, 3)
    assert host.posData.cca_df is None
    kept = _frame_df(host, 3)
    pd.testing.assert_frame_equal(
        kept[_lineage_and_shared_cols(kept)],
        original[3].loc[[3, 4], _lineage_and_shared_cols(kept)]
    )

    # Earlier frame: asked again
    prompts.answers[EDIT_TITLE] = REMOVE
    _go_to(host, 2)
    _delete_ID(host, 4)

    second_prompt = _edit_prompts(prompts)[1]
    assert 'lineage tree annotations' in second_prompt.txt
    assert 'cell cycle' not in second_prompt.txt
    _assert_lineage_removed_from(host, 2, original)


def test_remembered_remove_resets_without_asking(app, prompts):
    host = _Host()
    original = _visited_dfs(host)
    prompts.answers[EDIT_TITLE] = REMOVE
    prompts.remember = True
    _go_to(host, 4)
    _delete_ID(host, 5)
    action = host.warnEditingWithAnnotActions['Delete ID']
    assert not action.isChecked() and action.removeAnnot

    _go_to(host, 2)
    _delete_ID(host, 3)

    assert len(_edit_prompts(prompts)) == 1
    _assert_lineage_removed_from(host, 2, original)


def test_remembered_do_not_remove_runs_the_keep_branch(app, prompts):
    host = _Host(with_lineage=False, with_cca=True)
    prompts.answers[EDIT_TITLE] = KEEP
    prompts.remember = True
    _go_to(host, 4)
    _delete_ID(host, 5)
    action = host.warnEditingWithAnnotActions['Delete ID']
    assert not action.isChecked() and not action.removeAnnot

    _go_to(host, 2)
    assert 3 in host.posData.cca_df.index
    _delete_ID(host, 3)

    assert len(_edit_prompts(prompts)) == 1
    # Kept cell cycle annotations, the deleted ID dropped ("drop removed
    # IDs" of the keep branch)
    assert 3 not in host.posData.cca_df.index
    assert all(_has_cca(host, i) for i in range(SIZE_T))


def test_remove_without_remember_is_not_replayed(app, prompts):
    """A Remove answered without "Remember my choice", then the warning
    turned off in Settings > Warnings: later edits keep the annotations
    (turning a warning off means "do not ask", as before)."""
    host = _Host(with_lineage=True, with_cca=True)
    prompts.answers[EDIT_TITLE] = REMOVE
    _go_to(host, 4)
    _delete_ID(host, 5)
    action = host.warnEditingWithAnnotActions['Delete ID']
    assert action.isChecked() and not action.removeAnnot

    action.trigger()  # the user unchecks the menu item
    assert not action.isChecked()
    before = _visited_dfs(host)
    _go_to(host, 2)
    _delete_ID(host, 3)

    assert len(_edit_prompts(prompts)) == 1
    assert all(_has_cca(host, i) for i in range(4))
    for frame_i in (2, 3):
        df = _frame_df(host, frame_i)
        assert lineage_tree_columns(df) == lineage_tree_columns(before[frame_i])
        assert has_lineage_tree_values(df)


def test_toggling_the_warning_forgets_the_remembered_remove(app, prompts):
    host = _Host()
    prompts.answers[EDIT_TITLE] = REMOVE
    prompts.remember = True
    _go_to(host, 4)
    _delete_ID(host, 5)
    action = host.warnEditingWithAnnotActions['Delete ID']
    assert not action.isChecked() and action.removeAnnot

    action.trigger()  # warning on again ...
    action.trigger()  # ... and off again from the menu
    assert not action.isChecked() and not action.removeAnnot
    _go_to(host, 2)
    _delete_ID(host, 3)

    assert len(_edit_prompts(prompts)) == 1
    assert has_lineage_tree_values(_frame_df(host, 2))
    assert has_lineage_tree_values(_frame_df(host, 3))


@pytest.mark.parametrize('unannotated_value', [np.nan, 0])
def test_no_prompt_on_frames_without_data_values(
        app, prompts, unannotated_value
    ):
    # Reset (NaN) or 0-filled frames reloaded from file keep the columns,
    # with fill values in the other columns (`store_data` reindex with 0,
    # saves) and bookkeeping columns written again by every save
    host = _Host()
    host.posData.chNames = ['GFP']
    host.posData.additionalMetadataValues = lambda: {'strain': 'wt'}
    for frame_i in range(3, SIZE_T):
        df = _frame_df(host, frame_i)
        df[lineage_tree_columns(df)] = unannotated_value
        df['GFP_mean'] = unannotated_value
        df['timepoint_Bud'] = False
        df['phase'] = np.array([np.nan, 0.0, '0', ''][:len(df)], dtype=object)
        df['is_single_mother_bud_annotation'] = 0
        df['basename'] = 'exp_'
        df['disappears_before_end'] = 1
        df['number_of_objects_per_frame'] = len(df)
        df['strain'] = 'wt'
        df['time_minutes'] = frame_i
    prompts.answers[EDIT_TITLE] = REMOVE
    _go_to(host, 3)

    assert host.dataFamiliesFromFrame(3) == []
    assert not host.hasDataFromFrame(3)
    assert _delete_ID(host, 2) is True

    assert _edit_prompts(prompts) == []
    assert not _has_cca(host, 3)
    # Data in an earlier frame do not count either
    assert host.dataFamiliesFromFrame(2) == ['lineage']


def test_live_lineage_tree_forgets_reset_frames(app, prompts):
    host = _Host(mode=LIN)
    tree = normal_division_lineage_tree(gui=host)
    host.lineage_tree = tree
    assert tree.frames_for_dfs == set(range(SIZE_T))
    tree.first_frame_i_for_ID.update({1: 0, 3: 2, 5: 4})
    tree.ID_frame_i_lookup.update({2: 1, 4: 3, 5: 5})
    host.original_df_lin_tree = _frame_df(host, 4).copy()
    host.original_df_lin_tree_i = 4
    prompts.answers[EDIT_TITLE] = REMOVE
    _go_to(host, 3)

    _delete_ID(host, 2)

    assert host.lineage_tree is tree
    assert tree.frames_for_dfs == {0, 1, 2}
    assert tree.first_frame_i_for_ID == {1: 0, 3: 2}
    assert tree.ID_frame_i_lookup == {2: 1}
    # Frames scrollbar ends at the current frame (n. 4), annotated again
    # when the next frame is entered (`autoLinTree_df`)
    assert host.navigateScrollBar.maximum() == 4
    assert host.original_df_lin_tree is None
    assert host.original_df_lin_tree_i is None


def test_reset_keeps_backup_of_earlier_frame_and_restarts_tree_from_frame_0(
        app
    ):
    host = _Host(mode=LIN)
    host.lineage_tree = normal_division_lineage_tree(gui=host)
    backup = _frame_df(host, 1).copy()
    host.original_df_lin_tree = backup
    host.original_df_lin_tree_i = 1
    host.posData.frame_i = 2

    host.resetLin_tree_future()

    assert host.lineage_tree.frames_for_dfs == {0, 1}
    assert host.original_df_lin_tree is backup

    old_tree = host.lineage_tree
    host.posData.frame_i = 0
    host.resetLin_tree_future(from_frame_i=0)

    # Lineage tree mode needs a tree (Propagate raised on None): started
    # again from frame 0, every object a root
    assert host.lineage_tree is not None
    assert host.lineage_tree is not old_tree
    assert host.lineage_tree.frames_for_dfs == {0}
    first_df = _frame_df(host, 0)
    assert (first_df['generation_num_tree'] == 1).all()
    assert (first_df['parent_ID_tree'] == -1).all()
    assert (first_df['root_ID_tree'] == first_df.index).all()
    assert host.navigateScrollBar.maximum() == 1
    assert host.original_df_lin_tree is None
    assert all(
        lineage_tree_columns(_frame_df(host, i)) == []
        for i in range(1, SIZE_T)
    )

    # Outside lineage tree mode the tree is dropped
    host.modeComboBox = _Mode(SEGM)
    host.resetLin_tree_future(from_frame_i=0)

    assert host.lineage_tree is None
    assert all(
        lineage_tree_columns(_frame_df(host, i)) == [] for i in range(SIZE_T)
    )


@pytest.mark.parametrize('answer', [REMOVE, KEEP, None])
def test_cca_first_frame_question_asks_only_about_cell_cycle(
        app, prompts, answer
    ):
    """`askInitCcaFirstFrame`'s question: cell cycle annotations only (not
    the lineage tree or measurements), nothing removed (the caller resets
    the cell cycle annotations)."""
    title = 'Edited cell cycle annotations!'
    host = _Host(with_cca=True)
    _add_derived_columns(host)
    original = _visited_dfs(host)
    prompts.answers[title] = answer
    _go_to(host, 0)

    reinit = host.askRemoveCcaFirstFrame(
        'Re-initialize cell cycle annotations first frame'
    )

    assert reinit is (answer == REMOVE)
    (prompt,) = [p for p in prompts.log if p.title == title]
    assert 'cell cycle annotations' in prompt.txt
    assert 'lineage' not in prompt.txt
    assert 'measurements' not in prompt.txt
    for frame_i in range(SIZE_T):
        pd.testing.assert_frame_equal(_frame_df(host, frame_i), original[frame_i])

    # Nothing to ask without cell cycle annotations
    host = _Host()
    _go_to(host, 0)
    assert host.askRemoveCcaFirstFrame('Re-initialize') is True
    assert len([p for p in prompts.log if p.title == title]) == 1


def _segm_worker_host():
    host = _Host()
    for name in (
            'activateAnnotations', 'update_rp', 'tracking', 'checkIfAutoSegm',
            'resizeGui'
        ):
        setattr(host, name, MagicMock())
    host.checkHandleTooManyNewItems = lambda *args, **kwargs: True
    return host


def test_repeat_segmentation_prompts_once(app, prompts):
    host = _segm_worker_host()
    prompts.answers[EDIT_TITLE] = KEEP
    _go_to(host, 3)

    host.segmWorkerFinished(host.posData.lab.copy(), 0.1)

    assert len(_edit_prompts(prompts)) == 1
    assert not _has_cca(host, 3)


@pytest.fixture
def repeat_tracking(monkeypatch):
    """Run the real `repeatTrackingVideo` from frame n. `start_n` with the
    tracker selection, the tracker (`init_tracker`) and the worker stubbed."""
    def run(host, start_n, tracker_name='CellACDC', init_tracker=None):
        class TrackerSelection:
            cancel = False
            selectedItemsText = [tracker_name]
            startFrame = start_n
            stopFrame = SIZE_T

            def __init__(self, *args, **kwargs):
                pass

            def exec_(self):
                pass

        monkeypatch.setattr(gui_dialogs_segmentation, 'selectTrackerGUI', TrackerSelection)
        monkeypatch.setattr(
            segm_models, 'init_tracker',
            init_tracker or (lambda *args, **kwargs: (None, {}, {}))
        )
        monkeypatch.setattr(
            gui_helpers, 'validate_tracker_input', lambda *args, **kwargs: None
        )
        monkeypatch.setattr(dialogs_generic, 'QDialogWorkerProgress', MagicMock())
        host.startTrackingWorker = MagicMock()
        host.repeatTrackingVideo()
        return host.startTrackingWorker.called

    return run


def _repeat_tracking_prompts(prompts):
    return [p for p in prompts.log if p.title == REPEAT_TRACKING_TITLE]


def _spy_data_methods(host):
    """Record the calls of the real `dataFamiliesFromFrame` /
    `removeDataFromFrame` (they still run)."""
    for name in ('dataFamiliesFromFrame', 'removeDataFromFrame'):
        setattr(host, name, MagicMock(wraps=getattr(host, name)))


def test_repeat_tracking_video_removes_data_from_first_tracked_frame(
        app, prompts, repeat_tracking
    ):
    host = _Host()
    _add_derived_columns(host)
    original = _visited_dfs(host)
    _spy_data_methods(host)
    prompts.answers[REPEAT_TRACKING_TITLE] = YES
    _go_to(host, 5)

    assert repeat_tracking(host, start_n=3)

    host.dataFamiliesFromFrame.assert_called_once_with(2, scope='ids')
    host.removeDataFromFrame.assert_called_once_with(
        2, scope='ids',
        families=['lineage', 'custom_annotations', 'measurements']
    )
    warnings = _repeat_tracking_prompts(prompts)
    assert len(warnings) == 1
    # Removed to the end (it used to say "to the last annotated frame")
    assert 'measurements and derived data from frame 3 to the end' in (
        warnings[0].txt
    )
    _assert_lineage_removed_from(host, 2, original)
    for frame_i in range(2, SIZE_T):
        assert set(_frame_df(host, frame_i).columns) == BASIC_COLS, frame_i
    acdc_df = host.posData.acdc_df
    lineage_cols = lineage_tree_columns(acdc_df)
    assert acdc_df.loc[2:, lineage_cols].isna().all(axis=None)
    assert acdc_df.loc[:1, lineage_cols].notna().all(axis=None)
    assert acdc_df.loc[2:, DERIVED_COLS].isna().all(axis=None)
    assert acdc_df.loc[:1, 'GFP_mean'].eq(1.5).all()


@pytest.mark.parametrize('with_cca', [True, False])
def test_repeat_tracking_video_from_first_frame_warns_and_removes_all(
        app, prompts, repeat_tracking, with_cca
    ):
    # It used to re-track from frame 1 without any warning
    host = _Host(with_lineage=not with_cca, with_cca=with_cca)
    original = _visited_dfs(host)
    _spy_data_methods(host)
    prompts.answers[REPEAT_TRACKING_TITLE] = YES
    _go_to(host, 5)

    assert repeat_tracking(host, start_n=1)

    assert len(_repeat_tracking_prompts(prompts)) == 1
    host.removeDataFromFrame.assert_called_once_with(
        0, scope='ids', families=['cca'] if with_cca else ['lineage']
    )
    if with_cca:
        assert not any(_has_cca(host, i) for i in range(SIZE_T))
        assert host.posData.cca_df is None
    else:
        _assert_lineage_removed_from(host, 0, original)


def test_repeat_tracking_video_without_data_does_not_warn(
        app, prompts, repeat_tracking
    ):
    # E.g. annotations only up to the frame before the first re-tracked one
    host = _Host()
    host.resetLin_tree_future(from_frame_i=2)
    _spy_data_methods(host)
    _go_to(host, 5)

    assert repeat_tracking(host, start_n=3)

    host.dataFamiliesFromFrame.assert_called_once_with(2, scope='ids')
    assert _repeat_tracking_prompts(prompts) == []
    host.removeDataFromFrame.assert_not_called()


def test_repeat_tracking_with_a_worker_tracker_waits_for_its_worker(
        app, prompts, repeat_tracking
    ):
    """A tracker that runs in a worker: the GUI is disabled while its
    environment and worker are prepared (minutes the first time), the video
    is read afterwards (it holds the edits made until then), and the
    previous tracker goes back to the execution it came from."""
    from contextlib import contextmanager

    host = _Host(with_lineage=False)
    _go_to(host, 5)
    events = []

    @contextmanager
    def busy(text):
        events.append('disabled')
        yield
        events.append('enabled')

    host.modelExecutionBusy = busy
    host.titleLabel, host.titleColor = MagicMock(), 'k'
    previous_tracker = object()
    host.tracker = previous_tracker
    previous_execution, execution = MagicMock(), MagicMock()
    host.trackerExecutions = {
        'trackpy': previous_execution, 'Trackastra': execution,
    }
    host.getTrackerExecution = {'Trackastra': execution}.get
    edited = host.posData.allData_li[2]['labels'] * 3

    def init_tracker(posData, trackerName, execution=None, **kwargs):
        assert execution is host.trackerExecutions['Trackastra']
        events.append('init')
        posData.allData_li[2]['labels'] = edited
        return object(), {}, {}

    assert repeat_tracking(
        host, start_n=3, tracker_name='Trackastra', init_tracker=init_tracker
    )

    assert events == ['disabled', 'init', 'enabled']
    previous_execution.release.assert_called_once_with(previous_tracker)
    video_to_track = host.startTrackingWorker.call_args.args[1]
    np.testing.assert_array_equal(video_to_track[0], edited)


def test_repeat_tracking_video_stopped_keeps_data(
        app, prompts, repeat_tracking
    ):
    host = _Host()
    _add_derived_columns(host)
    original = _visited_dfs(host)
    loaded = host.posData.acdc_df.copy()
    _spy_data_methods(host)
    prompts.answers[REPEAT_TRACKING_TITLE] = NO
    _go_to(host, 5)

    assert not repeat_tracking(host, start_n=3)

    assert len(_repeat_tracking_prompts(prompts)) == 1
    host.removeDataFromFrame.assert_not_called()
    for frame_i in range(SIZE_T):
        pd.testing.assert_frame_equal(_frame_df(host, frame_i), original[frame_i])
    pd.testing.assert_frame_equal(host.posData.acdc_df, loaded)


def _merge_host(with_lineage):
    host = _Host(with_lineage=with_lineage)
    host.zProjComboBox = _Mode('single z-slice')
    host.mergeIDsToolbar = MagicMock()
    for name in (
            'storeUndoRedoStates', 'update_rp_get_bbox', 'update_rp',
            'tracking', 'propagateMergeObjsPast', 'whitelistPropagateIDs'
        ):
        setattr(host, name, MagicMock())
    host.askPropagateChangePast = MagicMock(return_value=False)
    host.warnEditingWithCca_df = MagicMock(return_value=True)
    return host


@pytest.mark.parametrize('with_lineage', [True, False])
def test_merge_back_propagation_is_not_offered_on_lineage_frames(
        app, with_lineage
    ):
    host = _merge_host(with_lineage)
    _go_to(host, 3)

    host.mergeSelectedIDs([3, 4])

    assert host.askPropagateChangePast.called is not with_lineage
    # Nothing merged in the past frames: from the current frame on
    host.warnEditingWithCca_df.assert_called_once_with(
        'Merge IDs', from_frame_i=3
    )


def test_merge_back_propagation_is_not_offered_after_lineage_reset(app):
    # Frame 3 was reset: the past frames are still annotated
    host = _merge_host(with_lineage=True)
    host.resetLin_tree_future(from_frame_i=3)
    _go_to(host, 3)

    host.mergeSelectedIDs([3, 4])

    host.askPropagateChangePast.assert_not_called()


def test_merge_back_propagation_stops_before_annotated_frames(app):
    # Lineage annotated up to frame 2: from frame 5 the merge can still be
    # propagated to frames 4 and 3, never to the annotated ones
    host = _merge_host(with_lineage=True)
    host.resetLin_tree_future(from_frame_i=3)
    host.askPropagateChangePast = MagicMock(return_value=True)
    # Earliest frame merged
    host.propagateMergeObjsPast.return_value = 3
    _go_to(host, 5)

    host.mergeSelectedIDs([3, 4])

    host.askPropagateChangePast.assert_called_once()
    host.propagateMergeObjsPast.assert_called_once_with(
        [3, 4], stop_frame_i=2
    )
    # The data of the merged past frames (e.g. measurements) is offered
    # for removal too
    host.warnEditingWithCca_df.assert_called_once_with(
        'Merge IDs', from_frame_i=3
    )


def test_propagate_merge_to_past_frames_stops_at_stop_frame(app):
    host = _Host()
    host.firstID = 3
    stored_frames = []
    host.store_data = lambda *args, **kwargs: stored_frames.append(
        host.posData.frame_i
    )
    host.get_data = MagicMock()
    host.update_rp_get_bbox = MagicMock()
    host.update_rp = MagicMock()
    _go_to(host, 5)

    first_changed_i = G.propagateMergeObjsPast(host, [3, 4], stop_frame_i=2)

    # The current frame is stored first, then frames 4 and 3 only
    assert stored_frames == [5, 4, 3]
    assert host.posData.frame_i == 5
    assert first_changed_i == 3


def test_propagate_merge_returns_current_frame_without_past_changes(app):
    # ID 5 does not exist in frame 3: nothing merged in the past frames
    host = _Host()
    host.firstID = 3
    host.store_data = MagicMock()
    host.get_data = MagicMock()
    host.update_rp_get_bbox = MagicMock()
    host.update_rp = MagicMock()
    _go_to(host, 4)

    first_changed_i = G.propagateMergeObjsPast(host, [5, 3], stop_frame_i=-1)

    assert first_changed_i == 4


def _autosave(posData, recovery_acdc_df):
    """Run the autosave of the recovery table (`AutoSaveWorker`) and read
    the table it stored."""
    worker = SimpleNamespace(logger=SimpleNamespace(log=print))
    gui_workers_loading_saving.AutoSaveWorker._save_acdc_df(
        worker, recovery_acdc_df, posData
    )
    return pd.read_csv(
        load.get_last_stored_unsaved_acdc_df_filepath(
            posData.recoveryFolderpath()
        )
    )


def _saved_table_and_recovery(tmp_path, posData):
    """A saved table with measurements, a derived cell cycle column, a
    custom annotation of the measurements viewer and lineage tree columns
    (2 frames, 2 objects), and the in-memory tables after the lineage tree
    was reset from the first frame (none of these columns left)."""
    saved = pd.DataFrame({
        'frame_i': [0, 0, 1, 1],
        'Cell_ID': [1, 2, 1, 2],
        'is_cell_dead': [0, 0, 0, 0],
        'cell_area_pxl': [10.0, 11.0, 12.0, 13.0],
        'generation_num_relID': [1, 1, 1, 1],
        'Arrested': [0, 1, 0, 1],
        'generation_num_tree': [1, 1, 1, 1],
        'parent_ID_tree': [-1, -1, -1, -1],
        'root_ID_tree': [1, 2, 1, 2],
        'sister_ID_tree': [-1, -1, -1, -1],
        'sister_ID_tree_0': [-1, -1, -1, -1],
        'emerg_frame_i': [0, 0, 0, 0],
        'division_frame_i': [0, 0, 0, 0],
        'is_history_known': [False] * 4,
    })
    csv_path = tmp_path / 'acdc_output.csv'
    saved.to_csv(csv_path, index=False)
    recovery_folderpath = tmp_path / 'recovery'
    recovery_folderpath.mkdir(exist_ok=True)
    posData.acdc_output_csv_path = str(csv_path)
    posData.recoveryFolderpath = lambda: str(recovery_folderpath)
    frame_dfs = [
        pd.DataFrame({'Cell_ID': [1, 2], 'is_cell_dead': [0, 1]})
        .set_index('Cell_ID') for _ in range(2)
    ]
    recovery_acdc_df = pd.concat(
        frame_dfs, keys=[(0, 0.0), (1, 1.0)],
        names=['frame_i', 'time_seconds', 'Cell_ID']
    )
    return saved, recovery_acdc_df


@pytest.mark.parametrize('scope, removed_from_frame_i', [
    (None, None), ('annotations', 1), ('shape', 1), ('ids', 1), ('ids', 0),
])
def test_autosave_does_not_rejoin_removed_annotations(
        app, tmp_path, scope, removed_from_frame_i
    ):
    """The autosave recovery table takes columns missing in memory (e.g.
    measurements) from the saved table, but not removed annotations (reset
    from the first frame), else 'Recover unsaved data' restores them, nor
    the columns of the families removed since the last save from the frame
    they were removed from on (`posData.dataRemovedFromFrame`, set by
    `removeDataFromFrame`; other families stay)."""
    posData = SimpleNamespace(chNames=['GFP'])
    if scope is not None:
        posData.dataRemovedFromFrame = {
            family: removed_from_frame_i
            for family in table_utils.EDIT_SCOPE_FAMILIES[scope]
        }
    saved, recovery_acdc_df = _saved_table_and_recovery(tmp_path, posData)

    recovered = _autosave(posData, recovery_acdc_df)

    # Column: family (removed by these scopes)
    removed_by = {
        'cell_area_pxl': ('shape', 'ids'),  # measurements
        'generation_num_relID': ('annotations', 'ids'),  # derived cca
        'Arrested': ('ids',),  # custom annotation (integers 0/1)
    }
    for col, scopes in removed_by.items():
        values = recovered[col]
        expected = saved[col].astype(float)
        if scope in scopes:
            frames = recovered['frame_i']
            expected = expected.where(frames < removed_from_frame_i)
        pd.testing.assert_series_equal(
            values.astype(float), expected, check_names=False
        )
    removed = [
        col for col in saved.columns
        if col in lineage_tree_columns(saved)
        or col in LINEAGE_TREE_SHARED_CCA_COLS
    ]
    assert removed and not set(removed) & set(recovered.columns)


def test_last_lineage_annotated_frame_uses_the_lineage_tree_criterion(app):
    """`get_last_lin_tree_frame_i` counts the same frames as the lineage
    tree (`lineage_tree_annotated_frames`): frames without objects do not
    end the annotated frames, a reset frame does."""
    host = _Host()
    host.posData.allData_li[2]['acdc_df'] = _frame_df(host, 2).iloc[0:0]
    assert host.get_last_lin_tree_frame_i() == SIZE_T - 1

    host.resetLin_tree_future(from_frame_i=4)
    assert host.get_last_lin_tree_frame_i() == 3

    unannotated = _Host(with_lineage=False)
    unannotated.posData.allData_li[0]['acdc_df'] = (
        _frame_df(unannotated, 0).iloc[0:0]
    )
    assert unannotated.get_last_lin_tree_frame_i() == -1


def _store_tracker_output_like_worker(host, start_n):
    """What `trackingWorker.run` does with the output of a tracker that
    annotates the lineage tree (normal division tracker): store it into
    every re-tracked frame with `store_cca_df`."""
    posData = host.posData
    video = np.array([d['labels'] for d in posData.allData_li])[start_n-1:]
    tracker = NormalDivisionTracker()
    tracked_video = tracker.track(video)
    posData.trackedLostCentroidsPath = lambda: None
    posData.saveTrackedLostCentroids = lambda *args, **kwargs: None
    acdc_df = load.loadData.fromTrackerToAcdcDf(
        posData, tracker, tracked_video, start_frame_i=start_n-1
    )
    for rel_frame_i in range(len(tracked_video)):
        frame_i = rel_frame_i + start_n - 1
        cca_cols = acdc_df.columns.intersection(cca_df_colnames_with_tree)
        host.store_cca_df(
            frame_i=frame_i, cca_df=acdc_df.loc[frame_i][cca_cols],
            mainThread=False, autosave=False
        )


@pytest.mark.parametrize('with_cca', [True, False])
def test_repeat_tracking_video_warns_about_frame_rewritten_by_tracker(
        app, prompts, repeat_tracking, with_cca
    ):
    """Trackers that output annotations rewrite the first re-tracked frame
    too: it is warned about and reset, so their table can be stored (a
    kept cell cycle table made `store_cca_df` raise KeyError) and no
    manual lineage is replaced without a warning."""
    host = _Host(with_lineage=not with_cca, with_cca=with_cca)
    if not with_cca:
        # Lineage annotated up to the first re-tracked frame (index 2)
        host.resetLin_tree_future(from_frame_i=3)
    _spy_data_methods(host)
    prompts.answers[REPEAT_TRACKING_TITLE] = YES
    _go_to(host, 5)

    assert repeat_tracking(host, start_n=3)
    assert len(_repeat_tracking_prompts(prompts)) == 1
    host.removeDataFromFrame.assert_called_once_with(
        2, scope='ids', families=['cca'] if with_cca else ['lineage']
    )

    _store_tracker_output_like_worker(host, start_n=3)
    for frame_i in range(2, SIZE_T):
        assert has_lineage_tree_values(_frame_df(host, frame_i))


def test_store_data_keeps_bool_columns_bool_when_adding_IDs(app):
    # `store_data` reindexes with fill_value=0: without the cast, the yes/no
    # columns of a frame with a new object became object (True/False/0)
    host = _Host()
    for data_dict in host.posData.allData_li:
        data_dict['acdc_df']['timepoint_Bud'] = True
    _go_to(host, 3)
    posData = host.posData
    posData.lab[_BOX_5[0]:_BOX_5[1], _BOX_5[2]:_BOX_5[3]] = 9
    posData.rp = acdcRegionprops(posData.lab, precache_centroids=False)
    posData.IDs = posData.rp.IDs
    host.update_rp_metadata(draw=False)

    host.store_data(autosave=False)

    df = _frame_df(host, 3)
    for col in ('timepoint_Bud', 'is_history_known', 'is_cell_dead'):
        assert df[col].dtype == bool, col
        assert df.loc[9, col] == False, col
    assert df.loc[2, 'timepoint_Bud'] == True


def _add_derived_columns(host):
    """Measurements, measurements viewer columns and a custom annotation of
    the measurements viewer (integers 0/1) on every frame (visited tables
    and the table loaded from file)."""
    host.posData.chNames = ['GFP']

    def add(df):
        df['GFP_mean'] = 1.5
        df['area'] = 10
        df['timepoint_Bud'] = True
        df['phase'] = 'G1'
        df['phase_G1'] = True
        df['Flag'] = 1

    for data_dict in host.posData.allData_li:
        add(data_dict['acdc_df'])
    add(host.posData.acdc_df)


MEASUREMENT_COLS = ['GFP_mean', 'area', 'timepoint_Bud', 'phase', 'phase_G1']
DERIVED_COLS = [*MEASUREMENT_COLS, 'Flag']
BASIC_COLS = {
    'is_cell_dead', 'is_cell_excluded', 'x_centroid', 'y_centroid',
    'was_manually_edited'
}


def test_remove_keeps_only_basic_columns_from_the_edited_frame(app, prompts):
    host = _Host(with_lineage=False)
    _add_derived_columns(host)
    original = _visited_dfs(host)
    loaded = host.posData.acdc_df.copy()
    prompts.answers[EDIT_TITLE] = REMOVE
    _go_to(host, 3)

    assert _delete_ID(host, 2) is True

    (prompt,) = _edit_prompts(prompts)
    assert 'custom annotations' in prompt.txt
    assert 'measurements and data derived from them' in prompt.txt
    assert 'cell cycle' not in prompt.txt
    assert 'lineage' not in prompt.txt
    for frame_i in range(SIZE_T):
        df = _frame_df(host, frame_i)
        if frame_i < 3:
            pd.testing.assert_frame_equal(df, original[frame_i])
            continue
        assert set(df.columns) == BASIC_COLS, frame_i
    # Table loaded from file: rows and basic columns kept, removed columns
    # NaN from the edited frame on, earlier frames unchanged
    acdc_df = host.posData.acdc_df
    assert acdc_df.index.equals(loaded.index)
    assert acdc_df.loc[3:, DERIVED_COLS].isna().all(axis=None)
    basic_cols = sorted(BASIC_COLS)
    pd.testing.assert_frame_equal(acdc_df[basic_cols], loaded[basic_cols])
    pd.testing.assert_frame_equal(
        acdc_df.loc[:2].astype(object), loaded.loc[:2].astype(object)
    )
    assert host.posData.dataRemovedFromFrame == dict.fromkeys(
        table_utils.ACDC_DF_DATA_FAMILIES, 3
    )


@pytest.mark.parametrize('where', ['visited frame', 'loaded table'])
def test_data_only_in_later_frames_are_removed_once(app, prompts, where):
    """The reported bug: the edited frame had nothing to remove, a later
    frame had a time point (or a processed measurement only in the table
    loaded from file): no prompt, and a Remove did not reach every later
    frame, so every later edit asked again."""
    host = _Host(with_lineage=False)
    posData = host.posData
    posData.chNames = ['GFP']
    if where == 'visited frame':
        _frame_df(host, 5)['timepoint_Bud'] = [False, False, True, False]
        removed_col = 'timepoint_Bud'
    else:
        # Frame 5 never visited: its data are only in the loaded table
        posData.allData_li[5] = table_utils.get_empty_stored_data_dict()
        frames = posData.acdc_df.index.get_level_values(0)
        posData.acdc_df['GFP_ramp'] = np.where(frames == 5, 2.0, np.nan)
        removed_col = 'GFP_ramp'
    prompts.answers[EDIT_TITLE] = REMOVE
    _go_to(host, 3)
    assert host.dataFamiliesFromFrame(3) == ['measurements']
    assert host.dataFamiliesFromFrame(3, scope='annotations') == []

    _delete_ID(host, 2)

    assert len(_edit_prompts(prompts)) == 1
    assert 'from frame n. 4 on' in _edit_prompts(prompts)[0].txt
    if where == 'visited frame':
        assert removed_col not in _frame_df(host, 5).columns
    else:
        assert posData.acdc_df.loc[5, removed_col].isna().all()
    assert not host.hasDataFromFrame(3)

    # Later edits of the cleared frames: nothing to ask
    _go_to(host, 4)
    _delete_ID(host, 5)
    assert len(_edit_prompts(prompts)) == 1

    # An edit of the frame before: asked, removed from there
    _frame_df(host, 2)['GFP_mean'] = 1.5
    _go_to(host, 2)
    _delete_ID(host, 4)
    assert len(_edit_prompts(prompts)) == 2
    assert 'from frame n. 3 on' in _edit_prompts(prompts)[1].txt
    assert 'GFP_mean' not in _frame_df(host, 2).columns
    assert posData.dataRemovedFromFrame == dict.fromkeys(
        table_utils.ACDC_DF_DATA_FAMILIES, 2
    )


def test_shape_edit_removes_only_measurements(app, prompts):
    host = _Host(with_cca=True)
    _add_derived_columns(host)
    prompts.answers[EDIT_TITLE] = REMOVE
    _go_to(host, 3)
    assert host.dataFamiliesFromFrame(3) == [
        'cca', 'lineage', 'custom_annotations', 'measurements'
    ]
    assert host.dataFamiliesFromFrame(3, scope='shape') == ['measurements']

    host.warnEditingWithCca_df(
        'Edited mask with brush', scope='shape', update_images=False
    )

    (prompt,) = _edit_prompts(prompts)
    assert 'measurements' in prompt.txt
    assert 'cell cycle' not in prompt.txt and 'lineage' not in prompt.txt
    for frame_i in range(3, SIZE_T):
        df = _frame_df(host, frame_i)
        assert not set(MEASUREMENT_COLS) & set(df.columns), frame_i
        assert df['Flag'].eq(1).all()
        assert _has_cca(host, frame_i)
        assert has_lineage_tree_values(df)
    assert host.posData.cca_df is not None
    acdc_df = host.posData.acdc_df
    assert acdc_df.loc[3:, MEASUREMENT_COLS].isna().all(axis=None)
    assert acdc_df.loc[3:, 'Flag'].eq(1).all()
    assert acdc_df.loc[3:, 'generation_num_tree'].notna().all()
    # The autosave leaves out only the measurements of the saved table
    assert host.posData.dataRemovedFromFrame == {'measurements': 3}


def test_annotation_edit_removes_only_cell_cycle_and_lineage(app, prompts):
    host = _Host(with_cca=True)
    _add_derived_columns(host)
    prompts.answers[EDIT_TITLE] = REMOVE
    _go_to(host, 3)

    host.warnEditingWithCca_df(
        'Annotate ID as dead', scope='annotations', update_images=False
    )

    (prompt,) = _edit_prompts(prompts)
    assert 'cell cycle annotations' in prompt.txt
    assert 'lineage tree annotations' in prompt.txt
    assert 'measurements' not in prompt.txt
    for frame_i in range(3, SIZE_T):
        df = _frame_df(host, frame_i)
        assert not _has_cca(host, frame_i)
        assert lineage_tree_columns(df) == []
        assert set(DERIVED_COLS) <= set(df.columns)
    assert host.posData.cca_df is None
    acdc_df = host.posData.acdc_df
    assert acdc_df.loc[3:, 'generation_num_tree'].isna().all()
    assert acdc_df.loc[3:, 'GFP_mean'].eq(1.5).all()
    # The autosave keeps taking the saved measurements
    assert host.posData.dataRemovedFromFrame == {'cca': 3, 'lineage': 3}


def test_do_not_remove_is_remembered_for_later_frames(app, prompts):
    """Later frames: kept without asking and without reading them (the
    check runs on every edit); the kept cell cycle table of the current
    frame still follows the edit."""
    host = _Host(with_lineage=False, with_cca=True)
    _add_derived_columns(host)
    prompts.answers[EDIT_TITLE] = KEEP
    _go_to(host, 3)

    assert _delete_ID(host, 2) is True

    assert len(_edit_prompts(prompts)) == 1
    assert host.isDataKeptFromFrame(3, 'ids')
    assert host.isDataKeptFromFrame(5, 'shape')
    assert not host.isDataKeptFromFrame(2, 'ids')
    # Later frames, any scope: kept without asking
    host.dataFamiliesFromFrame = MagicMock(side_effect=AssertionError)
    host.hasDataFromFrame = MagicMock(side_effect=AssertionError)
    _go_to(host, 4)
    assert _delete_ID(host, 5) is True
    assert 5 not in host.posData.cca_df.index
    assert 5 not in _frame_df(host, 4).index
    assert host.warnEditingWithCca_df(
        'Delete ID', get_answer=True, update_images=False
    ) is False
    assert host.warnEditingWithCca_df(
        'Edited mask with brush', scope='shape', update_images=False
    ) is True
    assert len(_edit_prompts(prompts)) == 1
    assert set(DERIVED_COLS) <= set(_frame_df(host, 4).columns)
    # An earlier frame: asked again
    del host.dataFamiliesFromFrame, host.hasDataFromFrame
    _go_to(host, 2)
    _delete_ID(host, 4)
    assert len(_edit_prompts(prompts)) == 2


def test_kept_shape_edits_do_not_cover_id_edits(app, prompts):
    host = _Host(with_lineage=False)
    _add_derived_columns(host)
    prompts.answers[EDIT_TITLE] = KEEP
    _go_to(host, 4)
    host.warnEditingWithCca_df(
        'Edited mask with brush', scope='shape', update_images=False
    )
    assert host.isDataKeptFromFrame(5, 'shape')
    assert not host.isDataKeptFromFrame(5, 'ids')
    assert not host.isDataKeptFromFrame(5, 'annotations')

    host.warnEditingWithCca_df(
        'Edited mask with brush', scope='shape', update_images=False
    )
    assert len(_edit_prompts(prompts)) == 1
    prompts.answers[EDIT_TITLE] = REMOVE
    _go_to(host, 3)
    _delete_ID(host, 2)
    assert len(_edit_prompts(prompts)) == 2
    # The removal forgets the answers kept for its frames
    assert host.posData.dataKeptFromFrame == {}
    assert not host.isDataKeptFromFrame(5, 'shape')


def test_unvisited_frames_are_read_without_removed_data(app, prompts):
    host = _Host()
    _add_derived_columns(host)
    posData = host.posData
    loaded = posData.acdc_df
    loaded.loc[(5, 5), 'is_cell_dead'] = True
    loaded.loc[(5, 3), 'is_cell_excluded'] = True
    loaded.loc[(4, 2), 'was_manually_edited'] = 1
    # Frames 1, 4 and 5 never visited
    for frame_i in (1, 4, 5):
        posData.allData_li[frame_i] = table_utils.get_empty_stored_data_dict()
    prompts.answers[EDIT_TITLE] = REMOVE
    _go_to(host, 3)

    _delete_ID(host, 2)

    # Basic columns and rows of the loaded table kept (no truncation)
    assert posData.acdc_df.loc[(5, 5), 'is_cell_dead']
    for frame_i in (4, 5):
        posData.frame_i = frame_i
        host._get_data_unvisited(posData, lin_tree_init=False)
        df = _frame_df(host, frame_i)
        assert set(df.columns) == BASIC_COLS, frame_i
    assert posData.ripIDs >= {5}
    assert posData.binnedIDs >= {3}
    posData.frame_i = 4
    host._get_data_unvisited(posData, lin_tree_init=False)
    assert [ID for _, _, ID in posData.editID_info] == [2]

    # Earlier frames keep their data and their bool flags (blanking the
    # loaded table made the whole column object)
    posData.frame_i = 1
    host._get_data_unvisited(posData, lin_tree_init=False)
    df = _frame_df(host, 1)
    assert set(DERIVED_COLS) <= set(df.columns)
    assert has_lineage_tree_values(df)
    for col in ('timepoint_Bud', 'phase_G1', 'is_history_known'):
        assert df[col].dtype == bool, col


CUSTOM_ANNOT_STORES = ('aliased', 'copied', 'session')


def _host_with_custom_annotation(store='aliased'):
    """Main GUI custom annotation 'Bud' on object 2 of every frame.

    Its annotated IDs are in `customAnnotDict` (read by every redraw,
    `doCustomAnnotation`) and, depending on `store`:

    * 'aliased': the same dicts in `posData.customAnnotIDs`, as for
      annotations loaded with the position (`addCustomAnnotationSavedPos`).
    * 'copied': copies in `posData.customAnnotIDs`.
    * 'session': not in `posData.customAnnotIDs` (made in this session).
    """
    host = _Host(with_lineage=False)
    posData = host.posData
    posData.getCustomAnnotColumnNames = lambda: ['Bud']
    annotatedIDs = defaultdict(list)
    for frame_i, data_dict in enumerate(posData.allData_li):
        df = data_dict['acdc_df']
        df['Bud'] = (df.index == 2).astype(int)
        annotatedIDs[frame_i].append(2)
    frames = posData.acdc_df.index.get_level_values(0)
    IDs = posData.acdc_df.index.get_level_values(1)
    posData.acdc_df['Bud'] = (IDs == 2).astype(int)
    if store == 'aliased':
        posData.customAnnotIDs = {'Bud': annotatedIDs}
    elif store == 'copied':
        posData.customAnnotIDs = {'Bud': defaultdict(list, {
            frame_i: list(IDs) for frame_i, IDs in annotatedIDs.items()
        })}
    else:
        posData.customAnnotIDs = {}
    button = MagicMock(name='customAnnotButton')
    button.isChecked.return_value = False
    host.customAnnotDict = {
        button: {
            'annotatedIDs': [annotatedIDs],
            'state': {'name': 'Bud'},
            'scatterPlotItem': MagicMock(name='scatterPlotItem'),
        }
    }
    # Stubs of `doCustomAnnotation`
    host.customAnnotIsVisibleMode = lambda: True
    host.switchPlaneCombobox = SimpleNamespace(depthAxes=lambda: 'z')
    host.customAnnotButtonsToDraw = lambda: [button]
    host.isObjInCurrSlice = lambda bbox: True
    host.getObjCentroid = lambda centroid: centroid
    return host, button, annotatedIDs, frames


@pytest.mark.parametrize('store', CUSTOM_ANNOT_STORES)
def test_remove_clears_custom_annotations_of_later_frames(
        app, prompts, store
    ):
    host, button, annotatedIDs, frames = _host_with_custom_annotation(store)
    posData = host.posData
    prompts.answers[EDIT_TITLE] = REMOVE
    _go_to(host, 3)

    _delete_ID(host, 3)

    assert 'custom annotations' in _edit_prompts(prompts)[0].txt
    # Both stores of the annotated IDs lose the cleared frames
    assert sorted(annotatedIDs) == [0, 1, 2]
    assert ('Bud' in posData.customAnnotIDs) is (store != 'session')
    for frames_IDs in posData.customAnnotIDs.values():
        assert sorted(frames_IDs) == [0, 1, 2]
    for frame_i in range(3, SIZE_T):
        df = _frame_df(host, frame_i)
        # Kept as a column of 0s (the main GUI expects it)
        assert df['Bud'].dtype.kind == 'i' and df['Bud'].eq(0).all()
    assert posData.acdc_df.loc[3:, 'Bud'].eq(0).all()
    assert posData.acdc_df.loc[:2, 'Bud'].sum() == 3

    # A redraw does not annotate the objects again
    for frame_i in range(3, SIZE_T):
        _go_to(host, frame_i)
        G.doCustomAnnotation(host, 0)
        assert _frame_df(host, frame_i)['Bud'].eq(0).all()
    assert not host.hasDataFromFrame(3)
    # A later edit of the cleared frames: nothing to ask
    _delete_ID(host, 4)
    assert len(_edit_prompts(prompts)) == 1

    # Initializing the column (new button, load) tolerates NaN, e.g. of a
    # column created by `doCustomAnnotation` on a frame without it
    _frame_df(host, 4)['Bud'] = [np.nan, 1.0, np.nan, np.nan]
    posData.acdc_df['Bud'] = posData.acdc_df['Bud'].where(frames != 5)
    G.initCustomAnnotColumn(host, button, 'Bud')
    assert _frame_df(host, 4)['Bud'].tolist() == [0, 1, 0, 0]
    assert posData.acdc_df['Bud'].dtype.kind == 'i'


def test_remove_clears_cell_cycle_state_of_later_frames(app, prompts):
    host = _Host(with_lineage=False, with_cca=True)
    posData = host.posData
    posData.UndoRedoStates = [
        [{'labels': None, 'cca_df': 'cca'}] for _ in range(SIZE_T)
    ]
    posData.UndoRedoCcaStates = [
        [{'id': 0, 'cca_df': 'cca'}] for _ in range(SIZE_T)
    ]
    for frame_i, data_dict in enumerate(posData.allData_li):
        cca_df = _frame_df(host, frame_i)[cca_df_colnames].copy()
        data_dict['moth_bud_pairs_cca'] = cca_df
        data_dict['cca_df'] = cca_df
    prompts.answers[EDIT_TITLE] = REMOVE
    _go_to(host, 3)

    _delete_ID(host, 2)

    assert posData.cca_df is None
    assert host.last_cca_frame_i == 2
    # Storing the frame does not join the cell cycle table back
    host.store_data(autosave=False)
    assert not _has_cca(host, 3)
    for frame_i in range(SIZE_T):
        data_dict = posData.allData_li[frame_i]
        removed = frame_i >= 3
        assert ('moth_bud_pairs_cca' in data_dict) is not removed, frame_i
        assert ('cca_df' in data_dict) is not removed, frame_i
        # Undo restores the masks of these frames, not the annotations
        state_cca = posData.UndoRedoStates[frame_i][0]['cca_df']
        assert (state_cca is None) is removed, frame_i
        assert (posData.UndoRedoCcaStates[frame_i] == []) is removed, frame_i
        assert _has_cca(host, frame_i) is not removed, frame_i


@pytest.mark.parametrize('with_cca', [False, True])
def test_removed_data_stay_removed_after_save_and_reload(
        app, prompts, monkeypatch, tmp_path, with_cca
    ):
    """Saved and loaded again (`load._load_acdc_df_file` fills NaN with 0
    when the table has cell cycle columns): nothing counts as data from
    the edited frame on, also with an object added after the removal
    (`store_data` fills its row with 0)."""
    monkeypatch.setattr(load, 'printl', MagicMock())
    host = _Host(with_cca=with_cca)
    _add_derived_columns(host)
    posData = host.posData
    prompts.answers[EDIT_TITLE] = REMOVE
    _go_to(host, 3)
    _delete_ID(host, 2)
    _go_to(host, 4)
    posData.lab[_BOX_5[0]:_BOX_5[1], _BOX_5[2]:_BOX_5[3]] = 9
    posData.rp = acdcRegionprops(posData.lab, precache_centroids=False)
    posData.IDs = posData.rp.IDs
    host.update_rp_metadata(draw=False)
    host.store_data(autosave=False)
    assert set(_frame_df(host, 4).columns) == BASIC_COLS
    assert posData.dataRemovedFromFrame['measurements'] == 3

    all_frames_acdc_df = _concat_frames(host)
    posData.acdc_output_csv_path = str(tmp_path / 'acdc_output.csv')
    posData.getCustomAnnotColumnNames = lambda: None
    cli.ComputeMeasurementsKernel._save_acdc_df(
        SimpleNamespace(log=MagicMock()), all_frames_acdc_df, posData, None
    )
    # The saved table holds no removed data: the autosave may use it again
    assert posData.dataRemovedFromFrame == {}

    reloaded = load._load_acdc_df_file(posData.acdc_output_csv_path)
    assert ('cell_cycle_stage' in reloaded.columns) is with_cca
    for frame_i in range(SIZE_T):
        families = table_utils.acdc_df_data_families(
            reloaded.loc[frame_i], channels=['GFP']
        )
        if frame_i < 3:
            assert 'measurements' in families, frame_i
            assert 'lineage' in families, frame_i
        else:
            assert families == [], frame_i


def _concat_frames(host, time_keys=False):
    dfs = [_frame_df(host, i) for i in range(SIZE_T)]
    if not time_keys:
        return pd.concat(dfs, keys=range(SIZE_T), names=['frame_i'])
    return pd.concat(
        dfs, keys=[(i, float(i)) for i in range(SIZE_T)],
        names=['frame_i', 'time_seconds', 'Cell_ID']
    )


def test_failed_save_keeps_the_removed_data_out_of_the_autosave(
        app, prompts, monkeypatch, tmp_path
    ):
    """The save of a table open in Excel fails (`load.save_acdc_df_file`
    raises): the file still holds the removed data, so the autosave must
    keep leaving them out (the marker was cleared and 'Recover unsaved
    data' restored them). The GUI's "close the file" retry writes it."""
    monkeypatch.setattr(load, 'printl', MagicMock())
    host = _Host(with_lineage=False)
    _add_derived_columns(host)
    posData = host.posData
    posData.acdc_output_csv_path = str(tmp_path / 'acdc_output.csv')
    posData.acdc_df.to_csv(posData.acdc_output_csv_path)
    (tmp_path / 'recovery').mkdir()
    posData.recoveryFolderpath = lambda: str(tmp_path / 'recovery')
    prompts.answers[EDIT_TITLE] = REMOVE
    _go_to(host, 0)
    _delete_ID(host, 2)
    removed = dict.fromkeys(table_utils.ACDC_DF_DATA_FAMILIES, 0)
    assert posData.dataRemovedFromFrame == removed

    replace = load.os.replace

    def locked_replace(src, dst, *args, **kwargs):
        if str(dst) == posData.acdc_output_csv_path:
            raise PermissionError('The file is open in another app')
        return replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(load.os, 'replace', locked_replace)
    all_frames_acdc_df = _concat_frames(host)
    kernel = SimpleNamespace(log=MagicMock())
    with pytest.raises(PermissionError):
        cli.ComputeMeasurementsKernel._save_acdc_df(
            kernel, all_frames_acdc_df, posData, None
        )
    assert posData.dataRemovedFromFrame == removed
    # The file still has the removed data, the recovery table does not
    saved = pd.read_csv(posData.acdc_output_csv_path)
    assert saved[DERIVED_COLS].notna().all(axis=None)
    recovered = _autosave(posData, _concat_frames(host, time_keys=True))
    assert recovered[DERIVED_COLS].isna().all(axis=None)

    def retry_after_closing(df, csv_path, custom_annot_columns):
        monkeypatch.setattr(load.os, 'replace', replace)
        load.save_acdc_df_file(
            df, csv_path, custom_annot_columns=custom_annot_columns
        )

    saveDataWorker = SimpleNamespace(
        progress=SimpleNamespace(emit=MagicMock()),
        emitSigPermissionErrorAndSave=retry_after_closing
    )
    cli.ComputeMeasurementsKernel._save_acdc_df(
        kernel, all_frames_acdc_df, posData, None,
        saveDataWorker=saveDataWorker
    )
    assert posData.dataRemovedFromFrame == {}



def test_removing_later_frames_keeps_the_cell_cycle_flags_of_kept_frames(
        app, prompts
    ):
    """Repeat tracking from a later frame removes the cell cycle
    annotations from there (`removeDataFromFrame(4)` on frame 1): the
    "disappears before division" flags of the kept frames stay as they
    were on every frame of the cell cycle (those of the current frame were
    reset alone)."""
    host = _Host(with_lineage=False, with_cca=True)
    mother, bud = 2, 1
    for frame_i in (0, 1):
        # Bud 1 disappeared before division at frame 2 (a kept frame)
        df = _frame_df(host, frame_i)
        df.loc[mother, 'cell_cycle_stage'] = 'S'
        df.loc[mother, 'relative_ID'] = bud
        df.loc[mother, 'daughter_disappears_before_division'] = 1
        df.loc[bud, 'cell_cycle_stage'] = 'S'
        df.loc[bud, 'relationship'] = 'bud'
        df.loc[bud, 'relative_ID'] = mother
        df.loc[bud, 'generation_num'] = 0
        df.loc[bud, 'disappears_before_division'] = 1
    _go_to(host, 1)

    host.removeDataFromFrame(4, scope='ids')

    for frame_i in (0, 1):
        df = _frame_df(host, frame_i)
        assert df.at[mother, 'daughter_disappears_before_division'] == 1
        assert df.at[bud, 'disappears_before_division'] == 1
    assert _has_cca(host, 3) and not _has_cca(host, 4)


@pytest.mark.parametrize('update_images', [True, False])
def test_cancel_keeps_the_edit_and_shows_it(app, prompts, update_images):
    """Cancel leaves the edit applied and the data untouched: the edit is
    drawn (as when there is nothing to ask) unless the caller redraws."""
    host = _Host()
    original = _visited_dfs(host)
    prompts.answers[EDIT_TITLE] = None
    _go_to(host, 3)

    out = host.warnEditingWithCca_df(
        'Edited mask with brush', update_images=update_images,
        get_cancelled=True
    )

    assert out == 'cancelled'
    assert host.calls.count('updateAllImages') == int(update_images)
    for frame_i in range(SIZE_T):
        pd.testing.assert_frame_equal(
            _frame_df(host, frame_i), original[frame_i]
        )
    assert host.warnEditingWithCca_df(
        'Edited mask with brush', update_images=False
    ) is False


def _undo_future_frames_host():
    """Host for "Apply and re-initialize the future frames" of the dialog
    about future frames (`propagateChange`): the edit first calls
    `storeUndoRedoStates(UndoFutFrames=True)`, which re-initializes the
    last validated frame to the current one (`reInitLastSegmFrame`)."""
    host = _Host()
    _add_derived_columns(host)
    posData = host.posData
    posData.tracked_lost_centroids = {i: set() for i in range(SIZE_T)}
    posData.acdcTracker2stepsAnnotInfo = {}
    posData.UndoRedoStates = [[] for _ in range(SIZE_T)]
    host.removeAlldelROIsCurrentFrame = lambda *args, **kwargs: None
    host.warnReinitLastSegmFrame = lambda *args, **kwargs: False
    host.addCurrentState = lambda *args, **kwargs: None
    host.undoAction = MagicMock()
    host.reInitLastSegmFrame = types.MethodType(G.reInitLastSegmFrame, host)
    return host


@pytest.mark.parametrize('edit', ['Delete ID', 'Edit ID'])
@pytest.mark.parametrize('answer', [REMOVE, KEEP])
def test_reinitialized_future_frames_keep_the_edited_frame_data(
        app, prompts, edit, answer
    ):
    """The re-initialization of the future frames starts at the edited
    frame: its data were dropped before the prompt (Delete ID: no prompt,
    Edit ID: "Do not remove" kept only the basic columns)."""
    host = _undo_future_frames_host()
    posData = host.posData
    prompts.answers[EDIT_TITLE] = answer
    _go_to(host, 3)
    data_dict = posData.allData_li[3]

    G.storeUndoRedoStates(host, True)

    # The later frames are re-initialized, the edited frame is not
    assert posData.allData_li[3] is data_dict
    assert all(posData.allData_li[i]['labels'] is None for i in (4, 5))
    assert posData.last_tracked_i == 3
    assert list(posData.acdc_df.index.unique('frame_i')) == [0, 1, 2, 3]
    if edit == 'Delete ID':
        _delete_ID(host, 2)
    else:
        posData.lab[posData.lab == 2] = 7
        posData.rp = acdcRegionprops(posData.lab, precache_centroids=False)
        posData.IDs = posData.rp.IDs
        host.update_rp_metadata(draw=False)
        host.warnEditingWithCca_df(edit, update_images=False)
        host.store_data(autosave=False)

    (prompt,) = _edit_prompts(prompts)
    assert 'lineage tree annotations' in prompt.txt
    assert 'measurements and data derived from them' in prompt.txt
    df = _frame_df(host, 3)
    assert 2 not in df.index
    if answer == KEEP:
        assert set(DERIVED_COLS) <= set(df.columns)
        assert has_lineage_tree_values(df)
    else:
        assert set(df.columns) == BASIC_COLS
        assert posData.acdc_df.loc[3, 'GFP_mean'].isna().all()


def test_save_keeps_the_column_order_of_the_loaded_table(
        app, monkeypatch, tmp_path
    ):
    """Frames read from the loaded table drop the columns that are all NaN
    in them (`table_utils.clean_loaded_frame_acdc_df`): concatenated, such
    a column moved to the end of the saved table."""
    monkeypatch.setattr(load, 'printl', MagicMock())
    host = _Host(with_lineage=False)
    _add_derived_columns(host)
    posData = host.posData
    posData.allData_li[0]['acdc_df'] = (
        _frame_df(host, 0).drop(columns='area')
    )
    posData.acdc_output_csv_path = str(tmp_path / 'acdc_output.csv')
    posData.acdc_df.to_csv(posData.acdc_output_csv_path)
    posData.additionalMetadataValues = lambda: {}
    posData.getCustomAnnotColumnNames = lambda: None
    kernel = object.__new__(cli.ComputeMeasurementsKernel)
    kernel.log = lambda *args, **kwargs: None
    kernel.save_object_counts_table = False
    checked_cols = [*DERIVED_COLS, 'area']
    loaded_order = [
        col for col in posData.acdc_df.columns if col in checked_cols
    ]
    assert loaded_order.index('area') < loaded_order.index('Flag')

    kernel._concat_and_save_acdc_df(
        [_frame_df(host, i) for i in range(SIZE_T)],
        [(i, float(i)) for i in range(SIZE_T)], posData, False
    )

    saved_cols = pd.read_csv(posData.acdc_output_csv_path).columns
    assert [col for col in saved_cols if col in checked_cols] == loaded_order


def test_moth_bud_pairs_of_later_frames_count_as_cell_cycle_data(
        app, prompts
    ):
    """Single mother-bud pair annotations of a frame not annotated in the
    cell cycle mode yet (`moth_bud_pairs_cca`) are cell cycle data."""
    host = _Host(with_lineage=False)
    posData = host.posData
    posData.allData_li[5]['moth_bud_pairs_cca'] = (
        table_utils.getBaseCca_df([3, 4])
    )
    prompts.answers[EDIT_TITLE] = REMOVE
    _go_to(host, 3)
    assert host.dataFamiliesFromFrame(3) == ['cca']
    assert host.dataFamiliesFromFrame(3, scope='shape') == []

    _delete_ID(host, 2)

    assert 'cell cycle annotations' in _edit_prompts(prompts)[0].txt
    assert 'moth_bud_pairs_cca' not in posData.allData_li[5]
    _go_to(host, 4)
    _delete_ID(host, 5)
    assert len(_edit_prompts(prompts)) == 1


def test_custom_annotation_IDs_of_later_frames_count_as_data(app, prompts):
    """Objects annotated with a custom annotation in a later frame whose
    table does not have the column yet (`customAnnotDict` only)."""
    host = _Host(with_lineage=False)
    annotatedIDs = defaultdict(list)
    annotatedIDs[5].append(2)
    annotatedIDs[1].append(2)
    host.customAnnotDict = {
        MagicMock(name='customAnnotButton'): {'annotatedIDs': [annotatedIDs]}
    }
    prompts.answers[EDIT_TITLE] = REMOVE
    _go_to(host, 3)
    assert host.dataFamiliesFromFrame(3) == ['custom_annotations']
    assert host.dataFamiliesFromFrame(3, scope='annotations') == []

    _delete_ID(host, 2)

    assert 'custom annotations' in _edit_prompts(prompts)[0].txt
    assert sorted(annotatedIDs) == [1]
    _go_to(host, 4)
    _delete_ID(host, 5)
    assert len(_edit_prompts(prompts)) == 1


def test_cell_cycle_table_of_the_current_frame_counts_as_data(app, prompts):
    """The cell cycle table of the current frame (`posData.cca_df`, not
    stored in the frame's table yet) counts for edits of the current or
    an earlier frame, not of later frames."""
    host = _Host(with_lineage=False)
    posData = host.posData
    prompts.answers[EDIT_TITLE] = REMOVE
    _go_to(host, 3)
    posData.cca_df = table_utils.getBaseCca_df(posData.IDs)
    assert not _has_cca(host, 3)
    assert host.dataFamiliesFromFrame(3) == ['cca']
    assert host.dataFamiliesFromFrame(2) == ['cca']
    assert host.dataFamiliesFromFrame(4) == []

    host.warnEditingWithCca_df('Delete ID', update_images=False)

    assert 'cell cycle annotations' in _edit_prompts(prompts)[0].txt
    assert posData.cca_df is None
    host.warnEditingWithCca_df('Delete ID', update_images=False)
    host.store_data(autosave=False)
    assert not _has_cca(host, 3)
    assert len(_edit_prompts(prompts)) == 1


@pytest.mark.parametrize(
    'edit', ['Add new ID with magic-wand', 'Add new IDs with magic labeller']
)
def test_objects_added_in_snapshots_get_a_cell_cycle_row(app, edit):
    """In snapshots an added object gets a base cell cycle row, also after
    storing and reloading the frame: clicking it to assign a bud raised
    KeyError (#1244). The magic wand calls `fixCcaDfAfterEdit`, the magic
    labeller only `warnEditingWithCca_df`."""
    host = _Host(with_lineage=False, with_cca=True)
    host.isSnapshot = True
    _go_to(host, 0)
    posData = host.posData
    posData.lab[_BOX_5[0]:_BOX_5[1], _BOX_5[2]:_BOX_5[3]] = 5
    posData.rp = acdcRegionprops(posData.lab, precache_centroids=False)
    posData.IDs = posData.rp.IDs
    host.update_rp_metadata(draw=False)

    if edit == 'Add new ID with magic-wand':
        host.fixCcaDfAfterEdit(edit)
    else:
        host.warnEditingWithCca_df(edit, from_frame_i=0, update_images=False)
        host.store_data(autosave=False)

    assert posData.cca_df.at[5, 'cell_cycle_stage'] == 'G1'
    host.get_cca_df()
    assert sorted(posData.cca_df.index) == [1, 2, 5]


def test_snapshot_objects_without_saved_cell_cycle_values_get_a_row(app):
    """Loading a snapshot gives a base cell cycle row to objects whose
    saved row has no cell cycle values (NaN, ID 2) or that have no saved row
    (segmentation changed after saving, ID 5): clicking them raised
    KeyError (#1244)."""
    host = _Host(with_lineage=False, with_cca=True)
    host.isSnapshot = True
    posData = host.posData
    posData.allData_li[0] = table_utils.get_empty_stored_data_dict()
    posData.segm_data[0][_BOX_5[0]:_BOX_5[1], _BOX_5[2]:_BOX_5[3]] = 5
    posData.acdc_df.loc[(0, 1), 'generation_num'] = 3
    posData.acdc_df.loc[(0, 2), 'cell_cycle_stage'] = np.nan

    host._get_data_unvisited(posData, lin_tree_init=False)

    cca_df = posData.cca_df
    assert sorted(cca_df.index) == [1, 2, 5]
    assert cca_df.at[1, 'generation_num'] == 3
    for ID in (2, 5):
        assert cca_df.at[ID, 'cell_cycle_stage'] == 'G1'
        assert cca_df.at[ID, 'relative_ID'] == -1
