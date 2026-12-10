"""Cell cycle annotation of the main GUI ("Cell cycle analysis" mode) on a
stub host running the real `guiWin` methods: the "Annotate one mother-bud
pair at the time" tool (`guiWin.annotateSingleMotherBudPair_cb`, rows of
the pair recorded per frame in `moth_bud_pairs_cca`), the normal annotation
of the next frames that uses those rows (`guiWin.autoCca_df`,
`guiWin.addCcaInfoFromSingleMotherBudPairs`) and saving them
(`table_utils.add_moth_bud_pairs_cca`).

User report: after using the tool, the integrity checker warned "At frame
n. 133 the number of buds and number of mother cells in S phase are
different!". The rows recorded by the tool were pasted back over cells
that had changed since (e.g. the mother set back to G1 after it budded
again), so every frame stored for the checker (`cca_df_checker`) is
checked here with `core.lineage.CcaIntegrityChecker`.

Synthetic position, 10 frames: mother 1 with bud 2 (emerged at frame 1),
cells 3 and 6 in G1, new cell 5 next to cell 1 from frame 6 (its next
bud). Widgets are stubs, the bud assignment cost is the centroid distance.
"""
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from qtpy.QtWidgets import QApplication

from cellacdc import cca_df_colnames
from cellacdc.core import lineage as core_lineage
from cellacdc.gui.main_window import cca_annotation as gui_cca_annotation
from cellacdc.gui.main_window import cca_data as gui_cca_data  # noqa: F401
from cellacdc.gui.main_window import window as gui_window
from cellacdc.myutils import table_utils
from cellacdc.regionprops import acdcRegionprops
from cellacdc.shared.workers import saving as workers_saving

pytestmark = pytest.mark.gui

G = gui_window.guiWin
SHAPE = (40, 60)
SIZE_T = 10
M, B, C, N, X = 1, 2, 3, 5, 6
BOXES = {
    M: (0, 10, 0, 10),
    B: (0, 10, 10, 16),
    C: (30, 40, 50, 60),
    N: (10, 14, 0, 6),  # next bud of M
    X: (30, 40, 0, 10),
}
BUD_EMERGED_FRAME = 1
NEW_BUD_FRAME = 6


def _frame_IDs(frame_i):
    IDs = [M, C, X]
    if frame_i >= BUD_EMERGED_FRAME:
        IDs.append(B)
    if frame_i >= NEW_BUD_FRAME:
        IDs.append(N)
    return sorted(IDs)


def _lab(IDs):
    lab = np.zeros(SHAPE, np.uint32)
    for ID in IDs:
        r0, r1, c0, c1 = BOXES[ID]
        lab[r0:r1, c0:c1] = ID
    return lab


class _Button:
    def __init__(self):
        self.checked = False
        self.tip = 'Last annotated frame n. = n.a.'
        self.action = MagicMock()

    def isChecked(self):
        return self.checked

    def setChecked(self, checked):
        self.checked = checked

    def toolTip(self):
        return self.tip

    def setToolTip(self, tip):
        self.tip = tip

    def setStyleSheet(self, *args):
        pass

    def setEnabled(self, *args):
        pass

    def setDisabled(self, *args):
        pass


class _Mode:
    def currentText(self):
        return 'Cell cycle analysis'

    def setDisabled(self, *args):
        pass


class _Bar:
    def __init__(self):
        self.max = 1

    def setMaximum(self, value):
        self.max = value

    def maximum(self):
        return self.max


REAL_METHODS = (
    'autoCca_df', 'getSingleMotherBudPairCca_df', 'isSingleMotherBudPairFrame',
    'storeSingleMotherBudPairData', 'addCcaInfoFromSingleMotherBudPairs',
    'getLastSingleMotherBudPairFrame', 'dropSingleMotherBudPairIDs',
    'updateSingleMotherBudPairLastAnnotatedFrame',
    'annotateSingleMotherBudPair_cb', 'getHoveredMotherBudIDs',
    'annotateSingleMotherBudPairRestoreLastCcaFrame',
    'resetSingleMotherBudPairsCcaInfo',
    'isLastVisitedAgainCca', 'updateLostNewCurrentIDs',
    'checkCcaPastFramesNewIDs', 'checkScellsGone',
    'annotateDisappearedBeforeDivision',
    'annotateDivisionCurrentFrameRelativeIDgone',
    'get_last_cca_frame_i',
    'store_cca_df', 'store_cca_df_checker', 'get_cca_df', 'resetCcaFuture',
    'removeCcaAnnotationsCurrentFrame', 'resetWillDivideInfo',
    'getConcatCcaDf', 'storeFromConcatCcaDf', 'ccaCheckerStopChecking',
    'setNavigateScrollBarMaximum', 'updateLastVisitedFrame',
    'annotateDivision', 'annotateWillDivide', '_getSMBPCcaDfWillDivide',
    '_getCcaDfWillDivide', 'annotateDivisionMotherButPairCca',
    'undoDivisionAnnotation', 'checkDivisionCanBeUndone',
    'update_rp_metadata', '_get_editID_info', 'checkMothEligibility',
    'checkChangeMotherBudEligible', '_checkBudFutureNoDivision',
    'getStatus_RelID_BeforeEmergence', 'checkMothersExcludedOrDead',
    'annotateIsHistoryKnown', 'setHistoryKnowledge', 'getStatusKnownHistoryBud',
    # Decorated with `exception_handler`: unwrapped so that errors surface
    'store_data', 'manualCellCycleAnnotation', 'annotateBudToDifferentMother',
    'attempt_auto_cca',
)


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _no_timers(monkeypatch):
    # Deactivating the tool calls `QTimer.singleShot(200, self.autoRange)`
    monkeypatch.setattr(
        gui_cca_annotation, 'QTimer', SimpleNamespace(
            singleShot=lambda *args, **kwargs: None
        )
    )


class _Host:
    """Main-GUI host running the real `guiWin` methods of `REAL_METHODS`
    on a synthetic position, every frame checked in "Segmentation and
    Tracking" mode."""

    def __init__(self, frame_IDs=_frame_IDs):
        posData = SimpleNamespace()
        posData.allData_li = []
        for frame_i in range(SIZE_T):
            data_dict = table_utils.get_empty_stored_data_dict()
            lab = _lab(frame_IDs(frame_i))
            data_dict['labels'] = lab
            data_dict['regionprops'] = acdcRegionprops(
                lab, precache_centroids=False
            )
            data_dict['acdc_df'] = pd.DataFrame({
                'Cell_ID': data_dict['regionprops'].IDs,
                'is_cell_dead': False,
                'is_cell_excluded': False,
                'x_centroid': 0,
                'y_centroid': 0,
                'was_manually_edited': 0,
            }).set_index('Cell_ID')
            posData.allData_li.append(data_dict)
        posData.acdc_df = None
        posData.segm_data = np.array([d['labels'] for d in posData.allData_li])
        posData.frame_i = 0
        posData.SizeT = SIZE_T
        posData.SizeZ = 1
        posData.last_tracked_i = SIZE_T - 1
        posData.cca_df = None
        posData.binnedIDs = set()
        posData.ripIDs = set()
        posData.editID_info = []
        posData.manualBackgroundLab = None
        posData.new_IDs = []
        posData.lost_IDs = []
        posData.UndoRedoCcaStates = [[] for _ in range(SIZE_T)]
        posData.ccaStatus_whenEmerged = {}
        self.data = [posData]
        self.pos_i = 0
        self.isSnapshot = False
        self.isSegm3D = False
        self.modeComboBox = _Mode()
        self.manualAnnotPastButton = _Button()
        self.annotateSingleMotherBudPairButton = _Button()
        self.annotateSingleMothBudPairState = {}
        self.ccaTableWin = None
        self.ccaCheckerRunning = True
        self.ccaIntegrityCheckerWorker = MagicMock(isChecking=False)
        self.cca_df_colnames = cca_df_colnames
        self._acdcRegionProps = acdcRegionprops
        self.navigateScrollBar = _Bar()
        self.navSpinBox = _Bar()
        self.last_cca_frame_i = 0
        self.logger = logging.getLogger('test_cell_cycle_annotation')
        self.hoveredID = M
        for name in (
                'lastTrackedFrameLabel', 'titleLabel', 'undoAction', 'ax1',
                'warnLostCellsAction', 'annotLostObjsToggle',
                'assignBudMothButton', 'ccaToolBar',
                'ax1_newMothBudLinesItem', 'ax1_oldMothBudLinesItem',
                'ax2_newMothBudLinesItem', 'ax2_oldMothBudLinesItem',
            ):
            setattr(self, name, MagicMock())
        self.titleColor = 'w'
        self.UndoCcaCount = 0

    @property
    def posData(self):
        return self.data[0]

    # Navigation as `next_frame` / `prev_frame` (cell cycle parts only)
    def get_data(self, *args, **kwargs):
        posData = self.posData
        data_dict = posData.allData_li[posData.frame_i]
        posData.lab = data_dict['labels'].copy()
        posData.rp = data_dict['regionprops']
        posData.IDs = posData.rp.IDs
        self.update_rp_metadata(draw=False)
        self.get_cca_df()
        return True, False

    def next_frame(self):
        posData = self.posData
        self.store_data(autosave=False)
        posData.frame_i += 1
        self.get_data()
        notEnoughG1Cells, proceed = self.attempt_auto_cca()
        assert proceed and not notEnoughG1Cells
        self.updateLastVisitedFrame(last_visited_frame_i=posData.frame_i-1)
        self.setNavigateScrollBarMaximum()

    def prev_frame(self):
        posData = self.posData
        self.store_data(autosave=False)
        posData.frame_i -= 1
        self.get_data()

    def go_forward_to(self, frame_i):
        while self.posData.frame_i < frame_i:
            self.next_frame()

    def set_tool_checked(self, checked):
        # The button emits `toggled` after changing its state
        self.annotateSingleMotherBudPairButton.setChecked(checked)
        self.annotateSingleMotherBudPair_cb(checked)

    # Widget stubs
    def getLastHoveredID(self):
        return self.hoveredID

    def getPrevFrameIDs(self):
        posData = self.posData
        return list(posData.allData_li[posData.frame_i-1]['regionprops'].IDs)

    def getTrackedLostIDs(self, *args, **kwargs):
        return set()

    def get_2Dlab(self, lab, *args, **kwargs):
        return lab

    def getObjContours(self, *args, **kwargs):
        return np.zeros((1, 2))

    def _getCcaCostMatrix(self, numCellsG1, numNewCells, IDsCellsG1, conts):
        posData = self.posData
        centroids = {obj.label: np.array(obj.centroid) for obj in posData.rp}
        cost = np.zeros((numCellsG1, numNewCells))
        for i, mothID in enumerate(IDsCellsG1):
            for j, budID in enumerate(posData.new_IDs):
                cost[i, j] = np.linalg.norm(
                    centroids[mothID] - centroids[budID]
                )
        return cost

    def _noop(self, *args, **kwargs):
        pass

    pointsLayerDataToDf = enqAutosave = enqCcaIntegrityChecker = _noop
    storeUndoRedoCca = drawAllMothBudLines = setAllTextAnnotations = _noop
    updateAllImages = updateScrollbars = stopBlinkingPairItem = _noop
    setEnabledCcaToolbar = highlightManualAnnotMode = autoRange = _noop
    highlightNewIDs_ccaFailed = clearLostObjContoursItems = _noop

    def getZoomIDs(self):
        return None

    def warnScellsGone(self, *args, **kwargs):
        # "Automatically annotate as divided"
        return True


for _name in REAL_METHODS:
    _method = getattr(G, _name)
    setattr(_Host, _name, getattr(_method, '__wrapped__', _method))


def _annotate_first_frames(host, last_frame_i):
    """Frames 0 to `last_frame_i` annotated in the normal mode: mother 1 in
    G1 at frame 0, then in S with its bud 2; cells 3 and 6 in G1."""
    posData = host.posData
    for frame_i in range(last_frame_i+1):
        posData.frame_i = frame_i
        host.get_data()
        cca_df = table_utils.getBaseCca_df(posData.IDs)
        if B in posData.IDs:
            cca_df.loc[M, ['cell_cycle_stage', 'relative_ID']] = ['S', B]
            cca_df.loc[B, [
                'cell_cycle_stage', 'generation_num', 'relative_ID',
                'relationship', 'emerg_frame_i', 'is_history_known'
            ]] = ['S', 0, M, 'bud', BUD_EMERGED_FRAME, True]
        posData.cca_df = cca_df
        host.store_data(autosave=False)
    host.last_cca_frame_i = last_frame_i
    host.navigateScrollBar.setMaximum(last_frame_i+1)
    host.navSpinBox.setMaximum(last_frame_i+1)


def _checker_issues(host):
    """{frame_i: issue} of the tables stored for the integrity checker."""
    issues = {}
    for frame_i, data_dict in enumerate(host.posData.allData_li):
        cca_df = data_dict.get('cca_df_checker')
        if cca_df is None:
            continue
        checker = core_lineage.CcaIntegrityChecker(
            cca_df, data_dict['labels'], data_dict['regionprops'].IDs
        )
        num_mothers_S, num_buds = checker.get_num_mothers_and_buds_in_S()
        lonely = list(checker.get_lonely_cells_in_S())
        mismatches = list(checker.get_ID_rel_ID_mismatches())
        if num_mothers_S != num_buds or lonely or mismatches:
            issues[frame_i] = SimpleNamespace(
                num_mothers_S=num_mothers_S, num_buds=num_buds,
                lonely=lonely, mismatches=mismatches,
            )
    return issues


def _cca(host, frame_i):
    return host.get_cca_df(frame_i=frame_i, return_df=True)


def _records(host, frame_i):
    return host.posData.allData_li[frame_i].get('moth_bud_pairs_cca')


def test_mother_budding_again_after_the_tool_division_keeps_its_bud(app):
    """The tool follows the pair past its division (frame 4) and past the
    mother's next bud (frame 6). In the normal annotation of these frames,
    the recorded rows set the mother back to G1 from frame 7, leaving its
    new bud without a mother in S."""
    host = _Host()
    posData = host.posData
    _annotate_first_frames(host, 2)
    posData.frame_i = 2
    host.get_data()

    host.set_tool_checked(True)
    host.go_forward_to(4)
    host.manualCellCycleAnnotation(M)  # division
    host.go_forward_to(8)
    host.set_tool_checked(False)
    assert posData.frame_i == 2

    host.go_forward_to(SIZE_T-1)
    host.store_data(autosave=False)

    assert _checker_issues(host) == {}
    for frame_i in (4, 5):
        # The division annotated with the tool
        cca_df = _cca(host, frame_i)
        assert cca_df.at[M, 'cell_cycle_stage'] == 'G1'
        assert cca_df.at[M, 'generation_num'] == 3
        assert cca_df.at[B, 'cell_cycle_stage'] == 'G1'
    for frame_i in range(NEW_BUD_FRAME, SIZE_T):
        cca_df = _cca(host, frame_i)
        assert cca_df.at[M, 'cell_cycle_stage'] == 'S', frame_i
        assert cca_df.at[M, 'relative_ID'] == N, frame_i
        assert cca_df.at[N, 'relationship'] == 'bud', frame_i
        assert _records(host, frame_i) is None
    # "Will divide" of the cycle that ended with the division, without a
    # row for the bud before it emerged
    for frame_i in range(4):
        cca_df = _cca(host, frame_i)
        assert cca_df.at[M, 'will_divide'] == 1, frame_i
        checker_IDs = posData.allData_li[frame_i]['cca_df_checker'].index
        assert set(checker_IDs) == set(_frame_IDs(frame_i)), frame_i


def test_tool_records_only_the_frames_it_annotates(app):
    """Rows are recorded only for the frames after the last annotated one,
    each with the rows of its own frame."""
    host = _Host()
    posData = host.posData
    _annotate_first_frames(host, 2)
    posData.frame_i = 2
    host.get_data()

    host.set_tool_checked(True)
    host.go_forward_to(6)
    host.prev_frame()
    host.prev_frame()
    assert posData.frame_i == 4
    host.manualCellCycleAnnotation(M)  # division, propagated to 5 and 6
    host.store_data(autosave=False)

    for frame_i in range(3):
        assert _records(host, frame_i) is None, frame_i
    assert list(_records(host, 3)['cell_cycle_stage']) == ['S', 'S']
    for frame_i in (4, 5, 6):
        records = _records(host, frame_i)
        cca_df = _cca(host, frame_i)
        pd.testing.assert_frame_equal(
            records[cca_df_colnames], cca_df.loc[records.index],
            check_dtype=False
        )
        assert list(records['cell_cycle_stage']) == ['G1', 'G1'], frame_i


def test_tool_keeps_the_division_of_a_frame_visited_again(app):
    host = _Host()
    posData = host.posData
    _annotate_first_frames(host, 2)
    posData.frame_i = 2
    host.get_data()

    host.set_tool_checked(True)
    host.go_forward_to(4)
    host.manualCellCycleAnnotation(M)  # division
    host.prev_frame()
    host.next_frame()

    assert posData.cca_df.at[M, 'cell_cycle_stage'] == 'G1'
    assert posData.cca_df.at[M, 'generation_num'] == 3
    assert list(_records(host, 4)['cell_cycle_stage']) == ['G1', 'G1']


def test_tool_started_before_the_last_annotated_frame_keeps_its_tables(app):
    """Frames 0-4 are annotated, the tool starts at frame 2: frames 3 and 4
    keep the annotations of every cell."""
    host = _Host()
    posData = host.posData
    _annotate_first_frames(host, 4)
    tables = {
        frame_i: _cca(host, frame_i) for frame_i in range(5)
    }
    posData.frame_i = 2
    host.get_data()

    host.set_tool_checked(True)
    host.go_forward_to(6)
    assert set(posData.cca_df.index) == {M, B}
    host.set_tool_checked(False)
    assert posData.frame_i == 2

    for frame_i, cca_df in tables.items():
        pd.testing.assert_frame_equal(
            _cca(host, frame_i), cca_df, check_dtype=False
        )
        assert _records(host, frame_i) is None, frame_i
    for frame_i in (5, 6):
        assert set(_records(host, frame_i).index) == {M, B}

    host.go_forward_to(SIZE_T-1)
    assert _checker_issues(host) == {}


def test_tool_finds_the_last_annotated_frame_also_behind_the_scroll_bar(app):
    """After Left, Left, Right the scroll bar maximum leaves out the last
    annotated frame (4): starting the tool on frame 3 must keep its
    table."""
    host = _Host()
    posData = host.posData
    _annotate_first_frames(host, 2)
    posData.frame_i = 2
    host.get_data()
    host.go_forward_to(4)
    host.prev_frame()
    host.prev_frame()
    host.next_frame()
    assert posData.frame_i == 3
    assert host.navigateScrollBar.maximum() - 1 == 3
    table_4 = _cca(host, 4)

    host.set_tool_checked(True)
    host.go_forward_to(6)
    host.set_tool_checked(False)

    pd.testing.assert_frame_equal(_cca(host, 4), table_4, check_dtype=False)
    assert _records(host, 4) is None
    assert set(_records(host, 5).index) == {M, B}


def test_bud_assigned_to_another_mother_after_the_tool(app):
    """The tool records the pair in S (no division) up to frame 5, then the
    user assigns the bud to cell 6 at frame 2: the recorded rows must not
    make cell 1 its mother again."""
    host = _Host()
    posData = host.posData
    _annotate_first_frames(host, 2)
    posData.frame_i = 2
    host.get_data()

    host.set_tool_checked(True)
    host.go_forward_to(5)
    host.set_tool_checked(False)

    r0, _, c0, _ = BOXES[B]
    host.yClickBud, host.xClickBud = r0 + 1, c0 + 1
    r0, _, c0, _ = BOXES[X]
    host.yClickMoth, host.xClickMoth = r0 + 1, c0 + 1
    host.annotateBudToDifferentMother()
    host.go_forward_to(5)
    host.store_data(autosave=False)

    assert _checker_issues(host) == {}
    for frame_i in range(BUD_EMERGED_FRAME, 6):
        cca_df = _cca(host, frame_i)
        assert cca_df.at[B, 'relative_ID'] == X, frame_i
        assert cca_df.at[X, 'cell_cycle_stage'] == 'S', frame_i
        assert cca_df.at[M, 'cell_cycle_stage'] == 'G1', frame_i
    for frame_i in range(3, SIZE_T):
        assert _records(host, frame_i) is None, frame_i


def test_automatic_division_of_a_lost_bud_reaches_the_next_frame(app):
    """The bud disappears at frame 4 (no tool): the division annotated
    automatically at frame 3 must also be in the table of frame 4."""
    def frame_IDs(frame_i):
        IDs = _frame_IDs(frame_i)
        if frame_i >= 4:
            IDs.remove(B)
        return IDs

    host = _Host(frame_IDs=frame_IDs)
    posData = host.posData
    _annotate_first_frames(host, 3)
    posData.frame_i = 3
    host.get_data()

    host.next_frame()

    assert posData.cca_df.at[M, 'cell_cycle_stage'] == 'G1'
    assert posData.cca_df.at[M, 'generation_num'] == 3
    assert _cca(host, 3).at[M, 'cell_cycle_stage'] == 'G1'
    assert _checker_issues(host) == {}


class _LineItem:
    """Mother-bud lines scatter item counting its points."""
    def __init__(self):
        self.num_points = 0

    def addPoints(self, xx, yy):
        self.num_points += len(xx)

    def setData(self, xx, yy):
        self.num_points = len(xx)


class _LinesHost(_Host):
    """`_Host` drawing the mother-bud lines of the left image."""
    def __init__(self):
        super().__init__()
        self.ax1_newMothBudLinesItem = _LineItem()
        self.ax1_oldMothBudLinesItem = _LineItem()

    def annotatedAxesIndices(self):
        return (0,)

    def areMothBudLinesRequested(self, ax):
        return True

    def isObjInCurrSlice(self, *args, **kwargs):
        return True


for _name in (
        'drawAllMothBudLines', 'drawObjMothBudLines', 'clearAllCellToCellLines',
        'getMothBudLineScatterItem', 'getObjCentroid',
    ):
    setattr(_LinesHost, _name, getattr(G, _name))


def test_unknown_history_of_a_new_cell_survives_visiting_the_frame_again(app):
    """User report: cell 5 flows into the field of view at frame 6 and is
    assigned as a bud to the closest G1 cell (6). "Annotate unknown
    history" left its dashed line drawn and, after Left and Right, cell 5
    was a new bud again (of itself: it is also a G1 candidate). Annotating
    unknown history again then raised AttributeError while drawing the line
    to its mother -1."""
    host = _LinesHost()
    posData = host.posData
    _annotate_first_frames(host, NEW_BUD_FRAME-1)
    posData.frame_i = NEW_BUD_FRAME-1
    host.get_data()
    host.next_frame()
    assert posData.cca_df.at[N, 'relative_ID'] == X
    host.drawAllMothBudLines()
    assert host.ax1_newMothBudLinesItem.num_points > 0

    host.annotateIsHistoryKnown(N)

    assert host.ax1_newMothBudLinesItem.num_points == 0
    assert host.ax1_oldMothBudLinesItem.num_points > 0  # mother 1, bud 2

    host.prev_frame()
    host.next_frame()

    for cca_df in (posData.cca_df, _cca(host, NEW_BUD_FRAME)):
        assert cca_df.at[N, 'cell_cycle_stage'] == 'G1'
        assert not cca_df.at[N, 'is_history_known']
        assert cca_df.at[N, 'relative_ID'] == -1
        assert cca_df.at[X, 'cell_cycle_stage'] == 'G1'
        assert cca_df.at[X, 'relative_ID'] == -1
    assert _checker_issues(host) == {}

    # Back to known history: a bud without a mother, assigned by the user
    host.annotateIsHistoryKnown(N)

    assert posData.cca_df.at[N, 'cell_cycle_stage'] == 'S'
    assert posData.cca_df.at[N, 'relative_ID'] == -1
    assert host.ax1_newMothBudLinesItem.num_points == 0


def test_unknown_history_of_a_cell_assigned_to_itself(app):
    """Tables saved before the fix can have a new cell that is a bud of
    itself: unknown history must not restore it as its own mother."""
    host = _LinesHost()
    posData = host.posData
    _annotate_first_frames(host, NEW_BUD_FRAME-1)
    posData.frame_i = NEW_BUD_FRAME-1
    host.get_data()
    host.next_frame()
    posData.cca_df.loc[X, ['cell_cycle_stage', 'relative_ID']] = ['G1', -1]
    posData.cca_df.at[N, 'relative_ID'] = N

    host.annotateIsHistoryKnown(N)

    assert posData.cca_df.at[N, 'cell_cycle_stage'] == 'G1'
    assert not posData.cca_df.at[N, 'is_history_known']
    assert posData.cca_df.at[N, 'relative_ID'] == -1


def _pair_records(stage, gen_nums=(2, 0), relIDs=(B, M)):
    records = table_utils.getBaseCca_df([M, B])
    records['cell_cycle_stage'] = stage
    records['generation_num'] = list(gen_nums)
    records['relative_ID'] = list(relIDs)
    records.loc[B, 'relationship'] = 'bud' if stage == 'S' else 'mother'
    return records


def test_outdated_moth_bud_pairs_IDs():
    current = _pair_records('S')
    current.loc[C] = current.loc[M]

    # Same cycle, or the division recorded by the tool (one generation
    # ahead): up to date
    assert table_utils.outdated_moth_bud_pairs_IDs(
        _pair_records('S'), current
    ) == []
    assert table_utils.outdated_moth_bud_pairs_IDs(
        _pair_records('G1', gen_nums=(3, 1)), current
    ) == []
    # The mother has another bud
    current.loc[M, 'relative_ID'] = N
    assert table_utils.outdated_moth_bud_pairs_IDs(
        _pair_records('G1', gen_nums=(3, 1)), current
    ) == [M]
    # A division annotated without the tool
    current = _pair_records('G1', gen_nums=(3, 1))
    assert table_utils.outdated_moth_bud_pairs_IDs(
        _pair_records('S'), current
    ) == [M, B]
    # IDs that are not in the table are not outdated
    assert table_utils.outdated_moth_bud_pairs_IDs(
        _pair_records('S'), current.drop(index=[M, B])
    ) == []


def _frame_acdc_df(IDs, cca_df=None):
    acdc_df = pd.DataFrame(
        {'Cell_ID': IDs, 'is_cell_dead': 0, 'area': 10.0}
    ).set_index('Cell_ID')
    if cca_df is not None:
        acdc_df = acdc_df.join(cca_df, how='left')
    return acdc_df


def test_saving_adds_the_tool_rows_only_to_frames_annotated_by_the_tool():
    records = _pair_records('G1', gen_nums=(3, 1))

    # Fully annotated frame: saved as it is
    full = _frame_acdc_df([M, B, C], table_utils.getBaseCca_df([M, B, C]))
    before = full.copy()
    saved = table_utils.add_moth_bud_pairs_cca(full, records)
    pd.testing.assert_frame_equal(full, before)
    pd.testing.assert_frame_equal(
        saved.drop(columns='is_single_mother_bud_annotation'), before
    )
    assert (saved['is_single_mother_bud_annotation'] == 0).all()

    # Frame annotated only by the tool (columns removed in the GUI's table)
    partial = _frame_acdc_df([M, B, C])
    saved = table_utils.add_moth_bud_pairs_cca(partial, records)
    assert 'cell_cycle_stage' not in partial.columns
    assert saved.loc[[M, B], 'cell_cycle_stage'].tolist() == ['G1', 'G1']
    assert pd.isna(saved.at[C, 'cell_cycle_stage'])
    assert saved['is_single_mother_bud_annotation'].tolist() == [1, 1, 0]

    # Saving only the fully annotated frames: the tool's table of the frame
    # (tool still active) is not saved as annotated
    tool_table = _frame_acdc_df([M, B, C], records)
    saved = table_utils.add_moth_bud_pairs_cca(
        tool_table, records, keep_pairs=False
    )
    assert saved['cell_cycle_stage'].isna().all()
    assert tool_table.loc[[M, B], 'cell_cycle_stage'].notna().all()


def test_save_worker_does_not_modify_the_gui_tables():
    records = _pair_records('S')
    partial = _frame_acdc_df([M, B, C])
    posData = SimpleNamespace(allData_li=[
        {'acdc_df': partial, 'moth_bud_pairs_cca': records}
    ])
    worker = SimpleNamespace(saveSMBPCcaInfo=True)
    add = workers_saving.saveDataWorker.addSingleMotherBudPairCcaInfo

    saved = add(worker, partial, posData, 0)

    assert list(partial.columns) == ['is_cell_dead', 'area']
    assert saved.loc[[M, B], 'cell_cycle_stage'].tolist() == ['S', 'S']
    assert add(worker, None, posData, 0) is None
