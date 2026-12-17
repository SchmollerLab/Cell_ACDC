"""Which segmentation edits of the main GUI ask about the data that they make
wrong (`guiWin.warnEditingWithCca_df`), with which scope and from which
frame (issue #1317):

* scope 'shape' for mask-only edits (brush/eraser strokes that neither add
  nor delete objects, expand/shrink, move, fill holes, hull contour, z
  interpolation), once per completed edit; 'ids' when such an edit also
  deleted or relabelled objects;
* scope 'annotations' for "Annotate ID as dead";
* scope 'ids' (the default) for the tools that add, delete or relabel
  objects, from the first frame they change (manual tracking, copy lost
  objects, delete ROIs, delete objects outside ROIs, magic labeller, ...);
* never for automatic edits of a frame visited for the first time ('Apply
  when visiting new frame' tools, automatic segmentation, post-processing
  applied on navigation), nor for edits that change nothing (fill holes
  without holes, hull of a convex object, move without change, ROI or
  magic labeller deleting/adding nothing, z interpolation without gaps);
* for a post-processing preview not applied yet that deleted objects:
  once, before the frame is stored (frame/position change, save, mode
  change).

The real `guiWin` handlers run on stub hosts (`_Host`): the prompt and the
data helpers are Mocks, unknown attributes are unchecked widgets (`_Off`).
"""
import inspect
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest
from qtpy.QtCore import QEvent, Qt
from qtpy.QtGui import QKeyEvent
from qtpy.QtWidgets import QApplication

import cellacdc.plot
from cellacdc.gui.dialogs import segmentation as gui_dialogs_segmentation
from cellacdc.gui.main_window import (
    drawing_tools as gui_main_drawing_tools,
    frame_navigation as gui_main_frame_navigation,
    magic_prompts as gui_main_magic_prompts,
    mouse_events as gui_main_mouse_events,
    mouse_left_image as gui_main_mouse_left_image,
    object_editing as gui_main_object_editing,
    rois as gui_main_rois,
    saving as gui_main_saving,
    segmentation as gui_main_segmentation,
    tracking as gui_main_tracking,
    window as gui_window,
)
from cellacdc.myutils import model_installs, segm_models
from cellacdc.promptable_models import utils as prompt_utils
from cellacdc.regionprops import acdcRegionprops
from cellacdc.shared.dialogs import generic as dialogs_generic
from cellacdc.shared.dialogs import model_selection as dialogs_model_selection
from cellacdc.shared.widgets import message_box as widgets_message_box

pytestmark = pytest.mark.gui

# Modules of the tested handlers (`tests/related_tests.py` relates the test
# files to the modules they import)
COVERED_MODULES = (
    gui_main_drawing_tools, gui_main_frame_navigation, gui_main_mouse_events,
    gui_main_mouse_left_image, gui_main_object_editing, gui_main_rois,
    gui_main_segmentation, gui_main_tracking, gui_dialogs_segmentation,
    gui_main_magic_prompts, gui_main_saving,
)

G = gui_window.guiWin
SEGM = 'Segmentation and Tracking'
SHAPE = (24, 40)
RIGHT = Qt.MouseButton.RightButton
LEFT = Qt.MouseButton.LeftButton


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


class _Off:
    """Unchecked widget or unset attribute of the stub host: falsy, every
    attribute and call gives another one, iterating it gives nothing."""

    def __bool__(self):
        return False

    def __call__(self, *args, **kwargs):
        return _Off()

    def __getattr__(self, name):
        if name.startswith('__'):
            raise AttributeError(name)
        return _Off()

    def __iter__(self):
        return iter(())

    def __len__(self):
        return 0

    def __gt__(self, other):
        return False

    __lt__ = __ge__ = __le__ = __gt__

    def isChecked(self):
        return False


class _Checked(_Off):
    """Checked tool button (its "keep active" action is unchecked)."""

    def __init__(self):
        self.setChecked = Mock()

    def isChecked(self):
        return True


class _Buttons:
    def __init__(self, *buttons):
        self._buttons = list(buttons)

    def buttons(self):
        return self._buttons


class _Mode:
    def __init__(self, text=SEGM):
        self.text = text

    def currentText(self):
        return self.text


class _Point:
    def __init__(self, x, y):
        self._x, self._y = x, y

    def x(self):
        return self._x

    def y(self):
        return self._y


class _MouseEvent:
    def __init__(self, button, x, y):
        self._button = button
        self._pos = _Point(x, y)

    def button(self):
        return self._button

    def pos(self):
        return self._pos

    screenPos = pos

    def ignore(self):
        pass


def _rp(lab):
    return acdcRegionprops(lab, precache_centroids=False)


def _rp_from_lab(lab, precache_centroids=False):
    """`guiWin._acdcRegionProps`"""
    return _rp(lab)


class _Host:
    """Stub `guiWin` holding one position. `real` methods are the real
    `guiWin` ones (unwrapped from `exception_handler`), the prompt and the
    data helpers of the core are Mocks."""

    def __init__(self, lab, *real, SizeT=1, frame_i=0):
        posData = SimpleNamespace(
            lab=lab, rp=_rp(lab), frame_i=frame_i, SizeT=SizeT,
            segmSizeT=SizeT, ripIDs=set(), binnedIDs=set(), brushID=0,
            UndoFutFrames_RipID=False, applyFutFrames_RipID=False,
            segmInfo_df=None, last_tracked_i=frame_i, cca_df=None,
        )
        posData.IDs = posData.rp.IDs
        posData.allData_li = [
            {'labels': None, 'regionprops': None, 'acdc_df': None}
            for _ in range(SizeT)
        ]
        self.data = [posData]
        self.pos_i = 0
        self.isSnapshot = False
        self.isSegm3D = False
        self.delObjAction = None
        self.customAnnotDict = {}
        self.modeComboBox = _Mode()
        self.checkableQButtonsGroup = _Buttons()
        self.magicPromptsDrawingBox = None
        self.isApplyingToolsOnNewFrame = False
        self.logger = Mock()
        self.titleLabel = Mock()
        self.progressWin = None
        for name in (
                'warnEditingWithCca_df', 'updateAllImages', 'store_data',
                'storeUndoRedoStates', 'fixCcaDfAfterEdit', 'get_data',
                'dataFamiliesFromFrame', 'hasDataFromFrame',
                'removeDataFromFrame', 'isDataKeptFromFrame'
            ):
            setattr(self, name, Mock(name=name))
        self.update_rp = Mock(name='update_rp', side_effect=self._update_rp)
        self.bind(*real)

    def __getattr__(self, name):
        if name.startswith('__'):
            raise AttributeError(name)
        return _Off()

    @property
    def posData(self):
        return self.data[0]

    def bind(self, *names):
        for name in names:
            func = getattr(G, name)
            func = getattr(func, '__wrapped__', func)
            setattr(self, name, MethodType(func, self))

    def get_2Dlab(self, lab, force_z=True):
        return lab

    def _update_rp(self, *args, **kwargs):
        posData = self.posData
        posData.rp = _rp(posData.lab)
        posData.IDs = posData.rp.IDs

    def prompts(self):
        """(editTxt, kwargs) of every call of the prompt."""
        return [
            (call.args[0], call.kwargs)
            for call in self.warnEditingWithCca_df.call_args_list
        ]


def _lab(boxes):
    lab = np.zeros(SHAPE, np.uint32)
    for ID, (r0, r1, c0, c1) in boxes.items():
        lab[r0:r1, c0:c1] = ID
    return lab


# Mask-only edits of the drawing tools: scope 'shape' ('ids' when objects
# were deleted too), once per completed edit

def _brush_host(prevIDs_lab, isNewID=False, powerBrush=False):
    host = _Host(
        prevIDs_lab, 'brushReleased', 'fixCcaDfAfterEdit'
    )
    host.fixCcaDfAfterEdit = Mock()
    host.isNewID = isNewID
    host.isPowerBrush = lambda: powerBrush
    host.fillHolesID = Mock()
    return host


def test_brush_stroke_on_existing_object_asks_about_its_shape(app):
    host = _brush_host(_lab({1: (2, 8, 2, 8), 2: (2, 8, 20, 28)}))
    host.posData.brushID = 1
    # The stroke enlarged object 1
    host.posData.lab[2:10, 2:8] = 1

    host.brushReleased()

    assert host.prompts() == [(
        'Edit object shape with brush',
        {'scope': 'shape'}
    )]


def test_power_brush_painting_over_an_object_asks_about_ids(app):
    host = _brush_host(
        _lab({1: (2, 8, 2, 8), 2: (2, 8, 8, 12)}), powerBrush=True
    )
    host.posData.brushID = 1
    # Object 2 painted over entirely
    host.posData.lab[2:8, 8:12] = 1

    host.brushReleased()

    assert host.prompts() == [(
        'Edit object shape with brush',
        {'scope': 'ids'}
    )]


def test_brush_new_object_asks_about_ids(app):
    host = _brush_host(_lab({1: (2, 8, 2, 8)}), isNewID=True)
    host.posData.lab[12:16, 12:16] = 2
    host.posData.brushID = 2

    host.brushReleased()

    assert host.prompts() == [('Add new ID with brush tool', {})]


def test_brush_stroke_in_snapshot_does_not_ask(app):
    host = _brush_host(_lab({1: (2, 8, 2, 8)}))
    host.bind('warnEditingWithCca_df')
    host.isSnapshot = True
    host.posData.brushID = 1

    host.brushReleased()

    host.dataFamiliesFromFrame.assert_not_called()
    host.updateAllImages.assert_called_once()


@pytest.mark.parametrize('erased', ['part', 'all', 'nothing'])
def test_eraser_stroke(app, erased):
    host = _Host(
        _lab({1: (2, 8, 2, 8)}), 'checkWarnDeletedIDwithEraser'
    )
    host.instructHowDeleteID = Mock()
    host.erasedIDs = {0} if erased == 'nothing' else {0, 1}
    if erased == 'part':
        host.posData.lab[2:4, 2:8] = 0
    elif erased == 'all':
        host.posData.lab[:] = 0
    host.update_rp()

    imagesUpdated = host.checkWarnDeletedIDwithEraser()

    expected = {
        'part': [(
            'Edit object shape with eraser', {'scope': 'shape'}
        )],
        'all': [('Delete ID with eraser', {})],
        'nothing': [],
    }[erased]
    assert host.prompts() == expected
    assert imagesUpdated is (erased != 'nothing')


def _key_release(key, autoRepeat=False):
    return QKeyEvent(
        QEvent.Type.KeyRelease, key, Qt.KeyboardModifier.NoModifier, '',
        autoRepeat
    )


@pytest.mark.parametrize('dilation', [True, False])
def test_expand_label_asks_once_when_the_key_is_released(app, dilation):
    """Two expansion steps (`expandLabel`, Up/Down key kept pressed: the
    releases of the auto-repeat return early in `guiWin.keyReleaseEvent`),
    one prompt when the key is released."""
    host = _Host(
        _lab({1: (8, 16, 8, 16), 2: (2, 5, 30, 34)}), 'expandLabel',
        'warnExpandLabelEdited', 'keyReleaseEvent'
    )
    host.currentLab2D = host.posData.lab.copy()
    host.hoverLabelID = 1
    host.expandingID = -1
    host.isDilation = dilation
    host._acdcRegionProps = _rp_from_lab
    host.set_2Dlab = lambda lab: setattr(host.posData, 'lab', lab)
    host.warnKeyPressedMsg = None
    key = Qt.Key.Key_Up if dilation else Qt.Key.Key_Down
    area = int((host.posData.lab == 1).sum())

    for _ in range(2):
        host.expandLabel(dilation=dilation)
        assert host.isExpandLabelEditPending is True
        # Auto-repeat release while the key is kept pressed
        host.keyReleaseEvent(_key_release(key, autoRepeat=True))
        host.warnEditingWithCca_df.assert_not_called()

    new_area = int((host.posData.lab == 1).sum())
    assert (new_area > area) is dilation
    host.keyReleaseEvent(_key_release(key))
    host.keyReleaseEvent(_key_release(key))

    assert host.isExpandLabelEditPending is False
    assert host.prompts() == [(
        'Expand/shrink object', {'update_images': False, 'scope': 'shape'}
    )]


def _img2_press_host(lab, button_name, *real):
    host = _Host(
        lab, 'gui_mousePressEventImg2', 'isMiddleClick',
        'isDefaultMiddleClick', 'isPanImageClick', *real
    )
    button = _Checked()
    setattr(host, button_name, button)
    host.checkableQButtonsGroup = _Buttons(button)
    host.gui_handleClickOnDelRoi = Mock(return_value=False)
    return host


@pytest.mark.parametrize('hole', ['empty', 'enclosed object', 'none'])
def test_fill_holes(app, hole):
    """Scope 'shape', 'ids' when the hole held another object (it is
    overwritten), nothing asked without holes."""
    lab = _lab({1: (2, 12, 2, 12)})
    if hole == 'empty':
        lab[5, 5] = 0
    elif hole == 'enclosed object':
        lab[5:8, 5:8] = 2
    host = _img2_press_host(lab, 'fillHolesToolButton')

    host.gui_mousePressEventImg2(_MouseEvent(RIGHT, 3, 3))

    assert (host.posData.lab[2:12, 2:12] == 1).all()
    assert host.posData.IDs == [1]
    expected = {
        'empty': [('Fill holes', {'scope': 'shape'})],
        'enclosed object': [('Fill holes', {'scope': 'ids'})],
        'none': [],
    }[hole]
    assert host.prompts() == expected


@pytest.mark.parametrize('shape', ['concave', 'neighbour inside', 'convex'])
def test_hull_contour(app, shape):
    """Nothing asked for a convex object (the hull changes nothing)."""
    # "U"-shaped object 3, with object 4 in its concavity or not
    lab = _lab({3: (2, 12, 2, 12)})
    if shape != 'convex':
        lab[2:9, 5:9] = 0
    if shape == 'neighbour inside':
        lab[3:7, 6:8] = 4
    host = _img2_press_host(lab, 'hullContToolButton')

    host.gui_mousePressEventImg2(_MouseEvent(RIGHT, 3, 10))

    assert host.posData.IDs == [3]
    if shape == 'convex':
        assert host.prompts() == []
        return
    assert host.prompts() == [(
        'Replace object with hull contour',
        {'scope': 'ids' if shape == 'neighbour inside' else 'shape'}
    )]


def test_annotate_dead_asks_only_about_annotations(app):
    host = _img2_press_host(_lab({1: (2, 8, 2, 8)}), 'ripCellButton')
    host.askHowFutureFramesActions = {'Annotate cell as dead': _Off()}
    host.propagateChange = Mock(return_value=(False, False, None, False))

    host.gui_mousePressEventImg2(_MouseEvent(RIGHT, 3, 3))

    assert host.posData.ripIDs == {1}
    assert host.prompts() == [
        ('Annotate ID as dead', {'scope': 'annotations'})
    ]


def _move_host(release):
    """Object 1 next to the small object 2, moved with the real
    `startMovingLabel`/`moveLabel` and released on the right
    (`gui_mouseReleaseEventImg2`) or left image
    (`gui_mouseReleaseEventImg1`)."""
    host = _Host(
        _lab({1: (2, 10, 2, 10), 2: (4, 7, 14, 17)}), release,
        'startMovingLabel', 'moveLabel', 'warnMovedObject'
    )
    host.currentLab2D = host.posData.lab.copy()
    host.moveLabelToolButton = _Checked()
    host.isBrushStrokeDragImg1 = False
    host.isBoxPromptDragImg1 = False
    host.isRightClickDragImg1 = False
    host.isMouseDragImg1 = False
    # Assignments of the tracking after moving (None: skipped)
    host.tracking = Mock(return_value=None)
    return host


MOVES = {
    'click': [],
    'drag': [6, 7],
    # Over the neighbour and back to the start position: the moved object
    # erases the neighbour's pixels it passes over
    'across and back': [8, 11, 15, 11, 8, 5],
}


@pytest.mark.parametrize(
    'release', ['gui_mouseReleaseEventImg2', 'gui_mouseReleaseEventImg1']
)
@pytest.mark.parametrize('move', [*MOVES, 'retracked'])
def test_move_object(app, release, move):
    """Scope 'shape', 'ids' if it erased another object or the tracking
    changed IDs; nothing asked if the labels did not change (#1317
    review: comparing the coordinates misses the erased neighbour)."""
    host = _move_host(release)
    if move == 'retracked':
        host.tracking = Mock(return_value={1: 5})
    host.startMovingLabel(5, 5)
    for x in MOVES.get(move, [6]):
        host.moveLabel(x, 5)

    getattr(host, release)(_MouseEvent(LEFT, 5, 5))

    assert host.isMovingLabel is False
    assert host.movingLabStart is None
    isLeft = release == 'gui_mouseReleaseEventImg1'
    if move == 'click':
        assert host.prompts() == []
        # The object was erased from the shown labels when the move started
        assert host.updateAllImages.called is not isLeft
        return
    scope = 'shape' if move == 'drag' else 'ids'
    assert host.prompts() == [
        ('Move object', {'update_images': not isLeft, 'scope': scope})
    ]
    if move == 'across and back':
        assert 2 not in host.posData.lab


def _img1_press_host(lab, *buttons_names):
    host = _Host(
        lab, 'gui_mousePressEventImg1', 'isMiddleClick',
        'isDefaultMiddleClick', 'isPanImageClick', 'getClickedID',
        SizeT=3, frame_i=1
    )
    buttons = []
    for name in buttons_names:
        button = _Checked()
        setattr(host, name, button)
        buttons.append(button)
    host.checkableQButtonsGroup = _Buttons(*buttons)
    host.buttonAddPointsByClickingActive = lambda: None
    host.gui_handleClickOnDelRoi = Mock(return_value=False)
    host.gui_mousePressEventImg2 = Mock()
    return host


def test_manual_tracking_asks_about_ids(app):
    host = _img1_press_host(_lab({1: (2, 8, 2, 8)}), 'manualTrackingButton')
    host.manualTrackingToolbar = SimpleNamespace(
        spinboxID=SimpleNamespace(value=lambda: 7),
        showWarning=Mock(), showInfo=Mock()
    )

    host.gui_mousePressEventImg1(_MouseEvent(RIGHT, 3, 3))

    assert host.posData.lab[3, 3] == 7
    assert host.prompts() == [('Manual tracking', {})]


def test_copying_a_lost_object_asks_about_ids(app):
    host = _img1_press_host(_lab({1: (2, 8, 2, 8)}), 'copyLostObjButton')
    host.ax1_lostObjScatterItem = SimpleNamespace(hoverLostID=5)
    host.copyLostObjectMask = Mock()

    host.gui_mousePressEventImg1(_MouseEvent(RIGHT, 30, 20))

    host.copyLostObjectMask.assert_called_once_with(5)
    assert host.prompts() == [('Copy lost object', {})]


@pytest.mark.parametrize('deleted', [True, False])
def test_closing_a_polyline_deletion_roi_asks_if_it_deletes_objects(
        app, monkeypatch, deleted
    ):
    monkeypatch.setattr(gui_main_mouse_left_image, 'QTimer', Mock())
    host = _img1_press_host(
        _lab({1: (2, 8, 2, 8)}), 'addDelPolyLineRoiButton'
    )
    host.bind('addRoiToDelRoiInfo')
    for frame_data in host.posData.allData_li:
        frame_data['delROIs_info'] = {
            'rois': [], 'state': [], 'delMasks': [], 'delMasksCoords': [],
            'delIDsROI': []
        }
    host.tempSegmentON = False
    # Click on the first point of the polyline
    host.startPointPolyLineItem = Mock(
        pointsAt=Mock(return_value=[1]), getData=Mock(return_value=([3], [3]))
    )
    roi = Mock(getLocalHandlePositions=Mock(return_value=[1, 2, 3]))
    host.polyLineRoi = roi
    host.addPointsPolyLineRoi = Mock()
    host.applyDelROI = _apply_deletion_roi(host, [1] if deleted else [])

    host.gui_mousePressEventImg1(_MouseEvent(LEFT, 3, 3))

    host.applyDelROI.assert_called_once_with(roi)
    assert host.polyLineRoi is None
    # A ROI that touches no object is asked about when it is moved onto
    # objects (`delROImovingFinished`)
    expected = [('Delete IDs using ROI', {'update_images': False})]
    assert host.prompts() == (expected if deleted else [])


def test_toggling_the_polyline_deletion_roi_tool_does_not_ask(app):
    host = _Host(_lab({1: (2, 8, 2, 8)}), 'addDelPolyLineRoi_cb')

    host.addDelPolyLineRoi_cb(True)

    host.warnEditingWithCca_df.assert_not_called()


def _deletion_roi_host(monkeypatch, *real):
    monkeypatch.setattr(gui_main_rois, 'QTimer', Mock())
    host = _Host(
        _lab({1: (2, 8, 2, 8)}), 'addRoiToDelRoiInfo', *real, SizeT=2
    )
    for frame_data in host.posData.allData_li:
        frame_data['delROIs_info'] = {
            'rois': [], 'state': [], 'delMasks': [], 'delMasksCoords': [],
            'delIDsROI': []
        }
    return host


def _apply_deletion_roi(host, delIDs):
    """`applyDelROI` stub deleting the objects `delIDs` with the ROI (the
    others come back): only the shown IDs, `posData.IDs`, change"""
    def applyDelROI(roi, update_img=True):
        posData = host.posData
        info = posData.allData_li[posData.frame_i]['delROIs_info']
        idx = info['rois'].index(roi)
        restored = set(info['delIDsROI'][idx]) - set(delIDs)
        info['delIDsROI'][idx] = list(delIDs)
        shownIDs = set(getattr(posData, 'IDs', ())).union(restored)
        posData.IDs = sorted(shownIDs - set(delIDs))
        return list(delIDs)

    return Mock(side_effect=applyDelROI)


@pytest.mark.parametrize('deleted', [True, False])
def test_new_deletion_roi_asks_only_if_it_deletes_objects(
        app, monkeypatch, deleted
    ):
    host = _deletion_roi_host(monkeypatch, 'addDelROI')
    roi = Mock(name='roi')
    host.createDelROI = Mock(return_value=(roi, 'key'))
    host.applyDelROI = _apply_deletion_roi(host, [1] if deleted else [])

    host.addDelROI(None)

    expected = [('Delete IDs using ROI', {'get_cancelled': True})]
    assert host.prompts() == (expected if deleted else [])
    # Else updated by the prompt
    assert host.updateAllImages.called is not deleted


@pytest.mark.parametrize('deletesOthers', [True, False])
def test_moved_deletion_roi_asks_if_it_deletes_other_objects(
        app, monkeypatch, deletesOthers
    ):
    host = _deletion_roi_host(monkeypatch, 'delROImovingFinished')
    roi = Mock(name='roi')
    host.addRoiToDelRoiInfo(roi)
    info = host.posData.allData_li[0]['delROIs_info']
    info['delIDsROI'][0] = [1]
    host.posData.IDs = [2]  # 1 hidden by the ROI
    host.draggingDelROI = True
    host.currentLab2D = host.posData.lab.copy()
    host.delROIoriginalLab = host.posData.lab.copy()
    host.applyDelROI = _apply_deletion_roi(
        host, [1, 2] if deletesOthers else [1]
    )

    host.delROImovingFinished(roi)

    expected = [('Delete IDs using ROI', {'update_images': False})]
    assert host.prompts() == (expected if deletesOthers else [])


@pytest.mark.parametrize('isNewID', [False, True])
def test_magic_wand_release(app, isNewID):
    host = _Host(
        _lab({1: (2, 8, 2, 8)}), 'gui_mouseReleaseEventImg1'
    )
    host.isBrushStrokeDragImg1 = False
    host.isBoxPromptDragImg1 = False
    host.isRightClickDragImg1 = False
    host.isMouseDragImg1 = True
    host.wandToolButton = _Checked()
    host.isNewID = isNewID
    host.posData.brushID = 2 if isNewID else 1
    host.flood_mask = np.zeros(SHAPE, bool)
    host.flood_mask[8:10, 2:8] = True
    host.trackManuallyAddedObject = Mock()

    host.gui_mouseReleaseEventImg1(_MouseEvent(LEFT, 3, 3))

    if isNewID:
        expected = [('Add new ID with magic-wand', {})]
    else:
        expected = [
            ('Edit object shape with magic-wand', {'scope': 'shape'})
        ]
    assert host.prompts() == expected


# Tools that delete objects, also run automatically on new frames

def _delete_tools_host():
    lab = _lab({1: (0, 6, 2, 8), 2: (10, 16, 10, 16)})
    host = _Host(
        lab, 'delBorderObj', 'delNewObj', 'apply_tools_on_new_frame',
        SizeT=3, frame_i=1
    )
    host.posData.last_tracked_i = 1
    host.lastFrameRanOnFirstVisitTools = 0
    host.update_cca_df_deletedIDs = Mock()
    host.protected_new_IDs = {}
    host.posData.cca_df = None
    host.posData.allData_li[0]['regionprops'] = _rp(_lab({1: (0, 6, 2, 8)}))
    return host


@pytest.mark.parametrize('tool', ['delBorderObj', 'delNewObj'])
def test_delete_tools_used_by_hand_ask_about_ids(app, tool):
    host = _delete_tools_host()

    getattr(host, tool)(False)

    editTxt = {
        'delBorderObj': 'Delete bordering objects',
        'delNewObj': 'Delete newly segmented objects',
    }[tool]
    assert host.prompts() == [(editTxt, {})]
    assert host.posData.IDs == [2 if tool == 'delBorderObj' else 1]


def test_delete_tools_do_not_ask_when_nothing_is_deleted(app):
    host = _delete_tools_host()
    host.posData.lab[0:6, 2:8] = 0
    host.update_rp()

    host.delBorderObj(False)

    host.warnEditingWithCca_df.assert_not_called()
    host.updateAllImages.assert_called_once()


def test_tools_applied_on_a_new_frame_do_not_ask(app):
    host = _delete_tools_host()
    flags = []

    def click():
        flags.append(host.isApplyingToolsOnNewFrame)
        host.delBorderObj(False)

    button = SimpleNamespace(click=click, start_event_loop=False)
    host.applyToolNewFrameActions = {'Delete bordering objects': _Checked()}
    host.applyToolNewFrameButtons = {'Delete bordering objects': button}

    host.apply_tools_on_new_frame()

    assert flags == [True]
    assert host.isApplyingToolsOnNewFrame is False
    assert host.posData.IDs == [2]
    host.warnEditingWithCca_df.assert_not_called()
    host.updateAllImages.assert_called_once()


@pytest.mark.parametrize('changed', [True, False])
def test_delete_objects_outside_rois_asks_from_first_changed_frame(
        app, changed
    ):
    labs = [_lab({1: (2, 8, 2, 8), 2: (12, 18, 12, 18)}) for _ in range(3)]
    host = _Host(
        labs[0].copy(), 'delObjsOutSegmMaskWorkerFinished',
        SizeT=3, frame_i=2
    )
    for frame_data, lab in zip(host.posData.allData_li, labs):
        frame_data['labels'] = lab.copy()
    host.update_cca_df_deletedIDs = Mock()
    cleared = np.array(labs)
    if changed:
        # Object 2 outside of the ROIs from frame 1 on
        cleared[1:][cleared[1:] == 2] = 0

    host.delObjsOutSegmMaskWorkerFinished(
        (None, cleared, [2] if changed else [])
    )

    expected = [(
        'Delete objects outside of ROIs',
        {'from_frame_i': 1, 'update_images': False}
    )]
    assert host.prompts() == (expected if changed else [])
    assert host.posData.frame_i == 2


def test_clearing_a_freehand_region_asks_about_ids(app):
    host = _Host(_lab({1: (2, 8, 2, 8)}), 'applyTargetIDtoFreehandRegion')
    host.getIDsFreeRoiItem = Mock(return_value=[1])
    host.deleteIDmiddleClick = Mock()
    host.update_cca_df_deletedIDs = Mock()

    host.applyTargetIDtoFreehandRegion(targetID=0)

    host.deleteIDmiddleClick.assert_called_once_with([1], False, False)
    assert host.prompts() == [
        ('Delete IDs in freehand region', {'update_images': False})
    ]


@pytest.mark.parametrize('segmented', ['nothing', 'border only', 'objects'])
@pytest.mark.parametrize('isTimeLapse', [False, True])
def test_magic_labeller_asks_only_if_it_adds_objects(
        app, segmented, isTimeLapse
    ):
    """Nothing asked when the model segmented nothing or every object was
    cleared because it touches the ROI border; on a range of frames, asked
    from the first frame that got objects (not from the current one)."""
    host = _Host(
        _lab({1: (2, 8, 2, 8)}), 'labelRoiDone', 'indexRoiLab',
        SizeT=4, frame_i=1
    )
    for frame_data in host.posData.allData_li:
        frame_data['labels'] = _lab({1: (2, 8, 2, 8)})
    host.posData.brushID = 5
    host.setBrushID = Mock()
    host.progressWin = Mock()
    host.app = Mock()
    host.labelRoiStartFrameNoSpinbox = SimpleNamespace(value=lambda: 2)
    roiLab = np.zeros((10, 10), np.uint32)
    if segmented == 'border only':
        host.labelRoiAutoClearBorderCheckbox = _Checked()
        roiLab[0:3, 0:3] = 1
    elif segmented == 'objects':
        roiLab[2:5, 2:5] = 1
    if isTimeLapse:
        host.labelRoiSlice = (slice(None), slice(10, 20), slice(10, 20))
        # Frame indices 1 (the current one) and 2: only 2 can get objects
        roiSegmData = [np.zeros_like(roiLab), roiLab]
    else:
        host.labelRoiSlice = (slice(10, 20), slice(10, 20))
        roiSegmData = roiLab

    host.labelRoiDone(roiSegmData, isTimeLapse)

    if segmented != 'objects':
        assert host.prompts() == []
        return
    assert host.prompts() == [(
        'Add new IDs with magic labeller',
        {'from_frame_i': 2 if isTimeLapse else 1, 'update_images': False}
    )]


# Segmentation, post-processing, lost objects

@pytest.mark.parametrize('isAutoOnNewFrame', [False, True])
def test_automatic_segmentation_of_new_frames_does_not_ask(
        app, monkeypatch, isAutoOnNewFrame
    ):
    monkeypatch.setattr(gui_main_segmentation, 'QTimer', Mock())
    host = _Host(_lab({1: (2, 8, 2, 8)}), 'segmWorkerFinished')
    host.checkHandleTooManyNewItems = lambda: True
    host.tracking = Mock()

    host.segmWorkerFinished(
        _lab({1: (2, 8, 2, 8), 2: (12, 18, 12, 18)}), 0.1,
        isAutoOnNewFrame=isAutoOnNewFrame
    )

    expected = [] if isAutoOnNewFrame else [('Repeat segmentation', {})]
    assert host.prompts() == expected
    assert host.updateAllImages.called is isAutoOnNewFrame


@pytest.mark.parametrize('visited', [False, True])
def test_automatic_segmentation_knows_new_frames(app, visited):
    host = _Host(np.zeros(SHAPE, np.uint32), 'computeSegm', SizeT=2)
    host.autoSegmAction = _Checked()
    host.segmModelName = 'thresholding'
    host.repeatSegm = Mock()
    if visited:
        host.posData.allData_li[0]['labels'] = host.posData.lab.copy()

    host.computeSegm()

    host.repeatSegm.assert_called_once_with(
        model_name='thresholding', isAutoOnNewFrame=not visited
    )


@pytest.mark.parametrize(
    'visited, deleted', [(True, True), (True, False), (False, True)]
)
def test_post_processing_on_navigation_asks_only_for_visited_frames(
        app, visited, deleted
    ):
    lab = _lab({1: (2, 8, 2, 8)})
    host = _Host(lab, 'postProcessing', SizeT=2, frame_i=1)
    if visited:
        host.posData.allData_li[1]['labels'] = lab.copy()
    delObjs = {1: object()} if deleted else {}
    host.postProcessSegmWin = Mock(
        apply=Mock(return_value=(np.zeros_like(lab), delObjs))
    )

    host.postProcessing()

    if visited:
        host.postProcessSegmWin.warnEditingWithAnnot.assert_called_once_with(
            delObjs
        )
    else:
        host.postProcessSegmWin.warnEditingWithAnnot.assert_not_called()
        # Not asked about later either (`PostProcessSegmDialog.valueChanged`)
        assert host.postProcessSegmWin.autoDelIDs == set(delObjs)


# Object 2 (4 pixels) is deleted by the default minimum area (10 pixels)
POST_PROCESSING_BOXES = {1: (2, 8, 2, 8), 2: (12, 14, 12, 14)}


def _post_processing_dialog(lab):
    posData = SimpleNamespace(
        lab=lab, SizeZ=1, isSegm3D=False, user_ch_name='channel', SizeT=1,
        frame_i=0
    )
    mainWin = Mock(data=[posData], pos_i=0)
    win = gui_dialogs_segmentation.PostProcessSegmDialog(posData)
    win.mainWin = mainWin
    win.setPosData()
    return win, mainWin


@pytest.mark.parametrize('then', ['Apply', 'OK', 'Cancel', 'new frame'])
def test_post_processing_preview_is_pending_until_applied(app, then):
    """A preview that deletes objects is asked about before the frame is
    stored (`guiWin.askPendingPostProcessData`) until it is applied
    (asked then), cancelled (masks restored) or the dialog moves to
    another frame."""
    win, mainWin = _post_processing_dialog(_lab(POST_PROCESSING_BOXES))

    win.valueChanged(None)

    assert win.pendingFrame_i == 0
    assert win.hasPendingPreview(win.posData)
    assert not win.hasPendingPreview(SimpleNamespace())
    if then == 'Apply':
        win.apply_cb()
    elif then == 'OK':
        win.ok_cb()
    elif then == 'Cancel':
        win.cancel_cb()
    else:
        win.setPosData()
    assert win.pendingFrame_i is None
    asked = mainWin.warnEditingWithCca_df.call_count
    assert asked == (1 if then in ('Apply', 'OK') else 0)
    win.cancel = False
    win.close()


def test_post_processing_objects_deleted_on_first_visit_are_not_asked(app):
    """The objects that the post-processing deleted automatically when
    the frame was visited for the first time (`guiWin.postProcessing`) are
    not asked about when a preview or Apply deletes them again."""
    win, mainWin = _post_processing_dialog(_lab(POST_PROCESSING_BOXES))
    win.autoDelIDs = {2}

    win.valueChanged(None)
    assert win.pendingFrame_i is None
    win.apply_cb()

    mainWin.warnEditingWithCca_df.assert_not_called()
    win.cancel = False
    win.close()


class _PendingDialog:
    """Post-processing dialog showing a preview not applied yet that
    deleted objects of frame `frame_i` (`valueChanged`)."""
    hasPendingPreview = (
        gui_dialogs_segmentation.PostProcessSegmDialog.hasPendingPreview
    )

    def __init__(self, posData, frame_i):
        self.posData = posData
        self.pendingFrame_i = frame_i
        self.cancel = True
        self.close = Mock(name='close')


def _pending_preview_host(*real, answer=True, preview_frame_i=1):
    host = _Host(
        _lab({1: (2, 8, 2, 8)}), 'askPendingPostProcessData', *real,
        SizeT=3, frame_i=1
    )
    host.postProcessSegmWin = _PendingDialog(host.posData, preview_frame_i)
    calls = []

    def warn(*args, **kwargs):
        calls.append('prompt')
        return answer

    host.warnEditingWithCca_df = Mock(side_effect=warn)
    host.store_data = Mock(side_effect=lambda *a, **k: calls.append('store'))
    return host, calls


@pytest.mark.parametrize('answer', [True, False, 'cancelled'])
def test_unapplied_post_processing_preview_is_asked_about_once(app, answer):
    host, calls = _pending_preview_host(answer=answer)

    proceed = host.askPendingPostProcessData()
    host.askPendingPostProcessData()

    assert proceed is (answer != 'cancelled')
    expected_call = (
        ('Post-process segmentation',),
        {'update_images': False, 'get_cancelled': True, 'from_frame_i': 1}
    )
    assert host.warnEditingWithCca_df.call_args_list[0] == expected_call
    # Cancel: asked again at the next frame change
    assert len(calls) == (2 if answer == 'cancelled' else 1)
    # The preview changed only `posData.lab`
    host.update_rp.assert_called()


@pytest.mark.parametrize('case', ['no dialog', 'no preview', 'other position'])
def test_nothing_to_ask_without_unapplied_preview(app, case):
    host, calls = _pending_preview_host()
    if case == 'no dialog':
        host.postProcessSegmWin = None
    elif case == 'no preview':
        host.postProcessSegmWin.pendingFrame_i = None
    else:
        host.postProcessSegmWin.posData = SimpleNamespace()

    assert host.askPendingPostProcessData() is True

    assert calls == []
    host.update_rp.assert_not_called()


def test_preview_of_another_frame_is_asked_from_its_frame(app):
    """After a frame change with the frames scroll bar (it stores the frame
    without asking), the removal starts from the frame of the preview."""
    host, calls = _pending_preview_host(preview_frame_i=2)

    host.askPendingPostProcessData()

    assert host.warnEditingWithCca_df.call_args.kwargs['from_frame_i'] == 2
    # Not the labels of the preview
    host.update_rp.assert_not_called()


def _navigation_host(*real, answer=True):
    host, calls = _pending_preview_host(*real, answer=answer)
    host.editCcaWidget = None
    host.num_pos = 1
    for name in (
            'askInitCcaFirstFrame', 'askInitLinTreeFirstFrame',
            'warnLostObjects'
        ):
        setattr(host, name, Mock(name=name, return_value=True))
    host.get_data = Mock(return_value=(True, False))
    host.attempt_auto_cca = Mock(return_value=(False, True))
    return host, calls


@pytest.mark.parametrize('cancel', [False, True])
@pytest.mark.parametrize('navigation', ['next_frame', 'prev_frame', 'next_pos'])
def test_navigating_asks_about_unapplied_preview_before_storing(
        app, navigation, cancel
    ):
    """Storing the frame keeps the preview: it used to be stored without
    any prompt (#1317 review). Cancel stays on the frame."""
    host, calls = _navigation_host(
        navigation, answer='cancelled' if cancel else True
    )

    getattr(host, navigation)()

    if cancel:
        assert calls == ['prompt']
        assert host.posData.frame_i == 1
        return
    assert calls[:2] == ['prompt', 'store']
    assert calls.count('prompt') == 1
    if navigation != 'next_pos':
        expected_frame_i = 2 if navigation == 'next_frame' else 0
        assert host.posData.frame_i == expected_frame_i


@pytest.mark.parametrize('lock_tool_on', [False, True])
def test_next_frame_tracking_keeps_the_locked_ids(app, lock_tool_on):
    """The objects drawn with "Lock ID and annotate single object" in the
    frame keep their ID (`trackingKeepLockedIDs`). With the tool on, the
    frame counts as visited with it (reset when it is turned off)."""
    host, calls = _navigation_host('next_frame')
    host.trackingKeepLockedIDs = Mock()
    host.tracking = Mock()
    host.manualAnnotPastButton = SimpleNamespace(isChecked=lambda: lock_tool_on)
    host.manualAnnotState = {'last_tool_i': 1}

    host.next_frame()

    host.trackingKeepLockedIDs.assert_called_once_with()
    host.tracking.assert_not_called()
    assert host.manualAnnotState['last_tool_i'] == (2 if lock_tool_on else 1)


@pytest.mark.parametrize('mode, never_visited, renamed', [
    (SEGM, True, True), (SEGM, False, False),
    ('Cell cycle analysis', True, False),
])
def test_next_frame_renames_hidden_ids_after_tracking_a_new_frame(
        app, mode, never_visited, renamed
    ):
    """The deletion ROIs hide the objects of a frame visited the first
    time with their segmentation IDs, before tracking: tracking can give
    one of them to a shown object (merged when the ROI moves away)."""
    host, calls = _navigation_host('next_frame')
    host.modeComboBox = _Mode(mode)
    host.get_data = Mock(return_value=(True, never_visited))
    steps = Mock()
    host.trackingKeepLockedIDs = steps.track
    host.renameHiddenIDsTakenByTracking = steps.rename
    host.manualAnnotPastButton = SimpleNamespace(isChecked=lambda: False)

    host.next_frame()

    expected = [call.track(), call.rename()] if renamed else [call.track()]
    assert steps.mock_calls == expected


def test_saving_asks_about_unapplied_preview_before_storing(app):
    src = inspect.getsource(G.saveData)
    assert (
        src.index('self.askPendingPostProcessData(')
        < src.index('self.store_data(')
    )


@pytest.mark.parametrize('automatic', [False, True])
def test_segmentation_for_lost_IDs_asks_about_added_objects(app, automatic):
    host = _Host(_lab({1: (2, 8, 2, 8)}), 'SegForLostIDsWorkerFinished')
    host.isApplyingToolsOnNewFrame = automatic
    host.wait_worker_loop = None
    host.segForLostIDsPrevIDs = {1}
    # Lost object 2 segmented
    host.posData.lab[12:18, 12:18] = 2

    host.SegForLostIDsWorkerFinished()

    expected = [] if automatic else [
        ('Segment lost objects', {'update_images': False})
    ]
    assert host.prompts() == expected


@pytest.mark.parametrize('copied', [0, 2])
def test_copying_all_lost_objects_asks_from_the_current_frame(app, copied):
    host = _Host(
        _lab({1: (2, 8, 2, 8)}), 'copyAllLostObjects', SizeT=4, frame_i=1
    )

    def copy_all(*args):
        host.numCopiedLostObjects += copied

    host._copyAllLostObjects = Mock(side_effect=copy_all)

    host.copyAllLostObjects(2, 50)

    host._copyAllLostObjects.assert_called_once_with(2, 50)
    expected = [(
        'Copy lost objects', {'from_frame_i': 1, 'update_images': False}
    )]
    assert host.prompts() == (expected if copied else [])


def test_copying_a_lost_object_is_counted(app):
    host = _Host(_lab({1: (2, 8, 2, 8)}), 'copyLostObjectMask')
    host.set_2Dlab = Mock()
    host.numCopiedLostObjects = 0
    host.lostObjImage = _lab({5: (12, 18, 12, 18)})

    host.copyLostObjectMask(5)
    host.copyLostObjectMask(5)

    assert host.numCopiedLostObjects == 1
    assert (host.posData.lab[12:18, 12:18] == 5).all()


class _ReinitWarning:
    """Fake `myMessageBox` recording the texts, answering `cancel`."""
    texts = []
    cancel = False

    def __init__(self, *args, **kwargs):
        pass

    def warning(self, parent, title, txt, buttonsTexts=None, **kwargs):
        type(self).texts.append(txt)
        self.cancel = type(self).cancel


def _resegmenting_host(
        monkeypatch, *real, cancel=False, hasData=True, SizeT=5, frame_i=3
    ):
    """Host running `real` with the real warning about the re-initialization
    and the data (`askReinitLastSegmFrameRemoveData`, answered by
    `_ReinitWarning`) and the real last steps before segmenting
    (`prepareResegmentingFrames`); `calls` records the steps that change
    the data, in order."""
    monkeypatch.setattr(_ReinitWarning, 'texts', [])
    monkeypatch.setattr(_ReinitWarning, 'cancel', cancel)
    monkeypatch.setattr(widgets_message_box, 'myMessageBox', _ReinitWarning)
    monkeypatch.setattr(dialogs_generic, 'QDialogWorkerProgress', Mock())
    host = _Host(
        _lab({1: (2, 8, 2, 8)}), *real, 'askReinitLastSegmFrameRemoveData',
        'warnReinitLastSegmFrame', 'prepareResegmentingFrames',
        SizeT=SizeT, frame_i=frame_i
    )
    host.segmVideoModel = None
    host.hasDataFromFrame = Mock(return_value=hasData)
    calls = []
    host.store_data = Mock(side_effect=lambda *a, **k: calls.append('store'))
    host.extendSegmDataIfNeeded = Mock(
        side_effect=lambda *a, **k: calls.append('extend')
    )
    host.removeDataFromFrame = Mock(
        side_effect=lambda *a, **k: calls.append(('remove', a, k))
    )
    host.reInitLastSegmFrame = Mock(
        side_effect=lambda *a, **k: calls.append(('reinit', k))
    )
    return host, calls


def _resegmenting_steps(from_frame_i, removeData=True):
    remove = [('remove', (from_frame_i,), {'scope': 'ids'})]
    return [
        'extend',
        *(remove if removeData else []),
        (
            'reinit',
            {'from_frame_i': from_frame_i, 'updateImages': False, 'force': True}
        ),
    ]


@pytest.mark.parametrize(
    'cancel, hasData', [(False, True), (True, True), (False, False)]
)
def test_video_segmentation_asks_once_and_removes_before_reinit(
        app, monkeypatch, cancel, hasData
    ):
    """One warning for the re-initialization and the data (it used to be
    two), Cancel stops the segmentation, the data are removed only once
    the segmentation starts, before the re-initialization."""
    host, calls = _resegmenting_host(
        monkeypatch, 'repeatSegmVideo', cancel=cancel, hasData=hasData
    )
    monkeypatch.setattr(dialogs_model_selection, 'downloadModel', Mock())
    monkeypatch.setattr(segm_models, 'log_segm_params', Mock())
    monkeypatch.setattr(
        model_installs, 'check_gpu_requested_segm_model',
        Mock(return_value=False)
    )
    monkeypatch.setattr(
        model_installs, 'check_gpu_available', Mock(return_value=True)
    )
    monkeypatch.setattr(gui_main_segmentation, 'QThread', Mock())
    monkeypatch.setattr(
        gui_main_segmentation.gui_workers_segmentation_tracking,
        'segmVideoWorker', Mock()
    )
    host.modelNames = ['cellpose']
    host.prepareModelExecution = Mock(return_value=({}, {}, ''))
    host.initSegmModelParams = Mock(return_value=SimpleNamespace(
        standardPostProcessKwargs={}, customPostProcessFeatures={},
        customPostProcessGroupedFeatures={}, applyPostProcessing=False,
        preproc_recipe=None, init_kwargs={}, model_kwargs={},
        secondChannelName=None
    ))
    host.getModelExecution = Mock()
    host.initSegmModel = Mock(return_value=Mock())

    host.repeatSegmVideo('cellpose', 2, 5)

    (txt,) = _ReinitWarning.texts
    assert 'number 2' in txt
    assert ('will be' in txt and 'removed' in txt) is hasData
    host.hasDataFromFrame.assert_called_once_with(1, scope='ids')
    if cancel:
        assert calls == []
        cancel_preparation = (
            host.getModelExecution.return_value.cancel_preparation
        )
        cancel_preparation.assert_called_once()
        host.initSegmModel.assert_not_called()
        return
    assert calls == _resegmenting_steps(1, removeData=hasData)
    gui_main_segmentation.QThread.return_value.start.assert_called_once()


@pytest.mark.parametrize('cancel', [False, True])
@pytest.mark.parametrize(
    'startFrameNum, from_frame_i',
    # Never from after the current frame (index 2)
    [(5, 2), (2, 1)]
)
def test_magic_prompts_on_frames_asks_once_from_first_frame(
        app, monkeypatch, startFrameNum, from_frame_i, cancel
    ):
    host, calls = _resegmenting_host(
        monkeypatch, '_magicPromptsSegmentStack', cancel=cancel, SizeT=6,
        frame_i=2
    )
    host.magicPromptsEnsureBrushStrokesTrained = Mock(return_value=True)
    framesWin = SimpleNamespace(
        exec_=Mock(), cancel=False, startFrame=startFrameNum, stopFrame=6
    )
    monkeypatch.setattr(
        gui_main_magic_prompts.gui_dialogs_segmentation,
        'startStopFramesDialog', Mock(return_value=framesWin)
    )
    monkeypatch.setattr(gui_main_magic_prompts, 'QThread', Mock())
    monkeypatch.setattr(
        gui_main_magic_prompts.gui_workers_segmentation_tracking,
        'MagicPromptsSegmStackWorker', Mock()
    )
    host.getBrushStrokesAnnotShape = Mock(return_value=SHAPE)
    toolbar = SimpleNamespace(
        model_name='model', model=Mock(), model_segment_kwargs={}
    )

    host._magicPromptsSegmentStack(toolbar)

    assert len(_ReinitWarning.texts) == 1
    host.hasDataFromFrame.assert_called_once_with(from_frame_i, scope='ids')
    if cancel:
        assert calls == []
        gui_main_magic_prompts.QThread.assert_not_called()
        return
    assert calls == ['store', *_resegmenting_steps(from_frame_i)]
    gui_main_magic_prompts.QThread.return_value.start.assert_called_once()


@pytest.mark.parametrize('result', ['new object', 'same masks'])
def test_magic_prompts_on_the_current_frame(app, monkeypatch, result):
    """Selected result of the promptable model (`imshow` window): asked
    with scope 'ids' when it changed the masks."""
    lab = _lab({1: (2, 8, 2, 8)})
    host = _Host(lab.copy(), 'magicPromptsWorkerFinished')
    host.magicPromptsWorkerLoop = Mock()
    host.posData.img_data = [np.zeros(SHAPE)]
    # The user selects the new masks
    monkeypatch.setattr(
        cellacdc.plot, 'imshow',
        Mock(return_value=SimpleNamespace(selected_idx=1))
    )
    lab_new = lab.copy()
    if result != 'same masks':
        lab_new = _lab({1: (2, 8, 2, 8), 2: (12, 18, 12, 18)})

    host.magicPromptsWorkerFinished((lab_new, lab_new, lab_new))

    assert np.array_equal(host.posData.lab, lab_new)
    if result == 'new object':
        assert host.prompts() == [('Segment with magic prompts', {})]
    else:
        assert host.prompts() == []
        host.updateAllImages.assert_called_once()


@pytest.mark.parametrize('selected', ['new', 'union', 'intersection'])
def test_magic_prompts_on_zoom_apply_the_whole_result(
        app, monkeypatch, selected
    ):
    """"Compute on zoom" (PR #1387 manual test): object 1 is segmented
    again in a zoom with a mask that differs from the old one. "New masks"
    replace object 1 entirely (its old pixels go, also outside of the
    zoom), "Intersection" removes the pixels outside of the overlaps. The
    other objects stay where the new masks do not cover them, and keep
    all their pixels with "Union" (the new pixels outside of the old
    objects go to object 1, which the new mask overlaps most)."""
    # Object 1 extends beyond the zoom (columns 2-8 are outside of it),
    # object 2 is outside of it and object 3 is partly covered by the new
    # mask of object 1
    lab = _lab({1: (2, 10, 2, 12), 2: (2, 8, 30, 36), 3: (14, 20, 14, 20)})
    zoom_slice = (slice(0, 24), slice(8, 24))
    model_out = np.zeros(SHAPE, np.uint32)
    model_out[6:15, 10:18] = 1
    results = prompt_utils.insert_model_output_into_labels(lab, model_out)

    host = _Host(lab.copy(), 'magicPromptsWorkerFinished')
    host.magicPromptsWorkerLoop = Mock()
    host.posData.img_data = [np.zeros(SHAPE)]
    selected_idx = ('new', 'union', 'intersection').index(selected) + 1
    overlays = []

    def imshow(*images, labels_overlays, **kwargs):
        # Copies: the original masks are a view of the edited labels
        overlays.extend(overlay.copy() for overlay in labels_overlays)
        return SimpleNamespace(selected_idx=selected_idx)

    monkeypatch.setattr(cellacdc.plot, 'imshow', imshow)

    host.magicPromptsWorkerFinished(results, zoom_slice=zoom_slice)

    # The preview also shows the part of object 1 outside of the zoom,
    # which "New masks" remove
    assert np.array_equal(overlays[0], lab[:, 2:24])
    out = host.posData.lab
    old_1, new_1 = lab == 1, model_out == 1
    if selected == 'new':
        assert np.array_equal(out == 1, new_1)
        assert np.array_equal(out == 3, (lab == 3) & ~new_1)
    elif selected == 'union':
        assert np.array_equal(out == 1, old_1 | (new_1 & (lab == 0)))
        assert np.array_equal(out == 3, lab == 3)
    else:
        assert np.array_equal(out == 1, old_1 & new_1)
        # Every old object overlapped by the new mask keeps only the overlap
        assert np.array_equal(out == 3, (lab == 3) & new_1)
    assert np.array_equal(out == 2, lab == 2)
    assert set(np.unique(out)) <= {0, 1, 2, 3}
    assert host.prompts() == [('Segment with magic prompts', {})]


@pytest.mark.parametrize('selected', ['new', 'intersection'])
def test_magic_prompts_keep_3D_objects_on_the_z_slices_not_segmented(
        app, monkeypatch, selected
    ):
    """With 3D masks the promptable models segment only the z-slices with
    prompts: "New masks" and "Intersection" change object 1 only on the
    z-slice segmented again (review of the fix for the PR #1387 manual
    test)."""
    lab = np.zeros((3, *SHAPE), np.uint32)
    lab[:, 2:10, 2:12] = 1
    model_out = np.zeros_like(lab)
    model_out[1, 6:16, 8:18] = 1
    results = prompt_utils.insert_model_output_into_labels(lab, model_out)

    host = _Host(lab.copy(), 'magicPromptsWorkerFinished')
    host.isSegm3D = True
    host.magicPromptsWorkerLoop = Mock()
    host.posData.img_data = [np.zeros(lab.shape)]
    selected_idx = 1 if selected == 'new' else 3
    monkeypatch.setattr(
        cellacdc.plot, 'imshow',
        Mock(return_value=SimpleNamespace(selected_idx=selected_idx))
    )

    host.magicPromptsWorkerFinished(results)

    out = host.posData.lab
    assert np.array_equal(out[[0, 2]], lab[[0, 2]])
    if selected == 'new':
        assert np.array_equal(out[1] == 1, model_out[1] == 1)
    else:
        assert np.array_equal(out[1] == 1, (lab[1] == 1) & (model_out[1] == 1))


@pytest.mark.parametrize('gap', [True, False])
def test_interpolating_an_object_in_z_asks_about_its_shape(
        app, monkeypatch, gap
    ):
    """Nothing asked if no z-slice between the labelled ones was empty."""
    monkeypatch.setattr(gui_main_drawing_tools, 'QTimer', Mock())
    lab = np.zeros((3, *SHAPE), np.uint32)
    lab[0, 2:8, 2:8] = 1
    lab[2 if gap else 1, 2:8, 2:8] = 1
    host = _Host(lab, 'interpZConfirmTriggered')
    host.isSegm3D = True
    host.editIDspinbox = SimpleNamespace(value=lambda: 1, setValue=Mock())

    host.interpZConfirmTriggered()

    assert bool((host.posData.lab[:, 2:8, 2:8] == 1).all()) is gap
    if gap:
        assert host.prompts() == [
            ('Interpolate object in z', {'scope': 'shape'})
        ]
    else:
        assert host.prompts() == []
        host.updateAllImages.assert_called_once()
