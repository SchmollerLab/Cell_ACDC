"""Edits of the main GUI applied to other frames (deletion ROIs, Edit ID
in future frames) and the shown frame: they set `posData.frame_i` to each
edited frame, where `update_rp` points `currentLab2D` and the overlay masks
to that frame's labels, so they must load the shown frame back with
`backToFrameAfterEditingOthers` (else e.g. the preview of the next deletion
ROI drag, `delROIstartedMoving` / `delROImoving` -> `updateROIpreview`,
hid the objects of another frame).

The real `guiWin` methods run on a stub host (no main window); stored
frames are kept by simple `store_data` / `get_data` fakes.
"""
from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pyqtgraph as pg
import pytest
from qtpy.QtWidgets import QApplication, QScrollBar

from cellacdc import regionprops as acdc_regionprops
from cellacdc.gui.main_window import (
    exports as gui_main_exports,
    frame_data as gui_main_frame_data,
    drawing_tools as gui_main_drawing_tools,
    frame_navigation as gui_main_frame_navigation,
    object_editing as gui_main_object_editing,
    rois as gui_main_rois,
    segmentation as gui_main_segmentation,
    tracking as gui_main_tracking,
    window as gui_window,
)
from cellacdc.gui.workers import (
    segmentation_tracking as gui_workers_segmentation_tracking,
)
from cellacdc.shared.widgets import plot_items as widgets_plot_items

pytestmark = pytest.mark.gui

# Modules of the tested methods (`tests/related_tests.py`)
COVERED_MODULES = (
    gui_main_drawing_tools, gui_main_exports, gui_main_frame_data,
    gui_main_frame_navigation, gui_main_object_editing, gui_main_rois,
    gui_main_segmentation, gui_main_tracking,
    gui_workers_segmentation_tracking,
)

G = gui_window.guiWin
SHAPE = (20, 30)
REAL_METHODS = (
    'addRoiToDelRoiInfo', 'updateDelROIinFutureFrames',
    'removeDelROIFromFutureFrames', 'backToFrameAfterEditingOthers',
    'applyDelROI', 'update_rp', 'changeIDfutureFrames', '_changeIDhelper',
    'delROIstartedMoving', 'delROImoving', 'updateROIpreview',
    '_getROIDelIDs', 'getRoiCoords', 'getRoiPixelCoords', 'rpCurr2D',
    'get_2Dlab', 'createDelROI', 'setBrushID', 'maxDelROIsHiddenID',
    'renameHiddenIDsTaken', 'renameHiddenIDsTakenByTracking',
)


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def _lab(boxes):
    lab = np.zeros(SHAPE, np.uint32)
    for ID, box in boxes.items():
        lab[box] = ID
    return lab


class _Host:
    """Stub `guiWin` showing frame 0 of one position (2D segmentation).
    Frames not in `visited` have no stored labels (never visited)."""

    def __init__(self, labs, visited=None):
        posData = SimpleNamespace(
            frame_i=0, SizeT=len(labs), segm_data=np.array(labs),
            binnedIDs=set(), ripIDs=set(), allData_li=[],
            whitelist=None, editID_info=[],
        )
        for i, lab in enumerate(labs):
            isVisited = visited is None or i in visited
            posData.allData_li.append({
                'labels': lab.copy() if isVisited else None,
                # Cached at loading also for frames never visited
                'regionprops': acdc_regionprops.acdcRegionprops(lab),
                'delROIs_info': {
                    'rois': [], 'state': [], 'delMasks': [],
                    'delMasksCoords': [], 'delIDsROI': []
                },
                'lockedIDs': set(),
            })
        self.data = [posData]
        self.pos_i = 0
        self.isSegm3D = False
        self.isSnapshot = False
        self.onlyTracking = False
        self.whitelistOriginalIDs = None
        self.draggingDelROI = False
        self._acdc_regionprops = acdc_regionprops
        self._acdcRegionProps = acdc_regionprops.acdcRegionprops
        self.isContoursChecked = lambda ax: False
        self.isOverlaySegmMaskChecked = lambda ax: False
        self.labelsGrad = SimpleNamespace(
            showLabelsImgAction=SimpleNamespace(isChecked=lambda: False)
        )
        self.app = Mock()
        self.ax1 = Mock()
        self.ax2 = Mock()
        self.update_rp_metadata = Mock()
        self.getTrackedLostIDs = Mock(return_value=set())
        self.whitelistPropagateIDs = Mock()
        self.whitelistIDsUpdateText = Mock()
        # Labels shown by the segmentation masks overlay
        self.overlayLabs = []
        self.setOverlaySegmMasks = Mock(
            side_effect=lambda: self.overlayLabs.append(
                self.currentLab2D.copy()
            )
        )
        for name in REAL_METHODS:
            func = getattr(G, name)
            setattr(
                self, name, MethodType(getattr(func, '__wrapped__', func), self)
            )
        self.get_data()
        # As `setImageImg2`
        self.currentLab2D = self.get_2Dlab(posData.lab, force_z=False)

    @property
    def posData(self):
        return self.data[0]

    def store_data(self, *args, **kwargs):
        stored = self.posData.allData_li[self.posData.frame_i]
        stored['labels'] = self.posData.lab.copy()
        stored['regionprops'] = self.posData.rp

    def get_data(self, *args, **kwargs):
        posData = self.posData
        stored = posData.allData_li[posData.frame_i]
        if stored['labels'] is None:
            posData.lab = posData.segm_data[posData.frame_i].copy()
        else:
            posData.lab = stored['labels'].copy()
        posData.rp = stored['regionprops']
        posData.IDs = posData.rp.IDs

    def drag(self, roi, x, y):
        self.delROIstartedMoving(roi)
        roi.setPos((x, y))
        self.delROImoving(roi)

    def assertShowsFrame0(self):
        frame0 = self.posData.allData_li[0]['labels']
        np.testing.assert_array_equal(self.currentLab2D, frame0)
        np.testing.assert_array_equal(self.overlayLabs[-1], frame0)
        self.whitelistIDsUpdateText.assert_called()


def _roi():
    # Over an empty area of every frame
    return pg.ROI((12, 0), (4, 4))


@pytest.mark.parametrize(
    'updateFutureFrames',
    ['updateDelROIinFutureFrames', 'removeDelROIFromFutureFrames']
)
def test_preview_after_updating_future_frames_shows_the_current_frame(
        app, updateFutureFrames
    ):
    """The next drag previewed the IDs of the future frame and failed on
    those missing from the current one (ID 7, PR #1357 review)."""
    frame0 = _lab({1: np.s_[2:8, 2:8], 2: np.s_[10:16, 20:26]})
    frame1 = _lab({1: np.s_[2:8, 2:8], 7: np.s_[10:16, 20:26]})
    host = _Host([frame0, frame1])
    roi = _roi()
    host.addRoiToDelRoiInfo(roi)

    getattr(host, updateFutureFrames)(roi)
    host.drag(roi, 20, 10)

    np.testing.assert_array_equal(host.overlayLabs[-1], frame0)
    assert set(host.delROIpreviewDelIDsObjDict) == {2}
    np.testing.assert_array_equal(
        host.currentLab2D, _lab({1: np.s_[2:8, 2:8]})
    )


def test_edit_id_in_future_frames_shows_the_current_frame(app):
    frame0 = _lab({1: np.s_[2:8, 2:8], 2: np.s_[10:16, 20:26]})
    frame1 = _lab({1: np.s_[2:8, 12:18], 2: np.s_[10:16, 20:26]})
    host = _Host([frame0, frame1])
    # As `editID_cb`: the shown frame was edited before
    host.posData.lab[host.posData.lab == 1] = 3
    host.update_rp()

    host.changeIDfutureFrames(1, [(1, 3)], False)

    assert set(np.unique(host.posData.allData_li[1]['labels'])) == {0, 2, 3}
    host.assertShowsFrame0()
    np.testing.assert_array_equal(host.currentLab2D, frame0 + 2*(frame0 == 1))


def test_removing_a_roi_restores_unvisited_frames_without_visiting_them(app):
    """Frames never visited keep the objects deleted by a saved ROI in the
    segmentation data (`loadData.loadROIInfo`): restored there, without
    loading them (they would count as visited, e.g. for saving)."""
    deleted = np.s_[10:16, 20:26]
    frames = [_lab({1: np.s_[2:8, 2:8]}) for _ in range(4)]
    host = _Host(frames, visited={0, 1})
    roi = _roi()
    host.addRoiToDelRoiInfo(roi)
    # Object 5 deleted by the ROI in frames 1 (visited) and 2 (unvisited)
    for i in (1, 2):
        info = host.posData.allData_li[i]['delROIs_info']
        info['delIDsROI'][0] = [5]
        info['delMasks'][0] = [np.ones((6, 6), bool)]
        info['delMasksCoords'][0] = [deleted]

    host.removeDelROIFromFutureFrames(roi)

    restored = _lab({1: np.s_[2:8, 2:8], 5: deleted})
    allData_li = host.posData.allData_li
    np.testing.assert_array_equal(allData_li[1]['labels'], restored)
    np.testing.assert_array_equal(host.posData.segm_data[2], restored)
    assert allData_li[2]['labels'] is None
    assert allData_li[3]['labels'] is None
    assert allData_li[2]['regionprops'].IDs_set == {1, 5}
    assert all(not frame['delROIs_info']['rois'] for frame in allData_li[1:])
    host.assertShowsFrame0()


def _reset_host():
    """Frames 0-2 visited with a ROI deleting object 5, frame 1 shown."""
    deleted = np.s_[0:3, 13:15]  # touched by the ROI
    frames = [_lab({1: np.s_[2:8, 2:8], 5: deleted}) for _ in range(4)]
    host = _Host(frames, visited={0, 1, 2})
    posData = host.posData
    roi = _roi()
    host.addRoiToDelRoiInfo(roi)
    for i in (2, 0, 1):
        posData.frame_i = i
        host.get_data()
        host.applyDelROI(roi, update_img=False)
        host.store_data()
    posData.last_tracked_i = 2
    posData.tracked_lost_centroids = {}
    posData.acdcTracker2stepsAnnotInfo = {}
    posData.acdc_df = None
    for name in (
            'updateLastCheckedFrameWidgets', 'navigateScrollBar',
            'navSpinBox', 'removeAlldelROIsCurrentFrame', 'updateAllImages',
            'extendSegmDataIfNeeded', 'removeDataFromFrame'
        ):
        setattr(host, name, Mock(name=name))
    for name in ('reInitLastSegmFrame', 'prepareResegmentingFrames'):
        setattr(host, name, MethodType(getattr(G, name), host))
    return host, roi


def test_reset_last_segmented_frame_keeps_the_deletion_rois(app):
    """"Reset last segmented frame" (also "Apply and re-initialize" of the
    future frames prompt) dropped the deletion ROIs of the shown frame and
    of the later ones, also from the view."""
    host, roi = _reset_host()
    posData = host.posData

    host.reInitLastSegmFrame(force=True)  # as the button, on frame 1

    allData_li = posData.allData_li
    without_deleted = _lab({1: np.s_[2:8, 2:8]})
    for i in (1, 2):
        assert allData_li[i]['labels'] is None
        np.testing.assert_array_equal(posData.segm_data[i], without_deleted)
        assert allData_li[i]['delROIs_info']['rois'] == [roi]
    assert allData_li[0]['delROIs_info']['rois'] == [roi]
    host.removeAlldelROIsCurrentFrame.assert_not_called()

    # Visited again: the ROI keeps the object deleted, moved away it
    # restores it
    posData.frame_i = 2
    host.get_data()
    host.applyDelROI(roi, update_img=False)
    assert set(np.unique(posData.lab)) == {0, 1}
    assert allData_li[2]['delROIs_info']['delIDsROI'] == [[5]]
    roi.setPos((0, 12))
    host.applyDelROI(roi, update_img=False)
    assert set(np.unique(posData.lab)) == {0, 1, 5}


@pytest.mark.parametrize('reset_first', [False, True])
def test_segmenting_frames_again_drops_their_deletion_rois(app, reset_first):
    """The new masks make the ROIs' backups of the deleted objects wrong:
    a backup restored on a visit cut pixels of new objects. Also the frames
    left not visited by a reset before (the reset keeps their ROIs)."""
    host, roi = _reset_host()
    posData = host.posData
    if reset_first:
        host.reInitLastSegmFrame(force=True)

    host.prepareResegmentingFrames(1, 3, False)

    rois = [data['delROIs_info']['rois'] for data in posData.allData_li]
    assert rois == [[roi], [], [], [roi]]
    host.removeAlldelROIsCurrentFrame.assert_called_once_with()


def test_segmenting_later_frames_keeps_the_shown_frame_rois(app):
    """Magic prompts reset from the shown frame (1) but segment from a
    later one (3): the frames in between keep their masks and ROIs."""
    host, roi = _reset_host()

    host.prepareResegmentingFrames(1, 4, False, startFrame_i=3)

    rois = [data['delROIs_info']['rois'] for data in host.posData.allData_li]
    assert rois == [[roi], [roi], [roi], []]
    host.removeAlldelROIsCurrentFrame.assert_not_called()


def _jump_host():
    """Frame 2 shown with ROI A (frames 2-3), ROI B only on frame 0, on a
    real left image (the right one is hidden)."""
    frames = [_lab({1: np.s_[2:8, 2:8]}) for _ in range(4)]
    host = _Host(frames)
    posData = host.posData
    host.ax1 = widgets_plot_items.MainPlotItem()
    host.ax2 = widgets_plot_items.MainPlotItem()
    host.isSnapshot = False
    host.modeComboBox = SimpleNamespace(
        currentText=lambda: 'Segmentation and Tracking'
    )
    host.navigateScrollBar = QScrollBar()
    host.navigateScrollBar.setRange(1, 4)
    host.navigateScrollBarStartedMoving = True
    for name in (
            'updateLostNewCurrentIDs', 'updateAllImages', 'update3DViewer',
            'updateFramePosLabel', 'updateViewerWindow', 'updateScrollbars',
            'updateHighlightedAxis', 'updateTimestampFrame',
            'resetNavigateFramesScrollbar'
        ):
        setattr(host, name, Mock(name=name))
    for name in (
            'showDelROIsOfFrame', 'removeAlldelROIsCurrentFrame',
            'addExistingDelROIs', 'setDelRoiState', 'createDelROI',
            'createDelPolyLineRoi', 'framesScrollBarMoved',
            'framesScrollBarReleased', 'goToFrameNumber',
            'restorePrevFrameIfNotProceed', 'exportToVideoFinished', 'findID'
        ):
        setattr(host, name, MethodType(getattr(G, name), host))
    get_data = host.get_data
    host.get_data = lambda *args, **kwargs: (get_data(), (True, False))[1]
    host.delROImovingFinished = Mock(name='delROImovingFinished')
    # As the GUI creates them (connected to the ROI slots)
    (roiA, roiA.key), (roiB, roiB.key) = (
        host.createDelROI(xl=12, yb=0, w=4, h=4),
        host.createDelROI(xl=0, yb=10, w=4, h=4)
    )
    info = posData.allData_li[0]['delROIs_info']
    info['rois'].append(roiB)
    info['state'].append(roiB.getState())
    for key in ('delMasks', 'delMasksCoords', 'delIDsROI'):
        info[key].append([])
    posData.frame_i = 2
    host.addRoiToDelRoiInfo(roiA)
    host.get_data()
    host.addExistingDelROIs()
    return host, roiA, roiB


def _jump(host, jump):
    """Go from the shown frame 2 to frame 0 (n. 1)"""
    if jump == 'scroll bar released':
        host.navigateScrollBar.setSliderPosition(1)
        host.framesScrollBarReleased()
    elif jump == 'scroll bar dragged':
        host.framesScrollBarMoved(1)
    elif jump == 'go to frame':
        host.goToFrameNumber(1)
    elif jump == 'end of video export':
        # Back to the frame where the export started
        host.progressWin = Mock()
        host.exportToVideoPreferences = {'is_timelapse': True}
        host.exportToVideoNavVarIdxToRestore = 0
        host.isTransparent = True
        host.navSpinBox = Mock()
        host.setDisabled = Mock()
        host.removeExportVideoPngFolder = Mock()
        host.exportToVideoFinished(True)
    else:  # ID search, found in frame 0
        host.posData.lost_IDs = []
        host.logger = Mock()
        host.startSearchIDworker = Mock(return_value=0)
        host.askGoToFrameFoundID = Mock(return_value=True)
        host.goToObjectID = Mock()
        host.findID(ID=9)


@pytest.mark.parametrize('jump', [
    'scroll bar released', 'scroll bar dragged', 'go to frame',
    'end of video export', 'ID search'
])
def test_jumping_to_a_frame_shows_its_deletion_rois(
        app, monkeypatch, jump
    ):
    """The ROIs of the frame left stayed on the view (and those of the new
    frame were missing) after a jump with the scroll bar or the spin box,
    to a frame found by the cell cycle checker, ...: only `next_frame` and
    `prev_frame` updated them."""
    monkeypatch.setattr(gui_main_exports, 'gui_dialogs_data_io', Mock())
    monkeypatch.setattr(gui_main_exports, 'QTimer', Mock())
    host, roiA, roiB = _jump_host()
    assert host.ax1.isDelRoiItemPresent(roiA)

    _jump(host, jump)

    assert host.posData.frame_i == 0
    assert host.ax1.isDelRoiItemPresent(roiB)
    assert not host.ax1.isDelRoiItemPresent(roiA)
    assert roiA not in host.ax1.items


@pytest.mark.parametrize('mode', ['Viewer', 'Cell cycle analysis'])
def test_jumping_in_other_modes_shows_no_deletion_rois(app, mode):
    """The other modes hide the deletion ROIs (`changeMode`)."""
    host, roiA, roiB = _jump_host()
    host.modeComboBox = SimpleNamespace(currentText=lambda: mode)

    _jump(host, 'scroll bar released')

    assert not host.ax1.isDelRoiItemPresent(roiA)
    assert not host.ax1.isDelRoiItemPresent(roiB)


@pytest.mark.parametrize('drawing', [True, False])
def test_jumping_drops_a_poly_line_roi_being_drawn(app, drawing):
    """Its drawing state stayed: the next click added a point to None. A
    finished poly-line (moved on a later frame, `_createROIfromState`)
    leaves the ruler alone."""
    host, roiA, roiB = _jump_host()
    host.ax1_rulerPlotItem = Mock(name='ax1_rulerPlotItem')
    host.ax1_rulerAnchorsItem = Mock(name='ax1_rulerAnchorsItem')
    host.startPointPolyLineItem = pg.ScatterPlotItem()
    host.createDelPolyLineRoi()
    polyLineRoi = host.polyLineRoi
    host.tempSegmentON = True  # also set by the ruler tool
    if drawing:  # first click
        host.startPointPolyLineItem.setData([5], [5])

    _jump(host, 'scroll bar released')

    assert host.polyLineRoi is None
    assert host.tempSegmentON is not drawing
    assert len(host.startPointPolyLineItem.getData()[0]) == 0
    assert host.ax1_rulerPlotItem.setData.called is drawing
    assert polyLineRoi not in host.ax1.items


class _PositionsHost(_Host):
    """Snapshots: the frame of the shown Position"""

    @property
    def posData(self):
        return self.data[self.pos_i]


def test_changing_position_shows_its_deletion_rois(app):
    """Snapshots: a ROI of Position 1 stayed on view while dragging the
    scroll bar to Position 2, and it was never shown again on Position 1
    (`updatePos` only removed the ROIs)."""
    lab = _lab({1: np.s_[2:8, 2:8]})
    host = _PositionsHost([lab])
    host.data.append(_Host([lab]).posData)
    host.ax1 = widgets_plot_items.MainPlotItem()
    host.ax2 = widgets_plot_items.MainPlotItem()
    host.isSnapshot = True
    host.modeComboBox = SimpleNamespace(currentText=lambda: 'Snapshot')
    host.navigateScrollBarStartedMoving = False
    host.delROImovingFinished = Mock(name='delROImovingFinished')
    for name in (
            'updateFramePosLabel', 'updateAllImages', 'setStatusBarLabel',
            'clearUndoQueue', 'brushStrokesSelectCellsToolbar',
            'checkManageVersions', 'resetManualBackgroundItems',
            'pointsLayerLoadedDfsToData', 'flushDirtyPointsLayersAutosave',
            'initContoursImage', 'initTextAnnot', 'postProcessing',
            'updateScrollbars', 'updatePreprocessPreview',
            'updateCombineChannelsPreview', 'computeSegm', 'zoomOut',
            'restartZoomAutoPilot', 'initManualBackgroundObject',
            'updateObjectCounts', 'updateItemsMousePos'
        ):
        setattr(host, name, Mock(name=name))
    for name in (
            'showDelROIsOfFrame', 'removeAlldelROIsCurrentFrame',
            'addExistingDelROIs', 'setDelRoiState', 'createDelROI',
            'PosScrollBarMoved', 'updatePos'
        ):
        setattr(host, name, MethodType(getattr(G, name), host))
    get_data = host.get_data
    host.get_data = lambda *args, **kwargs: (get_data(), (True, False))[1]
    roi, roi.key = host.createDelROI(xl=12, yb=0, w=4, h=4)
    host.addRoiToDelRoiInfo(roi)  # Position 1 only (one frame)
    host.addExistingDelROIs()

    host.PosScrollBarMoved(2)

    assert not host.ax1.isDelRoiItemPresent(roi)

    host.pos_i = 0  # as `prev_pos`
    host.updatePos()

    assert host.ax1.isDelRoiItemPresent(roi)


@pytest.mark.parametrize('viewRange', [
    # Zoomed out of the image (e.g. after the toolbar row emptied)
    ([-500.0, 900.0], [400.0, 1200.0]),
    ([np.nan, np.nan], [np.nan, np.nan]),
    # Panned so that the image is at the bottom right of the view
    ([25.0, 60.0], [-40.0, 18.0]),
])
def test_new_deletion_roi_is_placed_and_applied_inside_the_image(
        app, viewRange
    ):
    """A new deletion ROI was placed at the top-left corner of the view
    also outside the image, and applying it failed ("operands could not be
    broadcast together with shapes (32,32) (0,32)"): its mask was not
    clipped to the image (32 x 32 ROI on a 20 x 30 image here)."""
    frame0 = _lab({1: np.s_[2:8, 2:8], 2: np.s_[10:16, 20:26]})
    host = _Host([frame0])
    host.ax1.viewRange = Mock(return_value=viewRange)
    host.delROImovingFinished = Mock()
    roi, _ = host.createDelROI()
    x0, y0 = roi.pos()
    assert 0 <= x0 < SHAPE[1] and 0 <= y0 < SHAPE[0]
    host.addRoiToDelRoiInfo(roi)

    host.applyDelROI(roi, update_img=False)

    # The ROI covers the whole image or its bottom-right part
    assert 2 not in host.posData.lab


def test_roi_partly_outside_the_image_deletes_only_inside(app):
    frame0 = _lab({1: np.s_[2:8, 2:8], 2: np.s_[10:16, 20:26]})
    host = _Host([frame0])
    roi = pg.ROI((22, 14), (12, 10))
    host.addRoiToDelRoiInfo(roi)

    host.applyDelROI(roi, update_img=False)

    np.testing.assert_array_equal(
        host.posData.lab, _lab({1: np.s_[2:8, 2:8]})
    )


def test_line_roi_partly_outside_the_image_deletes_only_inside(app):
    """A two-point deletion line (`pg.LineROI`, no `maxBounds`) dragged
    partly above the image failed like the rectangles ("operands could not
    be broadcast together with shapes (10,1) (0,1)")."""
    frame0 = _lab({1: np.s_[2:8, 2:8], 2: np.s_[10:16, 20:26]})
    host = _Host([frame0])
    # Not in a scene: scene coordinates are view coordinates
    host.ax1.vb.mapSceneToView = lambda point: point
    # As `replacePolyLineRoiWithLineRoi`
    roi = pg.LineROI((5, -3), (5, 6), width=0.5)
    roi.removeHandle(2)
    host.addRoiToDelRoiInfo(roi)

    host.applyDelROI(roi, update_img=False)

    np.testing.assert_array_equal(
        host.posData.lab, _lab({2: np.s_[10:16, 20:26]})
    )


HIDDEN = np.s_[0:3, 13:15]  # under `_roi`
HIDDEN_2 = np.s_[1:3, 15:16]  # also under `_roi`
TAKEN = np.s_[15:18, 2:5]
TAKEN_2 = np.s_[15:18, 8:10]
AWAY = (25, 15)  # `_roi` over the background


def _hiding_host(frames, visited=None):
    """Frame 0 shown, with a ROI hiding the objects under `_roi` in every
    visited frame."""
    host = _Host(frames, visited=visited)
    roi = _roi()
    host.addRoiToDelRoiInfo(roi)
    host.applyDelROI(roi, update_img=False)
    host.updateDelROIinFutureFrames(roi)
    return host, roi


def _take(host, region, ID, frame_i=0):
    """Another object gets the hidden ID `ID` in `frame_i` (e.g., tracking,
    Separate, data saved before the fix)."""
    posData = host.posData
    if frame_i == posData.frame_i:
        posData.lab[region] = ID
        host.update_rp()
        host.store_data()
        return
    stored = posData.allData_li[frame_i]
    lab = stored['labels'] if stored['labels'] is not None else (
        posData.segm_data[frame_i]
    )
    lab[region] = ID
    stored['regionprops'] = acdc_regionprops.acdcRegionprops(lab)


def test_new_ids_skip_the_ids_hidden_by_deletion_rois(app):
    """New objects (drawn, or new for tracking) got the highest ID when
    its object was hidden by a deletion ROI (found in manual testing of
    #1413)."""
    host, roi = _hiding_host([_lab({1: np.s_[5:8, 2:8], 2: HIDDEN})])

    assert host.setBrushID(return_val=True) == 3


def test_hidden_object_whose_id_was_taken_comes_back_with_a_new_id(app):
    """Moving the ROI away merged the hidden object with the other object
    that had its ID; moving it back hid both."""
    host, roi = _hiding_host([_lab({1: np.s_[5:8, 2:8], 2: HIDDEN})])
    _take(host, TAKEN, 2)

    roi.setPos(AWAY)
    host.applyDelROI(roi, update_img=False)

    lab = host.posData.lab
    assert (lab[TAKEN] == 2).all() and (lab[HIDDEN] == 3).all()
    assert set(np.unique(lab)) == {0, 1, 2, 3}

    roi.setPos((12, 0))  # back over the restored object
    assert host.applyDelROI(roi, update_img=False) == [3]
    assert (host.posData.lab[TAKEN] == 2).all()


def test_several_hidden_objects_whose_ids_were_taken_get_different_ids(app):
    host, roi = _hiding_host([
        _lab({1: np.s_[5:8, 2:8], 2: HIDDEN, 3: HIDDEN_2})
    ])
    _take(host, TAKEN, 2)
    _take(host, TAKEN_2, 3)

    roi.setPos(AWAY)
    host.applyDelROI(roi, update_img=False)

    lab = host.posData.lab
    restored = {int(lab[HIDDEN][0, 0]), int(lab[HIDDEN_2][0, 0])}
    assert restored == {4, 5}
    assert (lab[TAKEN] == 2).all() and (lab[TAKEN_2] == 3).all()


def test_hidden_object_gets_the_same_new_id_in_every_frame(app):
    frames = [_lab({1: np.s_[5:8, 2:8], 2: HIDDEN}) for _ in range(3)]
    host, roi = _hiding_host(frames)
    for frame_i in range(3):
        _take(host, TAKEN, 2, frame_i=frame_i)

    roi.setPos(AWAY)
    host.applyDelROI(roi, update_img=False)
    host.updateDelROIinFutureFrames(roi)

    allData_li = host.posData.allData_li
    for frame_i in range(3):
        lab = allData_li[frame_i]['labels']
        assert (lab[HIDDEN] == 3).all(), frame_i
        assert (lab[TAKEN] == 2).all(), frame_i


def test_removing_a_roi_gives_a_new_id_in_unvisited_frames(app):
    frames = [_lab({1: np.s_[5:8, 2:8], 2: HIDDEN}) for _ in range(2)]
    host, roi = _hiding_host(frames, visited={0})
    # Frame 1 never visited, with object 2 hidden by a saved ROI
    info = host.posData.allData_li[1]['delROIs_info']
    info['delIDsROI'][0] = [2]
    info['delMasks'][0] = [np.ones((3, 2), bool)]
    info['delMasksCoords'][0] = [HIDDEN]
    host.posData.segm_data[1][HIDDEN] = 0
    _take(host, TAKEN, 2, frame_i=1)

    host.removeDelROIFromFutureFrames(roi)

    lab = host.posData.segm_data[1]
    assert (lab[TAKEN] == 2).all()
    assert (lab[HIDDEN] == 3).all()


def test_ids_given_by_tracking_to_shown_objects_are_renamed_when_hidden(app):
    """On the first visit of a frame the ROIs hide its objects with their
    segmentation IDs, before tracking: tracking then gave one of them to a
    shown object (the likely cause of the report of #1413)."""
    host, roi = _hiding_host([_lab({1: np.s_[5:8, 2:8], 2: HIDDEN})])
    # Tracking gave ID 2 to the shown object
    _take(host, TAKEN, 2)

    host.renameHiddenIDsTakenByTracking()

    info = host.posData.allData_li[0]['delROIs_info']
    assert info['delIDsROI'][0] == [3]


def test_object_hidden_by_the_same_move_keeps_its_id(app):
    """The ROI moves off the hidden object 2 and onto the shown object that
    got ID 2: the one coming back gets a new ID, the one hidden keeps 2."""
    host, roi = _hiding_host([_lab({1: np.s_[5:8, 2:8], 2: HIDDEN})])
    _take(host, TAKEN, 2)

    roi.setPos((2, 15))  # over TAKEN only

    assert host.applyDelROI(roi, update_img=False) == [2]
    assert (host.posData.lab[HIDDEN] == 3).all()


def test_move_that_only_renames_hidden_ids_is_no_edit(app, monkeypatch):
    """Renaming a hidden ID taken by another object changes no label: the
    move asked to remove the data of the next frames."""
    monkeypatch.setattr(gui_main_rois, 'QTimer', Mock())
    host, roi = _hiding_host([_lab({1: np.s_[5:8, 2:8], 2: HIDDEN})])
    _take(host, TAKEN, 2)
    host.warnEditingWithCca_df = Mock()
    host.updateAllImages = Mock()
    host.delROImovingFinished = MethodType(G.delROImovingFinished, host)
    host.draggingDelROI = True
    host.delROIoriginalLab = host.currentLab2D.copy()

    roi.setPos((12, 1))  # still over the hidden object
    host.delROImovingFinished(roi)

    assert host.posData.allData_li[0]['delROIs_info']['delIDsROI'][0] == [3]
    host.warnEditingWithCca_df.assert_not_called()


def test_custom_real_time_trackers_get_ids_above_the_hidden_ones(app):
    """`unique_ID` was None (`setBrushID()` without `return_val`)."""
    host, roi = _hiding_host([_lab({1: np.s_[5:8, 2:8], 2: HIDDEN})])
    host.track_frame_params = {}
    host.realTimeTracker_kwargs = {'unique_ID'}
    host.realTimeTracker = Mock()
    trackFrameCustomTracker = MethodType(G.trackFrameCustomTracker, host)

    trackFrameCustomTracker(None, None, None, None)

    kwargs = host.realTimeTracker.track_frame.call_args.kwargs
    assert kwargs == {'unique_ID': 3}


def test_repeat_tracking_new_ids_skip_the_hidden_ones(app, monkeypatch):
    host, roi = _hiding_host([_lab({1: np.s_[5:8, 2:8], 2: HIDDEN})])
    retrack = Mock(side_effect=lambda video, lab, uniqueID: video)
    monkeypatch.setattr(
        gui_workers_segmentation_tracking.transformation,
        'retrack_based_on_untracked_first_frame', retrack
    )
    host.posData.allIDs = {1}
    host.setAllIDs = Mock()
    worker = SimpleNamespace(
        mainWin=host, posData=host.posData,
        _get_first_untracked_lab=lambda: host.posData.lab,
    )
    relabel = (
        gui_workers_segmentation_tracking.trackingWorker
        ._relabel_first_frame_labels
    )

    relabel(worker, np.ones((1, *SHAPE), np.uint32))

    assert retrack.call_args.kwargs['uniqueID'] == 3
