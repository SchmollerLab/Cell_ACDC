"""GUI pieces of the box prompts of promptable models (e.g., micro-sam)."""
from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from qtpy.QtCore import QPointF, QRect, QRectF, Qt
from qtpy.QtWidgets import QApplication, QMenu

import pyqtgraph as pg

from cellacdc.gui.mixins import widgets as gui_mixin_widgets
from cellacdc.gui.widgets import points_layer_widgets as gui_widgets_points_layer_widgets
from cellacdc.gui.workers import segmentation_tracking as gui_workers_segmentation_tracking
from cellacdc.shared.widgets import plot_items as widgets_plot_items
from cellacdc.shared.workers import base as workers_base
from cellacdc.gui.main_window import magic_prompts as gui_main_magic_prompts
from cellacdc.gui.main_window import prompt_annotations as gui_main_prompt_annotations
from cellacdc.gui.main_window.window import guiWin
from cellacdc.service.client import ModelClient

pytestmark = pytest.mark.gui


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def popped(monkeypatch):
    menus = []
    monkeypatch.setattr(QMenu, 'popup', lambda self, *args: menus.append(self))
    return menus


def _box(app, editable=True):
    return gui_widgets_points_layer_widgets.PromptBoxROI(
        (10, 20), (30, 40), 7, (255, 0, 0),
        maxBounds=QRectF(QRect(0, 0, 100, 100)), editable=editable,
        boxData={'id': 7}
    )


def test_prompt_box_roi(app, popped):
    roi = _box(app)
    assert roi.bbox() == (20, 10, 60, 40)
    assert roi.labelItem.toPlainText() == '7'
    assert len(roi.getHandles()) == 4
    # Resized only with the handles (pyqtgraph Shift+drag ignores maxBounds)
    assert roi.mouseDragHandler.scaleModifier is None and not roi.resizable

    # Only a band centered on the border catches the mouse (no view: band
    # width is 10% of the smallest side)
    shape = roi.shape()
    assert shape.contains(QPointF(-1, 20)) and shape.contains(QPointF(1, 20))
    assert not shape.contains(QPointF(15, 20))
    assert roi.boundingRect().contains(QPointF(-1, 20))

    # Context menu with only the box action
    roi.raiseContextMenu(SimpleNamespace(screenPos=lambda: QPointF(5, 5)))
    assert [a.text() for a in popped[-1].actions()] == [
        'Remove box prompt (ID 7)'
    ]

    # Right-click while moving only cancels the move
    class ClickEvent:
        accepted = False
        def button(self): return Qt.MouseButton.RightButton
        def accept(self): self.accepted = True

    roi.isMoving = True
    roi.preMoveState = roi.getState()
    n_menus = len(popped)
    event = ClickEvent()
    roi.mouseClickEvent(event)
    assert event.accepted and not roi.isMoving and len(popped) == n_menus

    # Alt+drag on a corner handle is left to the view (pan)
    class DragEvent:
        ignored = False
        def isStart(self): return True
        def modifiers(self): return Qt.KeyboardModifier.AltModifier
        def button(self): return Qt.MouseButton.LeftButton
        def ignore(self): self.ignored = True

    state = roi.getState()
    for handle in roi.getHandles():
        assert isinstance(handle, gui_widgets_points_layer_widgets._PromptBoxHandle)
        event = DragEvent()
        handle.mouseDragEvent(event)
        assert event.ignored
    assert roi.getState() == state

    # Not editable: no handles, no menu, not movable, no mouse area
    roi.setEditable(False)
    assert not roi.translatable and not roi.contextMenuEnabled()
    assert not any(handle.isVisible() for handle in roi.getHandles())
    assert roi.shape().isEmpty()
    # pyqtgraph selects the ROI at the start of every left drag
    roi.setSelected(True)
    assert not any(handle.isVisible() for handle in roi.getHandles())
    roi.raiseContextMenu(SimpleNamespace(screenPos=lambda: QPointF(5, 5)))
    assert len(popped) == n_menus


def test_supported_prompt_types_keep_the_current_type(app):
    toolbar = gui_widgets_points_layer_widgets.MagicPromptsToolbar(None)
    toolbar.setSupportedPromptTypes(('point', 'box'))
    assert toolbar.promptType() == 'point'
    toolbar.setPromptType('box')
    # Re-initializing a model with points and boxes keeps the boxes
    toolbar.setSupportedPromptTypes(('point', 'box'))
    assert toolbar.promptType() == 'box'
    # Models without boxes --> first supported type
    toolbar.setSupportedPromptTypes(('point',))
    assert toolbar.promptType() == 'point'
    toolbar.setSupportedPromptTypes(('brush_stroke',))
    assert toolbar.promptType() == 'brush_stroke'
    toolbar.setSupportedPromptTypes(('point', 'box'))
    assert toolbar.promptType() == 'point'


def test_frame_change_keeps_box_prompts(app):
    """Changing frame removes the deletion ROIs of the frame, not the other
    ROIs (box prompts, box being drawn, label ROI)."""
    gui = SimpleNamespace(
        pos_i=0, labelRoiItem=gui_mixin_widgets.ROI((0, 0), (0, 0)),
        data=[SimpleNamespace(
            frame_i=0, allData_li=[{'delROIs_info': {'rois': []}}]
        )],
        ax1=widgets_plot_items.MainPlotItem(), ax2=widgets_plot_items.MainPlotItem(),
    )
    delRoi = pg.ROI((1, 1), (5, 5))
    gui.ax1.addDelRoiItem(delRoi, 'del1')
    delRoi2 = pg.ROI((1, 1), (5, 5))
    gui.ax2.addDelRoiItem(delRoi2, 'del2')
    boxRoi = _box(app)
    gui.ax1.addItem(boxRoi, ignoreBounds=True)
    drawingRoi = gui_mixin_widgets.ROI((20, 20), (3, 3))
    gui.ax1.addItem(drawingRoi)
    gui.ax1.addItem(gui.labelRoiItem)

    guiWin.removeAlldelROIsCurrentFrame(gui)

    assert delRoi not in gui.ax1.items and delRoi2 not in gui.ax2.items
    assert boxRoi in gui.ax1.items and drawingRoi in gui.ax1.items
    assert gui.labelRoiItem in gui.ax1.items

    # Issue #1326: loading switches to "Viewer" mode before the label ROI
    # item exists
    del gui.labelRoiItem
    delRoi3 = pg.ROI((1, 1), (5, 5))
    gui.ax1.addDelRoiItem(delRoi3, 'del3')
    guiWin.removeAlldelROIsCurrentFrame(gui)
    assert delRoi3 not in gui.ax1.items


_BOX_VIEW_METHODS = (
    'drawMagicPromptsBoxes', 'isMagicPromptsBoxViewEditable',
    'isMagicPromptsZsliceView', 'isMagicPrompts2DmasksOfZstack',
    'magicPromptsBoxesZ', 'magicPromptsBoxColor', 'getMagicPromptsBoxes',
    'addMagicPromptsBox', 'storeMagicPromptsBoxesUndo',
    'removeMagicPromptsBoxItems', 'boxPromptsMousePress', 'boxPromptsDragTo',
    'boxPromptsCancelDrag', 'boxPromptsEndDrag', 'hoveredMagicPromptsBox',
    'isMovingMagicPromptsBox', 'magicPromptsBoxMoveStarted',
    'magicPromptsBoxMoved', 'magicPromptsBoxRemoveRequested',
)


def _box_view_window(zProj, masks3D, z=2):
    """Fake `guiWin` with a box of object 1 on z-slices 0 and 2 of a
    z-stack, the box prompt type active"""
    SizeZ, shape = 4, (20, 30)
    lab = np.zeros((SizeZ, *shape) if masks3D else shape, np.uint32)
    boxes = [
        {'id': 1, 'z': zz, 'ymin': 2, 'xmin': 2, 'ymax': 8, 'xmax': 9}
        for zz in (0, 2)
    ]
    # `_Window`: the boxes connect their signals to its methods
    window = _Window(
        data=[SimpleNamespace(SizeZ=SizeZ, frame_i=0, lab=lab)], pos_i=0,
        magicPromptsBoxesData={0: {0: boxes}}, magicPromptsBoxesUndo={},
        magicPromptsBoxItems=[], magicPromptsDrawingBox=None,
        currentLab2D=np.zeros(shape, np.uint32), lut=None,
        ax1=Mock(), logger=Mock(), undoAction=Mock(),
        zProjComboBox=Mock(currentText=Mock(return_value=zProj)),
        zSliceScrollBar=Mock(sliderPosition=Mock(return_value=z)),
        isBoxPromptActive=Mock(return_value=True),
        areMagicPromptsBoxesVisible=Mock(return_value=True),
        magicPromptsPointsLayerButton=Mock(return_value=None),
        getNewBoxPromptId=Mock(return_value=5),
        gui_isHoveringRoiHandle=Mock(return_value=False),
    )
    for name in _BOX_VIEW_METHODS:
        func = getattr(guiWin, name)
        func = getattr(func, '__wrapped__', func)
        setattr(window, name, MethodType(func, window))
    return window


@pytest.mark.parametrize('masks3D', [False, True])
def test_boxes_in_a_projection_editable_only_with_2D_masks(app, masks3D):
    """A projection shows the boxes of every z-slice. With 2D masks the
    model segments the projection and ignores the z-slice of the boxes, so
    they are edited there too (#1432)."""
    window = _box_view_window('max z-projection', masks3D)

    window.drawMagicPromptsBoxes()

    assert len(window.magicPromptsBoxItems) == 2
    assert all(
        roi.isEditable() is not masks3D for roi in window.magicPromptsBoxItems
    )


def test_boxes_of_the_displayed_zslice_only(app):
    window = _box_view_window('single z-slice', masks3D=False, z=2)

    window.drawMagicPromptsBoxes()

    roi, = window.magicPromptsBoxItems
    assert roi.boxData['z'] == 2 and roi.isEditable()


@pytest.mark.parametrize('masks3D', [False, True])
def test_drawing_a_box_in_a_projection(app, monkeypatch, masks3D):
    """With 2D masks the box is added (to the z-slice of the scrollbar),
    with 3D masks the warning is shown and nothing is drawn."""
    warn = Mock()
    monkeypatch.setattr(
        gui_main_prompt_annotations.gui_dialogs_warning_boxes,
        'warnCannotAddRemoveBoxesProjection', warn
    )
    window = _box_view_window('max z-projection', masks3D, z=3)
    pos = SimpleNamespace(x=lambda: 12.0, y=lambda: 10.0)
    event = Mock(pos=Mock(return_value=pos), screenPos=None)

    window.boxPromptsMousePress(event, right_click=False)
    window.boxPromptsDragTo(20, 16)
    window.boxPromptsEndDrag()

    boxes = window.getMagicPromptsBoxes()
    if masks3D:
        warn.assert_called_once_with(qparent=window)
        assert len(boxes) == 2
    else:
        warn.assert_not_called()
        assert boxes[-1] == {
            'id': 5, 'z': 3, 'ymin': 10, 'xmin': 12, 'ymax': 16, 'xmax': 20
        }


@pytest.mark.parametrize('masks3D', [False, True])
def test_new_box_replaces_the_box_of_the_object(app, masks3D):
    """A new box of object 1 replaces its box on the same z-slice, and on
    every z-slice with 2D masks (the model ignores their z-slice and would
    segment the bounding box of all of them)."""
    window = _box_view_window('single z-slice', masks3D, z=2)
    window.getNewBoxPromptId.return_value = 1
    pos = SimpleNamespace(x=lambda: 12.0, y=lambda: 10.0)
    event = Mock(pos=Mock(return_value=pos), screenPos=None)

    window.boxPromptsMousePress(event, right_click=True)
    window.boxPromptsDragTo(20, 16)
    window.boxPromptsEndDrag()

    boxes = window.getMagicPromptsBoxes()
    new = {'id': 1, 'z': 2, 'ymin': 10, 'xmin': 12, 'ymax': 16, 'xmax': 20}
    assert boxes[-1] == new
    assert [box['z'] for box in boxes] == ([0, 2] if masks3D else [2])


def test_clip_boxes_to_zoom():
    df_boxes = pd.DataFrame(
        [(0, 4, None, 10, 20, 50, 60), (0, 5, None, 80, 90, 95, 99)],
        columns=['frame_i', 'id', 'z', 'ymin', 'xmin', 'ymax', 'xmax']
    )
    zoomed = guiWin.clipMagicPromptsBoxesToZoom(df_boxes, 30, 40, 100, 120)
    assert zoomed[['id', 'ymin', 'xmin', 'ymax', 'xmax']].values.tolist() == [
        [4, 0, 0, 20, 20], [5, 50, 50, 65, 59]
    ]
    # Boxes outside the zoomed area are dropped
    assert guiWin.clipMagicPromptsBoxesToZoom(
        df_boxes, 0, 0, 10, 20
    ) is None
    # The input is not modified
    assert df_boxes['ymin'].tolist() == [10, 80]


class _Model:
    prompt_types = ('point', 'box')

    def __init__(self):
        self.prompts = []

    def add_prompt(self, **kwargs):
        self.prompts.append(kwargs)

    def segment(self, image, lab=None, **kwargs):
        return np.zeros(lab.shape, np.uint32)


class _Client(ModelClient):
    """Model in its isolated worker process (no server)"""
    prompt_types = ('point', 'box')

    def __init__(self, model_name):
        self.model_name = model_name
        self.prompts = []

    add_prompt = _Model.add_prompt
    segment = _Model.segment


@pytest.mark.parametrize('model, zoom, image_omitted', [
    (_Model(), False, False),  # in-process (e.g., custom) model
    (_Client('micro-sam_v1'), False, True),
    (_Client('micro-sam_v1'), True, False),  # prompts on a crop
    (_Client('micro-sam_v2'), False, True),
    (_Client('sam2'), False, True),
    (_Client('SAM2'), False, False),  # custom model, case-sensitive
    (_Client('my_custom_model'), False, False),
])
def test_worker_sends_the_image_with_the_prompts_only_if_needed(
        app, model, zoom, image_omitted
    ):
    img_data = np.zeros((1, 20, 30), np.uint16)
    posData = SimpleNamespace(lab=np.zeros((20, 30), np.uint32))
    image = img_data[0]
    origin = (0, 0, 0)
    if zoom:
        image = img_data[0][5:15, 10:20]
        origin = (0, 5, 10)
    df_points = pd.DataFrame(
        [(0, 0, np.nan, 2.0, 3.0, 1)],
        columns=['frame_i', 'Cell_ID', 'z', 'y', 'x', 'id']
    )
    df_boxes = pd.DataFrame(
        [(0, 2, np.nan, 1, 1, 8, 8)],
        columns=['frame_i', 'id', 'z', 'ymin', 'xmin', 'ymax', 'xmax']
    )
    worker = gui_workers_segmentation_tracking.MagicPromptsWorker(
        posData, image, df_points, model, {}, image_origin=origin,
        global_image=img_data[0], df_boxes=df_boxes
    )
    critical = []
    worker.signals.critical.connect(critical.append)
    worker.run()
    assert not critical, critical

    point, box = model.prompts
    assert point['prompt_type'] == 'point' and box['prompt_type'] == 'box'
    assert box['prompt'] == (None, 1.0, 1.0, 8.0, 8.0)
    assert box['prompt_id'] == 2 and box['image_origin'] == origin
    for prompt in (point, box):
        if image_omitted:
            assert prompt['image'] is None
        else:
            assert prompt['image'] is image


class _Window(SimpleNamespace):
    """Fake `guiWin` (PyQt connects slots of weak-referenceable objects)"""


class _ZsliceModel(_Model):
    """SAM-like: segments every z-slice of a z-stack and ignores `lab`"""
    def segment(self, image, lab=None, **kwargs):
        self.segmented = image
        return np.zeros(image.shape, np.uint32)


class _FailingModel(_Model):
    def segment(self, image, lab=None, **kwargs):
        raise ValueError('segmentation failed')


@pytest.fixture
def prompts_window(app, monkeypatch):
    """Factory of fake windows running the real magic prompts methods and
    worker (in its thread) on z-stack data with a point, a box and a scribble
    prompt"""
    monkeypatch.setattr(
        gui_main_magic_prompts.dialogs_generic, 'QDialogWorkerProgress', Mock()
    )
    # Slow (see CLAUDE.md), called on worker errors
    monkeypatch.setattr(workers_base, 'printl', Mock())
    windows = []

    def make(model, masks3D=False):
        img_data = np.random.default_rng(0).random((1, 4, 20, 30))
        lab = np.zeros(img_data.shape[1:] if masks3D else (20, 30), np.uint32)
        df_points = pd.DataFrame(
            [(0, 0, 2, 7.0, 12.0, 1)],
            columns=['frame_i', 'Cell_ID', 'z', 'y', 'x', 'id']
        )
        df_boxes = pd.DataFrame(
            [(0, 2, 2, 6, 11, 12, 18)],
            columns=['frame_i', 'id', 'z', 'ymin', 'xmin', 'ymax', 'xmax']
        )
        scribble = {
            'type': 'scribble', 'id': 1, 'z': 2, 'y0': 6, 'x0': 11,
            'mask': np.ones((2, 3), bool)
        }
        window = _Window(
            data=[SimpleNamespace(
                img_data=img_data, SizeZ=4, frame_i=0, lab=lab
            )],
            pos_i=0, isSegm3D=masks3D, logger=Mock(), app=None,
            # Displayed image: a projection (no z-slice of the z-stack)
            img1=SimpleNamespace(image=img_data[0].max(axis=0)),
            magicPromptsToolbar=SimpleNamespace(
                viewModelParamsAction=Mock(isEnabled=Mock(return_value=True))
            ),
            promptSegmentPointsLayerToolbar=SimpleNamespace(
                isPointsLayerInit=True,
                pointsLayerDf=Mock(return_value=df_points)
            ),
            getMagicPromptsBoxesDf=Mock(return_value=df_boxes),
            getMagicPromptsMaskPromptsForModel=Mock(return_value=[scribble]),
            describeMagicPromptsMaskPrompts=(
                guiWin.describeMagicPromptsMaskPrompts
            ),
            clipMagicPromptsBoxesToZoom=guiWin.clipMagicPromptsBoxesToZoom,
            ax1=Mock(viewRange=Mock(return_value=((10, 20), (5, 15)))),
            workerInitProgressbar=lambda *args: None,
            workerUpdateProgressbar=lambda *args: None,
            workerProgress=lambda *args: None,
            toolbar=SimpleNamespace(
                model=model, model_name='SAM', model_segment_kwargs={},
                promptType=lambda: 'point'
            ),
            results=[], errors=[],
        )
        window.workerCritical = window.errors.append

        def finished(output, **kwargs):
            window.results.append((output, kwargs))
            window.magicPromptsWorkerLoop.exit()

        window.magicPromptsWorkerFinished = finished
        for name in (
                'magicPromptsComputeOnImageTriggered',
                'magicPromptsComputeOnZoomTriggered', 'getMagicPromptsInputs',
                'getMagicPromptsImage', 'isMagicPrompts2DmasksOfZstack',
                'getDisplayedImg1', 'getDisplayedZstack',
                'startMagicPromptsWorkerAndWait', 'magicPromptsWorkerCritical'
            ):
            func = getattr(guiWin, name)
            func = getattr(func, '__wrapped__', func)
            setattr(window, name, MethodType(func, window))
        windows.append(window)
        return window

    yield make

    for window in windows:
        thread = getattr(window, 'magicPromptsThread', None)
        try:
            thread.quit()
            thread.wait(5000)
        except (AttributeError, RuntimeError):
            # Never started or already deleted after finishing
            pass


@pytest.mark.parametrize('masks3D, zoom', [
    (False, False), (False, True), (True, False)
])
def test_prompts_on_zstack_data_segment_the_masks_dimensions(
        prompts_window, masks3D, zoom
    ):
    """Issue #1361: with 2D masks of z-stack data the model segments the
    displayed z-slice or projection with 2D prompts (as "Segment image"
    does), not the z-stack (output shape error with SAM-like models)."""
    model = _ZsliceModel()
    window = prompts_window(model, masks3D=masks3D)
    if zoom:
        window.magicPromptsComputeOnZoomTriggered(window.toolbar)
    else:
        window.magicPromptsComputeOnImageTriggered(window.toolbar)

    assert not window.errors, window.errors
    (lab_new, _, _), kwargs = window.results[0]
    posData = window.data[0]
    assert lab_new.shape == posData.lab.shape
    displayed = window.img1.image
    image = posData.img_data[0] if masks3D else displayed
    assert np.array_equal(model.segmented, image)
    assert np.array_equal(kwargs['image'], image)
    point, box, scribble = model.prompts
    if masks3D:
        assert point['prompt'][0] == 2 and box['prompt'][0] == 2
    else:
        # 2D prompts, as with 2D data
        assert np.isnan(point['prompt'][0]) and box['prompt'][0] is None
    # Scribbles: masks with the shape of the prompts image, on their z-slice
    # only with 3D masks
    shape = (10, 10) if zoom else (20, 30)
    expected = np.zeros((4, *shape) if masks3D else shape, bool)
    y0, x0 = (1, 1) if zoom else (6, 11)
    expected[..., y0:y0+2, x0:x0+3] = True
    if masks3D:
        expected[[0, 1, 3]] = False
    assert scribble['prompt_type'] == 'scribble'
    assert np.array_equal(scribble['prompt'], expected)
    if zoom:
        assert np.array_equal(point['image'], displayed[5:15, 10:20])
        assert point['prompt'][1:] == (2.0, 2.0)


def test_prompts_worker_error_stops_its_thread(prompts_window):
    """After an error (e.g., the shape error of issue #1361) the worker
    thread stops also without `workerCritical` (replaced here), which quits
    it in the GUI: the next run replaces the thread, which aborts if it is
    still running."""
    window = prompts_window(_FailingModel())
    window.magicPromptsComputeOnImageTriggered(window.toolbar)

    assert len(window.errors) == 1 and not window.results
    assert window.magicPromptsThread.wait(5000)
