"""GUI pieces of the scribble and lasso prompts of promptable models (e.g.,
nnInteractive): the mask helpers of `promptable_models/utils.py` (the lasso
fill is also the one of the free-hand ROIs, `PlotCurveItem.mask`), the
"Scribbles" and "Lasso" prompt types of the magic prompts toolbar, drawing,
erasing and undoing them (`MaskPromptsGuiElements` methods on a fake
`self`), and the masks the worker sends to the model.
"""
import collections
import os
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock, Mock, call

import numpy as np
import pytest

pytestmark = pytest.mark.gui

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from qtpy.QtWidgets import QApplication

from cellacdc.gui.main_window import hover_cursors as gui_main_hover_cursors
from cellacdc.gui.main_window import prompt_annotations
from cellacdc.gui.main_window import window as gui_window
from cellacdc.gui.widgets import (
    points_layer_widgets as gui_widgets_points_layer_widgets,
)
from cellacdc.gui.workers import (
    segmentation_tracking as gui_workers_segmentation_tracking,
)
from cellacdc.promptable_models import utils as prompt_utils
from cellacdc.service.client import ModelClient
from cellacdc.shared.widgets import numeric_inputs as widgets_numeric_inputs
from cellacdc.shared.widgets import plot_items as widgets_plot_items


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def toolbar(app):
    toolbar = gui_widgets_points_layer_widgets.MagicPromptsToolbar()
    yield toolbar
    toolbar.deleteLater()


# ---------------------------------------------------------------------------
# Mask helpers (promptable_models/utils.py)
# ---------------------------------------------------------------------------

def test_lasso_mask_fills_the_contour():
    # Square contour through the pixels 2..5 (GUI coordinates: the pixel
    # (row, col) covers [row, row+1) x [col, col+1))
    yy = [2.5, 2.5, 5.5, 5.5]
    xx = [3.5, 7.5, 7.5, 3.5]
    mask = prompt_utils.lasso_mask(yy, xx, (10, 12))
    expected = np.zeros((10, 12), bool)
    expected[2:6, 3:8] = True
    assert np.array_equal(mask, expected)

    # Fewer than 3 vertices or no area (a click with jitter, a straight
    # drag): nothing
    assert not prompt_utils.lasso_mask([1, 2], [1, 2], (10, 12)).any()
    assert not prompt_utils.lasso_mask(
        [2.5, 2.5, 2.5], [1.5, 4.5, 8.5], (10, 12)
    ).any()
    assert not prompt_utils.lasso_mask(
        [2.4, 2.6, 2.5], [3.4, 3.5, 3.6], (10, 12)
    ).any()

    # Vertices outside the image are clipped (whole image)
    mask = prompt_utils.lasso_mask(
        [-5, -5, 20, 20], [-5, 30, 30, -5], (10, 12)
    )
    assert mask.all()

    # Figure eight: the signed areas of its two lobes cancel out, both are
    # filled
    t = np.linspace(0, 2*np.pi, 60, endpoint=False)
    mask = prompt_utils.lasso_mask(
        10 + 5*np.sin(2*t), 15 + 12*np.sin(t), (20, 30)
    )
    assert mask[10, 9] and mask[10, 21]

    # Near-straight drag whose curve crosses a pixel center that its contour
    # pixels miss: no lasso
    assert not prompt_utils.lasso_mask(
        [7.1, 5.5, 2.9], [7.0, 8.3, 11.0], (20, 20)
    ).any()


def test_freehand_roi_mask_is_the_lasso_of_the_dragged_pixels(app):
    # Free-hand ROIs of the main GUI and data prep: the points are the
    # pixels under the cursor, all of them belong to the region
    item = widgets_plot_items.PlotCurveItem()
    for x, y in [(3, 2), (7, 2), (7, 5), (3, 5)]:
        item.addPoint(x, y)
    item.closeCurve()
    assert item.bbox() == (2, 3, 5, 7)
    mask = item.mask()
    assert mask.shape == (4, 5) and mask.all()

    # Straight drag: no region
    item.clear()
    item.addPoint(1, 1)
    item.addPoint(4, 4)
    item.closeCurve()
    assert not item.mask().any()


def test_crop_mask_and_full_size_array():
    mask = np.zeros((6, 8), bool)
    mask[1:3, 4:7] = True
    mask[2, 2] = True
    y0, x0, local = prompt_utils.crop_mask(mask)
    assert (y0, x0) == (1, 2) and local.shape == (2, 5)
    assert prompt_utils.crop_mask(np.zeros((3, 3), bool)) is None

    prompt = {'z': None, 'y0': y0, 'x0': x0, 'mask': local}
    out = prompt_utils.mask_prompt_to_array(prompt, (6, 8))
    assert np.array_equal(out, mask)

    # z-stack: only the prompt's z-slice, 2D prompts on z-slice 0
    prompt3D = {**prompt, 'z': 2}
    out = prompt_utils.mask_prompt_to_array(prompt3D, (3, 6, 8))
    assert out.shape == (3, 6, 8)
    assert np.array_equal(out[2], mask) and not out[:2].any()
    out = prompt_utils.mask_prompt_to_array(prompt, (3, 6, 8))
    assert np.array_equal(out[0], mask)
    # z-slice outside the z-stack, prompt outside the image
    outside = {**prompt, 'z': 3}
    assert prompt_utils.mask_prompt_to_array(outside, (3, 6, 8)) is None
    assert prompt_utils.mask_prompt_to_array(prompt, (1, 2)) is None
    # Partly outside: cropped to the image
    out = prompt_utils.mask_prompt_to_array(prompt, (6, 5))
    assert np.array_equal(out, mask[:, :5])


def test_clip_mask_prompts_to_zoom():
    mask = np.zeros((10, 10), bool)
    mask[2:8, 2:4] = True
    y0, x0, local = prompt_utils.crop_mask(mask)
    prompts = [
        {'type': 'scribble', 'id': 3, 'z': None, 'y0': y0, 'x0': x0,
         'mask': local},
        {'type': 'lasso', 'id': 4, 'z': None, 'y0': 0, 'x0': 8,
         'mask': np.ones((2, 2), bool)},
    ]
    clipped = prompt_utils.clip_mask_prompts_to_zoom(prompts, 5, 3, 10, 10)
    # Only the scribble has pixels in the zoomed area
    assert len(clipped) == 1
    out = prompt_utils.mask_prompt_to_array(clipped[0], (5, 7))
    assert np.array_equal(out, mask[5:10, 3:10])
    assert clipped[0]['type'] == 'scribble' and clipped[0]['id'] == 3
    # The input is not modified
    assert prompts[0]['y0'] == 2 and prompts[0]['mask'].shape == (6, 2)


def test_render_mask_prompts():
    scribble = {
        'type': 'scribble', 'id': 1, 'z': 0, 'y0': 2, 'x0': 2,
        'mask': np.ones((1, 4), bool)
    }
    lasso = {
        'type': 'lasso', 'id': 0, 'z': 0, 'y0': 1, 'x0': 1,
        'mask': np.ones((4, 6), bool)
    }
    other_z = {**scribble, 'z': 1, 'y0': 0, 'x0': 0}
    colors = {1: (255, 0, 0), 0: (0, 0, 255)}
    rgba = prompt_utils.render_mask_prompts(
        [scribble, lasso, other_z], (6, 8), colors, z=0
    )
    assert rgba.shape == (6, 8, 4) and rgba.dtype == np.uint8
    # Scribbles on top of the lassos
    assert tuple(rgba[2, 3]) == (255, 0, 0, 230)
    # Inside of the lasso transparent, contour opaque
    assert tuple(rgba[3, 3]) == (0, 0, 255, 90)
    assert tuple(rgba[1, 1]) == (0, 0, 255, 255)
    # Prompt of another z-slice not drawn
    assert rgba[0, 0, 3] == 0
    # All the z-slices (e.g., z-projection)
    rgba = prompt_utils.render_mask_prompts(
        [scribble, lasso, other_z], (6, 8), colors, z=None
    )
    assert tuple(rgba[0, 0]) == (255, 0, 0, 230)


def test_mask_prompt_at_is_the_prompt_shown_on_top():
    lasso = {
        'type': 'lasso', 'id': 0, 'z': 0, 'y0': 1, 'x0': 1,
        'mask': np.ones((4, 6), bool)
    }
    scribble = {
        'type': 'scribble', 'id': 1, 'z': 0, 'y0': 2, 'x0': 2,
        'mask': np.ones((1, 4), bool)
    }
    later = {**scribble, 'id': 2, 'x0': 4}
    other_z = {**scribble, 'id': 3, 'z': 1, 'y0': 0, 'x0': 0}
    # Drawn after the scribbles, but lassos are drawn below them
    prompts = [scribble, later, other_z, lasso]
    at = prompt_utils.mask_prompt_at
    assert at(prompts, 2, 2, z=0) is scribble
    # The later scribble is drawn on top
    assert at(prompts, 2, 5, z=0) is later
    # Inside of the lasso
    assert at(prompts, 3, 3, z=0) is lasso
    assert at(prompts, 0, 0, z=0) is None
    assert at(prompts, 0, 0, z=None) is other_z
    assert at(prompts, 5, 7, z=None) is None


# ---------------------------------------------------------------------------
# MagicPromptsToolbar
# ---------------------------------------------------------------------------

def test_toolbar_prompt_types_and_actions(toolbar):
    texts = [
        toolbar.promptTypeCombobox.itemText(i)
        for i in range(toolbar.promptTypeCombobox.count())
    ]
    assert texts == ['Points', 'Boxes', 'Scribbles', 'Lasso', 'Brush strokes']

    # nnInteractive
    toolbar.setSupportedPromptTypes(('point', 'box', 'scribble', 'lasso'))
    assert toolbar.promptType() == 'point'
    assert toolbar.promptTypeCombobox.isEnabled()

    for prompt_type in ('scribble', 'lasso'):
        toolbar.setPromptType(prompt_type)
        assert toolbar.promptType() == prompt_type
        assert toolbar.clearMaskPromptsAction.isVisible()
        assert toolbar.clearMaskPromptsOnZoomAction.isVisible()
        assert toolbar.computeAction.isVisible()
        assert toolbar.computeOnZoomAction.isVisible()
        assert toolbar.brushSizeSpinbox.action.isVisible()
        assert not toolbar.clearBoxesAction.isVisible()
        assert not toolbar.clearPointsAction.isVisible()
        assert not toolbar.segmentImageAction.isVisible()
        assert not toolbar.selectCellsAction.isVisible()

    for prompt_type in ('point', 'box'):
        toolbar.setPromptType(prompt_type)
        assert not toolbar.clearMaskPromptsAction.isVisible()
        assert not toolbar.brushSizeSpinbox.action.isVisible()

    toolbar.setSupportedPromptTypes(('brush_stroke',))
    assert toolbar.brushSizeSpinbox.action.isVisible()
    assert not toolbar.clearMaskPromptsAction.isVisible()

    emitted = []
    toolbar.sigClearMaskPrompts.connect(lambda tb: emitted.append('all'))
    toolbar.sigClearMaskPromptsOnZoom.connect(lambda tb: emitted.append('zoom'))
    toolbar.clearMaskPromptsAction.trigger()
    toolbar.clearMaskPromptsOnZoomAction.trigger()
    assert emitted == ['all', 'zoom']


def test_toolbar_brush_size_per_prompt_type_group(toolbar):
    spinbox = toolbar.brushSizeSpinbox
    toolbar.setPromptType('brush_stroke')
    assert spinbox.value() == 4
    toolbar.setPromptType('scribble')
    # nnInteractive prefers thin scribbles
    assert spinbox.value() == 1
    spinbox.setValue(3)
    # Scribbles and lassos (eraser) share the size
    toolbar.setPromptType('lasso')
    assert spinbox.value() == 3
    toolbar.setPromptType('brush_stroke')
    assert spinbox.value() == 4
    spinbox.setValue(7)
    toolbar.setPromptType('point')
    toolbar.setPromptType('scribble')
    assert spinbox.value() == 3
    toolbar.setPromptType('brush_stroke')
    assert spinbox.value() == 7


def test_help_explains_scribbles_and_lassos(toolbar, monkeypatch):
    shown = []
    from cellacdc.shared.widgets import message_box as widgets_message_box
    monkeypatch.setattr(
        widgets_message_box.myMessageBox, 'information',
        lambda self, parent, title, txt, *args, **kwargs: shown.append(txt)
    )
    toolbar.showHelp()
    assert 'Scribbles and lassos' in shown[0]
    assert 'Shift+drag' in shown[0]


# ---------------------------------------------------------------------------
# MaskPromptsGuiElements methods with a fake `self`
# ---------------------------------------------------------------------------

def _bind(window, *names):
    for name in names:
        func = getattr(gui_window.guiWin, name)
        func = getattr(func, '__wrapped__', func)
        setattr(window, name, MethodType(func, window))


_MASK_PROMPTS_METHODS = (
    'isMaskPromptActive', 'isOnlyMagicPromptsToolActive',
    'isModelSupportingPromptType', 'areMagicPromptsMaskPromptsVisible',
    'getMagicPromptsMaskPrompts', 'isMagicPromptsMaskViewEditable',
    'warnMaskPromptsNotDrawable', 'getMaskPromptsDrawTarget',
    'magicPromptsMaskPromptColor', 'maskPromptsMousePress',
    'maskPromptsDragTo', 'maskPromptsCancelDrag', 'maskPromptsEndDrag',
    'addMagicPromptsMaskPrompt', 'eraseMagicPromptsMaskPrompts',
    'storeMagicPromptsMaskPromptsUndo',
    'dropRedundantMagicPromptsMaskPromptsUndo',
    'undoMagicPromptsMaskPrompts', 'magicPromptsClearMaskPrompts',
    'getMagicPromptsMaskPromptsForModel', 'renderMagicPromptsMaskPrompts',
    'drawMagicPromptsMaskPrompts',
    # IDs (same logic as boxes and points)
    'getNewBoxPromptId', 'getMagicPromptsBoxes', 'magicPromptsBoxesZ',
    'magicPromptsBoxColor', 'magicPromptsNewObjectId',
    'magicPromptsUsedPromptIds', 'getClickedPointNewId',
    'isPointIdAlreadyNew', 'warnAddingPointWithExistingId',
    'getBrushStrokesDiskMask', 'isMagicPromptsZsliceView',
    'isMagicPrompts2DmasksOfZstack',
    # ID of the hovered prompt
    'isMagicPromptsMaskPromptsDisplayed', 'hoveredMagicPromptsMaskPrompt',
    'updateMaskPromptHoverID',
)


_MASK_PROMPTS_STATIC_METHODS = (
    'copyMagicPromptsMaskPrompts', 'areSameMagicPromptsMaskPrompts',
    'describeMagicPromptsMaskPrompts',
)


def _spinbox(app, value):
    spinbox = widgets_numeric_inputs.SpinBox()
    spinbox.setMaximum(10_000)
    spinbox.setValue(value)
    return spinbox


def _points_button(app, left_id=1, right_id=1):
    return SimpleNamespace(
        pointIdSpinbox=_spinbox(app, left_id),
        rightClickIDSpinbox=_spinbox(app, right_id),
        action=SimpleNamespace(pointsData={}),
    )


def _make_window(
        prompt_type='scribble', shape=(12, 16), SizeZ=1, z=0,
        zProj='single z-slice', button=None, IDs=(), model_types=None,
        brush_size=1, mode='Segmentation and Tracking'
    ):
    lab = np.zeros(shape, np.uint32)
    posData = SimpleNamespace(
        SizeZ=SizeZ, frame_i=0, lab=lab, IDs=list(IDs),
        rp=SimpleNamespace(IDs=list(IDs))
    )
    model = None
    if model_types is not None:
        model = SimpleNamespace(prompt_types=tuple(model_types))
    toolbar = SimpleNamespace(
        promptType=Mock(return_value=prompt_type),
        brushSizeSpinbox=Mock(value=Mock(return_value=brush_size)),
        model=model, model_name='nnInteractive',
    )
    window = SimpleNamespace(
        data=[posData], pos_i=0,
        magicPromptsMaskPromptsData={}, magicPromptsMaskPromptsUndo={},
        magicPromptsDrawingMask=None, isMaskPromptDragImg1=False,
        magicPromptsBoxesData={}, brushStrokesDiskMasks={},
        currentLab2D=np.zeros(shape[-2:], np.uint32),
        lut=None, isSnapshot=False,
        logger=Mock(), undoAction=Mock(), titleLabel=Mock(),
        zProjComboBox=Mock(currentText=Mock(return_value=zProj)),
        zSliceScrollBar=Mock(sliderPosition=Mock(return_value=z)),
        modeComboBox=Mock(currentText=Mock(return_value=mode)),
        magicPromptsToolbar=toolbar,
        magicPromptsToolButton=Mock(isChecked=Mock(return_value=True)),
        leftClickButtons=[], promptPointsLayerClickButtons=Mock(
            return_value=[]
        ),
        maskPromptsLayerImg1=Mock(), maskPromptsLassoItem=Mock(),
        getBrushStrokesDepthAxes=Mock(return_value='z'),
        isMasksUndoAvailable=Mock(return_value=False), ax1=Mock(),
        magicPromptsPointsLayerButton=Mock(return_value=button),
        setBrushID=Mock(return_value=5),
    )
    _bind(window, *_MASK_PROMPTS_METHODS)
    for name in _MASK_PROMPTS_STATIC_METHODS:
        setattr(window, name, getattr(gui_window.guiWin, name))
    return window


def _event(x, y):
    pos = Mock(x=Mock(return_value=x), y=Mock(return_value=y))
    return Mock(pos=Mock(return_value=pos))


def _drag(window, points, right_click=False, negative=False, erase=False):
    x, y = points[0]
    window.maskPromptsMousePress(
        _event(x, y), right_click=right_click, negative=negative, erase=erase
    )
    for x, y in points[1:]:
        window.maskPromptsDragTo(x, y)
    window.maskPromptsEndDrag()


def _full_masks(window, shape=None):
    if shape is None:
        shape = window.currentLab2D.shape
    return [
        prompt_utils.mask_prompt_to_array(prompt, shape)
        for prompt in window.getMagicPromptsMaskPrompts()
    ]


def test_mask_prompts_active_only_with_their_prompt_types():
    window = _make_window(prompt_type='scribble')
    assert window.isMaskPromptActive()
    assert window.isMaskPromptActive('scribble')
    assert not window.isMaskPromptActive('lasso')
    for prompt_type in ('point', 'box', 'brush_stroke'):
        window.magicPromptsToolbar.promptType.return_value = prompt_type
        assert not window.isMaskPromptActive()
    window.magicPromptsToolbar.promptType.return_value = 'lasso'
    assert window.isMaskPromptActive('lasso')
    # Another tool active or a mode that does not edit the masks
    otherTool = Mock(isChecked=Mock(return_value=True))
    window.leftClickButtons = [otherTool]
    assert not window.isMaskPromptActive()
    window.leftClickButtons = []
    window.modeComboBox.currentText.return_value = 'Viewer'
    assert not window.isMaskPromptActive()


def test_scribble_left_drag_adds_prompt_of_a_new_object():
    window = _make_window(prompt_type='scribble')
    _drag(window, [(2.5, 3.5), (8.5, 3.5)])
    prompts = window.getMagicPromptsMaskPrompts()
    assert len(prompts) == 1
    prompt = prompts[0]
    # New object ID (no points layer: `magicPromptsNewObjectId`)
    assert prompt['type'] == 'scribble' and prompt['id'] == 5
    assert prompt['z'] is None
    expected = np.zeros((12, 16), bool)
    for x in range(2, 9):
        prompt_utils.stamp_brush_disk(
            expected, 3.5, x + 0.5, prompt_utils.get_brush_disk_mask(1), True
        )
    assert np.array_equal(_full_masks(window)[0], expected)
    # Displayed and undo available
    window.maskPromptsLayerImg1.setImage.assert_called()
    window.undoAction.setEnabled.assert_called_with(True)
    assert window.magicPromptsDrawingMask is None
    assert not window.isMaskPromptDragImg1

    # Right-drag (no points layer): same object as the last prompt, then
    # left-drag: a new object (5 is used now)
    _drag(window, [(10, 8), (12, 8)], right_click=True)
    _drag(window, [(3, 10), (4, 10)])
    assert [p['id'] for p in prompts] == [5, 5, 6]


def test_scribble_ids_use_the_points_layer_ids(app):
    button = _points_button(app, left_id=1, right_id=1)
    window = _make_window(prompt_type='scribble', button=button, IDs=[1, 2])
    # IDs 1 and 2 exist (masks): new object = new ID
    _drag(window, [(2, 2), (5, 2)])
    prompts = window.getMagicPromptsMaskPrompts()
    assert prompts[-1]['id'] == 5
    # The ID of the prompt is the "Right-click ID", the "Left-click ID" is
    # a new one
    assert button.rightClickIDSpinbox.value() == 5
    assert button.pointIdSpinbox.value() == 6
    _drag(window, [(2, 6), (5, 6)], right_click=True)
    assert prompts[-1]['id'] == 5
    # Negative (delete-object action): ID 0, IDs unchanged
    _drag(window, [(2, 9), (5, 9)], negative=True)
    assert prompts[-1]['id'] == 0
    assert button.rightClickIDSpinbox.value() == 5
    # A new object is not one of the prompt IDs
    assert window.magicPromptsUsedPromptIds() == {5}
    assert not window.isPointIdAlreadyNew(5, button.action)

    # The "Right-click ID" is read when the drag starts (hovering points
    # during the drag changes it)
    button.rightClickIDSpinbox.setValue(2)
    window.maskPromptsMousePress(
        _event(2, 11), right_click=True, negative=False, erase=False
    )
    button.rightClickIDSpinbox.setValue(7)
    window.maskPromptsDragTo(5, 11)
    window.maskPromptsEndDrag()
    assert prompts[-1]['id'] == 2

    # Right-drag with "Right-click ID" 0: negative prompt (as for points)
    button.rightClickIDSpinbox.setValue(0)
    _drag(window, [(8, 2), (10, 2)], right_click=True)
    assert prompts[-1]['id'] == 0


def test_lasso_is_filled_on_release():
    window = _make_window(prompt_type='lasso', z=2, SizeZ=4)
    _drag(window, [(3.5, 2.5), (9.5, 2.5), (9.5, 7.5), (3.5, 7.5)])
    prompt, = window.getMagicPromptsMaskPrompts()
    assert prompt['type'] == 'lasso' and prompt['z'] == 2
    expected = np.zeros((12, 16), bool)
    expected[2:8, 3:10] = True
    assert np.array_equal(_full_masks(window)[0], expected)
    # The contour item is cleared
    window.maskPromptsLassoItem.setData.assert_called_with([], [])

    # A click (or a contour without area) adds nothing
    _drag(window, [(5, 5)])
    _drag(window, [(5, 5), (8, 5), (11, 5)])
    assert len(window.getMagicPromptsMaskPrompts()) == 1


def test_shift_drag_erases_scribbles_and_lassos_and_undo():
    window = _make_window(prompt_type='lasso')
    _drag(window, [(1.5, 1.5), (8.5, 1.5), (8.5, 6.5), (1.5, 6.5)])
    window.magicPromptsToolbar.promptType.return_value = 'scribble'
    _drag(window, [(10.5, 9.5), (14.5, 9.5)])
    before = [mask.copy() for mask in _full_masks(window)]

    # Erase the left part of the lasso (the eraser also works on lassos)
    window.magicPromptsToolbar.brushSizeSpinbox.value.return_value = 2
    _drag(window, [(1.5, 0.5), (1.5, 8.5)], erase=True)
    after = _full_masks(window)
    assert after[0].sum() < before[0].sum()
    assert not after[0][:, :3].any() and after[0][3, 5]
    assert np.array_equal(after[1], before[1])

    # Erasing the whole scribble removes it
    _drag(window, [(9.5, 9.5), (15.5, 9.5)], erase=True)
    types = [p['type'] for p in window.getMagicPromptsMaskPrompts()]
    assert types == ['lasso']

    # Erasing where there is nothing does not add an undo state
    queue = window.magicPromptsMaskPromptsUndo[(0, 0)]
    numUndo = len(queue)
    _drag(window, [(14.5, 1.5)], erase=True)
    assert len(queue) == numUndo

    # Undo: scribble back, then the erased part of the lasso, then the
    # prompts one by one
    assert window.undoMagicPromptsMaskPrompts()
    assert len(window.getMagicPromptsMaskPrompts()) == 2
    assert window.undoMagicPromptsMaskPrompts()
    restored = _full_masks(window)
    assert all(np.array_equal(a, b) for a, b in zip(restored, before))
    assert window.undoMagicPromptsMaskPrompts()
    assert window.undoMagicPromptsMaskPrompts()
    assert window.getMagicPromptsMaskPrompts() == []
    assert not window.undoMagicPromptsMaskPrompts()
    window.undoAction.setEnabled.assert_called_with(False)


def test_drawing_requires_single_zslice_view():
    """With 3D masks (2D masks: `test_projection_with_2D_masks_...`)"""
    window = _make_window(
        SizeZ=3, shape=(3, 12, 16), zProj='max z-projection'
    )
    _drag(window, [(2, 2), (5, 2)])
    assert window.getMagicPromptsMaskPrompts() == []
    window.titleLabel.setText.assert_called()
    assert window.logger.warning.call_count == 1
    # Warned in the log only once
    _drag(window, [(2, 2), (5, 2)])
    assert window.logger.warning.call_count == 1

    # Other planes are display-only too
    window = _make_window(SizeZ=3, shape=(3, 12, 16))
    window.getBrushStrokesDepthAxes.return_value = 'y'
    _drag(window, [(2, 2), (5, 2)])
    assert window.getMagicPromptsMaskPrompts() == []


def test_projection_with_2D_masks_draws_and_erases_every_zslice():
    """With 2D masks the model segments the projection and ignores the
    z-slice of the prompts (#1432): the new scribble belongs to the
    z-slice of the scrollbar, and the eraser erases the prompts of every
    z-slice, which the projection displays."""
    window = _make_window(SizeZ=3, z=0)
    _drag(window, [(2, 2), (8, 2)])
    window.zProjComboBox.currentText.return_value = 'max z-projection'
    window.zSliceScrollBar.sliderPosition.return_value = 2
    _drag(window, [(2, 6), (8, 6)])
    assert [p['z'] for p in window.getMagicPromptsMaskPrompts()] == [0, 2]
    window.titleLabel.setText.assert_not_called()

    # Other planes stay display-only
    window.getBrushStrokesDepthAxes.return_value = 'y'
    _drag(window, [(2, 9), (8, 9)])
    assert len(window.getMagicPromptsMaskPrompts()) == 2
    window.getBrushStrokesDepthAxes.return_value = 'z'

    _drag(window, [(5, 0), (5, 11)], erase=True)
    prompts = window.getMagicPromptsMaskPrompts()
    assert [p['z'] for p in prompts] == [0, 2]
    for prompt in prompts:
        x0, w = prompt['x0'], prompt['mask'].shape[1]
        # The column x=5 was erased from both scribbles
        if x0 <= 5 < x0 + w:
            assert not prompt['mask'][:, 5-x0].any()


def test_zslice_change_during_drag_drops_the_scribble():
    window = _make_window(SizeZ=3, z=1)
    window.maskPromptsMousePress(
        _event(2, 2), right_click=False, negative=False, erase=False
    )
    window.zSliceScrollBar.sliderPosition.return_value = 2
    window.maskPromptsDragTo(5, 2)
    assert window.magicPromptsDrawingMask is None
    window.maskPromptsEndDrag()
    assert window.getMagicPromptsMaskPrompts() == []

    # Frame changed after the last move (e.g., with the keyboard): the
    # release does not add the prompt to the new frame
    window.zSliceScrollBar.sliderPosition.return_value = 1
    window.magicPromptsToolbar.promptType.return_value = 'lasso'
    window.maskPromptsMousePress(
        _event(2, 2), right_click=False, negative=False, erase=False
    )
    for x, y in ((8, 2), (8, 8), (2, 8)):
        window.maskPromptsDragTo(x, y)
    window.data[0].frame_i = 1
    window.maskPromptsEndDrag()
    assert window.getMagicPromptsMaskPrompts() == []
    assert window.getMagicPromptsMaskPrompts(frame_i=0) == []


def test_prompts_on_other_zslices_are_not_erased_nor_drawn():
    window = _make_window(SizeZ=3, z=0)
    _drag(window, [(2, 2), (8, 2)])
    window.zSliceScrollBar.sliderPosition.return_value = 1
    _drag(window, [(0, 2), (12, 2)], erase=True)
    prompt, = window.getMagicPromptsMaskPrompts()
    assert prompt['z'] == 0
    rgba = window.renderMagicPromptsMaskPrompts()
    assert not rgba[..., 3].any()
    # z-projection: all the z-slices
    window.zProjComboBox.currentText.return_value = 'max z-projection'
    assert window.renderMagicPromptsMaskPrompts()[..., 3].any()


def test_clear_mask_prompts_all_or_in_zoom():
    window = _make_window(prompt_type='scribble')
    _drag(window, [(1, 1), (3, 1)])
    _drag(window, [(12, 10), (14, 10)])
    window.ax1 = Mock(viewRange=Mock(return_value=((0, 6), (0, 6))))
    window.magicPromptsClearMaskPrompts(None, only_zoom=True)
    prompts = window.getMagicPromptsMaskPrompts()
    assert len(prompts) == 1 and prompts[0]['x0'] >= 10
    window.magicPromptsClearMaskPrompts(None)
    assert window.getMagicPromptsMaskPrompts() == []
    assert window.undoMagicPromptsMaskPrompts()
    assert len(window.getMagicPromptsMaskPrompts()) == 1


def test_prompts_for_model_skip_unsupported_types():
    window = _make_window(
        prompt_type='scribble', model_types=('point', 'scribble')
    )
    _drag(window, [(1, 1), (3, 1)])
    window.magicPromptsToolbar.promptType.return_value = 'lasso'
    _drag(window, [(5.5, 5.5), (9.5, 5.5), (9.5, 9.5)])
    prompts = window.getMagicPromptsMaskPromptsForModel(
        window.magicPromptsToolbar
    )
    assert [p['type'] for p in prompts] == ['scribble']
    assert 'lasso prompts are ignored' in window.logger.warning.call_args[0][0]
    # Copies: the model input is independent of the drawn prompts
    prompts[0]['mask'][:] = False
    assert window.getMagicPromptsMaskPrompts()[0]['mask'].any()

    window.magicPromptsToolbar.model = SimpleNamespace(prompt_types=('point',))
    assert window.getMagicPromptsMaskPromptsForModel(
        window.magicPromptsToolbar
    ) is None


def test_hovered_scribble_shows_its_id(app):
    """The ID of a scribble or lasso was not shown anywhere: the hovered
    one is named in the status bar and next to the cursor."""
    window = _make_window(shape=(3, 12, 16), SizeZ=3, z=1)
    _drag(window, [(2, 3), (8, 3)])
    window.magicPromptsToolbar.promptType.return_value = 'lasso'
    _drag(window, [(2, 8), (8, 8), (8, 11), (2, 11)], negative=True)

    assert window.updateMaskPromptHoverID(5, 3) == '<b>Scribble</b>: ID 5'
    textItem = window.maskPromptHoverTextItem
    window.ax1.addItem.assert_called_once_with(textItem)
    assert textItem.isVisible()
    assert textItem.textItem.toPlainText() == 'Scribble ID 5'
    assert (textItem.pos().x(), textItem.pos().y()) == (5, 3)
    assert window.updateMaskPromptHoverID(5, 9) == '<b>Lasso</b>: negative'
    assert textItem.textItem.toPlainText() == 'Lasso negative'

    # Not on a prompt, outside of the image, prompts of another z-slice
    assert window.updateMaskPromptHoverID(12, 6) is None
    assert not textItem.isVisible()
    window.updateMaskPromptHoverID(5, 3)
    assert window.updateMaskPromptHoverID(None, None) is None
    assert not textItem.isVisible()
    window.zSliceScrollBar.sliderPosition.return_value = 2
    assert window.updateMaskPromptHoverID(5, 3) is None
    # All the z-slices in z-projections
    window.zProjComboBox.currentText.return_value = 'max z-projection'
    assert window.updateMaskPromptHoverID(5, 3) is not None

    # Updated when the prompts change under the still mouse (e.g., undo)
    window.zProjComboBox.currentText.return_value = 'single z-slice'
    window.zSliceScrollBar.sliderPosition.return_value = 1
    window.updateMaskPromptHoverID(5, 3)
    del window.getMagicPromptsMaskPrompts()[0]
    window.drawMagicPromptsMaskPrompts()
    assert not textItem.isVisible()

    # Hidden with the prompts (e.g., Magic prompts turned off)
    window.updateMaskPromptHoverID(5, 9)
    assert textItem.isVisible()
    window.magicPromptsToolButton.isChecked.return_value = False
    window.drawMagicPromptsMaskPrompts()
    assert not textItem.isVisible()
    assert window.updateMaskPromptHoverID(5, 3) is None


@pytest.mark.parametrize('isHoverImg1, isExit', [
    (True, False), (False, False), (True, True)
])
def test_hover_event_shows_the_hovered_prompt_id(isHoverImg1, isExit):
    """The status bar names the scribble or lasso under the mouse on the
    left image; the label next to the cursor is hidden elsewhere."""
    host = MagicMock()
    host.img1.image = np.zeros((10, 10))
    host.currentLab2D = np.zeros((10, 10), np.uint32)
    host.gui_setCursor.return_value = collections.defaultdict(bool)
    host.hoverValuesFormatted.return_value = 'x=3, y=4'
    host.updateMaskPromptHoverID.return_value = '<b>Scribble</b>: ID 5'
    event = MagicMock(isExit=MagicMock(return_value=isExit))
    event.pos.return_value = (3, 4)

    gui_main_hover_cursors.HoverEventsGuiElements.gui_hoverEventImg1(
        host, event, isHoverImg1=isHoverImg1
    )

    calls = host.updateMaskPromptHoverID.call_args_list
    if isHoverImg1 and not isExit:
        assert calls == [call(3, 4)]
        host.wcLabel.setText.assert_called_with(
            'x=3, y=4 | <b>Scribble</b>: ID 5'
        )
        return
    assert calls == [call(None, None)]
    if not isExit:
        host.wcLabel.setText.assert_called_with('x=3, y=4')


def test_mask_prompts_hidden_without_magic_prompts_or_other_types():
    window = _make_window(model_types=('point', 'box', 'scribble', 'lasso'))
    _drag(window, [(1, 1), (3, 1)])
    item = window.maskPromptsLayerImg1
    item.reset_mock()
    # Displayed (not editable) with points and boxes
    window.magicPromptsToolbar.promptType.return_value = 'box'
    window.drawMagicPromptsMaskPrompts()
    item.setVisible.assert_called_with(True)
    window.magicPromptsToolbar.promptType.return_value = 'brush_stroke'
    window.drawMagicPromptsMaskPrompts()
    item.setVisible.assert_called_with(False)
    window.magicPromptsToolbar.promptType.return_value = 'scribble'
    window.magicPromptsToolButton.isChecked.return_value = False
    window.drawMagicPromptsMaskPrompts()
    item.setVisible.assert_called_with(False)
    # Models without scribbles and lassos (e.g., micro-sam)
    window.magicPromptsToolButton.isChecked.return_value = True
    window.magicPromptsToolbar.model = SimpleNamespace(
        prompt_types=('point', 'box')
    )
    window.drawMagicPromptsMaskPrompts()
    item.setVisible.assert_called_with(False)


# ---------------------------------------------------------------------------
# MagicPromptsWorker
# ---------------------------------------------------------------------------

class _Client(ModelClient):
    """Model in its isolated worker process (no server)"""
    prompt_types = ('point', 'box', 'scribble', 'lasso')

    def __init__(self, model_name):
        self.model_name = model_name
        self.prompts = []

    def add_prompt(self, **kwargs):
        self.prompts.append(kwargs)

    def segment(self, image, lab=None, **kwargs):
        return np.zeros(np.shape(lab), np.uint32)


def _prompt(prompt_type, prompt_id, z, y0, x0, mask):
    return {
        'type': prompt_type, 'id': prompt_id, 'z': z, 'y0': y0, 'x0': x0,
        'mask': np.asarray(mask, bool)
    }


@pytest.mark.parametrize('SizeZ, zoom', [(1, False), (3, False), (3, True)])
def test_worker_sends_one_full_size_mask_per_prompt(app, SizeZ, zoom):
    img_data = np.zeros((1, SizeZ, 20, 30), np.uint16)[:, :SizeZ]
    if SizeZ == 1:
        img_data = img_data[:, 0]
        lab = np.zeros((20, 30), np.uint32)
    else:
        lab = np.zeros((SizeZ, 20, 30), np.uint32)
    posData = SimpleNamespace(lab=lab, SizeZ=SizeZ)
    z = None if SizeZ == 1 else 2
    prompts = [
        _prompt('scribble', 4, z, 6, 12, np.ones((1, 5))),
        _prompt('lasso', 0, z, 8, 11, np.ones((3, 3))),
    ]
    image = img_data[0]
    origin = (0, 0, 0)
    if zoom:
        image = img_data[0][..., 5:15, 10:20]
        origin = (0, 5, 10)
        prompts = prompt_utils.clip_mask_prompts_to_zoom(
            prompts, 5, 10, 15, 20
        )
    model = _Client('nnInteractive')
    worker = gui_workers_segmentation_tracking.MagicPromptsWorker(
        posData, image, None, model, {}, image_origin=origin,
        global_image=img_data[0], mask_prompts=prompts
    )
    critical = []
    worker.signals.critical.connect(critical.append)
    worker.run()
    assert not critical, critical

    scribble, lasso = model.prompts
    assert scribble['prompt_type'] == 'scribble' and scribble['prompt_id'] == 4
    assert lasso['prompt_type'] == 'lasso' and lasso['prompt_id'] == 0
    for sent in (scribble, lasso):
        assert sent['prompt'].shape == np.shape(image)
        assert sent['prompt'].dtype == bool
        assert sent['image_origin'] == origin
        # Built-in model in its own environment: the image is not sent with
        # the prompts if they refer to the segmented image
        assert (sent['image'] is None) == (not zoom)
    expected = np.zeros(np.shape(img_data[0]), bool)
    if SizeZ == 1:
        expected[6, 12:17] = True
    else:
        expected[2, 6, 12:17] = True
    if zoom:
        expected = expected[..., 5:15, 10:20]
    assert np.array_equal(scribble['prompt'], expected)


def test_worker_ignores_prompts_outside_of_the_image(app, capsys):
    posData = SimpleNamespace(lab=np.zeros((3, 10, 10), np.uint32), SizeZ=3)
    image = np.zeros((3, 10, 10))
    model = _Client('nnInteractive')
    worker = gui_workers_segmentation_tracking.MagicPromptsWorker(
        posData, image, None, model, {},
        mask_prompts=[_prompt('scribble', 2, 5, 1, 1, np.ones((2, 2)))]
    )
    worker.run()
    assert model.prompts == []
    assert 'outside of the image' in capsys.readouterr().out


def test_mask_prompt_types_constant_matches_toolbar():
    assert prompt_annotations.MASK_PROMPT_TYPES == ('scribble', 'lasso')
    toolbar_cls = gui_widgets_points_layer_widgets.MagicPromptsToolbar
    for prompt_type in prompt_annotations.MASK_PROMPT_TYPES:
        assert prompt_type in toolbar_cls.promptTypeKeyToText
