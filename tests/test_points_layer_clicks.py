"""Adding and removing points of a points layer (also the point prompts of
the promptable models) by clicking on the left image of the main GUI.

With z-stacks, points are added and removed only in "single z-slice" mode
(as boxes, scribbles and lassos): a projection shows the points of every
z-slice, and a point added there went to the z-slice of the scrollbar,
which is not shown, while removing it was refused (PR #1387 manual test).
Except the point prompts of the promptable models with 2D masks of a
z-stack: the model segments the displayed projection and ignores the z of
the points, so they are added and removed in projections too.

Magic prompts itself stays on in projections with 3D masks (the prompts
refuse the edits), and turning it off and on keeps the points layer
clicking (PR #1387 manual test).

The real `guiWin.gui_mousePressEventImg1` runs on a stub host: unknown
attributes are unchecked widgets (`_Off`); the Magic prompts tests build
the real window.
"""
from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QAction, QApplication, QButtonGroup, QMainWindow, QToolBar, QToolButton
)

from cellacdc.gui.dialogs import warning_boxes as gui_dialogs_warning_boxes
from cellacdc.gui.main_window import (
    frame_navigation as gui_main_frame_navigation,
    magic_prompts as gui_main_magic_prompts,
    mouse_left_image as gui_main_mouse_left_image,
    points_layers as gui_main_points_layers,
    toolbars as gui_main_toolbars,
    window as gui_window,
)

pytestmark = pytest.mark.gui

# Modules of the tested handlers (`tests/related_tests.py` relates the test
# files to the modules they import)
COVERED_MODULES = (
    gui_main_mouse_left_image, gui_main_points_layers,
    gui_main_frame_navigation, gui_main_magic_prompts, gui_main_toolbars,
)

LEFT = Qt.MouseButton.LeftButton
PROJECTION = 'max z-projection'
SINGLE_Z = 'single z-slice'
Z_SLICE = 2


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


class _Point:
    def __init__(self, x, y, point_id=None):
        self._x, self._y, self._id = x, y, point_id

    def x(self):
        return self._x

    def y(self):
        return self._y

    def pos(self):
        return self

    def data(self):
        return self._id


class _MouseEvent:
    def __init__(self, x, y):
        self._pos = _Point(x, y)

    def button(self):
        return LEFT

    def pos(self):
        return self._pos

    screenPos = pos


# Points of frame 0: (z, x, y, id). Object 1 has a prompt on two z-slices
POINT_Z = (Z_SLICE, 10.0, 12.0, 1)
POINT_OTHER_Z = (4, 25.0, 5.0, 1)


class _Host:
    """Stub `guiWin` with a points layer of a z-stack: "Click to annotate
    point", or the point prompts of the promptable models (`prompts`)."""

    REAL_METHODS = (
        'gui_mousePressEventImg1', 'canEditPointsInCurrentView',
        'removeClickedPoints', 'addClickedPoint',
        'isMagicPrompts2DmasksOfZstack',
    )

    def __init__(self, zProj, hovered=None, prompts=False, masks3D=False):
        SizeZ = 5
        lab_shape = (SizeZ, 40, 40) if masks3D else (40, 40)
        self.data = [SimpleNamespace(
            SizeZ=SizeZ, frame_i=0, lab=np.zeros(lab_shape, np.uint32)
        )]
        self.pos_i = 0
        self.magicPromptsDrawingBox = None
        self.modeComboBox = SimpleNamespace(
            currentText=lambda: 'Segmentation and Tracking'
        )
        self.zProjComboBox = SimpleNamespace(currentText=lambda: zProj)
        self.zSliceScrollBar = SimpleNamespace(sliderPosition=lambda: Z_SLICE)
        self.togglePointsLayerAction = SimpleNamespace(
            isChecked=lambda: not prompts
        )
        self.magicPromptsToolButton = SimpleNamespace(
            isChecked=lambda: prompts
        )
        pointsData = {}
        for z, x, y, point_id in (POINT_Z, POINT_OTHER_Z):
            z_data = pointsData.setdefault(z, {'x': [], 'y': [], 'id': []})
            z_data['x'].append(x)
            z_data['y'].append(y)
            z_data['id'].append(point_id)
        hoveredPoints = []
        if hovered is not None:
            hoveredPoints = [_Point(*hovered[1:3], point_id=hovered[3])]
        self.action = SimpleNamespace(
            pointsData={0: {0: pointsData}},
            zRadius=0, snapToMax=False,
            scatterItem=SimpleNamespace(pointsAt=lambda pos: hoveredPoints),
        )
        self.button = SimpleNamespace(
            action=self.action, pointIdSpinbox=Mock(),
        )
        self.promptPointsLayerClickButtons = (
            lambda: [self.button] if prompts else []
        )
        self.buttonAddPointsByClickingActive = lambda: self.button
        for name in (
                'storeUndoAddPoint', 'drawPointsLayers', 'markPointsLayerDirty',
                'isMiddleClick', 'isPanImageClick'
            ):
            setattr(self, name, Mock(name=name, return_value=False))
        self.getAddedPointId = Mock(return_value=2)
        self.getClickedPointNewId = Mock(return_value=3)
        self.get_2Dlab = (
            lambda lab, force_z=True: lab if lab.ndim == 2 else lab[Z_SLICE]
        )
        for name in self.REAL_METHODS:
            func = getattr(gui_window.guiWin, name)
            func = getattr(func, '__wrapped__', func)
            setattr(self, name, MethodType(func, self))

    def __getattr__(self, name):
        if name.startswith('__'):
            raise AttributeError(name)
        return _Off()

    def points(self):
        """(z, x, y, id) of every point of frame 0."""
        return sorted(
            (z, x, y, point_id)
            for z, z_data in self.action.pointsData[0][0].items()
            for x, y, point_id in zip(z_data['x'], z_data['y'], z_data['id'])
        )


@pytest.fixture
def warnings(monkeypatch):
    warn = Mock()
    monkeypatch.setattr(
        gui_dialogs_warning_boxes, 'warnCannotAddRemovePointsProjection', warn
    )
    return warn


NEW_POINT = (30.0, 20.0)


@pytest.mark.parametrize('layer', ['points', 'prompts with 3D masks'])
@pytest.mark.parametrize('click', ['add', 'remove'])
def test_points_are_not_edited_in_a_projection(app, warnings, click, layer):
    host = _Host(
        PROJECTION, hovered=POINT_OTHER_Z if click == 'remove' else None,
        prompts=layer != 'points', masks3D=True
    )
    x, y = POINT_OTHER_Z[1:3] if click == 'remove' else NEW_POINT

    host.gui_mousePressEventImg1(_MouseEvent(x, y))

    assert host.points() == sorted([POINT_Z, POINT_OTHER_Z])
    warnings.assert_called_once_with(qparent=host)
    host.storeUndoAddPoint.assert_not_called()


def test_points_layer_is_not_edited_in_a_projection_with_2D_masks(
        app, warnings
    ):
    """Only the point prompts ignore the z of the points with 2D masks."""
    host = _Host(PROJECTION, prompts=False, masks3D=False)

    host.gui_mousePressEventImg1(_MouseEvent(*NEW_POINT))

    assert host.points() == sorted([POINT_Z, POINT_OTHER_Z])
    warnings.assert_called_once_with(qparent=host)


@pytest.mark.parametrize('click', ['add', 'remove'])
def test_prompts_are_edited_in_a_projection_with_2D_masks(
        app, warnings, click
    ):
    """The point is added to the z-slice of the scrollbar (ignored by the
    model) and removed from its own z-slice (any z-slice is displayed),
    leaving the other prompt of the same object."""
    host = _Host(
        PROJECTION, hovered=POINT_OTHER_Z if click == 'remove' else None,
        prompts=True, masks3D=False
    )
    x, y = POINT_OTHER_Z[1:3] if click == 'remove' else NEW_POINT

    host.gui_mousePressEventImg1(_MouseEvent(x, y))

    if click == 'remove':
        assert host.points() == [POINT_Z]
    else:
        assert host.points() == sorted([
            POINT_Z, POINT_OTHER_Z, (Z_SLICE, *NEW_POINT, 2)
        ])
    warnings.assert_not_called()
    host.storeUndoAddPoint.assert_called_once_with(host.action)


@pytest.mark.parametrize('click', ['add', 'remove'])
def test_points_are_edited_on_the_shown_z_slice(app, warnings, click):
    host = _Host(SINGLE_Z, hovered=POINT_Z if click == 'remove' else None)
    x, y = POINT_Z[1:3] if click == 'remove' else NEW_POINT

    host.gui_mousePressEventImg1(_MouseEvent(x, y))

    if click == 'remove':
        assert host.points() == [POINT_OTHER_Z]
    else:
        assert host.points() == sorted([
            POINT_Z, POINT_OTHER_Z, (Z_SLICE, *NEW_POINT, 2)
        ])
    warnings.assert_not_called()
    host.storeUndoAddPoint.assert_called_once_with(host.action)


def test_removing_a_point_keeps_the_others_with_the_same_id(app, warnings):
    """Three points of one object on the same z-slice: only the clicked one
    is removed. Removing its x and y values one by one paired the x of one
    remaining point with the y of the other."""
    host = _Host(SINGLE_Z, hovered=POINT_Z)
    z_data = host.action.pointsData[0][0][Z_SLICE]
    _, x, y, point_id = POINT_Z
    # Same x as the clicked point, then same y as the clicked point
    z_data['x'][:0] = [x, 3.0]
    z_data['y'][:0] = [30.0, y]
    z_data['id'][:0] = [point_id, point_id]

    host.gui_mousePressEventImg1(_MouseEvent(x, y))

    assert host.points() == sorted([
        (Z_SLICE, x, 30.0, point_id), (Z_SLICE, 3.0, y, point_id),
        POINT_OTHER_Z
    ])


@pytest.fixture
def win(app):
    win = gui_window.guiWin(app)
    win.run()
    yield win
    win.close()


@pytest.mark.slow
def test_magic_prompts_stays_on_in_a_projection_with_3D_masks(win):
    """Switching to a projection with 3D masks disabled and unchecked Magic
    prompts (hiding its toolbars); the prompts refuse the edits instead."""
    win.isSegm3D = True
    win.magicPromptsToolButton.blockSignals(True)
    win.magicPromptsToolButton.setChecked(True)

    win.setZprojDisabled(True)

    assert win.magicPromptsToolButton.isEnabled()
    assert win.magicPromptsToolButton.isChecked()
    # Other edit tools are still disabled (e.g., the magic wand)
    assert not win.wandToolButton.isEnabled()


class _PromptsHost:
    """Stub `guiWin` with Magic prompts (points prompt type, model
    initialized) and the click-to-add button of its points layer: the real
    toggle slot and prompt type handling, Mocks for the rest."""

    REAL_METHODS = (
        'magicPrompts_cb', 'applyMagicPromptsPromptType',
        'uncheckLeftClickButtons', 'promptPointsLayerClickButtons',
        'uncheckMagicPromptsForOtherTool', 'uncheckQButton',
        'deactivatePromptPointsLayerClickButtons',
        'reactivatePromptPointsLayerClickButtons', 'pointsLayerToggled',
    )

    def __init__(self):
        self.magicPromptsToolButton = QToolButton()
        self.magicPromptsToolButton.setCheckable(True)
        self.magicPromptsToolbar = Mock(promptType=Mock(return_value='point'))
        self.promptSegmentPointsLayerToolbar = QToolBar()
        self.promptSegmentPointsLayerToolbar.isPointsLayerInit = True
        # The first action of the toolbar is not a layer
        self.promptSegmentPointsLayerToolbar.addAction('Add points layer')
        action = QAction(self.promptSegmentPointsLayerToolbar)
        action.layerTypeIdx = 4
        action.scatterItem = Mock()
        action.button = QToolButton()
        action.button.setCheckable(True)
        action.button.action = action
        self.promptSegmentPointsLayerToolbar.addAction(action)
        self.pointsButton = action.button
        self.brushButton = QToolButton()
        self.brushButton.setCheckable(True)
        self.leftClickButtons = [self.pointsButton, self.brushButton]
        # Right-click tools (e.g., Edit ID), also with the points buttons
        self.editIDButton = QToolButton()
        self.editIDButton.setCheckable(True)
        self.checkableQButtonsGroup = QButtonGroup()
        self.checkableQButtonsGroup.setExclusive(False)
        self.checkableQButtonsGroup.addButton(self.pointsButton)
        self.checkableQButtonsGroup.addButton(self.editIDButton)
        self.controlToolBars = []
        self.promptPointsButtonsToRecheck = []
        self.undoAddPointQueueMapper = {}
        for name in self.REAL_METHODS:
            func = getattr(gui_window.guiWin, name)
            func = getattr(func, '__wrapped__', func)
            setattr(self, name, MethodType(func, self))
        self.magicPromptsToolButton.toggled.connect(self.magicPrompts_cb)
        # "Activate points layer" (shows the points layers toolbar)
        self.togglePointsLayerAction = QAction()
        self.togglePointsLayerAction.setCheckable(True)
        self.togglePointsLayerAction.toggled.connect(self.pointsLayerToggled)
        self.pointsLayersNeverToggled = False
        # Points layers toolbar with a click-to-add layer
        self.pointsLayersToolbar = Mock()
        layerAction = QAction(self.promptSegmentPointsLayerToolbar)
        layerAction.layerTypeIdx = 4
        layerAction.button = QToolButton()
        layerAction.button.setCheckable(True)
        self.pointsLayersToolbar.actions.return_value = [layerAction]
        self.layerClickButton = layerAction.button
        self.leftClickButtons.append(self.layerClickButton)

    def __getattr__(self, name):
        if name.startswith('__'):
            raise AttributeError(name)
        mock = Mock(name=name)
        setattr(self, name, mock)
        return mock


def test_turning_magic_prompts_off_and_on_keeps_adding_points(app):
    """Turning Magic prompts on unchecks the other left-click buttons, which
    unchecked the click-to-add button of its points layer for good after
    Magic prompts was turned off (no add-points cursor, no points added)."""
    host = _PromptsHost()
    host.magicPromptsToolButton.setChecked(True)
    host.pointsButton.setChecked(True)

    host.magicPromptsToolButton.setChecked(False)
    assert not host.pointsButton.isChecked()
    host.magicPromptsToolButton.setChecked(True)

    assert host.pointsButton.isChecked()


def _activate_tool(host, tool):
    """As the slots of the tools do when they are checked"""
    if tool == 'brush':
        # `Brush_cb`
        host.brushButton.setChecked(True)
        host.uncheckLeftClickButtons(host.brushButton)
    elif tool == 'keep_ids':
        # `keepIDs_cb`
        host.uncheckLeftClickButtons(None)
    else:
        # A click on a button of `checkableQButtonsGroup` (Edit ID, Copy
        # lost object, ...) checks it, then emits `buttonClicked`
        host.editIDButton.setChecked(True)
        host.uncheckQButton(host.editIDButton)


@pytest.mark.parametrize('tool', ['brush', 'keep_ids', 'edit_id'])
@pytest.mark.parametrize('prompt_type', ['point', 'box'])
def test_other_tool_and_magic_prompts_again_keep_adding_points(
        app, prompt_type, tool
    ):
    """Picking another tool (e.g., brush, Keep IDs, Edit ID) unchecked the
    click-to-add button of the prompts points layer for good: turning Magic
    prompts on again did not check it (no add-points cursor). The tool now
    turns Magic prompts off, which records the button."""
    host = _PromptsHost()
    host.magicPromptsToolbar.promptType.return_value = prompt_type
    host.magicPromptsToolButton.setChecked(True)
    host.pointsButton.setChecked(True)

    _activate_tool(host, tool)
    assert not host.magicPromptsToolButton.isChecked()
    assert not host.pointsButton.isChecked()

    host.magicPromptsToolButton.setChecked(True)

    assert host.pointsButton.isChecked()
    assert not host.brushButton.isChecked()


def test_unchecking_another_tool_keeps_magic_prompts_on(app):
    """Clicking a checked right-click tool to turn it off (also emits
    `buttonClicked`) leaves Magic prompts on, and so does a click on the
    points button of Magic prompts."""
    host = _PromptsHost()
    host.editIDButton.setChecked(True)
    host.magicPromptsToolButton.setChecked(True)

    host.editIDButton.setChecked(False)
    host.uncheckQButton(host.editIDButton)
    host.pointsButton.setChecked(True)
    host.uncheckQButton(host.pointsButton)

    assert host.magicPromptsToolButton.isChecked()
    assert host.pointsButton.isChecked()


def test_second_level_toolbar_stays_visible_with_control_toolbars(app):
    """Turning Magic prompts on (its points button calls
    `uncheckLeftClickButtons` while the Magic prompts toolbar is shown) hid
    the second level toolbar (delete object action); turning Magic prompts
    off then left the row empty and the image zoomed out."""
    host = _PromptsHost()
    window = QMainWindow()
    host.secondLevelToolbar = QToolBar()
    magicPromptsToolbar = QToolBar()
    magicPromptsToolbar.keepVisibleWhenActive = True
    otherToolbar = QToolBar()
    window.addToolBar(host.secondLevelToolbar)
    window.addToolBar(magicPromptsToolbar)
    window.addToolBar(otherToolbar)
    host.controlToolBars = [magicPromptsToolbar, otherToolbar]
    window.show()

    host.uncheckLeftClickButtons(host.pointsButton)

    assert host.secondLevelToolbar.isVisible()
    assert magicPromptsToolbar.isVisible()
    assert not otherToolbar.isVisible()
    window.close()


def test_magic_prompts_unchecks_the_other_tools(app):
    """Turning Magic prompts on left the tools that are not left-click
    buttons checked (fill holes, move mask, Edit ID, separate, exclude from
    analysis, annotate as dead: `checkableQButtonsGroup`), but re-checks the
    points button of its points layer."""
    host = _PromptsHost()
    host.magicPromptsToolButton.setChecked(True)
    host.pointsButton.setChecked(True)
    host.magicPromptsToolButton.setChecked(False)
    host.editIDButton.setChecked(True)

    host.magicPromptsToolButton.setChecked(True)

    assert not host.editIDButton.isChecked()
    assert host.pointsButton.isChecked()


@pytest.mark.parametrize('activated', ['points layer', 'magic prompts'])
def test_magic_prompts_and_the_points_layer_turn_each_other_off(
        app, monkeypatch, activated
    ):
    """With both on, a click added either a prompt or a point of a points
    layer, and nothing showed which one (found in manual testing)."""
    monkeypatch.setattr(gui_main_points_layers, 'QTimer', Mock())
    host = _PromptsHost()
    if activated == 'points layer':
        host.magicPromptsToolButton.setChecked(True)
        host.togglePointsLayerAction.setChecked(True)
        assert not host.magicPromptsToolButton.isChecked()
    else:
        host.togglePointsLayerAction.setChecked(True)
        host.magicPromptsToolButton.setChecked(True)
        assert not host.togglePointsLayerAction.isChecked()
        host.pointsLayersToolbar.setVisible.assert_called_with(False)


def test_points_layer_click_button_is_checked_again_after_magic_prompts(
        app, monkeypatch
    ):
    """Turning Magic prompts on unchecks the click-to-add button of the
    points layers: turning the points layer on again checks it again, as
    Magic prompts does with its own."""
    monkeypatch.setattr(gui_main_points_layers, 'QTimer', Mock())
    host = _PromptsHost()
    host.togglePointsLayerAction.setChecked(True)
    host.layerClickButton.setChecked(True)

    host.magicPromptsToolButton.setChecked(True)
    assert not host.layerClickButton.isChecked()
    host.togglePointsLayerAction.setChecked(True)

    assert host.layerClickButton.isChecked()
    assert not host.magicPromptsToolButton.isChecked()
