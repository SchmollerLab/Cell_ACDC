"""Adding and removing points of a points layer (also the point prompts of
the promptable models) by clicking on the left image of the main GUI.

With z-stacks, points are added and removed only in "single z-slice" mode
(as boxes, scribbles and lassos): a projection shows the points of every
z-slice, and a point added there went to the z-slice of the scrollbar,
which is not shown, while removing it was refused (PR #1387 manual test).

The real `guiWin.gui_mousePressEventImg1` runs on a stub host: unknown
attributes are unchecked widgets (`_Off`).
"""
from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QApplication

from cellacdc.gui.dialogs import warning_boxes as gui_dialogs_warning_boxes
from cellacdc.gui.main_window import (
    mouse_left_image as gui_main_mouse_left_image,
    points_layers as gui_main_points_layers,
    window as gui_window,
)

pytestmark = pytest.mark.gui

# Modules of the tested handlers (`tests/related_tests.py` relates the test
# files to the modules they import)
COVERED_MODULES = (gui_main_mouse_left_image, gui_main_points_layers)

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


class _Host:
    """Stub `guiWin` with the points layer "Click to annotate point" of a
    z-stack (one point with id 1 on z-slice `Z_SLICE` of frame 0)."""

    REAL_METHODS = (
        'gui_mousePressEventImg1', 'canEditPointsInCurrentView',
        'removeClickedPoints', 'addClickedPoint',
    )

    def __init__(self, zProj, hovered):
        # 2D masks of the z-stack
        self.data = [SimpleNamespace(
            SizeZ=5, frame_i=0, lab=np.zeros((40, 40), np.uint32)
        )]
        self.pos_i = 0
        self.magicPromptsDrawingBox = None
        self.modeComboBox = SimpleNamespace(
            currentText=lambda: 'Segmentation and Tracking'
        )
        self.zProjComboBox = SimpleNamespace(currentText=lambda: zProj)
        self.zSliceScrollBar = SimpleNamespace(sliderPosition=lambda: Z_SLICE)
        self.togglePointsLayerAction = SimpleNamespace(isChecked=lambda: True)
        point = _Point(10.0, 12.0, point_id=1)
        self.action = SimpleNamespace(
            pointsData={0: {0: {Z_SLICE: {
                'x': [point.x()], 'y': [point.y()], 'id': [1]
            }}}},
            zRadius=0, snapToMax=False,
            scatterItem=SimpleNamespace(
                pointsAt=lambda pos: [point] if hovered else []
            ),
        )
        self.button = SimpleNamespace(
            action=self.action, pointIdSpinbox=Mock(),
        )
        self.buttonAddPointsByClickingActive = lambda: self.button
        for name in (
                'storeUndoAddPoint', 'drawPointsLayers', 'markPointsLayerDirty',
                'isMiddleClick', 'isPanImageClick'
            ):
            setattr(self, name, Mock(name=name, return_value=False))
        self.getAddedPointId = Mock(return_value=2)
        self.getClickedPointNewId = Mock(return_value=3)
        self.get_2Dlab = lambda lab, force_z=True: lab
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


@pytest.mark.parametrize('click', ['add', 'remove'])
def test_points_are_not_edited_in_a_projection(app, warnings, click):
    host = _Host(PROJECTION, hovered=click == 'remove')
    x, y = (10.0, 12.0) if click == 'remove' else (30.0, 20.0)

    host.gui_mousePressEventImg1(_MouseEvent(x, y))

    assert host.points() == [(Z_SLICE, 10.0, 12.0, 1)]
    warnings.assert_called_once_with(qparent=host)
    host.storeUndoAddPoint.assert_not_called()


@pytest.mark.parametrize('click', ['add', 'remove'])
def test_points_are_edited_on_the_shown_z_slice(app, warnings, click):
    host = _Host(SINGLE_Z, hovered=click == 'remove')
    x, y = (10.0, 12.0) if click == 'remove' else (30.0, 20.0)

    host.gui_mousePressEventImg1(_MouseEvent(x, y))

    if click == 'remove':
        assert host.points() == []
    else:
        assert host.points() == [
            (Z_SLICE, 10.0, 12.0, 1), (Z_SLICE, 30.0, 20.0, 2)
        ]
    warnings.assert_not_called()
    host.storeUndoAddPoint.assert_called_once_with(host.action)
