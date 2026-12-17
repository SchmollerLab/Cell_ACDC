"""Right-click menu of the main GUI's points layer buttons (issue #1324).

The menu is built once in `PointsLayerToolButton.initContextMenu` and shown
later: its actions were referenced only by local variables, so PyQt deleted
them and Qt refused to show the empty menu ("Not setting mouse grab for
invisible window"). The layers are added by the real
`guiWin.addPointsLayer` on a stub host, and the menu actions run the real
main GUI handlers (edit appearance, remove, show ids).
"""
import gc
from types import SimpleNamespace
from unittest.mock import Mock

import pyqtgraph as pg
import pytest
from qtpy.QtCore import Qt
from qtpy.QtGui import QColor, QKeySequence
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QAction, QApplication, QMainWindow, QToolButton

from cellacdc.gui.main_window import window as gui_window
from cellacdc.gui.widgets import (
    points_layer_widgets as gui_widgets_points_layer_widgets
)
from cellacdc.shared.dialogs import image_tools as dialogs_image_tools
from cellacdc.shared.widgets import toolbars as widgets_toolbars

pytestmark = pytest.mark.gui

MENU_TEXTS = ['Edit points appearance...', 'Remove points', 'Show point ids']


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


_guiWin = gui_window.guiWin


class _Host(QMainWindow):
    KEY_EVENT_KEYS = _guiWin.KEY_EVENT_KEYS
    addPointsLayer = _guiWin.addPointsLayer
    checkLoadedTableIds = _guiWin.checkLoadedTableIds
    setPointsLayerLoadedDfEndanme = _guiWin.setPointsLayerLoadedDfEndanme
    loadPointsLayerWeighingData = _guiWin.loadPointsLayerWeighingData
    setPointsLayerColors = _guiWin.setPointsLayerColors
    editPointsLayerAppearance = _guiWin.editPointsLayerAppearance
    removePointsLayer = _guiWin.removePointsLayer
    showPointsLayerIdsToggled = _guiWin.showPointsLayerIdsToggled
    pointLayerToolbuttonToggled = _guiWin.pointLayerToolbuttonToggled
    reservedShortcuts = _guiWin.reservedShortcuts
    userKeyButtons = _guiWin.userKeyButtons

    def __init__(self):
        super().__init__()
        self.zoomOutKeyValue = Qt.Key.Key_H
        self.widgetsWithShortcut = {}
        self.customAnnotDict = {}
        self.logger = Mock()
        self.drawPointsLayers = Mock()
        self.data = [SimpleNamespace()]
        self.pos_i = 0
        self.plotWidget = pg.PlotWidget()
        self.ax1 = self.plotWidget.getPlotItem()
        # Only the layers of the promptable models' toolbar are special
        self.promptSegmentPointsLayerToolbar = object()
        self.pointsLayersToolbar = (
            gui_widgets_points_layer_widgets.PointsLayersToolbar(parent=self)
        )
        self.addToolBar(self.pointsLayersToolbar)
        self.pointsLayersToolbars = [self.pointsLayersToolbar]
        # "Activate points layer" (`addPointsLayer` turns it on)
        self.togglePointsLayerAction = QAction(self)
        self.togglePointsLayerAction.setCheckable(True)
        self.ripCellButton = QToolButton(self)
        self.ripCellButton.setShortcut('D')
        self.ripCellButton.setToolTip('Name: Annotate cell as dead')
        self.pointsLayersToolbar.addWidget(self.ripCellButton)

    def addCentroidsLayer(self, key='J'):
        """Add a centroids layer as after OK in the Add points layer
        dialog; returns its tool button."""
        self.addPointsWin = SimpleNamespace(
            cancel=False, symbol='o', color=QColor(255, 0, 0), pointSize=5,
            zHeight=1, keySequence=QKeySequence(key),
            state=lambda: {
                'symbol': "'o' circle (default)", 'color': (255, 0, 0),
                'pointSize': 5, 'shortcut': key, 'zHeight': 1
            },
            layerType='Centroids', layerTypeIdx=0, loadedDf=None,
            pointsData={}, loadedDfInfo=None, weighingChannel='',
        )
        self.addPointsLayer()
        return self.pointsLayersToolbar.widgetForAction(
            self.pointsLayersToolbar.actions()[-1]
        )


@pytest.fixture
def host(app):
    host = _Host()
    yield host
    host.deleteLater()


def _menu_texts(button):
    return [a.text() for a in button._contextMenu.actions() if a.text()]


def _trigger_menu_action(button, text):
    actions = [a for a in button._contextMenu.actions() if a.text() == text]
    assert len(actions) == 1
    actions[0].trigger()


def test_menu_keeps_its_actions(app):
    button = widgets_toolbars.PointsLayerToolButton('o', color='r')
    gc.collect()
    assert _menu_texts(button) == MENU_TEXTS
    assert not button._contextMenu.isEmpty()
    button.deleteLater()


def test_right_click_shows_the_menu_of_an_added_layer(host, monkeypatch):
    button = host.addCentroidsLayer()
    assert isinstance(button, widgets_toolbars.PointsLayerToolButton)
    gc.collect()
    shown = []
    monkeypatch.setattr(
        button._contextMenu, 'exec',
        lambda pos: shown.append(_menu_texts(button))
    )
    QTest.mouseClick(button, Qt.MouseButton.RightButton)
    assert shown == [MENU_TEXTS]


def _answer_edit_dialog(monkeypatch, symbolCode='s', color=(0, 0, 255),
                        size=9, zHeight=3, shortcut='K'):
    """Make `EditPointsLayerAppearanceDialog.exec_` enter the values and
    press OK once; returns the shortcut warnings it showed."""
    warnings = []

    def exec_(dialog):
        dialog.warnShortcutAlreadyUsed = (
            lambda shortcut, usedBy: warnings.append((shortcut, usedBy))
        )
        groupbox = dialog.appearanceGroupbox
        combobox = groupbox.symbolWidget.widget
        texts = [combobox.itemText(i) for i in range(combobox.count())]
        combobox.setCurrentText(
            next(t for t in texts if t.startswith(f"'{symbolCode}'"))
        )
        groupbox.colorButton.setColor(color)
        groupbox.sizeSpinBox.setValue(size)
        groupbox.zHeightSpinBox.setValue(zHeight)
        groupbox.shortcutWidget.widget.setText(shortcut)
        dialog.ok_cb()

    monkeypatch.setattr(
        dialogs_image_tools.EditPointsLayerAppearanceDialog, 'exec_', exec_
    )
    return warnings


def test_edit_appearance_from_menu_updates_layer_and_button(
        host, monkeypatch
    ):
    button = host.addCentroidsLayer(key='J')
    action = button.action
    oldBrushId0 = action.brushColorId0
    warnings = _answer_edit_dialog(monkeypatch)
    host.drawPointsLayers.reset_mock()

    _trigger_menu_action(button, 'Edit points appearance...')

    assert warnings == []
    assert action.symbol == 's'
    assert action.penColor == (0, 0, 255)
    assert action.brushColor == (0, 0, 255, 100)
    assert action.brushColorId0 != oldBrushId0
    assert action.pointSize == 9
    assert action.zRadius == 1
    assert action.state['shortcut'] == 'K'
    assert action.scatterItem.opts['symbol'] == 's'
    assert action.scatterItem.opts['size'] == 9
    # The button icon shows the new symbol and color
    assert button.symbol == 's'
    assert button.penColor.getRgb()[:3] == (0, 0, 255)
    # The new key is used, the old one is free again
    assert button.shortcut() == QKeySequence('K')
    reserved = host.reservedShortcuts()
    assert 'K' in reserved and 'J' not in reserved
    host.drawPointsLayers.assert_called_once_with(computePointsLayers=False)

    # Editing again with the layer's own key is not refused
    warnings = _answer_edit_dialog(monkeypatch, symbolCode='d', shortcut='K')
    _trigger_menu_action(button, 'Edit points appearance...')
    assert warnings == []
    assert action.symbol == 'd'


def test_edit_appearance_refuses_key_used_by_another_tool(host, monkeypatch):
    button = host.addCentroidsLayer(key='J')
    action = button.action
    warnings = _answer_edit_dialog(monkeypatch, shortcut='D')

    _trigger_menu_action(button, 'Edit points appearance...')

    # The dialog stays open on refusal (here: never answered again), so the
    # layer is unchanged
    assert warnings == [('D', 'Annotate cell as dead')]
    assert button.shortcut() == QKeySequence('J')
    assert action.symbol == 'o'
    assert action.penColor == (255, 0, 0)


def test_edit_appearance_can_clear_the_key(host, monkeypatch):
    button = host.addCentroidsLayer(key='J')
    _answer_edit_dialog(monkeypatch, shortcut='')
    _trigger_menu_action(button, 'Edit points appearance...')
    assert button.shortcut().isEmpty()


def test_show_point_ids_from_menu(host):
    button = host.addCentroidsLayer()
    scatterItem = button.action.scatterItem
    assert scatterItem.drawIds
    host.drawPointsLayers.reset_mock()

    _trigger_menu_action(button, 'Show point ids')

    assert not scatterItem.drawIds
    host.drawPointsLayers.assert_called_once()
    _trigger_menu_action(button, 'Show point ids')
    assert scatterItem.drawIds


def test_remove_points_from_menu(host):
    button = host.addCentroidsLayer(key='J')
    scatterItem = button.action.scatterItem
    toolbar = host.pointsLayersToolbar
    assert scatterItem in host.ax1.items
    assert 'J' in host.reservedShortcuts()

    _trigger_menu_action(button, 'Remove points')

    widgets = [toolbar.widgetForAction(a) for a in toolbar.actions()]
    assert button not in widgets
    assert scatterItem not in host.ax1.items
    assert 'J' not in host.reservedShortcuts()
