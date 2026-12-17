"""Segmentation and tracking tools of the main GUI do not stay active in the
annotation modes (cell cycle analysis, lineage tree): leaving "Segmentation
and Tracking" unchecks every tool (`setEnabledEditToolbarButton`), and the
paths that ran segmentation edits in those modes anyway check the mode:
double right-click Edit ID, hidden deletion ROIs, automatic segmentation,
mode switches while a non-blocking model window is open, mouse-button
bindings of the shortcut editor.

The click paths run the real `guiWin` handlers on the stub host of
`tests/test_edit_prompt_scopes.py`.
"""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pyqtgraph as pg
import pytest
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QAction, QApplication, QMainWindow, QToolButton
)

from cellacdc.gui.main_window import (
    mouse_left_image as gui_main_mouse_left_image,
    window as gui_window,
)
from cellacdc.shared.dialogs import (
    model_params as dialogs_model_params,
    model_selection as dialogs_model_selection,
)
from cellacdc.shared.widgets import toolbars as widgets_toolbars
from tests.test_edit_prompt_scopes import (
    LEFT, RIGHT, SHAPE, _Host, _img1_press_host, _lab, _Mode, _MouseEvent
)

pytestmark = pytest.mark.gui

G = gui_window.guiWin
SEGM = 'Segmentation and Tracking'
CCA = 'Cell cycle analysis'
LIN = 'Normal division: Lineage tree'


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


@pytest.mark.slow
def test_leaving_segmentation_mode_unchecks_every_tool(app):
    """Also the tools that Escape does not uncheck (curvature tool, z
    interpolation, Magic prompts) and the wand, which was registered as a
    second eraser."""
    win = G(app)
    tools = []
    try:
        win.run()
        tools = [
            win.editToolBar.widgetForAction(action)
            for action in win.editToolBar.actions()
        ]
        tools = [
            tool for tool in tools
            if isinstance(tool, QToolButton) and tool.isCheckable()
        ]
        tools += [win.interpZButton, win.magicPromptsToolButton]
        # Click-to-add button of a points layer of Magic prompts (the first
        # action of the toolbar is not a layer)
        promptsToolbar = win.promptSegmentPointsLayerToolbar
        assert promptsToolbar.actions()
        promptAction = QAction(promptsToolbar)
        promptAction.layerTypeIdx = 4
        promptAction.scatterItem = Mock()
        promptAction.button = QToolButton(promptsToolbar)
        promptAction.button.setCheckable(True)
        promptAction.button.action = promptAction
        promptsToolbar.addAction(promptAction)
        tools.append(promptAction.button)
        assert win.wandToolButton in tools
        assert win.curvToolButton in tools
        for tool in tools:
            # No data loaded: their slots would need it
            tool.blockSignals(True)
            tool.setChecked(True)

        win.setEnabledEditToolbarButton(enabled=False)

        assert [tool for tool in tools if tool.isChecked()] == []
        promptAction.scatterItem.setVisible.assert_called_with(False)
        # They segment right after adding the model
        assert not win.addCustomModelFrameAction.isEnabled()
        assert not win.addCustomModelVideoAction.isEnabled()
        win.setEnabledEditToolbarButton(enabled=True)
        assert win.addCustomModelFrameAction.isEnabled()
        assert win.addCustomModelVideoAction.isEnabled()
        # Snapshots only: on time-lapses (manual test of #1416) it was shown
        # but could not be checked
        assert not win.isSnapshot
        assert not win.manualBackgroundAction.isVisible()

        # Snapshots never call `setEnabledEditToolbarButton(enabled=True)`
        win.setEnabledEditToolbarButton(enabled=False)
        win.data = [SimpleNamespace(SizeT=1)]
        win.pos_i = 0
        win.isSegm3D = False
        win.setEnabledSnapshotMode()
        assert win.addCustomModelFrameAction.isEnabled()
    finally:
        for tool in tools:
            tool.blockSignals(False)
        win.close()


@pytest.mark.parametrize('mode, armed', [(SEGM, True), (LIN, False)])
def test_double_right_click_arms_edit_id_only_in_segmentation_mode(
        app, monkeypatch, mode, armed
    ):
    """In lineage tree mode the hidden Edit ID then edited the object
    right-clicked on the right image."""
    monkeypatch.setattr(gui_main_mouse_left_image, 'QTimer', Mock())
    host = _img1_press_host(_lab({1: (2, 8, 2, 8)}))
    host.modeComboBox = _Mode(mode)
    host.editIDbutton = SimpleNamespace(
        isChecked=lambda: False, setChecked=Mock()
    )
    host.countRightClicks = 0
    host.doubleRightClickTimeElapsed = False

    for _ in range(2):
        host.gui_mousePressEventImg1(_MouseEvent(RIGHT, 3, 3))

    assert host.isDoubleRightClick
    assert host.editIDbutton.setChecked.called is armed


def test_hidden_deletion_roi_ignores_clicks(app):
    """The cell cycle and lineage tree modes remove the deletion ROIs from
    the image (they stay in `delROIs_info`): their "Remove ROI" menu
    restored the deleted objects."""
    host = _Host(
        _lab({}), 'isMouseOnDelRoi', 'getRoiCoords', 'getRoiPixelCoords'
    )
    # The ROI pixels are clipped to the shown labels
    host.currentLab2D = host.data[0].lab
    roi = pg.RectROI((2, 2), (5, 5))
    plot = pg.PlotWidget()
    try:
        plot.addItem(roi)
        assert host.isMouseOnDelRoi(roi, 4, 4)

        plot.removeItem(roi)
        assert not host.isMouseOnDelRoi(roi, 4, 4)
    finally:
        plot.close()


@pytest.mark.parametrize(
    'mode, runs', [(SEGM, True), (CCA, False), (LIN, False)]
)
def test_automatic_segmentation_only_in_segmentation_mode(app, mode, runs):
    host = _Host(np.zeros(SHAPE, np.uint32), 'computeSegm')
    host.modeComboBox = _Mode(mode)
    host.autoSegmAction = SimpleNamespace(isChecked=lambda: True)
    host.segmModelName = 'thresholding'
    host.repeatSegm = Mock()

    host.computeSegm()

    assert host.repeatSegm.called is runs


@pytest.mark.parametrize('method', ['repeatSegm', 'repeatSegmVideo'])
def test_segmentation_stops_if_the_mode_changed_while_asking_parameters(
        app, monkeypatch, method
    ):
    """The model parameter window does not block the GUI: the user can
    switch to cell cycle analysis before clicking OK."""
    monkeypatch.setattr(dialogs_model_selection, 'downloadModel', Mock())
    host = _Host(
        _lab({1: (2, 8, 2, 8)}), method, 'cancelSegmIfModeLeft', SizeT=3
    )
    host.modelNames = ['cellpose_v3']
    host.models = [None]
    host.model_kwargs = None
    host.prepareModelExecution = Mock(return_value=({}, {}, ''))
    execution = Mock()
    host.getModelExecution = Mock(return_value=execution)
    host.initSegmModel = Mock()

    def switchModeAndClickOk(*args, **kwargs):
        host.modeComboBox = _Mode(CCA)
        return SimpleNamespace()

    host.initSegmModelParams = Mock(side_effect=switchModeAndClickOk)
    if method == 'repeatSegm':
        host.repeatSegm(model_name='cellpose_v3', askSegmParams=True)
    else:
        host.repeatSegmVideo('cellpose_v3', 1, 3)

    execution.cancel_preparation.assert_called_once()
    host.initSegmModel.assert_not_called()


def test_segmentation_asks_parameters_again_after_a_cancelled_run(
        app, monkeypatch
    ):
    """The run cancelled by a mode switch stored the parameters but never
    initialised the model: the next "Segment with last used model" (R) or
    automatic segmentation went on with no model."""
    monkeypatch.setattr(dialogs_model_selection, 'downloadModel', Mock())
    host = _Host(
        _lab({1: (2, 8, 2, 8)}), 'repeatSegm', 'initSegmModelParams',
        'cancelSegmIfModeLeft'
    )
    host.modelNames = ['cellpose_v3']
    host.models = [None]
    host.model_kwargs = None
    host.prepareModelExecution = Mock(return_value=({}, {}, ''))
    host.getModelExecution = Mock(return_value=Mock())
    windows = []

    def paramsWindow(*args, **kwargs):
        windows.append(host.modeComboBox.currentText())
        if len(windows) == 1:
            # The user switches mode, then clicks OK
            host.modeComboBox = _Mode(CCA)
            return {'win': SimpleNamespace(cancel=False, model_kwargs={})}
        return {'win': SimpleNamespace(cancel=True)}

    monkeypatch.setattr(
        dialogs_model_params, 'init_segm_model_params', paramsWindow
    )
    host.repeatSegm(model_name='cellpose_v3', askSegmParams=True)
    assert host.model_kwargs == {}

    host.modeComboBox = _Mode(SEGM)
    host.repeatSegm(model_name=host.segmModelName)

    assert windows == [SEGM, SEGM]


@pytest.mark.parametrize('mode, isSnapshot', [(SEGM, False), ('Snapshot', True)])
def test_segmentation_goes_on_in_the_segmentation_modes(app, mode, isSnapshot):
    host = _Host(_lab({}), 'cancelSegmIfModeLeft')
    host.modeComboBox = _Mode(mode)
    host.isSnapshot = isSnapshot

    assert host.cancelSegmIfModeLeft('cellpose_v3') is False


def test_magic_labeller_stops_if_the_mode_changed_while_selecting_the_model(
        app
    ):
    """The model dialogs of the magic labeller do not block the GUI: after
    a switch to cell cycle analysis its ROI was segmented into the masks
    and the hidden tool kept segmenting every left-drag."""
    host = _Host(_lab({1: (2, 8, 2, 8)}), 'gui_mouseReleaseEventImg1')
    host.isBrushStrokeDragImg1 = False
    host.isBoxPromptDragImg1 = False
    host.isMaskPromptDragImg1 = False
    host.isRightClickDragImg1 = False
    host.isMouseDragImg1 = True
    host.labelRoiButton = SimpleNamespace(isChecked=lambda: True)
    host.labelRoiCheckStartStopFrame = Mock(return_value=True)
    host.getLabelRoiImage = Mock(
        return_value=(np.ones((3, 3)), (slice(0, 3), slice(0, 3)))
    )
    host.labelRoiModel = None
    worker = Mock()
    host.labelRoiActiveWorkers = [worker]
    host.labelRoi_cb = Mock()
    host.labelRoiCancelled = Mock()

    def switchModeAndSelectModel():
        host.modeComboBox = _Mode(CCA)
        return False

    host.initLabelRoiModel = Mock(side_effect=switchModeAndSelectModel)

    host.gui_mouseReleaseEventImg1(_MouseEvent(LEFT, 3, 3))

    # The switch unchecked the tool while its cleanup was waiting
    host.labelRoi_cb.assert_called_once_with(False)
    host.labelRoiCancelled.assert_called_once()
    worker.start.assert_not_called()


class _BindingEvent:
    def button(self):
        return Qt.MouseButton.XButton2


def _binding_host(widget, button=None):
    host = SimpleNamespace(
        isDataLoaded=True,
        mouseBindings={'Tool': Qt.MouseButton.XButton2},
        widgetsWithShortcut={'Tool': widget},
        widgetsForActions={} if button is None else {'Tool': button},
    )
    for name in ('mousePressEvent', 'isMouseBindingUsable'):
        setattr(host, name, getattr(G, name).__get__(host))
    return host


def test_mouse_binding_does_not_trigger_hidden_actions(app):
    action = QAction('Repeat segmentation')
    triggered = Mock()
    action.triggered.connect(triggered)
    host = _binding_host(action)

    # Hidden by the annotation modes (`setEnabledEditToolbarButton`)
    action.setVisible(False)
    host.mousePressEvent(_BindingEvent())
    triggered.assert_not_called()

    action.setVisible(True)
    host.mousePressEvent(_BindingEvent())
    triggered.assert_called_once()


def test_mouse_binding_does_not_click_buttons_of_hidden_toolbars(app):
    win = QMainWindow()
    toolbar = widgets_toolbars.ToolBar('Edit', win)
    win.addToolBar(toolbar)
    button = QToolButton(win)
    button.setCheckable(True)
    toolbar.addWidget(button)
    host = _binding_host(button)
    try:
        win.show()
        # Enabled again for 2D data by `setNonFunctionalButtonsDisabled`
        toolbar.setVisible(False)
        host.mousePressEvent(_BindingEvent())
        assert not button.isChecked()

        toolbar.setVisible(True)
        host.mousePressEvent(_BindingEvent())
        assert button.isChecked()
    finally:
        win.close()


def test_mouse_binding_does_not_trigger_actions_of_hidden_toolbars(app):
    """Actions of a hidden toolbar stay enabled (e.g. "View the
    non-whitelisted segmentation mask" of the whitelist toolbar), but their
    key shortcut does not fire."""
    win = QMainWindow()
    toolbar = widgets_toolbars.ToolBar('Whitelist', win)
    win.addToolBar(toolbar)
    action, button = toolbar.addButton('', 'Tool', ret_widget=True)
    triggered = Mock()
    action.triggered.connect(triggered)
    host = _binding_host(action, button=button)
    try:
        win.show()
        toolbar.setVisible(False)
        host.mousePressEvent(_BindingEvent())
        triggered.assert_not_called()

        toolbar.setVisible(True)
        host.mousePressEvent(_BindingEvent())
        triggered.assert_called_once()
    finally:
        win.close()
