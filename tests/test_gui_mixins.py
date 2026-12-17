"""Regression tests for GUI mixin methods shared by `gui.guiWin` and the
measurements viewer, driven on minimal host objects."""
import inspect
import time
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pandas as pd
import pyqtgraph as pg
import pytest
from qtpy.QtCore import QEvent, QPointF, Qt, QTimer
from qtpy.QtGui import QImage, QKeyEvent, QMouseEvent, QPainter
from qtpy.QtTest import QTest
from qtpy.QtWidgets import (
    QAbstractSlider, QAction, QApplication, QGridLayout, QGroupBox,
    QMainWindow, QPushButton, QScrollBar, QStyle, QStyleOptionSlider, QWidget
)

import cellacdc
from cellacdc.gui import helpers as gui_helpers
from cellacdc.gui.dialogs import segmentation as gui_dialogs_segmentation
from cellacdc.gui.main_window import (
    cca_annotation as gui_main_cca_annotation,
    constants as gui_main_constants,
    hover_cursors as gui_hover_cursors,
    mouse_left_image as gui_mouse_left_image,
    object_editing as gui_object_editing,
    rois as gui_rois,
    segmentation as gui_segmentation,
    tracking as gui_tracking,
    window as gui_window,
)
from cellacdc.gui.widgets import edit_toolbars as gui_widgets_edit_toolbars
from cellacdc.gui.workers import (
    segmentation_tracking as gui_workers_segmentation_tracking,
)
from cellacdc.myutils import model_installs, segm_models, table_utils
from cellacdc.shared.dialogs import (
    generic as dialogs_generic,
    model_selection as dialogs_model_selection,
)
from cellacdc.gui.mixins import (
    annotation_items as gui_mixin_annotation_items,
    dialogs as gui_mixin_dialogs,
    widgets as gui_mixin_widgets,
)
from cellacdc.shared.widgets import (
    item_views as widgets_item_views,
    message_box as widgets_message_box,
    numeric_inputs as widgets_numeric_inputs,
    plot_items as widgets_plot_items,
    toolbars as widgets_toolbars,
)
from cellacdc.measurements_viewer.main_window.window import MeasurementsViewerWin
from cellacdc.gui.mixins.custom_annotations import CustomAnnotationsGuiElements
from cellacdc.gui.mixins.overlay import OverlayChannelsGuiElements
from cellacdc.gui.mixins.object_info import (
    CcaTableGuiElements,
    SearchIDGuiElements,
)
from cellacdc.gui.mixins.window_core import DefaultSettingsGuiElements
from cellacdc.gui.mixins.navigation import LutGuiElements

pytestmark = pytest.mark.gui


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def _sliders_host():
    groupbox = QGroupBox()
    layout = QGridLayout()
    groupbox.setLayout(layout)
    host = MagicMock()
    host.img1BottomGroupbox = groupbox
    host.bottomLeftLayout = layout
    host.annotOptionsCheckboxes = {
        0: {'layout': QGridLayout()}, 1: {'layout': QGridLayout()}
    }
    host.overlayLayersItems = {}
    host.h = 20
    host.checkBoxesHeight = 14
    host.fontPixelSize = 11
    host.alphaScrollbarRow = 0
    host.setOpacityOverlayLayersItems = lambda *args, **kwargs: None
    host._resizeSlidersArea = lambda: None
    return host


def test_cursors_are_always_mirrored_on_both_images():
    # Issue #1325: the option to hide the mirrored cursors is gone (its
    # Ctrl+M shortcut hid them by accident), so the host has no toggle
    host = SimpleNamespace(
        data=[MagicMock()], pos_i=0, currentLab2D=np.zeros((10, 10), int),
        brushSizeSpinbox=MagicMock(value=MagicMock(return_value=2)),
        isMouseDragImg1=False, isMouseDragImg2=False,
        **{name: MagicMock() for name in (
            'ax1_BrushCircle', 'ax2_BrushCircle', 'ax1_EraserCircle',
            'ax2_EraserCircle', 'ax1_EraserX', 'ax2_EraserX', 'ax1_cursor',
            'setHoverToolSymbolData', 'setHoverToolSymbolColor',
            'gui_hoverEventImg1', 'ax2_BrushCirclePen', 'ax2_BrushCircleBrush',
            'eraserCirclePen', 'brushButton', 'eraserButton',
        )}
    )
    cursors = gui_hover_cursors.CursorsGuiElements
    cursors.updateBrushCursor(host, 3, 4)
    cursors.updateEraserCursor(host, 3, 4)
    drawnItems = [
        call.args[2] for call in host.setHoverToolSymbolData.call_args_list
    ]
    assert drawnItems == [
        (host.ax1_BrushCircle, host.ax2_BrushCircle),
        (host.ax1_EraserCircle, host.ax2_EraserCircle),
        (host.ax1_EraserX, host.ax2_EraserX),
    ]

    event = MagicMock(isExit=MagicMock(return_value=False))
    event.pos.return_value = (3, 4)
    gui_hover_cursors.HoverEventsGuiElements.gui_hoverEventRightImage(
        host, event
    )
    host.ax1_cursor.setData.assert_called_once_with([3], [4])


def test_alpha_scrollbar_label_follows_bottom_layout_zoom(app, monkeypatch):
    # resizeSlidersArea reassigns gui.py's module-level font: restore it
    monkeypatch.setattr(gui_main_constants, '_font', gui_main_constants._font)
    host = _sliders_host()
    gui_window.guiWin.resizeSlidersArea(host, fontSizeFactor=1.5, heightFactor=1.5)
    alphaScrollBar = OverlayChannelsGuiElements.addAlphaScrollbar(
        host, 'GFP', pg.ImageItem()
    )
    assert alphaScrollBar.label.font().pixelSize() == 16


def test_alpha_scrollbar_label_default_font_without_host_font(app):
    host = SimpleNamespace(
        bottomLeftLayout=QGridLayout(), h=20, alphaScrollbarRow=0,
        setOpacityOverlayLayersItems=lambda *args, **kwargs: None
    )
    alphaScrollBar = OverlayChannelsGuiElements.addAlphaScrollbar(
        host, 'GFP', pg.ImageItem()
    )
    assert alphaScrollBar.label.font().pixelSize() == 11


def _overlay_z_label_host(tmp_path, z, SizeZ=10):
    from qtpy.QtCore import Qt
    from qtpy.QtWidgets import QComboBox, QLabel
    host = SimpleNamespace(
        editIDToolbar=MagicMock(), SizeZlabel=QLabel(),
        df_settings=pd.DataFrame({'value': []}, dtype=object),
        settings_csv_path=str(tmp_path / 'settings.csv'),
        overlay_z_label=MagicMock(), pos_i=0,
        updateOverlayZslice=lambda *args: None,
        data=[SimpleNamespace(
            SizeZ=SizeZ, frame_i=0,
            ol_data={'GFP': np.zeros((1, SizeZ, 2, 2))}
        )]
    )
    host.overlay_z_label.isVisible.return_value = True
    host.zSliceSpinbox = widgets_numeric_inputs.SpinBox(disableKeyPress=True)
    host.zSliceSpinbox.setMinimum(1)
    host.zSliceSpinbox.setMaximum(SizeZ)
    host.zSliceSpinbox.setValue(z+1)
    for name in ('zSliceScrollBar', 'zSliceOverlay_SB'):
        scrollbar = widgets_numeric_inputs.ScrollBar(Qt.Horizontal)
        scrollbar.setMaximum(SizeZ-1)
        scrollbar.setSliderPosition(z)
        setattr(host, name, scrollbar)
    for name in ('zProjOverlay_CB', 'zProjComboBox'):
        combobox = QComboBox()
        combobox.addItem('single z-slice')
        setattr(host, name, combobox)
    return host


@pytest.mark.parametrize('z', [0, 4])
@pytest.mark.parametrize('checked', [True, False])
def test_overlay_z_label_matches_z_slice_spinbox(app, tmp_path, z, checked):
    host = _overlay_z_label_host(tmp_path, z)
    gui_window.guiWin.showZsliceIndexToggled(host, checked)
    shown = host.zSliceSpinbox.text()
    expected = f'Overlay z-slice {int(shown):02}/{10 - int(checked)}'
    # Label set when toggling "Show z-slice index"...
    assert host.overlay_z_label.setText.call_args.args[0] == expected
    # ... and kept when the overlay is redrawn
    OverlayChannelsGuiElements.getOlImg(host, 'GFP')
    assert host.overlay_z_label.setText.call_args.args[0] == expected


class _ZSliceScrollBarHost:
    isZsliceScrollBarActive = gui_window.guiWin.isZsliceScrollBarActive
    zSliceScrollBarActionTriggered = gui_window.guiWin.zSliceScrollBarActionTriggered
    zSliceScrollBarReleased = gui_window.guiWin.zSliceScrollBarReleased

    def __init__(self, SizeZ):
        self.data = [SimpleNamespace(SizeZ=SizeZ, segmInfo_df=None)]
        self.pos_i = 0
        self.zSliceScrollBar = QScrollBar(Qt.Orientation.Horizontal)
        self.zSliceScrollBar.setMaximum(max(SizeZ - 1, 0))
        self.update_z_slice = MagicMock()
        self.clearTempBrushImage = MagicMock()


@pytest.mark.parametrize('SizeZ', [1, 3])
def test_z_slice_scrollbar_keys_with_2d_data(app, SizeZ):
    # A z-stack loaded before in the same GUI leaves the z-slice scrollbar
    # connected (`connectScrollbars`): Up/Down on 2D data then reached
    # `update_z_slice`, which crashed on `segmInfo_df` (None)
    host = _ZSliceScrollBarHost(SizeZ)
    host.zSliceScrollBar.actionTriggered.connect(
        host.zSliceScrollBarActionTriggered
    )
    host.zSliceScrollBar.triggerAction(
        QAbstractSlider.SliderAction.SliderSingleStepAdd
    )
    host.zSliceScrollBarReleased()
    assert host.update_z_slice.call_count == (0 if SizeZ == 1 else 2)


class _Qt5LikeAction(QAction):
    """`trigger()` emits `triggered` also when the action is disabled, as
    Qt5 does (Qt6 ignores it), so that the tests catch a disabled action
    being triggered with either binding."""
    def trigger(self):
        self.triggered.emit(False)


class _PersistentShortcutsHost(gui_window.guiWin):
    # The real `guiWin.eventFilter` without building the GUI: its fall-through
    # calls the zero-argument `super().eventFilter`, so the host must be a
    # `guiWin`. Never shown (`guiWin.showEvent` needs the launcher).
    def __init__(self):
        QMainWindow.__init__(self)
        self.isDataLoaded = True
        self.triggered = []
        self.widgetsWithShortcut = {}
        self.widgetsPersistentShortcut = {}
        keys = {'Next': Qt.Key.Key_Right, 'Previous': Qt.Key.Key_Left}
        for name, key in keys.items():
            action = _Qt5LikeAction(name, self)
            action.triggered.connect(
                lambda checked=False, name=name: self.triggered.append(name)
            )
            self.widgetsWithShortcut[name] = action
            self.widgetsPersistentShortcut[name] = key


def test_gui_persistent_shortcuts_only_for_own_windows(app):
    # The main GUI's filter is installed on the app: Left/Right step its
    # frames only for key presses of its own windows (not, e.g., of the
    # measurements viewer), including its 3D viewer, a child of the launcher
    host = _PersistentShortcutsHost()
    ownButton = QPushButton('own', host)
    launcher = QMainWindow()
    renderer = QMainWindow(launcher)
    rendererButton = QPushButton('3D', renderer)
    renderer.setCentralWidget(rendererButton)
    other = QWidget()
    otherButton = QPushButton('other', other)

    def press(receiver, key=Qt.Key.Key_Right):
        host.triggered.clear()
        event = QKeyEvent(
            QEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier
        )
        handled = host.eventFilter(receiver, event)
        return bool(handled), list(host.triggered)

    try:
        assert press(otherButton) == (False, [])
        assert press(ownButton) == (True, ['Next'])
        assert press(ownButton, Qt.Key.Key_Left) == (True, ['Previous'])
        # 3D viewer never opened (no attribute) or closed (`_launch3dViewer`
        # resets it to None)
        assert press(rendererButton) == (False, [])
        host._volume_renderer = None
        assert press(rendererButton) == (False, [])
        host._volume_renderer = renderer
        assert press(rendererButton) == (True, ['Next'])
        assert press(otherButton) == (False, [])
        # Seen on the QWindow first: the focus widget tells the target
        for window, button, expected in (
                (renderer, rendererButton, ['Next']), (other, otherButton, [])
            ):
            window.show()
            window.activateWindow()
            QTest.qWaitForWindowActive(window, 1000)
            button.setFocus()
            app.processEvents()
            assert QApplication.focusWidget() is button
            handle = window.windowHandle()
            assert press(handle) == (bool(expected), expected)
        # Never while the GUI is disabled (busy, or by the measurements
        # viewer's `runInThread`), not even for its enabled 3D viewer: the
        # filter sees the key presses that Qt ignores for disabled widgets
        host.setEnabled(False)
        assert press(ownButton) == (False, [])
        assert press(host) == (False, [])
        assert press(rendererButton) == (False, [])
        host.setEnabled(True)
        assert press(ownButton) == (True, ['Next'])
        # Not while the action itself is disabled (lost cells prompt open,
        # frame navigation disabled): the key goes on to its target (e.g.,
        # to move the focus between the prompt's buttons)
        host.widgetsWithShortcut['Next'].setEnabled(False)
        assert press(ownButton) == (False, [])
        assert press(ownButton, Qt.Key.Key_Left) == (True, ['Previous'])
        host.widgetsWithShortcut['Next'].setEnabled(True)
        assert press(ownButton) == (True, ['Next'])
        # Nor for a disabled 3D viewer (its focus widget is cleared): seen
        # on its QWindow, then on the window itself
        renderer.activateWindow()
        QTest.qWaitForWindowActive(renderer, 1000)
        rendererButton.setFocus()
        renderer.setEnabled(False)
        app.processEvents()
        assert QApplication.activeWindow() is renderer
        assert QApplication.focusWidget() is None
        assert press(renderer.windowHandle()) == (False, [])
        assert press(renderer) == (False, [])
        renderer.setEnabled(True)
        rendererButton.setFocus()
        app.processEvents()
        assert press(renderer.windowHandle()) == (True, ['Next'])
    finally:
        for widget in (host, launcher, other):
            widget.hide()
            widget.deleteLater()
        app.processEvents()


class _StopAfterPersistentShortcuts(Exception):
    pass


def test_gui_key_press_event_skips_disabled_persistent_shortcuts(app):
    # A key that the app filter lets go on because its action is disabled
    # can reach `guiWin.keyPressEvent` (e.g., with the image focused:
    # pyqtgraph's view ignores the arrow keys), whose persistent shortcuts
    # must skip the disabled action too
    host = _PersistentShortcutsHost()
    host.editIDbutton = QPushButton(host)
    host.separateBudButton = QPushButton(host)

    def stop(ev):
        raise _StopAfterPersistentShortcuts

    # Called right after the persistent shortcuts (the rest of the method
    # needs the whole GUI)
    host.checkSetDelObjActionActive = stop
    # Without `exception_handler` (it would show the error)
    keyPressEvent = gui_window.guiWin.keyPressEvent.__wrapped__

    def press(key=Qt.Key.Key_Right):
        host.triggered.clear()
        event = QKeyEvent(
            QEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier
        )
        with pytest.raises(_StopAfterPersistentShortcuts):
            keyPressEvent(host, event)
        return list(host.triggered)

    try:
        assert press() == ['Next']
        host.widgetsWithShortcut['Next'].setEnabled(False)
        assert press() == []
        assert press(Qt.Key.Key_Left) == ['Previous']
    finally:
        host.deleteLater()
        app.processEvents()


def _qmainwindow_method(name):
    """`QMainWindow`'s method `name`, to replace the `guiWin` one."""
    method = getattr(QMainWindow, name)
    return lambda self, *args: method(self, *args)


class _ShownPersistentShortcutsHost(_PersistentShortcutsHost):
    # Shown with the event handlers of QMainWindow (`guiWin`'s need the
    # whole GUI and the launcher)
    show = _qmainwindow_method('show')
    showEvent = _qmainwindow_method('showEvent')
    closeEvent = _qmainwindow_method('closeEvent')
    resizeEvent = _qmainwindow_method('resizeEvent')
    changeEvent = _qmainwindow_method('changeEvent')
    enterEvent = _qmainwindow_method('enterEvent')
    leaveEvent = _qmainwindow_method('leaveEvent')
    keyPressEvent = _qmainwindow_method('keyPressEvent')
    keyReleaseEvent = _qmainwindow_method('keyReleaseEvent')
    mousePressEvent = _qmainwindow_method('mousePressEvent')


@pytest.mark.slow
def test_gui_persistent_shortcuts_wait_for_the_viewer_load(app):
    # The measurements viewer's `runInThread` disables the other windows
    # (here the main GUI) while its worker runs. A disabled window can still
    # be activated (title bar click): Left/Right must not run `next_cb` /
    # `prev_cb` there, a dialog that they open would nest its event loop in
    # the wait (and keep the viewer disabled until it closes)
    host = _ShownPersistentShortcutsHost()
    host.setCentralWidget(QPushButton('own'))
    viewer = MeasurementsViewerWin()
    viewer._startupConfigurationPrompted = True
    recorded = {}

    def pressArrowKeys():
        recorded['enabled'] = host.isEnabled()
        host.activateWindow()
        QTest.qWaitForWindowActive(host, 1000)
        recorded['active'] = QApplication.activeWindow() is host
        for key in (Qt.Key.Key_Right, Qt.Key.Key_Left):
            QTest.keyClick(host.windowHandle(), key)
        recorded['triggered'] = list(host.triggered)

    app.installEventFilter(host)
    try:
        host.show()
        QTest.qWaitForWindowExposed(host, 1000)
        QTimer.singleShot(0, pressArrowKeys)
        viewer.runInThread(time.sleep, 0.2, text='Waiting...')
        assert recorded == {'enabled': False, 'active': True, 'triggered': []}
        # Enabled again: the keys step the frames
        assert host.isEnabled()
        host.activateWindow()
        QTest.qWaitForWindowActive(host, 1000)
        QTest.keyClick(host.windowHandle(), Qt.Key.Key_Right)
        assert host.triggered == ['Next']
    finally:
        app.removeEventFilter(host)
        host.hide()
        host.deleteLater()
        viewer.deleteLater()
        app.processEvents()


def test_gui_frames_scroll_bar_click_needs_an_enabled_scroll_bar(app):
    # With a single frame (range 0) the app filter makes a click on the
    # frames scroll bar's "add line" arrow step to the next frame (`next_cb`
    # through `actionTriggered`). The filter also sees the clicks that Qt
    # ignores for a disabled scroll bar (GUI busy, lost cells prompt open)
    host = _PersistentShortcutsHost()
    scrollBar = gui_mixin_widgets.navigateQScrollBar(Qt.Orientation.Horizontal, host)
    scrollBar.setRange(1, 1)
    scrollBar.resize(200, 20)
    host.navigateScrollBar = scrollBar
    actions = []
    scrollBar.actionTriggered.connect(actions.append)
    option = QStyleOptionSlider()
    scrollBar.initStyleOption(option)
    addLine = scrollBar.style().subControlRect(
        QStyle.ComplexControl.CC_ScrollBar, option,
        QStyle.SubControl.SC_ScrollBarAddLine, scrollBar
    ).center()

    def click():
        actions.clear()
        event = QMouseEvent(
            QEvent.Type.MouseButtonPress, QPointF(addLine),
            Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier
        )
        host.eventFilter(scrollBar, event)
        return list(actions)

    try:
        # `actionTriggered` emits an int
        assert click() == [gui_main_constants.SliderSingleStepAdd]
        scrollBar.setEnabled(False)
        assert click() == []
        scrollBar.setEnabled(True)
        host.setEnabled(False)
        assert click() == []
    finally:
        host.deleteLater()
        app.processEvents()


def test_view_cca_table_without_annotations_warns(app, monkeypatch):
    warnings = []
    monkeypatch.setattr(
        widgets_message_box.myMessageBox, 'warning',
        lambda self, *args, **kwargs: warnings.append(args)
    )
    posData = SimpleNamespace(
        frame_i=1, cca_df=None,
        allData_li=[{'acdc_df': None}, {'acdc_df': None}]
    )
    host = SimpleNamespace(
        data=[posData], pos_i=0, ccaTableWin=None,
        getZoomIDs=lambda: [1, 2], logger=MagicMock()
    )
    CcaTableGuiElements.viewCcaTable(host)
    assert len(warnings) == 1
    assert host.ccaTableWin is None


def test_set_all_ids_skips_positions_without_stored_data():
    # Viewer positions that were never displayed have no allData_li yet
    notShownPos = SimpleNamespace(
        segm_data=[None, None], allData_li=None, allIDs={7}
    )
    shownPos = SimpleNamespace(
        segm_data=['lab0', 'lab1'], allIDs=set(),
        allData_li=[
            {'labels': 'lab0', 'regionprops': SimpleNamespace(IDs=[1, 2])},
            {'labels': None, 'regionprops': None},
        ]
    )
    host = SimpleNamespace(
        data=[notShownPos, shownPos],
        _acdcRegionProps=lambda lab, precache_centroids=True: (
            SimpleNamespace(IDs=[3])
        )
    )
    SearchIDGuiElements.setAllIDs(host)
    assert notShownPos.allIDs == {7}
    assert shownPos.allIDs == {1, 2, 3}
    assert shownPos.allData_li[1]['regionprops'].IDs == [3]


def test_restore_default_settings_with_inverted_bw(app, tmp_path):
    from qtpy.QtWidgets import QAction
    settings = {
        'contLineWeight': 2, 'mothBudLineSize': 2, 'mothBudLineColor': '',
        'contLineColor': '', 'overlaySegmMasksAlpha': 0.5,
        'img_cmap': 'viridis', 'labels_bkgrColor': '',
        'is_bw_inverted': 'Yes'
    }
    df_settings = pd.DataFrame(
        {'value': list(settings.values())}, index=list(settings.keys()),
        dtype=object
    )
    df_settings.index.name = 'setting'
    invertCalls = []

    class Host(DefaultSettingsGuiElements, LutGuiElements):
        def invertBw(self, checked, update=True):
            invertCalls.append((checked, update))
            self.df_settings.at['is_bw_inverted', 'value'] = (
                'Yes' if checked else 'No'
            )

    host = Host()
    host.df_settings = df_settings
    host.settings_csv_path = str(tmp_path / 'settings.csv')
    for name in (
            '_updateContColour', '_updateMothBudLineColour',
            '_updateMothBudLineSize', '_updateContLineThickness',
            'imgGrad', 'labelsGrad', 'updateAllImages'
        ):
        setattr(host, name, MagicMock())
    host.overlayLayersItems = {}
    # As `updateLabelsCmap` (sigGradientChangeFinished), which rebinds it
    def loadPreset(name):
        host.df_settings = host.df_settings.copy()
    host.labelsGrad.item.loadPreset.side_effect = loadPreset
    host.invertBwAction = QAction('Invert black/white')
    host.invertBwAction.setCheckable(True)
    host.invertBwAction.setChecked(True)
    toggledCalls = []
    host.invertBwAction.toggled.connect(toggledCalls.append)

    host.restoreDefaultSettings()

    assert invertCalls == [(False, False)]
    # The window's menu action is synced without re-triggering invertBw
    assert not host.invertBwAction.isChecked()
    assert toggledCalls == []
    # The LUTs are restored from the current (not inverted) settings
    restored = host.imgGrad.restoreState.call_args.args[0]
    assert restored.at['is_bw_inverted', 'value'] == 'No'
    saved = pd.read_csv(host.settings_csv_path, index_col='setting')
    assert saved.at['is_bw_inverted', 'value'] == 'No'
    assert saved.at['labels_bkgrColor', 'value'] == '(25, 25, 25)'


def test_annotate_obj_track_settings_dialog_3d_toggle(app):
    settings = {
        'length': 5, 'against_prev': False, 'color': (255, 100, 0),
        'n_fade': 15, 'max_width': 4, 'min_width': 1, 'max_alpha_perc': 100,
        'min_alpha_perc': 10, 'against_prev_line_color': (255, 165, 0),
        'against_prev_line_width': 2,
        'against_prev_contour_color': (245, 184, 0),
        'against_prev_contour_width': 2, '3D_show_only_visible': False
    }
    win = gui_mixin_dialogs.AnnotateObjTrackSettingsDialog(settings=settings)
    emitted = []
    win.sigValuesChanged.connect(emitted.append)

    win.showOnlyVisible3DCheckBox.setChecked(True)
    assert len(emitted) == 1
    assert emitted[-1]['3D_show_only_visible'] is True

    # setValues applies the value (and does not stack connections)
    win.setValues(settings)
    assert not win.showOnlyVisible3DCheckBox.isChecked()
    assert len(emitted) == 2
    win.ok_cb()
    assert win.settings['3D_show_only_visible'] is False
    win.close()


class _CustomAnnotHost(QWidget):
    def __init__(self, canDelete):
        super().__init__()
        self.canDelete = canDelete

    def readSavedCustomAnnot(self):
        self.savedCustomAnnot = {'Big': {}}

    def canDeleteSavedCustomAnnot(self):
        return self.canDelete

    def deleteSavedAnnotation(self):
        pass


@pytest.mark.parametrize('canDelete', [True, False])
def test_saved_custom_annotation_delete_button_follows_host(
        app, monkeypatch, canDelete
    ):
    monkeypatch.setattr(widgets_item_views.QDialogListbox, 'exec_', lambda self: None)
    host = _CustomAnnotHost(canDelete)
    CustomAnnotationsGuiElements.loadCustomAnnotations(host)
    hasDeleteButton = bool(
        getattr(host.selectAnnotWin, '_additionalButtons', None)
    )
    assert hasDeleteButton is canDelete

    dialog = gui_mixin_dialogs.customAnnotationDialog(
        {'Big': {}}, allowDeleteSaved=canDelete
    )
    dialog.loadSavedAnnot()
    hasDeleteButton = bool(
        getattr(dialog.selectAnnotWin, '_additionalButtons', None)
    )
    assert hasDeleteButton is canDelete
    dialog.close()
    host.close()


def test_measurements_viewer_cannot_delete_saved_custom_annotations():
    # The viewer's saveCustomAnnot does not write the global file
    from cellacdc.measurements_viewer.main_window.window import MeasurementsViewerWin
    assert MeasurementsViewerWin.canDeleteSavedCustomAnnot(None) is False
    assert CustomAnnotationsGuiElements.canDeleteSavedCustomAnnot(None)


class _CustomAnnotModifyHost(QMainWindow, CustomAnnotationsGuiElements):
    """Main GUI-like host (default `onCustomAnnotationChanged` hook)."""


@pytest.mark.parametrize('hide', [True, False])
def test_modify_dialog_hide_option_updates_drawn_symbols(
        app, monkeypatch, hide
    ):
    """Switching "Hide annotations" in the Modify dialog of an inactive
    button clears or redraws its symbols, as the context menu option does
    (regression: the main GUI kept the old display until the next frame)."""
    host = _CustomAnnotModifyHost()
    host.customAnnotDict = {}
    host.data = []
    host.savedCustomAnnot = {}
    host.logger = MagicMock()
    host.annotateToolbar = widgets_toolbars.ToolBar('Custom annotations', host)
    host.viewAllCustomAnnotAction = QAction(host)
    host.viewAllCustomAnnotAction.setCheckable(True)
    host.ax1 = pg.PlotItem()
    settings = {}
    host._get_setting_value = (
        lambda key, default, cast=None: settings.get(key, default)
    )
    host._set_setting_value = settings.__setitem__
    host.saveCustomAnnot = MagicMock()
    host.doCustomAnnotation = MagicMock()
    color = pg.mkColor((0, 114, 178))
    state = {
        'type': 'Single time-point', 'name': 'Dead', 'symbol': "'o' circle",
        'shortcut': '', 'description': '', 'keepActive': True,
        'isHideChecked': not hide, 'symbolColor': color,
    }
    button, action = host.addCustomAnnotationButton(
        'o', color, '', 'Dead', 'Dead', True, not hide
    )
    host.customAnnotDict[button] = {
        'action': action, 'state': state, 'annotatedIDs': [],
    }
    host.addCustomAnnnotScatterPlot(color, 'o', button)
    item = host.customAnnotDict[button]['scatterPlotItem']
    if hide:
        # Not hidden yet: the symbols of the inactive button are drawn
        item.setData([5, 6], [5, 6])
    dialog = SimpleNamespace(
        cancel=False, state={**state, 'isHideChecked': hide}, symbol='o',
        exec_=lambda: None, sigDeleteSelecAnnot=MagicMock(),
        deleteLater=lambda: None
    )
    monkeypatch.setattr(
        gui_mixin_dialogs, 'customAnnotationDialog', lambda *args, **kwargs: dialog
    )
    try:
        host.customAnnotModify(button)
        assert button.isHideChecked is hide
        assert settings['Dead_annotation_hidden'] is hide
        if hide:
            assert len(item.getData()[0]) == 0
            host.doCustomAnnotation.assert_not_called()
        else:
            host.doCustomAnnotation.assert_called_once_with(0)
    finally:
        host.close()
        host.deleteLater()


_Tracking = gui_tracking.TrackingGuiElements
_LostObjects = gui_tracking.LostObjectsGuiElements
_Segmentation = gui_segmentation.SegmentationGuiElements
_ObjectEditing = gui_object_editing.ObjectEditingGuiElements


@pytest.mark.parametrize('include_unvisited', [False, True])
@pytest.mark.parametrize('segmSizeT, last_visited_i', [(3, 2), (3, 4), (5, 4)])
def test_propagate_change_stops_at_the_last_visited_frame(
        segmSizeT, last_visited_i, include_unvisited
    ):
    """With every segmented frame visited, applying a change (e.g. delete
    ID) to future frames ends at the last visited frame, also when frames
    after the segmentation were visited, not at SizeT - 1: visiting the
    frames after the segmentation stored empty masks and moved the last
    visited frame to the end (#1111). Unvisited frames after the
    segmentation (no regionprops) stop it also when the user included
    unvisited frames ('apply to all' remembered)."""
    SizeT = 6
    visited = {'labels': np.ones((4, 4), dtype=np.uint32),
               'regionprops': SimpleNamespace(IDs_set={1})}
    unvisited = {'labels': None, 'regionprops': None}
    posData = SimpleNamespace(
        frame_i=0, SizeT=SizeT,
        includeUnvisitedInfo={'Delete ID': include_unvisited},
        segm_data=np.ones((segmSizeT, 4, 4), dtype=np.uint32),
        allData_li=(
            [visited]*(last_visited_i + 1)
            + [unvisited]*(SizeT - last_visited_i - 1)
        ),
    )
    host = SimpleNamespace(data=[posData], pos_i=0)

    _, applyFutFrames, endFrame_i, _ = _ObjectEditing.propagateChange(
        host, 1, 'Delete ID', doNotShow=True,
        UndoFutFrames=False, applyFutFrames=True
    )

    assert applyFutFrames
    assert endFrame_i == last_visited_i


class _BackgroundJobsHost(QWidget):
    """Runs the real start/finished methods of the background jobs, any
    other attribute is a mock."""
    repeatTrackingVideo = _Tracking.repeatTrackingVideo
    trackingWorkerFinished = _Tracking.trackingWorkerFinished
    skipForwardToNewID = _LostObjects.skipForwardToNewID
    findNextNewIdWorkerFinished = _LostObjects.findNextNewIdWorkerFinished
    repeatSegmVideo = _Segmentation.repeatSegmVideo
    segmVideoWorkerFinished = _Segmentation.segmVideoWorkerFinished
    postProcessSegmApplyToAllFutureFrames = (
        _Segmentation.postProcessSegmApplyToAllFutureFrames
    )
    postProcessSegmWorkerFinished = _Segmentation.postProcessSegmWorkerFinished
    relabelSequentialCallback = _ObjectEditing.relabelSequentialCallback
    relabelWorkerFinished = _ObjectEditing.relabelWorkerFinished
    startDelObjsOutSegmMaskWorker = _ObjectEditing.startDelObjsOutSegmMaskWorker
    delObjsOutSegmMaskWorkerFinished = (
        _ObjectEditing.delObjsOutSegmMaskWorkerFinished
    )

    def __getattr__(self, name):
        if name.startswith('__'):
            raise AttributeError(name)
        mock = MagicMock(name=name)
        setattr(self, name, mock)
        return mock


def _start_repeat_tracking(host, monkeypatch):
    win = SimpleNamespace(
        cancel=False, selectedItemsText=['CellACDC'], startFrame=1,
        stopFrame=2, exec_=lambda: None
    )
    monkeypatch.setattr(
        gui_dialogs_segmentation, 'selectTrackerGUI', Mock(return_value=win)
    )
    monkeypatch.setattr(
        segm_models, 'init_tracker', Mock(return_value=(Mock(), {}, {}))
    )
    monkeypatch.setattr(
        gui_helpers, 'validate_tracker_input', Mock(return_value=None)
    )
    host.askRemoveAnnotationsRepeatTrackingVideo = Mock(return_value=True)
    host.repeatTrackingVideo()
    return host.startTrackingWorker


def _finish_repeat_tracking(host):
    host.trackingWorker = SimpleNamespace(trackingOnNeverVisitedFrames=False)
    host.trackingWorkerFinished()


def _start_segment_video(host, monkeypatch):
    monkeypatch.setattr(dialogs_model_selection, 'downloadModel', MagicMock())
    monkeypatch.setattr(segm_models, 'log_segm_params', Mock())
    monkeypatch.setattr(model_installs, 'check_gpu_requested_segm_model', Mock())
    monkeypatch.setattr(
        model_installs, 'check_gpu_available', Mock(return_value=True)
    )
    monkeypatch.setattr(
        gui_workers_segmentation_tracking, 'segmVideoWorker', MagicMock()
    )
    host.prepareModelExecution = Mock(return_value=(None, None, None))
    # Still in "Segmentation and Tracking" after the parameter window
    host.cancelSegmIfModeLeft = Mock(return_value=False)
    host.repeatSegmVideo('cellpose_v3', 1, 2)
    return gui_segmentation.QThread.return_value.start


def _start_delete_outside_rois(host, monkeypatch):
    monkeypatch.setattr(
        gui_workers_segmentation_tracking, 'DelObjectsOutsideSegmROIWorker',
        MagicMock()
    )
    host.getStoredSegmData = Mock(return_value=np.zeros((2, 4, 4), np.uint32))
    host.startDelObjsOutSegmMaskWorker('segm')
    return gui_object_editing.QThread.return_value.start


def _start_post_processing(host, monkeypatch):
    host.warnEditingWithCca_df = Mock(return_value=True)
    host.postProcessSegmApplyToAllFutureFrames({}, {}, {})
    return host.startPostProcessSegmWorker


def _start_relabel_sequential(host, monkeypatch):
    host.relabelSequentialCallback()
    return host.startRelabellingWorker


def _start_skip_to_new_id(host, monkeypatch):
    host.skipForwardToNewID()
    return host.startFindNextNewIdWorker


@pytest.mark.parametrize('start, finish', [
    (_start_repeat_tracking, _finish_repeat_tracking),
    (_start_segment_video, lambda host: host.segmVideoWorkerFinished(1, 1, 2)),
    (_start_post_processing, lambda host: host.postProcessSegmWorkerFinished()),
    (_start_relabel_sequential, lambda host: host.relabelWorkerFinished()),
    (
        _start_delete_outside_rois,
        lambda host: host.delObjsOutSegmMaskWorkerFinished(
            (None, np.zeros((2, 4, 4), np.uint32), [])
        )
    ),
    (_start_skip_to_new_id, lambda host: host.findNextNewIdWorkerFinished(1)),
], ids=[
    'repeat_tracking', 'segment_video', 'post_processing',
    'relabel_sequential', 'delete_outside_rois', 'skip_to_new_id'
])
def test_background_jobs_disable_the_gui_until_they_finish(
        app, monkeypatch, start, finish
    ):
    # Issue #1350 item 7: starting a second job while one ran replaced the
    # running QThread (Qt aborts the process)
    def reraise(*args):
        raise

    monkeypatch.setattr(cellacdc, '_critical_exception_gui', reraise)
    for module in (gui_tracking, gui_segmentation, gui_object_editing):
        monkeypatch.setattr(module, 'QThread', MagicMock())
    host = _BackgroundJobsHost()
    progress_parent_enabled = []

    def progress_window(*args, **kwargs):
        progress_parent_enabled.append(host.isEnabled())
        return MagicMock()

    monkeypatch.setattr(
        dialogs_generic, 'QDialogWorkerProgress', progress_window
    )
    host.data = [SimpleNamespace(
        SizeT=2, frame_i=0, pos_foldername='Position_1', images_path='',
        segm_data=np.zeros((2, 4, 4), np.uint32),
        allData_li=[{'labels': None}, {'labels': None}],
    )]
    host.pos_i = 0
    host.progressWin = None
    try:
        start_worker = start(host, monkeypatch)

        start_worker.assert_called_once()
        assert not host.isEnabled()
        # A window created by a disabled parent stays enabled (abort keys)
        assert progress_parent_enabled == [False]

        finish(host)

        assert host.isEnabled()
    finally:
        host.deleteLater()


def _text_annot_plot(scaling):
    win = pg.GraphicsLayoutWidget()
    ax = win.addPlot()
    ax.invertY(True)
    ax.setAspectLocked(True)
    item = gui_mixin_annotation_items.TextAnnotationsScatterItem(
        size=13, scalingMode=scaling
    )
    item.setColors({'label': (255, 255, 255, 255)})
    ax.addItem(item)
    for ID, pos in enumerate(((10.0, 10.0), (40.0, 30.0)), start=1):
        item.annotData.append(
            {'pos': pos, 'text': str(ID), 'bold': False, 'color_name': 'label'}
        )
    win.resize(200, 300)
    win.show()
    QApplication.processEvents()
    ax.vb.setRange(xRange=(0, 50), yRange=(0, 50), padding=0)
    return win, ax, item


def _draw_and_paint_text_annot(item, win):
    # As the GUI's updateAllImages: rebuild the picture, then paint it
    item.draw()
    item.getViewBox().updateMatrix()  # pyqtgraph updates it lazily
    transform = item.deviceTransform(win.viewportTransform())
    image = QImage(200, 300, QImage.Format.Format_ARGB32_Premultiplied)
    painter = QPainter(image)
    painter.setWorldTransform(transform)
    try:
        item.paint(painter)
    finally:
        painter.end()


@pytest.mark.parametrize('scaling', [False, True])
def test_text_annotations_survive_degenerate_view_zoom(app, scaling):
    win, ax, item = _text_annot_plot(scaling)
    try:
        _draw_and_paint_text_annot(item, win)
        assert item.cached_picture is not None  # normal zoom keeps the cache

        # View box without width (e.g. the hidden right image): pixel size 0
        ax.vb.resize(0, ax.vb.height())
        assert ax.vb.viewPixelSize()[0] == 0
        item.clearData()  # ZeroDivisionError in _zoomBucketFor before the fix
        item.annotData.append(
            {'pos': (10.0, 10.0), 'text': '1', 'bold': False,
             'color_name': 'label'}
        )
        _draw_and_paint_text_annot(item, win)
        for zoom in (item.zoom, item._pictureTargetZoom):
            assert zoom is None or zoom > 0

        # Deep zoom on a label: the padded cache would overflow QImage sizes
        ax.vb.resize(150, 260)
        ax.vb.setRange(
            xRange=(10, 10 + 1e-8), yRange=(10, 10 + 1e-8), padding=0
        )
        _draw_and_paint_text_annot(item, win)  # OverflowError before the fix
        assert item.cached_picture is None  # painted from the picture instead
    finally:
        win.close()


def _merge_region():
    freeRoiItem = widgets_plot_items.PlotCurveItem()
    for x, y in [(1, 1), (8, 1), (8, 6), (1, 6)]:
        freeRoiItem.addPoint(x, y)
    return freeRoiItem


def test_releases_off_the_images_keep_the_pending_merge_region(app):
    # Timon (#1410): the app event filter cleared the merge region on any
    # release while the cursor was off the images, e.g. in the dialog asking
    # the ID of a region released on the background (or when the last hover
    # had left the image), and merging it failed in `PlotCurveItem.bbox`
    host = _PersistentShortcutsHost()
    host.freeRoiItem = _merge_region()
    host.mergeIDsButton = Mock(**{'isChecked.return_value': True})
    host.xHoverImg = None
    dialog = QWidget()
    release = QMouseEvent(
        QEvent.Type.MouseButtonRelease, QPointF(5, 5),
        Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier
    )
    try:
        host.eventFilter(dialog, release)
        assert host.freeRoiItem.mask().any()
    finally:
        host.deleteLater()
        dialog.deleteLater()


def test_merge_region_replaced_while_the_id_dialog_is_open_is_not_merged(app):
    # The dialog asking the ID of a region released on the background is not
    # modal: a click on the image meanwhile starts and merges another region,
    # and OK then merged an empty one (the same AttributeError in `bbox`)
    host = SimpleNamespace(
        mergeIDsToolbar=Mock(), freeRoiItem=_merge_region(), logger=Mock(),
        modeComboBox=Mock(**{'currentText.return_value': 'Segmentation'}),
        applyTargetIDtoFreehandRegion=Mock(),
    )

    def clicked_id_in_dialog(*args, **kwargs):
        host.freeRoiItem.clear()
        return 3

    host.getClickedID = clicked_id_in_dialog
    event = Mock(**{
        'button.return_value': Qt.MouseButton.RightButton,
        'pos.return_value': QPointF(1, 6),
    })

    gui_rois.LabelRoiGuiElements.mergeObjsFreehandRegion(host, event)

    host.applyTargetIDtoFreehandRegion.assert_not_called()


class _PastBoundsCheck(Exception):
    pass


@pytest.mark.parametrize('x, y, dropped', [
    (-3, 4, True), (12, 4, True), (4, 15, True),
    # Just left of the image: `int` makes it pixel 0, merged as before
    (-0.5, 4, False),
])
def test_free_hand_region_released_outside_the_image_is_dropped(
        app, x, y, dropped
    ):
    # Issue #1170: the merge line stayed, and free-hand clear, whitelist and
    # label ROI regions were joined to the next one. The image keeps the
    # mouse grab, so its release handler gets the releases outside it
    host = SimpleNamespace(
        isBrushStrokeDragImg1=False, isBoxPromptDragImg1=False,
        isMaskPromptDragImg1=False, isMouseDragImg1=True,
        isMouseDragImg2=False, pos_i=0,
        data=[SimpleNamespace(lab=np.zeros((10, 10), np.uint32))],
        modeComboBox=Mock(**{
            'currentText.return_value': 'Segmentation and Tracking'
        }),
        whitelistIDsButton=Mock(**{'isChecked.return_value': False}),
        get_2Dlab=lambda lab, force_z=True: lab,
        freeRoiItem=_merge_region(), updateAllImages=Mock(),
        # Stops the handler right after the bounds check
        scaleBar=Mock(**{'isHighlighted.side_effect': _PastBoundsCheck}),
    )
    event = Mock(**{
        'button.return_value': Qt.MouseButton.LeftButton,
        'pos.return_value': QPointF(x, y),
    })
    release = (
        gui_mouse_left_image.LeftImageMouseGuiElements
        .gui_mouseReleaseEventImg1.__wrapped__
    )

    if dropped:
        release(host, event)
    else:
        with pytest.raises(_PastBoundsCheck):
            release(host, event)

    xx, _ = host.freeRoiItem.getData()
    assert (xx is None or len(xx) == 0) == dropped
    assert host.isMouseDragImg1 != dropped



@pytest.mark.parametrize('points', [
    [(4, 4)],  # click without dragging
    [(1, 4), (3, 4), (6, 4)],  # straight drag
])
def test_label_roi_free_hand_region_without_area_is_not_segmented(
        app, points
    ):
    # Manual test of #1410: a click with the free-hand label ROI sent a 1x1
    # image to the model (cellpose: "array is 0-dimensional")
    freeRoiItem = widgets_plot_items.PlotCurveItem()
    for x, y in points:
        freeRoiItem.addPoint(x, y)
    unchecked = Mock(**{'isChecked.return_value': False})
    checked = Mock(**{'isChecked.return_value': True})
    host = SimpleNamespace(
        isBrushStrokeDragImg1=False, isBoxPromptDragImg1=False,
        isMaskPromptDragImg1=False, isMouseDragImg1=True,
        isRightClickDragImg1=False, isMouseDragImg2=False, isSnapshot=False,
        pos_i=0, data=[SimpleNamespace(lab=np.zeros((10, 10), np.uint32))],
        modeComboBox=Mock(**{
            'currentText.return_value': 'Segmentation and Tracking'
        }),
        whitelistIDsButton=unchecked, curvToolButton=unchecked,
        eraserButton=unchecked, brushButton=unchecked,
        wandToolButton=unchecked, labelRoiButton=checked,
        labelRoiIsFreeHandRadioButton=checked,
        get_2Dlab=lambda lab, force_z=True: lab,
        freeRoiItem=freeRoiItem, app=Mock(), labelRoiCancelled=Mock(),
        labelRoiCheckStartStopFrame=Mock(return_value=True),
        getLabelRoiImage=Mock(),
    )
    event = Mock(**{
        'button.return_value': Qt.MouseButton.LeftButton,
        'pos.return_value': QPointF(*points[-1]),
    })
    release = (
        gui_mouse_left_image.LeftImageMouseGuiElements
        .gui_mouseReleaseEventImg1.__wrapped__
    )

    release(host, event)

    host.labelRoiCancelled.assert_called_once()
    host.getLabelRoiImage.assert_not_called()

def test_merge_tip_is_cleared_by_the_next_region_and_after_a_while(app):
    # The tip about a region without fully enclosed objects stayed on the
    # merge toolbar after the next merges
    win = QMainWindow()
    toolbar = gui_widgets_edit_toolbars.MergeIDsToolbar(
        'Merge multiple IDs controls', win, log_func=Mock()
    )
    win.addToolBar(toolbar)
    win.show()
    tip = 'None of the objects in the freehand region are fully enclosed'
    freeRoiItem = widgets_plot_items.PlotCurveItem()
    for x, y in [(1, 1), (5, 1), (5, 4)]:
        freeRoiItem.addPoint(x, y)
    host = SimpleNamespace(
        mergeIDsToolbar=toolbar, freeRoiItem=freeRoiItem, logger=Mock(),
        modeComboBox=Mock(**{'currentText.return_value': 'Segmentation'}),
        applyTargetIDtoFreehandRegion=Mock(return_value=[1, 2]),
    )
    event = Mock(**{
        'button.return_value': Qt.MouseButton.LeftButton,
        'pos.return_value': QPointF(3, 3),
    })
    try:
        toolbar.log(tip)
        assert tip in toolbar._logLabel.text()
        timer = toolbar._logClearTimer
        assert timer.isActive()
        assert timer.interval() == widgets_toolbars.LOG_MESSAGE_TIMEOUT_MS
        timer.timeout.emit()
        assert toolbar._logLabel.text() == ''

        # Merged region: the tip of the earlier one goes
        toolbar.log(tip)
        gui_rois.LabelRoiGuiElements.mergeObjsFreehandRegion(host, event)
        assert toolbar._logLabel.text() == '' and not timer.isActive()

        # Region without fully enclosed objects: the tip is shown again
        host.applyTargetIDtoFreehandRegion = Mock(
            side_effect=lambda **kwargs: kwargs['logger_func'](tip)
        )
        gui_rois.LabelRoiGuiElements.mergeObjsFreehandRegion(host, event)
        assert tip in toolbar._logLabel.text()
    finally:
        toolbar._logClearTimer.stop()
        win.close()
        win.deleteLater()


class _ToggleButton:
    """Checkable button whose `toggled` slot runs at once (an exception in
    a real Qt slot would abort the process)."""
    def __init__(self, slot):
        self._checked = False
        self._slot = slot

    def isChecked(self):
        return self._checked

    def setChecked(self, checked):
        if checked != self._checked:
            self._checked = checked
            self._slot(checked)


class _LockIdHost:
    """Runs the real toggle of "Lock ID and annotate past frames", any other
    attribute is a mock. No `manualAnnotState` yet: first use in a session."""
    manualAnnotPast_cb = (
        gui_main_cca_annotation.CcaManualAnnotationGuiElements
        .manualAnnotPast_cb
    )

    def __init__(self):
        self.data = [SimpleNamespace(frame_i=3)]
        self.pos_i = 0
        self.navigateScrollBar.maximum.return_value = 10
        self.getLastHoveredID.return_value = 0  # asks for the ID to lock
        self.manualAnnotPastButton = _ToggleButton(self.manualAnnotPast_cb)

    def __getattr__(self, name):
        if name.startswith('__') or name == 'manualAnnotState':
            raise AttributeError(name)
        mock = MagicMock(name=name)
        setattr(self, name, mock)
        return mock


def _patch_lock_id_prompt(monkeypatch, on_exec, cancel=False):
    class _Prompt:
        def __init__(self, **kwargs):
            self.cancel = cancel
            self.EntryID = 5

        def exec_(self):  # non-modal: the GUI keeps running meanwhile
            on_exec()

    monkeypatch.setattr(dialogs_generic, 'QLineEditDialog', _Prompt)
    monkeypatch.setattr(gui_main_cca_annotation, 'QTimer', MagicMock())


def test_lock_id_mode_has_frame_to_restore_while_starting(app, monkeypatch):
    # #1176: unchecking the eraser (onEscape) and painting while the ID
    # prompt is open redraw, and the redraw reads the frame to restore
    host = _LockIdHost()
    reads = []

    def read_state(*args, **kwargs):
        # As the redraws (`updateHighlightedAxis`, the title)
        reads.append(host.manualAnnotState['frame_i_to_restore'])

    host.onEscape.side_effect = read_state
    _patch_lock_id_prompt(monkeypatch, read_state)

    host.manualAnnotPastButton.setChecked(True)

    assert reads == [3] * 4
    assert host.manualAnnotState['frame_i_to_restore'] == 3
    host.ax1.setHighlighted.assert_called_once_with(True, color='green')


@pytest.mark.parametrize('cancel', [True, False])
def test_lock_id_stale_prompt_leaves_a_newer_activation_alone(
        app, monkeypatch, cancel
    ):
    # The first prompt is answered after Lock ID was turned off and on again
    # (hovering a cell: no second prompt): the newer activation owns the mode
    host = _LockIdHost()
    button = host.manualAnnotPastButton

    def turn_off_and_on():
        button.setChecked(False)
        host.getLastHoveredID.return_value = 7
        button.setChecked(True)

    _patch_lock_id_prompt(monkeypatch, turn_off_and_on, cancel=cancel)

    button.setChecked(True)

    assert button.isChecked()
    assert host.manualAnnotState['frame_i_to_restore'] == 3
    host.setManualAnnotModeEnabledTools.assert_called_with(True)
    host.ax1.sigRangeChanged.connect.assert_called_once()
    host.editIDspinbox.setValue.assert_called_with(7)


@pytest.mark.parametrize('answer', ['cancel', 'uncheck'])
def test_lock_id_mode_stays_off_after_the_id_prompt(app, monkeypatch, answer):
    host = _LockIdHost()
    button = host.manualAnnotPastButton
    on_exec = (
        (lambda: button.setChecked(False)) if answer == 'uncheck'
        else (lambda: None)
    )
    _patch_lock_id_prompt(monkeypatch, on_exec, cancel=answer == 'cancel')

    button.setChecked(True)

    assert not button.isChecked()
    host.ax1.sigRangeChanged.connect.assert_not_called()
    if answer == 'uncheck':  # turned off while the prompt was open
        host.manualAnnotRestoreLastTrackedFrame.assert_called_once()
    else:
        host.manualAnnotRestoreLastTrackedFrame.assert_not_called()


class _SpinBox:
    def __init__(self, value):
        self._value = value

    def value(self):
        return self._value

    def setValue(self, value):
        self._value = value


def test_lock_id_off_locks_the_id_and_goes_back_with_the_rois(
        app, monkeypatch
    ):
    host = _LockIdHost()
    host.editIDspinbox = _SpinBox(2)  # brush ID before the tool
    _patch_lock_id_prompt(monkeypatch, lambda: None)  # locks ID 5
    posData = host.data[0]
    calls = []
    for name in ('removeAlldelROIsCurrentFrame', 'get_data', 'addExistingDelROIs'):
        getattr(host, name).side_effect = (
            lambda *args, name=name, **kwargs:
                calls.append((name, posData.frame_i))
        )
    button = host.manualAnnotPastButton

    button.setChecked(True)  # at frame 3
    posData.frame_i = 6  # Next three times
    button.setChecked(False)

    host.manualAnnotRestoreLastTrackedFrame.assert_called_once_with(9, 9, 5)
    assert host.editIDspinbox.value() == 2
    assert posData.frame_i == 3
    # The ROIs of the shown future frame are replaced by those of frame 3
    assert calls == [
        ('removeAlldelROIsCurrentFrame', 6), ('get_data', 3),
        ('addExistingDelROIs', 3)
    ]


def test_saving_turns_the_lock_id_tool_off_before_storing(app):
    """The future frames visited with the tool would be saved as visited
    frames. Turning it off stores the shown frame: after the question
    about an unapplied post-processing preview."""
    src = inspect.getsource(gui_window.guiWin.saveData)
    assert (
        src.index('self.askPendingPostProcessData(')
        < src.index('self.manualAnnotPastButton.setChecked(False)')
        < src.index('self.store_data(')
    )


def test_changing_mode_turns_the_lock_id_tool_off_first(app):
    """Before the mode stores the shown frame and its init uses the future
    frames visited with the tool as visited (the behaviour is tested in
    tests/test_lineage_tree_mode_switch.py)."""
    src = inspect.getsource(gui_window.guiWin.changeMode)
    assert (
        src.index('self.manualAnnotPastButton.setChecked(False)')
        < src.index('self.store_data(')
    )


SHAPE_2D = (10, 10)


def _lab_2d(boxes):
    lab = np.zeros(SHAPE_2D, np.uint32)
    for ID, box in boxes.items():
        lab[box] = ID
    return lab


class _LockIdFramesHost:
    """Frames of one position for the real methods of "Lock ID and annotate
    single object" that reset and track them (2D, 5 frames, the
    segmentation file has only frames 0-2). Frames 0-1 were visited before
    the tool was turned on at frame 1, frames 2-3 visited with it (frame 3
    is shown)."""
    REAL_METHODS = (
        'manualAnnotRestoreLastTrackedFrame', 'trackingKeepLockedIDs',
        'updateLastCheckedFrameWidgets', 'isFirstTimeOnNextFrame',
        'maxDelROIsHiddenID',
    )

    def __init__(self):
        self.lockLabs = {
            2: _lab_2d({7: np.s_[0:4, 0:4], 3: np.s_[6:9, 6:9]}),
            3: _lab_2d({7: np.s_[1:5, 1:5]}),
        }
        self.delROIs = [
            {'rois': [object()], 'state': [{}], 'delIDsROI': [[]]}
            for _ in range(5)
        ]
        allData_li = []
        for i in range(5):
            data = table_utils.get_empty_stored_data_dict()
            data['delROIs_info'] = self.delROIs[i]
            if i < 2 or i in self.lockLabs:
                data['labels'] = self.lockLabs.get(i, _lab_2d({}))
                data['regionprops'] = Mock(name=f'rp{i}')
            allData_li.append(data)
        self.data = [SimpleNamespace(
            frame_i=3, SizeT=5, last_tracked_i=2, allData_li=allData_li,
            segm_data=np.zeros((3, *SHAPE_2D), np.uint32),
            tracked_lost_centroids={2: {(1, 1)}, 3: {(2, 2)}},
            acdcTracker2stepsAnnotInfo={2: 'info', 3: 'info'},
        )]
        self.pos_i = 0
        self.navigateScrollBar = QScrollBar()
        self.navigateScrollBar.setMaximum(4)  # shown frame 3 (n. 4)
        self.navSpinBox = Mock()
        self.lastTrackedFrameLabel = Mock()
        self.lastFrameRanOnFirstVisitTools = 3
        self.protected_new_IDs = {}
        self.tracking = Mock()
        self.update_rp = Mock()
        self.setBrushID = Mock(return_value=20)
        for name in self.REAL_METHODS:
            setattr(self, name, MethodType(getattr(gui_window.guiWin, name), self))

    @property
    def posData(self):
        return self.data[0]


def test_lock_id_off_leaves_the_future_frames_not_visited(app):
    """Turned off on a future frame: the next frame was not tracked (it
    counted as visited) and lost its deletion ROIs."""
    host = _LockIdFramesHost()
    posData = host.posData
    # Stored (not tracked) by "save up to frame n" before using the tool
    saved_lab = _lab_2d({4: np.s_[5:8, 0:3]})
    posData.allData_li[4]['labels'] = saved_lab
    stored_rps = [data['regionprops'] for data in posData.allData_li]
    # Lowered meanwhile (e.g. `removeDataFromFrame`): not the tool's frames
    host.navigateScrollBar.setMaximum(2)

    host.manualAnnotRestoreLastTrackedFrame(1, 3, 7)

    for i in (2, 3):
        assert posData.allData_li[i]['labels'] is None
        np.testing.assert_array_equal(posData.segm_data[i], host.lockLabs[i])
        assert posData.allData_li[i]['lockedIDs'] == {7}
        assert posData.tracked_lost_centroids[i] == set()
        assert i not in posData.acdcTracker2stepsAnnotInfo
    assert posData.allData_li[4]['labels'] is None
    np.testing.assert_array_equal(posData.segm_data[4], saved_lab)
    assert posData.allData_li[4]['lockedIDs'] == set()  # not visited with it
    assert len(posData.segm_data) == 5
    for i, data in enumerate(posData.allData_li):
        assert data['delROIs_info'] is host.delROIs[i]
        assert data['regionprops'] is stored_rps[i]
    assert posData.allData_li[1]['labels'] is not None
    assert posData.last_tracked_i == 1
    assert host.navigateScrollBar.maximum() == 2
    assert host.lastFrameRanOnFirstVisitTools == 1

    # The view goes back to frame 1, then Next
    posData.frame_i = 2
    assert host.isFirstTimeOnNextFrame()


def test_lock_id_off_without_future_frames_changes_nothing(app):
    """Frames 2-3 were stored by "save up to frame n": the tool, used only
    up to frame 1, leaves them alone."""
    host = _LockIdFramesHost()
    allData_li = list(host.posData.allData_li)

    host.manualAnnotRestoreLastTrackedFrame(1, 1, 7)

    assert all(
        new is old for new, old in zip(host.posData.allData_li, allData_li)
    )
    assert not any(data['lockedIDs'] for data in allData_li)
    assert host.posData.last_tracked_i == 2


def test_relabel_sequential_drops_the_locked_ids(app):
    """Relabelling renumbers only the visited frames: a lock would give
    the old ID to the object of a frame not visited yet."""
    host = _LockIdFramesHost()
    posData = host.posData
    posData.ripIDs, posData.binnedIDs = set(), set()
    posData.allData_li[3]['lockedIDs'] = {15}
    host.keptIDsLineEdit = Mock()
    host.keepIDsConfirmAction = Mock()
    host.customAnnotDict = {}

    gui_window.guiWin.updateAnnotatedIDs(host, [15], [3], logger=Mock())

    assert not any(data['lockedIDs'] for data in posData.allData_li)


@pytest.mark.parametrize('tracked', ['swap', 'new ID', 'same ID'])
def test_tracking_keeps_the_locked_ids(app, tracked):
    host = _LockIdFramesHost()
    posData = host.posData
    posData.frame_i = 2
    posData.allData_li[2]['lockedIDs'] = {7}
    posData.lab = host.lockLabs[2].copy()
    posData.rp = SimpleNamespace(IDs_set={3, 7})
    locked = posData.lab == 7
    other = posData.lab == 3
    tracked_lab = posData.lab.copy()
    if tracked == 'swap':  # the tracker gave 7 to the other object
        tracked_lab[locked], tracked_lab[other] = 9, 7
    elif tracked == 'new ID':
        tracked_lab[locked] = 12

    def track(*args, **kwargs):
        posData.lab = tracked_lab

    host.tracking.side_effect = track

    host.trackingKeepLockedIDs()

    host.tracking.assert_called_once_with(storeUndo=True, wl_update=False)
    assert (posData.lab[locked] == 7).all()
    assert (posData.lab[other] == (9 if tracked == 'swap' else 3)).all()
    assert host.update_rp.called == (tracked != 'same ID')
    # Not deleted as a new object by the tools applied on new frames
    assert host.protected_new_IDs == {2: {7}}


def test_new_ids_skip_the_locked_ids(app):
    """A new object drawn after the tool got an ID locked in a frame not
    visited yet: on that frame the lock gave the ID to another object."""
    host = _LockIdFramesHost()
    posData = host.posData
    posData.frame_i = 1
    posData.IDs = [1]
    posData.whitelist = None
    posData.editID_info = []
    for i in (2, 3):  # not visited
        posData.allData_li[i]['labels'] = None
    posData.allData_li[0]['regionprops'] = [SimpleNamespace(label=4)]
    posData.allData_li[3]['lockedIDs'] = {15}
    setBrushID = gui_window.guiWin.setBrushID

    assert setBrushID(host, return_val=True) == 16


def test_segmenting_frames_again_drops_their_locked_ids(app):
    host = _LockIdFramesHost()
    allData_li = host.posData.allData_li
    for data in allData_li:
        data['lockedIDs'] = {7}
    for name in (
            'extendSegmDataIfNeeded', 'removeDataFromFrame',
            'reInitLastSegmFrame', 'removeAlldelROIsCurrentFrame'
        ):
        setattr(host, name, Mock(name=name))

    gui_window.guiWin.prepareResegmentingFrames(host, 2, 4, True)

    assert [data['lockedIDs'] for data in allData_li] == [
        {7}, {7}, set(), set(), {7}
    ]

    # Magic prompts reset from the shown frame, before the segmented ones
    for data in allData_li:
        data['lockedIDs'] = {7}
    gui_window.guiWin.prepareResegmentingFrames(
        host, 1, 4, True, startFrame_i=3
    )

    assert [data['lockedIDs'] for data in allData_li] == [
        {7}, {7}, {7}, set(), {7}
    ]


def test_manual_background_goes_to_the_next_larger_id(app):
    """The next ID was read from `posData.IDs` (then in set order) at the
    position of the object in the regionprops: the tool stayed on an ID or
    skipped some."""
    spinbox = Mock()
    host = SimpleNamespace(
        data=[SimpleNamespace(IDs=[33, 2, 5, 40, 9])], pos_i=0,
        manualBackgroundToolbar=SimpleNamespace(spinboxID=spinbox)
    )
    visited = [2]  # the tool starts at the smallest ID
    for _ in range(5):
        host.manualBackgroundObj = SimpleNamespace(label=visited[-1])
        spinbox.reset_mock()
        gui_window.guiWin.setManualBackgrounNextID(host)
        if spinbox.setValue.called:
            visited.append(spinbox.setValue.call_args.args[0])

    assert visited == [2, 5, 9, 33, 40]
