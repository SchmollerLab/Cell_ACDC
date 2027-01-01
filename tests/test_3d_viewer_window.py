"""The 3D viewer window opened from the main GUI and the measurements
viewer (`Volume3DViewerGuiElements` of `gui/mixins/viewer_tools.py`):
showing it from the title, the launch buttons."""
import sys
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
from qtpy.QtTest import QTest
from qtpy.QtWidgets import (
    QAction, QApplication, QMainWindow, QPushButton, QToolBar
)

from cellacdc import qutils
from cellacdc.gui.main_window import image_display as gui_image_display
from cellacdc.gui.mixins import viewer_tools

pytestmark = pytest.mark.gui


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


class FakeRenderer:
    """Stand-in of `VolumeRendererWindow` (the real one needs vispy)."""
    num_frames = 1

    def __init__(self, **kwargs):
        self.init_kwargs = kwargs

    def __getattr__(self, name):
        return MagicMock()


class Renderer(QMainWindow):
    """Real window standing in for `VolumeRendererWindow`."""
    def force_close(self):
        self.close()


@pytest.fixture
def launch(app, monkeypatch):
    """Run the real `_launch3dViewer` on a stub host with a fake renderer
    and real launch button and action, return the host."""
    monkeypatch.setitem(
        sys.modules, 'cellacdc.volume_renderer.canvas',
        SimpleNamespace(VolumeRendererWindow=FakeRenderer)
    )
    monkeypatch.setattr(viewer_tools.installs, 'check_install_package', Mock())

    lab = np.ones((1, 4, 4), dtype=np.uint32)
    posData = SimpleNamespace(
        img_data=np.zeros((1, 1, 4, 4)), ol_data=None,
        PhysicalSizeZ=1, PhysicalSizeY=1, PhysicalSizeX=1, SizeZ=1,
        segm_data=lab[np.newaxis], allData_li=[{'labels': None}],
        frame_i=0, lab=lab,
    )
    host = MagicMock(
        data=[posData], pos_i=0, titleColor='white', _volume_renderer=None
    )
    host.extendLabelsLUT.return_value = np.zeros((2, 4), dtype=np.uint8)
    host.launch3dViewerButton = QPushButton()
    host.launch3dViewerButton.setToolTip('Launch 3D viewer')
    toolbar = QToolBar()
    host.launch3dViewerAction = QAction('Launch 3D viewer', toolbar)
    toolbar.addAction(host.launch3dViewerAction)
    host.findChildren = lambda cls: [toolbar] if cls is QToolBar else []
    host.launch3dViewerOpenToolTip = (
        viewer_tools.Volume3DViewerGuiElements.launch3dViewerOpenToolTip
    )
    host.show3dViewerLink = (
        viewer_tools.Volume3DViewerGuiElements.show3dViewerLink
    )
    for name in (
            '_launch3dViewer', '_build3dViewer', 'show3dViewer',
            'close3dViewer', 'onClose3dViewer', 'update3dViewerButtons',
            'launch3dViewerClicked'
        ):
        method = getattr(viewer_tools.Volume3DViewerGuiElements, name)
        setattr(host, name, MethodType(method, host))

    def _launch():
        host._launch3dViewer()
        return host

    _launch.host = host
    return _launch


def test_clicking_3d_viewer_in_the_title_shows_the_3d_viewer(app, launch):
    host = launch()
    title = host.titleLabel.setText.call_args.args[0]
    assert '>3D viewer</a> up and running!' in title
    link = title.split('href="', 1)[1].split('"', 1)[0]

    # The 3D viewer minimized behind another window
    renderer = QMainWindow()
    other = QMainWindow()
    try:
        host._volume_renderer = renderer
        renderer.show()
        renderer.showMinimized()
        other.show()
        other.activateWindow()
        QTest.qWaitForWindowActive(other, 1000)

        gui_image_display.TitleStatusGuiElements.titleLabelIDLinkActivated(
            host, link
        )

        assert not renderer.isMinimized()
        assert QTest.qWaitForWindowActive(renderer, 1000)
    finally:
        renderer.close()
        other.close()


def test_3d_viewer_is_a_window_of_its_own(launch):
    # Not owned by the launcher: on Windows an owned window has no taskbar
    # button and stays above its owner only, so the GUI could hide it
    host = launch()
    assert host._volume_renderer.init_kwargs['parent'] is None


def test_3d_viewer_closes_with_its_window(launch):
    host = launch()
    renderer = host._volume_renderer = Mock()
    # Closing emits `sigClose` (-> `onClose3dViewer`): closed only once
    renderer.force_close.side_effect = lambda: host.onClose3dViewer()

    host.close3dViewer()

    renderer.force_close.assert_called_once()
    renderer.deleteLater.assert_called_once()
    assert host._volume_renderer is None


def test_launch_buttons_show_the_open_3d_viewer(launch):
    host = launch()
    button = host.launch3dViewerButton
    action = host.launch3dViewerAction
    toolButton = host.findChildren(QToolBar)[0].widgetForAction(action)
    openToolTip = '3D viewer is open, click to show'

    def isGreen(widget):
        return 'background-color' in widget.styleSheet()

    assert isGreen(button) and isGreen(toolButton)
    assert button.toolTip() == action.toolTip() == openToolTip
    # A search blink (2 s) would restore the style it saved at its start
    qutils.QControlBlink(toolButton).start()
    host.update3dViewerButtons()
    assert toolButton not in qutils.QControlBlink._active
    assert isGreen(toolButton)

    # A click shows it (here minimized), it does not close or launch it
    renderer = host._volume_renderer = Renderer()
    host.launch3dViewer = Mock()
    try:
        renderer.show()
        renderer.showMinimized()
        host.launch3dViewerClicked()

        assert not renderer.isMinimized() and renderer.isVisible()
        assert host._volume_renderer is renderer
        host.launch3dViewer.assert_not_called()

        # Closed by the user (`sigClose`): buttons back to their default,
        # the title link (it would show nothing) replaced
        host.titleLabel.text = host.titleLabel.setText.call_args.args[0]
        host.onClose3dViewer()
        host.titleLabel.setText.assert_called_with('3D viewer closed.')
        assert host._volume_renderer is None and not renderer.isVisible()
        assert not isGreen(button) and not isGreen(toolButton)
        assert button.toolTip() == 'Launch 3D viewer'
        assert action.toolTip() == 'Launch 3D viewer'

        host.launch3dViewerClicked()
        host.launch3dViewer.assert_called_once()
    finally:
        renderer.close()


def test_gui_and_measurements_viewer_close_their_3d_viewer():
    import inspect
    from cellacdc.gui.main_window import window as gui_window
    from cellacdc.measurements_viewer.main_window import (
        window as viewer_window
    )

    for window in (gui_window.guiWin, viewer_window.MeasurementsViewerWin):
        assert 'self.close3dViewer()' in inspect.getsource(window.closeEvent)


def test_3d_viewer_without_parent_is_not_kept_on_top(app):
    # A regular window as the GUI: other windows can cover it
    pytest.importorskip('vispy')
    from cellacdc.shared.widgets import window_stacking
    from cellacdc.volume_renderer.canvas import VolumeRendererWindow

    window = VolumeRendererWindow(app=app, logger_func=lambda *a: None)
    try:
        window.set_volume(np.ones((1, 2, 8, 8), dtype=np.uint8))
        window.show()
        assert window.isWindow() and window.parentWidget() is None
        assert not window.property(window_stacking.KEEP_ON_TOP_PROPERTY)
    finally:
        window.force_close()
        window.deleteLater()


def test_failed_launch_can_be_tried_again(launch, monkeypatch):
    class FailingRenderer(FakeRenderer):
        def set_volumes(self, *args, **kwargs):
            raise MemoryError

    monkeypatch.setitem(
        sys.modules, 'cellacdc.volume_renderer.canvas',
        SimpleNamespace(VolumeRendererWindow=FailingRenderer)
    )
    with pytest.raises(MemoryError):
        launch()

    # Not a hidden window that the launch buttons would only "show"
    host = launch.host
    assert host._volume_renderer is None
    assert host.launch3dViewerButton.styleSheet() == ''

    monkeypatch.setitem(
        sys.modules, 'cellacdc.volume_renderer.canvas',
        SimpleNamespace(VolumeRendererWindow=FakeRenderer)
    )
    launch()
    assert isinstance(host._volume_renderer, FakeRenderer)


def test_launch_during_an_install_prompt_opens_one_3d_viewer(
        launch, monkeypatch
    ):
    # A second click's launch ran in the event loop of the install prompt
    # of the first one and opened the 3D viewer meanwhile
    host = launch()
    opened = host._volume_renderer
    host._volume_renderer = None

    def installPrompt(*args, **kwargs):
        host._volume_renderer = opened

    monkeypatch.setattr(
        viewer_tools.installs, 'check_install_package', installPrompt
    )
    host._launch3dViewer()

    assert host._volume_renderer is opened
