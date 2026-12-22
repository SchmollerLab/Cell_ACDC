"""The 3D viewer window opened from the main GUI and the measurements
viewer (`Volume3DViewerGuiElements` of `gui/mixins/viewer_tools.py`):
showing it from the title, the launch buttons."""
import sys
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QApplication, QMainWindow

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


@pytest.fixture
def launch(monkeypatch):
    """Run the real `_launch3dViewer` on a stub host with a fake renderer,
    return the host."""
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
    host = MagicMock(data=[posData], pos_i=0, titleColor='white')
    host.extendLabelsLUT.return_value = np.zeros((2, 4), dtype=np.uint8)
    host.show3dViewerLink = (
        viewer_tools.Volume3DViewerGuiElements.show3dViewerLink
    )
    for name in ('_launch3dViewer', 'show3dViewer'):
        method = getattr(viewer_tools.Volume3DViewerGuiElements, name)
        setattr(host, name, MethodType(method, host))

    def _launch():
        host._launch3dViewer(True)
        return host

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
