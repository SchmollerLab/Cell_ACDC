"""Labels of the 3D viewer (`volume_renderer/canvas.py`) with a different
number of frames than the displayed volumes."""
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
from qtpy.QtWidgets import QApplication

from cellacdc.gui.mixins import viewer_tools

pytestmark = pytest.mark.gui


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def renderer(app):
    # vispy is installed on demand (`_launch3dViewer`), not in CI
    pytest.importorskip('vispy')
    from cellacdc.volume_renderer.canvas import VolumeRendererWindow

    window = VolumeRendererWindow(app=app, logger_func=lambda *a: None)
    # 5 frames, 2 z-slices
    window.set_volume(np.ones((5, 2, 8, 8), dtype=np.uint8))
    yield window
    window.force_close()
    window.deleteLater()


def test_labels_with_fewer_frames_are_hidden_on_the_frames_not_segmented(
        renderer
    ):
    # Only the first 3 frames segmented: not padded with zeros
    lab = np.zeros((3, 2, 8, 8), dtype=np.uint16)
    lab[:, :, 2:5, 2:5] = 1
    renderer.set_labels(lab, copy=False)

    assert renderer._orig_lab is lab
    assert renderer._frames_scrollbar.maximum() == 5

    renderer.set_frame_number(3)
    assert renderer._lab_node.visible
    assert [obj.label for obj in renderer._rp[2]] == [1]

    renderer.set_frame_number(5)
    assert not renderer._lab_node.visible
    assert renderer._rp[4] == []
    assert not renderer._label_annotations
    # Greedy LUT of a frame without labels does nothing
    renderer._greedy_shuffle_lab_gradient_cmap()

    renderer.set_frame_number(1)
    assert renderer._lab_node.visible


def test_gui_sends_the_labels_of_the_frames_visited_after_the_segm_file(
        monkeypatch
    ):
    # Segmentation file with 2 of 5 frames. Frame 2 was visited (labels
    # only in memory, `get_labels_array`), frame 3 is shown, frame 4 was
    # never visited: no zeros are sent for it
    sent = {}

    class FakeRenderer:
        num_frames = 5

        def __init__(self, **kwargs):
            pass

        def set_labels(self, lab, **kwargs):
            sent['lab'] = lab

        def __getattr__(self, name):
            return MagicMock()

    # The real module needs vispy
    monkeypatch.setitem(
        sys.modules, 'cellacdc.volume_renderer.canvas',
        SimpleNamespace(VolumeRendererWindow=FakeRenderer)
    )
    monkeypatch.setattr(viewer_tools.installs, 'check_install_package', Mock())

    def frame(ID):
        return np.full((1, 4, 4), ID, dtype=np.uint32)

    posData = SimpleNamespace(
        img_data=np.zeros((5, 1, 4, 4)), ol_data=None,
        PhysicalSizeZ=1, PhysicalSizeY=1, PhysicalSizeX=1, SizeZ=1,
        segm_data=np.array([frame(1), frame(2)]),
        allData_li=[
            {'labels': None}, {'labels': None}, {'labels': frame(3)},
            {'labels': None}, {'labels': None}
        ],
        frame_i=3, lab=frame(4),
    )
    host = MagicMock(data=[posData], pos_i=0, _volume_renderer=None)
    host.extendLabelsLUT.return_value = np.zeros((10, 4), dtype=np.uint8)
    viewer_tools.Volume3DViewerGuiElements._launch3dViewer(host)

    assert [int(lab.max()) for lab in sent['lab']] == [1, 2, 3, 4]


def test_labels_with_other_zyx_shape_are_refused(renderer):
    with pytest.raises(ValueError, match='does not match'):
        renderer.set_labels(np.zeros((3, 3, 8, 8), dtype=np.uint16))
