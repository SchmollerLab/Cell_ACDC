"""``cellacdc.plot.imshow``: the debugging image viewer (``ImShow`` of
``shared/widgets/imshow_window.py``) opens offscreen without blocking, and
its images given on demand (``ImShow.imageProvider``)."""
import numpy as np
import pytest
from qtpy.QtWidgets import QApplication

from cellacdc import plot
from cellacdc.shared.widgets import imshow_window

pytestmark = pytest.mark.gui


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def test_imshow_shows_images_without_blocking(app):
    images = np.zeros((3, 8, 8), dtype=np.uint8)
    labels = np.zeros((3, 8, 8), dtype=np.uint32)
    labels[:, 2:5, 2:5] = 1
    win = plot.imshow(images, labels, block=False, win_stay_on_top=False)
    try:
        assert isinstance(win, imshow_window.ImShow)
        assert win.isVisible()
    finally:
        win.close()
        win.deleteLater()


def test_image_provider_gets_the_scroll_bar_indices_instead_of_slices(app):
    """With `imageProvider` the images of `setupGraphicLayout` only set the
    scroll bars (a (T, Z) shape): a scroll bar change or a MAX toggle asks
    the provider, which shows the image, instead of slicing them."""
    win = imshow_window.ImShow()
    win.setupMainLayout()
    win.setupStatusBar()
    win.setupGraphicLayout(
        np.zeros((3, 2, 1, 1)), scrollbar_labels=('Frame n.', 'z-slice n.')
    )
    asked = []
    win.imageProvider = lambda imageItem, indices: asked.append(
        (imageItem, indices)
    )
    imageItem = win.ImageItems[0]
    frames, zSlices = imageItem.ScrollBars
    assert (frames.maximum(), zSlices.maximum()) == (2, 1)
    assert frames.leftLabel.text() == 'Frame n.'

    frames.setValue(2)
    zSlices.maxProjCheckbox.setChecked(True)
    assert asked == [(imageItem, [2, 0]), (imageItem, [2, None])]
    # Nothing sliced from the shape-only array
    assert imageItem.image is None
    win.close()
    win.deleteLater()


def test_shuffle_colormap_of_labels_shown_with_their_lut(app):
    """'Shuffle colormap' (view box menu) of labels shown with their own
    LUT (`autoLevels=False`: levels 0 to len(lut), as the workflow preview
    shows them): as many colors, the background kept."""
    win = imshow_window.ImShow()
    win.setupMainLayout()
    win.setupStatusBar()
    labels = np.zeros((8, 8), dtype=np.uint32)
    labels[2:5, 2:5] = 1
    labels[5:7, 5:7] = 2
    lut = np.array(
        [[0, 0, 0, 255], [230, 159, 0, 255], [86, 180, 233, 255]],
        dtype=np.uint8
    )
    win.setupGraphicLayout(labels)
    win.showImages(labels, luts=[lut], autoLevels=False)
    win.PlotItems[0].shuffleColormap()
    shuffled = win.ImageItems[0].lut
    assert len(shuffled) == len(lut)
    assert tuple(shuffled[0]) == (0, 0, 0, 255)
    win.close()
    win.deleteLater()
