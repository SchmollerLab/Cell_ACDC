import os
from functools import partial
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pandas as pd
import pyqtgraph as pg
import pytest
from qtpy.QtCore import QEvent, QPointF, QRect, QRectF, Qt
from qtpy.QtGui import QFont
from qtpy.QtWidgets import (
    QAction, QApplication, QComboBox, QMenu, QToolButton, QWidget
)

from cellacdc import load
from cellacdc.data_prep import main_window as data_prep_window
from cellacdc.myutils import filesystem
from cellacdc.segmentation_module import main_window as segm_window
from cellacdc.shared.widgets import plot_items as widgets_plot_items

pytestmark = pytest.mark.gui


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


@pytest.mark.parametrize('loaded', [True, False])
def test_select_roi_preps_2D_data_on_the_opened_window(monkeypatch, loaded):
    # Issue #1337: prepData was called on the class, without a window.
    # Not loaded = metadata dialog cancelled: prepData would fail.
    win = Mock()
    win.loadFiles.return_value = loaded
    monkeypatch.setattr(data_prep_window, 'dataPrepWin', Mock(return_value=win))
    monkeypatch.setattr(data_prep_window, 'QEventLoop', Mock())

    data_prep_window.launchDataPrepSelectROI('exp', ['img.tif'], 'ch', 1)

    if loaded:
        win.prepData.assert_called_once_with(None)
    else:
        win.prepData.assert_not_called()


def test_show_in_explorer_does_not_run_the_folder_name(monkeypatch):
    # #1350 item 14: the path went into `os.system('xdg-open "<path>"')`.
    images_path = 'exp$(touch pwned)/Position_1/Images'
    shown, ran = Mock(), Mock()
    monkeypatch.setattr(filesystem, 'showInExplorer', shown)
    monkeypatch.setattr(data_prep_window.os, 'system', ran)
    monkeypatch.setattr(data_prep_window.os, 'startfile', ran, raising=False)
    win = SimpleNamespace(data=[SimpleNamespace(images_path=images_path)], pos_i=0)

    data_prep_window.dataPrepWin.showInExplorer(win)

    shown.assert_called_once_with(images_path)
    ran.assert_not_called()


def test_crop_moves_the_centroids_of_the_table(tmp_path):
    """The table saved with cropped images has its centroids in the crop
    (`table_utils.shift_xy_centroids`)."""
    df = pd.DataFrame(
        {'x_centroid': [5.0], 'y_centroid': [7.0]},
        index=pd.MultiIndex.from_tuples([(0, 1)], names=['frame_i', 'Cell_ID'])
    )
    posData = SimpleNamespace(acdc_df=df)
    cropROI = Mock()
    cropROI.pos.return_value = (2, 3)
    csv_path = tmp_path / 'acdc_output.csv'
    win = SimpleNamespace(logger=Mock())

    data_prep_window.dataPrepWin.correctAcdcDfCrop(
        win, posData, str(csv_path), cropROI
    )

    saved = pd.read_csv(csv_path)
    assert (saved.at[0, 'x_centroid'], saved.at[0, 'y_centroid']) == (3, 4)
    # Each ROI of a multi-crop save is cropped from the uncropped table
    assert posData.acdc_df.at[(0, 1), 'x_centroid'] == 5


def test_free_roi_without_a_region_is_removed_not_saved():
    # A straight drag encloses no pixel: an empty saved mask made loading the
    # free ROI fail (`regionprops(mask)[0]`)
    item = Mock(**{'mask.return_value': np.zeros((4, 4), bool)})
    posData = Mock()
    win = SimpleNamespace(
        freeRoiItem=item, isFreeRoiDrag=True, removeFreeRoi=Mock(),
        data=[posData], pos_i=0
    )

    data_prep_window.dataPrepWin.saveFreeRoi(win)

    win.removeFreeRoi.assert_called_once_with()
    posData.saveDataPrepFreeRoi.assert_not_called()
    assert not win.isFreeRoiDrag


def _free_roi_win(*posDatas):
    win = SimpleNamespace(
        data=list(posDatas), pos_i=0, freeRoiMask=None, isFreeRoiDrag=False,
        freeRoiItem=widgets_plot_items.PlotCurveItem(), logger=Mock(),
        freeRoiAction=Mock(**{'isChecked.return_value': True}),
        removeFreeRoi=Mock(), dataPrepFreeRoiSaved=Mock(),
        freeRoiMoveStart=None, isFreeRoiHighlighted=False,
        updateFreeRoiButton=Mock(), img=pg.ImageItem(), wcLabel=Mock(),
    )
    for name in (
            'saveFreeRoi', 'updateFreeRoiItem', 'isClickOnFreeRoi',
            'isFreeRoiHovered', 'setFreeRoiHighlighted'
        ):
        method = getattr(data_prep_window.dataPrepWin, name)
        setattr(win, name, MethodType(method, win))
    return win


def test_free_roi_click_without_a_drag_removes_the_roi(app):
    # The release closed a curve without points (TypeError): the previous ROI
    # was hidden, but its file was kept and still used
    win = _free_roi_win(SimpleNamespace(bkgrROIs=[]))
    event = Mock(**{
        'button.return_value': Qt.MouseButton.LeftButton,
        'pos.return_value': QPointF(3.7, 4.2),
    })

    data_prep_window.dataPrepWin.gui_mousePressEventImg(win, event)
    data_prep_window.dataPrepWin.gui_mouseReleaseEventImg(win, event)

    win.removeFreeRoi.assert_called_once_with()
    assert not win.isFreeRoiDrag


def test_saved_free_roi_can_be_removed_and_is_redrawn_per_position(app):
    # The saved mask was None (no "Remove free-hand ROI" on right-click), the
    # points were not stored, and switching Positions appended them to the
    # curve shared by all Positions
    pos1, pos2 = Mock(dataPrepFreeRoiPoints=[]), Mock(dataPrepFreeRoiPoints=[])
    win = _free_roi_win(pos1, pos2)
    for x, y in [(3, 2), (7, 2), (7, 5), (3, 5)]:
        win.freeRoiItem.addPoint(x, y)
    win.freeRoiItem.closeCurve()
    curve = [list(coords) for coords in win.freeRoiItem.getData()]

    win.saveFreeRoi()

    pos1.saveDataPrepFreeRoi.assert_called_once()
    assert win.freeRoiMask is not None
    assert win.isClickOnFreeRoi(5, 3) and not win.isClickOnFreeRoi(9, 3)

    win.updateFreeRoiButton.reset_mock()
    for pos_i in (1, 0, 0):
        win.pos_i = pos_i
        win.updateFreeRoiItem()
    # Green or not for each Position
    assert win.updateFreeRoiButton.call_count == 3
    assert [list(coords) for coords in win.freeRoiItem.getData()] == curve
    assert win.isClickOnFreeRoi(5, 3)

    win.pos_i = 1
    win.updateFreeRoiItem()
    xx, _ = win.freeRoiItem.getData()
    assert win.freeRoiMask is None and (xx is None or len(xx) == 0)

    # Positions browsed before Start, which creates the curve
    win.freeRoiItem = None
    win.updateFreeRoiItem()


def _free_roi_posData(images_path, bbox=None, local_mask=None):
    # Crop ROI that keeps x 10..59 and y 5..44
    posData = SimpleNamespace(
        images_path=str(images_path), basename='test_', cropROIs=[Mock(**{
            'pos.return_value': (10, 5), 'size.return_value': (50, 40)
        })]
    )
    for name in (
            'dataPrepFreeRoiPath', 'saveDataPrepFreeRoi', 'loadDataPrepFreeRoi',
            'removeDataPrepFreeRoi', 'clearSegmObjsDataPrepFreeRoi'
        ):
        setattr(posData, name, MethodType(getattr(load.loadData, name), posData))
    if bbox is not None:
        if local_mask is None:
            y0, x0, y1, x1 = bbox
            local_mask = np.ones((y1-y0+1, x1-x0+1), bool)
        posData.saveDataPrepFreeRoi(None, bbox=bbox, local_mask=local_mask)
        posData.loadDataPrepFreeRoi()
    return posData


@pytest.mark.parametrize('in_place', [True, False])
@pytest.mark.parametrize('y_range, x_range', [
    ((10, 30), (20, 59)),  # inside, touching the crop's last column
    ((10, 44), (20, 60)),  # last row of the crop, one column past it
    ((0, 50), (5, 70)),  # larger than the crop
    ((10, 30), (65, 80)),  # right of the crop
])
def test_cropped_free_roi_matches_the_cropped_image(
        tmp_path, y_range, x_range, in_place
    ):
    # The saved mask was one column or row larger than the cropped image (the
    # free-hand ROI's bbox includes its last ones), and segmenting with it
    # failed, or empty (ROI outside of the crop), and loading it failed. A
    # crop into a new Position got a copy of the uncropped ROI file
    (y0f, y1f), (x0f, x1f) = y_range, x_range
    full = np.zeros((60, 90), bool)
    rng = np.random.default_rng(0)
    full[y0f:y1f+1, x0f:x1f+1] = rng.random((y1f-y0f+1, x1f-x0f+1)) > 0.3
    (tmp_path / 'Images').mkdir()
    posData = _free_roi_posData(
        tmp_path / 'Images', (y0f, x0f, y1f, x1f), full[y0f:y1f+1, x0f:x1f+1]
    )
    uncropped = open(posData.dataPrepFreeRoiPath(), 'rb').read()
    if in_place:
        crop = posData
    else:
        (tmp_path / 'crop').mkdir()
        crop = _free_roi_posData(tmp_path / 'crop')
        crop.basename = 'test_crop1_'
    win = SimpleNamespace(logger=Mock())

    data_prep_window.dataPrepWin.saveCroppedFreeRoi(
        win, posData, crop.images_path, posData.cropROIs[0], crop.basename
    )

    if not in_place:
        # The source Position keeps its images and its ROI
        assert open(posData.dataPrepFreeRoiPath(), 'rb').read() == uncropped
    crop.loadDataPrepFreeRoi()
    expected = full[5:45, 10:60]
    if not expected.any():
        assert not os.path.exists(crop.dataPrepFreeRoiPath())
        assert len(crop.dataPrepFreeRoiPoints) == 0
        return
    roi = np.zeros(expected.shape, bool)
    roi[crop.dataPrepFreeRoiSlice] = crop.dataPrepFreeRoiLocalMask
    assert np.array_equal(roi, expected)


@pytest.mark.parametrize('num_crops', [1, 2])
@pytest.mark.parametrize('answer', [True, False])
def test_crop_questions_do_not_change_the_free_roi(tmp_path, num_crops, answer):
    # The ROI file was cropped (or removed, with several crops) before the
    # user chose where to save the crops: cancelling there, or saving again,
    # left a shifted ROI on the uncropped images
    posData = _free_roi_posData(tmp_path, bbox=(0, 5, 50, 70))
    posData.cropROIs = posData.cropROIs * num_crops
    saved = open(posData.dataPrepFreeRoiPath(), 'rb').read()
    warn = Mock(return_value=answer)
    win = SimpleNamespace(
        logger=Mock(), warnFreeRoiOverlapsWithCropRoi=warn,
        warnMultiCropsWithFreeRoi=warn
    )

    proceed = data_prep_window.dataPrepWin.validateFreeRoi(win, posData)

    assert proceed == answer
    warn.assert_called_once_with()
    assert open(posData.dataPrepFreeRoiPath(), 'rb').read() == saved


def test_crop_folder_gets_no_copy_of_the_uncropped_free_roi(tmp_path):
    # `saveCroppedFreeRoi` writes the cropped one, or none when the ROI is
    # outside of the crop
    (tmp_path / 'Images').mkdir()
    (tmp_path / 'crop').mkdir()
    posData = _free_roi_posData(tmp_path / 'Images', bbox=(10, 65, 30, 80))
    (tmp_path / 'Images' / 'test_segmInfo.csv').write_text('')
    posData.dataPrep_ROIcoords = MagicMock()
    posData.dataPrep_ROIcoords.loc.__getitem__.side_effect = IndexError

    data_prep_window.dataPrepWin.copyAdditionalFilesToCropFolder(
        SimpleNamespace(), posData, str(tmp_path / 'crop'), 'test_crop1_'
    )

    assert sorted(os.listdir(tmp_path / 'crop')) == ['test_crop1_segmInfo.csv']

    # No ROI coords (e.g. every crop ROI covers the image): AttributeError
    posData.dataPrep_ROIcoords = None
    (tmp_path / 'crop2').mkdir()
    data_prep_window.dataPrepWin.copyAdditionalFilesToCropFolder(
        SimpleNamespace(), posData, str(tmp_path / 'crop2'), 'test_crop1_'
    )
    assert sorted(os.listdir(tmp_path / 'crop2')) == ['test_crop1_segmInfo.csv']


def test_free_roi_keeps_the_z_slices_of_3D_segmentations():
    # The objects outside the ROI were removed on the max projection, which
    # was copied to every z-slice (and a single 3D frame came back 2D)
    posData = SimpleNamespace(
        dataPrepFreeRoiSlice=(slice(0, 10), slice(0, 10)),
        dataPrepFreeRoiLocalMask=np.ones((10, 10), bool),
    )
    clear = MethodType(load.loadData.clearSegmObjsDataPrepFreeRoi, posData)
    lab = np.zeros((3, 20, 20), np.uint32)
    lab[0, 2:4, 2:4] = 1
    lab[2, 5:7, 5:7] = 2
    lab[1, 8:12, 8:12] = 3  # partly outside the ROI
    expected = np.where(lab == 3, 0, lab)

    assert np.array_equal(clear(lab.copy(), is_timelapse=False), expected)
    assert np.array_equal(
        clear(np.stack([lab, lab]), is_timelapse=True),
        np.stack([expected, expected])
    )
    assert np.array_equal(
        clear(lab.max(axis=0)[None], is_timelapse=True),
        expected.max(axis=0)[None]
    )


def _rect_roi():
    roi = pg.ROI([0, 0], [10, 10])
    roi.addScaleHandle([1, 1], [0, 0])
    roi.label = Mock()
    return roi


def test_rectangles_stay_shown_but_ignore_the_mouse_with_the_free_hand_tool(app):
    # Timon (#1412): the tool hid ROI n. 1 but not the free-hand ROI when
    # switched off, re-added ROIs twice ("Item already added to PlotItem"),
    # and the background ROIs it did not hide still lit up when hovered
    crop, bkgr = _rect_roi(), _rect_roi()
    # Start cancelled: no crop ROIs
    win = SimpleNamespace(
        data=[
            SimpleNamespace(cropROIs=[crop], bkgrROIs=[bkgr]),
            SimpleNamespace(bkgrROIs=[]),
        ],
        addFreeRoiItem=Mock(), freeRoiAction=QAction(), freeRoiItem=None,
    )
    win.freeRoiAction.setCheckable(True)
    # PyQt cannot hold a weak reference to a SimpleNamespace method
    win.freeRoiAction.toggled.connect(
        partial(data_prep_window.dataPrepWin.freeRoiActionToggled, win)
    )
    hover = Mock(**{'isExit.return_value': False})

    win.freeRoiAction.setChecked(True)

    win.addFreeRoiItem.assert_called_once_with()
    for roi in (crop, bkgr):
        roi.hoverEvent(hover)
        assert not roi.mouseHovering
        assert not any(handle.isVisible() for handle in roi.getHandles())

    # Adding a rectangle switches the tool off
    win.getDefaultBkgrROI, win.setBkgrROIprops = _rect_roi, Mock()
    win.raiseSmallerRois = Mock()
    win.ax1, win.pos_i, win.saveBkgrROIs = Mock(), 0, Mock()
    win.bkgrROIMoving, win.bkgrROImovingFinished = Mock(), Mock()
    data_prep_window.dataPrepWin.addDefaultBkgrROI(win)

    assert not win.freeRoiAction.isChecked()
    for roi in (crop, bkgr):
        roi.hoverEvent(hover)
        assert roi.mouseHovering
        assert all(handle.isVisible() for handle in roi.getHandles())


def test_any_crop_roi_but_the_last_one_can_be_removed(roi_win, tmp_path):
    # Timon (#1412): ROI n. 1 could never be removed
    win = roi_win
    posData = win.data[0]
    posData.dataPrepBkgrROis_path = str(tmp_path / 'bkgr.json')
    full, small = win.getDefaultROI(), win.getDefaultROI(shrinkFactor=0.1)
    small.setPos([50, 50])
    for n, roi in enumerate((full, small), start=1):
        win.setROIprops(roi, roiNumber=n)
        posData.cropROIs.append(roi)
        win.addAndConnectROI(roi)
    win.raiseSmallerRois(posData)

    assert _menu_target(win, 55, 55) is small
    assert _menu_target(win, 20, 20) is full
    # Frozen by cropping: removing one rewrote the saved crop as not cropped
    win.addCropRoiActon.setEnabled(False)
    assert _menu_target(win, 55, 55) is _menu_target(win, 20, 20) is None
    win.addCropRoiActon.setEnabled(True)

    win.roi_to_del = full
    win.saveROIcoords.reset_mock()
    data_prep_window.dataPrepWin.removeROI(win, None)

    assert posData.cropROIs == [small]
    assert small.label.toPlainText() == 'ROI n. 1'
    win.saveROIcoords.assert_called_once_with(False, posData)
    # Its menu only resizes it (`gui_raiseContextMenuRoi`)
    assert _menu_target(win, 55, 55) is small


def test_free_hand_tool_is_switched_off_once_the_data_is_cropped(app):
    # It drew on the uncropped view and saved that ROI to the cropped data
    roi = _rect_roi()
    win = SimpleNamespace(
        data=[SimpleNamespace(cropROIs=[roi], bkgrROIs=[])],
        addFreeRoiItem=Mock(), freeRoiAction=QAction(), logger=Mock(),
        freeRoiItem=None,
        addCropRoiActon=Mock(), addBkrgRoiActon=Mock(), cropTaction=Mock(),
    )
    win.freeRoiAction.setCheckable(True)
    # PyQt cannot hold a weak reference to a SimpleNamespace method
    win.freeRoiAction.toggled.connect(
        partial(data_prep_window.dataPrepWin.freeRoiActionToggled, win)
    )
    win.removeAllHandles = MethodType(
        data_prep_window.dataPrepWin.removeAllHandles, win
    )
    win.freeRoiAction.setChecked(True)

    data_prep_window.dataPrepWin.disconnectROIs(win, win.data[0])

    assert not win.freeRoiAction.isChecked()
    assert not roi.translatable and not roi.getHandles()
    # Not shown (another Position): its handles came back with it, without a
    # ROI (`IndexError` in the right-click menu)
    assert not roi.childItems()


def _mouse(win, handler, x, y, button=Qt.MouseButton.LeftButton):
    event = Mock(**{'button.return_value': button, 'pos.return_value': QPointF(x, y)})
    getattr(data_prep_window.dataPrepWin, handler)(win, event)


def _hover(win, x, y, exit=False):
    event = Mock(**{'isExit.return_value': exit, 'pos.return_value': (x, y)})
    data_prep_window.dataPrepWin.gui_hoverEventImg(win, event)
    color = win.freeRoiItem.opts['pen'].color().getRgb()[:3]
    cursor = win.img.cursor().shape() if win.img.hasCursor() else None
    return color, cursor


def test_hovered_free_roi_is_yellow_with_a_size_all_cursor(app):
    win = _free_roi_win(Mock(dataPrepFreeRoiPoints=[], bkgrROIs=[]))
    for x, y in [(3, 2), (7, 2), (7, 5), (3, 5)]:
        win.freeRoiItem.addPoint(x, y)
    win.freeRoiItem.closeCurve()
    win.saveFreeRoi()
    yellow = ((255, 255, 0), Qt.CursorShape.SizeAllCursor)
    red = ((255, 0, 0), None)

    assert _hover(win, 5.5, 3.5) == yellow
    assert _hover(win, 9.5, 3.5) == red
    assert _hover(win, 5.5, 3.5, exit=True) == red
    # While drawing a new ROI (the mask is the previous one) or with the tool off
    win.isFreeRoiDrag = True
    assert _hover(win, 5.5, 3.5) == red
    win.isFreeRoiDrag = False
    win.freeRoiAction.isChecked.return_value = False
    assert _hover(win, 5.5, 3.5) == red
    # While the ROI is dragged, also outside of the image
    win.freeRoiMoveStart = (5, 3, *win.freeRoiItem.getData())
    assert _hover(win, 5.5, 3.5, exit=True) == yellow


def test_dragging_inside_the_free_roi_moves_it(app, tmp_path):
    # A press inside the ROI removed it and started a new one
    item = widgets_plot_items.PlotCurveItem()
    for x, y in [(10, 10), (30, 12), (26, 30), (12, 25)]:
        item.addPoint(x, y)
    item.closeCurve()
    posData = _free_roi_posData(tmp_path)
    posData.saveDataPrepFreeRoi(item)
    posData.loadDataPrepFreeRoi()
    mask = posData.dataPrepFreeRoiLocalMask
    y0, x0, y1, x1 = posData.dataPrepFreeRoiBbox
    posData.img_data = np.zeros((3, 60, 90))
    posData.bkgrROIs = []
    win = _free_roi_win(posData)
    win.updateFreeRoiItem()
    xx0, yy0 = win.freeRoiItem.getData()

    _mouse(win, 'gui_mousePressEventImg', 20, 20)
    _mouse(win, 'gui_mouseDragEventImg', 25, 23)

    xx, yy = win.freeRoiItem.getData()
    assert np.array_equal(xx, xx0 + 5) and np.array_equal(yy, yy0 + 3)
    assert not win.isFreeRoiDrag

    # The ROI stops at the image border
    _mouse(win, 'gui_mouseDragEventImg', 500, -500)
    _mouse(win, 'gui_mouseReleaseEventImg', 500, -500)

    win.dataPrepFreeRoiSaved.assert_not_called()
    posData.loadDataPrepFreeRoi()
    assert posData.dataPrepFreeRoiBbox == (0, 89 - (x1 - x0), y1 - y0, 89)
    assert np.array_equal(posData.dataPrepFreeRoiLocalMask, mask)
    assert win.freeRoiMoveStart is None
    assert win.isClickOnFreeRoi(80, 5) and not win.isClickOnFreeRoi(20, 20)

    # A click inside without a drag saves nothing
    saved = open(posData.dataPrepFreeRoiPath(), 'rb').read()
    os.remove(posData.dataPrepFreeRoiPath())
    _mouse(win, 'gui_mousePressEventImg', 80, 5)
    _mouse(win, 'gui_mouseReleaseEventImg', 80, 5)
    assert not os.path.exists(posData.dataPrepFreeRoiPath())

    # A Position change (Left/Right keys) ends the drag
    _mouse(win, 'gui_mousePressEventImg', 80, 5)
    win.updateFreeRoiItem()
    _mouse(win, 'gui_mouseDragEventImg', 70, 10)
    _mouse(win, 'gui_mouseReleaseEventImg', 70, 10)
    assert not os.path.exists(posData.dataPrepFreeRoiPath())
    open(posData.dataPrepFreeRoiPath(), 'wb').write(saved)

    # A press outside draws a new one
    _mouse(win, 'gui_mousePressEventImg', 20, 20)
    assert win.isFreeRoiDrag and win.freeRoiMoveStart is None


def test_free_roi_is_shown_only_while_the_tool_is_on(app, tmp_path):
    # A saved ROI is shown, and can be removed, once the tool is on
    posData = _free_roi_posData(tmp_path, bbox=(10, 20, 30, 40))
    posData.cropROIs, posData.bkgrROIs = [], []
    win = _free_roi_win(posData)
    win.freeRoiItem, win.ax1 = None, Mock()
    win.showRemoveFreeRoiContextMenu = Mock()
    win.freeRoiAction = QAction()
    win.freeRoiAction.setCheckable(True)
    win.addFreeRoiItem = MethodType(data_prep_window.dataPrepWin.addFreeRoiItem, win)
    # PyQt cannot hold a weak reference to a SimpleNamespace method
    win.freeRoiAction.toggled.connect(
        partial(data_prep_window.dataPrepWin.freeRoiActionToggled, win)
    )

    # Start
    win.addFreeRoiItem()
    assert not win.freeRoiItem.isVisible()

    win.freeRoiAction.setChecked(True)

    assert win.freeRoiItem.isVisible()
    xx, yy = win.freeRoiItem.getData()
    assert (xx.min(), yy.min(), xx.max(), yy.max()) == (20, 10, 40, 30)
    _mouse(win, 'gui_mousePressEventImg', 30, 20, Qt.MouseButton.RightButton)
    win.showRemoveFreeRoiContextMenu.assert_called_once()

    win.freeRoiAction.setChecked(False)

    assert not win.freeRoiItem.isVisible()
    _mouse(win, 'gui_mousePressEventImg', 30, 20, Qt.MouseButton.RightButton)
    win.showRemoveFreeRoiContextMenu.assert_called_once()


def test_free_roi_button_is_green_while_the_roi_file_exists(app, tmp_path):
    posData = _free_roi_posData(tmp_path)
    win = _free_roi_win(posData)
    win.freeRoiButton = QToolButton()
    for name in ('updateFreeRoiButton', 'removeFreeRoi'):
        method = getattr(data_prep_window.dataPrepWin, name)
        setattr(win, name, MethodType(method, win))
    win.updateFreeRoiButton()
    assert win.freeRoiButton.styleSheet() == ''

    for x, y in [(3, 2), (7, 2), (7, 5), (3, 5)]:
        win.freeRoiItem.addPoint(x, y)
    win.freeRoiItem.closeCurve()
    win.saveFreeRoi()

    assert 'background-color' in win.freeRoiButton.styleSheet()

    win.removeFreeRoi()

    assert win.freeRoiButton.styleSheet() == ''


def test_crop_roi_1_can_be_resized_to_the_entire_image(app, monkeypatch):
    shown = []

    class _Menu(QMenu):
        def exec_(self, *args):
            actions = [a for a in self.actions() if not a.isSeparator()]
            shown.append([action.text() for action in actions])
            for action in actions:
                if action.text() == 'Resize to entire image':
                    action.trigger()

    monkeypatch.setattr(data_prep_window, 'QMenu', _Menu)
    roi1, roi2 = _rect_roi(), _rect_roi()
    roi1.setPos([5, 5])
    roi2.setPos([40, 40])
    posData = SimpleNamespace(
        cropROIs=[roi1], bkgrROIs=[], img_data=np.zeros((2, 60, 90))
    )
    win = QWidget()
    win.data, win.pos_i, win.removeROI, win.removeAllROIs = [posData], 0, Mock(), Mock()
    win.resizeCropRoiToImage = MethodType(
        data_prep_window.dataPrepWin.resizeCropRoiToImage, win
    )

    def raise_menu(roi, is_bkgr_ROI=False):
        data_prep_window.dataPrepWin.gui_raiseContextMenuRoi(
            win, roi, Mock(), is_bkgr_ROI=is_bkgr_ROI
        )
        return shown[-1]

    assert raise_menu(roi1) == ['Resize to entire image']
    assert (tuple(roi1.pos()), tuple(roi1.size())) == ((0, 0), (90, 60))

    posData.cropROIs.append(roi2)
    assert raise_menu(roi2) == ['Remove crop ROI']
    assert tuple(roi2.pos()) == (40, 40)
    assert raise_menu(roi1) == ['Remove crop ROI', 'Resize to entire image']
    assert raise_menu(roi2, is_bkgr_ROI=True) == [
        'Remove background ROI', 'Remove ALL background ROIs'
    ]

    # The last entry of the "ROI standard shape" combo box
    posData.cropROIs = [roi1]
    roi1.setPos([5, 5])
    roi1.setSize([10, 10])
    data_prep_window.dataPrepWin.setStandardRoiShape(win, 'Entire image')
    assert (tuple(roi1.pos()), tuple(roi1.size())) == ((0, 0), (90, 60))


def test_moving_a_free_roi_keeps_its_saved_mask(app, tmp_path):
    # The move saved the mask of the drawn outline, which has neither the
    # holes nor the other parts that a crop can leave
    mask = np.zeros((11, 21), bool)
    mask[:, :5] = mask[:, 15:] = True
    mask[4:7, 17:19] = False
    posData = _free_roi_posData(tmp_path, bbox=(10, 30, 20, 50), local_mask=mask)
    posData.img_data, posData.bkgrROIs = np.zeros((60, 90)), []
    win = _free_roi_win(posData)
    win.showRemoveFreeRoiContextMenu = Mock()
    win.updateFreeRoiItem()
    # Both parts, whichever is outlined
    assert win.isClickOnFreeRoi(32, 15) and win.isClickOnFreeRoi(46, 15)
    # Not in the gap or the hole
    assert not win.isClickOnFreeRoi(40, 15) and not win.isClickOnFreeRoi(48, 15)

    _mouse(win, 'gui_mousePressEventImg', 32, 15)
    # A right-click while dragging opened a menu, which took the left release
    _mouse(win, 'gui_mousePressEventImg', 32, 15, Qt.MouseButton.RightButton)
    _mouse(win, 'gui_mouseReleaseEventImg', 32, 15, Qt.MouseButton.RightButton)
    win.showRemoveFreeRoiContextMenu.assert_not_called()
    assert win.freeRoiMoveStart is not None
    _mouse(win, 'gui_mouseDragEventImg', 36, 17)
    _mouse(win, 'gui_mouseReleaseEventImg', 36, 17)

    posData.loadDataPrepFreeRoi()
    assert posData.dataPrepFreeRoiBbox == (12, 34, 22, 54)
    assert np.array_equal(posData.dataPrepFreeRoiLocalMask, mask)
    assert win.isClickOnFreeRoi(50, 17) and not win.isClickOnFreeRoi(52, 17)

    # The whole mask stays inside the image
    _mouse(win, 'gui_mousePressEventImg', 50, 17)
    _mouse(win, 'gui_mouseDragEventImg', 200, 17)
    _mouse(win, 'gui_mouseReleaseEventImg', 200, 17)
    posData.loadDataPrepFreeRoi()
    assert posData.dataPrepFreeRoiBbox == (12, 69, 22, 89)

    # A lost release (e.g. a dialog opened while the button was held): the
    # next press puts the outline back on the saved mask
    saved_outline = [list(coords) for coords in win.freeRoiItem.getData()]
    _mouse(win, 'gui_mousePressEventImg', 71, 17)
    _mouse(win, 'gui_mouseDragEventImg', 60, 17)
    _mouse(win, 'gui_mousePressEventImg', 71, 17)
    _mouse(win, 'gui_mouseReleaseEventImg', 71, 17)
    assert [list(coords) for coords in win.freeRoiItem.getData()] == saved_outline
    posData.loadDataPrepFreeRoi()
    assert posData.dataPrepFreeRoiBbox == (12, 69, 22, 89)


def test_roi_1_of_the_entire_image_reaches_the_saved_coords(app, tmp_path):
    # The coords of the previous ROI n. 1 stayed (the segmentation went on
    # using them) and, with more ROIs, roi_id 0 was missing (KeyError in the
    # segmentation module, the CLI and saving several crops)
    roi1, roi2 = _rect_roi(), _rect_roi()
    roi1.setPos([5, 5])
    roi2.setPos([40, 30])
    path = tmp_path / 'test_dataPrepROIs_coords.csv'
    posData = SimpleNamespace(
        cropROIs=[roi1], dataPrep_ROIcoords=None,
        dataPrepROI_coords_path=str(path), img_data=np.zeros((60, 90))
    )
    posData.isCropped = MethodType(load.loadData.isCropped, posData)
    win = SimpleNamespace(
        data=[posData], pos_i=0, img=SimpleNamespace(image=np.zeros((60, 90))),
        logger=Mock(),
    )
    save = partial(data_prep_window.dataPrepWin.saveROIcoords, win, False, posData)
    finished = []
    roi1.sigRegionChangeFinished.connect(lambda roi: (finished.append(roi), save()))
    save()
    assert path.exists()

    data_prep_window.dataPrepWin.resizeCropRoiToImage(win, roi1)

    assert len(finished) == 1
    assert not path.exists() and posData.dataPrep_ROIcoords is None

    posData.cropROIs.append(roi2)
    save()
    df = posData.dataPrep_ROIcoords
    assert list(df.loc[0, 'value']) == [0, 90, 0, 60, 0]
    assert list(df.loc[1, 'value']) == [40, 50, 30, 40, 0]
    # The segmentation module ignores it (it checked y1 twice: asked to
    # segment only in it on images that are not square)
    segm = SimpleNamespace(posData=SimpleNamespace(
        dataPrepFreeRoiPoints=[], dataPrep_ROIcoords=df, img_data=posData.img_data
    ))
    assert segm_window.segmWin.askHowToHandleROI(segm) == (False, False, False)

    # A crop record stays
    data_prep_window.dataPrepWin.saveROIcoords(win, True, posData)
    posData.cropROIs = [roi1]
    save()
    assert path.exists() and posData.isCropped()


def test_roi_standard_shapes_end_with_the_entire_image(app):
    win = SimpleNamespace(
        img=SimpleNamespace(image=np.zeros((300, 400))), data=[],
        ROIshapeComboBox=QComboBox(), setStandardRoiShape=Mock(),
        addAndConnectCropROIs=Mock(), addBkrgRoiActon=Mock(),
        addCropRoiActon=Mock(), addFreeRoiItem=Mock(), updateBkgrROIs=Mock(),
    )

    data_prep_window.dataPrepWin.addROIs(win)

    combo = win.ROIshapeComboBox
    items = [combo.itemText(i) for i in range(combo.count())]
    assert items == ['32x32', '64x64', '128x128', '256x256', 'Entire image']
    assert combo.currentText() == 'Entire image'
    win.setStandardRoiShape.assert_not_called()
    # Chosen again after resizing ROI n. 1 by hand
    combo.textActivated.emit('Entire image')
    win.setStandardRoiShape.assert_called_once_with('Entire image')


@pytest.fixture
def roi_win(app):
    # A shown plot of a 100 x 100 image: pyqtgraph finds the ROI under the
    # cursor by its position on screen
    view = pg.GraphicsLayoutWidget()
    win = QWidget()
    win.view, win.ax1 = view, view.addPlot()
    win.img = pg.ImageItem(np.zeros((100, 100)))
    win.ax1.addItem(win.img)
    view.resize(300, 300)
    view.show()
    win.ax1.setRange(xRange=(0, 100), yRange=(0, 100), padding=0)
    win.data, win.pos_i, win.roiLabelFont = [SimpleNamespace(cropROIs=[], bkgrROIs=[])], 0, QFont()
    win.freeRoiAction, win.addCropRoiActon = QAction(win), QAction(win)
    win.freeRoiAction.setCheckable(True)
    win.addBkrgRoiActon, win.startAction = QAction(win), QAction(win)
    win.startAction.setEnabled(False)
    win.onlySelectingZslice = False
    win.ROIshapeComboBox, win.setStandardRoiShape = QComboBox(), Mock()
    win.addFreeRoiItem = Mock()
    win.isFreeRoiDrag, win.freeRoiMoveStart, win.freeRoiMask = False, None, None
    win.saveROIcoords, win.saveBkgrROIs = Mock(), Mock()
    win.updateCurrentRoiShape = Mock()
    win.bkgrROIMoving, win.gui_raiseContextMenuRoi = Mock(), Mock()
    for name in (
            'getDefaultROI', 'setROIprops', 'addAndConnectROI', 'addCropROI',
            'getDefaultBkgrROI', 'setBkgrROIprops', 'addDefaultBkgrROI',
            'ROImovingFinished', 'bkgrROImovingFinished', 'raiseSmallerRois',
            'addROIs', 'addAndConnectCropROIs', 'updateBkgrROIs',
            'raiseContextMenuRoiIfEnabled'
        ):
        setattr(win, name, MethodType(getattr(data_prep_window.dataPrepWin, name), win))
    yield win
    view.close()
    view.deleteLater()


def _drag_target(win, x, y):
    # The item that pyqtgraph gives a left drag starting at (x, y)
    win.ax1.vb.updateMatrix()
    pos = win.ax1.vb.mapViewToScene(QPointF(x, y))
    # PyQt6 cannot make a QGraphicsSceneMouseEvent
    event = Mock(Type=QEvent.Type, **{
        'type.return_value': QEvent.Type.GraphicsSceneMouseMove,
        'scenePos.return_value': pos, 'lastScenePos.return_value': pos,
        'buttons.return_value': Qt.MouseButton.NoButton,
    })
    scene = win.view.scene()
    scene.sendHoverEvents(event)
    item = scene.lastHoverEvent.dragItems().get(Qt.MouseButton.LeftButton)
    # A handle resizes its ROI
    return item.rois[0] if isinstance(item, pg.graphicsItems.ROI.Handle) else item


def _menu_target(win, x, y):
    # The ROI whose menu a right-click at (x, y) opens, None for no menu
    win.gui_raiseContextMenuRoi.reset_mock()
    win.ax1.vb.updateMatrix()
    event = Mock(**{
        'button.return_value': Qt.MouseButton.RightButton,
        'pos.return_value': QPointF(x, y),
        'scenePos.return_value': win.img.mapToScene(QPointF(x, y)),
    })
    data_prep_window.dataPrepWin.gui_mousePressEventImg(win, event)
    call = win.gui_raiseContextMenuRoi.call_args
    return call.args[0] if call else None


def test_a_roi_inside_another_one_stays_reachable(roi_win):
    # Timon (#1412): ROI n. 2 covering ROI n. 1 took all its drags and menus
    win = roi_win
    posData = win.data[0]
    roi1 = win.getDefaultROI()
    win.setROIprops(roi1)
    posData.cropROIs.append(roi1)
    win.addAndConnectROI(roi1)
    roi1.setSize([32, 32])
    # 50 x 50 at the top-left corner
    win.addCropROI()
    roi2 = posData.cropROIs[1]
    assert tuple(roi2.pos()) == (0, 0) and tuple(roi2.size()) == (50, 50)

    assert _drag_target(win, 20, 20) is roi1 and _menu_target(win, 20, 20) is roi1
    assert _drag_target(win, 40, 40) is roi2 and _menu_target(win, 40, 40) is roi2
    # Next to ROI n. 1 but inside ROI n. 2 only: a drag moves ROI n. 2
    assert _drag_target(win, 36, 20) is roi2 and _menu_target(win, 36, 20) is roi2
    # On the handle of ROI n. 2 inside ROI n. 1: a drag resizes ROI n. 2
    assert _drag_target(win, 25, 1) is roi2 and _menu_target(win, 25, 1) is roi2
    # Near the border of a ROI only
    assert _menu_target(win, 53, 20) is roi2

    # 12 x 12 at the top-left corner
    win.addDefaultBkgrROI()
    bkgr = posData.bkgrROIs[0]
    assert _drag_target(win, 5, 5) is bkgr and _menu_target(win, 5, 5) is bkgr
    assert win.gui_raiseContextMenuRoi.call_args.kwargs == {'is_bkgr_ROI': True}
    # On its corner handle, outside it
    assert _drag_target(win, 13, 13) is bkgr and _menu_target(win, 13, 13) is bkgr
    assert _drag_target(win, 20, 20) is roi1

    # Made bigger, ROI n. 1 goes below
    roi1.setSize([80, 80])
    assert _drag_target(win, 20, 20) is roi2 and _menu_target(win, 20, 20) is roi2
    assert _drag_target(win, 60, 60) is roi1 and _menu_target(win, 60, 60) is roi1
    assert _drag_target(win, 5, 5) is bkgr

    # The background ROI too, by area: wider than ROI n. 2 but smaller
    bkgr.setSize([90, 90])
    assert _drag_target(win, 5, 5) is roi2
    bkgr.setSize([90, 20])
    assert _drag_target(win, 45, 15) is bkgr and _menu_target(win, 45, 15) is bkgr

    # Before Start, or after a cancelled one, the loaded background ROIs are
    # not shown and have no label for the menu actions
    win.data = [SimpleNamespace(bkgrROIs=[pg.ROI([40, 10], [10, 10])])]
    assert _menu_target(win, 45, 15) is None


def test_saved_rois_are_stacked_when_loaded(roi_win):
    # A saved ROI n. 2 covering ROI n. 1 was on top again on the next Start
    win = roi_win
    posData = win.data[0]
    posData.bkgrDataExists = False
    posData.dataPrep_ROIcoords = pd.DataFrame({
        'roi_id': [0]*4 + [1]*4,
        'description': ['x_left', 'x_right', 'y_top', 'y_bottom']*2,
        'value': [0, 32, 0, 32, 0, 50, 0, 50],
    }).set_index(['roi_id', 'description'])

    win.addROIs()

    roi1, roi2 = posData.cropROIs
    assert _drag_target(win, 20, 20) is roi1
    assert _drag_target(win, 40, 40) is roi2


def _drag_handle(roi, handle_pos, x, y):
    handle = next(h['item'] for h in roi.handles if tuple(h['pos']) == handle_pos)
    handle.movePoint(roi.parentItem().mapToScene(QPointF(x, y)))
    return tuple(roi.pos()), tuple(roi.size())


def test_roi_handles_stop_at_the_image_border(roi_win):
    # Timon (#1412): a handle dragged out of the image left the ROI where the
    # last step inside the image put it
    win = roi_win
    crop = win.getDefaultROI(shrinkFactor=0.5)
    win.setROIprops(crop)
    crop.setPos([30, 20])
    # As `load.loadData` makes the saved background ROIs, at a fractional
    # position as the default one (placed at the view's corner)
    bkgr = pg.ROI(
        [60.4, 60.6], [10, 10], maxBounds=QRectF(QRect(0, 0, 100, 100)),
        scaleSnap=True, translateSnap=True
    )
    win.setBkgrROIprops(bkgr)
    for roi in (crop, bkgr):
        win.ax1.addItem(roi)

    assert _drag_handle(crop, (1, 1), 400, 300) == ((30, 20), (70, 80))
    assert _drag_handle(crop, (0, 0), -50, -60) == ((0, 0), (100, 100))
    # Timon (#1412): crop ROIs have the other two corners too
    assert _drag_handle(crop, (1, 0), 50, 30) == ((0, 30), (50, 70))
    assert _drag_handle(crop, (0, 1), 10, 60) == ((10, 30), (40, 30))
    # Top-right corner
    assert _drag_handle(bkgr, (1, 0), 300, -40) == ((60, 0), (40, 71))
    # Inside the image as before
    assert _drag_handle(bkgr, (1, 0), 90, 10) == ((60, 10), (30, 61))
