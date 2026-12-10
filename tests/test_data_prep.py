import os
from functools import partial
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pyqtgraph as pg
import pytest
from qtpy.QtCore import QPointF, Qt
from qtpy.QtWidgets import QAction, QApplication

from cellacdc import load
from cellacdc.data_prep import main_window as data_prep_window
from cellacdc.myutils import filesystem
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
    )
    for name in ('saveFreeRoi', 'updateFreeRoiItem', 'isClickOnFreeRoi'):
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

    for pos_i in (1, 0, 0):
        win.pos_i = pos_i
        win.updateFreeRoiItem()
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
        addFreeRoiItem=Mock(), freeRoiAction=QAction(),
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
    win.ax1, win.pos_i, win.saveBkgrROIs = Mock(), 0, Mock()
    win.bkgrROIMoving, win.bkgrROImovingFinished = Mock(), Mock()
    data_prep_window.dataPrepWin.addDefaultBkgrROI(win)

    assert not win.freeRoiAction.isChecked()
    for roi in (crop, bkgr):
        roi.hoverEvent(hover)
        assert roi.mouseHovering
        assert all(handle.isVisible() for handle in roi.getHandles())


def test_any_crop_roi_but_the_last_one_can_be_removed(app, tmp_path):
    # Timon (#1412): ROI n. 1 could never be removed
    full, small = _rect_roi(), _rect_roi()
    full.setSize([100, 100])
    small.setPos([50, 50])
    posData = SimpleNamespace(
        cropROIs=[full, small], bkgrROIs=[],
        dataPrepBkgrROis_path=str(tmp_path / 'bkgr.json'),
    )
    win = SimpleNamespace(
        data=[posData], pos_i=0, freeRoiMask=None, ax1=Mock(),
        freeRoiAction=Mock(**{'isChecked.return_value': False}),
        gui_raiseContextMenuRoi=Mock(), saveROIcoords=Mock(),
        addCropRoiActon=QAction(),
    )

    def right_click(x, y):
        win.gui_raiseContextMenuRoi.reset_mock()
        event = Mock(**{
            'button.return_value': Qt.MouseButton.RightButton,
            'pos.return_value': QPointF(x, y),
        })
        data_prep_window.dataPrepWin.gui_mousePressEventImg(win, event)
        calls = win.gui_raiseContextMenuRoi.call_args_list
        return [call.args[0] for call in calls]

    assert right_click(55, 55) == [small]
    assert right_click(20, 20) == [full]
    # Frozen by cropping: removing one rewrote the saved crop as not cropped
    win.addCropRoiActon.setEnabled(False)
    assert right_click(55, 55) == right_click(20, 20) == []
    win.addCropRoiActon.setEnabled(True)

    win.roi_to_del = full
    data_prep_window.dataPrepWin.removeROI(win, None)

    assert posData.cropROIs == [small]
    small.label.setText.assert_called_with('ROI n. 1')
    win.saveROIcoords.assert_called_once_with(False, posData)
    assert right_click(55, 55) == []


def test_free_hand_tool_is_switched_off_once_the_data_is_cropped(app):
    # It drew on the uncropped view and saved that ROI to the cropped data
    roi = _rect_roi()
    win = SimpleNamespace(
        data=[SimpleNamespace(cropROIs=[roi], bkgrROIs=[])],
        addFreeRoiItem=Mock(), freeRoiAction=QAction(), logger=Mock(),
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
