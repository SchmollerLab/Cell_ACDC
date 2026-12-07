"""Preview of the deletion ROIs of the main GUI while they are dragged
(`delROIstartedMoving` / `delROImoving` -> `updateROIpreview`): the objects
the ROI would delete are hidden in the shown labels (`currentLab2D`).

The real `guiWin` methods run on a stub host (no main window); stored
frames are kept by simple `store_data` / `get_data` fakes.
"""
from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pyqtgraph as pg
import pytest
from qtpy.QtWidgets import QApplication

from cellacdc import regionprops as acdc_regionprops
from cellacdc.gui.main_window import (
    frame_data as gui_main_frame_data,
    rois as gui_main_rois,
    window as gui_window,
)

pytestmark = pytest.mark.gui

# Modules of the tested methods (`tests/related_tests.py`)
COVERED_MODULES = (gui_main_frame_data, gui_main_rois)

G = gui_window.guiWin
SHAPE = (20, 30)
REAL_METHODS = (
    'addRoiToDelRoiInfo', 'updateDelROIinFutureFrames',
    'removeDelROIFromFutureFrames', 'backToFrameAfterEditingOthers',
    'applyDelROI', 'update_rp',
    'delROIstartedMoving', 'delROImoving', 'updateROIpreview',
    '_getROIDelIDs', 'getRoiCoords', 'getRoiPixelCoords', 'rpCurr2D',
    'get_2Dlab', 'z_lab',
)


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def _lab(boxes, shape=SHAPE):
    lab = np.zeros(shape, np.uint32)
    for ID, box in boxes.items():
        lab[box] = ID
    return lab


class _Host:
    def __init__(self, labs, isSegm3D=False, zProj='single z-slice'):
        posData = SimpleNamespace(
            frame_i=0, SizeT=len(labs), SizeZ=labs[0].shape[0],
            binnedIDs=set(), ripIDs=set(), allData_li=[],
        )
        for lab in labs:
            posData.allData_li.append({
                'labels': lab.copy(),
                'regionprops': acdc_regionprops.acdcRegionprops(lab),
                'delROIs_info': {
                    'rois': [], 'state': [], 'delMasks': [],
                    'delMasksCoords': [], 'delIDsROI': []
                },
            })
        self.data = [posData]
        self.pos_i = 0
        self.isSegm3D = isSegm3D
        self.isSnapshot = False
        self.whitelistOriginalIDs = None
        self.draggingDelROI = False
        self._acdc_regionprops = acdc_regionprops
        self._acdcRegionProps = acdc_regionprops.acdcRegionprops
        self.zProjComboBox = SimpleNamespace(currentText=lambda: zProj)
        self.zSliceScrollBar = SimpleNamespace(sliderPosition=lambda: 0)
        self.switchPlaneCombobox = SimpleNamespace(
            isEnabled=lambda: False, depthAxes=lambda: 'z'
        )
        self.isContoursChecked = lambda ax: False
        self.labelsGrad = SimpleNamespace(
            showLabelsImgAction=SimpleNamespace(isChecked=lambda: False)
        )
        self.ax1 = Mock()
        self.ax2 = Mock()
        self.isOverlaySegmMaskChecked = lambda ax: False
        self.update_rp_metadata = Mock()
        self.getTrackedLostIDs = Mock(return_value=set())
        self.whitelistPropagateIDs = Mock()
        # Labels shown by the segmentation masks overlay
        self.overlayLabs = []
        self.setOverlaySegmMasks = Mock(
            side_effect=lambda: self.overlayLabs.append(
                self.currentLab2D.copy()
            )
        )
        for name in REAL_METHODS:
            func = getattr(G, name)
            setattr(
                self, name, MethodType(getattr(func, '__wrapped__', func), self)
            )
        self.get_data()
        # As `setImageImg2`
        self.currentLab2D = self.get_2Dlab(posData.lab, force_z=False)

    @property
    def posData(self):
        return self.data[0]

    def store_data(self, *args, **kwargs):
        stored = self.posData.allData_li[self.posData.frame_i]
        stored['labels'] = self.posData.lab.copy()
        stored['regionprops'] = self.posData.rp

    def get_data(self, *args, **kwargs):
        stored = self.posData.allData_li[self.posData.frame_i]
        self.posData.lab = stored['labels'].copy()
        self.posData.rp = stored['regionprops']
        self.posData.IDs = self.posData.rp.IDs

    def drag(self, roi, x, y):
        self.delROIstartedMoving(roi)
        roi.setPos((x, y))
        self.delROImoving(roi)


def _roi(app):
    # Over an empty area of both frames
    return pg.ROI((12, 0), (4, 4))


@pytest.mark.parametrize(
    'updateFutureFrames',
    ['updateDelROIinFutureFrames', 'removeDelROIFromFutureFrames']
)
def test_preview_after_updating_future_frames_shows_the_current_frame(
        app, updateFutureFrames
    ):
    """Updating the ROI in the future frames runs `update_rp` on each
    future frame, which pointed `currentLab2D` and the overlay to its
    labels: the next drag previewed the IDs of the future frame and failed
    on those missing from the current one (ID 7, PR #1357 review)."""
    frame0 = _lab({1: np.s_[2:8, 2:8], 2: np.s_[10:16, 20:26]})
    frame1 = _lab({1: np.s_[2:8, 2:8], 7: np.s_[10:16, 20:26]})
    host = _Host([frame0, frame1])
    roi = _roi(app)
    host.addRoiToDelRoiInfo(roi)

    getattr(host, updateFutureFrames)(roi)
    host.drag(roi, 20, 10)

    np.testing.assert_array_equal(host.overlayLabs[-1], frame0)
    assert set(host.delROIpreviewDelIDsObjDict) == {2}
    np.testing.assert_array_equal(
        host.currentLab2D, _lab({1: np.s_[2:8, 2:8]})
    )


def test_projection_preview_hides_only_objects_of_the_current_z_slice(app):
    """A z-projection shows the objects of every z-slice, but the ROI
    deletes only those of the current one (`applyDelROI`)."""
    lab = _lab(
        {1: np.s_[0, 2:8, 2:8], 2: np.s_[1, 10:16, 20:26]}, (2, *SHAPE)
    )
    host = _Host([lab], isSegm3D=True, zProj='max z-projection')
    roi = _roi(app)
    np.testing.assert_array_equal(host.currentLab2D, lab.max(axis=0))

    host.drag(roi, 20, 10)

    assert not host.delROIpreviewDelIDsObjDict
    np.testing.assert_array_equal(host.currentLab2D, lab.max(axis=0))

    roi.setPos((3, 3))
    host.delROImoving(roi)

    assert set(host.delROIpreviewDelIDsObjDict) == {1}
    np.testing.assert_array_equal(host.currentLab2D, lab[1])
