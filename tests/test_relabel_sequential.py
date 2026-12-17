"""Relabel IDs sequentially of the main GUI (`relabelSequentialWorker`):
every visited frame keeps its own masks, regionprops and per-cell data
under the new IDs (#1450: all frames shared the regionprops of the last
frame, so the GUI showed its masks in every frame).

The real worker and table methods of `guiWin` run on a stub host.
"""
from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from qtpy.QtWidgets import QApplication

from cellacdc import base_cca_dict, cca_df_colnames
from cellacdc import regionprops as acdc_regionprops
from cellacdc.gui.main_window import window as gui_window
from cellacdc.gui.workers import segmentation_tracking

pytestmark = pytest.mark.gui

G = gui_window.guiWin
SHAPE = (20, 30)
REAL_METHODS = (
    'update_rp', 'update_rp_metadata', 'store_data', 'store_cca_df',
    'get_cca_df', 'updateAnnotatedIDs', 'update_cca_df_relabelling',
    '_get_editID_info', 'get_2Dlab',
)
# Old IDs 2, 5, 7 become 1, 2, 3; every frame has other masks
FRAMES = [
    {2: np.s_[1:5, 1:5], 5: np.s_[10:15, 10:15]},
    {2: np.s_[1:6, 1:6], 5: np.s_[10:16, 10:16], 7: np.s_[2:5, 20:25]},
    {5: np.s_[9:16, 9:16], 7: np.s_[2:6, 20:26]},
]
MAPPER = {2: 1, 5: 2, 7: 3}
# Cell 5 is dead only in frame 0, cell 2 is the bud of 5 in frame 1
DEAD = {0: {5}}
RELATIVES = {1: {2: 5, 5: 2}}


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def _lab(boxes, mapper=None):
    lab = np.zeros(SHAPE, np.uint32)
    for ID, box in boxes.items():
        lab[box] = ID if mapper is None else mapper[ID]
    return lab


class _Host:
    """Stub `guiWin` with one 2D position whose frames were all visited,
    showing frame 1."""

    def __init__(self):
        posData = SimpleNamespace(
            pos_foldername='Position_1', SizeT=len(FRAMES), frame_i=0,
            binnedIDs=set(), ripIDs=set(), editID_info=[],
            manualBackgroundLab=None, allData_li=[],
        )
        self.data = [posData]
        self.pos_i = 0
        self.isSegm3D = False
        self.isSnapshot = False
        self.whitelistOriginalIDs = None
        self.ccaTableWin = None
        self.cca_df_colnames = cca_df_colnames
        self.customAnnotDict = {}
        self._acdcRegionProps = acdc_regionprops.acdcRegionprops
        self.modeComboBox = SimpleNamespace(
            currentText=lambda: 'Segmentation and Tracking'
        )
        self.manualAnnotPastButton = SimpleNamespace(isChecked=lambda: False)
        self.keptIDsLineEdit = Mock()
        self.keepIDsConfirmAction = Mock()
        self.getTrackedLostIDs = Mock(return_value=set())
        self.whitelistPropagateIDs = Mock()
        self.store_cca_df_checker = Mock()
        self.annotateSingleMotherBudPairButton = SimpleNamespace(
            isChecked=lambda: False
        )
        self.enqAutosave = Mock()
        self.enqCcaIntegrityChecker = Mock()
        for name in REAL_METHODS:
            func = getattr(G, name)
            setattr(
                self, name, MethodType(getattr(func, '__wrapped__', func), self)
            )
        # Visit and store every frame as the GUI does
        for frame_i, boxes in enumerate(FRAMES):
            posData.allData_li.append({'labels': None, 'acdc_df': None})
            posData.frame_i = frame_i
            posData.lab = _lab(boxes)
            posData.rp = self._acdcRegionProps(posData.lab)
            posData.ripIDs = DEAD.get(frame_i, set())
            cca_df = pd.DataFrame(
                [base_cca_dict] * len(boxes),
                index=pd.Index(list(boxes), name='Cell_ID')
            )
            for ID, relID in RELATIVES.get(frame_i, {}).items():
                cca_df.loc[ID, 'relative_ID'] = relID
            posData.cca_df = cca_df
            self.update_rp_metadata()
            self.store_data(mainThread=False)
        posData.frame_i = 1
        self.get_data()

    def get_data(self, *args, **kwargs):
        posData = self.data[0]
        stored = posData.allData_li[posData.frame_i]
        posData.lab = stored['labels'].copy()
        posData.rp = stored['regionprops']
        posData.ripIDs = set(
            stored['acdc_df'].index[stored['acdc_df']['is_cell_dead']]
        )
        self.get_cca_df()


def test_every_frame_keeps_its_own_masks_and_data(app):
    host = _Host()
    posData = host.data[0]
    worker = segmentation_tracking.relabelSequentialWorker(
        host, ['Position_1']
    )
    # Unwrapped: errors fail the test instead of being emitted
    type(worker).run.__wrapped__(worker)

    rps = [stored['regionprops'] for stored in posData.allData_li]
    assert len({id(rp) for rp in rps}) == len(FRAMES)
    for frame_i, boxes in enumerate(FRAMES):
        stored = posData.allData_li[frame_i]
        expected = _lab(boxes, MAPPER)
        assert np.array_equal(stored['labels'], expected), frame_i
        rp = stored['regionprops']
        assert np.array_equal(rp.lab, expected), frame_i
        for obj in rp:
            assert (expected[obj.slice][obj.image] == obj.label).all()

        acdc_df = stored['acdc_df']
        newIDs = sorted(MAPPER[ID] for ID in boxes)
        assert list(acdc_df.index) == newIDs, frame_i
        dead = {MAPPER[ID] for ID in DEAD.get(frame_i, set())}
        assert set(acdc_df.index[acdc_df['is_cell_dead']]) == dead, frame_i
        relatives = {
            MAPPER[ID]: MAPPER[relID]
            for ID, relID in RELATIVES.get(frame_i, {}).items()
        }
        for ID in newIDs:
            relID = acdc_df.loc[ID, 'relative_ID']
            assert relID == relatives.get(ID, -1), (frame_i, ID)

    # Back to the shown frame
    assert posData.frame_i == 1
    assert np.array_equal(posData.lab, _lab(FRAMES[1], MAPPER))
    assert posData.rp is rps[1]
