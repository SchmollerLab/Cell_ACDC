"""Automatic assignment of new buds to the cells in G1 of the main GUI
(`CcaDataGuiElements.autoCca_df`, gui/main_window/cca_data.py): the
minimum distances between cells in G1 and buds are the cost matrix of a
linear sum assignment. The real methods run on a stub host."""
from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from qtpy.QtWidgets import QApplication

from cellacdc import base_cca_dict, cca_df_colnames
from cellacdc.gui.main_window import (
    cca_data as gui_main_cca_data,
    window as gui_window,
)
from cellacdc.regionprops import acdcRegionprops

pytestmark = pytest.mark.gui

# Module of the tested methods (`tests/related_tests.py`)
COVERED_MODULES = (gui_main_cca_data,)

G = gui_window.guiWin
REAL_METHODS = (
    'autoCca_df', '_getCcaCostMatrix', 'getObjContours', 'nearest_point_2Dyx',
)
SHAPE = (40, 60)
# Two cells in G1 far apart, each with its bud next to it
MOTHERS = {1: np.s_[5:15, 5:15], 2: np.s_[25:35, 45:55]}
BUDS = {3: np.s_[8:12, 16:20], 4: np.s_[28:32, 40:44]}


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def _lab(boxes):
    lab = np.zeros(SHAPE, np.uint32)
    for ID, box in boxes.items():
        lab[box] = ID
    return lab


def _g1_acdc_df(IDs):
    rows = []
    for ID in IDs:
        row = {**base_cca_dict, 'Cell_ID': ID, 'is_cell_dead': False}
        row['generation_num'] = 1
        rows.append(row)
    return pd.DataFrame(rows).set_index('Cell_ID')


class _Host:
    """Frame 1 shown in Cell cycle analysis mode, never annotated: frame 0
    has cells 1 and 2 in G1, frame 1 adds the buds 3 and 4."""

    def __init__(self, rp):
        posData = SimpleNamespace(
            frame_i=1, cca_df=None, rp=rp, IDs=rp.IDs,
            allData_li=[
                {'acdc_df': _g1_acdc_df(MOTHERS), 'labels': _lab(MOTHERS)},
                {'acdc_df': None, 'labels': rp.lab},
            ],
        )
        self.data = [posData]
        self.pos_i = 0
        self.cca_df_colnames = cca_df_colnames
        self.logger = Mock()
        self.modeComboBox = SimpleNamespace(
            currentText=lambda: 'Cell cycle analysis'
        )
        self.getSingleMotherBudPairCca_df = Mock(return_value=None)
        self.isLastVisitedAgainCca = Mock(return_value=False)
        self.checkCcaPastFramesNewIDs = Mock(return_value=None)
        self.checkScellsGone = Mock(return_value=(False, None))
        self.addCcaInfoFromSingleMotherBudPairs = lambda cca_df: cca_df
        self.store_cca_df = Mock()
        for name in REAL_METHODS:
            func = getattr(G, name)
            setattr(
                self, name, MethodType(getattr(func, '__wrapped__', func), self)
            )

    def updateLostNewCurrentIDs(self):
        # As the real one: in the order of the current IDs
        posData = self.data[0]
        posData.new_IDs = [ID for ID in posData.IDs if ID not in MOTHERS]


@pytest.mark.parametrize('objects_order', ['as IDs', 'reversed'])
def test_buds_are_assigned_to_the_closest_cells_in_g1(app, objects_order):
    """The bud contours were taken in the order of the regionprops
    objects, the buds read in the order of `new_IDs`: when the objects are
    not in the order of the IDs (e.g. after a local update of the
    regionprops, which appends the new objects), the two distant buds were
    swapped between the two cells."""
    rp = acdcRegionprops(_lab({**MOTHERS, **BUDS}), precache_centroids=False)
    if objects_order == 'reversed':
        rp._rp = rp._rp[::-1]
        rp.set_attributes(update_centroid_mapper=False)
    assert rp.IDs == [1, 2, 3, 4]
    host = _Host(rp)

    notEnoughG1Cells, proceed = host.autoCca_df()

    cca_df = host.data[0].cca_df
    assert proceed and not notEnoughG1Cells
    assert cca_df.loc[[3, 4], 'relative_ID'].tolist() == [1, 2]
    assert cca_df.loc[[1, 2], 'relative_ID'].tolist() == [3, 4]
    assert (cca_df.loc[[1, 2, 3, 4], 'cell_cycle_stage'] == 'S').all()
