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
REAL_METHODS = ('autoCca_df', 'isLastVisitedAgainCca')
SHAPE = (40, 60)
# Two cells in G1 far apart, each with its bud next to it
MOTHERS = {2: np.s_[5:15, 5:15], 4: np.s_[25:35, 45:55]}
BUDS = {13: np.s_[8:12, 16:20], 17: np.s_[28:32, 40:44]}
# A cell that entered the field of view (G1, unknown history)
ENTERED = {5: np.s_[30:36, 2:8]}


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def _lab(boxes):
    lab = np.zeros(SHAPE, np.uint32)
    for ID, box in boxes.items():
        lab[box] = ID
    return lab


def _cca_rows(rows):
    """rows: {ID: {column: value}} on top of a cell in G1"""
    records = []
    for ID, values in rows.items():
        row = {
            **base_cca_dict, 'generation_num': 1, 'is_history_known': True,
            'is_cell_dead': False, **values, 'Cell_ID': ID,
        }
        records.append(row)
    return pd.DataFrame(records).set_index('Cell_ID')


class _Host:
    """Frame 1 shown in Cell cycle analysis mode: frame 0 has the mothers
    in G1, frame 1 adds the other cells. Frame 1 is the last annotated one,
    unless `next_df` (the table of frame 2) is given."""

    def __init__(
            self, boxes, curr_df=None, new_IDs_reversed=False, next_df=None,
            mothers=MOTHERS
        ):
        self.mothers = mothers
        rp = acdcRegionprops(_lab(boxes), precache_centroids=False)
        posData = SimpleNamespace(
            frame_i=1, SizeT=2, rp=rp, IDs=rp.IDs, cca_df=None,
            allData_li=[
                {'acdc_df': _cca_rows({ID: {} for ID in mothers})},
                {'acdc_df': curr_df, 'labels': rp.lab},
            ],
        )
        if curr_df is not None:
            # As `get_cca_df`: the rows with values
            posData.cca_df = curr_df[cca_df_colnames].dropna()
        if next_df is not None:
            posData.SizeT = 3
            posData.allData_li.append({'acdc_df': next_df})
        self.data = [posData]
        self.pos_i = 0
        self.newIDsReversed = new_IDs_reversed
        self.cca_df_colnames = cca_df_colnames
        self.logger = Mock()
        self.modeComboBox = SimpleNamespace(
            currentText=lambda: 'Cell cycle analysis'
        )
        self.getSingleMotherBudPairCca_df = Mock(return_value=None)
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
        # As the real one, in the order of the current IDs (or reversed)
        posData = self.data[0]
        new_IDs = [ID for ID in posData.IDs if ID not in self.mothers]
        if self.newIDsReversed:
            new_IDs = new_IDs[::-1]
        posData.new_IDs = new_IDs


@pytest.mark.parametrize('new_IDs_reversed', [False, True])
def test_buds_are_assigned_to_the_closest_cells_in_g1(app, new_IDs_reversed):
    """The bud contours were taken in the order of the regionprops
    objects, the buds read in the order of `new_IDs` (`rp.IDs`, which was
    in set order: [17, 2, 4, 13] here): the two distant buds were swapped
    between the two cells."""
    host = _Host({**MOTHERS, **BUDS}, new_IDs_reversed=new_IDs_reversed)

    notEnoughG1Cells, proceed = host.autoCca_df()

    cca_df = host.data[0].cca_df
    assert proceed and not notEnoughG1Cells
    assert cca_df.loc[[13, 17], 'relative_ID'].tolist() == [2, 4]
    assert cca_df.loc[[2, 4], 'relative_ID'].tolist() == [13, 17]
    assert (cca_df.loc[[2, 4, 13, 17], 'cell_cycle_stage'] == 'S').all()


def test_last_frame_again_keeps_a_cell_with_unknown_history(app):
    """Visiting the last annotated frame again assigns the buds again, but
    a new cell with unknown history (G1) was made a bud of itself."""
    bud = {'cell_cycle_stage': 'S', 'generation_num': 0}
    curr_df = _cca_rows({
        2: {'cell_cycle_stage': 'S', 'relative_ID': 17},  # swapped before
        4: {'cell_cycle_stage': 'S', 'relative_ID': 13},
        13: {**bud, 'relative_ID': 4, 'relationship': 'bud'},
        17: {**bud, 'relative_ID': 2, 'relationship': 'bud'},
        5: {'is_history_known': False, 'generation_num': 2},
    })
    host = _Host({**MOTHERS, **BUDS, **ENTERED}, curr_df=curr_df)

    notEnoughG1Cells, proceed = host.autoCca_df()

    cca_df = host.data[0].cca_df
    assert proceed and not notEnoughG1Cells
    assert cca_df.loc[[13, 17], 'relative_ID'].tolist() == [2, 4]
    assert cca_df.at[5, 'relative_ID'] == -1
    assert cca_df.at[5, 'cell_cycle_stage'] == 'G1'
    assert not cca_df.at[5, 'is_history_known']


def test_new_bud_without_annotation_values_is_assigned(app):
    """A frame visited again (not the last annotated one) with rows
    without values (e.g. left by the single mother-bud pair tool): its new
    bud stayed unannotated, and the next new frame raised KeyError."""
    no_values = {col: np.nan for col in cca_df_colnames}
    curr_df = _cca_rows({2: {}, 4: no_values, 13: no_values})
    next_df = _cca_rows({2: {}, 4: {}})
    host = _Host({**MOTHERS, 13: BUDS[13]}, curr_df=curr_df, next_df=next_df)

    notEnoughG1Cells, proceed = host.autoCca_df()

    cca_df = host.data[0].cca_df
    assert proceed and not notEnoughG1Cells
    assert cca_df.at[13, 'relative_ID'] == 2
    assert cca_df.at[2, 'cell_cycle_stage'] == 'S'
    assert cca_df.at[4, 'cell_cycle_stage'] == 'G1'


@pytest.mark.parametrize('new_IDs_reversed', [False, True])
def test_buds_are_assigned_by_contour_not_centroid_distance(
        app, new_IDs_reversed
    ):
    """Bud 13 touches the large cell 2 (2 pixels between the contours),
    while the centroid of the small cell 4 is nearer to it. The cells in G1
    are in set order, [9, 2, 4]: the nearest cells are not first."""
    mothers = {
        2: np.s_[5:35, 5:25], 4: np.s_[14:18, 34:38], 9: np.s_[28:34, 48:54]
    }
    buds = {13: np.s_[14:18, 26:30], 17: np.s_[36:39, 48:54]}
    host = _Host(
        {**mothers, **buds}, new_IDs_reversed=new_IDs_reversed,
        mothers=mothers
    )

    notEnoughG1Cells, proceed = host.autoCca_df()

    cca_df = host.data[0].cca_df
    assert proceed and not notEnoughG1Cells
    assert cca_df.loc[[13, 17], 'relative_ID'].tolist() == [2, 9]
    assert cca_df.at[4, 'cell_cycle_stage'] == 'G1'
