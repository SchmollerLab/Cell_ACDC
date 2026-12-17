"""The mother-bud line split of `cellacdc/scripts/split_segm_mask_yeast.py`
(`split_segm_masks_mother_bud_line`)."""
import numpy as np
import pandas as pd
import pytest

from cellacdc.scripts import split_segm_mask_yeast

pytestmark = pytest.mark.core


def test_mother_bud_line_split_is_perpendicular_to_the_mother_bud_axis():
    yy, xx = np.ogrid[:40, :40]
    cells = np.zeros((1, 40, 40), dtype=np.uint16)
    cells[0][(yy - 14)**2 + (xx - 18)**2 <= 7**2] = 1
    cells[0][(yy - 24)**2 + (xx - 28)**2 <= 3**2] = 2
    acdc_df = pd.DataFrame({
        'frame_i': [0, 0],
        'Cell_ID': [1, 2],
        'cell_cycle_stage': ['S', 'S'],
        'relationship': ['mother', 'bud'],
        'relative_ID': [2, 1],
    })

    close, away = split_segm_mask_yeast.split_segm_masks_mother_bud_line(
        cells, cells[:, np.newaxis], acdc_df
    )

    # The mother-bud axis has slope 1, so the line through the mother's
    # centroid perpendicular to it has slope -1
    side = np.broadcast_to((xx - 18) + (yy - 14), (40, 40))
    assert (side[close[0, 0] == 1] >= 0).all()
    assert (side[away[0, 0] == 1] <= 0).all()
    assert (close[0, 0] == 1).sum() + (away[0, 0] == 1).sum() == (
        (cells[0] == 1).sum()
    )
