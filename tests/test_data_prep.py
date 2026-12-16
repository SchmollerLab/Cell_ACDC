from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from cellacdc.data_prep import main_window as data_prep_window
from cellacdc.myutils import filesystem

pytestmark = pytest.mark.gui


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
