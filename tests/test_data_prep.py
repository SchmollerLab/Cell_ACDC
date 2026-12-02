from unittest.mock import Mock

import pytest

from cellacdc.data_prep import main_window as data_prep_window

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
