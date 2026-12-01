import pytest

from cellacdc.data_prep import main_window as data_prep_window

pytestmark = pytest.mark.gui


class _FakeDataPrepWin:
    def __init__(self, mainWin=None, version=None):
        self.prepDataEvents = []
        _FakeDataPrepWin.last = self

    def show(self):
        pass

    def initLoading(self):
        pass

    def loadFiles(self, exp_path, user_ch_file_paths, user_ch_name):
        pass

    def prepData(self, event):
        self.prepDataEvents.append(event)


class _FakeEventLoop:
    def __init__(self, parent=None):
        pass

    def exec_(self):
        pass


def test_select_roi_preps_2D_data_on_the_opened_window(monkeypatch):
    # Issue #1337: prepData was called on the class, without a window
    monkeypatch.setattr(data_prep_window, 'dataPrepWin', _FakeDataPrepWin)
    monkeypatch.setattr(data_prep_window, 'QEventLoop', _FakeEventLoop)

    data_prep_window.launchDataPrepSelectROI('exp', ['img.tif'], 'ch', 1)

    assert _FakeDataPrepWin.last.prepDataEvents == [None]
