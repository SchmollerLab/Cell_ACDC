"""Main GUI saves (`gui/main_window/saving.py`)."""
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from cellacdc import load
from cellacdc.gui.main_window import saving as gui_main_saving
from cellacdc.shared.widgets import message_box as widgets_message_box

pytestmark = pytest.mark.gui


def test_save_asks_before_overwriting_a_table_changed_on_disk(
        tmp_path, monkeypatch
    ):
    """A main GUI save writes the table the GUI loaded: it must not
    silently undo what another program (e.g., the measurements viewer)
    saved meanwhile (#1350, item 10)."""
    csv_path = tmp_path / 'exp_acdc_output.csv'
    csv_path.write_text('frame_i,Cell_ID\n0,1\n')
    posData = SimpleNamespace(
        pos_foldername='Position_1', acdc_output_csv_path=str(csv_path),
        acdcDfFileStamp=load.acdc_df_file_stamp(str(csv_path))
    )
    host = SimpleNamespace(data=[posData], posToSave=None, logger=MagicMock())
    asked = []
    answers = []

    class FakeMessageBox:
        def __init__(self, *args, **kwargs):
            self.cancel = False

        def warning(self, parent, title, txt, **kwargs):
            asked.append(kwargs['buttonsTexts'])
            self.cancel = answers.pop(0)

    monkeypatch.setattr(widgets_message_box, 'myMessageBox', FakeMessageBox)
    warn = gui_main_saving.SaveDataGuiElements.warnAcdcDfChangedOnDisk

    assert not warn(host)
    assert asked == []

    # The viewer saves time points
    csv_path.write_text('frame_i,Cell_ID,timepoint_G1\n0,1,True\n')
    answers[:] = [True, False]
    assert warn(host)
    assert not warn(host)
    assert asked == [('Cancel', 'Overwrite')] * 2

    # Only the Positions to save are checked
    host.posToSave = {'Position_2'}
    assert not warn(host)
    assert len(asked) == 2
