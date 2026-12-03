"""Main GUI saves (`gui/main_window/saving.py`)."""
import os
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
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


def _load_position(images):
    """Load a Position as the GUI's load worker does."""
    posData = load.loadData(str(images / 'test_phase.tif'), 'phase')
    posData.getBasenameAndChNames()
    posData.buildPaths()
    posData.loadImgData()
    posData.loadOtherFiles(
        load_segm_data=True, load_acdc_df=True, load_metadata=True,
        end_filename_segm='segm'
    )
    return posData


def test_loading_records_the_acdc_output_file_stamp(tmp_path):
    """`posData.acdcDfFileStamp` is set when the table is read, also when
    loading itself rewrites the table (centroid columns), so that the GUI's
    own rewrite does not count as a change made by another program."""
    import tifffile

    images = tmp_path / 'Position_1' / 'Images'
    images.mkdir(parents=True)
    tifffile.imwrite(images / 'test_phase.tif', np.zeros((2, 8, 8), np.uint16))
    labels = np.zeros((2, 8, 8), dtype=np.uint16)
    labels[:, 2:5, 2:5] = 1
    np.savez_compressed(images / 'test_segm.npz', labels)
    csv_path = images / 'test_acdc_output.csv'
    csv_path.write_text('frame_i,Cell_ID,area\n0,1,9\n1,1,9\n')
    pd.DataFrame({
        'Description': ['SizeT', 'SizeZ', 'basename'],
        'values': ['2', '1', 'test_']
    }).to_csv(images / 'test_metadata.csv', index=False)

    posData = _load_position(images)
    assert posData.acdcDfFileStamp == load.acdc_df_file_stamp(str(csv_path))
    before = posData.acdcDfFileStamp

    posData.addYXcentroidColsIfMissing()
    assert 'y_centroid' in pd.read_csv(csv_path).columns
    assert posData.acdcDfFileStamp != before
    assert posData.acdcDfFileStamp == load.acdc_df_file_stamp(str(csv_path))

    # Without a table: a file created later by another program counts
    os.remove(csv_path)
    assert _load_position(images).acdcDfFileStamp is None
