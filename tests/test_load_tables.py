"""Loading the tables of a Position: the acdc_output table
(`load._load_acdc_df_file`, also used for the recovery snapshots) and
segmInfo.csv (`loadData.loadOtherFiles(loadSegmInfo=True)`); writing
metadata.csv and the tracked lost centroids when the file is open in
another program."""
import os
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
import pytest
import skimage.io

from cellacdc import cca_functions
from cellacdc import load
from cellacdc.shared.widgets import message_box as widgets_message_box

pytestmark = pytest.mark.core

CCA_HEADER = (
    'frame_i,Cell_ID,cell_cycle_stage,generation_num,relative_ID,'
    'relationship,emerg_frame_i,division_frame_i,is_history_known'
)
# Mother 1 and bud 2 in frame 0, divided in frame 1
CCA_ROWS = [
    '0,1,S,1,2,mother,-1,-1,1',
    '0,2,S,0,1,bud,0,-1,1',
    '1,1,G1,2,2,mother,-1,1,1',
    '1,2,G1,1,1,mother,0,1,1',
]


def _load_cca_table(tmp_path, rows, with_will_divide):
    csv = CCA_HEADER + (',will_divide' if with_will_divide else '') + '\n'
    for row in rows:
        csv += row + (',0' if with_will_divide else '') + '\n'
    csv_path = tmp_path / 'acdc_output.csv'
    csv_path.write_text(csv)
    return load._load_acdc_df_file(str(csv_path))


@pytest.mark.parametrize('with_will_divide', [False, True])
def test_will_divide_of_mother_and_bud(tmp_path, with_will_divide):
    acdc_df = _load_cca_table(tmp_path, CCA_ROWS, with_will_divide)
    assert acdc_df['will_divide'].tolist() == [1, 1, 0, 0]


@pytest.mark.parametrize('with_will_divide', [False, True])
@pytest.mark.parametrize('mother_row', ['missing', 'not annotated'])
def test_table_with_bud_without_mother_row_loads(
        tmp_path, with_will_divide, mother_row
    ):
    rows = CCA_ROWS[1:]
    if mother_row == 'not annotated':
        rows = ['0,1,,,,,,,'] + rows
    with pytest.warns(UserWarning, match='mother ID 1 of bud ID 2'):
        acdc_df = _load_cca_table(tmp_path, rows, with_will_divide)
    # The bud still divides
    assert acdc_df.at[(0, 2), 'will_divide'] == 1


def test_will_divide_skips_only_the_mother_without_row():
    cca_df = pd.DataFrame({
        'frame_i': [0, 1, 1],
        'Cell_ID': [2, 1, 2],
        'generation_num': [0, 2, 1],
        'relative_ID': [1, 2, 1],
        'relationship': ['bud', 'mother', 'mother'],
    })
    with pytest.warns(UserWarning):
        IDs = cca_functions.get_IDs_gen_num_will_divide(cca_df)
    assert IDs == [(2, 0)]


def test_segm_info_keeps_rows_with_empty_cells(tmp_path):
    images_path = tmp_path / 'Position_1' / 'Images'
    images_path.mkdir(parents=True)
    for channel in ('GFP', 'phase'):
        skimage.io.imsave(
            images_path / f'exp_s01_{channel}.tif',
            np.zeros((3, 4, 4), dtype=np.uint16), check_contrast=False
        )
    segm_info_path = images_path / 'exp_s01_segmInfo.csv'
    # `is_from_dataPrep` written for the GFP channel only; the last row is
    # broken (no frame_i)
    segm_info_path.write_text(
        'filename,frame_i,z_slice_used_dataPrep,which_z_proj,is_from_dataPrep\n'
        'exp_s01_GFP,0,2,single z-slice,1\n'
        'exp_s01_phase,0,0,single z-slice,\n'
        'exp_s01_phase,,1,single z-slice,\n'
    )
    posData = load.loadData(str(images_path / 'exp_s01_GFP.tif'), 'GFP')
    posData.getBasenameAndChNames()
    posData.loadOtherFiles(load_segm_data=False, loadSegmInfo=True)

    z_slices = posData.segmInfo_df['z_slice_used_dataPrep']
    assert z_slices.to_dict() == {('exp_s01_GFP', 0): 2, ('exp_s01_phase', 0): 0}
    assert len(pd.read_csv(segm_info_path)) == 2


def test_segm_info_reader_repairs_old_tables_without_writing(tmp_path):
    """`load.read_segm_info_csv` (also for files browsed in the workflow
    GUI) reads the unnamed index columns of old versions and drops
    duplicated rows, but never rewrites the file."""
    csv_path = tmp_path / 'segmInfo.csv'
    text = (
        ',,z_slice_used_dataPrep\n'
        'exp_s01_phase,1,4\n'
        'exp_s01_phase,0,3\n'
        'exp_s01_phase,0,2\n'
    )
    csv_path.write_text(text)
    df = load.read_segm_info_csv(csv_path)
    assert df['z_slice_used_dataPrep'].to_dict() == {
        ('exp_s01_phase', 0): 3, ('exp_s01_phase', 1): 4
    }
    assert csv_path.read_text() == text


def test_dataprep_roi_reader(tmp_path):
    """`load.read_dataprep_roi_coords_csv`: ROI 0 for tables without
    roi_id, None without description/value columns."""
    csv_path = tmp_path / 'dataPrepROIs_coords.csv'
    pd.DataFrame({
        'description': ['x_left', 'cropped'], 'value': [2, 0]
    }).to_csv(csv_path, index=False)
    df = load.read_dataprep_roi_coords_csv(csv_path)
    assert df['value'].to_dict() == {(0, 'x_left'): 2, (0, 'cropped'): 0}
    pd.DataFrame({'x_left': [2]}).to_csv(csv_path, index=False)
    assert load.read_dataprep_roi_coords_csv(csv_path) is None


def test_cell_ids_of_the_table_are_never_evaluated(tmp_path):
    marker = tmp_path / 'marker'
    payload = f"@os.makedirs('{marker.as_posix()}')"
    rows = [f'0,{payload},S,0,1,bud,0,-1,1']
    try:
        _load_cca_table(tmp_path, rows, with_will_divide=True)
    except Exception:
        pass  # an error for the text ID is fine
    assert not marker.exists()


def test_files_open_elsewhere_raise_without_a_window(tmp_path, monkeypatch):
    """Without a parent window (worker threads, `acdc -p`, the workflow
    GUI's runs) a PermissionError is raised instead of creating a message
    box; with one, the box gets the window as parent."""
    msg = mock.Mock(cancel=False)
    monkeypatch.setattr(widgets_message_box, 'myMessageBox', lambda *args, **kwargs: msg)
    metadata_df = mock.Mock()
    metadata_df.to_csv.side_effect = PermissionError('open in Excel')
    posData = SimpleNamespace(
        parent=None, metadata_df=metadata_df,
        metadata_csv_path=str(tmp_path / 'metadata.csv'),
        tracked_lost_centroids=None,
        tracked_lost_centroids_json_path=str(tmp_path / 'missing' / 'x.json'),
    )
    with pytest.raises(PermissionError):
        load.loadData.metadataToCsv(posData)
    monkeypatch.setattr(
        load, 'open', mock.Mock(side_effect=PermissionError('open')),
        raising=False
    )
    with pytest.raises(PermissionError):
        load.loadData.saveTrackedLostCentroids(posData, {0: [[1.0, 2.0]]})
    msg.warning.assert_not_called()

    window = object()
    posData.parent = window
    metadata_df.to_csv.side_effect = [PermissionError('open in Excel'), None]
    load.loadData.metadataToCsv(posData)
    assert msg.warning.call_args.args[0] is window


def test_tracked_lost_centroids_path_keeps_the_folders(tmp_path):
    """Only the file name changes: folders may contain "segm"."""
    images_path = os.path.join(str(tmp_path), 'segm_data', 'Images')
    posData = SimpleNamespace(
        segm_npz_path=os.path.join(images_path, 'exp_s01_segm_out.npz')
    )
    load.loadData.trackedLostCentroidsPath(posData)
    assert posData.tracked_lost_centroids_json_path == os.path.join(
        images_path, 'exp_s01_tracked_lost_centroids_out.json'
    )
