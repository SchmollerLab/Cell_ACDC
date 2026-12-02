"""Saves must never destroy the previous file before the new one is
written (issue #1350, items 4, 5 and 12)."""
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from cellacdc import cli, io, load

pytestmark = pytest.mark.core


def _write_partial_and_fail(path, *args, **kwargs):
    # Simulates a full disk while compressing
    with open(path, 'wb') as file:
        file.write(b'PK partial')
    raise OSError(28, 'No space left on device')


def test_failed_mask_save_keeps_the_old_file(tmp_path, monkeypatch):
    npz_path = str(tmp_path / 'exp_segm.npz')
    np.savez_compressed(npz_path, np.ones((3, 3)))
    monkeypatch.setattr(io.np, 'savez_compressed', _write_partial_and_fail)

    with pytest.raises(OSError):
        io.savez_compressed(npz_path, np.zeros((3, 3)))

    assert os.listdir(tmp_path) == ['exp_segm.npz']
    with np.load(npz_path) as npz:
        assert npz['arr_0'].sum() == 9


def test_mask_save_falls_back_to_overwriting_a_locked_file(
        tmp_path, monkeypatch
    ):
    npz_path = str(tmp_path / 'exp_segm.npz')
    np.savez_compressed(npz_path, np.ones((3, 3)))

    def locked(src, dst):
        # Windows: the file is open in another app
        raise PermissionError(13, 'Permission denied')

    monkeypatch.setattr(io.os, 'replace', locked)
    io.savez_compressed(npz_path, np.zeros((3, 3)))

    assert os.listdir(tmp_path) == ['exp_segm.npz']
    with np.load(npz_path) as npz:
        assert npz['arr_0'].sum() == 0


def _acdc_df(value):
    return pd.DataFrame(
        {'frame_i': [0], 'Cell_ID': [1], 'cell_area_pxl': [value]}
    ).set_index(['frame_i', 'Cell_ID'])


@pytest.fixture
def csv_path(tmp_path, monkeypatch):
    # Without channel files `get_basename` would open a dialog
    monkeypatch.setattr(load, 'get_basename', lambda images_path: 'exp_')
    csv_path = str(tmp_path / 'exp_acdc_output.csv')
    load.save_acdc_df_file(_acdc_df(1), csv_path)
    return csv_path


def test_table_save_error_reaches_the_caller(csv_path, monkeypatch):
    def locked(src, dst):
        # Windows: the table is open in Excel
        raise PermissionError(13, 'Permission denied')

    real_replace = os.replace
    monkeypatch.setattr(load.os, 'replace', locked)
    with pytest.raises(PermissionError):
        load.save_acdc_df_file(_acdc_df(2), csv_path)

    assert os.listdir(os.path.dirname(csv_path)) == ['exp_acdc_output.csv']
    assert pd.read_csv(csv_path)['cell_area_pxl'].tolist() == [1]

    monkeypatch.setattr(load.os, 'replace', real_replace)
    load.save_acdc_df_file(_acdc_df(2), csv_path)
    assert pd.read_csv(csv_path)['cell_area_pxl'].tolist() == [2]


def test_headless_measurements_save_error_is_raised(tmp_path, monkeypatch):
    def locked(*args, **kwargs):
        raise PermissionError(13, 'Permission denied')

    monkeypatch.setattr(cli.load, 'save_acdc_df_file', locked)
    monkeypatch.setattr(cli.load, 'store_copy_acdc_df', lambda *a, **k: None)
    kernel = object.__new__(cli.ComputeMeasurementsKernel)
    posData = SimpleNamespace(
        acdc_output_csv_path=str(tmp_path / 'exp_acdc_output.csv')
    )
    with pytest.raises(PermissionError):
        kernel._save_acdc_df(_acdc_df(1), posData, [])
