"""Saves must never destroy the previous file before the new one is
written (issue #1350, items 4, 5 and 12)."""
import os

import numpy as np
import pytest

from cellacdc import io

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
