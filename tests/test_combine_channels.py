"""Combine channels (`core/combine_channels.py`): the Combine channels
utility's combination of the files of a Position and the check of the
formulas (`parse_formula`)."""
import numpy as np
import pytest
import skimage
import skimage.exposure
import skimage.io

from cellacdc import load
from cellacdc.core import combine_channels as core_combine_channels

pytestmark = pytest.mark.core


def test_combine_channel_files_keeps_the_input_data_type(tmp_path):
    """An image masked by a binarized segmentation (recognised by its file
    name), back to the image's uint16."""
    rng = np.random.default_rng(0)
    gfp = rng.integers(0, 1000, (3, 8, 9), dtype=np.uint16)
    segm = np.zeros((3, 8, 9), np.uint32)
    segm[:, 2:5, 3:7] = 4
    skimage.io.imsave(
        str(tmp_path / 'exp_s01_GFP.tif'), gfp, check_contrast=False
    )
    np.savez_compressed(str(tmp_path / 'exp_s01_segm.npz'), segm)
    inputs_info = {
        1: {'name': 'img1', 'channel': 'GFP', 'binarize': 'No',
            'min_val': 0, 'max_val': 1},
        2: {'name': 'img2', 'channel': 'segm', 'binarize': 'binarize',
            'min_val': 0, 'max_val': 1},
    }
    out_path = str(tmp_path / 'exp_s01_combined.tif')
    logs = []
    core_combine_channels.combine_channels_multithread(
        inputs_info, 'img1 * img2', [str(tmp_path)], True,
        save_filepaths=[out_path], n_threads=1, logger_func=logs.append,
    )
    out = load.load_image_file(out_path)
    expected = skimage.img_as_uint(skimage.exposure.rescale_intensity(
        gfp / 65535 * (segm > 0), out_range=(0, 1)
    ))
    assert out.dtype == np.uint16 and np.array_equal(out, expected)
    assert any('Converted output image to uint16' in log for log in logs)


def test_formula_parsing():
    """`parse_formula` keeps the syntax of the combine dialogs (numbers,
    operators, ^ as power, functions) and refuses text and other names."""
    expr = core_combine_channels.parse_formula(
        'sqrt(img1) + 0.5 * img2^2 - abs(img1)', ['img1', 'img2']
    )
    assert {str(symbol) for symbol in expr.free_symbols} == {'img1', 'img2'}
    for formula in ('img1.real', 'img1[0]', 'img1 + "a"', 'lambda: 1', 'E'):
        with pytest.raises(ValueError):
            core_combine_channels.parse_formula(formula, ['img1'])


