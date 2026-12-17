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
    operators, ^ as power, sympy and numpy functions, pi and E) and refuses
    text, other names and functions numpy cannot evaluate (the per-cell
    functions of the measurement equations, e.g. MEAN)."""
    expr = core_combine_channels.parse_formula(
        'sqrt(img1) + 0.5 * img2^2 - abs(img1)', ['img1', 'img2']
    )
    assert {str(symbol) for symbol in expr.free_symbols} == {'img1', 'img2'}
    for formula in (
            '2*pi*img1', 'E*img1', 'sign(img1 - 0.5) * img2', 'atan(img1)',
            'ceiling(img1)', 'Mod(img1, 2)', 'ln(img1) + log10(img2)'):
        core_combine_channels.parse_formula(formula, ['img1', 'img2'])
    for formula in (
            'img1.real', 'img1[0]', 'img1 + "a"', 'lambda: 1', 'img1 + other',
            'MEAN(img1)', 'SQRT(img1)', 'eval(img1)', '__x + img1'):
        with pytest.raises(ValueError):
            core_combine_channels.parse_formula(formula, ['img1', '__x'])


# acosh is NaN on the [0.5, 0.9] inputs: only whether the functions run
@pytest.mark.filterwarnings('ignore::RuntimeWarning', 'ignore::UserWarning')
def test_every_formula_function_runs():
    """Every function `parse_formula` allows is evaluated by
    `combine_arrays` (sympy, or numpy for names sympy does not know)."""
    rng = np.random.default_rng(0)
    arrays = {
        key: rng.integers(0, 1000, (2, 4, 5), dtype=np.uint16)
        for key in (1, 2)
    }
    steps = {
        key: {'name': f'img{key}', 'binarize': 'No', 'min_val': 0.5,
              'max_val': 0.9}
        for key in arrays
    }
    two_args = {
        'Min', 'Max', 'min', 'max', 'Mod', 'root', 'atan2', 'arctan2', 'hypot'
    }
    for name in core_combine_channels.FORMULA_FUNCTIONS:
        args = 'img1, img2' if name in two_args else 'img1'
        if name == 'clip':
            args = 'img1, 0.3, 0.5'
        output, _ = core_combine_channels.combine_arrays(
            steps, dict(arrays), {1: False, 2: False}, f'{name}({args}) + img2',
            keep_input_data_type=False,
        )
        assert output.shape == (2, 4, 5), name


@pytest.mark.parametrize('formula, expected', [
    ('log2(img1)', np.log2), ('exp2(img1)', np.exp2),
    ('square(img1)', np.square), ('hypot(img1, img1)', lambda x: np.hypot(x, x)),
    ('clip(img1, 0.3, 0.5)', lambda x: np.clip(x, 0.3, 0.5)),
])
def test_numpy_functions_of_old_formulas_still_run(formula, expected):
    """numpy functions that formulas used before the allowlist (unknown to
    sympy, evaluated by numpy) are still allowed and give numpy's values."""
    image = np.array([[0.25, 0.4, 0.75]])
    steps = {1: {'name': 'img1', 'binarize': 'No', 'min_val': 0, 'max_val': 1}}
    combine = core_combine_channels.combine_arrays
    # The output is rescaled to (0, 1): compare with the rescaled values
    output, _ = combine(
        steps, {1: image}, {1: False}, formula, keep_input_data_type=False
    )
    assert np.allclose(output, skimage.exposure.rescale_intensity(
        expected(image), out_range=(0, 1)
    ))


def test_subtracting_segmentations_sets_negatives_to_zero():
    """A segmentation result below 0 is 0, not wrapped to huge IDs."""
    s1 = np.array([[1, 0, 0, 0]], np.uint32)
    s2 = np.array([[0, 2, 0, 0]], np.uint32)
    steps = {
        key: {'name': f's{key}', 'binarize': 'No', 'min_val': 0, 'max_val': 1}
        for key in (1, 2)
    }
    output, _ = core_combine_channels.combine_arrays(
        steps, {1: s1, 2: s2}, {1: True, 2: True}, 's1 - s2',
        keep_input_data_type=False, output_as_segm=True,
    )
    assert output.dtype == np.uint32
    assert np.array_equal(output, [[1, 0, 0, 0]])


@pytest.mark.parametrize('dtype', [np.uint32, np.int16])
def test_keep_input_data_type_scales_to_other_integer_types(dtype):
    """The [0, 1] output is scaled to the range of integer types that
    `convert_to_dtype` does not handle, not truncated to 0 and 1."""
    segm = np.zeros((1, 6, 7), dtype)
    segm[0, 1:3, 1:3] = 1
    segm[0, 4:6, 4:7] = 2
    steps = {
        key: {'name': f'img{key}', 'binarize': 'No', 'min_val': 0,
              'max_val': 1}
        for key in (1, 2)
    }
    output, txt = core_combine_channels.combine_arrays(
        steps, {1: segm, 2: segm}, {1: True, 2: True}, 'img1 + img2',
        keep_input_data_type=True,
    )
    expected = np.round(
        skimage.exposure.rescale_intensity(2.0 * segm, out_range=(0, 1))
        * np.iinfo(dtype).max
    ).astype(dtype)
    assert output.dtype == dtype and np.array_equal(output, expected)
    assert f'Converted output image to {np.dtype(dtype)}' in txt


