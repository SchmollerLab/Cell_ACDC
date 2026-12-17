"""Execution of every card type, mode and choice of the workflow GUI
(`cellacdc.workflow_gui.execution`, spec: package docstring) that the other
`test_workflow_*.py` files leave out: each pre-processing step, the
binarize modes of Combine channels, the crop and z-stack modes not run
elsewhere, the thresholding modes, model backends, every post-processing
filter, every tracker (bundled ones for real, the others with fake modules
of their packages: the workflow's generic tracker path) and the
measurement families. Results are compared with the core functions or
numpy/scikit-image called directly."""
import configparser
import dataclasses
import functools
import json
import os
import sys
import types
from unittest import mock

import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.special
import skimage.exposure
import skimage.filters
import skimage.measure
import skimage.morphology
import tifffile

from cellacdc import _types, cli, config, measurements, preprocess
from cellacdc.core import segmentation as core_segmentation
from cellacdc.myutils import (
    downloads, installs, model_installs, segm_models, torch_utils,
)
from cellacdc.workflow_gui.execution import data as execution_data
from cellacdc.workflow_gui.execution import engine as execution_engine
from cellacdc.workflow_gui.execution import images as image_runners
from cellacdc.workflow_gui.execution import inputs as input_runners
from cellacdc.workflow_gui.execution import preview as preview_runners
from cellacdc.workflow_gui.execution import saving as saving_runners
from cellacdc.workflow_gui.execution import segmentation as segmentation_runners
from tests.test_workflow_execution import (
    BASENAME, POSITION, _CaptureRunner, _FakeModel, _fake_model_ini,
    _load_segm, _run_image_runner, _squares_video, _untracked_video,
    combine_content, crop_content, run_workflow, write_position,
    write_workflow, zstack_content,
)

pytestmark = pytest.mark.core

WorkflowError = execution_data.WorkflowError
CROP = {'y_top': 1, 'x_left': 2, 'SizeY': 20, 'SizeX': 30}


def _card(card_key, content, inputs=(0,), choice=None, card_id='3'):
    return execution_engine.CardSpec(
        card_id, card_key, 'Card', content, choice,
        {port: (str(port), 0) for port in inputs},
    )


def _context(logs=None, **kwargs):
    logs = [] if logs is None else logs
    return execution_engine.RunContext(logger_func=logs.append, **kwargs)


def _image_input(card_key, selection):
    return (card_key, {'selected_value': selection, 'metadata_state': {}})


# ---------------------------------------------------------------------------
# Input cards (inputs.py)
# ---------------------------------------------------------------------------

def test_input_image_of_a_symlink_ini(tmp_path):
    """A channel of a symlink.ini (the data structure's links to the
    source files) is read from its source file and named like
    `loadData` names it (`<file>;;<channel>`, the rows of segmInfo.csv);
    the cached previews depend on the source file too."""
    exp_path = str(tmp_path / 'exp')
    images_path = write_position(exp_path)
    source = np.arange(2 * 12 * 14, dtype=np.uint16).reshape(2, 12, 14)
    source_path = str(tmp_path / 'source.tif')
    tifffile.imwrite(source_path, source)
    cp = configparser.ConfigParser()
    cp['channel_name.GFP'] = {
        'source_filepath': source_path, 'use_bioio': 'False'
    }
    symlink_path = os.path.join(images_path, f'{BASENAME}symlink.ini')
    with open(symlink_path, 'w') as file:
        cp.write(file)
    save_dir = write_workflow(
        str(tmp_path / 'workflow'),
        {0: _image_input('input_image', 'GFP'), 1: ('capture', {})},
        [((0, 0), (1, 0))], {exp_path: ['Position_1']},
    )
    capture = _CaptureRunner()
    run_workflow(save_dir, capture=capture)
    [data] = capture.captured
    assert np.array_equal(data.data[:, 0], source)
    assert data.filename == f'{BASENAME}symlink;;GFP'
    card = _card('input_image', {'selected_value': 'GFP'}, inputs=())
    position = execution_data.Position(images_path)
    assert input_runners.InputImageRunner().file_dependencies(
        card, position
    ) == [symlink_path, source_path]


def test_signatures_record_a_source_folder_by_its_stat(tmp_path):
    """A symlink.ini source may be a folder (OME-Zarr `.zarr`, `.dir`):
    signatures record its mtime and size, never read it as a file."""
    folder = tmp_path / 'raw.zarr'
    folder.mkdir()
    stats = os.stat(folder)
    assert execution_data.file_stat(str(folder)) == (
        str(folder), stats.st_mtime_ns, stats.st_size
    )


def _write_array(path, arr):
    ext = os.path.splitext(path)[1]
    if ext == '.npz':
        np.savez_compressed(path, arr)
    elif ext == '.npy':
        np.save(path, arr)
    elif ext == '.tif':
        tifffile.imwrite(path, arr)
    else:
        with h5py.File(path, 'w') as h5f:
            h5f.create_dataset('data', data=arr)


@pytest.mark.parametrize('ext', ['.npz', '.npy', '.tif', '.h5'])
def test_input_cards_browsed_file_formats(tmp_path, ext):
    """A browsed image or segmentation file of every format is read whole
    (the segmentation's shape from the header: `file_shape`, `Meta`
    without computing); a browsed segmentation has no table."""
    exp_path = str(tmp_path / 'exp')
    images_path = write_position(exp_path, SizeT=3)
    segm = _untracked_video()
    image = segm.astype(np.uint16) * 7 + 3
    segm_path = str(tmp_path / f'segm{ext}')
    image_path = str(tmp_path / f'image{ext}')
    _write_array(segm_path, segm)
    _write_array(image_path, image)
    assert execution_data.file_shape(segm_path) == (3, 12, 14)
    save_dir = write_workflow(
        str(tmp_path / 'workflow'),
        {
            0: _image_input('input_segmentation', segm_path),
            1: _image_input('input_image', image_path), 2: ('capture', {}),
            3: ('capture', {}),
        },
        [((0, 0), (2, 0)), ((1, 0), (3, 0))], {exp_path: ['Position_1']},
    )
    card = _card('input_segmentation', {'selected_value': segm_path}, inputs=())
    runner = input_runners.InputSegmRunner()
    position = execution_data.Position(images_path)
    meta = runner.output_meta(card, {}, position)[0]
    assert (meta.kind, meta.SizeT, meta.SizeZ, meta.table) == ('segm', 3, 1, False)
    assert runner.file_dependencies(card, position) == [segm_path]
    capture = _CaptureRunner()
    run_workflow(save_dir, capture=capture)
    segm_data, image_data = capture.captured
    assert segm_data.data.dtype == np.uint32 and segm_data.table is None
    assert np.array_equal(segm_data.data[:, 0], segm)
    assert image_data.data.dtype == np.uint16
    assert np.array_equal(image_data.data[:, 0], image)


def test_input_image_reads_the_aligned_file_of_the_data_prep(tmp_path):
    """The aligned .npz of the data prep is the channel, not the .tif."""
    exp_path = str(tmp_path / 'exp')
    images_path = write_position(exp_path)
    aligned = np.full((2, 12, 14), 5, np.uint16)
    np.savez_compressed(
        os.path.join(images_path, f'{BASENAME}phase_aligned.npz'), aligned
    )
    save_dir = write_workflow(
        str(tmp_path / 'workflow'),
        {0: _image_input('input_image', 'phase'), 1: ('capture', {})},
        [((0, 0), (1, 0))], {exp_path: ['Position_1']},
    )
    capture = _CaptureRunner()
    run_workflow(save_dir, capture=capture)
    [data] = capture.captured
    assert np.array_equal(data.data[:, 0], aligned)
    assert data.filename == f'{BASENAME}phase_aligned'


def test_input_segmentation_npy_of_the_position_after_the_npz(tmp_path):
    """The Position's `_segm.npy` (older versions) is read when it has no
    .npz of that name; next to a .npz it is stale and the .npz is read."""
    exp_path = str(tmp_path / 'exp')
    images_path = write_position(exp_path, segms={})
    segm = np.zeros((2, 12, 14), np.uint32)
    segm[:, 3:6, 3:6] = 4
    np.save(os.path.join(images_path, f'{BASENAME}segm.npy'), segm)
    save_dir = write_workflow(
        str(tmp_path / 'workflow'),
        {0: _image_input('input_segmentation', 'segm'), 1: ('capture', {})},
        [((0, 0), (1, 0))], {exp_path: ['Position_1']},
    )
    capture = _CaptureRunner()
    run_workflow(save_dir, capture=capture)
    assert np.array_equal(capture.captured[0].data[:, 0], segm)

    npz = segm * 2
    np.savez_compressed(os.path.join(images_path, f'{BASENAME}segm.npz'), npz)
    capture = _CaptureRunner()
    run_workflow(save_dir, capture=capture)
    assert np.array_equal(capture.captured[0].data[:, 0], npz)


def test_input_cards_without_selection_or_file(tmp_path):
    exp_path = str(tmp_path / 'exp')
    images_path = write_position(exp_path)
    position = execution_data.Position(images_path)
    context = _context()
    with pytest.raises(WorkflowError, match='Nothing is selected in card 3'):
        input_runners.InputImageRunner().run(
            _card('input_image', {'selected_value': ''}, inputs=()), {},
            position, context
        )
    card = _card('input_image', {'selected_value': 'GFP'}, inputs=())
    assert input_runners.InputImageRunner().file_dependencies(card, position) == []
    card = _card('input_segmentation', {'selected_value': 'segm_other'}, inputs=())
    with pytest.raises(WorkflowError, match='"segm_other" of card 3 .* missing'):
        input_runners.InputSegmRunner().run(card, {}, position, context)
    with pytest.raises(WorkflowError, match='"segm_other" of card 3 .* missing'):
        input_runners.InputSegmRunner().output_meta(card, {}, position)


# ---------------------------------------------------------------------------
# Combine channels (images.py)
# ---------------------------------------------------------------------------

def _rescaled(arr, out_range):
    """`arr` linearly mapped from its own min-max to `out_range`."""
    arr = arr.astype(float)
    low, high = out_range
    return low + (arr - arr.min()) / (arr.max() - arr.min()) * (high - low)


def test_combine_channels_binarize_modes_and_data_type(tmp_path):
    """'No' (normalized to its range over the whole Position), 'binarize'
    and 'inverse binarize' steps, combined by the formula; the image result
    is rescaled to [0, 1] and, with "Keep input data type", converted to
    the type of the first image (logged)."""
    rng = np.random.default_rng(3)
    phase = rng.integers(1, 1000, (2, 1, 12, 14)).astype(np.uint16)
    segm = np.zeros((2, 1, 12, 14), np.uint32)
    segm[:, :, 2:5, 2:5] = 1
    segm[:, :, 7:10, 8:12] = 2
    inputs = {
        0: execution_data.WorkflowData('img', phase),
        1: execution_data.WorkflowData('segm', segm),
        2: execution_data.WorkflowData('segm', segm),
    }
    steps = [
        ('a', 'No', 0, 2), ('b', 'binarize', 0, 1),
        ('c', 'inverse binarize', 0, 1),
    ]
    runner = image_runners.CombineChannelsRunner()
    a = _rescaled(phase / 65535, (0, 2))
    expected = _rescaled(a * (segm > 0) + 3 * (segm == 0), (0, 1))

    logs = []
    out = _run_image_runner(
        runner, 'combine_channels',
        combine_content(steps, 'a * b + 3 * c'), inputs, logs,
    )
    assert out.kind == 'img' and np.allclose(out.data, expected, atol=1e-6)
    assert not logs

    out = _run_image_runner(
        runner, 'combine_channels',
        combine_content(steps, 'a * b + 3 * c', keep_input_data_type=True),
        inputs, logs,
    )
    assert out.data.dtype == np.uint16
    assert np.abs(out.data - expected * 65535).max() <= 1
    assert logs == [
        '    Converted output image to uint16 using '
        'cellacdc.myutils.image_utils.convert_to_dtype_or_cast'
    ]

    # Without formula: the first step
    out = _run_image_runner(
        runner, 'combine_channels', combine_content(steps[:1], ''),
        {0: inputs[0]}, logs,
    )
    assert np.allclose(out.data, _rescaled(phase, (0, 1)), atol=1e-6)


def test_combine_channels_of_z_stacks_and_2d_data():
    """2D data is broadcast over the z-slices of a z-stack; z-stacks of
    different sizes are refused."""
    zstack = np.arange(2 * 3 * 4 * 5, dtype=np.uint32).reshape(2, 3, 4, 5) % 7
    segm2D = np.zeros((2, 1, 4, 5), np.uint32)
    segm2D[:, :, 1:3, 1:3] = 9
    runner = image_runners.CombineChannelsRunner()
    content = combine_content(
        [('a', 'No', 0, 1), ('b', 'binarize', 0, 1)], 'a * b',
        save_as_segm=True,
    )
    out = _run_image_runner(
        runner, 'combine_channels', content,
        {0: execution_data.WorkflowData('segm', zstack),
         1: execution_data.WorkflowData('segm', segm2D)}, [],
    )
    assert out.kind == 'segm' and out.SizeZ == 3
    assert np.array_equal(out.data, zstack * (segm2D > 0))

    with pytest.raises(WorkflowError, match=r'different numbers of z-slices \(\[2, 3\]\)'):
        _run_image_runner(
            runner, 'combine_channels', content,
            {0: execution_data.WorkflowData('segm', zstack),
             1: execution_data.WorkflowData('segm', zstack[:, :2])}, [],
        )
    with pytest.raises(WorkflowError, match='card 3 .* no steps'):
        runner.prepare(_card('combine_channels', {
            'formula': '', 'keep_input_data_type': False, 'save_as_segm': False,
        }), _context())

    # Output sizes known without computing: the largest SizeZ, unknown if
    # one is
    card = _card('combine_channels', content, inputs=(0, 1))
    for z_sizes, SizeZ in (((3, 1), 3), ((None, 1), None)):
        metas = {
            port: execution_data.Meta('segm', 2, size)
            for port, size in enumerate(z_sizes)
        }
        meta = runner.output_meta(card, metas, None)[0]
        assert (meta.kind, meta.SizeT, meta.SizeZ) == ('segm', 2, SizeZ)


# ---------------------------------------------------------------------------
# Pre-processing (images.py): every step of config.PREPROCESS_MAPPER
# ---------------------------------------------------------------------------

def _gui_kwargs(method, **overrides):
    """The parameters of the step `method` as its parameters dialog saves
    them (`PreProcessingSelector.askSetParams`: every parameter with a
    widget, at its default), with `overrides`."""
    function = config.PREPROCESS_MAPPER[method]['function']
    params = segm_models.get_function_argspec(
        function,
        args_to_skip={'logger_func', 'apply_to_all_zslices', 'apply_to_all_frames'}
    )
    kwargs = {
        param.name: param.default for param in params
        if not _types.is_widget_not_required(param)
    }
    assert set(overrides) <= set(kwargs)
    return {**kwargs, **overrides}


def _recipe_ini(path, recipe, keep_input_data_type=False):
    """Write `recipe` as the Pre-processing card's dialog saves it
    (`PreProcessSetupDialogWorkflow.saveContent`)."""
    cp = config.ConfigParser()
    for section, items in config.preprocess_recipe_to_ini_items(recipe).items():
        cp[f'acdc.{section}'] = items
    cp['acdc.preprocess.metadata'] = {
        'keep_input_data_type': str(keep_input_data_type)
    }
    with open(path, 'w', encoding='utf-8') as file:
        cp.write(file)
    return str(path)


class _FakeBaSiC:
    """`basicpy.BaSiC`: records its parameters and the images it fits;
    `transform` scales them."""
    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        _FakeBaSiC.instances.append(self)

    def fit(self, images):
        self.fitted = np.array(images)

    def transform(self, images, timelapse=None):
        self.timelapse = timelapse
        return np.asarray(images) * 0.5 + 1


@pytest.fixture
def fake_basicpy(monkeypatch):
    """basicpy (needs torch, not installed in the test environment) faked;
    its init function (installs its dependencies) recorded."""
    _FakeBaSiC.instances.clear()
    monkeypatch.setitem(
        sys.modules, 'basicpy', types.SimpleNamespace(BaSiC=_FakeBaSiC)
    )
    init = mock.Mock()
    monkeypatch.setitem(
        config.PREPROCESS_INIT_MAPPER, 'Basicpy Background Correction',
        {'function': init}
    )
    return init


def _per_frame(video, func):
    return np.stack([func(frame) for frame in video])


def _per_slice(video, func):
    return np.stack([[func(img) for img in frame] for frame in video])


# {step: (parameters as the dialog saves them, expected (T, Z, Y, X) of a
# 2D time-lapse, of a z-stack time-lapse)}: the step function called
# directly as `preprocess_video_from_recipe` dispatches it (whole video for
# steps taking `apply_to_all_frames`, whole z-stacks for steps taking
# `apply_to_all_zslices`, else each 2D image)
_ILLUMINATION = dict(
    block_size=5, approximate_object_diameter=3, apply_gaussian_filter=True
)
_FUCCI = dict(
    do_basicpy_background_correction=False, correct_illumination_toggle=True,
    block_size=5, approximate_object_diameter=3, speckle_radius=2,
)
PREPROCESS_STEPS = {
    'Basicpy Background Correction': (
        {'max_iterations': 7, 'working_size': 16},
        lambda video: skimage.img_as_float(video) * 0.5 + 1,
        lambda video: skimage.img_as_float(video) * 0.5 + 1,
    ),
    'Correct Illumination': (
        _ILLUMINATION,
        lambda video: _per_frame(video, lambda img: preprocess.correct_illumination(
            img, **_ILLUMINATION)),
        lambda video: _per_slice(video, lambda img: preprocess.correct_illumination(
            img, **_ILLUMINATION)),
    ),
    'Enhance Speckles': (
        {'radius': 2},
        lambda video: _per_frame(video, lambda img: preprocess.enhance_speckles(
            img, radius=2)),
        lambda video: _per_frame(video, lambda zstack: preprocess.enhance_speckles(
            zstack, radius=2, apply_to_all_zslices=True)),
    ),
    'Fucci Filter': (
        _FUCCI,
        lambda video: _per_frame(video, lambda img: preprocess.fucci_filter(
            img, **_FUCCI)),
        lambda video: _per_slice(video, lambda img: preprocess.fucci_filter(
            img, **_FUCCI)),
    ),
    'Gaussian Filter': (
        {'sigma': 1.5},
        lambda video: _per_frame(video, lambda img: skimage.filters.gaussian(
            img, sigma=1.5)),
        lambda video: _per_frame(video, lambda zstack: skimage.filters.gaussian(
            zstack, sigma=1.5)),
    ),
    'Remove Hot Pixels': (
        {'progress': False},
        lambda video: _per_frame(video, skimage.morphology.opening),
        lambda video: _per_slice(video, skimage.morphology.opening),
    ),
    'Rescale Intensities': (
        {'out_range_high': 10.0, 'in_range_low': 0.2},
        lambda video: _per_frame(video, lambda img: skimage.exposure.rescale_intensity(
            _rescaled(img, (0, 1)), in_range=(0.2, 1.0), out_range=(0, 10.0))),
        lambda video: _per_frame(video, lambda zstack: skimage.exposure.rescale_intensity(
            _rescaled(zstack, (0, 1)), in_range=(0.2, 1.0), out_range=(0, 10.0))),
    ),
    'Ridge Filter': (
        {'sigmas': (1.0,)},
        lambda video: _per_frame(video, lambda img: skimage.filters.sato(
            img, sigmas=(1.0,), black_ridges=False)),
        lambda video: _per_frame(video, lambda zstack: skimage.filters.sato(
            zstack, sigmas=(1.0,), black_ridges=False)),
    ),
    'Spot Detector Filter': (
        {'spots_zyx_radii_pxl': (1, 2, 2)},
        lambda video: _per_frame(video, lambda img: preprocess.spot_detector_filter(
            img, spots_zyx_radii_pxl=(1, 2, 2))),
        lambda video: _per_frame(video, lambda zstack: preprocess.spot_detector_filter(
            zstack, spots_zyx_radii_pxl=(1, 2, 2))),
    ),
}


def test_every_preprocessing_step_is_tested():
    assert set(PREPROCESS_STEPS) == set(config.PREPROCESS_MAPPER)


@pytest.mark.parametrize('SizeZ', [1, 3])
@pytest.mark.parametrize('method', list(PREPROCESS_STEPS))
def test_preprocessing_step_through_the_card(tmp_path, fake_basicpy, method, SizeZ):
    """Each step with the parameters its dialog saves (every one, cast back
    from the INI text by `read_recipe_ini`), on every frame of a 2D
    time-lapse and of a z-stack time-lapse; the input is not changed."""
    overrides, expected_2D, expected_zstack = PREPROCESS_STEPS[method]
    recipe = [{'method': method, 'kwargs': _gui_kwargs(method, **overrides)}]
    runner = image_runners.PreprocessImageRunner()
    content = runner.read_content(_recipe_ini(tmp_path / 'recipe.ini', recipe))
    assert content == {'recipe': recipe, 'keep_input_data_type': False}
    card = _card('preprocess_image', content)
    context = _context()
    assert runner.prepare(card, context)

    rng = np.random.default_rng(0)
    video = rng.integers(0, 1000, (2, SizeZ, 12, 14)).astype(np.uint16)
    image = execution_data.WorkflowData('img', video.copy(), crop=CROP)
    out = runner.run(card, {0: image}, POSITION, context)[0]
    assert np.array_equal(image.data, video)
    assert out.crop == CROP and out.data.shape == video.shape
    if SizeZ == 1:
        expected = expected_2D(video[:, 0])[:, np.newaxis]
    else:
        expected = expected_zstack(video)
    assert np.allclose(out.data, expected, atol=1e-6)

    if method == 'Basicpy Background Correction':
        # Once per run with the step's parameters (installs its packages)
        fake_basicpy.assert_called_once_with(**recipe[0]['kwargs'])
        [basic] = _FakeBaSiC.instances
        # The whole video at once: 2D time-lapses as (T, Y, X)
        assert basic.fitted.shape == ((2, 12, 14) if SizeZ == 1 else video.shape)
        assert basic.timelapse is True
        assert basic.kwargs['max_iterations'] == 7
        assert basic.kwargs['working_size'] == 16
        assert basic.kwargs['fitting_mode'] == 'ladmap'


def test_preprocessing_card_without_steps(tmp_path):
    runner = image_runners.PreprocessImageRunner()
    content = runner.read_content(_recipe_ini(tmp_path / 'recipe.ini', []))
    with pytest.raises(WorkflowError, match='card 3 .* no pre-processing steps'):
        runner.prepare(_card('preprocess_image', content), _context())


# ---------------------------------------------------------------------------
# Z-stack manipulation and crop (images.py)
# ---------------------------------------------------------------------------

def test_zstack_mode_errors_and_unknown_sizes():
    """Unknown modes and the data prep z-slices of an image that is not a
    channel file are refused; the output of an input of unknown SizeZ is
    2D when the card only collapses, unknown when it may expand."""
    runner = image_runners.ZStackManipulationRunner()
    zstack = execution_data.WorkflowData(
        'img', np.zeros((2, 3, 4, 5), np.uint16)
    )
    with pytest.raises(WorkflowError, match='card 3 .* unknown mode "sum"'):
        _run_image_runner(
            runner, 'zstack_manipulation',
            zstack_content(collapse_3d_to_2d='sum'), {0: zstack}, [],
        )
    position = types.SimpleNamespace(
        relPath='Position_1', posData=types.SimpleNamespace(segmInfo_df=pd.DataFrame())
    )
    card = _card('zstack_manipulation', zstack_content(
        collapse_3d_to_2d='single_plane_data_prep_loaded'
    ))
    with pytest.raises(WorkflowError, match='not a channel image of an input card'):
        runner.run(card, {0: zstack}, position, _context())
    segm = execution_data.WorkflowData('segm', np.zeros((2, 3, 4, 5), np.uint32))
    with pytest.raises(WorkflowError, match='median z-proj. of a segmentation'):
        _run_image_runner(
            runner, 'zstack_manipulation',
            zstack_content(collapse_3d_to_2d='median'), {0: segm}, [],
        )

    expanding = zstack_content(expand_2d_to_3d='repeat', num_expand_slices=4)
    for content, input_SizeZ, SizeZ in (
            (zstack_content(collapse_3d_to_2d='max'), None, 1),
            ({**expanding, 'collapse_3d_to_2d': 'max'}, None, None),
            (zstack_content(), None, None),
            (expanding, 1, 4), (expanding, 3, 3),
            (zstack_content(collapse_3d_to_2d='max'), 3, 1)):
        metas = {0: execution_data.Meta('img', 2, input_SizeZ)}
        meta = runner.output_meta(_card('zstack_manipulation', content), metas, None)[0]
        assert meta.SizeZ == SizeZ


def test_crop_modes_without_cropping_and_their_errors(tmp_path):
    """'none' passes the data through; unknown modes, a missing browsed
    table and a table without the data prep columns are refused; the
    file dependencies are the ROI table of the mode."""
    runner = image_runners.CropImagesRunner()
    segm = execution_data.WorkflowData(
        'segm', np.ones((2, 1, 4, 5), np.uint32), table=pd.DataFrame()
    )
    assert _run_image_runner(
        runner, 'crop_images', crop_content('none'), {0: segm}, []
    ) is segm
    with pytest.raises(WorkflowError, match='unknown mode "crop_other"'):
        _run_image_runner(
            runner, 'crop_images', crop_content('crop_other'), {0: segm}, []
        )
    missing = str(tmp_path / 'missing.csv')
    with pytest.raises(WorkflowError, match=r'crop source ".*missing.csv" of card 3 \("Card"\) is missing'):
        _run_image_runner(
            runner, 'crop_images', crop_content('crop_data_browse', source=missing),
            {0: segm}, [],
        )
    other = tmp_path / 'other.csv'
    pd.DataFrame({'a': [1]}).to_csv(other, index=False)
    with pytest.raises(WorkflowError, match='no "description" and "value" columns'):
        _run_image_runner(
            runner, 'crop_images',
            crop_content('crop_data_browse', source=str(other)), {0: segm}, [],
        )

    position = types.SimpleNamespace(posData=types.SimpleNamespace(
        dataPrepROI_coords_path='rois.csv'
    ))
    assert runner.file_dependencies(
        _card('crop_images', crop_content('crop_data_browse', source=missing)),
        position
    ) == [missing]
    assert runner.file_dependencies(
        _card('crop_images', crop_content('crop_data_prep_loaded')), position
    ) == ['rois.csv']
    assert runner.file_dependencies(
        _card('crop_images', crop_content('none')), position
    ) == []
    meta = execution_data.Meta('segm', 2, 1, table=True)
    assert runner.output_meta(
        _card('crop_images', crop_content('none')), {0: meta}, position
    ) == {0: meta}


# ---------------------------------------------------------------------------
# Segment (segmentation.py)
# ---------------------------------------------------------------------------

def _thresholding_card(volume, inputs=(0,)):
    return _card('segment', {'thresholding.segment': {
        'gauss_sigma': '0.0', 'threshold_method': 'threshold_otsu',
        'segment_3D_volume': str(volume),
    }}, inputs=inputs, choice='Automatic thresholding')


def test_thresholding_slice_by_slice_and_3d_volume():
    """Thresholding of z-stacks: each z-slice with its own threshold, or
    the whole stack with one ("Segment 3D volume"); both label the stack
    in 3D. Every frame is segmented, the crop is kept."""
    video = np.full((2, 3, 12, 14), 10, np.uint16)
    # A dim object in z-slice 0 (found only with its own threshold) and a
    # bright one through z-slices 1-2
    video[:, 0, 2:5, 2:5] = 60
    video[:, 1:, 7:10, 8:12] = 900
    video[1, 1:, 7:10, 8:12] = 800
    image = execution_data.WorkflowData('img', video, crop=CROP)
    runner = segmentation_runners.SegmentRunner()
    context = _context()
    outputs = []
    for volume in (False, True):
        card = _thresholding_card(volume)
        meta = runner.output_meta(card, {0: execution_data.Meta('img', 2, 3)}, None)
        assert meta[0].SizeZ == 3
        assert runner.prepare(card, context)
        out = runner.run(card, {0: image}, POSITION, context)[0]
        runner.release(card, context)
        if volume:
            expected = [
                skimage.measure.label(frame > skimage.filters.threshold_otsu(frame))
                for frame in video
            ]
        else:
            expected = [
                skimage.measure.label(np.stack([
                    img > skimage.filters.threshold_otsu(img) for img in frame
                ]))
                for frame in video
            ]
        assert out.crop == CROP and out.data.dtype == np.uint32
        assert np.array_equal(out.data, np.stack(expected))
        outputs.append(out.data)
    # Only slice by slice finds the dim object
    assert outputs[0][:, 0, 3, 3].all() and not outputs[1][:, 0, 3, 3].any()


class _RecordingModel(_FakeModel):
    """Records the arrays it segments (`arrays`)."""
    def __init__(self, calls):
        super().__init__(calls)
        self.arrays = []

    def segment(self, image, flag=False, size=1, name='a'):
        self.arrays.append(image)
        return super().segment(image, flag, size, name)

    def segment3DT(self, video, signals=None, flag=False, size=1, name='a'):
        self.arrays.append(video)
        return super().segment3DT(video, signals, flag, size, name)


class _ServiceExecution:
    """`ModelExecution` of a model running in a worker process
    (`backend_type` 'local'): `is_segment3DT_available` tells whether it
    segments whole time-lapses."""
    backend_type = 'local'

    def __init__(self, executions, segment3DT, spec=True, model=True):
        self.calls = []
        self.segment3DT = segment3DT
        self.spec = spec
        self.has_model = model
        self.stopped = False
        self.released = None
        executions.append(self)

    def prepare(self):
        if not self.spec:
            # Cancelled by the user
            return None
        ArgSpec = segm_models.ArgSpec
        return ([], [ArgSpec('flag', False, bool, '', '')], None)

    def init_model(self, init_kwargs, is_rgb=None):
        if not self.has_model:
            return None
        self.model = _RecordingModel(self.calls)
        self.model.is_segment3DT_available = self.segment3DT
        return self.model

    def release(self, model):
        self.released = model

    def stop(self):
        self.stopped = True


def test_service_model_segments_frames_or_the_time_lapse(tmp_path):
    """A model of another process segments the whole 2D time-lapse when
    its worker has `segment3DT` (unless "Reduce memory usage"), else one
    frame at a time; its image is not copied (the worker gets its own)."""
    video = _squares_video(SizeT=2)[:, np.newaxis]
    image = execution_data.WorkflowData('img', video)
    expected = (video > 500).astype(np.uint32)
    runner = segmentation_runners.SegmentRunner()
    for segment3DT, reduce_memory, method in (
            (True, False, 'segment3DT'), (True, True, 'segment'),
            (False, False, 'segment')):
        executions = []
        context = _context(
            model_execution_factory=lambda name: _ServiceExecution(
                executions, segment3DT
            )
        )
        card = _card('segment', segmentation_runners.read_ini(
            _write(tmp_path / 'model.ini', _fake_model_ini('worker', reduce_memory))
        ), choice='worker')
        assert runner.prepare(card, context)
        out = runner.run(card, {0: image}, POSITION, context)[0]
        runner.release(card, context)
        [execution] = executions
        assert {call[0] for call in execution.calls} == {method}
        # Views of the input: the worker gets its own copy
        assert all(
            np.shares_memory(array, image.data) for array in execution.model.arrays
        )
        assert np.array_equal(out.data, expected)
        assert execution.stopped and execution.released is execution.model


def _write(path, text):
    path.write_text(text)
    return str(path)


class _TwoChannelModel(_FakeModel):
    """Segments the first channel of (T, Y, X, 2) time-lapses too."""
    def segment3DT(self, video, signals=None, flag=False, size=1, name='a'):
        self.calls.append(('segment3DT', video.shape))
        return video[..., 0] > 500


class _TwoChannelExecution:
    backend_type = 'in_process'

    def __init__(self, executions):
        self.calls = []
        executions.append(self)

    def prepare(self):
        return ([], [], None)

    def init_model(self, init_kwargs, is_rgb=None):
        self.is_rgb = is_rgb
        return _TwoChannelModel(self.calls)

    def release(self, model):
        pass

    def stop(self):
        pass


def test_second_channel_of_a_whole_time_lapse_and_its_errors(tmp_path):
    """Input 2 is stacked as second channel of the whole 2D time-lapse
    given to `segment3DT`; a second channel of another shape is refused."""
    video = _squares_video(SizeT=2)[:, np.newaxis]
    second = np.zeros_like(video)
    executions = []
    context = _context(
        model_execution_factory=lambda name: _TwoChannelExecution(executions)
    )
    runner = segmentation_runners.SegmentRunner()
    card = _card('segment', segmentation_runners.read_ini(
        _write(tmp_path / 'model.ini', _fake_model_ini('two', False))
    ), inputs=(0, 1), choice='two')
    assert runner.prepare(card, context)
    out = runner.run(card, {
        0: execution_data.WorkflowData('img', video),
        1: execution_data.WorkflowData('img', second),
    }, POSITION, context)[0]
    [execution] = executions
    assert execution.is_rgb is True
    assert execution.calls == [('segment3DT', (2, 12, 14, 2))]
    assert np.array_equal(out.data, (video > 500).astype(np.uint32))
    with pytest.raises(WorkflowError, match=r'second channel \(input 2\) has shape'):
        runner.run(card, {
            0: execution_data.WorkflowData('img', video),
            1: execution_data.WorkflowData('img', second[:, :, :5]),
        }, POSITION, context)
    runner.release(card, context)


def test_segment_card_preparation_and_settings_errors(tmp_path):
    """A cancelled model preparation or model creation stops the run
    (`prepare` returns False; the execution is stopped at release); cards
    whose settings lack the model's sections are refused; the output of a
    model on z-stacks is 2D or 3D (unknown SizeZ), on 2D data 2D."""
    runner = segmentation_runners.SegmentRunner()
    ini = segmentation_runners.read_ini(
        _write(tmp_path / 'model.ini', _fake_model_ini('worker', False))
    )
    for spec, model in ((False, True), (True, False)):
        executions = []
        context = _context(model_execution_factory=lambda name: _ServiceExecution(
            executions, False, spec=spec, model=model
        ))
        card = _card('segment', ini, choice='worker')
        assert runner.prepare(card, context) is False
        runner.release(card, context)
        assert executions[0].stopped and executions[0].released is None
    # Released twice (e.g. after an error in prepare): nothing to stop
    runner.release(card, context)

    executions = []
    context = _context(model_execution_factory=lambda name: _ServiceExecution(
        executions, False
    ))
    card = _card('segment', {'worker.init': {}}, choice='worker')
    with pytest.raises(WorkflowError, match=r'card 3 .* no section "\[worker.segment\]"'):
        runner.prepare(card, context)
    runner.release(card, context)
    card = _card('segment', {}, choice='Automatic thresholding')
    with pytest.raises(WorkflowError, match=r'no section "\[thresholding.segment\]"'):
        runner.output_meta(card, {0: execution_data.Meta('img', 2, 1)}, None)

    card = _card('segment', ini, choice='worker')
    for SizeZ, out_SizeZ in ((1, 1), (3, None)):
        meta = runner.output_meta(card, {0: execution_data.Meta('img', 2, SizeZ)}, None)
        assert (meta[0].kind, meta[0].SizeT, meta[0].SizeZ) == ('segm', 2, out_SizeZ)


# ---------------------------------------------------------------------------
# Post-process (segmentation.py)
# ---------------------------------------------------------------------------

def _filters(**kwargs):
    return {
        'kwargs': {
            'min_solidity': None, 'min_area': None, 'max_elongation': None,
            'min_obj_no_zslices': None, **kwargs
        },
        'selected_features_range': {}, 'selected_features_group': {},
    }


def _objects_2D():
    """Object 1: 3 x 3 square; 2: 2 x 9 bar (elongated); 3: U shape (low
    solidity), in both frames."""
    lab = np.zeros((16, 16), np.uint32)
    lab[1:4, 1:4] = 1
    lab[6:8, 1:10] = 2
    lab[9:16, 9:16] = 3
    lab[9:14, 11:14] = 0
    return np.stack([lab, lab])[:, np.newaxis]


def _kept(lab, keep):
    """IDs of `lab` whose regionprops satisfy `keep`."""
    return {
        obj.label for obj in skimage.measure.regionprops(lab) if keep(obj)
    }


@pytest.mark.parametrize('kwargs, keep', [
    # Object 2 has exactly 18 pixels: kept
    ({'min_area': 18}, lambda obj: obj.area >= 18),
    ({'min_solidity': 0.8}, lambda obj: obj.solidity >= 0.8),
    ({'max_elongation': 3},
     lambda obj: obj.axis_major_length / max(1, obj.axis_minor_length) <= 3),
])
def test_postprocess_filters_of_2d_objects(kwargs, keep):
    """Each filter of the card removes the objects that skimage's
    regionprops put outside its limit, in every frame."""
    segm = _objects_2D()
    expected_IDs = _kept(segm[0, 0], keep)
    assert {1, 2, 3} - expected_IDs
    out = _run_image_runner(
        segmentation_runners.PostProcessSegmentationRunner(),
        'postprocess_segmentation', _filters(**kwargs),
        {0: execution_data.WorkflowData('segm', segm.copy())}, [],
    )
    expected = np.where(np.isin(segm, list(expected_IDs)), segm, 0)
    assert np.array_equal(out.data, expected)


def test_postprocess_filters_of_3d_objects():
    """z-stack segmentations: objects in fewer z-slices than the minimum
    are removed (those in as many kept); the 2D filters apply to each
    z-slice."""
    segm = np.zeros((2, 3, 10, 10), np.uint32)
    segm[:, 0, 1:4, 1:4] = 1
    segm[:, :, 5:9, 5:9] = 2
    segm[:, 2, 5:7, 5:7] = 0
    segm[:, :2, 1:4, 6:9] = 3
    out = _run_image_runner(
        segmentation_runners.PostProcessSegmentationRunner(),
        'postprocess_segmentation', _filters(min_obj_no_zslices=2),
        {0: execution_data.WorkflowData('segm', segm.copy())}, [],
    )
    assert np.array_equal(out.data, np.where(segm >= 2, segm, 0))
    out = _run_image_runner(
        segmentation_runners.PostProcessSegmentationRunner(),
        'postprocess_segmentation', _filters(min_area=13),
        {0: execution_data.WorkflowData('segm', segm.copy())}, [],
    )
    # Object 2 has 12 pixels in z-slice 2 only, object 3 9 in each
    expected = np.where(segm == 2, 2, 0)
    expected[:, 2] = 0
    assert np.array_equal(out.data, expected)


def test_postprocess_measurement_ranges_and_regions():
    """Ranges with a low bound, a high bound or both (exclusive, as
    `features.filter_acdc_df_by_features_range` reads them); a
    segmentation with a table is asked whole (whether its annotations are
    passed on depends on every frame), else the frames asked."""
    segm = _objects_2D()
    index = pd.MultiIndex.from_product([[0, 1], [1, 2, 3]], names=['frame_i', 'Cell_ID'])
    metrics = execution_data.WorkflowData('metrics', pd.DataFrame(
        {'cell_area_pxl': [9, 18, 21, 9, 18, 30]}, index=index
    ))
    runner = segmentation_runners.PostProcessSegmentationRunner()
    for low_high, frames_IDs in (
            ([10, None], ({2, 3}, {2, 3})), ([None, 20], ({1, 2}, {1, 2})),
            ([15, 25], ({2, 3}, {2})), ([9, 30], ({2, 3}, {2}))):
        content = _filters()
        content['selected_features_range'] = {'Size/cell_area_pxl': low_high}
        out = _run_image_runner(
            runner, 'postprocess_segmentation', content,
            {0: execution_data.WorkflowData('segm', segm.copy()), 1: metrics}, [],
        )
        for frame_i, IDs in enumerate(frames_IDs):
            assert set(np.unique(out.data[frame_i])) - {0} == IDs

    card = _card('postprocess_segmentation', _filters(), inputs=(0,))
    region = execution_data.Region((1,))
    for table, asked in ((True, execution_data.Region.ALL), (False, execution_data.Region((1,)))):
        metas = {0: execution_data.Meta('segm', 2, 1, table=table)}
        assert runner.input_regions(card, region, metas, None) == {0: asked}


# ---------------------------------------------------------------------------
# Track (segmentation.py): every tracker of `get_list_of_trackers`. Bundled
# trackers run for real; trackers of other packages run their real
# tracker module on fake modules of these packages (set up by
# `fake_trackers`), which track by overlap with the first frame
# ---------------------------------------------------------------------------

def _overlap_IDs(lab, first):
    """{ID in `lab`: ID of the object of `first` it overlaps most}."""
    return {
        obj.label: int(np.bincount(first[obj.slice][obj.image]).argmax())
        for obj in skimage.measure.regionprops(lab)
    }


def _relabelled_as_first(video):
    """`video` with the IDs of the object of the first frame each object
    overlaps most (the tracking of the fakes)."""
    out = np.zeros_like(video)
    for frame_i, lab in enumerate(video):
        for ID, first_ID in _overlap_IDs(lab, video[0]).items():
            out[frame_i][lab == ID] = first_ID
    return out


class _Recorder(dict):
    """Calls of the fake packages, by name."""
    def add(self, call, **kwargs):
        self.setdefault(call, []).append(kwargs)
        return kwargs


def _fake_trackpy(calls):
    def link_df(df, search_range, pos_columns=None, **kwargs):
        calls.add('link_df', search_range=search_range, pos_columns=pos_columns, **kwargs)
        first = df[df['frame'] == 0][pos_columns].to_numpy()
        distances = np.linalg.norm(
            df[pos_columns].to_numpy()[:, None] - first[None], axis=-1
        )
        return df.assign(particle=distances.argmin(axis=1))

    return {'trackpy': types.SimpleNamespace(
        link_df=link_df,
        predict=types.SimpleNamespace(
            NearestVelocityPredict=lambda: types.SimpleNamespace(link_df=link_df)
        ),
    )}


class _FakeBtrackTracker:
    """`btrack.BayesianTracker`: one track per object of the first frame,
    IDs 1, 2, ... in the order of the objects."""
    def __init__(self, calls):
        self.calls = calls

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def configure_from_file(self, path):
        self.calls.add('configure_from_file', path=path)

    def append(self, objects):
        self.objects = objects

    def track(self, step_size):
        self.calls.add('track', step_size=step_size, volume=self.volume)

    def optimize(self):
        self.calls.add('optimize')

    @property
    def tracks(self):
        first = [obj for obj in self.objects if obj['t'] == 0]
        tracks = {}
        for obj in self.objects:
            nearest = min(range(len(first)), key=lambda i: np.hypot(
                first[i]['x'] - obj['x'], first[i]['y'] - obj['y']
            ))
            track = tracks.setdefault(nearest + 1, {'t': [], 'x': [], 'y': [], 'ID': []})
            for key in ('t', 'x', 'y'):
                track[key].append(obj[key])
            track['ID'].append(nearest + 1)
        return [types.SimpleNamespace(to_dict=lambda track=track: track)
                for track in tracks.values()]


def _fake_btrack(calls):
    def segmentation_to_objects(segm_video, properties=(), intensity_image=None):
        calls.add(
            'segmentation_to_objects', shape=segm_video.shape,
            properties=properties, intensity_image=intensity_image,
        )
        return [
            {'t': t, 'y': obj.centroid[-2], 'x': obj.centroid[-1]}
            for t, lab in enumerate(segm_video)
            for obj in skimage.measure.regionprops(lab)
        ]

    constants = types.SimpleNamespace(
        BayesianUpdates=types.SimpleNamespace(APPROXIMATE='approximate')
    )
    return {
        'btrack': types.SimpleNamespace(
            utils=types.SimpleNamespace(segmentation_to_objects=segmentation_to_objects),
            BayesianTracker=lambda: _FakeBtrackTracker(calls),
            constants=constants,
        ),
        'btrack.constants': constants,
    }


def _fake_trackastra(calls, folder):
    """trackastra with its pretrained.json (read by the tracker's package)."""
    os.makedirs(os.path.join(folder, 'model'))
    with open(os.path.join(folder, 'model', 'pretrained.json'), 'w') as file:
        json.dump({'general_2d': {}, 'ctc': {}}, file)

    class Trackastra:
        @classmethod
        def from_pretrained(cls, name, device=None):
            calls.add('from_pretrained', name=name, device=device)
            return cls()

        def track(self, imgs, masks, mode=None):
            calls.add('track', imgs=imgs, mode=mode)
            return masks

    def graph_to_ctc(graph, masks_original):
        tracked = _relabelled_as_first(masks_original)
        df_ctc = pd.DataFrame([
            {'label': ID, 't1': 0, 't2': len(tracked) - 1, 'parent': 0}
            for ID in np.unique(tracked[0]) if ID
        ])
        return df_ctc, tracked

    trackastra = types.ModuleType('trackastra')
    trackastra.__file__ = os.path.join(folder, '__init__.py')
    return {
        'trackastra': trackastra,
        'trackastra.model': types.SimpleNamespace(Trackastra=Trackastra),
        'trackastra.tracking': types.SimpleNamespace(graph_to_ctc=graph_to_ctc),
        'trackastra.utils': types.SimpleNamespace(str2path=str),
    }


def _fake_baby(calls):
    """baby: the crawler segments the bright pixels of each image (in the
    X, Y orientation BABY reads) and tracks them by overlap with its
    first image."""
    class BabyCrawler:
        def __init__(self, brain):
            calls.add('BabyCrawler', brain=brain)
            self.first = None

        def step(self, image, **kwargs):
            calls.add('step', shape=image.shape, **kwargs)
            lab = skimage.measure.label(image[0, ..., 0] > 100)
            if self.first is None:
                self.first = lab
            IDs = _overlap_IDs(lab, self.first)
            return [{
                'edgemasks': [lab == ID for ID in IDs],
                'cell_label': list(IDs.values()),
            }]

    modelsets = types.SimpleNamespace(
        meta=lambda: {'yeast-alcatras-brightfield-sCMOS-60x-5z': {}},
        get=lambda model_type: f'brain of {model_type}',
    )
    return {'baby': types.SimpleNamespace(modelsets=modelsets, BabyCrawler=BabyCrawler)}


class _FakeTensor:
    def __init__(self, arr):
        self.arr = arr

    def to(self, *args, **kwargs):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.arr


def _fake_deepsea(calls):
    """torch, torchvision and deepsea: transforms resize with scikit-image,
    `track_cells` labels the objects by overlap with the first frame
    (labels '1', '2', ... of DeepSea)."""
    transforms = types.SimpleNamespace(
        Compose=lambda steps: lambda img: functools.reduce(
            lambda arr, step: step(arr), steps, img
        ),
        ToPILImage=lambda: np.asarray,
        Resize=lambda size: lambda img: skimage.transform.resize(
            img, size, preserve_range=True
        ),
        Grayscale=lambda num_output_channels: np.asarray,
        ToTensor=lambda: lambda img: _FakeTensor(np.asarray(img)[np.newaxis]),
        Normalize=lambda mean, std: lambda tensor: tensor,
    )

    def track_cells(labels_list, imgs, model, device, transforms=None, min_size=None):
        calls.add('track_cells', num_imgs=len(imgs), min_size=min_size)
        tracked_labels, centroids = [], []
        for lab in labels_list:
            IDs = _overlap_IDs(lab, labels_list[0])
            tracked_labels.append([str(IDs[ID]) for ID in IDs])
            centroids.append([
                tuple(obj.coords[0]) for obj in skimage.measure.regionprops(lab)
            ])
        return tracked_labels, centroids, None

    class DeepSeaTracker:
        def __init__(self, **kwargs):
            calls.add('DeepSeaTracker', **kwargs)

        def load_state_dict(self, checkpoint):
            pass

        def to(self, device):
            return self

    torch = mock.MagicMock()
    torch.load.side_effect = lambda path, map_location=None: calls.add(
        'torch.load', path=path
    )
    torchvision = types.ModuleType('torchvision')
    torchvision.transforms = transforms
    return {
        'torch': torch, 'torchvision': torchvision,
        'torchvision.transforms': transforms,
        'deepsea': types.SimpleNamespace(tracker_transforms=transforms),
        'deepsea.model': types.SimpleNamespace(DeepSeaTracker=DeepSeaTracker),
        'deepsea.utils': types.SimpleNamespace(track_cells=track_cells),
    }


def _fake_tapir(calls):
    """jax (the installed one is too old for numpy 2), haiku, tree and
    tapnet: the model keeps every query point where it is, visible in every
    frame."""
    def transform_with_state(build_model):
        def apply(params, state, rng, frames, query_points):
            calls.add('apply', frames_shape=frames.shape)
            num_frames = frames.shape[1]
            xy = query_points[:, :, ::-1][..., :2]
            tracks = np.broadcast_to(
                xy[:, :, None], (*xy.shape[:2], num_frames, 2)
            )
            hidden = np.full(tracks.shape[:3], -10.0)
            outputs = {
                'tracks': tracks, 'occlusion': hidden, 'expected_dist': hidden
            }
            return outputs, state
        return types.SimpleNamespace(apply=apply)

    tapnet = types.ModuleType('tapnet')
    tapnet.tapir_model = types.SimpleNamespace(TAPIR=None)
    return {
        'jax': types.SimpleNamespace(
            jit=lambda func: func,
            random=types.SimpleNamespace(PRNGKey=lambda seed: seed),
            nn=types.SimpleNamespace(sigmoid=scipy.special.expit),
        ),
        'haiku': types.SimpleNamespace(transform_with_state=transform_with_state),
        'tree': types.SimpleNamespace(map_structure=lambda func, outputs: {
            key: func(value) for key, value in outputs.items()
        }),
        'tapnet': tapnet, 'tapnet.tapir_model': tapnet.tapir_model,
    }


# Trackers that need packages the test environment does not have
FAKED_TRACKERS = ('BABY', 'BayesianTracker', 'DeepSea', 'TAPIR', 'Trackastra', 'trackpy')


@pytest.fixture
def fake_trackers(monkeypatch, tmp_path):
    """Fake modules of the trackers' packages (also where they are
    installed: deterministic results), no installs or downloads; the
    tracker modules imported with them are removed afterwards. Returns the
    recorded calls of the fakes."""
    calls = _Recorder()
    fakes = {
        **_fake_trackpy(calls), **_fake_btrack(calls),
        **_fake_trackastra(calls, str(tmp_path / 'trackastra')),
        **_fake_baby(calls), **_fake_deepsea(calls), **_fake_tapir(calls),
    }
    for name, module in fakes.items():
        monkeypatch.setitem(sys.modules, name, module)
    for module, name in (
            (installs, 'check_install_package'),
            (model_installs, 'check_install_baby'),
            (model_installs, 'check_install_tapir'),
            (model_installs, 'check_install_trackastra'),
            (torch_utils, 'check_install_torch')):
        monkeypatch.setattr(module, name, lambda *args, **kwargs: None)
    models_path = tmp_path / 'models'
    models_path.mkdir()
    np.save(
        models_path / 'tapir_checkpoint.npy',
        np.array({'params': {}, 'state': {}}, dtype=object), allow_pickle=True
    )
    monkeypatch.setattr(
        downloads, 'get_model_path',
        lambda name, create_temp_dir=True: (None, str(models_path))
    )
    monkeypatch.setattr(downloads, 'download_model', lambda name: True)

    def isFakeImported(name):
        return name == 'cellacdc.models.DeepSea' or any(
            name == f'cellacdc.trackers.{tracker}'
            or name.startswith(f'cellacdc.trackers.{tracker}.')
            or name.startswith('cellacdc.models.DeepSea.')
            for tracker in FAKED_TRACKERS
        )

    # Imported before (real packages): imported again on the fakes
    for name in [name for name in sys.modules if isFakeImported(name)]:
        monkeypatch.delitem(sys.modules, name)
    yield calls
    for name in [name for name in sys.modules if isFakeImported(name)]:
        del sys.modules[name]


@pytest.fixture
def tracker_calls(monkeypatch):
    """What `TrackRunner` prepares (`_Tracker`: tracker module, init and
    track parameters) and passes to `core_segmentation.tracker_track`
    (parameters, intensity image), and the progress the trackers emit on
    the run's signals."""
    calls = _Recorder()
    Tracker = segmentation_runners._Tracker

    def recordingTracker(module, init_kwargs, track_kwargs):
        calls.add('prepared', init_kwargs=init_kwargs, track_kwargs=track_kwargs)
        return Tracker(module, init_kwargs, track_kwargs)

    track = core_segmentation.tracker_track

    def recordingTrack(segm_data, tracker, track_params, intensity_img=None, **kwargs):
        calls.add(
            'track', segm=segm_data.copy(), kwargs=dict(track_params),
            image=intensity_img,
        )
        return track(segm_data, tracker, track_params, intensity_img=intensity_img, **kwargs)

    class RecordingSignal(cli.HeadlessSignal):
        def emit(self, *args):
            calls.add('emit', args=args)

    monkeypatch.setattr(segmentation_runners, '_Tracker', recordingTracker)
    monkeypatch.setattr(core_segmentation, 'tracker_track', recordingTrack)
    monkeypatch.setattr(cli, 'HeadlessSignal', RecordingSignal)
    return calls


def _tracker_ini(name, **values):
    """Settings of a Track card as the tracker's parameters dialog saves
    them (`entireRecipeConfigPars`: `str` of each value, the defaults
    unless in `values`); with the parameters that the tracker should get."""
    module = segm_models.import_tracker_module(name)
    init_params, track_params = segm_models.getTrackerArgSpec(module, realTime=False)
    lines, expected = [], {}
    for section, params in (('init', init_params), ('segment', track_params)):
        lines.append(f'[{name}.{section}]')
        expected[section] = {}
        for param in params:
            if _types.is_widget_not_required(param):
                continue
            value = values.get(param.name, param.default)
            if param.name in values:
                # Else the runner could ignore the setting unnoticed
                assert value != param.default, param.name
            if param.type in (int, float):
                # The dialog's spin boxes and number fields
                value = param.type(value)
            lines.append(f'{param.name} = {value}')
            expected[section][param.name] = value
    return '\n'.join(lines) + '\n', expected


def _assert_same_values(actual, expected):
    """Equal values, numbers and booleans not as text (e.g. '256')."""
    assert actual == expected
    for name, value in expected.items():
        assert isinstance(actual[name], str) == isinstance(value, str), name


def _tracked_position(tmp_path, SizeT=3):
    """A Position with the untracked video of `_untracked_video` and a
    'phase' image bright on its objects."""
    video = _untracked_video()[:SizeT]
    phase = np.where(video > 0, 900, 10).astype(np.uint16)
    exp_path = str(tmp_path / 'exp')
    images_path = write_position(
        exp_path, SizeT=SizeT, channels={'phase': phase}, segms={'segm': video}
    )
    return exp_path, images_path, video, phase


def _run_track_card(tmp_path, name, content, with_image):
    """Input segmentation (and image to input 2) -> Track -> Save
    segmentation; return (tracked, saved table or None, run log, input
    video, image)."""
    exp_path, images_path, video, phase = _tracked_position(tmp_path)
    cards = {
        0: _image_input('input_segmentation', 'segm'),
        1: ('track', content, name),
        2: ('save_segmentation', {'end_name': 'tracked'}),
    }
    lines = [((0, 0), (1, 0)), ((1, 0), (2, 0))]
    if with_image:
        cards[3] = _image_input('input_image', 'phase')
        lines.append(((3, 0), (1, 1)))
    save_dir = write_workflow(
        str(tmp_path / 'workflow'), cards, lines, {exp_path: ['Position_1']}
    )
    logs = run_workflow(save_dir)
    tracked = _load_segm(images_path, 'tracked')
    csv_path = os.path.join(images_path, f'{BASENAME}acdc_output_tracked.csv')
    table = None
    if os.path.exists(csv_path):
        table = pd.read_csv(csv_path).set_index(['frame_i', 'Cell_ID'])
    return tracked, table, logs, video, phase


def _expected_tracked(video, ID_a, ID_b):
    """`video` with the object at (4, 4) as `ID_a` and the one at (8, 10)
    as `ID_b` in every frame."""
    expected = np.zeros_like(video)
    for frame_i, lab in enumerate(video):
        expected[frame_i][lab == lab[4, 4]] = ID_a
        expected[frame_i][lab == lab[8, 10]] = ID_b
    return expected


def _check_table(table, tracked, column):
    """One row per tracked object with its centroid (`int`, as the
    trackers' tables have it), and the annotation `column`."""
    rows = [
        (frame_i, obj.label, int(obj.centroid[1]), int(obj.centroid[0]))
        for frame_i, lab in enumerate(tracked)
        for obj in skimage.measure.regionprops(lab)
    ]
    assert list(table.index) == [row[:2] for row in rows]
    assert table['x_centroid'].tolist() == [row[2] for row in rows]
    assert table['y_centroid'].tolist() == [row[3] for row in rows]
    assert column in table.columns


# {tracker: (parameters edited in the card, takes the intensity image,
# (ID of the object at (4, 4), ID of the one at (8, 10)), a column of its
# annotation table (None: no table), reports progress on the signals)}
TRACKERS = {
    'BABY': ({'resegment_data': False, 'parallel': True}, True, (1, 2), None, True),
    'CellACDC_2steps': (
        {'lost_IDs_search_range': 3, 'annotate_objects_tracked_second_step': False},
        False, (1, 2), None, True
    ),
    'CellACDC_normal_division': (
        {'IoA_thresh': 0.5}, False, (1, 2), 'generation_num_tree', True
    ),
    'DeepSea': ({'min_size': 3}, True, (1, 2), 'generation_num', True),
    'TAPIR': ({'max_distance': 4}, True, (5, 7), None, False),
    'Trackastra': (
        {'linking_mode': 'ilp', 'pretrained_model_name': 'ctc'},
        True, (1, 2), 'generation_num_tree', False
    ),
    'trackpy': ({'search_range_unit': 'pixels', 'memory': 1}, False, (1, 2), None, True),
    'YeaZ': ({}, False, (1, 2), None, True),
}


def test_every_tracker_is_tested():
    """The Cell-ACDC tracker (JSON settings of its own window) and
    BayesianTracker are tested below, delta in
    test_workflow_delta_tracker.py."""
    assert set(segm_models.get_list_of_trackers()) == {
        *TRACKERS, 'CellACDC', 'BayesianTracker', 'delta'
    }


@pytest.mark.parametrize('name', [
    # 0.5 s (scikit-learn)
    pytest.param(name, marks=pytest.mark.slow) if name == 'YeaZ' else name
    for name in TRACKERS
])
def test_tracker_through_the_card(tmp_path, fake_trackers, tracker_calls, name):
    """The card's INI settings (as the tracker's dialog saves them) cast
    with the tracker's argument specs, the run's signals and the intensity
    image of input 2 (if the tracker takes one) passed to the tracker; its
    tracked segmentation and its table saved by Save segmentation."""
    edited, with_image, (ID_a, ID_b), column, reports = TRACKERS[name]
    content, expected = _tracker_ini(name, **edited)
    # Every edited setting is a parameter of the tracker
    assert set(edited) <= {*expected['init'], *expected['segment']}
    tracked, table, logs, video, phase = _run_track_card(
        tmp_path, name, content, with_image
    )

    [prepared] = tracker_calls['prepared']
    _assert_same_values(prepared['init_kwargs'], expected['init'])
    _assert_same_values(prepared['track_kwargs'], expected['segment'])
    [track] = tracker_calls['track']
    assert isinstance(track['kwargs'].pop('signals'), cli.KernelCliSignals)
    assert track['kwargs'] == expected['segment']
    assert np.array_equal(track['segm'], video)
    if with_image:
        assert np.array_equal(track['image'], phase)
    else:
        assert track['image'] is None
    assert bool(tracker_calls.get('emit')) == reports

    assert tracked.dtype == np.uint32
    assert np.array_equal(tracked, _expected_tracked(video, ID_a, ID_b))
    if column is None:
        assert table is None
    else:
        _check_table(table, tracked, column)


def test_tapir_saves_no_napari_tracks(
        tmp_path, fake_trackers, tracker_calls, monkeypatch
    ):
    """Workflows give trackers no export path: TAPIR's "save napari tracks"
    would write tapir_napari_tracks.csv into the current folder, so the
    Track card turns it off."""
    monkeypatch.chdir(tmp_path)
    content, _ = _tracker_ini('TAPIR', save_napari_tracks=True)
    _run_track_card(tmp_path, 'TAPIR', content, with_image=True)
    [prepared] = tracker_calls['prepared']
    assert prepared['track_kwargs']['save_napari_tracks'] is False
    assert not os.path.exists(tmp_path / 'tapir_napari_tracks.csv')


@pytest.mark.parametrize('with_image', [True, False])
def test_bayesian_tracker_through_the_card(tmp_path, fake_trackers, tracker_calls, with_image):
    """BayesianTracker (JSON settings of its own window): the volume text
    as btrack's tuple, the model file, the optional intensity image (None
    without input 2: its `track` has no default)."""
    model_path = tmp_path / 'config.json'
    model_path.write_text('{}')
    content = {
        'model_path': str(model_path), 'features': ['area'], 'verbose': False,
        'optimize': True, 'max_search_radius': 50,
        'volume': '(0, 14), (0, 12)', 'step_size': 100,
        'update_method': 'APPROXIMATE',
    }
    tracked, table, logs, video, phase = _run_track_card(
        tmp_path, 'BayesianTracker', content, with_image
    )
    [prepared] = tracker_calls['prepared']
    volume = ((0, 14), (0, 12), (-1e5, 1e5))
    assert prepared['init_kwargs'] == {**content, 'volume': volume}
    [track] = tracker_calls['track']
    assert track['kwargs'].keys() == ({'signals'} if with_image else {'signals', 'image'})
    [objects] = fake_trackers['segmentation_to_objects']
    assert objects['properties'] == ('area',)
    if with_image:
        assert np.array_equal(track['image'], phase)
        assert np.array_equal(objects['intensity_image'][:, 0], phase)
    else:
        assert objects['intensity_image'] is None
    assert fake_trackers['track'] == [{'step_size': 100, 'volume': volume}]
    assert fake_trackers['optimize'] == [{}]
    assert fake_trackers['configure_from_file'] == [{'path': str(model_path)}]
    # Its progress texts reach the log
    assert 'Running BayesianTracker...' in logs
    assert np.array_equal(tracked, _expected_tracked(video, 1, 2))
    assert table is None


def test_track_card_errors(tmp_path, fake_trackers, monkeypatch):
    """Failed downloads, invalid BayesianTracker settings, input refused
    by the tracker's `validate_input` (Trackastra: frames without objects)
    and outputs of another shape stop the run; the output declares a
    table except for the Cell-ACDC tracker."""
    runner = segmentation_runners.TrackRunner()
    context = _context()
    monkeypatch.setattr(downloads, 'download_model', lambda name: False)
    with pytest.raises(WorkflowError, match='downloading the files of the trackpy tracker failed'):
        runner.prepare(_card('track', {}, choice='trackpy'), context)
    monkeypatch.setattr(downloads, 'download_model', lambda name: True)

    model_path = tmp_path / 'config.json'
    model_path.write_text('{}')
    for content, match in (
            ({'volume': '(0, 14)', 'model_path': str(model_path)}, 'x and y'),
            ({'volume': '(0, 14), (0, 12)', 'model_path': str(tmp_path / 'no.json')},
             'model file of card 3 .* does not exist')):
        with pytest.raises(WorkflowError, match=match):
            runner.prepare(_card('track', content, choice='BayesianTracker'), context)

    video = _untracked_video()
    video[1] = 0
    segm = execution_data.WorkflowData('segm', video[:, np.newaxis])
    image = execution_data.WorkflowData('img', np.ones_like(segm.data))
    content, _ = _tracker_ini('Trackastra')
    card = _card('track', segmentation_runners.read_ini(
        _write(tmp_path / 'trackastra.ini', content)
    ), inputs=(0, 1), choice='Trackastra')
    assert runner.prepare(card, context)
    with pytest.raises(WorkflowError, match=r'(?s)card 3 .* cannot track Position_1: .*\[2\]'):
        runner.run(card, {0: segm, 1: image}, POSITION, context)
    runner.release(card, context)

    module = types.SimpleNamespace(tracker=lambda: types.SimpleNamespace(
        track=lambda segm_video, signals=None: segm_video[:1]
    ))
    context.resources['3'] = segmentation_runners._Tracker(module, {}, {})
    card = _card('track', {}, choice='other')
    with pytest.raises(WorkflowError, match=r'returned \(1, 12, 14\) for the segmentation of shape \(3, 12, 14\)'):
        runner.run(card, {0: segm}, POSITION, context)

    meta = execution_data.Meta('segm', 3, 1)
    for choice, annotated in ((None, False), ('CellACDC', False), ('trackpy', True)):
        out = runner.output_meta(_card('track', {}, choice=choice), {0: meta}, None)[0]
        assert (out.table, out.cell_cycle) == (annotated, annotated)


# ---------------------------------------------------------------------------
# Set measurements (measurements.py): every measurement family
# ---------------------------------------------------------------------------

ALL_FAMILIES_INI = """\
[Input 1]
Input 1_mean = Yes
Input 1_median = Yes
Input 1_amount_autoBkgr = Yes
Input 1_autoBkgr_bkgrVal_median = Yes
Input 1_mymax = Yes
Input 1_double = Yes
Input 1_spread = Yes

[Input 2]
Input 2_max = Yes
Input 2_sum = Yes

[Physical measurements]
cell_area_pxl = Yes
cell_area_um2 = Yes
cell_vol_vox = Yes
cell_vol_fl = Yes
velocity_pixel = Yes
velocity_um = Yes

[Morphological properties]
solidity = Yes
eccentricity = Yes
major_axis_length = Yes
extent = Yes

[Channel indipendent custom measurements]
both_means = Yes

[Mixed channels combined measurements]
ratio = Yes
"""

COMBINED_EQUATIONS = """\
[equations]
Input 1_double = `Input 1_mean` * 2

[mixed_channels_equations]
ratio = `Input 1_mean` / `Input 2_mean`

[channelLess_equations]
spread = _max - _min;_max,_min
"""


def test_set_measurements_of_every_family(tmp_path, monkeypatch):
    """Size (also physical units and velocity), morphology (regionprops),
    intensity of each input channel, background, custom (per channel and
    channel independent) and combined (channel, channel-less, mixed
    channels) measurements of two input images, saved with the
    segmentation; compared with numpy/scikit-image."""
    metrics_path = tmp_path / 'acdc-metrics'
    metrics_path.mkdir()
    (metrics_path / 'combine_metrics.ini').write_text(COMBINED_EQUATIONS)
    monkeypatch.setattr(measurements, 'acdc_metrics_path', str(metrics_path))
    monkeypatch.setattr(measurements, 'get_custom_metrics_func', lambda: {
        'mymax': lambda signal, autoBkgr, dataPrepBkgr: signal.max()
    })
    monkeypatch.setattr(
        measurements, 'get_channel_indipendent_custom_metrics_func', lambda: {
            'both_means': lambda signals, autoBkgrs, dataPrepBkgrs: sum(
                signal.mean() for signal in signals.values()
            )
        }
    )
    rng = np.random.default_rng(5)
    gfp = rng.integers(0, 1000, (2, 12, 14)).astype(np.uint16)
    mcherry = rng.integers(0, 1000, (2, 12, 14)).astype(np.uint16)
    segm = np.zeros((2, 12, 14), np.uint32)
    segm[:, 2:6, 2:5] = 1
    segm[0, 7:10, 8:12] = 2
    segm[1, 8:11, 9:13] = 2
    exp_path = str(tmp_path / 'exp')
    images_path = write_position(
        exp_path, channels={'GFP': gfp, 'mCherry': mcherry},
        segms={'segm': segm},
    )
    save_dir = write_workflow(
        str(tmp_path / 'workflow'),
        {
            0: _image_input('input_segmentation', 'segm'),
            1: _image_input('input_image', 'GFP'),
            2: _image_input('input_image', 'mCherry'),
            3: ('set_measurements', ALL_FAMILIES_INI),
            4: ('save_segmentation', {'end_name': 'measured'}),
        },
        [((0, 0), (3, 0)), ((1, 0), (3, 1)), ((2, 0), (3, 2)),
         ((0, 0), (4, 0)), ((3, 0), (4, 1))],
        {exp_path: ['Position_1']},
    )
    run_workflow(save_dir)
    df = pd.read_csv(
        os.path.join(images_path, f'{BASENAME}acdc_output_measured.csv')
    ).set_index(['frame_i', 'Cell_ID'])

    centroids = {}
    for frame_i, lab in enumerate(segm):
        background = np.median(gfp[frame_i][lab == 0])
        for obj in skimage.measure.regionprops(lab):
            row = df.loc[(frame_i, obj.label)]
            signal1 = gfp[frame_i][obj.slice][obj.image]
            signal2 = mcherry[frame_i][obj.slice][obj.image]
            vol_vox, vol_fl = measure_rotational_volume(obj)
            expected = {
                'Input 1_mean': signal1.mean(),
                'Input 1_median': np.median(signal1),
                'Input 1_autoBkgr_bkgrVal_median': background,
                'Input 1_amount_autoBkgr': (signal1.mean() - background) * obj.area,
                'Input 1_mymax': signal1.max(),
                'Input 1_double': signal1.mean() * 2,
                'Input 1_spread': float(signal1.max()) - signal1.min(),
                'Input 2_max': signal2.max(),
                'Input 2_sum': signal2.sum(),
                'cell_area_pxl': obj.area,
                'cell_area_um2': obj.area * 0.25,
                'cell_vol_vox': vol_vox,
                'cell_vol_fl': vol_fl,
                'solidity': obj.solidity,
                'eccentricity': obj.eccentricity,
                'major_axis_length': obj.axis_major_length,
                'extent': obj.extent,
                'both_means': signal1.mean() + signal2.mean(),
                'ratio': signal1.mean() / signal2.mean(),
            }
            for column, value in expected.items():
                assert row[column] == pytest.approx(value), column
            centroids[(frame_i, obj.label)] = np.array(obj.centroid)
    for ID in (1, 2):
        shift = np.linalg.norm(centroids[(1, ID)] - centroids[(0, ID)])
        assert df.loc[(1, ID), 'velocity_pixel'] == pytest.approx(shift)
        assert df.loc[(1, ID), 'velocity_um'] == pytest.approx(shift * 0.5)


def test_set_measurements_of_channels_that_are_not_inputs(tmp_path):
    """Channels of the selection must be the card's inputs ("Input n")."""
    exp_path = str(tmp_path / 'exp')
    images_path = write_position(exp_path)
    card = _card('set_measurements', {
        'selection_mapper': {'GFP': {'GFP_mean': 'Yes'}}
    })
    segm = execution_data.WorkflowData('segm', np.ones((2, 1, 12, 14), np.uint32))
    with pytest.raises(WorkflowError, match='measures "GFP", which is not one of its inputs'):
        execution_engine.card_runners()['set_measurements'].run(
            card, {0: segm}, execution_data.Position(images_path), _context()
        )


def measure_rotational_volume(obj):
    """(voxels, fl) of the rotational volume of a 2D object with the
    pixel size of `write_position` (0.5 um)."""
    from cellacdc import measure
    return measure.rotational_volume(obj, PhysicalSizeY=0.5, PhysicalSizeX=0.5)


# ---------------------------------------------------------------------------
# Save and Preview cards (saving.py, preview.py)
# ---------------------------------------------------------------------------

def test_save_and_preview_cards_have_no_outputs(tmp_path):
    """Save cards without a file name are refused; the save and preview
    cards have no outputs, and runs skip the Preview card."""
    exp_path = str(tmp_path / 'exp')
    images_path = write_position(exp_path)
    position = execution_data.Position(images_path)
    image = execution_data.WorkflowData('img', np.zeros((2, 1, 12, 14), np.uint16))
    for runner in (saving_runners.SaveImageRunner(), saving_runners.SaveSegmentationRunner()):
        card = _card(runner.card_key, {'end_name': ''})
        assert runner.output_meta(card, {}, position) == {}
        data = image if runner.card_key == 'save_image' else dataclasses.replace(
            image, kind='segm'
        )
        with pytest.raises(WorkflowError, match='card 3 .* has no file name'):
            runner.run(card, {0: data}, position, _context())
    runner = preview_runners.PreviewRunner()
    assert runner.runs is False
    assert runner.output_meta(_card('preview', {}), {}, position) == {}
