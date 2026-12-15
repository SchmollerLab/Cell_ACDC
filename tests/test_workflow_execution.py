"""Workflow execution (`cellacdc.workflow_gui.execution`, spec: package
docstring): saved workflow folders (written here without the GUI) run on
synthetic Positions, card by card, and the files they save."""
import json
import os
from unittest import mock

import numpy as np
import pandas as pd
import pytest
import skimage
import skimage.exposure
import skimage.filters
import skimage.io

from cellacdc import config, load
from cellacdc.workflow_gui.execution import data as execution_data
from cellacdc.workflow_gui.execution import engine as execution_engine

pytestmark = pytest.mark.core

BASENAME = 'exp_s01_'


def write_position(
        exp_path, pos=1, SizeT=2, SizeZ=1, shape=(12, 14),
        channels={'phase': None}, segms={'segm': None}
    ):
    """Write a Position: channel images (random uint16 unless given),
    segmentations (two squares unless given), metadata.csv. Return its
    Images folder."""
    images_path = os.path.join(exp_path, f'Position_{pos}', 'Images')
    os.makedirs(images_path)
    rng = np.random.default_rng(pos)
    leading = tuple(size for size in (SizeT, SizeZ) if size > 1)
    for channel, img in channels.items():
        if img is None:
            img = rng.integers(0, 1000, (*leading, *shape), dtype=np.uint16)
        skimage.io.imsave(
            os.path.join(images_path, f'{BASENAME}{channel}.tif'), img,
            check_contrast=False
        )
    for endname, segm in segms.items():
        if segm is None:
            segm = np.zeros(((SizeT,) if SizeT > 1 else ()) + tuple(shape), np.uint32)
            segm[..., 2:5, 2:5] = 1
            segm[..., 7:10, 8:12] = 2
        np.savez_compressed(
            os.path.join(images_path, f'{BASENAME}{endname}.npz'), segm
        )
    pd.DataFrame({
        'Description': ['SizeT', 'SizeZ', 'basename', 'PhysicalSizeX',
                        'PhysicalSizeY', 'PhysicalSizeZ', 'TimeIncrement'],
        'values': [SizeT, SizeZ, BASENAME, 0.5, 0.5, 1.0, 60.0],
    }).to_csv(os.path.join(images_path, f'{BASENAME}metadata.csv'), index=False)
    return images_path


def write_workflow(save_dir, cards, lines, selectedExpPaths):
    """Write a workflow folder as the window saves it.

    Args:
        cards (dict): {card_id: (card_key, content)}; content is a dict
            (saved as JSON) or a str (saved as .ini).
        lines (list): [((from_id, from_port), (to_id, to_port)), ...].
        selectedExpPaths (dict): {experiment folder: [Position folders]}.
    """
    os.makedirs(save_dir, exist_ok=True)
    main_cards = {}
    for card_id, (card_key, content) in cards.items():
        save_path = f'{card_id}_{card_key}'
        if isinstance(content, str):
            with open(os.path.join(save_dir, f'{save_path}.ini'), 'w') as file:
                file.write(content)
        else:
            with open(os.path.join(save_dir, f'{save_path}.json'), 'w') as file:
                json.dump(content, file)
        main_cards[str(card_id)] = {
            'kind': card_key.replace('_', ' ').capitalize(),
            'card_key': card_key,
            'position': {'x': 0, 'y': 0},
            'save_path': save_path,
        }
    main = {
        'cards': main_cards,
        'lines': [
            {'from': {'card_id': start[0], 'port': start[1]},
             'to': {'card_id': end[0], 'port': end[1]}}
            for start, end in lines
        ],
        'selectedExpPaths': selectedExpPaths,
    }
    with open(os.path.join(save_dir, 'main.json'), 'w') as file:
        json.dump(main, file)
    return save_dir


def run_workflow(save_dir, **kwargs):
    """Read and run the workflow; return the log lines."""
    lines = []
    context = execution_engine.RunContext(logger_func=lines.append, **kwargs)
    execution = execution_engine.WorkflowExecution(
        execution_engine.Workflow(save_dir), context=context
    )
    try:
        assert execution.prepare()
        execution.run()
    finally:
        execution.release()
    return lines


@pytest.mark.parametrize('SizeT, SizeZ, shape, expected', [
    (1, 1, (5, 6), (1, 1, 5, 6)),
    (3, 1, (3, 5, 6), (3, 1, 5, 6)),
    (1, 4, (4, 5, 6), (1, 4, 5, 6)),
    (3, 4, (3, 4, 5, 6), (3, 4, 5, 6)),
])
def test_to_tzyx(SizeT, SizeZ, shape, expected):
    arr = np.zeros(shape)
    tzyx = execution_data.to_tzyx(arr, SizeT, SizeZ)
    assert tzyx.shape == expected
    assert execution_data.squeeze_tzyx(tzyx).shape == shape


def test_to_tzyx_refuses_shapes_not_fitting_the_metadata():
    with pytest.raises(execution_data.WorkflowError, match='SizeT = 2'):
        execution_data.to_tzyx(np.zeros((3, 5, 6)), 2, 1)
    with pytest.raises(execution_data.WorkflowError):
        execution_data.to_tzyx(np.zeros((5, 6, 3)), 1, 1)  # RGB
    # A 2D segmentation of z-stack images
    segm = execution_data.segm_to_tzyx(np.zeros((2, 5, 6)), 2, 4)
    assert segm.shape == (2, 1, 5, 6)


def test_inputs_saved_as_new_files(tmp_path):
    """Input image -> Save image, input segmentation -> Save segmentation:
    the files get the names of the other modules and the same data."""
    exp_path = str(tmp_path / 'exp')
    images_path = write_position(exp_path)
    save_dir = write_workflow(
        str(tmp_path / 'workflow'),
        {
            0: ('input_image', {'selected_value': 'phase', 'metadata_state': {}}),
            1: ('save_image', {'end_name': 'copy'}),
            2: ('input_segmentation', {'selected_value': 'segm', 'metadata_state': {}}),
            3: ('save_segmentation', {'end_name': 'copy'}),
        },
        [((0, 0), (1, 0)), ((2, 0), (3, 0))],
        {exp_path: ['Position_1']},
    )
    run_workflow(save_dir)

    phase = load.load_image_file(os.path.join(images_path, f'{BASENAME}phase.tif'))
    copy = load.load_image_file(os.path.join(images_path, f'{BASENAME}copy.tif'))
    assert np.array_equal(phase, copy)
    segm = np.load(os.path.join(images_path, f'{BASENAME}segm.npz'))['arr_0']
    segm_copy = np.load(os.path.join(images_path, f'{BASENAME}segm_copy.npz'))['arr_0']
    assert np.array_equal(segm, segm_copy) and segm_copy.dtype == np.uint32
    posData = load.loadData(images_path)
    posData.getBasenameAndChNames()
    assert 'copy' in posData.chNames
    metadata = pd.read_csv(
        os.path.join(images_path, f'{BASENAME}metadata.csv'), index_col=0
    )
    assert metadata.at['segm_copy_isSegm3D', 'values'] == 'False'


def test_workflow_errors_name_the_card(tmp_path):
    """Unknown cards, inputs not connected, missing channels and cycles
    stop the run with a message naming the card."""
    exp_path = str(tmp_path / 'exp')
    write_position(exp_path)
    positions = {exp_path: ['Position_1']}

    save_dir = write_workflow(
        str(tmp_path / 'unknown'), {0: ('obsolete', {})}, [], positions
    )
    with pytest.raises(execution_data.WorkflowError, match='"obsolete"'):
        execution_engine.Workflow(save_dir)

    save_dir = write_workflow(
        str(tmp_path / 'unconnected'), {0: ('save_image', {'end_name': 'x'})},
        [], positions
    )
    with pytest.raises(execution_data.WorkflowError, match='Input 1 of card 0'):
        run_workflow(save_dir)

    save_dir = write_workflow(
        str(tmp_path / 'missing'),
        {0: ('input_image', {'selected_value': 'GFP', 'metadata_state': {}}),
         1: ('save_image', {'end_name': 'x'})},
        [((0, 0), (1, 0))], positions
    )
    with pytest.raises(execution_data.WorkflowError, match='"GFP"'):
        run_workflow(save_dir)

    save_dir = write_workflow(
        str(tmp_path / 'cycle'),
        {0: ('save_image', {'end_name': 'x'}), 1: ('save_image', {'end_name': 'y'})},
        [((0, 0), (1, 0)), ((1, 0), (0, 0))], positions
    )
    with pytest.raises(execution_data.WorkflowError, match='cycle'):
        execution_engine.Workflow(save_dir)


# ---------------------------------------------------------------------------
# Image cards (images.py): combine channels, pre-processing, z-stack
# manipulation, crop
# ---------------------------------------------------------------------------

def run_image_card(
        tmp_path, card_key, content, inputs=(('input_image', 'phase'),),
        save='save_image', **position_kwargs
    ):
    """Run input cards (input n to port n) -> `card_key` -> `save` on one
    Position; return the saved array (squeezed, as Cell-ACDC reads it)."""
    exp_path = str(tmp_path / 'exp')
    images_path = write_position(exp_path, **position_kwargs)
    cards = {0: (card_key, content), 1: (save, {'end_name': 'out'})}
    lines = [((0, 0), (1, 0))]
    for port, (input_key, selection) in enumerate(inputs):
        cards[10 + port] = (
            input_key, {'selected_value': selection, 'metadata_state': {}}
        )
        lines.append(((10 + port, 0), (0, port)))
    save_dir = write_workflow(
        str(tmp_path / 'workflow'), cards, lines, {exp_path: ['Position_1']}
    )
    run_workflow(save_dir)
    filename = 'out.tif' if save == 'save_image' else 'segm_out.npz'
    return load.load_image_file(
        os.path.join(images_path, f'{BASENAME}{filename}')
    )


def combine_content(steps, formula, keep_input_data_type=False, save_as_segm=False):
    """Combine channels content: `steps` is [(name, binarize, min, max)]."""
    content = {
        str(step_n): {
            'name': name, 'channel': f'Input {step_n}', 'binarize': binarize,
            'min_val': min_val, 'max_val': max_val,
        }
        for step_n, (name, binarize, min_val, max_val) in enumerate(steps, 1)
    }
    content.update(
        formula=formula, keep_input_data_type=keep_input_data_type,
        save_as_segm=save_as_segm,
    )
    return content


def test_combine_channels_image_and_segmentation(tmp_path):
    """An image masked by a binarized segmentation, normalized over the
    whole Position: step n is input n, the segmentation is recognised by
    its type (not by its name)."""
    rng = np.random.default_rng(0)
    phase = rng.integers(0, 1000, (2, 12, 14), dtype=np.uint16)
    content = combine_content(
        [('img1', 'No', 0, 2), ('img2', 'binarize', 0, 1)], 'img1 * img2'
    )
    out = run_image_card(
        tmp_path, 'combine_channels', content,
        inputs=(('input_image', 'phase'), ('input_segmentation', 'segm')),
        channels={'phase': phase},
    )
    segm = np.zeros((2, 12, 14), bool)
    segm[:, 2:5, 2:5] = segm[:, 7:10, 8:12] = True
    img1 = skimage.exposure.rescale_intensity(phase / 65535, out_range=(0, 2))
    expected = skimage.exposure.rescale_intensity(img1 * segm, out_range=(0, 1))
    assert out.dtype == np.float32
    assert np.allclose(out, expected, atol=1e-6)


def test_combine_channels_saved_as_segmentation(tmp_path):
    """Segmentations only, kept as IDs: the objects of segmentation 1
    inside segmentation 2."""
    segm2 = np.zeros((2, 12, 14), np.uint32)
    segm2[:, 7:10, 8:12] = 5
    content = combine_content(
        [('a', 'No', 0, 1), ('b', 'binarize', 0, 1)], 'a * b',
        save_as_segm=True,
    )
    out = run_image_card(
        tmp_path, 'combine_channels', content,
        inputs=(('input_segmentation', 'segm'), ('input_segmentation', 'segm_2')),
        save='save_segmentation', segms={'segm': None, 'segm_2': segm2},
    )
    expected = np.zeros((2, 12, 14), np.uint32)
    expected[:, 7:10, 8:12] = 2
    assert out.dtype == np.uint32 and np.array_equal(out, expected)


@pytest.mark.parametrize('formula, match', [
    ("exp('__import__(\"os\")')", 'only numbers'),
    ('__import__("os").getcwd()', 'not allowed'),
    ('img1 + other', 'Missing variables'),
])
def test_combine_channels_refuses_unsafe_formulas(tmp_path, formula, match):
    """Formulas from files are checked before sympy evaluates them."""
    content = combine_content([('img1', 'No', 0, 1)], formula)
    with pytest.raises(execution_data.WorkflowError, match=match):
        run_image_card(tmp_path, 'combine_channels', content)


def test_combine_channels_errors(tmp_path):
    content = combine_content(
        [('img1', 'No', 0, 1)], 'img1', save_as_segm=True
    )
    with pytest.raises(execution_data.WorkflowError, match='some inputs are images'):
        run_image_card(tmp_path / 'segm', 'combine_channels', content)
    content = combine_content([('img1', 'No', 0, 1), ('img2', 'No', 0, 1)], '')
    with pytest.raises(execution_data.WorkflowError, match='Input 2 of card 0'):
        run_image_card(tmp_path / 'unconnected', 'combine_channels', content)


PREPROCESS_INI = (
    '[acdc.preprocess.step1]\nmethod = Gaussian Filter\nsigma = 1.0\n'
    'use_gpu = False\n\n[acdc.preprocess.metadata]\n'
    'keep_input_data_type = {keep}\n'
)


@pytest.mark.parametrize('SizeZ', [1, 3])
def test_preprocess_image_every_frame(tmp_path, SizeZ):
    """Gaussian filter of every frame (2D frames in 2D, z-stacks in 3D) as
    floats; the input image is not changed (saved after the card)."""
    exp_path = str(tmp_path / 'exp')
    images_path = write_position(exp_path, SizeZ=SizeZ)
    phase = load.load_image_file(os.path.join(images_path, f'{BASENAME}phase.tif'))
    save_dir = write_workflow(
        str(tmp_path / 'workflow'),
        {
            0: ('preprocess_image', PREPROCESS_INI.format(keep=False)),
            1: ('save_image', {'end_name': 'out'}),
            2: ('save_image', {'end_name': 'copy'}),
            10: ('input_image', {'selected_value': 'phase', 'metadata_state': {}}),
        },
        [((10, 0), (0, 0)), ((0, 0), (1, 0)), ((10, 0), (2, 0))],
        {exp_path: ['Position_1']},
    )
    recipe = execution_engine.Workflow(save_dir).cards['0'].content['recipe']
    assert recipe == [{
        'method': 'Gaussian Filter', 'kwargs': {'sigma': 1.0, 'use_gpu': False}
    }]
    run_workflow(save_dir)
    out = load.load_image_file(os.path.join(images_path, f'{BASENAME}out.tif'))
    expected = np.stack([skimage.filters.gaussian(frame, sigma=1.0) for frame in phase])
    assert out.shape == phase.shape
    assert np.allclose(out, expected, atol=1e-6)
    copy = load.load_image_file(os.path.join(images_path, f'{BASENAME}copy.tif'))
    assert np.array_equal(copy, phase)


def test_preprocess_image_keeps_the_data_type_and_inits_once(tmp_path, monkeypatch):
    """With keep_input_data_type the result is uint16 again; the steps'
    init functions run once per run, not per Position."""
    init = mock.Mock()
    monkeypatch.setitem(
        config.PREPROCESS_INIT_MAPPER, 'Gaussian Filter', {'function': init}
    )
    exp_path = str(tmp_path / 'exp')
    images_paths = [write_position(exp_path, pos=pos) for pos in (1, 2)]
    save_dir = write_workflow(
        str(tmp_path / 'workflow'),
        {
            0: ('input_image', {'selected_value': 'phase', 'metadata_state': {}}),
            1: ('preprocess_image', PREPROCESS_INI.format(keep=True)),
            2: ('save_image', {'end_name': 'out'}),
        },
        [((0, 0), (1, 0)), ((1, 0), (2, 0))],
        {exp_path: ['Position_1', 'Position_2']},
    )
    run_workflow(save_dir)
    init.assert_called_once_with(sigma=1.0, use_gpu=False)
    for images_path in images_paths:
        phase = load.load_image_file(os.path.join(images_path, f'{BASENAME}phase.tif'))
        out = load.load_image_file(os.path.join(images_path, f'{BASENAME}out.tif'))
        expected = skimage.img_as_uint(
            np.stack([skimage.filters.gaussian(frame, sigma=1.0) for frame in phase])
        )
        assert out.dtype == np.uint16 and np.array_equal(out, expected)


def zstack_content(**content):
    return {
        'expand_2d_to_3d': 'none', 'num_expand_slices': 2,
        'collapse_3d_to_2d': 'none', 'single_plane_z_slice': 1,
        'single_plane_browse_source': '', 'single_plane_browse_values': None,
        'single_plane_browse_selected_filename': '',
        'z_stack_currently_selected': None, **content
    }


ZSTACK = np.arange(2 * 3 * 4 * 5, dtype=np.uint16).reshape(2, 3, 4, 5) % 17


@pytest.mark.parametrize('content, expected', [
    ({'collapse_3d_to_2d': 'max'}, ZSTACK.max(axis=1)),
    ({'collapse_3d_to_2d': 'mean'}, ZSTACK.mean(axis=1)),
    ({'collapse_3d_to_2d': 'median'}, np.median(ZSTACK, axis=1)),
    # 1-based
    ({'collapse_3d_to_2d': 'single_plane_z_slice', 'single_plane_z_slice': 2},
     ZSTACK[:, 1]),
    # 0-based, one per frame
    ({'collapse_3d_to_2d': 'single_plane_data_prep_browse',
      'single_plane_browse_values': [2, 0]},
     np.stack([ZSTACK[0, 2], ZSTACK[1, 0]])),
    # Expanding does not apply to z-stacks
    ({'expand_2d_to_3d': 'repeat'}, ZSTACK),
])
def test_zstack_collapse(tmp_path, content, expected):
    out = run_image_card(
        tmp_path, 'zstack_manipulation', zstack_content(**content),
        SizeZ=3, shape=(4, 5), channels={'phase': ZSTACK},
    )
    assert out.shape == expected.shape
    assert np.allclose(out, expected)


def test_zstack_collapse_with_the_data_prep_z_slices(tmp_path):
    """Each frame's z-slice (0-based) and projection of the segmInfo.csv
    rows of the input's file."""
    exp_path = str(tmp_path / 'exp')
    images_path = write_position(
        exp_path, SizeZ=3, shape=(4, 5), channels={'phase': ZSTACK}
    )
    pd.DataFrame({
        'filename': [f'{BASENAME}phase'] * 2, 'frame_i': [0, 1],
        'z_slice_used_dataPrep': [2, 0],
        'which_z_proj': ['single z-slice', 'max z-projection'],
    }).to_csv(os.path.join(images_path, f'{BASENAME}segmInfo.csv'), index=False)
    save_dir = write_workflow(
        str(tmp_path / 'workflow'),
        {
            0: ('input_image', {'selected_value': 'phase', 'metadata_state': {}}),
            1: ('zstack_manipulation', zstack_content(
                collapse_3d_to_2d='single_plane_data_prep_loaded'
            )),
            2: ('save_image', {'end_name': 'out'}),
        },
        [((0, 0), (1, 0)), ((1, 0), (2, 0))],
        {exp_path: ['Position_1']},
    )
    run_workflow(save_dir)
    out = load.load_image_file(os.path.join(images_path, f'{BASENAME}out.tif'))
    assert np.array_equal(out, np.stack([ZSTACK[0, 2], ZSTACK[1].max(axis=0)]))


def test_zstack_expand_and_segmentations(tmp_path):
    """2D data is repeated over z; a z-stack segmentation collapses only
    with label-safe modes (max keeps the IDs)."""
    out = run_image_card(
        tmp_path / 'expand', 'zstack_manipulation',
        zstack_content(expand_2d_to_3d='repeat', num_expand_slices=3,
                       collapse_3d_to_2d='max'),
        channels={'phase': ZSTACK[:, 0]}, shape=(4, 5),
    )
    assert np.array_equal(out, np.repeat(ZSTACK[:, :1], 3, axis=1))

    segm = np.zeros((2, 3, 4, 5), np.uint32)
    segm[:, 0, :2, :2] = 1
    segm[:, 2, 2:, 2:] = 2
    out = run_image_card(
        tmp_path / 'segm', 'zstack_manipulation',
        zstack_content(collapse_3d_to_2d='max'),
        inputs=(('input_segmentation', 'segm'),), save='save_segmentation',
        SizeZ=3, shape=(4, 5), channels={'phase': ZSTACK}, segms={'segm': segm},
    )
    assert np.array_equal(out, segm.max(axis=1))
    with pytest.raises(execution_data.WorkflowError, match='new IDs'):
        run_image_card(
            tmp_path / 'segm_mean', 'zstack_manipulation',
            zstack_content(collapse_3d_to_2d='mean'),
            inputs=(('input_segmentation', 'segm'),), save='save_segmentation',
            SizeZ=3, shape=(4, 5), channels={'phase': ZSTACK},
            segms={'segm': segm},
        )


@pytest.mark.parametrize('content, match', [
    ({'collapse_3d_to_2d': 'single_plane_z_slice', 'single_plane_z_slice': 4},
     'z-slice 4'),
    ({'collapse_3d_to_2d': 'single_plane_data_prep_browse',
      'single_plane_browse_values': [1]}, '2 frames'),
    ({'collapse_3d_to_2d': 'single_plane_data_prep_loaded'}, 'no segmInfo.csv'),
])
def test_zstack_errors(tmp_path, content, match):
    with pytest.raises(execution_data.WorkflowError, match=match):
        run_image_card(
            tmp_path, 'zstack_manipulation', zstack_content(**content),
            SizeZ=3, shape=(4, 5), channels={'phase': ZSTACK},
        )


def write_roi_table(csv_path, rois):
    """Data prep ROI table: rois = {roi_id: (x0, x1, y0, y1, cropped)}."""
    pd.DataFrame([
        {'roi_id': roi_id, 'description': description, 'value': value}
        for roi_id, values in rois.items()
        for description, value in zip(
            ('x_left', 'x_right', 'y_top', 'y_bottom', 'cropped'), values
        )
    ]).to_csv(csv_path, index=False)


def crop_content(mode, roi_id=0, source=''):
    return {
        'crop_images_mode': mode, 'crop_browse_source': source,
        'selected_roi_id': roi_id, 'ROI_coords': None,
    }


def test_crop_images(tmp_path):
    """Images and segmentations are cropped to the selected ROI of the
    Position's data prep table or of a browsed table."""
    rng = np.random.default_rng(1)
    phase = rng.integers(0, 1000, (2, 12, 14), dtype=np.uint16)
    roi_path = str(tmp_path / 'rois.csv')
    write_roi_table(roi_path, {0: (0, 14, 0, 12, 0), 3: (2, 9, 1, 6, 0)})
    out = run_image_card(
        tmp_path / 'browse', 'crop_images',
        crop_content('crop_data_browse', roi_id=3, source=roi_path),
        channels={'phase': phase},
    )
    assert np.array_equal(out, phase[:, 1:6, 2:9])

    exp_path = str(tmp_path / 'loaded' / 'exp')
    images_path = write_position(exp_path)
    write_roi_table(
        os.path.join(images_path, f'{BASENAME}dataPrepROIs_coords.csv'),
        {0: (2, 9, 1, 6, 0)}
    )
    save_dir = write_workflow(
        str(tmp_path / 'loaded' / 'workflow'),
        {
            0: ('input_segmentation', {'selected_value': 'segm', 'metadata_state': {}}),
            1: ('crop_images', crop_content('crop_data_prep_loaded')),
            2: ('save_segmentation', {'end_name': 'out'}),
        },
        [((0, 0), (1, 0)), ((1, 0), (2, 0))],
        {exp_path: ['Position_1']},
    )
    run_workflow(save_dir)
    segm = np.load(os.path.join(images_path, f'{BASENAME}segm.npz'))['arr_0']
    out = np.load(os.path.join(images_path, f'{BASENAME}segm_out.npz'))['arr_0']
    assert np.array_equal(out, segm[:, 1:6, 2:9])


def test_crop_images_already_cropped_by_the_data_prep(tmp_path):
    """Images that the data prep cropped to the ROI are passed through;
    another size is an error."""
    exp_path = str(tmp_path / 'exp')
    images_path = write_position(exp_path, shape=(5, 7))
    roi_csv = os.path.join(images_path, f'{BASENAME}dataPrepROIs_coords.csv')
    write_roi_table(roi_csv, {0: (2, 9, 1, 6, 1)})
    save_dir = write_workflow(
        str(tmp_path / 'workflow'),
        {
            0: ('input_image', {'selected_value': 'phase', 'metadata_state': {}}),
            1: ('crop_images', crop_content('crop_data_prep_loaded')),
            2: ('save_image', {'end_name': 'out'}),
        },
        [((0, 0), (1, 0)), ((1, 0), (2, 0))],
        {exp_path: ['Position_1']},
    )
    run_workflow(save_dir)
    phase = load.load_image_file(os.path.join(images_path, f'{BASENAME}phase.tif'))
    out = load.load_image_file(os.path.join(images_path, f'{BASENAME}out.tif'))
    assert np.array_equal(out, phase)

    write_roi_table(roi_csv, {0: (2, 6, 1, 4, 1)})
    with pytest.raises(execution_data.WorkflowError, match='cropped the images'):
        run_workflow(save_dir)


@pytest.mark.parametrize('rois, free_roi, roi_id, match', [
    ({0: (2, 20, 1, 6, 0)}, False, 0, 'not inside'),
    ({0: (2, 9, 1, 6, 0)}, False, 1, 'no ROI 1'),
    (None, True, 0, 'only a free-hand ROI'),
    (None, False, 0, 'has none'),
])
def test_crop_images_errors(tmp_path, rois, free_roi, roi_id, match):
    exp_path = str(tmp_path / 'exp')
    images_path = write_position(exp_path)
    if rois is not None:
        write_roi_table(
            os.path.join(images_path, f'{BASENAME}dataPrepROIs_coords.csv'), rois
        )
    if free_roi:
        np.savez(
            os.path.join(images_path, f'{BASENAME}dataPrepFreeRoi.npz'),
            **{'2_1_8_5': np.ones((5, 7), bool)}
        )
    save_dir = write_workflow(
        str(tmp_path / 'workflow'),
        {
            0: ('input_image', {'selected_value': 'phase', 'metadata_state': {}}),
            1: ('crop_images', crop_content('crop_data_prep_loaded', roi_id)),
        },
        [((0, 0), (1, 0))],
        {exp_path: ['Position_1']},
    )
    with pytest.raises(execution_data.WorkflowError, match=match):
        run_workflow(save_dir)
