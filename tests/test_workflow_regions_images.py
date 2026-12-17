"""Regions of the image cards of the workflow execution
(`cellacdc.workflow_gui.execution.images`: combine channels, pre-processing,
z-stack manipulation, crop; rules in the runners' docstrings): a region of
a card's output evaluated through the engine equals that part of the whole
output, and the input cards are asked only what the card needs."""
import os

import numpy as np
import pandas as pd
import pytest

from cellacdc import config
from cellacdc.core import preprocessing as core_preprocessing
from cellacdc.workflow_gui.execution import data as execution_data
from cellacdc.workflow_gui.execution import engine as execution_engine
from cellacdc.workflow_gui.execution import images as image_runners  # noqa: F401
from tests.test_workflow_execution import (
    BASENAME, combine_content, crop_content, write_position, write_roi_table,
    write_workflow, zstack_content
)

pytestmark = pytest.mark.core

Region = execution_data.Region
SizeT, SizeZ, SHAPE = 3, 3, (6, 7)
RNG = np.random.default_rng(0)
ZSTACK = RNG.integers(0, 1000, (SizeT, SizeZ, *SHAPE), dtype=np.uint16)
SEGM_3D = np.zeros((SizeT, SizeZ, *SHAPE), np.uint32)
SEGM_3D[:, :2, 1:4, 1:4] = 1
SEGM_3D[1:, 1:, 2:6, 3:7] = 2
SEGM_2D = np.zeros((SizeT, *SHAPE), np.uint32)
SEGM_2D[:, 2:5, 2:6] = 7
SEGM_2D[2, 0:2, 0:3] = 3
ZSTACK_POSITION = {
    'SizeZ': SizeZ, 'channels': {'phase': ZSTACK},
    'segms': {'segm': SEGM_3D, 'segm_2d': SEGM_2D},
}
IMAGE_2D_POSITION = {'channels': {'phase': ZSTACK[:, 0]}}


def _regions(SizeZ_out):
    """Single frame + z-slice, last frame, a middle frame and last z-slice,
    two frames, everything."""
    last_z = SizeZ_out - 1
    return [
        Region((0,), (0,)), Region((SizeT - 1,)), Region((1,), (last_z,)),
        Region((0, 2), (last_z,)), Region.ALL,
    ]


def _execution(save_dir, runners=None):
    execution = execution_engine.WorkflowExecution(
        execution_engine.Workflow(save_dir, runners=runners),
        execution_engine.RunContext(logger_func=lambda line: None),
    )
    assert execution.prepare()
    return execution


def _image_card_workflow(tmp_path, card_key, content, inputs, position):
    """Input cards '10', '11', ... (input n to port n) -> card '0'; return
    (workflow folder, Images folder)."""
    exp_path = str(tmp_path / 'exp')
    images_path = write_position(exp_path, SizeT=SizeT, shape=SHAPE, **position)
    cards, lines = {0: (card_key, content)}, []
    for port, (input_key, selection) in enumerate(inputs):
        cards[10 + port] = (
            input_key, {'selected_value': selection, 'metadata_state': {}}
        )
        lines.append(((10 + port, 0), (0, port)))
    save_dir = write_workflow(
        str(tmp_path / 'workflow'), cards, lines, {exp_path: ['Position_1']}
    )
    return save_dir, images_path


def _check_regions(save_dir, images_path, asked, runners=None, spy=None):
    """Evaluate the output of card '0' whole and at each region of
    `_regions`: each part equals the whole output's subset (values and
    dtype), the input cards '1x' are asked `asked(region)` ({port:
    Region}; everything for `Region.ALL`) and card '0' outputs that
    region. `spy` (list emptied before each evaluation, or None) is
    returned per region."""
    execution = _execution(save_dir, runners)
    position = execution_data.Position(images_path)
    spied = {}
    try:
        whole = execution.evaluate(position, {('0', 0): Region.ALL})[0][('0', 0)]
        assert not whole.is_partial
        for region in _regions(whole.SizeZ):
            if spy is not None:
                spy.clear()
            results, infos = execution.evaluate(position, {('0', 0): region})
            part = results[('0', 0)]
            expected = whole.subset(region)
            assert part.region == expected.region
            assert (part.SizeT, part.SizeZ) == (whole.SizeT, whole.SizeZ)
            assert part.data.dtype == expected.data.dtype, region
            assert np.array_equal(part.data, expected.data), region
            infos = {info.card_id: info for info in infos}
            expected_asked = (
                {port: Region.ALL for port in asked(region)}
                if region == Region.ALL else asked(region)
            )
            assert {
                int(card_id) - 10: info.region for card_id, info in infos.items()
                if card_id != '0'
            } == expected_asked, region
            assert infos['0'].region == region
            if spy is not None:
                spied[region] = list(spy)
    finally:
        execution.release()
    return spied


# ---------------------------------------------------------------------------
# Pre-processing
# ---------------------------------------------------------------------------

def _per_slice(image):
    """Test step without `apply_to_all_*`: runs on each z-slice."""
    return image * 0.5 + 1


def _whole_video(image, apply_to_all_frames=True, apply_to_all_zslices=True):
    """Test step on the whole video."""
    return image - image.mean()


PREPROCESS_INI = (
    '[acdc.preprocess.step1]\nmethod = {method}\n{params}\n'
    '[acdc.preprocess.metadata]\nkeep_input_data_type = {keep}\n'
)
GAUSSIAN = ('Gaussian Filter', 'sigma = 1.0\nuse_gpu = False\n')


@pytest.mark.parametrize('position, step, keep, asked', [
    # Whole z-stacks (`apply_to_all_zslices`): all z of the frames asked
    (ZSTACK_POSITION, GAUSSIAN, False, lambda region: Region(region.frames)),
    (IMAGE_2D_POSITION, GAUSSIAN, False, lambda region: Region(region.frames)),
    (ZSTACK_POSITION, ('Per slice', ''), False, lambda region: region),
    # The whole video and the data type kept by the whole result's range
    (ZSTACK_POSITION, ('Whole video', ''), False, lambda region: Region.ALL),
    (ZSTACK_POSITION, GAUSSIAN, True, lambda region: Region.ALL),
], ids=['zstack', '2d', 'per_slice', 'whole_video', 'keep_dtype'])
def test_preprocess_image_regions(tmp_path, monkeypatch, position, step, keep, asked):
    monkeypatch.setitem(config.PREPROCESS_MAPPER, 'Per slice', {'function': _per_slice})
    monkeypatch.setitem(
        config.PREPROCESS_MAPPER, 'Whole video', {'function': _whole_video}
    )
    shapes = []
    preprocess = core_preprocessing.preprocess_video_from_recipe

    def recording(video, recipe):
        shapes.append(video.shape)
        return preprocess(video, recipe)

    monkeypatch.setattr(
        core_preprocessing, 'preprocess_video_from_recipe', recording
    )
    method, params = step
    content = PREPROCESS_INI.format(method=method, params=params, keep=keep)
    save_dir, images_path = _image_card_workflow(
        tmp_path, 'preprocess_image', content, [('input_image', 'phase')],
        position,
    )
    spied = _check_regions(
        save_dir, images_path, lambda region: {0: asked(region)}, spy=shapes
    )
    # The frames (and z-slices) given to the steps are those asked
    SizeZ_in = position.get('SizeZ', 1)
    for region, (shape,) in spied.items():
        input_region = Region.ALL if region == Region.ALL else asked(region)
        assert shape[0] == len(input_region.frame_indices(SizeT))
        if SizeZ_in > 1:
            assert shape[1] == len(input_region.z_indices(SizeZ_in))


# ---------------------------------------------------------------------------
# Z-stack manipulation
# ---------------------------------------------------------------------------

def _segmInfo(images_path, z_slices, how):
    pd.DataFrame({
        'filename': [f'{BASENAME}phase'] * len(z_slices),
        'frame_i': range(len(z_slices)), 'z_slice_used_dataPrep': z_slices,
        'which_z_proj': how,
    }).to_csv(os.path.join(images_path, f'{BASENAME}segmInfo.csv'), index=False)


def _browse_z(region):
    values = (2, 0, 1)
    return Region(region.frames, [values[f] for f in region.frame_indices(SizeT)])


def _loaded_z(region):
    """Frame 0: z-slice 2, frame 1: mean projection, frame 2: z-slice 0."""
    frames = region.frame_indices(SizeT)
    if 1 in frames:
        return Region(region.frames)
    return Region(region.frames, [{0: 2, 2: 0}[f] for f in frames])


@pytest.mark.parametrize('content, position, inputs, asked', [
    ({'collapse_3d_to_2d': 'max'}, ZSTACK_POSITION, 'input_image',
     lambda region: Region(region.frames)),
    ({'collapse_3d_to_2d': 'median'}, ZSTACK_POSITION, 'input_image',
     lambda region: Region(region.frames)),
    ({'collapse_3d_to_2d': 'max'}, ZSTACK_POSITION, 'input_segmentation',
     lambda region: Region(region.frames)),
    ({'collapse_3d_to_2d': 'single_plane_z_slice', 'single_plane_z_slice': 2},
     ZSTACK_POSITION, 'input_image', lambda region: Region(region.frames, (1,))),
    ({'collapse_3d_to_2d': 'single_plane_data_prep_browse',
      'single_plane_browse_values': [2, 0, 1]},
     ZSTACK_POSITION, 'input_image', _browse_z),
    # Mixed z-slices and projections: floats in every frame
    ({'collapse_3d_to_2d': 'single_plane_data_prep_loaded'}, ZSTACK_POSITION,
     'input_image', _loaded_z),
    ({'collapse_3d_to_2d': 'none'}, ZSTACK_POSITION, 'input_image',
     lambda region: region),
    ({'expand_2d_to_3d': 'repeat', 'num_expand_slices': 4,
      'collapse_3d_to_2d': 'max'},
     IMAGE_2D_POSITION, 'input_image', lambda region: Region(region.frames)),
    # A 2D segmentation of z-stack images
    ({'expand_2d_to_3d': 'repeat'}, ZSTACK_POSITION | {'segms': {'segm': SEGM_2D}},
     'input_segmentation', lambda region: Region(region.frames)),
], ids=['max', 'median', 'segm_max', 'single', 'browse', 'loaded', 'none',
        'expand', 'expand_segm'])
def test_zstack_manipulation_regions(tmp_path, content, position, inputs, asked):
    selection = 'phase' if inputs == 'input_image' else 'segm'
    save_dir, images_path = _image_card_workflow(
        tmp_path, 'zstack_manipulation', zstack_content(**content),
        [(inputs, selection)], position,
    )
    if content.get('collapse_3d_to_2d') == 'single_plane_data_prep_loaded':
        _segmInfo(
            images_path, [2, 0, 0],
            ['single z-slice', 'mean z-projection', 'single z-slice']
        )
    _check_regions(save_dir, images_path, lambda region: {0: asked(region)})


def test_signatures_follow_what_the_position_loaded(tmp_path):
    """A Position kept open (preview) is keyed on the segmInfo.csv and the
    metadata values it loaded, a fresh Position on the files as they are
    now; rows that saves add to metadata.csv change nothing."""
    save_dir, images_path = _image_card_workflow(
        tmp_path, 'zstack_manipulation',
        zstack_content(collapse_3d_to_2d='single_plane_data_prep_loaded'),
        [('input_image', 'phase')], ZSTACK_POSITION,
    )
    _segmInfo(images_path, [2, 0, 0], 'single z-slice')
    execution = _execution(save_dir)

    def signatures(position):
        execution.preparePosition(position)
        return execution.workflow.signatures(position)

    try:
        position = execution_data.Position(images_path)
        loaded = signatures(position)
        # As Save segmentation does (`saveMetadata`)
        metadata_path = position.posData.metadata_csv_path
        with open(metadata_path, 'a') as file:
            file.write('segm_x_isSegm3D,False\n')
        assert signatures(execution_data.Position(images_path)) == loaded

        _segmInfo(images_path, [1, 0, 0], 'single z-slice')
        assert signatures(position) == loaded
        fresh = signatures(execution_data.Position(images_path))
        assert fresh['0'] != loaded['0'] and fresh['10'] == loaded['10']
    finally:
        execution.release()


class _UnknownZRunner(execution_engine.CardRunner):
    """Test-only card 'unknown_z': `ZSTACK` (or `SEGM_3D` if
    `content['kind']` is 'segm') with a SizeZ that only running tells (as
    the 3D labels of a model)."""
    card_key = 'unknown_z'

    def output_meta(self, card, input_metas, position):
        return {0: execution_data.Meta(card.content['kind'], SizeT, None)}

    def run(self, card, inputs, position, context, region=Region.ALL):
        kind = card.content['kind']
        return {0: execution_data.WorkflowData(
            kind, SEGM_3D if kind == 'segm' else ZSTACK
        )}


@pytest.mark.parametrize('content', [
    {'collapse_3d_to_2d': 'single_plane_z_slice', 'single_plane_z_slice': 3},
    {'collapse_3d_to_2d': 'none'},
])
def test_zstack_manipulation_of_an_unknown_size_z_asks_every_z_slice(
        tmp_path, content
    ):
    exp_path = str(tmp_path / 'exp')
    images_path = write_position(exp_path, SizeT=SizeT, shape=SHAPE, **ZSTACK_POSITION)
    save_dir = write_workflow(
        str(tmp_path / 'workflow'),
        {0: ('zstack_manipulation', zstack_content(**content)),
         10: ('unknown_z', {'kind': 'img'})},
        [((10, 0), (0, 0))], {exp_path: ['Position_1']},
    )
    runners = execution_engine.card_runners() | {'unknown_z': _UnknownZRunner()}
    _check_regions(
        save_dir, images_path, lambda region: {0: Region(region.frames)},
        runners=runners,
    )


@pytest.mark.parametrize('content, segmInfo, match', [
    ({'collapse_3d_to_2d': 'single_plane_z_slice', 'single_plane_z_slice': 4},
     None, 'z-slice 4'),
    ({'collapse_3d_to_2d': 'single_plane_data_prep_browse',
      'single_plane_browse_values': [1, 0]}, None, '3 frames'),
    ({'collapse_3d_to_2d': 'single_plane_data_prep_browse',
      'single_plane_browse_values': [1, 5, 0]}, None, 'z-slice 6'),
    ({'collapse_3d_to_2d': 'single_plane_data_prep_loaded'}, None,
     'no segmInfo.csv'),
    ({'collapse_3d_to_2d': 'single_plane_data_prep_loaded'}, [0, 1],
     r'no z-slice for frames \[2\]'),
], ids=['single', 'browse_frames', 'browse_z', 'no_segmInfo', 'segmInfo_rows'])
def test_zstack_manipulation_previews_refuse_what_the_run_refuses(
        tmp_path, content, segmInfo, match
    ):
    """Errors about frames or z-slices not previewed still stop a preview
    of one frame and z-slice."""
    save_dir, images_path = _image_card_workflow(
        tmp_path, 'zstack_manipulation', zstack_content(**content),
        [('input_image', 'phase')], ZSTACK_POSITION,
    )
    if segmInfo is not None:
        _segmInfo(images_path, segmInfo, 'single z-slice')
    execution = _execution(save_dir)
    position = execution_data.Position(images_path)
    try:
        with pytest.raises(execution_data.WorkflowError, match=match):
            execution.evaluate(position, {('0', 0): Region((0,), (0,))})
    finally:
        execution.release()


# ---------------------------------------------------------------------------
# Combine channels and crop
# ---------------------------------------------------------------------------

def _pixelwise(region):
    """Segmentation output of a z-stack and a 2D segmentation."""
    return {0: region, 1: Region(region.frames)}


@pytest.mark.parametrize('steps, save_as_segm, inputs, asked', [
    ([('a', 'No', 0, 1), ('b', 'binarize', 0, 1)], True,
     ['segm', 'segm_2d'], _pixelwise),
    # Rescaled over the whole array: everything
    ([('a', 'No', 0, 2), ('b', 'binarize', 0, 1)], True,
     ['segm', 'segm_2d'], lambda region: {0: Region.ALL, 1: Region.ALL}),
    ([('a', 'No', 0, 1), ('b', 'binarize', 0, 1)], False,
     ['phase', 'segm_2d'], lambda region: {0: Region.ALL, 1: Region.ALL}),
], ids=['segm', 'segm_rescaled', 'image'])
def test_combine_channels_regions(tmp_path, steps, save_as_segm, inputs, asked):
    content = combine_content(steps, 'a * b + Max(a, 1)', save_as_segm=save_as_segm)
    save_dir, images_path = _image_card_workflow(
        tmp_path, 'combine_channels', content,
        [('input_image' if name == 'phase' else 'input_segmentation', name)
         for name in inputs],
        ZSTACK_POSITION,
    )
    _check_regions(save_dir, images_path, asked)


def test_combine_channels_with_an_unknown_size_z_asks_every_z_slice(tmp_path):
    exp_path = str(tmp_path / 'exp')
    images_path = write_position(exp_path, SizeT=SizeT, shape=SHAPE, **ZSTACK_POSITION)
    content = combine_content(
        [('a', 'binarize', 0, 1), ('b', 'No', 0, 1)], 'a * b', save_as_segm=True
    )
    save_dir = write_workflow(
        str(tmp_path / 'workflow'),
        {0: ('combine_channels', content), 10: ('unknown_z', {'kind': 'segm'}),
         11: ('input_segmentation',
              {'selected_value': 'segm', 'metadata_state': {}})},
        [((10, 0), (0, 0)), ((11, 0), (0, 1))], {exp_path: ['Position_1']},
    )
    runners = execution_engine.card_runners() | {'unknown_z': _UnknownZRunner()}
    _check_regions(
        save_dir, images_path,
        lambda region: {0: Region(region.frames), 1: Region(region.frames)},
        runners=runners,
    )


def test_crop_images_regions(tmp_path):
    roi_path = str(tmp_path / 'rois.csv')
    write_roi_table(roi_path, {2: (1, 6, 2, 5, 0)})
    save_dir, images_path = _image_card_workflow(
        tmp_path, 'crop_images',
        crop_content('crop_data_browse', roi_id=2, source=roi_path),
        [('input_image', 'phase')], ZSTACK_POSITION,
    )
    _check_regions(save_dir, images_path, lambda region: {0: region})

