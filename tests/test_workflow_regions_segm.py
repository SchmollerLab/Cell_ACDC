"""Regions of the input, segmentation and measurement cards of the workflow
execution (`CardRunner.input_regions`, partial reads of the input cards,
`cli.ComputeMeasurementsKernel.run(frames=)`): a part of a card's output
evaluated alone equals that part of the whole output, and the cards
upstream compute only what it needs."""
import os

import h5py
import numpy as np
import pandas as pd
import pytest
import skimage.measure
import tifffile

from cellacdc import cli, load, measurements
from cellacdc.core import segmentation as core_segmentation
from cellacdc.workflow_gui.execution import data as execution_data
from cellacdc.workflow_gui.execution import engine as execution_engine
from cellacdc.workflow_gui.execution import inputs as input_runners
from cellacdc.workflow_gui.execution import measurements as measurement_runners
from cellacdc.workflow_gui.execution import segmentation as segmentation_runners
from tests.test_workflow_execution import (
    BASENAME, MEASUREMENTS_INI, _FakeExecution, _fake_model_ini,
    write_position, write_workflow,
)

pytestmark = pytest.mark.core

Region = execution_data.Region
REGIONS_T = [Region((0,)), Region((1,)), Region((2,)), Region((0, 2))]
SHAPE = (16, 18)
THRESHOLDING_INI = (
    '[thresholding.segment]\ngauss_sigma = 0.0\n'
    'threshold_method = threshold_otsu\nsegment_3D_volume = {}\n'
)
VELOCITY_INI = MEASUREMENTS_INI.replace(
    'cell_area_pxl = Yes\n', 'cell_area_pxl = Yes\nvelocity_pixel = Yes\n'
)
NO_FILTERS = {
    'kwargs': {'min_solidity': None, 'min_area': None,
               'max_elongation': None, 'min_obj_no_zslices': None},
    'selected_features_range': {}, 'selected_features_group': {},
}


def _video(SizeT=3, SizeZ=1):
    """Bright squares (uint16): square 1 moves by one pixel per frame,
    square 2 disappears in the last frame, a small square 3 (2 x 2) is in
    every frame; z-slices of z-stacks differ."""
    video = np.full((SizeT, SizeZ, *SHAPE), 10, np.uint16)
    for frame_i in range(SizeT):
        video[frame_i, :, 2 + frame_i:6 + frame_i, 2:6] = 900
        if frame_i < SizeT - 1:
            video[frame_i, :, 9:13, 9:14] = 800
        video[frame_i, :, 13:15, 2:4] = 700
    video[:, :, 0, 0] += np.arange(SizeZ, dtype=np.uint16)
    return video[:, 0] if SizeZ == 1 else video


def _input_image(channel='phase'):
    return ('input_image', {'selected_value': channel, 'metadata_state': {}})


def _input_segm():
    return ('input_segmentation', {'selected_value': 'segm', 'metadata_state': {}})


def evaluate(save_dir, card_id, regions, **context):
    """{region: (output 0 of `card_id` holding `region`, {card_id:
    NodeInfo})} of one evaluation per region without cache, the first one
    of the whole output (`Region.ALL`)."""
    workflow = execution_engine.Workflow(save_dir)
    execution = execution_engine.WorkflowExecution(
        workflow, execution_engine.RunContext(
            logger_func=lambda line: None, **context
        )
    )
    assert execution.prepare()
    results = {}
    try:
        position = execution_data.Position(workflow.imagesPaths()[0])
        for region in (Region.ALL, *regions):
            outputs, infos = execution.evaluate(
                position, {(card_id, 0): region}
            )
            results[region] = (
                outputs[(card_id, 0)], {info.card_id: info for info in infos}
            )
    finally:
        execution.release()
    return results


def assert_equivalent(results):
    """Each part equals the same part of the whole output."""
    whole = results[Region.ALL][0]
    assert not whole.is_partial
    for region, (data, _) in results.items():
        expected, got = whole.subset(region), data.subset(region)
        assert (got.SizeT, got.SizeZ) == (whole.SizeT, whole.SizeZ)
        assert got.region == expected.region
        if whole.kind == 'metrics':
            pd.testing.assert_frame_equal(got.data, expected.data)
            continue
        assert got.data.dtype == expected.data.dtype
        assert np.array_equal(got.data, expected.data)
        if expected.table is None:
            assert got.table is None
        else:
            pd.testing.assert_frame_equal(got.table, expected.table)


ALL_FRAMES = (0, 1, 2)


def held(info, port=0):
    """(frames held, number of frames or table rows) of output `port` of
    a NodeInfo (of 3 frames)."""
    _, shape, _, region = info.outputs[port]
    return region.frame_indices(3), shape[0]


# --- Partial reads of the input cards ---

FULL = np.arange(3 * 4 * 6 * 7, dtype=np.uint16).reshape(3, 4, 6, 7)


def _write(path, fmt, arr):
    if fmt == 'tif':
        tifffile.imwrite(path, arr)
    elif fmt == 'tif_zlib':
        tifffile.imwrite(path, arr, compression='zlib')
    elif fmt == 'npy':
        np.save(path, arr)
    elif fmt == 'npz':
        np.savez_compressed(path, arr)
    else:
        # A leading axis of size 1, as files of other programs have
        with h5py.File(path, 'w') as h5f:
            h5f.create_dataset('data', data=arr[None], chunks=True)


@pytest.mark.parametrize('fmt, whole_read', [
    ('tif', False), ('tif_zlib', True), ('npy', False), ('h5', False),
    ('npz', True),
])
def test_partial_reads_of_the_file_formats(tmp_path, monkeypatch, fmt, whole_read):
    """Memory-mapped .npy and uncompressed .tif files and .h5 datasets are
    read in parts; compressed .tif and .npz files whole, then cut. The
    result is an array in memory (no memory map)."""
    ext = {'tif_zlib': 'tif'}.get(fmt, fmt)
    path = str(tmp_path / f'img.{ext}')
    _write(path, fmt, FULL)
    loads = []
    load_image_file = load.load_image_file

    def recordingLoad(filepath):
        loads.append(filepath)
        return load_image_file(filepath)

    monkeypatch.setattr(input_runners.load, 'load_image_file', recordingLoad)
    for region in [Region((0,)), Region((2,)), Region(None, (1,)),
                   Region((1,), (3,)), Region((0, 2), (0, 2))]:
        arr, full_tz = input_runners.read_tzyx(path, 3, 4, region)
        frames, z_slices = region.frame_indices(3), region.z_indices(4)
        assert type(arr) is np.ndarray and full_tz == (3, 4)
        assert np.array_equal(arr, FULL[list(frames)][:, list(z_slices)])
    assert len(loads) == (5 if whole_read else 0)

    arr, full_tz = input_runners.read_tzyx(path, 3, 4)
    assert np.array_equal(arr, FULL) and full_tz == (3, 4)


def test_partial_reads_of_2d_segmentations_and_shape_errors(tmp_path):
    """A 2D segmentation of a z-stack Position (`segm_to_tzyx`) and a
    single frame; a file not fitting the sizes is refused, also in parts."""
    path = str(tmp_path / 'segm.npy')
    np.save(path, FULL[:, 0])
    arr, full_tz = input_runners.read_tzyx(path, 3, 4, Region((1,)), segm=True)
    assert full_tz == (3, 1) and np.array_equal(arr, FULL[1:2, :1])
    np.save(path, FULL[:1, 0])
    arr, full_tz = input_runners.read_tzyx(path, 1, 1, Region((0,), (0,)))
    assert full_tz == (1, 1) and np.array_equal(arr, FULL[:1, :1])
    with pytest.raises(execution_data.WorkflowError, match='does not fit'):
        input_runners.read_tzyx(path, 3, 1, Region((0,)))


def test_input_cards_read_the_frames_and_z_slices_asked(tmp_path):
    """Input image (z-stack) and segmentation (2D, with its table) of the
    Position: each part equals the part of the whole, the table holds the
    rows of its frames."""
    exp_path = str(tmp_path / 'exp')
    images_path = write_position(
        exp_path, SizeT=3, SizeZ=4, shape=SHAPE,
        channels={'phase': _video(SizeZ=4)}
    )
    table = pd.DataFrame({
        'frame_i': [0, 0, 1, 1, 2, 2], 'Cell_ID': [1, 2] * 3,
        'x_centroid': [3, 10] * 3, 'y_centroid': [3, 8] * 3,
    })
    table.to_csv(os.path.join(images_path, f'{BASENAME}acdc_output.csv'), index=False)
    save_dir = write_workflow(
        str(tmp_path / 'workflow'), {0: _input_image(), 1: _input_segm()},
        [], {exp_path: ['Position_1']}
    )
    regions = [Region((1,)), Region((2,), (3,)), Region(None, (0, 2))]
    image_results = evaluate(save_dir, '0', regions)
    assert_equivalent(image_results)
    assert image_results[Region((2,), (3,))][0].data.shape == (1, 1, *SHAPE)

    segm_results = evaluate(save_dir, '1', [Region((1,)), Region((0, 2), (0,))])
    assert_equivalent(segm_results)
    part = segm_results[Region((1,))][0]
    assert part.data.shape == (1, 1, *SHAPE)
    assert set(part.table.index.get_level_values('frame_i')) == {1}

    position = execution_data.Position(images_path)
    runners = execution_engine.card_runners()
    card = execution_engine.CardSpec(
        '1', 'input_segmentation', 'Input', _input_segm()[1], None, {}
    )
    assert runners['input_segmentation'].output_meta(card, {}, position) == {
        0: execution_data.Meta('segm', 3, 1, table=True, cell_cycle=False)
    }


# --- Segment, Post-process, Track ---

def _segment_workflow(tmp_path, SizeZ=1, segment_3D_volume=False):
    """Input image (card 0) -> Segment (thresholding, card 1) -> Post-process
    (min area 5: removes square 3, card 2) -> Track (Cell-ACDC, card 3)."""
    exp_path = str(tmp_path / 'exp')
    write_position(
        exp_path, SizeT=3, SizeZ=SizeZ, shape=SHAPE,
        channels={'phase': _video(SizeZ=SizeZ)}, segms={}
    )
    postprocess = {**NO_FILTERS, 'kwargs': {**NO_FILTERS['kwargs'], 'min_area': 5}}
    return write_workflow(
        str(tmp_path / 'workflow'),
        {
            0: _input_image(),
            1: ('segment', THRESHOLDING_INI.format(segment_3D_volume),
                'Automatic thresholding'),
            2: ('postprocess_segmentation', postprocess),
            3: ('track', {'IoA_thresh': 0.4}, 'CellACDC'),
        },
        [((0, 0), (1, 0)), ((1, 0), (2, 0)), ((1, 0), (3, 0))],
        {exp_path: ['Position_1']},
    )


def test_segment_and_postprocess_compute_the_frames_asked(tmp_path):
    """Thresholding and post-processing are per frame: a frame of their
    output computes that frame only, from every z-slice of it."""
    save_dir = _segment_workflow(tmp_path)
    for card_id in ('1', '2'):
        results = evaluate(save_dir, card_id, REGIONS_T)
        assert_equivalent(results)
        for region in REGIONS_T:
            infos = results[region][1]
            assert sorted(infos) == sorted({'0', '1', card_id})
            for info in infos.values():
                assert info.region == region
                assert held(info) == (region.frames, len(region.frames))
    # Square 3 is removed by the filter
    whole = results[Region.ALL][0].data
    assert set(np.unique(whole[0])) == {0, 1, 2}


@pytest.mark.parametrize('segment_3D_volume', [True, False])
def test_segment_3d_volumes_asks_every_z_slice(tmp_path, segment_3D_volume):
    """Thresholding of z-stacks (in 3D or slice by slice, labelled in 3D
    both ways): a z-slice of a frame of the labels reads every z-slice of
    the image of that frame; the output meta tells its z-slices."""
    save_dir = _segment_workflow(
        tmp_path, SizeZ=3, segment_3D_volume=segment_3D_volume
    )
    card = execution_engine.Workflow(save_dir).cards['1']
    meta = segmentation_runners.SegmentRunner().output_meta(
        card, {0: execution_data.Meta('img', 3, 3)}, None
    )[0]
    assert meta.SizeZ == 3
    regions = [Region((1,), (2,)), Region((0, 2), (0,)), Region(None, (1,))]
    results = evaluate(save_dir, '1', regions)
    assert_equivalent(results)
    assert results[Region.ALL][0].data.shape == (3, 3, *SHAPE)
    for region in regions:
        input_info = results[region][1]['0']
        assert input_info.region == Region(region.frames)
        assert input_info.outputs[0][1] == (
            len(region.frame_indices(3)), 3, *SHAPE
        )


def test_track_reads_every_frame(tmp_path):
    save_dir = _segment_workflow(tmp_path)
    results = evaluate(save_dir, '3', REGIONS_T)
    assert_equivalent(results)
    for region in REGIONS_T:
        infos = results[region][1]
        assert infos['3'].region == region
        for card_id in ('0', '1'):
            assert infos[card_id].region == Region.ALL
            assert held(infos[card_id]) == (ALL_FRAMES, 3)


def test_model_gets_the_position_frame_or_the_whole_time_lapse(
        tmp_path, monkeypatch
    ):
    """A model segmenting frame by frame ("Reduce memory usage") gets the
    Position frame as `frame_i` and only the frames asked, also of the
    second channel; one that may segment the whole 2D time-lapse
    (`segment3DT`) reads every frame."""
    calls = []
    segment = core_segmentation.segm_model_segment

    def recordingSegment(model, image, model_kwargs, frame_i=None, **kwargs):
        calls.append((frame_i, kwargs.get('is_timelapse_model_and_data', False)))
        return segment(model, image, model_kwargs, frame_i=frame_i, **kwargs)

    monkeypatch.setattr(core_segmentation, 'segm_model_segment', recordingSegment)
    exp_path = str(tmp_path / 'exp')
    write_position(
        exp_path, SizeT=3, shape=SHAPE,
        channels={'phase': _video(), 'GFP': None}, segms={}
    )
    save_dir = write_workflow(
        str(tmp_path / 'workflow'),
        {
            0: _input_image(), 1: _input_image('GFP'),
            2: ('segment', _fake_model_ini('fake', True), 'fake'),
            3: ('segment', _fake_model_ini('fake', False), 'fake'),
        },
        [((0, 0), (2, 0)), ((1, 0), (2, 1)), ((0, 0), (3, 0))],
        {exp_path: ['Position_1']},
    )
    executions = []
    factory = lambda name: _FakeExecution(name, executions)
    region = Region((2,))
    per_frame = evaluate(
        save_dir, '2', [region], model_execution_factory=factory
    )
    assert_equivalent(per_frame)
    assert calls == [(0, False), (1, False), (2, False), (2, False)]
    for card_id in ('0', '1'):
        assert held(per_frame[region][1][card_id]) == ((2,), 1)

    calls.clear()
    whole_video = evaluate(
        save_dir, '3', [region], model_execution_factory=factory
    )
    assert_equivalent(whole_video)
    assert calls == [(None, True), (None, True)]
    assert held(whole_video[region][1]['0']) == (ALL_FRAMES, 3)
    assert held(whole_video[region][1]['3']) == (ALL_FRAMES, 3)


# --- Set measurements ---

def _measurements_workflow(tmp_path, selection=VELOCITY_INI, table=None):
    """Input image (card 0) -> Segment (thresholding, card 1) -> Set
    measurements (card 2) of the segmentation and the image; Input
    segmentation of the Position (card 3, with `table` as its
    acdc_output.csv) -> Post-process (no filter, card 4) -> Set measurements
    (card 5)."""
    exp_path = str(tmp_path / 'exp')
    video = _video()
    images_path = write_position(
        exp_path, SizeT=3, shape=SHAPE, channels={'phase': video},
        segms={'segm': np.stack([
            skimage.measure.label(frame > 100) for frame in video
        ])}
    )
    if table is not None:
        table.to_csv(
            os.path.join(images_path, f'{BASENAME}acdc_output.csv'), index=False
        )
    return write_workflow(
        str(tmp_path / 'workflow'),
        {
            0: _input_image(),
            1: ('segment', THRESHOLDING_INI.format(False), 'Automatic thresholding'),
            2: ('set_measurements', selection),
            3: _input_segm(),
            4: ('postprocess_segmentation', NO_FILTERS),
            5: ('set_measurements', selection),
        },
        [((0, 0), (1, 0)), ((1, 0), (2, 0)), ((0, 0), (2, 1)),
         ((3, 0), (4, 0)), ((4, 0), (5, 0)), ((0, 0), (5, 1))],
        {exp_path: ['Position_1']},
    )


def test_set_measurements_measures_the_frames_asked(tmp_path):
    """The kernel measures only the frames asked, from the segmentation of
    the frames around them (velocity, `disappears_before_end`) and the
    images of these frames."""
    save_dir = _measurements_workflow(tmp_path)
    results = evaluate(save_dir, '2', REGIONS_T)
    assert_equivalent(results)
    whole = results[Region.ALL][0].data
    # Square 2 disappears in frame 2, square 3 takes its ID
    assert whole['disappears_before_end'].tolist() == [0, 0, 0, 0, 0, 1, 0, 0]
    assert whole.loc[(1, 1), 'velocity_pixel'] == 1
    assert whole['Input 1_mean'].gt(0).all()
    around = {
        (0,): (0, 1), (1,): (0, 1, 2), (2,): (1, 2), (0, 2): (0, 1, 2)
    }
    for region in REGIONS_T:
        infos = results[region][1]
        assert held(infos['2']) == (
            region.frames, len(results[Region.ALL][0].subset(region).data)
        )
        segm_frames = around[region.frames]
        assert infos['1'].region == Region(segm_frames)
        assert held(infos['1']) == (segm_frames, len(segm_frames))
        # Its own frames and those of the segmentation
        assert infos['0'].region == Region(segm_frames)


def test_set_measurements_of_a_position_table(tmp_path):
    """A table (here of frame 0 only, as the main GUI saves the frames
    visited): the columns and dtypes of the measurements depend on which
    frames of it are measured, so the segmentation is measured whole."""
    table = pd.DataFrame({
        'frame_i': [0, 0, 0], 'Cell_ID': [1, 2, 3],
        'is_cell_excluded': [0] * 3, 'my_annotation': [1, 0, 1],
    })
    save_dir = _measurements_workflow(tmp_path, table=table)
    results = evaluate(save_dir, '5', [Region((0,)), Region((2,))])
    assert_equivalent(results)
    whole = results[Region.ALL][0].data
    assert {'my_annotation', 'x_centroid'} <= set(whole.columns)
    for region in (Region((0,)), Region((2,))):
        infos = results[region][1]
        assert infos['5'].region == region
        assert held(infos['5']) == (ALL_FRAMES, 8)
        assert infos['4'].region == Region.ALL
        assert held(infos['3']) == (ALL_FRAMES, 3)


def test_set_measurements_depends_on_the_user_combined_measurements(
        tmp_path, monkeypatch
    ):
    """The equations of the user's combined measurements (.ini files of
    `measurements.acdc_metrics_path`, read when the card runs) are in the
    signature of Set measurements."""
    metrics_path = tmp_path / 'acdc-metrics'
    metrics_path.mkdir()
    monkeypatch.setattr(measurements, 'acdc_metrics_path', str(metrics_path))
    save_dir = _measurements_workflow(tmp_path)
    workflow = execution_engine.Workflow(save_dir)
    position = execution_data.Position(workflow.imagesPaths()[0])
    signatures = workflow.signatures(position)
    (metrics_path / 'combine_metrics.ini').write_text(
        '[equations]\nratio = cell_area_pxl/2\n'
    )
    changed = workflow.signatures(position)
    assert {
        card_id for card_id in signatures
        if signatures[card_id] != changed[card_id]
    } == {'2', '5'}


def test_set_measurements_of_cell_cycle_annotations_measures_every_frame(
        tmp_path
    ):
    """The derived cell cycle columns depend on every frame: the
    measurements are computed whole."""
    table = pd.DataFrame({
        'frame_i': [0, 0, 0, 1, 1, 1, 2, 2], 'Cell_ID': [1, 2, 3] * 2 + [1, 2],
        'cell_cycle_stage': ['G1', 'S', 'G1', 'S', 'S', 'G1', 'S', 'G1'],
        'generation_num': [1, 2, 1, 1, 2, 1, 1, 1],
        'relative_ID': [-1, 3, -1, -1, 3, -1, -1, -1],
        'relationship': ['mother'] * 8,
        'will_divide': [0, 0, 0, 0, 1, 0, 0, 0],
    })
    save_dir = _measurements_workflow(tmp_path, table=table)
    results = evaluate(save_dir, '5', [Region((0,)), Region((2,))])
    assert_equivalent(results)
    whole = results[Region.ALL][0].data
    # Extended to the G1 frame by the kernel (`add_derived_cell_cycle_columns`)
    assert whole.loc[(0, 2), 'will_divide'] == 1
    for region in (Region((0,)), Region((2,))):
        infos = results[region][1]
        assert infos['5'].region == region
        assert held(infos['5']) == (ALL_FRAMES, 8)
        assert held(infos['3']) == (ALL_FRAMES, 3)


def test_disappears_before_end_of_frames_measured_alone():
    """With `frames` every frame is compared with the next one (also after
    an empty frame), its parents read from the loaded table if it was not
    measured; without, the frames up to the first one without rows, as
    before."""
    segm = np.zeros((4, 5, 5), np.uint32)
    segm[0, 0, 0], segm[0, 2, 2] = 1, 2
    segm[2, 0, 0], segm[2, 2, 2] = 1, 2
    segm[3, 0, 0] = 1
    rows = [(0, 1), (0, 2), (2, 1), (2, 2), (3, 1)]
    index = pd.MultiIndex.from_tuples(rows, names=['frame_i', 'Cell_ID'])
    df = pd.DataFrame({'area': 1}, index=index)
    kernel = cli.ComputeMeasurementsKernel(None, '', False)
    old = kernel._add_disappears_before_end(df, segm)['disappears_before_end']
    # Stops at frame 1 (no rows)
    assert old.tolist() == [0, 0, 0, 0, 0]
    new = kernel._add_disappears_before_end(
        df, segm, frames=(0, 2, 3)
    )['disappears_before_end']
    assert new.tolist() == [1, 1, 0, 1, 0]
    loaded = pd.DataFrame(
        {'parent_ID_tree': [2]},
        index=pd.MultiIndex.from_tuples([(3, 1)], names=['frame_i', 'Cell_ID'])
    )
    alone = kernel._add_disappears_before_end(
        df.loc[[2]], segm, frames=(2,), loaded_acdc_df=loaded
    )['disappears_before_end']
    assert alone.tolist() == [0, 0]
