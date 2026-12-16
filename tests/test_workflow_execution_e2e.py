"""End-to-end runs of whole workflows (`cellacdc.workflow_gui.execution`,
spec: package docstring) through the public entry points only: a workflow
folder written as the window saves it, run with `engine.Workflow` +
`engine.WorkflowExecution` (or `acdc -p <folder>/workflow.ini`), and the
saved files read back with the shared loaders and compared with results
computed here with numpy/scikit-image."""
import os

import numpy as np
import pandas as pd
import pytest
import skimage.filters
import skimage.io
import skimage.measure

from cellacdc import _run, load
from cellacdc.core import segmentation as core_segmentation
from cellacdc.myutils import table_utils
from cellacdc.workflow_gui.execution import data as execution_data
from cellacdc.workflow_gui.execution import engine as execution_engine
from tests.test_workflow_execution import (
    BASENAME, cliRecords, combine_content, crop_content, run_workflow,
    write_position, write_roi_table, write_workflow, zstack_content,
)

pytestmark = pytest.mark.core

# The fixture, imported for pytest
cliRecords = cliRecords

THRESHOLDING_INI = (
    '[thresholding.segment]\ngauss_sigma = 0.0\n'
    'threshold_method = threshold_otsu\nsegment_3D_volume = {volume}\n'
)
GAUSSIAN_INI = (
    '[acdc.preprocess.step1]\nmethod = Gaussian Filter\nsigma = 1.0\n'
    'use_gpu = False\n\n[acdc.preprocess.metadata]\n'
    'keep_input_data_type = False\n'
)
MEASUREMENTS_INI = (
    '[Input 1]\nInput 1_mean = Yes\n\n'
    '[Physical measurements]\ncell_area_pxl = Yes\n'
)


def image_card(selection):
    return ('input_image', {'selected_value': selection, 'metadata_state': {}})


def segm_card(selection):
    return (
        'input_segmentation', {'selected_value': selection, 'metadata_state': {}}
    )


def segment_card(volume=False):
    return ('segment', THRESHOLDING_INI.format(volume=volume), 'Automatic thresholding')


def postprocess_card(**kwargs):
    filters = dict.fromkeys(
        ('min_solidity', 'min_area', 'max_elongation', 'min_obj_no_zslices')
    )
    return ('postprocess_segmentation', {
        'kwargs': {**filters, **kwargs}, 'selected_features_range': {},
        'selected_features_group': {},
    })


TRACK_CARD = ('track', {'IoA_thresh': 0.4}, 'CellACDC')


def read_segm(images_path, end_name):
    return load.load_image_file(
        os.path.join(images_path, f'{BASENAME}segm_{end_name}.npz')
    )


def read_table(images_path, end_name):
    return load.read_acdc_df_csv(
        os.path.join(images_path, f'{BASENAME}acdc_output_{end_name}.csv'),
        index_col=['frame_i', 'Cell_ID']
    )


def read_image(images_path, end_name):
    return load.load_image_file(
        os.path.join(images_path, f'{BASENAME}{end_name}.tif')
    )


def thresholded(img):
    """Labels of the thresholding Segment card (Otsu, no smoothing)."""
    return skimage.measure.label(img > skimage.filters.threshold_otsu(img))


def check_table(table, segm, image, crop_offset=(0, 0)):
    """Rows, area, mean intensity and centroids of `table` match the
    objects of `segm` ((T, Y, X)) on `image`; centroids moved by
    `crop_offset` (y, x)."""
    expected_index = [
        (frame_i, ID) for frame_i, lab in enumerate(segm)
        for ID in np.unique(lab[lab > 0])
    ]
    assert sorted(table.index) == expected_index
    for frame_i, ID in expected_index:
        mask = segm[frame_i] == ID
        row = table.loc[(frame_i, ID)]
        assert row['cell_area_pxl'] == mask.sum()
        assert row['Input 1_mean'] == pytest.approx(image[frame_i][mask].mean())
        yc, xc = np.argwhere(mask).mean(axis=0)
        assert row['y_centroid'] == pytest.approx(yc + crop_offset[0])
        assert row['x_centroid'] == pytest.approx(xc + crop_offset[1])


# ---------------------------------------------------------------------------
# 2D chain: pre-process -> segment -> post-process -> track -> measure -> save
# ---------------------------------------------------------------------------

def moving_cells_video():
    """3 frames, 20 x 20: cells A (frames 0-2, one row lower in frame 2) and
    B, a cell C appearing in frame 1 above A (first in raster order), and a
    3 x 3 speck that the post-processing removes. Noisy intensities."""
    rng = np.random.default_rng(3)
    video = rng.integers(0, 50, (3, 20, 20)).astype(np.uint16)
    bright = rng.integers(800, 1000, (3, 20, 20)).astype(np.uint16)
    masks = np.zeros((3, 20, 20), bool)
    masks[:2, 5:10, 2:7] = True  # A
    masks[2, 6:11, 2:7] = True
    masks[:, 13:18, 9:15] = True  # B
    masks[1:, 0:4, 13:18] = True  # C
    masks[:, 16:19, 1:4] = True  # speck
    video[masks] = bright[masks]
    return video


def test_full_2d_chain_tracked_measured_and_saved(tmp_path):
    """Input image -> Pre-process (Gaussian) -> Segment (thresholding) ->
    Post-process (min area) -> Track (Cell-ACDC) -> Set measurements of the
    raw image -> Save segmentation with the table; the pre-processed image
    is saved too. IDs follow the cells over the frames."""
    exp_path = str(tmp_path / 'exp')
    video = moving_cells_video()
    images_path = write_position(
        exp_path, SizeT=3, shape=(20, 20), channels={'phase': video}, segms={}
    )
    save_dir = write_workflow(
        str(tmp_path / 'workflow'),
        {
            0: image_card('phase'),
            1: ('preprocess_image', GAUSSIAN_INI),
            2: segment_card(),
            3: postprocess_card(min_area=15),
            4: TRACK_CARD,
            5: ('set_measurements', MEASUREMENTS_INI),
            6: ('save_segmentation', {'end_name': 'tracked'}),
            7: ('save_image', {'end_name': 'smooth'}),
        },
        [
            ((0, 0), (1, 0)), ((1, 0), (2, 0)), ((2, 0), (3, 0)),
            ((3, 0), (4, 0)), ((4, 0), (5, 0)), ((0, 0), (5, 1)),
            ((4, 0), (6, 0)), ((5, 0), (6, 1)), ((1, 0), (7, 0)),
        ],
        {exp_path: ['Position_1']},
    )
    run_workflow(save_dir)

    smooth = np.stack([skimage.filters.gaussian(frame, sigma=1.0) for frame in video])
    assert np.allclose(read_image(images_path, 'smooth'), smooth, atol=1e-6)

    expected_fg = np.zeros(video.shape, bool)
    for frame_i, img in enumerate(smooth):
        lab = thresholded(img)
        for obj in skimage.measure.regionprops(lab):
            if obj.area >= 15:
                expected_fg[frame_i][lab == obj.label] = True
    segm = read_segm(images_path, 'tracked')
    assert segm.dtype == np.uint32 and segm.shape == video.shape
    assert np.array_equal(segm > 0, expected_fg)
    # The speck is gone, the cells keep their IDs
    assert not segm[:, 16:19, 1:4].any()
    assert [frame[7, 4] for frame in segm] == [1, 1, 1]
    assert [frame[15, 12] for frame in segm] == [2, 2, 2]
    # A new ID for the new cell (the tracker's choice of number)
    new_ID = segm[1, 1, 15]
    assert new_ID not in (0, 1, 2) and segm[0, 1, 15] == 0
    assert segm[2, 1, 15] == new_ID
    assert [set(np.unique(frame)) for frame in segm] == [
        {0, 1, 2}, {0, 1, 2, new_ID}, {0, 1, 2, new_ID}
    ]
    check_table(read_table(images_path, 'tracked'), segm, video)


# ---------------------------------------------------------------------------
# z-stacks
# ---------------------------------------------------------------------------

def zstack_video():
    """2 frames, 3 z-slices, 20 x 20: a cell in z-slices 0-1, another in
    z-slices 1-2 (brightest in different z-slices), noisy background."""
    rng = np.random.default_rng(5)
    video = rng.integers(0, 50, (2, 3, 20, 20)).astype(np.uint16)
    video[:, 0, 3:9, 3:9] = 600
    video[:, 1, 3:9, 3:9] = 900
    video[:, 1, 11:17, 10:17] = 500
    video[:, 2, 11:17, 10:17] = 950
    video[1, :, 3:9, 3:9] += 50
    return video


def write_segm_info(images_path, channel, z_slices, projections):
    pd.DataFrame({
        'filename': [f'{BASENAME}{channel}'] * len(z_slices),
        'frame_i': list(range(len(z_slices))),
        'z_slice_used_dataPrep': z_slices,
        'which_z_proj': projections,
    }).to_csv(os.path.join(images_path, f'{BASENAME}segmInfo.csv'), index=False)


@pytest.mark.parametrize('content, expected_2d', [
    ({'collapse_3d_to_2d': 'max'}, lambda video: video.max(axis=1)),
    ({'collapse_3d_to_2d': 'single_plane_z_slice', 'single_plane_z_slice': 2},
     lambda video: video[:, 1]),
    # segmInfo.csv: z-slice 2 (0-based) of frame 0, max projection of 1
    ({'collapse_3d_to_2d': 'single_plane_data_prep_loaded'},
     lambda video: np.stack([video[0, 2], video[1].max(axis=0)])),
], ids=['max', 'z_slice', 'data_prep'])
def test_zstack_collapsed_segmented_measured_and_saved(
        tmp_path, content, expected_2d
    ):
    """Input z-stack -> Z-stack manipulation (to 2D) -> Segment -> Set
    measurements of the 2D image -> Save segmentation: a 2D segmentation
    of the z-stack Position, measured on the collapsed image."""
    exp_path = str(tmp_path / 'exp')
    video = zstack_video()
    images_path = write_position(
        exp_path, SizeZ=3, shape=(20, 20), channels={'GFP': video}, segms={}
    )
    write_segm_info(
        images_path, 'GFP', [2, 0], ['single z-slice', 'max z-projection']
    )
    save_dir = write_workflow(
        str(tmp_path / 'workflow'),
        {
            0: image_card('GFP'),
            1: ('zstack_manipulation', zstack_content(**content)),
            2: segment_card(),
            3: ('set_measurements', MEASUREMENTS_INI),
            4: ('save_segmentation', {'end_name': 'proj'}),
        },
        [
            ((0, 0), (1, 0)), ((1, 0), (2, 0)), ((2, 0), (3, 0)),
            ((1, 0), (3, 1)), ((2, 0), (4, 0)), ((3, 0), (4, 1)),
        ],
        {exp_path: ['Position_1']},
    )
    run_workflow(save_dir)

    image_2d = expected_2d(video)
    expected = np.stack([thresholded(img) for img in image_2d])
    segm = read_segm(images_path, 'proj')
    assert segm.shape == (2, 20, 20) and np.array_equal(segm, expected)
    check_table(read_table(images_path, 'proj'), segm, image_2d)
    metadata = pd.read_csv(
        os.path.join(images_path, f'{BASENAME}metadata.csv'), index_col=0
    )
    assert metadata.at['segm_proj_isSegm3D', 'values'] == 'False'


def test_zstack_projection_expanded_back_and_3d_segmentation(tmp_path):
    """Input z-stack -> max projection -> expand to 3 z-slices -> Save
    image (a z-stack channel of the Position); the same input -> Segment
    3D volume -> Save segmentation: a 3D segmentation (isSegm3D)."""
    exp_path = str(tmp_path / 'exp')
    video = zstack_video()
    images_path = write_position(
        exp_path, SizeZ=3, shape=(20, 20), channels={'GFP': video}, segms={}
    )
    save_dir = write_workflow(
        str(tmp_path / 'workflow'),
        {
            0: image_card('GFP'),
            1: ('zstack_manipulation', zstack_content(collapse_3d_to_2d='max')),
            2: ('zstack_manipulation', zstack_content(
                expand_2d_to_3d='repeat', num_expand_slices=3
            )),
            3: ('save_image', {'end_name': 'max_repeated'}),
            4: segment_card(volume=True),
            5: ('save_segmentation', {'end_name': 'volume'}),
        },
        [
            ((0, 0), (1, 0)), ((1, 0), (2, 0)), ((2, 0), (3, 0)),
            ((0, 0), (4, 0)), ((4, 0), (5, 0)),
        ],
        {exp_path: ['Position_1']},
    )
    run_workflow(save_dir)

    repeated = read_image(images_path, 'max_repeated')
    assert repeated.shape == video.shape
    assert np.array_equal(
        repeated, np.repeat(video.max(axis=1)[:, None], 3, axis=1)
    )
    segm = read_segm(images_path, 'volume')
    assert segm.shape == video.shape
    assert np.array_equal(segm, np.stack([thresholded(vol) for vol in video]))
    assert len(np.unique(segm[0])) == 3
    metadata = pd.read_csv(
        os.path.join(images_path, f'{BASENAME}metadata.csv'), index_col=0
    )
    assert metadata.at['segm_volume_isSegm3D', 'values'] == 'True'


# ---------------------------------------------------------------------------
# Crops
# ---------------------------------------------------------------------------

def cells_video(seed=7, SizeT=2, shape=(20, 20)):
    """Three noisy cells (one in the top left corner, outside the crops of
    the crop tests) on a noisy background."""
    rng = np.random.default_rng(seed)
    video = rng.integers(0, 50, (SizeT, *shape)).astype(np.uint16)
    video[:, 5:10, 5:10] = rng.integers(800, 1000, (SizeT, 5, 5))
    video[:, 9:13, 11:14] = rng.integers(500, 700, (SizeT, 4, 3))
    video[:, 0:2, 0:2] = 900
    return video


@pytest.mark.parametrize('two_crops', [False, True], ids=['one', 'two'])
def test_crop_segment_measure_saved_in_the_whole_frame(tmp_path, two_crops):
    """Input image -> Crop (data prep ROI of the Position) [-> Crop (ROI of a
    browsed table, in the Position's frame)] -> Segment -> Set
    measurements -> Save segmentation and Save image: the files have the
    Position's frame (zeros outside the crop), the centroids of the table
    are in its coordinates."""
    exp_path = str(tmp_path / 'exp')
    video = cells_video()
    images_path = write_position(
        exp_path, shape=(20, 20), channels={'GFP': video}, segms={}
    )
    write_roi_table(
        os.path.join(images_path, f'{BASENAME}dataPrepROIs_coords.csv'),
        {0: (2, 16, 1, 15, 0)}
    )
    roi_path = str(tmp_path / 'rois.csv')
    write_roi_table(roi_path, {3: (4, 14, 3, 13, 0)})
    cards = {
        0: image_card('GFP'),
        1: ('crop_images', crop_content('crop_data_prep_loaded')),
        3: segment_card(),
        4: ('set_measurements', MEASUREMENTS_INI),
        5: ('save_segmentation', {'end_name': 'crop'}),
        6: ('save_image', {'end_name': 'GFP_crop'}),
    }
    lines = [((0, 0), (1, 0))]
    if two_crops:
        cards[2] = (
            'crop_images', crop_content('crop_data_browse', 3, roi_path)
        )
        lines.append(((1, 0), (2, 0)))
        cropped, (y0, y1, x0, x1) = 2, (3, 13, 4, 14)
    else:
        cropped, (y0, y1, x0, x1) = 1, (1, 15, 2, 16)
    lines += [
        ((cropped, 0), (3, 0)), ((3, 0), (4, 0)), ((cropped, 0), (4, 1)),
        ((3, 0), (5, 0)), ((4, 0), (5, 1)), ((cropped, 0), (6, 0)),
    ]
    save_dir = write_workflow(
        str(tmp_path / 'workflow'), cards, lines, {exp_path: ['Position_1']}
    )
    run_workflow(save_dir)

    crop = video[:, y0:y1, x0:x1]
    expected = np.zeros(video.shape, np.uint32)
    expected[:, y0:y1, x0:x1] = [thresholded(img) for img in crop]
    segm = read_segm(images_path, 'crop')
    assert np.array_equal(segm, expected)
    assert len(np.unique(segm)) == 3
    check_table(
        read_table(images_path, 'crop'), segm[:, y0:y1, x0:x1], crop,
        crop_offset=(y0, x0)
    )
    image = read_image(images_path, 'GFP_crop')
    expected_image = np.zeros_like(video)
    expected_image[:, y0:y1, x0:x1] = crop
    assert np.array_equal(image, expected_image)


# ---------------------------------------------------------------------------
# Combine channels
# ---------------------------------------------------------------------------

def test_combine_channels_of_images_and_segmentations_saved(tmp_path):
    """The input image and segmentation feed two Combine channels cards:
    `sqrt(img) * seg` (segmentation binarized) saved as an image, and the
    thresholding segmentation outside the input segmentation (`a * (1 -
    b)`) saved as a segmentation (IDs kept)."""
    exp_path = str(tmp_path / 'exp')
    video = cells_video()
    images_path = write_position(
        exp_path, shape=(20, 20), channels={'GFP': video}
    )
    input_segm = load.load_image_file(
        os.path.join(images_path, f'{BASENAME}segm.npz')
    )
    save_dir = write_workflow(
        str(tmp_path / 'workflow'),
        {
            0: image_card('GFP'),
            1: segm_card('segm'),
            2: segment_card(),
            3: ('combine_channels', combine_content(
                [('img', 'No', 0, 1), ('seg', 'binarize', 0, 1)],
                'sqrt(img) * seg',
            )),
            4: ('combine_channels', combine_content(
                [('a', 'No', 0, 1), ('b', 'binarize', 0, 1)], 'a * (1 - b)',
                save_as_segm=True,
            )),
            5: ('save_image', {'end_name': 'masked'}),
            6: ('save_segmentation', {'end_name': 'outside'}),
        },
        [
            ((0, 0), (3, 0)), ((1, 0), (3, 1)), ((0, 0), (2, 0)),
            ((2, 0), (4, 0)), ((1, 0), (4, 1)), ((3, 0), (5, 0)),
            ((4, 0), (6, 0)),
        ],
        {exp_path: ['Position_1']},
    )
    run_workflow(save_dir)

    masked = np.sqrt(video / 65535) * (input_segm > 0)
    masked = (masked - masked.min()) / (masked.max() - masked.min())
    saved = read_image(images_path, 'masked')
    assert saved.shape == video.shape
    assert np.allclose(saved, masked, atol=1e-6)

    labels = np.stack([thresholded(img) for img in video])
    expected = np.where(input_segm > 0, 0, labels).astype(np.uint32)
    segm = read_segm(images_path, 'outside')
    assert segm.dtype == np.uint32 and np.array_equal(segm, expected)
    assert segm.any()


# ---------------------------------------------------------------------------
# Fan-out, several save cards, several Positions
# ---------------------------------------------------------------------------

def test_fan_out_and_several_positions(tmp_path, monkeypatch):
    """One Segment card feeds Track, Set measurements and a Save card, on
    two Positions with different frames, sizes and cells: every card runs
    once per Position (the segmentation is computed once per frame), the
    files of each Position hold its own results."""
    calls = []
    segment = core_segmentation.segm_model_segment

    def countingSegment(model, image, model_kwargs, **kwargs):
        calls.append(image.shape)
        return segment(model, image, model_kwargs, **kwargs)

    monkeypatch.setattr(core_segmentation, 'segm_model_segment', countingSegment)
    exp_path = str(tmp_path / 'exp')
    videos = {1: cells_video(seed=1), 2: cells_video(seed=2, SizeT=3, shape=(16, 18))}
    videos[2][:, 12:15, 2:6] = 999
    images_paths = {
        pos: write_position(
            exp_path, pos=pos, SizeT=video.shape[0], shape=video.shape[1:],
            channels={'GFP': video}, segms={}
        )
        for pos, video in videos.items()
    }
    save_dir = write_workflow(
        str(tmp_path / 'workflow'),
        {
            0: image_card('GFP'),
            1: segment_card(),
            2: TRACK_CARD,
            3: ('set_measurements', MEASUREMENTS_INI),
            4: ('save_segmentation', {'end_name': 'raw'}),
            5: ('save_segmentation', {'end_name': 'tracked'}),
            6: ('save_segmentation', {'end_name': 'measured'}),
            7: ('save_image', {'end_name': 'GFP_copy'}),
        },
        [
            ((0, 0), (1, 0)), ((1, 0), (2, 0)), ((1, 0), (3, 0)),
            ((0, 0), (3, 1)), ((1, 0), (4, 0)), ((2, 0), (5, 0)),
            ((1, 0), (6, 0)), ((3, 0), (6, 1)), ((0, 0), (7, 0)),
        ],
        {exp_path: ['Position_1', 'Position_2']},
    )
    progress = []
    lines = []
    workflow = execution_engine.Workflow(save_dir)
    execution = execution_engine.WorkflowExecution(
        workflow,
        context=execution_engine.RunContext(logger_func=lines.append),
        progress_func=lambda done, total: progress.append((done, total)),
    )
    assert execution.prepare()
    try:
        execution.run()
    finally:
        execution.release()

    assert progress == [(done, 16) for done in range(1, 17)]
    assert calls == [(20, 20)] * 2 + [(16, 18)] * 3
    for pos, video in videos.items():
        images_path = images_paths[pos]
        labels = np.stack([thresholded(img) for img in video])
        assert np.array_equal(read_segm(images_path, 'raw'), labels)
        assert np.array_equal(read_segm(images_path, 'measured'), labels)
        check_table(read_table(images_path, 'measured'), labels, video)
        tracked = read_segm(images_path, 'tracked')
        assert tracked.shape == video.shape
        assert np.array_equal(tracked > 0, labels > 0)
        # The cells do not move: the IDs of the first frame stay
        assert all(np.array_equal(frame, tracked[0]) for frame in tracked)
        assert np.array_equal(read_image(images_path, 'GFP_copy'), video)
        assert not os.path.exists(os.path.join(
            images_path, f'{BASENAME}acdc_output_raw.csv'
        ))
    assert 'Workflow run completed.' in lines



@pytest.mark.parametrize('SizeT, SizeZ', [(1, 1), (1, 3), (3, 1)])
def test_single_frames_and_empty_frames(tmp_path, SizeT, SizeZ):
    """Single time points (2D and z-stack, projected) go through Segment ->
    Track -> Set measurements -> Save; a frame without objects in a
    time-lapse has no rows and does not stop tracking."""
    exp_path = str(tmp_path / 'exp')
    video = cells_video(SizeT=SizeT)
    if SizeT == 3:
        video[1] = 20
    if SizeZ > 1:
        video = np.repeat(video[:, None], SizeZ, axis=1)
        video[:, 0] //= 2
    images_path = write_position(
        exp_path, SizeT=SizeT, SizeZ=SizeZ, shape=(20, 20),
        channels={'GFP': video[0] if SizeT == 1 else video}, segms={}
    )
    save_dir = write_workflow(
        str(tmp_path / 'workflow'),
        {
            0: image_card('GFP'),
            1: ('zstack_manipulation', zstack_content(collapse_3d_to_2d='max')),
            2: segment_card(),
            3: TRACK_CARD,
            4: ('set_measurements', MEASUREMENTS_INI),
            5: ('save_segmentation', {'end_name': 'out'}),
        },
        [
            ((0, 0), (1, 0)), ((1, 0), (2, 0)), ((2, 0), (3, 0)),
            ((3, 0), (4, 0)), ((1, 0), (4, 1)), ((3, 0), (5, 0)),
            ((4, 0), (5, 1)),
        ],
        {exp_path: ['Position_1']},
    )
    run_workflow(save_dir)

    image_2d = video.max(axis=1) if SizeZ > 1 else video
    labels = np.stack([thresholded(img) for img in image_2d])
    if SizeT == 3:
        labels[1] = 0
    segm = read_segm(images_path, 'out').reshape(labels.shape)
    # The same objects (after the empty frame the tracker gives new IDs)
    for lab, expected in zip(segm, labels):
        pairs = set(zip(lab.ravel(), expected.ravel()))
        assert len(pairs) == len(np.unique(expected)) == len(np.unique(lab))
        assert np.array_equal(lab > 0, expected > 0)
    check_table(read_table(images_path, 'out'), segm, image_2d)

# ---------------------------------------------------------------------------
# Input segmentation with its table
# ---------------------------------------------------------------------------

def test_input_segmentation_annotations_kept_through_measure_and_save(tmp_path):
    """The existing acdc_output table of an input segmentation (cell cycle
    annotations of an older version without `will_divide`, a custom
    annotation) is kept by a Post-process card that
    removes nothing, measured and saved with the new measurements; a
    Post-process card that removes a cell does not pass it on (no table
    saved)."""
    exp_path = str(tmp_path / 'exp')
    video = cells_video(shape=(14, 16))
    images_path = write_position(
        exp_path, shape=(14, 16), channels={'GFP': video}
    )
    segm = load.load_image_file(
        os.path.join(images_path, f'{BASENAME}segm.npz')
    )
    # Saved by an older version: without `will_divide`
    cca_df = table_utils.getBaseCca_df([1, 2]).drop(columns='will_divide')
    cca_df['my_annot'] = [1, 0]
    # As the GUI saves them (the measurements keep the table's rows)
    cca_df['y_centroid'] = [3.0, 8.0]
    cca_df['x_centroid'] = [3.0, 9.5]
    pd.concat(
        [cca_df, cca_df.assign(my_annot=[0, 1])], keys=[0, 1],
        names=['frame_i']
    ).to_csv(os.path.join(images_path, f'{BASENAME}acdc_output.csv'))
    save_dir = write_workflow(
        str(tmp_path / 'workflow'),
        {
            0: image_card('GFP'),
            1: segm_card('segm'),
            2: postprocess_card(min_area=2),
            3: ('set_measurements', MEASUREMENTS_INI),
            4: ('save_segmentation', {'end_name': 'kept'}),
            5: postprocess_card(min_area=10),
            6: ('save_segmentation', {'end_name': 'filtered'}),
        },
        [
            ((1, 0), (2, 0)), ((2, 0), (3, 0)), ((0, 0), (3, 1)),
            ((2, 0), (4, 0)), ((3, 0), (4, 1)), ((1, 0), (5, 0)),
            ((5, 0), (6, 0)),
        ],
        {exp_path: ['Position_1']},
    )
    lines = run_workflow(save_dir)

    assert np.array_equal(read_segm(images_path, 'kept'), segm)
    table = read_table(images_path, 'kept')
    assert table['cell_cycle_stage'].tolist() == ['G1'] * 4
    assert table['my_annot'].tolist() == [1, 0, 0, 1]
    assert table['will_divide'].tolist() == [0] * 4
    check_table(table, segm, video)

    filtered = read_segm(images_path, 'filtered')
    assert np.array_equal(filtered, np.where(segm == 1, 0, segm))
    assert not os.path.exists(
        os.path.join(images_path, f'{BASENAME}acdc_output_filtered.csv')
    )
    assert any('card 5' in line and 'not passed on' in line for line in lines)


# ---------------------------------------------------------------------------
# Errors of whole runs
# ---------------------------------------------------------------------------

def test_missing_channel_stops_the_run_at_its_position(tmp_path):
    """A channel missing in the second of three Positions stops the run
    with a `WorkflowError` naming the card and the Position: the first
    Position's files are written, the third's are not."""
    exp_path = str(tmp_path / 'exp')
    images_paths = [
        write_position(exp_path, pos=pos, channels=channels, segms={})
        for pos, channels in (
            (1, {'GFP': None}), (2, {'phase': None}), (3, {'GFP': None}),
        )
    ]
    save_dir = write_workflow(
        str(tmp_path / 'workflow'),
        {
            0: image_card('GFP'),
            1: segment_card(),
            2: ('save_segmentation', {'end_name': 'out'}),
            3: ('save_image', {'end_name': 'copy'}),
        },
        [((0, 0), (1, 0)), ((1, 0), (2, 0)), ((0, 0), (3, 0))],
        {exp_path: ['Position_1', 'Position_2', 'Position_3']},
    )
    with pytest.raises(
            execution_data.WorkflowError,
            match=r'"GFP" of card 0 \("Input image"\) is missing in .*Position_2'
        ):
        run_workflow(save_dir)
    written = [
        sorted(
            file for file in os.listdir(images_path)
            if file.endswith(('copy.tif', 'segm_out.npz'))
        )
        for images_path in images_paths
    ]
    assert written == [
        [f'{BASENAME}copy.tif', f'{BASENAME}segm_out.npz'], [], []
    ]


def test_data_not_fitting_the_metadata_or_each_other(tmp_path):
    """A channel file with more frames than the metadata, and two inputs
    of different sizes, stop the run naming the file or the card."""
    exp_path = str(tmp_path / 'exp')
    images_path = write_position(
        exp_path, shape=(20, 20),
        channels={'GFP': cells_video(), 'long': cells_video(SizeT=3)},
        segms={},
    )
    small_path = str(tmp_path / 'small.tif')
    skimage.io.imsave(
        small_path, cells_video(shape=(16, 20)), check_contrast=False
    )
    positions = {exp_path: ['Position_1']}
    save_dir = write_workflow(
        str(tmp_path / 'long'),
        {0: image_card('long'), 1: ('save_image', {'end_name': 'out'})},
        [((0, 0), (1, 0))], positions,
    )
    with pytest.raises(
            execution_data.WorkflowError,
            match=rf'"{BASENAME}long.tif" has shape \(3, 20, 20\).*SizeT = 2'
        ):
        run_workflow(save_dir)

    save_dir = write_workflow(
        str(tmp_path / 'sizes'),
        {
            0: image_card('GFP'),
            1: image_card(small_path),
            2: ('combine_channels', combine_content(
                [('a', 'No', 0, 1), ('b', 'No', 0, 1)], 'a + b'
            )),
            3: ('save_image', {'end_name': 'out'}),
        },
        [((0, 0), (2, 0)), ((1, 0), (2, 1)), ((2, 0), (3, 0))], positions,
    )
    with pytest.raises(
            execution_data.WorkflowError, match='Input 2 of card 2 .*different sizes'
        ):
        run_workflow(save_dir)
    assert not os.path.exists(os.path.join(images_path, f'{BASENAME}out.tif'))


def test_unconnected_inputs_stop_the_run(tmp_path):
    """A Segment card without image and a Set measurements card measuring
    an "Input 2" that is not connected stop the run naming the input."""
    exp_path = str(tmp_path / 'exp')
    write_position(exp_path, channels={'GFP': None})
    positions = {exp_path: ['Position_1']}
    save_dir = write_workflow(
        str(tmp_path / 'segment'),
        {0: segment_card(), 1: ('save_segmentation', {'end_name': 'out'})},
        [((0, 0), (1, 0))], positions,
    )
    with pytest.raises(
            execution_data.WorkflowError, match='Input 1 of card 0 .*not connected'
        ):
        run_workflow(save_dir)

    save_dir = write_workflow(
        str(tmp_path / 'measure'),
        {
            0: image_card('GFP'),
            1: segm_card('segm'),
            2: ('set_measurements', MEASUREMENTS_INI + (
                '\n[Input 2]\nInput 2_mean = Yes\n'
            )),
        },
        [((1, 0), (2, 0)), ((0, 0), (2, 1))], positions,
    )
    with pytest.raises(
            execution_data.WorkflowError, match='Input 3 of card 2 .*not connected'
        ):
        run_workflow(save_dir)


@pytest.mark.parametrize('case', ['cycle', 'duplicate_names', 'other_segm'])
def test_invalid_workflows_are_refused_before_any_file(tmp_path, case):
    """Cycles, Save cards writing the same files (names differing only in
    case) and measurements of another segmentation are refused when the
    workflow is read: no Position is touched."""
    exp_path = str(tmp_path / 'exp')
    images_path = write_position(exp_path, channels={'GFP': None})
    cards = {
        0: image_card('GFP'),
        1: segm_card('segm'),
        2: ('save_image', {'end_name': 'copy'}),
    }
    lines = [((0, 0), (2, 0))]
    if case == 'cycle':
        cards.update({
            3: postprocess_card(min_area=1), 4: postprocess_card(min_area=2),
            5: ('combine_channels', combine_content(
                [('a', 'No', 0, 1), ('b', 'No', 0, 1)], 'a * b',
                save_as_segm=True,
            )),
        })
        lines += [
            ((1, 0), (5, 0)), ((5, 0), (3, 0)), ((3, 0), (4, 0)),
            ((4, 0), (5, 1)),
        ]
        match = 'cycle: card 3 .*card 4 .*card 5'
    elif case == 'duplicate_names':
        cards.update({
            3: ('save_segmentation', {'end_name': 'Out'}),
            4: ('save_segmentation', {'end_name': 'out'}),
        })
        lines += [((1, 0), (3, 0)), ((1, 0), (4, 0))]
        match = r'card 3 .*\("Out"\) and card 4 .*\("out"\) save .* same'
    else:
        cards.update({
            3: segment_card(),
            4: ('set_measurements', MEASUREMENTS_INI),
            5: postprocess_card(),
        })
        lines += [
            ((0, 0), (3, 0)), ((3, 0), (4, 0)), ((0, 0), (4, 1)),
            ((1, 0), (5, 0)), ((4, 0), (5, 1)),
        ]
        match = 'input 2 of card 5 .* computed by card 4'
    save_dir = write_workflow(
        str(tmp_path / 'workflow'), cards, lines, {exp_path: ['Position_1']}
    )
    before = sorted(os.listdir(images_path))
    with pytest.raises(execution_data.WorkflowError, match=match):
        run_workflow(save_dir)
    assert sorted(os.listdir(images_path)) == before


def test_stopping_mid_run_releases_every_card(tmp_path, monkeypatch):
    """Stopped while the second Position segments its first frame
    (`is_aborted`, checked before each card and frame): `WorkflowAborted`
    before the next frame, the first Position's files written, none of the
    second, the model and tracker released."""
    stop = []
    segment = core_segmentation.segm_model_segment

    def stoppingSegment(model, image, model_kwargs, **kwargs):
        stop.append(None)
        return segment(model, image, model_kwargs, **kwargs)

    monkeypatch.setattr(core_segmentation, 'segm_model_segment', stoppingSegment)
    exp_path = str(tmp_path / 'exp')
    images_paths = [
        write_position(
            exp_path, pos=pos, shape=(20, 20),
            channels={'GFP': cells_video(seed=pos)}, segms={}
        )
        for pos in (1, 2)
    ]
    save_dir = write_workflow(
        str(tmp_path / 'workflow'),
        {
            0: image_card('GFP'),
            1: segment_card(),
            2: TRACK_CARD,
            3: ('save_segmentation', {'end_name': 'out'}),
        },
        [((0, 0), (1, 0)), ((1, 0), (2, 0)), ((2, 0), (3, 0))],
        {exp_path: ['Position_1', 'Position_2']},
    )
    # Position 1 segments 2 frames
    context = execution_engine.RunContext(
        logger_func=lambda text: None, is_aborted=lambda: len(stop) > 2
    )
    execution = execution_engine.WorkflowExecution(
        execution_engine.Workflow(save_dir), context=context
    )
    assert execution.prepare()
    assert set(context.resources) == {'1', '2'}
    released = []
    runners = execution.workflow.runners
    for card_key in ('segment', 'track'):
        release = runners[card_key].release
        runners[card_key].release = (
            lambda card, context, release=release:
            released.append(card.card_id) or release(card, context)
        )
    try:
        with pytest.raises(execution_engine.WorkflowAborted):
            execution.run()
    finally:
        execution.release()
    assert len(stop) == 3
    assert released == ['2', '1'] and context.resources == {}
    assert os.path.isfile(os.path.join(images_paths[0], f'{BASENAME}segm_out.npz'))
    assert not os.path.exists(
        os.path.join(images_paths[1], f'{BASENAME}segm_out.npz')
    )


# ---------------------------------------------------------------------------
# acdc -p
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_acdc_p_runs_a_saved_workflow_on_two_positions(tmp_path, cliRecords):
    """`acdc -p <workflow folder>/workflow.ini` (`_run.run_cli`) runs a
    Segment -> Track -> Set measurements -> Save workflow on both
    Positions; a second run logs the files it overwrites."""
    exp_path = str(tmp_path / 'exp')
    videos = {pos: cells_video(seed=pos, SizeT=3) for pos in (1, 2)}
    videos[2][:, 14:18, 2:7] = 950
    images_paths = {
        pos: write_position(
            exp_path, pos=pos, SizeT=3, shape=(20, 20),
            channels={'GFP': video}, segms={}
        )
        for pos, video in videos.items()
    }
    save_dir = write_workflow(
        str(tmp_path / 'workflow'),
        {
            0: image_card('GFP'),
            1: segment_card(),
            2: TRACK_CARD,
            3: ('set_measurements', MEASUREMENTS_INI),
            4: ('save_segmentation', {'end_name': 'cli'}),
        },
        [
            ((0, 0), (1, 0)), ((1, 0), (2, 0)), ((2, 0), (3, 0)),
            ((0, 0), (3, 1)), ((2, 0), (4, 0)), ((3, 0), (4, 1)),
        ],
        {exp_path: ['Position_1', 'Position_2']},
    )
    ini_path = execution_engine.write_ini(save_dir)

    _run.run_cli(ini_path)
    assert 'Workflow run completed.' in cliRecords.messages
    for pos, video in videos.items():
        labels = np.stack([thresholded(img) for img in video])
        segm = read_segm(images_paths[pos], 'cli')
        # Cells that do not move keep the IDs of the first frame
        assert np.array_equal(segm, np.repeat(labels[:1], 3, axis=0))
        check_table(read_table(images_paths[pos], 'cli'), segm, video)
    assert len(np.unique(read_segm(images_paths[2], 'cli'))) == 5
    assert not any('overwrite' in message for message in cliRecords.messages)

    _run.run_cli(ini_path)
    overwritten = [
        message for message in cliRecords.messages if 'overwrite' in message
    ]
    assert len(overwritten) == 4
