"""Metadata of the Positions of a workflow (`cellacdc.workflow_gui.
execution.metadata`, spec: the `execution` package docstring, "Metadata of
the Positions"): collection from metadata.csv and file headers, the
mismatches between the Positions, the problems of a workflow on them and
their log lines in `acdc -p`."""
import os

import numpy as np
import pandas as pd
import pytest
import skimage.io

from cellacdc import _run, load
from cellacdc.workflow_gui.execution import data as execution_data
from cellacdc.workflow_gui.execution import engine as execution_engine
from cellacdc.workflow_gui.execution import metadata as execution_metadata
from tests.test_workflow_execution import (
    BASENAME, cliRecords, crop_content, run_workflow, write_position,
    write_roi_table, write_workflow, zstack_content,
)

pytestmark = pytest.mark.core

# The fixture, imported for pytest
cliRecords = cliRecords


def set_metadata(images_path, drop=(), **rows):
    """Change the rows `rows` of the Position's metadata.csv and remove the
    rows `drop`."""
    path = os.path.join(images_path, f'{BASENAME}metadata.csv')
    df = pd.read_csv(path).set_index('Description')
    df = df.drop(index=list(drop))
    for name, value in rows.items():
        df.at[name, 'values'] = value
    df.to_csv(path)


def write_segm_info(images_path, channel='phase', frames=(0, 1)):
    """segmInfo.csv of the data prep with z-slice 1 (0-based) of `frames` of
    the file of `channel`."""
    pd.DataFrame({
        'filename': [f'{BASENAME}{channel}'] * len(frames),
        'frame_i': list(frames), 'z_slice_used_dataPrep': [1] * len(frames),
        'which_z_proj': ['single z-slice'] * len(frames),
    }).to_csv(os.path.join(images_path, f'{BASENAME}segmInfo.csv'), index=False)


def image_input(selection='phase', edited_sizes=None):
    return ('input_image', {
        'selected_value': selection, 'metadata_state': {},
        'edited_sizes': edited_sizes,
    })


def segm_input(selection='segm'):
    return ('input_segmentation', {
        'selected_value': selection, 'metadata_state': {}
    })


def issues_of(tmp_path, cards, lines, positions):
    """`workflow_issues` of a workflow written with `write_workflow` on the
    Positions `positions` (Images folders)."""
    exp_paths = {}
    for images_path in positions:
        pos_path = os.path.dirname(images_path)
        exp_paths.setdefault(os.path.dirname(pos_path), []).append(
            os.path.basename(pos_path)
        )
    save_dir = write_workflow(str(tmp_path / 'workflow'), cards, lines, exp_paths)
    workflow = execution_engine.Workflow(save_dir)
    records = execution_metadata.collect(workflow.imagesPaths())
    return execution_metadata.workflow_issues(workflow, records), save_dir


@pytest.mark.parametrize('shape, expected', [
    ((5, 6), (1, 1)),
    ((49, 5, 6), (1, 49)),
    ((50, 5, 6), (50, 1)),
    ((2, 3, 5, 6), (2, 3)),
])
def test_guess_SizeT_SizeZ(shape, expected):
    assert load.guess_SizeT_SizeZ(shape) == expected


def test_collect_reads_metadata_csv_and_file_headers(tmp_path, monkeypatch):
    """A Position with a complete metadata.csv: its values and their
    sources, the header shape (no pixels read), channels, segmentations
    and data prep files; no mismatches."""
    images_path = write_position(
        str(tmp_path / 'exp'), SizeZ=3, segms={'segm': None, 'segm_3D': np.zeros(
            (2, 3, 12, 14), np.uint32
        )}
    )
    write_roi_table(
        os.path.join(images_path, f'{BASENAME}dataPrepROIs_coords.csv'),
        {0: (0, 14, 0, 12, 0), 3: (2, 9, 1, 6, 0)}
    )
    write_segm_info(images_path)

    def no_pixels(*args, **kwargs):
        raise AssertionError('The pixels were read')

    monkeypatch.setattr(load, 'load_image_file', no_pixels)
    (record,) = execution_metadata.collect([images_path])
    assert record.error is None
    assert record.values == {
        'SizeT': 2, 'SizeZ': 3, 'SizeY': 12, 'SizeX': 14,
        'PhysicalSizeX': 0.5, 'PhysicalSizeY': 0.5, 'PhysicalSizeZ': 1.0,
        'TimeIncrement': 60.0,
    }
    assert record.sources['SizeT'] == execution_metadata.METADATA_CSV
    assert record.sources['SizeY'] == execution_metadata.IMAGE
    assert record.image_shape == (2, 3, 12, 14)
    assert record.channels == ('phase',)
    assert record.segmentations == {'segm': 1, 'segm_3D': 3}
    assert record.roi_ids == (0, 3)
    assert record.segm_info == {f'{BASENAME}phase'}
    assert not record.free_roi and not record.aligned
    assert execution_metadata.data_mismatches([record]) == []
    texts = {
        column: execution_metadata.cell_text(record, column)
        for column in execution_metadata.COLUMNS
    }
    assert texts['metadata.csv'] == 'yes'
    assert texts['PhysicalSizeX'] == '0.5'
    assert texts['Image shape'] == '2 x 3 x 12 x 14'
    assert texts['Segmentations'] == 'segm (2D), segm_3D (3D)'
    assert texts['Data prep'] == 'ROIs 0, 3, segmInfo.csv'
    assert execution_metadata.cell_source(record, 'SizeY') == (
        'From the image file'
    )


@pytest.mark.parametrize('SizeT, SizeZ, metadata', [
    (2, 1, True), (1, 4, False), (60, 1, False), (2, 3, False),
])
def test_values_are_those_that_runs_read(tmp_path, SizeT, SizeZ, metadata):
    """The collected values are those of the Position that runs load
    (`data.Position`, `load.loadData`), with or without metadata.csv (a
    stack of 4 images is a z-stack, of 60 a time-lapse), also with the
    last metadata entered."""
    pd.DataFrame({
        'Description': ['PhysicalSizeX', 'TimeIncrement'],
        'values': [0.25, 5.0],
    }).to_csv(load.last_entries_metadata_path, index=False)
    images_path = write_position(
        str(tmp_path / 'exp'), SizeT=SizeT, SizeZ=SizeZ, shape=(6, 7),
        metadata=metadata
    )
    if metadata:
        set_metadata(images_path, drop=('PhysicalSizeX', 'TimeIncrement'))
    (record,) = execution_metadata.collect([images_path])
    posData = execution_data.Position(images_path).posData
    assert record.values == {
        field: getattr(posData, field) for field in execution_metadata.FIELDS
    }
    assert record.sources['PhysicalSizeX'] == execution_metadata.LAST_ENTERED
    assert record.sources['PhysicalSizeY'] == (
        execution_metadata.METADATA_CSV if metadata
        else execution_metadata.DEFAULT
    )
    if not metadata:
        assert record.sources['SizeZ'] == execution_metadata.GUESSED


def test_mismatches_of_the_positions(tmp_path):
    """Positions without metadata.csv, values from fallbacks, sizes not
    fitting the image, values that differ (SizeT only as info), channels
    and segmentations missing or 2D in some and 3D in others, and
    Positions that cannot be read."""
    exp_path = str(tmp_path / 'exp')
    first = write_position(exp_path, pos=1, channels={'phase': None, 'GFP': None})
    second = write_position(
        exp_path, pos=2, SizeT=3, SizeZ=4,
        segms={"segm": np.zeros((3, 4, 12, 14), np.uint32)}
    )
    set_metadata(second, PhysicalSizeX=0.25)
    set_metadata(second, drop=('PhysicalSizeZ',))
    # 2D: guessed SizeT = SizeZ = 1 (two files: the basename is found)
    third = write_position(
        exp_path, pos=3, SizeT=1, metadata=False, segms={},
        channels={'phase': None, 'mCherry': None}
    )
    fourth = write_position(exp_path, pos=4)
    # Its metadata says 5 frames, the image has 2
    set_metadata(fourth, SizeT=5)
    fifth = write_position(exp_path, pos=5)
    set_metadata(fifth, SizeZ='five')

    records = execution_metadata.collect([first, second, third, fourth, fifth])
    assert records[4].error == (
        "ValueError: could not convert string to float: 'five'"
    )
    issues = execution_metadata.data_mismatches(records)
    messages = {issue.message: issue for issue in issues}

    def issue(start):
        (found,) = [
            issue for message, issue in messages.items()
            if message.startswith(start)
        ]
        return found

    assert issue('exp/Position_5 cannot be read: ').level == 'warning'
    no_csv = issue('metadata.csv is missing in exp/Position_3: SizeT and')
    assert no_csv.positions == (third,)
    # 2D and a single frame: PhysicalSizeZ and TimeIncrement are not used
    assert issue(
        'exp/Position_3: PhysicalSizeX = 1, PhysicalSizeY = 1 come from the '
        'default values'
    ).fields == ('PhysicalSizeX', 'PhysicalSizeY')
    assert issue('exp/Position_2: PhysicalSizeZ = 1 comes from the default')
    assert 'does not fit' in issue('exp/Position_4: The image').message
    sizeT = issue('SizeT differs between the Positions: ')
    assert sizeT.level == 'info'
    sizeZ = issue('SizeZ differs between the Positions: ')
    assert sizeZ.level == 'warning' and sizeZ.positions == (second,)
    # Without the default of Position_3 (reported above)
    assert issue(
        'PhysicalSizeX differs between the Positions: 0.5 in exp/Position_1, '
        'exp/Position_4; 0.25 in exp/Position_2.'
    ).fields == ('PhysicalSizeX',)
    assert issue('The channel "GFP" is missing in ').positions == (
        second, third, fourth
    )
    assert issue('The segmentation "segm" is missing in exp/Position_3.')
    assert issue(
        'The segmentation "segm" is 2D in exp/Position_1, exp/Position_4 and '
        '3D in exp/Position_2.'
    )


def test_workflow_errors_are_the_problems_that_stop_runs(tmp_path):
    """Sizes edited in an input card that disagree with metadata.csv, a
    Save segmentation in a Position without metadata.csv and an input
    channel missing in a Position: errors naming the Positions, which the
    run refuses too."""
    exp_path = str(tmp_path / 'exp')
    first = write_position(exp_path, pos=1)
    second = write_position(exp_path, pos=2, metadata=False, channels={'GFP': None})
    third = write_position(exp_path, pos=3)
    cards = {
        0: image_input(edited_sizes={'SizeT': 3, 'SizeZ': 1}),
        1: ('save_image', {'end_name': 'copy'}),
        2: segm_input(),
        3: ('save_segmentation', {'end_name': 'copy'}),
    }
    issues, save_dir = issues_of(
        tmp_path, cards, [((0, 0), (1, 0)), ((2, 0), (3, 0))],
        [first, second, third]
    )
    assert [(issue.level, issue.card_id) for issue in issues] == [
        ('error', '0'), ('error', '0'), ('error', '3')
    ]
    # One error for the Positions with the same sizes, on the card
    assert issues[0].positions == (first, third)
    assert issues[0].message == (
        'card 0 ("Input image") reads the data with SizeT = 3 and SizeZ = 1, '
        'but the metadata.csv of exp/Position_1, exp/Position_3 has SizeT = 2 '
        'and SizeZ = 1: correct the sizes in the card (Metadata...) or in the '
        'metadata.csv file.'
    )
    assert issues[1].message == (
        'The channel "phase" of card 0 ("Input image") is missing in '
        'exp/Position_2.'
    )
    assert issues[2].positions == (second,)
    assert 'are guesses): exp/Position_2. Load' in issues[2].message
    with pytest.raises(execution_data.WorkflowError, match='SizeT = 3'):
        run_workflow(save_dir)


def test_workflow_errors_of_the_zstack_and_crop_cards(tmp_path):
    """A z-slice beyond a Position's SizeZ, segmInfo.csv missing for the
    z-slices of the data prep, the ROI table or the ROI missing for the
    crop of the data prep; 2D inputs are not collapsed (no error)."""
    exp_path = str(tmp_path / 'exp')
    first = write_position(exp_path, pos=1, SizeZ=5)
    second = write_position(exp_path, pos=2, SizeZ=3)
    third = write_position(exp_path, pos=3)
    write_roi_table(
        os.path.join(first, f'{BASENAME}dataPrepROIs_coords.csv'),
        {0: (0, 14, 0, 12, 0)}
    )
    write_roi_table(
        os.path.join(second, f'{BASENAME}dataPrepROIs_coords.csv'),
        {2: (0, 14, 0, 12, 0)}
    )
    write_segm_info(first)
    cards = {
        0: image_input(),
        1: ('zstack_manipulation', zstack_content(
            collapse_3d_to_2d='single_plane_z_slice', single_plane_z_slice=4
        )),
        2: ('zstack_manipulation', zstack_content(
            collapse_3d_to_2d='single_plane_data_prep_loaded'
        )),
        3: ('crop_images', crop_content('crop_data_prep_loaded', roi_id=0)),
        4: ('save_image', {'end_name': 'one'}),
        5: ('save_image', {'end_name': 'two'}),
    }
    lines = [
        ((0, 0), (1, 0)), ((0, 0), (2, 0)), ((1, 0), (3, 0)),
        ((3, 0), (4, 0)), ((2, 0), (5, 0)),
    ]
    issues, _ = issues_of(tmp_path, cards, lines, [first, second, third])
    assert [issue.message for issue in issues] == [
        'card 1 ("Zstack manipulation") uses z-slice 4, but the input has 3 '
        'z-slices in exp/Position_2.',
        'card 2 ("Zstack manipulation") uses the z-slices of the data prep, '
        'but segmInfo.csv is missing in exp/Position_2: run the data prep '
        'module there or select another mode.',
        'card 3 ("Crop images") crops to the ROI of the data prep, but its '
        'ROI table is missing in exp/Position_3: set a rectangular ROI in the '
        'data prep module or select another crop source.',
        'card 3 ("Crop images") crops to ROI 0, which is missing in the data '
        'prep ROI table of exp/Position_2.',
    ]
    assert {issue.level for issue in issues} == {'error'}


def test_zstack_card_browsed_z_slices_on_every_position(tmp_path):
    """Browsed z-slices (one per frame, 0-based): Positions whose input has
    another number of frames or fewer z-slices are errors, as the run
    refuses them."""
    exp_path = str(tmp_path / 'exp')
    first = write_position(exp_path, pos=1, SizeZ=3)
    second = write_position(exp_path, pos=2, SizeT=3, SizeZ=3)
    cards = {
        0: image_input(),
        1: ('zstack_manipulation', zstack_content(
            collapse_3d_to_2d='single_plane_data_prep_browse',
            single_plane_browse_values=[0, 1]
        )),
        2: ('zstack_manipulation', zstack_content(
            collapse_3d_to_2d='single_plane_data_prep_browse',
            single_plane_browse_values=[2, 3]
        )),
        3: ('save_image', {'end_name': 'one'}),
        4: ('save_image', {'end_name': 'two'}),
    }
    lines = [((0, 0), (1, 0)), ((0, 0), (2, 0)), ((1, 0), (3, 0)), ((2, 0), (4, 0))]
    issues, save_dir = issues_of(tmp_path, cards, lines, [first, second])
    assert [(issue.card_id, issue.message) for issue in issues] == [
        ('1', 'card 1 ("Zstack manipulation") has 2 z-slices from "", but '
         'the input has 3 frames in exp/Position_2: browse a table with one '
         'z-slice per frame.'),
        ('2', 'card 2 ("Zstack manipulation") has 2 z-slices from "", but '
         'the input has 3 frames in exp/Position_2: browse a table with one '
         'z-slice per frame.'),
        ('2', 'card 2 ("Zstack manipulation") uses z-slice 4, but the input '
         'has 3 z-slices in exp/Position_1, exp/Position_2.'),
    ]
    with pytest.raises(execution_data.WorkflowError, match='z-slice 4'):
        run_workflow(save_dir)


def test_zstack_card_needs_the_segm_info_rows_of_its_channel(tmp_path):
    """The z-slices of the data prep are saved per channel file: a
    segmInfo.csv without the rows of the input channel is an error, as the
    run refuses it (checked for inputs straight from an input card)."""
    images_path = write_position(
        str(tmp_path / 'exp'), SizeZ=3, channels={'phase': None, 'GFP': None}
    )
    write_segm_info(images_path, channel='phase')
    cards = {
        0: image_input('GFP'),
        1: image_input('phase'),
        2: ('zstack_manipulation', zstack_content(
            collapse_3d_to_2d='single_plane_data_prep_loaded'
        )),
        3: ('zstack_manipulation', zstack_content(
            collapse_3d_to_2d='single_plane_data_prep_loaded'
        )),
        4: ('save_image', {'end_name': 'one'}),
        5: ('save_image', {'end_name': 'two'}),
        6: ('zstack_manipulation', zstack_content()),
        7: ('zstack_manipulation', zstack_content(
            collapse_3d_to_2d='single_plane_data_prep_loaded'
        )),
        8: ('save_image', {'end_name': 'three'}),
    }
    lines = [
        ((0, 0), (2, 0)), ((1, 0), (3, 0)), ((2, 0), (4, 0)), ((3, 0), (5, 0)),
        ((0, 0), (6, 0)), ((6, 0), (7, 0)), ((7, 0), (8, 0)),
    ]
    issues, save_dir = issues_of(tmp_path, cards, lines, [images_path])
    assert [(issue.card_id, issue.message) for issue in issues] == [(
        '2', 'card 2 ("Zstack manipulation") uses the z-slices of the data '
        'prep, but segmInfo.csv has none of the channel "GFP" in '
        'exp/Position_1: run the data prep module on this channel there or '
        'select another mode.'
    )]
    with pytest.raises(execution_data.WorkflowError, match='has no z-slice'):
        run_workflow(save_dir)


def test_values_are_compared_as_shown_and_where_used(tmp_path):
    """Pixel sizes that differ only beyond the shown digits are the same;
    PhysicalSizeZ of 2D data and TimeIncrement of single frames are not
    used: no mismatches."""
    exp_path = str(tmp_path / 'exp')
    first = write_position(exp_path, pos=1, SizeT=1)
    second = write_position(exp_path, pos=2, SizeT=1)
    # Data structure (7 decimals) and metadata dialog (6 decimals)
    set_metadata(first, PhysicalSizeX=0.1083333)
    set_metadata(second, PhysicalSizeX=0.108333, PhysicalSizeZ=0.35)
    set_metadata(second, TimeIncrement=180, drop=('PhysicalSizeY',))
    issues = execution_metadata.data_mismatches(
        execution_metadata.collect([first, second])
    )
    assert [issue.message for issue in issues] == [
        'exp/Position_2: PhysicalSizeY = 1 comes from the default values, not '
        'from metadata.csv.'
    ]


def test_size_YX_are_those_of_the_image(tmp_path):
    """Runs read SizeY, SizeX from the image: a stale metadata.csv (the data
    prep crop does not update them) gives the shape warning only, not a
    difference with Positions of the same image size."""
    exp_path = str(tmp_path / 'exp')
    first = write_position(exp_path, pos=1)
    second = write_position(exp_path, pos=2)
    set_metadata(first, SizeY=512, SizeX=512)
    records = execution_metadata.collect([first, second])
    assert (records[0].values['SizeY'], records[0].values['SizeX']) == (12, 14)
    assert records[0].sources['SizeY'] == execution_metadata.IMAGE
    assert [issue.message for issue in execution_metadata.data_mismatches(
        records
    )] == [
        'exp/Position_1: Its metadata.csv has SizeY = 512 and SizeX = 512, but '
        f'the image "{BASENAME}phase.tif" has 12 x 14 pixels.'
    ]


def test_raw_files_linked_by_symlink_ini_are_not_read(tmp_path, monkeypatch):
    """A Position whose image is a raw file linked by symlink.ini (the
    pixels only tell its shape) and that has metadata.csv: the image is not
    read, its shape and SizeY, SizeX are unknown and not compared."""
    raw_path = str(tmp_path / 'raw.tif')
    skimage.io.imsave(
        raw_path, np.zeros((2, 12, 14), np.uint16), check_contrast=False
    )
    exp_path = str(tmp_path / 'exp')
    first = write_position(exp_path, pos=1)
    second = write_position(exp_path, pos=2, channels={})
    load.save_symlink_ini_from_image_filepath(
        raw_path, second, 'phase', basename=BASENAME
    )

    def no_pixels(*args, **kwargs):
        raise AssertionError('The pixels were read')

    monkeypatch.setattr(load, 'load_image_file', no_pixels)
    records = execution_metadata.collect([first, second])
    record = records[1]
    assert record.error is None
    assert record.image_file.endswith('symlink.ini;;phase')
    assert record.image_shape is None
    assert 'SizeY' not in record.values and record.values['SizeT'] == 2
    assert execution_metadata.cell_text(record, 'SizeY') == ''
    assert execution_metadata.cell_text(record, 'Image shape') == ''
    assert execution_metadata.cell_source(record, 'SizeY') == (
        'Not read: the image is a raw file linked by symlink.ini'
    )
    assert not [
        issue for issue in execution_metadata.data_mismatches(records)
        if 'Size' in issue.message
    ]


def test_zstack_checks_find_the_channel_file_once(tmp_path, monkeypatch):
    """The workflow GUI checks the workflow at every change: the z-slices of
    the data prep find the channel file of each Position once per
    collection (not compared), not by listing its folder at every check."""
    exp_path = str(tmp_path / 'exp')
    write_segm_info(write_position(exp_path, SizeZ=3))
    cards = {
        0: image_input('phase'),
        1: ('zstack_manipulation', zstack_content(
            collapse_3d_to_2d='single_plane_data_prep_loaded'
        )),
        2: ('save_image', {'end_name': 'one'}),
    }
    save_dir = write_workflow(
        str(tmp_path / 'workflow'), cards, [((0, 0), (1, 0)), ((1, 0), (2, 0))],
        {exp_path: ['Position_1']}
    )
    workflow = execution_engine.Workflow(save_dir)
    records = execution_metadata.collect(workflow.imagesPaths())
    assert execution_metadata.workflow_issues(workflow, records) == []
    assert execution_metadata.collect(workflow.imagesPaths()) == records
    listed = []
    listdir = os.listdir

    def counting_listdir(path='.'):
        listed.append(path)
        return listdir(path)

    monkeypatch.setattr(os, 'listdir', counting_listdir)
    assert execution_metadata.workflow_issues(workflow, records) == []
    assert listed == []


def test_collect_lists_each_folder_a_few_times(tmp_path, monkeypatch):
    """Collecting runs on every load and validation: each Images folder is
    listed at most 6 times (9 before, also for the channel file)."""
    paths = [write_position(str(tmp_path / 'exp'), pos=pos) for pos in (1, 2)]
    listed = []
    listdir = os.listdir

    def counting_listdir(path='.'):
        listed.append(path)
        return listdir(path)

    monkeypatch.setattr(os, 'listdir', counting_listdir)
    execution_metadata.collect(paths)
    assert len(listed) <= 6 * len(paths)


def test_model_parameters_named_like_metadata_rows_warn(tmp_path):
    """Segment card parameters named like a metadata.csv row (their default
    is the first Position's value) that differ from a Position's value:
    a warning naming the Positions."""
    exp_path = str(tmp_path / 'exp')
    first = write_position(exp_path, pos=1)
    second = write_position(exp_path, pos=2)
    # 7 decimals (data structure); the dialog keeps 6 (FloatLineEdit)
    set_metadata(first, PhysicalSizeX=0.1083333)
    set_metadata(second, PhysicalSizeX=0.25)
    cards = {
        0: image_input(),
        1: ('segment', (
            '[fake.init]\nPhysicalSizeX = 0.108333\n\n'
            '[fake.segment]\nTimeIncrement = 60\ndiameter = 30\n'
        ), 'fake'),
        2: ('save_segmentation', {'end_name': 'fake'}),
    }
    issues, _ = issues_of(
        tmp_path, cards, [((0, 0), (1, 0)), ((1, 0), (2, 0))], [first, second]
    )
    (issue,) = issues
    assert (issue.level, issue.card_id, issue.positions) == (
        'warning', '1', (second,)
    )
    assert issue.message == (
        'The parameter "PhysicalSizeX" = 0.108333 of card 1 ("Segment") '
        'differs from the metadata.csv of exp/Position_2 (0.25).'
    )


def test_acdc_p_logs_the_mismatches_before_running(tmp_path, cliRecords):
    """`acdc -p` logs the mismatches of the Positions and the problems of
    the workflow on them, then runs as before: warnings do not stop it,
    errors stop it where the run refuses them."""
    exp_path = str(tmp_path / 'exp')
    first = write_position(exp_path, pos=1)
    second = write_position(exp_path, pos=2)
    set_metadata(second, PhysicalSizeX=0.25)
    save_dir = write_workflow(
        str(tmp_path / 'workflow'),
        {0: image_input(), 1: ('save_image', {'end_name': 'copy'})},
        [((0, 0), (1, 0))], {exp_path: ['Position_1', 'Position_2']},
    )
    _run.run_cli(execution_engine.write_ini(save_dir))
    assert (
        '[WARNING]: PhysicalSizeX differs between the Positions: 0.5 in '
        'exp/Position_1; 0.25 in exp/Position_2.'
    ) in cliRecords.messages
    assert 'Workflow run completed.' in cliRecords.messages
    assert os.path.isfile(os.path.join(first, f'{BASENAME}copy.tif'))

    os.remove(os.path.join(second, f'{BASENAME}metadata.csv'))
    write_workflow(
        save_dir,
        {0: segm_input(), 1: ('save_segmentation', {'end_name': 'copy'})},
        [((0, 0), (1, 0))], {exp_path: ['Position_1', 'Position_2']},
    )
    with pytest.raises(SystemExit):
        _run.run_cli(execution_engine.write_ini(save_dir))
    errors = [
        message for message in cliRecords.messages
        if message.startswith('[ERROR]: ')
    ]
    assert errors == [
        '[ERROR]: card 1 ("Save segmentation") cannot save the segmentation '
        'where metadata.csv is missing (the sizes are guesses): '
        'exp/Position_2. Load these Positions once in the segmentation '
        'module or in the GUI, which ask for their metadata.'
    ]
    assert cliRecords.messages[-1].startswith('The workflow run failed: ')
