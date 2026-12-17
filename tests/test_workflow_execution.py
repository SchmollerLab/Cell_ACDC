"""Workflow execution (`cellacdc.workflow_gui.execution`, spec: package
docstring): saved workflow folders (written here without the GUI) run on
synthetic Positions, card by card, and the files they save."""
import dataclasses
import json
import logging
import os
import types
import threading
import weakref
from unittest import mock

import numpy as np
import pandas as pd
import pytest
import skimage
import skimage.exposure
import skimage.filters
import skimage.io

from cellacdc import _run, config, load, measurements
from cellacdc.core import segmentation as core_segmentation
from cellacdc.myutils import app_info, filesystem, image_utils, table_utils
from cellacdc.myutils import segm_models
from cellacdc.shared.widgets import message_box as widgets_message_box
from cellacdc.workflow_gui.execution import data as execution_data
from cellacdc.workflow_gui.execution import engine as execution_engine
from cellacdc.workflow_gui.execution import images as image_runners
from cellacdc.workflow_gui.execution import segmentation as segmentation_runners

pytestmark = pytest.mark.core

BASENAME = 'exp_s01_'
CROP = {'y_top': 5, 'x_left': 3, 'SizeY': 30, 'SizeX': 40}
# `position` of runners run alone: only its name is used, in messages
POSITION = types.SimpleNamespace(relPath='Position_1')


def write_position(
        exp_path, pos=1, SizeT=2, SizeZ=1, shape=(12, 14),
        channels={'phase': None}, segms={'segm': None}, metadata=True
    ):
    """Write a Position: channel images (random uint16 unless given),
    segmentations (two squares unless given), metadata.csv (unless
    `metadata` is False). Return its Images folder."""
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
    if not metadata:
        return images_path
    pd.DataFrame({
        'Description': ['SizeT', 'SizeZ', 'basename', 'PhysicalSizeX',
                        'PhysicalSizeY', 'PhysicalSizeZ', 'TimeIncrement'],
        'values': [SizeT, SizeZ, BASENAME, 0.5, 0.5, 1.0, 60.0],
    }).to_csv(os.path.join(images_path, f'{BASENAME}metadata.csv'), index=False)
    return images_path


def write_workflow(save_dir, cards, lines, selectedExpPaths):
    """Write a workflow folder as the window saves it.

    Args:
        cards (dict): {card_id: (card_key, content[, choice])}; content
            is a dict (saved as JSON) or a str (saved as .ini), choice the
            model or tracker chosen when the card was dropped.
        lines (list): [((from_id, from_port), (to_id, to_port)), ...].
        selectedExpPaths (dict): {experiment folder: [Position folders]}.
    """
    os.makedirs(save_dir, exist_ok=True)
    main_cards = {}
    for card_id, (card_key, content, *choice) in cards.items():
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
            'preInitWorkflow_res': choice[0] if choice else None,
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


class _CaptureRunner(execution_engine.CardRunner):
    """Test-only card 'capture': records the data of its input 0."""
    card_key = 'capture'

    def __init__(self):
        self.captured = []

    def run(self, card, inputs, position, context, region=None):
        self.captured.append(inputs[0])
        return {}


def run_workflow(save_dir, capture=None, **kwargs):
    """Read and run the workflow (with the test card 'capture' if given a
    `_CaptureRunner`); return the log lines."""
    lines = []
    context = execution_engine.RunContext(logger_func=lines.append, **kwargs)
    runners = execution_engine.card_runners()
    if capture is not None:
        runners['capture'] = capture
    execution = execution_engine.WorkflowExecution(
        execution_engine.Workflow(save_dir, runners=runners), context=context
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
    assert 'copy' in filesystem.getBasenameAndChNames(images_path)[1]
    metadata = pd.read_csv(
        os.path.join(images_path, f'{BASENAME}metadata.csv'), index_col=0
    )
    assert metadata.at['segm_copy_isSegm3D', 'values'] == 'False'


def test_existing_files_of_the_save_cards(tmp_path):
    """`Workflow.existingSaveFiles` lists the files of the Save cards that
    exist in any Position (the GUI asks before a run, `acdc -p` logs them),
    also channels and segmentations that only some Positions have."""
    exp_path = str(tmp_path / 'exp')
    write_position(exp_path)
    second = write_position(
        exp_path, pos=2, channels={'phase': None, 'mCherry': None},
        segms={'segm': None, 'segm_cp': None}
    )
    for filename in ('acdc_output_cp.csv', 'tracked_lost_centroids_cp.json'):
        open(os.path.join(second, f'{BASENAME}{filename}'), 'w').close()
    save_dir = write_workflow(
        str(tmp_path / 'workflow'),
        {
            0: ('input_image', {'selected_value': 'phase', 'metadata_state': {}}),
            1: ('save_image', {'end_name': 'mCherry'}),
            2: ('input_segmentation', {'selected_value': 'segm', 'metadata_state': {}}),
            3: ('save_segmentation', {'end_name': 'cp'}),
        },
        [((0, 0), (1, 0)), ((2, 0), (3, 0))],
        {exp_path: ['Position_1', 'Position_2']},
    )
    assert execution_engine.Workflow(save_dir).existingSaveFiles() == [
        os.path.join(second, f'{BASENAME}{filename}') for filename in (
            'mCherry.tif', 'segm_cp.npz', 'acdc_output_cp.csv',
            'tracked_lost_centroids_cp.json',
        )
    ]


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


def test_measurements_of_another_segmentation_are_refused_before_running(
        tmp_path
    ):
    """Save segmentation (and Post-process) with measurements computed on
    another segmentation than their input 1 are refused when the workflow
    is read (the runners trust it)."""
    exp_path = str(tmp_path / 'exp')
    write_position(exp_path)
    segm = {'selected_value': 'segm', 'metadata_state': {}}
    cards = {
        0: ('input_segmentation', segm),
        1: ('input_segmentation', segm),
        2: ('set_measurements', MEASUREMENTS_INI),
        3: ('save_segmentation', {'end_name': 'x'}),
    }
    lines = [((0, 0), (2, 0)), ((1, 0), (3, 0)), ((2, 0), (3, 1))]
    save_dir = write_workflow(
        str(tmp_path / 'other'), cards, lines, {exp_path: ['Position_1']}
    )
    with pytest.raises(
            execution_data.WorkflowError, match='computed by card 2'
        ):
        execution_engine.Workflow(save_dir)
    assert execution_engine.measuredOtherSegm(
        {'0': 'input_segmentation', '2': 'set_measurements',
         '3': 'postprocess_segmentation'},
        [(('0', 0), ('2', 0)), (('0', 0), ('3', 0)), (('2', 0), ('3', 1))]
    ) == []


def test_stopping_the_run_skips_the_later_cards_and_releases_them(tmp_path):
    """Once `is_aborted` is True (Ctrl+Alt+C in the GUI's progress
    window), the run raises `WorkflowAborted` before the next card, and
    `release` still releases every prepared card."""
    exp_path = str(tmp_path / 'exp')
    write_position(exp_path)
    save_dir = write_workflow(
        str(tmp_path / 'workflow'),
        {0: ('input_image', {'selected_value': 'phase', 'metadata_state': {}}),
         1: ('capture', {})},
        [((0, 0), (1, 0))], {exp_path: ['Position_1']}
    )
    capture = _CaptureRunner()
    released = []
    capture.release = lambda card, context: released.append(card.card_id)
    checks = []

    def is_aborted():
        # Checked before each card: stopped once card 0 ran
        checks.append(None)
        return len(checks) > 1

    with pytest.raises(execution_engine.WorkflowAborted):
        run_workflow(save_dir, capture=capture, is_aborted=is_aborted)
    assert capture.captured == [] and released == ['1']


def test_input_segmentation_keeps_its_table(tmp_path):
    """An input segmentation of the Position comes with its existing
    acdc_output table (read raw), so measuring and saving it keeps the
    annotations; the .npz is read, not an old segm.npy next to it. A
    browsed file has no table: saving it under a name with a table keeps
    that table, with a warning."""
    exp_path = str(tmp_path / 'exp')
    images_path = write_position(exp_path, channels={'GFP': None})
    cca_df = table_utils.getBaseCca_df([1, 2])
    cca_df['my_annot'] = [1, 0]
    pd.concat([cca_df, cca_df.assign(my_annot=[0, 1])], keys=[0, 1], names=['frame_i']).to_csv(
        os.path.join(images_path, f'{BASENAME}acdc_output.csv')
    )
    # Masks of an older version, not corrected later
    np.save(
        os.path.join(images_path, f'{BASENAME}segm.npy'),
        np.zeros((2, 12, 14), np.uint32)
    )
    segm_path = os.path.join(images_path, f'{BASENAME}segm.npz')
    segm = np.load(segm_path)['arr_0']

    run_workflow(measurements_workflow(str(tmp_path / 'workflow'), exp_path))
    saved_segm = _load_segm(images_path, 'measured')
    assert np.array_equal(saved_segm, segm)
    csv_path = os.path.join(images_path, f'{BASENAME}acdc_output_measured.csv')
    df = pd.read_csv(csv_path).set_index(['frame_i', 'Cell_ID'])
    assert df['cell_cycle_stage'].tolist() == ['G1'] * 4
    assert df['my_annot'].tolist() == [1, 0, 0, 1]
    assert df['Input 1_mean'].notna().all()

    save_dir = write_workflow(
        str(tmp_path / 'browsed'),
        {
            0: ('input_segmentation', {'selected_value': segm_path, 'metadata_state': {}}),
            1: ('capture', {}),
            2: ('save_segmentation', {'end_name': 'measured'}),
        },
        [((0, 0), (1, 0)), ((0, 0), (2, 0))],
        {exp_path: ['Position_1']},
    )
    capture = _CaptureRunner()
    lines = run_workflow(save_dir, capture=capture)
    assert capture.captured[0].table is None
    assert os.path.isfile(csv_path)
    assert any(
        line.strip().startswith('WARNING') and csv_path in line
        for line in lines
    )

    save_dir = write_workflow(
        str(tmp_path / 'capture'),
        {
            0: ('input_segmentation', {'selected_value': 'segm', 'metadata_state': {}}),
            1: ('capture', {}),
        },
        [((0, 0), (1, 0))],
        {exp_path: ['Position_1']},
    )
    capture = _CaptureRunner()
    run_workflow(save_dir, capture=capture)
    table = capture.captured[0].table
    assert table.index.names == ['frame_i', 'Cell_ID']
    assert table['my_annot'].tolist() == [1, 0, 0, 1]


def test_position_reads_only_the_header_with_metadata(tmp_path, monkeypatch):
    """The preview loads its Position at every workflow change: with
    metadata.csv the first channel file (here the aligned .npz of the data
    prep, which every module reads instead of the .tif) is read only for
    its header."""
    images_path = write_position(str(tmp_path / 'exp'), SizeT=3)
    np.savez_compressed(
        os.path.join(images_path, f'{BASENAME}phase_aligned.npz'),
        np.zeros((3, 12, 14), np.uint16)
    )

    def loadImgData(self, *args, **kwargs):
        raise AssertionError('The pixels were read')

    monkeypatch.setattr(load.loadData, 'loadImgData', loadImgData)
    position = execution_data.Position(images_path)
    assert position.posData.ext == '.npz'
    assert tuple(position.posData.img_data_shape) == (12, 14)


def test_positions_load_in_a_worker_thread_without_prompts(tmp_path, monkeypatch):
    """Runs load their Positions in a worker thread (GUI) or without Qt
    (`acdc -p`): a file not sharing the basename (no channel names in
    metadata.csv) is reported without a message box."""
    messageBox = mock.Mock()
    monkeypatch.setattr(widgets_message_box, 'myMessageBox', messageBox)
    images_path = write_position(str(tmp_path / 'exp'))
    with open(os.path.join(images_path, 'notes.txt'), 'w') as file:
        file.write('x')
    results = []
    thread = threading.Thread(target=lambda: results.append(
        execution_data.Position(images_path).basename
    ))
    thread.start()
    thread.join()
    assert results == [BASENAME]
    messageBox.assert_not_called()


def _sizes_workflow(save_dir, exp_path, edited_sizes, save=False):
    """Input image 'phase' (card 0, `edited_sizes` per input card) ->
    capture (card 1); input card n + 10 is another input image; with
    `save`, input segmentation (card 5) -> Save segmentation (card 6)."""
    cards = {1: ('capture', {})}
    lines = [((0, 0), (1, 0))]
    for card_id, sizes in zip((0, 10), edited_sizes):
        cards[card_id] = ('input_image', {
            'selected_value': 'phase', 'metadata_state': {},
            'edited_sizes': sizes,
        })
    if save:
        cards[5] = ('input_segmentation', {'selected_value': 'segm', 'metadata_state': {}})
        cards[6] = ('save_segmentation', {'end_name': 'out'})
        lines.append(((5, 0), (6, 0)))
    return write_workflow(save_dir, cards, lines, {exp_path: ['Position_1']})


def test_input_cards_read_with_the_edited_sizes(tmp_path):
    """Sizes edited in an input card replace the guesses of a Position
    without metadata.csv (a 3D stack of 6 planes is guessed as a z-stack),
    must be the same in every input card and agree with metadata.csv.
    Save segmentation refuses a Position without metadata.csv."""
    video = np.random.default_rng(0).integers(0, 100, (6, 12, 14), np.uint16)
    exp_path = str(tmp_path / 'exp')
    write_position(exp_path, SizeT=6, channels={'phase': video}, metadata=False)
    timelapse = {'SizeT': 6, 'SizeZ': 1}

    for edited_sizes, shape in (([None], (1, 6, 12, 14)), ([timelapse], (6, 1, 12, 14))):
        capture = _CaptureRunner()
        save_dir = _sizes_workflow(
            str(tmp_path / f'sizes{len(shape)}{shape[0]}'), exp_path, edited_sizes
        )
        run_workflow(save_dir, capture=capture)
        assert capture.captured[0].data.shape == shape

    save_dir = _sizes_workflow(
        str(tmp_path / 'other'), exp_path, [timelapse, {'SizeT': 1, 'SizeZ': 6}]
    )
    with pytest.raises(execution_data.WorkflowError, match='set the same sizes'):
        run_workflow(save_dir, capture=_CaptureRunner())

    save_dir = _sizes_workflow(str(tmp_path / 'save'), exp_path, [timelapse], save=True)
    with pytest.raises(execution_data.WorkflowError, match='no metadata.csv'):
        run_workflow(save_dir, capture=_CaptureRunner())

    exp_path = str(tmp_path / 'exp_metadata')
    write_position(exp_path, SizeT=6, channels={'phase': video})
    save_dir = _sizes_workflow(str(tmp_path / 'agree'), exp_path, [timelapse])
    run_workflow(save_dir, capture=_CaptureRunner())
    save_dir = _sizes_workflow(
        str(tmp_path / 'contradict'), exp_path, [{'SizeT': 1, 'SizeZ': 6}]
    )
    with pytest.raises(execution_data.WorkflowError, match='metadata.csv of'):
        run_workflow(save_dir, capture=_CaptureRunner())


def test_2d_segmentation_card_with_edited_sizes_on_zstacks(tmp_path):
    """A 2D segmentation card stores SizeZ 1 also for z-stack images: its
    edited sizes give only SizeT, with and without metadata.csv."""
    for metadata in (True, False):
        exp_path = str(tmp_path / f'exp{metadata}')
        write_position(exp_path, SizeT=1, SizeZ=5, metadata=metadata)
        save_dir = write_workflow(
            str(tmp_path / f'workflow{metadata}'),
            {
                0: ('input_segmentation', {
                    'selected_value': 'segm', 'metadata_state': {},
                    'edited_sizes': {'SizeT': 1, 'SizeZ': 1},
                }),
                1: ('capture', {}),
                2: ('input_image', {'selected_value': 'phase', 'metadata_state': {}}),
                3: ('capture', {}),
            },
            [((0, 0), (1, 0)), ((2, 0), (3, 0))],
            {exp_path: ['Position_1']},
        )
        capture = _CaptureRunner()
        run_workflow(save_dir, capture=capture)
        assert [data.data.shape for data in capture.captured] == [
            (1, 1, 12, 14), (1, 5, 12, 14)
        ]


class _StepRunner(execution_engine.CardRunner):
    """Test-only card 'step': copies input 0 and records, when it runs,
    which inputs of the earlier steps are still alive."""
    card_key = 'step'

    def __init__(self):
        self.refs = []
        self.alive = []

    def run(self, card, inputs, position, context, region=None):
        self.refs.append(weakref.ref(inputs[0]))
        self.alive.append([ref() is not None for ref in self.refs])
        return {0: dataclasses.replace(inputs[0], data=inputs[0].data.copy())}


def test_outputs_are_released_after_their_last_reader(tmp_path):
    """An output is dropped once the last card that reads it ran (peak
    memory of a long chain of steps)."""
    exp_path = str(tmp_path / 'exp')
    write_position(exp_path)
    save_dir = write_workflow(
        str(tmp_path / 'workflow'),
        {
            0: ('input_image', {'selected_value': 'phase', 'metadata_state': {}}),
            1: ('step', {}), 2: ('step', {}), 3: ('step', {}),
        },
        [((0, 0), (1, 0)), ((1, 0), (2, 0)), ((2, 0), (3, 0))],
        {exp_path: ['Position_1']},
    )
    step = _StepRunner()
    runners = execution_engine.card_runners()
    runners['step'] = step
    execution_engine.WorkflowExecution(
        execution_engine.Workflow(save_dir, runners=runners),
        context=execution_engine.RunContext(logger_func=lambda line: None),
    ).run()
    assert step.alive == [[True], [False, True], [False, False, True]]


def test_save_segmentation_writes_the_table_before_the_labels(
        tmp_path, monkeypatch
    ):
    """A table that cannot be written (open in another program) stops the
    run before the segmentation it describes is replaced."""
    exp_path = str(tmp_path / 'exp')
    images_path = write_position(exp_path)
    cca_df = table_utils.getBaseCca_df([1, 2])
    pd.concat([cca_df, cca_df], keys=[0, 1], names=['frame_i']).to_csv(
        os.path.join(images_path, f'{BASENAME}acdc_output.csv')
    )
    save_dir = write_workflow(
        str(tmp_path / 'workflow'),
        {
            0: ('input_segmentation', {'selected_value': 'segm', 'metadata_state': {}}),
            1: ('save_segmentation', {'end_name': 'out'}),
        },
        [((0, 0), (1, 0))],
        {exp_path: ['Position_1']},
    )
    monkeypatch.setattr(
        load, 'save_acdc_df_file', mock.Mock(side_effect=PermissionError)
    )
    with pytest.raises(PermissionError):
        run_workflow(save_dir)
    assert not os.path.exists(
        os.path.join(images_path, f'{BASENAME}segm_out.npz')
    )


def test_save_card_names(tmp_path):
    """End names are checked as the save dialogs check them (a workflow
    file must not write outside the Images folder), Save segmentation
    names must not contain "segm", and two save cards of the same type
    must not write the same files (names equal up to case)."""
    exp_path = str(tmp_path / 'exp')
    write_position(exp_path)
    positions = {exp_path: ['Position_1']}
    for card_key, end_name, match in (
            ('save_image', os.path.join('..', '..', 'x'), 'not valid'),
            ('save_image', 'with space', 'not valid'),
            ('save_segmentation', 'mysegm', '"segm"'),
        ):
        input_card = (
            ('input_image', {'selected_value': 'phase', 'metadata_state': {}})
            if card_key == 'save_image' else
            ('input_segmentation', {'selected_value': 'segm', 'metadata_state': {}})
        )
        save_dir = write_workflow(
            str(tmp_path / f'{card_key}{len(end_name)}'),
            {0: input_card, 1: (card_key, {'end_name': end_name})},
            [((0, 0), (1, 0))], positions
        )
        with pytest.raises(execution_data.WorkflowError, match=match):
            run_workflow(save_dir)
    assert not os.path.exists(os.path.join(exp_path, 'Position_1', 'x.tif'))

    cards = {
        0: ('input_segmentation', {'selected_value': 'segm', 'metadata_state': {}}),
        1: ('save_segmentation', {'end_name': 'Out'}),
        2: ('save_segmentation', {'end_name': 'out'}),
    }
    lines = [((0, 0), (1, 0)), ((0, 0), (2, 0))]
    save_dir = write_workflow(str(tmp_path / 'same'), cards, lines, positions)
    with pytest.raises(execution_data.WorkflowError, match='card 1.*card 2'):
        execution_engine.Workflow(save_dir)

    # Different file names
    cards[2] = ('save_image', {'end_name': 'out'})
    save_dir = write_workflow(str(tmp_path / 'types'), cards, lines, positions)
    execution_engine.Workflow(save_dir)


# ---------------------------------------------------------------------------
# Segmentation cards (`execution/segmentation.py`): segment, post-process,
# track
# ---------------------------------------------------------------------------

def _load_segm(images_path, endname):
    return np.load(
        os.path.join(images_path, f'{BASENAME}segm_{endname}.npz')
    )['arr_0']


def _squares_video(SizeT=2, shape=(12, 14)):
    """Two bright squares on a dark background in every frame."""
    video = np.full((SizeT, *shape), 10, np.uint16)
    video[:, 2:5, 2:5] = 900
    video[:, 7:10, 8:12] = 900
    return video


def test_thresholding_segments_and_saves(tmp_path):
    """Input image -> Segment (automatic thresholding) -> Save segmentation:
    one 2D frame at a time (the model reads a 3D array as a z-stack)."""
    exp_path = str(tmp_path / 'exp')
    images_path = write_position(exp_path, channels={'phase': _squares_video()})
    ini = (
        '[thresholding.segment]\ngauss_sigma = 0.0\n'
        'threshold_method = threshold_otsu\nsegment_3D_volume = False\n'
    )
    save_dir = write_workflow(
        str(tmp_path / 'workflow'),
        {
            0: ('input_image', {'selected_value': 'phase', 'metadata_state': {}}),
            1: ('segment', ini, 'Automatic thresholding'),
            2: ('save_segmentation', {'end_name': 'thresh'}),
        },
        [((0, 0), (1, 0)), ((1, 0), (2, 0))],
        {exp_path: ['Position_1']},
    )
    run_workflow(save_dir)

    segm = _load_segm(images_path, 'thresh')
    assert segm.dtype == np.uint32 and segm.shape == (2, 12, 14)
    for lab in segm:
        assert set(np.unique(lab)) == {0, 1, 2}
        assert np.all(lab[2:5, 2:5] > 0) and np.all(lab[7:10, 8:12] > 0)


def test_thresholding_segments_3d_volumes_only_of_zstacks(monkeypatch):
    """A confirmed "Segment 3D volume" (the card keeps it for 2D inputs)
    reaches the model only for z-stacks."""
    calls = []
    segment = core_segmentation.segm_model_segment

    def recordingSegment(model, image, model_kwargs, **kwargs):
        calls.append((image.ndim, model_kwargs['segment_3D_volume']))
        return segment(model, image, model_kwargs, **kwargs)

    monkeypatch.setattr(core_segmentation, 'segm_model_segment', recordingSegment)
    runner = segmentation_runners.SegmentRunner()
    context = execution_engine.RunContext(logger_func=lambda text: None)
    card = execution_engine.CardSpec(
        '1', 'segment', 'Segment', {'thresholding.segment': {
            'gauss_sigma': '0.0', 'threshold_method': 'threshold_otsu',
            'segment_3D_volume': 'True',
        }}, 'Automatic thresholding', {0: ('0', 0)},
    )
    assert runner.prepare(card, context)
    for SizeZ in (1, 3):
        video = np.repeat(_squares_video(SizeT=1)[:, None], SizeZ, axis=1)
        image = execution_data.WorkflowData('img', video)
        runner.run(card, {0: image}, POSITION, context)
    runner.release(card, context)
    assert calls == [(2, False), (3, True)]


class _FakeModel:
    def __init__(self, calls, bad=False, writes=False):
        self.calls = calls
        self.bad = bad
        # Writes into its image, as some models do
        self.writes = writes

    def segment(self, image, flag=False, size=1, name='a'):
        self.calls.append(('segment', image.shape, flag, size, name))
        if self.bad:
            return np.zeros((3, 3))
        # (Y, X, channels) with a second channel
        lab = (image[..., 0] if image.ndim == 3 else image) > 500
        if self.writes:
            image[...] = 0
        return lab

    def segment3DT(self, video, signals=None, flag=False, size=1, name='a'):
        self.calls.append(('segment3DT', video.shape, flag, size, name, signals))
        lab = video > 500
        if self.writes:
            video[...] = 0
        return lab

    def second_ch_img_to_stack(self, first, second):
        return np.stack([first, second], axis=-1)


class _FakeExecution:
    """`ModelExecution` of an in-process model with three segment
    parameters."""
    backend_type = 'in_process'

    def __init__(self, model_name, executions):
        self.model_name = model_name
        self.calls = []
        self.stopped = False
        executions.append(self)

    def prepare(self):
        ArgSpec = segm_models.ArgSpec
        return (
            [ArgSpec('threshold', 0, int, '', '')],
            [ArgSpec('flag', False, bool, '', ''), ArgSpec('size', 1, int, '', ''),
             ArgSpec('name', 'a', str, '', '')],
            None,
        )

    def init_model(self, init_kwargs, is_rgb=None):
        self.init = (init_kwargs, is_rgb)
        self.model = _FakeModel(
            self.calls, bad=self.model_name == 'bad',
            writes=self.model_name == 'writes',
        )
        return self.model

    def release(self, model):
        self.released = model

    def stop(self):
        self.stopped = True


def _fake_model_ini(model_name, reduce_memory):
    return (
        f'[{model_name}.init]\nthreshold = 7\n'
        f'[{model_name}.segment]\nflag = True\nsize = 3\nname = None\n'
        f'[{model_name}.additional_segm_params]\n'
        f'Reduce memory usage = {reduce_memory}\n'
    )


def test_model_gets_cast_parameters_and_second_channel(tmp_path):
    """The saved INI text is cast with the model's argument specs; input 2
    is stacked as second channel (`is_rgb`); "Reduce memory usage" False
    sends the whole 2D time-lapse to `segment3DT`."""
    exp_path = str(tmp_path / 'exp')
    images_path = write_position(
        exp_path, channels={'phase': _squares_video(), 'GFP': None}
    )
    save_dir = write_workflow(
        str(tmp_path / 'workflow'),
        {
            0: ('input_image', {'selected_value': 'phase', 'metadata_state': {}}),
            1: ('input_image', {'selected_value': 'GFP', 'metadata_state': {}}),
            2: ('segment', _fake_model_ini('fake', True), 'fake'),
            3: ('segment', _fake_model_ini('fake', False), 'fake'),
            4: ('save_segmentation', {'end_name': 'frames'}),
            5: ('save_segmentation', {'end_name': 'video'}),
        },
        [((0, 0), (2, 0)), ((1, 0), (2, 1)), ((0, 0), (3, 0)),
         ((2, 0), (4, 0)), ((3, 0), (5, 0))],
        {exp_path: ['Position_1']},
    )
    executions = []
    run_workflow(
        save_dir,
        model_execution_factory=lambda name: _FakeExecution(name, executions),
    )

    per_frame, whole_video = executions
    assert per_frame.init == ({'threshold': 7}, True)
    assert per_frame.calls == [
        ('segment', (12, 14, 2), True, 3, None),
        ('segment', (12, 14, 2), True, 3, None),
    ]
    assert whole_video.init == ({'threshold': 7}, None)
    [(method, shape, flag, size, name, signals)] = whole_video.calls
    assert (method, shape, flag, size, name) == (
        'segment3DT', (2, 12, 14), True, 3, None
    )
    assert signals[1] is False
    assert all(execution.stopped for execution in executions)
    assert per_frame.released is per_frame.model

    for endname in ('frames', 'video'):
        segm = _load_segm(images_path, endname)
        assert segm.dtype == np.uint32 and segm.shape == (2, 12, 14)
        assert np.all(segm[:, 2:5, 2:5] == 1) and segm.sum() == 2 * 21


def test_model_output_of_another_shape_stops_the_run(tmp_path):
    exp_path = str(tmp_path / 'exp')
    write_position(exp_path)
    save_dir = write_workflow(
        str(tmp_path / 'workflow'),
        {
            0: ('input_image', {'selected_value': 'phase', 'metadata_state': {}}),
            1: ('segment', _fake_model_ini('bad', True), 'bad'),
        },
        [((0, 0), (1, 0))],
        {exp_path: ['Position_1']},
    )
    executions = []
    with pytest.raises(execution_data.WorkflowError, match='card 1.*Position_1'):
        run_workflow(
            save_dir,
            model_execution_factory=lambda name: _FakeExecution(name, executions),
        )
    assert executions[0].stopped


def test_in_process_model_gets_a_copy_and_the_crop_is_kept(tmp_path):
    """A model of this process that writes into its image changes neither
    the input (per frame and whole time-lapse) nor its other users; the
    segmentation keeps the image's crop; a second channel cropped otherwise
    is refused."""
    executions = []
    context = execution_engine.RunContext(
        logger_func=lambda text: None,
        model_execution_factory=lambda name: _FakeExecution(name, executions),
    )
    runner = segmentation_runners.SegmentRunner()
    video = _squares_video().reshape((2, 1, 12, 14))
    image = execution_data.WorkflowData('img', video.copy(), crop=CROP)
    for card_id, reduce_memory in (('1', True), ('2', False)):
        ini_path = tmp_path / f'{card_id}.ini'
        ini_path.write_text(_fake_model_ini('writes', reduce_memory))
        card = execution_engine.CardSpec(
            card_id, 'segment', 'Segment',
            segmentation_runners.read_ini(str(ini_path)), 'writes',
            {0: ('0', 0)},
        )
        assert runner.prepare(card, context)
        out = runner.run(card, {0: image}, POSITION, context)[0]
        runner.release(card, context)
        assert np.array_equal(image.data, video)
        assert out.crop == CROP and out.data[:, 0, 2:5, 2:5].all()
    assert [execution.calls[0][0] for execution in executions] == [
        'segment', 'segment3DT'
    ]

    card = execution_engine.CardSpec(
        '3', 'segment', 'Segment', {}, 'writes', {0: ('0', 0), 1: ('1', 0)}
    )
    second = execution_data.WorkflowData('img', video.copy())
    with pytest.raises(execution_data.WorkflowError, match='not cropped the same'):
        runner.run(card, {0: image, 1: second}, POSITION, context)


def _postprocess_card(content, inputs=(0,)):
    return execution_engine.CardSpec(
        '5', 'postprocess_segmentation', 'Post-process', content, None,
        {port: (str(port), 0) for port in inputs},
    )


def _segm_with_small_object():
    """Frame 0: objects 1 (3 x 3) and 2 (4 x 5); frame 1: object 2 only."""
    segm = np.zeros((2, 1, 12, 14), np.uint32)
    segm[0, 0, 2:5, 2:5] = 1
    segm[:, 0, 6:10, 7:12] = 2
    return execution_data.WorkflowData('segm', segm)


def test_postprocess_filters_without_and_with_measurements():
    """Disabled filters (None) are skipped; measurement ranges of input 2
    ('<section>/<column>') remove the objects outside them, per frame;
    the input is not changed."""
    runner = segmentation_runners.PostProcessSegmentationRunner()
    context = execution_engine.RunContext()
    kwargs = {'min_solidity': None, 'min_area': 10, 'max_elongation': None,
              'min_obj_no_zslices': 0}
    segm = _segm_with_small_object()
    original = segm.data.copy()

    card = _postprocess_card({
        'kwargs': kwargs, 'selected_features_range': {},
        'selected_features_group': {},
    })
    out = runner.run(card, {0: segm}, None, context)[0].data
    assert np.array_equal(segm.data, original)
    assert set(np.unique(out[0])) == {0, 2} and np.array_equal(out[1], original[1])

    metrics = execution_data.WorkflowData(
        'metrics',
        pd.DataFrame(
            {'cell_area_pxl': [9, 20, 20]},
            index=pd.MultiIndex.from_tuples(
                [(0, 1), (0, 2), (1, 2)], names=['frame_i', 'Cell_ID']
            ),
        ),
    )
    no_filters = dict.fromkeys(kwargs)
    card = _postprocess_card({
        'kwargs': no_filters,
        'selected_features_range': {'Size/cell_area_pxl': [None, 15]},
        'selected_features_group': {'Size/cell_area_pxl': 'external_metrics'},
    }, inputs=(0, 1))
    out = runner.run(card, {0: segm, 1: metrics}, None, context)[0].data
    assert set(np.unique(out[0])) == {0, 1} and not out[1].any()

    card.content['selected_features_range'] = {'Size/cell_vol_fl': [1, None]}
    with pytest.raises(execution_data.WorkflowError, match='"Size/cell_vol_fl"'):
        runner.run(card, {0: segm, 1: metrics}, None, context)
    with pytest.raises(execution_data.WorkflowError, match='no measurements'):
        runner.run(_postprocess_card(card.content), {0: segm}, None, context)


def test_postprocess_keeps_the_annotations_only_if_no_object_is_removed():
    """The table and tracked lost centroids of a tracker (or of an input
    segmentation) are passed on when no object was removed, else dropped
    with a log line; the crop is always kept."""
    runner = segmentation_runners.PostProcessSegmentationRunner()
    lines = []
    context = execution_engine.RunContext(logger_func=lines.append)
    segm = dataclasses.replace(
        _segm_with_small_object(),
        table=pd.DataFrame({'generation_num_tree': [1, 1, 1]}),
        tracked_lost_centroids={0: [], 1: [(3.0, 3.0)]}, crop=CROP,
    )
    kwargs = {'min_solidity': None, 'min_area': 5, 'max_elongation': None,
              'min_obj_no_zslices': 0}
    card = _postprocess_card({
        'kwargs': kwargs, 'selected_features_range': {},
        'selected_features_group': {},
    })
    out = runner.run(card, {0: segm}, POSITION, context)[0]
    assert out.table is segm.table and out.crop == CROP
    assert out.tracked_lost_centroids is segm.tracked_lost_centroids
    assert not lines

    card.content['kwargs'] = {**kwargs, 'min_area': 10}
    out = runner.run(card, {0: segm}, POSITION, context)[0]
    assert out.table is None and out.tracked_lost_centroids is None
    assert out.crop == CROP and not out.data[0, 0, 3, 3]
    [line] = lines
    assert 'card 5' in line and 'Position_1' in line and 'not passed on' in line


def _untracked_video():
    """Frame 0: objects 1, 2; frame 1: the same objects as 2, 1; frame 2:
    as 5, 7, the first moved by one pixel."""
    video = np.zeros((3, 12, 14), np.uint32)
    video[0, 2:6, 2:6], video[0, 7:11, 8:12] = 1, 2
    video[1, 2:6, 2:6], video[1, 7:11, 8:12] = 2, 1
    video[2, 3:7, 2:6], video[2, 7:11, 8:12] = 5, 7
    return video


def test_cellacdc_tracker_keeps_the_ids(tmp_path):
    exp_path = str(tmp_path / 'exp')
    images_path = write_position(
        exp_path, SizeT=3, segms={'segm': _untracked_video()}
    )
    save_dir = write_workflow(
        str(tmp_path / 'workflow'),
        {
            0: ('input_segmentation', {'selected_value': 'segm', 'metadata_state': {}}),
            1: ('track', {'IoA_thresh': 0.4}, 'CellACDC'),
            2: ('save_segmentation', {'end_name': 'tracked'}),
        },
        [((0, 0), (1, 0)), ((1, 0), (2, 0))],
        {exp_path: ['Position_1']},
    )
    run_workflow(save_dir)

    tracked = _load_segm(images_path, 'tracked')
    assert tracked.dtype == np.uint32
    for lab in tracked:
        assert lab[4, 4] == 1 and lab[8, 10] == 2
    # The Cell-ACDC tracker makes no table
    assert not os.path.exists(
        os.path.join(images_path, f'{BASENAME}acdc_output_tracked.csv')
    )


def test_tracker_table_is_attached_without_writing_files(tmp_path):
    """The lineage table of the normal division tracker (INI parameters)
    comes with the segmentation; nothing is written during the run (no
    lost-centroids JSON)."""
    exp_path = str(tmp_path / 'exp')
    images_path = write_position(
        exp_path, SizeT=3, segms={'segm': _untracked_video()}
    )
    position = execution_data.Position(images_path)
    files_before = set(os.listdir(images_path))
    name = 'CellACDC_normal_division'
    card = execution_engine.CardSpec(
        '1', 'track', 'Track', {
            f'{name}.init': {'annotate_objects_tracked_second_step': 'True'},
            f'{name}.segment': {'IoA_thresh': '0.4', 'record_lineage': 'True'},
        }, name, {0: ('0', 0)},
    )
    runner = segmentation_runners.TrackRunner()
    context = execution_engine.RunContext(logger_func=lambda text: None)
    assert runner.prepare(card, context)
    assert context.resources['1'].track_kwargs == {
        'IoA_thresh': 0.4, 'record_lineage': True
    }
    segm = execution_data.WorkflowData(
        'segm', _untracked_video().reshape((3, 1, 12, 14))
    )
    out = runner.run(card, {0: segm}, position, context)[0]
    runner.release(card, context)

    assert set(os.listdir(images_path)) == files_before
    assert out.data.shape == (3, 1, 12, 14) and out.data.dtype == np.uint32
    assert out.data[2, 0, 4, 4] == out.data[0, 0, 4, 4]
    assert out.table.index.names == ['frame_i', 'Cell_ID']
    assert 'generation_num_tree' in out.table.columns
    assert set(out.table.index.get_level_values('frame_i')) == {0, 1, 2}


def test_normal_division_tracker_passes_its_lost_centroids_and_the_crop():
    """The centroids of the mothers that divided come with the tracked
    segmentation ({frame_i: [(y, x)]}, as `loadData.saveTrackedLostCentroids`
    saves them), which keeps the input's crop; the table of the input
    segmentation is not passed on (logged); an image cropped otherwise is
    refused."""
    name = 'CellACDC_normal_division'
    content = {f'{name}.init': {}, f'{name}.segment': {'IoA_thresh': '0.8'}}
    card = execution_engine.CardSpec(
        '1', 'track', 'Track', content, name, {0: ('0', 0)}
    )
    runner = segmentation_runners.TrackRunner()
    lines = []
    context = execution_engine.RunContext(logger_func=lines.append)
    assert runner.prepare(card, context)
    # Frame 0: object 1; frames 1, 2: its daughters (rows 2-5 and 6-9)
    video = np.zeros((3, 1, 12, 14), np.uint32)
    video[0, 0, 2:10, 3:11] = 1
    video[1:, 0, 2:6, 3:11] = 4
    video[1:, 0, 6:10, 3:11] = 3
    table = pd.DataFrame({'cell_cycle_stage': ['G1']})
    segm = execution_data.WorkflowData('segm', video, table=table, crop=CROP)
    out = runner.run(card, {0: segm}, POSITION, context)[0]
    assert out.tracked_lost_centroids == {0: [], 1: [(5.5, 6.5)], 2: []}
    assert out.crop == CROP and out.table is not table
    assert [line for line in lines if 'not passed on' in line] == [
        '    card 1 ("Track"): the annotation table of the segmentation of '
        'Position_1 is not passed on, because tracking changes the IDs.'
    ]

    card.inputs[1] = ('2', 0)
    image = execution_data.WorkflowData('img', np.zeros((3, 1, 12, 14)))
    with pytest.raises(execution_data.WorkflowError, match='not cropped the same'):
        runner.run(card, {0: segm, 1: image}, POSITION, context)
    runner.release(card, context)


def test_track_passes_a_single_frame_through():
    """A single frame has nothing to track: it passes through."""
    context = execution_engine.RunContext()
    runner = segmentation_runners.TrackRunner()
    segm = execution_data.WorkflowData('segm', np.ones((1, 1, 4, 4), np.uint32))
    card = execution_engine.CardSpec('2', 'track', 'Track', {}, 'CellACDC', {0: ('0', 0)})
    assert runner.run(card, {0: segm}, None, context)[0] is segm


def test_btrack_volume_text():
    """The BayesianTracker volume of its window and of Track cards."""
    assert segm_models.btrack_volume('  (0, 512), (0, 256)  ') == (
        (0, 512), (0, 256), (-1e5, 1e5)
    )
    assert segm_models.btrack_volume('(0, 5), (0, 6), (0, 3)') == (
        (0, 5), (0, 6), (0, 3)
    )
    with pytest.raises(ValueError, match='x and y'):
        segm_models.btrack_volume('(0, 512)')


# --- Set measurements card (`execution/measurements.py`) ---

# Data cut by a Crop card from a 20 x 24 frame
CROP = {'y_top': 3, 'x_left': 5, 'SizeY': 20, 'SizeX': 24}

MEASUREMENTS_INI = """\
[Input 1]
Input 1_mean = Yes
Input 1_sum = Yes

[Physical measurements]
cell_area_pxl = Yes

[Morphological properties]
solidity = Yes
"""


def files_content(folder):
    """{relative path: bytes} of every file in `folder`."""
    content = {}
    for root, _, files in os.walk(folder):
        for file in files:
            path = os.path.join(root, file)
            with open(path, 'rb') as f:
                content[os.path.relpath(path, folder)] = f.read()
    return content


def measurements_workflow(
        save_dir, exp_path, image_selection='GFP', save=True,
        selection=MEASUREMENTS_INI
    ):
    """Input image (card 0) and segmentation (card 1) -> Set measurements
    (card 2, `selection`) -> Save segmentation (card 3, input 2 the
    measurements)."""
    cards = {
        0: ('input_image', {'selected_value': image_selection, 'metadata_state': {}}),
        1: ('input_segmentation', {'selected_value': 'segm', 'metadata_state': {}}),
        2: ('set_measurements', selection),
    }
    lines = [((1, 0), (2, 0)), ((0, 0), (2, 1))]
    if save:
        cards[3] = ('save_segmentation', {'end_name': 'measured'})
        lines += [((1, 0), (3, 0)), ((2, 0), (3, 1))]
    return write_workflow(save_dir, cards, lines, {exp_path: ['Position_1']})


def test_set_measurements_saved_with_the_segmentation(tmp_path):
    """The Save segmentation card writes the selected measurements of the
    workflow's image and segmentation, with their values; the Set
    measurements card itself writes no file."""
    exp_path = str(tmp_path / 'exp')
    rng = np.random.default_rng(0)
    gfp = rng.integers(0, 1000, (2, 12, 14), dtype=np.uint16)
    images_path = write_position(exp_path, channels={'GFP': gfp})
    segm = np.load(os.path.join(images_path, f'{BASENAME}segm.npz'))['arr_0']

    before = files_content(images_path)
    run_workflow(measurements_workflow(
        str(tmp_path / 'no_save'), exp_path, save=False
    ))
    assert files_content(images_path) == before

    run_workflow(measurements_workflow(str(tmp_path / 'workflow'), exp_path))
    csv_path = os.path.join(images_path, f'{BASENAME}acdc_output_measured.csv')
    df = pd.read_csv(csv_path).set_index(['frame_i', 'Cell_ID'])
    for frame_i in range(2):
        for ID in (1, 2):
            mask = segm[frame_i] == ID
            row = df.loc[(frame_i, ID)]
            assert row['Input 1_mean'] == pytest.approx(gfp[frame_i][mask].mean())
            assert row['Input 1_sum'] == pytest.approx(gfp[frame_i][mask].sum())
            assert row['cell_area_pxl'] == mask.sum()
            yc, xc = np.argwhere(mask).mean(axis=0)
            assert (row['y_centroid'], row['x_centroid']) == (yc, xc)
    assert 'solidity' in df.columns
    # Not selected
    for col in ('Input 1_median', 'cell_vol_fl', 'area', 'Input 1_autoBkgr_bkgrVal_median'):
        assert col not in df.columns
    saved_segm = np.load(
        os.path.join(images_path, f'{BASENAME}segm_measured.npz')
    )['arr_0']
    assert np.array_equal(saved_segm, segm)


def test_set_measurements_keeps_the_tracker_table(tmp_path):
    """The table of a tracker (here a lineage column) is the base of the
    measurements and is not changed; the crop of the inputs is kept, inputs
    cropped differently are refused."""
    exp_path = str(tmp_path / 'exp')
    images_path = write_position(exp_path, channels={'GFP': None})
    position = execution_data.Position(images_path)
    segm = execution_data.segm_to_tzyx(
        np.load(os.path.join(images_path, f'{BASENAME}segm.npz'))['arr_0'], 2, 1
    )
    table = pd.DataFrame(
        {'generation_num_tree': [1, 2, 1, 2]},
        index=pd.MultiIndex.from_product(
            [[0, 1], [1, 2]], names=['frame_i', 'Cell_ID']
        )
    )
    table_copy = table.copy()
    image = execution_data.WorkflowData(
        'img', execution_data.to_tzyx(
            load.load_image_file(os.path.join(images_path, f'{BASENAME}GFP.tif')),
            2, 1
        ), crop=CROP
    )
    segm_data = execution_data.WorkflowData(
        'segm', segm, table=table, crop=CROP
    )
    card = execution_engine.CardSpec(
        '2', 'set_measurements', 'Set measurements',
        {'selection_mapper': {'Input 1': {'Input 1_mean': 'Yes'}}}, None, {}
    )
    runner = execution_engine.card_runners()['set_measurements']
    context = execution_engine.RunContext(logger_func=lambda text: None)
    outputs = runner.run(card, {0: segm_data, 1: image}, position, context)
    metrics = outputs[0]
    assert metrics.kind == 'metrics' and metrics.SizeT == 2
    assert metrics.crop == CROP
    assert metrics.data.index.names == ['frame_i', 'Cell_ID']
    assert metrics.data['generation_num_tree'].tolist() == [1, 2, 1, 2]
    assert metrics.data['Input 1_mean'].notna().all()
    pd.testing.assert_frame_equal(table, table_copy)

    uncropped = dataclasses.replace(image, crop=None)
    with pytest.raises(
            execution_data.WorkflowError,
            match='segmentation and input 2 of card 2 .* not cropped the same'
        ):
        runner.run(card, {0: segm_data, 1: uncropped}, position, context)


@pytest.mark.parametrize('selection, equations, match', [
    # Custom measurement and combined equation missing on this computer, a
    # z-stack measurement of 2D data, unknown size and mixed measurements
    (
        '[Input 1]\nInput 1_mean = Yes\nInput 1_notinstalled = Yes\n'
        'Input 1_ratio = Yes\nInput 1_mean_maxProj = Yes\n'
        '[Physical measurements]\nbogus_size = Yes\n'
        '[Mixed channels combined measurements]\nmixed = Yes\n',
        '',
        r'cannot compute these selected measurements in \S+: '
        'Input 1_notinstalled, Input 1_ratio, Input 1_mean_maxProj, '
        r'bogus_size, mixed\. ',
    ),
    # Combined measurements whose equation fails (they were NaN or left
    # out without a message)
    (
        '[Input 1]\nInput 1_bad = Yes\n',
        '[equations]\nInput 1_bad = `Input 1_mean` + not_a_column\n',
        r'"Input 1_bad = `Input 1_mean` \+ not_a_column" cannot be evaluated',
    ),
    (
        '[Input 1]\nInput 1_mean = Yes\n'
        '[Mixed channels combined measurements]\nmixed = Yes\n',
        '[mixed_channels_equations]\n'
        'mixed = `Input 1_mean` / `Input 2_mean`\n',
        '"mixed" reads measurements that are not computed: Input 2_mean',
    ),
    # Data prep background: workflows do not read it (they were NaN)
    (
        '[Input 1]\nInput 1_amount_dataPrepBkgr = Yes\n'
        'Input 1_dataPrepBkgr_bkgrVal_median = Yes\n',
        '',
        r'cannot compute these selected measurements in \S+: '
        r'Input 1_amount_dataPrepBkgr, Input 1_dataPrepBkgr_bkgrVal_median\. ',
    ),
], ids=[
    'uncomputable', 'failing_equation', 'mixed_missing_input',
    'data_prep_background'
])
def test_set_measurements_refuses_what_it_cannot_compute(
        tmp_path, monkeypatch, selection, equations, match
    ):
    """Selected measurements that cannot be computed and combined
    measurements that fail stop the run (they were saved as zeros or NaN,
    e.g. running a workflow on another computer)."""
    # No custom measurements or equations of the user profile
    metrics_path = tmp_path / 'acdc-metrics'
    os.makedirs(metrics_path)
    monkeypatch.setattr(measurements, 'acdc_metrics_path', str(metrics_path))
    exp_path = str(tmp_path / 'exp')
    images_path = write_position(exp_path, channels={'GFP': None})
    ini_path = os.path.join(images_path, f'{BASENAME}custom_combine_metrics.ini')
    with open(ini_path, 'w') as file:
        file.write(equations)
    save_dir = measurements_workflow(
        str(tmp_path / 'workflow'), exp_path, selection=selection
    )
    with pytest.raises((execution_data.WorkflowError, ValueError), match=match):
        run_workflow(save_dir)
    assert not os.path.exists(
        os.path.join(images_path, f'{BASENAME}acdc_output_measured.csv')
    )


def test_set_measurements_custom_measurement_errors_stop_the_run(
        tmp_path, monkeypatch
    ):
    """A custom measurement that raises stops the run (it was saved as a
    NaN column without a message)."""
    def boom(*args, **kwargs):
        raise RuntimeError('boom failed')

    monkeypatch.setattr(
        measurements, 'get_custom_metrics_func', lambda: {'boom': boom}
    )
    exp_path = str(tmp_path / 'exp')
    images_path = write_position(exp_path, channels={'GFP': None})
    save_dir = measurements_workflow(
        str(tmp_path / 'workflow'), exp_path,
        selection='[Input 1]\nInput 1_boom = Yes\n'
    )
    with pytest.raises(ValueError, match='(?s)Input 1_boom: .*boom failed'):
        run_workflow(save_dir)
    assert not os.path.exists(
        os.path.join(images_path, f'{BASENAME}acdc_output_measured.csv')
    )


@pytest.mark.parametrize('crop', [None, {'y_top': 1, 'x_left': 2, 'SizeY': 12, 'SizeX': 14}])
def test_set_measurements_of_a_segmentation_without_objects(tmp_path, crop):
    """A segmentation without objects is measured into a table without
    rows (logged), which Save segmentation writes with the empty
    segmentation, also for crops: the run goes on."""
    exp_path = str(tmp_path / 'exp')
    images_path = write_position(exp_path, channels={'GFP': None})
    position = execution_data.Position(images_path)
    runners = execution_engine.card_runners()
    logs = []
    context = execution_engine.RunContext(logger_func=logs.append)
    segm = execution_data.WorkflowData(
        'segm', np.zeros((2, 1, 5, 7), np.uint32), crop=crop
    )
    image = execution_data.WorkflowData(
        'img', np.ones((2, 1, 5, 7), np.uint16), crop=crop
    )
    card = execution_engine.CardSpec(
        '2', 'set_measurements', 'Set measurements',
        {'selection_mapper': {'Input 1': {'Input 1_mean': 'Yes'}}}, None, {}
    )
    metrics = runners['set_measurements'].run(
        card, {0: segm, 1: image}, position, context
    )[0]
    assert metrics.data.empty
    assert any('has no objects in Position_1' in line for line in logs)

    if crop is None:
        segm = execution_data.WorkflowData(
            'segm', np.zeros((2, 1, 12, 14), np.uint32)
        )
    card = execution_engine.CardSpec(
        '3', 'save_segmentation', 'Save segmentation', {'end_name': 'empty'},
        None, {}
    )
    runners['save_segmentation'].run(
        card, {0: segm, 1: metrics}, position, context
    )
    saved = _load_segm(images_path, 'empty')
    assert saved.shape == (2, 12, 14) and not saved.any()
    df = pd.read_csv(
        os.path.join(images_path, f'{BASENAME}acdc_output_empty.csv')
    )
    assert df.empty


def test_set_measurements_auto_background_of_crops_of_aligned_data(tmp_path):
    """The alignment padding of the whole frame is not masked out of the
    auto background of a crop: its edge rows are real pixels."""
    exp_path = str(tmp_path / 'exp')
    images_path = write_position(exp_path, channels={'GFP': None})
    position = execution_data.Position(images_path)
    position.posData.loaded_shifts = np.array([[2, 0], [2, 0]])
    crop = {'y_top': 1, 'x_left': 2, 'SizeY': 12, 'SizeX': 14}
    labels = np.zeros((2, 1, 5, 7), np.uint32)
    labels[:, 0, 3:5, 5:7] = 1
    image = np.arange(2 * 5 * 7, dtype=np.uint16).reshape((2, 1, 5, 7))
    card = execution_engine.CardSpec(
        '2', 'set_measurements', 'Set measurements',
        {'selection_mapper': {
            'Input 1': {'Input 1_autoBkgr_bkgrVal_mean': 'Yes'}
        }}, None, {}
    )
    metrics = execution_engine.card_runners()['set_measurements'].run(
        card, {
            0: execution_data.WorkflowData('segm', labels, crop=crop),
            1: execution_data.WorkflowData('img', image, crop=crop),
        }, position,
        execution_engine.RunContext(logger_func=lambda text: None)
    )[0]
    for frame_i in range(2):
        expected = image[frame_i, 0][labels[frame_i, 0] == 0].mean()
        assert metrics.data.loc[
            (frame_i, 1), 'Input 1_autoBkgr_bkgrVal_mean'
        ] == pytest.approx(expected)


def test_set_measurements_refuses_other_sizes_and_zstacks(tmp_path):
    """Images of another size than the segmentation and z-stacks stop the
    run with a message naming the card."""
    exp_path = str(tmp_path / 'exp')
    write_position(exp_path, channels={'GFP': None})
    other_path = str(tmp_path / 'other.tif')
    skimage.io.imsave(other_path, np.zeros((2, 10, 14), np.uint16), check_contrast=False)
    save_dir = measurements_workflow(
        str(tmp_path / 'size'), exp_path, image_selection=other_path, save=False
    )
    with pytest.raises(execution_data.WorkflowError, match='card 2.*different sizes'):
        run_workflow(save_dir)

    zstack_exp_path = str(tmp_path / 'zstack_exp')
    write_position(zstack_exp_path, SizeZ=3, channels={'GFP': None})
    save_dir = measurements_workflow(
        str(tmp_path / 'zstack'), zstack_exp_path, save=False
    )
    with pytest.raises(execution_data.WorkflowError, match='Input 2 of card 2.*z-stack'):
        run_workflow(save_dir)


# ---------------------------------------------------------------------------
# Image cards (images.py): combine channels, pre-processing, z-stack
# manipulation, crop
# ---------------------------------------------------------------------------

def run_image_card(
        tmp_path, card_key, content, inputs=(('input_image', 'phase'),),
        save='save_image', **position_kwargs
    ):
    """Run input cards (input n to port n) -> `card_key` -> `save` on one
    Position; return the saved array (squeezed, as Cell-ACDC reads it), or
    with `save='capture'` the card's output (squeezed, not saved: e.g. a
    crop or z-projection, which the save cards put back into the Position's
    sizes or refuse)."""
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
    if save == 'capture':
        capture = _CaptureRunner()
        run_workflow(save_dir, capture=capture)
        return execution_data.squeeze_tzyx(capture.captured[0].data)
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


@pytest.mark.parametrize('dtype', [np.int16, np.uint32])
def test_preprocess_image_keeps_other_integer_data_types(tmp_path, dtype):
    """Integer types that `convert_to_dtype` does not handle: the [0, 1]
    floats of the filter are scaled back by the maximum of the type
    (`image_utils.convert_to_dtype_or_cast`), not truncated to zeros;
    raw values are cast."""
    rng = np.random.default_rng(0)
    image = rng.integers(0, 1000, (1, 1, 12, 14)).astype(dtype)
    ini_path = tmp_path / 'recipe.ini'
    ini_path.write_text(PREPROCESS_INI.format(keep=True))
    runner = image_runners.PreprocessImageRunner()
    out = _run_image_runner(
        runner, 'preprocess_image', runner.read_content(str(ini_path)),
        {0: execution_data.WorkflowData('img', image)}, [],
    ).data
    filtered = skimage.filters.gaussian(image[0, 0], sigma=1.0)
    expected = np.round(filtered * np.iinfo(dtype).max).astype(dtype)
    assert out.dtype == dtype
    assert np.abs(out[0, 0].astype(float) - expected).max() <= 1
    assert out.max() > 0
    raw = image_utils.convert_to_dtype_or_cast(image * 2.5, dtype)
    assert np.array_equal(raw, (image * 2.5).astype(dtype))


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
        save='capture', SizeZ=3, shape=(4, 5), channels={'phase': ZSTACK},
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
            2: ('capture', {}),
        },
        [((0, 0), (1, 0)), ((1, 0), (2, 0))],
        {exp_path: ['Position_1']},
    )
    capture = _CaptureRunner()
    run_workflow(save_dir, capture=capture)
    out = execution_data.squeeze_tzyx(capture.captured[0].data)
    assert np.array_equal(out, np.stack([ZSTACK[0, 2], ZSTACK[1].max(axis=0)]))


def test_zstack_expand_and_segmentations(tmp_path):
    """2D data is repeated over z; a z-stack segmentation collapses only
    with label-safe modes (max keeps the IDs)."""
    out = run_image_card(
        tmp_path / 'expand', 'zstack_manipulation',
        zstack_content(expand_2d_to_3d='repeat', num_expand_slices=3,
                       collapse_3d_to_2d='max'),
        save='capture', channels={'phase': ZSTACK[:, 0]}, shape=(4, 5),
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
        save='capture', channels={'phase': phase},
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
            2: ('capture', {}),
        },
        [((0, 0), (1, 0)), ((1, 0), (2, 0))],
        {exp_path: ['Position_1']},
    )
    capture = _CaptureRunner()
    run_workflow(save_dir, capture=capture)
    segm = np.load(os.path.join(images_path, f'{BASENAME}segm.npz'))['arr_0']
    out = execution_data.squeeze_tzyx(capture.captured[0].data)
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



def _run_image_runner(runner, card_key, content, inputs, logs):
    """Run `runner` directly on `inputs` ({port: WorkflowData}) of a
    Position named 'Position_1'; return output 0."""
    card = execution_engine.CardSpec(
        '3', card_key, 'Card', content, None,
        {port: (str(port), 0) for port in inputs},
    )
    position = mock.Mock(relPath='Position_1')
    context = execution_engine.RunContext(logger_func=logs.append)
    return runner.run(card, inputs, position, context)[0]


def _tracked_segm(SizeZ=1, crop=None):
    """A tracked segmentation with its annotation table and lost centroids."""
    segm = np.zeros((2, SizeZ, 12, 14), np.uint32)
    segm[..., 2:5, 2:5] = 1
    segm[..., 7:10, 8:12] = 2
    table = pd.DataFrame(
        {'frame_i': [0, 0], 'Cell_ID': [1, 2], 'x_centroid': [3, 9]}
    ).set_index(['frame_i', 'Cell_ID'])
    return execution_data.WorkflowData(
        'segm', segm, filename='exp_s01_segm', table=table,
        tracked_lost_centroids={1: {(3, 3)}}, crop=crop,
    )


def test_crop_sets_the_offset_and_drops_the_annotations(tmp_path):
    """A crop records where the data lies in the Position's frame (nested
    crops add their offsets) and does not pass on the table and lost
    centroids of the uncropped objects (logged); a crop that does not cut
    passes everything on."""
    roi_path = str(tmp_path / 'rois.csv')
    write_roi_table(roi_path, {0: (0, 14, 0, 12, 0), 3: (2, 9, 1, 6, 0)})
    runner = image_runners.CropImagesRunner()
    logs = []
    segm = _tracked_segm()
    out = _run_image_runner(
        runner, 'crop_images',
        crop_content('crop_data_browse', roi_id=3, source=roi_path),
        {0: segm}, logs,
    )
    assert np.array_equal(out.data, segm.data[..., 1:6, 2:9])
    assert out.crop == {'y_top': 1, 'x_left': 2, 'SizeY': 12, 'SizeX': 14}
    assert out.table is None and out.tracked_lost_centroids is None
    assert out.filename == segm.filename
    assert len(logs) == 1 and 'card 3 ("Card")' in logs[0]
    assert 'Position_1' in logs[0] and 'not passed on' in logs[0]

    # Nested: the ROI is in the Position's frame, as data prep ROIs
    write_roi_table(roi_path, {0: (3, 6, 3, 6, 0)})
    nested = _run_image_runner(
        runner, 'crop_images',
        crop_content('crop_data_browse', roi_id=0, source=roi_path),
        {0: out}, logs,
    )
    assert np.array_equal(nested.data, segm.data[..., 3:6, 3:6])
    assert nested.crop == {'y_top': 3, 'x_left': 3, 'SizeY': 12, 'SizeX': 14}
    assert len(logs) == 1

    # The ROI is the whole image: passed through with its annotations
    write_roi_table(roi_path, {0: (0, 14, 0, 12, 0)})
    same = _run_image_runner(
        runner, 'crop_images',
        crop_content('crop_data_browse', roi_id=0, source=roi_path),
        {0: segm}, logs,
    )
    assert same is segm


def test_zstack_collapse_drops_and_expand_keeps_the_table():
    """Collapsing changes the objects (table and lost centroids not passed
    on, logged); expanding keeps the table but not the 2D lost centroids;
    both keep the crop."""
    crop = {'y_top': 1, 'x_left': 2, 'SizeY': 20, 'SizeX': 30}
    runner = image_runners.ZStackManipulationRunner()
    logs = []
    collapsed = _run_image_runner(
        runner, 'zstack_manipulation', zstack_content(collapse_3d_to_2d='max'),
        {0: _tracked_segm(SizeZ=3, crop=crop)}, logs,
    )
    assert collapsed.data.shape == (2, 1, 12, 14)
    assert collapsed.table is None and collapsed.tracked_lost_centroids is None
    assert collapsed.crop == crop
    assert len(logs) == 1 and 'Position_1' in logs[0]

    logs.clear()
    segm = _tracked_segm(crop=crop)
    expanded = _run_image_runner(
        runner, 'zstack_manipulation',
        zstack_content(expand_2d_to_3d='repeat', num_expand_slices=3),
        {0: segm}, logs,
    )
    assert expanded.data.shape == (2, 3, 12, 14)
    assert expanded.table is segm.table and expanded.crop == crop
    assert expanded.tracked_lost_centroids is None
    assert len(logs) == 1 and 'lost centroids' in logs[0]


def test_combine_and_preprocess_keep_the_crop(tmp_path):
    """Combine and pre-process keep the crop of their inputs; combining
    inputs cropped differently is an error."""
    crop = {'y_top': 1, 'x_left': 2, 'SizeY': 20, 'SizeX': 30}
    rng = np.random.default_rng(0)
    image = execution_data.WorkflowData(
        'img', rng.random((2, 1, 12, 14)), filename='exp_s01_phase',
        crop=crop,
    )
    content = combine_content(
        [('img1', 'No', 0, 1), ('img2', 'binarize', 0, 1)], 'img1 * img2'
    )
    runner = image_runners.CombineChannelsRunner()
    out = _run_image_runner(
        runner, 'combine_channels', content,
        {0: image, 1: _tracked_segm(crop=crop)}, [],
    )
    assert out.crop == crop
    with pytest.raises(execution_data.WorkflowError, match='not cropped the same'):
        _run_image_runner(
            runner, 'combine_channels', content,
            {0: image, 1: _tracked_segm()}, [],
        )

    ini_path = tmp_path / 'recipe.ini'
    ini_path.write_text(PREPROCESS_INI.format(keep=False))
    runner = image_runners.PreprocessImageRunner()
    out = _run_image_runner(
        runner, 'preprocess_image', runner.read_content(str(ini_path)),
        {0: image}, [],
    )
    assert out.crop == crop and out.filename == image.filename


def test_save_cards_refuse_data_not_fitting_the_position(tmp_path):
    """A z-projection is not a channel of a z-stack Position, a segmentation
    expanded to 3D not one of a 2D Position: the save cards refuse them
    instead of writing files that contradict the metadata."""
    with pytest.raises(execution_data.WorkflowError, match='would not fit'):
        run_image_card(
            tmp_path / 'projection', 'zstack_manipulation',
            zstack_content(collapse_3d_to_2d='max'),
            SizeZ=3, shape=(4, 5), channels={'phase': ZSTACK},
        )
    with pytest.raises(execution_data.WorkflowError, match='would not fit'):
        run_image_card(
            tmp_path / 'expand', 'zstack_manipulation',
            zstack_content(expand_2d_to_3d='repeat', num_expand_slices=3),
            inputs=(('input_segmentation', 'segm'),), save='save_segmentation',
        )


def test_save_cards_put_crops_back_into_the_position(tmp_path):
    """Data cut by a Crop card is saved in the whole frame (zeros outside),
    with the centroids of its table and its tracked lost centroids moved by
    the crop offset."""
    exp_path = str(tmp_path / 'exp')
    images_path = write_position(exp_path)
    position = execution_data.Position(images_path)
    context = execution_engine.RunContext(logger_func=lambda text: None)
    runners = execution_engine.card_runners()
    crop = {'y_top': 1, 'x_left': 2, 'SizeY': 12, 'SizeX': 14}
    labels = np.zeros((2, 1, 5, 7), np.uint32)
    labels[:, 0, 1:3, 1:3] = 1
    table = pd.DataFrame(
        {'x_centroid': [1.5, 1.5], 'y_centroid': [1.5, 1.5]},
        index=pd.MultiIndex.from_tuples(
            [(0, 1), (1, 1)], names=['frame_i', 'Cell_ID']
        )
    )
    segm = execution_data.WorkflowData(
        'segm', labels, table=table, crop=crop,
        tracked_lost_centroids={1: [(1.5, 1.5)]}
    )
    card = execution_engine.CardSpec(
        '5', 'save_segmentation', 'Save segmentation', {'end_name': 'out'},
        None, {}
    )
    runners['save_segmentation'].run(card, {0: segm}, position, context)

    expected = np.zeros((2, 12, 14), np.uint32)
    expected[:, 2:4, 3:5] = 1
    assert np.array_equal(_load_segm(images_path, 'out'), expected)
    df = pd.read_csv(
        os.path.join(images_path, f'{BASENAME}acdc_output_out.csv')
    )
    assert df['x_centroid'].tolist() == [3.5, 3.5]
    assert df['y_centroid'].tolist() == [2.5, 2.5]
    with open(os.path.join(
            images_path, f'{BASENAME}tracked_lost_centroids_out.json'
        )) as file:
        assert json.load(file) == {'1': [[2.5, 3.5]]}
    assert table['x_centroid'].tolist() == [1.5, 1.5]

    image = execution_data.WorkflowData(
        'img', labels.astype(np.uint16) + 7, crop=crop
    )
    card = execution_engine.CardSpec(
        '6', 'save_image', 'Save image', {'end_name': 'out'}, None, {}
    )
    runners['save_image'].run(card, {0: image}, position, context)
    out = load.load_image_file(os.path.join(images_path, f'{BASENAME}out.tif'))
    assert out.shape == (2, 12, 14)
    assert np.array_equal(out[:, 1:6, 2:9], labels[:, 0] + 7)
    assert out.sum() == (labels[:, 0] + 7).sum()


# --- acdc -p: the workflow.ini of a saved workflow (`_run.run_cli`) ---


class _Records(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


@pytest.fixture
def cliRecords(monkeypatch, tmp_path):
    """`run_cli` with a plain logger whose messages are recorded (no log
    file, `sys.stdout` kept) and without model downloads."""
    records = _Records()
    logger = logging.getLogger('test_workflow_execution.cli')
    logger.setLevel(logging.DEBUG)
    logger.addHandler(records)

    def setupLogger(module='base', **kwargs):
        return logger, str(tmp_path), str(tmp_path / 'cli.log'), 'cli.log'

    monkeypatch.setattr(app_info, 'setupLogger', setupLogger)
    monkeypatch.setattr(_run, 'download_model_params', lambda: None)
    yield records
    logger.removeHandler(records)


def test_acdc_p_runs_a_saved_workflow(tmp_path, cliRecords):
    """`acdc -p <workflow folder>/workflow.ini` runs the workflow, logging
    the existing files that it overwrites; a problem of the data is logged
    and exits with code 1."""
    exp_path = str(tmp_path / 'exp')
    images_path = write_position(exp_path)
    save_dir = write_workflow(
        str(tmp_path / 'workflow'),
        {
            0: ('input_image', {'selected_value': 'phase', 'metadata_state': {}}),
            1: ('save_image', {'end_name': 'copy'}),
        },
        [((0, 0), (1, 0))],
        {exp_path: ['Position_1']},
    )
    ini_path = execution_engine.write_ini(save_dir)
    assert execution_engine.read_ini(ini_path) == save_dir

    _run.run_cli(ini_path)
    copy_path = os.path.join(images_path, f'{BASENAME}copy.tif')
    assert os.path.isfile(copy_path)
    assert 'Workflow run completed.' in cliRecords.messages
    overwrite_message = f'[WARNING]: The Save cards overwrite "{copy_path}".'
    assert overwrite_message not in cliRecords.messages

    os.remove(os.path.join(images_path, f'{BASENAME}phase.tif'))
    with pytest.raises(SystemExit) as exit_info:
        _run.run_cli(ini_path)
    assert exit_info.value.code == 1
    assert overwrite_message in cliRecords.messages
    assert cliRecords.messages[-1].startswith('The workflow run failed: ')
    assert '"phase"' in cliRecords.messages[-1]


def test_runs_skip_the_preview_cards(tmp_path, cliRecords):
    """Run workflow and `acdc -p` skip the Preview cards and the cards that
    only they read (here a missing segmentation: computed, it would stop
    the run); the progress counts the other cards."""
    exp_path = str(tmp_path / 'exp')
    images_path = write_position(exp_path)
    save_dir = write_workflow(
        str(tmp_path / 'workflow'),
        {
            0: ('input_image', {'selected_value': 'phase', 'metadata_state': {}}),
            1: ('save_image', {'end_name': 'copy'}),
            2: ('preview', {}),
            3: ('input_segmentation', {
                'selected_value': 'segm_missing', 'metadata_state': {}
            }),
            4: ('preview', {}),
        },
        [((0, 0), (1, 0)), ((0, 0), (2, 0)), ((3, 0), (4, 0))],
        {exp_path: ['Position_1']},
    )
    lines, progress = [], []
    execution = execution_engine.WorkflowExecution(
        execution_engine.Workflow(save_dir),
        context=execution_engine.RunContext(logger_func=lines.append),
        progress_func=lambda done, total: progress.append((done, total)),
    )
    assert execution.prepare()
    execution.run()
    execution.release()
    assert progress == [(1, 2), (2, 2)]
    assert not any('Preview' in line or 'card 3' in line for line in lines)
    copy_path = os.path.join(images_path, f'{BASENAME}copy.tif')
    os.remove(copy_path)

    _run.run_cli(execution_engine.write_ini(save_dir))
    assert os.path.isfile(copy_path)
    assert 'Workflow run completed.' in cliRecords.messages


def test_a_workflow_with_nothing_to_run_is_refused(tmp_path):
    """Input image -> Preview: runs skip both cards, so the run is refused
    instead of reporting a completed run."""
    exp_path = str(tmp_path / 'exp')
    write_position(exp_path)
    save_dir = write_workflow(
        str(tmp_path / 'workflow'),
        {
            0: ('input_image', {'selected_value': 'phase', 'metadata_state': {}}),
            1: ('preview', {}),
        },
        [((0, 0), (1, 0))],
        {exp_path: ['Position_1']},
    )
    execution = execution_engine.WorkflowExecution(
        execution_engine.Workflow(save_dir)
    )
    with pytest.raises(execution_engine.WorkflowError, match='nothing to run'):
        execution.run()


def test_workflow_ini_is_told_from_the_other_modules_files(tmp_path):
    """The workflow files of the segmentation and measurements modules are
    not workflow GUI files (`run_cli` parses them as before)."""
    ini_path = tmp_path / 'segm.ini'
    load.save_workflow_to_config(
        str(ini_path), {'workflow': {'type': 'segmentation and/or tracking'}},
        [str(tmp_path)], [1]
    )
    assert execution_engine.read_ini(str(ini_path)) is None
