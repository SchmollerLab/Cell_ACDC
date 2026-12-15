"""Workflow execution (`cellacdc.workflow_gui.execution`, spec: package
docstring): saved workflow folders (written here without the GUI) run on
synthetic Positions, card by card, and the files they save."""
import json
import logging
import os

import numpy as np
import pandas as pd
import pytest
import skimage.io

from cellacdc import _run, load
from cellacdc.myutils import app_info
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
    """`acdc -p <workflow folder>/workflow.ini` runs the workflow; a problem
    of the data is logged and exits with code 1."""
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
    assert os.path.isfile(os.path.join(images_path, f'{BASENAME}copy.tif'))
    assert 'Workflow run completed.' in cliRecords.messages

    os.remove(os.path.join(images_path, f'{BASENAME}phase.tif'))
    with pytest.raises(SystemExit) as exit_info:
        _run.run_cli(ini_path)
    assert exit_info.value.code == 1
    assert cliRecords.messages[-1].startswith('The workflow run failed: ')
    assert '"phase"' in cliRecords.messages[-1]


def test_workflow_ini_is_told_from_the_other_modules_files(tmp_path):
    """The workflow files of the segmentation and measurements modules are
    not workflow GUI files (`run_cli` parses them as before)."""
    ini_path = tmp_path / 'segm.ini'
    load.save_workflow_to_config(
        str(ini_path), {'workflow': {'type': 'segmentation and/or tracking'}},
        [str(tmp_path)], [1]
    )
    assert execution_engine.read_ini(str(ini_path)) is None
