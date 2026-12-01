"""The frames a model's `segment3DT` reports (`create_tqdm`,
`progress_tqdm`, `signal_close_tqdm`) are drawn as a terminal bar in
`acdc -p`, and in the GUI in the log window of the segmentation module and
in the terminal."""

import re
import time
import types

import numpy as np
import pandas as pd
import pytest
import skimage.io
from qtpy.QtWidgets import QApplication
from tqdm import tqdm

from cellacdc import _run, cli, segm


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def _lines(terminal):
    return terminal.toPlainText().splitlines()


def _widest_line(err):
    return max(len(line) for line in re.split('[\r\n]', err))


def test_cli_signals_draw_a_terminal_bar(capsys):
    signals = cli.KernelCliSignals(print)

    signals.create_tqdm.emit(3)
    for _ in range(3):
        signals.progress_tqdm.emit(1)
    signals.signal_close_tqdm.emit()

    err = capsys.readouterr().err
    assert '3/3' in err
    assert err.endswith('\n')


def test_acdc_p_ignores_the_step_signal(capsys):
    # The kernel emits it for the segmentation module's step list
    signals = cli.KernelCliSignals(print)

    signals.sigStep.emit('segm')

    assert capsys.readouterr() == ('', '')


class _Recorder:
    def __init__(self, events, name):
        self.events = events
        self.name = name

    def emit(self, *args):
        self.events.append((self.name, *args))


class _Model:
    def segment(self, image, **kwargs):
        lab = np.zeros(image.shape, dtype=np.uint32)
        lab[2:5, 2:5] = 1
        return lab


def _run_kernel(tmp_path, tracker, postprocess):
    """The step and bar events of `SegmKernel.run` on 3 frames."""
    images_path = tmp_path / 'exp' / 'Position_1' / 'Images'
    images_path.mkdir(parents=True)
    img_path = images_path / 's01_phase.tif'
    skimage.io.imsave(
        img_path, np.zeros((3, 16, 16), dtype=np.uint16),
        check_contrast=False
    )
    pd.DataFrame({
        'Description': ['SizeT', 'SizeZ', 'basename'],
        'values': [3, 1, 's01_'],
    }).to_csv(images_path / 's01_metadata.csv', index=False)
    events = []
    signals = cli.KernelCliSignals(lambda text: None)
    for name in ('sigStep', 'progressBar', 'innerProgressBar'):
        setattr(signals, name, _Recorder(events, name))
    kernel = cli.SegmKernel(None, None, is_cli=False)
    kernel.init_args(
        'phase', 'segm.npz', 'fake', bool(tracker), postprocess, True, None,
        {}, {}, {}, False, False, None, False, {}, {}, 3, 1,
        tracker_name=tracker, model=_Model(), signals=signals,
        logger_func=lambda text: None,
    )
    kernel.run(str(img_path), 3)
    assert (images_path / 's01_segm.npz').exists()
    return events


@pytest.mark.parametrize('tracker, postprocess, steps', [
    ('', False, ['load', 'segm', 'save']),
    ('CellACDC', True, ['load', 'segm', 'postprocess', 'track', 'save']),
])
def test_kernel_tells_its_steps(tmp_path, tracker, postprocess, steps):
    events = _run_kernel(tmp_path, tracker, postprocess)

    assert [arg for name, arg in events if name == 'sigStep'] == steps


def test_bar_redraws_only_its_own_line_in_the_log_window(app):
    terminal = segm.QTerminal()
    terminal.append('Loading data...')

    pbar = tqdm(total=3, unit=' frames', ncols=75, file=terminal)
    for _ in range(3):
        pbar.update(1)
    pbar.close()
    terminal.append('Saving...')

    lines = _lines(terminal)
    assert len(lines) == 3
    assert lines[0] == 'Loading data...'
    assert '3/3' in lines[1]
    assert lines[2] == 'Saving...'


def test_lines_go_above_the_bar_while_it_is_drawn(app):
    terminal = segm.QTerminal()
    terminal.append('Loading data...')

    pbar = tqdm(total=2, file=terminal, mininterval=0)
    terminal.appendLine('Image min: 0.0, max: 255.0')
    pbar.update(1)
    terminal.appendLine('cellpose.models: >>>> loading model')
    pbar.update(1)
    pbar.close()
    terminal.appendLine('Done')

    lines = _lines(terminal)
    assert lines[:3] == [
        'Loading data...', 'Image min: 0.0, max: 255.0',
        'cellpose.models: >>>> loading model',
    ]
    assert '2/2' in lines[3]
    assert lines[4:] == ['Done']


def test_segm_window_draws_the_bar_in_the_log_window_and_the_terminal(
        app, capsys
    ):
    host = types.SimpleNamespace(logTerminal=segm.QTerminal())

    segm.segmWin.create_tqdm_pbar(host, 2)
    segm.segmWin.appendWorkerOutput(host, 'cellpose.core: >>>> using CPU')
    segm.segmWin.update_tqdm_pbar(host, 1)
    segm.segmWin.update_tqdm_pbar(host, 1)
    segm.segmWin.close_tqdm(host)

    lines = _lines(host.logTerminal)
    assert lines[0] == 'cellpose.core: >>>> using CPU'
    assert '2/2' in lines[1]
    err = capsys.readouterr().err
    assert '2/2' in err
    # Drawn on the terminal's current line, not one line lower
    assert '\x1b[A' not in err


def test_terminal_bars_fit_in_an_80_column_terminal(app, capsys, monkeypatch):
    # A wider line wraps, and every redraw then leaves a line behind
    monkeypatch.delenv('COLUMNS', raising=False)
    signals = cli.KernelCliSignals(print)
    signals.create_tqdm.emit(3)
    signals.progress_tqdm.emit(1)
    signals.signal_close_tqdm.emit()
    host = types.SimpleNamespace(logTerminal=segm.QTerminal())
    segm.segmWin.create_tqdm_pbar(host, 3)
    segm.segmWin.update_tqdm_pbar(host, 1)
    segm.segmWin.close_tqdm(host)

    err = capsys.readouterr().err
    assert err.count('1/3') == 2
    assert _widest_line(err) <= 80


class _FakeKernel:
    """Two Positions of one frame, nothing loaded or segmented."""
    def __init__(self, *args, **kwargs):
        pass

    def init_args_from_params(self, *args):
        pass

    def set_metrics_from_workflow_config_params(self, *args):
        pass

    def parse_paths(self, workflow_params):
        return ['Position_1', 'Position_2']

    def parse_stop_frame_numbers(self, workflow_params):
        return [1, 1]

    def run(self, *args, **kwargs):
        pass

    def close(self):
        pass


@pytest.mark.parametrize('kernel_name, run_workflow', [
    ('SegmKernel', _run.run_segm_workflow),
    ('ComputeMeasurementsKernel', _run.run_measurements_workflow),
])
def test_position_bars_of_acdc_p_fit_in_an_80_column_terminal(
        kernel_name, run_workflow, capsys, monkeypatch
    ):
    # The frame bar is drawn under this one, so both must fit
    monkeypatch.delenv('COLUMNS', raising=False)
    monkeypatch.setattr(cli, kernel_name, _FakeKernel)
    logger = types.SimpleNamespace(info=print)
    workflow_params = {'measurements': {'end_filename_segm': 'segm.npz'}}

    run_workflow(workflow_params, logger, None)

    err = capsys.readouterr().err
    assert '2/2' in err
    assert _widest_line(err) <= 80


def test_main_bar_counts_the_first_frame(app):
    win = segm.segmWin()
    win.addPbar()
    win.QPbar.setMaximum(6)
    win.time_last_pbar_update = time.time()  # set by `main`

    win.segmWorkerProgressBar(1)

    assert win.QPbar.value() == 1
    win.close()
