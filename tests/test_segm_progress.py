"""The frames a model's `segment3DT` reports (`create_tqdm`,
`progress_tqdm`, `signal_close_tqdm`) are drawn as a terminal bar in
`acdc -p`, and in the GUI in the log window of the segmentation module and
in the terminal."""

import re
import time
import types

import pytest
from qtpy.QtWidgets import QApplication
from tqdm import tqdm

from cellacdc import cli, segm


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def _lines(terminal):
    return terminal.toPlainText().splitlines()


def test_cli_signals_draw_a_terminal_bar(capsys):
    signals = cli.KernelCliSignals(print)

    signals.create_tqdm.emit(3)
    for _ in range(3):
        signals.progress_tqdm.emit(1)
    signals.signal_close_tqdm.emit()

    err = capsys.readouterr().err
    assert '3/3' in err
    assert err.endswith('\n')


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
    assert max(len(line) for line in re.split('[\r\n]', err)) <= 80


def test_main_bar_counts_the_first_frame(app):
    win = segm.segmWin()
    win.addPbar()
    win.QPbar.setMaximum(6)
    win.time_last_pbar_update = time.time()  # set by `main`

    win.segmWorkerProgressBar(1)

    assert win.QPbar.value() == 1
    win.close()
