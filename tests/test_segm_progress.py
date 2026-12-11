"""The frames a model's `segment3DT` reports (`create_tqdm`,
`progress_tqdm`, `signal_close_tqdm`) are drawn as a terminal bar while
the step clock's line is off. The segmentation module's bars, step list
(`segmentation_module/widgets.py`) and clock line follow the kernel's
steps and frames."""

import re
import sys
import types

import numpy as np
import pandas as pd
import pytest
import skimage.io
from qtpy import QtGui
from qtpy.QtCore import QEventLoop
from qtpy.QtWidgets import QApplication

import cellacdc
from cellacdc import _run, cli
from cellacdc.myutils import app_info, segm_progress, terminal_line
from cellacdc.segmentation_module import main_window as segm_window
from cellacdc.segmentation_module import widgets as segm_widgets
from tests.utils.terminal import FakeTerminal, screen, terminal_env

pytestmark = pytest.mark.models


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _terminal(monkeypatch):
    terminal_env(monkeypatch)
    yield
    terminal_line.stop()


@pytest.fixture(autouse=True)
def _no_system_info_log(monkeypatch):
    """`segmWin`'s logger logs the system info, whose git subprocesses
    take about a second per window on Windows."""
    monkeypatch.setattr(
        app_info, '_log_system_info', lambda *args, **kwargs: None
    )


def _lines(terminal):
    return terminal.toPlainText().splitlines()


def _family(terminal, i):
    """Font family of the text of line `i` of `terminal`."""
    cursor = QtGui.QTextCursor(terminal.document().findBlockByNumber(i))
    cursor.movePosition(QtGui.QTextCursor.NextCharacter)
    return cursor.charFormat().font().family()


def _widest_line(err):
    return max(len(line) for line in re.split('[\r\n]', err))


def test_every_step_has_its_texts():
    # The step list's name and the clock line's words
    keys = set(segm_progress.STEP_KEYS)
    assert set(segm_widgets.STEP_NAMES) == keys
    assert set(segm_progress.STEP_WORDS) == keys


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


def _position(tmp_path):
    """The image file of a Position of 3 frames."""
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
    return img_path


def _kernel(tracker='', postprocess=False, model=None, signals=None):
    kernel = cli.SegmKernel(None, None, is_cli=False)
    kernel.init_args(
        'phase', 'segm.npz', 'fake', bool(tracker), postprocess, True, None,
        {}, {}, {}, False, False, None, False, {}, {}, 3, 1,
        tracker_name=tracker, model=model, signals=signals,
        logger_func=lambda text: None,
    )
    return kernel


def _run_kernel(tmp_path, tracker, postprocess):
    """The step and bar events of `SegmKernel.run` on 3 frames."""
    img_path = _position(tmp_path)
    events = []
    signals = cli.KernelCliSignals(lambda text: None)
    for name in ('sigStep', 'progressBar', 'innerProgressBar'):
        setattr(signals, name, _Recorder(events, name))
    kernel = _kernel(tracker, postprocess, _Model(), signals)
    kernel.run(str(img_path), 3)
    assert (img_path.parent / 's01_segm.npz').exists()
    return events


_FRAME = ('progressBar', 1)


@pytest.mark.parametrize('tracker, postprocess, expected', [
    ('', False, [
        ('sigStep', 'load'), ('sigStep', 'segm'), *[_FRAME]*3,
        ('sigStep', 'save'),
    ]),
    # The CellACDC tracker reports frames 2 and 3
    ('CellACDC', True, [
        ('sigStep', 'load'), ('sigStep', 'segm'), *[_FRAME]*3,
        ('sigStep', 'postprocess'), ('sigStep', 'track'), *[_FRAME]*2,
        ('sigStep', 'save'),
    ]),
])
def test_kernel_tells_its_steps_and_frames(
        tmp_path, tracker, postprocess, expected
    ):
    # The step list counts every bar event as frames of the running step
    assert _run_kernel(tmp_path, tracker, postprocess) == expected


def test_kernel_starts_the_model_before_the_first_position(
        tmp_path, monkeypatch
    ):
    # As `segmWin` does; `acdc -p` calls it before the Positions
    img_path = _position(tmp_path)
    kernel = _kernel()
    started = []

    def init_segm_model(posData):
        started.append(posData.images_path)
        kernel.model = _Model()

    monkeypatch.setattr(kernel, 'init_segm_model', init_segm_model)
    kernel.start_model(str(img_path))
    kernel.run(str(img_path), 3)

    assert started == [str(img_path.parent)]


def test_kernel_draws_its_frame_bars_only_while_the_clock_line_is_off(
        tmp_path, capsys
    ):
    # A model without `segment3DT`, post-processing and a tracker's bar
    _run_kernel(tmp_path / 'off', 'CellACDC', postprocess=True)
    assert capsys.readouterr().err.count('3/3') == 3

    terminal_line.start(FakeTerminal())
    _run_kernel(tmp_path / 'on', 'CellACDC', postprocess=True)
    assert '3/3' not in capsys.readouterr().err


def test_the_live_line_is_redrawn_in_place(app):
    terminal = segm_window.QTerminal()
    terminal.append('Loading data...')

    terminal.setLiveLine('Position_1 | Segmentation 0:01')
    terminal.setLiveLine('Position_1 | Segmentation 0:02')

    assert _lines(terminal) == [
        'Loading data...', 'Position_1 | Segmentation 0:02'
    ]


def test_lines_go_above_the_live_line_and_stay_after_it(app):
    terminal = segm_window.QTerminal()
    terminal.append('Loading data...')

    terminal.setLiveLine('Position_1 | Segmentation 0:01')
    terminal.appendLine('Image min: 0.0, max: 255.0')
    terminal.setLiveLine('Position_1 | Segmentation 0:02')
    terminal.appendLine('cellpose.models: >>>> loading model')
    assert _lines(terminal) == [
        'Loading data...', 'Image min: 0.0, max: 255.0',
        'cellpose.models: >>>> loading model',
        'Position_1 | Segmentation 0:02',
    ]

    # The live line in a fixed-width font, so its bar keeps its width; the
    # lines above it in the log's own
    fixed = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont)
    assert _family(terminal, 3) == fixed.family()
    assert _family(terminal, 2) == terminal.font().family()

    terminal.clearLiveLine()
    terminal.appendLine('Done')
    assert _lines(terminal) == [
        'Loading data...', 'Image min: 0.0, max: 255.0',
        'cellpose.models: >>>> loading model', 'Done',
    ]


def test_the_log_window_follows_its_last_line(app):
    terminal = segm_window.QTerminal()
    terminal.resize(300, 120)
    terminal.show()
    bar = terminal.verticalScrollBar()
    for i in range(20):
        terminal.appendLine(f'line {i}')
    terminal.setLiveLine('Position_1 | Segmentation 0:01')
    assert bar.value() == bar.maximum() > 0

    # A longer line wraps; a shorter window has more to scroll
    terminal.setLiveLine(
        'Position_13 (13 of 40) | Segmentation 2:11 | 33% [###-------] 1/3 | '
        'frame 2: 0:41 | 2:21 left | 2:08:58 left in all'
    )
    terminal.resize(300, 80)
    QApplication.processEvents()
    assert bar.value() == bar.maximum()

    # Where the user scrolled to stays
    bar.setValue(0)
    terminal.appendLine('line 20')
    terminal.setLiveLine('Position_1 | Segmentation 0:02')
    assert bar.value() == 0
    terminal.close()


def test_the_windows_log_lines_leave_a_scrolled_up_log_there(app):
    win = _window(_Time())
    win.show()
    bar = win.logTerminal.verticalScrollBar()
    for i in range(40):
        win.log(f'line {i}')
    assert bar.value() == bar.maximum() > 0

    bar.setValue(0)
    win.log('Saving...')
    win.appendWorkerOutput('[cellpose_v4 worker] >>>> using CPU')

    assert bar.value() == 0
    win.close()


def test_live_line_redraws_keep_no_undo_steps(app):
    terminal = segm_window.QTerminal()
    terminal.setReadOnly(True)
    for i in range(10):
        terminal.setLiveLine(f'Position_1 | Segmentation 0:{i:02}')
        terminal.appendLine(f'line {i}')

    assert terminal.document().availableUndoSteps() == 0


def test_no_terminal_bar_while_the_clock_line_is_on(capsys):
    # The clock line shows the bar's count
    signals = cli.KernelCliSignals(print)
    terminal_line.start(FakeTerminal())
    assert signals.modelBar.count() is None
    signals.create_tqdm.emit(3)
    signals.progress_tqdm.emit(1)
    assert signals.modelBar.count() == (1, 3)
    signals.signal_close_tqdm.emit()
    assert signals.modelBar.count() is None
    assert capsys.readouterr().err == ''

    terminal_line.stop()
    signals.create_tqdm.emit(3)
    signals.progress_tqdm.emit(1)
    signals.signal_close_tqdm.emit()
    assert '1/3' in capsys.readouterr().err


def test_terminal_bar_fits_in_an_80_column_terminal(capsys, monkeypatch):
    # A wider line wraps, and every redraw then leaves a line behind
    monkeypatch.delenv('COLUMNS', raising=False)
    signals = cli.KernelCliSignals(print)
    signals.create_tqdm.emit(3)
    signals.progress_tqdm.emit(1)
    signals.signal_close_tqdm.emit()

    err = capsys.readouterr().err
    assert err.count('1/3') == 1
    assert _widest_line(err) <= 80


class _FakeKernel:
    """Two Positions of one frame, nothing loaded or segmented."""
    def __init__(self, *args, **kwargs):
        self.do_postprocess = self.do_tracking = self.do_save = False
        self.SizeT = 1
        self.signals = cli.KernelCliSignals(print)

    def init_args_from_params(self, *args):
        pass

    def start_model(self, img_path):
        pass

    def set_metrics_from_workflow_config_params(self, *args):
        pass

    def parse_paths(self, workflow_params):
        return ['Position_1', 'Position_2']

    def parse_stop_frame_numbers(self, workflow_params):
        return [1, 1]

    def run(self, *args, **kwargs):
        self.signals.sigStep.emit('load')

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
    # No clock line in place of the bar
    monkeypatch.setattr(sys, '__stderr__', FakeTerminal(tty=False))
    monkeypatch.setattr(cli, kernel_name, _FakeKernel)
    logger = types.SimpleNamespace(info=print)
    workflow_params = {'measurements': {'end_filename_segm': 'segm.npz'}}

    run_workflow(workflow_params, logger, None)

    err = capsys.readouterr().err
    assert '2/2' in err
    assert _widest_line(err) <= 80


class _Time:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def _window(now, frames=(3,), tracker=''):
    """A window as `segmWin.main` leaves it before the run."""
    win = segm_window.segmWin()
    win.addPbar()
    win.addlogTerminal()
    win.innerPbar_available = len(frames) > 1
    if win.innerPbar_available:
        win.addPbar(add_inner=True)
    win.applyPostProcessing = False
    win.do_tracking = bool(tracker)
    win.trackerName = tracker
    win.save = True
    win._measurements_kernel = None
    win.stopFrames = list(frames)
    win.user_ch_file_paths = [
        f'/exp/Position_{i+1}/Images/s0{i+1}_GFP.tif'
        for i in range(len(frames))
    ]
    win.stepsWidget.setModelStart('cellpose_v4', 13)
    win.startRunProgress()
    win.stepsWidget.clock.now = now
    return win


def _texts(row):
    return (
        row.detail.text(), row.time.text(), row.left.text(),
        row.warning.text()
    )


def test_main_bar_counts_the_first_frame(app):
    win = _window(_Time())
    win.stepsWidget.setStep('load')
    win.stepsWidget.setStep('segm')

    win.segmWorkerProgressBar(1)

    assert win.QPbar.value() == 1
    win.close()


def test_rows_show_the_running_frame_and_the_time_left(app):
    now = _Time()
    win = _window(now)
    steps = win.stepsWidget
    steps.setStep('load')
    now.t += 2
    steps.setStep('segm')
    rows = steps.rows
    assert _texts(rows['segm']) == (
        'Frame 1 of 3: 0:00 so far', '0:00', 'time left after frame 1', ''
    )
    assert win.ETA_label.text() == 'after frame 1'

    now.t += 90
    win.segmWorkerProgressBar(1)
    now.t += 41
    steps.timer.timeout.emit()

    assert _texts(rows['load']) == ('', '0:02', '', '')
    assert _texts(rows['segm']) == (
        'Frame 2 of 3: 0:41 so far, frames take about 1:30', '2:11',
        'about 2:19 left', ''
    )
    assert rows['save'].name.text() == 'Saving'
    assert not rows['save'].name.isEnabled()
    assert steps.modelRow.name.text() == 'Started cellpose_v4'
    assert steps.modelRow.time.text() == '0:13'
    assert 'Position_1: Segmentation with cellpose_v4' in (
        win.progressLabel.text()
    )
    assert win.ETA_label.text() == '2:19 left'

    # Twice the usual frame time
    now.t += 140
    steps.timer.timeout.emit()
    assert rows['segm'].warning.text() == (
        'Slower than usual: earlier frames took about 1:30.'
    )

    now.t += 10
    win.segmWorkerProgressBar(1)
    now.t += 90
    win.segmWorkerProgressBar(1)
    steps.setStep('save')
    assert _texts(rows['segm']) == ('3 frames, 2:04 per frame', '6:11', '', '')
    win.close()


def test_the_timer_moves_the_running_clock(app):
    now = _Time()
    win = _window(now)
    steps = win.stepsWidget
    steps.setStep('load')
    assert steps.timer.isActive()

    now.t += 5
    assert steps.rows['load'].time.text() == '0:00'
    steps.timer.timeout.emit()
    assert steps.rows['load'].time.text() == '0:05'
    assert win.ETA_label.text() == '0:05 so far'

    steps.endRun()
    assert not steps.timer.isActive()
    assert win.ETA_label.text() == ''
    win.close()


def test_a_tracker_shows_frames_from_its_first_one_on(app):
    now = _Time()
    win = _window(now, tracker='CellACDC')
    steps = win.stepsWidget
    steps.setStep('load')
    steps.setStep('segm')
    for _ in range(3):
        now.t += 90
        win.segmWorkerProgressBar(1)

    steps.setStep('track')
    rows = steps.rows
    assert _texts(rows['track']) == (
        'CellACDC has reported no frames yet, so only the time so far',
        '0:00', '', ''
    )
    assert win.ETA_label.text() == '0:00 so far'

    # Like the CellACDC tracker: frames 2 and 3, none for frame 1
    now.t += 2
    win.segmWorkerProgressBar(1)
    assert _texts(rows['track']) == (
        'Frame 2 of 3: 0:00 so far, frames take about 2.0 s', '0:02',
        'about 0:02 left', ''
    )
    now.t += 2
    win.segmWorkerProgressBar(1)
    # The tracker returned; what runs now (e.g. the lineage table) is no
    # frame, so it is never slower than usual
    now.t += 60
    steps.timer.timeout.emit()
    assert _texts(rows['track']) == (
        '3 frames, 2.0 s per frame', '1:04', 'about 0:00 left', ''
    )

    steps.setStep('save')
    assert _texts(rows['track']) == (
        '3 frames, 2.0 s per frame', '1:04', '', ''
    )
    win.close()


def test_a_tracker_that_reported_no_frames_says_so(app):
    now = _Time()
    win = _window(now, frames=(2, 2), tracker='Trackastra')
    steps = win.stepsWidget
    texts = []
    for _ in range(2):
        steps.setStep('load')
        steps.setStep('segm')
        win.reset_innerQPbar(2)
        for _ in range(2):
            now.t += 90
            win.segmWorkerInnerProgressBar(1)
        win.segmWorkerProgressBar(1)
        steps.setStep('track')
        now.t += 12
        steps.timer.timeout.emit()
        texts.append(_texts(steps.rows['track']))
        assert win.innerETA_label.text() == '0:12 so far'
        steps.setStep('save')

    assert texts == [
        (
            'Trackastra has reported no frames yet, so only the time so far',
            '0:12', '', ''
        ),
        (
            'Trackastra reports no frames, so only the time so far', '0:12',
            '', ''
        ),
    ]
    assert _texts(steps.rows['track']) == ('', '0:12', '', '')
    win.close()


def test_a_single_image_is_one_frame(app):
    now = _Time()
    win = _window(now, frames=(1,))
    steps = win.stepsWidget
    steps.setStep('load')
    steps.setStep('segm')
    now.t += 3
    steps.timer.timeout.emit()
    # Nothing to count before its only frame
    assert _texts(steps.rows['segm']) == ('', '0:03', '', '')
    assert win.ETA_label.text() == '0:03 so far'

    now.t += 2
    win.segmWorkerProgressBar(1)
    steps.setStep('save')
    assert steps.rows['segm'].detail.text() == '1 frame, 5.0 s per frame'
    win.close()


def test_times_per_frame_read_as_seconds_or_a_clock():
    texts = [
        segm_progress.rate_text(seconds)
        for seconds in (0.00001, 0.05, 0.123, 8.44, 90.4)
    ]
    assert texts == ['< 0.01 s', '0.05 s', '0.12 s', '8.4 s', '1:30']


def _finish_positions(win, now, n):
    """Finish `n` Positions of one frame, each followed by the next one's
    loading (the first is loaded here when none has started)."""
    steps = win.stepsWidget
    if not steps.clock.positions:
        steps.setStep('load')
    for _ in range(n):
        steps.setStep('segm')
        now.t += 5
        win.segmWorkerProgressBar(1)
        steps.setStep('save')
        now.t += 1
        steps.setStep('load')


def test_finished_positions_fold_into_a_line_that_opens(app):
    now = _Time()
    win = _window(now, frames=(1,)*10)
    steps = win.stepsWidget
    _finish_positions(win, now, 1)
    assert steps.positionsLabel.text() == 'Position_1 done in 0:06'
    assert steps.positionsFold.isHidden()

    _finish_positions(win, now, 1)
    assert steps.positionsLabel.isHidden()
    assert not steps.positionsFold.isHidden()
    assert steps.positionsFold.text() == '2 Positions done, the last in 0:06'
    assert steps.positionsList.isHidden()

    steps.positionsFold.click()
    items = [
        steps.positionsList.item(i).text()
        for i in range(steps.positionsList.count())
    ]
    assert items == ['Position_1 done in 0:06', 'Position_2 done in 0:06']
    assert not steps.positionsList.isHidden()
    steps.positionsFold.click()
    assert steps.positionsList.isHidden()
    win.close()


def test_the_list_of_positions_scrolls_from_7_on(app):
    now = _Time()
    win = _window(now, frames=(1,)*10)
    steps = win.stepsWidget
    listWidget = steps.positionsList
    _finish_positions(win, now, 6)
    steps.positionsFold.click()
    rowHeight = listWidget.sizeHintForRow(0)
    frame = 2*listWidget.frameWidth()
    assert listWidget.height() == 6*rowHeight + frame

    _finish_positions(win, now, 2)
    assert listWidget.count() == 8
    # As high as 6 Positions, scrolled to the latest
    assert listWidget.height() == 6*rowHeight + frame
    scrollBar = listWidget.verticalScrollBar()
    assert scrollBar.value() == scrollBar.maximum() > 0
    # The clock's ticks keep where the user scrolled to
    scrollBar.setValue(0)
    now.t += 1
    steps.timer.timeout.emit()
    assert scrollBar.value() == 0
    win.close()


def test_finished_steps_fold_into_a_line_that_opens(app):
    now = _Time()
    win = _window(now, tracker='CellACDC')
    steps = win.stepsWidget
    rows = steps.rows
    steps.setStep('load')
    # Only the model's start is finished
    assert steps.stepsFold.isHidden()
    assert not steps.modelRow.isHidden()

    now.t += 2
    steps.setStep('segm')
    assert steps.stepsFold.text() == '2 steps done, 0:15'
    assert steps.modelRow.isHidden() and rows['load'].isHidden()
    assert not rows['segm'].isHidden() and not rows['track'].isHidden()

    steps.stepsFold.click()
    assert not steps.modelRow.isHidden() and not rows['load'].isHidden()
    steps.stepsFold.click()
    assert steps.modelRow.isHidden()

    for _ in range(3):
        now.t += 90
        win.segmWorkerProgressBar(1)
    steps.setStep('track')
    assert steps.stepsFold.text() == '3 steps done, 4:45'
    assert rows['segm'].isHidden()
    win.close()


def test_waiting_steps_show_only_their_name(app):
    win = _window(_Time(), tracker='CellACDC')
    steps = win.stepsWidget
    steps.setStep('load')
    steps.setStep('segm')

    row = steps.rows['track']
    assert row.name.text() == 'Tracking with CellACDC'
    assert row.detail.text() == ''
    win.close()


def test_closing_the_window_stops_the_clock(app):
    win = _window(_Time())
    win.stepsWidget.setStep('load')
    assert win.stepsWidget.timer.isActive()

    win.close()

    assert not win.stepsWidget.timer.isActive()


def test_an_error_stops_the_clock_before_its_dialog(app, monkeypatch):
    now = _Time()
    win = _window(now)
    steps = win.stepsWidget
    steps.setStep('load')
    steps.setStep('segm')
    now.t += 30
    seen = []

    def critical_dialog(window, name):
        seen.append(
            (name, steps.timer.isActive(), steps.rows['segm'].time.text())
        )

    monkeypatch.setattr(cellacdc, '_critical_exception_gui', critical_dialog)
    worker = types.SimpleNamespace(loop=QEventLoop())
    win.workerCritical((worker, RuntimeError('a frame failed')))

    assert seen == [('workerCritical', False, '0:30')]
    # The dialog was open 200 s, then the run ends
    now.t += 200
    steps.endRun()
    assert steps.rows['segm'].time.text() == '0:30'
    win.close()


def test_an_error_shows_the_failed_step_and_no_position_done(
        app, monkeypatch
    ):
    now = _Time()
    win = _window(now, frames=(3, 3))
    steps = win.stepsWidget
    steps.setStep('load')
    steps.setStep('segm')
    now.t += 10
    steps.setStep('save')
    steps.setStep('load')
    steps.setStep('segm')
    now.t += 30
    monkeypatch.setattr(
        cellacdc, '_critical_exception_gui', lambda window, name: None
    )
    worker = types.SimpleNamespace(loop=QEventLoop())

    win.workerCritical((worker, RuntimeError('a frame failed')))
    # `processFinished` ends the run again
    steps.endRun()

    row = steps.rows['segm']
    assert _texts(row) == ('Stopped by an error', '0:30', '', '')
    assert segm_widgets.DOT_COLORS['failed'] in row.dot.styleSheet()
    assert not row.isHidden()
    assert steps.positionsLabel.text() == 'Position_1 done in 0:10'
    win.close()


def test_the_clock_stops_before_the_thread_timeout_warning(
        app, monkeypatch
    ):
    stream = FakeTerminal()
    monkeypatch.setattr(sys, '__stderr__', stream)
    win = _window(_Time())
    win.stepsWidget.setStep('load')
    assert terminal_line.is_on()
    seen = []

    def warning():
        clockLines = [
            line for line in _lines(win.logTerminal)
            if line.startswith('Position_1 |')
        ]
        seen.append((
            win.stepsWidget.timer.isActive(), terminal_line.is_on(),
            screen(stream), clockLines
        ))

    monkeypatch.setattr(win, 'warnSegmWorkerThreadTimeout', warning)

    win.segmRunEnded('thread_timeout', 5)

    assert seen == [(False, False, [''], [])]


def test_several_positions_show_the_time_left_in_all(app):
    now = _Time()
    win = _window(now, frames=(3, 3))
    steps = win.stepsWidget
    steps.setStep('load')
    now.t += 2
    steps.setStep('segm')
    win.reset_innerQPbar(3)
    for _ in range(3):
        now.t += 90
        win.segmWorkerInnerProgressBar(1)
    # Position 1 is done segmenting
    win.segmWorkerProgressBar(1)
    steps.setStep('save')
    now.t += 1
    steps.timer.timeout.emit()
    assert win.ETA_label.text() == 'all: after Position_1'
    assert win.innerETA_label.text() == '0:01 so far'

    steps.setStep('load')
    now.t += 1
    steps.timer.timeout.emit()

    assert steps.positionsLabel.text() == 'Position_1 done in 4:33'
    assert 'Position_2 (2 of 2): Loading data' in win.progressLabel.text()
    # 1 s of loading, 3 frames and 1 s of saving left
    assert win.ETA_label.text() == '4:32 left in all'
    assert win.QPbar.value() == 1

    # Every Position is in the list at the end of the run
    now.t += 1
    steps.endRun()
    assert steps.positionsFold.text() == '2 Positions done, the last in 0:02'
    steps.positionsFold.click()
    assert [
        steps.positionsList.item(i).text() for i in range(2)
    ] == ['Position_1 done in 4:33', 'Position_2 done in 0:02']
    assert win.ETA_label.text() == ''
    win.close()


@pytest.mark.parametrize('tracker, maximum', [('', 3), ('CellACDC', 6)])
def test_main_bar_has_a_step_per_frame_of_each_step_that_runs(
        app, tracker, maximum
    ):
    win = _window(_Time(), tracker=tracker)
    assert win.QPbar.maximum() == maximum

    win.stepsWidget.setStep('load')
    win.stepsWidget.setStep('segm')
    for _ in range(3):
        win.segmWorkerProgressBar(1)

    assert win.QPbar.value() == 3
    win.close()


def test_inner_bar_starts_again_at_the_first_tracked_frame(app):
    now = _Time()
    win = _window(now, frames=(3, 3), tracker='CellACDC')
    assert win.QPbar.maximum() == 2
    steps = win.stepsWidget
    steps.setStep('load')
    steps.setStep('segm')
    win.reset_innerQPbar(3)
    for _ in range(3):
        win.segmWorkerInnerProgressBar(1)
    win.segmWorkerProgressBar(1)
    steps.setStep('track')
    assert win.innerQPbar.value() == 3

    win.segmWorkerInnerProgressBar(1)
    assert win.innerQPbar.value() == 1

    # A tracker that reports fewer frames (BayesianTracker skips frames
    # without cells): full when the worker finishes
    win.segmWorkerFinished(types.SimpleNamespace(loop=QEventLoop()))
    assert win.innerQPbar.value() == 3
    win.close()


def test_inner_bar_is_full_after_the_trackers_last_frame(app):
    win = _window(_Time(), frames=(3, 3), tracker='CellACDC')
    steps = win.stepsWidget
    steps.setStep('load')
    steps.setStep('segm')
    win.reset_innerQPbar(3)
    for _ in range(3):
        win.segmWorkerInnerProgressBar(1)
    win.segmWorkerProgressBar(1)
    steps.setStep('track')

    # Like the CellACDC tracker: frames 2 and 3, none for frame 1
    for _ in range(2):
        win.segmWorkerInnerProgressBar(1)

    assert win.innerQPbar.value() == 3
    win.close()


def test_the_window_shows_the_bars_then_the_steps_then_the_log(app):
    """`main` builds it in this order; nothing sits between the title and
    the progress label."""
    win = segm_window.segmWin()
    win.addPbar()
    win.addlogTerminal()
    win.mainLayout.insertWidget(3, win.stepsWidget)
    win.addPbar(add_inner=True)
    layout = win.mainLayout
    order = [
        layout.itemAt(i).widget() or layout.itemAt(i).layout()
        for i in range(layout.count())
    ]
    assert order[1] is win.progressLabel
    assert order[2].indexOf(win.QPbar) == 0
    assert order[3].indexOf(win.innerQPbar) == 0
    assert order[4] is win.stepsWidget
    assert order[5] is win.logTerminal
    win.close()


# The clock line and the record line

def _segment_frame_1(win, now):
    """Loading, and segmentation 16 s into frame 2 of 3, frames of 90 s."""
    steps = win.stepsWidget
    steps.setStep('load')
    now.t += 2
    steps.setStep('segm')
    now.t += 90
    win.segmWorkerProgressBar(1)
    now.t += 16
    steps.timer.timeout.emit()


def test_the_log_windows_last_line_is_the_clock_line(app):
    now = _Time()
    win = _window(now)
    _segment_frame_1(win, now)
    lines = _lines(win.logTerminal)
    assert lines[-1] == (
        'Position_1 | Segmentation 1:46 | 33% [###-------] 1/3 | '
        'frame 2: 0:16 | 2:44 left'
    )

    now.t += 1
    win.stepsWidget.timer.timeout.emit()
    win.log('Saving NON-tracked masks...')
    win.appendWorkerOutput('[cellpose_v4 worker] >>>> using CPU')

    assert _lines(win.logTerminal)[len(lines)-1:] == [
        'Saving NON-tracked masks...', '-'*30,
        '[cellpose_v4 worker] >>>> using CPU',
        'Position_1 | Segmentation 1:47 | 33% [###-------] 1/3 | '
        'frame 2: 0:17 | 2:43 left',
    ]
    win.close()


def test_the_log_windows_clock_line_shows_the_models_own_work(app):
    # A model that labels the frames on a bar of its own after segmenting
    now = _Time()
    win = _window(now)
    _segment_frame_1(win, now)
    win.segmWorkerProgressBar(2)
    win.modelBar.create(3)
    win.modelBar.update(1)
    win.stepsWidget.timer.timeout.emit()

    assert _lines(win.logTerminal)[-1] == (
        'Position_1 | Segmentation 1:46 | 33% [###-------] 1/3'
    )
    win.close()


def test_the_clock_line_goes_at_the_end_of_the_run(app):
    now = _Time()
    win = _window(now)
    _segment_frame_1(win, now)
    win.log('Saving...')

    win.stepsWidget.endRun()

    lines = _lines(win.logTerminal)
    assert lines[-2:] == ['Saving...', '-'*30]
    assert not any(line.startswith('Position_1 |') for line in lines)
    win.close()


def test_the_clock_line_goes_when_the_window_closes(app, monkeypatch):
    stream = FakeTerminal()
    monkeypatch.setattr(sys, '__stderr__', stream)
    now = _Time()
    win = _window(now)
    steps = win.stepsWidget
    steps.setStep('load')
    assert terminal_line.is_on()

    win.close()
    # The worker may still send steps
    steps.setStep('segm')
    now.t += 5
    steps.redraw()

    assert not terminal_line.is_on()
    assert screen(stream) == ['']
    assert not any(
        line.startswith('Position_1 |') for line in _lines(win.logTerminal)
    )


def test_the_terminal_gets_the_clock_line(app, monkeypatch):
    monkeypatch.setenv('COLUMNS', '200')
    stream = FakeTerminal()
    monkeypatch.setattr(sys, '__stderr__', stream)
    now = _Time()
    win = _window(now, frames=(3, 3))
    steps = win.stepsWidget
    steps.setStep('load')
    now.t += 5
    steps.timer.timeout.emit()
    assert screen(stream) == ['Position_1 (1 of 2) | Loading data 0:05']

    # Narrower than the line: parts go, then the text is cut
    monkeypatch.setenv('COLUMNS', '30')
    now.t += 1
    steps.timer.timeout.emit()
    assert screen(stream) == ['Position_1 (1 of 2) | Loading']

    steps.endRun()
    assert screen(stream) == ['']
    assert not terminal_line.is_on()
    win.close()


def test_a_record_after_each_finished_position_none_after_an_error(
        app, monkeypatch
    ):
    now = _Time()
    win = _window(now, frames=(3, 3, 3))
    steps = win.stepsWidget

    def startSegmWorker(img_path, stop_frame_n):
        """A worker that ran the Position's steps, the second one with an
        error."""
        steps.setStep('load')
        now.t += 2
        steps.setStep('segm')
        win.reset_innerQPbar(3)
        for _ in range(3):
            now.t += 90
            win.segmWorkerInnerProgressBar(1)
        win.segmWorkerProgressBar(1)
        steps.setStep('save')
        now.t += 1
        is_error = 'Position_2' in img_path
        worker = types.SimpleNamespace(is_done=True, is_error=is_error)
        return worker, None

    monkeypatch.setattr(win, 'startSegmWorker', startSegmWorker)
    monkeypatch.setattr(win, 'waitSegmWorker', lambda worker: None)
    monkeypatch.setattr(
        win, 'stopSegmWorkerThread', lambda *args, **kwargs: True
    )

    assert win.runSegmWorkers() == 'error'

    records = [
        line for line in _lines(win.logTerminal) if ' done in ' in line
    ]
    assert records == [
        'Position_1 done in 4:33: loading data 0:02, segmentation 4:30 '
        '(3 frames, 1:30 per frame), saving 0:01'
    ]
    win.close()
