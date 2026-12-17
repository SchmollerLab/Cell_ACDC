"""The step clock of `acdc -p` segmentation runs (`_run.SegmClockLine`):
the clock line on the terminal's last line, and a record line per
Position in the log."""

import functools
import sys
import threading
import types

import pytest

from cellacdc import _run, cli
from cellacdc.myutils import segm_progress, terminal_line
from tests.utils.terminal import FakeTerminal, screen, terminal_env

pytestmark = pytest.mark.models


class _Time:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class _Kernel:
    """Emits the steps and frames of `SegmKernel.run` through the real
    `KernelCliSignals`, for two Positions of 3 frames: loading, 3 frames
    of segmentation, tracking with 2 frames (as the CellACDC tracker, which
    doesn't report frame 1), saving. The model starts in a minute, before
    them (`started`). `fail` raises in Position_2's segmentation."""
    now = None
    fail = False
    started = None

    def __init__(self, logger, log_path, is_cli):
        self.closed = False

    def init_args_from_params(self, workflow_params, logger_func):
        self.do_postprocess = False
        self.do_tracking = True
        self.do_save = True
        self.SizeT = 3
        self.signals = cli.KernelCliSignals(logger_func)

    def parse_paths(self, workflow_params):
        return [
            f'/exp/Position_{i}/Images/s0{i}_phase.tif' for i in (1, 2)
        ]

    def parse_stop_frame_numbers(self, workflow_params):
        return [3, 3]

    def start_model(self, img_path):
        self.now.t += 60
        self.started.append(img_path)

    def run(self, img_path, stop_frame_n):
        now, signals = self.now, self.signals
        signals.sigStep.emit('load')
        now.t += 2
        signals.sigStep.emit('segm')
        for _ in range(3):
            now.t += 90
            signals.progressBar.emit(1)
        if self.fail and 'Position_2' in img_path:
            raise RuntimeError('a frame failed')
        signals.sigStep.emit('track')
        for _ in range(2):
            now.t += 1
            signals.progressBar.emit(1)
        signals.sigStep.emit('save')
        now.t += 1

    def close(self):
        self.closed = True


@pytest.fixture(autouse=True)
def _terminal(monkeypatch):
    terminal_env(monkeypatch)
    yield
    terminal_line.stop()


@pytest.fixture
def run(monkeypatch):
    """Runs `run_segm_workflow` with the stand-in kernel and fake times on
    `stream` as `sys.__stderr__`; returns the logged lines."""
    monkeypatch.setenv('COLUMNS', '200')
    now = _Time()
    monkeypatch.setattr(_Kernel, 'now', now)
    monkeypatch.setattr(_Kernel, 'started', [])
    monkeypatch.setattr(cli, 'SegmKernel', _Kernel)
    monkeypatch.setattr(
        segm_progress, 'SegmRunClock',
        functools.partial(segm_progress.SegmRunClock, now=now)
    )

    def run(stream):
        monkeypatch.setattr(sys, '__stderr__', stream)
        lines = []
        logger = types.SimpleNamespace(info=lines.append)
        try:
            _run.run_segm_workflow({}, logger, None)
        finally:
            run.lines = lines
        return lines

    return run


_RECORD = (
    'done in 4:35: loading data 0:02, segmentation 4:30 '
    '(3 frames, 1:30 per frame), tracking 0:02 (3 frames, 1.0 s per frame), '
    'saving 0:01'
)


def test_a_record_line_per_position_and_no_line_in_a_pipe(run, capsys):
    pipe = FakeTerminal(tty=False)

    lines = run(pipe)

    assert [line for line in lines if ' done in ' in line] == [
        f'Position_1 {_RECORD}', f'Position_2 {_RECORD}'
    ]
    # Before the Positions, so no Position's loading counts its minute
    assert _Kernel.started == ['/exp/Position_1/Images/s01_phase.tif']
    assert pipe.getvalue() == ''
    # The Positions bar, as before
    err = capsys.readouterr().err
    assert '2/2' in err
    assert 'Segmentation' not in err


def test_the_clock_line_on_a_terminal(run, capsys):
    terminal = FakeTerminal()

    lines = run(terminal)

    drawn = terminal.getvalue()
    assert (
        'Position_1 (1 of 2) | Segmentation 1:30 | 33% [###-------] 1/3 | '
        'frame 2: 0:00 | 3:00 left'
    ) in drawn
    # From the second Position on, the time left in all: as long as
    # Position_1 took, with tracking priced at the 2 frames it reports
    assert (
        'Position_2 (2 of 2) | Loading data 0:00 | 4:35 left in all'
    ) in drawn
    assert 'Position_2 (2 of 2) | Tracking' in drawn
    assert screen(terminal) == ['']
    assert not terminal_line.is_on()
    # No Positions bar under the clock line
    assert '/2' not in capsys.readouterr().err
    assert len([line for line in lines if ' done in ' in line]) == 2


def test_an_error_stops_the_line_with_no_record(run, monkeypatch):
    monkeypatch.setattr(_Kernel, 'fail', True)
    terminal = FakeTerminal()

    with pytest.raises(RuntimeError, match='a frame failed'):
        run(terminal)

    assert [line for line in run.lines if ' done in ' in line] == [
        f'Position_1 {_RECORD}'
    ]
    assert screen(terminal) == ['']
    assert not terminal_line.is_on()
    names = [thread.name for thread in threading.enumerate()]
    assert 'acdc-segm-clock-line' not in names


def test_the_clock_line_shows_the_models_own_work(monkeypatch):
    # A model that preprocesses the frames on a bar of its own
    monkeypatch.setenv('COLUMNS', '200')
    monkeypatch.setattr(
        segm_progress, 'SegmRunClock',
        functools.partial(segm_progress.SegmRunClock, now=_Time())
    )
    kernel = _Kernel(None, None, is_cli=True)
    kernel.init_args_from_params({}, print)
    clock_line = _run.SegmClockLine(kernel, kernel.parse_paths({}), [3, 3])
    terminal = FakeTerminal()
    terminal_line.start(terminal)
    signals = kernel.signals
    signals.sigStep.emit('load')
    signals.sigStep.emit('segm')

    signals.create_tqdm.emit(3)
    signals.progress_tqdm.emit(2)
    clock_line.draw()

    assert screen(terminal) == [
        'Position_1 (1 of 2) | Segmentation 0:00 | 66% [######----] 2/3'
    ]
    clock_line.stop()
