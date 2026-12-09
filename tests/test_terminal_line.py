"""The line at the bottom of the terminal (`myutils/terminal_line.py`) and
the hooks in `Logger.write` and `StdErr.write` (`myutils/app_info.py`)
that keep it there."""

import logging
import os
import sys

import pytest

from cellacdc.myutils import app_info, terminal_line
from tests.utils.terminal import FakeTerminal, screen, terminal_env

pytestmark = pytest.mark.models


@pytest.fixture(autouse=True)
def _terminal(monkeypatch):
    terminal_env(monkeypatch)
    yield
    terminal_line.stop()


@pytest.fixture
def terminal():
    stream = FakeTerminal()
    assert terminal_line.start(stream)
    return stream


def test_the_line_is_drawn_only_on_a_terminal(monkeypatch):
    monkeypatch.setenv('TERM', 'xterm-256color')
    assert not terminal_line.start(None)
    assert not terminal_line.start(FakeTerminal(tty=False))
    assert not terminal_line.is_on()

    monkeypatch.setenv('TERM', 'dumb')
    assert not terminal_line.start(FakeTerminal())

    monkeypatch.setenv('TERM', 'xterm-256color')
    assert terminal_line.start(FakeTerminal())
    assert terminal_line.is_on()

    # `acdc -p workflow.ini | tee run.log`: the log text goes to the pipe,
    # which would print it after the line's redraw
    monkeypatch.setattr(sys, '__stdout__', FakeTerminal(tty=False))
    assert not terminal_line.start(FakeTerminal())
    assert not terminal_line.is_on()


@pytest.mark.skipif(not hasattr(os, 'openpty'), reason='no pty')
def test_a_terminal_without_a_size_falls_back_to_columns(monkeypatch):
    monkeypatch.setenv('COLUMNS', '100')
    master, pty = os.openpty()
    stream = os.fdopen(pty, 'w')
    try:
        assert os.get_terminal_size(pty).columns == 0
        terminal_line.start(stream)
        assert terminal_line.width() == 100
    finally:
        terminal_line.stop()
        stream.close()
        os.close(master)


def test_off_writes_go_through_as_they_are():
    pipe = FakeTerminal(tty=False)
    terminal_line.start(pipe)
    terminal_line.draw('Position_1 | Loading data 0:01')
    terminal_line.write(pipe, 'Loading...\n')

    assert pipe.getvalue() == 'Loading...\n'


def test_lines_go_above_the_line(terminal):
    terminal_line.draw('Position_1 | Loading data 0:01')
    terminal_line.write(terminal, 'Loading Position_1/Images...\n')
    terminal_line.draw('Position_1 | Loading data 0:02')

    assert screen(terminal) == [
        'Loading Position_1/Images...', 'Position_1 | Loading data 0:02'
    ]
    # Cleared with spaces, not ANSI codes
    assert '\x1b' not in terminal.getvalue()


def test_a_partial_line_holds_the_line_until_it_ends(terminal):
    terminal_line.draw('Position_1 | Tracking 0:05')
    terminal_line.write(terminal, '\rTracking:  33%|###   | 1/3')
    terminal_line.draw('Position_1 | Tracking 0:06')
    assert screen(terminal)[-1] == 'Tracking:  33%|###   | 1/3'

    terminal_line.write(terminal, '\rTracking: 100%|######| 3/3')
    terminal_line.write(terminal, '\n')

    assert screen(terminal) == [
        'Tracking: 100%|######| 3/3', 'Position_1 | Tracking 0:06'
    ]


def test_a_print_is_two_writes(terminal):
    terminal_line.draw('Position_1 | Saving 0:01')
    terminal_line.write(terminal, 'Saving')
    terminal_line.write(terminal, '\n')

    assert screen(terminal) == ['Saving', 'Position_1 | Saving 0:01']


def test_stop_clears_the_line(terminal):
    terminal_line.draw('Position_1 | Saving 0:01')
    terminal_line.stop()
    terminal_line.draw('Position_1 | Saving 0:02')

    assert not terminal_line.is_on()
    assert screen(terminal) == ['']


class Loggers:
    """`Logger`s in place of `sys.stdout` and `sys.stderr`, as
    `app_info.setupLogger` leaves them, on a fake terminal. Made in the
    test's body: pytest puts its capture back after the fixtures."""
    def __init__(self, monkeypatch, request):
        self.monkeypatch = monkeypatch
        self.request = request
        self.original_stdout = sys.stdout
        self.original_stderr = sys.stderr
        self.stream = FakeTerminal()
        monkeypatch.setattr(sys, 'stdout', self.stream)
        monkeypatch.setattr(sys, 'stderr', self.stream)

    def new(self, module):
        logger = app_info.Logger(module=module)
        self.monkeypatch.setattr(sys, 'stdout', logger)
        self.monkeypatch.setattr(sys, 'stderr', logger._stderr)

        def close():
            logger.close()
            # `Logger.__del__` sets `sys.stdout` and `sys.stderr` back to
            # these, also in a later test
            logger._stdout = self.original_stdout
            logger._stderr._sys_stderr = self.original_stderr

        self.request.addfinalizer(close)
        return logger


def test_logger_and_stderr_keep_the_line_at_the_bottom(
        monkeypatch, request, tmp_path
    ):
    loggers = Loggers(monkeypatch, request)
    logger = loggers.new('test_terminal_line')
    log_path = tmp_path / 'log.txt'
    logger.addHandler(logging.FileHandler(log_path, encoding='utf-8'))
    stream = loggers.stream
    terminal_line.start(stream)
    terminal_line.draw('Position_1 | Segmentation 0:16')

    logger.info('Segmenting with cellpose_v4...')
    sys.stderr.write('UserWarning: a warning\n')
    print('[cellpose_v4 worker] >>>> using CPU')

    assert screen(stream) == [
        'Segmenting with cellpose_v4...', 'UserWarning: a warning',
        '[cellpose_v4 worker] >>>> using CPU',
        'Position_1 | Segmentation 0:16',
    ]
    log = log_path.read_text()
    assert 'Segmenting with cellpose_v4...' in log
    assert 'UserWarning: a warning' in log
    assert 'Segmentation 0:16' not in log


def test_a_logger_writing_to_another_one_draws_the_line_once(
        monkeypatch, request
    ):
    # The segmentation window's logger writes to the launcher's
    loggers = Loggers(monkeypatch, request)
    loggers.new('test_terminal_line')
    inner = loggers.new('test_terminal_line_inner')
    stream = loggers.stream
    terminal_line.start(stream)
    terminal_line.draw('Position_1 | Saving 0:01')

    inner.info('Saving...')
    sys.stderr.write('a warning\n')

    assert screen(stream) == [
        'Saving...', 'a warning', 'Position_1 | Saving 0:01'
    ]
    # Cleared and drawn once per line
    assert stream.getvalue().count('Saving 0:01') == 3
