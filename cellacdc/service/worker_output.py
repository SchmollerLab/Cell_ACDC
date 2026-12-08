"""Signals of a model running in a worker, sent back on the worker's stdout.

A model's `segment3DT` reports progress through the caller's signals
(`SegmWorkerSignals` of `segmentation_module/main_window.py` in the GUI,
`cli.KernelCliSignals` in `acdc -p`), which can't be sent to another
process. So `ModelClient.segment3DT` sends `RELAY_KWARG` instead, and the
worker gives the model `WorkerSignals`, whose `emit` prints one marker line
per call. `LocalBackend._read_output` passes those lines to
`SignalRelay.handle`, which emits the same signal on the caller's signals
object. After the model returns, the worker prints `END_MARKER`, so the
client knows that every signal of the call is emitted.

A new signal name needs nothing here. A `RemoteBackend` reads no worker
output, so it relays nothing.
"""

import json
import re
import sys
import threading
from contextlib import contextmanager

# Sent with the `/segment3DT` kwargs, with `signals[1]` (whether the GUI has
# an inner progress bar) as value; no model argument has this name
RELAY_KWARG = '_acdc_relay_signals'
SIGNAL_MARKER = '@@acdc-signal@@ '
END_MARKER = '@@acdc-signals-end@@'
# The worker prints the end marker before it sends the response, so the
# client normally reads it at once
END_TIMEOUT = 10.0

# uvicorn's line per request, e.g.
# `INFO:     127.0.0.1:5000 - "POST /segment HTTP/1.1" 200 OK`
_ACCESS_LINE = re.compile(r'INFO: +\S+ - "[A-Z]+ \S+ HTTP/[\d.]+" \d{3}\b')

_print_lock = threading.Lock()


def _print_line(line):
    # The model and uvicorn print from different threads
    with _print_lock:
        sys.stdout.write(f'{line}\n')
        sys.stdout.flush()


def _to_json(value):
    """numpy scalars (e.g. a frame count) as Python numbers."""
    if hasattr(value, 'item'):
        return value.item()
    raise TypeError(
        f'A model worker cannot send a signal argument of type '
        f'{type(value).__name__}'
    )


class _MarkerSignal:
    def __init__(self, name):
        self.name = name

    def emit(self, *args):
        _print_line(
            SIGNAL_MARKER + json.dumps([self.name, args], default=_to_json)
        )


class WorkerSignals:
    """Stands in for the caller's signals inside the worker."""

    def __getattr__(self, name):
        if name.startswith('_'):
            raise AttributeError(name)
        return _MarkerSignal(name)


def print_end_marker():
    _print_line(END_MARKER)


def is_access_line(line):
    return _ACCESS_LINE.match(line) is not None


class SignalRelay:
    """Emits the signals of the worker's marker lines on the caller's
    signals, while a `segment3DT` call is running."""

    def __init__(self):
        self._signals = None
        self._end = threading.Event()

    @contextmanager
    def relaying(self, signals):
        """Relay to `signals` during the block. If the block ends without an
        error (the response arrived), wait for the end marker, so that no
        signal of the call is emitted after the call returned."""
        self._end.clear()
        self._signals = signals
        try:
            yield
            if not self._end.wait(END_TIMEOUT):
                print(
                    'WARNING: the model worker did not confirm the end of '
                    f'its progress updates within {END_TIMEOUT:.0f} s.',
                    flush=True,
                )
        finally:
            self._signals = None

    def handle(self, line):
        """Emit the signal of the marker in `line` and return the text
        before the marker, for the caller to print, or None if there is
        none. A marker can follow output that ended without a newline, such
        as a progress bar. A line without a marker, or with one that can't
        be relayed, comes back whole."""
        text, end, _ = line.partition(END_MARKER)
        if end:
            self._end.set()
            return text or None
        text, marker, signal_json = line.partition(SIGNAL_MARKER)
        if not marker or self._signals is None:
            return line
        try:
            name, args = json.loads(signal_json)
            signal = getattr(self._signals, name)
        except (ValueError, TypeError, AttributeError):
            return line
        signal.emit(*args)
        return text or None
