"""One line at the bottom of the terminal, under all other output.

The segmentation runs (`segmWin` and `acdc -p`) show their step clock
there. `start` turns the line on, `draw` sets its text, `stop` clears it.

Every other line printed while it is on goes above it. All of Cell-ACDC's
terminal output passes through `Logger.write` and `StdErr.write`
(`myutils/app_info.py`), which call `write`: it clears the line, writes the
text, and draws the line again once the cursor is at the start of a line
(the text ends in `\\n` or `\\r`). After any other text (a tqdm bar's
`\\r 33%|...`, a `print(..., end='')`) the line waits until a write ends
that line. A redraw of the line waits too.

The line is drawn only when the stream given to `start`
(`sys.__stderr__`) and stdout are an interactive terminal (`isatty()`,
`TERM` not `dumb`). In a pipe or a file it is off and nothing changes:
Python reads `\\r` as a line end, so a reader of the pipe would get every
redraw as a line. The log text goes to stdout, so stdout counts too: with
`acdc -p workflow.ini | tee run.log` stderr is still the terminal, and tee
would print each line after the line's redraw. The line is written to the
stream given to `start`, not through the `Logger`, so it never reaches the
log file. It is cleared with `\\r`, spaces and `\\r`: a plain Windows
console prints ANSI codes as text.

One terminal per process, so the state is the module's. No Qt and no
Cell-ACDC imports: `myutils/app_info.py` imports this module.

Limits: output that skips Python's streams (C code writing to file
descriptor 1 or 2) can land on the line's row; the next redraw goes to the
next row and the old one stays in the scrollback. A line wider than the
terminal wraps and can't be cleared, so the caller keeps it narrower
(`width`).
"""
import os
import shutil
import sys
import threading

# One lock for the state and the drawing: writes come from the main
# thread, the kernel's thread, a model worker's reader thread and the
# `acdc -p` clock's thread
_lock = threading.RLock()
# Where the line is drawn, None while it is off
_stream = None
# The line's text
_text = ''
# Characters of the line on the screen, 0 while it is not drawn
_shown = 0
# Whether the terminal's cursor is at the start of a line
_line_start = True


def start(stream):
    """Turn the line on, on `stream`, if it and stdout are an interactive
    terminal.

    Returns
    -------
    bool
        Whether the line is on.
    """
    global _stream, _text, _line_start
    with _lock:
        stop()
        if not (_is_terminal(stream) and _is_terminal(sys.__stdout__)):
            return False
        if os.environ.get('TERM') == 'dumb':
            return False
        _stream = stream
        _text = ''
        _line_start = True
        return True


def is_on():
    return _stream is not None


def _is_terminal(stream):
    try:
        return stream.isatty()
    except (AttributeError, ValueError):
        # None (no terminal at all), or a closed file
        return False


def width():
    """Columns of the line's terminal, to keep the line narrower."""
    try:
        columns = os.get_terminal_size(_stream.fileno()).columns
    except (AttributeError, OSError, ValueError):
        columns = 0
    # A terminal nobody gave a size (a bare pty) has 0 columns
    return columns or shutil.get_terminal_size().columns


def draw(text):
    """Show `text` as the line, now or once the cursor is at the start of
    a line."""
    global _text
    with _lock:
        if _stream is None or (text == _text and _shown):
            return
        _clear()
        _text = text
        _draw()


def stop():
    """Clear the line and turn it off."""
    global _stream, _text, _line_start
    with _lock:
        if _stream is None:
            return
        _clear()
        _stream = None
        _text = ''
        _line_start = True


def write(stream, text):
    """Write `text` to `stream` with the line kept under it. `stream` can
    be a `Logger` that calls this function again (the segmentation
    window's logger writes to the launcher's): the lock is reentrant and
    the line is drawn once."""
    global _line_start
    if _stream is None:
        return stream.write(text)
    with _lock:
        _clear()
        result = stream.write(text)
        if text:
            _line_start = text[-1] in '\r\n'
        if _line_start and _text:
            # `stream` may be stdout and the line on stderr: text first
            stream.flush()
            _draw()
        return result


def _clear():
    global _shown
    if _shown:
        _stream.write(f'\r{" "*_shown}\r')
        _stream.flush()
        _shown = 0


def _draw():
    global _shown
    if _text and _line_start and not _shown:
        _stream.write(_text)
        _stream.flush()
        _shown = len(_text)
