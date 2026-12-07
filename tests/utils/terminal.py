"""A fake terminal for tests of `cellacdc.terminal_line`."""
import io
import sys


class FakeTerminal(io.StringIO):
    """A stream whose `isatty` says `tty`."""
    def __init__(self, tty=True):
        super().__init__()
        self.tty = tty

    def isatty(self):
        return self.tty


def screen(stream):
    """The rows a terminal shows for what was written to `stream`, without
    trailing spaces."""
    rows = [[]]
    column = 0
    for char in stream.getvalue():
        if char == '\r':
            column = 0
        elif char == '\n':
            rows.append([])
            column = 0
        else:
            row = rows[-1]
            row.extend(' '*(column + 1 - len(row)))
            row[column] = char
            column += 1
    return [''.join(row).rstrip() for row in rows]


def terminal_env(monkeypatch):
    """What the line needs besides a terminal on `sys.__stderr__`: stdout
    on a terminal, and a `TERM` other than `dumb` (an Emacs shell has
    `dumb`)."""
    monkeypatch.setenv('TERM', 'xterm')
    monkeypatch.setattr(sys, '__stdout__', FakeTerminal())
