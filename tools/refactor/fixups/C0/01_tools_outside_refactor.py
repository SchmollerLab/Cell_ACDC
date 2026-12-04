"""C0: the parts of the tools commit outside tools/refactor.

`run.py replay` copies tools/refactor into the new branch (C0); this
fixup adds the rest of that commit:

- MANIFEST.in: `prune tools` (with a comment line) at its end, so the
  sdist leaves out the refactoring tools (the base file ends with
  `exclude requirements_new.txt` without a final newline);
- tools/codemap.py, the CODEMAP.md generator next to tools/refactor/
  (it stays after tools/refactor is removed), copied from this checkout
  with LF line endings, as fixups/C15/01_codemap.py does (C15 then finds
  it up to date).

Idempotent: a MANIFEST.in that already has the `prune tools` line and a
tools/codemap.py with the same text are left alone; a MANIFEST.in whose
last line is not the expected anchor stops the pipeline.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _fixuplib import (  # noqa: E402
    FixupError, TOOLS_DIR, _read, _write, log_change, run
)

MANIFEST = 'MANIFEST.in'
ANCHOR = 'exclude requirements_new.txt'
ADDED = ['# Development tools (not part of the package)', 'prune tools']
CODEMAP_TOOL = os.path.join(os.path.dirname(TOOLS_DIR), 'codemap.py')
CODEMAP_REL = 'tools/codemap.py'


def _manifest(repo):
    path = os.path.join(repo, MANIFEST)
    text, eol = _read(path)
    lines = text.split(eol)
    if ADDED[-1] in lines:
        print(f'  {MANIFEST}: already done')
        return
    while lines and lines[-1] == '':
        lines.pop()
    if not lines or lines[-1] != ANCHOR:
        raise FixupError(f'{MANIFEST}: expected {ANCHOR!r} as the last '
                         f'line, found {lines[-1] if lines else None!r}')
    _write(path, eol.join(lines + ADDED) + eol)
    print(f'  {MANIFEST}: added {ADDED[-1]!r}')
    log_change(MANIFEST, [MANIFEST], 'MANIFEST.in prunes tools from the '
               'sdist (the tools commit)')


def _read_bytes(path):
    with open(path, 'rb') as file:
        return file.read()


def _codemap_tool(repo):
    if not os.path.isfile(CODEMAP_TOOL):
        raise FixupError(f'{CODEMAP_TOOL} not found')
    data = _read_bytes(CODEMAP_TOOL).replace(b'\r\n', b'\n')
    dest = os.path.join(repo, *CODEMAP_REL.split('/'))
    if os.path.isfile(dest) and \
            _read_bytes(dest).replace(b'\r\n', b'\n') == data:
        print(f'  {CODEMAP_REL}: already up to date')
        return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest, 'wb') as file:
        file.write(data)
    print(f'  {CODEMAP_REL}: written')
    log_change(CODEMAP_REL, [CODEMAP_REL],
               'tools/codemap.py: generator of the CODEMAP.md package tree',
               kind='fixup-new-file')


def main(repo):
    _manifest(repo)
    _codemap_tool(repo)


run(main)
