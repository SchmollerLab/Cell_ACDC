"""C17: serve the old module paths from an import hook (code and tests).

Until C16 every old module path (cellacdc/apps.py, gui_navigation.py,
_main.py, core_split_IDs.py, ...) is a small compat shim file. C17 deletes
those files and serves the same paths from the import hook
``OldPathFinder`` of cellacdc/_compat.py (installed by
cellacdc/__init__.py, table ``OLD_MODULES`` in cellacdc/_compat_moves.py),
so that the top level of cellacdc shows only the new layout and git sees
the modules moved whole as renames (also when branches started on the old
layout are merged).

This script applies the hand-written part, stored as a patch
(fixups/C17/import_hook.patch: the hook in cellacdc/_compat.py, its
installation in cellacdc/__init__.py, the pyproject.toml comment and the
tests source_scan.py, test_compat.py, test_no_old_paths.py), with
``git apply --index --3way``, so that a rebuild on a newer main merges it
with main's edits of the same files; a conflict stops the pipeline (then
regenerate the patch, README "C17"). The parts that depend on the tables
are computed: fixup 02 writes ``OLD_MODULES`` from the shim files and
deletes them, fixup 03 updates CLAUDE.md and CODEMAP.md.

Regenerate the patch when it does not apply (README, C17 row): replay
until C16, ``git apply --3way`` the patch in that worktree, resolve and
commit, then ``python tools/refactor/fixups/C17/01_import_hook.py
--write-patch <worktree> HEAD~1 HEAD`` (the diff of PATCHED_FILES only).
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from _fixuplib import FixupError, log_change, run  # noqa: E402

PATCH = os.path.join(HERE, 'import_hook.patch')
#: the files of the patch (everything else of C17 is computed)
PATCHED_FILES = (
    'cellacdc/__init__.py',
    'cellacdc/_compat.py',
    'pyproject.toml',
    'tests/source_scan.py',
    'tests/test_compat.py',
    'tests/test_no_old_paths.py',
)
# Items of cellacdc whose code this patch adds or changes (fingerprints)
ITEMS = {
    'cellacdc/__init__.py': ['cellacdc/__init__.py::stmt:_compat.install()'],
    'cellacdc/_compat.py': [
        'cellacdc/_compat.py::__doc__',
        'cellacdc/_compat.py::alias_module',
        'cellacdc/_compat.py::_OldPathLoader',
        'cellacdc/_compat.py::OldPathFinder',
        'cellacdc/_compat.py::install',
    ],
}


def _git(repo, *args):
    return subprocess.run(
        ['git', *args], cwd=repo, capture_output=True, text=True
    )


def write_patch(repo, c16, c17):
    """Write import_hook.patch from the commits C16..C17 of `repo`."""
    result = _git(repo, 'diff', c16, c17, '--binary', '--',
                  *PATCHED_FILES)
    if result.returncode != 0 or not result.stdout:
        raise FixupError(f'git diff {c16} {c17} failed or is empty:\n'
                         + result.stderr)
    with open(PATCH, 'w', encoding='utf-8', newline='\n') as file:
        file.write(result.stdout)
    print(f'  wrote {PATCH}')


def main(repo):
    if _git(repo, 'apply', '--reverse', '--check', PATCH).returncode == 0:
        print('  import hook: already applied')
        return
    check = _git(repo, 'apply', '--index', '--3way', '--check', PATCH)
    if check.returncode != 0:
        raise FixupError(
            'fixups/C17/import_hook.patch does not apply:\n'
            + check.stderr.strip()
            + '\nregenerate it from the C17 commit (README, C17 row)')
    result = _git(repo, 'apply', '--index', '--3way', PATCH)
    if result.returncode != 0:
        raise FixupError('git apply failed:\n' + result.stderr.strip())
    if result.stderr.strip():
        print('  ' + result.stderr.strip().replace('\n', '\n  '))
    print('  import hook: applied (_compat.py, __init__.py, tests)')
    for relpath, items in ITEMS.items():
        log_change(relpath, items, 'old module paths served by the '
                   'import hook of _compat.py (shim files deleted)')


if __name__ == '__main__':
    if len(sys.argv) == 5 and sys.argv[1] == '--write-patch':
        try:
            write_patch(*sys.argv[2:])
        except FixupError as err:
            sys.exit(f'FAILED: {err}')
    else:
        run(main)
