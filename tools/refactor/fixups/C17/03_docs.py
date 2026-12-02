"""C17: CLAUDE.md and CODEMAP.md describe the import hook instead of the
shim files (exact replacements, fail loudly when the text changed).

- CLAUDE.md: the "Imports" rule (the old modules have no files, the hook
  of _compat.py serves them), the porting note of "Main GUI" (git follows
  the modules moved whole as renames, split modules stay deleted), the
  related tests note (`_compat_moves.py` never counts as an importer);
  "Python environment" needs no note: the hook comes right after the path
  finder, before an editable install's finder of another clone;
- CODEMAP.md: section 1 "Old import paths (compat)", the "Not listed"
  sentence of section 3, the "No old paths" convention, the description
  of `_compat.py` in the package tree; then tools/codemap.py refreshes the
  line counts of the tree (`_compat.py`, `_compat_moves.py`) and
  `--check` must pass.
"""
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from _fixuplib import (  # noqa: E402
    FixupError, _read, _write, log_change, replace, run,
)

CLAUDE = 'CLAUDE.md'
CODEMAP = 'CODEMAP.md'

CLAUDE_EDITS = [
    ('in `cellacdc/`, `tests/` or notebooks: the compat shims there are for '
     'external code only (spotMAX, user plugins) and pytest turns their '
     '`MovedWarning` into an error (`tests/test_no_old_paths.py`).',
     'in `cellacdc/`, `tests/` or notebooks: those old modules have no '
     'files, the import hook of `_compat.py` (`OldPathFinder`, table '
     '`OLD_MODULES`) serves them for external code only (spotMAX, user '
     'plugins), and pytest turns their `MovedWarning` into an error '
     '(`tests/test_no_old_paths.py`, which also fails on a file at an old '
     'module path).'),
    ('`myutils.py`, ...): its edits show up as delete/modify conflicts in '
     'the old files, now compat shims: keep the shim and port each changed '
     'item into its new home',
     '`myutils.py`, ...): git follows the edits of modules moved whole '
     '(`gui_navigation.py` → `gui/mixins/navigation.py`, ...) as renames, '
     'while edits of split modules show up as delete/modify conflicts: keep '
     'the deletion (no file may come back at an old path) and port each '
     'changed item into its new home'),
    ('all modules of one part are one unit, compat shims never count)',
     'all modules of one part are one unit, `_compat_moves.py` never '
     'counts)'),
]

CODEMAP_EDITS = [
    ("- **Compat shims**: the files at the old module paths (`apps.py`,\n"
     "  `widgets.py`, `workers.py`, `gui_navigation.py`, `_main.py`, ...) and the\n"
     "  `__getattr__` of `gui/__init__.py`, `measurements_viewer/__init__.py`,\n"
     "  `myutils/__init__.py` and `core/__init__.py` only forward old names to\n"
     "  their new homes, with a `MovedWarning` (`_compat.py`, tables in\n"
     "  `_compat_moves.py`). They exist for external code (spotMAX, user plugins,\n"
     "  notebooks). Cell-ACDC code and tests never use them: pytest turns the\n"
     "  warning into an error and `tests/test_no_old_paths.py` scans for old\n"
     "  paths. Exception: the plugin API names of `cellacdc.myutils`\n"
     "  (`PLUGIN_API` in `_compat_moves.py`, e.g.\n"
     "  `myutils.check_install_package`) stay reachable without a warning for\n"
     "  external models.\n",
     "- **Old import paths (compat)**: the old modules (`cellacdc.apps`,\n"
     "  `cellacdc.widgets`, `cellacdc.workers`, `cellacdc.gui_navigation`,\n"
     "  `cellacdc._main`, ...) have no files any more: an import hook of\n"
     "  `_compat.py` (`OldPathFinder`, installed by `__init__.py`, table\n"
     "  `OLD_MODULES` in `_compat_moves.py`) serves them, and the `__getattr__`\n"
     "  of `gui/__init__.py`, `measurements_viewer/__init__.py`,\n"
     "  `myutils/__init__.py` and `core/__init__.py` forwards the old names of\n"
     "  those packages. Both give the objects at their new homes, with a\n"
     "  `MovedWarning`. They exist for external code (spotMAX, user plugins,\n"
     "  notebooks). Cell-ACDC code and tests never use them: pytest turns the\n"
     "  warning into an error and `tests/test_no_old_paths.py` scans for old\n"
     "  paths (and fails when a file exists at an old module path). Exception:\n"
     "  the plugin API names of `cellacdc.myutils` (`PLUGIN_API` in\n"
     "  `_compat_moves.py`, e.g. `myutils.check_install_package`) stay\n"
     "  reachable without a warning for external models.\n"),
    ("line count (`1.4k` = about 1400 lines) and its theme. Not listed: the\n"
     "compat shims at old paths, `qrc_resources*.py` (generated Qt resources), the\n",
     "line count (`1.4k` = about 1400 lines) and its theme. Not listed:\n"
     "`qrc_resources*.py` (generated Qt resources), the\n"),
    ("- **No old paths** in `cellacdc/`, `tests/` and notebooks (section 1,\n"
     "  compat shims).\n",
     "- **No old paths** in `cellacdc/`, `tests/` and notebooks (section 1,\n"
     "  old import paths).\n"),
]
COMPAT_DESCRIPTION = (
    'compat layer of old import paths: MovedWarning, alias_module, '
    'moved_module, package_compat',
    'compat layer of old import paths: import hook OldPathFinder (install), '
    'MovedWarning, alias_module, moved_module, package_compat',
)


def compat_tree_line(repo):
    """The description of `_compat.py` in the package tree."""
    path = os.path.join(repo, CODEMAP)
    text, eol = _read(path)
    old, new = COMPAT_DESCRIPTION
    pattern = re.compile(r'^(  _compat\.py +\S* +)(.*)$', re.MULTILINE)
    matches = pattern.findall(text.replace(eol, '\n'))
    if len(matches) != 1:
        raise FixupError(f'{CODEMAP}: {len(matches)} tree lines of _compat.py')
    current = matches[0][1].rstrip('\r')
    if current == new:
        print(f'  {CODEMAP}: _compat.py description already done')
        return
    if current != old:
        raise FixupError(f'{CODEMAP}: unexpected _compat.py description '
                         f'{current!r}')
    text = pattern.sub(lambda m: m.group(1) + new, text.replace(eol, '\n'))
    _write(path, text.replace('\n', eol))
    print(f'  {CODEMAP}: _compat.py description')
    log_change(CODEMAP, [CODEMAP], 'tree: _compat.py has the import hook')


def refresh_tree(repo):
    for args in ((), ('--check',)):
        result = subprocess.run(
            [sys.executable, os.path.join(repo, 'tools', 'codemap.py'),
             '--root', repo, *args],
            cwd=repo, capture_output=True, text=True)
        print('  ' + result.stdout.strip().replace('\n', '\n  '))
        if result.returncode != 0 or '  describe: ' in result.stdout:
            raise FixupError(f'tools/codemap.py {" ".join(args)} failed:\n'
                             f'{result.stdout}\n{result.stderr}')


def main(repo):
    for old, new in CLAUDE_EDITS:
        replace(repo, CLAUDE, old, new, items=[CLAUDE])
    for old, new in CODEMAP_EDITS:
        replace(repo, CODEMAP, old, new, items=[CODEMAP])
    compat_tree_line(repo)
    refresh_tree(repo)


if __name__ == '__main__':
    run(main)
