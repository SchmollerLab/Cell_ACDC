"""C13: move the development scripts out of the package into tools/dev/.

The five scripts that open windows or run a model at import
(_get_app_palette.py, _view_all_buttons.py, _view_all_icons.py,
test_segm_model.py, test_tracker.py) are not part of the package: they
move whole (`git mv`, byte-exact) to tools/dev/ (print_app_palette.py,
view_all_buttons.py, view_all_icons.py, try_segm_model.py, try_tracker.py;
`try_` instead of `test_`, so pytest never collects them). They run from
the repository root with `PYTHONPATH=.` (tools/dev/README.md, written by
fixup 01 from fixups/C13/files). Their cellacdc imports already name the
new modules: the C12 rewrite covers cellacdc/, tests/ and notebooks/
(fixup C12/07 edited _view_all_buttons.py in cellacdc/), not tools/, so
the move comes after C12.

Also:
- try_segm_model.py (after the move): the module-level guard
  `try: import pytest; pytest.skip(..., allow_module_level=True)
  except Exception: pass` goes. It only kept pytest from collecting
  cellacdc/test_segm_model.py; pytest's Skipped is a BaseException, so
  with pytest installed (every development environment) the script
  stopped there;
- pyproject.toml: addopts no longer needs `--ignore=cellacdc/test_tracker.py`;
- cellacdc/_compat_moves.py: the entries naming a moved script go
  (`NAME_MOVES['cellacdc.apps']['TestSegmModelInitalDialog']`, placed in
  test_segm_model.py by fixup C6/01, and `cellacdc.test_segm_model` in
  `PATCH_FANOUT['cellacdc.apps']`): the old path
  `cellacdc.apps.TestSegmModelInitalDialog` raises AttributeError from now
  on (dev only; resolving it ran the whole script);
- the fingerprint check excuses every item of the moved files
  (`<file>::*`) and the mapped items placed there (the dialog class from
  apps.py), which leave the package.

record.py and syntax.py (dead code) stay in cellacdc/ (follow-up deletion).

Idempotent: moved scripts and removed entries are reported as done; a
script missing at both paths, or an entry left in the tables, stops the
pipeline.
"""
import ast
import glob
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from _fixuplib import (  # noqa: E402
    FixupError, TOOLS_DIR, _read, _write, log_change, replace, run,
)

#: old path in the package -> new path in tools/dev/
DEV_SCRIPTS = {
    'cellacdc/_get_app_palette.py': 'tools/dev/print_app_palette.py',
    'cellacdc/_view_all_buttons.py': 'tools/dev/view_all_buttons.py',
    'cellacdc/_view_all_icons.py': 'tools/dev/view_all_icons.py',
    'cellacdc/test_segm_model.py': 'tools/dev/try_segm_model.py',
    'cellacdc/test_tracker.py': 'tools/dev/try_tracker.py',
}
PYPROJECT = 'pyproject.toml'
MOVES = 'cellacdc/_compat_moves.py'


def _module(relpath):
    return relpath[:-len('.py')].replace('/', '.')


def move_scripts(repo):
    moved = []
    for old, new in DEV_SCRIPTS.items():
        old_abs = os.path.join(repo, *old.split('/'))
        new_abs = os.path.join(repo, *new.split('/'))
        if not os.path.exists(old_abs):
            if os.path.exists(new_abs):
                print(f'  {old}: already moved to {new}')
                continue
            raise FixupError(f'{old} not found (nor {new})')
        if os.path.exists(new_abs):
            raise FixupError(f'{new} exists already')
        os.makedirs(os.path.dirname(new_abs), exist_ok=True)
        proc = subprocess.run(['git', 'mv', old, new], cwd=repo,
                              capture_output=True, text=True)
        if proc.returncode != 0:
            raise FixupError(f'git mv {old} {new}: {proc.stderr.strip()}')
        print(f'  {old} -> {new}')
        moved.append(old)
        log_change(old, [old + '::*'],
                   f'dev script moved out of the package to {new}',
                   kind='fixup-move-out')
    return moved


SEGM_SCRIPT = 'tools/dev/try_segm_model.py'
PYTEST_SKIP_GUARD = (
    'try:\n'
    '    import pytest\n'
    "    pytest.skip('skipping this test since it is gui based', "
    'allow_module_level=True)\n'
    'except Exception as e:\n'
    '    pass\n'
    '\n'
)


def drop_pytest_skip_guard(repo):
    """try_segm_model.py: remove the pytest.skip guard (see the module
    docstring); the blank lines before it stay, `test_data = None` follows
    them."""
    replace(repo, SEGM_SCRIPT,
            '        self.close()\n\n\n' + PYTEST_SKIP_GUARD
            + 'test_data = None\n',
            '        self.close()\n\n\ntest_data = None\n',
            items=[SEGM_SCRIPT + '::stmt:try:',
                   'cellacdc/test_segm_model.py::stmt:try:'])


def _mapped_items():
    """Mapping keys of the items whose destination is a dev script."""
    found = []
    for path in sorted(glob.glob(os.path.join(TOOLS_DIR, 'mapping',
                                              '*.json'))):
        with open(path, encoding='utf-8') as file:
            shard = json.load(file)
        for key, value in (shard.get('items') or {}).items():
            dest = value.get('to') if isinstance(value, dict) else value
            if dest in DEV_SCRIPTS:
                found.append((key, dest))
    return found


def _class_members(tree, name):
    """`Class`, `Class.method`, `Class.Nested.method` ... of class `name`."""
    quals = []

    def walk(node, prefix):
        for child in node.body:
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef,
                                  ast.ClassDef)):
                qual = f'{prefix}.{child.name}'
                if qual not in quals:
                    quals.append(qual)
                if isinstance(child, ast.ClassDef):
                    walk(child, qual)

    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            quals.append(name)
            walk(node, name)
            return quals
    return []


def log_mapped_items(repo, moved):
    """The items that the codemod placed in a dev script (from another old
    module) leave the package with it: excuse them under their base key."""
    for key, dest in _mapped_items():
        if dest not in moved:
            continue
        old_file, _, name = key.partition('::')
        new_abs = os.path.join(repo, *DEV_SCRIPTS[dest].split('/'))
        text, _ = _read(new_abs)
        quals = _class_members(ast.parse(text), name) or [name]
        log_change(DEV_SCRIPTS[dest], [f'{old_file}::{q}' for q in quals],
                   f'{key} left the package with {dest} (tools/dev/)',
                   kind='fixup-move-out')


def pyproject(repo):
    replace(repo, PYPROJECT,
            'addopts = ["--ignore=cellacdc/test_tracker.py", '
            '"--strict-markers"]',
            'addopts = ["--strict-markers"]',
            items=['pyproject.toml::addopts'])


def compat_tables(repo):
    """Drop the entries of cellacdc/_compat_moves.py that name a moved
    script: whole `name: (home, attr)` lines of NAME_MOVES and the module
    in the PATCH_FANOUT tuples."""
    path = os.path.join(repo, MOVES)
    text, eol = _read(path)
    lines = text.split(eol)
    modules = [_module(old) for old in DEV_SCRIPTS]
    alternatives = '|'.join(re.escape(m) for m in modules)
    entry = re.compile(
        rf"^\s+'[^']+': \('(?:{alternatives})', (?:'[^']+'|None)\),$")
    member = re.compile(rf"'(?:{alternatives})', ")
    kept, removed = [], []
    for line in lines:
        if entry.match(line):
            removed.append(line.strip())
            continue
        new_line = member.sub('', line)
        if new_line != line:
            removed.append('PATCH_FANOUT: ' + ', '.join(
                m.group(0).strip(", '") for m in member.finditer(line)))
        kept.append(new_line)
    new_text = eol.join(kept)
    left = [m for m in modules if f"'{m}'" in new_text]
    if left:
        raise FixupError(f'{MOVES} still names {left} after the edit: '
                         'update this fixup for the table format')
    if not removed:
        print(f'  {MOVES}: already done')
        return
    _write(path, new_text)
    for line in removed:
        print(f'  {MOVES}: removed {line}')
    log_change(MOVES, [f'{MOVES}::NAME_MOVES', f'{MOVES}::PATCH_FANOUT'],
               'entries naming the dev scripts moved to tools/dev/: '
               + '; '.join(removed))


def main(repo):
    moved = move_scripts(repo)
    log_mapped_items(repo, moved)
    drop_pytest_skip_guard(repo)
    pyproject(repo)
    compat_tables(repo)


if __name__ == '__main__':
    run(main)
