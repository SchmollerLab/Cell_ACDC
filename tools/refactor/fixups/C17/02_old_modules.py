"""C17: the table OLD_MODULES of cellacdc/_compat_moves.py, computed from
the shim files, and the deletion of the shims.

Every compat shim at an old module path (a module whose module level sets
``__cellacdc_compat__ = True``: cellacdc/apps.py, gui_navigation.py,
core_split_IDs.py, _warnings.py, ...) becomes an entry of ``OLD_MODULES``
(served by the import hook of fixup 01): ``'alias'`` when the shim calls
``alias_module`` (the old name has a ``MODULE_ALIASES`` entry), ``'split'``
when it calls ``moved_module`` (it has a ``NAME_MOVES`` table). The shim
files are then deleted (`git rm`). Computing the table from the tree
instead of storing it in the patch keeps C17 right when later rounds of
the refactor add old modules.

Stops the pipeline when a shim has no table entry of its kind, when a
``MODULE_ALIASES`` entry has neither a shim nor a file, or when
``OLD_MODULES`` exists while shims are left. Idempotent: no shim left and
``OLD_MODULES`` present = done.
"""
import ast
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from _fixuplib import FixupError, _read, _write, log_change, run  # noqa: E402

MOVES = 'cellacdc/_compat_moves.py'
SHIM_RE = re.compile(r'^__cellacdc_compat__\s*=\s*True\b', re.MULTILINE)
TABLE = 'OLD_MODULES'
COMMENT = (
    "# Old modules that have no file any more, served by the import hook of\n"
    "# _compat.py (OldPathFinder): 'alias' = the module at its new path\n"
    "# (MODULE_ALIASES), 'split' = its names are forwarded lazily (NAME_MOVES)\n"
)
ANCHOR = 'MODULE_ALIASES = {\n'


def _module_name(relpath):
    name = relpath[:-len('.py')].replace('/', '.')
    return name[:-len('.__init__')] if name.endswith('.__init__') else name


def shim_files(repo):
    """{module: relpath} of the compat shims of the cellacdc package."""
    shims = {}
    root = os.path.join(repo, 'cellacdc')
    for folder, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d != '__pycache__')
        for name in sorted(files):
            if not name.endswith('.py') or name.startswith('qrc_resources'):
                continue
            path = os.path.join(folder, name)
            with open(path, encoding='utf-8', errors='replace') as file:
                text = file.read()
            if SHIM_RE.search(text):
                rel = os.path.relpath(path, repo).replace(os.sep, '/')
                if name == '__init__.py':
                    raise FixupError(f'{rel}: a package __init__ shim cannot '
                                     'be served by the import hook')
                shims[_module_name(rel)] = (rel, text)
    return shims


def tables(text):
    """MODULE_ALIASES and NAME_MOVES of _compat_moves.py (literals)."""
    found = {}
    for node in ast.parse(text).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and \
                isinstance(node.targets[0], ast.Name) and \
                node.targets[0].id in ('MODULE_ALIASES', 'NAME_MOVES',
                                       TABLE):
            found[node.targets[0].id] = ast.literal_eval(node.value)
    return found


def main(repo):
    path = os.path.join(repo, *MOVES.split('/'))
    text, eol = _read(path)
    text = text.replace(eol, '\n')
    found = tables(text)
    shims = shim_files(repo)
    if TABLE in found:
        if shims:
            raise FixupError(f'{MOVES} has {TABLE} but shim files are left: '
                             f'{sorted(rel for rel, _ in shims.values())}')
        print(f'  {TABLE}: already done')
        return
    if not shims:
        raise FixupError('no compat shim found (and no OLD_MODULES table)')
    aliases = found.get('MODULE_ALIASES', {})
    name_moves = found.get('NAME_MOVES', {})
    old_modules = {}
    for module, (rel, shim_text) in sorted(shims.items()):
        if 'alias_module(' in shim_text:
            if module not in aliases:
                raise FixupError(f'{rel}: alias shim without a '
                                 'MODULE_ALIASES entry')
            old_modules[module] = 'alias'
        elif 'moved_module(' in shim_text:
            if module in aliases or module not in name_moves:
                raise FixupError(f'{rel}: split shim without a NAME_MOVES '
                                 'table (or with a MODULE_ALIASES entry)')
            old_modules[module] = 'split'
        else:
            raise FixupError(f'{rel}: shim calls neither alias_module nor '
                             'moved_module')
    for module in aliases:
        if module not in old_modules:
            rel = module.replace('.', '/') + '.py'
            raise FixupError(f'MODULE_ALIASES entry {module} has no shim '
                             f'file ({rel}): it would not be served')
    if text.count(ANCHOR) != 1:
        raise FixupError(f'{MOVES}: {ANCHOR.strip()!r} not found once')
    start = text.index(ANCHOR)
    end = text.index('\n}\n', start) + len('\n}\n')
    block = (
        '\n' + COMMENT + f'{TABLE} = {{\n'
        + ''.join(f"    '{module}': '{kind}',\n"
                  for module, kind in sorted(old_modules.items()))
        + '}\n'
    )
    text = text[:end] + block + text[end:]
    _write(path, text.replace('\n', eol))
    print(f'  {MOVES}: {TABLE} with {len(old_modules)} old modules '
          f'({sum(k == "alias" for k in old_modules.values())} alias)')
    rels = [rel for rel, _ in shims.values()]
    result = subprocess.run(['git', 'rm', '-q', '--', *sorted(rels)],
                            cwd=repo, capture_output=True, text=True)
    if result.returncode != 0:
        raise FixupError('git rm failed:\n' + result.stderr.strip())
    print(f'  deleted {len(rels)} shim files')
    log_change(MOVES, [f'{MOVES}::{TABLE}'],
               f'{TABLE}: the {len(old_modules)} old modules of the shim '
               'files, served by the import hook (shim files deleted)')


if __name__ == '__main__':
    run(main)
