"""C8: delete the leftover cellacdc/myutils.py and cellacdc/core.py next to
the new myutils/ and core/ packages.

The codemod moves every item of these modules into their package (and,
for core.py, into myutils/ and measure.py) but leaves each file with its
imports (imports are not items) and a compat block. Python imports the
package (a directory with __init__.py wins over a module of the same
name), so the file is dead code that the C12 rewrite would still edit
and that test_no_old_paths would report (moves shard note: no shim file
for cellacdc/myutils.py and cellacdc/core.py, the package __init__ serves
the old names). Only a file that holds nothing but imports, import-only
`if` blocks, the compat assignment, comments and a docstring is deleted;
anything else stops the pipeline."""
import ast
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _fixuplib import FixupError, log_change, run  # noqa: E402

#: (leftover module, the __init__ of the package that replaces it)
LEFTOVERS = [
    ('cellacdc/myutils.py', 'cellacdc/myutils/__init__.py'),
    ('cellacdc/core.py', 'cellacdc/core/__init__.py'),
]
COMPAT = '__getattr__, __dir__ = _acdc_compat.moved_module(__name__)'


def _is_import_block(node):
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return True
    if isinstance(node, (ast.If, ast.Try)):
        bodies = [node.body, node.orelse]
        if isinstance(node, ast.Try):
            bodies += [node.finalbody] + [h.body for h in node.handlers]
        return all(_is_import_block(child)
                   for body in bodies for child in body)
    return False


def remove_leftover(repo, rel, package_init):
    path = os.path.join(repo, rel)
    if not os.path.exists(path):
        print(f'  {rel}: already done')
        return
    if not os.path.exists(os.path.join(repo, package_init)):
        raise FixupError(f'{package_init} missing: the package was not '
                         'created')
    with open(path, encoding='utf-8') as file:
        src = file.read()
    tree = ast.parse(src)
    for index, node in enumerate(tree.body):
        if index == 0 and isinstance(node, ast.Expr) and isinstance(
                getattr(node, 'value', None), ast.Constant):
            continue
        if _is_import_block(node):
            continue
        if ast.get_source_segment(src, node).strip() == COMPAT:
            continue
        raise FixupError(f'{rel}: unexpected statement at line '
                         f'{node.lineno}: '
                         f'{ast.get_source_segment(src, node)[:80]!r}')
    os.remove(path)
    package = os.path.dirname(package_init)[len('cellacdc/'):]
    print(f'  {rel}: deleted (imports and compat block only)')
    log_change(rel, [rel], 'deleted the leftover module next to the '
               f'{package} package (imports and compat block only)')


def main(repo):
    for rel, package_init in LEFTOVERS:
        remove_leftover(repo, rel, package_init)


run(main)
