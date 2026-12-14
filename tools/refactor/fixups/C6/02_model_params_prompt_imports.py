"""C6: imports of the model prompts that moved from prompts.py to
shared/dialogs/model_params.py.

- move.py copied prompts.py's `apps` import with its guard
  (`from cellacdc import GUI_INSTALLED` + `if GUI_INSTALLED:`) and its
  module-level `load` import. model_params.py is a Qt module (it imports
  qtpy unconditionally), so the guard is dropped: `from cellacdc import
  apps` (the C12 rewrite removes it once `apps.QDialogModelParams` names
  the class of this module; with the guard it left `if GUI_INSTALLED:
  pass`).
- init_prompt_model_params and init_segm_model_params import `load`
  inside the function, so that model_params.py, which had no
  module-level `load` import before these prompts arrived, keeps having
  none (prompts.py imported `apps` and `load` at module level)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _fixuplib import FixupError, _read, replace, run  # noqa: E402

MP = 'cellacdc/shared/dialogs/model_params.py'


def main(repo):
    replace(repo, MP,
            'from cellacdc import GUI_INSTALLED\n'
            'if GUI_INSTALLED:\n'
            '    from cellacdc import apps\n'
            'from cellacdc import load\n',
            'from cellacdc import apps\n',
            items=[MP])
    replace(repo, MP,
            '        ini_filename=None\n'
            '    ):\n'
            '    out = {}\n',
            '        ini_filename=None\n'
            '    ):\n'
            '    from cellacdc import load\n'
            '    out = {}\n',
            items=[MP + '::init_prompt_model_params'])
    replace(repo, MP,
            '        ini_filename=None, add_additional_segm_params=False\n'
            '    ):\n'
            '    out = {}\n',
            '        ini_filename=None, add_additional_segm_params=False\n'
            '    ):\n'
            '    from cellacdc import load\n'
            '    out = {}\n',
            items=[MP + '::init_segm_model_params'])
    text, _ = _read(os.path.join(repo, MP))
    if 'GUI_INSTALLED' in text:
        raise FixupError(f'{MP}: still uses GUI_INSTALLED')
    if '\nfrom cellacdc import load' in text.replace('\r\n', '\n'):
        raise FixupError(f'{MP}: still imports load at module level')


run(main)
