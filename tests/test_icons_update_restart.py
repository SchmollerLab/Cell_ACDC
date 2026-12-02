"""The restart prompt after an icon update (``_run._setup_app``) is not
hidden under the splash screen.

When the runtime copy of the icons (``qrc_resources.py``) is outdated,
``_setup_app(splashscreen=True)`` copies the current one, asks the user to
restart (``warning_boxes.warnRestartAcdcIconsUpdated``) and exits. The splash
screen stays on top of every window (``WindowStaysOnTopHint``), the message
box does not (since the window stacking rework of PR #1290), so the prompt
opened under the splash screen and the app looked hung.

The test runs app setup in a fresh interpreter (``_setup_app`` creates the
``QApplication`` and ends with ``exit()``), with a temporary home folder: the
outdated runtime copy is a stub in the temporary user profile, so the checkout's
copy is neither read nor written, and the settings paths point there too.
"""
import json
import os
import subprocess
import sys
import textwrap

import pytest
import qtpy

# The child interpreter runs them; imported here so that changes to them
# select this test (tests/related_tests.py)
from cellacdc import _run  # noqa: F401
from cellacdc.shared.dialogs import warning_boxes  # noqa: F401

pytestmark = pytest.mark.gui

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CHILD = r'''
import json
import os
import pathlib
import sys


def norm(path):
    return os.path.normcase(os.path.realpath(path))


home = norm(os.environ['HOME'])


def inside(path):
    return norm(path).startswith(home + os.sep)


assert norm(pathlib.Path.home()) == home, pathlib.Path.home()

import cellacdc

for name in ('user_profile_path', 'qrc_resources_user_path',
             'qrc_resources_path', 'logs_path'):
    assert inside(getattr(cellacdc, name)), (name, getattr(cellacdc, name))

# A checkout keeps its settings in <repo>/.acdc-settings (IS_CLONED): point
# every module-level path built from it into the temporary profile
repoSettings = cellacdc.settings_folderpath
tmpSettings = os.path.join(cellacdc.user_profile_path, '.acdc-settings')
os.makedirs(tmpSettings, exist_ok=True)
for module in list(sys.modules.values()):
    if getattr(module, '__name__', '').split('.')[0] != 'cellacdc':
        continue
    for name, value in list(vars(module).items()):
        if not isinstance(value, str) or not value.startswith(repoSettings):
            continue
        setattr(module, name, tmpSettings + value[len(repoSettings):])
for name in ('settings_folderpath', 'settings_csv_path'):
    assert inside(getattr(cellacdc, name)), (name, getattr(cellacdc, name))
with open(cellacdc.settings_csv_path, 'w') as csv:
    csv.write('setting,value\n')

from qtpy.QtCore import QTimer
from qtpy.QtWidgets import QApplication, QSplashScreen

from cellacdc import _run
from cellacdc.shared.dialogs import warning_boxes
from cellacdc.shared.widgets import message_box as widgets_message_box

# The copy would go to the temporary profile anyway: skip writing 20 MB
cellacdc._copy_qrc_resources_file = lambda *args, **kwargs: True

record = {'warning_shown': False, 'box_visible': False}
showWarning = warning_boxes.warnRestartAcdcIconsUpdated
polls = []


def checkPrompt():
    polls.append(None)
    widgets = QApplication.topLevelWidgets()
    boxes = [
        w for w in widgets
        if isinstance(w, widgets_message_box.myMessageBox) and w.isVisible()
    ]
    if not boxes and len(polls) < 500:
        return
    timer.stop()
    record['box_visible'] = bool(boxes)
    record['splash_visible'] = any(
        isinstance(w, QSplashScreen) and w.isVisible() for w in widgets
    )
    if not boxes:
        print('RECORD ' + json.dumps(record), flush=True)
        os._exit(3)
    record['box_title'] = boxes[0].windowTitle()
    boxes[0].buttons[0].click()


def warnRestartAcdcIconsUpdated(*args, **kwargs):
    record['warning_shown'] = True
    timer.start(10)
    return showWarning(*args, **kwargs)


warning_boxes.warnRestartAcdcIconsUpdated = warnRestartAcdcIconsUpdated
timer = QTimer()
timer.timeout.connect(checkPrompt)
try:
    _run._setup_app(splashscreen=True)
except SystemExit as err:
    record['system_exit'] = repr(err.code)
    print('RECORD ' + json.dumps(record), flush=True)
    raise
record['returned'] = True
print('RECORD ' + json.dumps(record), flush=True)
sys.exit(2)
'''


def _child_env(home):
    env = dict(os.environ)
    env.update(
        HOME=str(home),
        USERPROFILE=str(home),
        LOCALAPPDATA=str(home / 'AppData' / 'Local'),
        APPDATA=str(home / 'AppData' / 'Roaming'),
        XDG_DATA_HOME=str(home / '.local' / 'share'),
        XDG_CONFIG_HOME=str(home / '.config'),
        XDG_CACHE_HOME=str(home / '.cache'),
        QT_QPA_PLATFORM='offscreen',
        QT_API=qtpy.API,
        PYTHONIOENCODING='utf-8',
        # No __pycache__ files in the checkout
        PYTHONDONTWRITEBYTECODE='1',
    )
    env['PYTHONPATH'] = os.pathsep.join(
        [REPO_ROOT] + [p for p in [os.environ.get('PYTHONPATH')] if p]
    )
    return env


@pytest.mark.slow  # starts a fresh interpreter
def test_restart_prompt_after_icon_update_is_not_under_the_splash_screen(
        tmp_path
    ):
    home = tmp_path / 'home'
    profile = home / 'acdc-appdata'
    for folder in (profile, home / 'AppData' / 'Local',
                   home / 'AppData' / 'Roaming'):
        folder.mkdir(parents=True)
    # Outdated runtime copy of the icons in the user profile: cellacdc
    # imports it instead of the checkout's copy (which it would create if
    # missing) and `_setup_app` finds that the icons must be updated
    (profile / 'qrc_resources.py').write_text(
        'qt_resource_data = b""\n', encoding='utf-8'
    )
    script = tmp_path / 'setup_app_with_outdated_icons.py'
    script.write_text(textwrap.dedent(CHILD), encoding='utf-8')

    proc = subprocess.Popen(
        [sys.executable, str(script)], cwd=REPO_ROOT, env=_child_env(home),
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, encoding='utf-8',
        errors='replace',
    )
    try:
        stdout, stderr = proc.communicate(timeout=120)
    except subprocess.TimeoutExpired:
        proc.kill()
        stdout, stderr = proc.communicate()
        pytest.fail(f'App setup hung:\n{stdout[-3000:]}\n{stderr[-3000:]}')
    output = f'{stdout[-3000:]}\n{stderr[-3000:]}'
    records = [
        json.loads(line[len('RECORD '):]) for line in stdout.splitlines()
        if line.startswith('RECORD ')
    ]
    assert records, output
    record = records[-1]

    assert record['warning_shown'], output
    assert record['box_visible'], output
    assert record['box_title'] == 'GUI icons updated', output
    assert not record['splash_visible'], (
        'The restart prompt opened under the splash screen'
    )
    # `exit()` after OK
    assert record.get('system_exit') == 'None', output
    assert proc.returncode == 0, output
