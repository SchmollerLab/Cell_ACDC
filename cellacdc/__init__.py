# acdc-data: Ctrl+C while the package imports (seconds) exits with 130
from . import _entry_points
_entry_points.exit_on_ctrl_c_during_data_cli_startup()

import filecmp
import os
import shutil
import sys
from importlib.metadata import version

# Old module paths of the package layout refactor (cellacdc.apps,
# cellacdc.widgets, cellacdc.gui_navigation, ...) have no files: an import
# hook serves them for external code, with a DeprecationWarning (_compat.py)
from . import _compat
_compat.install()

# Server mode is selected with the `--server` command-line flag, e.g.
# `python -m cellacdc.service.worker --server ...`. It must be read here, at
# import time, because it decides which (GUI/config) modules are loaded.
SERVER_FLAG = '--server'
RUNNING_AS_SERVER = SERVER_FLAG in getattr(sys, 'argv', [])[1:]

import subprocess

def is_conda_env():
    python_exec_path = sys.exec_prefix
    is_conda_python = (
        python_exec_path.find('conda') != -1
        or python_exec_path.find('mambaforge') != -1
        or python_exec_path.find('miniforge') != -1
    )
    if not is_conda_python:
        return False
    
    stdout = subprocess.DEVNULL
    conda = os.environ.get("CONDA_EXE") or shutil.which("conda")
    try:
        args = [conda, '-V']
        is_conda_present = subprocess.check_call(
            args, shell=True, stdout=stdout) == 0
        return True
    except Exception as err:
        pass
    
    try:
        args = [f'"{conda}" -V']
        is_conda_present = subprocess.check_call(
            args, shell=True, stdout=stdout) == 0
        return True
    except Exception as err:
        return False
    
    return True

def import_torch():
    if is_conda_env():
       return
    
    try:
        import torch
    except ModuleNotFoundError:
        return

try:
    import_torch()
except Exception as err:
    import traceback
    traceback.print_exc()
    print('Failed to import torch.')


import shutil
import importlib
import inspect
import platform
import traceback
import time
from datetime import datetime
from pprint import pprint

from functools import wraps

import pathlib
import numpy as np

from typing import Iterable

KNOWN_EXTENSIONS = (
    '.tif', '.npz', '.npy', '.h5', '.json', '.csv', '.txt'
)
IMAGE_EXTENSIONS = (
    '.tif', '.tiff', '.png', '.jpg', '.jpeg', '.bmp', '.gif',
)
VIDEO_EXTENSIONS = (
    '.mp4', '.avi', '.mov', '.mkv', '.webm', '.flv',
)
ACDC_IMAGE_EXTENSIONS = (
    *IMAGE_EXTENSIONS, '.h5', '.npy', '.npz'
)

def _warn_ask_install_package(
        commands: Iterable[str], note_txt='', caller='SpotMAX'
    ):
    open_str = '='*100
    sep_str = '-'*100
    commands_txt = '\n'.join([f'  {command}' for command in commands])
    text = (
        f'{caller} needs to run the following commands{note_txt}:\n\n'
        f'{commands_txt}\n\n'
    )
    question = (
        'How do you want to proceed?: '
        '1) Run the commands now. '
        'q) Quit, I will run the commands myself (1/q): '
    )
    print(open_str)
    print(text)
    
    message_on_exit = (
        '[WARNING]: Execution aborted. Run the following commands before '
        f'running {caller} again:\n\n{commands_txt}\n'
    )
    msg_on_invalid = (
        '$answer is not a valid answer. '
        'Type "1" to run the commands now or "q" to quit.'
    )
    if RUNNING_AS_SERVER:
        # Model environment processes never ask: the client captures their
        # output, so the question would wait unseen on the console's stdin
        print(open_str)
        sys.exit(message_on_exit)
    try:
        while True:
            answer = input(question)
            if answer == 'q':
                print(open_str)
                sys.exit(message_on_exit)
            elif answer == '1':
                break
            else:
                print(sep_str)
                print(msg_on_invalid.replace('$answer', answer))
                print(sep_str)
    except Exception as err:
        # Asking failed (e.g., no interactive console, where `input` raises
        # EOFError) --> abort instead of installing without consent
        traceback.print_exc()
        print(open_str)
        sys.exit(message_on_exit)

def _run_pip_commands(commands: Iterable[str]):
    import subprocess
    for command in commands:
        try:
            subprocess.check_call([sys.executable, '-m', *command.split()])
        except Exception as err:
            pass
    
try:
    import requests
except Exception as err:
    import traceback
    traceback.print_exc()
    print('We detected a corrupted library, fixing it now...')
    commands = (
        'pip uninstall -y charset-normalizer', 
        'pip install --upgrade charset-normalizer'
    )
    _warn_ask_install_package(
        commands, note_txt=' (fixing charset-normalizer package)',
        caller='Cell-ACDC'
    )
    _run_pip_commands(commands)

try:
    import sympy
except Exception as err:
    import traceback
    traceback.print_exc()
    print('Since Cell-ACDC v1.7.2, the sympy library is required.')
    commands = (
        'pip install --upgrade sympy',
    )
    _warn_ask_install_package(
        commands, 
        note_txt=' (installing sympy)',
        caller='Cell-ACDC'
    )
    _run_pip_commands(commands)
    
try:
    import uvicorn
except Exception as err:
    import traceback
    traceback.print_exc()
    print('Since Cell-ACDC v1.7.2, the uvicorn library is required.')
    commands = (
        'pip install --upgrade uvicorn',
    )
    _warn_ask_install_package(
        commands, 
        note_txt=' (installing uvicorn)',
        caller='Cell-ACDC'
    )
    _run_pip_commands(commands)

try:
    import pydantic
except Exception as err:
    import traceback
    traceback.print_exc()
    print('Since Cell-ACDC v1.7.2, the pydantic library is required.')
    commands = (
        'pip install --upgrade pydantic',
    )
    _warn_ask_install_package(
        commands, 
        note_txt=' (installing pydantic)',
        caller='Cell-ACDC'
    )
    _run_pip_commands(commands)
    
try:
    import fastapi
except Exception as err:
    import traceback
    traceback.print_exc()
    print('Since Cell-ACDC v1.7.2, the fastapi library is required.')
    commands = (
        'pip install --upgrade fastapi',
    )
    _warn_ask_install_package(
        commands, 
        note_txt=' (installing fastapi)',
        caller='Cell-ACDC'
    )
    _run_pip_commands(commands)
    
try:
    version('python-multipart')
except Exception as err:
    import traceback
    traceback.print_exc()
    print('Since Cell-ACDC v1.7.2, the python-multipart library is required.')
    commands = (
        'pip install --upgrade python-multipart',
    )
    _warn_ask_install_package(
        commands, 
        note_txt=' (installing python-multipart)',
        caller='Cell-ACDC'
    )
    _run_pip_commands(commands)

def user_data_dir():
    r"""
    Get OS specific data directory path for Cell-ACDC.

    Typical user data directories are:
        macOS:    ~/Library/Application Support/
        Unix:     ~/.local/share/   # or in $XDG_DATA_HOME, if defined
        Win 10:   C:\Users\<username>\AppData\Local\
    For Unix, we follow the XDG spec and support $XDG_DATA_HOME if defined.
    :return: full path to the user-specific data dir
    """
    # get os specific path
    if sys.platform.startswith("win"):
        os_path = os.getenv("LOCALAPPDATA")
    elif sys.platform.startswith("darwin"):
        os_path = "~/Library/Application Support"
    else:
        # linux
        os_path = os.getenv("XDG_DATA_HOME", "~/.local/share")

    os_path = os.path.expanduser(os_path)
    return os.path.join(os_path, 'Cell_ACDC')

cellacdc_path = os.path.dirname(os.path.abspath(__file__))
debug_true_filepath = os.path.join(cellacdc_path, '.debug_true')
qrc_resources_path = os.path.join(cellacdc_path, 'qrc_resources.py')
qrc_resources_light_path = os.path.join(cellacdc_path, 'qrc_resources_light.py')
qrc_resources_dark_path = os.path.join(cellacdc_path, 'qrc_resources_dark.py')
old_temp_path = os.path.join(cellacdc_path, 'temp')
tooltips_rst_filepath = os.path.join(
    cellacdc_path, "docs", "source", "tooltips.rst"
)

user_data_folderpath = user_data_dir()
user_profile_path_txt = os.path.join(
    user_data_folderpath, 'acdc_user_profile_location.txt'
)
user_home_path = str(pathlib.Path.home())
user_profile_path = os.path.join(user_home_path, 'acdc-appdata')
if os.path.exists(user_profile_path_txt):
    try:
        with open(user_profile_path_txt, 'r') as txt:
            user_profile_path = fr'{txt.read()}'
    except Exception as e:
        pass

qrc_resources_user_path = os.path.join(user_profile_path, 'qrc_resources.py')

try:
    os.makedirs(user_profile_path, exist_ok=True)
except Exception as e:
    print(
        f'[WARNING]: User profile path was not found "{user_profile_path}". '
        f'Resetting back to default path "{user_home_path}".'
    )
    user_profile_path = user_home_path

# print(f'User profile path: "{user_profile_path}"')

import site
sitepackages = site.getsitepackages()
site_packages = [p for p in sitepackages if p.endswith('-packages')][0]

cellacdc_path = os.path.dirname(os.path.abspath(__file__))
cellacdc_installation_path = os.path.dirname(cellacdc_path)

if cellacdc_installation_path != site_packages:
    IS_CLONED = True
    settings_folderpath = os.path.join(cellacdc_installation_path, '.acdc-settings')
else:
    IS_CLONED = False
    settings_folderpath = os.path.join(user_profile_path, '.acdc-settings')

fiji_location_filepath = os.path.join(settings_folderpath, 'fiji_location.txt')
bioio_sample_data_folderpath = os.path.join(
    user_profile_path, 'acdc_dataStruct_temp'
)

def copytree(src, dst):
    os.makedirs(dst, exist_ok=True)
    for name in os.listdir(old_temp_path):
        src_filepath = os.path.join(src, name)
        dst_filepath = os.path.join(dst, name)
        if os.path.isdir(src_filepath):
            copytree(src_filepath, dst_filepath)
        elif os.path.isfile(src_filepath):
            shutil.copy2(src_filepath, dst_filepath)

if not os.path.exists(settings_folderpath):
    os.makedirs(settings_folderpath, exist_ok=True)
if os.path.exists(old_temp_path):
    try:
        copytree(old_temp_path, settings_folderpath)
        shutil.rmtree(old_temp_path)
    except Exception as e:
        print('*'*60)
        print(
            '[WARNING]: could not copy settings from previous location. '
            f'Please manually copy the folder "{old_temp_path}" to "{settings_folderpath}"')
        print('^'*60)

import pandas as pd
# Disable pandas 3.0 strict string dtype to maintain backward compatibility
# with code that assigns non-string values to DataFrames
if hasattr(pd.options, 'future') and hasattr(pd.options.future, 'infer_string'):
    pd.options.future.infer_string = False

settings_csv_path = os.path.join(settings_folderpath, 'settings.csv')
if not os.path.exists(settings_csv_path):
    df_settings = pd.DataFrame(
        {'setting': [], 'value': []}).set_index('setting')
    df_settings.to_csv(settings_csv_path)

# Get color scheme
if not os.path.exists(settings_csv_path):
    scheme = 'light'

try:
    df_settings = pd.read_csv(settings_csv_path, index_col='setting')
except Exception as err:
    # Overwrite corrupted setttings file
    df_settings = pd.DataFrame(
        {'setting': [], 'value': []}).set_index('setting')
    df_settings.to_csv(settings_csv_path)
    
if 'colorScheme' not in df_settings.index:
    scheme = 'light'
else:
    scheme = df_settings.at['colorScheme', 'value']

does_qrc_resources_exists = (
    os.path.exists(qrc_resources_path)
    or os.path.exists(qrc_resources_user_path)
)


def _temp_path_for(dst_path):
    # The process ID makes the name unique when several processes write
    # the same destination at the same time
    return f'{dst_path}.{os.getpid()}.tmp'


def _remove_file_if_exists(filepath):
    try:
        os.remove(filepath)
    except FileNotFoundError:
        pass


def _have_same_content(filepath1, filepath2):
    try:
        return filecmp.cmp(filepath1, filepath2, shallow=False)
    except OSError:
        return False


def _move_temp_file_into_place(tmp_path, dst_path, attempts=10):
    """Move `tmp_path` to `dst_path` with `os.replace`.

    `os.replace` is atomic, so a process that reads `dst_path` sees either
    the previous file (or no file) or the complete new file, never a
    partially written one.

    On Windows, `os.replace` raises PermissionError while another process
    has `dst_path` open, for example to import it. If `dst_path` already
    has the content of `tmp_path`, another process has written the same
    file and it is kept. Otherwise the replace is tried again for about
    one second before the error is raised, for example because `dst_path`
    is read-only.

    Also on Windows, a process that opens `dst_path` at the moment it is
    replaced can get a PermissionError. This window is much shorter than
    the time a plain copy takes, and it is not handled here.
    """
    for attempt in range(1, attempts + 1):
        try:
            os.replace(tmp_path, dst_path)
            return
        except PermissionError:
            if _have_same_content(tmp_path, dst_path):
                return
            if attempt == attempts:
                raise
            time.sleep(0.1)


def _copy_file_atomic(src_path, dst_path):
    """Copy `src_path` to `dst_path` through a temporary file in the same
    folder, so that `dst_path` only ever exists complete.
    """
    tmp_path = _temp_path_for(dst_path)
    try:
        shutil.copyfile(src_path, tmp_path)
        _move_temp_file_into_place(tmp_path, dst_path)
    finally:
        _remove_file_if_exists(tmp_path)


def _write_text_file_atomic(dst_path, text):
    """Write `text` to `dst_path` through a temporary file in the same
    folder, so that `dst_path` only ever exists complete.
    """
    tmp_path = _temp_path_for(dst_path)
    try:
        with open(tmp_path, 'w') as file:
            file.write(text)
        _move_temp_file_into_place(tmp_path, dst_path)
    finally:
        _remove_file_if_exists(tmp_path)


def _copy_qrc_resources_file(
        src_qrc_resources_scheme_path: os.PathLike,
        dst_qrc_resources_path: os.PathLike, 
        user_dst_qrc_resources_path: os.PathLike = qrc_resources_user_path
    ):
    try:
        _copy_file_atomic(
            src_qrc_resources_scheme_path, dst_qrc_resources_path
        )
        return True
    except Exception as err:
        # Copy to user folder because copying to cell-acdc location failed 
        # possibly PermissionError --> return False to stop application 
        # and prompt the user to restart Cell-ACDC
        _copy_file_atomic(
            src_qrc_resources_scheme_path, user_dst_qrc_resources_path
        )
        return False

# Set default qrc resources
if not does_qrc_resources_exists:
    if scheme == 'light':
        qrc_resources_scheme_path = qrc_resources_light_path
    else:
        qrc_resources_scheme_path = qrc_resources_dark_path
    # Load default light mode
    has_admin_rights = _copy_qrc_resources_file(
        qrc_resources_scheme_path, qrc_resources_path
    )
    if not has_admin_rights:
        qrc_resources_path = qrc_resources_user_path
elif os.path.exists(qrc_resources_user_path):
    qrc_resources_path = qrc_resources_user_path

# Replace 'from PyQt5' with 'from qtpy' in qrc_resources.py file
try:
    save_qrc = False
    with open(qrc_resources_path, 'r') as qrc_py:
        text = qrc_py.read()
        if text.find('from PyQt5') != -1:
            text = text.replace('from PyQt5', 'from qtpy')
            save_qrc = True
    if save_qrc:
        _write_text_file_atomic(qrc_resources_path, text)
except Exception as err:
    raise err

try:
    # Import qrc_resources explicitly so that "from . import acdc_qrc_resources" imports 
    # the variable defined here. Use importlib in case qrc_resouces.py is in 
    # user folder
    qrc_resouces_spec = importlib.util.spec_from_file_location(
        'qrc_resources', qrc_resources_path
    )
    acdc_qrc_resources = importlib.util.module_from_spec(qrc_resouces_spec)
    qrc_resouces_spec.loader.exec_module(acdc_qrc_resources)
except ModuleNotFoundError as err:
    # Cellacdc in the cli might not have qtpy --> ignore error
    pass

def try_input_install_package(pkg_name, install_command, question=None):
    if question is None:
        question = 'Do you want to install it now ([y]/n)? '
    try:
        answer = input(f'\n{question}')
        return answer
    except Exception as err:
        raise ModuleNotFoundError(
            f'The module "{pkg_name}" is not installed. '
            f'Install it with the command `{install_command}`.'
        )

if not RUNNING_AS_SERVER:
    try:
        # Force PyQt6 if available
        try:
            from PyQt6 import QtCore
            os.environ["QT_API"] = "pyqt6"
        except Exception as e:
            pass
        from qtpy import QtCore
        import pyqtgraph
        import matplotlib
        GUI_INSTALLED = True
    except Exception as e:
        GUI_INSTALLED = False        
else:
    GUI_INSTALLED = False

import pandas as pd

np.random.seed(3548784512)

pd.set_option("display.max_columns", 20)
pd.set_option("display.max_rows", 200)
pd.set_option('display.expand_frame_repr', False)

open_printl_str = '*'*100
close_printl_str = '='*100

def printl(*objects, pretty=False, is_decorator=False, idx=1, **kwargs):
    timestap = datetime.now().strftime('%H:%M:%S')
    currentframe = inspect.currentframe()
    outerframes = inspect.getouterframes(currentframe)
    idx = idx+1 if is_decorator else idx
    callingframe = outerframes[idx].frame
    callingframe_info = inspect.getframeinfo(callingframe)
    filepath = callingframe_info.filename
    fileinfo_str = (
        f'File "{filepath}", line {callingframe_info.lineno} - {timestap}:'
    )
    if pretty:
        print(open_printl_str)
        print(fileinfo_str)
        for o, object in enumerate(objects):
            text = str(object)                
            pprint(text, **kwargs)
        print(close_printl_str)
    else:
        sep = kwargs.get('sep', ', ')
        text = sep.join([str(object) for object in objects])
        text = f'{open_printl_str}\n{fileinfo_str}\n{text}\n{close_printl_str}'
        print(text)

parent_path = os.path.dirname(cellacdc_path)
html_path = os.path.join(cellacdc_path, '_html')
models_path = os.path.join(cellacdc_path, 'models')
promptable_models_path = os.path.join(cellacdc_path, 'promptable_models')
data_path = os.path.join(parent_path, 'data')
resources_folderpath = os.path.join(cellacdc_path, 'resources')
resources_filepath = os.path.join(cellacdc_path, 'resources_light.qrc')
logs_path = os.path.join(user_profile_path, '.acdc-logs')
acdc_fiji_path = os.path.join(user_profile_path, 'acdc-fiji')
acdc_ffmpeg_path = os.path.join(user_profile_path, 'acdc-ffmpeg')
resources_path = os.path.join(cellacdc_path, 'resources_light.qrc')
models_list_file_path = os.path.join(settings_folderpath, 'custom_models_paths.ini')
promptable_models_list_file_path = os.path.join(
    settings_folderpath, 'custom_promptable_models_paths.ini'
)
# Trained promptable models (e.g., ConvPaint) saved from the GUI, one
# sub-folder per model name
saved_promptable_models_path = os.path.join(
    settings_folderpath, 'saved_promptable_models'
)
favourite_func_metrics_csv_path = os.path.join(
    settings_folderpath, 'favourite_func_metrics.csv'
)
shortcut_filepath = os.path.join(settings_folderpath, 'shortcuts.ini')
recentPaths_path = os.path.join(settings_folderpath, 'recentPaths.csv')
recentWorkflowPaths_path = os.path.join(settings_folderpath, 'recentWorkflowsPaths.csv')
export_current_view_gui_recent_paths_csv_path = os.path.join(
    settings_folderpath, 'export_current_view_gui_recent_paths.csv'
)
preproc_recipes_path = os.path.join(settings_folderpath, 'preprocessing_recipes')
combine_channels_recipes_path = os.path.join(settings_folderpath, 'combine_channels')
seg_for_lost_IDs_settings_path = os.path.join(settings_folderpath, 'seg_for_lost_IDs')
segm_recipes_path = os.path.join(settings_folderpath, 'segmentation_recipes')
restruct_files_recipes_path = os.path.join(
    settings_folderpath, 'restructure_files_recipes'
)
user_manual_url = 'https://github.com/SchmollerLab/Cell_ACDC/blob/main/UserManual/Cell-ACDC_User_Manual.pdf'
github_home_url = 'https://github.com/SchmollerLab/Cell_ACDC'
moth_bud_tot_selected_columns_filepath = os.path.join(
    settings_folderpath, 'mother_bud_total_columns_selection.json'
)
saved_measurements_selections_folderpath = os.path.join(
    settings_folderpath, 'saved_measurements_selections'
)
workflow_default_save_folderpath = os.path.join(settings_folderpath, 'acdc_workflows')

# Use to get the acdc_output file name from `segm_filename` as 
# `m = re.sub(segm_re_pattern, '_acdc_output', segm_filename)`
segm_re_pattern = r'_segm(?!.*_segm)'

try:
    from setuptools_scm import get_version
    __version__ = get_version(root='..', relative_to=__file__)
except Exception as e:
    try:
        from ._version import version as __version__
    except ImportError:
        __version__ = "not-installed"

__author__ = 'Francesco Padovani and Benedikt Mairhoermann'

cite_url = 'https://bmcbiol.biomedcentral.com/articles/10.1186/s12915-022-01372-6'
issues_url = 'https://github.com/SchmollerLab/Cell_ACDC/issues'

# Initialize variables that need to be globally accessible


base_cca_dict = {
    'cell_cycle_stage': 'G1',
    'generation_num': 2,
    'relative_ID': -1,
    'relationship': 'mother',
    'emerg_frame_i': -1,
    'division_frame_i': -1,
    'is_history_known': False,
    'corrected_on_frame_i': -1,
    'will_divide': 0,
    'daughter_disappears_before_division': 0,
    'disappears_before_division': 0,
}
cca_df_colnames = list(base_cca_dict.keys())

base_cca_tree_dict = {
    'Cell_ID_tree': -1,
    'generation_num_tree': 1,
    'parent_ID_tree': -1,
    'root_ID_tree': -1,
    'sister_ID_tree': -1
}

lineage_tree_cols = list(base_cca_tree_dict.keys())

# lineage_tree_cols = [
#     # 'Cell_ID_tree',
#     'generation_num_tree',
#     'parent_ID_tree',
#     'root_ID_tree',
#     'sister_ID_tree'
# ]

lineage_tree_cols_std_val = [
    -1,
    -1,
    -1,
    -1,
    -1
]

default_annot_df = {
    'is_cell_dead': False,
    'is_cell_excluded': False,
}

base_acdc_df = {
    **default_annot_df,
    'was_manually_edited': 0
}

base_acdc_df_cols = list(base_acdc_df.keys())

sorted_cols = ['time_seconds', 'time_minutes', 'time_hours']
sorted_cols = [
    *sorted_cols, *cca_df_colnames, *lineage_tree_cols, *base_acdc_df_cols
]

cca_df_colnames_with_tree = [*cca_df_colnames, *lineage_tree_cols]

all_non_metrics_cols = [*base_acdc_df_cols, *cca_df_colnames, *lineage_tree_cols]

is_linux = sys.platform.startswith('linux')
is_mac = sys.platform == 'darwin'
is_win = sys.platform.startswith("win")
is_win64 = (is_win and (os.environ["PROCESSOR_ARCHITECTURE"] == "AMD64"))
is_mac_arm64 = is_mac and platform.machine() == 'arm64'

if is_linux and GUI_INSTALLED:
    from pathlib import Path

    acdc_exec_path = shutil.which("acdc")

    logo_path = os.path.join(resources_folderpath, 'logo_square_v2.png')
    txt = f"""
[Desktop Entry]
Name=Cell-ACDC
Comment=Cell-Analysis of Cell Division Cycle
Exec={acdc_exec_path}
Icon=cell-acdc
Type=Application
Categories=Science;
StartupNotify=true
StartupWMClass=Cell-ACDC
"""
    apps_dir = Path.home() / ".local/share/applications"
    icons_dir = Path.home() / ".local/share/icons"
    desktop_file = apps_dir / "cell-acdc.desktop"

    if not os.path.exists(desktop_file):
        apps_dir.mkdir(parents=True, exist_ok=True)
        icons_dir.mkdir(parents=True, exist_ok=True)
        acdc_icon_dst_path = icons_dir / "cell-acdc.png"

        shutil.copy2(logo_path, str(acdc_icon_dst_path))

        # Write the .desktop file
        desktop_file.write_text(txt)

        # Make the .desktop file executable (equivalent to chmod +x)
        import stat
        mode = os.stat(desktop_file).st_mode
        os.chmod(
            desktop_file, mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
        )

        # 🔄 Refresh the desktop database
        try:
            subprocess.run(
                ["update-desktop-database", str(apps_dir)],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            exit(
                'Cell-ACDC had to update the desktop database. '
                'Please re-start the software, thanks!'
            )
        except FileNotFoundError:
            print("⚠️ 'update-desktop-database' not found. It’s part of the 'desktop-file-utils' package.")
        except subprocess.CalledProcessError as e:
            print(f"⚠️ Error updating desktop database:\n{e.stderr.decode()}")

yeaz_weights_filenames = [
    'unet_weights_batchsize_25_Nepochs_100_SJR0_10.hdf5',
    'weights_budding_BF_multilab_0_1.hdf5'
]

yeaz_v2_weights_filenames = [
    'weights_budding_BF_multilab_0_1',
    'weights_budding_PhC_multilab_0_1',
    'weights_fission_multilab_0_2'
]

segment_anything_weights_filenames = [
    'sam_vit_h_4b8939.pth',
    'sam_vit_l_0b3195.pth',
    'sam_vit_b_01ec64.pth'
]

sam2_weights_filenames = [
    'sam2.1_hiera_large.pt',
    'sam2.1_hiera_base_plus.pt',
    'sam2.1_hiera_small.pt',
    'sam2.1_hiera_tiny.pt'
]

deepsea_weights_filenames = [
    'segmentation.pth', 
    'tracker.pth'
]

yeastmate_weights_filenames = [
    'yeastmate_advanced.yaml',
    'yeastmate_weights.pth',
    'yeastmate.yaml'
]

tapir_weights_filenames = [
    'tapir_checkpoint.npy'
]

graphLayoutBkgrColor = (235, 235, 235)
darkBkgrColor = [255-v for v in graphLayoutBkgrColor]

def _critical_exception_gui(self, func_name):
    from . import html_utils
    from cellacdc.shared.widgets import message_box as widgets_message_box
    result = None
    traceback_str = traceback.format_exc()
    
    if hasattr(self, 'is_error_state') and self.is_error_state:
        printl(traceback_str)
        return
    
    if hasattr(self, 'logger'):
        self.logger.error(traceback_str)
    else:
        printl(traceback_str)
    
    try:
        self.cleanUpOnError()
    except Exception as e:
        pass
    
    msg = widgets_message_box.myMessageBox(wrapText=False, showCentered=False)
    if hasattr(self, 'logs_path'):
        msg.addShowInFileManagerButton(
            self.logs_path, txt='Show log file...'
        )
    if not hasattr(self, 'log_path'):
        log_path = 'NULL'
    else:
        log_path = self.log_path
    
    self.is_error_state = True
    msg.setDetailedText(traceback_str, visible=True)
    href = f'<a href="{issues_url}">GitHub page</a>'
    err_msg = html_utils.paragraph(f"""
        Error in function <code>{func_name}</code>.<br><br>
        More details below or in the terminal/console.<br><br>
        You can <b>report</b> this error by opening an issue
        on our {href}.<br><br>
        Please <b>send the log file</b> when reporting the error, thanks!<br><br>
        <b>Please restart Cell-ACDC, we apologise for any inconvenience.</b><br><br>
        NOTE: the <b>log file</b> with the <b>error details</b> can be found 
        here:
    """)

    msg.critical(self, 'Critical error', err_msg, commands=(log_path,))
    
def exception_handler_cli(func):
    @wraps(func)
    def inner_function(self, *args, **kwargs):
        try:
            if func.__code__.co_argcount==1 and func.__defaults__ is None:
                result = func(self)
            elif func.__code__.co_argcount>1 and func.__defaults__ is None:
                result = func(self, *args)
            else:
                result = func(self, *args, **kwargs)
        except Exception as err:
            result = None
            if self.is_cli:
                self.quit(error=err)
            else:
                raise err
        return result
    return inner_function

def exec_time(func):
    @wraps(func)
    def inner_function(self, *args, **kwargs):
        t0 = time.perf_counter()
        if func.__code__.co_argcount==1 and func.__defaults__ is None:
            result = func(self)
        elif func.__code__.co_argcount>1 and func.__defaults__ is None:
            result = func(self, *args)
        else:
            result = func(self, *args, **kwargs)
        t1 = time.perf_counter()
        s = f'{func.__name__} execution time = {(t1-t0)*1000:.3f} ms'
        printl(s, is_decorator=True)
        return result
    return inner_function

def _exception_handler_clean_progress(self):
    try:
        if self.progressWin is not None:
            self.progressWin.workerFinished = True
            self.progressWin.close()
    except AttributeError:
        pass

def exception_handler(func):
    """Decorator to handle class methods exceptions and show a critical error message."""
    @wraps(func)
    def inner_function(self, *args, **kwargs):
        try:
            result = func(self, *args, **kwargs)
        except TypeError as e:
            # Only handle the specific Qt slot error
            msg = str(e)
            if (
                "takes 1 positional argument but 2 were given" in msg
                and len(args) > 0
            ):
                try:
                    # Remove only the last argument (assumed to be from Qt)
                    filtered_args = args[:-1]
                    result = func(self, *filtered_args, **kwargs)
                except Exception:
                    _exception_handler_clean_progress(self)
                    result = _critical_exception_gui(self, func.__name__)
            else:
                _exception_handler_clean_progress(self)
                result = _critical_exception_gui(self, func.__name__)
        except Exception:
            _exception_handler_clean_progress(self)
            result = _critical_exception_gui(self, func.__name__)
        return result
    return inner_function

def disableWindow(func):
    @wraps(func)
    def inner_function(self, *args, **kwargs):
        self.setDisabled(True)
        try:
            try:
                result = func(self, *args, **kwargs)
            except TypeError as e:
                msg = str(e)
                if (
                    "takes 1 positional argument but 2 were given" in msg
                    and len(args) > 0
                ):
                    filtered_args = args[:-1]
                    result = func(self, *filtered_args, **kwargs)
                else:
                    raise e
            return result
        except Exception as err:
            raise err
        finally:
            self.setDisabled(False)
            self.activateWindow()
    return inner_function

def ignore_exception(func):
    @wraps(func)
    def inner_function(self, *args, **kwargs):
        try:
            if func.__code__.co_argcount==1 and func.__defaults__ is None:
                result = func(self)
            elif func.__code__.co_argcount>1 and func.__defaults__ is None:
                result = func(self, *args)
            else:
                result = func(self, *args, **kwargs)
        except Exception as e:
            pass
        return result
    return inner_function

error_below = f"\n{'*'*50} ERROR {'*'*50}\n"
error_close = f"\n{'^'*(len(error_below)-1)}"

error_up_str = '^'*100
error_up_str = f'\n{error_up_str}'
error_down_str = '^'*100
error_down_str = f'\n{error_down_str}'

binary_file_extensions = (
    ".png", ".pdf"
)

default_index_cols = (
    'experiment_folderpath', 
    'experiment_foldername', 
    'Position_n', 
    'frame_i', 
    'Cell_ID'
)

single_pos_index_cols = (
    'experiment_folderpath', 
    'Position_n'
)

precompiled_import_success = False
try:
    from cellacdc.precompiled.precompiled_functions import (
        find_all_objects_2D,
        find_all_objects_3D,
        calc_IoA_matrix_2D,
        calc_IoA_matrix_3D,
        most_common_projection_3D,
    )
    precompiled_import_success = True
except Exception:
    pass

valid_image_data_ends = (
    '_aligned.npz', 
    '_aligned.h5', 
    '.h5', 
    '.tif', 
    '.npz',
    '_symlink.ini'
)

if GUI_INSTALLED:
    try:
        from cellacdc.volume_renderer.canvas import VolumeRendererWindow
    except ModuleNotFoundError as err:
        # Optional dependencies (vispy) may be missing, cellacdc modules
        # may not
        if (err.name or '').split('.')[0] == 'cellacdc':
            raise