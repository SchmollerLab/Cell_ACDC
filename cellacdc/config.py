import argparse
import configparser
import pprint
import os
import json

from typing import get_type_hints 

import re

from . import printl, debug_true_filepath
from ._entry_points import parses_own_args

class ConfigParser(configparser.ConfigParser):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.optionxform = str
    
    def __repr__(self) -> str:
        string = pprint.pformat(
            {section: dict(self[section]) for section in self.sections()}
        )
        return string

from . import GUI_INSTALLED

if GUI_INSTALLED:
    from qtpy.QtCore import QObject, Signal, qInstallMessageHandler

    class QtWarningHandler(QObject):
        sigGeometryWarning = Signal(object)

        def _resizeWarningHandler(self, msg_type, msg_log_context, msg_string):
            if msg_string.find('Unable to set geometry') != -1:
                try:
                    self.sigGeometryWarning.emit(msg_string)
                except Exception as e:
                    pass
            elif msg_string:
                print(msg_string)

    warningHandler = QtWarningHandler()
    qInstallMessageHandler(warningHandler._resizeWarningHandler)

help_text = (
    'Welcome to Cell-ACDC!\n\n'
    'You can run Cell-ACDC both as a GUI or in the command line.\n'
    'To run the GUI type `acdc`. To run the command line type `acdc -p <path_to_params_file>`.\n'
    'The `<path_to_params_file>` must be a workflow INI file.\n'
    'If you do not have one, use the GUI to set up the parameters.\n'
    'For headless data conversion run `acdc-data -h`.\n\n'
    'Enjoy!'
)
from .model_environments import (
    MAIN_ENV, SEGMENTATION_MODEL_ENVS, TRACKER_ENVS
)

# Entry points with their own parser (e.g. `acdc-data`, `acdc-setup-models`)
# skip the `acdc` argv parse entirely (see `_entry_points.parses_own_args`)
_OWN_PARSER = parses_own_args()

# Model folders (`models/<name>/acdcSegment.py`) offered by `acdc --<name>`
# and `acdc-setup-models <name>`. The models of the main environment
# (`SEGMENTATION_MODEL_ENVS`) have nothing to set up
_models_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')
segm_model_names = sorted(
    name for name in os.listdir(_models_path)
    if not name.startswith('_')
    and os.path.exists(os.path.join(_models_path, name, 'acdcSegment.py'))
    and SEGMENTATION_MODEL_ENVS.get(name) != MAIN_ENV
)

def _plugin_names(folder, filename_template):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), folder)
    return sorted(
        name for name in os.listdir(path)
        if not name.startswith('_') and os.path.exists(
            os.path.join(path, name, filename_template.format(name=name))
        )
    )

# Promptable models (`promptable_models/<name>/acdcPromptSegment.py`) and
# trackers (`trackers/<name>/<name>_tracker.py`) offered by `acdc --<name>`
# and `acdc-setup-models <name>`: a name of a segmentation model, promptable
# model or tracker sets up the environment of that name (they share it), and
# a tracker the environment where it runs (`TRACKER_ENVS`). The trackers of
# the main environment have nothing to set up
promptable_model_names = _plugin_names(
    'promptable_models', 'acdcPromptSegment.py'
)
tracker_env_names = {
    name: TRACKER_ENVS.get(name, name)
    for name in _plugin_names('trackers', '{name}_tracker.py')
    if TRACKER_ENVS.get(name, name) != MAIN_ENV
}

try:
    ap = argparse.ArgumentParser(
        prog='acdc', description=help_text,
        formatter_class=argparse.RawTextHelpFormatter,
        # cellacdc parses sys.argv on import: an abbreviation could match
        # (or be ambiguous with) an option of the importing program
        allow_abbrev=False,
        add_help=not _OWN_PARSER,
    )
    
    ap.add_argument(
        '-p', '--params',
        default='',
        type=str,
        metavar='PATH_TO_PARAMS',
        help=('Path of the ".ini" workflow file')
    )
    
    ap.add_argument(
        '-v', '--version', action='store_true',
        help=(
            'Get information about Cell-ACDC version and environment'
        )
    )
    
    ap.add_argument(
        '--reset', action='store_true',
        help=(
            'Reset Cell-ACDC settings'
        )
    )
    
    ap.add_argument(
        '-info', '--info', action='store_true',
        help=(
            'Get information about Cell-ACDC version and environment'
        )
    )
    
    ap.add_argument(
        '-y', '--yes', action='store_true',
        help=(
            'Sets confirmation values to "yes" automatically. Users will '
            'not be prompted for confirmation when installing Cell-ACDC for the first time.'
        )
    )
    
    ap.add_argument(
        '-d', '--debug', action='store_true',
        help=(
            'Used for debugging. Test code with'
            '"from cellacdc.config import parser_args, debug = parser_args["debug"]", '
            'if debug: <debug code here>'
        )
    )

    ap.add_argument(
        '--install_details',
        default='',
        type=str,
        metavar='PATH_TO_INSTALL_DETAILS',
        help=('Path of the "install_details.json" file')
    )
    
    # Old flags: they set up the model environments and download the weights
    ap.add_argument(
        '--cpModelsDownload',
        action='store_true',
        help=(
            'Set up the cellpose_v3 environment and download its model '
            'weights'
        ),
    )

    ap.add_argument(
        '--cpv4ModelsDownload',
        action='store_true',
        help=(
            'Set up the cellpose_v4 environment and download its model '
            'weights'
        ),
    )

    ap.add_argument(
        '--YeaZModelsDownload',
        action='store_true',
        help=('Set up the YeaZ_v2 environment and download its model weights'),
    )

    ap.add_argument(
        '--DeepSeaModelsDownload',
        action='store_true',
        help=('Set up the DeepSea environment and download its model weights'),
    )

    ap.add_argument(
        '--StarDistModelsDownload',
        action='store_true',
        help=('Set up the StarDist environment and download its model weights'),
    )

    ap.add_argument(
        '--TrackastraModelsDownload',
        action='store_true',
        help=(
            'Set up the Trackastra environment (its pretrained models are '
            'downloaded when first used)'
        ),
    )

    _setup_groups = (
        (
            'segmentation models',
            'Set up the isolated environment of each given model first\n'
            '(as `acdc-setup-models <model>`; with -y the detected defaults '
            'are used).\nExample: `acdc -y --cellpose_v3 --StarDist`\n'
            'Automatic thresholding and skip_segmentation run in the '
            'Cell-ACDC environment and need no setup.',
            {name: name for name in segm_model_names},
        ),
        (
            'promptable models',
            'Set up the isolated environment of each given promptable model '
            'first.\nPromptable models named like a segmentation model share '
            'its environment\n(e.g. --sam2 above).',
            {name: name for name in promptable_model_names},
        ),
        (
            'trackers',
            'Set up the isolated environment of each given tracker first.\n'
            'Trackers named like a segmentation model share its environment '
            '(e.g. --BABY above).\nThe Cell-ACDC trackers and YeaZ run in the '
            'Cell-ACDC environment and need no setup.',
            tracker_env_names,
        ),
    )
    _flags = set()
    for _title, _description, _envs in _setup_groups:
        _group = ap.add_argument_group(_title, _description)
        for _name, _env in _envs.items():
            if _name in _flags:
                continue
            _flags.add(_name)
            _group.add_argument(
                f'--{_name}', action='append_const', const=_env,
                dest='setup_models', default=[],
            )

    # Add dummy argument for stupid Jupyter
    # ap.add_argument('-f')

    parser_args, unknown = ap.parse_known_args([] if _OWN_PARSER else None)
    parser_args = vars(parser_args)
    if os.path.exists(debug_true_filepath):
        parser_args['debug'] = True
    
    install_details = parser_args.get('install_details')
    if install_details and install_details != '':
        try:
            with open(parser_args['install_details'], 'r') as f:
                install_details = json.load(f)
                for pathlike in ['conda_path', 'clone_path', 'venv_path', 'target_dir',]:
                    if pathlike in install_details:
                        install_details[pathlike] = f'"{os.path.abspath(install_details[pathlike])}"'
                parser_args['install_details'] = install_details
        except Exception as e:
            printl(
                'Error reading install details from file: '
                f'{parser_args["install_details"]}. Error: {e}'
            )
            parser_args['install_details'] = {}
            
                    
except Exception as err:
    print('Importing from notebook, ignoring Cell-ACDC argument parser...')
    parser_args = {}
    unknown = []
    parser_args['debug'] = False

def preprocessing_mapper():
    from cellacdc import preprocess, cellacdc_path, acdc_regex
    from inspect import getmembers, isfunction
    functions = getmembers(preprocess, isfunction)
    preprocess_py_path = os.path.join(cellacdc_path, 'preprocess.py')
    with open(preprocess_py_path, 'r') as py_file:
        text = py_file.read()
    valid_functions_names = acdc_regex.get_function_names(text)
    mapper = {}
    for func_name, func in functions:
        if func_name.startswith('_'):
            continue
        
        if func_name == 'dummy_filter' and not parser_args['debug']:
            continue
        
        if func_name not in valid_functions_names:
            continue
        
        method = func_name.title().replace('_', ' ')
        mapper[method] = {
            'function': func, 
            'docstring': func.__doc__, 
            'function_name': func_name
        } 
    return mapper

def preprocessing_init_func_mapper():
    from cellacdc import preprocess, cellacdc_path, acdc_regex
    from inspect import getmembers, isfunction
    functions = getmembers(preprocess, isfunction)
    preprocess_py_path = os.path.join(cellacdc_path, 'preprocess.py')
    with open(preprocess_py_path, 'r') as py_file:
        text = py_file.read()
    valid_functions_names = acdc_regex.get_function_names(text)
    mapper = {}
    for func_name, func in functions:
        if not func_name.startswith('_init_'):
            continue
        
        method = func_name.lstrip('_init_').title().replace('_', ' ')
        mapper[method] = {
            'function': func, 
            'docstring': func.__doc__, 
            'function_name': func_name
        } 
    return mapper

def preprocess_recipe_to_ini_items(preproc_recipe):
    if preproc_recipe is None:
        return {}
    
    ini_items = {}
    for s, step in enumerate(preproc_recipe):
        section = f'preprocess.step{s+1}'
        ini_items[section] = {}
        ini_items[section]['method'] = step['method']
        for option, value in step['kwargs'].items():
            ini_items[section][option] = str(value)
    return ini_items

def preprocess_ini_items_to_recipe(ini_items):
    recipe = {}
    
    for section, section_items in ini_items.items():
        if not section.startswith('preprocess.step'):
            continue
        
        step_n = int(re.findall(r'step(\d+)', section)[0])
        recipe[step_n] = {'method': section_items['method']}
        kwargs = {}
        for option, value_str in section_items.items():
            if option == 'method':
                continue
            
            value = value_str
            if isinstance(value_str, str):
                for _type in (int, float, str):
                    try:
                        value = _type(value_str)
                        break
                    except Exception as e:
                        continue
            
            kwargs[option] = value
            
        recipe[step_n]['kwargs'] = kwargs
    
    recipe = [value for key, value in sorted(recipe.items())]
    
    if not recipe:
        return
    
    return recipe

PREPROCESS_MAPPER = preprocessing_mapper()
PREPROCESS_INIT_MAPPER = preprocessing_init_func_mapper()
if GUI_INSTALLED:
    from qtpy.QtCore import Qt
    STANDARD_MOUSE_BUTTONS = (
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.RightButton,
        Qt.MouseButton.MiddleButton,
        Qt.MouseButton.NoButton,
    )