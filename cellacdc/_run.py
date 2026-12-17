import os
import shutil
import sys
import threading
from importlib import import_module
import traceback
from tqdm import tqdm
from . import config
from cellacdc.myutils import installs, segm_progress, terminal_line
from cellacdc.models import STARDIST_MODELS

def _install_tables(parent_software='Cell-ACDC'):
    from . import try_input_install_package, is_conda_env
    try:
        import tables
        return False
    except Exception as e:
        if parent_software == 'Cell-ACDC':
            issues_url = 'https://github.com/SchmollerLab/Cell_ACDC/issues'
            note_txt = (
                'If the installation fails, you can still use Cell-ACDC, but we '
                'highly recommend you report the issue (see link below) and we '
                'will be very happy to help. Thank you for your patience!'
            )
        else:
            issues_url = 'https://github.com/SchmollerLab/Cell_ACDC/issues'
            note_txt = (
                'If the installation fails, report the issue (see link below) and we '
                'will be very happy to help. Thank you for your patience!'
            )
        while True:
            txt = (
                f'{parent_software} needs to install a library called `tables`.\n\n'
                f'{note_txt}\n\n'
                f'Report issue here: {issues_url}\n'
            )
            print('-'*60)
            print(txt)
            conda_prefix, pip_prefix = installs.get_pip_conda_prefix()
            conda_list, pip_list = installs.get_pip_conda_prefix(list_return=True)

            conda_txt = f'{conda_prefix} pytables'
            pip_text = f'{pip_prefix} --upgrade tables'

            conda_list = conda_list + ['pytables']
            pip_list = pip_list + ['--upgrade', 'tables']
            # if is_conda_env():
            #     command_txt = conda_txt
            #     alt_command_txt = pip_text
            #     cmd_args = [command_txt]
            #     alt_cmd_args1 = conda_list
            #     alt_cmd_args2 = pip_list
            #     pkg_mng = 'conda'
            #     alt_pkg_mng = 'pip'
            #     shell = True
            #     alt_shell = False
            # else:
            alt_command_txt = conda_txt
            command_txt = pip_text
            cmd_args = pip_list
            alt_cmd_args1 = conda_list
            alt_cmd_args2 = [alt_command_txt]
            pkg_mng = 'pip'
            alt_pkg_mng = 'conda'
            shell = False
            alt_shell = True
                
            answer = try_input_install_package('tables', command_txt)
            
            if answer.lower() == 'y' or not answer:
                import subprocess, traceback
                try:
                    subprocess.check_call(cmd_args, shell=shell)
                    break
                except Exception as err:
                    traceback.print_exc()
                    print('-'*100)
                    print(
                        f'[WARNING]: Installation with command `{cmd_args}` '
                        f'failed. Trying with `{alt_cmd_args1}`...'
                    )
                    print('-'*100)
                
                try:
                    subprocess.check_call(alt_cmd_args1, shell=shell)
                    break
                except Exception as err:
                    traceback.print_exc()
                    print('-'*100)
                    print(
                        f'[WARNING]: Installation of `tables` with '
                        f'{pkg_mng} failed. Trying with {alt_pkg_mng}...'
                    )
                    print('-'*100)
                
                # import pdb; pdb.set_trace()
                try:
                    subprocess.check_call(alt_cmd_args2, shell=alt_shell)
                    break
                except Exception as err:
                    import traceback
                    traceback.print_exc()
                    print('*'*60)
                    if parent_software == 'Cell-ACDC':
                        msg_type = '[WARNING]'
                        log_func = print
                    else:
                        msg_type = '[ERROR]'
                        log_func = exit
                    
                    log_func(
                        f'{msg_type}: Installation of `tables` failed. '
                        'Please report the issue here (**including the error '
                        f'message above**): {issues_url}'
                    )
                    print('^'*60)
                    break
            elif answer.lower() == 'n':
                raise e
            else:
                print(
                    f'"{answer}" is not a valid answer. '
                    'Type "y" for "yes", or "n" for "no".'
                )

        return True

def _setup_symlink_app_name_macos():
    """On Mac generate a symlink from the Python path defined in the shebang 
    of the `acdc` binary called Cell-ACDC and modify the shebang to run 
    the acdc binary from the symlink. This will correctly display Cell-ACDC 
    in the menubar instead of Python.
    """    
    from . import is_mac, printl
    if not is_mac:
        return
    
    import subprocess
    acdc_binary_path = os.path.dirname(sys.executable)
    symlink = os.path.join(acdc_binary_path, 'Cell-ACDC')
    if os.path.exists(symlink):
        return
    
    for acdc_exec_name in ('acdc', 'cellacdc'):
        acdc_exec_path = os.path.join(acdc_binary_path, acdc_exec_name)
        try:
            with open(acdc_exec_path, 'r') as bin:
                acdc_exec_text = bin.read()
                shebang = acdc_exec_text.split('\n')[0][2:]
            if not os.path.exists(symlink):
                command = f'ln -s {shebang} {symlink}'
                subprocess.check_call(command, shell=True)
            acdc_exec_text = acdc_exec_text.replace(shebang, symlink)
            with open(acdc_exec_path, 'w') as bin:
                bin.write(acdc_exec_text)
        except Exception as err:
            printl(traceback.format_exc())
            print('[WARNING]: Failed at creating Cell-ACDC symlink')

def _setup_gui_libraries(caller_name='Cell-ACDC', exit_at_end=True):
    from . import try_input_install_package, is_conda_env
    warn_restart = False
    
    # Force PyQt6 if available
    try:
        from PyQt6 import QtCore
        os.environ["QT_API"] = "pyqt6"
    except Exception as e:
        pass

    try:
        import qtpy
    except ModuleNotFoundError as e:
        conda_prefix, pip_prefix = installs.get_pip_conda_prefix()
        conda_list, pip_list = installs.get_pip_conda_prefix(list_return=True)
        
        command_txt = f'{pip_prefix} --upgrade qtpy'
        
        txt = (
            f'{caller_name} needs to install the package `qtpy`.\n\n'
            f'You can let {caller_name} install it now, or you can abort '
            f'and install it manually with the command `{command_txt}`.'
        )
        print('-'*60)
        print(txt)

        while True:
            from .config import parser_args
            if parser_args['yes']:
                answer = 'y'
            else:
                answer = try_input_install_package('qtpy', command_txt)
            
            if answer.lower() == 'y' or not answer:
                import subprocess
                cmd = pip_list + ['-U', 'qtpy']
                subprocess.check_call(cmd)
                break
            elif answer.lower() == 'n':
                raise e
            else:
                print(
                    f'"{answer}" is not a valid answer. '
                    'Type "y" for "yes", or "n" for "no".'
                )
    except ImportError as e:
        # Ignore that qtpy is installed but there is no PyQt bindings --> this 
        # is handled in the next block
        pass
    
    from . import is_mac_arm64
    default_qt = 'PyQt5' if is_mac_arm64 else 'PyQt6'
    
    try: # no need to handle no_cli, acdc is run with -y flag
        from qtpy.QtCore import Qt
    except Exception as e:
        traceback.print_exc()
        txt = (
            f'{caller_name} needs to install a GUI library (default library is '
            f'`{default_qt}`).\n\n'
            'You can install it now or you can close (press "n") and install\n'
            'a compatible GUI library with one of '
            'the following commands:\n\n'
            f'    * {pip_prefix} PyQt6==6.6.0 PyQt6-Qt6==6.6.0\n'
            f'    * {pip_prefix} PyQt5 (or `conda install pyqt`)\n'
            f'    * {pip_prefix} PySide2\n'
            f'    * {pip_prefix} PySide6\n\n'
            f'Note: If `{default_qt}` installation fails, you could try installing any '
            'of the other libraries.\n'
        )
        print('-'*60)
        print(txt)
        pip_command = f'{pip_prefix} -U PyQt6==6.6.0 PyQt6-Qt6==6.6.0'
        if is_mac_arm64:
            commnad_txt = f'{conda_prefix} pyqt'
            pkg_name = 'pyqt'
        else:
            commnad_txt = pip_command
            pkg_name = 'PyQt6'
        while True:
            from .config import parser_args
            if parser_args['yes']:
                answer = 'y'
            else:
                answer = try_input_install_package(pkg_name, commnad_txt)
            if answer.lower() == 'y' or not answer:
                import subprocess
                if is_mac_arm64 and is_conda_env():
                    subprocess.check_call(
                        [f'{conda_prefix} pyqt'], shell=True
                    )
                else:
                    pip_args = pip_list + ['-U', 'PyQt6==6.6.0', 'PyQt6-Qt6==6.6.0']
                    subprocess.check_call(pip_args)
                warn_restart = True
                break
            elif answer.lower() == 'n':
                raise e
            else:
                print(
                    f'"{answer}" is not a valid answer. '
                    'Type "y" for "yes", or "n" for "no".'
                )
    
    try:
        import pyqtgraph
        version = pyqtgraph.__version__.split('.')
        pg_major, pg_minor, pg_patch = [
            int(val) for val in version if val.isnumeric()
        ]
        # if pg_major < 1:
        #     raise ModuleNotFoundError('pyqtgraph must be upgraded')
        if pg_minor < 13:
            raise ModuleNotFoundError('pyqtgraph must be upgraded')
        if pg_minor == 13 and pg_patch < 7:
            raise ModuleNotFoundError('pyqtgraph must be upgraded')
    except ModuleNotFoundError:
        import subprocess
        subprocess.check_call(
            [sys.executable, '-m', 'pip', 'install', '-U', 'pyqtgraph']
        )
        warn_restart = True
    
    try:
        import seaborn
    except ModuleNotFoundError:
        import subprocess
        subprocess.check_call(
            [sys.executable, '-m', 'pip', 'install', '-U', 'seaborn']
        )
        warn_restart = True
    
    if not warn_restart:
        return warn_restart
    
    if not exit_at_end:
        return warn_restart
    
    _exit_on_setup(caller_name=caller_name)
    
    return warn_restart

def _exit_on_setup(caller_name='Cell-ACDC'):
    print('*'*60)
    note_text = (
        f'[NOTE]: {caller_name} had to install the required libraries. '
    )
    note_text = (
        f'{note_text}'
        'Please, re-start the software. Thank you for your patience! '
    )
    
    from .config import parser_args
    if parser_args['yes']:
        print(note_text)
    else:
        note_text = (
            f'{note_text}'
            '(Press any key to exit). '
        )
        input(note_text)
        
    exit()
    
# Old `acdc --<name>ModelsDownload` flags: the model environments they set up
# (their weights are downloaded too). `--cpModelsDownload` is the Windows
# installer's "Cellpose v3" choice, so it sets up only cellpose_v3
# (`--cpv4ModelsDownload` sets up cellpose_v4).
_MODELS_DOWNLOAD_FLAGS = {
    'cpModelsDownload': ('cellpose_v3',),
    'cpv4ModelsDownload': ('cellpose_v4',),
    'StarDistModelsDownload': ('StarDist',),
    'YeaZModelsDownload': ('YeaZ_v2',),
    'DeepSeaModelsDownload': ('DeepSea',),
}

# Run with the Python of the model environment: defines `names` and
# `download(name)`, which saves the weights where the model reads them
_WEIGHTS_DOWNLOAD_CODE = {
    'cellpose_v3': (
        'from cellpose import models, denoise\n'
        'names = ["cyto", "cyto2", "cyto3", "nuclei", *(\n'
        '    name for name in denoise.MODEL_NAMES\n'
        # cellpose has no files for these
        '    if not name.startswith(("oneclick_per_", "oneclick_seg_", '
        '"oneclick_rec_"))\n'
        ')]\n'
        'def download(name):\n'
        '    models.model_path(name)\n'
        '    if name in ("cyto", "cyto2", "cyto3", "nuclei"):\n'
        '        models.size_model_path(name)\n'
    ),
    # cellpose >= 4.2 has `cache_model_path(name)`, 4.0-4.1 `model_path`
    # (only cpsam); both save to `models.MODEL_DIR`, where `CellposeModel`
    # reads the built-in models. The cpdino models need dinov3, which is not
    # installed (`models.CPDINO` is then missing).
    'cellpose_v4': (
        'from cellpose import models\n'
        'names = [\n'
        '    name for name in models.MODEL_NAMES\n'
        '    if not name.startswith("cpdino") or hasattr(models, "CPDINO")\n'
        ']\n'
        'download = getattr(models, "cache_model_path", None) '
        'or models.model_path\n'
    ),
    'StarDist': (
        'from stardist.models import StarDist2D\n'
        f'names = {STARDIST_MODELS!r}\n'
        'download = StarDist2D.from_pretrained\n'
    ),
}

_DOWNLOAD_EACH_WEIGHT_CODE = (
    'for name in names:\n'
    '    print(f"[INFO]: Downloading {name} model weights...", flush=True)\n'
    '    try:\n'
    '        download(name)\n'
    '    except Exception as err:\n'
    '        print(f"[WARNING]: Failed to download {name} model weights: '
    '{err}", flush=True)\n'
)

def _download_model_weights(model, python_exec):
    from cellacdc.myutils import downloads
    print(f'[INFO]: Downloading {model} model weights...')
    if model == 'YeaZ_v2':
        downloads._download_yeaz_models()
    elif model == 'DeepSea':
        downloads._download_deepsea_models()
    else:
        from cellacdc.service.environment import run_streaming
        code = _WEIGHTS_DOWNLOAD_CODE[model] + _DOWNLOAD_EACH_WEIGHT_CODE
        run_streaming([python_exec, '-c', code], check=True)

def download_model_params():
    """Set up the model environments given as `acdc` flags: one flag per
    model folder (e.g. `--cellpose_v3`) and the old `--<name>ModelsDownload`
    flags, which also download the weights. With `-y` the setup prompts take
    the detected defaults, else they are asked in the terminal. A failed
    model is reported and Cell-ACDC starts anyway.
    """
    from .config import parser_args, unknown
    for arg in unknown:
        # E.g. the removed --AllModelsDownload, or --cellpose (no abbreviations)
        if arg.startswith('--'):
            print(
                f'[WARNING]: Unknown option "{arg}" ignored '
                '(`acdc --help` lists the options).'
            )
    if parser_args['TrackastraModelsDownload']:
        print(
            '[WARNING]: Trackastra cannot be installed in advance yet: '
            'Cell-ACDC installs it the first time you select it.'
        )
    weights_models = [
        model for flag, models in _MODELS_DOWNLOAD_FLAGS.items()
        if parser_args[flag] for model in models
    ]
    models = dict.fromkeys(parser_args['setup_models'] + weights_models)
    if not models:
        return

    from cellacdc.service.environment import get_or_create_model_env
    from cellacdc.service.prompts import AutoHandler, CliHandler
    handler = AutoHandler() if parser_args['yes'] else CliHandler()
    for model in models:
        print(f'Preparing isolated environment for {model}...', flush=True)
        try:
            python_exec = get_or_create_model_env(
                model, auto_install=True, prompt_func=handler.ask,
            )
            if model in weights_models:
                _download_model_weights(model, python_exec)
        except Exception as err:
            traceback.print_exc()
            print(f'[WARNING]: Failed to set up {model}: {err}')
                
def _setup_app(splashscreen=False, icon_path=None, logo_path=None, scheme=None):
    from qtpy import QtCore
    if QtCore.QCoreApplication.instance() is not None:
        return QtCore.QCoreApplication.instance(), None
    
    from qtpy import QtWidgets
    # Handle high resolution displays:
    if hasattr(QtCore.Qt, 'AA_EnableHighDpiScaling'):
        QtWidgets.QApplication.setAttribute(QtCore.Qt.AA_EnableHighDpiScaling, True)
    if hasattr(QtCore.Qt, 'AA_UseHighDpiPixmaps'):
        QtWidgets.QApplication.setAttribute(QtCore.Qt.AA_UseHighDpiPixmaps, True)
    if hasattr(QtCore.Qt, 'AA_PluginApplication'):
        QtWidgets.QApplication.setAttribute(QtCore.Qt.AA_PluginApplication, False)

    from qtpy.QtCore import QLocale
    # Set locale to English (United States) to avoid issues with decimal separator in some countries (e.g. comma instead of dot)
    QLocale.setDefault(QLocale(QLocale.English, QLocale.UnitedStates))
    
    # Check OS dark or light mode
    from qtpy.QtWidgets import QApplication, QStyleFactory
    from qtpy.QtGui import QPalette, QIcon
    from . import settings_csv_path, resources_folderpath, is_linux
    
    app = QApplication(['Cell-ACDC'])
    app.setApplicationName("Cell-ACDC")
    app.setStyle(QStyleFactory.create('Fusion'))
    is_OS_dark_mode = app.palette().color(QPalette.Window).getHsl()[2] < 100
    app.toggle_dark_mode = False
    if is_OS_dark_mode:
        # Switch to dark mode if scheme was never selected by user and OS is 
        # dark mode
        import pandas as pd
        df_settings = pd.read_csv(settings_csv_path, index_col='setting')
        if 'colorScheme' not in df_settings.index:
            app.toggle_dark_mode = True
    
    if icon_path is None:
        icon_path = os.path.join(resources_folderpath, 'icon_v2.ico')
    app.setWindowIcon(QIcon(icon_path))

    if is_linux:
        app.setDesktopFileName("cell-acdc")
    
    if logo_path is None:
        logo_path = os.path.join(resources_folderpath, 'logo_v2.png')
    
    from qtpy import QtWidgets, QtGui

    splashScreen = None
    if splashscreen:
        class SplashScreen(QtWidgets.QSplashScreen):
            def __init__(self, logo_path, icon_path):
                super().__init__()
                pixmap = QtGui.QPixmap(logo_path)
                pixmap = pixmap.scaledToWidth(
                    300, QtCore.Qt.SmoothTransformation
                )
                self.setPixmap(pixmap)
                self.setWindowIcon(QIcon(icon_path))
                self.setWindowFlags(
                    QtCore.Qt.WindowStaysOnTopHint 
                    | QtCore.Qt.SplashScreen 
                    | QtCore.Qt.FramelessWindowHint
                )
            
            def mousePressEvent(self, a0: QtGui.QMouseEvent) -> None:
                pass
            
            def showEvent(self, event):
                self.raise_()
        
        # Launch splashscreen
        splashScreen = SplashScreen(logo_path, icon_path)
        splashScreen.show()  
    
    from ._palettes import getPaletteColorScheme, setToolTipStyleSheet
    from ._palettes import get_color_scheme
    from . import qrc_resources_path
    from . import acdc_qrc_resources
    from . import printl
    
    # Check if there are new icons --> replace qrc_resources.py
    if scheme is None:
        scheme = get_color_scheme()
    if scheme == 'light':
        from . import qrc_resources_light_path as qrc_resources_scheme_path
        qrc_resources_scheme = import_module('cellacdc.qrc_resources_light')
        qrc_resource_data_scheme = qrc_resources_scheme.qt_resource_data
    else:
        from . import qrc_resources_dark_path as qrc_resources_scheme_path
        qrc_resources_scheme = import_module('cellacdc.qrc_resources_dark')
        qrc_resource_data_scheme = qrc_resources_scheme.qt_resource_data
    
    qrc_resource_version_required = 1
    try:
        qrc_resource_version_required = qrc_resources_scheme.version
    except Exception as err:
        pass
    
    current_qrc_resource_version = 1
    try:
        current_qrc_resource_version = acdc_qrc_resources.version
    except Exception as err:
        pass
    
    is_copy_qrc_required = (
        qrc_resource_data_scheme != acdc_qrc_resources.qt_resource_data
        or qrc_resource_version_required != current_qrc_resource_version
    )
    
    if is_copy_qrc_required:
        from . import _copy_qrc_resources_file, qrc_resources_path
        from cellacdc.shared.dialogs import warning_boxes as dialogs_warning_boxes
        _copy_qrc_resources_file(
            qrc_resources_scheme_path, qrc_resources_path
        )
        # The splash screen stays on top of every window: the restart
        # prompt (not on top) would open hidden under it
        if splashScreen is not None:
            splashScreen.close()
        dialogs_warning_boxes.warnRestartAcdcIconsUpdated()
        exit()
            
    from . import load
    scheme = get_color_scheme()
    palette = getPaletteColorScheme(app.palette(), scheme=scheme)
    app.setPalette(palette)     
    # load.rename_qrc_resources_file(scheme)
    # setToolTipStyleSheet(app, scheme=scheme)
    
    return app, splashScreen

class SegmClockLine:
    """The step clock of `run_segm_workflow`.

    The kernel's `sigStep` and `progressBar` signals feed it. On an
    interactive terminal it is the terminal's last line (`terminal_line`),
    redrawn at each step and frame and every second by a thread. The
    record of a finished Position (`position_line`) is there in a pipe too.

    Parameters
    ----------
    kernel : cli.SegmKernel
        The kernel, after `init_args_from_params`.
    image_paths : list of str
        The image file of each Position (`<Position>/Images/<file>`).
    stop_frames : list of int
        The frames of each Position.
    """
    def __init__(self, kernel, image_paths, stop_frames):
        from cellacdc import cli
        keys = segm_progress.step_keys(
            postprocess=kernel.do_postprocess,
            # As `SegmKernel.run`
            track=kernel.do_tracking and kernel.SizeT > 1,
            save=kernel.do_save,
            # A workflow of its own, after all Positions
            measurements=False,
        )
        self.clock = segm_progress.SegmRunClock(keys, stop_frames)
        self.names = [segm_progress.position_name(p) for p in image_paths]
        # The kernel and a model worker's reader thread feed the clock, the
        # redraw thread reads it
        self.lock = threading.Lock()
        self.stopped = threading.Event()
        self.thread = None
        kernel.signals.sigStep = cli.CallbackCliSignal(self.set_step)
        kernel.signals.progressBar = cli.CallbackCliSignal(self.add_frames)
        self.model_bar = kernel.signals.modelBar

    def start(self, stream):
        if not terminal_line.start(stream):
            return
        self.thread = threading.Thread(
            target=self.tick, name='acdc-segm-clock-line', daemon=True
        )
        self.thread.start()

    def tick(self):
        while not self.stopped.wait(1):
            self.draw()

    def set_step(self, key):
        with self.lock:
            self.clock.start_step(key)
        self.draw()

    def add_frames(self, n):
        with self.lock:
            if self.clock.running is None:
                # A model worker's frame relayed after the run's end
                return
            self.clock.add_frames(n)
        self.draw()

    def draw(self):
        if not terminal_line.is_on():
            return
        with self.lock:
            if self.clock.running is None:
                return
            parts = segm_progress.line_parts(
                self.clock, self.names, self.model_bar.count()
            )
        terminal_line.draw(segm_progress.fit(parts, terminal_line.width()))

    def position_line(self, i):
        with self.lock:
            return segm_progress.position_line(self.clock, i, self.names[i])

    def stop(self):
        self.stopped.set()
        if self.thread is not None:
            self.thread.join()
        with self.lock:
            self.clock.end_run()
        terminal_line.stop()

def run_segm_workflow(workflow_params, logger, log_path):
    logger.info('Initializing segmentation and tracking kernel...')
    from cellacdc import cli
    kernel = cli.SegmKernel(logger, log_path, is_cli=True)
    clock_line = None
    try:
        kernel.init_args_from_params(workflow_params, logger.info)
        ch_filepaths = kernel.parse_paths(workflow_params)
        stop_frame_nums = kernel.parse_stop_frame_numbers(workflow_params)
        clock_line = SegmClockLine(kernel, ch_filepaths, stop_frame_nums)
        if ch_filepaths:
            kernel.start_model(ch_filepaths[0])
        clock_line.start(sys.__stderr__)
        # Off with the clock line, which names the Position. No fixed
        # width: a line wider than the terminal wraps, and every line
        # printed under the bar then leaves a copy of it
        pbar = tqdm(total=len(ch_filepaths), disable=terminal_line.is_on())
        for i, (ch_filepath, stop_frame_n) in enumerate(
                zip(ch_filepaths, stop_frame_nums)
            ):
            logger.info(f'\nProcessing "{ch_filepath}"...')
            kernel.run(ch_filepath, stop_frame_n)
            logger.info(clock_line.position_line(i))
            pbar.update()
        pbar.close()
    finally:
        if clock_line is not None:
            clock_line.stop()
        kernel.close()

def run_measurements_workflow(workflow_params, logger, log_path):
    logger.info('Initializing measurements kernel...')
    from cellacdc import cli
    kernel = cli.ComputeMeasurementsKernel(logger, log_path, is_cli=True)
    ch_filepaths = kernel.parse_paths(workflow_params)
    stop_frame_nums = kernel.parse_stop_frame_numbers(workflow_params)
    end_filename_segm = workflow_params['measurements']['end_filename_segm']
    kernel.set_metrics_from_workflow_config_params(
        workflow_params['measurements']
    )
    pbar = tqdm(total=len(ch_filepaths))  # no fixed width, see above
    for ch_filepath, stop_frame_n in zip(ch_filepaths, stop_frame_nums):
        logger.info(f'\nProcessing "{ch_filepath}"...')
        kernel.run(
            img_path=ch_filepath, 
            stop_frame_n=stop_frame_n, 
            end_filename_segm=end_filename_segm,
        )
        pbar.update()
    pbar.close()

def run_workflow_gui_workflow(workflow_dir, logger):
    """Run the workflow saved by the workflow GUI in `workflow_dir` with
    the code of its Run workflow action, without prompts. Errors are logged
    and exit the process with code 1."""
    from cellacdc.workflow_gui.execution import (
        engine as workflow_execution_engine,
        metadata as workflow_execution_metadata,
    )
    logger.info(f'Running the workflow saved in "{workflow_dir}"...')
    try:
        workflow = workflow_execution_engine.Workflow(workflow_dir)
        # The GUI shows them after loading the data and in its validation
        for line in workflow_execution_metadata.report_lines(workflow):
            logger.info(line)
        # The GUI asks before overwriting them
        for path in workflow.existingSaveFiles():
            logger.info(f'[WARNING]: The Save cards overwrite "{path}".')
        execution = workflow_execution_engine.WorkflowExecution(
            workflow, context=workflow_execution_engine.RunContext(
                logger_func=logger.info
            ),
        )
        try:
            if not execution.prepare():
                raise workflow_execution_engine.WorkflowAborted(
                    'Preparing the workflow cards was cancelled.'
                )
            execution.run()
        finally:
            execution.release()
    except Exception as err:
        # Also logs the traceback
        logger.error(f'The workflow run failed: {err}')
        sys.exit(1)

def run_data_structure_workflow(ini_filepath):
    """Run a data structure workflow file (saved by the module "Create data
    structure from microscopy/image file(s)", see
    `acdc_datastruct.workflow`) as the equivalent `acdc-data convert`
    command. `acdc -y` and `acdc -d` add `--yes` and `--debug`. Exits with
    the exit code of `acdc-data` when it is not 0.

    `acdc-data` gets the terminal streams that
    `myutils.app_info.setupLogger` wrapped (it needs their file
    descriptors and TTY state for its standard output, prompts and progress
    bar) and writes its own log file."""
    from cellacdc import data_cli
    from cellacdc.config import parser_args
    extra_args = []
    if parser_args.get('yes'):
        extra_args.append('--yes')
    if parser_args.get('debug'):
        extra_args.append('--debug')
    stdout, stderr = sys.stdout, sys.stderr
    sys.stdout = getattr(stdout, '_stdout', None) or stdout
    sys.stderr = getattr(stderr, '_sys_stderr', None) or stderr
    try:
        exit_code = data_cli.run_workflow_file(ini_filepath, extra_args)
    finally:
        sys.stdout, sys.stderr = stdout, stderr
    if exit_code != 0:
        sys.exit(exit_code)

def run_cli(ini_filepath):
    from cellacdc.myutils import app_info, misc
    logger, logs_path, log_path, log_filename = app_info.setupLogger(
        module='cli', logs_path=None
    )
    
    download_model_params()
    
    logger.info(f'Reading workflow file "{ini_filepath}"...')
    from cellacdc.acdc_datastruct import workflow as datastruct_workflow
    if datastruct_workflow.is_workflow_file(ini_filepath):
        run_data_structure_workflow(ini_filepath)
        return
    
    from cellacdc import load
    from cellacdc.workflow_gui.execution import (
        engine as workflow_execution_engine
    )
    # Before the segmentation parser, which raises on other files
    workflow_gui_dir = workflow_execution_engine.read_ini(ini_filepath)
    if workflow_gui_dir is not None:
        run_workflow_gui_workflow(workflow_gui_dir, logger)
    else:
        workflow_params = load.read_segm_workflow_from_config(ini_filepath)
        workflow_type = workflow_params['workflow']['type']
        
        if workflow_type == 'segmentation and/or tracking':
            run_segm_workflow(workflow_params, logger, log_path)
        
        if 'measurements' in workflow_params.keys():
            logger.info('Loading measurements workflow...')
            meas_workflow_params = load.read_measurements_workflow_from_config(
                ini_filepath
            )
            run_measurements_workflow(meas_workflow_params, logger, log_path)
    
    logger.info('**********************************************')
    logger.info(f'Cell-ACDC command-line closed. {misc.get_salute_string()}')
    logger.info('**********************************************')
    
    
def _setup_numpy(caller_name='Cell-ACDC'):
    from importlib.metadata import requires, PackageNotFoundError
    import json
    import re
    
    from . import try_input_install_package
    
    numpy_versions = []
    

    try:
        reqs = requires("numba") or []
        numpy_versions = [
            req for req in reqs if req.lower().startswith("numpy")
        ]
    except PackageNotFoundError:
        # Numba is optional (not a Cell-ACDC dependency): nothing to align
        return
    except Exception:
        reqs = []
    
    if not numpy_versions:
        print(
            f'[WARNING]: Could not find NumPy version requirements for Numba. '
            'Please, install the latest NumPy version supported by Numba '
            'manually.'
        )
        return
    
    numpy_versions_txt = numpy_versions[0]
    
    max_version = re.findall(r'<=?(\d+\.\d+)', numpy_versions_txt)
    min_version = re.findall(r'>=?(\d+\.\d+)', numpy_versions_txt)
    if max_version:
        max_version = max_version[0]
    else:
        max_version = ''
        
    if min_version:
        min_version = min_version[0]
    else:
        min_version = ''
    
    import numpy
    installed_numpy_version = numpy.__version__
    is_numpy_version_within_range = installs.is_pkg_version_within_range(
        installed_numpy_version,
        min_version=min_version,
        max_version=max_version
    )
    
    if is_numpy_version_within_range:
        return
    
    conda_prefix, pip_prefix = installs.get_pip_conda_prefix()
    conda_list, pip_list = installs.get_pip_conda_prefix(list_return=True)

    command_txt = f'{pip_prefix} --upgrade "{numpy_versions_txt}"'
    
    txt = (
        f'{caller_name} needs to upgrade the package `numpy`.\n\n'
        f'The current version is {installed_numpy_version}, but it needs to be '
        f'between {min_version} and {max_version}.\n\n'
        f'You can let {caller_name} install it now, or you can abort '
        f'and install it manually with the command `{command_txt}`.'
    )
    print('-'*60)
    print(txt)
    
    while True:
        from .config import parser_args
        if parser_args['yes']:
            answer = 'y'
        else:
            answer = try_input_install_package('qtpy', command_txt)
        
        if answer.lower() == 'y' or not answer:
            import subprocess
            cmd = pip_list + ['-U', numpy_versions_txt]
            subprocess.check_call(cmd)
            break
        elif answer.lower() == 'n':
            raise ModuleNotFoundError(f'Numba requires {numpy_versions_txt} ')
        else:
            print(
                f'"{answer}" is not a valid answer. '
                'Type "y" for "yes", or "n" for "no".'
            )