"""Re-structuring of loose TIFF files into the Cell-ACDC Position
structure: run (started from the launcher) shows the setup dialog and
runs the Qt-free core of cellacdc.acdc_datastruct.restructure (re-exported
here) in a worker thread; the core reads Positions, channels, frames and
z-slices from the file names or the file dimensions as set in the setup
dialog and writes the Images folders.
"""
from typing import TYPE_CHECKING

from qtpy.QtCore import QThread

from cellacdc.shared.workers import base as workers_base
from .dialogs import setup as data_structure_dialogs_setup
from cellacdc import exception_handler

# The Qt-free core moved to acdc_datastruct.restructure (re-exported here
# under the same names).
from cellacdc.acdc_datastruct.restructure import (  # noqa: F401
    fail, mode_for, tiff_stem, natural_key, parse_index, parse_channel,
    axis_index, get_layout, normalize_array,
    create_datastruct_from_restruct_tiff_dialogue_options,
)

if TYPE_CHECKING:
    from cellacdc.launcher import main_window as _main

# Unused (#1350 item 25): commented out, delete later
# def _log(mainWin, text):
#     mainWin.log(text)

@exception_handler
def run(mainWin: '_main.mainWin'):
    setupWindow = data_structure_dialogs_setup.ReStructTiffDataStructureSetupDialogue(parent=mainWin)
    setupWindow.exec_()
    if setupWindow.cancel:
        return False

    mainWin._restructure_thread = QThread()
    mainWin._restructure_worker = workers_base.SimpleWorker(
        None, create_datastruct_from_restruct_tiff_dialogue_options,
        func_args=(setupWindow.selectedOptions,),
    )
    mainWin._restructure_worker.set_func_kwargs(
        {'signals': mainWin._restructure_worker.signals}
    )
    mainWin._restructure_worker.moveToThread(mainWin._restructure_thread)
    mainWin._restructure_worker.signals.finished.connect(
        mainWin._restructure_thread.quit
    )
    mainWin._restructure_worker.signals.finished.connect(
        mainWin._restructure_worker.deleteLater
    )
    mainWin._restructure_thread.finished.connect(
        mainWin._restructure_thread.deleteLater
    )

    mainWin._restructure_worker.signals.critical.connect(
        mainWin.workerCritical
    )
    mainWin._restructure_worker.signals.critical.connect(
        mainWin._restructure_thread.quit
    )
    mainWin._restructure_worker.signals.initProgressBar.connect(
        mainWin.workerInitProgressbar
    )
    mainWin._restructure_worker.signals.progressBar.connect(
        mainWin.workerUpdateProgressbar
    )
    mainWin._restructure_worker.signals.progress.connect(
        mainWin.workerProgress
    )
    mainWin._restructure_worker.signals.finished.connect(
        mainWin.workerFinished
    )

    mainWin._restructure_thread.started.connect(mainWin._restructure_worker.run)
    mainWin._restructure_thread.start()

    return True

# Unused (#1350 item 25): commented out, delete later
# def saveTiff(filePath, data, waitCond):
#     image_utils.to_tiff(filePath, data)
#     waitCond.wakeAll()
#     del data