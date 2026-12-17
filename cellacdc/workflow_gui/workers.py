"""Worker of the workflow GUI: runs a prepared workflow
(`execution.engine.WorkflowExecution.run`) in a QThread."""
from qtpy.QtCore import QObject, Signal
from qtpy.QtWidgets import QApplication


class WorkflowRunWorker(QObject):
    """Run `execution` (prepared on the GUI thread) in the thread this
    worker is moved to.

    Args:
        execution (execution.engine.WorkflowExecution): The prepared run;
            its `progress_func` emits `sigProgress`.

    Signals:
        sigProgress(int, int): Cards run and total (cards x Positions).
        sigFinished(object): None, or the exception that stopped the run
            (reported by the window, e.g. `WorkflowError`).
    """
    sigProgress = Signal(int, int)
    sigFinished = Signal(object)

    def __init__(self, execution):
        super().__init__()
        self.execution = execution
        execution.progress_func = self.sigProgress.emit

    def run(self):
        error = None
        try:
            self.execution.run()
        except Exception as err:
            error = err
        # Handed back to the main thread, where Python destroys it once the
        # window releases it: never destroyed in its own thread (deadlock,
        # see `segmentation_module.main_window.segmWin.startSegmWorker`)
        self.moveToThread(QApplication.instance().thread())
        self.sigFinished.emit(error)
