"""Workers of the workflow GUI: run a prepared workflow
(`execution.engine.WorkflowExecution.run`, `WorkflowRunWorker`) and
evaluate a preview (`execution.engine.PreviewSession.evaluate`,
`WorkflowPreviewWorker`) in a QThread."""
from qtpy.QtCore import QObject, Signal
from qtpy.QtWidgets import QApplication


class WorkflowRunWorker(QObject):
    """Run `execution` (prepared on the GUI thread) in the thread this
    worker is moved to.

    Args:
        execution (execution.engine.WorkflowExecution): The prepared run;
            its `progress_func` emits `sigProgress`.
        caches (dict): {images_path: execution.cache.ResultCache} of the
            Positions whose results to cache (`WorkflowExecution.run`).

    Signals:
        sigProgress(int, int): Cards run and total (cards x Positions).
        sigFinished(object): None, or the exception that stopped the run
            (reported by the window, e.g. `WorkflowError`).
    """
    sigProgress = Signal(int, int)
    sigFinished = Signal(object)

    def __init__(self, execution, caches):
        super().__init__()
        self.execution = execution
        self.caches = caches
        execution.progress_func = self.sigProgress.emit

    def run(self):
        error = None
        try:
            self.execution.run(caches=self.caches)
        except Exception as err:
            error = err
        # Handed back to the main thread, where Python destroys it once the
        # window releases it: never destroyed in its own thread (deadlock,
        # see `segmentation_module.main_window.segmWin.startSegmWorker`)
        self.moveToThread(QApplication.instance().thread())
        self.sigFinished.emit(error)


class WorkflowPreviewWorker(QObject):
    """Evaluate `region` of output `port` of `card_id` on `position` with
    `session` (its cards to compute prepared on the GUI thread) in the
    thread this worker is moved to.

    Attributes:
        result (execution.data.WorkflowData): The output holding `region`,
            None if the evaluation failed.
        error (Exception): What stopped the evaluation, else None.

    Signals:
        sigFinished(object): This worker, once done.
    """
    sigFinished = Signal(object)

    def __init__(self, session, position, card_id, port, region):
        super().__init__()
        self.session = session
        self.position = position
        self.card_id = card_id
        self.port = port
        self.region = region
        self.result = self.error = None

    def run(self):
        try:
            self.result, _ = self.session.evaluate(
                self.position, self.card_id, self.port, self.region
            )
        except Exception as err:
            self.error = err
        # As `WorkflowRunWorker.run`
        self.moveToThread(QApplication.instance().thread())
        self.sigFinished.emit(self)
