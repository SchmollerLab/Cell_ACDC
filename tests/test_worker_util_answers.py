"""The workers of the utilities (`BaseWorkerUtil`, `utils/base.py`) ask
the GUI with `mutex.lock()`, `<question signal>.emit(...)`,
`waitCond.wait(mutex)` and the GUI's slot answers with `waitCond.wakeAll()`,
possibly before the worker waits (`AnswerWaitCondition`)."""
import threading

import pytest
from qtpy.QtWidgets import QApplication

from cellacdc.utils import base as utils_base

pytestmark = pytest.mark.core


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def _ask(worker, answerBeforeWait=False):
    """Ask as the workers do, in a thread. Returns (thread, asked, done)."""
    asked, done = threading.Event(), threading.Event()

    def run():
        worker.mutex.lock()
        asked.set()
        if answerBeforeWait:
            # The slot ran between the emit and the wait
            worker.waitCond.wakeAll()
        worker.waitCond.wait(worker.mutex)
        worker.mutex.unlock()
        done.set()

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, asked, done


def _release(worker, thread):
    """Answer until the asking thread ends (cleanup of a failed test)."""
    for _ in range(100):
        if not thread.is_alive():
            return
        worker.waitCond.wakeAll()
        thread.join(0.05)


def test_answer_before_the_wait_is_not_lost(app):
    worker = utils_base.BaseWorkerUtil(None)
    thread, asked, done = _ask(worker, answerBeforeWait=True)
    try:
        assert done.wait(5)
    finally:
        _release(worker, thread)


def test_answer_before_the_question_is_ignored(app):
    worker = utils_base.BaseWorkerUtil(None)
    # Answer nobody asked for (e.g. sent twice by a slot)
    worker.waitCond.wakeAll()
    thread, asked, done = _ask(worker)
    try:
        assert asked.wait(5)
        assert not done.wait(3 * worker.waitCond.POLL_MS / 1000)
        worker.waitCond.wakeAll()
        assert done.wait(5)
    finally:
        _release(worker, thread)
