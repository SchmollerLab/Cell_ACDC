"""Hand-over between the GUI thread and the autosave worker
(`gui/workers/loading_saving.py` `AutoSaveWorker`)."""
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from qtpy.QtCore import QMutex, QWaitCondition

from cellacdc.gui.workers.loading_saving import AutoSaveWorker

pytestmark = pytest.mark.gui


def _paused_after(hand_over):
    """Run `hand_over` in the window between `run` finding nothing to do
    and `pause` waiting; return whether `pause` was still waiting."""
    worker = AutoSaveWorker(QMutex(), QWaitCondition(), None)
    hand_over(worker)
    paused = threading.Thread(target=worker.pause, daemon=True)
    paused.start()
    paused.join(timeout=1)
    asleep = paused.is_alive()
    while paused.is_alive():
        worker.mutex.lock()
        worker.waitCond.wakeAll()
        worker.mutex.unlock()
        paused.join(timeout=0.1)
    return asleep


@pytest.mark.parametrize('hand_over', [
    lambda worker: worker.enqueue(SimpleNamespace()),
    lambda worker: worker.stop(),
], ids=['enqueue', 'stop'])
def test_autosave_worker_does_not_miss_a_hand_over(hand_over):
    # Issue #1350 item 17: the wake-up of the hand-over was lost, so
    # autosave stopped silently (the full queue never woke it again) or
    # closing waited forever for the worker
    assert not _paused_after(hand_over)


@pytest.mark.parametrize('case', ['unchanged', 'snapshot', 'frames added'])
def test_autosave_saves_changed_segmentation(tmp_path, case):
    """Frames added to the segmentation data (e.g., visited with "Lock ID
    and annotate single object" past the segmented frames) made the
    comparison raise, and the recovery file was skipped."""
    saved = np.zeros((1 if case == 'snapshot' else 2, 4, 4), np.uint32)
    data = saved.copy()
    if case == 'snapshot':
        data = data[0]  # squeezed by `saveData`
    elif case == 'frames added':
        data = np.concatenate((data, data[:1]))
    worker = AutoSaveWorker(QMutex(), QWaitCondition(), saved)
    recovery_path = tmp_path / 'segm.npz'

    worker._saveSegm(str(recovery_path), data)

    assert recovery_path.exists() is (case == 'frames added')
