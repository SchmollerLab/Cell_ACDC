import os
import subprocess
import sys
import textwrap
from collections import namedtuple

import numpy as np
import pytest

pytestmark = pytest.mark.models


@pytest.mark.slow
@pytest.mark.parametrize("mode, delay", [
    ("success", "run"),
    ("success", "finish"),
    ("error", "run"),
    ("error", "finish"),
    ("orphan", None),
    ("timeout", "first"),
    ("timeout", "last"),
])
def test_segm_worker_threads_are_finished_before_release(mode, delay):
    """Destroying a QThread that is still running aborts the process with
    "QThread: Destroyed while thread is still running". This happened at
    random between two positions of the segmentation module (the worker
    thread had emitted `finished` but had not finished yet) and every time
    after a worker error (the thread was never quit). Run in a subprocess,
    because the abort cannot be caught.

    `delay` keeps the worker thread busy (and needing the GIL) either right
    after emitting `finished` from `SegmWorker.run` ("run") or inside
    `QThreadPrivate::finish` ("finish", when `isRunning` is already False).
    In "orphan" mode the wait loop is exited before the worker finished
    (like when the app quits) and the thread must be kept alive.
    In "timeout" mode the worker finishes but the thread of the "first" or
    "last" position does not stop in time: the thread must be kept alive
    and the run reported as stopped only if positions were skipped.

    `runSegmWorkers` must return how the run ended, so that `main` does not
    report an interrupted or stopped run as finished.

    The workers must be destroyed in the main thread, not in their own
    thread with `deleteLater`: that deadlocked at random (rare CI hang of
    "error-finish") when the main thread held the GIL while waiting for a
    Qt signal-slot mutex held by `~QObject` of the worker, which waited for
    the GIL to call `disconnectNotify` of the Python `SegmWorkerSignals`.
    """
    script = textwrap.dedent("""
        import faulthandler
        import sys
        # Print the stacks of all threads if the run hangs (before the
        # timeout of `subprocess.run` kills it without any information)
        faulthandler.dump_traceback_later(50, exit=True, file=sys.__stderr__)

        import gc
        import os
        import sys
        import threading
        import time
        import traceback
        import weakref

        from qtpy.QtCore import QEventLoop, QObject, QTimer, Qt, Slot
        from qtpy.QtWidgets import QApplication

        import cellacdc
        from cellacdc.segmentation_module import main_window as segm_window
        from qtpy.QtCore import QThread

        app = QApplication([])

        # Do not let an escaped exception pass as a successful test run
        def excepthook(*args):
            traceback.print_exception(*args, file=sys.__stderr__)
            sys.__stderr__.flush()
            os._exit(97)

        sys.excepthook = excepthook
        mode, delay = sys.argv[1], sys.argv[2]

        def process_events(ms):
            loop = QEventLoop()
            QTimer.singleShot(ms, loop.quit)
            loop.exec_()

        errors = []
        def report_error(window, name):
            # Do not store the exception: its traceback would keep the
            # frames (and the threads) of the segmentation loop alive
            error = sys.exc_info()[1]
            errors.append((name, str(error)))
            # Mimic the modal error dialog (nested event loop)
            process_events(50)

        cellacdc._critical_exception_gui = report_error

        release_worker = threading.Event()

        thread_refs = []
        class TestQThread(QThread):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                # Weak reference: a strong one would hide the bug
                thread_refs.append(weakref.ref(self))
                stuck_idx = {'first': 0, 'last': 3}.get(delay)
                if mode == 'timeout' and len(thread_refs)-1 == stuck_idx:
                    # Keep the thread inside `QThreadPrivate::finish`
                    # after the worker finished
                    self.finished.connect(
                        lambda: release_worker.wait(30),
                        Qt.ConnectionType.DirectConnection
                    )
                if delay == 'finish':
                    # Keep the thread inside `QThreadPrivate::finish`
                    # with a slot that needs the GIL
                    self.finished.connect(
                        lambda: time.sleep(0.05),
                        Qt.ConnectionType.DirectConnection
                    )

        segm_window.QThread = TestQThread

        class SlowFinishedSignal:
            def __init__(self, signal):
                self._signal = signal

            def connect(self, *args, **kwargs):
                return self._signal.connect(*args, **kwargs)

            def emit(self, *args):
                self._signal.emit(*args)
                time.sleep(0.03)

        class WorkerSignals:
            def __init__(self, signals):
                self._signals = signals
                self.finished = SlowFinishedSignal(signals.finished)

            def __getattr__(self, name):
                return getattr(self._signals, name)

        processed = []
        destroyed_in_main_thread = []
        class DestroyedWatcher(QObject):
            # A decorated slot of a QObject is a plain Qt connection. PyQt
            # removes the connections of other callables (lambdas, ...)
            # when Python releases the sender, before `destroyed` is emitted
            @Slot()
            def onDestroyed(self):
                destroyed_in_main_thread.append(
                    threading.current_thread() is threading.main_thread()
                )

        destroyed_watcher = DestroyedWatcher()

        def init_kernel(worker, mainWin):
            # The worker must be destroyed in the main thread: destroying
            # it in the worker thread can deadlock on the GIL (see
            # `segmWin.startSegmWorker`)
            worker.destroyed.connect(
                destroyed_watcher.onDestroyed,
                Qt.ConnectionType.DirectConnection
            )
            if delay == 'run':
                worker.signals = WorkerSignals(worker.signals)
            if mode == 'orphan':
                # Exit the wait loop before the worker finished
                QTimer.singleShot(100, lambda: worker.loop.exit())

        def run_kernels(worker):
            if mode == 'orphan':
                release_worker.wait(30)
            if mode == 'error' and worker.img_path == 'pos1':
                raise RuntimeError('simulated segmentation error')
            processed.append(worker.img_path)

        segm_window.SegmWorker.init_kernel = init_kernel
        segm_window.SegmWorker.run_kernels = run_kernels

        win = segm_window.segmWin()
        win.user_ch_file_paths = [f'pos{i}' for i in range(4)]
        win.stopFrames = [1]*4
        if mode == 'timeout':
            win.SEGM_THREAD_STOP_TIMEOUT_MS = 200
        status = win.runSegmWorkers()

        expected_status = {
            'success': 'finished',
            'error': 'error',
            'orphan': 'interrupted',
            'timeout': 'thread_timeout' if delay == 'first' else 'finished',
        }[mode]
        assert status == expected_status, (status, expected_status)

        if mode == 'orphan':
            # The still running thread is kept alive and the loop stopped
            assert processed == [], processed

        if mode in ('orphan', 'timeout'):
            assert len(segm_window.SEGM_ORPHAN_THREADS) == 1
            release_worker.set()
            thread, worker = segm_window.SEGM_ORPHAN_THREADS.pop()
            assert thread.wait(10000)
            del thread, worker

        # Release everything like `segmWin.main` returning
        gc.collect()
        process_events(200)
        gc.collect()

        if mode == 'error':
            assert processed == ['pos0'], processed
            assert errors == [
                ('workerCritical', 'simulated segmentation error')
            ], errors
        elif mode == 'orphan' or (mode == 'timeout' and delay == 'first'):
            # The remaining positions were skipped
            assert processed == ['pos0'], processed
            assert not errors, errors
        else:
            assert processed == ['pos0', 'pos1', 'pos2', 'pos3'], processed
            assert not errors, errors

        assert not segm_window.SEGM_ORPHAN_THREADS, segm_window.SEGM_ORPHAN_THREADS
        alive_threads = [ref() for ref in thread_refs if ref() is not None]
        assert all(thread.isFinished() for thread in alive_threads)
        assert destroyed_in_main_thread == [True]*len(thread_refs), (
            destroyed_in_main_thread
        )
        print('Segmentation worker threads released safely', flush=True)
    """)
    try:
        result = subprocess.run(
            [sys.executable, "-u", "-c", script, mode, str(delay)],
            capture_output=True, text=True, timeout=60,
            env=dict(os.environ, QT_QPA_PLATFORM="offscreen"),
        )
    except subprocess.TimeoutExpired as err:
        pytest.fail(
            'Segmentation worker threads test hung (deadlock?).\n'
            f'{err.stdout}\n{err.stderr}'
        )
    output = result.stdout + result.stderr
    assert "QThread: Destroyed while thread is still running" not in output
    assert result.returncode == 0, output
    assert "Segmentation worker threads released safely" in result.stdout


@pytest.mark.parametrize("status, expected_calls", [
    ("finished", ["processFinished"]),
    ("error", ["processFinished"]),
    ("interrupted", ["close"]),
    # The clocks stop before the warning, not behind it
    ("thread_timeout", ["endRun", "warnSegmWorkerThreadTimeout", "close"]),
])
def test_segm_run_ended_reports_only_completed_runs_as_finished(
        status, expected_calls
    ):
    """An interrupted run (e.g., the app is quitting) or a run stopped
    because a worker thread did not stop must not be reported as
    "Segmentation process finished!".
    """
    pytest.importorskip("qtpy")
    from cellacdc.segmentation_module import main_window as segm_window

    calls = []

    class FakeLogger:
        def info(self, text):
            pass

    class FakeStepsWidget:
        def endRun(self):
            calls.append('endRun')

    class FakeSegmWin:
        logger = FakeLogger()
        stepsWidget = FakeStepsWidget()

        def processFinished(self, total_exec_time):
            calls.append('processFinished')

        def warnSegmWorkerThreadTimeout(self):
            calls.append('warnSegmWorkerThreadTimeout')

        def close(self):
            calls.append('close')

    segm_window.segmWin.segmRunEnded(FakeSegmWin(), status, 1.0)
    assert calls == expected_calls


@pytest.mark.slow  # starts a fresh interpreter
def test_segm_worker_thread_stack_fits_the_cell_volume():
    """The measurements step of the segmentation module computes the cell
    volume of every object in the worker's thread, whatever measurements
    are selected (`cca_functions._calc_rot_vol`, which calls
    `np.linalg.inv` through `skimage.transform.rotate`). macOS gives
    a `QThread` 512 KiB of stack, and OpenBLAS in numpy < 2 needs more:
    the process died with a bus error. Run in a subprocess, because a bus
    error cannot be caught. Only macOS with numpy < 2 crashes without the
    larger stack; the stack size check fails without it everywhere.
    """
    script = textwrap.dedent("""
        import traceback

        import numpy as np
        import skimage.measure
        from qtpy.QtCore import QThread
        from qtpy.QtWidgets import QApplication

        import cellacdc
        from cellacdc import cca_functions
        from cellacdc.segmentation_module import main_window as segm_window

        app = QApplication([])

        # Print a worker error instead of showing a blocking dialog
        cellacdc._critical_exception_gui = (
            lambda *args: traceback.print_exc()
        )

        def init_kernel(worker, mainWin):
            pass

        def run_kernels(worker):
            stack_size = QThread.currentThread().stackSize()
            print(f'Stack size: {stack_size}', flush=True)
            lab = np.zeros((40, 40), dtype=np.uint32)
            lab[10:16, 5:35] = 1
            obj = skimage.measure.regionprops(lab)[0]
            vol_vox, vol_fl = cca_functions._calc_rot_vol(obj, 0.1, 0.1)
            # NaN if `_calc_rot_vol` failed
            assert vol_vox > 0, vol_vox

        segm_window.SegmWorker.init_kernel = init_kernel
        segm_window.SegmWorker.run_kernels = run_kernels

        win = segm_window.segmWin()
        win.user_ch_file_paths = ['pos0']
        win.stopFrames = [1]
        assert win.runSegmWorkers() == 'finished'
    """)
    result = subprocess.run(
        [sys.executable, "-X", "faulthandler", "-u", "-c", script],
        capture_output=True, text=True, timeout=60,
        env=dict(os.environ, QT_QPA_PLATFORM="offscreen"),
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert f"Stack size: {16*1024*1024}" in result.stdout, output


ArgSpec = namedtuple('ArgSpec', ['name', 'type'])

def test_parse_model_params_keeps_explicit_none():
    from cellacdc.myutils import segm_models

    argspecs = [
        ArgSpec('model_type', str),
        ArgSpec('model_path', os.PathLike),
        ArgSpec('batch_size', int),
        ArgSpec('augment', bool),
        ArgSpec('diameter', float),
    ]
    parsed = segm_models.parse_model_params(argspecs, {
        'model_type': None, 'model_path': 'model.pt', 'batch_size': '36',
        'augment': None, 'unknown': 'value',
    })

    # Explicit None is passed to the model (not replaced by its default),
    # missing and unknown parameters are skipped
    assert parsed == {
        'model_type': None, 'model_path': 'model.pt', 'batch_size': 36,
        'augment': None,
    }


def test_parse_model_params_casts_choices_to_their_type():
    """Choices (a type with `values`) get the type of their values, as the
    parameters dialog's combo box returns them: INI text of numeric
    choices (TAPIR's `resize_to_square_with_size`) was passed as text."""
    from cellacdc.myutils import segm_models

    class Sizes:
        values = np.arange(256, 1025, 128)

    class Modes:
        values = ['greedy', 'ilp']

    parsed = segm_models.parse_model_params(
        [ArgSpec('size', Sizes), ArgSpec('mode', Modes)],
        {'size': '384', 'mode': 'ilp'},
    )
    assert parsed == {'size': 384, 'mode': 'ilp'}
    assert isinstance(parsed['size'], np.integer)


def test_workflow_config_roundtrip_keeps_model_type_none(tmp_path):
    """Running a workflow saved from the segmentation module with a custom
    cellpose `model_path` failed with "You cannot set both `model_type` and
    `model_path`", because `model_type = None` was dropped and the model
    default (`model_type='cpsam'`) was used instead.
    """
    from cellacdc import load
    from cellacdc.myutils import segm_models

    images_path = tmp_path / 'Position_1' / 'Images'
    images_path.mkdir(parents=True)
    ini_path = tmp_path / 'workflow.ini'
    init_kwargs = {
        'model_type': None, 'model_path': 'C:/models/custom_model',
        'device_type': 'gpu', 'device': None, 'batch_size': 36,
    }
    load.save_workflow_to_config(
        str(ini_path), {'init_segmentation_model_params': init_kwargs},
        [str(images_path)], [1]
    )
    workflow_params = load.read_segm_workflow_from_config(str(ini_path))

    argspecs = [
        ArgSpec('model_type', str),
        ArgSpec('model_path', os.PathLike),
        ArgSpec('device_type', str),
        ArgSpec('device', str),
        ArgSpec('batch_size', int),
    ]
    parsed = segm_models.parse_model_params(
        argspecs, workflow_params['init_segmentation_model_params']
    )
    assert parsed == init_kwargs
