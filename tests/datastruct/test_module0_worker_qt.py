"""`bioFormatsWorker` in a real QThread.

As in `createDataStructWin.main`: the worker runs `convert()` in its own
QThread with a real QMutex and QWaitCondition (`InProcessBackend` +
FakeBioImage). `confirmMetadata` reaches the real
`createDataStructWin.askConfirmMetadata` of a host widget in the GUI thread
(queued), which builds the real `QDialogMetadataXML`; a QTimer presses the
scripted button after `delay_ms` (0 = at once).

Checks: no deadlock or lost wake-up (50 files answered at once, files
answered after 300 ms), each file is written only after its dialog was
accepted, Cancel, the eye re-read loop, and an error: `critical`, then
`finished` and the thread finishes (GV-19), also when the eye re-read asks
for frames the file does not have; `createDataStructWin.workerCritical`
then shows the error (politely for invalid settings) and closes the
window.
"""
from __future__ import annotations

import os

import pytest

from . import conditions
from .test_module0_adapter import (
    SpyBackend, fake_file, one_per_pos_files, written_positions
)

pytestmark = [pytest.mark.gui, conditions.requires_qt]

TIMEOUT_S = 120


@pytest.fixture(scope='module')
def qt():
    """The QApplication and the Qt classes used here (imported lazily, so
    the module is collected without Qt)."""
    from qtpy import QtCore, QtWidgets

    return {'app': conditions.qapp(), 'QtCore': QtCore,
            'QtWidgets': QtWidgets}


@pytest.fixture
def scripted_dialogs(qt, monkeypatch):
    """Replace `data_structure_dialogs_metadata.QDialogMetadataXML` by a
    subclass that presses the next scripted button `delay_ms` after `exec_`
    starts; message boxes do not block. Returns
    `configure(script, delay_ms, events)`."""
    from cellacdc.data_structure.dialogs import (
        metadata as data_structure_dialogs_metadata
    )
    from cellacdc.shared.widgets import message_box as widgets_message_box

    QTimer = qt['QtCore'].QTimer
    settings = {'script': [], 'delay_ms': 0, 'events': []}

    class MessageBox:
        def __init__(self, *args, **kwargs) -> None:
            self.cancel = False

        def __getattr__(self, name):
            return lambda *args, **kwargs: None

    class ScriptedDialog(data_structure_dialogs_metadata.QDialogMetadataXML):
        def exec_(self):
            action = settings['script'].pop(0) if settings['script'] else 'ok'
            QTimer.singleShot(settings['delay_ms'], lambda: self._act(action))
            super().exec_()

        def _act(self, action: str) -> None:
            settings['events'].append(('dialog', self.windowTitle(), action))
            if action == 'ok':
                self.ok_cb(None)
            elif action == 'cancel':
                self.cancel_cb(None)
            elif action == 'eye':
                # Edited sizes: the preview button restarts the dialog
                self.SizeT_SB.setValue(2)
                self.SizeZ_SB.setValue(1)
                self.showChannelDataButtons[0].click()

    monkeypatch.setattr(data_structure_dialogs_metadata,
                        'QDialogMetadataXML', ScriptedDialog)
    monkeypatch.setattr(widgets_message_box, 'myMessageBox', MessageBox)

    def configure(script, delay_ms, events):
        settings.update(script=list(script), delay_ms=delay_ms, events=events)
    return configure


def run_in_thread(qt, src, files, dst, *, backend, events):
    """Run the worker as `createDataStructWin.main` does and wait (in a
    local event loop) until its thread finished. Returns the worker and
    whether the thread finished in time."""
    from cellacdc.data_structure import data_struct

    QtCore, QtWidgets = qt['QtCore'], qt['QtWidgets']

    class Host(QtWidgets.QWidget):
        """Stands in for createDataStructWin (GUI thread)."""
        askConfirmMetadata = data_struct.createDataStructWin.askConfirmMetadata

        def __init__(self, worker, mutex, waitCond) -> None:
            super().__init__()
            self.rawDataStruct = 1
            self.metadataDialogIsOpen = False
            self.worker = worker
            self.mutex = mutex
            self.waitCond = waitCond

        def on_critical(self, error) -> None:
            events.append(('critical', type(error).__name__, str(error)))

        def on_finished(self) -> None:
            events.append(('finished',))

    mutex, waitCond = QtCore.QMutex(), QtCore.QWaitCondition()
    thread = QtCore.QThread()
    worker = data_struct.bioFormatsWorker(
        str(src), list(files), str(dst), mutex, waitCond, 1, 'bioio',
        move_raw_microscopy_files=False, backend=backend
    )
    worker.useSymLink = False
    host = Host(worker, mutex, waitCond)
    worker.moveToThread(thread)
    worker.finished.connect(thread.quit)
    worker.finished.connect(host.on_finished)
    worker.critical.connect(host.on_critical)
    worker.confirmMetadata.connect(host.askConfirmMetadata)
    thread.started.connect(worker.run)

    loop = QtCore.QEventLoop()
    thread.finished.connect(loop.quit)
    guard = QtCore.QTimer()
    guard.setSingleShot(True)
    guard.timeout.connect(loop.quit)
    guard.start(TIMEOUT_S * 1000)
    thread.start()
    loop.exec_()
    finished = thread.wait(5000)
    if not finished:
        # Deadlock: release the worker (Cancel) before failing
        worker.metadataWin = type('Cancelled', (), {'cancel': True})()
        waitCond.wakeAll()
        thread.wait(10000)
    host.deleteLater()
    return worker, finished


def dialog_index(events, filename: str, action: str = 'ok') -> int:
    return events.index(('dialog', f'Metadata for {filename}', action))


def save_index(events, input_id: int) -> int:
    return events.index(('save_positions', [input_id]))


@pytest.mark.slow
@pytest.mark.parametrize('count, delay_ms', [(50, 0), (3, 300)])
def test_no_deadlock_and_each_file_written_after_its_dialog(
        qt, scripted_dialogs, tmp_path, count, delay_ms):
    src, dst = tmp_path / 'src', tmp_path / 'dst'
    files = one_per_pos_files(src, count=count, T=2, C=1, Y=2, X=2)
    events = []
    backend = SpyBackend()
    backend.calls = events          # one timeline for both threads
    scripted_dialogs([], delay_ms, events)
    worker, finished = run_in_thread(qt, src, files, dst, backend=backend,
                                     events=events)
    assert finished, 'the worker thread did not finish (deadlock?)'
    assert events[-1] == ('finished',) and events.count(('finished',)) == 1
    assert not any(event[0] == 'critical' for event in events)
    assert not worker.cancelled
    for i, filename in enumerate(files, start=1):
        assert dialog_index(events, filename) < save_index(events, i)
    assert len(written_positions(dst)) == count


def test_cancel_in_the_first_dialog(qt, scripted_dialogs, tmp_path):
    src, dst = tmp_path / 'src', tmp_path / 'dst'
    files = one_per_pos_files(src, count=2)
    events = []
    backend = SpyBackend()
    backend.calls = events
    scripted_dialogs(['cancel'], 0, events)
    worker, finished = run_in_thread(qt, src, files, dst, backend=backend,
                                     events=events)
    assert finished
    assert [e for e in events if e[0] in ('dialog', 'finished')] == [
        ('dialog', 'Metadata for pos1.czi', 'cancel'), ('finished',)
    ]
    assert worker.cancelled and not worker.isCriticalError
    assert written_positions(dst) == []


def test_eye_reread_shows_the_dialog_again(qt, scripted_dialogs, tmp_path):
    src, dst = tmp_path / 'src', tmp_path / 'dst'
    files = [fake_file(src, 'pos1.czi', Z=2)]
    events = []
    backend = SpyBackend()
    backend.calls = events
    scripted_dialogs(['eye', 'ok'], 0, events)
    worker, finished = run_in_thread(qt, src, files, dst, backend=backend,
                                     events=events)
    assert finished
    assert [e for e in events if e[0] in ('dialog', 'read_sample')] == [
        ('read_sample', (2, 3, 2)),
        ('dialog', 'Metadata for pos1.czi', 'eye'),
        ('read_sample', (2, 2, 1)),
        ('dialog', 'Metadata for pos1.czi', 'ok'),
    ]
    csv = os.path.join(str(dst), 'Position_1', 'Images',
                       'pos1_s1_metadata.csv')
    with open(csv) as file:
        rows = file.read().splitlines()
    assert 'SizeT,2' in rows and 'SizeZ,1' in rows


def test_error_reports_critical_then_finishes_the_thread(
        qt, scripted_dialogs, tmp_path):
    """GV-19: `critical` (error dialog), then `finished`: the thread quits
    and `taskEnded` shows nothing more."""
    src, dst = tmp_path / 'src', tmp_path / 'dst'
    files = one_per_pos_files(src, count=1)
    events = []
    backend = SpyBackend(save_positions=RuntimeError('disk full'))
    backend.calls = events
    scripted_dialogs([], 0, events)
    worker, finished = run_in_thread(qt, src, files, dst, backend=backend,
                                     events=events)
    assert finished
    assert events[-2:] == [('critical', 'RuntimeError', 'disk full'),
                           ('finished',)]
    assert worker.isCriticalError and worker.cancelled


def test_eye_reread_beyond_the_file_ends_the_run(
        qt, scripted_dialogs, tmp_path):
    """#1387 review: a z-stack (T=1) turned into a time-lapse in the
    dialog, then the eye: the sample read fails with a SettingsError naming
    SizeT (not the reader's IndexError), then `finished`: the thread ends
    and nothing is written."""
    src, dst = tmp_path / 'src', tmp_path / 'dst'
    files = [fake_file(src, 'pos1.czi', T=1, Z=2)]
    events = []
    backend = SpyBackend()
    backend.calls = events
    scripted_dialogs(['eye'], 0, events)
    worker, finished = run_in_thread(qt, src, files, dst, backend=backend,
                                     events=events)
    assert finished
    raw_path = os.path.join(str(src), 'pos1.czi')
    assert events[-3:] == [
        ('read_sample', (2, 2, 1)),
        ('critical', 'SettingsError',
         f'SizeT=2 does not fit "{raw_path}" (series 0), which has 1 '
         'frame(s).'),
        ('finished',),
    ]
    assert worker.isCriticalError and worker.cancelled
    assert written_positions(dst) == []


@pytest.mark.parametrize('error, box', [
    ('settings', 'warning'), ('settings with flag hint', 'warning'),
    ('plan', 'error dialog'), ('other', 'error dialog'),
])
def test_worker_critical_shows_the_error_and_closes_the_window(
        qt, monkeypatch, error, box):
    """The window does not stay open with "Stop process" disabled after
    the worker stopped: invalid settings get a polite warning (problems on
    their own lines, with the hint unless it names a command line flag),
    other errors (also other UsageErrors, e.g. raw files that cannot be
    moved) the error dialog, then the window closes."""
    import cellacdc
    from cellacdc.acdc_datastruct import errors
    from cellacdc.data_structure import data_struct
    from cellacdc.shared.widgets import message_box as widgets_message_box

    shown = []

    class MessageBox:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def warning(self, parent, title, text, **kwargs):
            shown.append(('warning', title, text))

    def critical_exception_gui(self, func_name):
        shown.append(('error dialog', func_name))

    monkeypatch.setattr(widgets_message_box, 'myMessageBox', MessageBox)
    monkeypatch.setattr(cellacdc, '_critical_exception_gui',
                        critical_exception_gui)
    Win = data_struct.createDataStructWin

    class Host:
        workerCritical = Win.workerCritical
        warnInvalidSettings = Win.warnInvalidSettings
        showWorkerError = Win.showWorkerError
        progressWin = None
        closed = False

        def close(self) -> None:
            shown.append(('closed',))

    if error == 'settings':
        exc = errors.SettingsError(
            'SizeT=2 does not fit "a <b>.czi"\n  - SizeZ=0',
            hint='Use START:END (e.g. 5:20).'
        )
    elif error == 'settings with flag hint':
        exc = errors.SettingsError(
            'SizeT=2 does not fit "a <b>.czi"',
            hint='Choose frames with --time-range.'
        )
    elif error == 'plan':
        exc = errors.PlanError(
            'The raw files cannot be renamed or moved:\n  - a.czi',
            hint='Move or rename the existing files first.'
        )
    else:
        exc = RuntimeError('disk full')
    Host().workerCritical(exc)
    assert [entry[0] for entry in shown] == [box, 'closed']
    if box == 'warning':
        _, title, text = shown[0]
        assert title == 'Invalid settings or metadata'
        assert 'SizeT=2 does not fit "a &lt;b&gt;.czi"' in text
        if error == 'settings':
            assert '.czi"<br>  - SizeZ=0<br><br>Use START:END' in text
        else:
            assert '--time-range' not in text
        assert 'Please, ' in text and 'Thank you for your patience!' in text
    else:
        assert shown[0] == ('error dialog', 'showWorkerError')
