import ast
import gc
import os
import warnings

import pytest
from qtpy.QtCore import Qt, QTimer
from qtpy.QtTest import QTest
from qtpy.QtWidgets import (
    QApplication, QDialog, QMainWindow, QPushButton, QWidget
)

import cellacdc
from cellacdc.shared.dialogs import base_widgets as dialogs_base_widgets
from cellacdc.shared.widgets import message_box as widgets_message_box
from cellacdc.shared.widgets import window_stacking as widgets_window_stacking

pytestmark = pytest.mark.gui


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


def _window_deleted_by_gc():
    """Window deleted together with its parent by the garbage collector.

    The parent is reachable only through a reference cycle, so
    `gc.collect()` frees it and its C++ object deletes the windows it owns,
    while the Python wrapper of the child window is still referenced.
    """
    parent = QWidget()
    parent.selfReference = parent
    window = QWidget(parent, Qt.Window)
    del parent
    gc.collect()
    with pytest.raises(RuntimeError, match='deleted'):
        window.windowHandle()
    return window


def test_deleted_top_level_widgets_are_skipped(app, monkeypatch):
    # The deleted windows only reach the code that hooks the window states
    # (the code path of macOS and Linux)
    monkeypatch.setattr(widgets_window_stacking, '_NATIVE_OWNERSHIP', False)
    deleted = _window_deleted_by_gc()
    alive = QWidget()
    # Create the native window (and its window handle) without showing it
    alive.winId()
    window_handle = alive.windowHandle()
    assert window_handle is not None
    # `topLevelWidgets()` can still list windows that are deleted before
    # they are accessed
    monkeypatch.setattr(
        QApplication, 'topLevelWidgets',
        staticmethod(lambda: [deleted, alive])
    )

    manager = widgets_window_stacking._get_manager()
    manager.hookWindowStates()
    assert window_handle.property(widgets_window_stacking._STATE_HOOKED_PROPERTY)
    assert widgets_window_stacking._widget_for_window_handle(window_handle) is alive
    assert widgets_window_stacking._descendant_windows(alive) == []
    manager.onFocusWindowChanged(window_handle)
    widgets_window_stacking._raise_windows([deleted, alive])

    alive.deleteLater()


def test_blocking_prompts_block_their_parent_window(app):
    # While a prompt waits for its answer (local event loop), clicking Next
    # in the main GUI re-entered `next_frame` ("Cells in S/G2/M
    # disappeared!" prompt) and corrupted the cell cycle annotations
    window = QMainWindow()
    nextButton = QPushButton('Next')
    window.setCentralWidget(nextButton)
    clicks = []
    nextButton.clicked.connect(lambda: clicks.append(1))
    window.show()
    assert QTest.qWaitForWindowExposed(window)
    msg = widgets_message_box.myMessageBox()
    seen = {}

    def clickNextWhileOpen():
        seen['modal'] = QApplication.activeModalWidget() is msg
        # Through the window system, as the user's click (QTest on the
        # widget itself would bypass the modality)
        QTest.mouseClick(
            window.windowHandle(), Qt.LeftButton, Qt.NoModifier,
            nextButton.geometry().center()
        )
        QTest.qWait(10)
        seen['clicks'] = len(clicks)
        msg.buttons[0].click()

    QTimer.singleShot(0, clickNextWhileOpen)
    msg.warning(window, 'Cells in "S/G2/M" disappeared!', 'Continue?')
    assert seen == {'modal': True, 'clicks': 0}

    QTest.mouseClick(
        window.windowHandle(), Qt.LeftButton, Qt.NoModifier,
        nextButton.geometry().center()
    )
    QTest.qWait(10)
    assert clicks == [1]
    window.close()
    window.deleteLater()


def test_dialog_shown_before_blocking_blocks_its_parent(app):
    # `exec_(resizeWidthFactor)` shows the dialog first without blocking
    # and Qt ignores modality set on a visible window. Today the blocking
    # `show` also resets the window flags (`set_window_flags_on_top`), which
    # hides the dialog first, so this checks the end result only
    parent = QWidget()
    parent.show()
    dialog = dialogs_base_widgets.QBaseDialog(parent)
    seen = []

    def closeWhileOpen():
        seen.append(QApplication.activeModalWidget() is dialog)
        dialog.close()

    QTimer.singleShot(0, closeWhileOpen)
    dialog.exec_(resizeWidthFactor=1.5)
    assert seen == [True]
    parent.close()
    parent.deleteLater()


def test_tool_windows_and_parentless_prompts_do_not_block(app):
    parent = QWidget()
    prompt = QDialog(parent)
    # E.g., live previews on the parent's image
    tool = QDialog(parent)
    tool.blocksParent = False
    # Window-modal without a parent would block every window
    parentless = QDialog()
    shownWithoutBlocking = QDialog(parent)
    for dialog in (prompt, tool, parentless):
        widgets_window_stacking.block_parent(dialog)
    widgets_window_stacking.block_parent(shownWithoutBlocking, block=False)
    assert prompt.windowModality() == Qt.WindowModal
    assert tool.windowModality() == Qt.NonModal
    assert parentless.windowModality() == Qt.NonModal
    assert shownWithoutBlocking.windowModality() == Qt.NonModal
    parent.deleteLater()
    parentless.deleteLater()


# Classes with a blocking `show` that are not prompts, so they never block
# their parent (`window_stacking.block_parent`)
NOT_PROMPTS = {
    # Image preview of `plot.imshow` (`block=True` waits until it closes)
    'QBaseWindow',
    # 3D viewer (`run(block=True)` waits until it closes)
    'VolumeRendererWindow',
}


SHOW_METHODS = {'show', 'showNormal', 'showMaximized', 'showFullScreen', 'open'}


def _is_unbound_call(call):
    """`Base.method(self, ...)` (also `module.Base.method(self, ...)`)."""
    return (
        call.args and isinstance(call.args[0], ast.Name)
        and call.args[0].id == 'self'
    )


def _is_own_call(call, names):
    """`super().<name>(...)`, `self.<name>(...)` or
    `Base.<name>(self, ...)` with `<name>` in `names`."""
    if not (
        isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
        and call.func.attr in names
    ):
        return False
    owner = call.func.value
    if isinstance(owner, ast.Call):
        return getattr(owner.func, 'id', None) == 'super'
    if isinstance(owner, ast.Name) and owner.id == 'self':
        return True
    return _is_unbound_call(call)


def _is_show_call(node):
    return _is_own_call(node, SHOW_METHODS)


def _runs_loop(call, loopMethods):
    """A `QEventLoop`, a method that runs one (`self._block()`), Qt's own
    `exec` (`super().exec_()`) or the exec of a loop created elsewhere
    (`self.loop.exec_()`)."""
    if _called_name(call) == 'QEventLoop' or _is_own_call(call, loopMethods):
        return True
    if _is_own_call(call, {'exec_', 'exec'}):
        return True
    owner = getattr(call.func, 'value', None)
    return (
        _called_name(call) in ('exec_', 'exec')
        and isinstance(owner, ast.Attribute)
        and getattr(owner.value, 'id', None) == 'self'
    )


def _shows_blocking(call):
    """Whether a show call passes `block` (other than a literal False)."""
    args = [keyword.value for keyword in call.keywords if keyword.arg == 'block']
    if _is_unbound_call(call):
        # Base.show(self, block)
        args.extend(call.args[1:2])
    else:
        args.extend(call.args[:1])
    return any(
        not (isinstance(arg, ast.Constant) and arg.value is False)
        for arg in args
    )


def _called_name(call):
    return getattr(call.func, 'attr', getattr(call.func, 'id', None))


def _blocking_shows_without_block_parent():
    """Scan the `show`/`exec_` methods of the cellacdc classes that block:
    they run a local event loop (directly, through a method such as
    `myMessageBox._block`, or Qt's own `exec`), or show blocking after a
    first show. Return `(checked, missing)`: the `Class.method` names of
    those methods, and those that do not call `block_parent` before their
    first show, as `Class.method (path:line)`. Classes that set
    `blocksParent = False` and `NOT_PROMPTS` are skipped.

    shortcut: only methods named show/exec_/exec are scanned (prompts that
    block from e.g. `run(block=True)` are missed), extend if one appears.
    """
    package = os.path.dirname(cellacdc.__file__)
    trees = {}
    for dirpath, dirnames, filenames in os.walk(package):
        dirnames[:] = [name for name in dirnames if name != '_deprecated']
        for filename in filenames:
            if not filename.endswith('.py') or filename.startswith('qrc_'):
                continue
            path = os.path.join(dirpath, filename)
            with open(path, encoding='utf-8') as file:
                source = file.read()
            if not any(
                text in source
                for text in ('QEventLoop', 'def show', 'def exec')
            ):
                continue
            with warnings.catch_warnings():
                # Invalid escape sequences of old code
                warnings.simplefilter('ignore', SyntaxWarning)
                trees[os.path.relpath(path, package)] = ast.parse(source)
    methods = [
        (path, cls, method, [
            node for node in ast.walk(method) if isinstance(node, ast.Call)
        ])
        for path, tree in trees.items()
        for cls in ast.walk(tree) if isinstance(cls, ast.ClassDef)
        for method in cls.body if isinstance(method, ast.FunctionDef)
    ]
    # Methods that run a local event loop, also through other methods
    loopMethods = set()
    while True:
        found = {
            method.name for _, _, method, calls in methods
            if any(_runs_loop(call, loopMethods) for call in calls)
        } - {'show', 'exec_', 'exec'}
        if found <= loopMethods:
            break
        loopMethods |= found
    checked = set()
    missing = []
    for path, cls, method, calls in methods:
        if method.name not in ('show', 'exec_', 'exec'):
            continue
        if cls.name in NOT_PROMPTS:
            continue
        optedOut = any(
            isinstance(node, ast.Assign)
            and any(
                getattr(target, 'id', None) == 'blocksParent'
                for target in node.targets
            )
            and isinstance(node.value, ast.Constant)
            and node.value.value is False
            for node in cls.body
        )
        if optedOut:
            continue
        shows = sorted(
            (call for call in calls if _is_show_call(call)),
            key=lambda call: (call.lineno, call.col_offset)
        )
        if not shows:
            continue
        runsLoop = any(_runs_loop(call, loopMethods) for call in calls)
        showsBeforeBlocking = any(_shows_blocking(call) for call in shows[1:])
        if not runsLoop and not showsBeforeBlocking:
            continue
        name = f'{cls.name}.{method.name}'
        checked.add(name)
        blockParentLines = [
            call.lineno for call in calls
            if _called_name(call) == 'block_parent'
        ]
        if min(blockParentLines, default=float('inf')) > shows[0].lineno:
            missing.append(f'{name} ({path}:{method.lineno})')
    return checked, missing


@pytest.mark.slow
def test_blocking_prompts_call_block_parent_before_showing():
    # Without `block_parent` a blocking prompt leaves its window usable:
    # Next clicked during a prompt of `next_frame` re-entered it. Qt
    # ignores modality set on a visible window, so it must come before
    # the first show
    checked, missing = _blocking_shows_without_block_parent()
    # The scan sees loops run by other methods (`_block`) and windows shown
    # before blocking
    assert {
        'myMessageBox.show', 'QDialogListbox.show', 'QBaseDialog.exec_',
        'SetMeasurementsDialog.show'
    } <= checked, checked
    assert missing == []
