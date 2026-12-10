import gc

import pytest
from qtpy.QtCore import Qt, QTimer
from qtpy.QtTest import QTest
from qtpy.QtWidgets import (
    QApplication, QDialog, QMainWindow, QPushButton, QWidget
)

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
    # `exec_(resizeWidthFactor)` shows the dialog first without blocking:
    # Qt ignores modality set on a visible window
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
