"""The QBaseDialog (was _base_widgets.py) that the QBaseDialog of
base.py and the message box myMessageBox (shared/widgets/message_box.py)
subclass: exec_ shows the dialog and runs a local event loop, blocking the
parent window unless `blocksParent` is False (show() alone does not block),
Escape is ignored and the window stays above its parent
(shared/widgets/window_stacking.py). Foundation leaf: at module level it
imports only Qt, window_stacking.py and printl of the package.
"""
from qtpy.QtWidgets import QDialog
from ..widgets import window_stacking as _window_stacking
from cellacdc import printl
from qtpy.QtCore import (
    Qt, QEventLoop
)

class QBaseDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)

    def exec_(self, resizeWidthFactor=None):
        if resizeWidthFactor is not None:
            # Before the first `show`, which is not blocking
            _window_stacking.block_parent(self)
            self.show()
            self.resize(int(self.width()*resizeWidthFactor), self.height())
        self.show(block=True)

    def show(self, block=False):
        _window_stacking.set_window_flags_on_top(self, Qt.Window)
        _window_stacking.block_parent(self, block)
        super().show()

        try:
            self.setEnabled(True)
        except Exception as err:
            pass

        if block:
            self.loop = QEventLoop()
            self.loop.exec_()

    def closeEvent(self, event):
        if hasattr(self, 'loop'):
            self.loop.exit()
    
    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key_Escape:
            event.ignore()
            return
            
        super().keyPressEvent(event)
