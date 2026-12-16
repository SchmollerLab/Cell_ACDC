"""Workflow GUI dialog of the Preview card.
"""
from qtpy.QtCore import Signal
from qtpy.QtWidgets import QLabel, QVBoxLayout

from cellacdc.shared.dialogs import base as dialogs_base
from cellacdc.shared.widgets import push_buttons as widgets_push_buttons
from . import content_files as workflow_dialogs_content_files


class PreviewDialogWorkflow(
        workflow_dialogs_content_files.JsonContentFile,
        dialogs_base.QBaseDialog
    ):
    """What the Preview card does (content: {}). Its input is optional:
    unconnected, it does not block Run workflow.

    Args:
        parent: The WorkflowGui.
    """
    sigOkClicked = Signal()
    sigCancelClicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent=parent)
        self.setWindowTitle('Preview')
        self.optional_inputs_n = {0: True}

        layout = QVBoxLayout(self)
        label = QLabel(
            'The eye button of this card shows the image, segmentation or '
            'measurements connected to its input in the preview window.\n'
            'Runs of the workflow skip this card.'
        )
        label.setWordWrap(True)
        layout.addWidget(label)
        buttons = widgets_push_buttons.CancelOkButtonsLayout()
        buttons.okButton.clicked.connect(self.ok_cb)
        buttons.cancelButton.clicked.connect(self.close)
        layout.addLayout(buttons)

    def ok_cb(self):
        self.hide()
        self.sigOkClicked.emit()

    def closeEvent(self, event):
        # Cancel and the X button
        self.sigCancelClicked.emit()
        super().closeEvent(event)

    def getContent(self):
        return {}

    def setContent(self, content):
        pass
