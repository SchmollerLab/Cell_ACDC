"""Workflow GUI dialog of the set measurements card.
"""
import logging
import re

from qtpy.QtCore import Signal

from cellacdc import config
from cellacdc.shared.dialogs import (
    set_measurements as dialogs_set_measurements,
)
from .. import data_types as workflow_data_types

# Default for dialogs created without the window's logger (card previews)
_logger = logging.getLogger(__name__)


def _isZstack(input_type):
    # Connections are not type-checked: a measurements output has no SizeZ
    # (the workflow validation reports the mismatch)
    SizeZ = getattr(input_type, 'SizeZ', None)
    return SizeZ is not None and SizeZ > 1


class SetMeasurementsDialogWorkflow(dialogs_set_measurements.SetMeasurementsDialog):
    sigOkClicked = Signal()
    sigCancelClicked = Signal()
    sigInputsChanged = Signal(dict)

    def __init__(self, posData, parent=None, logger=_logger):
        super().__init__(
            loadedChNames=[None],
            notLoadedChNames=[],
            parent=parent,
            posData=posData,
            addCustomChannels=True,
        )
        self.logger = logger
        self.sigNumberChannelsRequested.connect(self.setInputs_cb)
        # remove save/load buttons since we'll handle that through the workflow card's save/load content functions
        self.saveCurrentSelectionButton.hide()
        self.loadSavedSelectionButton.hide()
        self.loadLastSelButton.hide()
        # remove all other connections to the OK/Cancel buttons since we'll handle that through the workflow card's signals
        self.cancelButton.clicked.disconnect()
        self.okButton.clicked.disconnect()
        self.cancelButton.clicked.connect(self.cancel_clicked)
        self.okButton.clicked.connect(self.ok_clicked)

    def setInputs_cb(self, number_inputs):
        inputs = {0: workflow_data_types.WfSegmDC()}  # first input is segmentation
        inputs.update({n: workflow_data_types.WfImageDC() for n in range(1, number_inputs + 1)})
        self.sigInputsChanged.emit(inputs)

    def ok_clicked(self):
        self.sigOkClicked.emit()
        self.hide()

    def cancel_clicked(self):
        self.sigCancelClicked.emit()
        self.hide()

    def closeEvent(self, event):
        """Treat window close (X) as cancel."""
        self.sigCancelClicked.emit()
        super().closeEvent(event)

    def selectedMetrics(self):
        """Selected metrics as '<section>/<metric>'."""
        return [
            f'{section}/{metric_name}'
            for section, metrics in self.currentSelectionMapper().items()
            for metric_name in metrics
        ]

    def getContent(self):
        return {'selection_mapper': self.currentSelectionMapper()}

    def setContent(self, content):
        self.setCurrentSelectionFromMapper(content['selection_mapper'])

    def saveContent(self, path):
        if not path.endswith('.ini'):
            path += '.ini'

        # Same format as the selections saved by SetMeasurementsDialog
        cp = config.ConfigParser()
        cp.read_dict(self.currentSelectionMapper())
        with open(path, 'w') as f:
            cp.write(f)

    def loadContent(self, path):
        if not path.endswith('.ini'):
            path += '.ini'

        cp = config.ConfigParser()
        cp.read(path)
        self.show()
        try:
            self.setCurrentSelectionFromMapper(dict(cp))
            # Not the base `ok_cb`: it overwrites the main GUI's last
            # selection and closes, which emits sigCancelClicked
            self.ok_clicked()
        finally:
            # Also on errors, which the window logs (e.g. a malformed file)
            self.hide()

    def updatedInputTypes(self):
        """Set the z-stack mode of the "Input <n>" channels from the
        connected inputs."""
        segm = self.curr_input_types[0]
        isSegm3D = True if segm is None else _isZstack(segm)
        for channelGBox in self.chNameGroupboxes:
            match = re.search(r'Input (\d+)', channelGBox.chName)
            if match is None:
                continue
            input_type = self.curr_input_types.get(int(match.group(1)))
            if input_type is None:
                continue
            channelGBox.updateZmode(
                isZstack=_isZstack(input_type), isSegm3D=isSegm3D
            )
