"""Workflow GUI dialog of the set measurements card.
"""
import logging
import traceback
import re

from qtpy.QtCore import Signal

from cellacdc import config
from cellacdc.shared.dialogs import (
    set_measurements as dialogs_set_measurements,
)
from .. import data_types as workflow_data_types

# Default for dialogs created without the window's logger (card previews)
_logger = logging.getLogger(__name__)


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
        """Return selected metrics as a flat list with section context."""
        metrics_mapper = self.currentSelectionMapper()
        selected_metrics = []
        for section, metrics in metrics_mapper.items():
            if section == 'DEFAULT' or not isinstance(metrics, dict):
                continue
            for metric_name in metrics:
                selected_metrics.append(f'{section}/{metric_name}')

        return selected_metrics

    def getContent(self):
        # Keep enough in-memory state to fully restore dialog UI on cancel.
        custom_channels = [
            gbox.chName
            for gbox in self.chNameGroupboxes
            if getattr(gbox, 'isCustomChannel', False)
        ]
        return {
            'selection_mapper': self.currentSelectionMapper(),
            'custom_channels': custom_channels,
        }

    def setContent(self, content):
        if not content:
            return

        selection_mapper = content.get('selection_mapper') or {}
        custom_channels = content.get('custom_channels') or []
        # self._restoreCustomChannels(custom_channels)
        selection_mapper = dict(selection_mapper)
        self.setCurrentSelectionFromMapper(selection_mapper)

    def saveContent(self, path):
        ext = '.ini'
        if not path.endswith(ext):
            path += ext

        # Persist using original SetMeasurementsDialog-compatible mapper format.
        content = self.currentSelectionMapper()
        cp = config.ConfigParser()
        for section, values in content.items():
            cp[section] = {}
            for option, value in values.items():
                cp[section][option] = str(value)

        with open(path, 'w') as f:
            cp.write(f)

    def loadContent(self, path):
        ext = '.ini'
        if not path.endswith(ext):
            path += ext

        self.show()
        try:
            cp = config.ConfigParser()
            cp.read(path)
            content = dict(cp)
            # File payload is the selection mapper format.
            self.setCurrentSelectionFromMapper(content)
        except Exception as e:
            self.logger.info(f'Failed to load content from {path}: {e}')
            traceback.print_exc()
            self.hide()
            return

        # Not the base `ok_cb`: it overwrites the main GUI's last selection
        # and closes, which emits sigCancelClicked
        self.ok_clicked()

    def updatedInputTypes(self):
        """Handle when input types change and update the dialog UI accordingly."""
        """Need to verify this works!"""
        curr_input_types = self.curr_input_types
        isSegm3D = True
        if self.curr_input_types[0] is not None:
            isSegm3D = (self.curr_input_types[0].SizeZ>1 
                        if self.curr_input_types[0].SizeZ is not None 
                        else False)
            
        for channelGBox in self.chNameGroupboxes:            # extract channel number input...
            regex_term = re.compile(r'Input (\d+)')
            match = regex_term.search(channelGBox.chName)
            if match is None:
                continue
            channel_num = int(match.group(1))
            input_type = curr_input_types.get(channel_num, None)
            if input_type is None:
                continue
            isZstack = input_type.SizeZ>1 if input_type.SizeZ is not None else False
            channelGBox.updateZmode(
                isZstack=isZstack,
                isSegm3D=isSegm3D
            )
