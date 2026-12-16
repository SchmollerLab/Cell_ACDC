"""Workflow GUI dialogs of the segmentation, tracking and post-processing
cards (subclasses of the shared model and tracker parameter dialogs).
"""
import io

from qtpy.QtWidgets import QVBoxLayout
from qtpy.QtCore import Qt, Signal

from cellacdc import config
from cellacdc.myutils import filesystem
from cellacdc.shared.dialogs import (
    base as dialogs_base, model_params as dialogs_model_params,
    tracker_params as dialogs_tracker_params,
)
from cellacdc.shared.widgets import push_buttons as widgets_push_buttons
from .. import data_types as workflow_data_types
from . import content_files as workflow_dialogs_content_files


class SegmModelParamsDialogWorkflow(dialogs_model_params.QDialogModelParams):
    sigOkClicked = Signal()
    sigCancelClicked = Signal()
    sigInputsChanged = Signal(dict)

    def __init__(self, *args, **kwargs):
        kwargs.setdefault('hideOnClosing', True)
        super().__init__(*args, **kwargs)
        # Metadata only pre-fills new cards (the constructor's last
        # parameters skipped these widgets): restores apply the card's values
        for argWidget in (
                *self.init_argsWidgets, *self.argsWidgets,
                *(self.extraArgsWidgets or []),
            ):
            vars(argWidget.widget).pop('isMetadataValue', None)

    def ok_cb(self, checked=False):
        super().ok_cb(checked)
        if self.cancel or self.isVisible():
            return
        self.sigOkClicked.emit()

    def cancel_cb(self, checked=False):
        self.cancel = True
        self.sigCancelClicked.emit()
        super().cancel_cb(checked)

    def closeEvent(self, event):
        self.cancel = True
        self.sigCancelClicked.emit()
        super().closeEvent(event)

    def keyPressEvent(self, event):
        # QDialog hides on Escape without closing: do what Cancel does
        if event.key() == Qt.Key_Escape:
            self.close()
            return
        super().keyPressEvent(event)

    def getContent(self):
        ini_buffer = io.StringIO()
        self.entireRecipeConfigPars().write(ini_buffer)
        return {'config_ini': ini_buffer.getvalue()}

    def setContent(self, content):
        cp = config.ConfigParser()
        cp.read_string(content['config_ini'])
        self.loadRecipeFromConfigPars(cp)

    def saveContent(self, path):
        ini_path = workflow_dialogs_content_files.withExt(path, '.ini')
        with open(ini_path, 'w') as f:
            self.entireRecipeConfigPars().write(f)

    def loadContent(self, path):
        cp = config.ConfigParser()
        cp.read(workflow_dialogs_content_files.withExt(path, '.ini'))
        workflow_dialogs_content_files.applyAndAccept(
            self, lambda: self.loadRecipeFromConfigPars(cp), self.ok_cb
        )

    def passInput2AsSecondChannelToggled_cb(self, checked):
        inputs = {0: workflow_data_types.WfImageDC()}
        if checked:
            inputs[1] = workflow_data_types.WfImageDC()

        self.sigInputsChanged.emit(inputs)


class TrackingModelParamsDialogWorkflow(SegmModelParamsDialogWorkflow):
    def __init__(self, *args, requiresInputImage=False, **kwargs):
        self.requiresInputImage = requiresInputImage
        super().__init__(*args, **kwargs)


class _BaseTrackerDialogWorkflow(
        workflow_dialogs_content_files.JsonContentFile
    ):
    """Workflow behavior of the tracker parameter windows: OK and Cancel
    emit the card's signals (declared by each subclass) and Cancel hides."""

    def ok_cb(self, checked=False):
        super().ok_cb(checked=checked)
        # The base closes the window only if the parameters are valid
        if not self.isVisible():
            self.sigOkClicked.emit()
        # The base set it False (also for invalid parameters): closing the
        # window later (X) is a cancel
        self.cancel = True

    def cancel_cb(self, checked=False):
        self.cancel = True
        self.sigCancelClicked.emit()
        self.hide()

    def closeEvent(self, event):
        # The base `ok_cb` closes the window too (with `cancel` False)
        if self.cancel:
            self.sigCancelClicked.emit()
        super().closeEvent(event)

    def keyPressEvent(self, event):
        # QDialog hides on Escape without a Cancel
        if event.key() == Qt.Key_Escape:
            self.cancel_cb()
            return
        super().keyPressEvent(event)


class BayesianTrackerDialogWorkflow(_BaseTrackerDialogWorkflow, dialogs_tracker_params.BayesianTrackerParamsWin):
    sigOkClicked = Signal()
    sigCancelClicked = Signal()

    def __init__(self, parent=None, posData=None):
        self.requiresInputImage = True
        self.optional_inputs_n = {1: True}

        # Until an input gives the sizes (`updatedInputTypes`): the image
        # size of the loaded data, 512 x 512 without images
        if posData is None:
            segm_shape = (1, 512, 512)
        else:
            segm_shape = (1, *posData.img_data_shape[-2:])
        self._defaultSegmShape = segm_shape

        super().__init__(segm_shape, parent=parent)
        self._lastAutoVolumeText = self.volumeLineEdit.text()

    def _volumeTextFromSegmShape(self, segm_shape):
        z, y, x = segm_shape
        volume_text = f'  (0, {x}), (0, {y})  '
        if z > 1:
            volume_text = f'{volume_text}, (0, {z})  '
        return volume_text

    def _segmShapeFromInputs(self):
        """Sizes of input 0, the last known ones where it has none."""
        # getattr: input 0 is None while unconnected and has no sizes if a
        # metrics output is connected (reported by the workflow validation)
        input_0 = self.curr_input_types[0]
        sizes = [
            getattr(input_0, name, None) for name in ('SizeZ', 'SizeY', 'SizeX')
        ]
        return tuple(
            default if size is None else int(size)
            for size, default in zip(sizes, self._defaultSegmShape)
        )

    def updatedInputTypes(self):
        segm_shape = self._segmShapeFromInputs()
        auto_volume_text = self._volumeTextFromSegmShape(segm_shape)
        current_volume_text = self.volumeLineEdit.text()
        # Keep a volume edited by the user
        if not current_volume_text or current_volume_text == self._lastAutoVolumeText:
            self.volumeLineEdit.setText(auto_volume_text)
        self._defaultSegmShape = segm_shape
        self._lastAutoVolumeText = auto_volume_text

    def getContent(self):
        return {
            'model_path': self.modelPathLineEdit.text(),
            'features': list(self.features),
            'verbose': self.verboseToggle.isChecked(),
            'optimize': self.optimizeToggle.isChecked(),
            'max_search_radius': self.maxSearchRadiusSpinbox.value(),
            'volume': self.volumeLineEdit.text(),
            'step_size': self.stepSizeSpinbox.value(),
            'update_method': self.updateMethodCombobox.currentText(),
        }

    def setContent(self, content):
        self.modelPathLineEdit.setText(content['model_path'])
        self.features = list(content['features'])
        self.verboseToggle.setChecked(content['verbose'])
        self.optimizeToggle.setChecked(content['optimize'])
        self.maxSearchRadiusSpinbox.setValue(content['max_search_radius'])
        self.volumeLineEdit.setText(content['volume'])
        self.stepSizeSpinbox.setValue(content['step_size'])
        self.updateMethodCombobox.setCurrentText(content['update_method'])


class CellACDCTrackerDialogWorkflow(_BaseTrackerDialogWorkflow, dialogs_tracker_params.CellACDCTrackerParamsWin):
    sigOkClicked = Signal()
    sigCancelClicked = Signal()

    def __init__(self, parent=None):
        self.requiresInputImage = False
        super().__init__(parent=parent)

    def getContent(self):
        return {'IoA_thresh': self.maxOverlapSpinbox.value()}

    def setContent(self, content):
        self.maxOverlapSpinbox.setValue(content['IoA_thresh'])


class DeltaTrackerDialogWorkflow(_BaseTrackerDialogWorkflow, dialogs_tracker_params.DeltaTrackerParamsWin):
    sigOkClicked = Signal()
    sigCancelClicked = Signal()

    def __init__(self, parent=None, posData=None):
        self.requiresInputImage = True
        super().__init__(posData=posData, parent=parent)
        # The original images are the card's input (row 0); the workflow
        # writes no files while it runs (rows 4-6: legacy, pickle, movie)
        params_layout = self.modelPathLineEdit.parentWidget().layout()
        for row in (0, 4, 5, 6):
            for col in range(params_layout.columnCount()):
                item = params_layout.itemAtPosition(row, col)
                if item is not None:
                    item.widget().hide()
        # The mothermachine model fails on the workflow's segmentations
        # (`TrackRunner.prepare` refuses it)
        self.updateMethodCombobox.setEnabled(False)
        self.updateMethodCombobox.setToolTip(
            'Only the 2D model of the delta tracker runs in workflows.'
        )

    def ok_cb(self, checked=False):
        # Not the base `ok_cb`: it requires the hidden images path to exist.
        # `cancel` stays True: closing the window later (X) is a cancel
        self.hide()
        self.sigOkClicked.emit()

    def getContent(self):
        return {
            'model_type': self.updateMethodCombobox.currentText(),
            'single_mothermachine_chamber': self.chamberToggle.isChecked(),
            'verbose': self.verboseToggle.isChecked(),
        }

    def setContent(self, content):
        self.updateMethodCombobox.setCurrentText(content['model_type'])
        self.chamberToggle.setChecked(content['single_mothermachine_chamber'])
        self.verboseToggle.setChecked(content['verbose'])


class ThresholdSegmDialogWorkflow(dialogs_model_params.QDialogAutomaticThresholding):
    sigOkClicked = Signal()
    sigCancelClicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent=parent, hide_on_close=True)
        self.cancelButton.clicked.disconnect()
        self.cancelButton.clicked.connect(self.cancel_cb)

    def ok_cb(self):
        super().ok_cb()
        self.sigOkClicked.emit()

    def cancel_cb(self):
        self.sigCancelClicked.emit()
        self.hide()

    def closeEvent(self, event):
        """Treat window close (X) as cancel."""
        self.sigCancelClicked.emit()
        super().closeEvent(event)

    def updatedInputTypes(self):
        input_0 = self.curr_input_types[0]
        if input_0 is None:
            return

        # getattr: a metrics output has no sizes (reported by the validation)
        size_z = getattr(input_0, 'SizeZ', None)
        self._set3DCheckboxEnabled(size_z is not None and size_z > 1)

    def saveContent(self, path):
        cp = config.ConfigParser()
        cp['thresholding.segment'] = {
            key: str(value) for key, value in self.getContent().items()
        }
        ini_path = workflow_dialogs_content_files.withExt(path, '.ini')
        with open(ini_path, 'w') as f:
            cp.write(f)

    def loadContent(self, path):
        cp = config.ConfigParser()
        cp.read(workflow_dialogs_content_files.withExt(path, '.ini'))
        workflow_dialogs_content_files.applyAndAccept(
            self, lambda: self.setContent(cp['thresholding.segment']),
            self.ok_cb,
        )


class PostProcessSegmDialogWorkflow(
        workflow_dialogs_content_files.JsonContentFile,
        dialogs_base.QBaseDialog
    ):
    sigOkClicked = Signal()
    sigCancelClicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent=parent)
        self.cancel = True
        self.optional_inputs_n = {1: True}  # metrics input is optional

        # The sizes come from the card's input (updatedInputTypes). 3D so
        # that the z-slices filter exists.
        inputPosData = filesystem.utilClass()
        inputPosData.SizeZ = 1
        inputPosData.isSegm3D = True
        inputPosData.user_ch_name = 'Input 0'

        self.setWindowTitle('Post-process segmentation parameters')

        self.postProcessGroupbox = dialogs_model_params.PostProcessSegmParams(
            'Post-processing parameters', inputPosData,
            useSliders=True,
            parent=self,
            external_metrics=[],
        )
        # The z-slices filter's range grew to its default value (3)
        self.postProcessGroupbox.minObjSizeZ_SB.setMaximum(inputPosData.SizeZ)
        layout = QVBoxLayout(self)
        layout.addWidget(self.postProcessGroupbox)
        layout.addSpacing(10)

        buttonsLayout = widgets_push_buttons.CancelOkButtonsLayout()
        buttonsLayout.okButton.clicked.connect(self.ok_cb)
        buttonsLayout.cancelButton.clicked.connect(self.cancel_cb)
        layout.addLayout(buttonsLayout)

        self.setLayout(layout)

    def _externalMetricsFromInputs(self):
        """Metrics of the connected metrics inputs, without duplicates."""
        metrics = [
            metric
            for idx, input_type in sorted(self.curr_input_types.items())
            # Unconnected inputs are None, wrong types are reported by the
            # workflow validation
            if idx > 0 and isinstance(input_type, workflow_data_types.WfMetricsDC)
            for metric in input_type.setMetrics or []
        ]
        return list(dict.fromkeys(metrics))

    def updatedInputTypes(self):
        # getattr: input 0 is None while unconnected and has no sizes if a
        # metrics output is connected (reported by the workflow validation)
        size_z = getattr(self.curr_input_types[0], 'SizeZ', None)
        if size_z is None:
            size_z, is_segm_3d = 1, True
        else:
            size_z = max(1, int(size_z))
            is_segm_3d = size_z > 1

        self.postProcessGroupbox.isSegm3D = is_segm_3d
        minObjSizeZ_SB = self.postProcessGroupbox.minObjSizeZ_SB
        # Not below the confirmed value (kept; 2D segmentations ignore it)
        minObjSizeZ_SB.setMaximum(max(size_z, minObjSizeZ_SB.spinBox.value()))
        minObjSizeZ_SB.setDisabled(not is_segm_3d)

        self.postProcessGroupbox.updateExternalMetrics(
            self._externalMetricsFromInputs()
        )

    def hasInvalidContent(self):
        groupbox = self.postProcessGroupbox.selectedFeaturesDialog.groupbox
        return groupbox.hasInvalidExternalMetrics(blink_on_invalid=True)

    def cancel_cb(self):
        self.cancel = True
        self.sigCancelClicked.emit()
        self.hide()

    def closeEvent(self, event):
        """Treat window close (X) as cancel."""
        self.cancel = True
        self.sigCancelClicked.emit()
        super().closeEvent(event)

    def getContent(self):
        groupbox = self.postProcessGroupbox.selectedFeaturesDialog.groupbox
        return {
            'kwargs': self.postProcessGroupbox.kwargs(),
            'selected_features_range': self.postProcessGroupbox.selectedFeaturesRange(),
            'selected_features_group': groupbox.selectedFeaturesGroup(),
        }

    def setContent(self, content):
        self.postProcessGroupbox.restoreFromKwargs(content['kwargs'])
        groupbox = self.postProcessGroupbox.selectedFeaturesDialog.groupbox
        groupbox.setSelectedFeaturesRange(
            content['selected_features_range'],
            content['selected_features_group'],
        )

    def ok_cb(self):
        self.cancel = False
        self.sigOkClicked.emit()
        self.hide()
