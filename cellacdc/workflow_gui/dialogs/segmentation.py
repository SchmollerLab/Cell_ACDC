"""Workflow GUI dialogs of the segmentation, tracking and post-processing
cards (subclasses of the shared model and tracker parameter dialogs).
"""
import logging
import os
import traceback
import json
import io

from qtpy.QtWidgets import QVBoxLayout
from qtpy.QtCore import Signal

from cellacdc import config
from cellacdc.myutils import filesystem
from cellacdc.shared.dialogs import (
    base as dialogs_base, model_params as dialogs_model_params,
    tracker_params as dialogs_tracker_params,
)
from cellacdc.shared.widgets import push_buttons as widgets_push_buttons
from .. import data_types as workflow_data_types

# Default for dialogs created without the window's logger (card previews)
_logger = logging.getLogger(__name__)


class SegmModelParamsDialogWorkflow(dialogs_model_params.QDialogModelParams):
    sigOkClicked = Signal()
    sigCancelClicked = Signal()
    sigInputsChanged = Signal(dict)

    def __init__(self, *args, logger=_logger, **kwargs):
        kwargs.setdefault('hideOnClosing', True)
        super().__init__(*args, **kwargs)
        self.logger = logger

    def ok_cb(self, checked=False):
        super().ok_cb(checked)
        if self.cancel or self.isVisible():
            return
        self.sigOkClicked.emit()

    def cancel_cb(self, checked=False):
        self.cancel = True
        self.sigCancelClicked.emit()
        if self.hideOnClosing:
            self.hide()
            self._exit_local_loop_if_running()
            return
        super().cancel_cb(checked)

    def closeEvent(self, event):
        self.cancel = True
        self.sigCancelClicked.emit()
        super().closeEvent(event)

    def getContent(self):
        config_pars = self.getConfigPars(create_new=True)
        if hasattr(self, 'reduceMemUsageToggle'):
            section = f'{self.model_name}.additional_segm_params'
            option = self.reduceMemUsageToggle.label
            config_pars[section] = {
                option: str(self.reduceMemUsageToggle.isChecked())
            }

        ini_buffer = io.StringIO()
        config_pars.write(ini_buffer)
        return {
            'config_ini': ini_buffer.getvalue(),
        }

    def setContent(self, content):
        if not content:
            return

        config_ini = content.get('config_ini')
        if config_ini:
            cp = config.ConfigParser()
            cp.read_string(config_ini)
            self.loadPreprocRecipe(configPars=cp)
            self.loadLastSelection(
                f'{self.model_name}.init', self.init_argsWidgets, configPars=cp
            )
            self.loadLastSelection(
                f'{self.model_name}.segment', self.argsWidgets, configPars=cp
            )
            if self.extraArgsWidgets:
                self.loadLastSelection(
                    f'{self.model_name}.extra',
                    self.extraArgsWidgets,
                    configPars=cp,
                )
            self.loadLastSelectionPostProcess(configPars=cp)

            if hasattr(self, 'reduceMemUsageToggle'):
                section = f'{self.model_name}.additional_segm_params'
                option = self.reduceMemUsageToggle.label
                if cp.has_option(section, option):
                    self.reduceMemUsageToggle.setChecked(
                        cp.getboolean(section, option)
                    )

    def saveContent(self, path):
        ext = '.ini'
        if not path.endswith(ext):
            path += ext

        config_pars = self.getConfigPars(create_new=True)
        if hasattr(self, 'reduceMemUsageToggle'):
            section = f'{self.model_name}.additional_segm_params'
            option = self.reduceMemUsageToggle.label
            config_pars[section] = {
                option: str(self.reduceMemUsageToggle.isChecked())
            }

        with open(path, 'w') as f:
            config_pars.write(f)

    def loadContent(self, path):
        ext = '.ini'
        if not path.endswith(ext):
            path += ext

        self.show()
        try:
            cp = config.ConfigParser()
            cp.read(path)

            self.loadPreprocRecipe(configPars=cp)
            self.loadLastSelection(
                f'{self.model_name}.init', self.init_argsWidgets, configPars=cp
            )
            self.loadLastSelection(
                f'{self.model_name}.segment', self.argsWidgets, configPars=cp
            )
            if self.extraArgsWidgets:
                self.loadLastSelection(
                    f'{self.model_name}.extra',
                    self.extraArgsWidgets,
                    configPars=cp,
                )
            self.loadLastSelectionPostProcess(configPars=cp)

            if hasattr(self, 'reduceMemUsageToggle'):
                section = f'{self.model_name}.additional_segm_params'
                option = self.reduceMemUsageToggle.label
                if cp.has_option(section, option):
                    self.reduceMemUsageToggle.setChecked(
                        cp.getboolean(section, option)
                    )
        except Exception as e:
            self.logger.info(f'Failed to load content from {path}: {e}')
            traceback.print_exc()
            self.hide()
            return

        self.ok_cb()
        self.hide()
        
    def passInput2AsSecondChannelToggled_cb(self, checked):
        inputs = {0: workflow_data_types.WfImageDC()}
        if checked:
            inputs[1] = workflow_data_types.WfImageDC()

        self.sigInputsChanged.emit(inputs)


class TrackingModelParamsDialogWorkflow(SegmModelParamsDialogWorkflow):
    def __init__(self, *args, requiresInputImage=False, **kwargs):
        self.requiresInputImage = requiresInputImage
        super().__init__(*args, **kwargs)


class _BaseTrackerDialogWorkflow:
    sigOkClicked = Signal()
    sigCancelClicked = Signal()

    def _tryParentSaveContent(self, path):
        parent_save = getattr(super(), 'saveContent', None)
        if not callable(parent_save):
            return False
        try:
            parent_save(path)
            return True
        except TypeError:
            parent_save()
            return True

    def _tryParentLoadContent(self, path):
        parent_load = getattr(super(), 'loadContent', None)
        if not callable(parent_load):
            return False
        try:
            parent_load(path)
            return True
        except TypeError:
            parent_load()
            return True

    def _emitCancelledAndHide(self):
        self.cancel = True
        self.sigCancelClicked.emit()
        self.hide()

    def cancel_cb(self, checked=False):
        self._emitCancelledAndHide()

    def closeEvent(self, event):
        if getattr(self, 'cancel', True):
            self.sigCancelClicked.emit()
        super().closeEvent(event)

    def saveContent(self, path):
        if self._tryParentSaveContent(path):
            return

        ext = '.json'
        if not path.endswith(ext):
            path += ext

        with open(path, 'w') as f:
            json.dump(self.getContent(), f, indent=2)

    def loadContent(self, path):
        if self._tryParentLoadContent(path):
            self.ok_cb()
            self.hide()
            return

        ext = '.json'
        if not path.endswith(ext):
            path += ext

        self.show()
        try:
            with open(path, 'r') as f:
                content = json.load(f)
            self.setContent(content)
        except Exception as e:
            self.logger.info(f'Failed to load content from {path}: {e}')
            traceback.print_exc()
            self.hide()
            return

        self.ok_cb()
        self.hide()


class BayesianTrackerDialogWorkflow(_BaseTrackerDialogWorkflow, dialogs_tracker_params.BayesianTrackerParamsWin):
    sigOkClicked = Signal()
    sigCancelClicked = Signal()

    def __init__(self, parent=None, posData=None, logger=_logger):
        self.logger = logger
        self.requiresInputImage = True
        self.optional_inputs_n = {1: True}

        if posData is not None and hasattr(posData, 'img_data_shape') and posData.img_data_shape is not None:
            Y, X = posData.img_data_shape[-2:]
            if posData.isSegm3D:
                segm_shape = (posData.SizeZ, Y, X)
            else:
                segm_shape = (1, Y, X)
        else:
            segm_shape = (1, 512, 512)

        self._defaultSegmShape = segm_shape
        self._lastAutoVolumeText = None

        super().__init__(segm_shape, parent=parent, channels=None)
        self._lastAutoVolumeText = self.volumeLineEdit.text()

    def _volumeTextFromSegmShape(self, segm_shape):
        z, y, x = segm_shape
        volume_text = f'  (0, {x}), (0, {y})  '
        if z > 1:
            volume_text = f'{volume_text}, (0, {z})  '
        return volume_text

    def _segmShapeFromInputs(self):
        size_z, size_y, size_x = self._defaultSegmShape
        if hasattr(self, 'curr_input_types'):
            input_0 = self.curr_input_types.get(0)
            if input_0 is not None:
                input_size_z = getattr(input_0, 'SizeZ', None)
                input_size_y = getattr(input_0, 'SizeY', None)
                input_size_x = getattr(input_0, 'SizeX', None)
                if input_size_z is not None:
                    size_z = max(1, int(input_size_z))
                if input_size_y is not None:
                    size_y = int(input_size_y)
                if input_size_x is not None:
                    size_x = int(input_size_x)

        return (size_z, size_y, size_x)

    def _syncVolumeFromInputs(self):
        segm_shape = self._segmShapeFromInputs()
        new_auto_volume_text = self._volumeTextFromSegmShape(segm_shape)
        current_volume_text = self.volumeLineEdit.text()
        should_update = (
            not current_volume_text
            or self._lastAutoVolumeText is None
            or current_volume_text == self._lastAutoVolumeText
        )
        self._defaultSegmShape = segm_shape
        if should_update:
            self.volumeLineEdit.setText(new_auto_volume_text)
        self._lastAutoVolumeText = new_auto_volume_text

    def updatedInputTypes(self):
        self._syncVolumeFromInputs()

    def ok_cb(self, checked=False):
        super().ok_cb(checked=checked)
        if self.cancel or self.isVisible():
            return
        self.sigOkClicked.emit()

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
        content = content or {}
        self.modelPathLineEdit.setText(content.get('model_path', ''))
        self.features = list(content.get('features', []))
        self.verboseToggle.setChecked(bool(content.get('verbose', True)))
        self.optimizeToggle.setChecked(bool(content.get('optimize', True)))
        self.maxSearchRadiusSpinbox.setValue(
            int(content.get('max_search_radius', 50))
        )
        self.volumeLineEdit.setText(content.get('volume', self.volumeLineEdit.text()))
        self.stepSizeSpinbox.setValue(int(content.get('step_size', 100)))
        self.updateMethodCombobox.setCurrentText(
            content.get('update_method', 'EXACT')
        )


class CellACDCTrackerDialogWorkflow(_BaseTrackerDialogWorkflow, dialogs_tracker_params.CellACDCTrackerParamsWin):
    sigOkClicked = Signal()
    sigCancelClicked = Signal()

    def __init__(self, parent=None, logger=_logger):
        self.logger = logger
        self.requiresInputImage = False
        super().__init__(parent=parent)

    def ok_cb(self, checked=False):
        super().ok_cb(checked=checked)
        if self.cancel or self.isVisible():
            return
        self.sigOkClicked.emit()

    def getContent(self):
        return {
            'IoA_thresh': self.maxOverlapSpinbox.value(),
        }

    def setContent(self, content):
        content = content or {}
        self.maxOverlapSpinbox.setValue(float(content.get('IoA_thresh', 0.4)))


class DeltaTrackerDialogWorkflow(_BaseTrackerDialogWorkflow, dialogs_tracker_params.DeltaTrackerParamsWin):
    sigOkClicked = Signal()
    sigCancelClicked = Signal()

    def __init__(self, parent=None, posData=None, logger=_logger):
        self.logger = logger
        self.requiresInputImage = True
        super().__init__(posData=posData, parent=parent)
        self._hideOriginalImageSelection()

    def _hideOriginalImageSelection(self):
        params_layout = self.modelPathLineEdit.parentWidget().layout()
        for col in range(3):
            item = params_layout.itemAtPosition(0, col)
            if item is None:
                continue
            widget = item.widget()
            if widget is not None:
                widget.hide()

    def methodChanged(self, method):
        self.model_type = method

    def ok_cb(self, checked=False):
        self.cancel = False
        self.verbose = self.verboseToggle.isChecked()
        self.legacy = self.legacyToggle.isChecked()
        self.pickle = self.pickleToggle.isChecked()
        self.movie = self.movieToggle.isChecked()
        self.chamber = self.chamberToggle.isChecked()
        self.model_type = self.updateMethodCombobox.currentText()

        model_path = self.modelPathLineEdit.text().strip()
        self.model_path = os.path.normpath(model_path) if model_path else ''
        self.params = {
            'original_images_path': self.model_path,
            'verbose': self.verbose,
            'legacy': self.legacy,
            'pickle': self.pickle,
            'movie': self.movie,
            'model_type': self.model_type,
            'single mothermachine chamber': self.chamber,
        }

        self.hide()
        self.sigOkClicked.emit()

    def getContent(self):
        return {
            'model_type': self.updateMethodCombobox.currentText(),
            'single_mothermachine_chamber': self.chamberToggle.isChecked(),
            'verbose': self.verboseToggle.isChecked(),
            'legacy': self.legacyToggle.isChecked(),
            'pickle': self.pickleToggle.isChecked(),
            'movie': self.movieToggle.isChecked(),
        }

    def setContent(self, content):
        content = content or {}
        self.updateMethodCombobox.setCurrentText(
            content.get('model_type', '2D')
        )
        self.model_type = self.updateMethodCombobox.currentText()
        self.chamberToggle.setChecked(
            bool(content.get('single_mothermachine_chamber', True))
        )
        self.verboseToggle.setChecked(bool(content.get('verbose', True)))
        self.legacyToggle.setChecked(bool(content.get('legacy', False)))
        self.pickleToggle.setChecked(bool(content.get('pickle', False)))
        self.movieToggle.setChecked(bool(content.get('movie', False)))


class ThresholdSegmDialogWorkflow(dialogs_model_params.QDialogAutomaticThresholding):
    sigOkClicked = Signal()
    sigCancelClicked = Signal()

    def __init__(self, parent=None, logger=_logger):
        super().__init__(parent=parent, hide_on_close=True)
        self.logger = logger
        self.cancelButton.clicked.disconnect()
        self.cancelButton.clicked.connect(self.cancel_cb)
        self.okButton.clicked.connect(self.sigOkClicked.emit)
        
    def cancel_cb(self):
        self.sigCancelClicked.emit()
        self.hide()
        
    def updatedInputTypes(self):
        if not hasattr(self, 'curr_input_types') or 0 not in self.curr_input_types:
            return

        input_0 = self.curr_input_types[0]
        if input_0 is None:
            return

        size_z = getattr(input_0, 'SizeZ', None)
        is_input_3d = size_z is not None and size_z > 1
        self._set3DCheckboxEnabled(is_input_3d)
        
    def setContent(self, content):
        if not content:
            return

        if 'gauss_sigma' in content:
            self.sigmaGaussSpinbox.setValue(float(content['gauss_sigma']))

        threshold_method = content.get('threshold_method')
        if threshold_method:
            method = str(threshold_method)
            if method.startswith('threshold_'):
                method = method[10:].capitalize()
            self.threshMethodCombobox.setCurrentText(method)

        if self.segment3Dcheckbox is not None and 'segment_3D_volume' in content:
            if self.segment3Dcheckbox.isEnabled():
                self.segment3Dcheckbox.setChecked(bool(content['segment_3D_volume']))
            elif self.segmentSliceBySliceCheckbox is not None:
                self.segmentSliceBySliceCheckbox.setChecked(True)

        self.getContent()

    def saveContent(self, path):
        ext = '.ini'
        if not path.endswith(ext):
            path += ext

        content = self.getContent()
        cp = config.ConfigParser()
        cp['thresholding.segment'] = {
            'gauss_sigma': str(content.get('gauss_sigma', 1.0)),
            'threshold_method': str(content.get('threshold_method', 'threshold_otsu')),
            'segment_3D_volume': str(bool(content.get('segment_3D_volume', False))),
        }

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
            section = cp['thresholding.segment'] if cp.has_section('thresholding.segment') else {}
            self.setContent(section)
        except Exception as e:
            self.logger.info(f'Failed to load content from {path}: {e}')
            traceback.print_exc()
            self.hide()
            return

        self.cancel = False
        self.getContent()
        self.sigOkClicked.emit()
        self.hide()


class PostProcessSegmDialogWorkflow(dialogs_base.QBaseDialog):
    sigOkClicked = Signal()
    sigCancelClicked = Signal()
    sigValueChanged = Signal(object, object)
    sigInputsChanged = Signal(dict)  # Emit updated input types when they change

    def __init__(self, posData, parent=None, logger=_logger):
        super().__init__(parent=parent)
        self.cancel = True
        self.logger = logger
        self.curr_input_types = {}
        self.optional_inputs_n = {1: True}  # metrics input is optional

        # In workflow "proceed without" mode posData can be None.
        # Build a minimal fallback so PostProcessSegmParams can initialize.
        posData = filesystem.utilClass()
        posData.SizeZ = 1
        posData.isSegm3D = True
        posData.user_ch_name = 'Input 0'
        self._postprocess_posData = posData

        self.setWindowTitle('Post-process segmentation parameters')

        self.postProcessGroupbox = dialogs_model_params.PostProcessSegmParams(
            'Post-processing parameters', self._postprocess_posData,
            useSliders=True,
            parent=self,
            external_metrics=[],
        )
        self._syncPostProcessMetadataFromInputs()
        self.postProcessGroupbox.valueChanged.connect(self.valueChanged)
        self.postProcessGroupbox.sigNumberChannelsRequested.connect(self.setInputs_cb)
        layout = QVBoxLayout(self)
        layout.addWidget(self.postProcessGroupbox)
        layout.addSpacing(10)

        buttonsLayout = widgets_push_buttons.CancelOkButtonsLayout()
        buttonsLayout.okButton.clicked.connect(self.ok_cb)
        buttonsLayout.cancelButton.clicked.connect(self.cancel_cb)
        layout.addLayout(buttonsLayout)

        self.setLayout(layout)

    def _externalMetricsFromInputs(self):
        metrics = []
        for idx in sorted(self.curr_input_types):
            if idx == 0:
                continue
            input_type = self.curr_input_types[idx]
            if not isinstance(input_type, workflow_data_types.WfMetricsDC):
                continue
            input_metrics = input_type.setMetrics or []
            for metric in input_metrics:
                if isinstance(metric, str):
                    metrics.append(metric)

        # Preserve order while removing duplicates.
        return list(dict.fromkeys(metrics))

    def _syncPostProcessMetadataFromInputs(self):
        size_z = getattr(self._postprocess_posData, 'SizeZ', 1) or 1
        is_segm_3d = bool(getattr(self._postprocess_posData, 'isSegm3D', False))
        channel_name = getattr(self._postprocess_posData, 'user_ch_name', 'Input 0')

        input_0 = self.curr_input_types.get(0)
        if input_0 is not None:
            input_size_z = getattr(input_0, 'SizeZ', None)
            if input_size_z is not None:
                size_z = max(1, int(input_size_z))
                is_segm_3d = size_z > 1
                channel_name = 'Input 0'

        self.postProcessGroupbox.channelName = channel_name
        self.postProcessGroupbox.isSegm3D = is_segm_3d

        min_obj_size_z_widget = getattr(self.postProcessGroupbox, 'minObjSizeZ_SB', None)
        if hasattr(min_obj_size_z_widget, 'setMaximum'):
            min_obj_size_z_widget.setMaximum(size_z)
            if not is_segm_3d and hasattr(min_obj_size_z_widget, 'setValue'):
                min_obj_size_z_widget.setValue(0)
            if hasattr(min_obj_size_z_widget, 'setDisabled'):
                min_obj_size_z_widget.setDisabled(not is_segm_3d)

    def updatedInputTypes(self):
        self._syncPostProcessMetadataFromInputs()
        external_metrics = self._externalMetricsFromInputs()
        self.postProcessGroupbox.updateExternalMetrics(external_metrics)

    def setInputs_cb(self, number_inputs):
        """Handle when required metric inputs change and update accepted inputs."""
        inputs = {0: workflow_data_types.WfSegmDC()}  # first is segmentation
        inputs.update({n: workflow_data_types.WfMetricsDC() for n in range(1, number_inputs+1)})
        self.sigInputsChanged.emit(inputs)

    def _setCheckableRangeValue(self, range_widgets, value):
        is_checked = value is not None
        range_widgets.checkbox.setChecked(is_checked)
        if is_checked:
            range_widgets.spinbox.setValue(value)

    def _restoreSelectedFeatures(self, selected_features_range, selected_features_group):
        groupbox = self.postProcessGroupbox.selectedFeaturesDialog.groupbox
        groupbox.resetFields()

        items = list((selected_features_range or {}).items())
        if not items:
            return

        while len(groupbox.selectors) < len(items):
            groupbox.addFeatureField()

        while len(groupbox.selectors) > len(items):
            groupbox.selectors[-1].delButton.click()

        for selector, (feature_name, feature_range) in zip(groupbox.selectors, items):
            selector.setText(feature_name)

            feature_group = (selected_features_group or {}).get(feature_name)
            if feature_group is not None:
                selector.featureGroup = feature_group

            if isinstance(feature_range, (list, tuple)) and len(feature_range) >= 2:
                low_val, high_val = feature_range[0], feature_range[1]
            else:
                low_val, high_val = None, None

            self._setCheckableRangeValue(selector.lowRangeWidgets, low_val)
            self._setCheckableRangeValue(selector.highRangeWidgets, high_val)

    def hasInvalidContent(self):
        groupbox = self.postProcessGroupbox.selectedFeaturesDialog.groupbox
        return groupbox.hasInvalidExternalMetrics(blink_on_invalid=True)

    def valueChanged(self, value):
        self.sigValueChanged.emit(None, None)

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
        content = content or {}
        kwargs = content.get('kwargs') or {}
        selected_features_range = content.get('selected_features_range') or {}
        selected_features_group = content.get('selected_features_group') or {}

        self.postProcessGroupbox.restoreFromKwargs(kwargs)
        self._restoreSelectedFeatures(
            selected_features_range=selected_features_range,
            selected_features_group=selected_features_group,
        )

    def saveContent(self, path):
        ext = '.json'
        if not path.endswith(ext):
            path += ext

        with open(path, 'w') as f:
            json.dump(self.getContent(), f, indent=2)

    def loadContent(self, path):
        ext = '.json'
        if not path.endswith(ext):
            path += ext

        self.show()
        try:
            with open(path, 'r') as f:
                content = json.load(f)
            self.setContent(content)
        except Exception as e:
            self.logger.info(f"Failed to load content from {path}: {e}")
            traceback.print_exc()
            self.hide()
            return

        self.ok_cb()
        self.hide()

    def ok_cb(self):
        """Handle OK button click by emitting the sigOkClicked signal and hiding the dialog."""
        self.cancel = False
        self.sigOkClicked.emit()
        self.hide()
