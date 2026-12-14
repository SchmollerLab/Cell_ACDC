"""Workflow GUI dialogs of the image processing cards (combine channels,
pre-processing, z-stack manipulation, cropping).
"""
import ast
import logging
import os
import traceback
import json

import pandas as pd
from qtpy.QtWidgets import (
    QVBoxLayout, QLabel, QComboBox, QHBoxLayout, QPushButton, QSpinBox,
)
from qtpy.QtCore import Signal
from qtpy.compat import getopenfilename

from cellacdc import qutils, config, _types
from cellacdc.myutils import filesystem, segm_models
from cellacdc.shared.dialogs import (
    base as dialogs_base, preprocessing as dialogs_preprocessing,
)
from cellacdc.shared.widgets import push_buttons as widgets_push_buttons
from .. import data_types as workflow_data_types

# Default for dialogs created without the window's logger (card previews)
_logger = logging.getLogger(__name__)


def _castStepKwargs(method, kwargs):
    """Parameters of the pre-processing step `method` read from an INI
    recipe (written as `str(value)`), cast to the function's types."""
    function = config.PREPROCESS_MAPPER[method]['function']
    argspecs = {
        argspec.name: argspec
        for argspec in segm_models.get_function_argspec(function)
    }
    typed_kwargs = {}
    for name, text in kwargs.items():
        _type = getattr(argspecs.get(name), 'type', str)
        if _type is bool:
            # bool('False') is True
            value = config.ConfigParser.BOOLEAN_STATES[text.lower()]
        elif _type in (int, float):
            value = _type(text)
        elif _type is _types.Vector:
            # A number or a tuple
            value = ast.literal_eval(text)
        else:
            # Text and choices (e.g. 'True' of BaSiCpy `timelapse`)
            value = text
        typed_kwargs[name] = value
    return typed_kwargs


class CombineChannelsSetupDialogWorkflow(dialogs_preprocessing.CombineChannelsSetupDialog):
    """Dialog for combining and manipulating image channels in the workflow.
    
    Extends CombineChannelsSetupDialog to work within the workflow system.
    Emits signals when OK/Cancel buttons are clicked without channel names,
    and dynamically updates inputs/outputs based on the number of channels
    selected and operation parameters.
    
    Signals:
        sigOkClicked: Emitted when the OK button is clicked.
        sigCancelClicked: Emitted when the Cancel button is clicked.
        sigNumStepsChanged: Emitted when the number of channels changes.
        sigSaveAsSegmCheckboxToggled: Emitted when the save mode is toggled.
    """
    sigOkClicked = Signal()
    sigCancelClicked = Signal()
    
    def __init__(self, parent=None, logger=_logger):
        super().__init__(channel_names=None, parent=parent, hideOnClosing=True)
        self.logger = logger
        
        self.mainLayout.addSpacing(20)

        qutils.hide_and_delete_layout(self.buttonsLayoutSaveGroup)
        qutils.hide_and_delete_layout(self.buttonsLayout)
        buttonsLayout = widgets_push_buttons.CancelOkButtonsLayout()
        self.buttonsLayout = buttonsLayout
        buttonsLayout.okButton.clicked.connect(self.ok_cb)
        buttonsLayout.cancelButton.clicked.connect(self.sigCancelClicked.emit)
        buttonsLayout.cancelButton.clicked.connect(self.cancelButtonClicked)
        
        self.mainLayout.addLayout(buttonsLayout)
        
    def cancelButtonClicked(self):
        """Handle cancel button click by hiding the dialog."""
        self.hide()

    def closeEvent(self, event):
        """Treat window close (X) as cancel."""
        self.sigCancelClicked.emit()
        super().closeEvent(event)
        
    def updatedInputTypes(self):
        """Handle when input types change and update the dialog UI accordingly.
        
        Updates checkboxes for binarization and normalization, and automatically
        validates the save as segmentation checkbox based on the updated input types
        and formula preview.
        """
        self.combineChannelsWidget.setBinarizeCheckableAndNorm()
        self.autoCheckSaveAsSegmCheckbox()

    def saveContent(self, path):
        """Save the current dialog settings to a file."""
        ext = '.json'
        if not path.endswith(ext):
            path += ext
        self.saveRecipe(filepath=path)
        
    def loadContent(self, path):
        """Load dialog settings from a file and update the UI."""
        ext = '.json'
        if not path.endswith(ext):
            path += ext
        self.show()
        with open(path, 'r') as f:
            content = json.load(f)
        self.setContent(content)
        self.ok_cb()  # To emit signals and update the workflow card state after loading
        self.hide()
        
    def ok_cb(self):
        """Handle OK button click by emitting the sigOkClicked signal and hiding the dialog."""
        self.sigOkClicked.emit()
        super().ok_cb(saveLastRecipe=False)  # Don't save to last recipe since this is just a workflow card dialog


class PreProcessSetupDialogWorkflow(dialogs_preprocessing.PreProcessRecipeDialog):
    sigOkClicked = Signal()
    sigCancelClicked = Signal()

    def __init__(self, parent=None, logger=_logger):
        super().__init__(parent=parent, hideOnClosing=True)
        self.logger = logger

        self.previewCheckbox.hide()
        self.applyCurrentFrameButton.hide()
        self.savePreprocButton.hide()
        
        self.mainLayout.addSpacing(20)

        qutils.hide_and_delete_layout(self.buttonsLayout)
        buttonsLayout = widgets_push_buttons.CancelOkButtonsLayout()
        self.buttonsLayout = buttonsLayout
        
        buttonsLayout.okButton.clicked.connect(self.ok_cb)
        buttonsLayout.cancelButton.clicked.connect(self.sigCancelClicked.emit)
        buttonsLayout.cancelButton.clicked.connect(self.cancelButtonClicked)
        
        self.mainLayout.addLayout(buttonsLayout)
    
    def ok_cb(self):
        recipe = self.recipe()
        if recipe is None:
            self.logger.info("No valid pre-processing steps configured. Please, add at least one step before confirming.")
            return
        self.sigOkClicked.emit()
        super().ok_cb()

    def cancelButtonClicked(self):
        """Handle cancel button click by hiding the dialog."""
        self.hide()

    def closeEvent(self, event):
        """Treat window close (X) as cancel."""
        self.sigCancelClicked.emit()
        super().closeEvent(event)

    def saveContent(self, path):
        """Save pre-processing recipe to disk."""
        ext = '.ini'
        if not path.endswith(ext):
            path += ext

        cp = self.recipeConfigPars()
        cp['acdc.preprocess.metadata'] = {
            'keep_input_data_type': str(self.keepInputDataTypeToggle.isChecked())
        }
        with open(path, 'w') as f:
            cp.write(f)

    def loadContent(self, path):
        """Load pre-processing recipe from disk and update card state."""
        ext = '.ini'
        if not path.endswith(ext):
            path += ext

        self.show()
        try:
            cp = config.ConfigParser()
            cp.read(path)

            preproc_config_pars = {
                section: cp[section]
                for section in cp.sections()
                if section.startswith('acdc.preprocess.step')
            }
            sorted_config_pars = (
                self.preProcessParamsWidget.sortStepsConfigPars(
                    preproc_config_pars
                )
            )
            recipe = []
            for section_items in sorted_config_pars.values():
                kwargs = dict(section_items)
                method = kwargs.pop('method')
                recipe.append({
                    'method': method,
                    'kwargs': _castStepKwargs(method, kwargs),
                })

            keep_input_dtype = cp.getboolean(
                'acdc.preprocess.metadata',
                'keep_input_data_type',
                fallback=True,
            )
            self.setContent({
                'recipe': recipe, 'keep_input_data_type': keep_input_dtype
            })
        except Exception as e:
            self.logger.info(f"Failed to load content from {path}: {e}")
            traceback.print_exc()

        self.ok_cb()  # Emit update signal and refresh workflow card preview.
        self.hide()
        
    def setContent(self, content):
        """Set dialog content from in-memory recipe content."""
        recipe = content['recipe'] # cannot sort, trust that list order is correct!
        keep_input_data_type = bool(content['keep_input_data_type'])
        clean_recipe = []
        for step in recipe:
            step_copy = dict(step)
            step_copy.pop('keep_input_data_type', None)
            clean_recipe.append(step_copy)

        ini_items = config.preprocess_recipe_to_ini_items(clean_recipe)
        self.preProcessParamsWidget.loadRecipe(ini_items)
        # loadRecipe only pre-fills the steps' parameter dialogs: without
        # step_kwargs, OK and saving asked to set every step again
        stepsWidgets = self.preProcessParamsWidget.stepsWidgets
        for step_n, step in enumerate(clean_recipe, start=1):
            # An unknown method leaves the selector on another step
            if stepsWidgets[step_n]['selector'].currentText() != step['method']:
                continue
            stepsWidgets[step_n]['step_kwargs'] = dict(step['kwargs'])
        self.keepInputDataTypeToggle.setChecked(keep_input_data_type)

    def getContent(self):
        """Return current dialog content as in-memory recipe payload.

        Read from the steps, not with `recipe()`, which runs the steps' init
        functions (BaSiCpy pip-installs its dependencies): the content is
        read at every undo snapshot of the workflow.
        """
        recipe = [
            {
                'method': stepWidgets['selector'].currentText(),
                'kwargs': stepWidgets.get('step_kwargs'),
            }
            for stepWidgets in self.preProcessParamsWidget.stepsWidgets.values()
        ]
        if any(step['kwargs'] is None for step in recipe):
            recipe = []
        return {
            'recipe': recipe,
            'keep_input_data_type': self.keepInputDataTypeToggle.isChecked(),
        }


class ZStackManipulationDialogWorkflow(dialogs_base.QBaseDialog):
    """Dialog for selecting z-stack conversion operations."""
    #TODO Need to add automatic loading from image folder
    sigOkClicked = Signal()
    sigCancelClicked = Signal()
    sigSetOutputs = Signal(dict)
    sigSelectionInvalid = Signal(str)
    sigSelectionValid = Signal()

    def __init__(self, parent=None, logger=_logger, posData=None):
        super().__init__(parent=parent)
        self.setWindowTitle('Z-stack manipulation')
        self.logger = logger
        self.pos_data = posData
        self.curr_input_types = {0: None}
        self._browse_source_file = ''
        self.z_stack_currently_selected = None

        layout = QVBoxLayout(self)

        expand_label = QLabel('Expand 2D to 3D:')
        self.expand2dTo3dSelector = QComboBox(self)
        self.expand2dTo3dSelector.addItem('Do not expand', 'none')
        self.expand2dTo3dSelector.addItem('Repeat single plane to stack', 'repeat')

        expand_slices_layout = QHBoxLayout()
        self.numExpandSlicesLabel = QLabel('Number of z-slices:')
        self.numExpandSlicesSpinbox = QSpinBox(self)
        self.numExpandSlicesSpinbox.setMinimum(2)
        self.numExpandSlicesSpinbox.setMaximum(9999)
        self.numExpandSlicesSpinbox.setValue(2)
        expand_slices_layout.addWidget(self.numExpandSlicesLabel)
        expand_slices_layout.addWidget(self.numExpandSlicesSpinbox)
        expand_slices_layout.addStretch(1)

        collapse_label = QLabel('Convert 3D to 2D:')
        self.collapse3dTo2dSelector = QComboBox(self)
        self.collapse3dTo2dSelector.addItem('Do not collapse', 'none')
        self.collapse3dTo2dSelector.addItem('Maximum projection', 'max')
        self.collapse3dTo2dSelector.addItem('Mean projection', 'mean')
        self.collapse3dTo2dSelector.addItem('Median projection', 'median')
        # 'single_plane_data_prep_loaded' added dynamically via _refreshFromLoadedFolderOption
        self.collapse3dTo2dSelector.addItem(
            'Single plane (data prep) with browse option',
            'single_plane_data_prep_browse'
        )
        self.collapse3dTo2dSelector.addItem(
            'Single plane from specified z-slice',
            'single_plane_z_slice'
        )

        single_plane_layout = QHBoxLayout()
        self.singlePlaneZSliceLabel = QLabel('Single plane z-slice:')
        single_plane_layout.addWidget(self.singlePlaneZSliceLabel)
        self.singlePlaneZSliceSpinbox = QSpinBox(self)
        self.singlePlaneZSliceSpinbox.setMinimum(1)
        self.singlePlaneZSliceSpinbox.setMaximum(1)
        single_plane_layout.addWidget(self.singlePlaneZSliceSpinbox)

        self.browseDataPrepSourceButton = QPushButton('Browse source...')
        self.browseDataPrepSourceButton.clicked.connect(self._browseDataPrepSource)
        single_plane_layout.addWidget(self.browseDataPrepSourceButton)
        self.singlePlaneLayout = single_plane_layout
        
        # add filename selector so when there are several filepaths in the data prep csv, user can choose which one to use for z-slice selection
        self.filename_selector = QComboBox(self)
        single_plane_layout.addWidget(self.filename_selector)
        # set minimum stretch for filename since its init to empty and would be super small
        single_plane_layout.setStretch(single_plane_layout.count() - 1, 1)
        
        layout.addWidget(expand_label)
        layout.addWidget(self.expand2dTo3dSelector)
        layout.addLayout(expand_slices_layout)
        layout.addWidget(collapse_label)
        layout.addWidget(self.collapse3dTo2dSelector)
        layout.addLayout(single_plane_layout)

        self.browseDataPrepSourcePathLabel = QLabel('Selected source: (none)')
        self.browseDataPrepSourcePathLabel.setWordWrap(True)
        layout.addWidget(self.browseDataPrepSourcePathLabel)

        self.selectedZSliceInfoLabel = QLabel('')
        self.selectedZSliceInfoLabel.setWordWrap(True)
        layout.addWidget(self.selectedZSliceInfoLabel)

        buttons_layout = widgets_push_buttons.CancelOkButtonsLayout()
        self.ok_button = buttons_layout.okButton
        self.cancel_button = buttons_layout.cancelButton
        self.ok_button.clicked.connect(self.ok_clicked)
        self.cancel_button.clicked.connect(self.cancel_clicked)
        layout.addLayout(buttons_layout)

        self.expand2dTo3dSelector.currentIndexChanged.connect(self._emitOutputType)
        self.expand2dTo3dSelector.currentIndexChanged.connect(
            self._updateExpandSlicesVisibility
            )
        self.collapse3dTo2dSelector.currentIndexChanged.connect(self._emitOutputType)
        self.collapse3dTo2dSelector.currentIndexChanged.connect(
            self._updateSinglePlaneControlsVisibility
        )
        self.collapse3dTo2dSelector.currentIndexChanged.connect(
            self._emitSelectionValidity
        )
        self.singlePlaneZSliceSpinbox.valueChanged.connect(self._emitSelectionValidity)
        self.singlePlaneZSliceSpinbox.valueChanged.connect(self._updateSelectedZSliceLabel)
        self.filename_selector.currentIndexChanged.connect(self._emitSelectionValidity)
        self.filename_selector.currentIndexChanged.connect(self._updateSelectedZSliceLabel)

        self._refreshFromLoadedFolderOption(posData)
        self._updateSinglePlaneControlsVisibility()
        self._updateExpandSlicesVisibility()
        self._updateBrowseSourcePathLabel()
        self._updateSelectorStates()
        self._updateSelectedZSliceLabel()

    def _selectedExpandMode(self):
        return self.expand2dTo3dSelector.currentData()

    def _selectedCollapseMode(self):
        return self.collapse3dTo2dSelector.currentData()

    def _usesSinglePlane(self):
        return self._selectedCollapseMode() in (
            'single_plane_z_slice'
        )

    def _updateSinglePlaneControlsVisibility(self):
        show_single_plane = self._usesSinglePlane()
        self.singlePlaneZSliceLabel.setVisible(show_single_plane)
        self.singlePlaneZSliceSpinbox.setVisible(show_single_plane)
        show_browse = self._selectedCollapseMode() == 'single_plane_data_prep_browse'
        self.browseDataPrepSourceButton.setVisible(show_browse)
        self.browseDataPrepSourcePathLabel.setVisible(show_browse)
        self.filename_selector.setVisible(show_browse)
        self._updateSelectedZSliceLabel()

    def _updateExpandSlicesVisibility(self):
        show = self._selectedExpandMode() != 'none'
        self.numExpandSlicesLabel.setVisible(show)
        self.numExpandSlicesSpinbox.setVisible(show)

    def _updateBrowseSourcePathLabel(self):
        selected = str(self._browse_source_file or '').strip()
        if selected:
            self.browseDataPrepSourcePathLabel.setText(f'Selected source: {selected}')
        else:
            self.browseDataPrepSourcePathLabel.setText('Selected source: (none)')

    def _updateSelectedZSliceLabel(self):
        mode = self._selectedCollapseMode()
        if mode == 'single_plane_z_slice':
            val = self.singlePlaneZSliceSpinbox.value()
            max_z = self._maxZFromInput()
            self.selectedZSliceInfoLabel.setText(f'Selected z-slice: {val} / {max_z}')
            self.selectedZSliceInfoLabel.setVisible(True)
            self.z_stack_currently_selected = val
        elif mode == 'single_plane_data_prep_browse':
            source = self._browse_source_file
            selected_filename = self.filename_selector.currentText()
            if source and os.path.isfile(source) and selected_filename:
                try:
                    df = pd.read_csv(source)
                    rows = df[df['filename'] == selected_filename]
                    z_vals = None
                    for col in ('z_slice_used_dataPrep', 'z_slice_used_gui'):
                        if col not in rows.columns:
                            continue
                        vals = pd.to_numeric(rows[col], errors='coerce').dropna().astype(int)
                        if not vals.empty:
                            z_vals = vals.tolist()
                            break
                    if z_vals is not None:
                        max_z = self._maxZFromInput()
                        if len(z_vals) == 1:
                            text = f'Z-slice from source: {z_vals[0]} / {max_z}'
                        else:
                            text = f'Z-slices from source: {z_vals[0]}\u2013{z_vals[-1]} ({len(z_vals)} frames) / {max_z}'
                        self.selectedZSliceInfoLabel.setText(text)
                        self.selectedZSliceInfoLabel.setVisible(True)
                        self.z_stack_currently_selected = z_vals if len(z_vals) > 1 else z_vals[0]
                        return
                except Exception:
                    pass
            self.selectedZSliceInfoLabel.setText('')
            self.selectedZSliceInfoLabel.setVisible(False)
            self.z_stack_currently_selected = None
        elif mode == 'single_plane_data_prep_loaded':
            self.selectedZSliceInfoLabel.setText('Z-slice: from loaded data prep')
            self.selectedZSliceInfoLabel.setVisible(True)
            self.z_stack_currently_selected = None
        else:
            self.selectedZSliceInfoLabel.setText('')
            self.selectedZSliceInfoLabel.setVisible(False)
            self.z_stack_currently_selected = None

    def _maxZFromInput(self):
        in_type = self.curr_input_types.get(0)
        size_z = getattr(in_type, 'SizeZ', None) if workflow_data_types.is_workflow_data_class(in_type) else None
        if size_z is None:
            size_z = getattr(self.pos_data, 'SizeZ', None)
        if size_z is None:
            return 1
        try:
            return max(1, int(size_z))
        except Exception:
            return 1

    def _setSinglePlaneBounds(self, size_z=None):
        max_z = self._maxZFromInput() if size_z is None else max(1, int(size_z))
        self.singlePlaneZSliceSpinbox.setMaximum(max_z)
        if self.singlePlaneZSliceSpinbox.value() > max_z:
            self.singlePlaneZSliceSpinbox.setValue(max_z)

    def _ensureSegmInfo(self, pos_data):
        """Return True if pos_data has enough attributes to read/write segmInfo."""
        if pos_data is None:
            return False
        return (
            getattr(pos_data, 'segmInfo_df_csv_path', None) is not None
            and getattr(pos_data, 'filename', None) is not None
        )

    def _browseDataPrepSource(self):
        start_dir = getattr(self.pos_data, 'images_path', '') or ''
        if not start_dir:
            start_dir = filesystem.getMostRecentPath()

        # csv
        filepath = getopenfilename(
            parent=self,
            caption='Select data prep source file',
            basedir=start_dir,
            filters='CSV files (*.csv);;All Files (*)'
        )[0]
        if not filepath:
            return

        try:
            # Read the selected CSV directly and infer z-stack depth from
            # any z-slice columns that store zero-based slice indices.
            df = pd.read_csv(filepath)
            filenames = df['filename']
            # check if multiple filenames are present
            filenames_unique = filenames.unique()
            # add selector options for each unique filename if multiple are present
            self.filename_selector.clear()
            self.filename_selector.addItems(filenames_unique)
            self._browse_source_file = filepath
            self._updateBrowseSourcePathLabel()
            self._updateSelectedZSliceLabel()
            self._emitSelectionValidity()

        except Exception as err:
            self.logger.info(f'Failed loading browse source "{filepath}": {err}')

    def _computeOutputType(self):
        in_type = self.curr_input_types.get(0)
        if not workflow_data_types.is_workflow_data_class(in_type):
            return workflow_data_types.WfImageDC()

        type_name = workflow_data_types.workflow_type_name(in_type)
        size_t = getattr(in_type, 'SizeT', None)
        size_z = getattr(in_type, 'SizeZ', None)
        size_y = getattr(in_type, 'SizeY', None)
        size_x = getattr(in_type, 'SizeX', None)

        is_3d = size_z is not None and size_z > 1
        if is_3d:
            if self._selectedCollapseMode() != 'none':
                size_z = 1
        else:
            if self._selectedExpandMode() != 'none':
                    size_z = self.numExpandSlicesSpinbox.value()

        return workflow_data_types.make_workflow_data_class(
            type_name,
            SizeT=size_t,
            SizeZ=size_z,
            SizeY=size_y,
            SizeX=size_x,
        )

    def _emitOutputType(self):
        self.sigSetOutputs.emit({0: self._computeOutputType()})

    def _refreshFromLoadedFolderOption(self, hint_pos_data=None):
        """Add or remove the 'from loaded folder' item depending on loaded data."""
        key = 'single_plane_data_prep_loaded'
        idx = self.collapse3dTo2dSelector.findData(key)

        # Check loaded positions via parent, fall back to the hint passed directly
        has_valid = self._ensureSegmInfo(getattr(self.parent(), 'posData', None)) or self._ensureSegmInfo(hint_pos_data)

        if has_valid and idx == -1:
            # Insert right after 'median'
            after = self.collapse3dTo2dSelector.findData('median')
            self.collapse3dTo2dSelector.insertItem(
                after + 1,
                'Single plane (data prep) from loaded folder',
                key,
            )
        elif not has_valid and idx != -1:
            # If currently selected, reset to 'none' before removing
            if self.collapse3dTo2dSelector.currentData() == key:
                self.collapse3dTo2dSelector.setCurrentIndex(0)
            self.collapse3dTo2dSelector.removeItem(
                self.collapse3dTo2dSelector.findData(key)
            )

    def _updateSelectorStates(self):
        in_type = self.curr_input_types.get(0)
        size_z = getattr(in_type, 'SizeZ', None) if workflow_data_types.is_workflow_data_class(in_type) else None
        is_3d = size_z is not None and int(size_z) > 1
        # Collapse only makes sense for 3D input; expand only for 2D input
        self.collapse3dTo2dSelector.setEnabled(is_3d)
        self.expand2dTo3dSelector.setEnabled(not is_3d)

    def _zSliceOutOfBoundsMessage(self):
        """Return an error message if z-slice values in the browse CSV exceed input bounds."""
        max_z = self._maxZFromInput()
        source = self._browse_source_file
        if not (source and os.path.isfile(source)):
            return None
        try:
            df = pd.read_csv(source)
            selected_filename = self.filename_selector.currentText()
            rows = df[df['filename'] == selected_filename] if selected_filename else df
            for col in ('z_slice_used_dataPrep', 'z_slice_used_gui'):
                if col not in rows.columns:
                    continue
                z_vals = pd.to_numeric(rows[col], errors='coerce').dropna().astype(int)
                if z_vals.empty:
                    continue
                z_max_found = int(z_vals.max())
                # z_slice values are 0-indexed; valid range is 0 to SizeZ-1
                if z_max_found >= max_z:
                    return (
                        f'Z-slice index {z_max_found} (0-indexed) in the source file '
                        f'exceeds the input SizeZ ({max_z}). '
                        'Please, select a compatible source file or fix the input.'
                    )
                break
        except Exception:
            pass
        return None

    def _isSelectionValid(self):
        mode = self._selectedCollapseMode()
        if mode == 'single_plane_data_prep_browse':
            if not (self._browse_source_file and os.path.isfile(self._browse_source_file)):
                return False
            if self._zSliceOutOfBoundsMessage() is not None:
                return False
        elif mode == 'single_plane_z_slice':
            if self.singlePlaneZSliceSpinbox.value() > self._maxZFromInput():
                return False
        return True

    def _emitSelectionValidity(self):
        mode = self._selectedCollapseMode()
        if mode == 'single_plane_data_prep_browse':
            if not (self._browse_source_file and os.path.isfile(self._browse_source_file)):
                self.sigSelectionInvalid.emit(
                    'Browse mode is selected but no valid source file has been set. '
                    'Please, click "Browse source..." to select a data prep CSV file.'
                )
                return
            oob_msg = self._zSliceOutOfBoundsMessage()
            if oob_msg:
                self.sigSelectionInvalid.emit(oob_msg)
                return
        elif mode == 'single_plane_z_slice':
            max_z = self._maxZFromInput()
            val = self.singlePlaneZSliceSpinbox.value()
            if val > max_z:
                self.sigSelectionInvalid.emit(
                    f'Selected z-slice {val} exceeds input SizeZ ({max_z}). '
                    'Please, select a z-slice within the input range.'
                )
                return
        self.sigSelectionValid.emit()

    def updatedInputTypes(self):
        self._refreshFromLoadedFolderOption()
        self._updateSelectorStates()
        self._setSinglePlaneBounds()
        self._emitSelectionValidity()
        self._emitOutputType()

    def ok_clicked(self):
        if not self._isSelectionValid():
            self._emitSelectionValidity()
            return
        self._emitOutputType()
        self.sigOkClicked.emit()
        self.hide()

    def cancel_clicked(self):
        self.sigCancelClicked.emit()
        self.hide()

    def closeEvent(self, event):
        self.sigCancelClicked.emit()
        super().closeEvent(event)

    def getContent(self):
        single_plane_browse_values = None
        selected_filename = self.filename_selector.currentText() if self.filename_selector.count() > 0 else ''
        if selected_filename:
            csv = pd.read_csv(self._browse_source_file)
            rows = csv[csv['filename'] == selected_filename]
            for col in ('z_slice_used_dataPrep', 'z_slice_used_gui'):
                if col not in rows.columns:
                    continue
                z_vals = pd.to_numeric(rows[col], errors='coerce').dropna()
                if z_vals.empty:
                    continue
                # set the z slices to use
                single_plane_browse_values = z_vals.astype(int).tolist()
                break
            
        return {
            'expand_2d_to_3d': self._selectedExpandMode(),
            'collapse_3d_to_2d': self._selectedCollapseMode(),
            'single_plane_z_slice': int(self.singlePlaneZSliceSpinbox.value()),
            'single_plane_browse_source': self._browse_source_file,
            'single_plane_browse_values': single_plane_browse_values,
                'num_expand_slices': int(self.numExpandSlicesSpinbox.value()),
                'single_plane_browse_selected_filename': self.filename_selector.currentText(),
            'z_stack_currently_selected': self.z_stack_currently_selected,
        }

    def setContent(self, content):
        if not isinstance(content, dict):
            return

        expand_mode = content.get('expand_2d_to_3d', 'none')
        collapse_mode = content.get('collapse_3d_to_2d', 'none')
        single_plane_z_slice = int(content.get('single_plane_z_slice', 1) or 1)
        browse_source = str(content.get('single_plane_browse_source', '') or '')
        single_plane_browse_values = content.get('single_plane_browse_values', None)
        num_expand_slices = int(content.get('num_expand_slices', 2) or 2)
        selected_filename = str(content.get('single_plane_browse_selected_filename', '') or '')

        expand_idx = self.expand2dTo3dSelector.findData(expand_mode)
        if expand_idx >= 0:
            self.expand2dTo3dSelector.setCurrentIndex(expand_idx)

        collapse_idx = self.collapse3dTo2dSelector.findData(collapse_mode)
        if collapse_idx >= 0:
            self.collapse3dTo2dSelector.setCurrentIndex(collapse_idx)

        self.singlePlaneZSliceSpinbox.setValue(max(1, single_plane_z_slice))
        self.numExpandSlicesSpinbox.setValue(max(2, num_expand_slices))
        self._browse_source_file = browse_source
        self._updateBrowseSourcePathLabel()
        self._updateSinglePlaneControlsVisibility()
        self._updateExpandSlicesVisibility()

        # Repopulate filename_selector from the stored CSV
        if browse_source and os.path.isfile(browse_source):
            try:
                df = pd.read_csv(browse_source)
                filenames_unique = df['filename'].unique()
                self.filename_selector.blockSignals(True)
                self.filename_selector.clear()
                self.filename_selector.addItems(filenames_unique)
                self.filename_selector.blockSignals(False)
                if selected_filename:
                    idx = self.filename_selector.findText(selected_filename)
                    if idx >= 0:
                        self.filename_selector.setCurrentIndex(idx)
            except Exception as err:
                self.logger.info(f'Failed repopulating filename selector from "{browse_source}": {err}')

    def saveContent(self, path):
        ext = '.json'
        if not path.endswith(ext):
            path += ext

        with open(path, 'w') as f:
            json.dump(self.getContent(), f, indent=2)

    def loadContent(self, path):
        ext = '.json'
        try:
            json_path = path if path.endswith(ext) else f'{path}{ext}'
            with open(json_path, 'r') as f:
                content = json.load(f)
            self.setContent(content)
        except Exception as err:
            self.logger.info(f'Failed to load z-stack card content from {path}: {err}')
            return

        self._emitOutputType()


class CropImagesDialogWorkflow(dialogs_base.QBaseDialog):
    """Dialog for selecting crop operations from data-prep metadata."""
    sigOkClicked = Signal()
    sigCancelClicked = Signal()
    sigSetOutputs = Signal(dict)
    sigSelectionInvalid = Signal(str)
    sigSelectionValid = Signal()

    def __init__(self, parent=None, logger=_logger, posData=None):
        super().__init__(parent=parent)
        self.setWindowTitle('Crop images')
        self.logger = logger
        self._default_pos_data = posData
        self.curr_input_types = {0: None}
        self._crop_browse_source_file = ''
        self._crop_browse_source_df = None
        self._pending_selected_roi_id = None
        self._current_roi_source_key = None
        self.current_roi_coords = None

        layout = QVBoxLayout(self)

        crop_label = QLabel('Crop source:')
        self.cropImagesSelector = QComboBox(self)
        self.cropImagesSelector.addItem('Do not crop', 'none')
        # 'crop_data_prep_loaded' added dynamically via _refreshCropFromLoadedFolderOption
        self.cropImagesSelector.addItem(
            'Use crop from browsed source',
            'crop_data_browse'
        )

        crop_controls_layout = QHBoxLayout()
        self.browseCropSourceButton = QPushButton('Browse crop source...')
        self.browseCropSourceButton.clicked.connect(self._browseCropDataPrepSource)
        crop_controls_layout.addWidget(self.browseCropSourceButton)
        crop_controls_layout.addStretch(1)

        layout.addWidget(crop_label)
        layout.addWidget(self.cropImagesSelector)
        layout.addLayout(crop_controls_layout)

        self.browseCropSourcePathLabel = QLabel('Selected source: (none)')
        self.browseCropSourcePathLabel.setWordWrap(True)
        layout.addWidget(self.browseCropSourcePathLabel)

        roi_layout = QHBoxLayout()
        self.roiSelectorLabel = QLabel('ROI:')
        roi_layout.addWidget(self.roiSelectorLabel)
        self.roiSelector = QComboBox(self)
        self.roiSelector.currentIndexChanged.connect(self._onRoiSelectionChanged)
        self.roiSelector.setDisabled(True)
        roi_layout.addWidget(self.roiSelector)
        layout.addLayout(roi_layout)

        self.roiInfoLabel = QLabel('')
        self.roiInfoLabel.setVisible(False)
        layout.addWidget(self.roiInfoLabel)

        buttons_layout = widgets_push_buttons.CancelOkButtonsLayout()
        self.ok_button = buttons_layout.okButton
        self.cancel_button = buttons_layout.cancelButton
        self.ok_button.clicked.connect(self.ok_clicked)
        self.cancel_button.clicked.connect(self.cancel_clicked)
        layout.addLayout(buttons_layout)

        self.cropImagesSelector.currentIndexChanged.connect(self._emitOutputType)
        self.cropImagesSelector.currentIndexChanged.connect(
            self._updateBrowseControlsVisibility
        )
        self.cropImagesSelector.currentIndexChanged.connect(
            self._updateRoiSelectorOptions
        )

        self._refreshCropFromLoadedFolderOption(posData)
        self._updateBrowseControlsVisibility()
        self._updateCropBrowsePathLabel()
        self._updateRoiSelectorOptions()
        self._updateRoiInfoLabel()
        self._emitOutputType()

    def _selectedCropMode(self):
        return self.cropImagesSelector.currentData()

    def _updateBrowseControlsVisibility(self):
        show_browse = self._selectedCropMode() == 'crop_data_browse'
        self.browseCropSourceButton.setVisible(show_browse)
        self.browseCropSourcePathLabel.setVisible(show_browse)

    def _updateCropBrowsePathLabel(self):
        selected = str(self._crop_browse_source_file or '').strip()
        if selected:
            self.browseCropSourcePathLabel.setText(f'Selected source: {selected}')
        else:
            self.browseCropSourcePathLabel.setText('Selected source: (none)')

    def _currentPosData(self, hint_pos_data=None):
        if hint_pos_data is not None:
            return hint_pos_data

        parent = self.parent()
        parent_pos_data = getattr(parent, 'posData', None) if parent is not None else None
        if parent_pos_data is not None:
            return parent_pos_data

        return self._default_pos_data

    def _roiSourceKey(self):
        """Return a hashable identity for the current ROI data source."""
        mode = self._selectedCropMode()
        if mode == 'crop_data_prep_loaded':
            pos_data = self._currentPosData()
            return id(pos_data) if pos_data is not None else None
        if mode == 'crop_data_browse':
            return self._crop_browse_source_file or None
        return None

    def _resolveRoiSource(self):
        """Return the active ROI dataframe and ordered ROI IDs for the current mode."""
        mode = self._selectedCropMode()
        if mode == 'crop_data_prep_loaded':
            pos_data = self._currentPosData()
            roi_df = getattr(pos_data, 'dataPrep_ROIcoords', None) if pos_data is not None else None
        elif mode == 'crop_data_browse':
            roi_df = self._crop_browse_source_df
        else:
            roi_df = None

        if roi_df is None or roi_df.empty or not isinstance(roi_df, pd.DataFrame):
            return None, []

        if isinstance(roi_df.index, pd.MultiIndex):
            roi_ids = roi_df.index.get_level_values(0).tolist()
        else:
            roi_ids = [0]

        # Preserve order while removing duplicates.
        return roi_df, list(dict.fromkeys(roi_ids))

    def _roiCoordsFromDataFrame(self, roi_df, roi_id=None):
        """Return a dict with the roi coordinates and crop size, or None."""
        if roi_df is None or roi_df.empty or not isinstance(roi_df, pd.DataFrame):
            return None

        if isinstance(roi_df.index, pd.MultiIndex):
            if roi_id is None:
                roi_id = roi_df.index.get_level_values(0).unique()[0]
            df_roi = roi_df.xs(roi_id, level=0)
        else:
            df_roi = roi_df

        if not isinstance(df_roi, pd.DataFrame) or 'value' not in df_roi.columns:
            return None

        x_left = int(float(df_roi.at['x_left', 'value']))
        x_right = int(float(df_roi.at['x_right', 'value']))
        y_top = int(float(df_roi.at['y_top', 'value']))
        y_bottom = int(float(df_roi.at['y_bottom', 'value']))
        return {
            'x_left': x_left, 'x_right': x_right,
            'y_top': y_top, 'y_bottom': y_bottom,
            'size_x': max(1, x_right - x_left),
            'size_y': max(1, y_bottom - y_top),
        }

    def _updateCurrentRoiCoords(self):
        roi_df, _ = self._resolveRoiSource()
        coords = self._roiCoordsFromDataFrame(
            roi_df,
            roi_id=self._selectedRoiId(),
        )
        self.current_roi_coords = coords
        return coords

    def _updateRoiInfoLabel(self):
        coords = self._updateCurrentRoiCoords()
        if coords is None:
            self.roiInfoLabel.setText('')
            self.roiInfoLabel.setVisible(False)
            return
        self.roiInfoLabel.setText(
            f'x: {coords["x_left"]}\u2013{coords["x_right"]},  '
            f'y: {coords["y_top"]}\u2013{coords["y_bottom"]}  '
            f'({coords["size_x"]} \u00d7 {coords["size_y"]} px)'
        )
        self.roiInfoLabel.setVisible(True)

    def _selectedRoiId(self):
        if not self.roiSelector.isVisible() or self.roiSelector.count() == 0:
            return None
        return self.roiSelector.currentData()

    def _updateRoiSelectorOptions(self, *_args):
        prev_roi_id = self._selectedRoiId()
        _, roi_ids = self._resolveRoiSource()

        self.roiSelector.blockSignals(True)
        self.roiSelector.clear()
        for roi_id in roi_ids:
            self.roiSelector.addItem(str(roi_id), roi_id)

        if roi_ids:
            selected_roi_id = self._pending_selected_roi_id
            if selected_roi_id is None and prev_roi_id in roi_ids:
                selected_roi_id = prev_roi_id
            if selected_roi_id not in roi_ids:
                selected_roi_id = roi_ids[0]

            idx = self.roiSelector.findData(selected_roi_id)
            if idx < 0:
                idx = 0
            self.roiSelector.setCurrentIndex(idx)
            self.roiSelector.setDisabled(False)
        else:
            self.roiSelector.setDisabled(True)

        self.roiSelector.blockSignals(False)
        self._pending_selected_roi_id = None
        self._updateRoiInfoLabel()

    def _cropShapeFromCurrentRoi(self):
        # Keep ROI coordinates in sync during upstream metadata propagation,
        # not only when the user changes comboboxes.
        coords = self._updateCurrentRoiCoords()
        if not coords:
            return None
        return coords['size_y'], coords['size_x']

    def _dataPrepROIcoordsPath(self, pos_data):
        if pos_data is None:
            return None
        roi_path = getattr(pos_data, 'dataPrepROI_coords_path', None)
        if roi_path:
            return roi_path

        images_path = getattr(pos_data, 'images_path', None)
        basename = getattr(pos_data, 'basename', None)
        if images_path and basename:
            return os.path.join(images_path, f'{basename}dataPrepROIs_coords.csv')
        return None

    def _dataPrepFreeRoiPath(self, pos_data):
        if pos_data is None:
            return None
        if hasattr(pos_data, 'dataPrepFreeRoiPath'):
            try:
                return pos_data.dataPrepFreeRoiPath()
            except Exception:
                pass

        images_path = getattr(pos_data, 'images_path', None)
        basename = getattr(pos_data, 'basename', None)
        if images_path and basename:
            return os.path.join(images_path, f'{basename}dataPrepFreeRoi.npz')
        return None

    def _hasDataPrepCrop(self, pos_data):
        if pos_data is None:
            return False

        roi_df = getattr(pos_data, 'dataPrep_ROIcoords', None)
        if roi_df is not None and not roi_df.empty:
            return True

        roi_path = self._dataPrepROIcoordsPath(pos_data)
        if roi_path and os.path.exists(roi_path):
            return True

        free_points = getattr(pos_data, 'dataPrepFreeRoiPoints', None)
        if free_points is not None and len(free_points) > 0:
            return True

        free_path = self._dataPrepFreeRoiPath(pos_data)
        return bool(free_path and os.path.exists(free_path))

    def _inputSpatialShape(self):
        in_type = self.curr_input_types.get(0)
        size_y = getattr(in_type, 'SizeY', None) if workflow_data_types.is_workflow_data_class(in_type) else None
        size_x = getattr(in_type, 'SizeX', None) if workflow_data_types.is_workflow_data_class(in_type) else None

        if size_y is None or size_x is None:
            current_pos_data = self._currentPosData()
            size_y = getattr(current_pos_data, 'SizeY', None)
            size_x = getattr(current_pos_data, 'SizeX', None)

        try:
            size_y = int(size_y) if size_y is not None else None
            size_x = int(size_x) if size_x is not None else None
        except Exception:
            return None

        if size_y is None or size_x is None:
            return None
        return max(1, size_y), max(1, size_x)

    def _isSelectedRoiCropWithinInput(self):
        coords = self._updateCurrentRoiCoords()
        if coords is None:
            return True

        input_shape = self._inputSpatialShape()
        if input_shape is None:
            return True

        input_y, input_x = input_shape
        x_left = int(coords['x_left'])
        x_right = int(coords['x_right'])
        y_top = int(coords['y_top'])
        y_bottom = int(coords['y_bottom'])

        return (
            x_left >= 0
            and y_top >= 0
            and x_right <= input_x
            and y_bottom <= input_y
            and x_right > x_left
            and y_bottom > y_top
        )

    def _warnIfSelectedRoiLargerThanInput(self):
        if self._isSelectedRoiCropWithinInput():
            return False

        coords = self._updateCurrentRoiCoords()
        crop_shape = self._cropShapeFromCurrentRoi()
        input_shape = self._inputSpatialShape()
        if coords is None or crop_shape is None or input_shape is None:
            return False

        crop_y, crop_x = crop_shape
        input_y, input_x = input_shape
        self.sigSelectionInvalid.emit(
            (
                'The selected ROI bounds '
                f'(x: {coords["x_left"]}-{coords["x_right"]}, '
                f'y: {coords["y_top"]}-{coords["y_bottom"]}) are not fully '
                f'within the current input bounds (x: 0-{input_x}, y: 0-{input_y}). '
                f'ROI size is ({crop_y} x {crop_x}). '
                'Please, select a different ROI or disable crop.'
            )
        )
        return True

    def _onRoiSelectionChanged(self, *_args):
        self._updateRoiInfoLabel()
        self._emitCropValidity()
        self._emitOutputType()

    def _browseCropDataPrepSource(self):
        start_dir = getattr(self._currentPosData(), 'images_path', '') or ''
        if not start_dir:
            start_dir = filesystem.getMostRecentPath()

        filepath = getopenfilename(
            parent=self,
            caption='Select crop source file',
            basedir=start_dir,
            filters='CSV files (*.csv);;All Files (*)'
        )[0]
        if not filepath:
            return

        self._crop_browse_source_file = filepath
        self._updateCropBrowsePathLabel()
        try:
            df = pd.read_csv(filepath)
            if 'roi_id' not in df.columns:
                df['roi_id'] = 0

            if 'description' not in df.columns or 'value' not in df.columns:
                raise ValueError(
                    'CSV must contain at least "description" and "value" columns.'
                )

            df = df.set_index(['roi_id', 'description'])
            self._crop_browse_source_df = df
        except Exception as err:
            self._crop_browse_source_df = None
            self.logger.info(f'Failed loading crop source "{filepath}": {err}')

        self._updateRoiSelectorOptions()
        self._emitOutputType()

    def _computeOutputType(self):
        in_type = self.curr_input_types.get(0)
        if not workflow_data_types.is_workflow_data_class(in_type):
            return workflow_data_types.WfImageDC()

        type_name = workflow_data_types.workflow_type_name(in_type)
        size_t = getattr(in_type, 'SizeT', None)
        size_z = getattr(in_type, 'SizeZ', None)
        size_y = getattr(in_type, 'SizeY', None)
        size_x = getattr(in_type, 'SizeX', None)

        crop_shape = self._cropShapeFromCurrentRoi()
        if crop_shape is not None and self._isSelectedRoiCropWithinInput():
            size_y, size_x = crop_shape

        return workflow_data_types.make_workflow_data_class(
            type_name,
            SizeT=size_t,
            SizeZ=size_z,
            SizeY=size_y,
            SizeX=size_x,
        )

    def _emitOutputType(self):
        self.sigSetOutputs.emit({0: self._computeOutputType()})

    def _refreshCropFromLoadedFolderOption(self, hint_pos_data=None):
        """Add or remove the crop item that pulls settings from loaded data."""
        key = 'crop_data_prep_loaded'
        idx = self.cropImagesSelector.findData(key)

        has_valid = self._hasDataPrepCrop(self._currentPosData(hint_pos_data))

        if has_valid and idx == -1:
            self.cropImagesSelector.insertItem(
                1,
                'Use crop from loaded image',
                key,
            )
        elif not has_valid and idx != -1:
            if self.cropImagesSelector.currentData() == key:
                self.cropImagesSelector.setCurrentIndex(0)
            self.cropImagesSelector.removeItem(self.cropImagesSelector.findData(key))

    def _emitCropValidity(self):
        if self._warnIfSelectedRoiLargerThanInput():
            return False
        self.sigSelectionValid.emit()
        return True

    def new_image_loaded(self, posData=None):
        if posData is not None:
            self._default_pos_data = posData
            if self._selectedCropMode() != 'crop_data_browse':
                self._crop_browse_source_df = None
        else:
            current_pos_data = self._currentPosData()
            if current_pos_data is not None:
                self._default_pos_data = current_pos_data
                if self._selectedCropMode() != 'crop_data_browse':
                    self._crop_browse_source_df = None

        self._refreshCropFromLoadedFolderOption(self._default_pos_data)
        self._updateRoiSelectorOptions()
        self._emitCropValidity()
        self._emitOutputType()

    def updatedInputTypes(self):
        self._refreshCropFromLoadedFolderOption()
        self._updateBrowseControlsVisibility()
        self._updateRoiSelectorOptions()
        self._emitCropValidity()
        self._emitOutputType()

    def ok_clicked(self):
        if not self._emitCropValidity():
            return

        self._emitOutputType()
        self.sigOkClicked.emit()
        self.hide()

    def cancel_clicked(self):
        self.sigCancelClicked.emit()
        self.hide()

    def closeEvent(self, event):
        self.sigCancelClicked.emit()
        super().closeEvent(event)

    def getContent(self):
        selected_roi_id = self._selectedRoiId()
        if selected_roi_id is not None:
            try:
                selected_roi_id = int(selected_roi_id)
            except Exception:
                pass

        return {
            'crop_images_mode': self._selectedCropMode(),
            'crop_browse_source': self._crop_browse_source_file,
            'selected_roi_id': selected_roi_id,
            'ROI_coords': self.current_roi_coords,
        }

    def setContent(self, content):
        if not isinstance(content, dict):
            return

        crop_images_mode = str(content.get('crop_images_mode', 'none') or 'none')
        crop_browse_source = str(content.get('crop_browse_source', '') or '')
        selected_roi_id = content.get('selected_roi_id', None)

        crop_idx = self.cropImagesSelector.findData(crop_images_mode)
        if crop_idx >= 0:
            self.cropImagesSelector.setCurrentIndex(crop_idx)
        self._crop_browse_source_file = crop_browse_source
        self._updateCropBrowsePathLabel()
        self._pending_selected_roi_id = selected_roi_id
        self._updateBrowseControlsVisibility()
        self._updateRoiSelectorOptions()

    def saveContent(self, path):
        ext = '.json'
        if not path.endswith(ext):
            path += ext

        with open(path, 'w') as f:
            json.dump(self.getContent(), f, indent=2)

    def loadContent(self, path):
        ext = '.json'
        try:
            json_path = path if path.endswith(ext) else f'{path}{ext}'
            with open(json_path, 'r') as f:
                content = json.load(f)
            self.setContent(content)
        except Exception as err:
            self.logger.info(f'Failed to load crop card content from {path}: {err}')
            return

        self._emitOutputType()
