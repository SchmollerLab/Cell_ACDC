"""Workflow GUI dialogs of the image processing cards (combine channels,
pre-processing, z-stack manipulation, cropping).
"""
import ast
import logging
import os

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
from . import content_files as workflow_dialogs_content_files

# Default for dialogs created without the window's logger (card previews)
_logger = logging.getLogger(__name__)


def _selectData(comboBox, data):
    # The saved item may be missing (e.g. a mode of an edited file)
    index = comboBox.findData(data)
    if index >= 0:
        comboBox.setCurrentIndex(index)


def _showItem(comboBox, show, index, text, data):
    """Insert (at `index`) or remove the item `data`. The current item is
    kept: the dialog reports it invalid (a confirmed choice must not turn
    silently into another one)."""
    current = comboBox.findData(data)
    # Moving the current item's index is no new choice of the user
    wasBlocked = comboBox.blockSignals(True)
    if show and current == -1:
        comboBox.insertItem(index, text, data)
    elif not show and current != -1 and comboBox.currentData() != data:
        comboBox.removeItem(current)
    comboBox.blockSignals(wasBlocked)


def _replaceButtonsWithCancelOk(dialog):
    """Replace the buttons of a shared pre-processing dialog by Cancel/OK:
    OK calls `ok_cb`, Cancel emits `sigCancelClicked` and hides the dialog."""
    dialog.mainLayout.addSpacing(20)
    qutils.hide_and_delete_layout(dialog.buttonsLayout)
    # `buttonsLayout` is the layout whose OK the formula check disables
    # (`CombineChannelsSetupDialog.setButtonsEnabled`)
    dialog.buttonsLayout = widgets_push_buttons.CancelOkButtonsLayout()
    dialog.buttonsLayout.okButton.clicked.connect(dialog.ok_cb)
    cancelButton = dialog.buttonsLayout.cancelButton
    cancelButton.clicked.connect(dialog.sigCancelClicked.emit)
    cancelButton.clicked.connect(dialog.hide)
    dialog.mainLayout.addLayout(dialog.buttonsLayout)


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


def _zSlicesUsed(csv_path, filename):
    """z-slices (0-based) that the data prep (else the GUI) used for the
    rows of `filename` (every row if empty) of the segmInfo table
    `csv_path`, or None."""
    df = pd.read_csv(csv_path)
    if filename:
        df = df[df['filename'] == filename]
    for col in ('z_slice_used_dataPrep', 'z_slice_used_gui'):
        if col not in df.columns:
            continue
        z_slices = pd.to_numeric(df[col], errors='coerce').dropna().astype(int)
        if not z_slices.empty:
            return z_slices.tolist()
    return None


def _roiCoords(roi_df, roi_id):
    """Bounds and size of the ROI `roi_id` of the data prep ROI table
    `roi_df` (index: roi_id, description)."""
    df_roi = roi_df.xs(roi_id, level=0)
    x_left, x_right, y_top, y_bottom = (
        int(float(df_roi.at[description, 'value']))
        for description in ('x_left', 'x_right', 'y_top', 'y_bottom')
    )
    return {
        'x_left': x_left, 'x_right': x_right,
        'y_top': y_top, 'y_bottom': y_bottom,
        'size_x': max(1, x_right - x_left),
        'size_y': max(1, y_bottom - y_top),
    }


def _hasDataPrepCrop(posData):
    if posData is None:
        return False
    roi_df = posData.dataPrep_ROIcoords
    roi_path = os.path.join(
        posData.images_path, f'{posData.basename}dataPrepROIs_coords.csv'
    )
    return (
        (roi_df is not None and not roi_df.empty)
        or os.path.exists(roi_path)
        or len(posData.dataPrepFreeRoiPoints) > 0
        or os.path.exists(posData.dataPrepFreeRoiPath())
    )


class CombineChannelsSetupDialogWorkflow(
        workflow_dialogs_content_files.JsonContentFile,
        dialogs_preprocessing.CombineChannelsSetupDialog
    ):
    """Combine channels dialog of the workflow card: Cancel/OK buttons that
    emit `sigCancelClicked`/`sigOkClicked`, the recipe saved as JSON."""
    sigOkClicked = Signal()
    sigCancelClicked = Signal()

    def __init__(self, parent=None):
        super().__init__(channel_names=None, parent=parent, hideOnClosing=True)
        qutils.hide_and_delete_layout(self.buttonsLayoutSaveGroup)
        _replaceButtonsWithCancelOk(self)

    def closeEvent(self, event):
        """Treat window close (X) as cancel."""
        self.sigCancelClicked.emit()
        super().closeEvent(event)

    def updatedInputTypes(self):
        self.combineChannelsWidget.setBinarizeCheckableAndNorm()
        self.autoCheckSaveAsSegmCheckbox()

    def ok_cb(self):
        self.sigOkClicked.emit()
        # Not the last recipe of the user: this is a workflow card
        super().ok_cb(saveLastRecipe=False)


class PreProcessSetupDialogWorkflow(dialogs_preprocessing.PreProcessRecipeDialog):
    sigOkClicked = Signal()
    sigCancelClicked = Signal()

    def __init__(self, parent=None, logger=_logger):
        super().__init__(parent=parent, hideOnClosing=True)
        self.logger = logger

        self.previewCheckbox.hide()
        self.applyCurrentFrameButton.hide()
        self.savePreprocButton.hide()
        _replaceButtonsWithCancelOk(self)

    def ok_cb(self):
        recipe = self.recipe()
        if recipe is None:
            self.logger.info("No valid pre-processing steps configured. Please, add at least one step before confirming.")
            return
        self.sigOkClicked.emit()
        super().ok_cb()

    def closeEvent(self, event):
        """Treat window close (X) as cancel."""
        self.sigCancelClicked.emit()
        super().closeEvent(event)

    def saveContent(self, path):
        """Save `getContent()` as an INI recipe (as `recipeConfigPars`,
        which runs the steps' init functions and refuses steps without
        parameters)."""
        content = self.getContent()
        cp = config.ConfigParser()
        ini_items = config.preprocess_recipe_to_ini_items(content['recipe'])
        for section, items in ini_items.items():
            cp[f'acdc.{section}'] = items
        cp['acdc.preprocess.metadata'] = {
            'keep_input_data_type': str(content['keep_input_data_type'])
        }
        ini_path = workflow_dialogs_content_files.withExt(path, '.ini')
        with open(ini_path, 'w') as f:
            cp.write(f)

    def loadContent(self, path):
        # The user may have edited the INI file: errors (e.g. a step that
        # this version does not have) are raised, the window logs them
        cp = config.ConfigParser()
        cp.read(workflow_dialogs_content_files.withExt(path, '.ini'))
        sorted_config_pars = self.preProcessParamsWidget.sortStepsConfigPars({
            section: cp[section]
            for section in cp.sections()
            if section.startswith('acdc.preprocess.step')
        })
        recipe = []
        for section_items in sorted_config_pars.values():
            kwargs = dict(section_items)
            method = kwargs.pop('method')
            recipe.append({
                'method': method,
                'kwargs': _castStepKwargs(method, kwargs),
            })
        content = {
            'recipe': recipe,
            'keep_input_data_type': cp.getboolean(
                'acdc.preprocess.metadata', 'keep_input_data_type',
                fallback=True,
            ),
        }
        # OK emits sigOkClicked: the card updates its preview. A card saved
        # without steps (e.g. restored by undo before its step was set):
        # OK would ask to set the default step, which the user never picked
        if recipe:
            accept = self.ok_cb
        else:
            self.logger.info(f'Pre-processing card without steps: "{path}"')
            accept = self.sigOkClicked.emit
        workflow_dialogs_content_files.applyAndAccept(
            self, lambda: self.setContent(content), accept
        )

    def setContent(self, content):
        recipe = content['recipe']  # In step order
        ini_items = config.preprocess_recipe_to_ini_items(recipe)
        self.preProcessParamsWidget.loadRecipe(ini_items)
        # loadRecipe only pre-fills the steps' parameter dialogs: without
        # step_kwargs, OK and saving asked to set every step again
        # The methods are the selector's items: `getContent` reads them
        # there, `loadContent` casts through PREPROCESS_MAPPER (KeyError on
        # an unknown step)
        stepsWidgets = self.preProcessParamsWidget.stepsWidgets
        for step_n, step in enumerate(recipe, start=1):
            stepsWidgets[step_n]['step_kwargs'] = dict(step['kwargs'])
        self.keepInputDataTypeToggle.setChecked(content['keep_input_data_type'])

    def getContent(self):
        """Read from the steps, not with `recipe()`, which runs the steps'
        init functions (BaSiCpy pip-installs its dependencies): the content
        is read at every undo snapshot of the workflow, also while a step
        has no parameters yet (added, or its method changed): such steps
        are left out, the others are kept.
        """
        recipe = [
            {
                'method': stepWidgets['selector'].currentText(),
                'kwargs': stepWidgets['step_kwargs'],
            }
            for stepWidgets in self.preProcessParamsWidget.stepsWidgets.values()
            if stepWidgets.get('step_kwargs') is not None
        ]
        return {
            'recipe': recipe,
            'keep_input_data_type': self.keepInputDataTypeToggle.isChecked(),
        }


class _InputSizesDialogWorkflow(
        workflow_dialogs_content_files.JsonContentFile,
        dialogs_base.QBaseDialog
    ):
    """Base of the z-stack and crop dialogs: their output type is the type
    connected to input 0 with other sizes, their content is saved as JSON.
    Subclasses implement `_computeOutputType`, `ok_clicked`, `getContent`
    and `setContent`.
    """
    sigOkClicked = Signal()
    sigCancelClicked = Signal()
    sigSetOutputs = Signal(dict)
    sigSelectionInvalid = Signal(str)
    sigSelectionValid = Signal()

    def __init__(self, title, parent=None, logger=_logger):
        super().__init__(parent=parent)
        self.setWindowTitle(title)
        self.logger = logger
        self.curr_input_types = {0: None}

    def _addCancelOkButtons(self, layout):
        buttons_layout = widgets_push_buttons.CancelOkButtonsLayout()
        self.ok_button = buttons_layout.okButton
        self.ok_button.clicked.connect(self.ok_clicked)
        buttons_layout.cancelButton.clicked.connect(self.cancel_clicked)
        layout.addLayout(buttons_layout)

    def _inputSizes(self):
        """Sizes of the type connected to input 0, None if unconnected."""
        in_type = self.curr_input_types.get(0)
        # Measurements (connected by mistake, the validation reports it)
        # have no sizes
        return {
            name: getattr(in_type, name, None)
            for name in ('SizeT', 'SizeZ', 'SizeY', 'SizeX')
        }

    def _outputType(self, **sizes):
        """The type of input 0 with `sizes` (an image if unconnected)."""
        in_type = self.curr_input_types.get(0)
        if not workflow_data_types.is_workflow_data_class(in_type):
            return workflow_data_types.WfImageDC()
        # The str of a type is its name
        return workflow_data_types.make_workflow_data_class(
            str(in_type), **{**self._inputSizes(), **sizes}
        )

    def _emitOutputType(self):
        self.sigSetOutputs.emit({0: self._computeOutputType()})

    def _accept(self):
        self._emitOutputType()
        self.sigOkClicked.emit()
        self.hide()

    def _getOpenCsvPath(self, caption, posData):
        """Path of the CSV file selected by the user, '' if cancelled."""
        if posData is None:
            basedir = filesystem.getMostRecentPath()
        else:
            basedir = posData.images_path
        return getopenfilename(
            parent=self,
            caption=caption,
            basedir=basedir,
            filters='CSV files (*.csv);;All Files (*)'
        )[0]

    def cancel_clicked(self):
        self.sigCancelClicked.emit()
        self.hide()

    def closeEvent(self, event):
        self.sigCancelClicked.emit()
        super().closeEvent(event)

    def loadContent(self, path):
        self.setContent(workflow_dialogs_content_files.readJson(path))
        self._emitOutputType()


class ZStackManipulationDialogWorkflow(_InputSizesDialogWorkflow):
    """Dialog for selecting z-stack conversion operations."""
    #TODO Need to add automatic loading from image folder

    def __init__(self, parent=None, logger=_logger, posData=None):
        super().__init__('Z-stack manipulation', parent=parent, logger=logger)
        self.pos_data = posData
        self._browse_source_file = ''
        self.z_stack_currently_selected = None

        layout = QVBoxLayout(self)

        self.expand2dTo3dSelector = QComboBox(self)
        self.expand2dTo3dSelector.addItem('Do not expand', 'none')
        self.expand2dTo3dSelector.addItem('Repeat single plane to stack', 'repeat')

        expand_slices_layout = QHBoxLayout()
        self.numExpandSlicesLabel = QLabel('Number of z-slices:')
        self.numExpandSlicesSpinbox = QSpinBox(self)
        self.numExpandSlicesSpinbox.setRange(2, 9999)
        expand_slices_layout.addWidget(self.numExpandSlicesLabel)
        expand_slices_layout.addWidget(self.numExpandSlicesSpinbox)
        expand_slices_layout.addStretch(1)

        self.collapse3dTo2dSelector = QComboBox(self)
        for text, mode in (
                ('Do not collapse', 'none'),
                ('Maximum projection', 'max'),
                ('Mean projection', 'mean'),
                ('Median projection', 'median'),
                # 'single_plane_data_prep_loaded' is inserted here by
                # _refreshFromLoadedFolderOption
                ('Single plane (data prep) with browse option',
                 'single_plane_data_prep_browse'),
                ('Single plane from specified z-slice', 'single_plane_z_slice'),
            ):
            self.collapse3dTo2dSelector.addItem(text, mode)

        single_plane_layout = QHBoxLayout()
        self.singlePlaneZSliceLabel = QLabel('Single plane z-slice:')
        single_plane_layout.addWidget(self.singlePlaneZSliceLabel)
        self.singlePlaneZSliceSpinbox = QSpinBox(self)
        self.singlePlaneZSliceSpinbox.setRange(1, 1)
        single_plane_layout.addWidget(self.singlePlaneZSliceSpinbox)

        self.browseDataPrepSourceButton = QPushButton('Browse source...')
        self.browseDataPrepSourceButton.clicked.connect(self._browseDataPrepSource)
        single_plane_layout.addWidget(self.browseDataPrepSourceButton)

        # The file of the browsed table whose z-slices are used
        self.filename_selector = QComboBox(self)
        # Stretch: empty at start, it would be tiny
        single_plane_layout.addWidget(self.filename_selector, 1)

        layout.addWidget(QLabel('Expand 2D to 3D:'))
        layout.addWidget(self.expand2dTo3dSelector)
        layout.addLayout(expand_slices_layout)
        layout.addWidget(QLabel('Convert 3D to 2D:'))
        layout.addWidget(self.collapse3dTo2dSelector)
        layout.addLayout(single_plane_layout)

        self.browseDataPrepSourcePathLabel = QLabel()
        self.browseDataPrepSourcePathLabel.setWordWrap(True)
        layout.addWidget(self.browseDataPrepSourcePathLabel)

        self.selectedZSliceInfoLabel = QLabel('')
        self.selectedZSliceInfoLabel.setWordWrap(True)
        layout.addWidget(self.selectedZSliceInfoLabel)

        self._addCancelOkButtons(layout)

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

        self._refreshFromLoadedFolderOption()
        self._updateSinglePlaneControlsVisibility()
        self._updateExpandSlicesVisibility()
        self._updateBrowseSourcePathLabel()
        self._updateSelectorStates()

    def _selectedExpandMode(self):
        return self.expand2dTo3dSelector.currentData()

    def _selectedCollapseMode(self):
        return self.collapse3dTo2dSelector.currentData()

    def _updateSinglePlaneControlsVisibility(self):
        mode = self._selectedCollapseMode()
        for widget in (self.singlePlaneZSliceLabel, self.singlePlaneZSliceSpinbox):
            widget.setVisible(mode == 'single_plane_z_slice')
        for widget in (
                self.browseDataPrepSourceButton,
                self.browseDataPrepSourcePathLabel,
                self.filename_selector,
            ):
            widget.setVisible(mode == 'single_plane_data_prep_browse')
        self._updateSelectedZSliceLabel()

    def _updateExpandSlicesVisibility(self):
        show = self._selectedExpandMode() != 'none'
        self.numExpandSlicesLabel.setVisible(show)
        self.numExpandSlicesSpinbox.setVisible(show)

    def _updateBrowseSourcePathLabel(self):
        self.browseDataPrepSourcePathLabel.setText(
            f'Selected source: {self._browse_source_file or "(none)"}'
        )

    def _browsedZSlices(self):
        """z-slices of the selected file of the browsed source, None if
        there are none or the source is missing or unreadable."""
        if not os.path.isfile(self._browse_source_file):
            return None
        try:
            return _zSlicesUsed(
                self._browse_source_file, self.filename_selector.currentText()
            )
        except Exception:  # The user's CSV may be malformed
            return None

    def _updateSelectedZSliceLabel(self):
        mode = self._selectedCollapseMode()
        text, selected = '', None
        if mode == 'single_plane_z_slice':
            selected = self.singlePlaneZSliceSpinbox.value()
            text = f'Selected z-slice: {selected} / {self._maxZFromInput()}'
        elif mode == 'single_plane_data_prep_loaded':
            text = 'Z-slice: from loaded data prep'
        elif (
                mode == 'single_plane_data_prep_browse'
                and self.filename_selector.currentText()
            ):
            z_slices = self._browsedZSlices()
            if z_slices:
                max_z = self._maxZFromInput()
                if len(z_slices) == 1:
                    selected = z_slices[0]
                    text = f'Z-slice from source: {selected} / {max_z}'
                else:
                    selected = z_slices
                    text = f'Z-slices from source: {z_slices[0]}–{z_slices[-1]} ({len(z_slices)} frames) / {max_z}'
        self.selectedZSliceInfoLabel.setText(text)
        self.selectedZSliceInfoLabel.setVisible(bool(text))
        self.z_stack_currently_selected = selected

    def _maxZFromInput(self):
        size_z = self._inputSizes()['SizeZ']
        if size_z is None:
            # Without data or metadata there is no SizeZ
            size_z = getattr(self.pos_data, 'SizeZ', None)
        return 1 if size_z is None else max(1, int(size_z))

    def _isInput3D(self):
        size_z = self._inputSizes()['SizeZ']
        return size_z is not None and size_z > 1

    def _browseDataPrepSource(self):
        filepath = self._getOpenCsvPath(
            'Select data prep source file', self.pos_data
        )
        if not filepath:
            return

        try:  # The user may select any file
            filenames = pd.read_csv(filepath)['filename'].unique()
            self.filename_selector.clear()
            self.filename_selector.addItems(filenames)
        except Exception as err:
            self.logger.info(f'Failed loading browse source "{filepath}": {err}')
            return

        self._browse_source_file = filepath
        self._updateBrowseSourcePathLabel()
        self._updateSelectedZSliceLabel()
        self._emitSelectionValidity()

    def _computeOutputType(self):
        if self._isInput3D():
            if self._selectedCollapseMode() == 'none':
                return self._outputType()
            return self._outputType(SizeZ=1)
        if self._selectedExpandMode() == 'none':
            return self._outputType()
        return self._outputType(SizeZ=self.numExpandSlicesSpinbox.value())

    def _hasLoadedSegmInfo(self):
        # The window loads the segmInfo.csv of its first Position (no
        # posData without images)
        posData = self.parent().posData
        return posData is not None and posData.segmInfo_df is not None

    def _refreshFromLoadedFolderOption(self, show=None):
        """Add or remove the 'from loaded folder' item depending on loaded
        data (`show`: add it anyway)."""
        if show is None:
            show = self._hasLoadedSegmInfo()
        _showItem(
            self.collapse3dTo2dSelector, show,
            # After 'median'
            self.collapse3dTo2dSelector.findData('median') + 1,
            'Single plane (data prep) from loaded folder',
            'single_plane_data_prep_loaded',
        )

    def _updateSelectorStates(self):
        # Collapse only makes sense for 3D input; expand only for 2D input
        is_3d = self._isInput3D()
        self.collapse3dTo2dSelector.setEnabled(is_3d)
        self.expand2dTo3dSelector.setEnabled(not is_3d)

    def _selectionError(self):
        """Message of an invalid selection, None if it is valid."""
        # Without a 3D input the collapse selector is disabled and its mode
        # ignored (`_computeOutputType`): an error would be a dead end
        if not self._isInput3D():
            return None
        mode = self._selectedCollapseMode()
        if mode == 'single_plane_data_prep_browse':
            if not os.path.isfile(self._browse_source_file):
                return (
                    'Browse mode is selected but no valid source file has been set. '
                    'Please, click "Browse source..." to select a data prep CSV file.'
                )
            z_slices = self._browsedZSlices()
            max_z = self._maxZFromInput()
            # z-slices are 0-based: valid range is 0 to SizeZ-1
            if z_slices and max(z_slices) >= max_z:
                return (
                    f'Z-slice index {max(z_slices)} (0-indexed) in the source file '
                    f'exceeds the input SizeZ ({max_z}). '
                    'Please, select a compatible source file or fix the input.'
                )
        elif mode == 'single_plane_z_slice':
            max_z = self._maxZFromInput()
            val = self.singlePlaneZSliceSpinbox.value()
            if val > max_z:
                return (
                    f'Selected z-slice {val} exceeds input SizeZ ({max_z}). '
                    'Please, select a z-slice within the input range.'
                )
        elif (
                mode == 'single_plane_data_prep_loaded'
                and not self._hasLoadedSegmInfo()
            ):
            return (
                'The loaded data has no z-slices selected in the data prep '
                'module (segmInfo.csv). Please, load data with a data prep '
                'z-slice or select another mode. '
                'Thank you for your patience!'
            )
        return None

    def _emitSelectionValidity(self):
        error = self._selectionError()
        if error is None:
            self.sigSelectionValid.emit()
        else:
            self.sigSelectionInvalid.emit(error)

    def updatedInputTypes(self):
        self._refreshFromLoadedFolderOption()
        self._updateSelectorStates()
        # Not below the z-slice: a confirmed z-slice above the input's SizeZ
        # (also while the sizes are unknown) is kept and reported invalid
        self.singlePlaneZSliceSpinbox.setMaximum(max(
            self._maxZFromInput(), self.singlePlaneZSliceSpinbox.value()
        ))
        self._emitSelectionValidity()
        self._emitOutputType()

    def new_image_loaded(self, posData):
        """The window loaded other experiment folders (`posData`, None
        without images)."""
        self.pos_data = posData
        self.updatedInputTypes()

    def ok_clicked(self):
        error = self._selectionError()
        if error is not None:
            self.sigSelectionInvalid.emit(error)
            return
        self._accept()

    def getContent(self):
        selected_filename = self.filename_selector.currentText()
        return {
            'expand_2d_to_3d': self._selectedExpandMode(),
            'collapse_3d_to_2d': self._selectedCollapseMode(),
            'single_plane_z_slice': self.singlePlaneZSliceSpinbox.value(),
            'single_plane_browse_source': self._browse_source_file,
            # None if the browsed table is gone or malformed (read at every
            # undo snapshot of the workflow)
            'single_plane_browse_values': (
                self._browsedZSlices() if selected_filename else None
            ),
            'num_expand_slices': self.numExpandSlicesSpinbox.value(),
            'single_plane_browse_selected_filename': selected_filename,
            'z_stack_currently_selected': self.z_stack_currently_selected,
        }

    def setContent(self, content):
        _selectData(
            self.expand2dTo3dSelector, content.get('expand_2d_to_3d', 'none')
        )
        # Also a 'from loaded folder' mode that the loaded data does not
        # have: kept and reported invalid
        self._refreshFromLoadedFolderOption(show=True)
        _selectData(
            self.collapse3dTo2dSelector, content.get('collapse_3d_to_2d', 'none')
        )
        self._refreshFromLoadedFolderOption()
        z_slice = content.get('single_plane_z_slice', 1)
        # The maximum follows the input (`updatedInputTypes`): a new dialog
        # (loaded workflow, undo) would clamp the z-slice to 1
        self.singlePlaneZSliceSpinbox.setMaximum(
            max(self.singlePlaneZSliceSpinbox.maximum(), z_slice)
        )
        self.singlePlaneZSliceSpinbox.setValue(z_slice)
        self.numExpandSlicesSpinbox.setValue(content.get('num_expand_slices', 2))
        browse_source = content.get('single_plane_browse_source', '')
        self._browse_source_file = browse_source
        self._updateBrowseSourcePathLabel()
        self._updateSinglePlaneControlsVisibility()
        self._updateExpandSlicesVisibility()

        if not os.path.isfile(browse_source):
            return
        # Repopulate filename_selector from the stored CSV (its signals
        # update the selected z-slices)
        try:  # The user's CSV may have changed
            filenames = pd.read_csv(browse_source)['filename'].unique()
            self.filename_selector.clear()
            self.filename_selector.addItems(filenames)
            self.filename_selector.setCurrentText(
                content.get('single_plane_browse_selected_filename', '')
            )
        except Exception as err:
            self.logger.info(f'Failed repopulating filename selector from "{browse_source}": {err}')


class CropImagesDialogWorkflow(_InputSizesDialogWorkflow):
    """Dialog for selecting crop operations from data-prep metadata."""

    def __init__(self, parent=None, logger=_logger, posData=None):
        # posData is not kept: the window's current one is read
        # (`_currentPosData`)
        super().__init__('Crop images', parent=parent, logger=logger)
        self._crop_browse_source_file = ''
        self._crop_browse_source_df = None
        self.current_roi_coords = None
        # The selected ROI id, kept while the source lacks it (e.g. no
        # images): a confirmed choice must not turn into ROI 0
        self._roi_id = None

        layout = QVBoxLayout(self)

        self.cropImagesSelector = QComboBox(self)
        self.cropImagesSelector.addItem('Do not crop', 'none')
        # 'crop_data_prep_loaded' is inserted here by
        # _refreshCropFromLoadedFolderOption
        self.cropImagesSelector.addItem(
            'Use crop from browsed source',
            'crop_data_browse'
        )

        crop_controls_layout = QHBoxLayout()
        self.browseCropSourceButton = QPushButton('Browse crop source...')
        self.browseCropSourceButton.clicked.connect(self._browseCropDataPrepSource)
        crop_controls_layout.addWidget(self.browseCropSourceButton)
        crop_controls_layout.addStretch(1)

        layout.addWidget(QLabel('Crop source:'))
        layout.addWidget(self.cropImagesSelector)
        layout.addLayout(crop_controls_layout)

        self.browseCropSourcePathLabel = QLabel()
        self.browseCropSourcePathLabel.setWordWrap(True)
        layout.addWidget(self.browseCropSourcePathLabel)

        roi_layout = QHBoxLayout()
        self.roiSelectorLabel = QLabel('ROI:')
        roi_layout.addWidget(self.roiSelectorLabel)
        self.roiSelector = QComboBox(self)
        self.roiSelector.currentIndexChanged.connect(self._onRoiSelectionChanged)
        roi_layout.addWidget(self.roiSelector)
        layout.addLayout(roi_layout)

        self.roiInfoLabel = QLabel('')
        self.roiInfoLabel.setVisible(False)
        layout.addWidget(self.roiInfoLabel)

        self._addCancelOkButtons(layout)

        self.cropImagesSelector.currentIndexChanged.connect(
            self._updateBrowseControlsVisibility
        )
        # Not connected directly: the signal's index would be `keepMissing`.
        # A source chosen by the user selects its first ROI if it lacks the
        # selected one; the output type is emitted once a ROI is selected
        self.cropImagesSelector.currentIndexChanged.connect(
            lambda: self._updateRoiSelectorOptions(keepMissing=False)
        )

        self._refreshCropFromLoadedFolderOption()
        self._updateBrowseControlsVisibility()
        self._updateCropBrowsePathLabel()
        self._updateRoiSelectorOptions()

    def _selectedCropMode(self):
        return self.cropImagesSelector.currentData()

    def _updateBrowseControlsVisibility(self):
        show_browse = self._selectedCropMode() == 'crop_data_browse'
        self.browseCropSourceButton.setVisible(show_browse)
        self.browseCropSourcePathLabel.setVisible(show_browse)

    def _updateCropBrowsePathLabel(self):
        self.browseCropSourcePathLabel.setText(
            f'Selected source: {self._crop_browse_source_file or "(none)"}'
        )

    def _currentPosData(self):
        # The window's posData is replaced when other experiment folders are
        # loaded (None without images)
        return self.parent().posData

    def _roiSourceDf(self):
        """ROI table of the selected crop source (index: roi_id,
        description), None if there is none."""
        mode = self._selectedCropMode()
        if mode == 'crop_data_prep_loaded':
            # The mode stays selected without data (reported invalid)
            posData = self._currentPosData()
            roi_df = None if posData is None else posData.dataPrep_ROIcoords
        elif mode == 'crop_data_browse':
            roi_df = self._crop_browse_source_df
        else:
            return None
        return None if roi_df is None or roi_df.empty else roi_df

    def _updateCurrentRoiCoords(self):
        roi_df = self._roiSourceDf()
        # No item while the source lacks the selected ROI
        roi_id = self.roiSelector.currentData()
        self.current_roi_coords = (
            None if roi_df is None or roi_id is None
            else _roiCoords(roi_df, roi_id)
        )
        return self.current_roi_coords

    def _updateRoiInfoLabel(self):
        coords = self._updateCurrentRoiCoords()
        if coords is None:
            self.roiInfoLabel.setText('')
            self.roiInfoLabel.setVisible(False)
            return
        self.roiInfoLabel.setText(
            f'x: {coords["x_left"]}–{coords["x_right"]},  '
            f'y: {coords["y_top"]}–{coords["y_bottom"]}  '
            f'({coords["size_x"]} × {coords["size_y"]} px)'
        )
        self.roiInfoLabel.setVisible(True)

    def _updateRoiSelectorOptions(self, keepMissing=True):
        """List the ROIs of the crop source, select `_roi_id` (the first if
        None, or if the source lacks it and not `keepMissing`; else none,
        reported invalid) and emit its validity and the output type."""
        roi_df = self._roiSourceDf()
        roi_ids = (
            [] if roi_df is None
            else roi_df.index.get_level_values(0).unique().tolist()
        )
        if roi_ids and (
                self._roi_id is None
                or (self._roi_id not in roi_ids and not keepMissing)
            ):
            self._roi_id = roi_ids[0]

        self.roiSelector.blockSignals(True)
        self.roiSelector.clear()
        for _id in roi_ids:
            self.roiSelector.addItem(str(_id), _id)
        self.roiSelector.setCurrentIndex(
            roi_ids.index(self._roi_id) if self._roi_id in roi_ids else -1
        )
        self.roiSelector.setEnabled(bool(roi_ids))
        self.roiSelector.blockSignals(False)
        self._updateRoiInfoLabel()
        self._emitCropValidity()
        self._emitOutputType()

    def _inputSpatialShape(self):
        sizes = self._inputSizes()
        size_y, size_x = sizes['SizeY'], sizes['SizeX']
        if size_y is None or size_x is None:
            posData = self._currentPosData()
            # Without data or metadata there are no sizes
            size_y = getattr(posData, 'SizeY', None)
            size_x = getattr(posData, 'SizeX', None)
        if size_y is None or size_x is None:
            return None
        return max(1, int(size_y)), max(1, int(size_x))

    def _isSelectedRoiCropWithinInput(self):
        coords = self._updateCurrentRoiCoords()
        input_shape = self._inputSpatialShape()
        if coords is None or input_shape is None:
            return True
        input_y, input_x = input_shape
        return (
            0 <= coords['x_left'] < coords['x_right'] <= input_x
            and 0 <= coords['y_top'] < coords['y_bottom'] <= input_y
        )

    def _emitCropValidity(self):
        """Emit whether the crop source is available and the selected ROI
        is within the input, return True if so."""
        if (
                self._selectedCropMode() == 'crop_data_prep_loaded'
                and not _hasDataPrepCrop(self._currentPosData())
            ):
            self.sigSelectionInvalid.emit(
                'The loaded data has no crop of the data prep module. '
                'Please, load data cropped in the data prep module or '
                'select another crop source. Thank you for your patience!'
            )
            return False

        if self.roiSelector.count() and self.roiSelector.currentIndex() == -1:
            self.sigSelectionInvalid.emit(
                f'The crop source has no ROI {self._roi_id}. Please, select '
                'another ROI or crop source. Thank you for your patience!'
            )
            return False

        if self._isSelectedRoiCropWithinInput():
            self.sigSelectionValid.emit()
            return True

        coords = self._updateCurrentRoiCoords()
        input_y, input_x = self._inputSpatialShape()
        self.sigSelectionInvalid.emit(
            'The selected ROI bounds '
            f'(x: {coords["x_left"]}-{coords["x_right"]}, '
            f'y: {coords["y_top"]}-{coords["y_bottom"]}) are not fully '
            f'within the current input bounds (x: 0-{input_x}, y: 0-{input_y}). '
            f'ROI size is ({coords["size_y"]} x {coords["size_x"]}). '
            'Please, select a different ROI or disable crop.'
        )
        return False

    def _onRoiSelectionChanged(self):
        self._roi_id = self.roiSelector.currentData()
        self._updateRoiInfoLabel()
        self._emitCropValidity()
        self._emitOutputType()

    def _browseCropDataPrepSource(self):
        filepath = self._getOpenCsvPath(
            'Select crop source file', self._currentPosData()
        )
        if not filepath:
            return

        self._crop_browse_source_file = filepath
        self._updateCropBrowsePathLabel()
        self._readCropBrowseSource()
        self._updateRoiSelectorOptions(keepMissing=False)

    def _readCropBrowseSource(self):
        """Read the ROI table of the browsed crop source (None if it cannot
        be read)."""
        filepath = self._crop_browse_source_file
        try:  # The user may select any file, or move it later
            df = pd.read_csv(filepath)
            if 'roi_id' not in df.columns:
                df['roi_id'] = 0

            if 'description' not in df.columns or 'value' not in df.columns:
                raise ValueError(
                    'CSV must contain at least "description" and "value" columns.'
                )

            self._crop_browse_source_df = df.set_index(['roi_id', 'description'])
        except Exception as err:
            self._crop_browse_source_df = None
            self.logger.info(f'Failed loading crop source "{filepath}": {err}')

    def _computeOutputType(self):
        coords = self._updateCurrentRoiCoords()
        if coords is None or not self._isSelectedRoiCropWithinInput():
            return self._outputType()
        return self._outputType(SizeY=coords['size_y'], SizeX=coords['size_x'])

    def _refreshCropFromLoadedFolderOption(self, show=None):
        """Add or remove the crop item that pulls settings from loaded data
        (`show`: add it anyway)."""
        if show is None:
            show = _hasDataPrepCrop(self._currentPosData())
        _showItem(
            self.cropImagesSelector, show,
            1, 'Use crop from loaded image', 'crop_data_prep_loaded',
        )

    def new_image_loaded(self, posData):
        """The window loaded other experiment folders (`posData`, None
        without images; read from the window by `_currentPosData`)."""
        self.updatedInputTypes()

    def updatedInputTypes(self):
        self._refreshCropFromLoadedFolderOption()
        self._updateBrowseControlsVisibility()
        self._updateRoiSelectorOptions()

    def ok_clicked(self):
        if self._emitCropValidity():
            self._accept()

    def getContent(self):
        selected_roi_id = self._roi_id
        if selected_roi_id is not None:
            try:
                selected_roi_id = int(selected_roi_id)
            except ValueError:  # Not a number in a browsed CSV
                pass

        return {
            'crop_images_mode': self._selectedCropMode(),
            'crop_browse_source': self._crop_browse_source_file,
            'selected_roi_id': selected_roi_id,
            'ROI_coords': self.current_roi_coords,
        }

    def setContent(self, content):
        # The browsed table before the mode: changing the mode lists its ROIs
        self._crop_browse_source_file = content.get('crop_browse_source', '')
        if self._crop_browse_source_file:
            self._readCropBrowseSource()
        else:
            self._crop_browse_source_df = None
        # Also a 'loaded image' mode that the loaded data does not have:
        # kept and reported invalid
        self._refreshCropFromLoadedFolderOption(show=True)
        _selectData(
            self.cropImagesSelector, content.get('crop_images_mode', 'none')
        )
        self._refreshCropFromLoadedFolderOption()
        self._updateCropBrowsePathLabel()
        self._updateBrowseControlsVisibility()
        self._roi_id = content.get('selected_roi_id')
        self._updateRoiSelectorOptions()
