"""Workflow GUI dialogs of the input cards (image and segmentation
selection, card metadata).
"""
import logging
import os
import traceback
import json
import copy

from qtpy.QtWidgets import (
    QVBoxLayout, QLabel, QComboBox, QHBoxLayout, QPushButton, QSpinBox,
)
from qtpy.QtGui import QColor
from qtpy.QtCore import Signal
from qtpy.compat import getopenfilename

from cellacdc import load
from cellacdc.myutils import filesystem
from cellacdc.shared.dialogs import base as dialogs_base
from cellacdc.shared.widgets import push_buttons as widgets_push_buttons
from .. import data_types as workflow_data_types

# Default for dialogs created without the window's logger (card previews)
_logger = logging.getLogger(__name__)


class WorkflowCardMetadataDialog(dialogs_base.QBaseDialog):
    """Local metadata editor that handles SizeT/SizeZ/SizeX/SizeY values."""

    def __init__(self, metadata_state, selection_label='', parent=None):
        super().__init__(parent=parent)
        self.setWindowTitle('Selection metadata')

        metadata_state = metadata_state or {}
        self.cancel = True
        self._initial_size_t = int(metadata_state.get('SizeT', 1) or 1)
        self._initial_size_z = int(metadata_state.get('SizeZ', 1) or 1)
        self._initial_size_x = int(metadata_state.get('SizeX', 512) or 512)
        self._initial_size_y = int(metadata_state.get('SizeY', 512) or 512)

        self.SizeT = self._initial_size_t
        self.SizeZ = self._initial_size_z
        self.SizeX = self._initial_size_x
        self.SizeY = self._initial_size_y

        img_data_shape = metadata_state.get('img_data_shape')

        layout = QVBoxLayout(self)

        if selection_label:
            layout.addWidget(QLabel(f'Selection: {selection_label}'))

        if img_data_shape is not None:
            layout.addWidget(QLabel(f'Image shape: {tuple(img_data_shape)}'))

        size_t_layout = QHBoxLayout()
        size_t_layout.addWidget(QLabel('SizeT (frames):'))
        self.SizeT_SpinBox = QSpinBox(self)
        self.SizeT_SpinBox.setMinimum(1)
        self.SizeT_SpinBox.setMaximum(100000)
        self.SizeT_SpinBox.setValue(self._initial_size_t)
        size_t_layout.addWidget(self.SizeT_SpinBox)
        layout.addLayout(size_t_layout)

        size_z_layout = QHBoxLayout()
        size_z_layout.addWidget(QLabel('SizeZ (z-slices):'))
        self.SizeZ_SpinBox = QSpinBox(self)
        self.SizeZ_SpinBox.setMinimum(1)
        self.SizeZ_SpinBox.setMaximum(100000)
        self.SizeZ_SpinBox.setValue(self._initial_size_z)
        size_z_layout.addWidget(self.SizeZ_SpinBox)
        layout.addLayout(size_z_layout)
        
        size_x_layout = QHBoxLayout()
        size_x_layout.addWidget(QLabel('SizeX (width):'))
        self.SizeX_SpinBox = QSpinBox(self)
        self.SizeX_SpinBox.setMinimum(1)
        self.SizeX_SpinBox.setMaximum(100000)
        self.SizeX_SpinBox.setValue(self._initial_size_x)
        size_x_layout.addWidget(self.SizeX_SpinBox)
        layout.addLayout(size_x_layout)
        
        size_y_layout = QHBoxLayout()
        size_y_layout.addWidget(QLabel('SizeY (height):'))
        self.SizeY_SpinBox = QSpinBox(self)
        self.SizeY_SpinBox.setMinimum(1)
        self.SizeY_SpinBox.setMaximum(100000)
        self.SizeY_SpinBox.setValue(self._initial_size_y)
        size_y_layout.addWidget(self.SizeY_SpinBox)
        layout.addLayout(size_y_layout)

        buttons_layout = widgets_push_buttons.CancelOkButtonsLayout()
        buttons_layout.okButton.clicked.connect(self.ok_cb)
        buttons_layout.cancelButton.clicked.connect(self.cancel_cb)
        layout.addLayout(buttons_layout)

    # def _warnEditingMetadata(self, new_value, old_value, label):
    #     if new_value == old_value:
    #         return True

    #     msg = widgets_message_box.myMessageBox(wrapText=False)
    #     txt = html_utils.paragraph(
    #         f'You changed <b>{label}</b> from {old_value} to {new_value}.'
    #         '<br><br>Do you want to proceed with this metadata override?'
    #     )
    #     _, yesButton = msg.question(
    #         self, 'Confirm metadata edit', txt,
    #         buttonsTexts=('Cancel', 'Yes, override metadata')
    #     )
    #     return msg.clickedButton == yesButton

    def ok_cb(self, checked=False):
        size_t = self.SizeT_SpinBox.value()
        size_z = self.SizeZ_SpinBox.value()
        size_x = self.SizeX_SpinBox.value()
        size_y = self.SizeY_SpinBox.value()

        self.SizeT = int(size_t)
        self.SizeZ = int(size_z)
        self.SizeX = int(size_x)
        self.SizeY = int(size_y)

        self.cancel = False
        self.close()

    def cancel_cb(self, checked=False):
        self.cancel = True
        self.close()


class WorkflowInputDataDialog(dialogs_base.QBaseDialog):
    """Simple dialog for selecting input data (image or segmentation channel).
    
    Provides a dropdown menu for the user to select from available data options
    and a browse button to optionally select a specific file.
    Used as an input node in the workflow to let users specify which data
    should be passed to the next step.
    
    Metadata Resolution:
    When a selection is made, metadata is resolved through a multi-level fallback:
    1. Try to extract from self.posData (if available)
    2. Try to load as Cell-ACDC dataset and extract metadata
    3. Try to infer dimensions from image file directly
    
    Resolved metadata is cached to avoid repeated file I/O. Metadata can be
    manually overridden in the metadata editor dialog and persists with the selection.
    Only metadata is cached; posData objects are temporary during resolution.
    
    Args:
        selection_options (list): Available options to select from.
        type (str): Type of data being selected ('image' or 'segmentation').
        parent: Parent widget.
    
    Signals:
        sigOkClicked: Emitted when the OK button is clicked.
        sigCancelClicked: Emitted when the Cancel button is clicked.
        sigUpdateTitle: Emitted with the new title when selection changes.
    
    Attributes:
        type (str): The type of data being selected.
        selection_options (list): Available options.
        selected_value (str): Currently selected value.
        selection_widget (QComboBox): Dropdown for selection.
    """
    sigOkClicked = Signal()
    sigCancelClicked = Signal()
    sigUpdateTitle = Signal(str)
    sigSelectionInvalid = Signal(str)
    sigSelectionValid = Signal()
    sigSetOutputs = Signal(dict)  # Emit new output definitions when selection changes and affects output type
    
    def __init__(self, selection_options, type, parent=None, logger=_logger,
                 posData=None):
        """Initialize the WorkflowInputDataDialog.
        
        Sets up the GUI with dropdown selector, browse button, metadata editor,
        and OK/Cancel buttons. Initializes internal state for tracking selections
        and metadata across different data sources.
        
        Args:
            selection_options (list): Available data options to display in dropdown.
            type (str): Type of data ('image' or 'segmentation').
            parent (QWidget, optional): Parent widget. Defaults to None.
            logger (logging.Logger, optional): Logger (`info` method).
                Defaults to the module logger.
            posData (object, optional): Position data object containing image/segmentation info.
                Used as fallback source for metadata. Defaults to None.
        
        Instance Attributes:
            type (str): Data type for this dialog.
            selection_options (list): Available selection options.
               posData (object): Current position data reference (used as fallback during resolution).
               logger (callable): Logging function.
               selected_value (str): User's confirmed selection.
               selection_metadata_state (dict): Resolved metadata (auto or user-edited) indexed by selection key.
                   Each entry maps selection key → {SizeT, SizeZ, SizeY, SizeX, img_data_shape}
        """
        super().__init__(parent=parent)
        self.setWindowTitle(f'Select input {type}')
        
        self.type = type
        self.selection_options = selection_options or []
        self.posData = posData
        self.logger = logger
        self.selected_value = None
        self.selection_metadata_state = {}
        
        # Create layout
        layout = QVBoxLayout()
        
        # Add label
        label = QLabel(f'Select {type} input:')
        layout.addWidget(label)
        
        # Add combo box for selection and allow browsing a specific file.
        selection_layout = QHBoxLayout()
        self.selection_widget = QComboBox()
        self.selection_widget.addItems(self.selection_options)
        selection_layout.addWidget(self.selection_widget)

        self.browse_button = QPushButton('Browse...')
        self.browse_button.clicked.connect(self.browseSelectionFile)
        selection_layout.addWidget(self.browse_button)

        self.metadata_button = QPushButton('Metadata...')
        self.metadata_button.clicked.connect(self.editSelectionMetadata)
        selection_layout.addWidget(self.metadata_button)
        layout.addLayout(selection_layout)
        
        # Add buttons
        buttons_layout = widgets_push_buttons.CancelOkButtonsLayout()
        self.ok_button = buttons_layout.okButton
        self.cancel_button = buttons_layout.cancelButton
        self.ok_button.clicked.connect(self.ok_clicked)
        self.ok_button.clicked.connect(self.sigOkClicked.emit)
        self.cancel_button.clicked.connect(self.cancel_clicked)
        self.cancel_button.clicked.connect(self.sigCancelClicked.emit)
        
        # add connection to update sizeT and SizeZ
        self.selection_widget.currentTextChanged.connect(self.selectionChanged)
        
        layout.addLayout(buttons_layout)
        
        self.setLayout(layout)

    def _getSelectionLabel(self, selection):
        """Extract display label from a selection identifier.
        
        For file paths, returns just the filename. For other selections,
        returns the string as-is. Used for UI display in titles and labels.
        
        Args:
            selection: Selection identifier (file path or text label).
        
        Returns:
            str: Display label (filename basename or original text).
        """
        if os.path.isfile(selection):
            return os.path.basename(selection)
        return selection

    def _isValidSelection(self, selection):
        """Check if a selection is valid.
        
        A selection is valid if it appears in the available options list
        or if it points to an existing file on disk.
        
        Args:
            selection: Selection identifier to validate.
        
        Returns:
            bool: True if selection is in options or is a valid file path.
        """
        return selection in self.selection_options or os.path.isfile(selection)

    def _ensureSelectionItem(self, value, color=None):
        """Ensure a value exists in the selection dropdown and optionally color it.
        
        Adds the value to the dropdown if it doesn't already exist, and sets
        the text color. Useful for adding custom file paths or highlighting
        invalid/missing selections in red.
        
        Args:
            value (str): Value to add or find in dropdown.
            color (str, optional): Color name for text (e.g., 'red'). None = default color.
        
        Returns:
            int: Index of the value in the dropdown.
        """
        idx = self.selection_widget.findText(value)
        if idx == -1:
            self.selection_widget.addItem(value)
            idx = self.selection_widget.count() - 1

        model = self.selection_widget.model()
        item = model.item(idx)
        if item is not None:
            item.setForeground(QColor(color) if color else QColor())

        return idx

    def _metadataFromPosData(self, posData):
        """Extract dimension metadata from a posData object.
        
        Retrieves image dimensions (SizeT, SizeZ, SizeY, SizeX) and shape
        from a position data object. Returns None if posData is None.
        
        Args:
            posData (object): Position data object with dimension attributes.
        
        Returns:
            dict or None: Dictionary with keys {SizeT, SizeZ, SizeY, SizeX, img_data_shape}
                         with integer dimension values. Returns None if input is None.
        """
        if posData is None:
            return None

        size_t = int(getattr(posData, 'SizeT', 1) or 1)
        size_z = int(getattr(posData, 'SizeZ', 1) or 1)
        size_y = int(getattr(posData, 'SizeY', 1) or 1)
        size_x = int(getattr(posData, 'SizeX', 1) or 1)
        img_data_shape = getattr(posData, 'img_data_shape', None)

        return {
            'SizeT': size_t,
            'SizeZ': size_z,
            'SizeY': size_y,
            'SizeX': size_x,
            'img_data_shape': img_data_shape,
        }

    def _metadataFromImageFile(self, selection):
        """Extract dimension metadata by loading and examining image file.
        
        Loads the selected file and infers dimensions based on array shape.
        Assumes standard TZYX dimension ordering for 4D data and logs warnings
        for atypical dimensions. Provides safe defaults for edge cases.
        
        Args:
            selection (str): File path to load metadata from.
        
        Returns:
            dict: Dictionary with keys {SizeT, SizeZ, SizeY, SizeX, img_data_shape}
                  where dimensions are inferred from the file's array shape.
        
        Dimension inference logic:
            - 4D+: Use last 4 dimensions as TZYX
            - 3D: Assume TYX (SizeZ=1)
            - 2D: Assume YX (SizeT=SizeZ=1)
            - Other: Default to (1,1,1,1)
        """
        file = load.load_image_file(selection)
        ndim = file.ndim

        if ndim >= 4:
            size_t, size_z, size_y, size_x = file.shape[-4:]
            img_data_shape = tuple(file.shape[-4:])
        elif ndim == 3:
            size_t, size_y, size_x = file.shape
            size_z = 1
            img_data_shape = tuple(file.shape)
            self.logger.info(
                f'[WARNING]: Selected file "{selection}" has 3 dimensions. '
                f'Assuming SizeZ=1 and SizeT={size_t}.'
            )
        elif ndim == 2:
            size_t = size_z = 1
            size_y, size_x = file.shape
            img_data_shape = tuple(file.shape)
        else:
            # Keep a safe shape default for unsupported scalar/1D arrays.
            size_t = size_z = size_y = size_x = 1
            img_data_shape = (1, 1)

        return {
            'SizeT': int(size_t),
            'SizeZ': int(size_z),
            'SizeY': int(size_y),
            'SizeX': int(size_x),
            'img_data_shape': img_data_shape,
        }

    def _loadSelectionSourcePosData(self, selection):
        """Load a full posData object for the selected file or path.
        
        Attempts to load the selection as a Cell-ACDC dataset with all metadata
        (segmentation info, measurements, etc.). Falls back gracefully to basic
        image loading if the file is not part of a valid Cell-ACDC structure.
        
        Args:
            selection (str): File path or Cell-ACDC dataset path to load.
        
        Returns:
            object: Loaded posData object with image data and available metadata.
        
        Note:
            Errors during metadata loading (non-Cell-ACDC files) are silently
            caught to avoid cluttering logs for arbitrary files.
        """
        source_pos_data = load.loadData(selection, '', QParent=self)
        source_pos_data.loadImgData(selection)

        # Random standalone files may not belong to a valid Cell-ACDC
        # basename/dataset structure. Try metadata loading only when safe.
        should_try_metadata = True
        try:
            load.get_posData_metadata(
                source_pos_data.images_path,
                getattr(source_pos_data, 'basename', ''),
            )
        except Exception:
            should_try_metadata = False

        if should_try_metadata:
            try:
                source_pos_data.loadOtherFiles(
                    load_metadata=True,
                    load_customCombineMetrics=True,
                    load_customAnnot=True,
                    loadSegmInfo=self.type == 'segmentation',
                    loadBkgrROIs=True,
                    load_dataPrep_ROIcoords=True,
                    load_dataprep_free_roi=True,
                )
            except Exception:
                # Keep working with image-derived defaults without surfacing
                # basename-related warnings for arbitrary files.
                pass

        return source_pos_data

    def _selectionMetadataKey(self, selection):
        """Generate a unique cache key for a selection.
        
        Converts the selection to a string and strips whitespace. Used to
        create consistent keys for metadata state and source cache dictionaries.
        
        Args:
            selection: Selection identifier (string convertible).
        
        Returns:
            str: Normalized selection key.
        """
        selection_str = str(selection).strip()
        if not selection_str:
            return selection_str

        if os.path.isfile(selection_str):
            return os.path.normpath(os.path.abspath(selection_str))

        images_path = getattr(self.posData, 'images_path', None)
        if images_path:
            try:
                resolved_path = load.get_filepath_from_endname(images_path, selection_str)
            except Exception:
                resolved_path = ''

            if resolved_path:
                return os.path.normpath(os.path.abspath(resolved_path))

        return selection_str

    def _normalizeMetadataState(self, metadata_state):
        """Normalize metadata state to ensure all required keys and valid types.
        
        Ensures metadata dictionary has all dimension keys with valid integer
        values. Defaults to 1 if keys are missing or invalid. Also preserves
        the img_data_shape if present.
        
        Args:
            metadata_state (dict or None): Metadata dictionary to normalize.
        
        Returns:
            dict: Normalized metadata with guaranteed keys {SizeT, SizeZ, SizeY, SizeX, img_data_shape}.
        """
        metadata_state = metadata_state or {}
        size_t = int(metadata_state.get('SizeT', 1) or 1)
        size_z = int(metadata_state.get('SizeZ', 1) or 1)
        size_y = int(metadata_state.get('SizeY', 1) or 1)
        size_x = int(metadata_state.get('SizeX', 1) or 1)
        img_data_shape = metadata_state.get('img_data_shape')
        return {
            'SizeT': size_t,
            'SizeZ': size_z,
            'SizeY': size_y,
            'SizeX': size_x,
            'img_data_shape': img_data_shape,
        }

    def _applySegmInfoAdjustmentsToMetadata(self, metadata_state, selection, source_pos_data):
        """Adjust metadata based on segmentation info (e.g., which_z_proj).
        
        For segmentation selections, checks the segmInfo.csv to determine if the
        segmentation uses a z-projection. If so, sets SizeZ to 1.
        
        Args:
            metadata_state (dict): The metadata state to adjust.
            selection: The selection identifier.
            source_pos_data: The source position data object.
            
        Returns:
            dict: The adjusted metadata state.
        """
        if self.type != 'segmentation':
            return metadata_state
            
        segm_info_df = (
            source_pos_data.segmInfo_df
            if source_pos_data is not None and hasattr(source_pos_data, 'segmInfo_df') else None
        )
        segm_info_key = self._getSegmInfoSelectionKey(selection, source_pos_data)
        
        if segm_info_df is not None and segm_info_key in segm_info_df.index:
            segm_info_row = segm_info_df.loc[segm_info_key]
            proj_method = segm_info_row['which_z_proj']
            if proj_method != 'single z-slice':
                # Segmentation uses z-projection, so it's 2D
                metadata_state = dict(metadata_state)  # Make a copy to avoid mutating
                metadata_state['SizeZ'] = 1
        
        return metadata_state

    def _resolveSelectionState(self, selection):
        """Resolve complete state (metadata and source) for a selection.
        
            Resolve metadata for a selection using a multi-level fallback:
            1. Check cache: already resolved?
            2. Fresh load: try posData → load posData → load image file
            3. Apply adjustments (e.g., which_z_proj for segmentations)
        
            Caches only the final resolved metadata (not intermediate posData objects).
            posData is only temporary, used during resolution.
        
        Args:
            selection (str): The selection identifier to resolve.
        
        Returns:
                dict: Resolved metadata with keys {SizeT, SizeZ, SizeY, SizeX, img_data_shape}.
        """
        key = self._selectionMetadataKey(selection)
        
        # Return cached metadata if already resolved
        metadata_state = self.selection_metadata_state.get(key)
        if metadata_state is not None:
            return self._normalizeMetadataState(metadata_state)
       
        # Fresh resolution: posData → load posData → image file
        source_pos_data = self.posData
        metadata_state = self._metadataFromPosData(source_pos_data)
        
        if metadata_state is None and os.path.isfile(selection):
            try:
                source_pos_data = self._loadSelectionSourcePosData(selection)
                metadata_state = self._metadataFromPosData(source_pos_data)
            except Exception as err:
                self.logger.info(
                    f'[WARNING]: Failed to load metadata for selected file '
                    f'"{selection}" via loadData: {err}. '
                    'Falling back to direct file shape.'
                )
                try:
                    metadata_state = self._metadataFromImageFile(selection)
                except Exception as shape_err:
                    self.logger.info(
                        f'[WARNING]: Could not read image shape for "{selection}": '
                                        f'{shape_err}. Using default dimensions.'
                    )
       
        metadata_state = self._normalizeMetadataState(metadata_state)
        # Apply segmentation adjustments (which_z_proj, etc.)
        metadata_state = self._applySegmInfoAdjustmentsToMetadata(
            metadata_state, selection, source_pos_data
        )
        
                # Cache the resolved metadata
        self.selection_metadata_state[key] = metadata_state
        return metadata_state
    
    def _getSegmInfoSelectionKey(self, selection, source_pos_data):
        """Derive the segmInfo.csv lookup key for a selection.
        
        For file paths, extracts the segmentation name by removing the dataset
        basename. For non-file selections, returns them as-is. Used to look up
        segmentation properties in the segmInfo DataFrame.
        
        Args:
            selection (str): Selection identifier (file path or name).
            source_pos_data (object): posData object with optional basename attribute.
        
        Returns:
            str: Key to look up in segmInfo DataFrame rows.
        """
        if not os.path.isfile(selection):
            return selection

        filename = os.path.splitext(os.path.basename(selection))[0]
        basename = getattr(source_pos_data, 'basename', None)
        if basename and filename.startswith(basename):
            return filename[len(basename):]
        return filename

    def _getSelectionDialogFilters(self):
        """Get file dialog filters based on selection type.
        
        Returns appropriate file filters for the file browser dialog,
        based on whether we're selecting images or segmentations.
        
        Returns:
            str: File filter string for QFileDialog.
        """
        if self.type == 'image':
            return (
                'Image files (*.tif *.tiff *.npz *.npy);;'
                'All Files (*)'
            )

        return 'Segmentation files (*.npz *.npy);;All Files (*)'

    def browseSelectionFile(self):
        """Open file browser to select a custom file.
        
        Launches a file dialog with appropriate filters for image or segmentation
        files. The dialog starts in a sensible default directory (current selection,
        posData images path, or most recent used path).
        
        When a file is selected, updates the dropdown to include it (if not already
        present), sets it as current, and triggers selectionChanged to update metadata.
        """
        current_text = self.selection_widget.currentText().strip()
        if os.path.isfile(current_text):
            start_dir = os.path.dirname(current_text)
        elif self.posData is not None:
            start_dir = self.posData.images_path
        else:
            start_dir = filesystem.getMostRecentPath()

        filepath = getopenfilename(
            parent=self,
            caption=f'Select {self.type} file',
            basedir=start_dir,
            filters=self._getSelectionDialogFilters()
        )[0]
        if not filepath:
            return

        idx = self._ensureSelectionItem(filepath)
        self.selection_widget.setCurrentIndex(idx)
        self.selected_value = filepath
        self.selectionChanged(filepath)

    def editSelectionMetadata(self):
        """Open metadata editor dialog for the current selection.
        
        Launches WorkflowCardMetadataDialog to allow user to override metadata
        (SizeT, SizeZ, SizeY, SizeX) for the current/selected data. Persists
        any user edits as overrides in the selection_metadata_state cache.
        
        If metadata editor is cancelled, no changes are made. After successful
        edit, triggers selectionChanged to update workflow output definitions.
        """
        selection = self.selection_widget.currentText().strip()
        if not selection:
            selection = self.selected_value

        if not selection:
            return

        metadata_state = self._resolveSelectionState(selection)

        # Keep parent dialog actions disabled while child metadata editor is open.
        if hasattr(self, 'ok_button'):
            self.ok_button.setEnabled(False)
        if hasattr(self, 'cancel_button'):
            self.cancel_button.setEnabled(False)

        try:
            metadataWin = WorkflowCardMetadataDialog(
                metadata_state=metadata_state,
                selection_label=self._getSelectionLabel(selection),
                parent=self,
            )

            metadataWin.exec_()
            if metadataWin.cancel:
                return

            # Persist edited metadata in the card state for this selection.
            key = self._selectionMetadataKey(selection)
            # Keep original image shape unchanged - just display it for reference
            self.selection_metadata_state[key] = {
                'SizeT': metadataWin.SizeT,
                'SizeZ': metadataWin.SizeZ,
                'SizeY': metadataWin.SizeY,
                'SizeX': metadataWin.SizeX,
                'img_data_shape': metadata_state.get('img_data_shape'),
            }

        except Exception as err:
            self.logger.info(
                f'[WARNING]: Could not open metadata editor for "{selection}": {err}'
            )
            traceback.print_exc()
            return
        finally:
            if hasattr(self, 'ok_button'):
                self.ok_button.setEnabled(True)
            if hasattr(self, 'cancel_button'):
                self.cancel_button.setEnabled(True)

        self.selectionChanged(selection)
        
    def selectionChanged(self, new_selection):
        """Handle selection change and emit updated output definitions.
        
        Called whenever the user selects a different option or when metadata
        changes. Resolves the metadata for the selection, creates appropriate
        output data class (WfImageDC or WfSegmDC), and emits sigSetOutputs
        to notify the workflow of the new output type.
        
        Metadata for segmentations may be adjusted based on which_z_proj
        (z-projection method) to reflect true output dimensionality.
        
        Args:
            new_selection (str): The newly selected value from dropdown.
        
        Emits:
            sigUpdateTitle: With updated selection label.
            sigSetOutputs: With output data class dictionary.
        """
        self.sigUpdateTitle.emit(
            f'{self.type}: {self._getSelectionLabel(new_selection)}'
        )
        metadata_state = self._resolveSelectionState(new_selection)
        new_output_size_t = metadata_state.get('SizeT', 1)
        new_output_size_z = metadata_state.get('SizeZ', 1)
        new_output_size_y = metadata_state.get('SizeY', 1)
        new_output_size_x = metadata_state.get('SizeX', 1)
        if self.posData is not None or metadata_state is not None:
            if self.type == 'image':
                out_data_class = workflow_data_types.WfImageDC(
                    SizeT=new_output_size_t,
                    SizeZ=new_output_size_z,
                    SizeY=new_output_size_y,
                    SizeX=new_output_size_x,
                )
            elif self.type == 'segmentation':
                # here theoretically we could have a 2D segm on 3D image...
                # Note: which_z_proj check is now handled during metadata resolution
                # in _applySegmInfoAdjustmentsToMetadata, so SizeZ is already correct
                out_data_class = workflow_data_types.WfSegmDC(
                    SizeT=new_output_size_t,
                    SizeZ=new_output_size_z,
                    SizeY=new_output_size_y,
                    SizeX=new_output_size_x,
                )
            else:
                raise ValueError(f"Unsupported type '{self.type}' for WorkflowInputDataDialog.")    
            self.sigSetOutputs.emit({0: out_data_class})
    
    def ok_clicked(self):
        """Handle OK button click and confirm the selection.
        
        Validates the currently selected value, emits appropriate signal
        (sigSelectionValid or sigSelectionInvalid), and hides the dialog.
        Triggers selectionChanged if selection is valid to update workflow outputs.
        
        The selected_value is persisted and can be retrieved later via get_selected_value().
        """
        self.selected_value = self.selection_widget.currentText()
        if self._isValidSelection(self.selected_value):
            self.sigSelectionValid.emit()
            self.selectionChanged(self.selected_value)  # Update outputs based on selection
        else:
            self.sigSelectionInvalid.emit(self.selected_value)
        self.hide()
    
    def cancel_clicked(self):
        """Handle Cancel button click by dismissing the dialog without action.
        
        Simply hides the dialog. selected_value remains unchanged.
        """
        self.hide()

    def closeEvent(self, event):
        """Handle window close event (X button) and treat it as cancel.
        
        Emits sigCancelClicked signal and calls parent closeEvent.
        
        Args:
            event (QCloseEvent): The close event.
        """
        self.sigCancelClicked.emit()
        super().closeEvent(event)
    
    def get_selected_value(self):
        """Get the currently selected value.
        
        Returns:
            str: The text of the currently selected item in the dropdown.
        """
        if self.selected_value is not None:
            return self.selected_value
        return self.selection_widget.currentText()

    def setContent(self, content):
        """Set the current selection and metadata from in-memory content.
        
        Accepts either a dictionary with 'selected_value' and 'metadata_state' keys,
        or a plain string to use as the selection value. Updates the dropdown to
        the specified value and repopulates the metadata override cache.
        
        Used for restoring dialog state from saved workflow cards or other sources.
        
        Args:
            content (dict or str): Content dictionary or selection string.
                If dict, may have keys:
                    - 'selected_value': str, the selection to set
                    - 'metadata_state': dict, manual metadata overrides per selection
                If str, treated as selected_value directly.
        """
        if isinstance(content, dict):
            value = str(content.get('selected_value', ''))
            metadata_state = content.get('metadata_state') or {}
            if isinstance(metadata_state, dict):
                self.selection_metadata_state = {
                    self._selectionMetadataKey(k): self._normalizeMetadataState(v)
                    for k, v in metadata_state.items() if isinstance(v, dict)
                }
        else:
            value = str(content)

        if not value:
            return

        idx = self._ensureSelectionItem(value)

        self.selection_widget.setCurrentIndex(idx)
        self.selected_value = value

    def getContent(self):
        """Get current selection and metadata state as serializable dictionary.
        
        Returns the selected value and all stored metadata overrides for all
        selections seen in this dialog. This can be saved/restored later.
        
        Returns:
            dict: Content dictionary with keys:
                - 'selected_value': Currently selected value string
                - 'metadata_state': Dict of metadata overrides indexed by selection key
        """
        return {
            'selected_value': self.get_selected_value(),
            'metadata_state': copy.deepcopy(self.selection_metadata_state),
        }
    
    def saveContent(self, path):
        """Save the current selection and metadata state to a JSON file.
        
        Serializes getContent() to a JSON file. If path doesn't end with .json,
        the extension is automatically appended.
        
        Args:
            path (str): File path to save to. Will be suffixed with '.json' if needed.
        """
        ext = '.json'
        if not path.endswith(ext):
            path += ext
        content = self.getContent()
        with open(path, 'w') as f:
            json.dump(content, f, indent=2)
            
    def new_image_loaded(self, posData=None):
        """Update the available options when new image data is loaded.

        Called when the workflow's image data changes to refresh available selection
        options. Repopulates the combo box with updated channels from the parent
        WorkflowGui. If the previously confirmed selection is no longer available
        it is added back with red text to indicate the issue, and
        ``sigSelectionInvalid`` is emitted to alert the user.
        
        Keeps metadata already restored from workflow content for still-valid
        selections so reopening/loading the UI does not discard saved overrides.
        """
        if posData is not None:
            self.posData = posData

        workflowGui = self.parent()
        if workflowGui is None:
            return

        if self.type == 'image':
            new_options = list(getattr(workflowGui, 'img_channels', None) or [])
        elif self.type == 'segmentation':
            new_options = list(getattr(workflowGui, 'segm_channels', None) or [])
        else:
            return

        prev_selection = self.selected_value
        prev_metadata_state = dict(self.selection_metadata_state)

        self.selection_widget.blockSignals(True)
        self.selection_widget.clear()
        self.selection_options = new_options
        self.selection_widget.addItems(self.selection_options)
        self.selection_widget.blockSignals(False)

        # Keep metadata for choices that remain available plus file-based
        # selections, so workflow-loaded metadata is not lost on refresh.
        self.selection_metadata_state = {
            key: self._normalizeMetadataState(value)
            for key, value in prev_metadata_state.items()
            if key in self.selection_options or os.path.isfile(key)
        }

        if prev_selection is not None:
            if prev_selection in self.selection_options:
                self.selection_widget.setCurrentIndex(
                    self.selection_options.index(prev_selection)
                )
            elif os.path.isfile(prev_selection):
                idx = self._ensureSelectionItem(prev_selection)
                self.selection_widget.setCurrentIndex(idx)
            else:
                # Previous value no longer available – add it back in red
                invalid_idx = self._ensureSelectionItem(prev_selection, color='red')
                self.selection_widget.setCurrentIndex(invalid_idx)
                self.sigSelectionInvalid.emit(prev_selection)

    def loadContent(self, path):
        """Load the selection and metadata state from a file and update the dialog.
        
        Loads saved content from JSON file (or legacy .txt file from older versions).
        Calls setContent() to restore the dialog state, then emits workflow signals.
        
        Shows the dialog, loads the content, triggers ok_clicked() to update workflow
        outputs based on loaded selection, then hides the dialog.
        
        Handles loading errors gracefully - logs warnings but continues without blocking.
        
        Args:
            path (str): File path to load from. Can be .json or .txt, extension added if missing.
        """
        ext = '.json'
        self.show()
        try:
            json_path = path if path.endswith(ext) else f'{path}{ext}'
            with open(json_path, 'r') as f:
                content = json.load(f)
            self.setContent(content)
         
        except Exception as e:
            self.logger.info(f"Failed to load content from {path}: {e}")
            traceback.print_exc()
        self.ok_clicked()  # To emit signals and update the workflow card state after loading
        self.hide()
