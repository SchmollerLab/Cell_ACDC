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

# Sizes of a selection's metadata, in the order they are saved
_SIZE_KEYS = ('SizeT', 'SizeZ', 'SizeY', 'SizeX')
_OUTPUT_DATA_CLASSES = {
    'image': workflow_data_types.WfImageDC,
    'segmentation': workflow_data_types.WfSegmDC,
}


class WorkflowCardMetadataDialog(dialogs_base.QBaseDialog):
    """Editor of the sizes (SizeT, SizeZ, SizeX, SizeY) of a selection.

    `metadata_state` has every size and 'img_data_shape' (shown, not
    editable). On OK, `sizes` maps each size to the value entered.
    """

    def __init__(self, metadata_state, selection_label='', parent=None):
        super().__init__(parent=parent)
        self.setWindowTitle('Selection metadata')
        self.cancel = True

        layout = QVBoxLayout(self)
        if selection_label:
            layout.addWidget(QLabel(f'Selection: {selection_label}'))

        img_data_shape = metadata_state['img_data_shape']
        if img_data_shape is not None:
            layout.addWidget(QLabel(f'Image shape: {tuple(img_data_shape)}'))

        self.sizeSpinBoxes = {}
        for key, description in (
                ('SizeT', 'frames'), ('SizeZ', 'z-slices'),
                ('SizeX', 'width'), ('SizeY', 'height'),
            ):
            spinBox = QSpinBox(self)
            spinBox.setRange(1, 100000)
            spinBox.setValue(metadata_state[key])
            rowLayout = QHBoxLayout()
            rowLayout.addWidget(QLabel(f'{key} ({description}):'))
            rowLayout.addWidget(spinBox)
            layout.addLayout(rowLayout)
            self.sizeSpinBoxes[key] = spinBox

        buttons_layout = widgets_push_buttons.CancelOkButtonsLayout()
        buttons_layout.okButton.clicked.connect(self.ok_cb)
        buttons_layout.cancelButton.clicked.connect(self.cancel_cb)
        layout.addLayout(buttons_layout)

    def ok_cb(self, checked=False):
        self.sizes = {
            key: self.sizeSpinBoxes[key].value() for key in _SIZE_KEYS
        }
        self.cancel = False
        self.close()

    def cancel_cb(self, checked=False):
        self.cancel = True
        self.close()


class WorkflowInputDataDialog(dialogs_base.QBaseDialog):
    """Selection of the input data (image channel or segmentation) of an
    input card.

    A dropdown of `selection_options` (channels or segmentation end names
    of the loaded Positions), Browse... to select any file and Metadata...
    to edit the sizes of the selection.

    The metadata of a selection is resolved once and cached in
    `selection_metadata_state` (key: the selection's file path, if found):
    from `posData`, else from the selected file's Position, else from the
    file's shape. Segmentations of a z-projection (segmInfo.csv) get
    SizeZ 1. The metadata editor replaces the cached sizes, which are saved
    with the selection.

    Args:
        selection_options (set or list): Available options.
        type (str): 'image' or 'segmentation'.
        parent: The WorkflowGui (it gives the options in
            `new_image_loaded`).
        logger (logging.Logger): Defaults to the module logger.
        posData: The first loaded Position (None without images).
    """
    sigOkClicked = Signal()
    sigCancelClicked = Signal()
    sigUpdateTitle = Signal(str)
    sigSelectionInvalid = Signal(str)
    sigSelectionValid = Signal()
    # Output type of the card, with the sizes of the selection
    sigSetOutputs = Signal(dict)

    def __init__(self, selection_options, type, parent=None, logger=_logger,
                 posData=None):
        super().__init__(parent=parent)
        self.setWindowTitle(f'Select input {type}')

        self.type = type
        self.selection_options = selection_options
        self.posData = posData
        self.logger = logger
        self.selected_value = None
        self.selection_metadata_state = {}

        layout = QVBoxLayout()
        layout.addWidget(QLabel(f'Select {type} input:'))

        selection_layout = QHBoxLayout()
        self.selection_widget = QComboBox()
        self.selection_widget.addItems(self.selection_options)
        selection_layout.addWidget(self.selection_widget)

        browse_button = QPushButton('Browse...')
        browse_button.clicked.connect(self.browseSelectionFile)
        selection_layout.addWidget(browse_button)

        metadata_button = QPushButton('Metadata...')
        metadata_button.clicked.connect(self.editSelectionMetadata)
        selection_layout.addWidget(metadata_button)
        layout.addLayout(selection_layout)

        buttons_layout = widgets_push_buttons.CancelOkButtonsLayout()
        self.ok_button = buttons_layout.okButton
        self.cancel_button = buttons_layout.cancelButton
        self.ok_button.clicked.connect(self.ok_clicked)
        self.ok_button.clicked.connect(self.sigOkClicked.emit)
        self.cancel_button.clicked.connect(self.cancel_clicked)
        self.cancel_button.clicked.connect(self.sigCancelClicked.emit)
        layout.addLayout(buttons_layout)

        self.selection_widget.currentTextChanged.connect(self.selectionChanged)

        self.setLayout(layout)

    def _getSelectionLabel(self, selection):
        """The file name of a file path, else `selection`."""
        if os.path.isfile(selection):
            return os.path.basename(selection)
        return selection

    def _ensureSelectionItem(self, value, color=None):
        """Index of `value` in the dropdown (added if missing), its text in
        `color` (None: default color)."""
        idx = self.selection_widget.findText(value)
        if idx == -1:
            self.selection_widget.addItem(value)
            idx = self.selection_widget.count() - 1
        item = self.selection_widget.model().item(idx)
        item.setForeground(QColor(color) if color else QColor())
        return idx

    def _metadataFromPosData(self, posData):
        # The window's posData has no img_data_shape (it loads no images),
        # the posData of a file outside a Cell-ACDC dataset no sizes
        return {
            key: getattr(posData, key, None)
            for key in (*_SIZE_KEYS, 'img_data_shape')
        }

    def _metadataFromImageFile(self, selection):
        """Sizes from the shape of the file's array: the last 4 dimensions
        are TZYX, 3 dimensions TYX, 2 dimensions YX."""
        shape = tuple(load.load_image_file(selection).shape[-4:])
        if len(shape) == 4:
            sizes = shape
        elif len(shape) == 3:
            self.logger.info(
                f'[WARNING]: Selected file "{selection}" has 3 dimensions. '
                f'Assuming SizeZ=1 and SizeT={shape[0]}.'
            )
            sizes = (shape[0], 1, *shape[1:])
        elif len(shape) == 2:
            sizes = (1, 1, *shape)
        else:
            # Scalar or 1D array
            shape, sizes = (1, 1), (1, 1, 1, 1)
        return {**dict(zip(_SIZE_KEYS, sizes)), 'img_data_shape': shape}

    def _loadSelectionSourcePosData(self, selection):
        """posData of the selected file, with the metadata of its Position
        if the file is in a Cell-ACDC Images folder."""
        source_pos_data = load.loadData(selection, '', QParent=self)
        source_pos_data.loadImgData(selection)
        # Standalone files are not in a Cell-ACDC Images folder: keep the
        # sizes of the image
        try:
            load.get_posData_metadata(source_pos_data.images_path, '')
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
            pass
        return source_pos_data

    def _selectionMetadataKey(self, selection):
        """Cache key of `selection`: the absolute path of its file (also
        of an end name found in the Images folder of `posData`), else the
        stripped selection."""
        selection = selection.strip()
        filepath = selection if os.path.isfile(selection) else ''
        if not filepath and selection and self.posData is not None:
            # The Images folder may be gone or hold a malformed symlink file
            try:
                filepath = load.get_filepath_from_endname(
                    self.posData.images_path, selection
                )
            except Exception:
                pass
        if filepath:
            return os.path.normpath(os.path.abspath(filepath))
        return selection

    def _normalizeMetadataState(self, metadata_state):
        """`metadata_state` with integer sizes (1 if missing or 0)."""
        return {
            **{key: int(metadata_state.get(key) or 1) for key in _SIZE_KEYS},
            'img_data_shape': metadata_state.get('img_data_shape'),
        }

    def _applySegmInfoAdjustmentsToMetadata(
            self, metadata_state, selection, source_pos_data
        ):
        """Set SizeZ to 1 for a segmentation of a z-projection
        (`which_z_proj` of segmInfo.csv)."""
        if self.type != 'segmentation':
            return
        # No posData without images, no segmInfo_df when loading the
        # selected file's Position failed
        segm_info_df = getattr(source_pos_data, 'segmInfo_df', None)
        if segm_info_df is None:
            return

        segm_info_key = selection
        if os.path.isfile(selection):
            filename = os.path.splitext(os.path.basename(selection))[0]
            segm_info_key = filename.removeprefix(source_pos_data.basename)
        if segm_info_key not in segm_info_df.index:
            return
        proj_method = segm_info_df.loc[segm_info_key]['which_z_proj']
        if proj_method != 'single z-slice':
            metadata_state['SizeZ'] = 1

    def _resolveSelectionState(self, selection):
        """Metadata of `selection` (cached): from `posData`, else from the
        selected file's Position, else from the file's shape, else sizes
        of 1."""
        key = self._selectionMetadataKey(selection)
        if key in self.selection_metadata_state:
            return self.selection_metadata_state[key]

        source_pos_data = self.posData
        metadata_state = {}
        if source_pos_data is not None:
            metadata_state = self._metadataFromPosData(source_pos_data)
        elif os.path.isfile(selection):
            # The selected file may be unreadable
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
                        f'[WARNING]: Could not read image shape for '
                        f'"{selection}": {shape_err}. '
                        'Using default dimensions.'
                    )

        metadata_state = self._normalizeMetadataState(metadata_state)
        self._applySegmInfoAdjustmentsToMetadata(
            metadata_state, selection, source_pos_data
        )
        self.selection_metadata_state[key] = metadata_state
        return metadata_state

    def browseSelectionFile(self):
        """Select a file chosen in a file dialog (added to the dropdown)."""
        current_text = self.selection_widget.currentText().strip()
        if os.path.isfile(current_text):
            start_dir = os.path.dirname(current_text)
        elif self.posData is not None:
            start_dir = self.posData.images_path
        else:
            start_dir = filesystem.getMostRecentPath()

        if self.type == 'image':
            filters = 'Image files (*.tif *.tiff *.npz *.npy);;All Files (*)'
        else:
            filters = 'Segmentation files (*.npz *.npy);;All Files (*)'
        filepath = getopenfilename(
            parent=self,
            caption=f'Select {self.type} file',
            basedir=start_dir,
            filters=filters
        )[0]
        if not filepath:
            return

        self.selection_widget.setCurrentIndex(
            self._ensureSelectionItem(filepath)
        )
        self.selected_value = filepath
        self.selectionChanged(filepath)

    def editSelectionMetadata(self):
        """Edit the sizes of the current selection in the metadata editor
        (they replace the cached ones)."""
        selection = (
            self.selection_widget.currentText().strip() or self.selected_value
        )
        if not selection:
            return

        metadata_state = self._resolveSelectionState(selection)
        # The editor does not block this dialog
        self.ok_button.setEnabled(False)
        self.cancel_button.setEnabled(False)
        try:
            metadataWin = WorkflowCardMetadataDialog(
                metadata_state=metadata_state,
                selection_label=self._getSelectionLabel(selection),
                parent=self,
            )
            metadataWin.exec_()
        finally:
            self.ok_button.setEnabled(True)
            self.cancel_button.setEnabled(True)
        if metadataWin.cancel:
            return

        key = self._selectionMetadataKey(selection)
        self.selection_metadata_state[key] = {
            **metadataWin.sizes,
            'img_data_shape': metadata_state['img_data_shape'],
        }
        self.selectionChanged(selection)

    def selectionChanged(self, new_selection):
        """Update the card title and emit the card's output type with the
        sizes of `new_selection`."""
        self.sigUpdateTitle.emit(
            f'{self.type}: {self._getSelectionLabel(new_selection)}'
        )
        metadata_state = self._resolveSelectionState(new_selection)
        sizes = {key: metadata_state[key] for key in _SIZE_KEYS}
        DataClass = _OUTPUT_DATA_CLASSES[self.type]
        self.sigSetOutputs.emit({0: DataClass(**sizes)})

    def ok_clicked(self):
        """Keep the current selection and report whether it is valid (an
        option or an existing file)."""
        self.selected_value = self.selection_widget.currentText()
        is_valid = (
            self.selected_value in self.selection_options
            or os.path.isfile(self.selected_value)
        )
        if is_valid:
            self.sigSelectionValid.emit()
            self.selectionChanged(self.selected_value)
        else:
            self.sigSelectionInvalid.emit(self.selected_value)
        self.hide()

    def cancel_clicked(self):
        self.hide()

    def closeEvent(self, event):
        # Closing the window (X button) is a cancel
        self.sigCancelClicked.emit()
        super().closeEvent(event)

    def get_selected_value(self):
        """The value confirmed last, else the current text."""
        if self.selected_value is not None:
            return self.selected_value
        return self.selection_widget.currentText()

    def setContent(self, content):
        """Restore the selection and the metadata of `getContent()`."""
        self.selection_metadata_state = {
            self._selectionMetadataKey(key): self._normalizeMetadataState(value)
            for key, value in content['metadata_state'].items()
        }
        value = content['selected_value']
        if not value:
            return

        self.selection_widget.setCurrentIndex(
            self._ensureSelectionItem(value)
        )
        self.selected_value = value

    def getContent(self):
        """The selection and the metadata of every selection seen
        ('selected_value', 'metadata_state')."""
        return {
            'selected_value': self.get_selected_value(),
            'metadata_state': copy.deepcopy(self.selection_metadata_state),
        }

    def saveContent(self, path):
        """Save `getContent()` to `path` (.json appended if missing)."""
        if not path.endswith('.json'):
            path += '.json'
        with open(path, 'w') as f:
            json.dump(self.getContent(), f, indent=2)

    def new_image_loaded(self, posData=None):
        """Refill the dropdown with the channels of the WorkflowGui
        (parent).

        The previous selection stays selected: if it is neither an option
        nor a file anymore it is added back in red and
        `sigSelectionInvalid` is emitted. The metadata of the options and
        files is kept (also the one restored from a saved workflow).
        """
        if posData is not None:
            self.posData = posData

        workflowGui = self.parent()
        if self.type == 'image':
            self.selection_options = list(workflowGui.img_channels)
        else:
            self.selection_options = list(workflowGui.segm_channels)

        self.selection_widget.blockSignals(True)
        self.selection_widget.clear()
        self.selection_widget.addItems(self.selection_options)
        self.selection_widget.blockSignals(False)

        self.selection_metadata_state = {
            key: value for key, value in self.selection_metadata_state.items()
            if key in self.selection_options or os.path.isfile(key)
        }

        prev_selection = self.selected_value
        if prev_selection is None:
            return
        if prev_selection in self.selection_options:
            self.selection_widget.setCurrentIndex(
                self.selection_options.index(prev_selection)
            )
        elif os.path.isfile(prev_selection):
            self.selection_widget.setCurrentIndex(
                self._ensureSelectionItem(prev_selection)
            )
        else:
            self.selection_widget.setCurrentIndex(
                self._ensureSelectionItem(prev_selection, color='red')
            )
            self.sigSelectionInvalid.emit(prev_selection)

    def loadContent(self, path):
        """Restore the content saved by `saveContent` (.json appended if
        missing), then confirm it as OK does (signals, card outputs)."""
        self.show()
        # The card settings file may be missing (path None) or malformed
        try:
            json_path = path if path.endswith('.json') else f'{path}.json'
            with open(json_path, 'r') as f:
                self.setContent(json.load(f))
        except Exception as e:
            self.logger.info(f"Failed to load content from {path}: {e}")
            traceback.print_exc()
        self.ok_clicked()
