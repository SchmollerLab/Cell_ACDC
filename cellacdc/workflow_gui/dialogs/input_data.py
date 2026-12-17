"""Workflow GUI dialog of the input cards (image and segmentation
selection and its sizes).
"""
import html
import logging
import os
import copy

from qtpy.QtWidgets import (
    QVBoxLayout, QLabel, QComboBox, QHBoxLayout, QPushButton,
)
from qtpy.QtGui import QColor
from qtpy.QtCore import Signal

from cellacdc import ACDC_IMAGE_EXTENSIONS, html_utils, load
from cellacdc.myutils import filesystem
from cellacdc.shared.dialogs import base as dialogs_base
from cellacdc.shared.dialogs import metadata as dialogs_metadata
from cellacdc.shared.widgets import message_box as widgets_message_box
from cellacdc.shared.widgets import push_buttons as widgets_push_buttons
from .. import data_types as workflow_data_types
from . import content_files as workflow_dialogs_content_files

# Default for dialogs created without the window's logger (card previews)
_logger = logging.getLogger(__name__)

# Sizes of a selection's metadata, in the order they are saved
_SIZE_KEYS = ('SizeT', 'SizeZ', 'SizeY', 'SizeX')
_OUTPUT_DATA_CLASSES = {
    'image': workflow_data_types.WfImageDC,
    'segmentation': workflow_data_types.WfSegmDC,
}


class WorkflowInputDataDialog(
        workflow_dialogs_content_files.JsonContentFile,
        dialogs_base.QBaseDialog
    ):
    """Selection of the input data (image channel or segmentation) of an
    input card.

    A dropdown of `selection_options` (channels or segmentation end names
    of the loaded Positions), Browse... to select any file and Metadata...
    to edit the sizes of the selection.

    The sizes of a selection are cached in `selection_metadata_state`
    (key: the selection's file path, if found; an option's file is matched
    exactly, with the basename) and saved with the selection. An option
    takes the sizes of `posData`, read again at each use (a changed
    metadata.csv reaches the card once its folder is loaded again); a
    segmentation saved as 2D (metadata row `<end name>_isSegm3D`, as the
    GUI reads it) has SizeZ 1 and the image shape without its z axis. Any
    other file is loaded once with the metadata.csv of its own folder, else
    its sizes come from its image as `loadData.setNotFoundData` reads them
    (a 2D segmentation file of z-stack images has SizeZ 1, as the run reads
    it); a file that cannot be read is invalid (Browse... refuses it with a
    warning). SizeT and SizeZ edited in the metadata editor
    (`QDialogMetadata`, which disables this dialog while it is open; SizeY
    and SizeX always come from the image) are a choice of the user: they
    replace the cached sizes, are never read again (`'edited'`) and are
    given to the run (`getContent()['edited_sizes']`). An Ok without
    changes edits nothing, and an option of data with a metadata.csv is
    not edited (the run reads each Position's metadata.csv and refuses
    other sizes).

    Args:
        selection_options (list): Available options.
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

        if type == 'image':
            ext = {'Image files': ACDC_IMAGE_EXTENSIONS}
        else:
            ext = {'Segmentation files': ('.npz', '.npy')}
        browse_button = widgets_push_buttons.browseFileButton(
            'Browse...', title=f'Select {type} file', ext=ext,
            get_start_dir_func=self._browseStartDir,
        )
        browse_button.sigPathSelected.connect(self.browseSelectionFile)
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
        return {
            key: getattr(posData, key)
            for key in (*_SIZE_KEYS, 'img_data_shape')
        }

    def _loadSelectionSourcePosData(self, selection):
        """posData of the selected file (image loaded) with the sizes of the
        metadata.csv of its folder, else of its image (as
        `loadData.setNotFoundData` reads a folder without metadata)."""
        # No QParent: an unreadable file raises (the selection is invalid)
        # instead of showing a prompt that loading would ignore
        source_pos_data = load.loadData(selection, '')
        source_pos_data.loadImgData()
        try:
            source_pos_data.loadOtherFiles(
                load_metadata=True, load_segm_data=False
            )
        except Exception as err:
            # A malformed metadata.csv, or a folder outside a Cell-ACDC
            # dataset
            self.logger.info(
                f'[WARNING]: Could not read the metadata of "{selection}": '
                f'{err}. Using the sizes of the image.'
            )
            source_pos_data.metadataFound = False
            source_pos_data.setNotFoundData()
        return source_pos_data

    def _optionFilepath(self, option):
        """File of `option` in the Images folder of `posData` ('' if
        missing), matched exactly: a suffix match finds `mGFP.tif` for the
        channel `GFP`."""
        images_path, basename = self.posData.images_path, self.posData.basename
        if self.type == 'image':
            return load.get_filename_from_channel(
                images_path, option, basename=basename
            )
        for file in load.get_segm_files(images_path):
            if os.path.splitext(file)[0] == f'{basename}{option}':
                return os.path.join(images_path, file)
        return ''

    def _selectionMetadataKey(self, selection):
        """Cache key of `selection`: the absolute path of its file (also
        of an option found in the Images folder of `posData`), else the
        stripped selection."""
        selection = selection.strip()
        filepath = selection if os.path.isfile(selection) else ''
        if not filepath and selection and self.posData is not None:
            # The Images folder may be gone or hold a malformed symlink file
            try:
                filepath = self._optionFilepath(selection)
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
            # Sizes edited in the metadata editor (a choice of the user)
            'edited': bool(metadata_state.get('edited')),
        }

    def _isSegmSavedAs2D(self, endname):
        """Whether the metadata of `posData` says that the segmentation
        file `endname` is 2D (`loadData.extractMetadata` reads the same
        row; unknown without it)."""
        metadata_df = self.posData.metadata_df
        # None without metadata.csv (`loadData.setNotFoundData`)
        if metadata_df is None:
            return False
        isSegm3Dkey = f'{endname}_isSegm3D'
        if isSegm3Dkey not in metadata_df.index:
            return False
        return str(metadata_df.at[isSegm3Dkey, 'values']).lower() != 'true'

    def _resolveSelectionState(self, selection):
        """Metadata of `selection` (cached, see the class docstring): the
        edited sizes, else from `posData` for an option (read again), else
        from the file (resolved once), else sizes of 1 (a name without
        images, not cached).

        Raises:
            Exception: The file `selection` cannot be read (e.g. no image,
                All Files): nothing is cached.
        """
        key = self._selectionMetadataKey(selection)
        cached = self.selection_metadata_state.get(key)
        isOption = (
            self.posData is not None and selection in self.selection_options
        )
        if cached is not None and (cached['edited'] or not isOption):
            return cached

        if isOption:
            metadata_state = self._metadataFromPosData(self.posData)
            if self.type == 'segmentation' and self._isSegmSavedAs2D(selection):
                # E.g. segmented on a projection of the z-stack: the shape
                # of the image without its z axis (checked by the editor)
                if metadata_state['SizeZ'] > 1:
                    shape = metadata_state['img_data_shape']
                    metadata_state['img_data_shape'] = (
                        *shape[:-3], *shape[-2:]
                    )
                metadata_state['SizeZ'] = 1
        elif os.path.isfile(selection):
            metadata_state = self._metadataFromPosData(
                self._loadSelectionSourcePosData(selection)
            )
        else:
            # No source (no images): not cached, these sizes of 1 would
            # replace the real ones when `setContent` re-keys the name to
            # its file
            return self._normalizeMetadataState({})

        metadata_state = self._normalizeMetadataState(metadata_state)
        if not isOption and self.type == 'segmentation':
            ndim = len(metadata_state['img_data_shape'])
            if ndim == 2 + (metadata_state['SizeT'] > 1):
                # A 2D segmentation of z-stack images (as the run reads
                # it, `segm_to_tzyx`): the metadata.csv of its folder has
                # the images' SizeZ
                metadata_state['SizeZ'] = 1
        self.selection_metadata_state[key] = metadata_state
        return metadata_state

    def _browseStartDir(self):
        """Folder where the file dialog of Browse... opens."""
        current_text = self.selection_widget.currentText().strip()
        if os.path.isfile(current_text):
            return os.path.dirname(current_text)
        if self.posData is not None:
            return self.posData.images_path
        return filesystem.getMostRecentPath()

    def browseSelectionFile(self, filepath):
        """Select the file chosen with Browse... (added to the dropdown),
        unless its sizes cannot be read (the user is told why)."""
        try:
            self._resolveSelectionState(filepath)
        except Exception as err:
            msg = widgets_message_box.myMessageBox(wrapText=False)
            msg.warning(
                self, 'File cannot be read', html_utils.paragraph(
                    f'The sizes of the {self.type} file<br><br>'
                    f'<code>{html.escape(filepath)}</code><br><br>'
                    f'cannot be read: {html.escape(str(err))}<br><br>'
                    'Please, select another file.<br><br>'
                    'Thank you for your patience!'
                )
            )
            return
        self.selection_widget.setCurrentIndex(
            self._ensureSelectionItem(filepath)
        )
        self.selected_value = filepath
        self.selectionChanged(filepath)

    def editSelectionMetadata(self):
        """Edit SizeT and SizeZ of the current selection in the metadata
        editor of Cell-ACDC (`QDialogMetadata`, checked against the image
        shape): they replace the cached sizes for good (see the class
        docstring for what is not edited)."""
        selection = (
            self.selection_widget.currentText().strip() or self.selected_value
        )
        if not selection:
            return

        if not self._isValidSelection(selection):
            # Its sizes are not used (OK gives the unsized type)
            msg = widgets_message_box.myMessageBox(wrapText=False)
            msg.warning(
                self, 'Selection not available', html_utils.paragraph(
                    f'<b>{html.escape(selection)}</b> is not available in '
                    'the loaded data.<br><br>'
                    'Please, select an available channel or browse a file '
                    'first.<br><br>Thank you for your patience!'
                )
            )
            return

        if (
            self.posData is not None and selection in self.selection_options
            and self.posData.metadataFound
        ):
            msg = widgets_message_box.myMessageBox(wrapText=False)
            msg.warning(
                self, 'Sizes from metadata.csv', html_utils.paragraph(
                    f'The sizes of <b>{html.escape(selection)}</b> come '
                    'from the metadata.csv file of each Position.<br><br>'
                    'To change them, correct that file and load the data '
                    'again.<br><br>Thank you for your patience!'
                )
            )
            return

        metadata_state = self._resolveSelectionState(selection)
        shape = metadata_state['img_data_shape']
        # Only the sizes: the workflow writes no metadata.csv
        metadataWin = dialogs_metadata.QDialogMetadata(
            metadata_state['SizeT'], metadata_state['SizeZ'],
            1.0, 1.0, 1.0, 1.0, True, False, False, parent=self,
            imgDataShape=None if shape is None else tuple(shape),
            askSegm3D=False, askAdditionalFields=False,
        )
        # The editor does not block this dialog (its `exec_` is not modal),
        # and as a child window it is disabled with it unless enabled
        self.setEnabled(False)
        metadataWin.setEnabled(True)
        try:
            metadataWin.exec_()
        finally:
            self.setEnabled(True)
        metadataWin.deleteLater()
        # Closed meanwhile (X, a disabled window still gets it): the card
        # restored its confirmed selection
        isSameSelection = selection == (
            self.selection_widget.currentText().strip() or self.selected_value
        )
        if metadataWin.cancel or not self.isVisible() or not isSameSelection:
            return
        sizes = (metadataWin.SizeT, metadataWin.SizeZ)
        if (
            not metadata_state['edited']
            and sizes == (metadata_state['SizeT'], metadata_state['SizeZ'])
        ):
            # Only looked: keep reading each Position's own sizes
            return

        key = self._selectionMetadataKey(selection)
        self.selection_metadata_state[key] = {
            **metadata_state,
            'SizeT': sizes[0],
            'SizeZ': sizes[1],
            'edited': True,
        }
        self.selectionChanged(selection)

    def selectionChanged(self, new_selection):
        """Update the card title and emit the card's output type with the
        sizes of `new_selection`."""
        self.sigUpdateTitle.emit(
            f'{self.type}: {self._getSelectionLabel(new_selection)}'
        )
        DataClass = _OUTPUT_DATA_CLASSES[self.type]
        if not self._isValidSelection(new_selection):
            # Unsized, as OK gives (e.g. re-added in red by
            # `new_image_loaded`): sizes of 1 or of data without the
            # channel reached the cards downstream (z-slice lowered to 1)
            self.sigSetOutputs.emit({0: DataClass()})
            return
        metadata_state = self._resolveSelectionState(new_selection)
        sizes = {key: metadata_state[key] for key in _SIZE_KEYS}
        self.sigSetOutputs.emit({0: DataClass(**sizes)})

    def _selectionError(self, selection):
        """Why `selection` is invalid (the value the card reports), None if
        it is an option or a file whose sizes can be read."""
        if selection in self.selection_options:
            return None
        if not os.path.isfile(selection):
            return selection
        try:
            self._resolveSelectionState(selection)
        except Exception as err:
            return f'{selection} cannot be read: {err}'
        return None

    def _isValidSelection(self, selection):
        return self._selectionError(selection) is None

    def _confirmSelection(self):
        """Report whether `selected_value` is valid and emit the card's
        title and outputs (unsized if it is invalid)."""
        error = self._selectionError(self.selected_value)
        if error is None:
            self.sigSelectionValid.emit()
            self.selectionChanged(self.selected_value)
        else:
            self.sigSelectionInvalid.emit(error)
            self.sigSetOutputs.emit({0: _OUTPUT_DATA_CLASSES[self.type]()})

    def ok_clicked(self):
        """Keep the current selection and confirm it."""
        self.selected_value = self.selection_widget.currentText()
        self._confirmSelection()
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
        """Restore the selection and the metadata of `getContent()` and
        confirm the selection as OK does (Cancel, undo, loading).
        'edited_sizes' is not read (it comes from 'metadata_state'; older
        files lack it)."""
        # File paths last: a name re-keyed to its file (sizes cached while
        # the data lacked it, or edited without images) must not replace
        # the file's own entry
        self.selection_metadata_state = {
            self._selectionMetadataKey(key): self._normalizeMetadataState(value)
            for key, value in sorted(
                content['metadata_state'].items(),
                key=lambda item: os.path.isfile(item[0])
            )
        }
        value = content['selected_value']
        # Empty without options (no images)
        if value:
            self.selection_widget.setCurrentIndex(
                self._ensureSelectionItem(value)
            )
        self.selected_value = value
        self._confirmSelection()

    def getContent(self):
        """The selection and the metadata of every selection seen
        ('selected_value', 'metadata_state'), and for the run the SizeT and
        SizeZ of the selection if the user edited them ('edited_sizes',
        else None: the run reads the sizes of each Position)."""
        selected_value = self.get_selected_value()
        state = self.selection_metadata_state.get(
            self._selectionMetadataKey(selected_value)
        )
        edited_sizes = None
        if state is not None and state['edited']:
            edited_sizes = {'SizeT': state['SizeT'], 'SizeZ': state['SizeZ']}
        return {
            'selected_value': selected_value,
            'metadata_state': copy.deepcopy(self.selection_metadata_state),
            'edited_sizes': edited_sizes,
        }

    def new_image_loaded(self, posData):
        """Refill the dropdown with the channels of the WorkflowGui
        (parent).

        The previous selection stays selected and is confirmed again with
        the sizes of `posData` (the window's, None without images): if it is
        neither an option nor a file anymore it is added back in red. The
        cached metadata of the options and files is kept (also the one
        restored from a saved workflow): options read their sizes again
        unless they were edited.
        """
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
        # None while the card's first dialog is open
        if prev_selection is None:
            return
        color = None if self._isValidSelection(prev_selection) else 'red'
        self.selection_widget.setCurrentIndex(
            self._ensureSelectionItem(prev_selection, color=color)
        )
        self._confirmSelection()

    def loadContent(self, path):
        """Restore the content saved by `saveContent` (.json appended if
        missing). Errors (e.g. a malformed file) are raised: the window
        reports them."""
        self.setContent(workflow_dialogs_content_files.readJson(path))
