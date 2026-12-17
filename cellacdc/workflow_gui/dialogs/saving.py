"""Workflow GUI dialogs of the save cards: the end name of the files that
they write into each Position, entered in the shared file name dialog
(`filenameDialog`: preview, allowed characters, overwrite warning) as in the
segmentation module.
"""
from qtpy.QtCore import Qt, Signal

from cellacdc.shared.dialogs import file_selection as dialogs_file_selection
from . import content_files as workflow_dialogs_content_files


def _basename(posData):
    """Basename of the first Position, '' without images."""
    return '' if posData is None else posData.basename


class _SaveDialogWorkflow(
        workflow_dialogs_content_files.JsonContentFile,
        dialogs_file_selection.filenameDialog
    ):
    """End name of a save card's files (content: {'end_name': str}), with
    the preview of the first Position's file name. OK refuses an empty or
    invalid name and asks before overwriting a file of the loaded data.

    Subclasses set `EXT`, `TITLE`, `HINT`, `fileBasename(basename)` (the
    basename shown before the entry) and `namesInData(workflowGui,
    basename)` (the names that OK warns about: those of any loaded Position;
    Run workflow asks again about the files of every Position).

    Args:
        workflowGui: The WorkflowGui (the loaded channels and segmentation
            files).
        posData: The first loaded Position (None without images).
    """
    sigOkClicked = Signal()
    sigCancelClicked = Signal()

    def __init__(self, workflowGui, posData=None):
        basename = _basename(posData)
        super().__init__(
            ext=self.EXT, basename=self.fileBasename(basename),
            title=self.TITLE, hintText=self.HINT,
            existingNames=self.namesInData(workflowGui, basename),
            parent=workflowGui, allowEmpty=False, defaultEntry='workflow',
            # Else the entry doubles its width at each opening
            resizeOnShow=False,
        )
        self.lineEdit.setMinimumWidth(200)

    def ok_cb(self, checked=False):
        super().ok_cb(checked)
        # The base closes the window and sets `cancel` False only for a
        # valid name
        if self.cancel:
            return
        # Closing the window later (X) is a cancel
        self.cancel = True
        self.sigOkClicked.emit()

    def closeEvent(self, event):
        # The base `ok_cb` closes the window too (with `cancel` False)
        if self.cancel:
            self.sigCancelClicked.emit()
        super().closeEvent(event)

    def keyPressEvent(self, event):
        # QDialog hides on Escape without closing: do what Cancel does
        if event.key() == Qt.Key_Escape:
            self.close()
            return
        super().keyPressEvent(event)

    def getContent(self):
        return {'end_name': self.lineEdit.text()}

    def setContent(self, content):
        self.lineEdit.setText(content['end_name'])

    def loadContent(self, path):
        # Not accepted with `ok_cb`: it would ask to overwrite the files of
        # an earlier run
        self.setContent(workflow_dialogs_content_files.readJson(path))

    def new_image_loaded(self, posData):
        """Show the basename and warn about the files of the new data
        (`posData`: its first Position, None without images)."""
        basename = _basename(posData)
        self.basename = self.fileBasename(basename)
        self.basenameLabel.setText(self.basename)
        self.existingNames = self.namesInData(self.parent(), basename)
        self.updateFilename(self.lineEdit.text())


class SaveImageDialogWorkflow(_SaveDialogWorkflow):
    """End name of the image saved as `<basename><end name>.tif` (a new
    channel) into each Position."""
    EXT = '.tif'
    TITLE = 'Save image'
    HINT = 'Name of the channel saved into each Position:'

    @staticmethod
    def fileBasename(basename):
        return basename

    @staticmethod
    def namesInData(workflowGui, basename):
        return sorted(workflowGui.img_channels_any_pos)


class SaveSegmDialogWorkflow(_SaveDialogWorkflow):
    """End name of the segmentation saved as
    `<basename>segm_<end name>.npz` (and its table as
    `<basename>acdc_output_<end name>.csv`) into each Position."""
    EXT = '.npz'
    TITLE = 'Save segmentation'
    HINT = (
        'Name of the masks (and of their table) saved into each Position:'
    )

    def __init__(self, workflowGui, posData=None):
        super().__init__(workflowGui, posData=posData)
        # Input 2 (measurements) is optional
        self.optional_inputs_n = {1: True}
        # Refuse "segm" in the entry (basename '' without images)
        self.isSegmFile = True

    @staticmethod
    def fileBasename(basename):
        # As the segmentation module names its files
        return f'{basename}segm'

    @staticmethod
    def namesInData(workflowGui, basename):
        return [
            f'{basename}{endname}.npz'
            for endname in workflowGui.segm_channels_any_pos
        ]
