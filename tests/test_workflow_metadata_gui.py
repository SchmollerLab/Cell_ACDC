"""Metadata of the Positions in the workflow GUI (spec: `workflow_gui`
package docstring): the prompt after loading data, the table "Metadata of
the Positions..." and the validation of the workflow on every Position
(errors block Run, warnings ask "Run anyway?")."""
import os
import shutil

import pytest
from qtpy.QtCore import Qt
from qtpy.QtGui import QColor
from qtpy.QtTest import QTest

from cellacdc.shared.widgets import message_box as widgets_message_box
from cellacdc.workflow_gui.dialogs import metadata as workflow_dialogs_metadata
from cellacdc.workflow_gui.execution import metadata as execution_metadata
from tests.test_workflow_execution import (
    BASENAME, write_position, zstack_content,
)
from tests.test_workflow_gui import (  # noqa: F401 (fixtures)
    _addCard, _answerPrompts, _clickOk, _connect, _selectExperimentFolders,
    answeredPreInit, app, buildWin, noAutoAnsweredDialogs,
)
from tests.test_workflow_metadata import set_metadata

pytestmark = [pytest.mark.gui, pytest.mark.slow]


def _experiment(
        tmp_path, PhysicalSizeX=0.5, GFP=True, metadata=True, name='exp'
    ):
    """Experiment folder `name` with two Positions (phase, segm, full
    metadata); the second with `PhysicalSizeX`, without GFP if not `GFP`
    and without metadata.csv if not `metadata`."""
    exp_path = str(tmp_path / name)
    write_position(exp_path, pos=1, channels={'phase': None, 'GFP': None})
    second = write_position(
        exp_path, pos=2,
        channels={'phase': None, 'GFP': None} if GFP else {'phase': None}
    )
    if metadata:
        set_metadata(second, PhysicalSizeX=PhysicalSizeX)
    else:
        os.remove(os.path.join(second, f'{BASENAME}metadata.csv'))
    return {exp_path: ['Position_1', 'Position_2']}


def _answerPromptsWithDetails(monkeypatch, answer):
    """Record the (title, text, details) of the message boxes shown and
    click the button with the text `answer`."""
    shown = []

    def exec_(self):
        shown.append((
            self.windowTitle(), ' '.join(label.text() for label in self.labels),
            self.detailsTextWidget.toPlainText(),
        ))
        next(
            button for button in self.buttons
            if button.text().strip() == answer
        ).click()

    monkeypatch.setattr(widgets_message_box.myMessageBox, 'exec_', exec_)
    return shown


def _loadedWindow(buildWin, selectedExpPaths):
    win = buildWin()
    win.selectedExpPaths = selectedExpPaths
    win.initData()
    win._rebuildSidebarCards(build_widgets=False)
    win.data_loaded = True
    win._setWorkflowUIEnabled(True)
    win._updateIoActionsEnabledState()
    return win


def test_loading_positions_with_mismatches_shows_one_prompt(
        buildWin, tmp_path, monkeypatch
    ):
    """New workflow on Positions whose metadata differ: one prompt lists
    the warnings, all mismatches are logged, "Show metadata table..." opens
    the table (rows: Positions, mismatching cells highlighted, sources in
    the tool tips), also from the File menu once data is loaded."""
    selectedExpPaths = _experiment(tmp_path, PhysicalSizeX=0.25, GFP=False)
    _selectExperimentFolders(monkeypatch, selectedExpPaths)
    shown = _answerPromptsWithDetails(monkeypatch, 'Show metadata table...')
    win = buildWin()
    assert not win.positionsMetadataAction.isEnabled()
    win._onNewWorkflowTriggered()
    # The window is raised after 50 ms
    QTest.qWait(100)

    # The messages (up to 10 Positions each) only in the details: a box as
    # wide as the screen, force-wrapped, with long folder names
    ((title, text, details),) = shown
    assert title == 'Metadata of the Positions'
    assert '<b>2 mismatch(es)</b>' in text
    assert 'differs' not in text
    assert details == (
        'PhysicalSizeX differs between the Positions: 0.5 in exp/Position_1; '
        '0.25 in exp/Position_2.\n\n'
        'The channel "GFP" is missing in exp/Position_2.'
    )
    assert (
        ' - [WARNING]: PhysicalSizeX differs between the Positions: 0.5 in '
        'exp/Position_1; 0.25 in exp/Position_2.'
    ) in win.records.messages

    dialog = win._positionsMetadataDialog
    assert isinstance(dialog, workflow_dialogs_metadata.PositionsMetadataDialog)
    assert dialog.isVisible()
    table = dialog.table
    assert table.rowCount() == 2
    assert table.verticalHeaderItem(1).text() == 'exp/Position_2'
    column = execution_metadata.COLUMNS.index('PhysicalSizeX')
    assert table.item(0, column).text() == '0.5'
    item = table.item(1, column)
    assert item.text() == '0.25'
    assert item.background().color() == QColor(
        *workflow_dialogs_metadata.LEVEL_COLORS['warning']
    )
    assert item.toolTip().startswith('From metadata.csv\n')
    assert table.item(0, column).background().style() == Qt.NoBrush
    assert 'PhysicalSizeX differs' in dialog.mismatchesText.toPlainText()

    assert win.positionsMetadataAction.isEnabled()
    win.positionsMetadataAction.trigger()
    assert not dialog.isVisible()
    assert win._positionsMetadataDialog is not dialog
    assert win._positionsMetadataDialog.isVisible()
    win._positionsMetadataDialog.close()


def test_loading_positions_without_mismatches_shows_no_prompt(
        buildWin, tmp_path, monkeypatch
    ):
    _selectExperimentFolders(monkeypatch, _experiment(tmp_path))
    shown = _answerPrompts(monkeypatch, answer='Ok')
    win = buildWin()
    win._onNewWorkflowTriggered()
    QTest.qWait(100)
    assert shown == []
    assert [record.name for record in win.positionsMetadata] == [
        'exp/Position_1', 'exp/Position_2'
    ]


def test_validation_reports_the_errors_on_every_position(
        buildWin, tmp_path, answeredPreInit
    ):
    """A Save segmentation card with a Position without metadata.csv: a
    validation issue on the card (the run would stop there)."""
    win = _loadedWindow(buildWin, _experiment(tmp_path, metadata=False))
    segmCard = _addCard(win, 'input_segmentation')
    saveCard = _addCard(win, 'save_segmentation', x=250)
    _connect(win, segmCard, 0, saveCard, 0)
    is_valid, errors = win.validateWorkflowGraph(log_errors=False)
    assert not is_valid
    assert errors == [
        f'card {saveCard.card_id} ("Save segmentation") cannot save the '
        'segmentation where metadata.csv is missing (the sizes are '
        'guesses): exp/Position_2. Load these Positions once in the '
        'segmentation module or in the GUI, which ask for their metadata.'
    ]
    assert win._analyzeWorkflowGraphIssues()[1] == {saveCard.card_id}
    assert win.validationStatusLabel.text() == '1 issue(s) in Workflow'

    # Fixed as the error says: Run reads the metadata again
    images_path = os.path.join(next(iter(win.selectedExpPaths)), '{}', 'Images')
    shutil.copy(
        os.path.join(images_path.format('Position_1'), f'{BASENAME}metadata.csv'),
        images_path.format('Position_2')
    )
    assert win._checkWorkflowIssues()
    assert win.validationStatusLabel.text() == 'Looking good!'


def test_validation_of_a_cancelled_new_card(buildWin, tmp_path):
    """The issues of a new card whose first dialog is open are dropped when
    it is cancelled (they were cached under a key without the card: an
    issue on a removed card, KeyError when highlighting it)."""
    win = _loadedWindow(buildWin, _experiment(tmp_path, metadata=False))
    segmCard = _addCard(win, 'input_segmentation')
    saveCard = _addCard(win, 'save_segmentation', x=250, ok=False)
    _connect(win, segmCard, 0, saveCard, 0)
    assert win.validationStatusLabel.text() == '1 issue(s) in Workflow'

    saveCardId = saveCard.card_id
    saveCard.dialog.close()
    assert list(win.dropZone.cards) == [segmCard.card_id]
    errors, issue_card_ids, _ = win._analyzeWorkflowGraphIssues()
    assert not [error for error in errors if 'Save segmentation' in error]
    assert saveCardId not in issue_card_ids


def test_validation_label_after_ok_and_after_loading_other_positions(
        buildWin, tmp_path, monkeypatch
    ):
    """The toolbar label shows the issues of a content confirmed with OK
    and of the workflow on newly loaded Positions; the table of the
    previous Positions is closed."""
    exp_path = str(tmp_path / 'exp')
    write_position(exp_path, pos=1, SizeZ=5)
    write_position(exp_path, pos=2, SizeZ=3)
    win = _loadedWindow(buildWin, {exp_path: ['Position_1', 'Position_2']})
    imgCard = _addCard(win, 'input_image')
    zCard = _addCard(win, 'zstack_manipulation', x=250)
    saveCard = _addCard(win, 'save_image', x=500)
    _connect(win, imgCard, 0, zCard, 0)
    _connect(win, zCard, 0, saveCard, 0)
    assert win.validationStatusLabel.text() == 'Looking good!'

    zCard._openDialog()
    zCard.dialog.setContent(zstack_content(
        collapse_3d_to_2d='single_plane_z_slice', single_plane_z_slice=4
    ))
    _clickOk(zCard.dialog)
    assert win.validationStatusLabel.text() == '1 issue(s) in Workflow'

    zCard._openDialog()
    zCard.dialog.setContent(zstack_content())
    _clickOk(zCard.dialog)
    assert win.validationStatusLabel.text() == 'Looking good!'
    win._showPositionsMetadata()
    dialog = win._positionsMetadataDialog

    _selectExperimentFolders(
        monkeypatch, _experiment(tmp_path, metadata=False, name='other')
    )
    _answerPrompts(monkeypatch, answer='Ok')
    for card in (imgCard, zCard, saveCard):
        win.dropZone.removeCard(card)
    segmCard = _addCard(win, 'input_segmentation')
    saveSegmCard = _addCard(win, 'save_segmentation', x=250)
    _connect(win, segmCard, 0, saveSegmCard, 0)
    assert win.validationStatusLabel.text() == 'Looking good!'
    assert win._loadExperimentData()
    assert not dialog.isVisible()
    assert win._positionsMetadataDialog is None
    assert win.validationStatusLabel.text() == '1 issue(s) in Workflow'
    # The window is raised after 50 ms
    QTest.qWait(100)


def test_metadata_table_only_with_positions(buildWin):
    """Without Positions ("continue without images") there is no table to
    show."""
    win = buildWin()
    assert win._setExperimentData({})
    assert win.data_loaded
    assert not win.positionsMetadataAction.isEnabled()


def test_warnings_do_not_block_runs_but_ask_first(
        buildWin, tmp_path, monkeypatch
    ):
    """Warnings of the workflow on the Positions: shown by the validation
    button, not issues; Run asks "Run anyway?" (Cancel stops it)."""
    win = _loadedWindow(buildWin, _experiment(tmp_path))
    imgCard = _addCard(win, 'input_image')
    saveCard = _addCard(win, 'save_image', x=250)
    warning = execution_metadata.Mismatch(
        'warning', 'Check the pixel size.', card_id=str(imgCard.card_id)
    )
    monkeypatch.setattr(
        execution_metadata, 'workflow_issues', lambda *args: [warning]
    )
    _connect(win, imgCard, 0, saveCard, 0)
    assert win.validateWorkflowGraph(log_errors=False) == (True, [])
    assert win.validationStatusLabel.text() == '1 warning(s) in Workflow'
    assert win._checkWorkflowIssues()
    box = win._validationErrorsMsgBox
    assert box.windowTitle() == 'Workflow warnings'
    assert 'Check the pixel size.' in ' '.join(
        label.text() for label in box.labels
    )
    box.close()

    saves = []
    monkeypatch.setattr(win, '_saveBeforeRun', lambda: saves.append(1))
    shown = _answerPromptsWithDetails(monkeypatch, 'Cancel')
    win._onRunWorkflowTriggered()
    # The messages only in the details (they name up to 10 Positions)
    assert [(title, details) for title, _, details in shown] == [
        ('Run anyway?', 'Check the pixel size.')
    ]
    assert 'Check the pixel size.' not in shown[0][1]
    assert saves == []

    shown = _answerPrompts(monkeypatch, answer='Run anyway')
    win._onRunWorkflowTriggered()
    assert [title for title, _ in shown] == ['Run anyway?']
    assert saves == [1]


def _zstackWindow(buildWin, tmp_path):
    """Window with image input -> z-stack -> Save image on Positions with
    SizeZ 5 and 3 (a z-slice 4 is an issue)."""
    exp_path = str(tmp_path / 'exp')
    write_position(exp_path, pos=1, SizeZ=5)
    write_position(exp_path, pos=2, SizeZ=3)
    win = _loadedWindow(buildWin, {exp_path: ['Position_1', 'Position_2']})
    imgCard = _addCard(win, 'input_image')
    zCard = _addCard(win, 'zstack_manipulation', x=250)
    saveCard = _addCard(win, 'save_image', x=500)
    _connect(win, imgCard, 0, zCard, 0)
    _connect(win, zCard, 0, saveCard, 0)
    return win, zCard


def _zSlice(z_slice):
    return zstack_content(
        collapse_3d_to_2d='single_plane_z_slice', single_plane_z_slice=z_slice
    )


def test_run_is_refused_while_a_card_dialog_is_open(
        buildWin, tmp_path, monkeypatch
    ):
    """The checks of Run read the content of open dialogs, the run the saved
    files: refused as Save (a valid z-slice typed without OK hid the saved
    z-slice 4, and the run stopped at Position_2 after saving Position_1)."""
    win, zCard = _zstackWindow(buildWin, tmp_path)
    zCard._openDialog()
    zCard.dialog.setContent(_zSlice(4))
    _clickOk(zCard.dialog)
    win.loadedWorkflowPath = str(tmp_path / 'workflow')
    win.setUnsavedWork(False)
    zCard._openDialog()
    zCard.dialog.setContent(_zSlice(1))
    runs = []
    monkeypatch.setattr(win, '_startWorkflowRun', runs.append)
    shown = _answerPrompts(monkeypatch)
    win._onRunWorkflowTriggered()
    assert runs == []
    assert [title for title, _ in shown] == ['Save blocked']
    zCard.dialog.cancel_clicked()


def test_cancel_refreshes_the_validation_label(buildWin, tmp_path):
    """The label counts the content of open dialogs (refreshed by changes
    elsewhere): Cancel restores the confirmed content and the label."""
    win, zCard = _zstackWindow(buildWin, tmp_path)
    zCard._openDialog()
    zCard.dialog.setContent(_zSlice(4))
    # E.g. a card moved meanwhile
    win._refreshWorkflowValidationLabel()
    assert win.validationStatusLabel.text() == '1 issue(s) in Workflow'
    zCard.dialog.cancel_clicked()
    assert not zCard.dialog.isVisible()
    assert win.validationStatusLabel.text() == 'Looking good!'


def test_metadata_read_again_reaches_the_preview_and_the_table(
        buildWin, tmp_path
    ):
    """A click on the label reads the metadata again (the user may have
    written metadata.csv as the prompt asked): changed, the preview loads
    its Position again and the open table shows the new values. Run stops
    a pending rebuild of the preview (the run fills its cache)."""
    selectedExpPaths = _experiment(tmp_path, metadata=False)
    win = _loadedWindow(buildWin, selectedExpPaths)
    imgCard = _addCard(win, 'input_image')
    saveCard = _addCard(win, 'save_image', x=250)
    _connect(win, imgCard, 0, saveCard, 0)
    win.preview.setImagesPath(win.data[1])
    QTest.qWait(0)
    posData = win.preview._position.posData
    # 2 frames without metadata.csv: a z-stack
    assert (posData.SizeT, posData.SizeZ) == (1, 2)
    win._showPositionsMetadata()
    dialog = win._positionsMetadataDialog

    images_path = os.path.join(next(iter(selectedExpPaths)), '{}', 'Images')
    shutil.copy(
        os.path.join(images_path.format('Position_1'), f'{BASENAME}metadata.csv'),
        images_path.format('Position_2')
    )
    assert win._checkWorkflowIssues()
    QTest.qWait(0)
    posData = win.preview._position.posData
    assert (posData.SizeT, posData.SizeZ) == (2, 1)
    newDialog = win._positionsMetadataDialog
    assert newDialog is not dialog and newDialog.isVisible()
    assert 'missing' not in newDialog.mismatchesText.toPlainText()
    newDialog.close()

    win.preview.workflowChanged()
    win.preview.runStarting()
    assert not win.preview._refreshTimer.isActive()


def test_run_asks_about_positions_that_cannot_be_read(
        buildWin, tmp_path, monkeypatch
    ):
    """A run stops at a Position that cannot be read, after running and
    saving the Positions before it: a warning (label, "Run anyway?")."""
    selectedExpPaths = _experiment(tmp_path)
    images_path = os.path.join(
        next(iter(selectedExpPaths)), 'Position_2', 'Images'
    )
    for file in os.listdir(images_path):
        if file.endswith('.tif'):
            with open(os.path.join(images_path, file), 'w') as tif:
                tif.write('not a tif')
    win = _loadedWindow(buildWin, selectedExpPaths)
    imgCard = _addCard(win, 'input_image')
    saveCard = _addCard(win, 'save_image', x=250)
    _connect(win, imgCard, 0, saveCard, 0)
    assert win.validationStatusLabel.text() == '1 warning(s) in Workflow'

    saves = []
    monkeypatch.setattr(win, '_saveBeforeRun', lambda: saves.append(1))
    shown = _answerPromptsWithDetails(monkeypatch, 'Cancel')
    win._onRunWorkflowTriggered()
    ((title, _, details),) = shown
    assert title == 'Run anyway?'
    assert details.startswith('exp/Position_2 cannot be read: ')
    assert saves == []
