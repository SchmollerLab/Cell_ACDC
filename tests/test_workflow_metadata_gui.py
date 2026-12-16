"""Metadata of the Positions in the workflow GUI (spec: `workflow_gui`
package docstring): the prompt after loading data, the table "Metadata of
the Positions..." and the validation of the workflow on every Position
(errors block Run, warnings ask "Run anyway?")."""
import os

import pytest
from qtpy.QtCore import Qt
from qtpy.QtGui import QColor
from qtpy.QtTest import QTest

from cellacdc.workflow_gui.dialogs import metadata as workflow_dialogs_metadata
from cellacdc.workflow_gui.execution import metadata as execution_metadata
from tests.test_workflow_execution import BASENAME, write_position
from tests.test_workflow_gui import (  # noqa: F401 (fixtures)
    _addCard, _answerPrompts, _connect, _selectExperimentFolders,
    answeredPreInit, app, buildWin, noAutoAnsweredDialogs,
)
from tests.test_workflow_metadata import set_metadata

pytestmark = [pytest.mark.gui, pytest.mark.slow]


def _experiment(tmp_path, PhysicalSizeX=0.5, GFP=True, metadata=True):
    """Experiment folder with two Positions (phase, segm, full metadata);
    the second with `PhysicalSizeX`, without GFP if not `GFP` and without
    metadata.csv if not `metadata`."""
    exp_path = str(tmp_path / 'exp')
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
    shown = _answerPrompts(monkeypatch, answer='Show metadata table...')
    win = buildWin()
    assert not win.positionsMetadataAction.isEnabled()
    win._onNewWorkflowTriggered()
    # The window is raised after 50 ms
    QTest.qWait(100)

    ((title, text),) = shown
    assert title == 'Metadata of the Positions'
    assert 'PhysicalSizeX differs between the Positions' in text
    assert 'The channel "GFP" is missing in exp/Position_2.' in text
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
    shown = _answerPrompts(monkeypatch, answer='Cancel')
    win._onRunWorkflowTriggered()
    assert [title for title, _ in shown] == ['Run anyway?']
    assert saves == []

    shown = _answerPrompts(monkeypatch, answer='Run anyway')
    win._onRunWorkflowTriggered()
    assert [title for title, _ in shown] == ['Run anyway?']
    assert saves == [1]
