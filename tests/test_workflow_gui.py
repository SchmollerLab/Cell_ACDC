"""Workflow GUI (`cellacdc.workflow_gui`, spec: package docstring): the
window builds, the sidebar renders the preview of every card, every card
type can be added to the canvas, connections and their validation, the
save/load round trip, saving never touches other files of the folder,
"proceed without images" when selecting the experiment folders, the save
cards, the open ends of the validation and running workflows."""
import copy
import json
import logging
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import skimage.io
from qtpy.QtCore import QEvent, QPoint, QPointF, Qt, QTimer
from qtpy.QtGui import QColor, QMouseEvent, QPen
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QApplication, QComboBox, QDialog

from cellacdc import _palettes
from cellacdc.myutils import app_info, filesystem, segm_models
from cellacdc.service import model_execution
from cellacdc.shared.dialogs import model_selection as dialogs_model_selection
from cellacdc.shared.dialogs import file_selection as dialogs_file_selection
from cellacdc.shared.dialogs import metadata as dialogs_metadata
from cellacdc.shared.dialogs import tracker_params as dialogs_tracker_params
from cellacdc.shared.dialogs import preprocessing as dialogs_preprocessing
from cellacdc.shared.widgets import message_box as widgets_message_box
from cellacdc.shared.widgets import push_buttons as widgets_push_buttons
from cellacdc.workflow_gui import cards as workflow_cards
from cellacdc.workflow_gui import data_types as workflow_data_types
from cellacdc.workflow_gui import main_window as workflow_main_window
from cellacdc.workflow_gui import widgets as workflow_widgets
from cellacdc.workflow_gui.dialogs import input_data as workflow_dialogs_input_data
from cellacdc.workflow_gui.dialogs import preprocessing as workflow_dialogs_preprocessing
from cellacdc.workflow_gui.dialogs import saving as workflow_dialogs_saving
from cellacdc.workflow_gui.execution import engine as workflow_execution_engine
from tests.conftest import flushDeferredDeletes

pytestmark = pytest.mark.gui

# Unpatched (the `answeredPreInit` fixture replaces it)
SEGMENT_PRE_INIT = workflow_cards.SegmentFunctions.preInitWorkflowDialog

BASENAME = 'exp_s01_'
# Problems the workflow GUI only logs (cards.py catches preview errors,
# the window catches dialog and card errors)
ERROR_WORDS = ('error', 'failed', 'traceback', 'could not')
# Content set before OK (OK refuses a pre-processing step without parameters)
CARD_CONTENTS = {
    'preprocess_image': {
        'recipe': [{
            'method': 'Gaussian Filter',
            'kwargs': {'sigma': 2.0, 'use_gpu': False},
        }],
        'keep_input_data_type': False,
    },
}


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def noAutoAnsweredDialogs(_auto_answer_blocking_dialogs):
    """Fail on prompts that the conftest watchdog had to answer."""
    yield
    assert _auto_answer_blocking_dialogs.answered == []


@pytest.fixture(autouse=True)
def noMetadataPrompt(monkeypatch):
    """No prompt about the metadata of the Positions after loading (the
    test data has minimal metadata.csv files): tested in
    test_workflow_metadata_gui.py."""
    monkeypatch.setattr(
        workflow_main_window.WorkflowGui, '_warnPositionsMetadata',
        lambda self: None
    )


class _Records(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())

    def errors(self):
        return [
            message for message in self.messages
            if any(word in message.lower() for word in ERROR_WORDS)
        ]


@pytest.fixture
def expPath(tmp_path):
    """Experiment folder with one 2-frame Position (phase, segm, metadata)."""
    images_path = tmp_path / 'exp' / 'Position_1' / 'Images'
    os.makedirs(images_path)
    skimage.io.imsave(
        images_path / f'{BASENAME}phase.tif',
        np.zeros((2, 10, 10), dtype=np.uint16), check_contrast=False
    )
    segm = np.zeros((2, 10, 10), dtype=np.uint32)
    segm[:, 2:5, 2:5] = 1
    np.savez_compressed(images_path / f'{BASENAME}segm.npz', segm)
    pd.DataFrame({
        'Description': ['SizeT', 'SizeZ', 'basename', 'channel_0_name'],
        'values': [2, 1, BASENAME, 'phase'],
    }).to_csv(images_path / f'{BASENAME}metadata.csv', index=False)
    return str(tmp_path / 'exp')


@pytest.fixture
def cardRecords():
    """Warnings of `cards.py` (e.g. "Failed to render dialog preview")."""
    records = _Records()
    workflow_cards._logger.addHandler(records)
    yield records
    workflow_cards._logger.removeHandler(records)


@pytest.fixture
def buildWin(app, monkeypatch):
    """Build and `run()` real `WorkflowGui` windows: no git subprocesses
    (`_log_system_info`), `sys.stdout`/`sys.stderr` restored after the test
    (`setupLogger` replaces them, closing a window restores them only while
    they are its own). Each window gets `.records` with every message of its
    logger."""
    monkeypatch.setattr(app_info, '_log_system_info', lambda *a, **k: None)
    monkeypatch.setattr(sys, 'stdout', sys.stdout)
    monkeypatch.setattr(sys, 'stderr', sys.stderr)
    windows = []

    def build():
        win = workflow_main_window.WorkflowGui()
        win.run()
        win.records = _Records()
        win.logger.addHandler(win.records)
        windows.append(win)
        return win

    yield build

    for win in windows:
        # Else closeEvent asks to save (closing also closes the logger)
        win.unsaved_work = False
        win.close()
        win.deleteLater()


@pytest.fixture
def answeredPreInit(monkeypatch):
    """The first dialogs of the Segment and Track cards answered
    (thresholding, Cell-ACDC tracker: no model packages are imported)."""
    monkeypatch.setattr(
        workflow_cards.SegmentFunctions, 'preInitWorkflowDialog',
        lambda self, workflowGui=None: 'thresholding'
    )
    monkeypatch.setattr(
        workflow_cards.TrackingFunctions, 'preInitWorkflowDialog',
        lambda self, workflowGui=None: 'CellACDC'
    )


@pytest.fixture
def loadedWin(buildWin, expPath, answeredPreInit):
    """A window with the experiment folder loaded (sidebar without the card
    previews, tested in `test_window_renders_every_card_preview`)."""
    win = buildWin()
    win.selectedExpPaths = {expPath: ['Position_1']}
    win.initData()
    win._rebuildSidebarCards(build_widgets=False)
    win.data_loaded = True
    win._setWorkflowUIEnabled(True)
    win._updateIoActionsEnabledState()
    return win


def _functionsByKey(card_key):
    for functions in workflow_main_window.FUNCTIONS_TO_ADD:
        if functions.card_key == card_key:
            return functions
    raise KeyError(card_key)


def _clickOk(dialog):
    okButton = getattr(dialog, 'okButton', None)
    if okButton is None:
        okButton = getattr(dialog, 'ok_button', None)
    if okButton is None:
        okButton = next(
            button for button in
            dialog.findChildren(widgets_push_buttons.okPushButton)
            if button.isVisible()
        )
    okButton.click()


def _addCard(win, card_key, x=0, y=0, ok=True):
    """Drop the card `card_key` on the canvas, click OK in its dialog."""
    ids_before = set(win.dropZone.cards)
    win.addDroppedCard(_functionsByKey(card_key).title, x, y)
    (card_id,) = set(win.dropZone.cards) - ids_before
    card = win.dropZone.cards[card_id].widget()
    assert card.dialog.isVisible()
    if card_key in CARD_CONTENTS:
        card.dialog.setContent(CARD_CONTENTS[card_key])
    if ok:
        _clickOk(card.dialog)
        assert not card.dialog.isVisible()
    return card


def _connect(win, outCard, outIdx, inCard, inIdx, outputFirst=True):
    """Click the output circle and the input circle (in either order)."""
    clicks = [(outCard, True, outIdx), (inCard, False, inIdx)]
    if not outputFirst:
        clicks.reverse()
    for card, is_output, index in clicks:
        win.dropZone.handleCircleClick(card, is_output, index, QPointF())
    return ((outCard.card_id, outIdx), (inCard.card_id, inIdx))


@pytest.mark.slow
def test_window_renders_every_card_preview(buildWin, expPath, cardRecords):
    win = buildWin()
    # Disabled until experiment data is loaded
    assert not win.sidebar.isEnabled()
    assert not win.saveAction.isEnabled()

    win.selectedExpPaths = {expPath: ['Position_1']}
    win.initData()
    assert win.img_channels == ['phase']
    assert win.segm_channels == ['segm']
    assert win.posData.SizeT == 2
    # From the image: the metadata has no SizeY/SizeX
    assert (win.posData.SizeY, win.posData.SizeX) == (10, 10)

    win._rebuildSidebarCards(build_widgets=True)
    previews = [
        win.sidebar.itemWidget(win.sidebar.item(i))
        for i in range(win.sidebar.count())
    ]
    previews = [
        widget for widget in previews
        if isinstance(widget, workflow_widgets.WorkflowCardListWidget)
    ]
    assert (
        [widget.functions for widget in previews]
        == workflow_main_window.FUNCTIONS_TO_ADD
    )
    assert cardRecords.messages == []
    assert win.records.errors() == []


def test_every_card_type_can_be_added(loadedWin, cardRecords):
    win = loadedWin
    cards = _buildWorkflow(win)
    keys = [f.card_key for f in workflow_main_window.FUNCTIONS_TO_ADD]
    assert list(cards) == keys
    for card_key, card in cards.items():
        assert card.functions.card_key == card_key
    assert len(win.dropZone.cards) == len(keys)
    assert len(win.dropZone.connection_lines) == 4
    assert win.unsaved_work
    assert cardRecords.messages == []
    assert win.records.errors() == []


def test_connections_and_validation(loadedWin):
    win = loadedWin
    imgCard = _addCard(win, 'input_image')
    segmCard = _addCard(win, 'input_segmentation', x=250)
    segmentCard = _addCard(win, 'segment', y=300)
    assert isinstance(imgCard.output_types[0], workflow_data_types.WfImageDC)
    assert imgCard.output_types[0].SizeT == 2

    is_valid, errors = win.validateWorkflowGraph(log_errors=False)
    assert not is_valid
    assert any('missing required input port(s): 1' in e for e in errors)

    imgLine = _connect(win, imgCard, 0, segmentCard, 0)
    assert win.dropZone.lines == [imgLine]
    assert win.dropZone.line_to_visual_line_mapping.keys() == {imgLine}
    # Only the open ends are left (`test_open_ends_are_issues`)
    _is_valid, errors = win.validateWorkflowGraph(log_errors=False)
    assert [e for e in errors if 'unconnected output' not in e] == []
    # The segmentation card gets the type of its input
    assert segmentCard.dialog.curr_input_types[0] == imgCard.output_types[0]

    # An input takes one connection, in both click orders
    _connect(win, segmCard, 0, segmentCard, 0)
    _connect(win, segmCard, 0, segmentCard, 0, outputFirst=False)
    assert win.dropZone.lines == [imgLine]
    assert len(win.dropZone.connection_lines) == 1

    # A connection between incompatible types is reported by the validation
    visualLine = win.dropZone.line_to_visual_line_mapping[imgLine]
    win.dropZone.removeConnectionLine(visualLine)
    assert win.dropZone.lines == []
    assert win.dropZone.connection_lines == []
    segmLine = _connect(win, segmCard, 0, segmentCard, 0, outputFirst=False)
    assert win.dropZone.lines == [segmLine]
    is_valid, errors = win.validateWorkflowGraph(log_errors=False)
    assert not is_valid
    assert any(e.startswith('Type mismatch') for e in errors)
    _errors, issueCards, issueLines = win._analyzeWorkflowGraphIssues()
    assert issueLines == [segmLine]
    # The image card for its open end
    assert issueCards == {
        imgCard.card_id, segmCard.card_id, segmentCard.card_id
    }

    # Undo takes back the last connection
    win._onUndoTriggered()
    assert win.dropZone.lines == []
    assert len(win.dropZone.cards) == 3


def _buildWorkflow(win):
    """Every card type; image -> pre-process -> segmentation, segmentation
    and image -> measurements."""
    cards = {
        functions.card_key: _addCard(win, functions.card_key, x=250*i)
        for i, functions in enumerate(workflow_main_window.FUNCTIONS_TO_ADD)
    }
    _connect(win, cards['input_image'], 0, cards['preprocess_image'], 0)
    _connect(win, cards['preprocess_image'], 0, cards['segment'], 0)
    _connect(
        win, cards['input_segmentation'], 0, cards['set_measurements'], 0
    )
    _connect(win, cards['input_image'], 0, cards['set_measurements'], 1)
    return cards


def _workflowSummary(win):
    """Cards (key, title, position) and connections by card order."""
    ids = sorted(win.dropZone.cards)
    cards = []
    for card_id in ids:
        proxy = win.dropZone.cards[card_id]
        card = proxy.widget()
        cards.append((
            card.functions.card_key, card.title,
            (proxy.pos().x(), proxy.pos().y())
        ))
    lines = sorted(
        ((ids.index(a), i), (ids.index(b), j))
        for (a, i), (b, j) in win.dropZone.lines
    )
    return cards, lines


@pytest.mark.slow
def test_save_load_round_trip(loadedWin, buildWin, tmp_path, cardRecords):
    win = loadedWin
    _buildWorkflow(win)
    saved = _workflowSummary(win)
    assert len(saved[1]) == 4
    save_dir = str(tmp_path / 'workflow')

    main_json_path = win.saveWorkflow(save_dir)
    assert main_json_path == os.path.join(save_dir, 'main.json')
    assert not win.unsaved_work
    assert win.verifyWorkflowSaveFiles(save_dir)
    with open(main_json_path) as file:
        main_data = json.load(file)
    assert list(main_data['selectedExpPaths'].values()) == [['Position_1']]

    other = buildWin()
    assert other._loadWorkflowFromPath(save_dir)
    assert _workflowSummary(other) == saved
    other._populateOpenRecentWorkflowsMenu()
    assert [
        action.text() for action in other.openRecentWorkflowMenu.actions()
    ] == [save_dir.replace('\\', '/')]
    assert other.data_loaded and other.sidebar.isEnabled()
    assert not other.unsaved_work
    # Same issues (the inputs left unconnected)
    assert (
        other.validateWorkflowGraph(log_errors=False)
        == win.validateWorkflowGraph(log_errors=False)
    )
    loaded = {
        proxy.widget().functions.card_key: proxy.widget()
        for proxy in other.dropZone.cards.values()
    }
    assert loaded['input_image'].dialog.get_selected_value() == 'phase'
    expected = CARD_CONTENTS['preprocess_image']
    content = loaded['preprocess_image'].dialog.getContent()
    assert [
        (step['method'], step['kwargs']) for step in content['recipe']
    ] == [(step['method'], step['kwargs']) for step in expected['recipe']]
    assert content['keep_input_data_type'] is False
    # Saved again unchanged
    assert other.saveWorkflow(save_dir) is not None
    assert other.records.errors() == []
    assert cardRecords.messages == []


def test_saving_keeps_other_files_of_the_folder(loadedWin, tmp_path):
    win = loadedWin
    save_dir = tmp_path / 'workflow'
    (save_dir / 'user_folder').mkdir(parents=True)
    (save_dir / 'backups' / 'my_backup').mkdir(parents=True)
    userFiles = {
        save_dir / 'notes.txt': 'user notes',
        # Same extension as the card settings files
        save_dir / 'settings.json': '{"user": 1}',
        save_dir / 'user_folder' / 'data.csv': 'a,b',
        save_dir / 'backups' / 'my_backup' / 'main.json': '{}',
    }
    for path, text in userFiles.items():
        path.write_text(text)

    imgCard = _addCard(win, 'input_image')
    measCard = _addCard(win, 'set_measurements', x=250)
    _connect(win, imgCard, 0, measCard, 1)
    win.saveWorkflow(str(save_dir))
    firstCardFiles = set(os.listdir(save_dir))
    # A removed card leaves no file behind at the next save
    measCard._deleteCard()
    for _ in range(6):
        assert win.saveWorkflow(str(save_dir)) is not None

    for path, text in userFiles.items():
        assert path.read_text() == text
    measFiles = {name for name in firstCardFiles if 'measurements' in name}
    assert measFiles
    assert not measFiles & set(os.listdir(save_dir))
    backups = os.listdir(save_dir / 'backups')
    assert 'my_backup' in backups
    workflowBackups = [name for name in backups if name != 'my_backup']
    assert len(workflowBackups) == 5
    for name in workflowBackups:
        backupFiles = os.listdir(save_dir / 'backups' / name)
        assert 'workflow.ini' in backupFiles
        for filename in backupFiles:
            assert filename not in ('notes.txt', 'settings.json')


@pytest.mark.slow
def test_new_workflow_without_images(
        buildWin, monkeypatch, answeredPreInit, cardRecords
    ):
    win = buildWin()
    selectWindows = []

    def exec_(self):
        selectWindows.append(self)
        self.ok_cb()

    # Ok with an empty list of experiment folders
    monkeypatch.setattr(
        dialogs_file_selection.SelectFoldersToAnalyse, 'exec_', exec_
    )
    win._onNewWorkflowTriggered()
    # The window is raised after 50 ms
    QTest.qWait(100)
    assert len(selectWindows) == 1
    assert selectWindows[0].allowEmptySelection
    assert win.data_loaded
    assert win.selectedExpPaths == {}
    assert win.img_channels == [] and win.segm_channels == []
    assert win.sidebar.isEnabled() and win.dropZone.isEnabled()
    assert win.saveAction.isEnabled()
    assert cardRecords.messages == []
    assert win.records.errors() == []

    # Every card type works without images; the input cards report their
    # empty selection (the card blinks, then turns red)
    cards = _buildWorkflow(win)
    assert cards['input_image']._has_invalid_selection
    assert cards['input_segmentation']._has_invalid_selection
    assert cardRecords.messages == []
    assert win.records.errors() == []

    # Cancel keeps the loaded state
    monkeypatch.setattr(
        dialogs_file_selection.SelectFoldersToAnalyse, 'exec_',
        lambda self: None
    )
    assert not win._loadExperimentData()
    assert win.data_loaded


def test_deleting_blinking_cards_stops_their_timers(loadedWin):
    """Cards blink on an invalid selection and on validation issues: their
    timers go with the card (else a slot styles a deleted widget, which
    aborts the app, e.g. deleting the card or Undo within 2 s)."""
    win = loadedWin
    imgCard = _addCard(win, 'input_image')
    # Its output is no open end: not blinked by the validation
    _connect(win, imgCard, 0, _addCard(win, 'save_image', x=500), 0)
    segmentCard = _addCard(win, 'segment', x=250)
    imgCard.dialog.sigSelectionInvalid.emit('missing_channel')
    assert imgCard._has_invalid_selection
    # The segmentation card misses its input
    win._onValidationStatusLabelClicked()
    win._validationErrorsMsgBox.close()
    timers = [
        imgCard._selection_invalid_blinker.timer,
        segmentCard._workflow_issue_blinker.timer,
        segmentCard.settingsButton._workflow_issue_blinker.timer,
    ]
    assert all(timer.isActive() for timer in timers)
    imgCard._deleteCard()
    segmentCard._deleteCard()
    flushDeferredDeletes()
    for timer in timers:
        with pytest.raises(RuntimeError, match='deleted'):
            timer.isActive()


def test_segment_card_reads_the_model_parameters_in_its_environment(
        loadedWin, monkeypatch
    ):
    """The Segment card gets a model's parameters from `ModelExecution` (the
    model's environment, as in the segmentation module) and never imports
    the model in the main environment; cancelling the preparation cancels
    the card (restored cards raise, loadWorkflow then skips them)."""
    win = loadedWin
    thresholding = segm_models.import_segment_module('thresholding')
    spec = (*segm_models.getModelArgSpec(thresholding), None)
    answers = [spec, None, None]
    calls = []

    class FakeExecution:
        def __init__(self, model_name):
            self.model_name = model_name

        def prepare(self):
            calls.append(('prepare', self.model_name))
            return answers.pop(0)

        def cancel_preparation(self):
            calls.append(('stop worker', self.model_name))

    class FakeSelectModel:
        def __init__(self, *args, **kwargs):
            self.selectedModel = 'cellpose_v3'

        def exec_(self):
            pass

        def deleteLater(self):
            pass

    def importForbidden(*args, **kwargs):
        raise AssertionError('model imported in the main environment')

    monkeypatch.setattr(
        model_execution.ModelExecution, 'for_qt',
        classmethod(lambda cls, model_name, parent, log_func=None:
                    FakeExecution(model_name))
    )
    monkeypatch.setattr(
        dialogs_model_selection, 'QDialogSelectModel', FakeSelectModel
    )
    monkeypatch.setattr(segm_models, 'import_segment_module', importForbidden)
    monkeypatch.setattr(
        workflow_cards.SegmentFunctions, 'preInitWorkflowDialog',
        SEGMENT_PRE_INIT
    )

    card = _addCard(win, 'segment')
    assert card.dialog.model_name == 'cellpose_v3'
    assert calls == [('prepare', 'cellpose_v3'), ('stop worker', 'cellpose_v3')]

    calls.clear()
    win.addDroppedCard(_functionsByKey('segment').title, 0, 300)
    assert calls == [('prepare', 'cellpose_v3'), ('stop worker', 'cellpose_v3')]
    assert len(win.dropZone.cards) == 1

    # A model not prepared in this window yet (cellpose_v3 is reused)
    with pytest.raises(RuntimeError, match='cancelled'):
        workflow_cards.SegmentFunctions().setupDialog(
            workflowGui=win, preInitWorkflow_res='cellpose_v4'
        )


# --- widgets fixes ---


def _mouseEvent(kind, button, buttons, globalPos):
    """Mouse event at `globalPos` (the cards move by global deltas)."""
    return QMouseEvent(
        kind, QPointF(0, 0), QPointF(*globalPos), button, buttons,
        Qt.NoModifier
    )


def test_replaced_cards_delete_their_dialogs(loadedWin):
    """Undo/redo, load and New replace the cards (`removeCard`): their
    dialogs go with them (an open one stayed visible, did nothing and
    blocked saving; every restore leaked one dialog per card)."""
    win = loadedWin
    card = _addCard(win, 'input_image')
    _addCard(win, 'input_segmentation', x=250)
    card._openDialog()
    openDialog = card.dialog
    numDialogs = len(win.findChildren(QDialog))

    win._onUndoTriggered()
    win._onRedoTriggered()
    flushDeferredDeletes()

    with pytest.raises(RuntimeError, match='deleted'):
        openDialog.isVisible()
    assert len(win.findChildren(QDialog)) == numDialogs


def test_removing_the_start_card_cancels_the_connection(loadedWin):
    """A connection started on a card that is then deleted (or replaced by
    undo) is cancelled: the next click on an input connected a card that no
    longer existed (RuntimeError, a dangling connection saved)."""
    win = loadedWin
    zone = win.dropZone
    imgCard = _addCard(win, 'input_image')
    segmentCard = _addCard(win, 'segment', x=250)

    zone.handleCircleClick(imgCard, True, 0, QPointF())
    imgCard._deleteCard()
    flushDeferredDeletes()
    zone.handleCircleClick(segmentCard, False, 0, QPointF())
    assert zone.lines == []
    # The click started a new connection
    assert zone.connection_start[0] is segmentCard

    zone.cancelConnection()
    zone.handleCircleClick(segmentCard, False, 0, QPointF())
    win._onUndoTriggered()
    assert zone.connection_start is None


def test_moving_a_card_is_an_undoable_unsaved_change(loadedWin):
    """main.json saves the card positions: moving a card is a change to
    save (closing asks) and to undo."""
    win = loadedWin
    card = _addCard(win, 'input_image')
    proxy = card.graphics_proxy
    startPos = proxy.pos()
    win.setUnsavedWork(False)  # As after saving
    left, noButton = Qt.LeftButton, Qt.NoButton

    # A click is no move
    card.mousePressEvent(
        _mouseEvent(QEvent.MouseButtonPress, left, left, (100, 100))
    )
    card.mouseReleaseEvent(
        _mouseEvent(QEvent.MouseButtonRelease, left, noButton, (100, 100))
    )
    assert not win.unsaved_work

    card.mousePressEvent(
        _mouseEvent(QEvent.MouseButtonPress, left, left, (100, 100))
    )
    card.mouseMoveEvent(
        _mouseEvent(QEvent.MouseMove, noButton, left, (130, 140))
    )
    card.mouseReleaseEvent(
        _mouseEvent(QEvent.MouseButtonRelease, left, noButton, (130, 140))
    )
    assert proxy.pos() == startPos + QPointF(30, 40)
    assert win.unsaved_work

    win._onUndoTriggered()
    (restoredProxy,) = win.dropZone.cards.values()
    assert restoredProxy.pos() == startPos


def test_highlighting_a_blinking_line_again_restores_its_pen(loadedWin):
    """A line highlighted again while it blinks red gets its own pen back
    (it stayed red), and the blink timers are deleted."""
    win = loadedWin
    imgCard = _addCard(win, 'input_image')
    segmentCard = _addCard(win, 'segment', x=250)
    lineKey = _connect(win, imgCard, 0, segmentCard, 0)
    line = win.dropZone.line_to_visual_line_mapping[lineKey]
    originalPen = QPen(line.pen())
    numTimers = len(win.dropZone.findChildren(QTimer))

    line.highlightError()
    line._toggleErrorHighlightPen()  # Red
    line.highlightError()
    line.clearErrorHighlight()
    flushDeferredDeletes()

    assert line.pen() == originalPen
    assert len(win.dropZone.findChildren(QTimer)) == numTimers


# --- cards fixes ---


def _fakeSegmentModel(monkeypatch):
    """The Segment card's model choice answered 'cellpose_v3', its
    preparation (`ModelExecution.prepare`) answered with the thresholding
    parameters; returns the list of the prepared model names."""
    thresholding = segm_models.import_segment_module('thresholding')
    spec = (*segm_models.getModelArgSpec(thresholding), None)
    prepared = []

    class FakeExecution:
        def __init__(self, model_name):
            self.model_name = model_name

        def prepare(self):
            prepared.append(self.model_name)
            return spec

        def cancel_preparation(self):
            pass

    class FakeSelectModel:
        def __init__(self, *args, **kwargs):
            self.selectedModel = 'cellpose_v3'

        def exec_(self):
            pass

        def deleteLater(self):
            pass

    monkeypatch.setattr(
        model_execution.ModelExecution, 'for_qt',
        classmethod(lambda cls, model_name, parent, log_func=None:
                    FakeExecution(model_name))
    )
    monkeypatch.setattr(
        dialogs_model_selection, 'QDialogSelectModel', FakeSelectModel
    )
    monkeypatch.setattr(
        workflow_cards.SegmentFunctions, 'preInitWorkflowDialog',
        SEGMENT_PRE_INIT
    )
    return prepared


def test_undo_and_redo_do_not_prepare_the_segment_model_again(
        loadedWin, monkeypatch
    ):
    """Undo and redo rebuild every card: the Segment card reuses the model
    parameters read in this window (else each Ctrl+Z/Ctrl+Y started a model
    worker, could ask the environment again and, if cancelled, dropped the
    card)."""
    win = loadedWin
    prepared = _fakeSegmentModel(monkeypatch)
    _addCard(win, 'segment')
    _addCard(win, 'input_image', x=250)
    win._onUndoTriggered()
    assert len(win.dropZone.cards) == 1
    win._onRedoTriggered()
    assert prepared == ['cellpose_v3']
    assert len(win.dropZone.cards) == 2
    segmentCard, = [
        proxy.widget() for proxy in win.dropZone.cards.values()
        if proxy.widget().functions.card_key == 'segment'
    ]
    assert segmentCard.dialog.model_name == 'cellpose_v3'
    assert win.records.errors() == []


@pytest.mark.slow
def test_the_selection_scan_sees_the_tracker_list_of_the_track_card():
    """`test_single_choices_read_by_index_require_a_selection` only sees
    lists built and indexed in the same function: it must see the tracker
    list (else removing its `allowEmptySelection=False` goes unnoticed and
    OK on an emptied list raises IndexError)."""
    import ast
    import inspect
    import textwrap
    from tests import test_list_selection_required

    source = textwrap.dedent(inspect.getsource(
        workflow_cards.TrackingFunctions.preInitWorkflowDialog
    ))
    scope = ast.parse(source).body[0]
    found = test_list_selection_required._unchecked_single_choices(scope)
    assert [row[1:] for row in found] == [('dialog', False)]


def test_measurements_connected_to_input_0_of_uniform_cards(loadedWin):
    """Cards whose inputs take the sizes of input 0 (combine channels,
    post-processing) accept a measurements output on input 0 (it has no
    sizes): the validation reports the wrong type."""
    win = loadedWin
    measCard = _addCard(win, 'set_measurements')
    for x, card_key in ((250, 'combine_channels'), (500, 'postprocess_segmentation')):
        card = _addCard(win, card_key, x=x)
        line = _connect(win, measCard, 0, card, 0)
        assert line in win.dropZone.lines
    _is_valid, errors = win.validateWorkflowGraph(log_errors=False)
    assert sum(error.startswith('Type mismatch') for error in errors) == 2


# --- main window fixes ---


def _answerPrompts(monkeypatch, answer=None, buttons=None):
    """Record the (title, text) of the message boxes shown and click the
    button with the text `answer` (None: closed, i.e. cancelled). The texts
    of their bottom buttons are appended to the list `buttons`, if given."""
    shown = []

    def exec_(self):
        shown.append((
            self.windowTitle(), ' '.join(label.text() for label in self.labels)
        ))
        if buttons is not None:
            # Parented to the box only when it is shown
            layout = self.buttonsLayout
            buttons.append([
                layout.itemAt(i).widget().text().strip()
                for i in range(layout.count())
            ])
        if answer is not None:
            next(
                button for button in self.buttons
                if button.text().strip() == answer
            ).click()

    monkeypatch.setattr(widgets_message_box.myMessageBox, 'exec_', exec_)
    return shown


def _writeExperiment(exp_path, SizeT, shape=(10, 10), SizeZ=1, channel='phase'):
    """Experiment folder like `expPath` with `SizeT` frames of `shape`
    (`SizeZ` is only in the metadata)."""
    images_path = os.path.join(exp_path, 'Position_1', 'Images')
    os.makedirs(images_path)
    skimage.io.imsave(
        os.path.join(images_path, f'{BASENAME}{channel}.tif'),
        np.zeros((SizeT, *shape), dtype=np.uint16), check_contrast=False
    )
    np.savez_compressed(
        os.path.join(images_path, f'{BASENAME}segm.npz'),
        np.zeros((SizeT, *shape), dtype=np.uint32)
    )
    pd.DataFrame({
        'Description': ['SizeT', 'SizeZ', 'basename', 'channel_0_name'],
        'values': [SizeT, SizeZ, BASENAME, channel],
    }).to_csv(os.path.join(images_path, f'{BASENAME}metadata.csv'), index=False)
    return exp_path


def _selectExperimentFolders(monkeypatch, selectedExpPaths):
    """The folder selection of New/Open New Image Folder... answered."""
    def exec_(self):
        self.cancel = False
        self.selectedExpFolderToPosFoldernamesMapper = selectedExpPaths

    monkeypatch.setattr(
        dialogs_file_selection.SelectFoldersToAnalyse, 'exec_', exec_
    )


def _savedFiles(save_dir):
    return {
        name: (save_dir / name).read_bytes()
        for name in os.listdir(save_dir) if (save_dir / name).is_file()
    }


def test_failed_save_keeps_the_saved_workflow(loadedWin, tmp_path, monkeypatch):
    """A card that cannot be saved (disk full, dialog error) leaves the
    previous save untouched and is reported (it removed main.json first and
    the exception escaped the Save slot)."""
    win = loadedWin
    imgCard = _addCard(win, 'input_image')
    save_dir = tmp_path / 'workflow'
    win.saveWorkflow(str(save_dir))
    saved = _savedFiles(save_dir)
    _addCard(win, 'segment', x=250)

    def saveContent(path):
        raise OSError('No space left on device')

    monkeypatch.setattr(imgCard.dialog, 'saveContent', saveContent)
    buttons = []
    shown = _answerPrompts(monkeypatch, buttons=buttons)
    assert win.saveWorkflow(str(save_dir)) is None
    assert win.unsaved_work
    assert _savedFiles(save_dir) == saved
    assert win.verifyWorkflowSaveFiles(str(save_dir))
    assert len(shown) == 1
    title, text = shown[0]
    assert title == 'Workflow not saved'
    assert 'No space left on device' in text
    # The prompt says "details in the log"
    assert 'Show log file...' in buttons[0]


def test_load_workflow_asks_to_save_unsaved_changes(loadedWin, monkeypatch):
    win = loadedWin
    _addCard(win, 'input_image')
    assert win.unsaved_work
    folderPrompts = []
    monkeypatch.setattr(
        win, 'selectSaveFolder', lambda save=True: folderPrompts.append(save)
    )
    shown = _answerPrompts(monkeypatch, 'Cancel')
    win._onLoadWorkflowTriggered()
    assert [title for title, _ in shown] == ['Unsaved workflow changes']
    assert folderPrompts == []
    assert len(win.dropZone.cards) == 1


@pytest.mark.slow
def test_open_new_image_folder_keeps_unsaved_changes(
        loadedWin, expPath, tmp_path, monkeypatch
    ):
    """The card edits and the folder choice (saved in main.json) stay
    unsaved after Open New Image Folder... (it cleared the flag)."""
    win = loadedWin
    _selectExperimentFolders(monkeypatch, {expPath: ['Position_1']})
    _addCard(win, 'input_image')
    win._onLoadImagesTriggered()
    assert win.unsaved_work

    win.saveWorkflow(str(tmp_path / 'workflow'))
    assert not win.unsaved_work
    win._onLoadImagesTriggered()
    assert win.unsaved_work
    # The window is raised after 50 ms
    QTest.qWait(100)


def test_workflow_with_missing_experiment_folder(
        loadedWin, tmp_path, monkeypatch
    ):
    """A workflow whose experiment folder was moved: the current workflow
    and its data stay (they were replaced, Save saved the moved paths), the
    user is told and can load the workflow without images."""
    win = loadedWin
    imgCard = _addCard(win, 'input_image')
    save_dir = tmp_path / 'workflow'
    win.saveWorkflow(str(save_dir))
    main_json_path = save_dir / 'main.json'
    main_data = json.loads(main_json_path.read_text())
    main_data['selectedExpPaths'] = {str(tmp_path / 'moved'): ['Position_1']}
    main_json_path.write_text(json.dumps(main_data))
    selectedExpPaths, posData = win.selectedExpPaths, win.posData

    shown = _answerPrompts(monkeypatch, 'Cancel')
    assert not win._loadWorkflowFromPath(str(save_dir))
    assert [title for title, _ in shown] == ['Experiment data not loaded']
    assert 'moved' in shown[0][1]
    assert win.selectedExpPaths == selectedExpPaths
    assert win.posData is posData
    assert win.dropZone.isEnabled() and win.saveAction.isEnabled()
    assert [proxy.widget() for proxy in win.dropZone.cards.values()] == [
        imgCard
    ]

    shown = _answerPrompts(monkeypatch, 'Continue without images')
    assert win._loadWorkflowFromPath(str(save_dir))
    assert len(shown) == 1
    assert win.selectedExpPaths == {}
    assert win.posData is None
    (proxy,) = win.dropZone.cards.values()
    assert proxy.widget() is not imgCard
    assert proxy.widget().functions.card_key == 'input_image'


def test_input_cards_get_the_new_experiment_data(
        loadedWin, tmp_path, monkeypatch
    ):
    """After Open New Image Folder... the input cards use the new
    experiment (they kept the sizes of the previous one)."""
    win = loadedWin
    imgCard = _addCard(win, 'input_image')
    assert imgCard.output_types[0].SizeT == 2
    exp_path = _writeExperiment(str(tmp_path / 'exp2'), 5, shape=(20, 30))
    _selectExperimentFolders(monkeypatch, {exp_path: ['Position_1']})
    win._onLoadImagesTriggered()
    assert win.posData.SizeT == 5
    assert imgCard.dialog.posData is win.posData
    _clickOk(imgCard.dialog)
    assert imgCard.output_types[0].SizeT == 5
    # From the image: the metadata has no SizeY/SizeX
    assert _outputSize(imgCard) == (20, 30)
    # The window is raised after 50 ms
    QTest.qWait(100)


@pytest.mark.slow
def test_channels_keep_the_order_of_the_first_position(buildWin, tmp_path):
    """The options are the channels of the first Position in the order
    Cell-ACDC lists them (`getBasenameAndChNames`), without those another
    Position lacks (they were sets: their order changed from session to
    session). The Save image card warns about the channels of any Position
    (it warned only about those of every Position: "GFP" overwrote the raw
    images of Position_1 without a word)."""
    exp_path = tmp_path / 'exp'
    positions = {
        'Position_1': ('phase', 'GFP', 'mCherry'),
        'Position_2': ('mCherry', 'phase'),
    }
    for pos, channels in positions.items():
        images_path = exp_path / pos / 'Images'
        os.makedirs(images_path)
        for channel in channels:
            skimage.io.imsave(
                images_path / f'{BASENAME}{channel}.tif',
                np.zeros((10, 10), dtype=np.uint16), check_contrast=False
            )
        pd.DataFrame({
            'Description': [
                'basename',
                *(f'channel_{i}_name' for i in range(len(channels)))
            ],
            'values': [BASENAME, *channels],
        }).to_csv(images_path / f'{BASENAME}metadata.csv', index=False)
    win = buildWin()
    win.selectedExpPaths = {str(exp_path): list(positions)}
    win.initData()
    assert win.img_channels == ['mCherry', 'phase']
    assert win.segm_channels == []
    assert workflow_dialogs_saving.SaveImageDialogWorkflow.namesInData(
        win, BASENAME
    ) == ['GFP', 'mCherry', 'phase']


@pytest.mark.slow
def test_loading_warns_about_cards_that_cannot_be_restored(
        loadedWin, buildWin, tmp_path, monkeypatch
    ):
    """Cards that cannot be restored are reported (they were skipped with a
    log line only, and the next save removed their settings file)."""
    win = loadedWin
    imgCard = _addCard(win, 'input_image')
    segmentCard = _addCard(win, 'segment', x=250)
    _connect(win, imgCard, 0, segmentCard, 0)
    save_dir = tmp_path / 'workflow'
    win.saveWorkflow(str(save_dir))
    main_json_path = save_dir / 'main.json'
    main_data = json.loads(main_json_path.read_text())
    main_data['cards'][str(segmentCard.card_id)].update(
        kind='Obsolete', card_key='obsolete'
    )
    main_json_path.write_text(json.dumps(main_data))

    other = buildWin()
    buttons = []
    shown = _answerPrompts(monkeypatch, buttons=buttons)
    assert other._loadWorkflowFromPath(str(save_dir))
    assert len(other.dropZone.cards) == 1
    assert [title for title, _ in shown] == ['Workflow cards not loaded']
    assert 'Obsolete' in shown[0][1]
    assert 'Show log file...' in buttons[0]


def test_validation_message_does_not_block_saving(
        loadedWin, tmp_path, monkeypatch
    ):
    """Only an open card dialog blocks saving (any visible dialog did,
    e.g. the window's own validation message)."""
    win = loadedWin
    segmentCard = _addCard(win, 'segment')
    win._onValidationStatusLabelClicked()
    assert win._validationErrorsMsgBox.isVisible()
    shown = _answerPrompts(monkeypatch)
    save_dir = str(tmp_path / 'workflow')
    assert win.saveWorkflow(save_dir) is not None
    assert shown == []

    segmentCard._openDialog()
    assert win.saveWorkflow(save_dir) is None
    assert [title for title, _ in shown] == ['Save blocked']
    segmentCard.dialog.hide()
    win._validationErrorsMsgBox.close()


def test_q_key_does_not_open_the_debugger(buildWin, monkeypatch):
    """In debug mode Q opened pdb, which blocks the window."""
    import pdb
    from cellacdc import config
    monkeypatch.setitem(config.parser_args, 'debug', True)
    calls = []
    monkeypatch.setattr(pdb, 'set_trace', lambda *args: calls.append(args))
    win = buildWin()
    QTest.keyClick(win, Qt.Key_Q)
    assert calls == []


def test_recent_workflows_file_without_paths(buildWin):
    """A recent workflows file without the 'path' column counts as empty
    (it raised KeyError when the Open Recent Workflow menu opened)."""
    win = buildWin()
    csv_path = workflow_main_window.recentWorkflowPaths_path
    df = pd.DataFrame({'opened_last_on': [pd.Timestamp('2026-01-01')]})
    df.index.name = 'index'
    df.to_csv(csv_path)
    assert filesystem.get_recent_paths(csv_path=csv_path) == ([], None)
    win._populateOpenRecentWorkflowsMenu()
    assert [
        action.text() for action in win.openRecentWorkflowMenu.actions()
    ] == ['No recent workflows']


def test_loading_a_folder_that_is_not_a_workflow_is_reported(
        buildWin, tmp_path, monkeypatch
    ):
    """A folder without main.json is reported in a prompt (it was only
    logged); the folder dialog refuses Images folders only for saving."""
    win = buildWin()
    shown = _answerPrompts(monkeypatch)
    assert not win._loadWorkflowFromPath(str(tmp_path))
    assert [title for title, _ in shown] == ['Workflow not loaded']
    assert 'main.json' in shown[0][1]

    allowImagesPath = []
    monkeypatch.setattr(
        dialogs_file_selection, 'get_existing_directory',
        lambda **kwargs: allowImagesPath.append(kwargs['allow_images_path'])
    )
    assert win.selectSaveFolder(save=False) is None
    assert win.selectSaveFolder(save=True) is None
    assert allowImagesPath == [True, False]


@pytest.mark.slow
def test_closing_the_window_closes_its_logger(buildWin):
    """Closing restores sys.stdout/sys.stderr and closes the log handlers
    (prints of the whole app went on to the workflow's log file), but keeps
    the streams of a window opened later."""
    stdout, stderr = sys.stdout, sys.stderr
    win = buildWin()
    assert sys.stdout is win.logger
    win.unsaved_work = False
    win.close()
    assert sys.stdout is stdout and sys.stderr is stderr
    assert win.logger.handlers == []

    first, second = buildWin(), buildWin()
    first.unsaved_work = False
    first.close()
    assert sys.stdout is second.logger
    assert sys.stderr is second.logger._stderr


@pytest.mark.slow
def test_window_reopens_with_its_last_geometry(buildWin):
    win = buildWin()
    win.setGeometry(40, 50, 400, 300)
    win.unsaved_work = False
    win.close()
    assert buildWin().geometry() == win.geometry()


def test_canvas_lines_and_untyped_ports_have_the_scheme_text_color(
        monkeypatch, request
    ):
    """Black lines and ports were invisible in the dark color scheme."""
    monkeypatch.setattr(_palettes, 'get_color_scheme', lambda: 'dark')
    win = request.getfixturevalue('loadedWin')
    textColor = QColor(*_palettes.getPainterColor())
    assert textColor != QColor('black')
    imgCard = _addCard(win, 'input_image')
    segmentCard = _addCard(win, 'segment', x=250)
    lineKey = _connect(win, imgCard, 0, segmentCard, 0)
    line = win.dropZone.line_to_visual_line_mapping[lineKey]
    assert line.pen().color() == textColor
    assert imgCard.output_circles[0]._portColor(None) == textColor


# --- dialogs fixes ---


def _cardsByKey(win, card_key):
    """Cards `card_key` of the canvas, from left to right."""
    proxies = sorted(
        win.dropZone.cards.values(), key=lambda proxy: proxy.pos().x()
    )
    return [
        proxy.widget() for proxy in proxies
        if proxy.widget().functions.card_key == card_key
    ]


def test_preprocess_snapshot_keeps_the_steps_with_parameters(
        loadedWin, tmp_path
    ):
    """The content of a pre-process dialog read while a step has no
    parameters (added, or the default step of a new card, whose content is
    read when it is created) keeps the other steps, and undo and saving
    afterwards neither run nor warn about its steps."""
    gauss_recipe = CARD_CONTENTS['preprocess_image']['recipe']
    win = loadedWin
    gaussCard = _addCard(win, 'preprocess_image')
    gaussCard._openDialog()
    gaussCard.dialog.preProcessParamsWidget.stepsWidgets[1]['addButton'].click()
    assert gaussCard.dialog.getContent()['recipe'] == gauss_recipe
    # A card whose first dialog is open: its step has no parameters yet
    win.addDroppedCard(_functionsByKey('preprocess_image').title, 250, 0)
    newCard = _cardsByKey(win, 'preprocess_image')[1]
    assert newCard._confirmed_content['recipe'] == []
    _addCard(win, 'input_image', x=500)
    gaussCard.dialog.buttonsLayout.cancelButton.click()
    newCard.dialog.buttonsLayout.cancelButton.click()

    win._onUndoTriggered()
    recipes = [
        card.dialog.getContent()['recipe']
        for card in _cardsByKey(win, 'preprocess_image')
    ]
    assert recipes == [gauss_recipe]
    assert win.saveWorkflow(str(tmp_path / 'workflow')) is not None


def test_preprocess_card_keeps_its_false_parameters_after_cancel(
        loadedWin, monkeypatch
    ):
    """A step's parameters dialog opened after Cancel (the card's content
    is set again) shows the saved False (it showed True and kept it)."""
    card = _addCard(loadedWin, 'preprocess_image')
    card._openDialog()
    card.dialog.buttonsLayout.cancelButton.click()
    card._openDialog()
    shown = {}

    def readAndCancel(dialog):
        for control in dialog.argsWidgets:
            shown[control.name] = control.valueGetter(control.widget)
        dialog.buttonsLayout.cancelButton.click()

    monkeypatch.setattr(
        dialogs_preprocessing.FunctionParamsDialog, 'exec_', readAndCancel
    )
    stepWidgets = card.dialog.preProcessParamsWidget.stepsWidgets[1]
    stepWidgets['selector'].askSetParams()
    assert shown['use_gpu'] is False
    assert stepWidgets['step_kwargs'] == {'sigma': 2.0, 'use_gpu': False}
    card.dialog.buttonsLayout.cancelButton.click()


@pytest.mark.slow
def test_preprocess_card_file_with_an_unknown_step_is_reported(
        loadedWin, buildWin, tmp_path, monkeypatch
    ):
    """A card file with a step that this version does not have (removed,
    or the file edited) fails to load with an error in the log and in the
    "Workflow cards not loaded" prompt, and the workflow can still be
    saved."""
    win = loadedWin
    _addCard(win, 'preprocess_image')
    save_dir = tmp_path / 'workflow'
    win.saveWorkflow(str(save_dir))
    (ini_path,) = save_dir.glob('0_*.ini')
    ini_path.write_text(
        ini_path.read_text().replace('Gaussian Filter', 'Removed filter')
    )

    other = buildWin()
    shown = _answerPrompts(monkeypatch)
    assert other._loadWorkflowFromPath(str(save_dir))
    assert [title for title, _ in shown] == ['Workflow cards not loaded']
    assert any(
        message.startswith('Failed to load card content')
        for message in other.records.messages
    )
    (card,) = _cardsByKey(other, 'preprocess_image')
    assert card.dialog.getContent()['recipe'] == []
    assert other.saveWorkflow(str(tmp_path / 'other')) is not None


def _writeRoiCsv(path, rois, cropped=0):
    """Data prep ROI table: roi_id -> (x_left, x_right, y_top, y_bottom),
    `cropped` 1 if the data prep cropped the images with them."""
    descriptions = ('x_left', 'x_right', 'y_top', 'y_bottom', 'cropped')
    pd.DataFrame([
        {'roi_id': roi_id, 'description': description, 'value': value}
        for roi_id, bounds in rois.items()
        for description, value in zip(descriptions, (*bounds, cropped))
    ]).to_csv(path, index=False)


def _patchBrowse(monkeypatch, path):
    """The file dialogs of Browse buttons select `path`."""
    monkeypatch.setattr(
        widgets_push_buttons, 'QFileDialog',
        SimpleNamespace(getOpenFileName=lambda *args: (str(path), ''))
    )


def test_browse_button_opens_in_its_start_folder_without_a_recent_one(
        app, tmp_path
    ):
    """The folder function of a Browse button gives a missing folder
    (`getMostRecentPath()` is '' without recent paths): the dialog opens
    in the start folder (it got None)."""
    button = widgets_push_buttons.browseFileButton(
        start_dir=str(tmp_path), get_start_dir_func=lambda: ''
    )
    assert button.getStartPath() == str(tmp_path)
    button.deleteLater()


@pytest.fixture
def browsedRois(tmp_path, monkeypatch):
    """Browse... of the crop card selects a table with ROI 0 (5 x 5 px)
    and ROI 1 (8 x 7 px)."""
    roi_csv = tmp_path / 'rois.csv'
    _writeRoiCsv(roi_csv, {0: (0, 5, 0, 5), 1: (2, 10, 1, 8)})
    _patchBrowse(monkeypatch, roi_csv)
    return roi_csv


def _selectItem(comboBox, data):
    index = comboBox.findData(data)
    assert index >= 0
    comboBox.setCurrentIndex(index)


def _outputSize(card):
    output = card.output_types[0]
    return output.SizeY, output.SizeX


@pytest.mark.slow
def test_crop_card_keeps_the_selected_roi(
        loadedWin, buildWin, browsedRois, tmp_path
    ):
    """The selected ROI is kept while the dialog is hidden (saves, undo
    snapshots, reopening), restored by Cancel with the card's output, and
    a loaded card in browse mode reads the browsed table again (the image
    size, 10 x 10, comes from the image: the metadata has none)."""
    win = loadedWin
    imgCard = _addCard(win, 'input_image')
    cropCard = _addCard(win, 'crop_images', x=250, ok=False)
    _connect(win, imgCard, 0, cropCard, 0)
    dialog = cropCard.dialog
    _selectItem(dialog.cropImagesSelector, 'crop_data_browse')
    dialog.browseCropSourceButton.click()
    _selectItem(dialog.roiSelector, 1)
    _clickOk(dialog)
    assert _outputSize(cropCard) == (7, 8)
    assert dialog.getContent()['selected_roi_id'] == 1

    # Reopening keeps the ROI, Cancel restores it with the card's output
    cropCard._openDialog()
    assert dialog.roiSelector.currentData() == 1
    assert _outputSize(cropCard) == (7, 8)
    _selectItem(dialog.roiSelector, 0)
    assert _outputSize(cropCard) == (5, 5)
    dialog.cancel_clicked()
    assert dialog.roiSelector.currentData() == 1
    assert _outputSize(cropCard) == (7, 8)

    # Saved and loaded (the browsed table is read again)
    save_dir = str(tmp_path / 'workflow')
    win.saveWorkflow(save_dir)
    other = buildWin()
    assert other._loadWorkflowFromPath(save_dir)
    (loadedCrop,) = _cardsByKey(other, 'crop_images')
    content = loadedCrop.dialog.getContent()
    assert content['selected_roi_id'] == 1
    assert content['ROI_coords'] == {
        'x_left': 2, 'x_right': 10, 'y_top': 1, 'y_bottom': 8,
        'size_x': 8, 'size_y': 7,
    }
    assert _outputSize(loadedCrop) == (7, 8)


def test_crop_mode_change_lists_the_rois_of_the_new_source(
        loadedWin, browsedRois, monkeypatch
    ):
    """Changing the crop source selects a ROI of the new source before the
    output type is computed (ROI 1 of the browsed table is not in the
    loaded data prep table)."""
    errors = []
    # Exceptions raised in Qt slots only reach sys.excepthook
    monkeypatch.setattr(sys, 'excepthook', lambda *args: errors.append(args))
    win = loadedWin
    _writeRoiCsv(
        browsedRois.with_name('loaded_rois.csv'), {0: (0, 4, 0, 6)}
    )
    win.posData.dataPrep_ROIcoords = pd.read_csv(
        browsedRois.with_name('loaded_rois.csv')
    ).set_index(['roi_id', 'description'])
    cropCard = _addCard(win, 'crop_images', ok=False)
    dialog = cropCard.dialog
    _selectItem(dialog.cropImagesSelector, 'crop_data_browse')
    dialog.browseCropSourceButton.click()
    _selectItem(dialog.roiSelector, 1)
    _selectItem(dialog.cropImagesSelector, 'crop_data_prep_loaded')
    assert errors == []
    assert dialog.roiSelector.currentData() == 0
    assert dialog.getContent()['ROI_coords']['size_x'] == 4


@pytest.mark.slow
def test_crop_card_does_not_crop_data_that_the_data_prep_cropped(
        loadedWin, expPath, monkeypatch
    ):
    """"Use crop from loaded image" is not offered for a Position that the
    data prep cropped (its ROI is of the uncropped image, it was applied
    again), and a confirmed choice turns the card red; browsing the same
    table lists its ROI."""
    roi_csv = os.path.join(
        expPath, 'Position_1', 'Images', f'{BASENAME}dataPrepROIs_coords.csv'
    )
    _writeRoiCsv(roi_csv, {0: (1, 4, 2, 9)})
    _setMetadata(expPath, SizeY=10, SizeX=10)
    win = loadedWin
    win.initData()
    cropCard = _addCard(win, 'crop_images', ok=False)
    dialog = cropCard.dialog
    _selectItem(dialog.cropImagesSelector, 'crop_data_prep_loaded')
    _clickOk(dialog)

    _writeRoiCsv(roi_csv, {0: (1, 4, 2, 9)}, cropped=1)
    _selectExperimentFolders(monkeypatch, {expPath: ['Position_1']})
    win._onLoadImagesTriggered()
    assert dialog.getContent()['crop_images_mode'] == 'crop_data_prep_loaded'
    assert dialog.roiSelector.count() == 0
    assert cropCard._has_invalid_selection
    assert 'already cropped' in cropCard._invalid_selection_value

    newCard = _addCard(win, 'crop_images', x=250, ok=False)
    newDialog = newCard.dialog
    assert newDialog.cropImagesSelector.findData('crop_data_prep_loaded') == -1
    _patchBrowse(monkeypatch, roi_csv)
    _selectItem(newDialog.cropImagesSelector, 'crop_data_browse')
    newDialog.browseCropSourceButton.click()
    assert newDialog.roiSelector.count() == 1
    _clickOk(newDialog)
    assert not newCard._has_invalid_selection
    # The window is raised after 50 ms
    QTest.qWait(100)


@pytest.mark.parametrize('SizeT, SizeZ', [(None, 1), (1, 'abc')])
def test_input_selection_with_malformed_metadata_uses_the_image_shape(
        app, tmp_path, SizeT, SizeZ
    ):
    """Without loaded experiment folders, a selected file whose Position
    metadata cannot be read gets the sizes of the image (a malformed SizeZ
    gave sizes of 1: SizeT was already read)."""
    images_path = tmp_path / 'Position_1' / 'Images'
    os.makedirs(images_path)
    tif_path = images_path / f'{BASENAME}phase.tif'
    skimage.io.imsave(
        tif_path, np.zeros((10, 12), dtype=np.uint16), check_contrast=False
    )
    pd.DataFrame({
        'Description': ['SizeT', 'SizeZ', 'basename', 'channel_0_name'],
        'values': [SizeT, SizeZ, BASENAME, 'phase'],
    }).to_csv(images_path / f'{BASENAME}metadata.csv', index=False)
    records = _Records()
    logger = logging.getLogger(f'{__name__}.inputData')
    logger.setLevel(logging.INFO)
    logger.addHandler(records)
    dialog = workflow_dialogs_input_data.WorkflowInputDataDialog(
        [], 'image', logger=logger
    )
    outputs = []
    dialog.sigSetOutputs.connect(outputs.append)
    try:
        dialog.selectionChanged(str(tif_path))
    finally:
        logger.removeHandler(records)
        dialog.deleteLater()
    output = outputs[-1][0]
    assert (output.SizeT, output.SizeZ, output.SizeY, output.SizeX) == (
        1, 1, 10, 12
    )
    assert any(
        'Using the sizes of the image' in message
        for message in records.messages
    )


def test_file_of_another_experiment_gets_its_own_sizes(loadedWin, tmp_path):
    """A file of another experiment selected while data is loaded gets the
    sizes of its own folder and image (it got those of the loaded data)."""
    exp_path = _writeExperiment(str(tmp_path / 'exp2'), 5, shape=(20, 30))
    tif_path = os.path.join(
        exp_path, 'Position_1', 'Images', f'{BASENAME}phase.tif'
    )
    imgCard = _addCard(loadedWin, 'input_image', ok=False)
    dialog = imgCard.dialog
    dialog.selection_widget.setCurrentIndex(
        dialog._ensureSelectionItem(tif_path)
    )
    _clickOk(dialog)
    output = imgCard.output_types[0]
    assert (output.SizeT, output.SizeZ, output.SizeY, output.SizeX) == (
        5, 1, 20, 30
    )


@pytest.mark.parametrize('isSegm3D, SizeZ', [(False, 1), (True, 3)])
def test_segmentation_input_follows_the_saved_isSegm3D(
        loadedWin, expPath, isSegm3D, SizeZ
    ):
    """A segmentation of z-stack data saved as 2D (metadata row
    `segm_isSegm3D`, e.g. segmented on a projection) has SizeZ 1: it had
    the SizeZ of the images and the cards downstream took it for 3D."""
    _setMetadata(expPath, SizeZ=3, segm_isSegm3D=isSegm3D)
    win = loadedWin
    win.initData()
    imgCard = _addCard(win, 'input_image')
    segmCard = _addCard(win, 'input_segmentation', x=250)
    assert imgCard.output_types[0].SizeZ == 3
    assert segmCard.output_types[0].SizeZ == SizeZ


def test_zstack_and_crop_cards_take_the_sizes_of_their_input(loadedWin):
    win = loadedWin
    imgCard = _addCard(win, 'input_image')
    for x, card_key in enumerate(('zstack_manipulation', 'crop_images')):
        card = _addCard(win, card_key, x=250*(x + 1))
        _connect(win, imgCard, 0, card, 0)
        assert card.output_types[0] == imgCard.output_types[0]


@pytest.mark.slow
def test_threshold_card_keeps_slice_by_slice(loadedWin, buildWin, tmp_path):
    """The choice "No, segment slice-by-slice" survives Cancel and
    save/load."""
    win = loadedWin
    card = _addCard(win, 'segment', ok=False)
    card.dialog.segmentSliceBySliceCheckbox.setChecked(True)
    _clickOk(card.dialog)
    card._openDialog()
    card.dialog.segment3Dcheckbox.setChecked(True)
    card.dialog.cancelButton.click()
    assert card.dialog.segmentSliceBySliceCheckbox.isChecked()

    save_dir = str(tmp_path / 'workflow')
    win.saveWorkflow(save_dir)
    other = buildWin()
    assert other._loadWorkflowFromPath(save_dir)
    (loadedCard,) = _cardsByKey(other, 'segment')
    assert loadedCard.dialog.segmentSliceBySliceCheckbox.isChecked()


def test_closing_threshold_and_tracker_dialogs_cancels(loadedWin):
    """Closing the window (X) is a Cancel: it removes a new card and
    reverts the edits, also after an earlier OK."""
    win = loadedWin
    _addCard(win, 'segment', ok=False).dialog.close()
    assert win.dropZone.cards == {}

    trackCard = _addCard(win, 'track')
    ioa_thresh = trackCard.dialog.getContent()['IoA_thresh']
    trackCard._openDialog()
    trackCard.dialog.maxOverlapSpinbox.setValue(ioa_thresh / 2)
    trackCard.dialog.close()
    assert trackCard.dialog.getContent()['IoA_thresh'] == ioa_thresh


def test_zstack_card_restores_its_z_slices(loadedWin, tmp_path, monkeypatch):
    """Undo restores the z-slice (into a new dialog, whose maximum does not
    follow an input yet) and the z-slices of the browsed table; a deleted
    table breaks neither undo snapshots nor saving."""
    win = loadedWin
    win.posData.SizeZ = 5
    segm_info_path = tmp_path / 'segmInfo.csv'
    pd.DataFrame({
        'filename': ['a', 'a'], 'frame_i': [0, 1],
        'z_slice_used_dataPrep': [3, 3],
    }).to_csv(segm_info_path, index=False)
    _patchBrowse(monkeypatch, segm_info_path)
    card = _addCard(win, 'zstack_manipulation', ok=False)
    dialog = card.dialog
    _selectItem(dialog.collapse3dTo2dSelector, 'single_plane_z_slice')
    dialog.singlePlaneZSliceSpinbox.setValue(4)
    _selectItem(dialog.collapse3dTo2dSelector, 'single_plane_data_prep_browse')
    dialog.browseDataPrepSourceButton.click()
    _clickOk(dialog)
    content = dialog.getContent()
    assert content['single_plane_z_slice'] == 4
    assert content['single_plane_browse_values'] == [3, 3]
    assert content['z_stack_currently_selected'] == [3, 3]

    _addCard(win, 'input_image', x=250)
    win._onUndoTriggered()
    (restored,) = _cardsByKey(win, 'zstack_manipulation')
    assert restored.dialog.getContent() == content

    os.remove(segm_info_path)
    _addCard(win, 'input_image', x=500)
    assert win.saveWorkflow(str(tmp_path / 'workflow')) is not None


@pytest.mark.slow
def test_zstack_card_refuses_the_frames_that_the_data_prep_projected(
        loadedWin, expPath, tmp_path, monkeypatch
    ):
    """The browsed data prep z-slices are shown 1-based (as the z-slice
    spin box), and a file whose frames the data prep projected instead of
    taking a z-slice is refused by the single-plane mode."""
    _setMetadata(expPath, SizeZ=5)
    win = loadedWin
    win.initData()
    segm_info_path = tmp_path / 'segmInfo.csv'
    pd.DataFrame({
        'filename': ['a', 'b'], 'frame_i': [0, 0],
        'z_slice_used_dataPrep': [3, 2],
        'which_z_proj': ['single z-slice', 'max z-projection'],
    }).to_csv(segm_info_path, index=False)
    _patchBrowse(monkeypatch, segm_info_path)
    imgCard = _addCard(win, 'input_image')
    card = _addCard(win, 'zstack_manipulation', x=250, ok=False)
    _connect(win, imgCard, 0, card, 0)
    dialog = card.dialog
    _selectItem(dialog.collapse3dTo2dSelector, 'single_plane_data_prep_browse')
    dialog.browseDataPrepSourceButton.click()
    assert dialog.filename_selector.currentText() == 'a'
    assert dialog.selectedZSliceInfoLabel.text() == 'Z-slice from source: 4 / 5'
    assert dialog._selectionError() is None

    dialog.filename_selector.setCurrentText('b')
    assert 'z-projection' in dialog._selectionError()
    dialog.cancel_clicked()


# --- shared fixes ---


def _addMeasurementInputs(dialog, n):
    """Add `n` inputs ("Add input") without selected measurements."""
    for _ in range(n):
        dialog.addCustomChannelsButton.click()
    inputs = dialog._customChannelGroupboxes()
    for gbox in inputs:
        for checkBox in gbox.checkBoxes:
            checkBox.setChecked(False)
    return inputs


def test_set_measurements_card_keeps_inputs_without_measurements(
        loadedWin, tmp_path
    ):
    """An input without selected measurements stays (with the selection of
    the next one) when a reopened card is cancelled and when the card is
    saved and loaded."""
    win = loadedWin
    card = _addCard(win, 'set_measurements', ok=False)
    dialog = card.dialog
    _, input2 = _addMeasurementInputs(dialog, 2)
    mean, = [c for c in input2.checkBoxes if c.text() == 'Input 2_mean']
    mean.setChecked(True)
    _clickOk(dialog)
    expected = dialog.currentSelectionMapper()
    assert expected['Input 2'] == {'Input 2_mean': 'Yes'}
    assert len(card.input_circles) == 3

    card._openDialog()
    dialog.cancelButton.click()
    assert dialog.currentSelectionMapper() == expected
    assert len(card.input_circles) == 3

    path = str(tmp_path / 'measurements')
    dialog.saveContent(path)
    # A fresh dialog, as when loading a workflow
    newDialog = workflow_cards.WorkflowSetMeasurementsFunctions().setupDialog(
        workflowGui=win, posData=win.posData
    )
    newDialog.loadContent(path)
    assert newDialog.currentSelectionMapper() == expected
    newDialog.deleteLater()


def test_set_measurements_search_lists_the_added_inputs(loadedWin):
    """The search popup lists the measurements of the inputs added with
    "Add input" and forgets those of removed inputs."""
    card = _addCard(loadedWin, 'set_measurements', ok=False)
    dialog = card.dialog

    def targets():
        model = dialog.searchWidget.model
        return [
            model.item(row).data(Qt.UserRole + 2)
            for row in range(model.rowCount())
        ]

    input1, = _addMeasurementInputs(dialog, 1)
    assert set(input1.checkBoxes) <= set(targets())
    input1._removeButton.click()
    assert not set(input1.checkBoxes) & set(targets())
    _clickOk(dialog)


def test_set_measurements_card_accepts_a_measurements_connection(loadedWin):
    """Connecting a measurements output to the segmentation or an image
    input does not fail (the validation reports the type mismatch)."""
    win = loadedWin
    sourceCard = _addCard(win, 'set_measurements')
    card = _addCard(win, 'set_measurements', x=250, ok=False)
    _addMeasurementInputs(card.dialog, 1)
    _clickOk(card.dialog)
    _connect(win, sourceCard, 0, card, 0)
    _connect(win, sourceCard, 0, card, 1)
    is_valid, errors = win.validateWorkflowGraph(log_errors=False)
    assert not is_valid
    assert any(e.startswith('Type mismatch') for e in errors)


# --- round 2 setmeas fixes ---


def test_set_measurements_renamed_input_keeps_its_selection(
        loadedWin, tmp_path
    ):
    """Removing Input 1 renames Input 2 and its measurements to Input 1:
    the output lists them with the new name and the selection survives a
    save and load into a fresh dialog."""
    win = loadedWin
    card = _addCard(win, 'set_measurements', ok=False)
    dialog = card.dialog
    input1, input2 = _addMeasurementInputs(dialog, 2)
    mean, = [c for c in input2.checkBoxes if c.text() == 'Input 2_mean']
    mean.setChecked(True)
    input1._removeButton.click()
    _clickOk(dialog)
    expected = dialog.currentSelectionMapper()
    assert expected['Input 1'] == {'Input 1_mean': 'Yes'}
    assert 'Input 2' not in expected
    channelMetrics = [
        m for m in dialog.selectedMetrics() if m.startswith('Input')
    ]
    assert channelMetrics == ['Input 1/Input 1_mean']

    path = str(tmp_path / 'measurements')
    dialog.saveContent(path)
    newDialog = workflow_cards.WorkflowSetMeasurementsFunctions().setupDialog(
        workflowGui=win, posData=win.posData
    )
    newDialog.loadContent(path)
    assert newDialog.currentSelectionMapper() == expected
    newDialog.deleteLater()


def test_set_measurements_add_input_does_not_reopen_the_search_popup(
        loadedWin
    ):
    """Adding or removing an input while the search field holds a query
    and has no focus leaves the search results hidden."""
    card = _addCard(loadedWin, 'set_measurements', ok=False)
    dialog = card.dialog
    searchWidget = dialog.searchWidget
    searchWidget.search_input.setText('mean')
    searchWidget.popup.hide()
    assert not searchWidget.search_input.hasFocus()

    input1, = _addMeasurementInputs(dialog, 1)
    assert not searchWidget.popup.isVisible()
    input1._removeButton.click()
    assert not searchWidget.popup.isVisible()
    _clickOk(dialog)


# --- round 2 main fixes ---


def test_undo_does_not_restore_unconfirmed_dialog_edits(loadedWin):
    """Changes made while a card's dialog is open are undone and redone
    with the content confirmed in that dialog (Undo brought back the edits
    that Cancel reverted, Redo the edits of a dialog closed by Undo)."""
    win = loadedWin
    _addCard(win, 'track')
    imgCard = _addCard(win, 'input_image', x=250)
    segmentCard = _addCard(win, 'segment', x=500)
    (trackCard,) = _cardsByKey(win, 'track')
    ioa_thresh = trackCard.dialog.getContent()['IoA_thresh']
    trackCard._openDialog()
    trackCard.dialog.maxOverlapSpinbox.setValue(ioa_thresh / 2)
    _connect(win, imgCard, 0, segmentCard, 0)
    trackCard.dialog.cancel_cb()

    win._onUndoTriggered()
    assert win.dropZone.lines == []
    (trackCard,) = _cardsByKey(win, 'track')
    assert trackCard.dialog.getContent()['IoA_thresh'] == ioa_thresh

    # Undo with the dialog open: its edits are not confirmed
    trackCard._openDialog()
    trackCard.dialog.maxOverlapSpinbox.setValue(ioa_thresh / 2)
    win._onUndoTriggered()
    win._onRedoTriggered()
    (trackCard,) = _cardsByKey(win, 'track')
    assert trackCard.dialog.getContent()['IoA_thresh'] == ioa_thresh


def test_ok_in_a_dialog_still_open_is_an_undo_step(loadedWin):
    """The pre-process dialog confirms (OK) before it hides: its edits are
    still an undo step."""
    win = loadedWin
    card = _addCard(win, 'preprocess_image')
    content = card.dialog.getContent()
    card._openDialog()
    card.dialog.setContent({
        **content,
        'recipe': [{
            'method': 'Gaussian Filter',
            'kwargs': {'sigma': 3.0, 'use_gpu': False},
        }],
    })
    _clickOk(card.dialog)
    win._onUndoTriggered()
    (card,) = _cardsByKey(win, 'preprocess_image')
    assert card.dialog.getContent() == content


@pytest.mark.slow
def test_saving_without_images_keeps_the_experiment_folders(
        loadedWin, expPath, tmp_path, monkeypatch
    ):
    """A workflow loaded with 'Continue without images' saves the folders
    it was saved with until other folders are selected (they were replaced
    by none, so the next load gave no hint of them)."""
    win = loadedWin
    _addCard(win, 'input_image')
    save_dir = tmp_path / 'workflow'
    win.saveWorkflow(str(save_dir))
    main_json_path = save_dir / 'main.json'
    main_data = json.loads(main_json_path.read_text())
    movedExpPaths = {str(tmp_path / 'moved'): ['Position_1']}
    main_data['selectedExpPaths'] = movedExpPaths
    main_json_path.write_text(json.dumps(main_data))

    _answerPrompts(monkeypatch, 'Continue without images')
    assert win._loadWorkflowFromPath(str(save_dir))
    _addCard(win, 'input_segmentation', x=250)
    win.saveWorkflow(str(save_dir))
    main_data = json.loads(main_json_path.read_text())
    assert main_data['selectedExpPaths'] == movedExpPaths

    _selectExperimentFolders(monkeypatch, {expPath: ['Position_1']})
    win._onLoadImagesTriggered()
    win.saveWorkflow(str(save_dir))
    main_data = json.loads(main_json_path.read_text())
    assert main_data['selectedExpPaths'] == {expPath: ['Position_1']}


# --- round 2 dialogs fixes ---


@pytest.mark.slow
def test_input_cards_follow_the_new_experiment_without_ok(
        loadedWin, tmp_path, monkeypatch
    ):
    """Open New Image Folder... updates the outputs of the input cards
    without OK (they kept the sizes of the previous experiment): unsized
    and invalid without images, valid again with the new experiment."""
    win = loadedWin
    imgCard = _addCard(win, 'input_image')
    exp_path = _writeExperiment(str(tmp_path / 'exp2'), 5, shape=(20, 30))
    _selectExperimentFolders(monkeypatch, {exp_path: ['Position_1']})
    win._onLoadImagesTriggered()
    assert imgCard.output_types[0].SizeT == 5

    _selectExperimentFolders(monkeypatch, {})
    win._onLoadImagesTriggered()
    assert imgCard.dialog.posData is None
    assert imgCard.output_types[0] == workflow_data_types.WfImageDC()
    assert imgCard._has_invalid_selection

    _selectExperimentFolders(monkeypatch, {exp_path: ['Position_1']})
    win._onLoadImagesTriggered()
    assert imgCard.output_types[0].SizeT == 5
    assert not imgCard._has_invalid_selection
    # The window is raised after 50 ms
    QTest.qWait(100)


# --- round 2 widgets fixes ---


def _dragCard(card, start, end):
    """Left-drag `card` from the global position `start` to `end`."""
    left, noButton = Qt.LeftButton, Qt.NoButton
    card.mousePressEvent(
        _mouseEvent(QEvent.MouseButtonPress, left, left, start)
    )
    card.mouseMoveEvent(_mouseEvent(QEvent.MouseMove, noButton, left, end))
    card.mouseReleaseEvent(
        _mouseEvent(QEvent.MouseButtonRelease, left, noButton, end)
    )


def test_cancelling_a_new_card_keeps_the_changes_made_meanwhile(loadedWin):
    """Cancelling the first dialog of a new card removes the card, but a
    move made while that dialog was open stays an unsaved change (the flag
    was reset to its value from before the drop: closing did not ask and
    the move was lost), and undo does not bring the cancelled card back."""
    win = loadedWin
    card = _addCard(win, 'input_image')
    startPos = card.graphics_proxy.pos()
    win.setUnsavedWork(False)  # As after saving

    newCard = _addCard(win, 'input_segmentation', x=250, ok=False)
    _dragCard(card, (100, 100), (130, 140))
    newCard.dialog.cancel_button.click()
    assert list(win.dropZone.cards.values()) == [card.graphics_proxy]
    assert win.unsaved_work

    win._onUndoTriggered()
    (restoredProxy,) = win.dropZone.cards.values()
    assert restoredProxy.pos() == startPos


def test_cancelling_a_new_card_without_other_changes_keeps_it_saved(
        loadedWin
    ):
    """Cancelling the first dialog of a new card dropped on a saved
    workflow leaves the workflow saved."""
    win = loadedWin
    _addCard(win, 'input_image')
    win.setUnsavedWork(False)  # As after saving

    newCard = _addCard(win, 'input_segmentation', x=250, ok=False)
    newCard.dialog.cancel_button.click()
    assert not win.unsaved_work


@pytest.mark.slow
def test_unreadable_input_and_preprocess_card_files_are_reported(
        loadedWin, buildWin, tmp_path, monkeypatch
    ):
    """Malformed settings files of the input and pre-process cards are
    listed in the "Workflow cards not loaded" prompt (the input card only
    logged the error)."""
    win = loadedWin
    _addCard(win, 'input_image')
    _addCard(win, 'preprocess_image', x=250)
    save_dir = tmp_path / 'workflow'
    win.saveWorkflow(str(save_dir))
    card_files = [
        path for path in save_dir.iterdir()
        if path.name not in ('main.json', 'workflow.ini')
    ]
    assert len(card_files) == 2
    for path in card_files:
        path.write_text('{{{ not valid [[[')

    other = buildWin()
    shown = _answerPrompts(monkeypatch)
    assert other._loadWorkflowFromPath(str(save_dir))
    (title, text), = shown
    assert title == 'Workflow cards not loaded'
    assert text.count('could not be read') == 2


def test_undo_restores_the_title_and_outputs_of_input_cards(loadedWin):
    """Undo (and redo) restore the title and the sized outputs of an input
    card (it got the generic title and unsized outputs)."""
    win = loadedWin
    imgCard = _addCard(win, 'input_image')
    title, outputs = imgCard.title, imgCard.output_types
    assert title == 'image: phase'
    assert outputs[0].SizeT == 2
    _addCard(win, 'input_segmentation', x=250)
    win._onUndoTriggered()
    (restored,) = _cardsByKey(win, 'input_image')
    assert restored is not imgCard
    assert (restored.title, restored.output_types) == (title, outputs)
    assert not restored._has_invalid_selection
    win._onRedoTriggered()
    (restored,) = _cardsByKey(win, 'input_image')
    assert (restored.title, restored.output_types) == (title, outputs)


@pytest.mark.slow
def test_preprocess_card_without_steps_loads_without_prompts(
        loadedWin, buildWin, tmp_path, monkeypatch
    ):
    """A pre-process card saved without steps (e.g. restored by undo
    before its step was set) loads without asking to set the default step,
    which the user never picked."""
    win = loadedWin
    _addCard(win, 'preprocess_image')
    save_dir = tmp_path / 'workflow'
    win.saveWorkflow(str(save_dir))
    (ini_path,) = save_dir.glob('0_*.ini')
    ini_path.write_text(
        '[acdc.preprocess.metadata]\nkeep_input_data_type = True\n'
    )

    other = buildWin()
    shown = _answerPrompts(monkeypatch)
    assert other._loadWorkflowFromPath(str(save_dir))
    assert shown == []
    (card,) = _cardsByKey(other, 'preprocess_image')
    assert card.dialog.getContent()['recipe'] == []
    assert not other.unsaved_work


def test_crop_card_lists_the_browsed_rois_after_new_images(
        loadedWin, expPath, browsedRois, monkeypatch
    ):
    """The browsed ROI table survives Open New Image Folder... while
    another crop mode is selected (switching back to it listed no ROIs)."""
    win = loadedWin
    cropCard = _addCard(win, 'crop_images', ok=False)
    dialog = cropCard.dialog
    _selectItem(dialog.cropImagesSelector, 'crop_data_browse')
    dialog.browseCropSourceButton.click()
    _selectItem(dialog.cropImagesSelector, 'none')
    _clickOk(dialog)

    _selectExperimentFolders(monkeypatch, {expPath: ['Position_1']})
    win._onLoadImagesTriggered()
    cropCard._openDialog()
    _selectItem(dialog.cropImagesSelector, 'crop_data_browse')
    assert dialog.roiSelector.count() == 2
    _clickOk(dialog)
    # The window is raised after 50 ms
    QTest.qWait(100)


def test_crop_card_is_valid_again_after_cancel_and_mode_change(
        loadedWin, browsedRois
    ):
    """A card turned red by a ROI outside the input is valid again when
    Cancel restores a ROI within it, or when another mode is selected (it
    stayed red)."""
    win = loadedWin
    # ROI 0 (x: 0-5, y: 0-5) is within the image, ROI 1 (x: 2-10) is not
    win.posData.SizeY = win.posData.SizeX = 6
    cropCard = _addCard(win, 'crop_images', ok=False)
    dialog = cropCard.dialog
    _selectItem(dialog.cropImagesSelector, 'crop_data_browse')
    dialog.browseCropSourceButton.click()
    _selectItem(dialog.roiSelector, 0)
    _clickOk(dialog)
    assert not cropCard._has_invalid_selection

    cropCard._openDialog()
    _selectItem(dialog.roiSelector, 1)
    assert cropCard._has_invalid_selection
    dialog.cancel_clicked()
    assert dialog.roiSelector.currentData() == 0
    assert not cropCard._has_invalid_selection

    cropCard._openDialog()
    _selectItem(dialog.roiSelector, 1)
    assert cropCard._has_invalid_selection
    _selectItem(dialog.cropImagesSelector, 'none')
    assert not cropCard._has_invalid_selection
    _clickOk(dialog)


def test_zstack_card_offers_the_z_slices_of_the_loaded_data_prep(
        loadedWin, expPath
    ):
    """The option "Single plane (data prep) from loaded folder" is offered
    when the loaded Position has a segmInfo.csv (it never was)."""
    win = loadedWin
    card = _addCard(win, 'zstack_manipulation')
    selector = card.dialog.collapse3dTo2dSelector
    assert selector.findData('single_plane_data_prep_loaded') == -1

    pd.DataFrame({
        'filename': [f'{BASENAME}phase'], 'frame_i': [0],
        'z_slice_used_dataPrep': [0], 'which_z_proj': ['single z-slice'],
    }).to_csv(
        os.path.join(expPath, 'Position_1', 'Images', f'{BASENAME}segmInfo.csv'),
        index=False
    )
    win.initData()
    card._openDialog()
    assert selector.findData('single_plane_data_prep_loaded') >= 0
    _clickOk(card.dialog)


# --- undo fixes ---


def _cardKeys(win):
    """Card keys of the canvas, from left to right."""
    proxies = sorted(
        win.dropZone.cards.values(), key=lambda proxy: proxy.pos().x()
    )
    return [proxy.widget().functions.card_key for proxy in proxies]


def _ioaThresholds(win):
    return [
        card.dialog.getContent()['IoA_thresh']
        for card in _cardsByKey(win, 'track')
    ]


def test_adding_a_card_is_one_undo_step(loadedWin):
    """A new card is one undo step, its first OK (the drop and the OK were
    two identical steps: the second Ctrl+Z did nothing visible)."""
    win = loadedWin
    _addCard(win, 'input_image')
    assert len(win._undo_stack) == 1
    win._onUndoTriggered()
    assert win.dropZone.cards == {}
    assert not win.undoAction.isEnabled()


def test_ok_in_another_dialog_does_not_bring_back_a_cancelled_card(
        loadedWin
    ):
    """The OK of a dialog opened while a new card's first dialog was open
    is no undo step that holds the new card, once cancelled (Ctrl+Z
    brought it back as a card with default settings)."""
    win = loadedWin
    imgCard = _addCard(win, 'input_image')
    win.setUnsavedWork(False)  # As after saving
    newCard = _addCard(win, 'input_segmentation', x=250, ok=False)
    imgCard._openDialog()
    newCard.dialog.cancel_button.click()
    _clickOk(imgCard.dialog)
    assert not win.unsaved_work

    win._onUndoTriggered()
    assert win.dropZone.cards == {}


def test_first_ok_of_a_new_card_does_not_bring_back_a_cancelled_one(
        loadedWin
    ):
    """Two new cards with their first dialog open: cancelling the first and
    OK in the second adds only the second (Ctrl+Z replaced it with the
    cancelled one)."""
    win = loadedWin
    _addCard(win, 'input_image')
    cancelled = _addCard(win, 'input_segmentation', x=250, ok=False)
    added = _addCard(win, 'input_segmentation', x=500, ok=False)
    cancelled.dialog.cancel_button.click()
    _clickOk(added.dialog)
    assert _cardKeys(win) == ['input_image', 'input_segmentation']
    assert len(win._undo_stack) == 2

    win._onUndoTriggered()
    assert _cardKeys(win) == ['input_image']


def test_undo_with_the_first_dialog_open_drops_the_new_card(loadedWin):
    """Ctrl+Z while a new card's first dialog is open removes the card with
    the undone step (it turned it into a card with default settings)."""
    win = loadedWin
    _addCard(win, 'input_image')
    _addCard(win, 'input_segmentation', x=250, ok=False)
    win._onUndoTriggered()
    assert win.dropZone.cards == {}
    win._onRedoTriggered()
    assert _cardKeys(win) == ['input_image']


def test_ok_in_one_dialog_keeps_the_edits_cancelled_in_another(loadedWin):
    """The undo step of an OK holds the other cards with their confirmed
    content, also when their dialog was cancelled after this one opened
    (Ctrl+Z restored the cancelled edits)."""
    win = loadedWin
    trackA = _addCard(win, 'track')
    trackB = _addCard(win, 'track', x=250)
    ioa_thresh = trackA.dialog.getContent()['IoA_thresh']
    trackA._openDialog()
    trackA.dialog.maxOverlapSpinbox.setValue(ioa_thresh / 2)
    trackB._openDialog()
    trackA.dialog.cancel_cb()
    trackB.dialog.maxOverlapSpinbox.setValue(ioa_thresh / 2)
    _clickOk(trackB.dialog)
    assert _ioaThresholds(win) == [ioa_thresh, ioa_thresh / 2]

    win._onUndoTriggered()
    assert _ioaThresholds(win) == [ioa_thresh, ioa_thresh]


def test_deleting_a_card_with_its_dialog_open_keeps_its_confirmed_content(
        loadedWin
    ):
    """Undoing the deletion of a card whose dialog had unconfirmed edits
    restores the confirmed content (it restored the edits)."""
    win = loadedWin
    trackCard = _addCard(win, 'track')
    ioa_thresh = trackCard.dialog.getContent()['IoA_thresh']
    trackCard._openDialog()
    trackCard.dialog.maxOverlapSpinbox.setValue(ioa_thresh / 2)
    trackCard.deleteButton.click()
    assert win.dropZone.cards == {}

    win._onUndoTriggered()
    assert _ioaThresholds(win) == [ioa_thresh]


def test_reopening_an_open_dialog_keeps_its_confirmed_content(loadedWin):
    """Opening a dialog that is already open (double-click, cog button)
    does not confirm its edits: Cancel reverts them and undo steps do not
    hold them."""
    win = loadedWin
    trackCard = _addCard(win, 'track')
    ioa_thresh = trackCard.dialog.getContent()['IoA_thresh']
    trackCard._openDialog()
    trackCard.dialog.maxOverlapSpinbox.setValue(ioa_thresh / 2)
    trackCard._openDialog()
    trackCard.dialog.cancel_cb()
    assert _ioaThresholds(win) == [ioa_thresh]

    trackCard._openDialog()
    trackCard.dialog.maxOverlapSpinbox.setValue(ioa_thresh / 2)
    trackCard._openDialog()
    _addCard(win, 'input_image', x=250)
    win._onUndoTriggered()
    assert _ioaThresholds(win) == [ioa_thresh]


def test_undoing_an_ok_keeps_the_changes_made_while_the_dialog_was_open(
        loadedWin
    ):
    """Undoing a dialog's OK reverts only that card's content: a card moved
    while the dialog was open stays moved until the next Ctrl+Z (the undo
    reverted both and the next Ctrl+Z did nothing visible)."""
    win = loadedWin
    trackCard = _addCard(win, 'track')
    imgCard = _addCard(win, 'input_image', x=250)
    startPos = imgCard.graphics_proxy.pos()
    movedPos = startPos + QPointF(30, 40)
    ioa_thresh = trackCard.dialog.getContent()['IoA_thresh']
    trackCard._openDialog()
    trackCard.dialog.maxOverlapSpinbox.setValue(ioa_thresh / 2)
    _dragCard(imgCard, (100, 100), (130, 140))
    _clickOk(trackCard.dialog)

    win._onUndoTriggered()
    assert _ioaThresholds(win) == [ioa_thresh]
    (imgCard,) = _cardsByKey(win, 'input_image')
    assert imgCard.graphics_proxy.pos() == movedPos

    win._onUndoTriggered()
    assert _ioaThresholds(win) == [ioa_thresh]
    (imgCard,) = _cardsByKey(win, 'input_image')
    assert imgCard.graphics_proxy.pos() == startPos


def test_closed_dialogs_keep_a_confirmed_choice_the_new_input_lacks(
        loadedWin
    ):
    """A closed dialog whose confirmed choice does not fit a new input (a
    z-slice above the maximum of an input that is 2D) keeps it, also after
    Cancel (a confirmed choice never changes silently); a 2D input ignores
    the collapse mode, so the card stays valid."""
    win = loadedWin
    imgCard = _addCard(win, 'input_image')
    win.posData.SizeZ = 5
    zCard = _addCard(win, 'zstack_manipulation', x=250, ok=False)
    _selectItem(zCard.dialog.collapse3dTo2dSelector, 'single_plane_z_slice')
    zCard.dialog.singlePlaneZSliceSpinbox.setValue(4)
    _clickOk(zCard.dialog)
    _connect(win, imgCard, 0, zCard, 0)
    content = zCard.dialog.getContent()
    assert content['single_plane_z_slice'] == 4
    assert not zCard._has_invalid_selection
    assert zCard._confirmed_content == content

    zCard._openDialog()
    zCard.dialog.cancel_clicked()
    assert zCard.dialog.getContent() == content


# --- undo follow-up fixes ---


def test_undoing_an_ok_restores_the_connections_its_dialog_removed(
        loadedWin
    ):
    """Undoing the OK of a dialog that removed a connection while it was
    open (a step of the combine card deleted) restores the connection (it
    restored only the card's content)."""
    win = loadedWin
    imgCard = _addCard(win, 'input_image')
    combineCard = _addCard(win, 'combine_channels', x=250, ok=False)
    combineCard.dialog.combineChannelsWidget.addStep()
    _clickOk(combineCard.dialog)
    _connect(win, imgCard, 0, combineCard, 0)
    _connect(win, imgCard, 0, combineCard, 1)
    combineCard._openDialog()
    combineCard.dialog.combineChannelsWidget.removeStep(step_n=2)
    assert len(win.dropZone.lines) == 1
    _clickOk(combineCard.dialog)

    win._onUndoTriggered()
    (combineCard,) = _cardsByKey(win, 'combine_channels')
    assert len(combineCard.dialog.combineChannelsWidget.stepsWidgets) == 2
    assert len(win.dropZone.lines) == 2


def _zStackChain(win):
    """Image of 5 z-slices -> z-stack card A (no collapse) -> z-stack card
    B (z-slice 4)."""
    win.posData.SizeZ = 5
    imgCard = _addCard(win, 'input_image')
    zCardA = _addCard(win, 'zstack_manipulation', x=250)
    zCardB = _addCard(win, 'zstack_manipulation', x=500)
    _connect(win, imgCard, 0, zCardA, 0)
    _connect(win, zCardA, 0, zCardB, 0)
    zCardB._openDialog()
    _selectItem(zCardB.dialog.collapse3dTo2dSelector, 'single_plane_z_slice')
    zCardB.dialog.singlePlaneZSliceSpinbox.setValue(4)
    _clickOk(zCardB.dialog)
    return zCardA, zCardB


def _zSlices(win):
    return [
        card.dialog.getContent()['single_plane_z_slice']
        for card in _cardsByKey(win, 'zstack_manipulation')
    ]


def test_undoing_an_ok_keeps_the_choices_downstream(loadedWin):
    """The edits of an open dialog never change the confirmed choices of
    closed dialogs downstream (z-slice 4 of an input made 2D: ignored, not
    lowered to 1), and undoing its OK restores only its own content."""
    win = loadedWin
    zCardA, zCardB = _zStackChain(win)
    zCardA._openDialog()
    _selectItem(zCardA.dialog.collapse3dTo2dSelector, 'max')
    assert _zSlices(win) == [1, 4]
    assert not zCardB._has_invalid_selection
    _clickOk(zCardA.dialog)

    win._onUndoTriggered()
    zCardA, zCardB = _cardsByKey(win, 'zstack_manipulation')
    assert zCardA.dialog.getContent()['collapse_3d_to_2d'] == 'none'
    assert _zSlices(win) == [1, 4]


def test_ok_that_only_removed_a_connection_is_an_undo_step(loadedWin):
    """An OK whose dialog has its old content again, but whose edits
    removed a connection (a combine step deleted and added again), is an
    unsaved change and an undo step that restores the connection."""
    win = loadedWin
    imgCard = _addCard(win, 'input_image')
    combineCard = _addCard(win, 'combine_channels', x=250, ok=False)
    combineCard.dialog.combineChannelsWidget.addStep()
    _clickOk(combineCard.dialog)
    _connect(win, imgCard, 0, combineCard, 0)
    _connect(win, imgCard, 0, combineCard, 1)
    win.setUnsavedWork(False)  # As after saving
    content = combineCard.dialog.getContent()
    combineCard._openDialog()
    combineCard.dialog.combineChannelsWidget.removeStep(step_n=2)
    combineCard.dialog.combineChannelsWidget.addStep()
    assert combineCard.dialog.getContent() == content
    assert len(win.dropZone.lines) == 1
    _clickOk(combineCard.dialog)
    assert win.unsaved_work

    win._onUndoTriggered()
    assert len(win.dropZone.lines) == 2


def test_escape_in_tracker_and_model_windows_is_a_cancel(
        loadedWin, monkeypatch
    ):
    """Escape in the tracker and model parameter windows is a Cancel: it
    removes a new card and reverts the edits (it hid the window without
    Cancel: a new card stayed out of the undo states and the unsaved
    changes, the edits stayed until an undo reverted them)."""
    win = loadedWin
    _fakeSegmentModel(monkeypatch)
    for card_key in ('track', 'segment'):
        card = _addCard(win, card_key, ok=False)
        QTest.keyClick(card.dialog, Qt.Key_Escape)
        assert not card.dialog.isVisible()
        assert win.dropZone.cards == {}

    trackCard = _addCard(win, 'track')
    ioa_thresh = trackCard.dialog.getContent()['IoA_thresh']
    trackCard._openDialog()
    trackCard.dialog.maxOverlapSpinbox.setValue(ioa_thresh / 2)
    QTest.keyClick(trackCard.dialog, Qt.Key_Escape)
    assert not trackCard.dialog.isVisible()
    assert _ioaThresholds(win) == [ioa_thresh]


@pytest.mark.slow
def test_undo_and_loading_connect_the_cards_upstream_first(
        loadedWin, buildWin, tmp_path
    ):
    """Undo and loading connect a card's input before its output, also when
    the user connected them the other way round (the card downstream got the
    type of an unconnected card first and lowered its z-slice to 1)."""
    win = loadedWin
    imgCard = _addCard(win, 'input_image')
    zCardA = _addCard(win, 'zstack_manipulation', x=250, ok=False)
    _selectItem(zCardA.dialog.expand2dTo3dSelector, 'repeat')
    zCardA.dialog.numExpandSlicesSpinbox.setValue(10)
    _clickOk(zCardA.dialog)
    zCardB = _addCard(win, 'zstack_manipulation', x=500)
    _connect(win, zCardA, 0, zCardB, 0)
    _connect(win, imgCard, 0, zCardA, 0)
    zCardB._openDialog()
    _selectItem(zCardB.dialog.collapse3dTo2dSelector, 'single_plane_z_slice')
    zCardB.dialog.singlePlaneZSliceSpinbox.setValue(8)
    _clickOk(zCardB.dialog)
    save_dir = str(tmp_path / 'workflow')
    assert win.saveWorkflow(save_dir) is not None

    _dragCard(imgCard, (100, 100), (130, 140))
    win._onUndoTriggered()
    assert _zSlices(win) == [1, 8]

    other = buildWin()
    assert other._loadWorkflowFromPath(save_dir)
    assert _zSlices(other) == [1, 8]


# --- round 3 dialog fixes ---


@pytest.mark.slow
def test_input_card_keeps_its_sizes_after_an_empty_folder_selection(
        loadedWin, expPath, monkeypatch
    ):
    """Open New Image Folder... with an empty selection caches no sizes of
    1 under the channel name: Cancel after loading the experiment again
    keeps its sizes (the cached 1s replaced them)."""
    win = loadedWin
    imgCard = _addCard(win, 'input_image')
    _selectExperimentFolders(monkeypatch, {})
    win._onLoadImagesTriggered()
    _selectExperimentFolders(monkeypatch, {expPath: ['Position_1']})
    win._onLoadImagesTriggered()
    assert imgCard.output_types[0].SizeT == 2

    imgCard._openDialog()
    imgCard.dialog.cancel_button.click()
    assert imgCard.output_types[0].SizeT == 2
    assert all(
        state['SizeT'] == 2
        for state in imgCard.dialog.selection_metadata_state.values()
    )
    # The window is raised after 50 ms
    QTest.qWait(100)


@pytest.mark.slow
def test_zstack_card_keeps_the_loaded_data_prep_mode_without_data(
        loadedWin, buildWin, expPath, tmp_path, monkeypatch
    ):
    """A confirmed "Single plane (data prep) from loaded folder" stays
    selected and turns the card with a 3D input red when the loaded data
    has no segmInfo.csv, also after Cancel and loading the saved workflow
    (it became "Do not collapse" without notice)."""
    _setMetadata(expPath, SizeZ=3)
    _writeSegmInfo(expPath)
    win = loadedWin
    win.initData()
    imgCard = _addCard(win, 'input_image')
    card = _addCard(win, 'zstack_manipulation', x=250, ok=False)
    _connect(win, imgCard, 0, card, 0)
    selector = card.dialog.collapse3dTo2dSelector
    _selectItem(selector, 'single_plane_data_prep_loaded')
    _clickOk(card.dialog)
    assert not card._has_invalid_selection

    exp_path = _writeExperiment(str(tmp_path / 'exp2'), 2, SizeZ=3)
    _selectExperimentFolders(monkeypatch, {exp_path: ['Position_1']})
    win._onLoadImagesTriggered()
    assert selector.currentData() == 'single_plane_data_prep_loaded'
    assert card._has_invalid_selection
    assert 'Please, load data' in card._invalid_selection_value

    card._openDialog()
    _selectItem(selector, 'max')
    assert not card._has_invalid_selection
    card.dialog.cancel_clicked()
    assert selector.currentData() == 'single_plane_data_prep_loaded'
    assert card._has_invalid_selection

    save_dir = str(tmp_path / 'workflow')
    win.saveWorkflow(save_dir)
    other = buildWin()
    assert other._loadWorkflowFromPath(save_dir)
    (loadedCard,) = _cardsByKey(other, 'zstack_manipulation')
    content = loadedCard.dialog.getContent()
    assert content['collapse_3d_to_2d'] == 'single_plane_data_prep_loaded'
    assert loadedCard._has_invalid_selection

    _selectExperimentFolders(monkeypatch, {expPath: ['Position_1']})
    win._onLoadImagesTriggered()
    assert not card._has_invalid_selection
    # The window is raised after 50 ms
    QTest.qWait(100)


@pytest.mark.slow
def test_crop_card_forgets_the_loaded_rois_without_images(
        loadedWin, expPath, monkeypatch
    ):
    """After Open New Image Folder... with an empty selection the crop card
    with "Use crop from loaded image" lists no ROIs and turns red (it kept
    the ROIs of the previous experiment)."""
    _writeRoiCsv(
        os.path.join(
            expPath, 'Position_1', 'Images',
            f'{BASENAME}dataPrepROIs_coords.csv'
        ),
        {0: (1, 4, 2, 9)}
    )
    win = loadedWin
    win.initData()
    cropCard = _addCard(win, 'crop_images', ok=False)
    dialog = cropCard.dialog
    _selectItem(dialog.cropImagesSelector, 'crop_data_prep_loaded')
    assert dialog.roiSelector.count() == 1
    _clickOk(dialog)

    _selectExperimentFolders(monkeypatch, {})
    win._onLoadImagesTriggered()
    assert win.posData is None
    content = dialog.getContent()
    assert content['crop_images_mode'] == 'crop_data_prep_loaded'
    assert dialog.roiSelector.count() == 0
    assert content['ROI_coords'] is None
    assert cropCard.output_types[0] == workflow_data_types.WfImageDC()
    assert cropCard._has_invalid_selection
    assert 'Please, load data' in cropCard._invalid_selection_value
    # The window is raised after 50 ms
    QTest.qWait(100)


# --- round 4 dialog fixes ---


def _setMetadata(exp_path, **values):
    """Set the metadata `values` of Position_1 of `exp_path`."""
    metadata_path = os.path.join(
        exp_path, 'Position_1', 'Images', f'{BASENAME}metadata.csv'
    )
    df = pd.read_csv(metadata_path).set_index('Description')
    for key, value in values.items():
        df.loc[key, 'values'] = value
    df.reset_index().to_csv(metadata_path, index=False)


def _writeSegmInfo(exp_path):
    """segmInfo.csv of Position_1 of `exp_path` with a data prep z-slice."""
    pd.DataFrame({
        'filename': [f'{BASENAME}phase'], 'frame_i': [0],
        'z_slice_used_dataPrep': [0], 'which_z_proj': ['single z-slice'],
    }).to_csv(
        os.path.join(
            exp_path, 'Position_1', 'Images', f'{BASENAME}segmInfo.csv'
        ),
        index=False
    )


@pytest.mark.slow
def test_zstack_card_ignores_the_collapse_mode_of_a_2d_input(
        loadedWin, expPath, tmp_path, monkeypatch
    ):
    """A 2D input makes the z-stack card valid with "Single plane (data
    prep) from loaded folder" and data without segmInfo.csv: the collapse
    selector is disabled and its mode ignored (the card was red and OK
    refused every setting, e.g. "Repeat single plane to stack")."""
    _setMetadata(expPath, SizeZ=3)
    _writeSegmInfo(expPath)
    win = loadedWin
    win.initData()
    imgCard = _addCard(win, 'input_image')
    card = _addCard(win, 'zstack_manipulation', x=250, ok=False)
    _connect(win, imgCard, 0, card, 0)
    dialog = card.dialog
    _selectItem(dialog.collapse3dTo2dSelector, 'single_plane_data_prep_loaded')
    _clickOk(dialog)
    assert card.output_types[0].SizeZ == 1
    assert not card._has_invalid_selection

    exp_path = _writeExperiment(str(tmp_path / 'exp2'), 2)
    _selectExperimentFolders(monkeypatch, {exp_path: ['Position_1']})
    win._onLoadImagesTriggered()
    assert imgCard.output_types[0].SizeZ == 1
    assert not card._has_invalid_selection

    card._openDialog()
    assert not dialog.collapse3dTo2dSelector.isEnabled()
    _selectItem(dialog.expand2dTo3dSelector, 'repeat')
    _clickOk(dialog)
    assert not dialog.isVisible()
    assert card.output_types[0].SizeZ == 2
    assert not card._has_invalid_selection
    # The window is raised after 50 ms
    QTest.qWait(100)


@pytest.mark.slow
def test_crop_card_keeps_its_roi_without_images(
        loadedWin, expPath, monkeypatch
    ):
    """The ROI confirmed with "Use crop from loaded image" survives Open
    New Image Folder... with an empty selection (also in the saved
    content), and data without it turn the card red (ROI 0 was selected
    without notice)."""
    roi_csv = os.path.join(
        expPath, 'Position_1', 'Images', f'{BASENAME}dataPrepROIs_coords.csv'
    )
    _writeRoiCsv(roi_csv, {0: (1, 4, 2, 9), 1: (0, 6, 0, 5)})
    win = loadedWin
    win.initData()
    imgCard = _addCard(win, 'input_image')
    cropCard = _addCard(win, 'crop_images', x=250, ok=False)
    _connect(win, imgCard, 0, cropCard, 0)
    dialog = cropCard.dialog
    _selectItem(dialog.cropImagesSelector, 'crop_data_prep_loaded')
    _selectItem(dialog.roiSelector, 1)
    _clickOk(dialog)
    assert _outputSize(cropCard) == (5, 6)

    _selectExperimentFolders(monkeypatch, {})
    win._onLoadImagesTriggered()
    assert cropCard._has_invalid_selection
    assert dialog.getContent()['selected_roi_id'] == 1

    _selectExperimentFolders(monkeypatch, {expPath: ['Position_1']})
    win._onLoadImagesTriggered()
    assert dialog.getContent()['selected_roi_id'] == 1
    assert _outputSize(cropCard) == (5, 6)
    assert not cropCard._has_invalid_selection

    _writeRoiCsv(roi_csv, {0: (1, 4, 2, 9)})
    win._onLoadImagesTriggered()
    content = dialog.getContent()
    assert content['selected_roi_id'] == 1
    assert content['ROI_coords'] is None
    assert cropCard._has_invalid_selection
    assert 'ROI 1' in cropCard._invalid_selection_value

    # Cancel keeps it, another ROI can be confirmed
    cropCard._openDialog()
    dialog.cancel_clicked()
    assert dialog.getContent()['selected_roi_id'] == 1
    assert cropCard._has_invalid_selection
    cropCard._openDialog()
    _selectItem(dialog.roiSelector, 0)
    _clickOk(dialog)
    assert dialog.getContent()['selected_roi_id'] == 0
    assert _outputSize(cropCard) == (7, 3)
    assert not cropCard._has_invalid_selection
    # The window is raised after 50 ms
    QTest.qWait(100)


@pytest.mark.slow
def test_input_card_keeps_the_sizes_of_its_file_after_data_without_it(
        loadedWin, expPath, tmp_path, monkeypatch
    ):
    """Sizes cached under the channel name while the loaded data lacked
    the channel (those of the other experiment) do not replace the sizes of
    the channel's file once its experiment is loaded again (Cancel gave the
    cached ones). Without images, Metadata... refuses the selection."""
    win = loadedWin
    imgCard = _addCard(win, 'input_image')
    dialog = imgCard.dialog
    gfp_exp = _writeExperiment(str(tmp_path / 'gfp'), 5, channel='GFP')
    _selectExperimentFolders(monkeypatch, {gfp_exp: ['Position_1']})
    win._onLoadImagesTriggered()
    assert imgCard._has_invalid_selection
    _selectExperimentFolders(monkeypatch, {expPath: ['Position_1']})
    win._onLoadImagesTriggered()
    assert imgCard.output_types[0].SizeT == 2
    imgCard._openDialog()
    dialog.cancel_button.click()
    assert imgCard.output_types[0].SizeT == 2

    _selectExperimentFolders(monkeypatch, {})
    win._onLoadImagesTriggered()
    imgCard._openDialog()
    shown = _answerPrompts(monkeypatch)
    dialog.editSelectionMetadata()
    assert [title for title, _ in shown] == ['Selection not available']
    _clickOk(dialog)
    _selectExperimentFolders(monkeypatch, {expPath: ['Position_1']})
    win._onLoadImagesTriggered()
    assert imgCard.output_types[0].SizeT == 2
    imgCard._openDialog()
    dialog.cancel_button.click()
    assert imgCard.output_types[0].SizeT == 2
    assert all(
        state['SizeT'] == 2
        for state in dialog.selection_metadata_state.values()
    )
    # The window is raised after 50 ms
    QTest.qWait(100)


@pytest.mark.slow
def test_zstack_card_keeps_its_z_slice_when_the_input_changes(
        loadedWin, expPath, tmp_path, monkeypatch
    ):
    """The input card emits no sizes of 1 after Open New Image Folder...
    with an empty selection, and the z-stack card keeps its confirmed
    z-slice (it was lowered to 1 for good): valid with the experiment
    loaded again, red with fewer z-slices."""
    _setMetadata(expPath, SizeZ=4)
    win = loadedWin
    win.initData()
    imgCard = _addCard(win, 'input_image')
    card = _addCard(win, 'zstack_manipulation', x=250, ok=False)
    _connect(win, imgCard, 0, card, 0)
    dialog = card.dialog
    _selectItem(dialog.collapse3dTo2dSelector, 'single_plane_z_slice')
    dialog.singlePlaneZSliceSpinbox.setValue(3)
    _clickOk(dialog)

    outputs = []
    imgCard.dialog.sigSetOutputs.connect(outputs.append)
    _selectExperimentFolders(monkeypatch, {})
    win._onLoadImagesTriggered()
    assert outputs
    assert all(output[0] == workflow_data_types.WfImageDC() for output in outputs)

    _selectExperimentFolders(monkeypatch, {expPath: ['Position_1']})
    win._onLoadImagesTriggered()
    assert dialog.getContent()['single_plane_z_slice'] == 3
    assert not card._has_invalid_selection

    exp_path = _writeExperiment(str(tmp_path / 'exp2'), 2, SizeZ=2)
    _selectExperimentFolders(monkeypatch, {exp_path: ['Position_1']})
    win._onLoadImagesTriggered()
    assert dialog.getContent()['single_plane_z_slice'] == 3
    assert card._has_invalid_selection
    assert 'exceeds input SizeZ (2)' in card._invalid_selection_value
    # The window is raised after 50 ms
    QTest.qWait(100)


# --- final dialog fixes ---


def test_showing_a_mode_is_no_new_choice(app):
    """Inserting or removing a mode moves the current item's index: the
    dialogs must not take it as a new choice of the user (the crop card
    then replaced its confirmed ROI by the first one of the source)."""
    comboBox = QComboBox()
    comboBox.addItem('Do not crop', 'none')
    comboBox.addItem('Browse...', 'browse')
    comboBox.setCurrentIndex(1)
    changes = []
    comboBox.currentIndexChanged.connect(changes.append)

    workflow_dialogs_preprocessing._showItem(
        comboBox, True, 1, 'Loaded', 'loaded'
    )
    workflow_dialogs_preprocessing._showItem(
        comboBox, False, 1, 'Loaded', 'loaded'
    )
    assert changes == []
    assert comboBox.currentData() == 'browse'


def test_metadata_of_a_selection_missing_in_the_data_is_not_edited(
        loadedWin, monkeypatch
    ):
    """The sizes of a selection that the loaded data lacks are not used:
    the editor would show and cache the other data's sizes under its
    name. The user is asked to select available data instead."""
    card = _addCard(loadedWin, 'input_image')
    dialog = card.dialog
    dialog.selection_widget.setCurrentIndex(
        dialog._ensureSelectionItem('GFP', color='red')
    )
    cached = copy.deepcopy(dialog.selection_metadata_state)
    shown = _answerPrompts(monkeypatch)

    dialog.editSelectionMetadata()

    assert [title for title, _ in shown] == ['Selection not available']
    assert dialog.selection_metadata_state == cached


def test_input_card_reads_its_sizes_again_unless_edited(
        loadedWin, expPath, monkeypatch
    ):
    """Metadata... opens the metadata editor of Cell-ACDC (SizeT and SizeZ;
    SizeY and SizeX come from the image): the sizes edited for data
    without metadata.csv are kept when the folder is loaded again, while
    an option not edited reads its changed metadata.csv (the first sizes
    were kept for good)."""
    win = loadedWin
    win.posData.metadataFound = False
    imgCard = _addCard(win, 'input_image')
    segmCard = _addCard(win, 'input_segmentation', x=250)
    editors = []

    def exec_(self):
        editors.append([
            button.isHidden() for button in
            self.findChildren(widgets_push_buttons.addPushButton)
        ])
        # The 2 frames of the image read as z-slices
        self.SizeT_SpinBox.setValue(1)
        self.SizeZ_SpinBox.setValue(2)
        self.okButton.click()

    monkeypatch.setattr(dialogs_metadata.QDialogMetadata, 'exec_', exec_)
    imgCard._openDialog()
    imgCard.dialog.editSelectionMetadata()
    _clickOk(imgCard.dialog)
    # No "Add custom field": the workflow saves no metadata
    assert editors == [[True]]
    sizes = ('SizeT', 'SizeZ', 'SizeY', 'SizeX')
    output = imgCard.output_types[0]
    assert [getattr(output, size) for size in sizes] == [1, 2, 10, 10]

    _setMetadata(expPath, SizeZ=3)
    win.initData()
    win._notifyDialogsNewImageLoaded()
    output = imgCard.output_types[0]
    assert [getattr(output, size) for size in sizes] == [1, 2, 10, 10]
    output = segmCard.output_types[0]
    assert [getattr(output, size) for size in sizes] == [2, 3, 10, 10]


# --- review suggestions of PR #1067 ---


def test_empty_canvas_says_what_to_do_next(buildWin, loadedWin):
    """The empty canvas asks to create or load a workflow, and once data is
    loaded to drop cards (it showed the toolbar hint only)."""
    assert 'New workflow file' in buildWin().dropZone.placeholder.text()
    win = loadedWin
    assert 'drag cards' in win.dropZone.placeholder.text()
    card = _addCard(win, 'input_image')
    assert not win.dropZone.placeholder_proxy.isVisible()
    win.dropZone.removeCard(card)
    assert win.dropZone.placeholder_proxy.isVisible()
    assert 'drag cards' in win.dropZone.placeholder.text()


class _SceneClick:
    """Mouse press on a graphics item (PyQt6 cannot instantiate
    `QGraphicsSceneMouseEvent`)."""
    def __init__(self, button):
        self._button = button

    def button(self):
        return self._button

    def screenPos(self):
        return QPoint()

    def accept(self):
        pass


def _clickLine(line, button):
    line.mousePressEvent(_SceneClick(button))


def test_connection_menu_removes_the_connection(loadedWin, monkeypatch):
    """Right-click on a connection shows its menu (macOS has no middle
    button, which removes it directly); while connecting it cancels."""
    win = loadedWin
    imgCard = _addCard(win, 'input_image')
    segmentCard = _addCard(win, 'segment', x=250)
    line_key = _connect(win, imgCard, 0, segmentCard, 0)
    line = win.dropZone.line_to_visual_line_mapping[line_key]
    assert 'Right-click to remove' in line._buildTooltipText()
    menus = []

    def exec_(menu, *args):
        menus.append([action.text() for action in menu.actions()])
        return answer(menu)

    monkeypatch.setattr(workflow_widgets.QMenu, 'exec_', exec_)
    answer = lambda menu: None
    _clickLine(line, Qt.RightButton)
    assert menus == [['Remove connection']]
    assert win.dropZone.lines == [line_key]

    win.dropZone.handleCircleClick(imgCard, True, 0, QPointF())
    _clickLine(line, Qt.RightButton)
    assert win.dropZone.connection_start is None
    assert len(menus) == 1

    answer = lambda menu: menu.actions()[0]
    _clickLine(line, Qt.RightButton)
    assert win.dropZone.lines == []
    win._onUndoTriggered()
    # Undo rebuilds the cards (new IDs)
    (line_key,) = win.dropZone.lines
    _clickLine(win.dropZone.line_to_visual_line_mapping[line_key], Qt.MiddleButton)
    assert win.dropZone.lines == []


def test_input_ports_name_the_input_cards(loadedWin):
    """The tool tip of an input says where the experiment's data comes
    from (the input cards)."""
    win = loadedWin
    segmentCard = _addCard(win, 'segment')
    tooltip = segmentCard.input_circles[0]._buildPortTooltipText()
    assert '"Select image data"' in tooltip.replace('\n', ' ')
    assert all(len(line) <= 80 for line in tooltip.splitlines())


@pytest.mark.slow
def test_saved_workflow_on_other_experiment_data(
        loadedWin, buildWin, tmp_path, monkeypatch
    ):
    """A saved workflow loaded and given other experiment data: the cards
    take the sizes of the new data and keep their connections; a channel
    the new data lacks makes its card invalid (red), never another choice."""
    win = loadedWin
    imgCard = _addCard(win, 'input_image')
    segmentCard = _addCard(win, 'segment', x=250)
    saveCard = _addCard(win, 'save_segmentation', x=500)
    lines = [
        _connect(win, imgCard, 0, segmentCard, 0),
        _connect(win, segmentCard, 0, saveCard, 0),
    ]
    save_dir = tmp_path / 'workflow'
    win.saveWorkflow(str(save_dir))

    other = buildWin()
    assert other._loadWorkflowFromPath(str(save_dir))
    cards = {
        proxy.widget().functions.card_key: proxy.widget()
        for proxy in other.dropZone.cards.values()
    }
    exp_path = _writeExperiment(str(tmp_path / 'exp2'), 5, shape=(20, 30))
    _selectExperimentFolders(monkeypatch, {exp_path: ['Position_1']})
    other._onLoadImagesTriggered()
    assert other.dropZone.lines == lines
    assert cards['input_image'].output_types[0].SizeT == 5
    assert cards['segment'].dialog.curr_input_types[0].SizeT == 5
    assert not cards['input_image']._has_invalid_selection
    assert other.validateWorkflowGraph(log_errors=False)[0]

    gfp_exp = _writeExperiment(str(tmp_path / 'gfp'), 3, channel='GFP')
    _selectExperimentFolders(monkeypatch, {gfp_exp: ['Position_1']})
    other._onLoadImagesTriggered()
    assert cards['input_image']._has_invalid_selection
    assert other.dropZone.lines == lines
    assert (
        cards['input_image'].dialog.getContent()['selected_value']
        == imgCard.dialog.getContent()['selected_value'] == 'phase'
    )
    # The windows are raised after 50 ms
    QTest.qWait(100)


# --- save cards and running workflows (`execution`, `workers.py`) ---


def _record(monkeypatch, answers=()):
    """Record the (title, text) of the message boxes shown and click the
    first of their buttons whose text is in `answers` (else none)."""
    shown = []

    def exec_(self):
        shown.append((
            self.windowTitle(), ' '.join(label.text() for label in self.labels)
        ))
        for button in self.buttons:
            if button.text().strip() in answers:
                button.click()
                return

    monkeypatch.setattr(widgets_message_box.myMessageBox, 'exec_', exec_)
    return shown


@pytest.mark.slow
def test_save_cards_name_their_files(loadedWin, buildWin, tmp_path, monkeypatch):
    """The save cards take an image / a segmentation and measurements and
    have no outputs; their dialog previews the file name of the loaded data,
    asks before overwriting its files, Escape cancels, and the end name is
    saved and loaded with the workflow."""
    win = loadedWin
    imgSave = _addCard(win, 'save_image')
    segmSave = _addCard(win, 'save_segmentation', x=250)
    accepted = {
        card.functions.card_key: [
            str(type_value)
            for type_value in card.dialog.curr_input_types_accepted.values()
        ]
        for card in (imgSave, segmSave)
    }
    assert accepted == {
        'save_image': ['img'], 'save_segmentation': ['segm', 'metrics']
    }
    assert imgSave.output_types == {} and segmSave.output_types == {}
    assert imgSave.dialog.filenameLabel.text() == f'{BASENAME}workflow.tif'
    assert (
        segmSave.dialog.filenameLabel.text() == f'{BASENAME}segm_workflow.npz'
    )

    # The loaded data has the channel "phase"
    shown = _record(monkeypatch, answers=('No',))
    entries = ((imgSave, ''), (imgSave, 'phase'), (segmSave, 'my_segm'))
    for card, end_name in entries:
        card._openDialog()
        card.dialog.setContent({'end_name': end_name})
        _clickOk(card.dialog)
        assert card.dialog.isVisible()
    assert [title for title, _ in shown] == [
        'Empty text', 'File name existing', 'Cannot use "segm" in filename'
    ]

    shown = _record(monkeypatch, answers=('Yes',))
    _clickOk(imgSave.dialog)
    assert not imgSave.dialog.isVisible()
    assert imgSave._confirmed_content == {'end_name': 'phase'}
    segmSave.dialog.setContent({'end_name': 'other'})
    QTest.keyClick(segmSave.dialog, Qt.Key_Escape)
    assert not segmSave.dialog.isVisible()
    assert segmSave.dialog.getContent() == {'end_name': 'workflow'}

    save_dir = tmp_path / 'workflow'
    win.saveWorkflow(str(save_dir))
    other = buildWin()
    # Loading asks nothing (the image's name exists in the data)
    assert other._loadWorkflowFromPath(str(save_dir))
    contents = {
        proxy.widget().functions.card_key: proxy.widget().dialog.getContent()
        for proxy in other.dropZone.cards.values()
    }
    assert contents == {
        'save_image': {'end_name': 'phase'},
        'save_segmentation': {'end_name': 'workflow'},
    }
    assert [title for title, _ in shown] == ['File name existing']


def test_open_ends_are_issues(loadedWin, monkeypatch):
    """Outputs connected to nothing are issues (only the save cards save
    results), and a workflow with issues does not run."""
    win = loadedWin
    imgCard = _addCard(win, 'input_image')
    saveCard = _addCard(win, 'save_image', x=250)
    _is_valid, errors = win.validateWorkflowGraph(log_errors=False)
    assert sorted(errors) == [
        f"Card ID={imgCard.card_id} ('image: phase') has unconnected output "
        "port(s): 1. Connect them to a Save card (only the Save cards save "
        "results) or to another card.",
        f"Card ID={saveCard.card_id} ('Save image') has missing required "
        "input port(s): 1.",
    ]

    shown = _record(monkeypatch)
    win._onRunWorkflowTriggered()
    assert shown == []
    assert win._validationErrorsMsgBox.isVisible()
    assert win._runExecution is None and win.isEnabled()
    win._validationErrorsMsgBox.close()

    _connect(win, imgCard, 0, saveCard, 0)
    assert win.validateWorkflowGraph(log_errors=False) == (True, [])
    win._refreshWorkflowValidationLabel()
    assert win.validationStatusLabel.text() == 'Looking good!'


def test_save_cards_with_the_same_name_are_issues(loadedWin):
    """Save cards of the same type with the same confirmed end name
    (ignoring the case) are issues: the last one would overwrite the files
    of the others (they passed the validation, every Save dialog proposes
    "workflow"). The text of an open dialog is no issue: the run saves the
    confirmed name."""
    win = loadedWin
    imgCard = _addCard(win, 'input_image')
    first = _addCard(win, 'save_image', x=250)
    second = _addCard(win, 'save_image', x=250, y=100)
    # Writes other files
    segmSave = _addCard(win, 'save_segmentation', x=250, y=200)
    _connect(win, imgCard, 0, first, 0)
    _connect(win, imgCard, 0, second, 0)
    second.dialog.setContent({'end_name': 'Workflow'})
    _clickOk(second.dialog)
    errors, issueCards, _lines = win._analyzeWorkflowGraphIssues()
    assert [error for error in errors if 'same name' in error] == [
        f"Cards ID={first.card_id} ('Save image'), ID={second.card_id} "
        "('Save image') save files with the same name \"workflow\": each "
        "one would overwrite the files of the others. Give each card its "
        "own name."
    ]
    assert {first.card_id, second.card_id} <= issueCards
    assert workflow_execution_engine.duplicateSaveNames(
        [(1, 'save_image', 'a'), (2, 'save_segmentation', 'a'),
         (3, 'save_image', 'A'), (4, 'input_image', 'a')]
    ) == [[1, 3]]

    second.dialog.setContent({'end_name': 'other'})
    _clickOk(second.dialog)
    second._openDialog()
    second.dialog.setContent({'end_name': 'workflow'})
    assert win.validateWorkflowGraph(log_errors=False)[1] == [
        f"Card ID={segmSave.card_id} ('Save segmentation') has missing "
        "required input port(s): 1."
    ]
    second.dialog.close()


def test_measurements_of_another_segmentation_are_issues(loadedWin):
    """Measurements connected to input 2 of a Save segmentation card are
    an issue when they were computed on another segmentation than its
    input 1 (the run refused them only after the cards upstream ran)."""
    win = loadedWin
    measured = _addCard(win, 'input_segmentation')
    other = _addCard(win, 'input_segmentation', y=100)
    measCard = _addCard(win, 'set_measurements', x=250)
    saveCard = _addCard(win, 'save_segmentation', x=500)
    _connect(win, measured, 0, measCard, 0)
    _connect(win, other, 0, saveCard, 0)
    _connect(win, measCard, 0, saveCard, 1)
    errors, issueCards, _lines = win._analyzeWorkflowGraphIssues()
    assert [error for error in errors if 'another segmentation' in error] == [
        f"The measurements connected to input 2 of card "
        f"ID={saveCard.card_id} ('Save segmentation') are computed by card "
        f"ID={measCard.card_id} ('Set measurements') on another "
        "segmentation than the one connected to input 1: connect input 1 "
        "of both cards to the same output."
    ]
    assert {saveCard.card_id, measCard.card_id} <= issueCards


def _waitForRun(win, timeout_s=30):
    deadline = time.monotonic() + timeout_s
    while win._runExecution is not None:
        assert time.monotonic() < deadline, 'The workflow run did not end'
        QTest.qWait(10)


@pytest.mark.slow
def test_run_workflow_saves_the_image(loadedWin, expPath, tmp_path, monkeypatch):
    """Run workflow saves the workflow first (it runs the saved folder,
    as `acdc -p`), runs it in a worker thread with the window disabled and
    reports the end; a channel missing in a Position is refused before
    running, a problem only the run finds is reported."""
    win = loadedWin
    imgCard = _addCard(win, 'input_image')
    saveCard = _addCard(win, 'save_image', x=250)
    _connect(win, imgCard, 0, saveCard, 0)
    save_dir = str(tmp_path / 'workflow')
    monkeypatch.setattr(win, 'selectSaveFolder', lambda save=True: save_dir)
    images_path = os.path.join(expPath, 'Position_1', 'Images')
    saved_path = os.path.join(images_path, f'{BASENAME}workflow.tif')

    shown = _record(monkeypatch, answers=('Cancel',))
    win._onRunWorkflowTriggered()
    assert [title for title, _ in shown] == ['Save the workflow first']
    assert win.loadedWorkflowPath is None and win._runExecution is None

    shown = _record(monkeypatch, answers=('Save and run',))
    win._onRunWorkflowTriggered()
    assert win.loadedWorkflowPath == save_dir and not win.unsaved_work
    assert os.path.isfile(os.path.join(save_dir, 'workflow.ini'))
    assert not win.isEnabled() and win.progressWin.isVisible()
    _waitForRun(win)
    assert win.isEnabled() and not win.progressWin.isVisible()
    assert [title for title, _ in shown] == [
        'Save the workflow first', 'Workflow run completed'
    ]
    phase = skimage.io.imread(os.path.join(images_path, f'{BASENAME}phase.tif'))
    assert np.array_equal(skimage.io.imread(saved_path), phase)

    # Saved and unchanged: runs without asking to save, but asks before
    # overwriting the saved image
    with open(saved_path, 'rb') as file:
        saved = file.read()
    shown = _record(monkeypatch, answers=('Cancel',))
    win._onRunWorkflowTriggered()
    ((title, text),) = shown
    assert title == 'Overwrite existing files?' and saved_path in text
    assert win._runExecution is None and win.isEnabled()
    with open(saved_path, 'rb') as file:
        assert file.read() == saved

    # Closing the window while a prompt of the run is open (not modal) is
    # refused: the run would start on a closed window
    closed = []

    def closeAndCancel(paths):
        closed.append(win.close())
        return False

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(win, '_askOverwriteExistingFiles', closeAndCancel)
        win._onRunWorkflowTriggered()
    assert closed == [False] and not win.closeGUI

    # A missing channel is found before running (Run reads the files of
    # the Positions again)
    phase_path = os.path.join(images_path, f'{BASENAME}phase.tif')
    os.remove(phase_path)
    shown = _record(monkeypatch, answers=('Overwrite',))
    win._onRunWorkflowTriggered()
    assert shown == [] and win._runExecution is None
    box = win._validationErrorsMsgBox
    text = ' '.join(label.text() for label in box.labels)
    assert (
        f'The channel &quot;phase&quot; of card {imgCard.card_id}' in text
    )
    box.close()

    # More frames than in metadata.csv: only a warning of the data, the run
    # stops when it loads the Position
    skimage.io.imsave(
        phase_path, np.zeros((3, 10, 10), np.uint16), check_contrast=False
    )
    win._onRunWorkflowTriggered()
    _waitForRun(win)
    assert win.isEnabled()
    assert [title for title, _ in shown] == [
        'Overwrite existing files?', 'Workflow run failed'
    ]
    text = shown[-1][1]
    assert f'"{BASENAME}phase.tif" has shape (3, 10, 10)' in text


# --- segmentation card dialogs ---


def _segmentCard(win):
    (card,) = _cardsByKey(win, 'segment')
    return card


@pytest.mark.slow
def test_segment_card_keeps_its_input_2_and_model_options(
        loadedWin, buildWin, tmp_path, monkeypatch
    ):
    """"Pass input 2 as second channel" and "Reduce memory usage" of the
    Segment card survive undo/redo and save/load: the card gets back its
    input 2 and its connection is drawn (the toggle was not saved: the
    card came back with input 1 only and the connection was not drawn)."""
    win = loadedWin
    QDialogSelectModel = dialogs_model_selection.QDialogSelectModel
    _fakeSegmentModel(monkeypatch)
    imgCard = _addCard(win, 'input_image')
    card = _addCard(win, 'segment', x=250, ok=False)
    # Model parameters named like metadata keys start from the metadata
    assert card.dialog.df_metadata is win.posData.metadata_df
    card.dialog.passInput2AsSecondChannelToggle.setChecked(True)
    card.dialog.reduceMemUsageToggle.setChecked(True)
    _clickOk(card.dialog)
    assert len(card.input_circles) == 2
    _connect(win, imgCard, 0, card, 0)
    _connect(win, imgCard, 0, card, 1)

    win._onUndoTriggered()
    win._onRedoTriggered()
    assert len(_segmentCard(win).input_circles) == 2
    assert len(win.dropZone.lines) == len(win.dropZone.connection_lines) == 2

    save_dir = str(tmp_path / 'workflow')
    win.saveWorkflow(save_dir)
    # For the sidebar previews (the saved model is not asked again)
    monkeypatch.setattr(
        dialogs_model_selection, 'QDialogSelectModel', QDialogSelectModel
    )
    other = buildWin()
    assert other._loadWorkflowFromPath(save_dir)
    loadedCard = _segmentCard(other)
    assert loadedCard.dialog.passInput2AsSecondChannelToggle.isChecked()
    assert loadedCard.dialog.reduceMemUsageToggle.isChecked()
    assert len(loadedCard.input_circles) == 2
    assert (
        len(other.dropZone.lines) == len(other.dropZone.connection_lines) == 2
    )
    assert other.records.errors() == []


@pytest.mark.slow
def test_tracker_card_keeps_its_parameters_named_like_metadata(
        loadedWin, expPath, monkeypatch
    ):
    """A tracker parameter named like a metadata key (PhysicalSizeX) starts
    from the metadata, then keeps the card's value on Cancel and undo (the
    restores skipped it: Cancel kept the cancelled value, undo the
    metadata value)."""
    _setMetadata(expPath, PhysicalSizeX=0.5)
    win = loadedWin
    win.initData()
    monkeypatch.setattr(
        workflow_cards.TrackingFunctions, 'preInitWorkflowDialog',
        lambda self, workflowGui=None: 'CellACDC_2steps'
    )

    def physicalSizeX():
        (card,) = _cardsByKey(win, 'track')
        (argWidget,) = [
            argWidget for argWidget in card.dialog.init_argsWidgets
            if argWidget.name == 'PhysicalSizeX'
        ]
        return argWidget.widget

    card = _addCard(win, 'track', ok=False)
    assert physicalSizeX().value() == 0.5
    physicalSizeX().setValue(0.25)
    _clickOk(card.dialog)
    card._openDialog()
    physicalSizeX().setValue(2.0)
    card.dialog.close()
    assert physicalSizeX().value() == 0.25

    win._onUndoTriggered()
    win._onRedoTriggered()
    assert physicalSizeX().value() == 0.25


@pytest.mark.slow
def test_post_process_card_keeps_disabled_filters_and_features(
        loadedWin, buildWin, tmp_path
    ):
    """A disabled post-processing filter ("Disable" checked, saved as None)
    survives Cancel and save/load (restoring it raised TypeError: the card
    file could not be loaded), and the custom features come back with their
    limits."""
    win = loadedWin
    card = _addCard(win, 'postprocess_segmentation', ok=False)
    groupbox = card.dialog.postProcessGroupbox
    groupbox.minSize_SB.checkbox.setChecked(True)
    _clickOk(card.dialog)
    card._openDialog()
    groupbox.minSize_SB.checkbox.setChecked(False)
    card.dialog.cancel_cb()
    assert groupbox.kwargs()['min_area'] is None

    save_dir = str(tmp_path / 'workflow')
    win.saveWorkflow(save_dir)
    other = buildWin()
    assert other._loadWorkflowFromPath(save_dir)
    assert other.records.errors() == []
    (loadedCard,) = _cardsByKey(other, 'postprocess_segmentation')
    loadedGroupbox = loadedCard.dialog.postProcessGroupbox
    assert loadedGroupbox.minSize_SB.checkbox.isChecked()
    assert loadedGroupbox.kwargs() == groupbox.kwargs()

    # A metrics input the card does not have yet stays shown (in red)
    loadedCard.dialog.setContent({
        **loadedCard.dialog.getContent(),
        'selected_features_range': {'cell_area_pxl': (10.0, None)},
        'selected_features_group': {'cell_area_pxl': 'external_metrics'},
    })
    features = loadedGroupbox.selectedFeaturesDialog.groupbox
    (selector,) = features.selectors
    assert selector.text() == 'cell_area_pxl'
    assert selector.lowRangeWidgets.value() == 10.0
    assert selector.highRangeWidgets.value() is None


def test_delta_tracker_ok_without_the_original_images(loadedWin, monkeypatch):
    """The Delta card's OK needs no original images path (the card's
    input), the Delta parameters window warns about a missing one (it
    raised AttributeError: its warning did not exist)."""
    win = loadedWin
    monkeypatch.setattr(
        workflow_cards.TrackingFunctions, 'preInitWorkflowDialog',
        lambda self, workflowGui=None: 'delta'
    )
    card = _addCard(win, 'track')
    assert not card._is_first_dialog_interaction_pending

    warnings = []
    monkeypatch.setattr(
        widgets_message_box.myMessageBox, 'critical',
        lambda self, parent, title, txt, **kwargs: warnings.append(title)
    )
    window = dialogs_tracker_params.DeltaTrackerParamsWin()
    window.modelPathLineEdit.setText(str(win.posData.images_path) + '_gone')
    window.ok_cb()
    assert warnings == ['Invalid path']
    window.deleteLater()


# --- review fixes of the PR #1067 fix branch ---


def _clickEditorOk(monkeypatch, SizeT=None, SizeZ=None, record=None):
    """Metadata... sets `SizeT`/`SizeZ` (if given) in the metadata editor
    and clicks its Ok (`record(editor)` first, if given)."""
    def exec_(self):
        if record is not None:
            record(self)
        if SizeT is not None:
            self.SizeT_SpinBox.setValue(SizeT)
        if SizeZ is not None:
            self.SizeZ_SpinBox.setValue(SizeZ)
        self.okButton.click()

    monkeypatch.setattr(dialogs_metadata.QDialogMetadata, 'exec_', exec_)


def test_closing_the_metadata_editor_after_a_refused_ok_is_a_cancel(
        loadedWin, monkeypatch
    ):
    """Sizes that do not fit the image shape ("Let me correct") and then
    closing the editor (X) keep the card's sizes (the refused ones were
    stored as edited: `QDialogMetadata.cancel` was already False)."""
    loadedWin.posData.metadataFound = False
    card = _addCard(loadedWin, 'input_image')

    def closeAfterOk(editor):
        # 5 frames of a (2, 10, 10) image
        editor.SizeT_SpinBox.setValue(5)
        editor.okButton.click()
        editor.close()

    monkeypatch.setattr(dialogs_metadata.QDialogMetadata, 'exec_', closeAfterOk)
    shown = _answerPrompts(monkeypatch, answer='Let me correct')
    card._openDialog()
    card.dialog.editSelectionMetadata()
    assert [title for title, _ in shown] == ['Shape-metadata mismatch']
    assert card.dialog.getContent()['edited_sizes'] is None
    assert card.output_types[0].SizeT == 2
    card.dialog.cancel_button.click()


def test_metadata_editor_disables_the_input_dialog(loadedWin, monkeypatch):
    """The input dialog is disabled while the (not modal) metadata editor
    is open, and an editor still open when the dialog was closed (X: a
    Cancel) changes nothing (its sizes went to the selection seen when it
    opened, also downstream)."""
    loadedWin.posData.metadataFound = False
    card = _addCard(loadedWin, 'input_image')
    dialog = card.dialog
    enabled = []

    def closeInputDialog(editor):
        enabled.append((dialog.isEnabled(), editor.isEnabled()))
        dialog.close()

    _clickEditorOk(monkeypatch, SizeT=1, SizeZ=2, record=closeInputDialog)
    card._openDialog()
    dialog.editSelectionMetadata()
    assert enabled == [(False, True)]
    assert dialog.isEnabled()
    assert dialog.getContent()['edited_sizes'] is None
    output = card.output_types[0]
    assert (output.SizeT, output.SizeZ) == (2, 1)


def test_input_options_have_the_sizes_of_their_own_file(
        app, tmp_path, monkeypatch
    ):
    """The sizes edited for `mGFP` are not those of `GFP`: an option's file
    is matched exactly (`GFP` found `mGFP.tif`, both shared one cached
    entry). `getContent()['edited_sizes']` gives the run the edited sizes
    of the current selection; contents without it (older files) load. An
    Ok without changes edits nothing (the sizes of the first Position were
    kept for good, and the run refused Positions with other sizes)."""
    images_path = tmp_path / 'Images'
    os.makedirs(images_path)
    for channel in ('GFP', 'mGFP'):
        skimage.io.imsave(
            images_path / f'{BASENAME}{channel}.tif',
            np.zeros((2, 10, 10), dtype=np.uint16), check_contrast=False
        )
    posData = SimpleNamespace(
        images_path=str(images_path), basename=BASENAME, SizeT=2, SizeZ=1,
        SizeY=10, SizeX=10, img_data_shape=(2, 10, 10), metadata_df=None,
        metadataFound=False,
    )
    dialog = workflow_dialogs_input_data.WorkflowInputDataDialog(
        ['GFP', 'mGFP'], 'image', posData=posData
    )
    outputs = []
    dialog.sigSetOutputs.connect(outputs.append)
    _clickEditorOk(monkeypatch)
    try:
        dialog.show()
        dialog.selection_widget.setCurrentText('mGFP')
        dialog.editSelectionMetadata()
        assert dialog.getContent()['edited_sizes'] is None

        _clickEditorOk(monkeypatch, SizeT=1, SizeZ=2)
        dialog.editSelectionMetadata()
        assert dialog.getContent()['edited_sizes'] == {'SizeT': 1, 'SizeZ': 2}

        dialog.selection_widget.setCurrentText('GFP')
        output = outputs[-1][0]
        assert (output.SizeT, output.SizeZ) == (2, 1)
        content = dialog.getContent()
        assert content['edited_sizes'] is None

        del content['edited_sizes']
        content['selected_value'] = 'mGFP'
        dialog.setContent(content)
        assert dialog.getContent()['edited_sizes'] == {'SizeT': 1, 'SizeZ': 2}
    finally:
        dialog.close()
        dialog.deleteLater()


def test_options_of_data_with_metadata_csv_are_not_edited(
        loadedWin, expPath, monkeypatch
    ):
    """Metadata... does not edit an option of data with a metadata.csv:
    the run reads each Position's metadata.csv and refused the edited
    sizes (e.g. an unchanged Ok on a segmentation of z-stack data saved as
    2D sent SizeZ 1)."""
    skimage.io.imsave(
        os.path.join(expPath, 'Position_1', 'Images', f'{BASENAME}phase.tif'),
        np.zeros((2, 3, 10, 10), dtype=np.uint16), check_contrast=False
    )
    _setMetadata(expPath, SizeZ=3, segm_isSegm3D=False)
    win = loadedWin
    win.initData()
    card = _addCard(win, 'input_segmentation')
    shapes = []
    _clickEditorOk(monkeypatch, record=lambda editor: shapes.append(
        editor.imgDataShape
    ))
    shown = _answerPrompts(monkeypatch)
    card._openDialog()
    card.dialog.editSelectionMetadata()
    assert [title for title, _ in shown] == ['Sizes from metadata.csv']
    assert shapes == []
    assert card.dialog.getContent()['edited_sizes'] is None
    _clickOk(card.dialog)


def _writeZstackPosition(images_path, segm):
    """Position with metadata of 1 frame of 5 z-slices and the
    segmentation `segm`, returns its path."""
    os.makedirs(images_path)
    pd.DataFrame({
        'Description': ['SizeT', 'SizeZ', 'basename', 'channel_0_name'],
        'values': [1, 5, BASENAME, 'phase'],
    }).to_csv(images_path / f'{BASENAME}metadata.csv', index=False)
    segm_path = images_path / f'{BASENAME}segm.npz'
    np.savez_compressed(segm_path, segm)
    return segm_path


def test_browsed_files_are_typed_as_the_run_reads_them(
        app, tmp_path, monkeypatch
    ):
    """A browsed 2D segmentation of z-stack images has SizeZ 1 (it got the
    images' SizeZ from the metadata of its folder), a 3D one keeps it. A
    file that cannot be read is refused by Browse... with a warning (it was
    selected with sizes of 1) and a restored one is invalid."""
    sizes = []
    for name, segm in (('2D', np.zeros((8, 8))), ('3D', np.zeros((5, 8, 8)))):
        segm_path = _writeZstackPosition(
            tmp_path / name / 'Images', segm.astype(np.uint32)
        )
        dialog = workflow_dialogs_input_data.WorkflowInputDataDialog(
            [], 'segmentation'
        )
        outputs = []
        dialog.sigSetOutputs.connect(outputs.append)
        dialog.browseSelectionFile(str(segm_path))
        dialog.deleteLater()
        sizes.append((outputs[-1][0].SizeT, outputs[-1][0].SizeZ))
    assert sizes == [(1, 1), (1, 5)]

    csv_path = tmp_path / 'table.csv'
    pd.DataFrame({'a': [1]}).to_csv(csv_path, index=False)
    dialog = workflow_dialogs_input_data.WorkflowInputDataDialog([], 'image')
    errors = []
    dialog.sigSelectionInvalid.connect(errors.append)
    shown = _answerPrompts(monkeypatch)
    try:
        dialog.browseSelectionFile(str(csv_path))
        assert [title for title, _ in shown] == ['File cannot be read']
        assert dialog.selection_widget.findText(str(csv_path)) == -1
        assert dialog.selection_metadata_state == {}

        dialog.setContent(
            {'selected_value': str(csv_path), 'metadata_state': {}}
        )
        (error,) = errors
        assert error.startswith(f'{csv_path} cannot be read')
    finally:
        dialog.deleteLater()


def test_2d_input_keeps_the_confirmed_3d_choices(loadedWin, expPath):
    """A 2D input disables "Segment 3D volume" and the z-slices filter
    and keeps their confirmed values (it replaced them for good, without
    an undo step, by slice-by-slice and 0 z-slices): a 2D run ignores
    them."""
    _setMetadata(expPath, SizeZ=2)
    win = loadedWin
    win.initData()
    imgCard = _addCard(win, 'input_image')
    segmCard = _addCard(win, 'input_segmentation', x=250)
    threshCard = _addCard(win, 'segment', x=500, ok=False)
    _connect(win, imgCard, 0, threshCard, 0)
    threshCard.dialog.segment3Dcheckbox.setChecked(True)
    _clickOk(threshCard.dialog)
    postCard = _addCard(win, 'postprocess_segmentation', x=750, ok=False)
    _connect(win, segmCard, 0, postCard, 0)
    zFilter = postCard.dialog.postProcessGroupbox.minObjSizeZ_SB
    zFilter.setValue(2)
    _clickOk(postCard.dialog)

    for SizeZ, is3D in ((1, False), (2, True)):
        _setMetadata(expPath, SizeZ=SizeZ)
        win.initData()
        win._notifyDialogsNewImageLoaded()
        assert threshCard.dialog.segment3Dcheckbox.isEnabled() == is3D
        assert threshCard._confirmed_content['segment_3D_volume'] is True
        assert zFilter.spinBox.isEnabled() == is3D
        kwargs = postCard._confirmed_content['kwargs']
        assert kwargs['min_obj_no_zslices'] == 2


def test_first_position_keeps_only_the_image_shape(loadedWin):
    """The window keeps the shape of the first Position's image, not its
    pixels (the whole stack stayed in memory while the window was open)."""
    posData = loadedWin.posData
    assert posData.img_data is None and posData.dset is None
    assert posData.img_data_shape == (2, 10, 10)


def test_browse_modes_need_a_usable_source(
        loadedWin, expPath, tmp_path, monkeypatch
    ):
    """The z-stack browse mode refuses a source without z-slices for the
    selected file or that cannot be read anymore, the crop browse mode a
    missing source (both cards were valid and failed only at run time)."""
    _setMetadata(expPath, SizeZ=5)
    win = loadedWin
    win.initData()
    segm_info_path = tmp_path / 'segmInfo.csv'
    pd.DataFrame({
        'filename': ['a', 'b'], 'frame_i': [0, 0],
        'z_slice_used_dataPrep': [3, None],
    }).to_csv(segm_info_path, index=False)
    _patchBrowse(monkeypatch, segm_info_path)
    imgCard = _addCard(win, 'input_image')
    card = _addCard(win, 'zstack_manipulation', x=250, ok=False)
    _connect(win, imgCard, 0, card, 0)
    dialog = card.dialog
    _selectItem(dialog.collapse3dTo2dSelector, 'single_plane_data_prep_browse')
    dialog.browseDataPrepSourceButton.click()
    assert dialog._selectionError() is None
    dialog.filename_selector.setCurrentText('b')
    assert 'has no z-slice' in dialog._selectionError()
    dialog.filename_selector.setCurrentText('a')
    segm_info_path.write_text('no table')
    assert 'cannot be read' in dialog._selectionError()
    dialog.cancel_clicked()

    cropCard = _addCard(win, 'crop_images', x=500, ok=False)
    _selectItem(cropCard.dialog.cropImagesSelector, 'crop_data_browse')
    _clickOk(cropCard.dialog)
    assert cropCard.dialog.isVisible()
    assert 'browse a valid' in cropCard._invalid_selection_value
    cropCard.dialog.cancel_clicked()
