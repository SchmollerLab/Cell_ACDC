"""Workflow GUI (`cellacdc.workflow_gui`, spec: package docstring): the
window builds, the sidebar renders the preview of every card, every card
type can be added to the canvas, connections and their validation, the
save/load round trip, saving never touches other files of the folder, and
"proceed without images" when selecting the experiment folders."""
import json
import logging
import os
import sys

import numpy as np
import pandas as pd
import pytest
import skimage.io
from qtpy.QtCore import QEvent, QPointF, Qt, QTimer
from qtpy.QtGui import QMouseEvent, QPen
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QApplication, QDialog

from cellacdc.myutils import app_info, segm_models
from cellacdc.service import model_execution
from cellacdc.shared.dialogs import model_selection as dialogs_model_selection
from cellacdc.shared.dialogs import file_selection as dialogs_file_selection
from cellacdc.shared.widgets import push_buttons as widgets_push_buttons
from cellacdc.workflow_gui import cards as workflow_cards
from cellacdc.workflow_gui import data_types as workflow_data_types
from cellacdc.workflow_gui import main_window as workflow_main_window
from cellacdc.workflow_gui import widgets as workflow_widgets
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
    (`setupLogger` replaces them). Each window gets `.records` with every
    message of its logger."""
    monkeypatch.setattr(app_info, '_log_system_info', lambda *a, **k: None)
    monkeypatch.setattr(sys, 'stdout', sys.stdout)
    monkeypatch.setattr(sys, 'stderr', sys.stderr)
    windows = []

    def build():
        win = workflow_main_window.WorkflowGui(app)
        win.run()
        win.records = _Records()
        win.logger.addHandler(win.records)
        windows.append(win)
        return win

    yield build

    for win in windows:
        for handler in list(win.logger.handlers):
            win.logger.removeHandler(handler)
            handler.close()
        # Else closeEvent asks to save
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


def test_window_renders_every_card_preview(buildWin, expPath, cardRecords):
    win = buildWin()
    # Disabled until experiment data is loaded
    assert not win.sidebar.isEnabled()
    assert not win.saveAction.isEnabled()

    win.selectedExpPaths = {expPath: ['Position_1']}
    win.initData()
    assert win.img_channels == {'phase'}
    assert win.segm_channels == {'segm'}
    assert win.posData.SizeT == 2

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
    assert win.validateWorkflowGraph(log_errors=False) == (True, [])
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
    assert issueCards == {segmCard.card_id, segmentCard.card_id}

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
        for filename in os.listdir(save_dir / 'backups' / name):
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
    assert win.img_channels == set() and win.segm_channels == set()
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
