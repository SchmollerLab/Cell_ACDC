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
from qtpy.QtCore import QPointF
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QApplication

from cellacdc.myutils import app_info, segm_models
from cellacdc.service import model_execution
from cellacdc.shared.dialogs import model_selection as dialogs_model_selection
from cellacdc.shared.dialogs import file_selection as dialogs_file_selection
from cellacdc.shared.widgets import push_buttons as widgets_push_buttons
from cellacdc.workflow_gui import cards as workflow_cards
from cellacdc.workflow_gui import data_types as workflow_data_types
from cellacdc.workflow_gui import main_window as workflow_main_window
from cellacdc.workflow_gui import widgets as workflow_widgets
from cellacdc.workflow_gui.dialogs import input_data as workflow_dialogs_input_data
from cellacdc.workflow_gui.dialogs import preprocessing as workflow_dialogs_preprocessing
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

    with pytest.raises(RuntimeError, match='cancelled'):
        workflow_cards.SegmentFunctions().setupDialog(
            workflowGui=win, preInitWorkflow_res='cellpose_v3'
        )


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
    """Undo snapshots taken while a pre-process dialog has a step without
    parameters keep the other steps, and saving such a card neither runs
    nor warns about its steps."""
    win = loadedWin
    gaussCard = _addCard(win, 'preprocess_image')
    gaussCard._openDialog()
    gaussCard.dialog.preProcessParamsWidget.stepsWidgets[1]['addButton'].click()
    # A card whose first dialog is open: its step has no parameters yet
    win.addDroppedCard(_functionsByKey('preprocess_image').title, 250, 0)
    newCard = _cardsByKey(win, 'preprocess_image')[1]
    # Its undo snapshots hold both dialogs as they are
    _addCard(win, 'input_image', x=500)
    gaussCard.dialog.buttonsLayout.cancelButton.click()
    newCard.dialog.buttonsLayout.cancelButton.click()
    assert len(_cardsByKey(win, 'preprocess_image')) == 1

    win._onUndoTriggered()
    recipes = [
        card.dialog.getContent()['recipe']
        for card in _cardsByKey(win, 'preprocess_image')
    ]
    assert recipes == [CARD_CONTENTS['preprocess_image']['recipe'], []]
    assert win.saveWorkflow(str(tmp_path / 'workflow')) is not None


@pytest.mark.slow
def test_preprocess_card_file_with_an_unknown_step_is_reported(
        loadedWin, buildWin, tmp_path
    ):
    """A card file with a step that this version does not have (removed,
    or the file edited) fails to load with an error in the log, without a
    prompt, and the workflow can still be saved."""
    win = loadedWin
    _addCard(win, 'preprocess_image')
    save_dir = tmp_path / 'workflow'
    win.saveWorkflow(str(save_dir))
    (ini_path,) = save_dir.glob('*.ini')
    ini_path.write_text(
        ini_path.read_text().replace('Gaussian Filter', 'Removed filter')
    )

    other = buildWin()
    assert other._loadWorkflowFromPath(str(save_dir))
    assert any(
        message.startswith('Failed to load card content')
        for message in other.records.messages
    )
    (card,) = _cardsByKey(other, 'preprocess_image')
    assert card.dialog.getContent()['recipe'] == []
    assert other.saveWorkflow(str(tmp_path / 'other')) is not None


def _writeRoiCsv(path, rois):
    """Data prep ROI table: roi_id -> (x_left, x_right, y_top, y_bottom)."""
    descriptions = ('x_left', 'x_right', 'y_top', 'y_bottom')
    pd.DataFrame([
        {'roi_id': roi_id, 'description': description, 'value': value}
        for roi_id, bounds in rois.items()
        for description, value in zip(descriptions, bounds)
    ]).to_csv(path, index=False)


@pytest.fixture
def browsedRois(tmp_path, monkeypatch):
    """Browse... of the crop card selects a table with ROI 0 (5 x 5 px)
    and ROI 1 (8 x 7 px)."""
    roi_csv = tmp_path / 'rois.csv'
    _writeRoiCsv(roi_csv, {0: (0, 5, 0, 5), 1: (2, 10, 1, 8)})
    monkeypatch.setattr(
        workflow_dialogs_preprocessing, 'getopenfilename',
        lambda **kwargs: (str(roi_csv), '')
    )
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
        loadedWin, buildWin, expPath, browsedRois, tmp_path
    ):
    """The selected ROI is kept while the dialog is hidden (saves, undo
    snapshots, reopening), restored by Cancel with the card's output, and
    a loaded card in browse mode reads the browsed table again."""
    # The window loads no images: the image size is read from the metadata
    metadata_path = os.path.join(
        expPath, 'Position_1', 'Images', f'{BASENAME}metadata.csv'
    )
    pd.concat([
        pd.read_csv(metadata_path),
        pd.DataFrame({'Description': ['SizeY', 'SizeX'], 'values': [10, 10]}),
    ]).to_csv(metadata_path, index=False)
    win = loadedWin
    win.initData()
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
    win.posData.SizeY = win.posData.SizeX = 10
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


def test_input_selection_with_malformed_metadata_uses_the_image_shape(
        app, tmp_path
    ):
    """Without loaded experiment folders, a selected file whose Position
    metadata cannot be read gets the sizes of the image."""
    images_path = tmp_path / 'Position_1' / 'Images'
    os.makedirs(images_path)
    tif_path = images_path / f'{BASENAME}phase.tif'
    skimage.io.imsave(
        tif_path, np.zeros((10, 12), dtype=np.uint16), check_contrast=False
    )
    pd.DataFrame({
        'Description': ['SizeT', 'SizeZ', 'basename', 'channel_0_name'],
        'values': [None, 1, BASENAME, 'phase'],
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
    assert any('Falling back to direct file shape' in m for m in records.messages)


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
    monkeypatch.setattr(
        workflow_dialogs_preprocessing, 'getopenfilename',
        lambda **kwargs: (str(segm_info_path), '')
    )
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
