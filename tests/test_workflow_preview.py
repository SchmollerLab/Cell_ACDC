"""Previews of the workflow GUI (`cellacdc.workflow_gui.preview`, spec:
package docstring "Previews"): the preview window shows the frame and
z-slice asked with the scroll bars of its image viewer (`ImShow`) of a
card's output, the MAX projection, the cache serves what was computed
before, the cache marks of the cards (from their creation), a changed card
recomputes only itself and the cards downstream, a fan-out upstream is
computed once, measurements show the rows of the frame, errors show in the
window and on the cards, closing the window during a preview, Run workflow
filling the cache, the marks while a card dialog is open and after files
changed on disk, switching the preview Position, and the Preview card (the
output connected to its input, its thumbnail)."""
import dataclasses
import os
import shutil
import threading
import time
import types

import numpy as np
import pandas as pd
import pytest
import tifffile
from qtpy.QtCore import QEvent, Qt
from qtpy.QtGui import QColor
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QWIDGETSIZE_MAX, QLabel

from cellacdc.core import segmentation as core_segmentation
from cellacdc.workflow_gui import cards as workflow_cards
from cellacdc.workflow_gui import preview as workflow_preview
from cellacdc.workflow_gui import widgets as workflow_widgets
from cellacdc.workflow_gui.execution import data as execution_data
from cellacdc.workflow_gui.execution import engine as execution_engine
from cellacdc.workflow_gui.execution import images as execution_images
from cellacdc.workflow_gui.execution import inputs as execution_inputs
from cellacdc.workflow_gui.execution import saving as execution_saving
from cellacdc.workflow_gui.execution import segmentation as execution_segmentation
from tests.test_workflow_gui import (  # noqa: F401 (fixtures)
    BASENAME, CARD_CONTENTS, _addCard, _clickOk, _connect, _mouseEvent,
    _record, _waitForRun, answeredPreInit, app, buildWin,
    noAutoAnsweredDialogs,
)

pytestmark = pytest.mark.gui

Region = execution_data.Region
SizeT = 3


def _phase(SizeZ):
    """(T, Z, Y, X) image whose pixels are 10 * frame + z (+ x)."""
    values = 10 * np.arange(SizeT)[:, None] + np.arange(SizeZ)[None, :]
    image = values[:, :, None, None] + np.arange(10)[None, None, None, :]
    return np.broadcast_to(image, (SizeT, SizeZ, 10, 10)).astype(np.uint16)


def _segm():
    """Object 1 in every frame, object 2 only in frame 1."""
    segm = np.zeros((SizeT, 10, 10), dtype=np.uint32)
    segm[:, 1:6, 1:6] = 1
    segm[1, 6:10, 5:10] = 2
    return segm


def _expPath(tmp_path, SizeZ):
    images_path = tmp_path / 'exp' / 'Position_1' / 'Images'
    os.makedirs(images_path)
    # 3 frames: else read as RGB
    tifffile.imwrite(
        images_path / f'{BASENAME}phase.tif', np.squeeze(_phase(SizeZ)),
        photometric='minisblack'
    )
    np.savez_compressed(images_path / f'{BASENAME}segm.npz', _segm())
    pd.DataFrame({
        'Description': ['SizeT', 'SizeZ', 'basename', 'channel_0_name'],
        'values': [SizeT, SizeZ, BASENAME, 'phase'],
    }).to_csv(images_path / f'{BASENAME}metadata.csv', index=False)
    return str(tmp_path / 'exp')


def _window(buildWin, expPath, positions=('Position_1',)):
    win = buildWin()
    win.selectedExpPaths = {expPath: list(positions)}
    win.initData()
    win._rebuildSidebarCards(build_widgets=False)
    win.data_loaded = True
    win._setWorkflowUIEnabled(True)
    win._updateIoActionsEnabledState()
    return win


@pytest.fixture
def zstackWin(buildWin, tmp_path, answeredPreInit):
    """A window with a Position of 3 frames and 2 z-slices."""
    return _window(buildWin, _expPath(tmp_path, SizeZ=2))


@pytest.fixture
def win2D(buildWin, tmp_path, answeredPreInit):
    """A window with a Position of 3 frames without z-slices."""
    return _window(buildWin, _expPath(tmp_path, SizeZ=1))


@pytest.fixture
def inputCalls(monkeypatch):
    """The regions asked of the input cards; their runners return only
    the region asked (as partial reads do)."""
    calls = []
    for runner in (execution_inputs.InputImageRunner, execution_inputs.InputSegmRunner):
        def run(self, card, inputs, position, context, region=Region.ALL,
                _run=runner.run):
            calls.append((card.card_key, region))
            outputs = _run(self, card, inputs, position, context, region)
            return {port: data.subset(region) for port, data in outputs.items()}
        monkeypatch.setattr(runner, 'run', run)
    return calls


def _waitForPreview(win, timeout_s=30):
    # The snapshot of the changes made (`WorkflowPreview.workflowChanged`)
    QTest.qWait(0)
    deadline = time.monotonic() + timeout_s
    while win.preview._busy or win.preview._pending is not None:
        assert time.monotonic() < deadline, 'The preview did not end'
        QTest.qWait(10)


def _preview(win, card, frame=None, z=None):
    """Open the preview of `card` (or move the scroll bars of its viewer)
    and wait for it."""
    if frame is None and z is None:
        win.preview.showCard(card.card_id)
    window = win.preview.window
    if frame is not None:
        window.frameScrollbar.setValue(frame)
    if z is not None:
        window.zScrollbar.setValue(z)
    _waitForPreview(win)
    return window


def _setSigma(card, sigma):
    """Change the sigma of the Pre-processing card `card` (OK), wait for
    the snapshot of the change."""
    card._openDialog()
    content = CARD_CONTENTS['preprocess_image']
    card.dialog.setContent({
        **content, 'recipe': [{
            **content['recipe'][0],
            'kwargs': {**content['recipe'][0]['kwargs'], 'sigma': sigma},
        }],
    })
    _clickOk(card.dialog)
    QTest.qWait(0)


def _status(window):
    """The message in the status bar of the window's image viewer."""
    return window.viewer.statusbar.currentMessage()


def _statuses(win):
    return {
        int(card_id): info.status
        for card_id, (info, _) in win.preview.nodeInfo.items()
    }


def _marks(win):
    return {
        card_id: proxy.widget()._node_mark
        for card_id, proxy in win.dropZone.cards.items()
    }


def _tooltipText(card):
    """The card's tool tip without its line breaks."""
    return ' '.join(card.toolTip().split())


def _phasePath(win):
    return os.path.join(win.preview.imagesPath(), f'{BASENAME}phase.tif')


def test_preview_computes_the_frame_and_z_slice_asked_once(zstackWin, inputCalls):
    win = zstackWin
    card = _addCard(win, 'input_image')
    phase = _phase(SizeZ=2)

    window = _preview(win, card)
    assert isinstance(window, workflow_preview.WorkflowPreviewWindow)
    assert np.array_equal(window.imageItem.image, phase[0, 0])
    # The scroll bars of the viewer, numbered from 1
    assert window.zScrollbar.isVisible() and window.zScrollbar.maximum() == 1
    assert window.zScrollbar.maxLabel.text() == '/2'
    assert window.frameScrollbar.maximum() == SizeT - 1
    assert window.frameScrollbar.spinbox.text() == '1'
    assert inputCalls == [('input_image', Region((0,), (0,)))]
    assert 'Computed card' in _status(window)
    assert _marks(win) == {card.card_id: 'cached'}
    tooltip = card.toolTip()
    assert 'Preview of exp/Position_1: cached' in tooltip
    assert 'Cached output 1: frames 1, z-slices 1' in tooltip
    assert 'Last evaluation: computed' in tooltip
    assert 'Asked frames: 1, z-slices: 1' in tooltip

    _preview(win, card, frame=2)
    assert np.array_equal(window.imageItem.image, phase[2, 0])
    _preview(win, card, z=1)
    assert np.array_equal(window.imageItem.image, phase[2, 1])
    assert inputCalls[1:] == [
        ('input_image', Region((2,), (0,))), ('input_image', Region((2,), (1,)))
    ]

    # Computed before: taken from the cache
    for frame, z in ((None, 0), (0, None), (2, None), (None, 1)):
        _preview(win, card, frame=frame, z=z)
    assert len(inputCalls) == 3
    assert np.array_equal(window.imageItem.image, phase[2, 1])
    assert _status(window) == f'Cached: card {card.card_id}.'
    assert _statuses(win) == {card.card_id: 'cached'}


@pytest.mark.slow
def test_max_projection_asks_every_z_slice_of_the_frame_once(
        zstackWin, inputCalls
    ):
    """The MAX checkbox of the viewer's z-slices scroll bar shows the
    projection of the frame (all its z-slices computed once, then cached:
    also the single z-slices); the status in the viewer's status bar, the
    hover values next to it."""
    win = zstackWin
    card = _addCard(win, 'input_image')
    window = _preview(win, card)
    phase = _phase(SizeZ=2)
    assert window.viewer.wcLabel.parent() is window.viewer.statusbar
    # No projection of the frames (it would compute every frame)
    assert window.frameScrollbar.maxProjCheckbox.isHidden()

    window.frameScrollbar.setValue(1)
    _waitForPreview(win)
    window.zScrollbar.maxProjCheckbox.setChecked(True)
    _waitForPreview(win)
    assert np.array_equal(window.imageItem.image, phase[1].max(axis=0))
    assert inputCalls[-1] == ('input_image', Region((1,)))
    assert _status(window).startswith(f'Computed card {card.card_id} in ')
    assert 'Cached output 1: frames 1, z-slices 1; frames 2' in card.toolTip()

    calls = len(inputCalls)
    window.zScrollbar.maxProjCheckbox.setChecked(False)
    _waitForPreview(win)
    window.zScrollbar.setValue(1)
    _waitForPreview(win)
    assert np.array_equal(window.imageItem.image, phase[1, 1])
    window.zScrollbar.maxProjCheckbox.setChecked(True)
    _waitForPreview(win)
    assert len(inputCalls) == calls
    assert _status(window) == f'Cached: card {card.card_id}.'


@pytest.mark.slow
def test_cards_show_their_cache_state_from_the_start(
        zstackWin, inputCalls, monkeypatch
    ):
    """Every card shows its cache state on the preview Position from the
    moment it is added (the snapshot is rebuilt at each change, nothing
    evaluated or prepared, e.g. no model started): not computed, cached
    (what is in the tool tip), outdated after a change upstream; the
    toolbar legend explains the marks."""
    win = zstackWin
    prepared = []
    for runner in (
            execution_images.PreprocessImageRunner,
            execution_segmentation.SegmentRunner):
        def prepare(self, card, context, _prepare=runner.prepare):
            prepared.append(card.card_key)
            return _prepare(self, card, context)
        monkeypatch.setattr(runner, 'prepare', prepare)
    legend = ' '.join(label.text() for label in win.findChildren(QLabel))
    for text in ('not computed', 'cached', 'outdated', 'error'):
        assert text in legend

    imgCard = _addCard(win, 'input_image', ok=False)
    # First dialog open: not in the snapshot yet
    assert _marks(win) == {imgCard.card_id: 'none'}
    _clickOk(imgCard.dialog)
    preprocessCard = _addCard(win, 'preprocess_image', x=250)
    saveCard = _addCard(win, 'save_image', x=500)
    previewCard = _addCard(win, 'preview', x=750)
    # Automatic thresholding
    segmentCard = _addCard(win, 'segment', y=300)
    _connect(win, imgCard, 0, preprocessCard, 0)
    _connect(win, preprocessCard, 0, saveCard, 0)
    _connect(win, preprocessCard, 0, previewCard, 0)
    _connect(win, imgCard, 0, segmentCard, 0)
    QTest.qWait(0)
    # Without a preview window: the snapshot of every change, no evaluation
    assert set(win.preview.signatures) == {
        str(card.card_id)
        for card in (imgCard, preprocessCard, saveCard, previewCard, segmentCard)
    }
    assert inputCalls == [] and prepared == []
    # The Save card has no outputs, the Preview card shows its source's
    assert _marks(win) == {
        imgCard.card_id: 'none', preprocessCard.card_id: 'none',
        saveCard.card_id: None, previewCard.card_id: 'none',
        segmentCard.card_id: 'none',
    }
    assert 'Preview of exp/Position_1: nothing cached' in imgCard.toolTip()

    window = _preview(win, preprocessCard)
    _preview(win, preprocessCard, frame=2)
    window.close()
    # Only the card previewed
    assert prepared == ['preprocess_image']
    assert _marks(win) == {
        imgCard.card_id: 'cached', preprocessCard.card_id: 'cached',
        saveCard.card_id: None, previewCard.card_id: 'cached',
        segmentCard.card_id: 'none',
    }
    # What the cache holds for its signature (all z-slices of the frames)
    assert win.preview.cache.regions(
        win.preview.signatures[str(preprocessCard.card_id)]
    ) == {0: [Region((0,)), Region((2,))]}
    assert 'Cached output 1: frames 1; frames 3' in preprocessCard.toolTip()

    _setSigma(preprocessCard, 1.0)
    assert _marks(win) == {
        imgCard.card_id: 'cached', preprocessCard.card_id: 'stale',
        saveCard.card_id: None, previewCard.card_id: 'stale',
        segmentCard.card_id: 'none',
    }
    tooltip = preprocessCard.toolTip()
    assert 'Preview of exp/Position_1: outdated' in tooltip
    assert 'Last evaluation (older version): computed' in tooltip
    assert prepared == ['preprocess_image']


def test_changed_card_recomputes_itself_and_downstream(zstackWin, inputCalls):
    win = zstackWin
    imgCard = _addCard(win, 'input_image')
    first = _addCard(win, 'preprocess_image', x=250)
    second = _addCard(win, 'preprocess_image', x=500)
    _connect(win, imgCard, 0, first, 0)
    _connect(win, first, 0, second, 0)
    window = _preview(win, second)
    assert _statuses(win) == dict.fromkeys(
        (imgCard.card_id, first.card_id, second.card_id), 'computed'
    )
    assert window.imageItem.image.shape == (10, 10)

    # Closed: not previewed again at the change
    window.close()
    _setSigma(first, 1.0)
    # The new snapshot (taken when the dialog closed) changed them
    assert _marks(win) == {
        imgCard.card_id: 'cached', first.card_id: 'stale',
        second.card_id: 'stale'
    }
    assert 'outdated' in second.toolTip()
    _preview(win, second)
    assert _statuses(win) == {
        imgCard.card_id: 'cached', first.card_id: 'computed',
        second.card_id: 'computed',
    }
    assert set(_marks(win).values()) == {'cached'}
    assert len(inputCalls) == 1


@pytest.mark.slow
def test_fan_out_is_computed_once_and_measurements_show_the_frame_rows(
        win2D, inputCalls
    ):
    win = win2D
    segmCard = _addCard(win, 'input_segmentation')
    measCard = _addCard(win, 'set_measurements', x=250, ok=False)
    _clickOk(measCard.dialog)
    postCard = _addCard(win, 'postprocess_segmentation', x=500)
    _connect(win, segmCard, 0, measCard, 0)
    _connect(win, segmCard, 0, postCard, 0)
    _connect(win, measCard, 0, postCard, 1)

    window = _preview(win, postCard)
    # Frame 0, and frame 1 for the measurements (disappears_before_end),
    # read once for both readers
    assert inputCalls == [('input_segmentation', Region((0, 1)))]
    assert _statuses(win) == dict.fromkeys(
        (segmCard.card_id, measCard.card_id, postCard.card_id), 'computed'
    )
    assert not window.zScrollbar.isVisible()
    _preview(win, postCard, frame=1)
    expected = core_segmentation.post_process_segm(
        _segm()[1], **postCard.dialog.getContent()['kwargs']
    )
    assert expected.any()
    assert np.array_equal(window.imageItem.image, expected)

    # The measurements of frame 2 (already computed: cached)
    window = _preview(win, measCard)
    assert window.table.isVisible()
    assert not window.viewer.PlotItems[0].isVisible()
    # The frames scroll bar of the viewer under the table, at frame 2
    assert window.frameScrollbar.isVisible()
    assert window.frameScrollbar.value() == 1
    headers = [
        window.table.horizontalHeaderItem(col).text()
        for col in range(window.table.columnCount())
    ]
    cell_ids = [
        window.table.item(row, headers.index('Cell_ID')).text()
        for row in range(window.table.rowCount())
    ]
    assert cell_ids == ['1', '2']
    assert _status(window) == f'Cached: card {measCard.card_id}.'
    # Frame 1 needed frames 0 to 2 of the segmentation
    assert inputCalls[1:] == [('input_segmentation', Region((0, 1, 2)))]

    # An image after the table: the viewer gets its height back
    window = _preview(win, segmCard)
    assert not window.table.isVisible()
    assert window.viewer.PlotItems[0].isVisible()
    graphicLayout = window.viewer.graphicLayout
    assert graphicLayout.minimumHeight() == 0
    assert graphicLayout.maximumHeight() == QWIDGETSIZE_MAX
    layout = window.layout()
    assert layout.stretch(layout.indexOf(window.viewer)) == 1


def test_errors_show_in_the_window_and_on_the_card(zstackWin, monkeypatch):
    win = zstackWin
    # Problem of the workflow: input 1 not connected
    preprocCard = _addCard(win, 'preprocess_image')
    window = _preview(win, preprocCard)
    assert _status(window).startswith('Error: ')
    assert 'not connected' in _status(window)

    imgCard = _addCard(win, 'input_image', x=250)
    run = execution_inputs.InputImageRunner.run

    def brokenOnFrame2(self, card, inputs, position, context, region=Region.ALL):
        if region.frames == (1,):
            raise ValueError('broken reader')
        return run(self, card, inputs, position, context, region)

    monkeypatch.setattr(execution_inputs.InputImageRunner, 'run', brokenOnFrame2)
    window = _preview(win, imgCard)
    assert _marks(win)[imgCard.card_id] == 'cached'
    _preview(win, imgCard, frame=1)
    assert _status(window) == 'Error: broken reader'
    # The last evaluation failed: red, although frame 1 is cached
    assert _marks(win)[imgCard.card_id] == 'error'
    tooltip = imgCard.toolTip()
    assert 'Error: broken reader' in tooltip
    assert 'Cached output 1: frames 1, z-slices 1' in tooltip
    # Not a problem of the workflow: the traceback is in the log
    assert any('Traceback' in message for message in win.records.messages)

    # A stopped evaluation or run counts as failed too
    card_id = str(imgCard.card_id)
    info, signature = win.preview.nodeInfo[card_id]
    win.preview.nodeInfo[card_id] = (
        dataclasses.replace(info, status='aborted', error=None), signature
    )
    assert win.preview.cacheState(card_id, (0,))[0] == 'error'


@pytest.mark.slow
def test_closing_the_window_during_a_preview(zstackWin, monkeypatch):
    win = zstackWin
    card = _addCard(win, 'input_image')
    run = execution_inputs.InputImageRunner.run
    ran = []

    def slow(self, *args, **kwargs):
        # In the worker thread
        ran.append('started')
        time.sleep(0.3)
        ran.append('ended')
        return run(self, *args, **kwargs)

    monkeypatch.setattr(execution_inputs.InputImageRunner, 'run', slow)
    win.preview.showCard(card.card_id)
    deadline = time.monotonic() + 10
    while not ran:
        assert time.monotonic() < deadline
        QTest.qWait(5)
    win.unsaved_work = False
    assert win.close()
    # Closing waited for the card that was running
    assert ran == ['started', 'ended']
    assert win.preview._thread is None and not win.preview.window.isVisible()
    # The finished signal of the stopped worker is ignored
    QTest.qWait(20)
    assert win.preview.nodeInfo == {}


def test_a_superseded_result_is_not_shown(zstackWin, monkeypatch):
    """Frame 1 still computing when frame 3 is asked: frame 1 is never
    shown (under the slider at 3, as computed), only frame 3."""
    win = zstackWin
    card = _addCard(win, 'input_image')
    run = execution_inputs.InputImageRunner.run
    started, release = threading.Event(), threading.Event()

    def blocking(self, *args, **kwargs):
        # In the worker thread
        started.set()
        release.wait(10)
        return run(self, *args, **kwargs)

    monkeypatch.setattr(execution_inputs.InputImageRunner, 'run', blocking)
    shown = []
    showResult = workflow_preview.WorkflowPreviewWindow.showResult

    def recordShown(window, data, frame, z, status):
        shown.append(frame)
        showResult(window, data, frame, z, status)

    monkeypatch.setattr(
        workflow_preview.WorkflowPreviewWindow, 'showResult', recordShown
    )
    win.preview.showCard(card.card_id)
    assert started.wait(10)
    window = win.preview.window
    window.frameScrollbar.setValue(2)
    assert _status(window) == 'Computing...'
    release.set()
    _waitForPreview(win)
    assert shown == [2]
    assert np.array_equal(window.imageItem.image, _phase(SizeZ=2)[2, 0])


def test_io_actions_are_locked_while_preparing_cards(zstackWin, monkeypatch):
    """Models may ask questions in nested event loops while they are
    prepared: new data, workflow or run, or closing, would release the
    session under the preparation."""
    win = zstackWin
    card = _addCard(win, 'input_image')
    actions = (
        win.newAction, win.loadWorkflowAction, win.openImagesAction,
        win.runAction,
    )
    enabled = []
    prepare = execution_engine.PreviewSession.prepare

    def recordEnabled(session, card_ids):
        enabled.append([action.isEnabled() for action in actions])
        return prepare(session, card_ids)

    monkeypatch.setattr(execution_engine.PreviewSession, 'prepare', recordEnabled)
    _preview(win, card)
    assert enabled == [[False] * len(actions)]
    assert all(action.isEnabled() for action in actions)
    assert win._io_actions_lock_depth == 0


def test_undo_keeps_the_card_ids_of_the_preview(zstackWin):
    """Undo/redo restore the cards with their IDs: the preview window and
    the marks still refer to them."""
    win = zstackWin
    card = _addCard(win, 'input_image')
    window = _preview(win, card)
    _addCard(win, 'input_segmentation', x=250)
    win._onUndoTriggered()
    _waitForPreview(win)
    assert list(win.dropZone.cards) == [card.card_id]
    assert window.card_id == card.card_id
    assert _status(window) == f'Cached: card {card.card_id}.'
    assert _marks(win) == {card.card_id: 'cached'}
    win._onRedoTriggered()
    assert sorted(win.dropZone.cards) == [card.card_id, card.card_id + 1]
    newCard = _addCard(win, 'input_image', x=500)
    assert newCard.card_id == card.card_id + 2


@pytest.mark.slow
def test_run_workflow_fills_the_cache(zstackWin, inputCalls, tmp_path, monkeypatch):
    """Run workflow fills the cache of the preview Position; the Save card
    (no outputs) shows only an outdated run (gray) or a failed one
    (red)."""
    win = zstackWin
    imgCard = _addCard(win, 'input_image')
    preprocessCard = _addCard(win, 'preprocess_image', x=250)
    saveCard = _addCard(win, 'save_image', x=500)
    _connect(win, imgCard, 0, preprocessCard, 0)
    _connect(win, preprocessCard, 0, saveCard, 0)
    save_dir = str(tmp_path / 'workflow')
    win.loadedWorkflowPath = save_dir
    assert win.saveWorkflow(save_dir) is not None
    shown = _record(monkeypatch)
    win._startWorkflowRun(save_dir)
    _waitForRun(win)
    assert [title for title, _ in shown] == ['Workflow run completed']
    assert inputCalls == [('input_image', Region.ALL)]
    cards = (imgCard, preprocessCard, saveCard)
    assert _statuses(win) == dict.fromkeys(
        (card.card_id for card in cards), 'computed'
    )
    # The Save card has no outputs to cache: its run in the tool tip
    assert _marks(win) == {
        imgCard.card_id: 'cached', preprocessCard.card_id: 'cached',
        saveCard.card_id: None,
    }
    assert 'Cached output 1: all' in imgCard.toolTip()
    assert 'Last evaluation: computed' in saveCard.toolTip()

    window = _preview(win, imgCard, frame=None)
    assert np.array_equal(window.imageItem.image, _phase(SizeZ=2)[0, 0])
    assert _status(window) == f'Cached: card {imgCard.card_id}.'
    assert len(inputCalls) == 1

    window.close()
    _setSigma(preprocessCard, 1.0)
    assert _marks(win)[saveCard.card_id] == 'stale'

    def broken(self, card, inputs, position, context, region=Region.ALL):
        raise ValueError('disk full')

    monkeypatch.setattr(execution_saving.SaveImageRunner, 'run', broken)
    # Else the run asks to overwrite it
    os.remove(os.path.join(win.preview.imagesPath(), f'{BASENAME}workflow.tif'))
    assert win.saveWorkflow(save_dir) is not None
    win._startWorkflowRun(save_dir)
    _waitForRun(win)
    assert _statuses(win)[saveCard.card_id] == 'error'
    assert _marks(win)[saveCard.card_id] == 'error'
    assert 'Error: disk full' in saveCard.toolTip()


def test_card_menu_opens_the_preview_of_cards_with_outputs(
        zstackWin, monkeypatch
    ):
    win = zstackWin
    saveCard = _addCard(win, 'save_image')
    imgCard = _addCard(win, 'input_image', x=250)
    menus = []

    def exec_(menu, *args):
        actions = {action.text(): action for action in menu.actions()}
        menus.append({
            text: action.isEnabled() for text, action in actions.items()
            if text.startswith('Preview')
        })
        action = actions.get('Preview output...')
        return action if action is not None and action.isEnabled() else None

    monkeypatch.setattr(workflow_widgets.QMenu, 'exec_', exec_)
    saveCard._showContextMenu(None)
    data = win.data
    win.data = []
    imgCard._showContextMenu(None)
    assert menus == [{}, {'Preview output...': False}]
    assert win.preview.window is None

    win.data = data
    imgCard._showContextMenu(None)
    _waitForPreview(win)
    assert win.preview.window.isVisible()
    assert win.preview.window.card_id == imgCard.card_id


def test_card_preview_button_opens_the_preview(zstackWin):
    win = zstackWin
    saveCard = _addCard(win, 'save_image')
    imgCard = _addCard(win, 'input_image', x=250)
    # Only cards with outputs have it
    assert saveCard.previewButton.isHidden()
    assert not imgCard.previewButton.isHidden()
    assert imgCard.previewButton.isEnabled()

    data, win.data = win.data, []
    win._notifyDialogsNewImageLoaded()
    assert not imgCard.previewButton.isEnabled()
    win.data = data
    win._notifyDialogsNewImageLoaded()
    assert imgCard.previewButton.isEnabled()

    imgCard.previewButton.click()
    _waitForPreview(win)
    window = win.preview.window
    assert window.card_id == imgCard.card_id
    # The image viewer of `plot.imshow`, embedded in the preview
    assert window.viewer.isVisible() and window.viewer.parent() is window
    assert np.array_equal(window.imageItem.image, _phase(SizeZ=2)[0, 0])


def _menuPreview(monkeypatch, card):
    """Click "Preview output..." in the menu of `card` (must be enabled)."""
    def exec_(menu, *args):
        actions = {action.text(): action for action in menu.actions()}
        assert actions['Preview output...'].isEnabled()
        return actions['Preview output...']

    monkeypatch.setattr(workflow_widgets.QMenu, 'exec_', exec_)
    card._showContextMenu(None)


def _thumbnailColor(card, x, y):
    return QColor(card.thumbnail.pixmap().toImage().pixel(x, y)).getRgb()[:3]


@pytest.mark.slow
def test_preview_card_previews_the_output_connected_to_its_input(
        zstackWin, tmp_path, monkeypatch
    ):
    win = zstackWin
    previewCard = _addCard(win, 'preview', x=250)
    dialogThumbnail = previewCard.thumbnail.pixmap().toImage()
    # Its input is optional: no issue
    assert win.validateWorkflowGraph(log_errors=False) == (True, [])
    assert not previewCard.previewButton.isHidden()
    assert previewCard.previewButton.isEnabled()

    # Unconnected: the window says what to do
    previewCard.previewButton.click()
    _waitForPreview(win)
    window = win.preview.window
    assert window.isVisible() and not window.viewer.graphicLayout.isVisible()
    assert _status(window) == (
        f'Connect an output to the input of card {previewCard.card_id} '
        'to preview it.'
    )

    # An output read only by a Preview card is connected: no issue
    imgCard = _addCard(win, 'input_image')
    _connect(win, imgCard, 0, previewCard, 0)
    assert win.validateWorkflowGraph(log_errors=False) == (True, [])
    previewCard.previewButton.click()
    _waitForPreview(win)
    assert window.card_id == imgCard.card_id
    assert window.portCombo.currentIndex() == 0
    assert np.array_equal(window.imageItem.image, _phase(SizeZ=2)[0, 0])
    # The image shown (values = x, automatic levels), gray, as thumbnail
    # (10 x 10 pixels scaled to fit 220 x 110)
    assert previewCard.thumbnail.pixmap().size().width() == 110
    left = _thumbnailColor(previewCard, 2, 55)
    right = _thumbnailColor(previewCard, 107, 55)
    assert len(set(left)) == 1 and len(set(right)) == 1 and left[0] < right[0]
    # The Preview card itself is never evaluated
    # It shows the cache state of the output connected to its input
    assert _marks(win) == dict.fromkeys(
        (imgCard.card_id, previewCard.card_id), 'cached'
    )
    assert previewCard.toolTip().startswith(
        f'Shows output 1 of card {imgCard.card_id}.'
    )

    # Another output connected: the dialog again until it is previewed
    win.dropZone.removeCardConnections(previewCard.card_id, remove_outgoing=False)
    segmCard = _addCard(win, 'input_segmentation', x=500)
    _connect(win, segmCard, 0, previewCard, 0)
    assert previewCard.thumbnail.pixmap().toImage() == dialogThumbnail
    _menuPreview(monkeypatch, previewCard)
    _waitForPreview(win)
    assert window.card_id == segmCard.card_id
    # The labels in their colors: object 1 in pixels 1 to 5, background black
    lut = workflow_preview.labelsLut(_segm()[0])
    assert _thumbnailColor(previewCard, 2, 2) == (0, 0, 0)
    assert _thumbnailColor(previewCard, 38, 38) == tuple(lut[1][:3])

    # Saved and read like any card; runs skip it and the card only it reads
    save_dir = str(tmp_path / 'workflow')
    win.saveWorkflow(save_dir)
    workflow = execution_engine.Workflow(save_dir)
    assert workflow.cards[str(previewCard.card_id)].card_key == 'preview'
    assert workflow.runOrder == [str(imgCard.card_id)]


@pytest.mark.slow
def test_preview_card_follows_its_source(zstackWin):
    """The window opened on an unconnected Preview card shows the output
    connected meanwhile; the Preview card's own dialog keeps its
    thumbnail, a changed source puts the dialog back."""
    win = zstackWin
    previewCard = _addCard(win, 'preview', x=500)
    dialogThumbnail = previewCard.thumbnail.pixmap().toImage()
    previewCard.previewButton.click()
    _waitForPreview(win)
    window = win.preview.window
    assert not window.viewer.graphicLayout.isVisible()

    imgCard = _addCard(win, 'input_image')
    preprocessCard = _addCard(win, 'preprocess_image', x=250)
    _connect(win, imgCard, 0, preprocessCard, 0)
    _connect(win, preprocessCard, 0, previewCard, 0)
    _waitForPreview(win)
    assert window.card_id == preprocessCard.card_id
    assert window.viewer.graphicLayout.isVisible()
    shown = previewCard.thumbnail.pixmap().toImage()
    assert shown != dialogThumbnail

    # Cancel and OK of its dialog (content {}) keep the image
    previewCard._openDialog()
    previewCard.dialog.close()
    assert previewCard.thumbnail.pixmap().toImage() == shown
    previewCard._openDialog()
    _clickOk(previewCard.dialog)
    assert previewCard.thumbnail.pixmap().toImage() == shown

    # The source changed (window closed: not previewed again)
    window.close()
    _setSigma(preprocessCard, 1.0)
    assert _marks(win)[preprocessCard.card_id] == 'stale'
    # The dialog again (rendered then: a render now may differ in details,
    # e.g. the button states)
    assert previewCard.thumbnailSource is None
    assert previewCard.thumbnail.pixmap().toImage() != shown


@pytest.mark.slow
def test_marks_while_a_card_dialog_is_open(zstackWin):
    """Open card dialogs hold edits not confirmed yet: the snapshot waits
    for them, and meanwhile the marks of its results show as outdated.
    Cancelling a new card's first dialog removes the card and builds the
    snapshot that waited for it."""
    win = zstackWin
    imgCard = _addCard(win, 'input_image')
    preprocessCard = _addCard(win, 'preprocess_image', x=250)
    _connect(win, imgCard, 0, preprocessCard, 0)
    _preview(win, preprocessCard).close()
    assert _marks(win) == dict.fromkeys(
        (imgCard.card_id, preprocessCard.card_id), 'cached'
    )

    newCard = _addCard(win, 'input_image', x=500, ok=False)
    win.dropZone.removeCard(imgCard)
    QTest.qWait(0)
    assert win.preview._dirty
    assert _marks(win)[preprocessCard.card_id] == 'stale'
    assert 'close the open card dialogs' in _tooltipText(preprocessCard)

    # X of the new card's first dialog: Cancel
    newCard.dialog.close()
    QTest.qWait(0)
    assert newCard.card_id not in win.dropZone.cards
    assert not win.preview._dirty
    assert set(win.preview.signatures) == {str(preprocessCard.card_id)}
    # Its input card is gone: its result is of an older version
    assert _marks(win) == {preprocessCard.card_id: 'stale'}
    assert 'close the open card dialogs' not in _tooltipText(preprocessCard)


@pytest.mark.slow
def test_marks_follow_the_files_changed_on_disk(zstackWin, inputCalls):
    """Results are kept by the signatures of the files as they are at each
    preview and after each run: after an input file changed on disk (e.g.
    a run's Save card or the main GUI overwrote it) the marks show only
    the results of the file as it is now."""
    win = zstackWin
    card = _addCard(win, 'input_image')
    window = _preview(win, card)
    changed = np.squeeze(_phase(SizeZ=2)) + 100
    tifffile.imwrite(_phasePath(win), changed, photometric='minisblack')
    _preview(win, card, frame=2)
    assert np.array_equal(window.imageItem.image, changed[2, 0])
    assert len(inputCalls) == 2
    signature = win.preview.signatures[str(card.card_id)]
    assert win.preview.cache.regions(signature) == {0: [Region((2,), (0,))]}
    assert _marks(win) == {card.card_id: 'cached'}
    assert 'Cached output 1: frames 3, z-slices 1' in card.toolTip()

    window.close()
    tifffile.imwrite(_phasePath(win), changed + 1, photometric='minisblack')
    win.preview.runFinished(types.SimpleNamespace(nodeInfo={}))
    # Nothing cached of the file as it is now
    assert _marks(win) == {card.card_id: 'stale'}


@pytest.mark.slow
def test_preview_position_can_be_switched(
        buildWin, tmp_path, answeredPreInit, inputCalls
    ):
    """The Position chosen in the preview window: the marks and tool tips
    follow it at once (the cache keeps only its results), its image is
    computed; after a Position that fails to load, the others are
    previewed again."""
    expPath = _expPath(tmp_path, SizeZ=1)
    phase = np.squeeze(_phase(SizeZ=1))
    for name in ('Position_2', 'Position_3'):
        shutil.copytree(
            os.path.join(expPath, 'Position_1'), os.path.join(expPath, name)
        )
    imagePath = os.path.join(
        expPath, '{}', 'Images', f'{BASENAME}phase.tif'
    )
    tifffile.imwrite(
        imagePath.format('Position_2'), phase + 100, photometric='minisblack'
    )
    with open(imagePath.format('Position_3'), 'wb') as file:
        file.write(b'not a tif')
    win = _window(
        buildWin, expPath, positions=('Position_1', 'Position_2', 'Position_3')
    )
    card = _addCard(win, 'input_image')
    window = _preview(win, card)
    assert np.array_equal(window.imageItem.image, phase[0])

    window.positionCombo.setCurrentIndex(1)
    assert _marks(win) == {card.card_id: 'none'}
    assert 'Preview of exp/Position_2: nothing cached' in card.toolTip()
    _waitForPreview(win)
    assert np.array_equal(window.imageItem.image, phase[0] + 100)
    assert _marks(win) == {card.card_id: 'cached'}
    assert 'Preview of exp/Position_2: cached' in card.toolTip()
    assert len(inputCalls) == 2

    window.positionCombo.setCurrentIndex(0)
    _waitForPreview(win)
    assert np.array_equal(window.imageItem.image, phase[0])
    assert len(inputCalls) == 3

    window.positionCombo.setCurrentIndex(2)
    _waitForPreview(win)
    assert _status(window).startswith('Error: ')
    window.positionCombo.setCurrentIndex(0)
    _waitForPreview(win)
    # It failed before the cache was changed
    assert _status(window) == f'Cached: card {card.card_id}.'
    assert np.array_equal(window.imageItem.image, phase[0])
    assert _marks(win) == {card.card_id: 'cached'}


def test_moving_a_card_keeps_the_snapshot(zstackWin, monkeypatch):
    """Card positions change no signature: a move is an undo step but
    does not rebuild the snapshot, which loads the preview Position
    (`loadData`; without metadata.csv the whole image)."""
    win = zstackWin
    card = _addCard(win, 'input_image')
    QTest.qWait(0)
    used = []
    monkeypatch.setattr(win.preview, '_usePosition', used.append)
    undoSteps = len(win._undo_stack)
    left, noButton = Qt.LeftButton, Qt.NoButton
    card.mousePressEvent(
        _mouseEvent(QEvent.MouseButtonPress, left, left, (100, 100))
    )
    card.mouseMoveEvent(
        _mouseEvent(QEvent.MouseMove, noButton, left, (130, 140))
    )
    card.mouseReleaseEvent(
        _mouseEvent(QEvent.MouseButtonRelease, left, noButton, (130, 140))
    )
    QTest.qWait(0)
    assert len(win._undo_stack) == undoSteps + 1
    assert used == [] and not win.preview._dirty
