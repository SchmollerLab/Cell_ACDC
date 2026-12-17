"""Previews of the card outputs of the workflow GUI (spec: package
docstring, "Previews"): `WorkflowPreview` keeps a snapshot of the window's
workflow, the preview session and the result cache of the preview
Position, evaluates the previews in a worker thread and shows each card's
cache state on the card; `WorkflowPreviewWindow` shows a frame and z-slice
of a card's output (or the rows of a frame of a measurements table) in the
image viewer of `plot.imshow` (`ImShow`), whose scroll bars ask them."""
import os
import tempfile
import traceback

import numpy as np
from qtpy.QtCore import QObject, Qt, QThread, QTimer
from qtpy.QtWidgets import (
    QWIDGETSIZE_MAX, QComboBox, QDialog, QFormLayout, QLabel, QTableWidget,
    QTableWidgetItem, QVBoxLayout,
)

from cellacdc import _palettes, colors, plot, qutils
from cellacdc.shared.widgets import imshow_window as widgets_imshow_window
from . import cards as workflow_cards
from . import workers as workflow_workers
from .execution import cache as workflow_execution_cache
from .execution import data as workflow_execution_data
from .execution import engine as workflow_execution_engine

Region = workflow_execution_data.Region


def _positionName(images_path):
    """'<experiment folder>/<Position folder>' of an Images folder."""
    position_path = os.path.dirname(images_path)
    return '/'.join((
        os.path.basename(os.path.dirname(position_path)),
        os.path.basename(position_path),
    ))


def _indicesText(indices):
    """Indices (0-based, None: all) as shown in the GUI (1-based)."""
    if indices is None:
        return 'all'
    return ', '.join(str(index + 1) for index in indices)


def _cardsText(infos):
    return ', '.join(f'card {info.card_id}' for info in infos)


def statusText(infos):
    """Status line of an evaluation: the cards computed (with their time)
    and those taken from the cache (`NodeInfo`s)."""
    computed = [info for info in infos if info.status == 'computed']
    cached = [info for info in infos if info.status == 'cached']
    parts = []
    if computed:
        seconds = sum(info.duration for info in computed)
        parts.append(f'Computed {_cardsText(computed)} in {seconds:.2f} s.')
    if cached:
        parts.append(f'Cached: {_cardsText(cached)}.')
    return ' '.join(parts)


def regionText(region):
    """A `Region` as shown in the GUI (1-based): 'all', 'frames 1, 3',
    'frames 1, z-slices 2', ..."""
    if region == Region.ALL:
        return 'all'
    text = f'frames {_indicesText(region.frames)}'
    if region.z_slices is not None:
        text += f', z-slices {_indicesText(region.z_slices)}'
    return text


def nodeInfoLines(info, stale):
    """Tool tip lines of the last evaluation (`NodeInfo`) of a card;
    `stale`: of an older version of the card or of a card upstream."""
    version = ' (older version)' if stale else ''
    lines = [
        f'Last evaluation{version}: {info.status}',
        f'Asked frames: {_indicesText(info.region.frames)}, '
        f'z-slices: {_indicesText(info.region.z_slices)}',
    ]
    for port, (kind, shape, dtype, _region) in info.outputs.items():
        details = kind if dtype is None else f'{kind} {dtype}'
        lines.append(f'Output {port + 1}: {details}, shape {shape}')
    if info.status == 'computed':
        lines.append(f'Time: {info.duration:.2f} s')
    if info.error is not None:
        lines.append(f'Error: {info.error}')
    return lines


# Tool tip texts of the cache marks (`WorkflowPreview.cacheState`)
_CACHE_STATE_TEXTS = {
    'none': 'nothing cached',
    'cached': 'cached',
    'stale': 'outdated (the card or a card upstream changed)',
    'error': 'error',
}


def previewSource(zone, card_id):
    """(card ID, output port) connected to the input of the Preview card
    `card_id` on the canvas `zone`, None if none is."""
    return next(
        (start for start, end in zone.lines if end == (card_id, 0)), None
    )


def labelsLut(lab):
    """Lookup table of the colors of the labels of `lab` (tab20 by ID,
    background black), for levels (0, len(lut))."""
    palette = colors.plt_colormap_to_pg_lut('tab20', ncolors=20)
    lut = palette[np.arange(int(lab.max()) + 1) % len(palette)]
    lut[0] = (0, 0, 0, 255)
    return lut


class WorkflowPreview(QObject):
    """The previews of the workflow window (`WorkflowGui.preview`).

    The snapshot is the window's workflow written into a temporary folder
    (`WorkflowGui.writeWorkflowFolder`) and read back
    (`execution.engine.Workflow`, then the folder is removed) with the
    signatures of its cards on the preview Position (no evaluation, no
    model preparation). It is rebuilt after each workflow change
    (`workflowChanged`, also new data, not card moves; once the event
    that changed it is handled) while data is loaded, no card
    dialog is open (open dialogs hold edits not confirmed yet: the
    snapshot is rebuilt when the last one closes, `dialogHidden`, or a
    new card's first dialog is cancelled) and no
    evaluation runs. A snapshot that cannot be built (e.g. a
    `WorkflowError` such as a cycle, or a Position that fails to load) is
    the preview's error, built again at the next change or request.

    Each card shows its cache state on the preview Position
    (`updateCardMarks`, `cacheState`), from the moment it is added, by
    the signatures of the files as they are: those of each evaluation
    (`Plan.signatures`) and computed again after runs (a Save card may
    overwrite a file that an input card reads).

    One `PreviewSession` and one `ResultCache` serve the preview Position
    (selected in the preview window, default the first loaded one): the
    cache keeps only its results (`PreviewSession.update`). Each request
    prepares the cards to compute on the GUI thread (models may ask
    questions) and evaluates in a worker thread; the latest request wins
    (requests made meanwhile replace the pending one).

    Attributes:
        cache (execution.cache.ResultCache): Results of the preview
            Position, also filled by Run workflow (`runStarting`).
        workflow (execution.engine.Workflow): The snapshot, None if it
            could not be built (`error`).
        signatures (dict): {card_id (str): signature} of the snapshot on
            the preview Position.
        nodeInfo (dict): {card_id (str): (NodeInfo, signature of the card
            when it was evaluated)} of the preview Position.
        window (WorkflowPreviewWindow): The preview window, once opened.
    """
    def __init__(self, workflowGui):
        super().__init__(workflowGui)
        self.gui = workflowGui
        self.cache = workflow_execution_cache.ResultCache()
        self.session = None
        self.workflow = None
        self.error = None
        self.signatures = {}
        self.nodeInfo = {}
        self.window = None
        # The Position of the snapshot (prepared by its cards)
        self._position = None
        # Preview Position selected in the window (None: the first one)
        self._imagesPath = None
        # The snapshot is older than the workflow
        self._dirty = True
        # Latest request not started: (card_id, port, frame, z); request
        # evaluated: (frame, z) (z None: all, the MAX projection)
        self._pending = self._running = None
        # Preparing cards or evaluating (`_startNext` waits)
        self._busy = False
        self._aborted = False
        self._thread = self._worker = None
        # `_refresh` once the current event is handled: the changes made
        # together (e.g. an OK and its dialog closing) rebuild once
        self._refreshTimer = QTimer(self)
        self._refreshTimer.setSingleShot(True)
        self._refreshTimer.timeout.connect(self._refresh)

    def imagesPath(self):
        """Images folder of the preview Position (None without data)."""
        if self._imagesPath is not None:
            return self._imagesPath
        return self.gui.data[0] if self.gui.data else None

    def setImagesPath(self, images_path):
        """Preview the Position `images_path`: the cache keeps only its
        results from now on (from its next request while evaluating)."""
        self._imagesPath = images_path
        self.nodeInfo = {}
        if self.workflow is not None and not self._busy:
            self._usePosition(self.workflow)
        else:
            # Known when the snapshot is used on the Position
            self.signatures = {}
        self.updateCardMarks()

    def showCard(self, card_id):
        """Open the preview window on the output of the card `card_id`."""
        if self.window is None:
            self.window = WorkflowPreviewWindow(self, self.gui)
        self.window.showCard(card_id)

    def workflowChanged(self):
        """A change of the window's workflow (also new data): rebuild the
        snapshot when possible (`_refresh`)."""
        self._dirty = True
        self._refreshTimer.start()

    def dialogHidden(self):
        """A card dialog closed: the snapshot can be rebuilt if it was
        waiting for it."""
        self._refreshTimer.start()

    def _dialogOpen(self):
        return any(
            proxy.widget().dialog.isVisible()
            for proxy in self.gui.dropZone.cards.values()
        )

    def _canRebuild(self):
        """The snapshot is outdated and can be rebuilt now."""
        return (
            self._dirty and not self._busy and self.imagesPath() is not None
            and not self._dialogOpen()
        )

    def _refresh(self):
        """Rebuild an outdated snapshot if possible (then preview again if
        the window is open) and show the card marks."""
        if self._canRebuild():
            self._rebuild()
            if self.window is not None and self.window.isVisible():
                self.window.requestCurrent()
        self.updateCardMarks()

    def _rebuild(self):
        """New snapshot of the workflow (no dialog open), on the preview
        Position (`_usePosition`)."""
        self._dirty = False
        try:
            with tempfile.TemporaryDirectory() as folder:
                self.gui.writeWorkflowFolder(folder)
                workflow = workflow_execution_engine.Workflow(folder)
        except Exception as err:
            # E.g. a cycle (WorkflowError) or a dialog that cannot save
            # its content
            self._snapshotFailed(err)
            return
        self._usePosition(workflow)

    def _usePosition(self, workflow):
        """Use the snapshot `workflow` on the preview Position: the session
        releases the models of the changed cards, the cache keeps only the
        results of this Position."""
        try:
            position = workflow_execution_data.Position(self.imagesPath())
            if self.session is None:
                context = self.gui.runContext(
                    lambda: self._aborted, logger_func=self.gui.logger.debug
                )
                self.session = workflow_execution_engine.PreviewSession(
                    workflow, self.cache, context
                )
            self.session.update(workflow, positions=[position])
            signatures = workflow.signatures(position)
        except Exception as err:
            # E.g. sizes of the input cards that disagree (WorkflowError)
            self._snapshotFailed(err)
            return
        self.workflow, self._position, self.error = workflow, position, None
        self.signatures = signatures

    def _snapshotFailed(self, err):
        self._logError(err)
        self.workflow, self.signatures, self._position = None, {}, None
        self.error = str(err)
        # Built again at the next change or request (e.g. on another
        # Position)
        self._dirty = True

    def _logError(self, err):
        if not isinstance(err, workflow_execution_engine.WorkflowError):
            self.gui.logger.info(''.join(traceback.format_exception(err)))

    def request(self, card_id, port, frame, z):
        """Preview frame `frame` and z-slice `z` (None: the MAX projection
        of all z-slices of the frame) of output `port` of the card
        `card_id` (str) in the window (replaces the pending request)."""
        self._pending = (card_id, port, frame, z)
        self._startNext()

    def _startNext(self):
        if self._busy or self._pending is None:
            return
        if self._canRebuild():
            self._rebuild()
            self.updateCardMarks()
        elif (
                self.workflow is not None
                and self._position.images_path != self.imagesPath()
            ):
            self._usePosition(self.workflow)
            self.updateCardMarks()
        card_id, port, frame, z = self._pending
        self._pending = None
        if self.workflow is None:
            # Never built: a card dialog was open at each change
            self.window.showError(
                self.error or 'Close the open card dialogs to preview.'
            )
            return

        self._busy = True
        try:
            # Models may ask questions in nested event loops: no new data,
            # workflow, run or closing the window meanwhile
            with self.gui._lockIoActions():
                meta = self.session.execution.outputMetas(
                    self._position, card_id
                )[port]
                frame = min(frame, meta.SizeT - 1)
                # Unknown number of z-slices: all of them (sizes of the
                # result)
                z_slices = (
                    None if meta.SizeZ is None or z is None
                    else (min(z, meta.SizeZ - 1),)
                )
                self.window.setSizes(meta.SizeT, meta.SizeZ)
                plan = self.session.plan(
                    self._position, card_id, port, Region((frame,), z_slices)
                )
                # Of the files as they are now: the keys of the results
                self.signatures = plan.signatures
                if not self.session.prepare(self.session.cardsToPrepare(plan)):
                    raise workflow_execution_engine.WorkflowAborted(
                        'Preview cancelled.'
                    )
        except Exception as err:
            self._busy = False
            self._logError(err)
            self.window.showError(str(err))
            self._startNext()
            return

        self._aborted = False
        self._running = (frame, z)
        # Only the NodeInfos of this evaluation (`_finished`)
        self.session.execution.nodeInfo.clear()
        self._thread = QThread()
        # As Run workflow (`WorkflowGui._startWorkflowRun`): OpenBLAS needs
        # more than the 512 KiB of macOS
        self._thread.setStackSize(16 * 1024 * 1024)
        self._worker = workflow_workers.WorkflowPreviewWorker(
            self.session, self._position, plan
        )
        self._worker.moveToThread(self._thread)
        self._worker.sigFinished.connect(self._finished)
        self._thread.started.connect(self._worker.run)
        self._thread.start()

    def _finished(self, worker):
        if worker is not self._worker:
            return  # Stopped (`stop`)
        self._endThread()
        new_infos = self._recordNodeInfo(self.session.execution.nodeInfo)
        error = worker.error
        if error is not None:
            self._logError(error)
        # Else superseded: the window keeps 'Computing...' of the new request
        if self._pending is None:
            if error is not None:
                self.window.showError(str(error))
            else:
                frame, z = self._running
                self.window.showResult(
                    worker.result, frame, z, statusText(new_infos)
                )
        self._refresh()
        self._startNext()

    def _endThread(self):
        # The worker emitted its last signal: the thread ends now
        self._thread.quit()
        self._thread.wait()
        self._thread = self._worker = None
        self._busy = False

    def stop(self):
        """Stop the evaluation running (after its current card) and
        forget the pending request."""
        self._pending = None
        if self._thread is None:
            return
        self._aborted = True
        self._endThread()

    def reset(self):
        """Stop, release the models of the previews, empty the cache and
        close the preview window (new data, new or loaded workflow,
        closing the workflow window)."""
        self.stop()
        self._refreshTimer.stop()
        self._busy = False
        if self.session is not None:
            self.session.release()
            self.session = None
        self.cache.clear()
        self.workflow, self.signatures, self._position = None, {}, None
        self.nodeInfo, self._imagesPath, self._dirty = {}, None, True
        if self.window is not None:
            self.window.close()
        self.updateCardMarks()

    def runStarting(self):
        """Stop the previews for Run workflow; return its `caches`: this
        cache for the preview Position."""
        self.stop()
        # No rebuild while the run fills the cache: `runFinished` rebuilds
        self._refreshTimer.stop()
        images_path = self.imagesPath()
        return {} if images_path is None else {images_path: self.cache}

    def runFinished(self, execution):
        """Show the node infos of the run (`execution`) on the preview
        Position and preview again (the run filled the cache)."""
        if self._canRebuild():
            self._rebuild()
        elif self.workflow is not None:
            # The signatures of the files as they are: a Save card may have
            # overwritten a file that an input card reads
            self._usePosition(self.workflow)
        self._recordNodeInfo(execution.nodeInfo)
        if self.window is not None and self.window.isVisible():
            self.window.requestCurrent()

    def _recordNodeInfo(self, infos):
        """Record the `NodeInfo`s of the preview Position of `infos`
        ({(images_path, card_id): NodeInfo} of an evaluation) with the
        cards' signatures of the snapshot; return them."""
        new_infos = []
        for (images_path, card_id), info in infos.items():
            if images_path == self.imagesPath():
                self.nodeInfo[card_id] = (info, self.signatures.get(card_id))
                new_infos.append(info)
        self.updateCardMarks()
        return new_infos

    def cacheState(self, card_id, ports, outdated=False):
        """(mark, tool tip) of the cache state of the outputs `ports` of
        the card `card_id` (str) on the preview Position: 'error' (the last
        evaluation of its current version failed), 'cached' (the cache
        holds results of its current version, listed in the tool tip),
        'stale' (only an older version of the card or of a card upstream
        was evaluated) or 'none' (nothing computed). The tool tip adds the
        last evaluation (`NodeInfo`). `outdated`: the snapshot is older
        than the workflow (it waits for the open card dialogs), so
        'cached' and 'error' show as 'stale'."""
        images_path = self.imagesPath()
        if images_path is None:
            return 'none', 'Preview: not computed (no images loaded)'
        signature = self.signatures.get(card_id)
        held = {} if signature is None else self.cache.regions(signature)
        held = {port: held[port] for port in sorted(held) if port in ports}
        info, info_signature = self.nodeInfo.get(card_id, (None, None))
        current = (
            info is not None and signature is not None
            and info_signature == signature
        )
        if current and info.status in ('error', 'aborted'):
            mark = 'error'
        elif held:
            mark = 'cached'
        elif info is not None and not current:
            mark = 'stale'
        else:
            mark = 'none'
        if outdated and mark in ('cached', 'error'):
            mark = 'stale'
        lines = [
            f'Preview of {_positionName(images_path)}: '
            f'{_CACHE_STATE_TEXTS[mark]}'
        ]
        if outdated:
            lines.append(
                'The workflow changed: close the open card dialogs to '
                'update the marks.'
            )
        for port, regions in held.items():
            lines.append(
                f'Cached output {port + 1}: '
                + '; '.join(regionText(region) for region in regions)
            )
        if info is not None:
            lines.extend(nodeInfoLines(info, stale=not current))
        return mark, qutils.wrap_tooltip('\n'.join(lines))

    def updateCardMarks(self):
        """Show the cache state of each card on the preview Position
        (`cacheState`): cards without outputs only an error or an outdated
        evaluation, Preview cards the state of the output connected to
        their input; while the snapshot waits for the open card dialogs,
        the marks of its results as outdated."""
        zone = self.gui.dropZone
        outdated = self._dirty and self._dialogOpen()
        for card_id, proxy in zone.cards.items():
            card = proxy.widget()
            if card.thumbnailSource is not None:
                source_id, signature = card.thumbnailSource
                if self.signatures.get(source_id) != signature:
                    # Preview card: its image is not the source's output
                    # anymore
                    card.updatePreview()
            if not card.functions.previews_input:
                mark, tooltip = self.cacheState(
                    str(card_id), card.output_types, outdated
                )
                if not card.output_types and mark == 'none':
                    # Nothing to cache: only its last evaluation (runs)
                    mark = None
                    if str(card_id) not in self.nodeInfo:
                        tooltip = ''
                card.setNodeInfo(mark, tooltip)
                continue
            source = previewSource(zone, card_id)
            if source is None:
                card.setNodeInfo(None, '')
                continue
            source_id, port = source
            mark, tooltip = self.cacheState(str(source_id), (port,), outdated)
            card.setNodeInfo(
                mark, f'Shows output {port + 1} of card {source_id}.\n{tooltip}'
            )


class WorkflowPreviewWindow(QDialog):
    """Preview of a card's output (tool window of the workflow window,
    opened from a card's eye button or menu, "Preview output..."):
    Position and output (if the card has several), and the image viewer
    of `plot.imshow` (`ImShow`, embedded): the image (gray, automatic
    levels) or the labels (colored by ID) with pixel values on hover, or
    the rows of the frame of a measurements table, its scroll bars of the
    frames and z-slices (hidden for a single one; MAX: the projection of
    the z-slices of the frame) and its status bar (cards computed and
    cached, errors). The scroll bars only ask the image
    (`ImShow.imageProvider`): the frame and z-slice shown are computed
    by `WorkflowPreview`, in its worker thread. The Preview cards
    connected to the output shown get the image shown as their
    thumbnail.

    The measurements are a `QTableWidget`: the only table of a DataFrame
    in the repository (`DataFrameModel` of `gui/mixins/dialogs.py`)
    belongs to the main GUI's part.

    Args:
        preview (WorkflowPreview): The window's previews.
        parent (WorkflowGui): The workflow window.
    """
    def __init__(self, preview, parent):
        super().__init__(parent)
        self.preview = preview
        self.card_id = None
        self.resize(500, 550)

        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.positionCombo = QComboBox(self)
        self.positionCombo.currentIndexChanged.connect(self._positionChanged)
        form.addRow('Position:', self.positionCombo)
        self.portCombo = QComboBox(self)
        self.portCombo.currentIndexChanged.connect(self.requestCurrent)
        self.portLabel = QLabel('Output:', self)
        form.addRow(self.portLabel, self.portCombo)
        layout.addLayout(form)

        self.table = QTableWidget(self)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        layout.addWidget(self.table, 1)
        self.table.hide()

        # Embedded (never its `show`, which makes it a window). A (T, Z)
        # shape only: one scroll bar per axis, the images are asked
        self.viewer = widgets_imshow_window.ImShow(parent=self, infer_rgb=False)
        self.viewer.setWindowFlags(Qt.Widget)
        self.viewer.setupMainLayout()
        self.viewer.setupStatusBar()
        self.viewer.setupGraphicLayout(
            np.zeros((1, 1, 1, 1)), color_scheme=_palettes.get_color_scheme(),
            scrollbar_labels=('Frame n.', 'z-slice n.')
        )
        # No figure title: its row would take space
        self.viewer.titleLabel.hide()
        self.imageItem = self.viewer.ImageItems[0]
        self.frameScrollbar, self.zScrollbar = self.imageItem.ScrollBars
        for scrollbar in self.imageItem.ScrollBars:
            # Shown from 1 (the start value counts from the minimum)
            scrollbar.setMinimum(0)
            scrollbar.setStartValue(1)
        # The projection of the frames would compute every frame
        self.frameScrollbar.maxProjCheckbox.hide()
        self.viewer.imageProvider = self.requestCurrent
        self._shownShape = None
        layout.addWidget(self.viewer, 1)
        self.setSizes(1, 1)

    def showCard(self, card_id):
        """Show the output of the card `card_id` (canvas ID; of a Preview
        card, the output connected to its input, `requestCurrent`)."""
        self._setCard(card_id)
        self.show()
        self.raise_()
        self.activateWindow()
        self.requestCurrent()

    def _setCard(self, card_id, port=0):
        """Show output `port` of the card `card_id` from now on."""
        self.card_id = card_id
        card = self.preview.gui.dropZone.cards[card_id].widget()
        self.setWindowTitle(f'Preview output of card {card_id} ({card.title})')
        self.positionCombo.blockSignals(True)
        self.positionCombo.clear()
        for images_path in self.preview.gui.data:
            self.positionCombo.addItem(_positionName(images_path), images_path)
        self.positionCombo.setCurrentIndex(
            self.preview.gui.data.index(self.preview.imagesPath())
        )
        self.positionCombo.blockSignals(False)
        self.portCombo.blockSignals(True)
        self.portCombo.clear()
        self.portCombo.addItems([f'Output {i + 1}' for i in card.output_types])
        self.portCombo.setCurrentIndex(port)
        self.portCombo.blockSignals(False)
        several = len(card.output_types) > 1
        self.portCombo.setVisible(several)
        self.portLabel.setVisible(several)

    def _positionChanged(self, index):
        self.preview.setImagesPath(self.positionCombo.itemData(index))
        self.requestCurrent()

    def requestCurrent(self, *args):
        """Ask the preview of the card, output, frame and z-slice shown (a
        Preview card: of the output connected to its input, once there
        is one); also `ImShow.imageProvider` of the viewer."""
        zone = self.preview.gui.dropZone
        if self.card_id not in zone.cards:
            self.showError('The card was removed from the workflow.')
            return
        if zone.cards[self.card_id].widget().functions.previews_input:
            source = previewSource(zone, self.card_id)
            if source is None:
                self._setMode(None)
                self.showStatus(
                    f'Connect an output to the input of card {self.card_id} '
                    'to preview it.'
                )
                return
            # Never a Preview card (no outputs)
            self._setCard(*source)
        frame, z = self.viewer.scrollbarIndices(self.imageItem)
        self.showStatus('Computing...')
        self.preview.request(
            str(self.card_id), self.portCombo.currentIndex(), frame, z
        )

    def setSizes(self, SizeT, SizeZ):
        """Ranges of the frames and z-slices scroll bars (hidden for a
        single one; None: unknown, the z-slices hidden until known)."""
        for scrollbar, size in (
                (self.frameScrollbar, SizeT), (self.zScrollbar, SizeZ)
            ):
            if size is not None:
                # Clamping the value asks nothing (the caller asks)
                scrollbar.blockSignals(True)
                scrollbar.setMaximum(size - 1)
                scrollbar.blockSignals(False)
            scrollbar.graphicsProxyWidget().setVisible(
                size is not None and size > 1
            )

    def _setMode(self, mode):
        """Show the image ('image'), the measurements table ('table', with
        the frames scroll bar under it) or only the status bar (None)."""
        graphicLayout = self.viewer.graphicLayout
        self.table.setVisible(mode == 'table')
        self.viewer.PlotItems[0].setVisible(mode == 'image')
        if mode == 'table':
            # Only as high as the frames scroll bar
            _, top, _, bottom = graphicLayout.ci.layout.getContentsMargins()
            graphicLayout.setFixedHeight(int(
                self.frameScrollbar.graphicsProxyWidget().preferredHeight()
                + top + bottom + 2 * graphicLayout.frameWidth()
            ))
        else:
            graphicLayout.setMinimumHeight(0)
            graphicLayout.setMaximumHeight(QWIDGETSIZE_MAX)
        graphicLayout.setVisible(
            mode == 'image'
            or (mode == 'table' and self.frameScrollbar.maximum() > 0)
        )
        self.layout().setStretchFactor(self.viewer, 0 if mode == 'table' else 1)

    def showResult(self, data, frame, z, status):
        """Show frame `frame`, z-slice `z` (the last one if `data` has
        fewer; None: the MAX projection) of `data` (`WorkflowData`) and
        `status`."""
        self.setSizes(data.SizeT, data.SizeZ)
        if data.kind == 'metrics':
            table = data.data.reset_index()
            self._showTable(table[table['frame_i'] == frame])
        else:
            if z is None:
                image = data.subset(Region((frame,))).data[0].max(axis=0)
            else:
                z = min(z, data.SizeZ - 1)
                image = data.subset(Region((frame,), (z,))).data[0, 0]
            if data.kind == 'segm':
                self.viewer.showImages(
                    image, luts=[labelsLut(image)], autoLevels=False
                )
            else:
                self.viewer.showImages(
                    image, luts=[plot.matplotlib_cmap_to_lut('gray')]
                )
            self._setMode('image')
            # Fitted to a new size only: the zoom stays across frames
            if image.shape != self._shownShape:
                self._shownShape = image.shape
                self.viewer.autoRange()
            self._showOnPreviewCards()
        self.showStatus(status)

    def _showOnPreviewCards(self):
        """Show the image shown as the thumbnail of the Preview cards
        connected to the output shown."""
        zone = self.preview.gui.dropZone
        shown = (self.card_id, self.portCombo.currentIndex())
        pixmap = workflow_cards.thumbnail(self.imageItem.getPixmap())
        source = (str(self.card_id), self.preview.signatures[str(self.card_id)])
        for start, (card_id, _) in zone.lines:
            card = zone.cardById(card_id)
            if start == shown and card.functions.previews_input:
                card.thumbnail.setPixmap(pixmap)
                card.thumbnailSource = source

    def _showTable(self, table):
        self.table.clear()
        self.table.setRowCount(len(table))
        self.table.setColumnCount(len(table.columns))
        self.table.setHorizontalHeaderLabels([str(col) for col in table.columns])
        for row, values in enumerate(table.itertuples(index=False)):
            for col, value in enumerate(values):
                self.table.setItem(row, col, QTableWidgetItem(str(value)))
        self._setMode('table')

    def showStatus(self, text):
        """Show `text` in the viewer's status bar (the whole text in its
        tool tip: long errors do not fit)."""
        self.viewer.statusbar.showMessage(text)
        self.viewer.statusbar.setToolTip(qutils.wrap_tooltip(text))

    def showError(self, text):
        self.showStatus(f'Error: {text}')
