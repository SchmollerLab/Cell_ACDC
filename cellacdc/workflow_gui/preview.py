"""Previews of the card outputs of the workflow GUI (spec: package
docstring, "Previews"): `WorkflowPreview` keeps a snapshot of the window's
workflow, the preview session and the result cache of the preview
Position, evaluates the previews in a worker thread and shows each card's
node info on the card; `WorkflowPreviewWindow` shows a frame and z-slice
of a card's output (or the rows of a frame of a measurements table)."""
import os
import tempfile
import traceback

import numpy as np
from qtpy.QtCore import QObject, Qt, QThread
from qtpy.QtWidgets import (
    QComboBox, QDialog, QFormLayout, QLabel, QTableWidget, QTableWidgetItem,
    QVBoxLayout,
)

from cellacdc import _palettes, colors, plot, qutils
from cellacdc.shared.widgets import imshow_window as widgets_imshow_window
from cellacdc.shared.widgets import numeric_inputs as widgets_numeric_inputs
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


def nodeInfoTooltip(info, stale, images_path):
    """Tool tip of a card with its `NodeInfo` on the preview Position;
    `stale`: the card or a card upstream changed since."""
    status = f'{info.status} (outdated: the workflow changed)' if stale else info.status
    lines = [
        f'Preview of {_positionName(images_path)}: {status}',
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
    return qutils.wrap_tooltip('\n'.join(lines))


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
    (`execution.engine.Workflow`, then the folder is removed). It is
    rebuilt after each workflow change (`workflowChanged`) only while no
    card dialog is open (open dialogs hold edits not confirmed yet: the
    snapshot is rebuilt when the last one closes, `dialogHidden`) and no
    evaluation runs, and only when needed: while the preview window is
    open or the cards show node infos. A snapshot that cannot be built
    (e.g. a `WorkflowError` such as a cycle) is the preview's error.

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
        # evaluated: (frame, z)
        self._pending = self._running = None
        # Preparing cards or evaluating (`_startNext` waits)
        self._busy = False
        self._aborted = False
        self._thread = self._worker = None

    def imagesPath(self):
        """Images folder of the preview Position (None without data)."""
        if self._imagesPath is not None:
            return self._imagesPath
        return self.gui.data[0] if self.gui.data else None

    def setImagesPath(self, images_path):
        """Preview the Position `images_path`: the cache keeps only its
        results from its next request on."""
        self._imagesPath = images_path
        self.nodeInfo = {}
        self._updateCardMarks()

    def showCard(self, card_id):
        """Open the preview window on the output of the card `card_id`."""
        if self.window is None:
            self.window = WorkflowPreviewWindow(self, self.gui)
        self.window.showCard(card_id)

    def workflowChanged(self):
        """A change of the window's workflow: rebuild the snapshot when
        possible (`_refresh`)."""
        self._dirty = True
        self._refresh()

    def dialogHidden(self):
        """A card dialog closed: the snapshot can be rebuilt if it was
        waiting for it."""
        self._refresh()

    def _dialogOpen(self):
        return any(
            proxy.widget().dialog.isVisible()
            for proxy in self.gui.dropZone.cards.values()
        )

    def _refresh(self):
        """Rebuild an outdated snapshot if needed and possible, show the
        card marks and preview again."""
        if not self._dirty or self._busy or self._dialogOpen():
            return
        window_open = self.window is not None and self.window.isVisible()
        if not (window_open or self.nodeInfo):
            return
        self._rebuild()
        self._updateCardMarks()
        if window_open:
            self.window.requestCurrent()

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

    def _logError(self, err):
        if not isinstance(err, workflow_execution_engine.WorkflowError):
            self.gui.logger.info(''.join(traceback.format_exception(err)))

    def request(self, card_id, port, frame, z):
        """Preview frame `frame` and z-slice `z` of output `port` of the
        card `card_id` (str) in the window (replaces the pending
        request)."""
        self._pending = (card_id, port, frame, z)
        self._startNext()

    def _startNext(self):
        if self._busy or self._pending is None:
            return
        if self._dirty and not self._dialogOpen():
            self._rebuild()
            self._updateCardMarks()
        elif (
                self.workflow is not None
                and self._position.images_path != self.imagesPath()
            ):
            self._usePosition(self.workflow)
            self._updateCardMarks()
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
                    None if meta.SizeZ is None else (min(z, meta.SizeZ - 1),)
                )
                self.window.setSizes(meta.SizeT, meta.SizeZ)
                plan = self.session.plan(
                    self._position, card_id, port, Region((frame,), z_slices)
                )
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
        self._busy = False
        if self.session is not None:
            self.session.release()
            self.session = None
        self.cache.clear()
        self.workflow, self.signatures, self._position = None, {}, None
        self.nodeInfo, self._imagesPath, self._dirty = {}, None, True
        if self.window is not None:
            self.window.close()
        self._updateCardMarks()

    def runStarting(self):
        """Stop the previews for Run workflow; return its `caches`: this
        cache for the preview Position."""
        self.stop()
        images_path = self.imagesPath()
        return {} if images_path is None else {images_path: self.cache}

    def runFinished(self, execution):
        """Show the node infos of the run (`execution`) on the preview
        Position and preview again (the run filled the cache)."""
        if self._dirty and not self._busy and not self._dialogOpen():
            self._rebuild()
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
        self._updateCardMarks()
        return new_infos

    def _updateCardMarks(self):
        """Show the node info of the preview Position on each card: a
        mark ('done', 'error', 'stale') and the tool tip."""
        for card_id, proxy in self.gui.dropZone.cards.items():
            card = proxy.widget()
            if card.thumbnailSource is not None:
                source_id, signature = card.thumbnailSource
                if self.signatures.get(source_id) != signature:
                    # Preview card: its image is not the source's output
                    # anymore
                    card.updatePreview()
            entry = self.nodeInfo.get(str(card_id))
            if entry is None:
                card.setNodeInfo(None, '')
                continue
            info, signature = entry
            stale = signature != self.signatures.get(str(card_id))
            if stale:
                mark = 'stale'
            elif info.status in ('error', 'aborted'):
                mark = 'error'
            else:
                mark = 'done'
            card.setNodeInfo(
                mark, nodeInfoTooltip(info, stale, self.imagesPath())
            )


class WorkflowPreviewWindow(QDialog):
    """Preview of a card's output (tool window of the workflow window,
    opened from a card's eye button or menu, "Preview output..."):
    Position, output (if the card has several), frame and z-slice (hidden
    for a single one), the image (gray, automatic levels) or the labels
    (colored by ID) in the image viewer of `plot.imshow` (`ImShow`: pixel
    values on hover, colormap menu), or the rows of the frame of a
    measurements table, and a status line (cards computed and cached,
    errors). The frame and z-slice come from the selectors, never the
    viewer's scroll bars: only the one shown is computed. The Preview
    cards connected to the output shown get the image shown as their
    thumbnail.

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
        self.frameSlider = widgets_numeric_inputs.sliderWithSpinBox(self)
        self.frameSlider.valueChanged.connect(self.requestCurrent)
        self.zSlider = widgets_numeric_inputs.sliderWithSpinBox(self)
        self.zSlider.valueChanged.connect(self.requestCurrent)
        # {widget: its label} of the rows that are hidden when not needed
        self._rowLabels = {}
        for text, widget in (
                ('Output:', self.portCombo), ('Frame:', self.frameSlider),
                ('z-slice:', self.zSlider)
            ):
            self._rowLabels[widget] = QLabel(text, self)
            form.addRow(self._rowLabels[widget], widget)
        layout.addLayout(form)

        # Embedded (never its `show`, which makes it a window); a 2D image
        # gets no scroll bars
        self.viewer = widgets_imshow_window.ImShow(parent=self)
        self.viewer.setWindowFlags(Qt.Widget)
        self.viewer.setupMainLayout()
        self.viewer.setupStatusBar()
        self.viewer.setupGraphicLayout(
            np.zeros((1, 1)), color_scheme=_palettes.get_color_scheme()
        )
        self.imageItem = self.viewer.ImageItems[0]
        self._shownShape = None
        layout.addWidget(self.viewer, 1)
        self.table = QTableWidget(self)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        layout.addWidget(self.table, 1)
        self.table.hide()

        self.statusLabel = QLabel(self)
        self.statusLabel.setWordWrap(True)
        self.statusLabel.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.statusLabel)
        for slider in (self.frameSlider, self.zSlider):
            slider.setRange(1, 1, including_spinbox=True)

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
        self._setRowVisible(self.portCombo, len(card.output_types) > 1)

    def _positionChanged(self, index):
        self.preview.setImagesPath(self.positionCombo.itemData(index))
        self.requestCurrent()

    def requestCurrent(self, *args):
        """Ask the preview of the card, output, frame and z-slice shown (a
        Preview card: of the output connected to its input, once there
        is one)."""
        zone = self.preview.gui.dropZone
        if self.card_id not in zone.cards:
            self.showError('The card was removed from the workflow.')
            return
        if zone.cards[self.card_id].widget().functions.previews_input:
            source = next(
                (start for start, end in zone.lines
                 if end == (self.card_id, 0)), None
            )
            if source is None:
                self.viewer.setVisible(False)
                self.table.hide()
                self.statusLabel.setText(
                    f'Connect an output to the input of card {self.card_id} '
                    'to preview it.'
                )
                return
            # Never a Preview card (no outputs)
            self._setCard(*source)
        self.statusLabel.setText('Computing...')
        self.preview.request(
            str(self.card_id), self.portCombo.currentIndex(),
            self.frameSlider.value() - 1, self.zSlider.value() - 1
        )

    def setSizes(self, SizeT, SizeZ):
        """Ranges of the frame and z-slice selectors (z hidden for a single
        z-slice, None: unknown)."""
        for slider, size in ((self.frameSlider, SizeT), (self.zSlider, SizeZ)):
            if size is None:
                continue
            slider.blockSignals(True)
            slider.setRange(1, size, including_spinbox=True)
            if slider.value() > size:
                slider.setValue(size)
            slider.blockSignals(False)
        self._setRowVisible(self.zSlider, SizeZ not in (None, 1))

    def _setRowVisible(self, widget, visible):
        widget.setVisible(visible)
        self._rowLabels[widget].setVisible(visible)

    def showResult(self, data, frame, z, status):
        """Show frame `frame`, z-slice `z` (the last one if `data` has
        fewer) of `data` (`WorkflowData`) and `status`."""
        self.setSizes(data.SizeT, data.SizeZ)
        if data.kind == 'metrics':
            table = data.data.reset_index()
            self._showTable(table[table['frame_i'] == frame])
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
            # Fitted to a new size only: the zoom stays across frames
            if image.shape != self._shownShape:
                self._shownShape = image.shape
                self.viewer.autoRange()
            self.table.hide()
            self.viewer.setVisible(True)
            self._showOnPreviewCards()
        self.statusLabel.setText(status)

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
        self.viewer.setVisible(False)
        self.table.show()

    def showError(self, text):
        self.statusLabel.setText(f'Error: {text}')
