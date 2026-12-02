"""Undo/redo of the measurements viewer (ViewerUndoGuiElements). Library:
measurements_viewer/undo_history.py. Spec: measurements_viewer/__init__.py.
"""
from contextlib import contextmanager
from qtpy.QtCore import QTimer
from qtpy.QtGui import QIcon
from qtpy.QtWidgets import QAction
from .. import undo_history as viewer_undo_history
from ..annotation_data import VISITED_COLUMN


class ViewerUndoGuiElements:
    """Undo/redo (Edit menu, Ctrl+Z / Ctrl+Y) of the edits of the tables:
    the edit methods record their changes as steps with `recordUndoStep`;
    the history (`undoHistory`) keeps them per position.
    """

    def initUndoAttributes(self):
        self.undoHistory = viewer_undo_history.UndoHistory()
        # True while a step records (nested edits are part of it)
        self._undoRecording = False
        # Step of the last edit until the event loop runs the deferred phase
        # re-evaluation it scheduled (`mergeIntoUndoStep`)
        self._undoMergeStep = None
        self.undoAction = QAction(QIcon(':undo.svg'), 'Undo', self)
        self.undoAction.setShortcut('Ctrl+Z')
        self.redoAction = QAction(QIcon(':redo.svg'), 'Redo', self)
        self.redoAction.setShortcut('Ctrl+Y')
        self.undoAction.triggered.connect(self.undoEdit)
        self.redoAction.triggered.connect(self.redoEdit)
        self.updateUndoActions()

    def undoTable(self, posData):
        """The table of `posData` edited by the viewer."""
        if self.data and posData is self.posData():
            return self.acdc_df
        return getattr(posData, 'acdc_df', None)

    def undoColumns(self, table):
        """Columns of `table` that the viewer edits and that a step may need
        to restore: time points, custom annotations, visited cells, phases
        and measurement step outputs. Other columns are never copied."""
        columns = {
            self.timepointColumn(identifier)
            for identifier in self.timepointIdentifiers
        }
        columns.update(self.customAnnotNames())
        columns.update(self.measurementStepOutputs(self.configurationSteps()))
        columns.add(VISITED_COLUMN)
        columns.update(
            col for col in table.columns
            # `phase_translator.output_columns`
            if col == 'phase' or str(col).startswith('phase_')
        )
        return columns

    def _undoSnapshots(self, positions):
        snapshots = []
        for posData in positions:
            table = self.undoTable(posData)
            if table is not None:
                snapshots.append((
                    posData, viewer_undo_history.TableSnapshot(
                        table, self.undoColumns(table)
                    )
                ))
        return snapshots

    def _undoTableChanges(self, snapshots):
        tables = []
        for posData, snapshot in snapshots:
            table = self.undoTable(posData)
            if table is None:
                continue
            changes = viewer_undo_history.table_changes(snapshot, table)
            if changes:
                tables.append((posData, changes))
        return tables

    @contextmanager
    def recordUndoStep(self, text, positions=None):
        """Record the changes the block makes to the tables of `positions`
        (default the displayed position) as one undo step named `text`
        (e.g. 'add time point "Bud" at frame n. 3 of Cell ID 5'). Nothing is
        recorded when `text` is None or inside another recording (the
        changes belong to the outer step). A phase re-evaluation that the
        block scheduled (automatic phases) is added to the step when it
        runs (`mergeIntoUndoStep`)."""
        if text is None or self._undoRecording or not self.data:
            yield
            return
        if positions is None:
            positions = [self.posData()]
        snapshots = self._undoSnapshots(positions)
        self._undoRecording = True
        try:
            yield
        finally:
            self._undoRecording = False
        step = viewer_undo_history.UndoStep(
            text, self._undoTableChanges(snapshots)
        )
        if step.isEmpty():
            return
        self.undoHistory.push(step)
        self.updateUndoActions()
        if self._phaseAutoApplyScheduled or self._phaseClearScheduled:
            self._undoMergeStep = step
            # Queued after the scheduled phase evaluation
            QTimer.singleShot(0, self.endUndoStepMerge)

    def endUndoStepMerge(self):
        self._undoMergeStep = None

    @contextmanager
    def mergeIntoUndoStep(self):
        """Add the changes of the block (the deferred phase re-evaluation
        scheduled by an edit) to the step of that edit, if it is still the
        newest; otherwise they are not recorded (e.g. automatic phases of a
        newly viewed cell)."""
        step = self._undoMergeStep
        steps = self.undoHistory.undoSteps
        if (step is None or self._undoRecording or not self.data
                or not steps or steps[-1] is not step):
            yield
            return
        snapshots = self._undoSnapshots([self.posData()])
        self._undoRecording = True
        try:
            yield
        finally:
            self._undoRecording = False
        for posData, changes in self._undoTableChanges(snapshots):
            for i, (pos, recorded) in enumerate(step.tables):
                if pos is posData:
                    step.tables[i] = (pos, recorded + changes)
                    break
            else:
                step.tables.append((posData, changes))

    def updateUndoActions(self):
        """Enable the undo/redo actions and name their step for the
        displayed position."""
        posData = self.posData() if self.data else None
        for action, step, verb in (
                (self.undoAction, self.undoHistory.latestUndo(posData), 'Undo'),
                (self.redoAction, self.undoHistory.latestRedo(posData), 'Redo'),
            ):
            action.setEnabled(step is not None)
            text = verb if step is None else f'{verb} {step.text}'
            action.setText(text.replace('&', '&&'))

    def clearUndoHistory(self, posData=None):
        """Forget the steps of all positions, or of `posData` (its table was
        reloaded)."""
        self.undoHistory.clear(posData)
        self._undoMergeStep = None
        self.updateUndoActions()

    def applyUndoStep(self, step):
        """Restore the state before `step` and return the step that restores
        the current state again."""
        tables = []
        for posData, changes in step.tables:
            table = self.undoTable(posData)
            if table is None:
                continue
            tables.append(
                (posData, viewer_undo_history.apply_changes(table, changes))
            )
        return viewer_undo_history.UndoStep(step.text, tables)

    def undoEdit(self, checked=False):
        return self._undoRedo(redo=False)

    def redoEdit(self, checked=False):
        return self._undoRedo(redo=True)

    def _undoRedo(self, redo):
        # Qt5 emits `triggered` also for a disabled action
        if not self.data:
            return False
        verb = 'Redo' if redo else 'Undo'
        history = self.undoHistory
        posData = self.posData()
        step = (
            history.latestRedo(posData) if redo
            else history.latestUndo(posData)
        )
        if step is None:
            self.statusBar().showMessage(
                f'Nothing to {verb.lower()} on this position.', 5000
            )
            return False
        (history.redoSteps if redo else history.undoSteps).remove(step)
        self._undoMergeStep = None
        inverse = self.applyUndoStep(step)
        if redo:
            history.push(inverse, redo=True)
        else:
            history.redoSteps.append(inverse)
        self.logger.info(f'{verb}: {step.text}')
        self.statusBar().showMessage(f'{verb}: {step.text}.', 5000)
        if any(kind != 'cells' for _, changes in step.tables
               for kind, *_ in changes):
            self.updateColumnsList()
        self.plotMeasurements()
        self.doCustomAnnotation(0)
        self.updateUndoActions()
        return True
