"""Undo/redo of the measurements viewer (ViewerUndoGuiElements). Library:
measurements_viewer/undo_history.py. Spec: measurements_viewer/__init__.py.
"""
import copy
from contextlib import contextmanager
from qtpy.QtCore import QTimer
from qtpy.QtGui import QIcon
from qtpy.QtWidgets import QAction
from .. import undo_history as viewer_undo_history
from ..annotation_data import VISITED_COLUMN

# Configuration restored by global steps, besides the time point identifiers
# and custom annotations (whose toolbars are rebuilt)
UNDO_CONFIGURATION_ATTRIBUTES = (
    'phaseTranslatorRules', 'phaseColors', 'autoApplyPhases',
    'measurementProcessingSteps', 'combinedMeasurementSteps',
    'measurementStepsLastFrames', 'measurementsColors',
    '_defaultSignalColorIndices', 'conditionalFormatting', 'timeCourseYAxes',
)


class ViewerUndoGuiElements:
    """Undo/redo (Edit menu, Ctrl+Z / Ctrl+Y) of the edits of the tables:
    the edit methods record their changes as steps with `recordUndoStep`;
    the history (`undoHistory`) keeps them per position. Configuration
    changes (`runUndoStep`) are global steps: they also restore the
    configuration (`restoreUndoConfiguration`).
    """

    def initUndoAttributes(self):
        self.undoHistory = viewer_undo_history.UndoHistory()
        # True while a step records (nested edits are part of it)
        self._undoRecording = False
        # Step of the last edit until the event loop runs the deferred phase
        # re-evaluation it scheduled (`mergeIntoUndoStep`)
        self._undoMergeStep = None
        # Bumped when the history is cleared: a step recorded meanwhile
        # (e.g. while its dialog was open) refers to replaced tables
        self._undoGeneration = 0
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
    def recordUndoStep(self, text, positions=None, configuration=False):
        """Record the changes the block makes to the tables of `positions`
        (default the displayed position, all with `configuration`) as one
        undo step named `text` (e.g. 'add time point "Bud" at frame n. 3 of
        Cell ID 5'). With `configuration`, a change of the configuration
        (`undoConfigurationState`) makes it a global step. Nothing is
        recorded when `text` is None or inside another recording (the
        changes belong to the outer step). A phase re-evaluation that the
        block scheduled (automatic phases) is added to the step when it
        runs (`mergeIntoUndoStep`)."""
        if text is None or self._undoRecording or not self.data:
            yield
            return
        if positions is None:
            positions = self.data if configuration else [self.posData()]
        config = self.undoConfigurationState() if configuration else None
        snapshots = self._undoSnapshots(positions)
        generation = self._undoGeneration
        self._undoRecording = True
        try:
            yield
        finally:
            self._undoRecording = False
        if generation != self._undoGeneration:
            return
        if config is not None and config == self.undoConfigurationState():
            config = None
        step = viewer_undo_history.UndoStep(
            text, self._undoTableChanges(snapshots), config
        )
        if step.isEmpty():
            return
        self.undoHistory.push(step)
        self.updateUndoActions()
        if self._phaseAutoApplyScheduled or self._phaseClearScheduled:
            self._undoMergeStep = step
            # Queued after the scheduled phase evaluation
            QTimer.singleShot(0, self.endUndoStepMerge)

    def runUndoStep(self, text, func, *args, **kwargs):
        """Run `func` (a user action that may change the configuration, e.g.
        adding a time point identifier) as one undo step `text` of all
        loaded positions.

        shortcut: the step records from the start of `func`, so edits made
        while its non-modal dialog is open belong to it (and undo/redo wait
        for the dialog); record from the dialog's OK if that confuses users.
        """
        with self.recordUndoStep(text, configuration=True):
            return func(*args, **kwargs)

    def undoConfigurationState(self):
        """Copy of the configuration restored by global steps: time point
        identifiers (with their uid), custom annotations, phase rules,
        measurement steps and the plot settings of columns."""
        return copy.deepcopy({
            'timepointIdentifiers': self.timepointIdentifiers,
            'customAnnotations': self.customAnnotConfiguration(),
            **{
                name: getattr(self, name)
                for name in UNDO_CONFIGURATION_ATTRIBUTES
            },
        })

    def restoreUndoConfiguration(self, state):
        """Restore the configuration `state` (`undoConfigurationState`).
        The toolbars are rebuilt as when a configuration loads, but the
        tables are kept (the rebuild's changes to them are reverted) and so
        is the session's tracking of predicted and manually edited cells;
        re-added identifiers and annotations keep the values of visited
        cells (`seedVisited...`).

        shortcut: plot settings of columns (colors, conditional formatting,
        y axes) changed after the step are restored with it too; restore
        only the step's columns if users miss them."""
        current = self.undoConfigurationState()
        identifiersChanged = (
            state['timepointIdentifiers'] != current['timepointIdentifiers']
        )
        annotationsChanged = (
            state['customAnnotations'] != current['customAnnotations']
        )
        uids = {identifier.uid for identifier in self.timepointIdentifiers}
        names = set(self.customAnnotNames())
        snapshots = self._undoSnapshots(self.data)
        predictions = [
            (tracking, copy.deepcopy(dict(tracking))) for tracking in (
                self.timepointAutoPredictions, self.customAnnotAutoPredictions
            )
        ]
        edits = [
            (posData, attr, copy.deepcopy(getattr(posData, attr, None)))
            for posData in self.data
            for attr in ('timepointsEdited', 'customAnnotEdited')
        ]
        # No predictions while rebuilding (an inner
        # `deferPredictorPredictions` sees this one): the tracking is
        # restored below
        deferPredictions = getattr(self, '_deferPredictorPredictions', False)
        self._deferPredictorPredictions = True
        try:
            with self.bulkSettingCustomAnnotations():
                if annotationsChanged:
                    # As `_loadConfiguration`: the identifiers' shortcuts are
                    # checked against the registered annotations
                    self.setUncheckedAllCustomAnnotButtons()
                    self.reinitCustomAnnot()
                if identifiersChanged:
                    self.setTimepointIdentifiers(
                        copy.deepcopy(state['timepointIdentifiers'])
                    )
                if annotationsChanged:
                    self.setCustomAnnotations(state['customAnnotations'])
        finally:
            self._deferPredictorPredictions = deferPredictions
        for posData, changes in self._undoTableChanges(snapshots):
            viewer_undo_history.apply_changes(self.undoTable(posData), changes)
        for name in UNDO_CONFIGURATION_ATTRIBUTES:
            setattr(self, name, copy.deepcopy(state[name]))
        for tracking, saved in predictions:
            tracking.clear()
            tracking.update(saved)
        for posData, attr, saved in edits:
            if saved is not None:
                setattr(posData, attr, saved)
        added = [
            identifier.uid for identifier in self.timepointIdentifiers
            if identifier.uid not in uids
        ]
        if added:
            self.seedVisitedTimepointPredictions(added)
        added = [name for name in self.customAnnotNames() if name not in names]
        if added:
            self.seedVisitedCustomAnnotPredictions(added)
        self.updateTimepointLines()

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
        self._undoGeneration += 1
        self.undoHistory.clear(posData)
        self._undoMergeStep = None
        self.updateUndoActions()

    def applyUndoStep(self, step):
        """Restore the state before `step` and return the step that restores
        the current state again."""
        config = None
        if step.config is not None:
            config = self.undoConfigurationState()
            self.restoreUndoConfiguration(step.config)
        tables = []
        for posData, changes in step.tables:
            table = self.undoTable(posData)
            if table is None:
                continue
            tables.append(
                (posData, viewer_undo_history.apply_changes(table, changes))
            )
        return viewer_undo_history.UndoStep(step.text, tables, config)

    def undoEdit(self, checked=False):
        return self._undoRedo(redo=False)

    def redoEdit(self, checked=False):
        return self._undoRedo(redo=True)

    def _undoRedo(self, redo):
        # Qt5 emits `triggered` also for a disabled action
        if not self.data:
            return False
        verb = 'Redo' if redo else 'Undo'
        if self._undoRecording:
            self.statusBar().showMessage(
                f'{verb} is not available while a dialog of the viewer is '
                'open.', 5000
            )
            return False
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
        if step.isGlobal and self.measurementProcessingThread is not None:
            self.statusBar().showMessage(
                f'Wait for measurement processing to finish to {verb.lower()} '
                f'"{step.text}".', 8000
            )
            return False
        steps = history.redoSteps if redo else history.undoSteps
        later = steps[steps.index(step) + 1:]
        if step.isGlobal and later:
            # Steps of other positions recorded with its configuration
            # (undo: after it, redo: before it) go first
            positions = sorted({
                getattr(pos, 'pos_foldername', 'position')
                for laterStep in later for pos, _ in laterStep.tables
            })
            self.statusBar().showMessage(
                f'{verb} the edits of {", ".join(positions)} first.', 8000
            )
            return False
        steps.remove(step)
        self._undoMergeStep = None
        self._undoRecording = True
        try:
            inverse = self.applyUndoStep(step)
        finally:
            self._undoRecording = False
        if redo:
            history.push(inverse, redo=True)
        else:
            history.redoSteps.append(inverse)
        self.logger.info(f'{verb}: {step.text}')
        self.statusBar().showMessage(f'{verb}: {step.text}.', 5000)
        if step.isGlobal or any(
                kind != 'cells' for _, changes in step.tables
                for kind, *_ in changes):
            self.updateColumnsList()
        self.plotMeasurements()
        self.doCustomAnnotation(0)
        self.updateUndoActions()
        return True
