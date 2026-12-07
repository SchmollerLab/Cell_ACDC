from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pyqtgraph as pg
import pytest
from qtpy.QtWidgets import QApplication

from cellacdc.measurements_viewer import undo_history
from cellacdc.measurements_viewer.main_window import undo as viewer_undo
from cellacdc.measurements_viewer.main_window.window import MeasurementsViewerWin
from cellacdc.shared.widgets import message_box as widgets_message_box
from cellacdc.timepoint_predictors import TimepointIdentifier, TIMEPOINT_PREFIX

pytestmark = pytest.mark.viewer


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def make_table():
    return pd.DataFrame({
        'frame_i': [0, 1, 2, 3] * 2,
        'Cell_ID': [1] * 4 + [2] * 4,
        'area': [10., 20., 15., 30., 5., 6., 7., 4.],
        'Flag': [0] * 8,
    }).set_index(['frame_i', 'Cell_ID'])


@pytest.fixture
def viewer(app, monkeypatch):
    monkeypatch.setattr(MeasurementsViewerWin, 'loadConfiguration', Mock())
    window = MeasurementsViewerWin()
    labels = np.zeros((4, 30, 30), dtype=np.uint16)
    labels[:, 2:5, 3:7] = 1
    labels[:, 15:19, 20:25] = 2
    window.data = [
        SimpleNamespace(
            SizeT=4, SizeZ=1, frame_i=0, segm_data=labels, chNames=['GFP'],
            pos_path=rf'C:\experiment\Position_{i+1}', acdc_df=make_table()
        )
        for i in range(2)
    ]
    window.isSegm3D = False
    window.acdc_df = window.data[0].acdc_df
    monkeypatch.setattr(window, 'updateImages', Mock())
    monkeypatch.setattr(window, 'setViewRangeToObjBbox', Mock())
    monkeypatch.setattr(window, 'measurementProcessingWarning', Mock())
    window.centralWidget().setEnabled(True)
    window.initFramesNavigation()
    window.initIDsNavigation(ID=1)
    window.updateColumnsList()
    window.plotMeasurements()
    yield window
    window.reinitCustomAnnot()
    window.deleteLater()
    app.processEvents()


def add_identifier(viewer, name='Bud', equation='area > 16'):
    identifier = TimepointIdentifier(
        name, (0, 0, 255), '',
        {'type': 'equation', 'equation': equation, 'mode': 'first_true'}
    )
    viewer.addTimepointIdentifierItem(identifier)
    return identifier


def show_position(viewer, pos_i):
    viewer.pos_i = pos_i
    viewer.acdc_df = viewer.data[pos_i].acdc_df
    viewer.updateUndoActions()


def test_table_changes_round_trip():
    original = make_table()
    original['timepoint_Bud'] = False
    original['phase'] = ['G1', 'S', '', 'G1'] * 2
    original['Old'] = 1.5
    table = original.copy()
    snapshot = undo_history.TableSnapshot(
        table, ['timepoint_Bud', 'phase', 'Flag', 'Old', 'Missing']
    )
    table.loc[(1, 1), 'timepoint_Bud'] = True
    table.loc[(2, 2), 'phase'] = 'G2'
    table['Flag'] = table['Flag'].astype(float)
    table.drop(columns='Old', inplace=True)
    table['New'] = 3
    edited = table.copy()

    changes = undo_history.table_changes(snapshot, table)
    kinds = {col: kind for kind, col, *_ in changes}
    assert kinds == {
        'timepoint_Bud': 'cells', 'phase': 'cells', 'Flag': 'column',
        'Old': 'column', 'New': 'drop'
    }
    # Only the changed cells are stored
    cells = {col: data for kind, col, data, _ in changes if kind == 'cells'}
    assert list(cells['timepoint_Bud'].index) == [(1, 1)]

    redo = undo_history.apply_changes(table, changes)
    pd.testing.assert_frame_equal(table, original)
    undo = undo_history.apply_changes(table, redo)
    pd.testing.assert_frame_equal(table, edited)
    undo_history.apply_changes(table, undo)
    pd.testing.assert_frame_equal(table, original)


def test_undo_keeps_later_edits_of_other_cells():
    table = make_table()
    snapshot = undo_history.TableSnapshot(table, ['Flag'])
    table.loc[(0, 1), 'Flag'] = 1
    changes = undo_history.table_changes(snapshot, table)
    # Not recorded (e.g. an automatic prediction of another cell)
    table.loc[(0, 2), 'Flag'] = 1
    undo_history.apply_changes(table, changes)
    assert table.loc[(0, 1), 'Flag'] == 0
    assert table.loc[(0, 2), 'Flag'] == 1


def test_merged_changes_of_the_same_cells_undo_and_redo_in_order():
    table = make_table()
    snapshot = undo_history.TableSnapshot(table, ['Flag'])
    table.loc[[(0, 1), (1, 1)], 'Flag'] = 1
    first = undo_history.table_changes(snapshot, table)
    snapshot = undo_history.TableSnapshot(table, ['Flag'])
    table.loc[[(1, 1), (2, 1)], 'Flag'] = 2
    second = undo_history.table_changes(snapshot, table)
    edited = table.copy()

    redo = undo_history.apply_changes(table, first + second)
    pd.testing.assert_frame_equal(table, make_table())
    undo = undo_history.apply_changes(table, redo)
    pd.testing.assert_frame_equal(table, edited)
    undo_history.apply_changes(table, undo)
    pd.testing.assert_frame_equal(table, make_table())


def test_history_is_per_position_and_bounded():
    first, second = object(), object()
    history = undo_history.UndoHistory(max_steps=2)

    def step(text, *positions):
        return undo_history.UndoStep(
            text, [(pos, [('drop', 'x', None, None)]) for pos in positions]
        )

    for text in ('a1', 'a2', 'a3'):
        history.push(step(text, first))
    history.push(step('b1', second))
    assert [s.text for s in history.undoSteps] == ['a2', 'a3', 'b1']
    assert history.latestUndo(first).text == 'a3'
    assert history.latestUndo(second).text == 'b1'

    history.redoSteps = [step('ra', first), step('rb', second)]
    history.push(step('a4', first))
    # Redo steps of other positions survive a new edit
    assert [s.text for s in history.redoSteps] == ['rb']
    global_step = undo_history.UndoStep('config', config={})
    history.push(global_step)
    assert history.redoSteps == []
    assert history.latestUndo(second) is global_step

    history.clear(second)
    assert [s.text for s in history.undoSteps] == ['a3', 'a4']


def test_undo_redo_time_point_edits(viewer):
    assert isinstance(viewer, viewer_undo.ViewerUndoGuiElements)
    identifier = add_identifier(viewer)
    uid = identifier.uid
    assert not viewer.undoAction.isEnabled()

    assert viewer.addTimepoint(uid, 2)
    assert viewer.cellTimepoints(uid, 1) == [2]
    assert viewer.undoAction.isEnabled()
    assert viewer.undoAction.text() == (
        'Undo add time point "Bud" at frame n. 3 of Cell ID 1'
    )

    viewer.undoAction.trigger()
    assert viewer.cellTimepoints(uid, 1) == []
    assert viewer.redoAction.text().startswith('Redo add time point')
    viewer.redoAction.trigger()
    assert viewer.cellTimepoints(uid, 1) == [2]

    viewer.removeTimepoint(uid, 1, 2)
    assert viewer.cellTimepoints(uid, 1) == []
    # A new edit drops the redo steps of the position
    assert not viewer.redoAction.isEnabled()
    viewer.undoEdit()
    assert viewer.cellTimepoints(uid, 1) == [2]

    viewer.addTimepoint(uid, 0, ID=2)
    viewer.clearTimepoints(uid)
    assert viewer.timepointCellIDs(uid) == set()
    viewer.undoEdit()
    assert viewer.cellTimepoints(uid, 1) == [2]
    assert viewer.cellTimepoints(uid, 2) == [0]
    viewer.undoEdit()
    viewer.undoEdit()
    viewer.undoEdit()
    assert viewer.timepointCellIDs(uid) == set()
    assert not viewer.undoAction.isEnabled()
    # Nothing left to undo
    assert not viewer.undoEdit()


def test_moving_a_time_point_line_is_one_step(viewer):
    uid = add_identifier(viewer).uid
    viewer.addTimepoint(uid, 1)
    line = viewer.timepointLines[0]
    line.setValue(4)
    viewer.timepointLineMoved(line)
    assert viewer.cellTimepoints(uid, 1) == [3]
    viewer.undoEdit()
    assert viewer.cellTimepoints(uid, 1) == [1]


def test_undo_redo_custom_annotations_and_reevaluation(viewer):
    viewer.setCustomAnnotations([{
        'name': 'Flag', 'symbol': "'o' circle",
        'symbolColor': [255, 0, 0, 255], 'shortcut': '',
        'predictor': {'type': 'equation', 'equation': 'area > 8'},
        'autoApply': False,
    }])
    button = next(iter(viewer.customAnnotDict))
    viewer.toggleCustomAnnotation(button, 2)
    assert viewer.acdc_df.xs(2, level='Cell_ID')['Flag'].eq(1).all()
    assert viewer.undoAction.text() == 'Undo annotate "Flag" of Cell ID 2'

    # One step for the whole run, "Overwrite" the manual edit of Cell 2
    viewer.askOverwriteManualTimepoints = Mock(return_value='overwrite')
    assert viewer.reevaluateAllCellsCustomAnnot(button)
    assert viewer.acdc_df['Flag'].tolist() == [1] * 4 + [0] * 4
    viewer.undoEdit()
    assert viewer.acdc_df['Flag'].tolist() == [0] * 4 + [1] * 4
    viewer.undoEdit()
    assert viewer.acdc_df['Flag'].eq(0).all()

    viewer.redoEdit()
    viewer.clearCustomAnnotations(button)
    assert viewer.acdc_df['Flag'].eq(0).all()
    viewer.undoEdit()
    assert viewer.acdc_df.xs(2, level='Cell_ID')['Flag'].eq(1).all()


def test_automatic_phases_are_part_of_the_edit_step(viewer, app):
    start = add_identifier(viewer, 'Start')
    viewer.phaseTranslatorRules = [{
        'name': 'Cycle', 'predictor': {'type': 'none'},
        'timepoints': [f'{TIMEPOINT_PREFIX}Start'], 'annotations': [],
        'phases': ['G1', 'S'],
    }]
    viewer.autoApplyPhases = True
    viewer.addTimepoint(start.uid, 2)
    # The phases are evaluated on the next event loop pass
    app.processEvents()
    phases = viewer.acdc_df.xs(1, level='Cell_ID')['phase'].tolist()
    assert phases == ['G1', 'G1', 'S', 'S']
    assert len(viewer.undoHistory.undoSteps) == 1

    viewer.undoEdit()
    assert viewer.cellTimepoints(start.uid, 1) == []
    assert 'phase' not in viewer.acdc_df.columns
    viewer.redoEdit()
    phases = viewer.acdc_df.xs(1, level='Cell_ID')['phase'].tolist()
    assert phases == ['G1', 'G1', 'S', 'S']


def test_undo_is_per_position_and_cleared_on_load(viewer):
    uid = add_identifier(viewer).uid
    viewer.addTimepoint(uid, 1)
    show_position(viewer, 1)
    assert not viewer.undoAction.isEnabled()
    assert not viewer.undoEdit()
    viewer.addTimepoint(uid, 3)
    assert viewer.cellTimepoints(uid, 1) == [3]

    show_position(viewer, 0)
    assert viewer.undoEdit()
    assert viewer.cellTimepoints(uid, 1) == []
    # The other position keeps its edit and its step
    assert viewer.cellTimepoints(uid, 1, viewer.data[1]) == [3]
    assert viewer.undoHistory.latestUndo(viewer.data[1]) is not None

    viewer.clearUndoHistory()
    assert viewer.undoHistory.undoSteps == []
    assert viewer.undoHistory.redoSteps == []


def test_recording_copies_only_the_viewer_columns(viewer, monkeypatch):
    add_identifier(viewer)
    copied = []
    original = undo_history.TableSnapshot.__init__

    def record(self, table, columns):
        copied.extend(col for col in columns if col in table.columns)
        original(self, table, columns)

    monkeypatch.setattr(undo_history.TableSnapshot, '__init__', record)
    with viewer.recordUndoStep('edit'):
        pass
    assert 'area' not in copied
    assert 'timepoint_Bud' in copied
    # Nothing changed: no step
    assert viewer.undoHistory.undoSteps == []


FLAG_ANNOTATION = {
    'name': 'Flag', 'symbol': "'o' circle", 'symbolColor': [255, 0, 0, 255],
    'shortcut': '', 'predictor': {'type': 'none'}, 'autoApply': False,
}


class RemoveColumnBox:
    """`myMessageBox` answering "Remove also column with annotations"."""

    def __init__(self, *args, **kwargs):
        self.cancel = False

    def question(self, parent, title, text, buttonsTexts=()):
        buttons = [object() for _ in buttonsTexts]
        self.clickedButton = buttons[-1]
        return buttons


def test_undo_redo_adding_and_removing_a_time_point_identifier(viewer):
    viewer.execTimepointIdentifierDialog = Mock(return_value={
        'name': 'Bud', 'color': (0, 0, 255), 'shortcut': '',
        'predictor': {'type': 'none'}, 'autoApply': False,
    })
    viewer.addTimepointIdentifierAction.trigger()
    (identifier,) = viewer.timepointIdentifiers
    uid, col = identifier.uid, f'{TIMEPOINT_PREFIX}Bud'
    assert viewer.undoAction.text() == 'Undo add time point identifier'
    viewer.addTimepoint(uid, 2)
    viewer.measurementsColors[col] = pg.mkColor('#00ff00')

    viewer.runUndoStep(
        'remove time point identifier "Bud"', viewer.removeTimepointIdentifier,
        uid, ask=False
    )
    assert not viewer.timepointIdentifiers
    assert all(col not in posData.acdc_df for posData in viewer.data)
    assert col not in viewer.measurementsColors

    viewer.undoEdit()
    # Same identifier (uid) with its time points, column and settings
    assert [i.uid for i in viewer.timepointIdentifiers] == [uid]
    assert uid in viewer.timepointActions
    assert viewer.cellTimepoints(uid, 1) == [2]
    assert col in viewer.data[1].acdc_df
    assert viewer.measurementsColors[col] == pg.mkColor('#00ff00')
    viewer.redoEdit()
    assert not viewer.timepointIdentifiers
    viewer.undoEdit()
    viewer.undoEdit()
    assert viewer.cellTimepoints(uid, 1) == []
    viewer.undoEdit()
    assert not viewer.timepointIdentifiers
    assert all(col not in posData.acdc_df for posData in viewer.data)
    viewer.redoEdit()
    assert [i.uid for i in viewer.timepointIdentifiers] == [uid]
    assert col in viewer.acdc_df


def test_undo_redo_renaming_and_removing_a_custom_annotation(
        viewer, monkeypatch
    ):
    viewer.setCustomAnnotations([FLAG_ANNOTATION])
    button = next(iter(viewer.customAnnotDict))
    viewer.toggleCustomAnnotation(button, 2)
    annotated = viewer.acdc_df['Flag'].tolist()

    state = {**viewer.customAnnotDict[button]['state'], 'name': 'Marked'}
    viewer.execCustomAnnotationDialog = Mock(return_value=SimpleNamespace(
        cancel=False, state=state, symbol='o'
    ))
    viewer.customAnnotModify(button)
    assert viewer.acdc_df['Marked'].tolist() == annotated
    assert viewer.undoAction.text() == 'Undo edit custom annotation "Flag"'
    viewer.undoEdit()
    assert viewer.customAnnotNames() == ['Flag']
    assert 'Marked' not in viewer.acdc_df
    assert viewer.acdc_df['Flag'].tolist() == annotated
    viewer.redoEdit()
    assert viewer.customAnnotNames() == ['Marked']

    monkeypatch.setattr(widgets_message_box, 'myMessageBox', RemoveColumnBox)
    viewer.removeCustomAnnotButton(next(iter(viewer.customAnnotDict)))
    assert viewer.customAnnotNames() == []
    assert 'Marked' not in viewer.acdc_df
    viewer.undoEdit()
    assert viewer.customAnnotNames() == ['Marked']
    assert viewer.acdc_df['Marked'].tolist() == annotated
    # The restored annotation is drawn and editable
    viewer.toggleCustomAnnotation(next(iter(viewer.customAnnotDict)), 2)
    assert viewer.acdc_df['Marked'].eq(0).all()


def test_undo_redo_phase_rules_and_combined_measurements(viewer):
    start = add_identifier(viewer, 'Start')
    viewer.addTimepoint(start.uid, 2)
    rules = [{
        'name': 'Cycle', 'predictor': {'type': 'none'},
        'timepoints': [f'{TIMEPOINT_PREFIX}Start'], 'annotations': [],
        'phases': ['G1', 'S'],
    }]

    def editRules():
        viewer.phaseTranslatorRules = rules
        viewer.applyPhaseTranslator(rules, True)

    viewer.runUndoStep('edit phase rules', editRules)
    assert viewer.acdc_df.xs(1, level='Cell_ID')['phase'].tolist() == [
        'G1', 'G1', 'S', 'S'
    ]
    dialog = SimpleNamespace(
        cancel=False, close=Mock(),
        getEquationsDict=lambda: ({'double': 'area * 2'}, None),
        evaluateEquation=lambda df, expression: df.eval(expression),
    )
    posData = viewer.posData()
    viewer.runUndoStep(
        'combine measurements', viewer.applyCombinedMeasurements, dialog,
        posData=posData, source=viewer.acdc_df,
        lastFrame=viewer.analysisLastFrame(posData)
    )
    assert viewer.acdc_df['double'].tolist() == (make_table()['area'] * 2).tolist()

    viewer.undoEdit()
    assert 'double' not in viewer.acdc_df
    assert viewer.combinedMeasurementSteps == []
    viewer.undoEdit()
    assert viewer.phaseTranslatorRules == []
    assert 'phase' not in viewer.acdc_df
    viewer.redoEdit()
    viewer.redoEdit()
    assert viewer.phaseTranslatorRules == rules
    assert len(viewer.combinedMeasurementSteps) == 1
    assert 'double' in viewer.acdc_df


def test_global_steps_wait_for_the_edits_of_other_positions(viewer):
    viewer.runUndoStep('add time point identifier', add_identifier, viewer)
    uid = viewer.timepointIdentifiers[0].uid
    show_position(viewer, 1)
    viewer.addTimepoint(uid, 3)
    show_position(viewer, 0)
    # The step of Position_2 was recorded with the identifier
    assert not viewer.undoEdit()
    assert viewer.timepointIdentifiers
    with viewer.recordUndoStep('dialog open', configuration=True):
        show_position(viewer, 1)
        assert not viewer.undoEdit()
    viewer.undoEdit()
    assert viewer.cellTimepoints(uid, 1, viewer.data[1]) == []
    show_position(viewer, 0)
    assert viewer.undoEdit()
    assert not viewer.timepointIdentifiers
