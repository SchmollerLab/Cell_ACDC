import json

import numpy as np
import pandas as pd
import pytest
from types import SimpleNamespace
from unittest.mock import Mock
from qtpy.QtCore import QPoint, Qt
from qtpy.QtWidgets import QApplication, QWidget

from cellacdc import cli, config, measurements, timepoint_predictors
from cellacdc.shared.dialogs import (
    combine_measurements as dialogs_combine_measurements,
    preprocessing as dialogs_preprocessing,
)
from cellacdc.shared.widgets import search_widgets as widgets_search_widgets
from cellacdc.utils import computeMultiChannel as utils_computeMultiChannel
from qtpy.QtGui import QStandardItem, QStandardItemModel

pytestmark = pytest.mark.viewer


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def tables():
    return {
        'first': pd.DataFrame({
            'GFP_mean': [2., 4., 8.],
            'cell_cycle_stage': pd.Categorical(['G1', 'S', 'G1']),
            'relationship': ['mother', 'bud', 'mother'],
            'is_history_known': [True, False, True],
            'count': pd.Series([1, 2, 3], dtype='Int64'),
            'numeric_category': pd.Categorical([1, 2, 1]),
            'cell area': [10., 20., 30.],
        }),
        'second': pd.DataFrame({'GFP_mean': [1., 2., 4.]}),
    }


@pytest.fixture
def dialog(app, tables):
    dialog = utils_computeMultiChannel.CombineMetricsMultiDfsDialog(tables, ['GFP'])
    yield dialog
    dialog.close()
    dialog.deleteLater()


def leaf_names(item):
    if item.childCount() == 0:
        return [item.text(0)]
    return [
        name for i in range(item.childCount())
        for name in leaf_names(item.child(i))
    ]


def tree_items(parent):
    for row in range(parent.childCount()):
        item = parent.child(row)
        yield item
        yield from tree_items(item)


@pytest.mark.parametrize('multi_table', [False, True])
def test_measurement_search_matches_recipe_fuzzy_logic(app, tables, multi_table):
    if multi_table:
        dialog = utils_computeMultiChannel.CombineMetricsMultiDfsDialog(tables, ['GFP'])
    else:
        dialog = dialogs_combine_measurements.CombineMetricsEquationDialog(
            ['GFP'], False, False, acdc_df=tables['first']
        )
    for tree in dialog.metricsTreeWidgets:
        tree.collapseAll()
    initial = [
        (item, item.isHidden(), item.isExpanded())
        for tree in dialog.metricsTreeWidgets
        for item in tree_items(tree.invisibleRootItem())
    ]
    for query in ('GFP', 'cell_cycle', 'relationship', 'cell areaa', 'zzzzzzzzzz'):
        dialog.measurementsSearchLineEdit.setText(query)
        for tree, delegate in zip(
                dialog.metricsTreeWidgets, dialog.metricsHighlightDelegates
            ):
            items = list(tree_items(tree.invisibleRootItem()))
            flat = QStandardItemModel()
            for item in items:
                if not hasattr(item, 'isCol'):
                    continue
                reference_item = QStandardItem(item.text(0))
                reference_item.setData(
                    item.text(0), widgets_search_widgets.ButtonSearchCompleter.SEARCH_NAME_ROLE
                )
                flat.appendRow(reference_item)
            reference = widgets_search_widgets.ButtonSearchCompleter(
                searchRoles=(widgets_search_widgets.ButtonSearchCompleter.SEARCH_NAME_ROLE,),
                tooltipRole=None,
            )
            reference.setSourceModel(flat)
            reference.setFilterText(query)
            # Fuzzy matches only when no column contains the text (#1317)
            expected = {
                item.text(0) for item in items if hasattr(item, 'isCol')
                and query.casefold() in item.text(0).casefold()
            } or {
                reference.index(row, 0).data()
                for row in range(reference.rowCount())
            }
            actual = {
                item.text(0) for item in items
                if hasattr(item, 'isCol') and not item.isHidden()
            }
            assert actual == expected
            assert delegate._filterText == query.strip()
            for item in items:
                if item.isHidden():
                    continue
                parent = item.parent()
                while parent is not None:
                    assert not parent.isHidden()
                    assert parent.isExpanded()
                    parent = parent.parent()
            if not expected:
                assert all(
                    tree.topLevelItem(row).isHidden()
                    for row in range(tree.topLevelItemCount())
                )
    dialog.measurementsSearchLineEdit.clear()
    for item, hidden, expanded in initial:
        assert item.isHidden() == hidden
        assert item.isExpanded() == expanded
    dialog.deleteLater()


def test_search_preserves_formula_and_inserts_suffixed_match(dialog):
    dialog.formulaEditWidget.setText('GFP_mean_table1 / 2')
    dialog.test_cb()
    assert dialog.okButton.isEnabled()
    dialog.measurementsSearchLineEdit.setText('cell area')
    assert dialog.formulaEditWidget.text() == 'GFP_mean_table1 / 2'
    assert dialog.okButton.isEnabled()
    tree = dialog.metricsTreeWidgets[0]
    item, = [
        item for item in tree_items(tree.invisibleRootItem())
        if item.text(0) == 'cell area' and not item.isHidden()
    ]
    dialog.clearEquation()
    tree.itemDoubleClicked.emit(item, 0)
    assert dialog.formulaEditWidget.text() == '`cell area_table1`'
    assert not dialog.okButton.isEnabled()


def test_both_dialogs_share_editor_and_controls(app, tables):
    single = dialogs_combine_measurements.CombineMetricsEquationDialog(
        ['GFP'], False, False, acdc_df=tables['first']
    )
    multi = utils_computeMultiChannel.CombineMetricsMultiDfsDialog(tables, ['GFP'])
    assert type(single).__bases__ == type(multi).__bases__
    for dialog in (single, multi):
        assert isinstance(dialog.equationDisplay, dialogs_combine_measurements.FormulaEditWidget)
        assert not dialog.okButton.isEnabled()
        assert not dialog.formulaEditWidget.checkValidity()[0]
        dialog.deleteLater()


@pytest.mark.parametrize('multi_table', [False, True])
def test_name_and_equation_inputs_stay_aligned(app, tables, multi_table):
    if multi_table:
        dialog = utils_computeMultiChannel.CombineMetricsMultiDfsDialog(tables, ['GFP'])
    else:
        dialog = dialogs_combine_measurements.CombineMetricsEquationDialog(
            ['GFP'], False, False, acdc_df=tables['first']
        )
    suffix = '_table1' if multi_table else ''
    dialog.show()
    try:
        for width in (900, 1400):
            dialog.resize(width, 850)
            for formula in (
                '', f'GFP_mean{suffix} / 2',
                f'GFP_mean{suffix} + missing_variable',
                f'GFP_mean{suffix} + ' + 'very_long_missing_variable_' * 8,
            ):
                dialog.formulaEditWidget.setText(formula)
                app.processEvents()
                name = dialog.newColNameLineEdit
                equation = dialog.formulaEditWidget._edit
                assert name.mapTo(dialog, QPoint(0, 0)).y() == (
                    equation.mapTo(dialog, QPoint(0, 0)).y()
                )
                assert name.height() == equation.height()
    finally:
        dialog.close()
        dialog.deleteLater()


def test_categorical_and_numerical_groups_follow_dtype(dialog):
    tree = dialog.metricsTreeWidgets[0]
    numerical = set(leaf_names(tree.topLevelItem(0)))
    categorical = set(leaf_names(tree.topLevelItem(1)))
    assert numerical == {'GFP_mean', 'count', 'cell area'}
    assert categorical == {
        'cell_cycle_stage', 'relationship', 'is_history_known',
        'numeric_category',
    }


def _patch_small_catalog(monkeypatch):
    monkeypatch.setattr(
        measurements, 'standard_metrics_desc',
        lambda isZstack, channel, **kwargs: (
            {f'{channel}_mean': '', f'{channel}_missing': ''},
            {f'{channel}_background': ''}
        )
    )
    monkeypatch.setattr(
        measurements, 'custom_metrics_desc',
        lambda isZstack, channel, **kwargs: {f'{channel}_custom': ''}
    )
    monkeypatch.setattr(
        measurements, 'get_size_metrics_desc',
        lambda *args: {'cell_area_pxl': '', 'missing_size': ''}
    )
    monkeypatch.setattr(
        measurements, 'get_props_names', lambda: ['solidity', 'missing_prop']
    )


@pytest.mark.parametrize('mode', ['no_table', 'viewer', 'main_gui'])
def test_catalog_uses_loaded_columns_and_preserves_groups(app, monkeypatch, mode):
    _patch_small_catalog(monkeypatch)
    df = pd.DataFrame({
        'GFP_mean': [2.],
        'GFP_background': [1.],
        'GFP_custom': [3.],
        'cell_area_pxl': [10.],
        'solidity': [0.9],
        'unlisted measurement': [7.],
        'stage': ['G1'],
        'known': [True],
    })
    dialog = dialogs_combine_measurements.CombineMetricsEquationDialog(
        ['GFP'], False, False, acdc_df=None if mode == 'no_table' else df,
        # Only the measurements viewer limits the catalog to loaded columns
        limitToLoadedColumns=(mode == 'viewer')
    )
    items = list(tree_items(dialog.metricsTreeWidgets[0].invisibleRootItem()))
    leaves = {
        item.variableName: item for item in items
        if getattr(item, 'isCol', False)
    }
    if mode == 'viewer':
        assert set(leaves) == set(df.columns)
        assert set(dialog.variableNames) == set(df.columns)
        assert len(dialog.variableNames) == len(df.columns)
        assert not dialog.channelLessVariables
    else:
        # Full catalog: not yet saved and channel-less inputs are offered
        assert {
            'GFP_missing', 'missing_size', 'missing_prop', '_mean'
        } <= set(leaves)
        assert '_mean' in dialog.channelLessVariables
        assert leaves['_mean'].parent().text(0) == 'Cell signal measurements'
    if mode == 'no_table':
        assert 'unlisted measurement' not in leaves
    else:
        for name in ('unlisted measurement', 'stage', 'known'):
            assert leaves[name].parent().text(0) == 'Other'
        assert leaves['unlisted measurement'].parent().parent().text(0) == (
            'Numerical inputs'
        )
        for name in ('stage', 'known'):
            assert leaves[name].parent().parent().text(0) == 'Categorical inputs'
    for name, group in (
            ('GFP_mean', 'Cell measurements'),
            ('GFP_background', 'Background values'),
            ('GFP_custom', 'Custom measurements'),
            ('cell_area_pxl', 'Size measurements'),
            ('solidity', 'Region properties')
        ):
        assert leaves[name].parent().text(0) == group
    dialog.deleteLater()


def test_main_gui_catalog_keeps_unsaved_and_channel_less_inputs(
        app, monkeypatch
    ):
    """Main GUI/compute utility pass the saved acdc_df but define
    measurements computed later: inputs missing from the table must stay
    available (regression)."""
    _patch_small_catalog(monkeypatch)
    df = pd.DataFrame({
        'GFP_mean': [2., 4.],
        'cell_area_pxl': [10., 20.],
        'cell_cycle_stage': ['G1', 'S'],
    })
    dialog = dialogs_combine_measurements.CombineMetricsEquationDialog(
        ['GFP', 'RFP'], False, False, acdc_df=df, saveToConfig=False
    )
    assert not dialog.limitToLoadedColumns
    assert {'RFP_mean', '_mean', 'solidity'} <= set(dialog.variableNames)
    assert 'cell_cycle_stage' in leaf_names(dialog.categoricalRoot)
    dialog.newColNameLineEdit.setText('ratio')
    dialog.formulaEditWidget.setText('_mean / cell_area_pxl')
    dialog.test_cb()
    assert dialog.okButton.isEnabled()
    assert dialog.getEquationsDict() == ({
        'GFP_ratio': 'GFP_mean / cell_area_pxl',
        'RFP_ratio': 'RFP_mean / cell_area_pxl',
    }, False)
    dialog.formulaEditWidget.setText('RFP_mean / GFP_mean')
    dialog.test_cb()
    assert dialog.okButton.isEnabled()
    dialog.deleteLater()


def test_row_wise_test_data_copies_only_referenced_columns(app, monkeypatch):
    """Main GUI/compute utility: "Test equation" must not copy the whole
    acdc_df, only the referenced columns of a limited number of rows
    (regression)."""
    _patch_small_catalog(monkeypatch)
    monkeypatch.setattr(dialogs_combine_measurements._CombineMetricsDialog, 'TEST_DATA_MAX_ROWS', 50)
    nrows = 200
    df = pd.DataFrame({
        'GFP_mean': np.arange(nrows, dtype=float) + 1,
        'cell_area_pxl': np.full(nrows, 10.),
        'unrelated': np.zeros(nrows),
        'unrelated_obj': ['x'] * nrows,
    })
    dialog = dialogs_combine_measurements.CombineMetricsEquationDialog(
        ['GFP', 'RFP'], False, False, acdc_df=df, saveToConfig=False
    )
    dialog.newColNameLineEdit.setText('ratio')
    # RFP_mean is not in the table yet: random inputs are added for it
    dialog.formulaEditWidget.setText('GFP_mean / cell_area_pxl + RFP_mean')
    sample = dialog.getTestData()
    assert set(sample.columns) == {'GFP_mean', 'cell_area_pxl', 'RFP_mean'}
    assert len(sample) == 50
    assert sample['GFP_mean'].tolist() == df['GFP_mean'].head(50).tolist()
    assert sample['RFP_mean'].notna().all()
    preview = dialog.getTestData(preview=True)
    assert len(preview) == 10
    assert 'RFP_mean' not in df
    dialog.test_cb()
    assert dialog.okButton.isEnabled()
    dialog.deleteLater()


def test_catalog_with_empty_dataframe_has_no_measurements(app):
    dialog = dialogs_combine_measurements.CombineMetricsEquationDialog(
        ['GFP'], False, False, acdc_df=pd.DataFrame(),
        limitToLoadedColumns=True
    )
    assert dialog.variableNames == []
    assert not any(
        getattr(item, 'isCol', False)
        for item in tree_items(dialog.metricsTreeWidgets[0].invisibleRootItem())
    )
    dialog.deleteLater()


@pytest.mark.parametrize('multi_table', [False, True])
@pytest.mark.parametrize('label, before, after, expected', [
    ('==', 'cell_cycle_stage{suffix}', '"G1"', [True, False, True]),
    ('!=', 'cell_cycle_stage{suffix}', '"G1"', [False, True, False]),
    ('<', 'GFP_mean{suffix}', '4', [True, False, False]),
    ('<=', 'GFP_mean{suffix}', '4', [True, True, False]),
    ('>', 'GFP_mean{suffix}', '4', [False, False, True]),
    ('>=', 'GFP_mean{suffix}', '4', [False, True, True]),
    ('AND', '(cell_cycle_stage{suffix} == "G1")',
     '(GFP_mean{suffix} > 3)', [False, False, True]),
    ('OR', '(cell_cycle_stage{suffix} == "G1")',
     '(GFP_mean{suffix} > 3)', [True, True, True]),
    ('NOT', '', '(cell_cycle_stage{suffix} == "G1")', [False, True, False]),
    ('True', 'is_history_known{suffix} == ', '', [True, False, True]),
    ('False', 'is_history_known{suffix} == ', '', [False, True, False]),
])
def test_categorical_buttons_build_valid_formulas(
        app, tables, multi_table, label, before, after, expected
    ):
    if multi_table:
        dialog = utils_computeMultiChannel.CombineMetricsMultiDfsDialog(tables, ['GFP'])
    else:
        dialog = dialogs_combine_measurements.CombineMetricsEquationDialog(
            ['GFP'], False, False, acdc_df=tables['first']
        )
    suffix = '_table1' if multi_table else ''
    before = before.format(suffix=suffix)
    after = after.format(suffix=suffix)
    editor = dialog.formulaEditWidget
    editor.setText(before + after)
    editor._edit.setCursorPosition(len(before))
    button, = [
        button for button in dialog.categoricalOperatorButtons
        if button.text() == label
    ]
    assert button.toolTip()
    button.click()
    assert editor.checkValidity()[0]
    dialog.test_cb()
    assert dialog.okButton.isEnabled()
    assert dialog.getTestData().eval(editor.text()).tolist() == expected
    button.click()
    assert not dialog.okButton.isEnabled()
    assert not dialog.statusLabel.text()
    dialog.close()
    dialog.deleteLater()


@pytest.mark.parametrize('formula, expected', [
    ('GFP_mean_table1 / GFP_mean_table2', [2., 2., 2.]),
    ('log10(GFP_mean_table1)', [0.30103, 0.60206, 0.90309]),
    ('cell_cycle_stage_table1 == "G1"', [True, False, True]),
    ('relationship_table1 != "mother"', [False, True, False]),
    ('numeric_category_table1 == 1', [True, False, True]),
    ('(cell_cycle_stage_table1 == "G1") & (GFP_mean_table1 > 3)',
     [False, False, True]),
    ('is_history_known_table1 & (GFP_mean_table1 > 3)',
     [False, False, True]),
    ('`cell area_table1` / 10', [1., 2., 3.]),
])
def test_pandas_formulas_validate_and_evaluate(dialog, formula, expected):
    dialog.formulaEditWidget.setText(formula)
    assert dialog.formulaEditWidget.checkValidity()[0]
    dialog.test_cb()
    assert dialog.okButton.isEnabled()
    actual = dialog.getCombinedDf().eval(formula)
    assert actual.tolist() == pytest.approx(expected, abs=1e-5)
    assert 'successful' in dialog.statusLabel.text()


@pytest.mark.parametrize('function, expected', [
    ('any', [True, True, True, False, False, True, True]),
    ('all', [False, False, False, False, False, True, True]),
])
def test_any_all_reduce_per_cell_and_repeat_on_each_frame(
        app, function, expected
    ):
    df = pd.DataFrame(
        {'cell area': [1, 4, 2, 1, 2, 4, 5]},
        index=pd.MultiIndex.from_tuples(
            [(0, 1), (1, 1), (2, 1), (0, 2), (1, 2), (0, 3), (1, 3)],
            names=['frame_i', 'Cell_ID']
        )
    )
    dialog = dialogs_combine_measurements.CombineMetricsEquationDialog(
        ['GFP'], False, False, acdc_df=df, saveToConfig=False,
        allowCellAggregations=True
    )
    formula = f'{function}(`cell area` > 3)'
    dialog.formulaEditWidget.setText(formula)
    assert dialog.formulaEditWidget.checkValidity()[0]
    assert dialog.evaluateEquation(df, formula).tolist() == expected
    labels = {
        button.text() for button in dialog.categoricalOperatorButtons
    }
    assert {'ANY', 'ALL'} <= labels
    dialog.clearEquation()
    next(
        button for button in dialog.categoricalOperatorButtons
        if button.text() == function.upper()
    ).click()
    assert dialog.formulaEditWidget.text() == f'{function}('
    dialog.deleteLater()


def test_any_all_are_unavailable_outside_measurements_viewer(dialog):
    dialog.formulaEditWidget.setText('any(GFP_mean_table1 > 2)')
    valid, message = dialog.formulaEditWidget.checkValidity()
    assert not valid
    assert 'Measurements viewer' in message


@pytest.mark.parametrize('formula', [
    'any(`cell area` > MEAN(`cell area`))',
    'ALL(`cell area` > 0)',
    'DIFF(`cell area`)',
    '`cell area` / MAX(`cell area`)',
])
@pytest.mark.parametrize('indexed', [True, False])
def test_evaluate_equation_matches_per_cell_runtime(app, formula, indexed):
    df = pd.DataFrame({
        'frame_i': [2, 0, 1, 0, 1],
        'Cell_ID': [1, 2, 1, 1, 2],
        'cell area': [6., 10., 4., 2., 20.],
    })
    if indexed:
        df = df.set_index(['frame_i', 'Cell_ID'])
    dialog = dialogs_combine_measurements.CombineMetricsEquationDialog(
        [], False, False, acdc_df=df, saveToConfig=False,
        allowCellAggregations=True
    )
    actual = dialog.evaluateEquation(df, formula)
    expected = []
    flat = timepoint_predictors.CellTable.flatten(df)
    for _, cell in flat.groupby('Cell_ID', sort=False):
        cell = cell.sort_values('frame_i')
        values = timepoint_predictors.CellEquation.evaluate(
            cell.reset_index(drop=True), formula
        )
        expected.append(pd.Series(
            values if not isinstance(values, pd.Series) else values.to_numpy(),
            index=cell.index
        ))
    expected = pd.concat(expected).reindex(flat.index)
    expected.index = df.index
    pd.testing.assert_series_equal(actual, expected)
    dialog.formulaEditWidget.setText(formula)
    dialog.test_cb()
    assert dialog.okButton.isEnabled()
    dialog.deleteLater()


def _per_cell_reference(df, formula, enforce_dtype_output=None):
    flat = timepoint_predictors.CellTable.flatten(df)
    expected = []
    for _, cell in flat.groupby('Cell_ID', sort=False):
        cell = cell.sort_values('frame_i')
        values = timepoint_predictors.CellEquation.evaluate(
            cell.reset_index(drop=True), formula,
            enforce_dtype_output=enforce_dtype_output
        )
        expected.append(pd.Series(
            np.broadcast_to(np.asarray(values), len(cell)), index=cell.index
        ))
    expected = pd.concat(expected).reindex(flat.index)
    expected.index = df.index
    return expected


@pytest.mark.parametrize('formula, row_wise', [
    ('a / b', True),
    ('`cell area` * 2 + a', True),
    ('log10(a) > 0', True),
    ('stage == "G1"', True),
    ('a - MAX(a)', False),
    ('DIFF(`cell area`)', False),
    ('a / SUM(a)', False),
])
@pytest.mark.parametrize('indexed', [True, False])
@pytest.mark.parametrize('dtype', [None, bool])
def test_evaluate_cell_equation_fast_path_matches_per_cell(
        formula, row_wise, indexed, dtype
    ):
    df = pd.DataFrame({
        'frame_i': [2, 0, 1, 0, 1, 2],
        'Cell_ID': [1, 2, 1, 1, 2, 3],
        'a': [6., 10., 4., 2., 20., 1.],
        'b': [2., 5., 1., 4., 10., 1.],
        'cell area': [3., 1., 2., 5., 4., 1.],
        'stage': pd.Categorical(['G1', 'S', 'G1', 'S', 'G1', 'G1']),
    }, index=[10, 11, 12, 13, 14, 15])
    if indexed:
        df = df.set_index(['frame_i', 'Cell_ID'])
    evaluate = dialogs_combine_measurements.CombineMetricsEquationDialog.evaluateCellEquation
    assert dialogs_combine_measurements._CombineMetricsDialog.isRowWiseFormula(formula) == row_wise
    if dtype is bool and not formula.endswith('"G1"') and '>' not in formula:
        # Non-boolean results must be rejected by both paths
        with pytest.raises(ValueError):
            evaluate(df, formula, enforce_dtype_output=dtype)
        return
    actual = evaluate(df, formula, enforce_dtype_output=dtype)
    expected = _per_cell_reference(df, formula, enforce_dtype_output=dtype)
    pd.testing.assert_series_equal(actual, expected)
    assert actual.index.equals(df.index)


@pytest.mark.parametrize('cell_functions', [False, True])
@pytest.mark.parametrize('formula,dtype,valid', [
    ('value > 0', bool, True),
    ('value * 0', bool, True),
    ('value', bool, False),
    ('value / 0', bool, False),
    ('value', 'float64', True),
    ('value', 'int64', False),
    ('value > 0', 'float64', False),
])
def test_evaluate_equation_enforces_dtype(
        app, cell_functions, formula, dtype, valid
    ):
    df = pd.DataFrame({'value': [1., 2., 3.]})
    dialog = dialogs_combine_measurements.CombineMetricsEquationDialog(
        [], False, False, acdc_df=df, saveToConfig=False,
        allowCellAggregations=cell_functions
    )
    if valid:
        result = dialog.evaluateEquation(
            df, formula, enforce_dtype_output=dtype
        )
        assert pd.api.types.is_dtype_equal(result.dtype, dtype)
    else:
        with pytest.raises(ValueError, match='dtype|bool|0/1'):
            dialog.evaluateEquation(df, formula, enforce_dtype_output=dtype)
    dialog.deleteLater()


@pytest.mark.parametrize('formula', [
    '', '2 + 2', 'missing_table1 + GFP_mean_table1',
    'cell_cycle_stage_table1 + GFP_mean_table1',
    'GFP_mean_table1 + (', 'GFP_mean_table1 = 2',
])
def test_invalid_equations_show_error_and_disable_ok(dialog, formula):
    dialog.formulaEditWidget.setText('GFP_mean_table1 / 2')
    dialog.test_cb()
    assert dialog.okButton.isEnabled()
    dialog.formulaEditWidget.setText(formula)
    assert not dialog.formulaEditWidget.checkValidity()[0]
    dialog.test_cb()
    assert not dialog.okButton.isEnabled()
    assert dialog.statusLabel.text()
    assert dialog.testOutputDisplay.toPlainText()
    assert 'red' in dialog.testOutputDisplay.styleSheet()


def test_changes_invalidate_previous_success(dialog):
    dialog.newColNameLineEdit.setText('ratio')
    dialog.formulaEditWidget.setText('GFP_mean_table1 / 2')
    dialog.test_cb()
    dialog.newColNameLineEdit.setText('new_ratio')
    assert not dialog.okButton.isEnabled()
    assert not dialog.statusLabel.text()
    dialog.test_cb()
    dialog.formulaEditWidget.setText('GFP_mean_table1 / 4')
    assert not dialog.okButton.isEnabled()
    assert not dialog.testOutputDisplay.toPlainText()
    dialog.clearEquation()
    assert dialog.equationColNames == []


def test_insertion_uses_cursor_and_backticks(dialog):
    tree = dialog.metricsTreeWidgets[0]
    item, = tree.findItems(
        'cell area', Qt.MatchExactly | Qt.MatchRecursive
    )
    dialog.formulaEditWidget.setText(' / 2')
    dialog.formulaEditWidget._edit.setCursorPosition(0)
    dialog.addColname(item, 0)
    assert dialog.formulaEditWidget.text() == '`cell area_table1` / 2'
    assert dialog.equationColNames == ['cell area_table1']
    dialog.formulaEditWidget._edit.setCursorPosition(
        len(dialog.formulaEditWidget.text())
    )
    dialog.clearEntryEquation()
    assert dialog.formulaEditWidget.text().endswith(' / ')


def test_manual_input_tracks_columns_not_string_literals(dialog):
    dialog.formulaEditWidget.setText(
        'relationship_table1 == "GFP_mean_table1"'
    )
    assert dialog.equationColNames == ['relationship_table1']
    dialog.formulaEditWidget.setText('GFP_mean_table1 + GFP_mean_table1')
    assert dialog.equationColNames == ['GFP_mean_table1']


def test_multi_table_signals_and_close_contract(dialog):
    accepted = []
    closed = []
    dialog.sigOk.connect(lambda name, expression: accepted.append((name, expression)))
    dialog.sigClose.connect(closed.append)
    dialog.newColNameLineEdit.setText('g1')
    expression = 'cell_cycle_stage_table1 == "G1"'
    dialog.equationDisplay.setPlainText(expression)
    dialog.test_cb()
    dialog.ok_cb()
    assert not dialog.cancel
    assert dialog.newColname == 'g1'
    assert dialog.expression == expression
    assert accepted == [('g1', expression)]
    assert closed == [False]


def test_single_table_categorical_inputs_and_persistence(app, tables, monkeypatch):
    dialog = dialogs_combine_measurements.CombineMetricsEquationDialog(
        ['GFP'], False, False, closeOnOk=False, acdc_df=tables['first']
    )
    tree = dialog.metricsTreeWidget
    assert 'cell_cycle_stage' in leaf_names(tree.topLevelItem(1))
    dialog.newColNameLineEdit.setText('g1')
    dialog.formulaEditWidget.setText('cell_cycle_stage == "G1"')
    assert dialog.formulaEditWidget.checkValidity()[0]
    dialog.test_cb()
    assert dialog.getEquationsDict() == (
        {'g1': 'cell_cycle_stage == "G1"'}, True
    )
    monkeypatch.setattr(measurements, 'read_saved_user_combine_config', dict)
    saved = []
    monkeypatch.setattr(
        measurements, 'add_user_combine_metrics',
        lambda config, equation, name, mixed: config | {name: equation}
    )
    monkeypatch.setattr(measurements, 'save_common_combine_metrics', saved.append)
    accepted = []
    dialog.sigOk.connect(accepted.append)
    dialog.ok_cb()
    assert saved == [{'g1': 'cell_cycle_stage == "G1"'}]
    assert accepted == [dialog]
    assert not dialog.cancel
    dialog.deleteLater()


def test_single_channel_and_channel_less_equations_use_exact_tokens(app):
    dialog = dialogs_combine_measurements.CombineMetricsEquationDialog(['GFP', 'RFP'], False, False)
    dialog.newColNameLineEdit.setText('ratio')
    dialog.formulaEditWidget.setText('GFP_mean / GFP_sum')
    assert dialog.getEquationsDict() == (
        {'GFP_ratio': 'GFP_mean / GFP_sum'}, False
    )
    dialog.formulaEditWidget.setText('_mean / GFP_mean')
    assert dialog.channelLessColnames == ['_mean']
    assert dialog.getEquationsDict() == ({
        'GFP_ratio': 'GFP_mean / GFP_mean',
        'RFP_ratio': 'RFP_mean / GFP_mean',
    }, False)
    dialog.formulaEditWidget.setText('GFP_mean / RFP_mean')
    assert dialog.channelLessColnames == []
    assert dialog.getEquationsDict() == (
        {'ratio': 'GFP_mean / RFP_mean'}, True
    )
    dialog.test_cb()
    assert dialog.okButton.isEnabled()
    dialog.deleteLater()


def test_saved_channel_equation_is_one_channel_variable(app, monkeypatch):
    """A saved per-channel combined measurement (e.g. `GFP_ratio`) must be
    listed once and stay a channel input, so it can be reused in a new
    equation (regression: it was duplicated as a channel-less input)."""
    saved = config.ConfigParser()
    saved['equations'] = {'GFP_ratio': 'GFP_mean / GFP_sum'}
    saved['mixed_channels_equations'] = {}
    saved['channelLess_equations'] = {'norm': '_mean / cell_area_pxl;_mean'}
    monkeypatch.setattr(
        measurements, 'read_saved_user_combine_config', lambda: saved
    )
    dialog = dialogs_combine_measurements.CombineMetricsEquationDialog(['GFP', 'RFP'], False, False)
    assert dialog.variableNames.count('GFP_ratio') == 1
    assert 'GFP_ratio' not in dialog.channelLessVariables
    # Saved channel-less equations stay channel-less inputs
    assert '_norm' in dialog.channelLessVariables
    assert {'GFP_norm', 'RFP_norm'} <= set(dialog.variableNames)
    leaves = [
        item for item in tree_items(
            dialog.metricsTreeWidgets[0].invisibleRootItem()
        )
        if getattr(item, 'isCol', False)
    ]
    ratioItems = [item for item in leaves if item.variableName == 'GFP_ratio']
    assert len(ratioItems) == 1
    assert not ratioItems[0].isChannelLess
    assert all(
        item.variableName.startswith('_')
        for item in leaves if item.isChannelLess
    )

    dialog.newColNameLineEdit.setText('double')
    dialog.formulaEditWidget.setText('GFP_ratio * 2')
    assert dialog.formulaEditWidget.referencedVariableNames() == ['GFP_ratio']
    dialog.test_cb()
    assert dialog.okButton.isEnabled()
    assert dialog.getEquationsDict() == ({'GFP_double': 'GFP_ratio * 2'}, False)
    dialog.deleteLater()


def test_formula_editor_no_longer_requires_channel_parent(app):
    parent = QWidget()
    editor = dialogs_combine_measurements.FormulaEditWidget(['img1', 'img2'], parent=parent)
    assert editor.checkValidity()[0]
    editor.setText('img1 + img2 * 0.5')
    assert editor.checkValidity()[0]
    editor.setText('img1 + missing')
    valid, error = editor.checkValidity()
    assert not valid
    assert 'Missing variables' in error
    parent.deleteLater()


def test_formula_editor_can_skip_live_validation_and_check_on_demand(app):
    checked = []
    editor = dialogs_combine_measurements.FormulaEditWidget(
        ['area'], validator=lambda formula: (
            checked.append(formula) or (True, formula)
        )
    )
    editor.setLiveValidation(False)
    editor.setText('area > 0')

    assert checked == []
    assert editor._status_label.text() == ''
    assert editor.checkValidity() == (True, 'area > 0')
    assert checked == ['area > 0']
    editor.deleteLater()


def test_channel_formula_preserves_forbidden_inputs_and_empty_formula(app, monkeypatch):
    monkeypatch.setattr(dialogs_preprocessing.CombineChannelsSetupDialog, 'setLoadLastRecipe', lambda _: None)
    dialog = dialogs_preprocessing.CombineChannelsSetupDialog(['GFP', 'RFP'])
    assert dialog.formulaEditWidget.checkValidity()[0]
    dialog.formulaEditWidget.setText('img1 * 2')
    assert dialog.formulaEditWidget.checkValidity()[0]
    dialog.forbiddenChannels = {'GFP'}
    valid, error = dialog.formulaEditWidget.checkValidity()
    assert not valid
    assert 'forbidden' in error
    dialog.formulaEditWidget.setText('')
    assert not dialog.formulaEditWidget.checkValidity()[0]
    dialog.forbiddenChannels.clear()
    assert dialog.formulaEditWidget.checkValidity()[0]
    dialog.deleteLater()


def test_channel_selectors_tooltip(app, monkeypatch):
    monkeypatch.setattr(dialogs_preprocessing.CombineChannelsSetupDialog, 'setLoadLastRecipe', lambda _: None)
    dialog = dialogs_preprocessing.CombineChannelsSetupDialog(['GFP', 'RFP'])
    selector = dialog.combineChannelsWidget.stepsWidgets[1]['selector']
    assert selector.toolTip() == 'Select a channel or a segmentation mask'
    dialog.deleteLater()


def test_loaded_recipe_keeps_save_as_segmentation(app, monkeypatch, tmp_path):
    """A recipe combining segmentations saved as segmentation is loaded
    with "Save as segmentation" checked (new steps start on an image
    channel, which unchecks it)."""
    monkeypatch.setattr(dialogs_preprocessing.CombineChannelsSetupDialog, 'setLoadLastRecipe', lambda _: None)
    channels = ['phase', 'segm', 'segm_cyto']
    dialog = dialogs_preprocessing.CombineChannelsSetupDialog(channels)
    widget = dialog.combineChannelsWidget
    widget.stepsWidgets[1]['selector'].setCurrentText('segm')
    widget.addStep()
    widget.stepsWidgets[2]['selector'].setCurrentText('segm_cyto')
    dialog.saveAsSegmCheckbox.setChecked(True)
    recipe = dialog.getContent()
    assert recipe['save_as_segm']
    path = tmp_path / 'recipe.json'
    path.write_text(json.dumps(recipe))
    dialog.deleteLater()

    loaded = dialogs_preprocessing.CombineChannelsSetupDialog(channels)
    loaded.loadRecipe(path)
    assert json.loads(json.dumps(loaded.getContent())) == json.loads(
        path.read_text()
    )
    assert loaded.saveAsSegmCheckbox.isChecked()
    loaded.deleteLater()


def test_variable_replacement_preserves_literals_and_quoted_names(app):
    editor = dialogs_combine_measurements.FormulaEditWidget(['_mean', 'GFP_mean', 'cell area'])
    editor.setText('(_mean / GFP_mean) + (`cell area` == "_mean")')
    assert editor.referencedVariableNames() == ['_mean', 'GFP_mean', 'cell area']
    assert editor.replaceVariableNames({'_mean': 'RFP_mean'}) == (
        '(RFP_mean / GFP_mean) + (`cell area` == "_mean")'
    )
    editor.deleteLater()


def test_incomplete_multiline_equation_does_not_break_live_editor(dialog):
    dialog.formulaEditWidget.setText(
        'GFP_mean_table1 + (\n    GFP_mean_table2\n  GFP_mean_table1'
    )
    assert not dialog.formulaEditWidget.checkValidity()[0]
    assert not dialog.okButton.isEnabled()


@pytest.mark.parametrize('name', ['561_mean', 'GFP-488_mean'])
def test_digit_quoted_names_are_inputs(app, name):
    # Python >= 3.12 cannot parse these names, even in backticks (pandas:
    # "Failed to parse backticks"); 3.10/3.11 can. Either way the inputs
    # are recognised, never "No measurement inputs used".
    df = pd.DataFrame({
        'frame_i': [0, 1, 0], 'Cell_ID': [1, 1, 2],
        name: [1., 2., 3.], 'cell_area_pxl': [10., 20., 30.],
    }).set_index(['frame_i', 'Cell_ID'])
    dialog = dialogs_combine_measurements.CombineMetricsEquationDialog(
        [name.rsplit('_', 1)[0]], False, False, acdc_df=df,
        saveToConfig=False, allowCellAggregations=True,
        limitToLoadedColumns=True, closeOnOk=False
    )
    try:
        item, = dialog.metricsTreeWidgets[0].findItems(
            name, Qt.MatchExactly | Qt.MatchRecursive
        )
        dialog.addColname(item, 0)
        dialog.formulaEditWidget.insert(' / cell_area_pxl')
        equation = dialog.formulaEditWidget.text()
        assert equation == f'`{name}` / cell_area_pxl'
        assert sorted(dialog.equationColNames) == sorted(
            [name, 'cell_area_pxl']
        )
        valid, message = dialog.validateEquation(equation)
        assert valid or 'Failed to parse backticks' in message, message
    finally:
        dialog.deleteLater()


def test_main_gui_dialog_evaluates_names_pandas_cannot_parse(app):
    # The main GUI's dialog (no cell aggregations) evaluates with
    # `_equations.eval_equation`: Python >= 3.12 cannot parse a name with
    # a space before a digit even in backticks ("Failed to parse
    # backticks" from pandas eval)
    df = pd.DataFrame({'Input 1_mean': [1., 2.]})
    dialog = dialogs_combine_measurements.CombineMetricsEquationDialog(
        ['Input 1'], False, False, acdc_df=df, saveToConfig=False,
        allowCellAggregations=False, closeOnOk=False
    )
    try:
        result = dialog.evaluateEquation(df, '`Input 1_mean` * 2')
        assert result.tolist() == [2.0, 4.0]
    finally:
        dialog.deleteLater()


def test_multi_table_worker_evaluates_names_pandas_cannot_parse(
        app, tmp_path
    ):
    """The worker of Combine measurements from multiple tables evaluates as
    its dialog tests (`_equations.eval_equation`): a digit right after a
    dash cannot be parsed by pandas even quoted, so the dialog accepted the
    equation and the run failed."""
    images_path = tmp_path / 'exp' / 'Position_1' / 'Images'
    images_path.mkdir(parents=True)
    # Only their names are read (basename)
    for channel in ('GFP-488', 'phase'):
        (images_path / f'test_{channel}.tif').write_bytes(b'')
    tables = {
        'acdc_output': pd.DataFrame({'GFP-488_mean': [2., 4.]}),
        'acdc_output_2': pd.DataFrame({'GFP-488_mean': [1., 2.]}),
    }
    worker = utils_computeMultiChannel.ComputeMetricsMultiChannelWorker(
        SimpleNamespace(
            basename_pos1='test_', existingAcdcOutputEndnames=[],
            selectedAcdcOutputEndnames=list(tables),
        )
    )
    worker.emitSelectAcdcOutputFiles = lambda *args, **kwargs: False

    def answerAppendName(*args):
        worker.appendedName = 'ratio'
        worker.waitCond.wakeAll()

    def emitHowCombineMetrics(*args):
        worker.acdcDfs = tables
        worker.equations = {
            'ratio': '`GFP-488_mean_table1` / `GFP-488_mean_table2`'
        }
        return False

    worker.sigAskAppendName.connect(answerAppendName)
    worker.emitHowCombineMetrics = emitHowCombineMetrics
    assert worker.run_iter_exp(str(tmp_path / 'exp'), ['Position_1'], 0, 1)
    saved = pd.read_csv(images_path / 'test_acdc_output_ratio.csv')
    assert saved['ratio'].tolist() == [2.0, 2.0]
    worker.deleteLater()


def test_full_table_test_catches_errors_outside_preview(app):
    dialog = utils_computeMultiChannel.CombineMetricsMultiDfsDialog({
        'first': pd.DataFrame({'value': [1.] * 10 + ['text']})
    }, [])
    # Fails only on the last row (outside the 10 rows of the preview)
    dialog.formulaEditWidget.setText('abs(value_table1)')
    assert dialog.formulaEditWidget.checkValidity()[0]
    dialog.test_cb()
    assert not dialog.okButton.isEnabled()
    assert "'str'" in dialog.statusLabel.text()
    dialog.deleteLater()


def test_combine_utility_does_not_load_equations_that_could_run_code(
        app, tmp_path, monkeypatch):
    """#1350 item 1: equations files of the combine utility (shared with
    experiment folders) are evaluated by its worker."""
    from cellacdc.shared.widgets import message_box as widgets_message_box
    ini = tmp_path / 'test_equations_combined.ini'
    attack = '@df.insert(0, "pwned", 1)'
    ini.write_text(
        '[table1:acdc_output]\n'
        'ratio = value_table1 * 2\n'
        f'bad = {attack}\n'
    )
    dialog = utils_computeMultiChannel.CombineMetricsMultiDfsSummaryDialog(
        {'acdc_output': pd.DataFrame({'value': [1.]})}, []
    )
    monkeypatch.setattr(
        utils_computeMultiChannel.QFileDialog, 'getOpenFileName',
        lambda *args, **kwargs: (str(ini), '')
    )

    class _SelectAll:
        def __init__(self, lists, **kwargs):
            self.cancel = False
            self.selectedItems = lists

        def exec_(self):
            pass

    monkeypatch.setattr(
        utils_computeMultiChannel, 'MultiListSelector', _SelectAll
    )
    details = []
    monkeypatch.setattr(
        widgets_message_box.myMessageBox, 'setDetailedText',
        lambda self, text, **kwargs: details.append(text)
    )
    monkeypatch.setattr(widgets_message_box.myMessageBox, 'exec_', Mock())
    dialog.loadEquationsButtonClicked()
    loaded = [
        dialog.equationsList.topLevelItem(i).text(0)
        for i in range(dialog.equationsList.topLevelItemCount())
    ]
    assert loaded == ['ratio']
    assert details == [
        f'bad: The equation "{attack}" is not allowed: "@" (Python '
        'variables) is not allowed.'
    ]
    widgets_message_box.myMessageBox.exec_.assert_called_once()
    dialog.deleteLater()


def test_saved_categorical_formulas_remain_available(tmp_path, monkeypatch):
    monkeypatch.setattr(measurements, 'acdc_metrics_path', str(tmp_path))
    monkeypatch.setattr(
        measurements, 'combine_metrics_ini_path',
        str(tmp_path / 'combine_metrics.ini')
    )
    saved = config.ConfigParser()
    saved['mixed_channels_equations'] = {
        'selected': 'stage == "G1_phase"',
        'missing': 'unknown == "G1_phase"',
        'with_function': 'log(area) > 1',
        'quoted': '`cell area` > 2',
    }
    measurements.save_common_combine_metrics(saved)
    equations = measurements.get_user_combine_mixed_channels_equations()
    assert equations['selected'] == 'stage == "G1_phase"'
    _, available = measurements.combine_mixed_channels_desc(
        available_cols=['stage', 'area', 'cell area']
    )
    assert set(available) == {'selected', 'with_function', 'quoted'}


def test_saved_channel_less_formulas_expand_exact_tokens(monkeypatch):
    saved = config.ConfigParser()
    saved['equations'] = {}
    saved['channelLess_equations'] = {
        'ratio': '_mean / GFP_mean;_mean'
    }
    monkeypatch.setattr(
        measurements, 'read_saved_user_combine_config', lambda: saved
    )
    _, equations = measurements.channel_combine_metrics_desc('RFP')
    assert equations['RFP_ratio'] == 'RFP_mean / GFP_mean'


def test_saved_channel_specific_categorical_formulas_remain_available(monkeypatch):
    saved = config.ConfigParser()
    saved['equations'] = {'GFP_selected': 'GFP_state == "G1_phase"'}
    saved['channelLess_equations'] = {}
    monkeypatch.setattr(
        measurements, 'read_saved_user_combine_config', lambda: saved
    )
    equations = measurements.get_user_combine_metrics_equations('GFP')
    assert equations['GFP_selected'] == 'GFP_state == "G1_phase"'


def test_measurement_execution_handles_categorical_literals_with_underscores():
    kernel = object.__new__(cli.ComputeMeasurementsKernel)
    kernel.metricsToSkip = {}
    kernel.mixedChCombineMetricsToSkip = []
    position = SimpleNamespace(
        loadedChNames=['GFP'],
        combineMetricsConfig={
            'equations': {},
            'user_path_equations': {},
            'mixed_channels_equations': {
                'selected': 'stage == "G1_phase"',
                'large': '`cell area` > 2',
                'missing': 'unknown_column == "G1_phase"',
            },
        },
    )
    df = pd.DataFrame({
        'stage': ['G1_phase', 'S_phase'],
        'cell area': [1., 3.],
    })
    kernel._add_combined_metrics(position, df)
    assert df['selected'].tolist() == [True, False]
    assert df['large'].tolist() == [False, True]
    assert 'missing' not in df


def test_combined_measurements_from_files_cannot_run_code():
    """#1333: the equations of a Position's `custom_combine_metrics.ini`
    (shared experiment folders) are evaluated by `_df_eval_equation`, where
    `@` names reach its variables (and the `os` module of cli.py). Refused
    equations are reported without traceback, the others still computed."""
    kernel = object.__new__(cli.ComputeMeasurementsKernel)
    kernel.metricsToSkip = {}
    kernel.mixedChCombineMetricsToSkip = []
    logged = []
    kernel.log = lambda message, level='INFO': logged.append(message)
    ini_path = 'Position_1/Images/test_custom_combine_metrics.ini'
    attack = '@df.insert(0, "pwned", 1)'
    position = SimpleNamespace(
        loadedChNames=['ch1'], custom_combine_metrics_path=ini_path,
        combineMetricsConfig={
            'equations': {
                'ch1_combined': attack, 'ch1_double': 'cell_area_pxl * 2'
            },
            'user_path_equations': {}, 'mixed_channels_equations': {},
        },
    )
    df = pd.DataFrame({'cell_area_pxl': [10., 20.]})
    kernel._add_combined_metrics(position, df)
    assert df.columns.tolist() == ['cell_area_pxl', 'ch1_double']
    assert df['ch1_double'].tolist() == [20., 40.]
    message, = logged
    assert attack in message and ini_path in message
    assert '"@" (Python variables) is not allowed' in message

    # Saving from the GUI: reported like a missing input, without traceback
    emitted = []
    worker = SimpleNamespace(
        sigCombinedMetricsMissingColumn=SimpleNamespace(
            emit=lambda *args: emitted.append(args)
        )
    )
    kernel._add_combined_metrics(position, df, saveDataWorker=worker)
    (warning, name), = emitted
    assert name == 'ch1_combined' and attack in warning
    assert 'pwned' not in df


@pytest.mark.parametrize('formula, expected', [
    ('~is_cell_excluded', [True, False, True, True]),
    ('~is_cell_dead & ~is_cell_excluded', [True, False, True, False]),
    ('GFP_mean * ~is_cell_excluded', [1., 0., 3., 4.]),
    ('GFP_mean * (is_cell_excluded == False)', [1., 0., 3., 4.]),
])
def test_main_gui_yes_no_inputs_test_and_save_agree(
        app, monkeypatch, formula, expected
    ):
    """Main GUI "Add combined measurement": the test sees the loaded yes/no
    columns (nullable boolean), the save the Int64 0/1 frames of
    `ComputeMeasurementsKernel.run`. Both must evaluate them as bool, else
    `~` is a bitwise not and saves -1/-2 (regression)."""
    from cellacdc import load
    _patch_small_catalog(monkeypatch)
    loaded = load._parse_loaded_acdc_df(pd.DataFrame({
        'frame_i': [0, 0, 1, 1],
        'Cell_ID': [1, 2, 1, 2],
        'GFP_mean': [1., 2., 3., 4.],
        'is_cell_excluded': [0, 1, 0, 0],
        'is_cell_dead': [0, 0, 0, 1],
    }))
    dialog = dialogs_combine_measurements.CombineMetricsEquationDialog(
        ['GFP'], False, False, acdc_df=loaded, saveToConfig=False
    )
    dialog.newColNameLineEdit.setText('kept')
    dialog.formulaEditWidget.setText(formula)
    dialog.test_cb()
    assert dialog.okButton.isEnabled(), dialog.statusLabel.text()
    tested = dialog.evaluateEquation(dialog.getTestData(), formula)
    dialog.deleteLater()

    # Save: per-frame cast of `ComputeMeasurementsKernel.run`, then concat
    frames = [
        load.pd_bool_and_float_to_int_to_str(
            loaded.loc[frame_i].copy(), inplace=False, colsToCastInt=[]
        )
        for frame_i in (0, 1)
    ]
    saved = pd.concat(frames, keys=[0, 1], names=['frame_i', 'Cell_ID'])
    assert str(saved['is_cell_excluded'].dtype) == 'Int64'
    kernel = object.__new__(cli.ComputeMeasurementsKernel)
    kernel.metricsToSkip = {}
    kernel.mixedChCombineMetricsToSkip = []
    position = SimpleNamespace(
        loadedChNames=['GFP'],
        combineMetricsConfig={
            'equations': {}, 'user_path_equations': {},
            'mixed_channels_equations': {'kept': formula},
        },
    )
    kernel._add_combined_metrics(position, saved)
    assert saved['kept'].tolist() == expected
    assert tested.tolist() == expected
    # The saved yes/no columns are not changed
    assert str(saved['is_cell_excluded'].dtype) == 'Int64'
    assert saved['is_cell_excluded'].tolist() == [0, 1, 0, 0]
