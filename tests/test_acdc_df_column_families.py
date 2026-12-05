"""Families of the acdc_df columns that segmentation edits make wrong and
the value-based "has data" rule (`myutils.table_utils`:
`value_has_data`, `acdc_df_column_families`, `acdc_df_data_families`,
`clean_loaded_frame_acdc_df`), used by the main GUI's
`guiWin.warnEditingWithCca_df` / `removeDataFromFrame`.

Fill values are no data: `store_data` reindexes with 0 for added IDs,
saving writes 0 into `is_single_mother_bud_annotation`, loading fills NaN
with 0 in tables with cell cycle columns and CSV reading mixes NaN, 0.0
and '0' in text columns (e.g. `phase`).
"""
import numpy as np
import pandas as pd
import pytest

from cellacdc.myutils import table_utils
from cellacdc.trackers.CellACDC_normal_division import (
    CellACDC_normal_division_tracker as normal_division_tracker
)

pytestmark = pytest.mark.gui

NO_DATA_VALUES = [
    np.nan, None, pd.NA, pd.NaT, 0, 0.0, -0.0, False, np.False_, np.int64(0),
    np.float32(0), '', '0', '0.0', 'False', ' false ', 'nan', 'NaN', 'None',
    '<NA>',
]
DATA_VALUES = [
    1, -1, 0.5, True, np.True_, np.int64(3), 'True', 'G1', 'S Early',
    (1, 2), pd.Timestamp('2026-01-01'),
]


def test_value_has_data_rule():
    assert [table_utils.value_has_data(v) for v in NO_DATA_VALUES] == (
        [False]*len(NO_DATA_VALUES)
    )
    assert [table_utils.value_has_data(v) for v in DATA_VALUES] == (
        [True]*len(DATA_VALUES)
    )


def _frame(**columns):
    n = len(next(iter(columns.values())))
    df = pd.DataFrame(columns, index=pd.Index(range(1, n + 1), name='Cell_ID'))
    return df


@pytest.mark.parametrize('values, expected', [
    # Fill values of every dtype: no data
    (pd.Series([np.nan, 0.0, 0.0]), []),
    (pd.Series([0, 0, 0]), []),
    (pd.Series([False, False, False]), []),
    (pd.Series([np.nan, 0.0, '0'], dtype=object), []),  # the 'phase' column
    (pd.Series(['', 'False', None], dtype=object), []),
    (pd.Series([pd.NA, 0, 0], dtype='Int64'), []),
    (pd.Series([pd.NA, False, False], dtype='boolean'), []),
    # Data
    (pd.Series([np.nan, 0.5, 0.0]), ['measurements']),
    (pd.Series([False, True, False]), ['measurements']),
    (pd.Series([np.nan, 'G1', '0'], dtype=object), ['measurements']),
    (pd.Series(['a', 'b', 'a'], dtype='category'), ['measurements']),
    (pd.Series([pd.NA, True, False], dtype='boolean'), ['measurements']),
    # Yes/no annotations stored as numbers: custom annotations
    (pd.Series([0, 1, 0]), ['custom_annotations']),
    (pd.Series([np.nan, 1.0, 0.0]), ['custom_annotations']),
    (pd.Series([pd.NA, 1, 0], dtype='Int64'), ['custom_annotations']),
    (pd.Series([0, 2, 0]), ['measurements']),
])
def test_data_of_one_column_by_dtype(values, expected):
    df = _frame(is_cell_dead=[False]*3, col=list(values))
    df['col'] = values.to_numpy() if values.dtype == object else values.values
    assert table_utils.acdc_df_data_families(df) == expected


# Columns of a real table (measurements viewer outputs included)
USER_COLUMNS = {
    'basic': [
        'is_cell_dead', 'is_cell_excluded', 'was_manually_edited',
        'x_centroid', 'y_centroid', 'time_seconds', 'time_minutes',
    ],
    'ignored': [
        'basename', 'disappears_before_end',
        'number_of_objects_in_entire_video', 'number_of_objects_per_frame',
        'strain',
    ],
    'cca': [
        'cell_cycle_stage', 'generation_num', 'relative_ID', 'emerg_frame_i',
        'is_history_known', 'is_single_mother_bud_annotation',
        'end_of_cell_cycle_frame_i', 'generation_num_relID',
    ],
    'lineage': [
        'Cell_ID_tree', 'generation_num_tree', 'parent_ID_tree',
        'root_ID_tree', 'sister_ID_tree', 'sister_ID_tree_1',
    ],
    'custom_annotations': ['Bud', 'Arrested', 'Excluded'],
    'measurements': [
        'GFP_mean', 'cell_area_pxl', 'euler_number', 'velocity_um',
        'GFP_mean_bkgr_corrected', 'GFP_fucci', 'GFP_ramp',
        'timepoint_G1_S', 'phase', 'phase_G1', 'measurements_viewer_visited',
        'measuremnets_viewer_visited', 'fucci_crossing', 'unknown_text',
    ],
}


def _user_frame(with_cca=True):
    n = 4
    df = _frame(is_cell_dead=[False]*n)
    for col in USER_COLUMNS['basic']:
        df[col] = 0
    df['basename'] = 'exp_'
    df['disappears_before_end'] = 1
    df['number_of_objects_in_entire_video'] = 7
    df['number_of_objects_per_frame'] = 4
    df['strain'] = 'wt'
    df['cell_cycle_stage'] = 'G1'
    df['generation_num'] = 2
    df['relative_ID'] = -1
    df['emerg_frame_i'] = 0
    df['is_history_known'] = True
    df['is_single_mother_bud_annotation'] = 0
    df['end_of_cell_cycle_frame_i'] = np.nan
    df['generation_num_relID'] = np.nan
    df['Cell_ID_tree'] = [1, 2, 3, 4]
    df['generation_num_tree'] = 1
    df['parent_ID_tree'] = -1
    df['root_ID_tree'] = [1, 2, 3, 4]
    df['sister_ID_tree'] = -1
    df['sister_ID_tree_1'] = -1
    df['Bud'] = [0.0, 0.0, 2.0, 0.0]  # main GUI custom annotation
    df['Arrested'] = [0, 1, 0, 0]  # measurements viewer custom annotation
    df['Excluded'] = 0
    df['GFP_mean'] = [10.0, 0.0, 12.0, 13.0]
    df['cell_area_pxl'] = [100, 120, 80, 90]
    df['euler_number'] = 1  # int 0/1, but a standard measurement
    df['velocity_um'] = [0.0, 1.5, np.nan, 0.0]
    df['GFP_mean_bkgr_corrected'] = [1.2, 0.0, 1.1, 1.3]
    df['GFP_fucci'] = [0.1, 0.2, 0.3, 0.4]
    df['GFP_ramp'] = [0.0, 2.0, 0.0, 0.0]
    df['timepoint_G1_S'] = [False, True, False, False]
    df['phase'] = np.array(['G1', 0.0, '0', np.nan], dtype=object)
    df['phase_G1'] = True
    df['measurements_viewer_visited'] = False
    df['measuremnets_viewer_visited'] = True
    df['fucci_crossing'] = [False, True, False, False]
    df['unknown_text'] = 'x'
    if not with_cca:
        df = df.drop(columns=[
            col for col in USER_COLUMNS['cca']
            if col not in table_utils.LINEAGE_TREE_SHARED_CCA_COLS
        ])
    return df


def test_column_families_of_a_real_table():
    df = _user_frame()
    families = table_utils.acdc_df_column_families(
        df, custom_annot_cols=['Bud'], channels=['GFP'],
        ignored_cols=['strain']
    )
    for family, cols in USER_COLUMNS.items():
        assert sorted(families[family]) == sorted(cols), family
    assert sum(len(cols) for cols in families.values()) == len(df.columns)
    assert table_utils.acdc_df_data_families(
        df, custom_annot_cols=['Bud'], channels=['GFP'], ignored_cols=['strain']
    ) == list(table_utils.ACDC_DF_DATA_FAMILIES)


def test_shared_columns_are_lineage_without_cell_cycle_stage():
    df = _user_frame(with_cca=False)
    families = table_utils.acdc_df_column_families(df)
    assert set(table_utils.LINEAGE_TREE_SHARED_CCA_COLS) & set(df.columns)
    for col in table_utils.LINEAGE_TREE_SHARED_CCA_COLS:
        if col in df.columns:
            assert col in families['lineage']
    assert families['cca'] == []


def test_basic_and_bookkeeping_columns_never_count():
    df = _user_frame()
    keep = USER_COLUMNS['basic'] + USER_COLUMNS['ignored']
    df = df[keep]
    df['is_cell_dead'] = True
    df['x_centroid'] = 5
    assert table_utils.acdc_df_data_families(df, ignored_cols=['strain']) == []
    # Without the additional metadata key the column is data
    assert table_utils.acdc_df_data_families(df) == ['measurements']


def test_cell_cycle_counts_only_through_the_stage():
    df = _frame(is_cell_dead=[False]*2)
    df['cell_cycle_stage'] = np.nan
    df['relative_ID'] = -1
    df['generation_num'] = 2
    df['is_single_mother_bud_annotation'] = 0
    assert table_utils.acdc_df_data_families(df) == []
    df['cell_cycle_stage'] = ['G1', np.nan]
    assert table_utils.acdc_df_data_families(df) == ['cca']
    df = df.drop(columns='cell_cycle_stage')
    assert table_utils.acdc_df_data_families(df) == []


@pytest.mark.parametrize('generation', [np.nan, 0])
def test_lineage_counts_only_through_the_generation(generation):
    df = _frame(is_cell_dead=[False]*2)
    df['generation_num_tree'] = generation
    df['parent_ID_tree'] = -1
    df['root_ID_tree'] = [1, 2]
    df['emerg_frame_i'] = 3
    df['is_history_known'] = True
    assert table_utils.acdc_df_data_families(df) == []
    # Same rule as the lineage tree
    assert not normal_division_tracker.has_lineage_tree_values(df)
    df.loc[2, 'generation_num_tree'] = 2
    assert table_utils.acdc_df_data_families(df) == ['lineage']
    assert normal_division_tracker.has_lineage_tree_values(df)


def test_block_fast_path_matches_the_public_api(monkeypatch):
    df = _user_frame()
    df['Int'] = pd.array([1, pd.NA, 0, 0], dtype='Int64')
    df['bool_na'] = pd.array([pd.NA, True, False, False], dtype='boolean')
    df['when'] = pd.to_datetime(['2026-01-01', None, None, None])
    df['cat'] = pd.Categorical(['a', None, 'b', 'a'])
    df['empty'] = np.nan
    cols = list(df.columns)
    fast = table_utils._columns_info(df, cols)
    monkeypatch.setattr(table_utils, '_USE_BLOCKS', False)
    assert table_utils._numpy_blocks(df) is None
    public = table_utils._columns_info(df, cols)
    assert fast == public
    assert fast[0]['Int'] and fast[1]['Int']
    assert not fast[0]['empty']


def test_clean_loaded_frame_acdc_df():
    df = _frame(
        is_cell_dead=[False, True], is_cell_excluded=[False, False],
        z_centroid=[np.nan, np.nan],
    )
    df['GFP_mean'] = np.nan
    df['GFP_ramp'] = [0.0, np.nan]
    df['timepoint_Bud'] = np.array([True, False], dtype=object)
    df['basename'] = np.nan
    # Lineage tree columns: dropped only as a whole family
    df['generation_num_tree'] = np.nan
    df['sister_ID_tree_1'] = [-1, np.nan]
    df['MyAnnot'] = [np.nan, 1.0]

    cleaned = table_utils.clean_loaded_frame_acdc_df(
        df, custom_annot_cols=['MyAnnot']
    )

    assert list(cleaned.columns) == [
        'is_cell_dead', 'is_cell_excluded', 'z_centroid', 'GFP_ramp',
        'timepoint_Bud', 'generation_num_tree', 'sister_ID_tree_1', 'MyAnnot'
    ]
    assert cleaned['timepoint_Bud'].dtype == bool
    assert cleaned['MyAnnot'].tolist() == [0, 1]

    df['sister_ID_tree_1'] = np.nan
    cleaned = table_utils.clean_loaded_frame_acdc_df(df)
    assert 'generation_num_tree' not in cleaned.columns
    assert 'sister_ID_tree_1' not in cleaned.columns
    assert 'MyAnnot' in cleaned.columns  # not all NaN


def _user_frame_variants():
    """Tables whose custom annotations are found (or not) through a column
    of each kind: named, integers 0/1, floats 0/1/NaN, none."""
    named = _user_frame()
    integers = _user_frame().drop(columns='Bud')
    floats = _user_frame(with_cca=False).drop(columns=['Bud', 'Arrested'])
    floats['Excluded'] = [0.0, 1.0, np.nan, 0.0]
    floats['phase'] = 'G1'
    unannotated = _user_frame().drop(columns='Bud')
    unannotated['Arrested'] = 0
    none = _user_frame(with_cca=False).drop(
        columns=['Bud', 'Arrested', 'Excluded']
    )
    return [named, integers, floats, unannotated, none]


@pytest.mark.parametrize('use_blocks', [True, False])
def test_families_checked_alone_are_found_as_in_the_full_check(
        monkeypatch, use_blocks
    ):
    """Without 'measurements' the check leaves out the standard
    measurements and the columns without numbers (they can never be
    custom annotations): every subset of families finds what the full
    check finds."""
    monkeypatch.setattr(table_utils, '_USE_BLOCKS', use_blocks)
    families = table_utils.ACDC_DF_DATA_FAMILIES
    subsets = [
        [family for i, family in enumerate(families) if mask >> i & 1]
        for mask in range(1, 2**len(families))
    ]
    kwargs = dict(custom_annot_cols=['Bud'], channels=['GFP'])
    for df in _user_frame_variants():
        full = table_utils.acdc_df_data_families(df, **kwargs)
        for subset in subsets:
            found = table_utils.acdc_df_data_families(df, subset, **kwargs)
            assert found == [family for family in full if family in subset]


def test_blank_data_families_from_frames():
    """Columns of each family NaN from its frame on (the autosave leaves
    the removed data out of the columns taken from the saved table)."""
    frames = [_user_frame(), _user_frame()]
    df = pd.concat(frames, keys=[0, 1], names=['frame_i'])
    kwargs = dict(
        custom_annot_cols=['Bud'], channels=['GFP'], ignored_cols=['strain']
    )
    families = table_utils.acdc_df_column_families(df, **kwargs)

    blanked = table_utils.blank_data_families_from_frames(
        df, {'measurements': 1, 'cca': 0}, **kwargs
    )

    for col in df.columns:
        if col in families['cca']:
            assert blanked[col].isna().all(), col
        elif col in families['measurements']:
            assert blanked.loc[1, col].isna().all(), col
            pd.testing.assert_series_equal(
                blanked.loc[0, col], df.loc[0, col], check_dtype=False
            )
        else:
            # Custom annotations are told apart from measurements by value
            assert blanked[col].equals(df[col]), col
    assert blanked.index.equals(df.index)
    assert table_utils.blank_data_families_from_frames(df, {}) is df
