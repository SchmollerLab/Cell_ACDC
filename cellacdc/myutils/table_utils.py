"""Helpers for acdc_output tables (acdc_df) and other DataFrames: base and
empty tables (also the base cell cycle table getBaseCca_df), the rows of
the single mother-bud pair tool that no longer describe their cells
(outdated_moth_bud_pairs_IDs), checked
index resets, the per-frame stored-data dict, the default segmInfo
table, natural sorting of acdc_df columns, converting Cell Tracking
Challenge tracking output to an acdc_df, counting the objects of a
Position (count_objects_and_init_rps) and checking that the files saved
with a segmentation file belong to it (verify_acdc_df_segm,
verify_add_data_segm_proximity), and the column families of the data
that segmentation edits make wrong (acdc_df_column_families,
acdc_df_data_families, value_has_data, clean_loaded_frame_acdc_df,
blank_data_families_from_frames, acdc_df_family_kwargs; used by the main
GUI's guiWin.warnEditingWithCca_df and its autosave), moving the centroids
of a cropped table (shift_xy_centroids). Plugin API:
df_ctc_to_acdc_df, checked_reset_index, checked_reset_index_Cell_ID.
"""
from typing import TYPE_CHECKING, Iterable
import functools
import os
import numpy as np
from natsort import natsorted
from tqdm import tqdm
from cellacdc import default_index_cols, lineage_tree_cols, cca_df_colnames
from . import model_modules as myutils_models
import pandas as pd
import skimage
import skimage.io
import skimage.measure

if TYPE_CHECKING:
    from cellacdc import load


def getBaseCca_df(IDs, with_tree_cols=False):
    return myutils_models.getBaseCca_df(IDs, with_tree_cols=with_tree_cols)


def outdated_moth_bud_pairs_IDs(moth_bud_pairs_cca, cca_df):
    """IDs whose rows recorded by the main GUI's "Annotate one mother-bud
    pair at the time" tool for a frame (`moth_bud_pairs_cca`) no longer
    describe the cell in `cca_df`, the cell cycle table of the same frame
    built from the previous frame by the normal annotation.

    The tool never changes the relative of the pair's cells: it records
    their stage and generation number (division). A cell is outdated if
    in `cca_df` it has another relative (a new bud after the division
    recorded by the tool, a bud assigned to another mother, unknown
    history, ...) or a higher generation number (a division annotated
    without the tool). Cells that are not in `cca_df` are not outdated.

    Parameters
    ----------
    moth_bud_pairs_cca : pd.DataFrame
        Recorded rows (index Cell_ID, cell cycle columns).
    cca_df : pd.DataFrame
        Cell cycle table of the frame (index Cell_ID).

    Returns
    -------
    list of int
        The outdated IDs, in the order of `moth_bud_pairs_cca`.
    """
    IDs = moth_bud_pairs_cca.index.intersection(cca_df.index, sort=False)
    if IDs.empty:
        return []

    recorded = moth_bud_pairs_cca.loc[IDs]
    current = cca_df.loc[IDs]

    def _numbers(df, col):
        return pd.to_numeric(df[col], errors='coerce').to_numpy(dtype=float)

    other_relative = (
        _numbers(recorded, 'relative_ID') != _numbers(current, 'relative_ID')
    )
    generation_behind = (
        _numbers(recorded, 'generation_num')
        < _numbers(current, 'generation_num')
    )
    outdated = other_relative | generation_behind
    return [int(ID) for ID in IDs[outdated]]


def _copy_with_own_index(df):
    # Copy that shares no index cache with `df` (see
    # `measurements_viewer.viewer_utils.copy_for_thread`), flat index only
    copied = df.copy()
    copied.index = pd.Index(
        df.index.to_numpy(copy=True), dtype=df.index.dtype, name=df.index.name
    )
    return copied


def add_moth_bud_pairs_cca(acdc_df, moth_bud_pairs_cca, keep_pairs=True):
    """Copy of the table of one frame to save, with the rows recorded by the
    main GUI's "Annotate one mother-bud pair at the time" tool for the frame
    (`moth_bud_pairs_cca`, None if there are none).

    The tables of frames annotated in the "Cell cycle analysis" mode (no
    NaN in `cell_cycle_stage`) are saved as they are: they hold the
    annotation of the pair's cells. In the other frames (annotated only for
    the pair, by the tool), with `keep_pairs` the recorded rows are written
    and flagged in `is_single_mother_bud_annotation` (loading turns them
    back into recorded rows, `guiWin.initSingleMotherBudPairPartialCcaInfo`),
    else their cell cycle values are removed, so that the frame is not
    saved as annotated ("Save only fully annotated frames").

    Safe to call from a saving thread while the GUI keeps using both
    tables: the copies get their own index (`DataFrame.copy` shares the
    index's lazily built hash engine, which is not thread safe).

    Parameters
    ----------
    acdc_df : pd.DataFrame
        Table of the frame (index Cell_ID). Not modified.
    moth_bud_pairs_cca : pd.DataFrame or None
        Rows recorded by the tool for the frame. Not modified.
    keep_pairs : bool, optional
        Save the recorded rows (True) or not (False). Default is True.

    Returns
    -------
    pd.DataFrame
        The table to save, with the column `is_single_mother_bud_annotation`.
    """
    acdc_df = _copy_with_own_index(acdc_df)
    acdc_df['is_single_mother_bud_annotation'] = 0
    if moth_bud_pairs_cca is None or moth_bud_pairs_cca.empty:
        return acdc_df

    moth_bud_pairs_cca = _copy_with_own_index(moth_bud_pairs_cca)
    has_cca = 'cell_cycle_stage' in acdc_df.columns
    if has_cca and acdc_df['cell_cycle_stage'].notna().all():
        return acdc_df

    # Without the rows of IDs that are not in the frame
    idx = moth_bud_pairs_cca.index.intersection(acdc_df.index, sort=False)
    if keep_pairs:
        acdc_df.loc[idx, cca_df_colnames] = (
            moth_bud_pairs_cca.loc[idx, cca_df_colnames]
        )
        if acdc_df['cell_cycle_stage'].isna().any():
            acdc_df.loc[idx, 'is_single_mother_bud_annotation'] = 1
    elif has_cca:
        cols = [col for col in cca_df_colnames if col in acdc_df.columns]
        acdc_df.loc[idx, cols] = np.nan

    return acdc_df


def check_file_time_proximity(file1, file2, max_seconds=300, logger_func=print):
    if not os.path.isfile(file1):
        return False
    
    if not os.path.isfile(file2):
        return False
    
    mtime1 = os.path.getmtime(file1)
    mtime2 = os.path.getmtime(file2)
    
    if abs(mtime1 - mtime2) <= max_seconds:
        return True
    else:
        logger_func(f'Warning: The files "{file1}" and "{file2}" were not saved within {max_seconds} seconds of each other.')
        return False

def verify_acdc_df_segm(posData: 'load.loadData', logger_func=print):
    if posData.segmMetadata is None:
        return None
    segm_info = posData.segmMetadata[os.path.basename(posData.segm_npz_path)]
    imgs_folder = posData.images_path
    csv_name = segm_info['acdc_df_segm'] if 'acdc_df_segm' in segm_info else None
    if csv_name is None:
        return None
    csv_filepath = os.path.join(imgs_folder, csv_name)
    
    # verify that that both files exist and are within the allowed time proximity
    success = check_file_time_proximity(
        posData.segm_npz_path, csv_filepath, max_seconds=120, logger_func=logger_func
    )
    if not success:
        return None
    
    return csv_filepath

def verify_add_data_segm_proximity(posData: 'load.loadData', logger_func=print):
    segm_path = posData.segm_npz_path
    segm_filename = os.path.basename(segm_path).replace('.npz', '')
    add_data_folder = os.path.join(posData.images_path, segm_filename)
    
    centroids_path = os.path.join(add_data_folder, 'centroids.pkl')
    # IDs_path = os.path.join(add_data_folder, 'IDs.pkl')
    centroids_IDs_exact_path = os.path.join(add_data_folder, 'centroids_IDs_exact.pkl')
    # ID_to_idx_path = os.path.join(add_data_folder, 'ID_to_idx.pkl')
    
    ok = [True] * 2
    for idx, file in enumerate([centroids_path, centroids_IDs_exact_path]):
        success = check_file_time_proximity(
            segm_path, file, max_seconds=120, logger_func=logger_func
        )
        if not success:
            ok[idx] = False
            
    return {
        'centroids': centroids_path if ok[0] else None,
        # 'IDs': IDs_path if ok[1] else None,
        'centroids_IDs_exact': centroids_IDs_exact_path if ok[1] else None,
        # 'ID_to_idx': ID_to_idx_path if ok[3] else None,
    }


# WARNING: this function has been attempted to be optimized by
#    parallelization, loading data from last session
# The main bottleneck seams to be the rp creation (not even for example getting the IDs or centorids)
# Total time spend optimising here
#     >5 hrs
# please update this if you try to optimize again
def count_objects_and_init_rps(posData: 'load.loadData', logger_func=print):
    from cellacdc import regionprops
    
    allIDs = set()

    segm_data = posData.segm_data
    if not np.any(segm_data):
        allIDs = []
        return allIDs, posData
    
    logger_func('Counting total number of segmented objects...')
    pbar = tqdm(total=len(segm_data), ncols=100)
    for i, lab in enumerate(segm_data):
        posData.allData_li[i] = get_empty_stored_data_dict()
        rp = regionprops.acdcRegionprops(lab)
        IDs = rp.IDs_set      
        posData.allData_li[i]['regionprops'] = rp
        allIDs.update(IDs)
        pbar.update()
    pbar.close()
    return allIDs, posData


def natsort_acdc_columns(
        columns: Iterable[str], 
        prepend_default_index_cols=True
    ):
    sorted_cols = natsorted(columns, key=str.casefold)
    if not prepend_default_index_cols:
        return sorted_cols
    
    cols_to_prepend = []
    for col in default_index_cols:
        if col not in sorted_cols:
            continue
        
        sorted_cols.remove(col)
        cols_to_prepend.append(col)
    
    sorted_cols = [*cols_to_prepend, *sorted_cols]
    return sorted_cols


def checked_reset_index(df):
    if df.index.names is None or df.index.names == [None]:
        return df.reset_index(drop=True)
    else:
        return df.reset_index()

def checked_reset_index_Cell_ID(df):
    if df.index.names == ['Cell_ID']:
        return df
    df = checked_reset_index(df)
    return df.set_index('Cell_ID')


def lineage_tree_columns(df):
    """Lineage tree columns of a table: `cellacdc.lineage_tree_cols` plus
    the extra sister columns `sister_ID_tree_<i>` of divisions with more
    than one sister.

    `LINEAGE_TREE_SHARED_CCA_COLS` are not included (they are also cell
    cycle columns).

    Parameters
    ----------
    df : pd.DataFrame or None

    Returns
    -------
    list of str
        The columns present in `df`, in table order.
    """
    if df is None:
        return []
    return [
        col for col in df.columns
        if col in lineage_tree_cols or str(col).startswith('sister_ID_tree')
    ]


# Columns of `cellacdc.cca_df_colnames` that the lineage tree also writes
# (`normal_division_lineage_tree.add_new_frame`). In frames without
# `cell_cycle_stage` they belong to the lineage tree annotations.
LINEAGE_TREE_SHARED_CCA_COLS = (
    'emerg_frame_i', 'division_frame_i', 'is_history_known'
)

# Data of an acdc_df after a segmentation edit (main GUI,
# `guiWin.warnEditingWithCca_df` / `removeDataFromFrame`). Every column
# belongs to one family (`acdc_df_column_families`):
#
# * 'basic': kept by every removal, never counted as data.
# * 'ignored': bookkeeping written again by saving (from the segmentation or
#   the metadata, plus the additional metadata keys passed by the caller):
#   never removed and never counted, else every edit after a save would ask.
# * 'cca': cell cycle annotations, counted only through `cell_cycle_stage`
#   (the other columns hold defaults).
# * 'lineage': lineage tree annotations (`lineage_tree_columns`, plus
#   `LINEAGE_TREE_SHARED_CCA_COLS` in tables without `cell_cycle_stage`),
#   counted only through `generation_num_tree` (not NaN and not 0, as
#   `lineage_tree_values_mask` of the normal division tracker).
# * 'custom_annotations': the main GUI's custom annotations (names passed
#   by the caller) and other yes/no annotations stored as numbers 0/1
#   (e.g. those of the measurements viewer), see `acdc_df_column_families`.
# * 'measurements': every other column (measurements, combined and
#   processed measurements, every measurements viewer output, unknown
#   columns).
BASIC_ACDC_DF_COLS = (
    'frame_i', 'Cell_ID', 'time_seconds', 'time_minutes', 'time_hours',
    'is_cell_dead', 'is_cell_excluded', 'was_manually_edited',
    'x_centroid', 'y_centroid', 'z_centroid',
)
BOOKKEEPING_ACDC_DF_COLS = ('basename', 'disappears_before_end')
BOOKKEEPING_ACDC_DF_PREFIXES = ('number_of_objects_',)
# Cell cycle columns besides `cellacdc.cca_df_colnames`
DERIVED_CCA_COLS = (
    'is_single_mother_bud_annotation', 'end_of_cell_cycle_frame_i',
    'generation_num_relID',
)
ACDC_DF_DATA_FAMILIES = (
    'cca', 'lineage', 'custom_annotations', 'measurements'
)
ACDC_DF_DATA_FAMILY_NAMES = {
    'cca': 'cell cycle annotations',
    'lineage': 'lineage tree annotations',
    'custom_annotations': 'custom annotations',
    'measurements': (
        'measurements and data derived from them (e.g. measurements viewer '
        'time points and phases)'
    ),
}
# Families that an edit makes wrong, by kind of edit: 'ids' (objects added,
# deleted or relabelled), 'shape' (masks changed, IDs kept), 'annotations'
# (annotations changed, e.g. "Annotate ID as dead")
EDIT_SCOPE_FAMILIES = {
    'ids': ACDC_DF_DATA_FAMILIES,
    'shape': ('measurements',),
    'annotations': ('cca', 'lineage'),
}
# Texts that are no data (`value_has_data`), compared stripped and lower case
_EMPTY_TEXTS = frozenset(('', '0', '0.0', 'false', 'nan', 'none', '<na>'))


def value_has_data(value):
    """Whether one value of an acdc_df counts as data.

    Fill values are no data: `store_data` reindexes with 0 for added IDs,
    saving writes 0 into `is_single_mother_bud_annotation`, loading fills
    NaN with 0 in tables with cell cycle columns and CSV reading mixes NaN,
    0.0 and '0' in text columns.

    * bool: True
    * number: not NaN and not 0
    * text: unless empty, '0', '0.0', 'false', 'nan', 'none' or '<na>'
      (stripped, any case)
    * None, NaN, pd.NA, NaT: no data; any other object is data.
    """
    if value is None or value is pd.NA or value is pd.NaT:
        return False
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        # NaN is the only value not equal to itself
        return bool(value == value and value != 0)
    if isinstance(value, str):
        return value.strip().lower() not in _EMPTY_TEXTS
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    return True


def _dtype_group(dtype):
    # numpy and pandas extension dtypes (nullable Int64, boolean, ...)
    kind = getattr(dtype, 'kind', 'O')
    return {'b': 'bool', 'i': 'int', 'u': 'int', 'f': 'float'}.get(
        kind, 'object'
    )


def _object_values_have_data(values):
    values = np.asarray(values, dtype=object)
    try:
        _, uniques = pd.factorize(values)
    except TypeError:
        # Unhashable values (e.g. arrays)
        uniques = values
    return any(value_has_data(value) for value in uniques)


def _numeric_columns_info(arr, group):
    # `arr`: rows x columns of one dtype group ('bool', 'int' or 'float')
    if group == 'bool':
        return arr.any(axis=0), np.zeros(arr.shape[1], dtype=bool)
    if arr.dtype.kind != 'f':
        arr = arr.astype(float)
    valid = ~np.isnan(arr)
    has = (valid & (arr != 0)).any(axis=0)
    is_zero_one = (~valid | (arr == 0) | (arr == 1)).all(axis=0)
    if group == 'float':
        is_zero_one &= (arr == 1).any(axis=0)
    return has, is_zero_one


# Read the numpy blocks of the tables directly (`_columns_info`): the check
# runs on every segmentation edit over every later frame, and selecting the
# columns of each table costs more than the check itself. False uses only
# the public pandas API (same results, `tests/test_acdc_df_column_families.py`)
_USE_BLOCKS = True


def _numpy_blocks(df):
    if not _USE_BLOCKS:
        return None
    try:
        return [
            (block.values, block.mgr_locs.as_array)
            for block in df._mgr.blocks
        ]
    except Exception:
        return None


@functools.lru_cache(maxsize=256)
def _column_positions(columns):
    # {column: position} of a table's columns (`tuple(df.columns)`)
    return {col: pos for pos, col in enumerate(columns)}


def _columns_info(df, cols, numbers_only=()):
    """Per column of `cols` (unique names of `df`): whether it has data
    (`value_has_data`) and whether it can be a yes/no annotation stored as
    a number: an integer column (not bool) whose values are only 0 or 1
    (NaN allowed for nullable integers), or a float column whose values
    are only 0, 1 or NaN with at least one 1 (a float column of only 0 or
    NaN holds no data, e.g. a measurement filled by `store_data`).
    Vectorized per dtype group (the check runs on every edit).

    The columns of `cols` that are also in `numbers_only` are checked only
    if they hold numbers (int or float): bool and other columns among them
    are left out of the results, without reading their values (for callers
    that look only for yes/no annotations stored as numbers)."""
    names = tuple(df.columns)
    pos_of = _column_positions(names)
    positions = [pos_of[col] for col in cols]
    wanted = np.zeros(len(names), dtype=bool)
    wanted[positions] = True
    numbers_only_mask = None
    if numbers_only:
        numbers_only_mask = np.zeros(len(names), dtype=bool)
        numbers_only_mask[[
            pos_of[col] for col in numbers_only if col in pos_of
        ]] = True
    has_data = {}
    zero_one = {}
    other_positions = []
    blocks = _numpy_blocks(df)
    if blocks is None:
        other_positions = positions
    else:
        for values, locs in blocks:
            idx = np.flatnonzero(wanted[locs])
            if not len(idx):
                continue
            is_numpy_2D = (
                isinstance(values, np.ndarray) and values.ndim == 2
                and values.dtype.kind in 'biufO'
            )
            if not is_numpy_2D:
                other_positions.extend(locs[idx].tolist())
                continue
            kind = values.dtype.kind
            if numbers_only_mask is not None and kind in 'bO':
                idx = idx[~numbers_only_mask[locs[idx]]]
                if not len(idx):
                    continue
            if kind == 'O':
                for i, pos in zip(idx.tolist(), locs[idx].tolist()):
                    has_data[names[pos]] = _object_values_have_data(values[i])
                    zero_one[names[pos]] = False
                continue
            arr = values if len(idx) == len(locs) else values[idx]
            has, is_zero_one = _numeric_columns_info(
                arr.T, _dtype_group(values.dtype)
            )
            for pos, col_has, col_zero_one in zip(
                    locs[idx].tolist(), has.tolist(), is_zero_one.tolist()
                ):
                has_data[names[pos]] = col_has
                zero_one[names[pos]] = col_zero_one

    if not other_positions:
        return has_data, zero_one

    dtypes = df.dtypes.to_numpy()
    groups = {}
    for pos in other_positions:
        group = _dtype_group(dtypes[pos])
        if (
                numbers_only_mask is not None and numbers_only_mask[pos]
                and group not in ('int', 'float')
            ):
            continue
        groups.setdefault(group, []).append(pos)
    for group, group_positions in groups.items():
        if group == 'object':
            for pos in group_positions:
                values = df.iloc[:, pos].to_numpy()
                has_data[names[pos]] = _object_values_have_data(values)
                zero_one[names[pos]] = False
            continue
        sub_df = df.iloc[:, group_positions]
        if group == 'bool':
            arr = sub_df.to_numpy(dtype=bool, na_value=False)
        else:
            arr = sub_df.to_numpy(dtype=float, na_value=np.nan)
        has, is_zero_one = _numeric_columns_info(arr, group)
        for pos, col_has, col_zero_one in zip(
                group_positions, has.tolist(), is_zero_one.tolist()
            ):
            has_data[names[pos]] = col_has
            zero_one[names[pos]] = col_zero_one
    return has_data, zero_one


@functools.lru_cache(maxsize=256)
def _standard_measurement_columns(cols, channels):
    from cellacdc import measurements
    return frozenset(measurements.unselected_measurement_columns(
        cols, channels, selected_cols=[]
    ))


def _unique_columns(df):
    if df.columns.has_duplicates:
        return df.loc[:, ~df.columns.duplicated()]
    return df


def _sort_columns(columns, custom_annot_cols=None, ignored_cols=()):
    """Families of `columns` decided by their names only: every family of
    `acdc_df_column_families` except that 'custom_annotations' has only
    the names in `custom_annot_cols`, and the key 'generic' holds the
    other columns (custom annotations or measurements, see
    `_split_generic_columns`)."""
    families = _sort_columns_cached(
        tuple(columns), frozenset(custom_annot_cols or ()),
        frozenset(ignored_cols or ())
    )
    return {family: list(cols) for family, cols in families.items()}


@functools.lru_cache(maxsize=256)
def _sort_columns_cached(columns, custom_annot_cols, ignored_cols):
    has_stage = 'cell_cycle_stage' in columns
    basic_cols = set(BASIC_ACDC_DF_COLS)
    cca_cols = set(cca_df_colnames).union(DERIVED_CCA_COLS)
    shared_cols = set(LINEAGE_TREE_SHARED_CCA_COLS)
    families = {
        key: [] for key in (
            'basic', 'ignored', 'cca', 'lineage', 'custom_annotations',
            'generic'
        )
    }
    for col in columns:
        text = str(col)
        if col in basic_cols:
            family = 'basic'
        elif (
                col in ignored_cols or col in BOOKKEEPING_ACDC_DF_COLS
                or text.startswith(BOOKKEEPING_ACDC_DF_PREFIXES)
            ):
            family = 'ignored'
        elif col in shared_cols and not has_stage:
            family = 'lineage'
        elif col in cca_cols:
            family = 'cca'
        elif col in lineage_tree_cols or text.startswith('sister_ID_tree'):
            family = 'lineage'
        elif col in custom_annot_cols:
            family = 'custom_annotations'
        else:
            family = 'generic'
        families[family].append(col)
    return {family: tuple(cols) for family, cols in families.items()}


def _split_generic_columns(df, cols, channels=(), zero_one=None):
    """Custom annotations and measurements among `cols`: integer or float
    columns whose values are only 0, 1 or NaN are custom annotations,
    unless they are standard measurements
    (`measurements.unselected_measurement_columns`)."""
    if not cols:
        return [], []
    if zero_one is None:
        _, zero_one = _columns_info(df, cols)
    candidates = [col for col in cols if zero_one[col]]
    if candidates:
        standard = _standard_measurement_columns(
            tuple(candidates), tuple(ch for ch in channels or () if ch)
        )
        candidates = [col for col in candidates if col not in standard]
    custom_cols = set(candidates)
    return candidates, [col for col in cols if col not in custom_cols]


def acdc_df_column_families(
        df, custom_annot_cols=None, channels=(), ignored_cols=(),
        by_values=True
    ):
    """Sort the columns of an acdc_df (one frame or several) into the
    families of the data that segmentation edits make wrong.

    Parameters
    ----------
    df : pd.DataFrame
        The table (index columns are not considered).
    custom_annot_cols : iterable of str, optional
        The main GUI's custom annotations
        (`loadData.getCustomAnnotColumnNames`): always 'custom_annotations'.
    channels : iterable of str, optional
        Channel names, to recognize standard measurements
        (`measurements.unselected_measurement_columns`).
    ignored_cols : iterable of str, optional
        Further bookkeeping columns, e.g. the keys of
        `loadData.additionalMetadataValues`.
    by_values : bool, optional
        If False, only the names decide (faster): the custom annotations
        not in `custom_annot_cols` are in 'measurements'. For callers that
        treat both families alike. Default is True.

    Returns
    -------
    dict
        {family: list of columns in table order} with the keys 'basic',
        'ignored', 'cca', 'lineage', 'custom_annotations' and
        'measurements'. Other custom annotations are integer columns (not
        bool) whose values are only 0 or 1, or float columns whose values
        are only 0, 1 or NaN with at least one 1, that are no standard
        measurement: yes/no flags stored as bool or text (time points,
        phases, boolean combined measurements) are measurements.
    """
    df = _unique_columns(df)
    families = _sort_columns(df.columns, custom_annot_cols, ignored_cols)
    generic = families.pop('generic')
    if by_values:
        custom_cols, measurement_cols = _split_generic_columns(
            df, generic, channels
        )
    else:
        custom_cols, measurement_cols = [], generic
    all_custom_cols = set(families['custom_annotations']).union(custom_cols)
    families['custom_annotations'] = [
        col for col in df.columns if col in all_custom_cols
    ]
    families['measurements'] = measurement_cols
    return families


def acdc_df_data_families(
        df, families=ACDC_DF_DATA_FAMILIES, custom_annot_cols=None,
        channels=(), ignored_cols=()
    ):
    """Families of `families` (`ACDC_DF_DATA_FAMILIES`) with data in `df`.

    Data are values that `value_has_data` accepts: cell cycle annotations
    count only through `cell_cycle_stage`, lineage tree annotations only
    through `generation_num_tree` (not NaN and not 0), 'basic' and
    'ignored' columns never count. See `acdc_df_column_families` for the
    families and the parameters.

    Returns
    -------
    list of str
        The families with data, in the order of `ACDC_DF_DATA_FAMILIES`.
    """
    wanted = [family for family in ACDC_DF_DATA_FAMILIES if family in families]
    if df is None or not wanted or len(df) == 0:
        return []

    df = _unique_columns(df)
    columns = df.columns
    want_custom = 'custom_annotations' in wanted
    want_measurements = 'measurements' in wanted
    # Columns to check: the anchors of cell cycle and lineage tree
    # annotations (a number in `generation_num_tree` is data when it is not
    # NaN and not 0, as for every column), the main GUI's custom
    # annotations and the other columns
    anchors = []
    if 'cca' in wanted and 'cell_cycle_stage' in columns:
        anchors.append('cell_cycle_stage')
    if 'lineage' in wanted and 'generation_num_tree' in columns:
        anchors.append('generation_num_tree')
    named_custom_cols = []
    generic = []
    numbers_only = ()
    if want_custom or want_measurements:
        sorted_cols = _sort_columns(columns, custom_annot_cols, ignored_cols)
        if want_custom:
            named_custom_cols = sorted_cols['custom_annotations']
        generic = sorted_cols['generic']
        if not want_measurements and generic:
            # Only custom annotations among the other columns: standard
            # measurements (most columns of real tables) and columns not
            # holding numbers never are one (`_split_generic_columns`).
            # Leave them out before checking the values (the check runs on
            # every edit over every later frame)
            standard = _standard_measurement_columns(
                tuple(generic), tuple(ch for ch in channels or () if ch)
            )
            generic = [col for col in generic if col not in standard]
            numbers_only = generic
    has_data, zero_one = _columns_info(
        df, anchors + named_custom_cols + generic, numbers_only=numbers_only
    )

    found = set()
    if has_data.get('cell_cycle_stage', False) and 'cca' in wanted:
        found.add('cca')
    if has_data.get('generation_num_tree', False) and 'lineage' in wanted:
        found.add('lineage')
    if any(has_data[col] for col in named_custom_cols):
        found.add('custom_annotations')
    cols_with_data = [col for col in generic if has_data.get(col)]
    if cols_with_data:
        custom_cols, measurement_cols = _split_generic_columns(
            df, cols_with_data, channels, zero_one=zero_one
        )
        if want_custom and custom_cols:
            found.add('custom_annotations')
        if want_measurements and measurement_cols:
            found.add('measurements')
    return [family for family in wanted if family in found]


def clean_loaded_frame_acdc_df(df, custom_annot_cols=None):
    """Clean the table of one frame copied from the table loaded from file
    (`guiWin._get_data_unvisited`).

    Columns that are all NaN in the frame are dropped (e.g. data removed
    after a segmentation edit, `guiWin.removeDataFromFrame`), else adding
    objects would fill them with 0 (`store_data`). Basic columns are never
    dropped, cell cycle and lineage tree columns only as a whole family
    (their readers expect all of them), the main GUI's custom annotations
    are kept with NaN filled with 0. Finally the dtypes are inferred again:
    blanking turned the bool columns of the whole loaded table into object.

    Parameters
    ----------
    df : pd.DataFrame
        The frame's rows of the loaded table.
    custom_annot_cols : iterable of str, optional
        The main GUI's custom annotations.

    Returns
    -------
    pd.DataFrame
    """
    if df is None or len(df) == 0:
        return df
    df = _unique_columns(df)
    families = _sort_columns(df.columns, custom_annot_cols)
    all_nan = dict(zip(df.columns, df.isna().all(axis=0).to_numpy()))
    to_drop = []
    for family in ('cca', 'lineage'):
        cols = families[family]
        if cols and all(all_nan[col] for col in cols):
            to_drop.extend(cols)
    for col in families['ignored'] + families['generic']:
        if all_nan[col]:
            to_drop.append(col)
    if to_drop:
        df = df.drop(columns=to_drop)
    for col in families['custom_annotations']:
        if df[col].isna().any():
            df[col] = df[col].fillna(0)
    return df.infer_objects()


def acdc_df_family_kwargs(posData):
    """`custom_annot_cols`, `channels` and `ignored_cols` of the family
    helpers for a Position (stub hosts may lack them)."""
    custom_annot_cols = getattr(
        posData, 'getCustomAnnotColumnNames', lambda: None
    )()
    try:
        ignored_cols = tuple(posData.additionalMetadataValues())
    except Exception:
        # Fails without metadata_df
        ignored_cols = ()
    channels = getattr(posData, 'chNames', None) or ()
    return {
        'custom_annot_cols': tuple(custom_annot_cols or ()),
        'channels': tuple(ch for ch in channels if isinstance(ch, str)),
        'ignored_cols': ignored_cols,
    }


def blank_data_families_from_frames(
        df, families_frames, custom_annot_cols=None, channels=(),
        ignored_cols=()
    ):
    """Set the columns of data families to NaN from a frame on.

    Used by `guiWin.removeDataFromFrame` for the table loaded from file and
    by the main GUI's autosave (`AutoSaveWorker._save_acdc_df`): the
    columns it takes from the saved table must not bring back the data
    removed after a segmentation edit since the last save
    (`posData.dataRemovedFromFrame`).

    Parameters
    ----------
    df : pd.DataFrame
        Table of several frames (first index level: frame index).
    families_frames : dict
        {family: first frame} with families of `ACDC_DF_DATA_FAMILIES`:
        the columns of each family (`acdc_df_column_families`) become NaN
        (the main GUI's custom annotations 0) in the rows of the frames
        from its first frame on.
    custom_annot_cols, channels, ignored_cols : optional
        See `acdc_df_column_families`.

    Returns
    -------
    pd.DataFrame
        `df` itself if nothing changed, else a changed copy (rows and
        columns kept).
    """
    if df is None or len(df) == 0 or not families_frames:
        return df
    families = [
        family for family in ACDC_DF_DATA_FAMILIES
        if families_frames.get(family) is not None
    ]
    if not families:
        return df
    # Values decide between custom annotations and measurements only when
    # one of the two is blanked
    by_values = ('custom_annotations' in families) != (
        'measurements' in families
    )
    df = _unique_columns(df)
    column_families = acdc_df_column_families(
        df, custom_annot_cols=custom_annot_cols, channels=channels,
        ignored_cols=ignored_cols, by_values=by_values
    )
    # The main GUI's custom annotations: 0 = not annotated
    named_custom_cols = set(custom_annot_cols or ())
    frames = np.asarray(df.index.get_level_values(0))
    blanked = None
    for family in families:
        cols = column_families[family]
        rows = frames >= families_frames[family]
        if not cols or not rows.any():
            continue
        if blanked is None:
            # Shallow copy: the replaced columns do not change `df`
            blanked = df.copy(deep=False)
        for col in cols:
            blanked[col] = blanked[col].mask(
                rows, 0 if col in named_custom_cols else np.nan
            )
    return df if blanked is None else blanked


def getBaseAcdcDf(rp):
    zeros_list = [0]*len(rp)
    nones_list = [None]*len(rp)
    minus1_list = [-1]*len(rp)
    IDs = [0]*len(rp)
    xx_centroid = [0]*len(rp)
    yy_centroid = [0]*len(rp)
    zz_centroid = [0]*len(rp)
    
    for i, obj in enumerate(rp):
        centroid = obj.centroid
        yc, xc = centroid[-2:]
        IDs[i] = obj.label
        xx_centroid[i] = xc
        yy_centroid[i] = yc
        if len(centroid) == 3:
            zc = centroid[0]
            zz_centroid[i] = zc
            
    df = pd.DataFrame(
        {
            'Cell_ID': IDs,
            'is_cell_dead': zeros_list,
            'is_cell_excluded': zeros_list,
            'x_centroid': xx_centroid,
            'y_centroid': yy_centroid,
            'was_manually_edited': minus1_list
        }
    ).set_index('Cell_ID')
    if len(centroid) == 3:
        df['z_centroid'] = zz_centroid
        
    return df


def shift_xy_centroids(acdc_df, dy, dx):
    """Copy of `acdc_df` with `y_centroid` and `x_centroid` moved by `dy`
    and `dx` pixels: the table of a crop of the images (negative offsets,
    data prep crop) or of the crop put back into the whole image (positive
    offsets, workflow GUI save cards)."""
    # shortcut: region property columns (e.g. 'centroid-1', 'bbox-0') are
    # not moved; move them too when crops keep such measurements
    acdc_df = acdc_df.copy()
    acdc_df['y_centroid'] += dy
    acdc_df['x_centroid'] += dx
    return acdc_df


def getDefault_SegmInfo_df(posData, filename):
    mid_slice = int(posData.SizeZ/2)
    df = pd.DataFrame({
        'filename': [filename]*posData.SizeT,
        'frame_i': range(posData.SizeT),
        'z_slice_used_dataPrep': [mid_slice]*posData.SizeT,
        'which_z_proj': ['single z-slice']*posData.SizeT,
        'z_slice_used_gui': [mid_slice]*posData.SizeT,
        'which_z_proj_gui': ['single z-slice']*posData.SizeT,
        'resegmented_in_gui': [False]*posData.SizeT,
        'is_from_dataPrep': [False]*posData.SizeT
    }).set_index(['filename', 'frame_i'])
    return df


def _relabel_cca_dfs_and_segm_data(
        cca_dfs,
        IDs_mapper,
        asymm_tracked_segm,
        progressbar=True,
    ):
    # Rename Cell_ID index according to asymmetric cell div convention
    if progressbar:
        pbar = tqdm(
            desc='Applying asymmetric division', 
            total=len(IDs_mapper), ncols=100
        )
    for key, (root_ID, parent_ID) in IDs_mapper.items():
        div_frame_i, daughter_ID = key
        for frame_i in range(div_frame_i, len(asymm_tracked_segm)):
            
            
            lab = asymm_tracked_segm[frame_i]
            rp = skimage.measure.regionprops(lab)
            rp_mapper = {obj.label: obj for obj in rp}
            obj_daught = rp_mapper.get(daughter_ID)
            mother_ID = root_ID if rp_mapper.get(root_ID) is None else parent_ID
            
            cca_dfs[frame_i].rename(
                index={daughter_ID: mother_ID}, inplace=True
            )
            
            if obj_daught is None:
                continue
    
            lab[obj_daught.slice][obj_daught.image] = mother_ID
        
        if progressbar:
            pbar.update()
    
    if progressbar:
        pbar.close()

def df_ctc_to_acdc_df(
        df_ctc, tracked_segm, cell_division_mode='Normal', return_list=False, 
        progressbar=True
    ):
    """Convert Cell Tracking Challenge DataFrame with annotated division to
    Cell-ACDC cell cycle annotations DataFrame.

    Parameters
    ----------
    df_ctc : pd.DataFrame
        DataFrame with {'label', 't1', 't2', 'parent'} columns where 
        't1' is the frame index of cell division.
    tracked_segm : (T, Y, X) array of ints
        Array of tracked segmentation labels.
    cell_division_mode : {'Normal', 'Asymmetric'}, optional
        Type of cell division. `Normal` is the standard cell division, 
        where the mother cell divides into two daughter cells. For the 
        tracking, that means the two daughter cells get a new, unique ID 
        each. 
        
        `Asymmetric` means that the mother cell grows one daughter 
        cell that eventually divides from the mother (e.g., budding yeast). 
        For the tracking, this means that the mother cell ID keeps 
        existing after division and the daughter cell gets a new, unique ID.
        
        If `Asymmetric`, the third returned element is the segmentation data 
        with the asymmetric Cell IDs.  
    return_list : bool, optional
        If `True`, the second returned element is the list of created dataframes, 
        one per frame. Default is False
    progressbar : bool, optional
        If `True`, displays a tqdm progressbar. Default is True
    """    
    cca_dfs = []
    keys = []
    df_ctc = df_ctc.set_index(['t1', 'parent'])
    
    if cell_division_mode == 'Asymmetric':
        asymm_tracked_segm = tracked_segm.copy()
    
    asymmetric_IDs_rename_mapper = {}
    if progressbar:
        pbar = tqdm(
            desc='Converting to Cell-ACDC format', 
            total=len(tracked_segm), ncols=100
        )
    for frame_i, lab in enumerate(tracked_segm):
        rp = skimage.measure.regionprops(lab)
        IDs = [obj.label for obj in rp]
        cca_df = getBaseCca_df(IDs, with_tree_cols=True)
        keys.append(frame_i)
        if frame_i == 0:
            cca_dfs.append(cca_df)
            if progressbar:
                pbar.update()
            continue
        
        # Copy annotations from previous frames
        prev_cca_df = cca_dfs[frame_i-1]
        old_IDs = cca_df.index.intersection(prev_cca_df.index)
        cca_df.loc[old_IDs] = prev_cca_df.loc[old_IDs]
        
        try:
            df_ctc_i = df_ctc.loc[frame_i]
        except KeyError as err:
            # No division detected --> nothing to annotate
            cca_dfs.append(cca_df)
            if progressbar:
                pbar.update()
            continue
        
        for parent_ID, df_ctc_i_pID in df_ctc_i.groupby(level=0):
            daughter_IDs = df_ctc_i_pID['label'].to_list()     
            
            if parent_ID == 0:
                continue
            
            cca_df.loc[daughter_IDs, 'parent_ID_tree'] = parent_ID
            cca_df.loc[daughter_IDs, 'emerg_frame_i'] = frame_i
            cca_df.loc[daughter_IDs, 'division_frame_i'] = frame_i
            
            root_ID = prev_cca_df.at[parent_ID, 'root_ID_tree']
            if root_ID == -1:
                root_ID = parent_ID
            cca_df.loc[daughter_IDs, 'root_ID_tree'] = root_ID
            
            cca_df.loc[daughter_IDs[0], 'sister_ID_tree'] = daughter_IDs[1]
            cca_df.loc[daughter_IDs[1], 'sister_ID_tree'] = daughter_IDs[0]
            
            prev_gen_num = prev_cca_df.loc[parent_ID, 'generation_num_tree']
            cca_df.loc[daughter_IDs, 'generation_num_tree'] = prev_gen_num + 1
            
            # Annotate division from df_ctc_i into 
            if cell_division_mode == 'Asymmetric':
                # Recycle the root_ID and assign it to one of the daughters
                replaced_daught_ID = daughter_IDs[1]
                key = (frame_i, replaced_daught_ID)
                asymmetric_IDs_rename_mapper[key] = (root_ID, parent_ID)    
        
        cca_dfs.append(cca_df)
        
        if progressbar:
            pbar.update()
    
    if progressbar:
        pbar.close()
    
    if asymmetric_IDs_rename_mapper:
        _relabel_cca_dfs_and_segm_data(
            cca_dfs,
            asymmetric_IDs_rename_mapper,
            asymm_tracked_segm,
            progressbar=True,
        )
    
    cca_df = pd.concat(cca_dfs, keys=keys, names=['frame_i'])
    
    out = [cca_df, None, None]
    
    if return_list:
        out[1] = cca_dfs
        
    if cell_division_mode == 'Asymmetric':
        out[2] = asymm_tracked_segm
    
    return out


def get_empty_stored_data_dict():
    return {
            'regionprops': None,
            'labels': None,
            'acdc_df': None,
            'delROIs_info': {
                    'rois': [], 'delMasks': [], 'delIDsROI': [], 'state': [],
                    'delMasksCoords': []
                    
                },
            'IDs': [],
            # IDs drawn with "Lock ID and annotate single object" before the
            # first visit of the frame (kept out of its tracking)
            'lockedIDs': set(),
            'single_moth_bud_pair_cca': None,
        }
