"""Undo/redo history of the measurements viewer (no Qt).

A step stores, per position table, only what an edit changed in the
columns the viewer writes (time points, custom annotations, phases, visited
cells, measurement step outputs): the old values of the changed cells, a
whole column when it was removed or changed type, and the names of the
columns it added. Applying a step restores these and returns the step that
redoes it (the current values of the same cells and columns), so undo and
redo are the same operation. Cells are matched by their (frame_i, Cell_ID)
label: edits of other cells made in between (e.g. automatic predictions)
are kept.

`UndoHistory` keeps the steps per position: undo/redo pick the newest step
of the displayed position or a global one (configuration changes, which
affect every position). Spec: measurements_viewer/__init__.py.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

MAX_STEPS_PER_POSITION = 50


class TableSnapshot:
    """Copies of the `columns` of `table` (those it has) and its column
    order, taken before an edit."""

    def __init__(self, table, columns):
        self.columns = list(table.columns)
        self.values = {
            col: table[col].copy() for col in columns if col in table.columns
        }


def _same_values(before, after):
    """Element-wise equality of two arrays, NaN equal to NaN, or None when
    they cannot be compared element-wise (e.g. `pd.NA` in object arrays)."""
    try:
        with np.errstate(invalid='ignore'):
            same = np.asarray(before == after, dtype=bool)
    except (TypeError, ValueError):
        return None
    if same.shape != before.shape:
        return None
    return same | (pd.isna(before) & pd.isna(after))


def table_changes(snapshot, table):
    """Changes that turn `table` back into the state of `snapshot`.

    Returns a list of ``(kind, column, data, loc)``: ``'cells'`` (`data` is
    a Series of the old values of the changed rows), ``'column'`` (`data`
    is the whole old column, inserted at `loc` if it is missing) and
    ``'drop'`` (a column added since the snapshot). Columns not in the
    snapshot that existed before are assumed unchanged."""
    changes = []
    for col, before in snapshot.values.items():
        loc = snapshot.columns.index(col)
        if col not in table.columns:
            changes.append(('column', col, before, loc))
            continue
        after = table[col]
        if after.equals(before):
            continue
        same = None
        if after.dtype == before.dtype and after.index.equals(before.index):
            same = _same_values(before.to_numpy(), after.to_numpy())
        if same is None:
            changes.append(('column', col, before, loc))
        elif not same.all():
            changes.append(('cells', col, before[~same], None))
    previous = set(snapshot.columns)
    changes.extend(
        ('drop', col, None, None) for col in table.columns
        if col not in previous
    )
    return changes


def _set_cells(table, col, values):
    current = table[col]
    rows = current.index.get_indexer(values.index)
    found = rows >= 0
    if not found.any():
        return None
    old = current.iloc[rows[found]].copy()
    # Object if retyped meanwhile (e.g. by a configuration change)
    dtype = current.dtype if current.dtype == values.dtype else object
    new = current.to_numpy(dtype=object).copy()
    new[rows[found]] = values.to_numpy(dtype=object)[found]
    table[col] = pd.Series(new, index=current.index, dtype=dtype)
    return ('cells', col, old, None)


def apply_changes(table, changes):
    """Apply `changes` (`table_changes`, or several of them concatenated in
    the order they were recorded) to `table` in place, newest first, and
    return the changes that undo them, in the same format. Columns missing
    from `table` (removed meanwhile) are skipped by ``'cells'`` changes."""
    inverse = []
    for kind, col, data, loc in reversed(changes):
        exists = col in table.columns
        if kind == 'drop':
            if exists:
                loc = table.columns.get_loc(col)
                inverse.append(('column', col, table.pop(col), loc))
        elif kind == 'column':
            if exists:
                inverse.append(
                    ('column', col, table[col].copy(),
                     table.columns.get_loc(col))
                )
                table[col] = data.reindex(table.index)
            else:
                inverse.append(('drop', col, None, None))
                table.insert(
                    min(loc, len(table.columns)), col,
                    data.reindex(table.index)
                )
        elif exists:
            change = _set_cells(table, col, data)
            if change is not None:
                inverse.append(change)
    # In the order applied: applied back newest first, i.e. in reverse
    return inverse


@dataclass(eq=False)
class UndoStep:
    """One undoable edit: `tables` is a list of ``(posData, changes)``;
    `config` (configuration changes, global steps) is the configuration
    state to restore, or None."""
    text: str
    tables: list = field(default_factory=list)
    config: object = None

    @property
    def isGlobal(self):
        return self.config is not None

    def touches(self, posData):
        return self.isGlobal or any(pos is posData for pos, _ in self.tables)

    def isEmpty(self):
        return self.config is None and not any(
            changes for _, changes in self.tables
        )


class UndoHistory:
    """Undo and redo steps of the loaded positions, at most `max_steps` per
    position (the oldest are dropped)."""

    def __init__(self, max_steps=MAX_STEPS_PER_POSITION):
        self.max_steps = max_steps
        self.undoSteps = []
        self.redoSteps = []

    def clear(self, posData=None):
        """Forget every step, or those touching `posData`."""
        if posData is None:
            self.undoSteps = []
            self.redoSteps = []
            return
        self.undoSteps = [s for s in self.undoSteps if not s.touches(posData)]
        self.redoSteps = [s for s in self.redoSteps if not s.touches(posData)]

    def push(self, step, redo=False):
        """Add a new step (`redo` False: the redo steps of its positions and
        the global ones are dropped) or a step undone by redo."""
        if not redo:
            self.redoSteps = [
                s for s in self.redoSteps
                if not s.isGlobal and not step.isGlobal
                and not any(step.touches(pos) for pos, _ in s.tables)
            ]
        self.undoSteps.append(step)
        groups = [
            [s for s in self.undoSteps if s.touches(posData)]
            for posData, _ in step.tables
        ]
        groups.append([s for s in self.undoSteps if s.isGlobal])
        for steps in groups:
            for old in steps[:max(len(steps) - self.max_steps, 0)]:
                if old in self.undoSteps:
                    self.undoSteps.remove(old)

    @staticmethod
    def _latest(steps, posData):
        for step in reversed(steps):
            if step.touches(posData):
                return step

    def latestUndo(self, posData):
        return self._latest(self.undoSteps, posData)

    def latestRedo(self, posData):
        return self._latest(self.redoSteps, posData)
