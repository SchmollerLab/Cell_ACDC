"""Workflow GUI dialog "Metadata of the Positions" (File menu): the
metadata of every loaded Position in a read-only table, mismatching cells
highlighted (`execution.metadata`).
"""
from qtpy.QtGui import QColor
from qtpy.QtWidgets import (
    QLabel, QPlainTextEdit, QTableWidget, QTableWidgetItem, QVBoxLayout,
    QHBoxLayout,
)

from cellacdc import qutils
from cellacdc.shared.dialogs import base as dialogs_base
from cellacdc.shared.widgets import push_buttons as widgets_push_buttons
from ..execution import metadata as execution_metadata

# Background of the cells of a mismatch (semi-transparent: light and dark
# color schemes)
LEVEL_COLORS = {
    'warning': (255, 165, 0, 110),
    'info': (100, 149, 237, 90),
}


class PositionsMetadataDialog(dialogs_base.QBaseDialog):
    """The metadata of the Positions (`execution.metadata.PositionMetadata`,
    one row each) in the columns `execution.metadata.COLUMNS`; each cell's
    tool tip tells where its value comes from and the mismatches of the
    cell, highlighted ('warning' orange, 'info' blue). The mismatches are
    listed below the table. Read-only, not modal.

    Args:
        records (list): `PositionMetadata` of the Positions.
        mismatches (list): Their `execution.metadata.Mismatch`es.
        parent: The WorkflowGui.
    """
    def __init__(self, records, mismatches, parent=None):
        super().__init__(parent=parent)
        self.setWindowTitle('Metadata of the Positions')
        columns = execution_metadata.COLUMNS
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(
            'Metadata of the loaded Positions as the workflow reads them '
            '(the tool tip of a cell tells where its value comes from):'
        ))

        cellIssues = {}
        for issue in mismatches:
            for path in issue.positions:
                for field in issue.fields:
                    cellIssues.setdefault((path, field), []).append(issue)

        self.table = QTableWidget(len(records), len(columns), self)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setHorizontalHeaderLabels(list(columns))
        self.table.setVerticalHeaderLabels([record.name for record in records])
        for row, record in enumerate(records):
            for col, column in enumerate(columns):
                item = QTableWidgetItem(
                    execution_metadata.cell_text(record, column)
                )
                issues = cellIssues.get((record.images_path, column), [])
                item.setToolTip(qutils.wrap_tooltip('\n'.join((
                    execution_metadata.cell_source(record, column),
                    *(issue.message for issue in issues),
                ))))
                levels = {issue.level for issue in issues}
                if levels:
                    level = 'warning' if 'warning' in levels else 'info'
                    item.setBackground(QColor(*LEVEL_COLORS[level]))
                self.table.setItem(row, col, item)
        self.table.resizeColumnsToContents()
        layout.addWidget(self.table, 1)

        self.mismatchesText = QPlainTextEdit(self)
        self.mismatchesText.setReadOnly(True)
        self.mismatchesText.setPlainText('\n'.join(
            f'[{issue.level.upper()}]: {issue.message}' for issue in mismatches
        ) or 'No mismatches.')
        self.mismatchesText.setMaximumHeight(150)
        layout.addWidget(QLabel('Mismatches:'))
        layout.addWidget(self.mismatchesText)

        buttonsLayout = QHBoxLayout()
        buttonsLayout.addStretch(1)
        okButton = widgets_push_buttons.okPushButton(' Ok ')
        okButton.clicked.connect(self.close)
        buttonsLayout.addWidget(okButton)
        layout.addLayout(buttonsLayout)
        self.resize(900, 500)
