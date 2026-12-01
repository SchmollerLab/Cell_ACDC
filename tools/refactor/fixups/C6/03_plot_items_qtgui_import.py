"""C6: the QtGui import that the scatter symbols of plot.py brought to
shared/widgets/plot_items.py.

move.py copied plot.py's `from qtpy import QtGui` with its guard
(`if GUI_INSTALLED:`, plot.py imports Qt only with the GUI libraries).
plot_items.py is a Qt module (it imports qtpy and pyqtgraph
unconditionally above), so the guard is dropped: an unguarded
`from qtpy import QtGui`. `GUI_INSTALLED` stays imported: the moved
`if GUI_INSTALLED:` block of PyQtGraphScatterPlotSymbolPathMatter reads it.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _fixuplib import FixupError, _read, replace, run  # noqa: E402

PLOT_ITEMS = 'cellacdc/shared/widgets/plot_items.py'


def main(repo):
    replace(repo, PLOT_ITEMS,
            'from cellacdc import GUI_INSTALLED\n'
            'if GUI_INSTALLED:\n'
            '    from qtpy import QtGui\n',
            'from cellacdc import GUI_INSTALLED\n'
            'from qtpy import QtGui\n',
            items=[PLOT_ITEMS])
    text, _ = _read(os.path.join(repo, PLOT_ITEMS))
    text = text.replace('\r\n', '\n')
    if text.count('\nfrom qtpy import QtGui\n') != 1:
        raise FixupError(f'{PLOT_ITEMS}: expected one module-level '
                         '`from qtpy import QtGui`')
    if '\nfrom qtpy.QtCore import ' not in text:
        raise FixupError(f'{PLOT_ITEMS}: no unguarded qtpy import above '
                         '(the guard would not be redundant)')


run(main)
