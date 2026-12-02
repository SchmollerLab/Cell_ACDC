"""C8: myutils/table_utils.py imports load only under TYPE_CHECKING.

verify_acdc_df_segm, verify_add_data_segm_proximity and
count_objects_and_init_rps (from core.py, core shard) annotate posData as
'load.loadData'. The codemod copies the import of every name the moved
code reads, string annotations included, so table_utils.py got a
module-level `from cellacdc import load` that nothing uses at run time:
importing the table helpers would load load.py (and table_utils.py would
join the load.py import cycle). As for the string annotations of fixup
C12/01, the name only needs to exist for type checkers and flake8 (F821):
the import moves under `if TYPE_CHECKING:`. The compat tables follow:
for a cellacdc module, plan.py's binder counts the items that read it at
run time first (the old cellacdc.core.load resolves through
core/combine_channels.py, not through table_utils.py).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _fixuplib import replace, run  # noqa: E402

TABLE_UTILS = 'cellacdc/myutils/table_utils.py'
ITEMS = [TABLE_UTILS + '::stmt:if TYPE_CHECKING:']


def main(repo):
    replace(repo, TABLE_UTILS,
            "\nfrom typing import Iterable\n",
            "\nfrom typing import TYPE_CHECKING, Iterable\n",
            items=ITEMS)
    replace(repo, TABLE_UTILS,
            "\nfrom cellacdc import load, myutils\n",
            "\nfrom cellacdc import myutils\n",
            items=ITEMS)
    replace(repo, TABLE_UTILS,
            "\nfrom cellacdc import core\n\n\ndef getBaseCca_df(",
            "\nfrom cellacdc import core\n\nif TYPE_CHECKING:\n"
            "    from cellacdc import load\n\n\ndef getBaseCca_df(",
            items=ITEMS)


run(main)
