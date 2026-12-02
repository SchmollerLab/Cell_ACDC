"""C12: test_status_bar_lists_overlay_channels_and_keeps_the_loaded_data
patches the color scheme restart warning through the `_warnings` module
that gui/mixins/viewer_tools.py bound, read through a local variable
(`gui_viewer_tools = gui_viewer_tools_mod`), which the rewriter does not
follow. _warnings.py was split in C8 and the rewrite gives viewer_tools.py
the module that defines the warning now (dialogs_warning_boxes, imported
from shared/dialogs/warning_boxes.py), so the test patches the warning
there, through the same module binding."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _fixuplib import replace, run  # noqa: E402

TEST = 'tests/test_measurement_viewer.py'


def main(repo):
    replace(repo, TEST,
            "        gui_viewer_tools._warnings, "
            "'warnRestartCellACDCcolorModeToggled',\n",
            "        gui_viewer_tools.dialogs_warning_boxes, "
            "'warnRestartCellACDCcolorModeToggled',\n",
            items=[TEST + '::test_status_bar_lists_overlay_channels_and_'
                   'keeps_the_loaded_data'])


run(main)
