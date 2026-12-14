"""Dialogs used by several program parts, library modules or plugins, one
module per theme: generic input, list, tree and progress dialogs; file,
folder and Position selection; image metadata; image tools (slideshow,
z-crop); Set measurements; the combine-measurements equation editors;
preprocessing and function parameters; segmentation model selection and
parameters; tracker parameters.

base.py holds the QBaseDialog subclass the dialogs derive from,
base_widgets.py its non-modal base class, also the base of the message
box (was _base_widgets.py). Both are foundation leaves: base.py imports
only base_widgets.py, which imports only
shared/widgets/window_stacking.py, so every dialog and widget module can
import them at module level.

Also: autopilot.py, the auto-pilot of the loading dialogs (main GUI and
data prep; was autopilot.py), and warning_boxes.py, warning message
boxes used by several parts (restart prompts; from _warnings.py).

A dialog used by one program part lives in that part (<part>/dialogs.py
or <part>/dialogs/), one opened only from the GUI mixins shared with the
measurements viewer in gui/mixins/dialogs.py, one used by one batch
utility in utils/<utility>.py and one used by several utilities in
utils/base.py.

This package re-exports nothing: import its modules.
"""
