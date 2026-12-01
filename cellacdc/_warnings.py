"""Deprecated: the contents of _warnings.py moved to other modules.

Its names now live in: data_structure/helpers.py,
gui/dialogs/warning_boxes.py, myutils/image_utils.py,
myutils/model_installs.py, myutils/torch_utils.py,
shared/dialogs/warning_boxes.py.

Old names are forwarded lazily, with a DeprecationWarning
(cellacdc/_compat.py). See CODEMAP.md.
"""
__cellacdc_compat__ = True

from cellacdc import _compat

__getattr__, __dir__ = _compat.moved_module(__name__)
