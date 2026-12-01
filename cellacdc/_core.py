"""Deprecated: the contents of _core.py moved to other modules.

Its names now live in: core/images.py, measure.py, myutils/misc.py.

Old names are forwarded lazily, with a DeprecationWarning
(cellacdc/_compat.py). See CODEMAP.md.
"""
__cellacdc_compat__ = True

from cellacdc import _compat

__getattr__, __dir__ = _compat.moved_module(__name__)
