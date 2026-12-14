"""Base class of the Cell-ACDC dialogs (from apps.py).

QBaseDialog subclasses the non-modal QBaseDialog of base_widgets.py
(exec_ runs a local event loop, Escape is ignored). Foundation leaf: it
imports only base_widgets.py at module level, because most dialog
modules subclass it at import time. spotMAX subclasses it too.
"""
from . import base_widgets as _base_widgets


class QBaseDialog(_base_widgets.QBaseDialog):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
