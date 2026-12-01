"""The launcher: the first window of Cell-ACDC, which opens the modules
(data structure, data prep, segmentation and tracking, GUI, measurements
viewer) and the batch utilities.

- main_window.py: class mainWin with its module buttons and menus, and
  the self-update helpers.
- dialogs.py, workers.py: dialogs and workers used only by the launcher.
- utils_info.py: the help texts of the batch utilities (utilsInfo, was
  info.py).

This __init__ imports nothing.
"""
