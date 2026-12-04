"""Qt-free core shared by the data structure module ("Create data structure
from microscopy/image file(s)..."), its "Re-structure image files" option
and the ``acdc-data`` command line tool.

Layering (lower layers never import higher ones):

1. ``errors``, ``naming``, ``units``, ``callbacks``: exceptions and pure
   helpers (standard library only).
2. ``sources``, ``metadata``: raw-file listing and checks, metadata model,
   defaults, user settings and their validation.
3. ``planning``: what to write where (``PositionJob``), existing positions,
   raw-file moves and renames; ``writers``: metadata.csv/XML, Images
   folders, file moves (imports ``planning``, never the reverse).
4. ``tasks`` (run in a worker process or in-process), ``runner`` and
   ``_worker`` (subprocess transport, standard library only),
   ``backends``, ``convert`` (orchestrator) and ``restructure``;
   ``workflow``: the data structure workflow files of the GUI
   ("Save and run later", run with ``acdc -p``).

Every module imports without Qt. Other ``cellacdc`` modules are imported at
module level only as module objects (``from cellacdc.myutils import
filesystem``, ``from .. import io``), never as
``from cellacdc.myutils.filesystem import name``, because ``import cellacdc``
runs import cycles in which modules such as ``myutils.filesystem`` and
``load`` are still partially initialised (they import the shared GUI
widgets, which import them back). This package intentionally imports
nothing here.
"""
