"""Image analysis algorithms of Cell-ACDC without windows of their own (the
package replaces the single module core.py), split by theme:

- labels.py: operations on label arrays (segmentation masks).
- images.py: whole-image operations (alignment, applying a function to
  every image of a stack, model input normalization, optics helpers).
- tracking.py: tracking helpers on label arrays and acdc_output tables.
- lineage.py: cell cycle and lineage tree tables (LineageTree,
  CcaIntegrityChecker, Cell Tracking Challenge export).
- segmentation.py: running segmentation models and trackers outside the
  windows, post-processing their masks and single-cell re-segmentation
  (was segm_utils.py).
- preprocessing.py: running preprocessing recipes of the steps in
  preprocess.py.
- combine_channels.py: combining channel images with weights or
  equations.
- split_ids.py: splitting merged objects (was core_split_IDs.py).

Other helpers of core.py live in myutils/table_utils.py (acdc_df helpers
such as getBaseCca_df and natsort_acdc_columns), myutils/misc.py
(closest_n_divisible_by_m) and myutils/torch_utils.py
(fix_sparse_directML); those of _core.py in myutils/misc.py (time and
length units), measure.py (_calc_rotational_vol) and images.py
(_initialize_single_image).

This __init__ imports no submodule. Its __getattr__ imports a submodule
when its name is accessed and forwards every other name of the old
core.py with a MovedWarning (DeprecationWarning). Cell-ACDC code imports
the submodule that defines a name (aliases core_<module>, e.g.
core_labels) and never uses the forwarding.
"""

from cellacdc import _compat as _acdc_compat

__getattr__, __dir__ = _acdc_compat.package_compat(__name__)
