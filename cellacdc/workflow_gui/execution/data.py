"""Data of a workflow run: what flows between cards (`WorkflowData`), the
part of it a card computes (`Region`), the sizes known without computing
(`Meta`) and the Positions they run on (`Position`)."""
import dataclasses
import hashlib
import os
import stat
import zipfile

import h5py
import numpy as np
import tifffile

from cellacdc import load
from cellacdc.myutils import filesystem


class WorkflowError(Exception):
    """A workflow that cannot run on its data (unknown card, input not
    connected, channel missing in a Position, shapes not matching, ...)."""


# Files up to this size are recorded in signatures by their content
SMALL_FILE_BYTES = 2**20


def file_stat(path):
    """What a card signature records of a file: (path, None) if it is
    missing, (path, content hash) for small files (loading a Position
    rewrites its segmInfo.csv with the same content,
    `loadData.loadOtherFiles`), else (path, mtime in ns, size), also for
    folders (e.g. a `.zarr` source of a symlink.ini)."""
    try:
        file_stats = os.stat(path)
    except FileNotFoundError:
        return (path, None)
    if (
            stat.S_ISREG(file_stats.st_mode)
            and file_stats.st_size <= SMALL_FILE_BYTES
        ):
        with open(path, 'rb') as file:
            return (path, hashlib.sha1(file.read()).hexdigest())
    return (path, file_stats.st_mtime_ns, file_stats.st_size)


def _indices(values):
    """`values` as a sorted tuple of unique ints, None stays None (all)."""
    return None if values is None else tuple(sorted({int(v) for v in values}))


def _covers(held, wanted):
    return held is None or (wanted is not None and set(wanted) <= set(held))


def _union(first, second):
    return None if first is None or second is None else _indices(first + second)


@dataclasses.dataclass(frozen=True)
class Region:
    """Part of a card's output: the Position frames `frames` and the
    z-slices `z_slices` (indices of the output's own Z axis; a 2D output
    has only z 0), each a sorted tuple of unique ints or None for all
    (normalized on creation). `Region.ALL` (= `Region()`) is everything."""
    frames: tuple = None
    z_slices: tuple = None

    def __post_init__(self):
        object.__setattr__(self, 'frames', _indices(self.frames))
        object.__setattr__(self, 'z_slices', _indices(self.z_slices))

    def covers(self, other):
        """True if this region holds every frame and z-slice of `other`."""
        return (
            _covers(self.frames, other.frames)
            and _covers(self.z_slices, other.z_slices)
        )

    def union(self, other):
        return Region(
            _union(self.frames, other.frames),
            _union(self.z_slices, other.z_slices)
        )

    def frame_indices(self, SizeT):
        return tuple(range(SizeT)) if self.frames is None else self.frames

    def z_indices(self, SizeZ):
        return tuple(range(SizeZ)) if self.z_slices is None else self.z_slices


Region.ALL = Region()


@dataclasses.dataclass(frozen=True)
class Meta:
    """What is known of a card's output without computing it (the input
    cards read only file headers): `kind` ('img', 'segm', 'metrics') and
    the whole output's `SizeT` and `SizeZ` (None when only running the card
    tells, e.g. the 2D or 3D labels of a model). `table`: a segmentation
    that may come with annotations (`WorkflowData.table` or
    `tracked_lost_centroids`), `cell_cycle`: whose table may have cell cycle
    annotations (`cell_cycle_stage`); cards passing on their input's meta
    keep them (True is always safe: regions are then asked whole)."""
    kind: str
    SizeT: int
    SizeZ: int
    table: bool = False
    cell_cycle: bool = False


def _positions(held, wanted):
    """Index of the positions of `wanted` in `held` (tuples): a slice when
    they are contiguous (a view of the array), else a list."""
    positions = [held.index(value) for value in wanted]
    start = positions[0] if positions else 0
    if positions == list(range(start, start + len(positions))):
        return slice(start, start + len(positions))
    return positions


@dataclasses.dataclass(eq=False)
class WorkflowData:
    """Output of a card for one Position.

    Attributes:
        kind (str): 'img', 'segm' or 'metrics' (the type names of
            `workflow_gui.data_types`).
        data: (T, Z, Y, X) array for 'img' and 'segm' (Z = 1 for 2D, T = 1
            for a single time point); for 'metrics' a DataFrame indexed by
            (frame_i, Cell_ID).
        filename (str): Stem of the file the image comes from (e.g.
            '<basename>GFP_aligned'): the rows of segmInfo.csv. Kept by the
            cards that do not change which file the data shows.
        table: For 'segm', the acdc_output table that goes with the labels
            (the existing table of an input segmentation, or the one a
            tracker made: lineage, cell cycle annotations), indexed by
            (frame_i, Cell_ID), in the coordinates of `data`.
        crop (dict): Where `data` lies in the Position's frame when a Crop
            card cut it: {'y_top', 'x_left', 'SizeY', 'SizeX'} (the last two
            the size of the uncropped frame); None for the whole frame.
        tracked_lost_centroids (dict): For 'segm' of the normal division
            tracker, {frame_i: centroids of the mothers that divided}, in the
            coordinates of `data` (saved next to the segmentation, as
            `loadData.fromTrackerToAcdcDf` does).
        frames (tuple): Position frames that the T axis of `data` holds
            (for 'metrics': the frames its rows are of), None for all.
        z_slices (tuple): z-slices of the whole output that the Z axis of
            `data` holds, None for all.
        full_tz (tuple): (SizeT, SizeZ) of the whole output, None for
            `data.shape[:2]` (data holding everything).

    `SizeT` and `SizeZ` are the sizes of the whole output, also for data
    holding a part of it (`region`, `is_partial`, `subset`).

    Cards that keep the geometry and the IDs make their output with
    `dataclasses.replace(input, data=..., ...)`, so that every field follows
    the data; they reset the fields their change makes wrong.
    """
    kind: str
    data: object
    filename: str = None
    table: object = None
    crop: dict = None
    tracked_lost_centroids: dict = None
    frames: tuple = None
    z_slices: tuple = None
    full_tz: tuple = None

    @property
    def SizeT(self):
        return self.data.shape[0] if self.full_tz is None else self.full_tz[0]

    @property
    def SizeZ(self):
        return self.data.shape[1] if self.full_tz is None else self.full_tz[1]

    @property
    def frame_indices(self):
        return Region(self.frames).frame_indices(self.SizeT)

    @property
    def z_indices(self):
        return Region(None, self.z_slices).z_indices(self.SizeZ)

    @property
    def region(self):
        """The `Region` that the data holds (None where it holds all)."""
        frames, z_slices = self.frame_indices, self.z_indices
        if self.kind == 'metrics' or z_slices == tuple(range(self.SizeZ)):
            z_slices = None
        if frames == tuple(range(self.SizeT)):
            frames = None
        return Region(frames, z_slices)

    @property
    def is_partial(self):
        return self.region != Region.ALL

    def subset(self, region):
        """This data holding only `region` (z ignored for 'metrics'):
        views of the arrays where possible, the table rows and tracked lost
        centroids of its frames; `self` if it holds just that.

        Raises:
            ValueError: The data does not hold all of `region`.
        """
        if self.kind == 'metrics':
            region = Region(region.frames)
        if not self.region.covers(region):
            raise ValueError(
                f'The data holds {self.region}, which does not cover {region}.'
            )
        frames = region.frame_indices(self.SizeT)
        z_slices = region.z_indices(self.SizeZ)
        wanted = Region(
            None if frames == tuple(range(self.SizeT)) else frames,
            None if self.kind == 'metrics' or z_slices == tuple(range(self.SizeZ))
            else z_slices
        )
        if wanted == self.region:
            return self
        changes = {
            'frames': wanted.frames, 'z_slices': wanted.z_slices,
            'full_tz': (self.SizeT, self.SizeZ),
        }
        if self.kind == 'metrics':
            frame_i = self.data.index.get_level_values('frame_i')
            return dataclasses.replace(
                self, data=self.data[frame_i.isin(frames)], **changes
            )
        arr = self.data[_positions(self.frame_indices, frames)]
        arr = arr[:, _positions(self.z_indices, z_slices)]
        if self.table is not None:
            frame_i = self.table.index.get_level_values('frame_i')
            changes['table'] = self.table[frame_i.isin(frames)]
        if self.tracked_lost_centroids is not None:
            changes['tracked_lost_centroids'] = {
                frame_i: centroids
                for frame_i, centroids in self.tracked_lost_centroids.items()
                if frame_i in frames
            }
        return dataclasses.replace(self, data=arr, **changes)


def to_tzyx(arr, SizeT, SizeZ, name='The data'):
    """`arr` (squeezed, as the loaders of `load.py` return it) as a
    (T, Z, Y, X) array, with SizeT and SizeZ of the Position's metadata.

    Raises:
        WorkflowError: If the shape does not fit SizeT and SizeZ (e.g. an
            RGB image or wrong metadata).
    """
    SizeT, SizeZ = int(SizeT), int(SizeZ)
    expected_ndim = 2 + (SizeT > 1) + (SizeZ > 1)
    leading = tuple(size for size in (SizeT, SizeZ) if size > 1)
    if arr.ndim != expected_ndim or arr.shape[:len(leading)] != leading:
        raise WorkflowError(
            f'{name} has shape {arr.shape}, which does not fit the '
            f'metadata of the Position (SizeT = {SizeT}, SizeZ = {SizeZ}).'
        )
    return arr.reshape((SizeT, SizeZ, *arr.shape[-2:]))


def segm_SizeZ(ndim, SizeT, SizeZ):
    """SizeZ of a segmentation file of `ndim` dimensions (squeezed) of a
    Position: 1 for 2D segmentations, also of z-stack images."""
    return 1 if SizeZ > 1 and ndim == 2 + (SizeT > 1) else SizeZ


def segm_to_tzyx(arr, SizeT, SizeZ, name='The segmentation'):
    """`to_tzyx` for a segmentation, which is 2D also for z-stack images."""
    SizeZ = segm_SizeZ(arr.ndim, SizeT, SizeZ)
    return to_tzyx(arr, SizeT, SizeZ, name=name)


def squeeze_tzyx(arr):
    """(T, Z, Y, X) `arr` without the T and Z axes of size 1: the layout of
    the files of Cell-ACDC."""
    if arr.shape[1] == 1:
        arr = arr[:, 0]
    if arr.shape[0] == 1:
        arr = arr[0]
    return arr


def first_channel_file(images_path, basename=None, chNames=None):
    """(file path, channel name) of the first channel of the Position in
    `images_path` that has a file, in the order of `getBasenameAndChNames`
    (the file of the channel as every module finds it). `basename` and
    `chNames`: those of `getBasenameAndChNames` if known (it lists the
    folder several times).

    Raises:
        FileNotFoundError: The Position has no channel file.
    """
    if chNames is None:
        basename, chNames = filesystem.getBasenameAndChNames(images_path)
    for chName in chNames:
        # basename: the channel `GFP` must not find `mGFP.tif`
        filePath = load.get_filename_from_channel(
            images_path, chName, basename=basename
        )
        if filePath:
            return filePath, chName
    raise FileNotFoundError(
        f'None of the channels "{chNames}" were found in the path '
        f'"{images_path}".'
    )


def file_shape(filepath):
    """Shape of the array in an image or segmentation file, read from its
    header where the format has one (.npz, .npy, .tif, .h5), else from the
    whole file; squeezed as `load.load_image_file` returns it."""
    if filepath.endswith('.npz'):
        with zipfile.ZipFile(filepath) as archive:
            with archive.open(archive.namelist()[0]) as file:
                # Versions 2 and 3 have the same header layout
                read_header = (
                    np.lib.format.read_array_header_1_0
                    if np.lib.format.read_magic(file) == (1, 0)
                    else np.lib.format.read_array_header_2_0
                )
                shape = read_header(file)[0]
    elif filepath.endswith('.npy'):
        shape = np.load(filepath, mmap_mode='r').shape
    elif filepath.endswith(('.tif', '.tiff')):
        with tifffile.TiffFile(filepath) as tif:
            shape = tif.series[0].shape
    elif filepath.endswith('.h5'):
        with h5py.File(filepath, 'r') as h5f:
            shape = h5f['data'].shape
    else:
        shape = load.load_image_file(filepath).shape
    return tuple(size for size in shape if size != 1)


class Position:
    """A Position of the workflow's experiment folders, loaded as the
    segmentation module and the workflow window load a Position: its first
    channel file (`first_channel_file`; the image gives SizeY/SizeX and,
    without metadata.csv, SizeT/SizeZ; a file with a header (.tif, .npz,
    .npy, .h5: `file_shape`) with metadata.csv is read only for its
    header), basename, file paths (`buildPaths`), metadata
    (SizeT, SizeZ, physical sizes), segmInfo.csv and the data prep ROIs.
    The input cards read its images (the pixels of the first channel are
    not kept: `posData.img_data_shape` stays).

    Args:
        images_path (str): The Position's Images folder.

    Attributes:
        sizesSetBy (str): Label of the input card whose edited sizes
            (`edited_sizes`) the Position uses because it has no
            metadata.csv, else None.
        loadedFileStats (dict): {path: `file_stat`} of the files that the
            runners use as loaded here (segmInfo.csv, the data prep ROIs),
            recorded when they were read: the signatures of a Position
            kept open (preview) follow what it loaded, not the files as
            they are now.
    """
    def __init__(self, images_path):
        self.images_path = images_path
        self.sizesSetBy = None
        filePath, chName = first_channel_file(images_path)
        posData = load.loadData(filePath, chName)
        posData.getBasenameAndChNames()
        posData.buildPaths()
        hasMetadata = os.path.exists(posData.metadata_csv_path)
        if hasMetadata and posData.ext in ('.tif', '.tiff', '.npz', '.npy', '.h5'):
            # Only Y, X are needed: the header, not the whole stack
            posData.img_data_shape = file_shape(filePath)[-2:]
        else:
            posData.loadImgData()
        posData.loadOtherFiles(
            load_segm_data=False,
            load_metadata=True,
            loadSegmInfo=True,
            load_dataPrep_ROIcoords=True,
            load_dataprep_free_roi=True,
            load_shifts=True,
            load_customCombineMetrics=True,
        )
        self.loadedFileStats = {
            path: file_stat(path) for path in (
                posData.segmInfo_df_csv_path, posData.dataPrepROI_coords_path
            )
        }
        # Read only for the sizes without metadata.csv (.h5 files are not
        # read)
        if hasattr(posData, 'img_data'):
            del posData.img_data, posData.dset
        self.posData = posData

    @property
    def basename(self):
        return self.posData.basename

    @property
    def relPath(self):
        return self.posData.relPath

    def __repr__(self):
        return f'Position({self.images_path!r})'


def validate_kind(data, kind, label):
    """Raise `WorkflowError` if `data` is not of `kind` ('img', 'segm',
    'metrics'); `label` names the input (e.g. 'Input 1 of card 3')."""
    if data.kind != kind:
        raise WorkflowError(
            f'{label} gets data of type "{data.kind}", it needs "{kind}".'
        )


def same_crop(first, second, label):
    """Raise `WorkflowError` unless the two inputs (`WorkflowData`) lie at
    the same place of the Position's frame (`crop`); `label` names them,
    e.g. 'Input 1 and input 2 of card 3 in Position_1'."""
    if first.crop != second.crop:
        raise WorkflowError(
            f'{label} are not cropped the same way ({first.crop} and '
            f'{second.crop}): crop them with the same Crop card.'
        )


def same_shape_yx(first, second, label):
    """Raise `WorkflowError` unless the two arrays have the same T, Y, X."""
    first_shape = (first.shape[0], *first.shape[-2:])
    second_shape = (second.shape[0], *second.shape[-2:])
    if first_shape != second_shape:
        raise WorkflowError(
            f'{label}: the inputs have different sizes (T, Y, X '
            f'{first_shape} and {second_shape}).'
        )

