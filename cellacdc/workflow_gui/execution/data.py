"""Data of a workflow run: what flows between cards (`WorkflowData`) and the
Positions they run on (`Position`)."""
import dataclasses
import os

import tifffile

from cellacdc import load
from cellacdc.myutils import filesystem


class WorkflowError(Exception):
    """A workflow that cannot run on its data (unknown card, input not
    connected, channel missing in a Position, shapes not matching, ...)."""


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
        measured (WorkflowData): For 'metrics', the segmentation measured.
        crop (dict): Where `data` lies in the Position's frame when a Crop
            card cut it: {'y_top', 'x_left', 'SizeY', 'SizeX'} (the last two
            the size of the uncropped frame); None for the whole frame.
        tracked_lost_centroids (dict): For 'segm' of the normal division
            tracker, {frame_i: centroids of the mothers that divided}, in the
            coordinates of `data` (saved next to the segmentation, as
            `loadData.fromTrackerToAcdcDf` does).

    Cards that keep the geometry and the IDs make their output with
    `dataclasses.replace(input, data=..., ...)`, so that every field follows
    the data; they reset the fields their change makes wrong.
    """
    kind: str
    data: object
    filename: str = None
    table: object = None
    measured: 'WorkflowData' = None
    crop: dict = None
    tracked_lost_centroids: dict = None

    @property
    def SizeT(self):
        return self.data.shape[0]

    @property
    def SizeZ(self):
        return self.data.shape[1]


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


def segm_to_tzyx(arr, SizeT, SizeZ, name='The segmentation'):
    """`to_tzyx` for a segmentation, which is 2D also for z-stack images."""
    if SizeZ > 1 and arr.ndim == 2 + (SizeT > 1):
        SizeZ = 1
    return to_tzyx(arr, SizeT, SizeZ, name=name)


def squeeze_tzyx(arr):
    """(T, Z, Y, X) `arr` without the T and Z axes of size 1: the layout of
    the files of Cell-ACDC."""
    if arr.shape[1] == 1:
        arr = arr[:, 0]
    if arr.shape[0] == 1:
        arr = arr[0]
    return arr


def first_channel_file(images_path):
    """(file path, channel name) of the first channel of the Position in
    `images_path` that has a file, in the order of `getBasenameAndChNames`
    (the file of the channel as every module finds it).

    Raises:
        FileNotFoundError: The Position has no channel file.
    """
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


class Position:
    """A Position of the workflow's experiment folders, loaded as the
    segmentation module and the workflow window load a Position: its first
    channel file (`first_channel_file`; the image gives SizeY/SizeX and,
    without metadata.csv, SizeT/SizeZ; a .tif with metadata.csv is read
    only for its header), basename, file paths (`buildPaths`), metadata
    (SizeT, SizeZ, physical sizes), segmInfo.csv and the data prep ROIs.
    The input cards read its images (the pixels of the first channel are
    not kept: `posData.img_data_shape` stays).

    Args:
        images_path (str): The Position's Images folder.

    Attributes:
        sizesSetBy (str): Label of the input card whose edited sizes
            (`edited_sizes`) the Position uses because it has no
            metadata.csv, else None.
    """
    def __init__(self, images_path):
        self.images_path = images_path
        self.sizesSetBy = None
        filePath, chName = first_channel_file(images_path)
        posData = load.loadData(filePath, chName)
        posData.getBasenameAndChNames()
        posData.buildPaths()
        hasMetadata = os.path.exists(posData.metadata_csv_path)
        if hasMetadata and posData.ext in ('.tif', '.tiff'):
            # Only Y, X are needed: the header, not the whole stack
            with tifffile.TiffFile(filePath) as tif:
                posData.img_data_shape = tif.series[0].shape[-2:]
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

