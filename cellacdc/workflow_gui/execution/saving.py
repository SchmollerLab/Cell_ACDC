"""Runners of the save cards: write an image or a segmentation (with its
acdc_output table) into the Position's Images folder, named like the other
modules name their files.

The files always fit the Position: data cut by a Crop card is put back into
the whole frame (zeros outside, the coordinates of the table and of the
tracked lost centroids moved by the crop offset), and data whose frames,
z-slices or Y, X size do not fit the Position is refused.
"""
import os

import numpy as np

from cellacdc import acdc_regex, io, load
from cellacdc.myutils import image_utils, table_utils
from . import data as execution_data
from . import engine

WorkflowError = execution_data.WorkflowError


def _endName(card):
    end_name = card.content['end_name']
    if not end_name:
        raise WorkflowError(f'{card.label} has no file name.')
    # The rule of the card's dialog: a loaded or hand-edited file must not
    # write outside the Images folder
    if not acdc_regex.is_alphanumeric_filename(end_name, allow_space=False):
        raise WorkflowError(
            f'The file name "{end_name}" of {card.label} is not valid: use '
            'only letters, numbers, underscores and dashes.'
        )
    return end_name


def _basename(position):
    basename = position.basename
    return basename if basename.endswith('_') else f'{basename}_'


def _uncropped(data):
    """`data.data` in the whole frame of the Position (zeros outside the
    crop of a Crop card)."""
    crop = data.crop
    if crop is None:
        return data.data
    arr = data.data
    Y, X = arr.shape[-2:]
    whole = np.zeros((*arr.shape[:2], crop['SizeY'], crop['SizeX']), arr.dtype)
    whole[
        ..., crop['y_top']:crop['y_top'] + Y, crop['x_left']:crop['x_left'] + X
    ] = arr
    return whole


def _checkSizes(card, position, arr, z_sizes):
    """Raise `WorkflowError` unless `arr` ((T, Z, Y, X) in the whole frame)
    has the Position's SizeT, a Z in `z_sizes` and the Y, X of its
    images."""
    posData = position.posData
    T, Z = arr.shape[:2]
    YX = arr.shape[-2:]
    position_YX = tuple(posData.img_data_shape[-2:])
    if T != posData.SizeT or Z not in z_sizes or YX != position_YX:
        sizes = ' or '.join(str(size) for size in sorted(set(z_sizes)))
        raise WorkflowError(
            f'{card.label} gets data of {T} frames, {Z} z-slices and '
            f'{YX[0]} x {YX[1]} pixels, but the files of {position.relPath} '
            f'have {posData.SizeT} frames, {sizes} z-slices and '
            f'{position_YX[0]} x {position_YX[1]} pixels: the saved file '
            'would not fit the Position.'
        )


class SaveImageRunner(engine.CardRunner):
    """Save input 0 (image) as `<basename><end_name>.tif`, a new channel of
    the Position (ImageJ metadata from the Position's metadata)."""
    card_key = 'save_image'

    def run(self, card, inputs, position, context):
        image = self.input(card, inputs, 0, 'img')
        posData = position.posData
        filepath = os.path.join(
            position.images_path, f'{_basename(position)}{_endName(card)}.tif'
        )
        arr = _uncropped(image)
        _checkSizes(card, position, arr, (posData.SizeZ,))
        context.logger_func(f'    Saving "{filepath}"...')
        image_utils.to_tiff(
            filepath, execution_data.squeeze_tzyx(arr),
            SizeT=image.SizeT, SizeZ=image.SizeZ,
            PhysicalSizeZ=posData.PhysicalSizeZ,
            PhysicalSizeY=posData.PhysicalSizeY,
            PhysicalSizeX=posData.PhysicalSizeX,
            TimeIncrement=posData.TimeIncrement,
        )
        return {}


class SaveSegmentationRunner(engine.CardRunner):
    """Save input 0 (segmentation) as `<basename>segm_<end_name>.npz`, as
    the segmentation module does (`loadData.setFilePaths`, `<end
    name>_isSegm3D` in the metadata), with what the data has of:

    - the table (measurements of input 1, else the table of a tracker or of
      an input segmentation): `<basename>acdc_output_<end_name>.csv`;
    - the tracked lost centroids of the normal division tracker:
      `<basename>tracked_lost_centroids_<end_name>.json`.

    Existing files of these names that the data has nothing for are kept,
    as the segmentation module keeps them, with a warning in the log.
    Positions without metadata.csv are refused: the file would record
    guessed sizes."""
    card_key = 'save_segmentation'

    def run(self, card, inputs, position, context):
        segm = self.input(card, inputs, 0, 'segm')
        table = segm.table
        if 1 in inputs:
            metrics = self.input(card, inputs, 1, 'metrics')
            if metrics.measured is not segm:
                raise WorkflowError(
                    f'The measurements connected to input 2 of {card.label} '
                    'were computed on another segmentation than the one '
                    'connected to input 1: connect the segmentation that '
                    'was measured.'
                )
            table = metrics.data

        end_name = _endName(card)
        if 'segm' in end_name:
            raise WorkflowError(
                f'The file name "{end_name}" of {card.label} contains '
                '"segm", which would confuse the segmentation file names: '
                'choose another name.'
            )
        posData = position.posData
        if not posData.metadataFound:
            raise WorkflowError(
                f'{position.relPath} has no metadata.csv, so its sizes are '
                f'guesses: {card.label} would save them with the '
                'segmentation. Load the Position once in the segmentation '
                'module or in the GUI, which ask for its metadata.'
            )
        arr = _uncropped(segm)
        _checkSizes(card, position, arr, (1, posData.SizeZ))
        crop = segm.crop

        posData.setFilePaths(end_name)
        # The table first: one open in another program (PermissionError)
        # stops the run before the labels it describes are replaced
        kept = []
        csv_path = posData.acdc_output_csv_path
        if table is None:
            kept.append(csv_path)
        else:
            if crop is not None:
                table = table_utils.shift_xy_centroids(
                    table, crop['y_top'], crop['x_left']
                )
            context.logger_func(f'    Saving "{csv_path}"...')
            load.store_copy_acdc_df(
                posData, csv_path, log_func=context.logger_func
            )
            load.save_acdc_df_file(table, csv_path)

        context.logger_func(f'    Saving "{posData.segm_npz_path}"...')
        io.savez_compressed(
            posData.segm_npz_path,
            execution_data.squeeze_tzyx(arr).astype(np.uint32, copy=False)
        )
        posData.isSegm3D = segm.SizeZ > 1
        posData.saveMetadata()

        posData.trackedLostCentroidsPath()
        centroids = segm.tracked_lost_centroids
        if not centroids:
            # `saveTrackedLostCentroids` writes no file for {} either
            kept.append(posData.tracked_lost_centroids_json_path)
        else:
            dy, dx = (0, 0) if crop is None else (crop['y_top'], crop['x_left'])
            posData.saveTrackedLostCentroids({
                frame_i: [
                    [*centroid[:-2], centroid[-2] + dy, centroid[-1] + dx]
                    for centroid in frame_centroids
                ]
                for frame_i, frame_centroids in centroids.items()
            })

        for path in kept:
            if os.path.isfile(path):
                context.logger_func(
                    f'    WARNING: {card.label} saves no data for the '
                    f'existing file "{path}", which is kept: it may not '
                    'fit the new segmentation.'
                )
        return {}
