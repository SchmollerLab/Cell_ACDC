"""Runners of the input cards: a channel image or a segmentation file of the
Position (or a file chosen with Browse..., the same for every Position).
A part of the file (`Region`) is read alone where the format allows it
(`read_tzyx`)."""
import contextlib
import os
import zipfile

import h5py
import numpy as np
import pandas as pd
import tifffile

from cellacdc import config, load
from . import data as execution_data
from . import engine

WorkflowError = execution_data.WorkflowError


def _selection(card):
    selection = card.content['selected_value']
    if not selection:
        raise WorkflowError(f'Nothing is selected in {card.label}.')
    return selection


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


@contextlib.contextmanager
def _open_array(filepath):
    """The array of `filepath` (not squeezed), readable in parts without
    reading the rest where the format allows it: .npy and uncompressed .tif
    memory-mapped, the dataset of .h5 files; other formats (.npz,
    symlink.ini, compressed .tif, ...) read whole."""
    if filepath.endswith('.npy'):
        yield np.load(filepath, mmap_mode='r')
    elif filepath.endswith(('.tif', '.tiff')):
        try:
            arr = tifffile.memmap(filepath, mode='r')
        except ValueError:
            # Compressed or not contiguous
            arr = load.load_image_file(filepath)
        yield arr
    elif filepath.endswith('.h5'):
        with h5py.File(filepath, 'r') as h5f:
            yield h5f['data']
    else:
        yield load.load_image_file(filepath)


def read_tzyx(filepath, SizeT, SizeZ, region=engine.Region.ALL, segm=False):
    """`region` of the (T, Z, Y, X) data in `filepath` of a Position with
    `SizeT`, `SizeZ` (`data.to_tzyx`; `segm`: `data.segm_to_tzyx`), reading
    only the frames and z-slices from the first to the last asked where the
    format allows it (`_open_array`).

    Returns:
        tuple: (array in memory holding `region`, (SizeT, SizeZ) of the
            whole data).
    """
    name = f'"{os.path.basename(filepath)}"'
    to_tzyx = execution_data.segm_to_tzyx if segm else execution_data.to_tzyx
    if region == engine.Region.ALL:
        arr = to_tzyx(load.load_image_file(filepath), SizeT, SizeZ, name=name)
        return arr, arr.shape[:2]
    with _open_array(filepath) as source:
        shape = tuple(size for size in source.shape if size != 1)
        # Checks the shape: a broadcast array has no pixels
        full_tz = to_tzyx(
            np.broadcast_to(np.uint8(0), shape), SizeT, SizeZ, name=name
        ).shape[:2]
        wanted = (region.frame_indices(full_tz[0]), region.z_indices(full_tz[1]))
        # The axes of size > 1 are T (if SizeT > 1), Z (if SizeZ > 1), Y, X
        axes = iter(
            axis for axis, size in enumerate(source.shape) if size != 1
        )
        index = [slice(None)] * len(source.shape)
        for size, indices in zip(full_tz, wanted):
            if size > 1:
                index[next(axes)] = slice(indices[0], indices[-1] + 1)
        block = np.asarray(source[tuple(index)])
    block = block.reshape((
        *(indices[-1] - indices[0] + 1 for indices in wanted), *shape[-2:]
    ))
    # Fancy indexing: a copy in memory, also of memory-mapped files
    frames, z_slices = (np.subtract(indices, indices[0]) for indices in wanted)
    return block[frames][:, z_slices], full_tz


def _held(region, full_tz):
    """`WorkflowData` fields of data holding `region` of an output of
    sizes `full_tz` (none for the whole output)."""
    if region == engine.Region.ALL:
        return {}
    return {
        'frames': region.frames, 'z_slices': region.z_slices,
        'full_tz': tuple(full_tz),
    }


class _InputRunner(engine.CardRunner):
    def preparePosition(self, card, position):
        """Read the Position with the SizeT and SizeZ edited in the card
        (`edited_sizes`: {'SizeT', 'SizeZ'}, None if not edited), which
        must agree with its metadata.csv and with the other input cards."""
        # Missing in the files of older versions
        edited = card.content.get('edited_sizes')
        if edited is None:
            return
        sizes = (int(edited['SizeT']), int(edited['SizeZ']))
        posData = position.posData
        current = (posData.SizeT, posData.SizeZ)
        # A 2D segmentation (SizeZ 1 also for z-stack images) gives only
        # the SizeT of the Position
        is2Dsegm = (
            self.card_key == InputSegmRunner.card_key and sizes[1] == 1
        )
        if is2Dsegm:
            sizes = (sizes[0], current[1])
        if posData.metadataFound:
            if sizes != current:
                raise WorkflowError(
                    f'{card.label} reads the data with SizeT = {sizes[0]} '
                    f'and SizeZ = {sizes[1]}, but the metadata.csv of '
                    f'{position.relPath} has SizeT = {current[0]} and SizeZ '
                    f'= {current[1]}: correct the sizes in the card '
                    '(Metadata...) or in the metadata.csv file.'
                )
            return
        if position.sizesSetBy is not None and sizes != current:
            raise WorkflowError(
                f'{card.label} reads the data of {position.relPath} (no '
                f'metadata.csv) with SizeT = {sizes[0]} and SizeZ = '
                f'{sizes[1]}, but {position.sizesSetBy} with SizeT = '
                f'{current[0]} and SizeZ = {current[1]}: set the same sizes '
                'in both cards (Metadata...).'
            )
        posData.SizeT, posData.SizeZ = sizes
        if not is2Dsegm:
            position.sizesSetBy = card.label


class InputImageRunner(_InputRunner):
    """Channel image (`selected_value`: channel name, as the data structure
    names the files, or the path of a browsed file). A channel of a
    symlink.ini is read from its source file, which the output depends on
    with the symlink.ini (`file_dependencies`)."""
    card_key = 'input_image'

    @staticmethod
    def _filepath(card, position):
        """The file of the card's image in `position`, None if missing."""
        selection = _selection(card)
        if os.path.isabs(selection):
            return selection
        # The file of the channel as every module finds it (aligned data
        # of the data prep first)
        return load.get_filename_from_channel(
            position.images_path, selection, basename=position.basename
        ) or None

    def output_meta(self, card, input_metas, position):
        posData = position.posData
        return {0: execution_data.Meta('img', posData.SizeT, posData.SizeZ)}

    def file_dependencies(self, card, position):
        filepath = self._filepath(card, position)
        if filepath is None:
            return []
        # symlink.ini paths end with ';;<channel>': the image is read from
        # the channel's source file
        ini_path, _, channel = filepath.partition(';;')
        if not channel:
            return [filepath]
        cp = config.ConfigParser()
        cp.read(ini_path)
        return [ini_path, cp[f'channel_name.{channel}']['source_filepath']]

    def run(self, card, inputs, position, context, region=engine.Region.ALL):
        selection = _selection(card)
        filepath = self._filepath(card, position)
        if filepath is None:
            raise WorkflowError(
                f'The channel "{selection}" of {card.label} is missing '
                f'in {position.relPath}.'
            )
        posData = position.posData
        img, full_tz = read_tzyx(filepath, posData.SizeT, posData.SizeZ, region)
        return {0: execution_data.WorkflowData(
            'img', img, filename=segm_info_name(filepath, selection),
            **_held(region, full_tz)
        )}


def segm_info_name(filepath, channel):
    """Name of the rows of segmInfo.csv of the image file `filepath` of
    `channel`, as `load.loadData` names them (symlink.ini files are shared
    by the channels)."""
    filename, ext = os.path.splitext(os.path.basename(filepath))
    if ext.startswith('.ini;;'):
        filename = f'{filename};;{channel}'
    return filename


def _tablePath(position, selection):
    """Path of the acdc_output table of the Position's segmentation
    `selection` (e.g. 'segm_cp' -> `<basename>acdc_output_cp.csv`)."""
    # One replacement: the name `loadData.setFilePaths` gives the table
    endname = selection.replace('segm', 'acdc_output', 1)
    return os.path.join(position.images_path, f'{position.basename}{endname}.csv')


def _existingTable(position, selection):
    """The acdc_output table of the Position's segmentation `selection`,
    indexed by (frame_i, Cell_ID); None without the file. Read raw (no NaN
    -> 0 fill) with the compatibility fixes of every loader (e.g. the cell
    cycle columns that older versions did not save, which Set measurements
    reads)."""
    csv_path = _tablePath(position, selection)
    if not os.path.isfile(csv_path):
        return None
    return load._ensure_acdc_df_latest_compatibility(
        load.read_acdc_df_csv(csv_path)
    )


class InputSegmRunner(_InputRunner):
    """Segmentation file (`selected_value`: end name after the basename,
    e.g. 'segm' or 'segm_cp', as `load.get_endnames` lists them, or the
    path of a browsed file), with the existing acdc_output table of a
    segmentation of the Position (annotations, measurements)."""
    card_key = 'input_segmentation'

    @staticmethod
    def _filepath(card, position):
        """The card's segmentation file in `position`, None if missing."""
        selection = _selection(card)
        if os.path.isabs(selection):
            return selection
        # The .npz first: an old `_segm.npy` next to it is stale, as
        # `loadData.loadOtherFiles` reads them
        segm_files = sorted(
            load.get_segm_files(position.images_path),
            key=lambda file: not file.endswith('.npz')
        )
        return next((
            os.path.join(position.images_path, file)
            for file in segm_files
            if os.path.splitext(file)[0] == f'{position.basename}{selection}'
        ), None)

    def _checkedFilepath(self, card, position):
        filepath = self._filepath(card, position)
        if filepath is None:
            raise WorkflowError(
                f'The segmentation file "{_selection(card)}" of {card.label} '
                f'is missing in {position.relPath}.'
            )
        return filepath

    def output_meta(self, card, input_metas, position):
        posData = position.posData
        ndim = len(file_shape(self._checkedFilepath(card, position)))
        SizeZ = execution_data.segm_SizeZ(ndim, posData.SizeT, posData.SizeZ)
        selection = _selection(card)
        csv_path = None if os.path.isabs(selection) else _tablePath(position, selection)
        has_table = csv_path is not None and os.path.isfile(csv_path)
        return {0: execution_data.Meta(
            'segm', posData.SizeT, SizeZ, table=has_table,
            # The header only
            cell_cycle=has_table and 'cell_cycle_stage' in pd.read_csv(
                csv_path, nrows=0
            ).columns
        )}

    def file_dependencies(self, card, position):
        selection = _selection(card)
        filepath = self._filepath(card, position)
        paths = [] if filepath is None else [filepath]
        if not os.path.isabs(selection):
            paths.append(_tablePath(position, selection))
        return paths

    def run(self, card, inputs, position, context, region=engine.Region.ALL):
        selection = _selection(card)
        table = None
        filepath = self._checkedFilepath(card, position)
        if not os.path.isabs(selection):
            table = _existingTable(position, selection)
        posData = position.posData
        segm, full_tz = read_tzyx(
            filepath, posData.SizeT, posData.SizeZ, region, segm=True
        )
        if table is not None and region.frames is not None:
            frame_i = table.index.get_level_values('frame_i')
            table = table[frame_i.isin(region.frames)]
        return {0: execution_data.WorkflowData(
            'segm', segm.astype('uint32', copy=False), table=table,
            **_held(region, full_tz)
        )}
