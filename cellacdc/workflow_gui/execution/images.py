"""Runners of the image cards: combine channels, pre-processing, z-stack
manipulation and crop."""
import copy
import dataclasses
import os

import numpy as np

from cellacdc import config, load
from cellacdc.core import (
    combine_channels as core_combine_channels,
    images as core_images,
    preprocessing as core_preprocessing,
)
from cellacdc.myutils import image_utils
from . import data as execution_data
from . import engine

WorkflowError = execution_data.WorkflowError

# Keys of the combine channels content that are not steps
_COMBINE_OPTIONS = ('formula', 'keep_input_data_type', 'save_as_segm')

# Collapse modes of the z-stack card that project
_Z_PROJECTIONS = {
    'max': 'max z-projection',
    'mean': 'mean z-projection',
    'median': 'median z-proj.',
}


def _imageOrSegm(card, inputs, port):
    """The image or segmentation connected to input `port` of `card`."""
    data = inputs.get(port)
    kind = 'segm' if data is not None and data.kind == 'segm' else 'img'
    return engine.CardRunner.input(card, inputs, port, kind)


def _imageOrSegmMeta(card, input_metas, port):
    """The `data.Meta` of the image or segmentation of input `port`."""
    meta = input_metas.get(port)
    kind = 'segm' if meta is not None and meta.kind == 'segm' else 'img'
    return engine.CardRunner.inputMeta(card, input_metas, port, kind)


def _withoutAnnotations(source, card, position, context, **changes):
    """`source` (input data) with `changes`, without its annotation table
    and tracked lost centroids, which the card makes wrong (it changes the
    objects); logs that they are not passed on."""
    if source.table is not None or source.tracked_lost_centroids is not None:
        context.logger_func(
            f'    {card.label}: the annotations (table, lost centroids) of '
            f'{position.relPath} are not passed on: the card changes the '
            'objects; put it before the Track card to keep the lineage.'
        )
    return dataclasses.replace(
        source, table=None, tracked_lost_centroids=None, **changes
    )


class CombineChannelsRunner(engine.CardRunner):
    """Combine the inputs with the recipe of the card (the Combine channels
    dialog's `getContent()`: steps '1'..'N', `formula`,
    `keep_input_data_type`, `save_as_segm`) by
    `core_combine_channels.combine_arrays`. Step n is input n - 1 (the
    `channel` texts of the steps are not renumbered when a step is
    removed); whether it is a segmentation comes from the input's type.
    Each step is normalized over the whole Position (as the Combine
    channels utility does). The output is a segmentation if
    `save_as_segm`, else an image.

    Inputs must have the same T, Y, X and crop (`WorkflowData.crop`, kept
    by the output); a z-stack may be combined with 2D data (Z = 1,
    broadcast over z).
    """
    card_key = 'combine_channels'

    @staticmethod
    def _steps(card):
        """{step number: step} in step order."""
        steps = dict(sorted(
            (int(key), step) for key, step in card.content.items()
            if key not in _COMBINE_OPTIONS
        ))
        if not steps:
            raise WorkflowError(f'{card.label} has no steps.')
        return steps

    def output_meta(self, card, input_metas, position):
        metas = [
            _imageOrSegmMeta(card, input_metas, step_n - 1)
            for step_n in self._steps(card)
        ]
        z_sizes = {meta.SizeZ for meta in metas}
        kind = 'segm' if card.content['save_as_segm'] else 'img'
        return {0: execution_data.Meta(
            kind, metas[0].SizeT, None if None in z_sizes else max(z_sizes)
        )}

    def prepare(self, card, context):
        # The formula comes from a file: checked before any Position
        steps = self._steps(card)
        formula = card.content['formula']
        if formula:
            names = [step['name'] for step in steps.values()]
            try:
                core_combine_channels.parse_formula(formula, names)
            except ValueError as err:
                raise WorkflowError(
                    f'The formula of {card.label} is invalid: {err}'
                ) from err
        return True

    def run(self, card, inputs, position, context, region=engine.Region.ALL):
        content = card.content
        steps = self._steps(card)
        data = {
            step_n: _imageOrSegm(card, inputs, step_n - 1)
            for step_n in steps
        }
        first = data[min(steps)]
        for step_n, step_data in data.items():
            execution_data.same_shape_yx(
                first.data, step_data.data, f'Input {step_n} of {card.label}'
            )
            execution_data.same_crop(
                first, step_data,
                f'Input {min(steps)} and input {step_n} of {card.label} in '
                f'{position.relPath}'
            )
        z_sizes = {step_data.SizeZ for step_data in data.values()} - {1}
        if len(z_sizes) > 1:
            raise WorkflowError(
                f'The inputs of {card.label} have different numbers of '
                f'z-slices ({sorted(z_sizes)}) in {position.relPath}.'
            )
        save_as_segm = content['save_as_segm']
        has_images = any(step_data.kind == 'img' for step_data in data.values())
        if save_as_segm and has_images:
            raise WorkflowError(
                f'{card.label} saves the result as a segmentation, but '
                'some inputs are images: connect only segmentations or '
                'uncheck "Save as segmentation".'
            )
        output, txt = core_combine_channels.combine_arrays(
            steps,
            {step_n: step_data.data for step_n, step_data in data.items()},
            {step_n: step_data.kind == 'segm' for step_n, step_data in data.items()},
            content['formula'], content['keep_input_data_type'],
            output_as_segm=save_as_segm,
        )
        if txt:
            context.logger_func(f'    {txt}')
        kind = 'segm' if save_as_segm else 'img'
        return {0: execution_data.WorkflowData(kind, output, crop=first.crop)}


class PreprocessImageRunner(engine.CardRunner):
    """Pre-process the image with the recipe of the card (INI file,
    `core_preprocessing.read_recipe_ini`), on every frame as the GUI's
    "Apply to all frames" does (`preprocess_video_from_recipe`; 2D images
    as (T, Y, X), z-stacks as (T, Z, Y, X)). With `keep_input_data_type`
    the result gets the input's dtype as in the pre-processing utilities
    (`image_utils.convert_to_dtype_or_cast`)."""
    card_key = 'preprocess_image'

    def read_content(self, path):
        return core_preprocessing.read_recipe_ini(path)

    def output_meta(self, card, input_metas, position):
        return {0: self.inputMeta(card, input_metas, 0, 'img')}

    def prepare(self, card, context):
        if not card.content['recipe']:
            raise WorkflowError(f'{card.label} has no pre-processing steps.')
        # The steps' init functions (e.g. BaSiCpy installs its
        # dependencies), once per run as the dialog's `recipe()` does
        for step in card.content['recipe']:
            init = config.PREPROCESS_INIT_MAPPER.get(step['method'])
            if init is not None:
                init['function'](**step['kwargs'])
        return True

    def run(self, card, inputs, position, context, region=engine.Region.ALL):
        image = self.input(card, inputs, 0, 'img')
        arr = image.data
        video = arr[:, 0] if image.SizeZ == 1 else arr
        # The steps write into the array and add keys to their kwargs
        output = core_preprocessing.preprocess_video_from_recipe(
            video.copy(), copy.deepcopy(card.content['recipe'])
        )
        # BaSiCpy squeezes its output
        output = output.reshape(arr.shape)
        if card.content['keep_input_data_type']:
            output = image_utils.convert_to_dtype_or_cast(output, arr.dtype)
        return {0: dataclasses.replace(image, data=output)}


def _segmInfoZSlices(card, image, position):
    """(z-slice, z-projection) per frame of the data prep (segmInfo.csv
    rows of the image's file)."""
    segmInfo_df = position.posData.segmInfo_df
    if segmInfo_df is None:
        raise WorkflowError(
            f'{card.label} uses the z-slices of the data prep, but '
            f'{position.relPath} has no segmInfo.csv: run the data prep '
            'module on it or select another mode.'
        )
    if image.filename is None:
        raise WorkflowError(
            f'{card.label} uses the z-slices of the data prep, which are '
            'saved per channel file, but its input is not a channel image '
            'of an input card: connect one or select another mode.'
        )
    rows = [(image.filename, frame_i) for frame_i in range(image.SizeT)]
    missing = [
        frame_i for frame_i, row in enumerate(rows)
        if row not in segmInfo_df.index
    ]
    if missing:
        raise WorkflowError(
            f'{card.label}: segmInfo.csv of {position.relPath} has no '
            f'z-slice for frames {missing} of "{image.filename}": run the '
            'data prep module on it or select another mode.'
        )
    return [
        (
            int(segmInfo_df.at[row, 'z_slice_used_dataPrep']),
            segmInfo_df.at[row, 'which_z_proj'],
        )
        for row in rows
    ]


class ZStackManipulationRunner(engine.CardRunner):
    """Collapse a z-stack to 2D (`collapse_3d_to_2d`, only for inputs with
    more than one z-slice) or repeat 2D data over `num_expand_slices`
    z-slices (`expand_2d_to_3d` 'repeat', only for inputs with one
    z-slice). The card stores both modes: the input decides which applies.

    Expanding keeps the annotation table of a segmentation (its tracked
    lost centroids are 2D: not passed on); collapsing does not pass them on
    (`_withoutAnnotations`: the objects change).

    Collapse modes: 'max', 'mean', 'median' projections (for
    segmentations only 'max', which keeps the IDs (the highest ID wins
    where objects overlap in z): mean and median would make new IDs),
    'single_plane_z_slice' (1-based), 'single_plane_data_prep_loaded'
    (each Position's segmInfo.csv rows of the input's file, as the
    segmentation module uses them: 0-based z-slice and z-projection of
    each frame) and 'single_plane_data_prep_browse' (the 0-based z-slices
    of each frame stored in the card). Projections use
    `core_images.z_project` (mean and median give floats).
    """
    card_key = 'zstack_manipulation'

    def output_meta(self, card, input_metas, position):
        meta = _imageOrSegmMeta(card, input_metas, 0)
        content = card.content
        collapses = content['collapse_3d_to_2d'] != 'none'
        expands = content['expand_2d_to_3d'] != 'none'
        SizeZ = meta.SizeZ
        if SizeZ is None:
            # 2D whatever the input is
            SizeZ = 1 if collapses and not expands else None
        elif SizeZ == 1 and expands:
            SizeZ = content['num_expand_slices']
        elif SizeZ > 1 and collapses:
            SizeZ = 1
        return {0: dataclasses.replace(meta, SizeZ=SizeZ)}

    def file_dependencies(self, card, position):
        if card.content['collapse_3d_to_2d'] == 'single_plane_data_prep_loaded':
            return [position.posData.segmInfo_df_csv_path]
        return []

    def run(self, card, inputs, position, context, region=engine.Region.ALL):
        data = _imageOrSegm(card, inputs, 0)
        content = card.content
        arr = data.data
        if data.SizeZ == 1:
            if content['expand_2d_to_3d'] == 'none':
                return {0: data}
            output = np.repeat(arr, content['num_expand_slices'], axis=1)
            if data.tracked_lost_centroids is not None:
                context.logger_func(
                    f'    {card.label}: the tracked lost centroids of '
                    f'{position.relPath} are not passed on: they are 2D.'
                )
            return {0: dataclasses.replace(
                data, data=output, tracked_lost_centroids=None
            )}

        mode = content['collapse_3d_to_2d']
        if mode == 'none':
            return {0: data}
        if mode in _Z_PROJECTIONS:
            z_slices = [(None, _Z_PROJECTIONS[mode])] * data.SizeT
        elif mode == 'single_plane_z_slice':
            z_slices = [
                (content['single_plane_z_slice'] - 1, 'single z-slice')
            ] * data.SizeT
        elif mode == 'single_plane_data_prep_loaded':
            z_slices = _segmInfoZSlices(card, data, position)
        elif mode == 'single_plane_data_prep_browse':
            values = content['single_plane_browse_values'] or []
            if len(values) != data.SizeT:
                raise WorkflowError(
                    f'{card.label} has {len(values)} z-slices from '
                    f'"{content["single_plane_browse_source"]}", but the '
                    f'input of {position.relPath} has {data.SizeT} frames: '
                    'browse a table with one z-slice per frame.'
                )
            z_slices = [(z, 'single z-slice') for z in values]
        else:
            raise WorkflowError(f'{card.label} has an unknown mode "{mode}".')

        for z, how in z_slices:
            if data.kind == 'segm' and how in ('mean z-projection', 'median z-proj.'):
                raise WorkflowError(
                    f'{card.label} cannot make a {how} of a segmentation '
                    '(it would create new IDs): select the maximum '
                    'projection or a single plane.'
                )
            if how == 'single z-slice' and not 0 <= z < data.SizeZ:
                raise WorkflowError(
                    f'{card.label} uses z-slice {z + 1}, but the input of '
                    f'{position.relPath} has {data.SizeZ} z-slices.'
                )
        output = np.stack([
            core_images.z_project(frame, how, z)
            for frame, (z, how) in zip(arr, z_slices)
        ])[:, np.newaxis]
        return {0: _withoutAnnotations(
            data, card, position, context, data=output
        )}


class CropImagesRunner(engine.CardRunner):
    """Crop to the rectangular ROI `selected_roi_id` of the data prep:
    each Position's own ROI table ('crop_data_prep_loaded') or the table
    `crop_browse_source` ('crop_data_browse', the same for every Position;
    read by `load.read_dataprep_roi_coords_csv`). Images already cropped to
    the ROI by the data prep (Y, X sizes equal to the ROI's) are passed
    through. The ROI is in the coordinates of the Position's frame, moved
    by the `crop` of an input already cropped by another Crop card; the
    output's `crop` adds its offset to the input's (the frame size stays
    the Position's). Segmentations keep their IDs, but not their annotations
    (`_withoutAnnotations`: objects may be cut).
    """
    card_key = 'crop_images'

    def output_meta(self, card, input_metas, position):
        return {0: _imageOrSegmMeta(card, input_metas, 0)}

    def file_dependencies(self, card, position):
        mode = card.content['crop_images_mode']
        if mode == 'crop_data_browse':
            return [card.content['crop_browse_source']]
        if mode == 'crop_data_prep_loaded':
            return [position.posData.dataPrepROI_coords_path]
        return []

    def _roiTable(self, card, position):
        if card.content['crop_images_mode'] == 'crop_data_browse':
            csv_path = card.content['crop_browse_source']
            if not os.path.isfile(csv_path):
                raise WorkflowError(
                    f'The crop source "{csv_path}" of {card.label} is missing.'
                )
            roi_df = load.read_dataprep_roi_coords_csv(csv_path)
            if roi_df is None:
                raise WorkflowError(
                    f'The crop source "{csv_path}" of {card.label} has no '
                    '"description" and "value" columns.'
                )
            return roi_df

        posData = position.posData
        if posData.dataPrep_ROIcoords is not None:
            return posData.dataPrep_ROIcoords
        if len(posData.dataPrepFreeRoiPoints) > 0:
            raise WorkflowError(
                f'{card.label} crops to the ROI of the data prep, but '
                f'{position.relPath} has only a free-hand ROI, which cannot '
                'crop: draw a rectangular ROI in the data prep module.'
            )
        raise WorkflowError(
            f'{card.label} crops to the ROI of the data prep, but '
            f'{position.relPath} has none: set a ROI in the data prep module '
            'or select another crop source.'
        )

    def run(self, card, inputs, position, context, region=engine.Region.ALL):
        data = _imageOrSegm(card, inputs, 0)
        content = card.content
        mode = content['crop_images_mode']
        if mode == 'none':
            return {0: data}
        if mode not in ('crop_data_prep_loaded', 'crop_data_browse'):
            raise WorkflowError(f'{card.label} has an unknown mode "{mode}".')

        roi_df = self._roiTable(card, position)
        roi_id = content['selected_roi_id']
        if roi_id not in roi_df.index.get_level_values(0):
            raise WorkflowError(
                f'The crop source of {card.label} has no ROI {roi_id} for '
                f'{position.relPath}.'
            )
        coords = load.dataprep_roi_coords(roi_df, roi_id)
        if data.crop is not None:
            # ROIs are in the Position's frame: into the cropped input's
            for side in ('y_top', 'y_bottom'):
                coords[side] -= data.crop['y_top']
            for side in ('x_left', 'x_right'):
                coords[side] -= data.crop['x_left']
        Y, X = data.data.shape[-2:]
        if (Y, X) == (coords['size_y'], coords['size_x']):
            # Cropped by the data prep (or the ROI is the whole image)
            return {0: data}

        is_cropped = (
            mode == 'crop_data_prep_loaded'
            and float(roi_df.at[(roi_id, 'cropped'), 'value']) > 0
        )
        if is_cropped:
            raise WorkflowError(
                f'The data prep cropped the images of {position.relPath} to '
                f'ROI {roi_id} ({coords["size_y"]} x {coords["size_x"]} '
                f'pixels), but the input of {card.label} has {Y} x {X} '
                'pixels.'
            )
        is_inside = (
            0 <= coords['x_left'] < coords['x_right'] <= X
            and 0 <= coords['y_top'] < coords['y_bottom'] <= Y
        )
        if not is_inside:
            raise WorkflowError(
                f'ROI {roi_id} of {card.label} (x: {coords["x_left"]}-'
                f'{coords["x_right"]}, y: {coords["y_top"]}-'
                f'{coords["y_bottom"]}) is not inside the input of '
                f'{position.relPath} ({Y} x {X} pixels).'
            )
        output = data.data[
            ...,
            coords['y_top']:coords['y_bottom'],
            coords['x_left']:coords['x_right']
        ].copy()
        crop = data.crop or {'y_top': 0, 'x_left': 0, 'SizeY': Y, 'SizeX': X}
        crop = {
            **crop,
            'y_top': crop['y_top'] + coords['y_top'],
            'x_left': crop['x_left'] + coords['x_left'],
        }
        return {0: _withoutAnnotations(
            data, card, position, context, data=output, crop=crop
        )}
