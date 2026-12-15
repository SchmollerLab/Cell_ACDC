"""Runners of the save cards: write an image or a segmentation (with its
acdc_output table) into the Position's Images folder, named like the other
modules name their files."""
import os

import numpy as np

from cellacdc import io, load
from cellacdc.myutils import image_utils
from . import data as execution_data
from . import engine

WorkflowError = execution_data.WorkflowError


def _endName(card):
    end_name = card.content['end_name']
    if not end_name:
        raise WorkflowError(f'{card.label} has no file name.')
    return end_name


def _basename(position):
    basename = position.basename
    return basename if basename.endswith('_') else f'{basename}_'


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
        context.logger_func(f'    Saving "{filepath}"...')
        image_utils.to_tiff(
            filepath, execution_data.squeeze_tzyx(image.data),
            SizeT=image.SizeT, SizeZ=image.SizeZ,
            PhysicalSizeZ=posData.PhysicalSizeZ,
            PhysicalSizeY=posData.PhysicalSizeY,
            PhysicalSizeX=posData.PhysicalSizeX,
            TimeIncrement=posData.TimeIncrement,
        )
        return {}


class SaveSegmentationRunner(engine.CardRunner):
    """Save input 0 (segmentation) as `<basename>segm_<end_name>.npz` and,
    if the data has a table (measurements of input 1, else the table of a
    tracker), `<basename>acdc_output_<end_name>.csv`, as the segmentation
    module does (`loadData.setFilePaths`, `<end name>_isSegm3D` in the
    metadata)."""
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

        posData = position.posData
        posData.setFilePaths(_endName(card))
        context.logger_func(f'    Saving "{posData.segm_npz_path}"...')
        io.savez_compressed(
            posData.segm_npz_path,
            execution_data.squeeze_tzyx(segm.data).astype(np.uint32)
        )
        posData.isSegm3D = segm.SizeZ > 1
        posData.saveMetadata()
        if table is None:
            return {}

        csv_path = posData.acdc_output_csv_path
        context.logger_func(f'    Saving "{csv_path}"...')
        load.store_copy_acdc_df(posData, csv_path, log_func=context.logger_func)
        load.save_acdc_df_file(table, csv_path)
        return {}
