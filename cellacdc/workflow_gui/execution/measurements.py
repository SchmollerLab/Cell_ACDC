"""Runner of the Set measurements card: the measurements of the Compute
measurements utility (`cli.ComputeMeasurementsKernel`), computed in memory."""
import copy
import glob
import os
import re

import numpy as np
import pandas as pd

from cellacdc import cli, measurements
from . import data as execution_data
from . import engine
from . import segmentation as segmentation_runners

WorkflowError = execution_data.WorkflowError


class _KernelLogger:
    """What `cli.ComputeMeasurementsKernel` calls on its logger, written to
    the log of the run."""
    def __init__(self, logger_func):
        self.logger_func = logger_func

    def log(self, message, level='INFO'):
        self.logger_func(message)

    def exception(self, message):
        self.logger_func(message)


def _check_2D(card, port, data, position):
    # The card offers only the names of 2D measurements (no `_maxProj`, ...)
    if data.SizeZ > 1:
        raise WorkflowError(
            f'Input {port + 1} of {card.label} is a z-stack in '
            f'{position.relPath}: only 2D data can be measured so far. Make '
            'the images 2D with a "Z-stack manipulation" card and use a 2D '
            'segmentation.'
        )


def _by_frame(data):
    """The (T, Y, X) array of 2D `data` indexed by Position frame: its own
    when it holds every frame, else zeros (pages allocated only when
    written) with the frames it holds."""
    arr = data.data[:, 0]
    if data.frames is None:
        return arr
    by_frame = np.zeros((data.SizeT, *arr.shape[1:]), arr.dtype)
    by_frame[list(data.frames)] = arr
    return by_frame


class SetMeasurementsRunner(engine.CardRunner):
    """Measure the segmentation of input 0 and the images of the inputs n
    >= 1 (the channels "Input n" of the selection, columns
    "Input n_<measurement>"). The output is the whole acdc_output table to
    save (base columns, the table of a tracker if the segmentation has one,
    the measurements), which the Save segmentation card writes. The
    segmentation and the images must have the same `crop` (kept in the
    output); selected measurements that cannot be computed (e.g. a combined
    measurement missing on this computer), failing combined measurement
    equations and errors of custom measurements stop the run. A
    segmentation without objects gives a table without rows.

    Only the frames asked are measured (`run(frames=)` of the kernel): the
    images of these frames, the segmentation also of the previous frame
    (velocity) and of the next one (`disappears_before_end`); a
    segmentation that may have a table is measured whole (the columns and
    dtypes depend on which frames of the table are measured, the derived
    cell cycle columns on every frame). `disappears_before_end` also
    compares the frames before and after a frame without objects, unlike
    the Compute measurements utility (which stops at the first one)."""
    card_key = 'set_measurements'

    def read_content(self, path):
        """The selection mapper of the .ini file (dialog's `getContent()`)."""
        return {'selection_mapper': segmentation_runners.read_ini(path)}

    def output_meta(self, card, input_metas, position):
        segm = self.inputMeta(card, input_metas, 0, 'segm')
        return {0: execution_data.Meta('metrics', segm.SizeT, 1)}

    def file_dependencies(self, card, position):
        # The combined measurement equations, read when the card runs: the
        # Position's and the user's (`setCombineMetricsConfig`)
        return [
            position.posData.custom_combine_metrics_path,
            *sorted(glob.glob(
                os.path.join(measurements.acdc_metrics_path, '*.ini')
            )),
        ]

    def input_regions(self, card, region, input_metas, position):
        segm = self.inputMeta(card, input_metas, 0, 'segm')
        if segm.table or segm.cell_cycle:
            return super().input_regions(card, region, input_metas, position)
        frames = region.frame_indices(segm.SizeT)
        regions = dict.fromkeys(card.inputs, execution_data.Region(frames))
        # shortcut: always the previous frame, whether the velocity is
        # computed is known only once the kernel resolved the inputs of the
        # combined measurements; ask it only then if previews are too slow
        regions[0] = execution_data.Region([
            frame_i for frame in frames
            for frame_i in (frame - 1, frame, frame + 1)
            if 0 <= frame_i < segm.SizeT
        ])
        return regions

    def run(self, card, inputs, position, context, region=engine.Region.ALL):
        segm = self.input(card, inputs, 0, 'segm')
        # A copy: the kernel works on the data set here
        posData = copy.copy(position.posData)
        if segm.crop is not None:
            # shortcut: no alignment padding is masked out of the auto
            # background of crops; shift the masked rows by the crop offset
            # when crops touching the frame edge need it
            posData.loaded_shifts = None
        kernel = cli.ComputeMeasurementsKernel(
            _KernelLogger(context.logger_func), '', False
        )
        kernel.set_metrics_from_selection_mapper(
            card.content['selection_mapper'], posData
        )

        _check_2D(card, 0, segm, position)
        segm_data = _by_frame(segm)
        frames = region.frame_indices(segm.SizeT)
        if segm.table is not None:
            if segm.is_partial:
                raise WorkflowError(
                    f'{card.label} got a part of a segmentation with a '
                    'table: the output meta of a card upstream does not '
                    'tell that it may have one.'
                )
            frames = segm.frame_indices
        images = {}
        for channel in kernel.chNamesToProcess:
            match = re.fullmatch(r'Input (\d+)', channel)
            if match is None:
                raise WorkflowError(
                    f'{card.label} measures "{channel}", which is not one '
                    'of its inputs ("Input 1", "Input 2", ...).'
                )
            port = int(match.group(1))
            image = self.input(card, inputs, port, 'img')
            _check_2D(card, port, image, position)
            image_data = _by_frame(image)
            execution_data.same_shape_yx(
                segm_data, image_data, f'{card.label} in {position.relPath}'
            )
            execution_data.same_crop(
                segm, image,
                f'The segmentation and input {port + 1} of {card.label} '
                f'in {position.relPath}'
            )
            # Named like the files of the channels (`setLoadedChannelNames`)
            images[f'{posData.basename}{channel}'] = image_data

        posData.chNames = kernel.ch_names
        # Adds the user's channel combined measurements of the inputs
        posData.setCombineMetricsConfig(
            ini_path=posData.custom_combine_metrics_path
        )
        posData.SizeT, posData.SizeZ = segm.SizeT, 1
        posData.segm_data = segm_data
        posData.segmFound = True
        posData.acdc_df = segm.table
        posData.fluo_data_dict = images
        posData.fluo_bkgrData_dict = dict.fromkeys(images)
        uncomputable = kernel.uncomputable_selected_measurements(posData)
        if uncomputable:
            raise WorkflowError(
                f'{card.label} cannot compute these selected measurements '
                f'in {position.relPath}: {", ".join(uncomputable)}. Their '
                'custom measurement or combined measurement equation might '
                'be missing on this computer, they need z-stacks, or the '
                'data prep background (workflows do not read it). Select '
                'the measurements again in the card.'
            )

        table = kernel.run(
            posData=posData, stop_frame_n=segm.SizeT, return_table=True,
            frames=frames
        )
        if table is None:
            # Every frame is empty: the kernel returns no table
            context.logger_func(
                f'    {card.label}: the segmentation has no objects in '
                f'{position.relPath}, the measurements table has no rows.'
            )
            table = pd.DataFrame(
                columns=['x_centroid', 'y_centroid'],
                index=pd.MultiIndex.from_tuples([], names=['frame_i', 'Cell_ID'])
            )
        # In the coordinates of the (cropped) data: the Save card shifts it
        return {0: execution_data.WorkflowData(
            'metrics', table, crop=segm.crop,
            frames=None if frames == tuple(range(segm.SizeT)) else frames,
            full_tz=(segm.SizeT, 1)
        )}
