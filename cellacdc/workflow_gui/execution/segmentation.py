"""Runners of the segmentation cards: segment (model or thresholding),
post-process and track.

Models and trackers are prepared once per run (`prepare`, on the GUI thread
in the GUI: environments and installs may ask questions) and run on every
Position like the segmentation module runs them (`cli.SegmKernel`).

Regions (`CardRunner.input_regions`): Segment and Post-process compute the
frames asked from every z-slice of them, Track and the models that may
segment the whole time-lapse at once read every frame.
"""
import dataclasses
import os

import numpy as np

from cellacdc import cli, config, features
from cellacdc.core import (
    segmentation as core_segmentation,
    tracking as core_tracking,
)
from cellacdc.myutils import downloads, segm_models
from cellacdc.service import model_execution
from . import data as execution_data
from . import engine

WorkflowError = execution_data.WorkflowError

# Choices of the Segment card that use the thresholding dialog
THRESHOLDING_CHOICES = (None, 'Automatic thresholding', 'thresholding')


def read_ini(path):
    """{section: {option: text}} of the INI file of a card."""
    cp = config.ConfigParser()
    cp.read(path)
    return {section: dict(cp[section]) for section in cp.sections()}


def parse_params(card, section, argspecs):
    """The parameters of `section` of the card's INI content, cast with the
    argument specs of the model or tracker as `acdc -p` does."""
    if section not in card.content:
        raise WorkflowError(
            f'The settings of {card.label} have no section "[{section}]".'
        )
    params = {
        name: config.text_to_value(value)
        for name, value in card.content[section].items()
    }
    return segm_models.parse_model_params(argspecs, params)


def frames_tzyx(frames, image, card, position):
    """The per-frame labels of a model or tracker ((Y, X) or (Z, Y, X)
    with the sizes of `image`, one per frame it holds) as a (T, Z, Y, X)
    uint32 segmentation."""
    T, Z, Y, X = image.data.shape
    shapes = sorted({np.shape(lab) for lab in frames})
    if len(frames) != T or shapes not in ([(Y, X)], [(Z, Y, X)]):
        raise WorkflowError(
            f'{card.label} got labels of shapes {shapes} for '
            f'{len(frames)} frames on {position.relPath}, expected {T} '
            f'frames of shape {(Y, X)} or {(Z, Y, X)}.'
        )
    # Filled frame by frame: no stacked copy next to the list (GB videos)
    out = np.empty((T, Z if shapes == [(Z, Y, X)] else 1, Y, X), np.uint32)
    for frame_i, lab in enumerate(frames):
        out[frame_i] = lab
    return out


def _squeezeZ(arr):
    """(T, Z, Y, X) `arr` without its Z axis if Z = 1."""
    return arr[:, 0] if arr.shape[1] == 1 else arr


def _frames_of(region, card):
    """{port: Region} asking every connected input for every z-slice of
    the frames of `region`."""
    return dict.fromkeys(card.inputs, execution_data.Region(region.frames))


@dataclasses.dataclass
class _SegmModel:
    execution: model_execution.ModelExecution
    model: object = None
    segment_kwargs: dict = None
    segment3DT: bool = False


class SegmentRunner(engine.CardRunner):
    """Segment input 0 (image) with the model of `card.choice` (with input 1
    as second channel when it is connected, cropped as input 0) or with
    automatic thresholding ("Segment 3D volume" only for z-stacks: the card
    keeps the choice for 2D inputs). The segmentation keeps the input's
    `crop`; models running in this process get a copy of the image (they
    may write into it). Frames are segmented one at a time (the model gets
    the Position frame as `frame_i`), except 2D time-lapses given whole to
    models with `segment3DT` (unless "Reduce memory usage"), which therefore
    read every frame also for a part of the output."""
    card_key = 'segment'

    def read_content(self, path):
        return read_ini(path)

    def output_meta(self, card, input_metas, position):
        meta = self.inputMeta(card, input_metas, 0, 'img')
        if card.choice not in THRESHOLDING_CHOICES:
            # Models give 2D or 3D labels of z-stacks
            SizeZ = 1 if meta.SizeZ == 1 else None
        else:
            section = 'thresholding.segment'
            if section not in card.content:
                raise WorkflowError(
                    f'The settings of {card.label} have no section '
                    f'"[{section}]".'
                )
            # 3D labels of z-stacks also without "Segment 3D volume" (each
            # z-slice thresholded, the stack labelled in 3D)
            SizeZ = meta.SizeZ
        return {0: execution_data.Meta('segm', meta.SizeT, SizeZ)}

    def input_regions(self, card, region, input_metas, position):
        meta = self.inputMeta(card, input_metas, 0, 'img')
        # Known only once the model is prepared (`segment3DT`): thresholding
        # has none
        might_segment3DT = (
            card.choice not in THRESHOLDING_CHOICES
            and meta.SizeT > 1 and meta.SizeZ in (1, None)
            and not config.text_to_value(card.content.get(
                f'{card.choice}.additional_segm_params', {}
            ).get('Reduce memory usage', 'False'))
        )
        if might_segment3DT:
            return super().input_regions(card, region, input_metas, position)
        return _frames_of(region, card)

    def prepare(self, card, context):
        if card.choice in THRESHOLDING_CHOICES:
            # No environment: thresholding needs only scikit-image
            model_name = 'thresholding'
            execution = model_execution.ModelExecution(
                model_name, log_func=context.logger_func, use_model_env=False
            )
        else:
            model_name = card.choice
            factory = context.model_execution_factory or (
                lambda name: model_execution.ModelExecution(
                    name, log_func=context.logger_func
                )
            )
            execution = factory(model_name)
        resource = _SegmModel(execution)
        context.resources[card.card_id] = resource

        spec = execution.prepare()
        if spec is None:
            return False
        init_argspecs, segment_argspecs, _ = spec
        # The thresholding dialog saves only the segment parameters
        init_kwargs = (
            {} if model_name == 'thresholding'
            else parse_params(card, f'{model_name}.init', init_argspecs)
        )
        resource.segment_kwargs = parse_params(
            card, f'{model_name}.segment', segment_argspecs
        )
        # A connected input 2 is the second channel (the card's toggle)
        is_rgb = True if 1 in card.inputs else None
        resource.model = execution.init_model(init_kwargs, is_rgb=is_rgb)
        if resource.model is None:
            return False

        additional = card.content.get(f'{model_name}.additional_segm_params', {})
        reduce_memory = config.text_to_value(
            additional.get('Reduce memory usage', 'False')
        )
        if execution.backend_type == 'in_process':
            has_segment3DT = hasattr(resource.model, 'segment3DT')
        else:
            has_segment3DT = resource.model.is_segment3DT_available
        resource.segment3DT = has_segment3DT and not reduce_memory
        return True

    def run(self, card, inputs, position, context, region=engine.Region.ALL):
        image = self.input(card, inputs, 0, 'img')
        second = None
        if 1 in card.inputs:
            second = self.input(card, inputs, 1, 'img')
            if second.data.shape != image.data.shape:
                raise WorkflowError(
                    f'{card.label}: the second channel (input 2) has shape '
                    f'{second.data.shape}, the image (input 1) '
                    f'{image.data.shape} on {position.relPath}.'
                )
            execution_data.same_crop(
                image, second,
                f'The image (input 1) and the second channel (input 2) of '
                f'{card.label} on {position.relPath}'
            )
        resource = context.resources[card.card_id]
        model = resource.model
        segment_kwargs = dict(resource.segment_kwargs)
        # The card keeps a confirmed "Segment 3D volume" for 2D inputs
        if card.choice in THRESHOLDING_CHOICES and image.SizeZ == 1:
            segment_kwargs['segment_3D_volume'] = False
        # Frames (Y, X) or (Z, Y, X): models read 3D frames as z-stacks
        video = _squeezeZ(image.data)
        second_video = None if second is None else _squeezeZ(second.data)
        # Views of the input's array: models in this process may write into
        # their image (`second_ch_img_to_stack` makes a new array)
        in_process = resource.execution.backend_type == 'in_process'
        # posData=None: SAM embeddings belong to the channel files, while
        # the workflow image may be processed
        if image.SizeT > 1 and image.SizeZ == 1 and resource.segment3DT:
            if second_video is not None:
                video = model.second_ch_img_to_stack(video, second_video)
            elif in_process:
                video = video.copy()
            segment_kwargs['signals'] = (
                cli.KernelCliSignals(context.logger_func), False
            )
            frames = list(core_segmentation.segm_model_segment(
                model, video, segment_kwargs, is_timelapse_model_and_data=True
            ))
        else:
            frames = []
            for i, (frame_i, img) in enumerate(zip(image.frame_indices, video)):
                if context.is_aborted():
                    raise engine.WorkflowAborted('The workflow run was stopped.')
                if second_video is not None:
                    img = model.second_ch_img_to_stack(img, second_video[i])
                elif in_process:
                    img = img.copy()
                frames.append(core_segmentation.segm_model_segment(
                    model, img, dict(segment_kwargs), frame_i=frame_i
                ))
        labels = frames_tzyx(frames, image, card, position)
        return {0: execution_data.WorkflowData(
            'segm', labels, crop=image.crop, frames=image.frames,
            # Every z-slice of the frames asked (`input_regions`)
            full_tz=None if image.frames is None else (
                image.SizeT, labels.shape[1]
            )
        )}

    def release(self, card, context):
        resource = context.resources.pop(card.card_id, None)
        if resource is None:
            # The model execution could not be created
            return
        if resource.model is not None:
            resource.execution.release(resource.model)
        resource.execution.stop()


class PostProcessSegmentationRunner(engine.CardRunner):
    """Remove the objects of input 0 (segmentation) that the filters of
    `kwargs` (None = filter disabled) or the ranges of the measurements of
    input 1 reject, per frame as the segmentation module does. The output
    keeps the input's fields (`crop`, ...); its annotation table and
    tracked lost centroids only if no object was removed (else they would
    list removed cells: a log line tells that they are not passed on)."""
    card_key = 'postprocess_segmentation'

    def output_meta(self, card, input_metas, position):
        return {0: self.inputMeta(card, input_metas, 0, 'segm')}

    def input_regions(self, card, region, input_metas, position):
        if self.inputMeta(card, input_metas, 0, 'segm').table:
            # Whether the annotations are passed on depends on every frame
            return super().input_regions(card, region, input_metas, position)
        return _frames_of(region, card)

    def run(self, card, inputs, position, context, region=engine.Region.ALL):
        segm = self.input(card, inputs, 0, 'segm')
        features_range = self._columnsRange(card, inputs, segm)
        kept_index = None
        if features_range:
            metrics = inputs[1].data
            kept_index = features.filter_acdc_df_by_features_range(
                features_range, metrics
            ).index

        labels = segm.data.copy()
        # Views of `labels`; 2D frames as 2D, the 3D filters count z-slices
        for frame_i, lab in zip(segm.frame_indices, _squeezeZ(labels)):
            lab[...] = core_segmentation.post_process_segm(
                lab, **card.content['kwargs']
            )
            if kept_index is not None:
                kept_IDs = kept_index.get_level_values('Cell_ID')[
                    kept_index.get_level_values('frame_i') == frame_i
                ]
                lab[~np.isin(lab, kept_IDs)] = 0
        output = dataclasses.replace(segm, data=labels)
        has_annotations = (
            segm.table is not None or segm.tracked_lost_centroids is not None
        )
        if has_annotations and not np.array_equal(labels, segm.data):
            context.logger_func(
                f'    {card.label}: the annotations of the segmentation of '
                f'{position.relPath} (table, tracked lost centroids) are not '
                'passed on, because the card removed objects (post-process '
                'before the Track card to keep those of a tracker).'
            )
            output.table = None
            output.tracked_lost_centroids = None
        return {0: output}

    def _columnsRange(self, card, inputs, segm):
        """{column: (low, high)} of the selected measurement ranges, named
        '<section>/<column>' in the card."""
        features_range = card.content['selected_features_range']
        if not features_range:
            return {}
        if 1 not in card.inputs:
            raise WorkflowError(
                f'{card.label} filters by measurements, but no measurements '
                'are connected to its input 2.'
            )
        # Of the segmentation of input 0: `engine.measuredOtherSegm`
        metrics = self.input(card, inputs, 1, 'metrics')
        columns_range = {}
        for name, (low, high) in features_range.items():
            column = name.split('/', 1)[-1]
            if column not in metrics.data.columns:
                raise WorkflowError(
                    f'The measurement "{name}" of {card.label} is not in the '
                    'measurements connected to its input 2.'
                )
            columns_range[column] = (low, high)
        return columns_range


@dataclasses.dataclass
class _Tracker:
    module: object
    init_kwargs: dict
    track_kwargs: dict


class TrackRunner(engine.CardRunner):
    """Track input 0 (segmentation) with the tracker `card.choice` (input 1:
    its intensity image, cropped as input 0) and attach its annotation table
    (lineage, cell cycle) and tracked lost centroids (normal division
    tracker) to the output, in place of those of the input (a log line
    tells when the input had a table). The output keeps the input's
    `crop`. The delta tracker gets input 1 (required, 2D) in memory as its
    original images and saves none of its files (legacy .mat, pickle,
    movie: its workflow window has no such options); only its 2D model
    runs (the mothermachine one resizes the uint32 segmentation, which
    OpenCV refuses). TAPIR gets no file to export its napari tracks to:
    the option is turned off."""
    card_key = 'track'

    def read_content(self, path):
        if path.lower().endswith('.ini'):
            return read_ini(path)
        return super().read_content(path)

    def output_meta(self, card, input_metas, position):
        # The Cell-ACDC tracker makes no table; the others may (also cell
        # cycle annotations)
        annotated = self._trackerName(card) != 'CellACDC'
        return {0: dataclasses.replace(
            self.inputMeta(card, input_metas, 0, 'segm'),
            table=annotated, cell_cycle=annotated
        )}

    @staticmethod
    def _trackerName(card):
        # The card shows the Cell-ACDC tracker's window without a choice
        return 'CellACDC' if card.choice is None else card.choice

    def prepare(self, card, context):
        name = self._trackerName(card)
        if name == 'delta' and card.content['model_type'] != '2D':
            raise WorkflowError(
                f'{card.label}: only the 2D model of the delta tracker runs '
                'in workflows.'
            )
        if not downloads.download_model(name):
            raise WorkflowError(
                f'{card.label}: downloading the files of the {name} tracker '
                'failed (see the log).'
            )
        # Installs the tracker's packages if needed
        module = segm_models.import_tracker_module(name)
        # These cards save the JSON of the tracker's own window: their
        # `**params` have no argument specs to cast INI text with
        if name == 'CellACDC':
            init_kwargs, track_kwargs = dict(card.content), {}
        elif name == 'BayesianTracker':
            try:
                volume = segm_models.btrack_volume(card.content['volume'])
            except ValueError as err:
                raise WorkflowError(f'{card.label}: {err}') from err
            if not os.path.exists(card.content['model_path']):
                raise WorkflowError(
                    f'The BayesianTracker model file of {card.label} does '
                    f'not exist: "{card.content["model_path"]}".'
                )
            init_kwargs = {**card.content, 'volume': volume}
            track_kwargs = {}
        elif name == 'delta':
            # No path: `run` passes the images, nothing is saved next to it
            init_kwargs = {
                'model_type': card.content['model_type'],
                'single mothermachine chamber': (
                    card.content['single_mothermachine_chamber']
                ),
                'verbose': card.content['verbose'],
                'original_images_path': None,
                'legacy': False, 'pickle': False, 'movie': False,
            }
            track_kwargs = {}
        else:
            init_argspecs, track_argspecs = segm_models.getTrackerArgSpec(
                module, realTime=False
            )
            init_kwargs = parse_params(card, f'{name}.init', init_argspecs)
            # The dialog saves the track parameters as segment parameters
            track_kwargs = parse_params(card, f'{name}.segment', track_argspecs)
            if name == 'TAPIR':
                # Without `export_to` it writes into the current folder
                track_kwargs['save_napari_tracks'] = False
        context.resources[card.card_id] = _Tracker(
            module, init_kwargs, track_kwargs
        )
        return True

    def run(self, card, inputs, position, context, region=engine.Region.ALL):
        segm = self.input(card, inputs, 0, 'segm')
        if segm.SizeT == 1:
            return {0: segm}

        resource = context.resources[card.card_id]
        track_kwargs = dict(resource.track_kwargs)
        signals = cli.KernelCliSignals(context.logger_func)
        track_kwargs['signals'] = signals
        image = None
        if 1 in card.inputs:
            image = self.input(card, inputs, 1, 'img')
            execution_data.same_shape_yx(segm.data, image.data, card.label)
            execution_data.same_crop(
                segm, image,
                f'The segmentation (input 1) and the image (input 2) of '
                f'{card.label} on {position.relPath}'
            )
            image = _squeezeZ(image.data)
        elif self._trackerName(card) == 'BayesianTracker':
            # Its image is optional, but `track` has no default for it
            track_kwargs['image'] = None

        # A copy: trackers may edit it
        video = _squeezeZ(segm.data).copy()
        if self._trackerName(card) == 'delta':
            if image is None or image.ndim != 3 or video.ndim != 3:
                raise WorkflowError(
                    f'{card.label}: the delta tracker needs a 2D time-lapse '
                    'segmentation (input 1) and its 2D intensity image '
                    '(input 2).'
                )
            # Its original images, else read from a file
            track_kwargs['original_video'] = image
        # A new tracker per Position: trackers keep tables of their run
        tracker = resource.module.tracker(**resource.init_kwargs)
        if hasattr(tracker, 'validate_input'):
            warning = tracker.validate_input(video)
            if warning:
                raise WorkflowError(
                    f'{card.label} cannot track {position.relPath}: {warning}'
                )
        tracked = core_segmentation.tracker_track(
            video, tracker, track_kwargs, intensity_img=image,
            logger_func=context.logger_func
        )
        if tracked is None or np.shape(tracked) != video.shape:
            raise WorkflowError(
                f'The tracker of {card.label} returned '
                f'{"nothing" if tracked is None else np.shape(tracked)} for '
                f'the segmentation of shape {video.shape} of '
                f'{position.relPath}.'
            )
        table = core_tracking.tracker_acdc_df(tracker, tracked)
        tracked = np.asarray(tracked).reshape(segm.data.shape)
        if segm.table is not None:
            context.logger_func(
                f'    {card.label}: the annotation table of the segmentation '
                f'of {position.relPath} is not passed on, because tracking '
                'changes the IDs.'
            )
        # Only the normal division tracker has it: {frame_i: [centroid]},
        # as `loadData.saveTrackedLostCentroids` saves it
        tracked_lost_centroids = getattr(tracker, 'tracked_lost_centroids', None)
        return {0: dataclasses.replace(
            segm, data=tracked.astype(np.uint32), table=table,
            tracked_lost_centroids=tracked_lost_centroids
        )}

    def release(self, card, context):
        context.resources.pop(card.card_id, None)
