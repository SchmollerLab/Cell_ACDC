import os
import sys
import traceback
import time
from tqdm import tqdm

import re
import graphlib
from types import SimpleNamespace

import numpy as np
import pandas as pd

import skimage.measure

from . import exception_handler_cli
from . import printl
from . import load
from . import error_up_str
from . import issues_url
from cellacdc.myutils import (
    filesystem, misc, segm_models, table_utils, terminal_line
)
from . import config
from cellacdc.core import (
    segmentation as core_segmentation,
    tracking as core_tracking,
)
from . import features
from . import _equations
from . import measurements
from . import io
from . import favourite_func_metrics_csv_path
from . import cca_functions

class HeadlessSignal:
    def __init__(self, *args):
        pass
    
    def emit(self, *args, **kwargs):
        pass

class RaisingSignal:
    """Error signal whose `emit(text, name)` raises: errors that
    `ComputeMeasurementsKernel.run(return_table=True)` must not drop."""
    def emit(self, text, name):
        raise ValueError(f'{name}: {text}')

class ProgressCliSignal:
    def __init__(self, logger_func):
        self.logger_func = logger_func
    
    def emit(self, text):
        self.logger_func(text)

class CallbackCliSignal:
    def __init__(self, func):
        self.func = func

    def emit(self, *args):
        self.func(*args)

class TerminalProgressBar:
    """The bar that a model's `segment3DT` opens with the `create_tqdm`,
    `progress_tqdm` and `signal_close_tqdm` signals, for its frames or for
    its own work before or after them (preprocessing, labelling). It is
    drawn in the terminal unless the step clock's line is on
    (`terminal_line`), which shows its `count`."""
    def __init__(self):
        self.pbar = None
        self.n = 0
        # 0 while no bar is open
        self.total = 0

    def create(self, total):
        self.close()
        self.n = 0
        self.total = total
        if terminal_line.is_on():
            return
        # No fixed width: a line wider than the terminal wraps, and every
        # redraw then leaves a line behind
        self.pbar = tqdm(total=total, unit='frame')

    def update(self, step):
        self.n += step
        if self.pbar is not None:
            self.pbar.update(step)

    def close(self):
        if self.pbar is not None:
            self.pbar.close()
        self.pbar = None
        self.total = 0

    def count(self):
        """`(done, total)` of the open bar, or None."""
        if not self.total:
            return None
        return self.n, self.total

class KernelCliSignals:
    def __init__(self, logger_func):
        self.finished = HeadlessSignal(float)
        self.progress = ProgressCliSignal(logger_func)
        self.progressBar = HeadlessSignal(int)
        self.innerProgressBar = HeadlessSignal(int)
        self.resetInnerPbar = HeadlessSignal(int)
        # Called by trackers (trackpy)
        self.initProgressBar = HeadlessSignal(int)
        self.sigInitInnerPbar = HeadlessSignal(int)
        # Set by `SegmKernel.run` (the GUI's inner bar counts the frames)
        self.innerPbar_available = False
        self.sigStep = HeadlessSignal(str)
        self.modelBar = TerminalProgressBar()
        self.progress_tqdm = CallbackCliSignal(self.modelBar.update)
        self.signal_close_tqdm = CallbackCliSignal(self.modelBar.close)
        self.create_tqdm = CallbackCliSignal(self.modelBar.create)
        self.debug = HeadlessSignal(object)
        self.critical = HeadlessSignal(object)

class _WorkflowKernel:
    def __init__(
            self, 
            logger, 
            log_path, 
            is_cli=False,
            backend_type='in_process',
            backend_url=None,
            env_python=None
        ):
        if logger is None:
            import logging
            logger = logging.getLogger('cellacdc')
        self.logger = logger
        self.log_path = log_path
        self.is_cli = is_cli
        self.backend_type = backend_type
        self.backend_url = backend_url
        self.env_python = env_python
        self.backend = None
        
    def init_backend_args(
            self,
            backend_type='in_process',
            backend_url=None,
            env_python=None
        ):
        self.backend_type = backend_type
        self.backend_url = backend_url
        self.env_python = env_python
        
        use_worker_backend = self.uses_worker_backend()
        if use_worker_backend and not (self.backend_url or self.env_python):
            raise ValueError(
                "Worker backend requires either a backend URL or an "
                "environment Python executable."
            )

    def parse_backend_params(self, workflow_params):
        backend_section = workflow_params.get('backend', {})
        initialization_section = workflow_params.get('initialization', {})
        backend_type = backend_section.get(
            'type', initialization_section.get('backend_type', 'in_process')
        )
        backend_url = backend_section.get(
            'url', initialization_section.get('backend_url', None)
        )
        env_python = backend_section.get(
            'env_python', initialization_section.get('env_python', None)
        )
        return {
            'backend_type': backend_type,
            'backend_url': backend_url,
            'env_python': env_python,
        }

    def uses_worker_backend(self):
        """True if the model runs in a (local or remote) worker process."""
        return (
            self.backend_type in ('remote', 'local')
        )

    def verify_worker_environment(self, logger_func=None):
        """Check the worker's Cell-ACDC before using it (see
        `cellacdc/service/protocol.py`).

        Remote worker: raises if it uses another protocol version. Local
        worker: a model environment created by Cell-ACDC is repaired if it
        has another Cell-ACDC build; for an environment of the user, a
        different build is only reported (the worker's own protocol check
        still applies when it starts).
        """
        if logger_func is None:
            logger_func = getattr(self, 'logger_func', self.logger.info)
        if self.backend_url is not None or self.backend_type == 'remote':
            from cellacdc.service.client import (
                WorkerVersionError, check_worker_version,
            )
            try:
                check_worker_version(self.backend_url, timeout=30.0)
            except WorkerVersionError as err:
                raise RuntimeError(
                    f'{err}\nInstall the same Cell-ACDC version on the server.'
                ) from err
            return
        env_python = self.env_python
        if env_python is None or (
            os.path.normcase(os.path.abspath(env_python))
            == os.path.normcase(os.path.abspath(sys.executable))
        ):
            return
        from cellacdc.service import environment
        if environment.is_managed_model_env(env_python):
            if not environment.ensure_cellacdc_cli(
                env_python, logger_func=logger_func
            ):
                raise RuntimeError(
                    f'Cell-ACDC could not be installed in {env_python} '
                    '(see the log above).'
                )
            return
        mismatch = environment.cellacdc_runtime_mismatch(env_python)
        if mismatch is not None:
            logger_func(
                f'WARNING: The Cell-ACDC in {env_python} differs from this '
                f'Cell-ACDC: {mismatch}. Install the same Cell-ACDC version '
                'in that environment.'
            )

    def init_backend(
            self, 
            module_name, 
            init_kwargs=None, 
            signals=None, 
            logger_func=None
        ):
        if logger_func is None:
            logger_func = getattr(self, 'logger_func', self.logger.info)

        if self.backend_url is not None or self.backend_type == 'remote':
            msg = (
                f'\nConnecting to remote {module_name} worker at '
                f'{self.backend_url}...'
            )
            if signals is not None and hasattr(signals, 'progress'):
                signals.progress.emit(msg)
            else:
                logger_func(msg)

            from cellacdc.service.client import RemoteBackend
            self.backend = RemoteBackend(self.backend_url)
            client = self.backend.get_client(init_model_kwargs=init_kwargs)
            return client

        if self.env_python is not None or self.backend_type == 'local':
            msg = (
                f'\nSpawning local {module_name} worker using '
                f'{self.env_python}...'
            )
            if signals is not None and hasattr(signals, 'progress'):
                signals.progress.emit(msg)
            else:
                logger_func(msg)

            from cellacdc.service.client import LocalBackend
            self.backend = LocalBackend(
                model_name=module_name,
                env_python=self.env_python,
                init_model_kwargs=init_kwargs
            )
            client = self.backend.start()
            return client

        return None

    def close(self):
        if hasattr(self, 'backend') and self.backend is not None:
            try:
                self.backend.stop()
            except Exception as e:
                logger_func = getattr(self, 'logger_func', self.logger.info)
                logger_func(f'Error stopping backend: {e}')
            self.backend = None
        for attr in ('model', 'tracker', 'client'):
            obj = getattr(self, attr, None)
            if obj is not None and hasattr(obj, 'close'):
                try:
                    obj.close()
                except Exception:
                    pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def __del__(self):
        self.close()
    
    @exception_handler_cli
    def parse_paths(self, workflow_params):
        paths_to_segm = workflow_params['paths_info']['paths']
        if 'initialization' in workflow_params:
            ch_name = workflow_params['initialization']['user_ch_name']
        elif 'measurements' in workflow_params:
            # Channel file is picked per Position, see _get_any_ch_filepaths
            ch_name = None
        else:
            printl(workflow_params, pretty=True)
            raise KeyError(
                'Cannot find channel name in workflow parameters. '
                'See above.'
            )
        parsed_paths = []
        for path in paths_to_segm:
            if os.path.isfile(path):
                parsed_paths.append(path)
                continue
            
            images_paths = load.get_images_paths(path)
            if 'measurements' in workflow_params:
                # Positions can have different channels. The file path only
                # identifies the Position (kernel.run reloads it), hence use
                # the first channel found, as in ComputeMetricsWorker.run
                ch_filepaths = self._get_any_ch_filepaths(images_paths)
            else:
                ch_filepaths = load.get_user_ch_paths(images_paths, ch_name)
            parsed_paths.extend(ch_filepaths)
        return parsed_paths

    def _get_any_ch_filepaths(self, images_paths):
        ch_filepaths = []
        for images_path in images_paths:
            _, chNames = filesystem.getBasenameAndChNames(
                images_path, useExt=('.tif', '.h5')
            )
            if not chNames:
                raise FileNotFoundError(
                    f'Could not find any channel file in images path '
                    f'"{images_path}".'
                )
            ch_filepaths.append(
                filesystem.getChannelFilePath(images_path, chNames[0])
            )
        return ch_filepaths

    @exception_handler_cli
    def parse_stop_frame_numbers(self, workflow_params):
        stop_frames_param = (
            workflow_params['paths_info']['stop_frame_numbers']
        )
        return [int(n) for n in stop_frames_param]
    
    def quit(self, error=None):
        if not self.is_cli and error is not None:
            raise error
        
        self.logger.info('='*50)
        if isinstance(error, MasksNot2DError):
            # A settings choice, not a bug: no traceback or issue link
            self.logger.warning(f'[WARNING]: {error}')
        elif error is not None:
            self.logger.exception(traceback.format_exc())
            print('-'*60)
            self.logger.info(f'[ERROR]: {error}{error_up_str}')
            err_msg = (
                'Cell-ACDC aborted due to **error**. '
                'More details above or in the following log file:\n\n'
                f'{self.log_path}\n\n'
                'If you cannot solve it, you can report this error by opening '
                'an issue on our '
                'GitHub page at the following link:\n\n'
                f'{issues_url}\n\n'
                'Please **send the log file** when reporting a bug, thanks!'
            )
            self.logger.info(err_msg)
        else:
            self.logger.info(
                'Cell-ACDC command-line interface closed. '
                f'{misc.get_salute_string()}'
            )
        self.logger.info('='*50)
        exit()

class MasksNot2DError(ValueError):
    """The model returned masks that are not 2D while 2D masks were
    selected: a user choice to change, shown as a warning (not as a bug)
    by `segmWin.workerCritical`."""

def check_2D_masks_from_zstack(lab, model_name):
    """With 2D masks the model given all the z-slices ("Pass all z-slices
    to the model", e.g. BABY) must return 2D masks (#1361)."""
    if np.ndim(lab) == 2:
        return
    raise MasksNot2DError(
        f'{model_name} returned segmentation masks with shape '
        f'{np.shape(lab)} from all the z-slices, but 2D masks were '
        'selected. Please, activate "Work with 3D segmentation masks '
        '(z-stack)" to segment the entire z-stack, or use z-slices or a '
        'projection from Data prep. Thank you for your patience!'
    )

class SegmKernel(_WorkflowKernel):
    def __init__(self, logger, log_path, is_cli):
        super().__init__(logger, log_path, is_cli=is_cli)

    @exception_handler_cli
    def parse_custom_postproc_features_grouped(self, workflow_params):
        custom_postproc_grouped_features = {}
        for section, options in workflow_params.items():
            if not section.startswith('postprocess_features.'):
                continue
            category = section.split('.')[-1]
            for option, value in options.items():
                if option == 'names':
                    values = value.strip('\n').strip().split('\n')
                    custom_postproc_grouped_features[category] = values
                    continue
                channel = option
                if category not in custom_postproc_grouped_features:
                    custom_postproc_grouped_features[category] = {
                        channel: [value]
                    }
                elif channel not in custom_postproc_grouped_features[category]:
                    custom_postproc_grouped_features[category][channel] = (
                        [value]
                    )
                else:
                    custom_postproc_grouped_features[category][channel].append(value)
        return custom_postproc_grouped_features
    
    @exception_handler_cli      
    def init_args_from_params(self, workflow_params, logger_func):
        args = workflow_params['initialization'].copy()
        
        initialization_section = workflow_params['initialization']
        args['use3DdataFor2Dsegm'] = initialization_section.get(
            'use3DdataFor2Dsegm', False
        )
        args['model_kwargs'] = workflow_params['segmentation_model_params']
        args['track_params'] = workflow_params.get('tracker_params', {})
        args['standard_postrocess_kwargs'] = (
            workflow_params.get('standard_postprocess_features', {})
        )
        args['custom_postproc_features'] = (
            workflow_params.get('custom_postprocess_features', {})
        )
        args['custom_postproc_grouped_features'] = (
            self.parse_custom_postproc_features_grouped(workflow_params)
        )
        
        args['SizeT'] = workflow_params['metadata']['SizeT']
        args['SizeZ'] = workflow_params['metadata']['SizeZ']
        args['logger_func'] = logger_func
        args['init_model_kwargs'] = (
            workflow_params.get('init_segmentation_model_params', {})
        )
        args['init_tracker_kwargs'] = (
            workflow_params.get('init_tracker_params', {})
        )
        
        args['preproc_recipe'] = config.preprocess_ini_items_to_recipe(
            workflow_params
        )
        args['reduce_memory_usage'] = initialization_section.get(
            'reduce_memory_usage', False
        )
        
        args.update(self.parse_backend_params(workflow_params))
        
        self.init_args(**args)
    
    @exception_handler_cli
    def init_args(
            self, 
            user_ch_name, 
            segm_endname,
            model_name, 
            do_tracking,
            do_postprocess, 
            do_save,
            image_channel_tracker,
            standard_postrocess_kwargs,
            custom_postproc_grouped_features,
            custom_postproc_features,
            isSegm3D,
            use_ROI,
            second_channel_name,
            use3DdataFor2Dsegm,
            model_kwargs, 
            track_params,
            SizeT, 
            SizeZ,
            tracker_name='',
            model=None,
            preproc_recipe=None,
            init_model_kwargs=None,
            init_tracker_kwargs=None,
            tracker=None,
            signals=None,
            logger_func=print,
            innerPbar_available=False,
            is_segment3DT_available=False, 
            reduce_memory_usage=False,
            use_freehand_ROI=True,
            backend_type='in_process',
            backend_url=None,
            env_python=None
        ):
        self.user_ch_name = user_ch_name
        self.segm_endname = segm_endname
        self.model_name = model_name
        self.do_postprocess = do_postprocess
        self.standard_postrocess_kwargs = standard_postrocess_kwargs
        self.custom_postproc_grouped_features = custom_postproc_grouped_features
        self.custom_postproc_features = custom_postproc_features
        self.do_tracking = do_tracking
        self.do_save = do_save
        self.image_channel_tracker = image_channel_tracker
        self.isSegm3D = isSegm3D
        self.use3DdataFor2Dsegm = use3DdataFor2Dsegm
        self.use_ROI = use_ROI
        self.second_channel_name = second_channel_name
        self.logger_func = logger_func
        self.innerPbar_available = innerPbar_available
        self.SizeT = SizeT
        self.SizeZ = SizeZ
        self.init_model_kwargs = init_model_kwargs
        self.init_tracker_kwargs = init_tracker_kwargs
        self.init_backend_args(
            backend_type=backend_type,
            backend_url=backend_url,
            env_python=env_python
        )
        # Read again by `init_segm_model` (CLI), which sets
        # `is_segment3DT_available` from the model it creates
        self.reduce_memory_usage = reduce_memory_usage
        self.is_segment3DT_available = (
            is_segment3DT_available and not reduce_memory_usage
        )
        self.preproc_recipe = preproc_recipe
        self.use_freehand_ROI = use_freehand_ROI
        if signals is None:
            self.signals = KernelCliSignals(logger_func)
        else:
            self.signals = signals
        self.model = model
        self.model_kwargs = model_kwargs
        self.tracker_name = tracker_name
        self.init_tracker(
            self.do_tracking, track_params, tracker_name=tracker_name, 
            tracker=tracker
        )
    
    @exception_handler_cli
    def init_segm_model(self, posData=None):
        if self.model is not None:
            return

        if getattr(self, 'second_channel_name', None) is not None:
            self.init_model_kwargs = dict(self.init_model_kwargs or {})
            self.init_model_kwargs['is_rgb'] = True

        if self.uses_worker_backend():
            if (
                (self.backend_url is not None or self.backend_type == 'remote')
                and self.backend_url is None
            ):
                raise RuntimeError('A remote backend URL is required.')
            # Before reading the model's arguments from the worker or its
            # environment, which must run this Cell-ACDC build
            self.verify_worker_environment()
            if self.backend_url is not None or self.backend_type == 'remote':
                from cellacdc.service.client import get_model_arg_spec
                init_argspecs, segment_argspecs = get_model_arg_spec(
                    self.backend_url
                )
            else:
                init_argspecs, segment_argspecs, _ = (
                    segm_models.getModelArgSpecFromEnv(
                        self.model_name, self.env_python or sys.executable
                    )
                )
        else:
            acdcSegment = segm_models.import_segment_module(self.model_name)
            init_argspecs, segment_argspecs = segm_models.getModelArgSpec(
                acdcSegment
            )

        raw_init_kwargs = self.init_model_kwargs or {}
        self.init_model_kwargs = segm_models.parse_model_params(
            init_argspecs, raw_init_kwargs
        )
        for key in (
            'segm_endname', 'segm_data', 'input_points_df', 'input_points_path'
        ):
            if key in raw_init_kwargs:
                self.init_model_kwargs[key] = raw_init_kwargs[key]
        self.model_kwargs = segm_models.parse_model_params(
            segment_argspecs, self.model_kwargs or {}
        )

        backend_kwargs = self.init_model_kwargs
        # Workers (local or remote) cannot read the client's files: send the
        # loaded segmentation/points instead of their file names.
        if self.uses_worker_backend() and posData is not None and backend_kwargs:
            backend_kwargs = dict(backend_kwargs)
            segm_data = segm_models.resolve_segm_model_init_data(
                posData, backend_kwargs
            )
            if segm_data is not None:
                backend_kwargs['segm_data'] = segm_data
        client = self.init_backend(
            module_name=self.model_name,
            init_kwargs=backend_kwargs,
            signals=self.signals,
            logger_func=self.logger_func
        )
        if client is not None:
            self.model = client
            self.is_segment3DT_available = (
                getattr(self.model, 'is_segment3DT_available', False)
                and not getattr(self, 'reduce_memory_usage', False)
            )
            return

        self.signals.progress.emit(
            f'\nInitializing {self.model_name} segmentation model...'
        )
        self.model = segm_models.init_segm_model(
            acdcSegment, posData, self.init_model_kwargs
        )
        if self.model is None:
            # The model was not initialized correctly
            return
        self.is_segment3DT_available = (
            any([name=='segment3DT' for name in dir(self.model)])
            and not getattr(self, 'reduce_memory_usage', False)
        )
    
    @exception_handler_cli
    def start_model(self, img_path):
        """Start the model before the first Position (`img_path`), as
        `segmWin` does. Started in `run`, it counts as the first
        Position's loading, and the time left in all charges it again to
        every Position after it."""
        posData = load.loadData(img_path, self.user_ch_name)
        posData.getBasenameAndChNames()
        posData.buildPaths()
        self.init_segm_model(posData)

    @exception_handler_cli
    def init_tracker(
            self, do_tracking, track_params, tracker_name='', tracker=None
        ):
        if not do_tracking:
            self.tracker = None
            return
        
        if tracker is None:
            self.signals.progress.emit(f'Initializing {tracker_name} tracker...')
            tracker_module = segm_models.import_tracker_module(tracker_name)
            init_argspecs, track_argspecs = segm_models.getTrackerArgSpec(
                tracker_module, realTime=False
            )
            self.init_tracker_kwargs = segm_models.parse_model_params(
                init_argspecs, self.init_tracker_kwargs
            )
            self.init_tracker_kwargs = segm_models.parse_model_params(
                init_argspecs, self.init_tracker_kwargs
            )
            track_params = segm_models.parse_model_params(
                track_argspecs, track_params
            )
            tracker = tracker_module.tracker(**self.init_tracker_kwargs)
            
        self.track_params = track_params
        self.tracker = tracker
    
    def _tracker_track(self, lab, tracker_input_img=None):
        tracked_lab = core_segmentation.tracker_track(
            lab, self.tracker, self.track_params, 
            intensity_img=tracker_input_img, 
            logger_func=self.logger_func
        )
        return tracked_lab
        
    @exception_handler_cli
    def run(
            self,
            img_path,  
            stop_frame_n
        ):    
        posData = load.loadData(img_path, self.user_ch_name)

        self.signals.sigStep.emit('load')
        self.logger_func(f'Loading {posData.relPath}...')

        posData.getBasenameAndChNames()
        posData.buildPaths()
        posData.loadImgData()
        posData.loadOtherFiles(
            load_segm_data=False,
            load_acdc_df=False,
            load_shifts=True,
            loadSegmInfo=True,
            load_delROIsInfo=False,
            load_dataPrep_ROIcoords=True,
            load_bkgr_data=True,
            load_last_tracked_i=False,
            load_metadata=True,
            load_dataprep_free_roi=True,
            end_filename_segm=self.segm_endname
        )
        # Get only name from the string 'segm_<name>.npz'
        endName = (
            self.segm_endname.replace('segm', '', 1)
            .replace('_', '', 1)
            .split('.')[0]
        )
        if endName:
            # Create a new file that is not the default 'segm.npz'
            posData.setFilePaths(endName)

        segmFilename = os.path.basename(posData.segm_npz_path)
        if self.do_save:
            self.logger_func(f'\nSegmentation file {segmFilename}...')

        posData.SizeT = self.SizeT
        if self.SizeZ > 1:
            SizeZ = posData.img_data.shape[-3]
            posData.SizeZ = SizeZ
        else:
            posData.SizeZ = 1

        posData.isSegm3D = self.isSegm3D
        posData.saveMetadata()
        
        isROIactive = False
        if posData.dataPrep_ROIcoords is not None and self.use_ROI:
            df_roi = posData.dataPrep_ROIcoords.loc[0]
            isROIactive = df_roi.at['cropped', 'value'] == 0
            x0, x1, y0, y1 = df_roi['value'].astype(int)[:4]
            Y, X = posData.img_data.shape[-2:]
            x0 = x0 if x0>0 else 0
            y0 = y0 if y0>0 else 0
            x1 = x1 if x1<X else X
            y1 = y1 if y1<Y else Y

        # Note that stop_i is not used when SizeT == 1 so it does not matter
        # which value it has in that case
        stop_i = stop_frame_n

        if self.second_channel_name is not None:
            self.logger_func(
                f'Loading second channel "{self.second_channel_name}"...'
            )
            secondChFilePath = load.get_filename_from_channel(
                posData.images_path, self.second_channel_name
            )
            secondChImgData = load.load_image_file(secondChFilePath)

        if posData.SizeT > 1:
            self.t0 = 0
            if posData.SizeZ > 1 and not self.isSegm3D and not self.use3DdataFor2Dsegm:
                # 2D segmentation on 3D data over time
                img_data = posData.img_data

                if self.second_channel_name is not None:
                    second_ch_data_slice = secondChImgData[self.t0:stop_i]
                if isROIactive:
                    Y, X = img_data.shape[-2:]
                    img_data = img_data[:, :, y0:y1, x0:x1]
                    if self.second_channel_name is not None:
                        second_ch_data_slice = second_ch_data_slice[:, :, y0:y1, x0:x1]
                    pad_info = ((0, 0), (y0, Y-y1), (x0, X-x1))

                img_data_slice = img_data[self.t0:stop_i]
                postprocess_img = img_data
                
                Y, X = img_data.shape[-2:]
                newShape = (stop_i, Y, X)
                img_data = np.zeros(newShape, img_data.dtype)
                
                if self.second_channel_name is not None:
                    second_ch_data = np.zeros(newShape, secondChImgData.dtype)
                df = posData.segmInfo_df.loc[posData.filename]
                for z_info in df[:stop_i].itertuples():
                    i = z_info.Index
                    z = z_info.z_slice_used_dataPrep
                    zProjHow = z_info.which_z_proj
                    img = img_data_slice[i]
                    if self.second_channel_name is not None:
                        second_ch_img = second_ch_data_slice[i]
                    if zProjHow == 'single z-slice':
                        img_data[i] = img[z]
                        if self.second_channel_name is not None:
                            second_ch_data[i] = second_ch_img[z]
                    elif zProjHow == 'max z-projection':
                        img_data[i] = img.max(axis=0)
                        if self.second_channel_name is not None:
                            second_ch_data[i] = second_ch_img.max(axis=0)
                    elif zProjHow == 'mean z-projection':
                        img_data[i] = img.mean(axis=0)
                        if self.second_channel_name is not None:
                            second_ch_data[i] = second_ch_img.mean(axis=0)
                    elif zProjHow == 'median z-proj.':
                        img_data[i] = np.median(img, axis=0)
                        if self.second_channel_name is not None:
                            second_ch_data[i] = np.median(second_ch_img, axis=0)
            elif posData.SizeZ > 1 and (self.isSegm3D or self.use3DdataFor2Dsegm):
                # 3D segmentation on 3D data over time
                img_data = posData.img_data[self.t0:stop_i]
                postprocess_img = img_data
                if self.second_channel_name is not None:
                    second_ch_data = secondChImgData[self.t0:stop_i]
                if isROIactive:
                    Y, X = img_data.shape[-2:]
                    img_data = img_data[:, :, y0:y1, x0:x1]
                    if self.second_channel_name is not None:
                        second_ch_data = second_ch_data[:, :, y0:y1, x0:x1]
                    pad_info = ((0, 0), (0, 0), (y0, Y-y1), (x0, X-x1))
            else:
                # 2D data over time
                img_data = posData.img_data[self.t0:stop_i]
                postprocess_img = img_data
                if self.second_channel_name is not None:
                    second_ch_data = secondChImgData[self.t0:stop_i]
                if isROIactive:
                    Y, X = img_data.shape[-2:]
                    img_data = img_data[:, y0:y1, x0:x1]
                    if self.second_channel_name is not None:
                        second_ch_data = second_ch_data[:, :, y0:y1, x0:x1]
                    pad_info = ((0, 0), (y0, Y-y1), (x0, X-x1))
        else:
            if posData.SizeZ > 1 and not self.isSegm3D and not self.use3DdataFor2Dsegm:
                img_data = posData.img_data
                if self.second_channel_name is not None:
                    second_ch_data = secondChImgData
                if isROIactive:
                    Y, X = img_data.shape[-2:]
                    pad_info = ((y0, Y-y1), (x0, X-x1))
                    img_data = img_data[:, y0:y1, x0:x1]
                    if self.second_channel_name is not None:
                        second_ch_data = second_ch_data[:, :, y0:y1, x0:x1]

                postprocess_img = img_data
                # 2D segmentation on single 3D image
                z_info = posData.segmInfo_df.loc[posData.filename].iloc[0]
                z = z_info.z_slice_used_dataPrep
                zProjHow = z_info.which_z_proj
                if zProjHow == 'single z-slice':
                    img_data = img_data[z]
                    if self.second_channel_name is not None:
                        second_ch_data = second_ch_data[z]
                elif zProjHow == 'max z-projection':
                    img_data = img_data.max(axis=0)
                    if self.second_channel_name is not None:
                        second_ch_data = second_ch_data.max(axis=0)
                elif zProjHow == 'mean z-projection':
                    img_data = img_data.mean(axis=0)
                    if self.second_channel_name is not None:
                        second_ch_data = second_ch_data.mean(axis=0)
                elif zProjHow == 'median z-proj.':
                    img_data = np.median(img_data, axis=0)
                    if self.second_channel_name is not None:
                        second_ch_data[i] = np.median(second_ch_data, axis=0)
            elif posData.SizeZ > 1 and (self.isSegm3D or self.use3DdataFor2Dsegm):
                # 3D segmentation on 3D z-stack
                img_data = posData.img_data
                if self.second_channel_name is not None:
                    second_ch_data = secondChImgData
                if isROIactive:
                    Y, X = img_data.shape[-2:]
                    pad_info = ((0, 0), (y0, Y-y1), (x0, X-x1))
                    img_data = img_data[:, y0:y1, x0:x1]
                    if self.second_channel_name is not None:
                        second_ch_data = second_ch_data[:, y0:y1, x0:x1]
                postprocess_img = img_data
            else:
                # Single 2D image
                img_data = posData.img_data
                if self.second_channel_name is not None:
                    second_ch_data = secondChImgData
                if isROIactive:
                    Y, X = img_data.shape[-2:]
                    pad_info = ((y0, Y-y1), (x0, X-x1))
                    img_data = img_data[y0:y1, x0:x1]
                    if self.second_channel_name is not None:
                        second_ch_data = second_ch_data[y0:y1, x0:x1]
                postprocess_img = img_data

        self.logger_func(f'\nImage shape = {img_data.shape}')

        if self.model is None:
            self.init_segm_model(posData)
        
        if self.model is None:
            self.logger_func(
                f'\nSegmentation model {self.model_name} was not initialized!'
            )
            return
        
        """Segmentation routine"""
        self.signals.sigStep.emit('segm')
        self.logger_func(f'\nSegmenting with {self.model_name}...')
        t0 = time.perf_counter()
        if posData.SizeT > 1:
            if self.innerPbar_available and self.signals is not None:
                self.signals.resetInnerPbar.emit(len(img_data))
            
            if self.is_segment3DT_available and img_data.ndim == 3:
                self.model_kwargs['signals'] = (
                    self.signals, self.innerPbar_available
                )
                if self.second_channel_name is not None:
                    img_data = self.model.second_ch_img_to_stack(
                        img_data, second_ch_data
                    )
                lab_stack = core_segmentation.segm_model_segment(
                    self.model, img_data, self.model_kwargs, 
                    is_timelapse_model_and_data=True, 
                    preproc_recipe=self.preproc_recipe, 
                    posData=posData
                )
                if self.innerPbar_available:
                    # emit one pos done
                    self.signals.progressBar.emit(1)
            else:
                lab_stack = []
                # The step clock's line shows the frames when it is on
                pbar = tqdm(
                    total=len(img_data), ncols=100,
                    disable=terminal_line.is_on()
                )
                for t, img in enumerate(img_data):
                    if self.second_channel_name is not None:
                        img = self.model.second_ch_img_to_stack(
                            img, second_ch_data[t]
                        )
                        
                    lab = core_segmentation.segm_model_segment(
                        self.model, img, self.model_kwargs, frame_i=t, 
                        preproc_recipe=self.preproc_recipe, 
                        posData=posData
                    )
                    if self.use3DdataFor2Dsegm and not self.isSegm3D:
                        check_2D_masks_from_zstack(lab, self.model_name)
                    lab_stack.append(lab)
                    if self.innerPbar_available:
                        self.signals.innerProgressBar.emit(1)
                    else:
                        self.signals.progressBar.emit(1)
                    pbar.update()
                pbar.close()
                lab_stack = np.array(lab_stack, dtype=np.uint32)
                if self.innerPbar_available:
                    # emit one pos done
                    self.signals.progressBar.emit(1)
        else:
            if self.second_channel_name is not None:
                img_data = self.model.second_ch_img_to_stack(
                    img_data, second_ch_data
                )

            lab_stack = core_segmentation.segm_model_segment(
                self.model, img_data, self.model_kwargs, frame_i=0, 
                preproc_recipe=self.preproc_recipe, 
                posData=posData
            )
            if self.use3DdataFor2Dsegm and not self.isSegm3D:
                check_2D_masks_from_zstack(lab_stack, self.model_name)
            self.signals.progressBar.emit(1)
            # lab_stack = smooth_contours(lab_stack, radius=2)

        posData.saveSamEmbeddings(logger_func=self.logger_func)
        
        if len(posData.dataPrepFreeRoiPoints) > 0 and self.use_freehand_ROI:
            self.logger_func(
                'Removing objects outside the dataprep free-hand ROI...'
            )
            lab_stack = posData.clearSegmObjsDataPrepFreeRoi(
                lab_stack, is_timelapse=posData.SizeT > 1
            )
        
        if self.do_postprocess:
            self.signals.sigStep.emit('postprocess')
            if posData.SizeT > 1:
                pbar = tqdm(
                    total=len(lab_stack), ncols=100,
                    disable=terminal_line.is_on()
                )
                for t, lab in enumerate(lab_stack):
                    lab_cleaned = core_segmentation.post_process_segm(
                        lab, **self.standard_postrocess_kwargs
                    )
                    lab_stack[t] = lab_cleaned
                    if self.custom_postproc_features:
                        lab_filtered = features.custom_post_process_segm(
                            posData, self.custom_postproc_grouped_features, 
                            lab_cleaned, postprocess_img, t, posData.filename, 
                            posData.user_ch_name, self.custom_postproc_features
                        )
                        lab_stack[t] = lab_filtered
                    pbar.update()
                pbar.close()
            else:
                lab_stack = core_segmentation.post_process_segm(
                    lab_stack, **self.standard_postrocess_kwargs
                )
                if self.custom_postproc_features:
                    lab_stack = features.custom_post_process_segm(
                        posData, self.custom_postproc_grouped_features, 
                        lab_stack, postprocess_img, 0, posData.filename, 
                        posData.user_ch_name, self.custom_postproc_features
                    )

        if posData.SizeT > 1 and self.do_tracking:     
            self.signals.sigStep.emit('track')
            self.logger_func(f'\nTracking with {self.tracker_name} tracker...')       
            if self.do_save:
                # Since tracker could raise errors we save the not-tracked 
                # version which will eventually be overwritten
                self.logger_func(f'Saving NON-tracked masks of {posData.relPath}...')
                io.savez_compressed(posData.segm_npz_path, lab_stack)

            self.signals.innerPbar_available = self.innerPbar_available
            self.track_params['signals'] = self.signals
            if self.image_channel_tracker is not None:
                # Check if loading the image for the tracker is required
                if 'image' in self.track_params:
                    trackerInputImage = self.track_params.pop('image')
                else:
                    self.logger_func(
                        'Loading image data of channel '
                        f'"{self.image_channel_tracker}"')
                    trackerInputImage = posData.loadChannelData(
                        self.image_channel_tracker)
                tracked_stack = self._tracker_track(
                    lab_stack, tracker_input_img=trackerInputImage
                )
            else:
                tracked_stack = self._tracker_track(lab_stack)
            posData.fromTrackerToAcdcDf(self.tracker, tracked_stack, save=True)
        else:
            tracked_stack = lab_stack

        if isROIactive:
            self.logger_func(f'Padding with zeros {pad_info}...')
            tracked_stack = np.pad(tracked_stack, pad_info, mode='constant')

        if self.do_save:
            self.signals.sigStep.emit('save')
            self.logger_func(f'Saving {posData.relPath}...')
            io.savez_compressed(posData.segm_npz_path, tracked_stack)

        t_end = time.perf_counter()

        self.logger_func(f'\n{posData.relPath} done.')

# Region property column, also `<prop>-<i>` of multi-valued properties
_PROP_COL_PATTERN = re.compile(r'^(.+?)(?:-\d+)*$')

class ComputeMeasurementsKernel(_WorkflowKernel):
    def __init__(self, logger, log_path, is_cli):
        super().__init__(logger, log_path, is_cli=is_cli)
        self.setup_done = False
    
    def init_args(self, channel_names, end_filename_segm):
        self.ch_names = channel_names
        self.end_filename_segm = end_filename_segm
        self.notLoadedChNames = []
        if not hasattr(self, 'save_object_counts_table'):
            self.save_object_counts_table = False
        if not hasattr(self, 'delete_unselected_existing_measurements'):
            # None = not asked, True = delete the existing measurement
            # columns that are not selected, False = keep them
            self.delete_unselected_existing_measurements = None
        if not hasattr(self, 'existing_measurements_to_delete'):
            # Columns listed in the Delete/Keep question and answered with
            # Delete (None = every unselected measurement, workflow files
            # saved without the list)
            self.existing_measurements_to_delete = set()
        if not hasattr(self, 'existing_measurements_answered'):
            # Columns listed in the Delete/Keep question (any answer)
            self.existing_measurements_answered = set()
    
    def log(self, message, level='INFO'):
        try:
            self.logger.log(message, level=level)
            return
        except Exception as err:
            pass
        
        try:
            self.logger.log(message)
            return
        except Exception as err:
            pass
        
        try:
            log_func = getattr(self.logger, level.lower())
            log_func(message)
            return
        except Exception as err:
            pass
    
    def _set_metrics_func_from_posData(self, posData):
        (metrics_func, all_metrics_names, custom_func_dict, total_metrics,
        ch_indipend_custom_func_dict) = measurements.getMetricsFunc(posData)
        self.metrics_func = metrics_func
        self.all_metrics_names = all_metrics_names
        self.total_metrics = total_metrics
        self.custom_func_dict = custom_func_dict
        self.ch_indipend_custom_func_dict = ch_indipend_custom_func_dict
        self.mixed_channel_combine_metrics = []
        self.channel_names = posData.chNames
        self.not_loaded_channel_names = []
    
    def to_workflow_config_params(self):
        params = {
            'channels': '\n'.join(self.ch_names), 
            'end_filename_segm': self.end_filename_segm
        }
        params['channel_names_to_skip'] = '\n'.join(self.chNamesToSkip)
        params['channel_names_to_process'] = '\n'.join(self.chNamesToProcess)
        calc_for_each_zslice = [
            f'{channel},{value}' 
            for channel, value in self.calc_for_each_zslice_mapper.items()
        ]
        params['calc_for_each_zslice_channels'] = '\n'.join(calc_for_each_zslice)
        
        for channel, colnames in self.metricsToSkip.items():
            params[f'metrics_to_skip_{channel}'] = '\n'.join(colnames)
        
        for channel, colnames in self.metricsToSave.items():
            params[f'metrics_to_save_{channel}'] = '\n'.join(colnames)
        
        params['calc_for_each_zslice_size'] = str(
            self.calc_size_for_each_zslice
        )
        
        params['size_metrics_to_save'] = '\n'.join(self.sizeMetricsToSave)
        params['regionprops_to_save'] = '\n'.join(self.regionPropsToSave)
        if hasattr(self, 'chIndipendCustomMetricsToSave'):
            params['channel_indipendent_custom_metrics_to_save'] = (
                '\n'.join(self.chIndipendCustomMetricsToSave)
            )
        if hasattr(self, 'mixedChCombineMetricsToSkip'):
            params['mixed_combine_metrics_to_skip'] = (
                '\n'.join(self.mixedChCombineMetricsToSkip)
            )
        mixed_to_save = getattr(self, 'mixedChCombineMetricsToSave', None)
        if mixed_to_save is not None:
            params['mixed_combine_metrics_to_save'] = '\n'.join(mixed_to_save)
        
        params['save_object_counts_table'] = self.save_object_counts_table
        params['delete_unselected_existing_measurements'] = bool(
            getattr(self, 'delete_unselected_existing_measurements', False)
        )
        to_delete = getattr(self, 'existing_measurements_to_delete', None)
        if to_delete is not None:
            params['existing_measurements_to_delete'] = '\n'.join(
                sorted(to_delete)
            )

        return params
        
    def set_metrics_from_workflow_config_params(self, config_params):
        self.init_args(
            config_params['channels'],
            config_params['end_filename_segm']
        )
        
        self.chNamesToSkip = config_params['channel_names_to_skip']
        self.chNamesToProcess = config_params.get(
            'channel_names_to_process', config_params['channels']
        )
        self.metricsToSkip = {chName:[] for chName in self.ch_names}
        self.metricsToSave = {chName:[] for chName in self.ch_names}
        self.mixedChCombineMetricsToSkip = []
        self.calc_for_each_zslice_mapper = {}
        self.calc_size_for_each_zslice = (
            config_params['calc_for_each_zslice_size']
        )
        self.sizeMetricsToSave = config_params['size_metrics_to_save']
        self.regionPropsToSave = config_params['regionprops_to_save']
        self.save_object_counts_table = config_params.get(
            'save_object_counts_table', False
        )
        self.delete_unselected_existing_measurements = config_params.get(
            'delete_unselected_existing_measurements', False
        ) is True
        if 'existing_measurements_to_delete' in config_params:
            to_delete = config_params['existing_measurements_to_delete']
            if isinstance(to_delete, str):
                to_delete = to_delete.split('\n')
            self.existing_measurements_to_delete = {
                col for col in (to_delete or ()) if col
            }
        else:
            # Saved before the list was saved --> every unselected one
            self.existing_measurements_to_delete = None
        self.existing_measurements_answered = set()
        if 'channel_indipendent_custom_metrics_to_save' in config_params:
            self.chIndipendCustomMetricsToSave = (
                config_params['channel_indipendent_custom_metrics_to_save']
            )
        
        if 'mixed_combine_metrics_to_skip' in config_params:
            self.mixedChCombineMetricsToSkip = (
                config_params['mixed_combine_metrics_to_skip']
            )
        # None = workflow file saved before the list was saved
        self.mixedChCombineMetricsToSave = config_params.get(
            'mixed_combine_metrics_to_save'
        )
        
        for channel_value in config_params['calc_for_each_zslice_channels']:
            channel, value = channel_value.split(',')
            value = value.lower() == 'true'
            self.calc_for_each_zslice_mapper[channel] = value
        
        for channel in self.ch_names:
            metrics_to_skip = config_params.get(
                f'metrics_to_skip_{channel}', ''
            )
            if metrics_to_skip:
                self.metricsToSkip[channel] = metrics_to_skip
            
            metrics_to_save = config_params.get(
                f'metrics_to_save_{channel}', ''
            )
            if metrics_to_save:
                self.metricsToSave[channel] = metrics_to_save
    
    def set_save_objects_count_table(self, yes: bool):
        self.save_object_counts_table = yes
    
    def set_metrics_from_set_measurements_dialog(self, setMeasurementsDialog):
        """Set the measurements to compute from the selection of
        `dialogs_set_measurements.SetMeasurementsDialog` (its `selectedMetrics` helpers:
        checkboxes left checked in an unchecked group are not selected).
        """
        self.chNamesToSkip = []
        self.chNamesToProcess = []
        self.metricsToSkip = {chName:[] for chName in self.ch_names}
        self.metricsToSave = {chName:[] for chName in self.ch_names}
        self.calc_for_each_zslice_mapper = {}
        self.calc_size_for_each_zslice = False

        # Remove unchecked metrics and load checked not loaded channels
        for chNameGroupbox in setMeasurementsDialog.chNameGroupboxes:
            chName = chNameGroupbox.chName
            if not chNameGroupbox.isChecked():
                # Skip entire channel
                self.chNamesToSkip.append(chName)
                continue

            self.chNamesToProcess.append(chName)
            self.calc_for_each_zslice_mapper[chName] = (
                chNameGroupbox.calcForEachZsliceRequested
            )
            selected = set(chNameGroupbox.selectedMetrics())
            self.metricsToSkip.setdefault(chName, [])
            self.metricsToSave.setdefault(chName, [])
            for checkBox in chNameGroupbox.checkBoxes:
                colname = checkBox.text()
                if colname not in selected:
                    self.metricsToSkip[chName].append(colname)
                else:
                    self.metricsToSave[chName].append(colname)

        sizeMetricsQGBox = setMeasurementsDialog.sizeMetricsQGBox
        self.calc_size_for_each_zslice = (
            sizeMetricsQGBox.calcForEachZsliceRequested
            and sizeMetricsQGBox.isChecked()
        )
        self.sizeMetricsToSave = sizeMetricsQGBox.selectedMetrics()
        self.regionPropsToSave = tuple(
            setMeasurementsDialog.regionPropsQGBox.selectedMetrics()
        )

        win = setMeasurementsDialog
        if win.chIndipendCustomeMetricsQGBox is not None:
            self.chIndipendCustomMetricsToSave = tuple(
                win.chIndipendCustomeMetricsQGBox.selectedMetrics()
            )

        self.mixedChCombineMetricsToSkip = []
        # Mixed combined measurements without a checkbox (e.g. reading other
        # mixed ones) are not selected (only evaluated as inputs)
        self.mixedChCombineMetricsToSave = ()
        if win.mixedChannelsCombineMetricsQGBox is not None:
            self.mixedChCombineMetricsToSave = tuple(
                win.mixedChannelsSelectedMetrics()
            )
            selected = set(win.mixedChannelsSelectedMetrics())
            checkBoxes = win.mixedChannelsCombineMetricsQGBox.checkBoxes
            self.mixedChCombineMetricsToSkip = tuple(
                checkBox.text() for checkBox in checkBoxes
                if checkBox.text() not in selected
            )

        self._unselected_existing_cache = None
        self.delete_unselected_existing_measurements = None
        self.existing_measurements_to_delete = set()
        self.existing_measurements_answered = set()
        if getattr(win, 'uncheckedExistingAsked', False):
            self.record_existing_measurements_answer(
                win.existingUncheckedColnames, bool(win.delExistingCols)
            )

    def set_metrics_from_selection_mapper(self, selection_mapper, posData):
        """Set the measurements to compute from a selection saved by
        `dialogs_set_measurements.SetMeasurementsDialog.currentSelectionMapper`
        (`{section: {colname: 'Yes'}}`, e.g. the .ini file of the workflow
        GUI's Set measurements card), without the dialog.

        The sections are the dialog's groups (`measurements.SIZE_METRICS_GROUP`,
        ...) and one per channel (channels without selected measurements are
        skipped). Only the listed measurements are computed (channel
        combined measurements too: the offered ones that are not listed go
        to `metricsToSkip`) and existing columns are kept.

        Parameters
        ----------
        selection_mapper : dict
            `{section: {colname: value}}`.
        posData : load.loadData
            The Position, for its channel combined measurements.
        """
        groups = (
            measurements.SIZE_METRICS_GROUP, measurements.REGIONPROPS_GROUP,
            measurements.CH_INDIPEND_CUSTOM_METRICS_GROUP,
            measurements.MIXED_CHANNELS_COMBINE_METRICS_GROUP,
        )
        selected = {
            section: list(colnames)
            for section, colnames in selection_mapper.items()
        }
        channels = [section for section in selected if section not in groups]
        self.init_args(channels, '')
        self.metricsToSave = {channel: selected[channel] for channel in channels}
        self.chNamesToProcess = [ch for ch in channels if selected[ch]]
        self.chNamesToSkip = [ch for ch in channels if not selected[ch]]
        self.metricsToSkip = {}
        for channel in channels:
            offered, _ = measurements.channel_combine_metrics_desc(
                channel, posData=posData
            )
            self.metricsToSkip[channel] = [
                name for name in offered if name not in selected[channel]
            ]
        self.calc_for_each_zslice_mapper = {}
        self.calc_size_for_each_zslice = False
        self.sizeMetricsToSave = selected.get(measurements.SIZE_METRICS_GROUP, [])
        self.regionPropsToSave = tuple(
            selected.get(measurements.REGIONPROPS_GROUP, ())
        )
        # Always set: missing means every one (`_init_metrics_to_save`)
        self.chIndipendCustomMetricsToSave = tuple(
            selected.get(measurements.CH_INDIPEND_CUSTOM_METRICS_GROUP, ())
        )
        self.mixedChCombineMetricsToSkip = []
        self.mixedChCombineMetricsToSave = tuple(
            selected.get(measurements.MIXED_CHANNELS_COMBINE_METRICS_GROUP, ())
        )
        self._unselected_existing_cache = None
        self.delete_unselected_existing_measurements = None
        self.existing_measurements_to_delete = set()
        self.existing_measurements_answered = set()

    def uncomputable_selected_measurements(self, posData):
        """Names selected with `set_metrics_from_selection_mapper` that the
        kernel cannot compute for `posData` (its `chNames`, `SizeT`,
        `SizeZ`, segmentation and combined measurements already set), e.g.
        a custom measurement or a combined measurement equation that is
        missing on this computer, a z-stack measurement of 2D data, or a
        data prep background measurement without background data.
        `run` would save them as columns of zeros (`_init_calc_metrics`).

        Returns
        -------
        list
            The names, in the order of the selection.
        """
        isZstack = posData.SizeZ > 1
        isSegm3D = bool(posData.getIsSegm3D())
        hasDataPrepBkgr = posData.bkgrROIs or any(
            archive is not None
            for archive in posData.fluo_bkgrData_dict.values()
        )
        plan = self._combined_plan(posData)
        uncomputable = []
        for channel, colnames in self.metricsToSave.items():
            metrics_desc, bkgr_val_desc = measurements.standard_metrics_desc(
                isZstack, channel, isSegm3D=isSegm3D,
                isManualBackgrPresent=posData.manualBackgroundLab is not None
            )
            custom_desc, combine_desc = measurements.custom_metrics_desc(
                isZstack, channel, posData=posData, isSegm3D=isSegm3D,
                return_combine=True
            )
            computable = {
                *metrics_desc, *bkgr_val_desc,
                # Combined ones only if the kernel evaluates them
                *(name for name in custom_desc if name not in combine_desc),
                *(name for name, _, is_mixed in plan.order if not is_mixed),
            }
            if not hasDataPrepBkgr:
                # Without background ROIs they would be NaN
                computable = {
                    name for name in computable if 'dataPrepBkgr' not in name
                }
            uncomputable.extend(
                name for name in colnames if name not in computable
            )
        group_names = (
            (self.sizeMetricsToSave, measurements.get_size_metrics_desc(
                isSegm3D, posData.SizeT > 1
            )),
            (self.regionPropsToSave, (
                measurements.get_props_names_3D() if isSegm3D
                else measurements.get_props_names()
            )),
            (self.chIndipendCustomMetricsToSave, (
                measurements.ch_indipend_custom_metrics_desc(
                    isZstack, isSegm3D=isSegm3D
                )
            )),
            (self.mixedChCombineMetricsToSave, [
                name for name, _, is_mixed in plan.order if is_mixed
            ]),
        )
        for selected, computable in group_names:
            uncomputable.extend(
                name for name in selected if name not in computable
            )
        return uncomputable

    def _combined_equations(self, posData):
        """Equations of the combined measurements that the kernel evaluates.

        The sources are the sections of `posData.combineMetricsConfig`:
        `equations` and `user_path_equations` (only names starting with a
        loaded channel that is not skipped) and `mixed_channels_equations`.

        Returns
        -------
        tuple
            `({name: equation} of the channel combined measurements,
            {name: equation} of the mixed channels combined measurements,
            set of the names of the channel combined measurements of every
            channel, also the skipped ones)`
        """
        config = getattr(posData, 'combineMetricsConfig', None)
        if config is None:
            return {}, {}, set()

        def section(name):
            if name not in config:
                return {}
            return dict(config[name])

        # Channels of the Position that are processed (loaded later in `run`,
        # `loadedChNames` might be still empty)
        skipped = set(getattr(self, 'chNamesToSkip', None) or ())
        channels = (
            getattr(posData, 'chNames', None)
            or getattr(posData, 'loadedChNames', None) or []
        )
        to_process = getattr(self, 'chNamesToProcess', None)
        if to_process is not None:
            channels = [ch for ch in channels if ch in to_process]
        channels = [ch for ch in channels if ch and ch not in skipped]
        channel_equations = {}
        all_channel_names = set()
        for section_name in ('equations', 'user_path_equations'):
            for name, equation in section(section_name).items():
                all_channel_names.add(name)
                if any(name.startswith(ch) for ch in channels):
                    channel_equations[name] = equation
        mixed_equations = section('mixed_channels_equations')
        return channel_equations, mixed_equations, all_channel_names

    def _combined_plan(self, posData):
        """Combined measurements to evaluate and in which order.

        The selected ones (channel combined measurements not unchecked in
        `metricsToSkip`, mixed ones in `mixedChCombineMetricsToSave`, or not
        in `mixedChCombineMetricsToSkip` when the first is None)
        and, recursively, the combined measurements they read (helpers:
        evaluated, then saved only if the table already had them, see
        `_drop_helper_columns`). Every combined measurement is evaluated
        after the combined measurements it reads.

        Returns
        -------
        types.SimpleNamespace
            `order` (list of `(name, equation, is_mixed)`), `selected` and
            `helpers` (sets of names), `inputs` (names read by the equations
            that are not combined measurements) and `all_names` (names of
            all combined measurements, also of skipped channels).
        """
        channel_eqs, mixed_eqs, all_channel_names = (
            self._combined_equations(posData)
        )
        equations = {**channel_eqs, **mixed_eqs}
        unchecked = set()
        for colnames in (getattr(self, 'metricsToSkip', None) or {}).values():
            unchecked.update(colnames)
        mixed_unchecked = set(
            getattr(self, 'mixedChCombineMetricsToSkip', None) or ()
        )
        mixed_to_save = getattr(self, 'mixedChCombineMetricsToSave', None)
        selected = [name for name in channel_eqs if name not in unchecked]
        if mixed_to_save is not None:
            mixed_to_save = set(mixed_to_save)
            selected.extend(
                name for name in mixed_eqs if name in mixed_to_save
            )
        else:
            selected.extend(
                name for name in mixed_eqs if name not in mixed_unchecked
            )
        to_eval = list(selected)
        helpers = []
        inputs = []
        deps = {}
        i = 0
        while i < len(to_eval):
            name = to_eval[i]
            i += 1
            deps[name] = set()
            spans = measurements.equation_variable_spans(equations[name])
            for var, _, _ in spans:
                if var == name:
                    # Reads its own existing values
                    continue
                if var in equations:
                    deps[name].add(var)
                    if var not in to_eval:
                        to_eval.append(var)
                        helpers.append(var)
                elif var not in inputs:
                    inputs.append(var)

        try:
            order = list(graphlib.TopologicalSorter(deps).static_order())
        except graphlib.CycleError as err:
            self.log(
                '[WARNING]: The following combined measurements read each '
                f'other (circular definition): {err.args[1]}. They are '
                'evaluated in the order of the configuration file.'
            )
            order = to_eval
        return SimpleNamespace(
            order=[
                (name, equations[name], name in mixed_eqs)
                for name in order if name in equations
            ],
            selected=set(selected),
            helpers=set(helpers),
            inputs=inputs,
            all_names={*all_channel_names, *mixed_eqs},
        )

    def _ensure_metrics_funcs(self):
        if getattr(self, 'metrics_func', None) is None:
            self.metrics_func, _ = measurements.standard_metrics_func()
        if getattr(self, 'custom_func_dict', None) is None:
            self.custom_func_dict = measurements.get_custom_metrics_func()

    def _resolve_inputs(self, posData):
        """Measurements to compute: the selected ones plus their inputs.

        Inputs are the measurements read by the selected combined
        measurements (channel metrics, region properties, size metrics,
        channel independent custom metrics and, recursively, other combined
        measurements, see `_combined_plan`), the amount of a concentration
        (and the background median of the amount) and the cell volume of a
        concentration. Inputs that are not selected are computed anyway
        (they might have been deleted from the existing table or never
        computed) and dropped before saving unless the table already had
        them (`_drop_helper_columns`). Inputs that cannot be computed (e.g.,
        metrics of an unchecked channel or annotations) are never deleted
        from the existing table (`unselected_existing_measurements`), so the
        combined measurements can read their existing values.

        Returns
        -------
        types.SimpleNamespace
            `metrics_to_compute` (`{channel: [colnames]}`),
            `size_to_compute`, `props_to_compute`, `ch_indipend_to_compute`,
            `helpers` (helper column names, except region properties),
            `helper_props` (helper region properties), `combined` (see
            `_combined_plan`), `protected` (inputs that cannot be computed)
            and `needs_rotational_volume`.
        """
        self._ensure_metrics_funcs()
        isSegm3D = getattr(self, 'isSegm3D', False)
        isZstack = (getattr(posData, 'SizeZ', 1) or 1) > 1
        metrics_to_compute = {
            channel: list(colnames)
            for channel, colnames in (self.metricsToSave or {}).items()
        }
        selected_size = list(getattr(self, 'sizeMetricsToSave', None) or ())
        selected_props = tuple(getattr(self, 'regionPropsToSave', None) or ())
        selected_chind = list(
            getattr(self, 'chIndipendCustomMetricsToSave', None) or ()
        )
        helpers = set()
        helper_props = []
        helper_size = []
        helper_chind = []
        protected = set()
        skipped = set(getattr(self, 'chNamesToSkip', None) or ())
        channels = sorted(metrics_to_compute, key=len, reverse=True)
        if isSegm3D:
            props_names = set(measurements.get_props_names_3D())
        else:
            props_names = set(measurements.get_props_names())
        size_names = set(measurements.get_size_metrics_desc(isSegm3D, True))
        size_names.update(self._volume_metrics_columns())
        chind_names = None

        def is_computable(channel, colname):
            params = measurements.get_metrics_params(
                {channel: [colname]}, self.metrics_func, self.custom_func_dict
            )
            bkgr, foregr, concentration, custom = params
            return (
                colname in bkgr[channel] or colname in foregr[channel]
                or colname in concentration or colname in custom[channel]
            )

        def add(colname):
            nonlocal chind_names
            for channel in channels:
                if not colname.startswith(f'{channel}_'):
                    continue
                if colname in metrics_to_compute[channel]:
                    return
                if channel in skipped or not is_computable(channel, colname):
                    # E.g. unchecked channel, measurements of other tools or
                    # annotations: the existing values are used
                    protected.add(colname)
                    return
                metrics_to_compute[channel].append(colname)
                helpers.add(colname)
                return

            m = _PROP_COL_PATTERN.match(colname)
            if m is not None and m.group(1) in props_names:
                prop = m.group(1)
                if prop not in selected_props and prop not in helper_props:
                    helper_props.append(prop)
                return

            if colname in size_names:
                if colname not in selected_size and colname not in helper_size:
                    helper_size.append(colname)
                    helpers.add(colname)
                return

            if chind_names is None:
                chind_names = set(measurements.ch_indipend_custom_metrics_desc(
                    isZstack, isSegm3D=isSegm3D
                ))
            if colname in chind_names:
                if colname not in selected_chind and colname not in helper_chind:
                    helper_chind.append(colname)
                    helpers.add(colname)
                return

            protected.add(colname)

        plan = self._combined_plan(posData)
        helpers.update(plan.helpers)
        for colname in plan.inputs:
            add(colname)

        # Concentration --> amount (--> background median) and cell volume
        for channel in channels:
            for colname in list(metrics_to_compute[channel]):
                idx = colname.find('_from_vol_')
                if colname.find('_concentration_') == -1 or idx == -1:
                    continue
                unit_how = colname[idx+len('_from_vol_'):]
                unit, _, how = unit_how.partition('_')
                how = f'_{how}' if how else ''
                add(colname[:idx].replace('_concentration_', '_amount_') + how)
                if how == '_3D':
                    add(f'cell_vol_{unit}_3D')
                else:
                    add(f'cell_vol_{unit}')

        for channel in channels:
            for colname in list(metrics_to_compute[channel]):
                if colname.find('_amount_') == -1:
                    continue
                if colname.find('manualBkgr') != -1:
                    continue
                add(re.sub(
                    r'amount_([A-Za-z]+)(_?[A-Za-z0-9]*)$',
                    r'\g<1>_bkgrVal_median\g<2>', colname
                ))

        size_to_compute = [*selected_size, *helper_size]
        chind_to_compute = [*selected_chind, *helper_chind]
        _, _, _, custom_params = measurements.get_metrics_params(
            metrics_to_compute, self.metrics_func, self.custom_func_dict
        )
        rotational_volume = {'cell_vol_vox', 'cell_vol_fl'}
        needs_rotational_volume = (
            bool(rotational_volume.intersection(size_to_compute))
            # Custom metrics receive the cell volumes
            or any(custom_params.values())
            or bool(chind_to_compute)
        )
        return SimpleNamespace(
            metrics_to_compute=metrics_to_compute,
            size_to_compute=size_to_compute,
            props_to_compute=(*selected_props, *helper_props),
            ch_indipend_to_compute=chind_to_compute,
            helpers=helpers,
            helper_props=set(helper_props),
            combined=plan,
            protected=protected,
            needs_rotational_volume=needs_rotational_volume,
        )

    def needs_rotational_volume(self, posData):
        """Whether the cell volume from the rotational symmetry
        (`cell_vol_vox`/`cell_vol_fl`) is needed by the selected measurements
        (directly, as input of a concentration or of a combined measurement,
        or by custom metrics, which receive the cell volumes).

        The GUI and the "Compute measurements" utility compute it in the main
        thread (`computeVolumeRegionprop`, it crashes in a thread on macOS).
        """
        size_metrics = set(getattr(self, 'sizeMetricsToSave', None) or ())
        if size_metrics.intersection(('cell_vol_vox', 'cell_vol_fl')):
            return True
        if getattr(self, 'metricsToSave', None) is None:
            # Nothing selected --> everything is saved
            return True
        return self._resolve_inputs(posData).needs_rotational_volume

    def _measurement_channels(self, posData):
        channels = list(getattr(posData, 'chNames', None) or [])
        ch_names = getattr(self, 'ch_names', None) or []
        for channel in (*ch_names, *(self.metricsToSave or {})):
            if channel not in channels:
                channels.append(channel)
        return channels

    def unselected_existing_measurements(self, colnames, posData):
        """Measurement columns in `colnames` that the current selection does
        not save (see `measurements.unselected_measurement_columns`).

        Combined measurements are selected if the kernel evaluates them (see
        `_combined_plan`) and the inputs of the selected combined
        measurements that cannot be computed are never returned (see
        `_resolve_inputs`).
        """
        if getattr(self, 'metricsToSave', None) is None:
            # No selection --> every measurement is saved
            return []

        resolved = self._resolve_inputs(posData)
        plan = resolved.combined
        channels = self._measurement_channels(posData)
        isSegm3D = getattr(self, 'isSegm3D', False)
        selected = set(plan.selected)
        for colnames_ch in self.metricsToSave.values():
            selected.update(colnames_ch)
        selected.update(self.sizeMetricsToSave or ())
        selected.update(self.regionPropsToSave or ())
        selected.update(getattr(self, 'chIndipendCustomMetricsToSave', ()))

        # Combined measurements
        other = set(plan.all_names)
        if getattr(posData, 'combineMetricsConfig', None) is not None:
            for channel in channels:
                combine_desc, _ = measurements.channel_combine_metrics_desc(
                    channel, posData=posData, isSegm3D=isSegm3D
                )
                other.update(combine_desc)

        zslice_channels = [
            channel for channel, value
            in (getattr(self, 'calc_for_each_zslice_mapper', None) or {}).items()
            if value
        ]
        unselected = measurements.unselected_measurement_columns(
            colnames, channels, selected,
            other_measurement_cols=other,
            zslice_channels=zslice_channels,
            calc_size_for_each_zslice=getattr(
                self, 'calc_size_for_each_zslice', False
            )
        )
        return [col for col in unselected if col not in resolved.protected]

    def record_existing_measurements_answer(self, colnames, delete):
        """Record the answer to the Delete/Keep question about the listed
        existing measurements `colnames` that are not selected. Only the
        listed columns are deleted (`_drop_unselected_existing_measurements`)
        and the "Compute measurements" utility asks again when a following
        experiment folder has columns that were not listed."""
        colnames = set(colnames)
        answered = getattr(self, 'existing_measurements_answered', None)
        if answered is None:
            answered = set()
        answered.update(colnames)
        self.existing_measurements_answered = answered
        if delete:
            to_delete = getattr(self, 'existing_measurements_to_delete', None)
            if to_delete is None:
                to_delete = set()
            to_delete.update(colnames)
            self.existing_measurements_to_delete = to_delete
            self.delete_unselected_existing_measurements = True
        elif getattr(self, 'delete_unselected_existing_measurements', None) is None:
            self.delete_unselected_existing_measurements = False
        self._unselected_existing_cache = None

    def _drop_unselected_existing_measurements(self, acdc_df, posData):
        """Drop the measurement columns of an existing table that are not
        selected and that the user chose to delete (Delete/Keep question of
        `dialogs_set_measurements.SetMeasurementsDialog.ok_cb`, only the listed columns, see
        `record_existing_measurements_answer`)."""
        to_delete = getattr(self, 'existing_measurements_to_delete', None)
        if to_delete is None:
            # Workflow file without the list of the columns to delete
            if not getattr(self, 'delete_unselected_existing_measurements', False):
                return acdc_df
        elif not to_delete:
            return acdc_df

        columns = tuple(acdc_df.columns)
        cache = getattr(self, '_unselected_existing_cache', None)
        if cache is None or cache[0] != id(posData) or cache[1] != columns:
            unselected = self.unselected_existing_measurements(
                columns, posData
            )
            if to_delete is not None:
                unselected = [col for col in unselected if col in to_delete]
            cache = (id(posData), columns, unselected)
            self._unselected_existing_cache = cache

        unselected = cache[2]
        if not unselected:
            return acdc_df

        return acdc_df.drop(columns=unselected)

    def _init_metrics_to_save(self, posData):
        posData.setLoadedChannelNames()
        self.isSegm3D = posData.getIsSegm3D()

        if self.metricsToSave is None:
            # self.metricsToSave means that the user did not set 
            # through setMeasurements dialog --> save all measurements
            self.metricsToSave = {chName:[] for chName in posData.loadedChNames}
            isManualBackgrPresent = posData.manualBackgroundLab is not None
            for chName in posData.loadedChNames:
                metrics_desc, bkgr_val_desc = measurements.standard_metrics_desc(
                    posData.SizeZ>1, chName, isSegm3D=self.isSegm3D,
                    isManualBackgrPresent=isManualBackgrPresent
                )
                self.metricsToSave[chName].extend(metrics_desc.keys())
                self.metricsToSave[chName].extend(bkgr_val_desc.keys())

                custom_metrics_desc = measurements.custom_metrics_desc(
                    posData.SizeZ>1, chName, posData=posData, 
                    isSegm3D=self.isSegm3D, return_combine=False
                )
                self.metricsToSave[chName].extend(
                    custom_metrics_desc.keys()
                )
        
        # Get metrics parameters --> function name, how etc
        self.metrics_func, _ = measurements.standard_metrics_func()
        self.custom_func_dict = measurements.get_custom_metrics_func()
        self.ch_indipend_custom_func_dict = (
            measurements.get_channel_indipendent_custom_metrics_func()
        )
        if not hasattr(self, 'chIndipendCustomMetricsToSave'):
            self.chIndipendCustomMetricsToSave = list(
                measurements.ch_indipend_custom_metrics_desc(
                    posData.SizeZ>1, isSegm3D=self.isSegm3D,
                ).keys()
            )

        # Selected measurements and their inputs (helpers)
        resolved = self._resolve_inputs(posData)
        self._metrics_to_compute = resolved.metrics_to_compute
        self._helper_metrics = resolved.helpers
        self._helper_props = resolved.helper_props
        self._size_metrics_to_compute = resolved.size_to_compute
        self._regionprops_to_compute = resolved.props_to_compute
        self._ch_indipend_to_compute = resolved.ch_indipend_to_compute
        self._combined_names = {
            name for name, _, _ in resolved.combined.order
        }
        # Never dropped as helpers (`_drop_helper_columns`)
        self._selected_outputs = {
            *resolved.combined.selected,
            *(col for cols in self.metricsToSave.values() for col in cols),
            *(self.sizeMetricsToSave or ()),
            *(self.regionPropsToSave or ()),
            *self.chIndipendCustomMetricsToSave,
        }
        params = measurements.get_metrics_params(
            self._metrics_to_compute, self.metrics_func, self.custom_func_dict
        )
        (bkgr_metrics_params, foregr_metrics_params, 
        concentration_metrics_params, custom_metrics_params) = params
        self.bkgr_metrics_params = bkgr_metrics_params
        self.foregr_metrics_params = foregr_metrics_params
        self.concentration_metrics_params = concentration_metrics_params
        self.custom_metrics_params = custom_metrics_params
        # Helper custom metrics (their `_vs_<channel>` columns are helpers too)
        self._helper_custom = {
            col for cols in custom_metrics_params.values() for col in cols
            if col in self._helper_metrics
        }
            
        self.ch_indipend_custom_func_params = (
            measurements.get_channel_indipend_custom_metrics_params(
                self.ch_indipend_custom_func_dict,
                self._ch_indipend_to_compute
            )
        )
    
    def _load_posData(self, img_path, end_filename_segm):
        images_path = os.path.dirname(img_path)
        exp_foldername = os.path.basename(
            os.path.dirname(os.path.dirname(images_path))
        )
        basename, channel_names = filesystem.getBasenameAndChNames(
            images_path, useExt=('.tif', '.h5')
        )
        posData = load.loadData(img_path, channel_names[0])
        
        posData.getBasenameAndChNames(useExt=('.tif', '.h5'))
        posData.buildPaths()
        posData.loadImgData()

        posData.loadOtherFiles(
            load_segm_data=True,
            load_acdc_df=True,
            load_shifts=True,
            loadSegmInfo=True,
            load_delROIsInfo=True,
            load_bkgr_data=True,
            loadBkgrROIs=True,
            load_last_tracked_i=True,
            load_metadata=True,
            load_customAnnot=True,
            load_customCombineMetrics=True,
            end_filename_segm=end_filename_segm,
            load_dataPrep_ROIcoords=True
        )
        posData.labelSegmData()
    
        self.isSegm3D = posData.getIsSegm3D()
        
        # Allow single 2D/3D image
        if posData.SizeT == 1:
            posData.img_data = posData.img_data[np.newaxis]
            
            if posData.segm_data is not None:
                posData.segm_data = posData.segm_data[np.newaxis]
        
        return posData
    
    def _load_image_data(self, posData, channel_names):
        if posData.fluo_data_dict:
            return 
        
        # Load fluorescence channels data since not loaded in GUI
        posData.loadedChNames = []
        for c, channel in enumerate(channel_names):
            if channel in self.chNamesToSkip:
                continue 
            
            if channel == posData.user_ch_name:
                img_data = posData.img_data
                filename = posData.filename
                bkgrData = posData.bkgrData
            else:
                filepath = load.get_filename_from_channel(
                    posData.images_path, channel
                )
                img_data, bkgrData = self._load_channel_data(filepath)
                if posData.SizeT == 1:
                    img_data = img_data[np.newaxis]
                    
                filename_ext = os.path.basename(filepath)
                filename, _ = os.path.splitext(filename_ext)
            
            posData.loadedChNames.append(channel)
            posData.loadedFluoChannels.add(channel)
            posData.fluo_data_dict[filename] = img_data
            posData.fluo_bkgrData_dict[filename] = bkgrData
    
    def init_signals(self, computeMetricsWorker, saveDataWorker):
        self.customMetricsCritical = HeadlessSignal()
        self.regionPropsCritical = HeadlessSignal()
        
        if saveDataWorker is not None:
            self.customMetricsCritical = saveDataWorker.customMetricsCritical
            self.regionPropsCritical = saveDataWorker.regionPropsCritical
        
        elif computeMetricsWorker is not None:
            saveDataWorker = computeMetricsWorker.mainWin.gui.saveDataWorker
            self.customMetricsCritical = saveDataWorker.customMetricsCritical
            self.regionPropsCritical = saveDataWorker.regionPropsCritical
    
    @exception_handler_cli
    def run(
            self,
            img_path: os.PathLike='',  
            stop_frame_n: int=1,
            end_filename_segm: str='',
            computeMetricsWorker=None, 
            saveDataWorker=None,
            posData=None,
            save_metrics=True,
            do_init_metrics=True,
            last_cca_frame_i=None,
            return_table=False,
            frames=None
        ):
        # `return_table`: return the acdc_output table instead of saving it
        # and raise the errors of the frames and of the combined
        # measurements instead of logging them (workflow GUI: the Save
        # segmentation card saves it)
        # `frames`: the frames to measure (default: `range(stop_frame_n)`),
        # e.g. the frames a workflow preview shows. `posData.segm_data` and
        # the images are indexed by frame and must hold these frames, the
        # previous one of each for the velocity and the next one for
        # `disappears_before_end`.
        if posData is None:
            posData = self._load_posData(img_path, end_filename_segm)
        
        channel_names = posData.chNames
        images_path = posData.images_path
        exp_foldername = os.path.basename(posData.exp_path)
        
        self._set_metrics_func_from_posData(posData)

        if computeMetricsWorker is not None and do_init_metrics:
            computeMetricsWorker.emitSigInitMetricsDialog(posData)
            if computeMetricsWorker.abort:
                computeMetricsWorker.signals.finished.emit(computeMetricsWorker)
                return
            
            if self.setup_done:
                computeMetricsWorker.signals.finished.emit(computeMetricsWorker)
                return

            computeMetricsWorker.emitSigAskRunNow()
            if computeMetricsWorker.abort or computeMetricsWorker.savedToWorkflow:
                computeMetricsWorker.signals.finished.emit(computeMetricsWorker)
                return 
        
        if not posData.segmFound:
            rel_path = (
                f'...{os.sep}{exp_foldername}'
                f'{os.sep}{posData.pos_foldername}'
            )
            self.log(
                f'Skipping "{rel_path}" '
                f'because segm. file was not found.'
            )
            return
        
        self.init_signals(computeMetricsWorker, saveDataWorker)
        if return_table:
            self.customMetricsCritical = RaisingSignal()
            self.regionPropsCritical = RaisingSignal()
        
        if not return_table:
            self.log(
                'Loading the following files:\n'
                f'Segmentation file name: {os.path.basename(posData.segm_npz_path)}\n'
                f'ACDC output file name: {os.path.basename(posData.acdc_output_csv_path)}'
            )
        
        posData.init_segmInfo_df()

        self._init_metrics_to_save(posData)

        if computeMetricsWorker is not None:
            computeMetricsWorker.emitSigComputeVolume(posData, stop_frame_n)
        
        if computeMetricsWorker is not None:
            computeMetricsWorker.signals.initProgressBar.emit(stop_frame_n)
        
        channels_to_load = [
            ch for ch in channel_names if not ch in self.chNamesToSkip 
            and ch in self.chNamesToProcess
        ]
        
        self.log(f'Loading channels {channels_to_load}...')
        
        self._load_image_data(posData, channels_to_load)

        # Arrays loaded from the dataPrep background archives are cached
        # to avoid re-reading (and decompressing) them for every frame
        self._bkgr_archive_cache = {}
        self._unselected_existing_cache = None

        acdc_df_li = []
        keys = []
        # Columns present before computing: helper columns computed only
        # as inputs of the selected measurements are kept if present
        existing_cols = set()
        for frame_i in range(stop_frame_n) if frames is None else frames:
            if saveDataWorker is not None:
                stop = saveDataWorker.checkAbort()
                if stop:
                    # Saving the frames computed so far would delete the
                    # rows of the other frames
                    self._bkgr_archive_cache = None
                    self._unselected_existing_cache = None
                    return
                
            lab = posData.segm_data[frame_i]            
            if not np.any(lab):
                # Empty segmentation mask --> skip
                continue
            
            acdc_df = None
            if computeMetricsWorker is not None:
                rp = posData.allData_li[frame_i]['regionprops']
            elif saveDataWorker is not None:
                rp = posData.allData_li[frame_i]['regionprops']
                acdc_df = posData.allData_li[frame_i]['acdc_df']
                acdc_df = saveDataWorker.addSingleMotherBudPairCcaInfo(
                    acdc_df, posData, frame_i
                )
                if acdc_df is None:
                    continue
            else:
                if frame_i == 0:
                    self.log('\nComputing cell volume...')
                rp = skimage.measure.regionprops(lab)
                rp = self._calc_volume_metrics(rp, posData)
            
            posData.lab = lab
            posData.rp = rp
            
            if acdc_df is None:
                if posData.acdc_df is None:
                    acdc_df = table_utils.getBaseAcdcDf(rp)
                else:
                    try:
                        acdc_df = posData.acdc_df.loc[frame_i].copy()
                    except:
                        acdc_df = table_utils.getBaseAcdcDf(rp)
            
            key = (frame_i, posData.TimeIncrement*frame_i)
            acdc_df = load.pd_bool_and_float_to_int_to_str(
                acdc_df, inplace=False, colsToCastInt=[]
            )
            
            if not save_metrics:
                if saveDataWorker is not None:
                    saveDataWorker.emitUpdateProgressBar()
                acdc_df_li.append(acdc_df)
                keys.append(key)
                continue
            
            try:
                acdc_df = self._drop_unselected_existing_measurements(
                    acdc_df, posData
                )
                existing_cols.update(acdc_df.columns)
                acdc_df = self._add_volume_metrics(acdc_df, rp, posData)
                acdc_df, calc_metrics_addtional_args = self._init_calc_metrics(
                    acdc_df, rp, frame_i, lab, posData, 
                    saveDataWorker=saveDataWorker
                )
                acdc_df = self._calc_metrics_iter_channels(
                    acdc_df, rp, frame_i, lab, posData, 
                    *calc_metrics_addtional_args
                )
            except Exception as error:
                if return_table:
                    raise
                traceback_format = traceback.format_exc()    
                self.log(f'\n{traceback_format}')
                if computeMetricsWorker is not None:
                    computeMetricsWorker.standardMetricsErrors[str(error)] = (
                        traceback_format
                    )
                if saveDataWorker is not None:
                    saveDataWorker.addMetricsCritical.emit(
                        traceback_format, str(error)
                    )
            
            if frame_i == 0:
                if saveDataWorker is not None:
                    saveDataWorker.emitUpdateProgressBar()
                acdc_df_li.append(acdc_df)
                keys.append(key)
                continue

            try:
                prev_lab = posData.segm_data[frame_i-1]
                acdc_df = self._add_velocity_measurement(
                    acdc_df, prev_lab, lab, posData
                )
            except Exception as error:
                if return_table:
                    raise
                traceback_format = traceback.format_exc()
                self.log(f'\n{traceback_format}')
                if computeMetricsWorker is not None:
                    e = str(error)
                    computeMetricsWorker.standardMetricsErrors[e] = (
                        traceback_format
                    )
            
            acdc_df_li.append(acdc_df)
            keys.append(key)

            if computeMetricsWorker is not None:
                computeMetricsWorker.signals.progressBar.emit(1)
            
            if saveDataWorker is not None:
                saveDataWorker.emitUpdateProgressBar()

        self._bkgr_archive_cache = None
        self._unselected_existing_cache = None

        if not acdc_df_li:
            print('-'*30)
            self.log(
                'All selected positions in the experiment folder '
                f'{exp_foldername} have EMPTY segmentation mask. '
                'Metrics will not be saved.'
            )
            print('-'*30)
            return
        
        return self._concat_and_save_acdc_df(
            acdc_df_li, keys, posData, save_metrics,
            computeMetricsWorker=computeMetricsWorker,
            saveDataWorker=saveDataWorker,
            last_cca_frame_i=last_cca_frame_i,
            stop_frame_n=stop_frame_n,
            existing_cols=existing_cols,
            return_table=return_table,
            frames=frames
        )
    
    def _concat_and_save_acdc_df(
            self, acdc_df_li, keys, posData, save_metrics,
            computeMetricsWorker=None, saveDataWorker=None,
            last_cca_frame_i=None, stop_frame_n=None, existing_cols=None,
            return_table=False, frames=None
        ):
        
        all_frames_acdc_df = pd.concat(
            acdc_df_li, keys=keys, names=['frame_i', 'time_seconds', 'Cell_ID']
        )
        loaded_acdc_df = getattr(posData, 'acdc_df', None)
        if loaded_acdc_df is not None:
            # Loaded column order, new columns last: frames read without
            # their all-NaN columns (`clean_loaded_frame_acdc_df`) would
            # move them to the end
            cols = all_frames_acdc_df.columns
            all_frames_acdc_df = all_frames_acdc_df[list(dict.fromkeys([
                *loaded_acdc_df.columns.intersection(cols, sort=False), *cols
            ]))]

        if save_metrics:
            self._add_combined_metrics(
                posData, all_frames_acdc_df, saveDataWorker=saveDataWorker,
                raise_errors=return_table
            )
            all_frames_acdc_df = self._drop_helper_columns(
                all_frames_acdc_df, existing_cols
            )
        
        all_frames_acdc_df = self._add_additional_metadata(
            posData, all_frames_acdc_df, posData.segm_data, frames=frames
        )
        all_frames_acdc_df = self._remove_deprecated_rows(
            all_frames_acdc_df
        )
        all_frames_acdc_df = self._add_derived_cell_cycle_columns(
            all_frames_acdc_df
        )
        all_frames_acdc_df = load._fix_will_divide(all_frames_acdc_df)
        if saveDataWorker is None and posData.acdc_df is not None:
            all_frames_acdc_df = self._add_rows_after_stop_frame(
                all_frames_acdc_df, posData, stop_frame_n, save_metrics
            )
        if return_table:
            return all_frames_acdc_df
        
        custom_annot_columns = posData.getCustomAnnotColumnNames()
        self.log(
            f'Saving acdc_output to: "{posData.acdc_output_csv_path}"'
        )
        
        self._save_acdc_df(
            all_frames_acdc_df, posData, custom_annot_columns, 
            computeMetricsWorker=computeMetricsWorker, 
            saveDataWorker=saveDataWorker,
            last_cca_frame_i=last_cca_frame_i
        )

        if not self.save_object_counts_table:
            return
        
        countMapper, numObjsPerFrame = posData.countObjectsInSegm(
            stop_frame_n=stop_frame_n
        )
        countMapper.pop('In current frame', None)
        df_count_endname = posData.saveObjCounts(
            countMapper, numObjsPerFrame, saveToAcdcDf=True
        )
        
        self.log(
            'Saved object counts table to file ending with: '
            f'"{df_count_endname}"'
        )
    
    def _add_rows_after_stop_frame(
            self, all_frames_acdc_df, posData, stop_frame_n, save_metrics
        ):
        """The Compute measurements utility and headless runs compute only
        the frames before the stop frame: keep the later rows of the
        loaded table, without the measurements the user chose to delete."""
        frames = posData.acdc_df.index.get_level_values('frame_i')
        later_rows = posData.acdc_df[frames >= stop_frame_n]
        if later_rows.empty:
            # concat would add back the deleted columns
            return all_frames_acdc_df

        if save_metrics:
            later_rows = self._drop_unselected_existing_measurements(
                later_rows, posData
            )
        later_rows = load.pd_bool_and_float_to_int_to_str(
            later_rows, inplace=False, colsToCastInt=[]
        )
        return pd.concat([all_frames_acdc_df, later_rows])

    def _remove_deprecated_rows(self, df):
        v1_2_4_rc25_deprecated_cols = [
            'editIDclicked_x', 'editIDclicked_y',
            'editIDnewID', 'editIDnewIDs'
        ]
        df = df.drop(columns=v1_2_4_rc25_deprecated_cols, errors='ignore')

        # Remove old gui_ columns from version < v1.2.4.rc-7
        gui_columns = df.filter(regex='gui_*').columns
        df = df.drop(columns=gui_columns, errors='ignore')
        cell_id_cols = df.filter(regex='Cell_ID.*').columns
        df = df.drop(columns=cell_id_cols, errors='ignore')
        time_seconds_cols = df.filter(regex='time_seconds.*').columns
        df = df.drop(columns=time_seconds_cols, errors='ignore')
        df = df.drop(columns='relative_ID_tree', errors='ignore')
        df = df.drop(columns=['level_0', 'index'], errors='ignore')

        return df
    
    def _save_acdc_df(
            self, all_frames_acdc_df, posData, custom_annot_columns, 
            computeMetricsWorker=None, saveDataWorker=None,
            last_cca_frame_i=None
        ):
        try:
            log_func = (
                self.log if saveDataWorker is None
                else saveDataWorker.progress.emit
            )
            load.store_copy_acdc_df(
                posData, posData.acdc_output_csv_path, log_func=log_func
            )
            load.save_acdc_df_file(
                all_frames_acdc_df, posData.acdc_output_csv_path, 
                custom_annot_columns=custom_annot_columns,
                last_cca_frame_i=last_cca_frame_i
            )
            posData.acdc_df = all_frames_acdc_df
        except PermissionError as error:
            traceback_str = traceback.format_exc()
            if computeMetricsWorker is None and saveDataWorker is None:
                # Headless run: nobody can close the file
                raise

            if computeMetricsWorker is not None:
                computeMetricsWorker.emitSigPermissionErrorAndSave(
                    posData, traceback_str, all_frames_acdc_df,
                    custom_annot_columns
                )

            if saveDataWorker is not None:
                saveDataWorker.emitSigPermissionErrorAndSave(
                    all_frames_acdc_df, posData.acdc_output_csv_path,
                    custom_annot_columns
                )
        except Exception as error:
            if saveDataWorker is None:
                raise
            saveDataWorker.mutex.lock()
            saveDataWorker.critical.emit(error)
            saveDataWorker.waitCond.wait(saveDataWorker.mutex)
            saveDataWorker.mutex.unlock()
            return
        
        # The file was written (also by a successful "close the file"
        # retry), so it no longer holds the removed data: the autosave
        # may take its columns again (`AutoSaveWorker`)
        posData.dataRemovedFromFrame = {}
        
    def _load_channel_data(self, channel_path):
        self.log(f'Loading fluorescence image data from "{channel_path}"...')
        img_data, bkgrData = load.load_image_and_bkgr_data(channel_path)

        return img_data, bkgrData
    
    def _calc_volume_metrics(self, rp, posData):
        PhysicalSizeY = posData.PhysicalSizeY
        PhysicalSizeX = posData.PhysicalSizeX
        obj_iter = tqdm(rp, ncols=100, position=1, leave=False)
        for i, obj in enumerate(obj_iter):
            vol_vox, vol_fl = cca_functions._calc_rot_vol(
                obj, PhysicalSizeY, PhysicalSizeX
            )
            obj.vol_vox = vol_vox
            obj.vol_fl = vol_fl
        return rp
    
    def _volume_metrics_columns(self):
        cols = ['cell_area_pxl', 'cell_vol_vox', 'cell_area_um2', 'cell_vol_fl']
        if getattr(self, 'isSegm3D', False):
            cols.extend(['cell_vol_vox_3D', 'cell_vol_fl_3D'])
        return cols

    def _drop_helper_columns(self, df, existing_cols=None):
        """Drop the columns computed only as inputs of the selected
        measurements (`_helper_metrics` and `_helper_props`, see
        `_resolve_inputs`) and the size columns that are not selected (e.g.
        written by `_add_volume_metrics` and by "Calculate for each z-slice",
        needed by concentration, custom and combined measurements), unless
        the table already had them (kept on purpose)."""
        if existing_cols is None:
            existing_cols = set()

        helpers = set(getattr(self, '_helper_metrics', None) or ())
        helper_props = set(getattr(self, '_helper_props', None) or ())
        helper_custom = set(getattr(self, '_helper_custom', None) or ())
        selected_outputs = set(getattr(self, '_selected_outputs', None) or ())
        channels = sorted(
            getattr(self, 'metricsToSave', None) or {}, key=len, reverse=True
        )
        size_metrics_to_save = getattr(self, 'sizeMetricsToSave', None)
        if size_metrics_to_save is not None:
            size_names = {
                *measurements.get_size_metrics_desc(True, True),
                *self._volume_metrics_columns()
            }
            helpers.update(
                col for col in size_names if col not in size_metrics_to_save
            )
        calc_size_for_each_zslice = getattr(
            self, 'calc_size_for_each_zslice', False
        )

        to_drop = []
        for col in df.columns:
            if col in existing_cols or col in selected_outputs:
                continue
            if col in helpers or col in helper_props:
                to_drop.append(col)
                continue
            m = measurements._CHANNEL_ZSLICE_COL_PATTERN.match(col)
            if m is not None and m.group(1) in helpers:
                # Computed for each z-slice
                to_drop.append(col)
                continue
            m = measurements._SIZE_ZSLICE_COL_PATTERN.match(col)
            if m is not None and size_metrics_to_save is not None:
                is_selected = (
                    calc_size_for_each_zslice
                    and m.group(1) in size_metrics_to_save
                )
                if not is_selected:
                    to_drop.append(col)
                continue
            idx = col.rfind('_vs_')
            if idx != -1 and col[:idx] in helper_custom:
                # Custom metric computed against another channel (and maybe
                # for each z-slice)
                other = col[idx+len('_vs_'):]
                is_vs_channel = any(
                    other == ch
                    or (other.startswith(ch) and other[len(ch):].isdigit())
                    for ch in channels
                )
                if is_vs_channel:
                    to_drop.append(col)
                    continue
            m = measurements._REGIONPROP_COL_PATTERN.match(col)
            if m is not None and m.group(1) in helper_props:
                to_drop.append(col)
        return df.drop(columns=to_drop)

    def _add_volume_metrics(self, df, rp, posData):
        PhysicalSizeY = posData.PhysicalSizeY
        PhysicalSizeX = posData.PhysicalSizeX
        yx_pxl_to_um2 = PhysicalSizeY*PhysicalSizeX
        vox_to_fl_3D = PhysicalSizeY*PhysicalSizeX*posData.PhysicalSizeZ
        
        init_list = [-2]*len(rp)
        IDs = init_list.copy()
        IDs_vol_vox = init_list.copy()
        IDs_area_pxl = init_list.copy()
        IDs_vol_fl = init_list.copy()
        IDs_area_um2 = init_list.copy()
        if self.isSegm3D:
            IDs_vol_vox_3D = init_list.copy()
            IDs_vol_fl_3D = init_list.copy()

        for i, obj in enumerate(rp):
            IDs[i] = obj.label
            try:
                IDs_vol_vox[i] = obj.vol_vox
                IDs_vol_fl[i] = obj.vol_fl
            except Exception as err:
                IDs_vol_vox[i] = np.nan
                IDs_vol_fl[i] = np.nan
            IDs_area_pxl[i] = obj.area
            IDs_area_um2[i] = obj.area*yx_pxl_to_um2
            if self.isSegm3D:
                IDs_vol_vox_3D[i] = obj.area
                IDs_vol_fl_3D[i] = obj.area*vox_to_fl_3D
            
        df['cell_area_pxl'] = pd.Series(data=IDs_area_pxl, index=IDs, dtype=float)
        df['cell_area_um2'] = pd.Series(data=IDs_area_um2, index=IDs, dtype=float)
        for col, values in (
                ('cell_vol_vox', IDs_vol_vox), ('cell_vol_fl', IDs_vol_fl)
            ):
            vol = pd.Series(data=values, index=IDs, dtype=float)
            if col in df.columns:
                # The volume is computed only when selected --> keep the
                # existing values where it was not computed
                vol = vol.reindex(df.index).fillna(df[col])
            df[col] = vol
        if self.isSegm3D:
            df['cell_vol_vox_3D'] = pd.Series(
                data=IDs_vol_vox_3D, index=IDs, dtype=float
            )
            df['cell_vol_fl_3D'] = pd.Series(
                data=IDs_vol_fl_3D, index=IDs, dtype=float
            )
        return df
    
    def _check_zSlice(self, posData, frame_i, saveDataWorker=None):
        if posData.SizeZ == 1:
            return True
        
        # Iteare fluo channels and get 2D data from 3D if needed
        filenames = posData.fluo_data_dict.keys()
        for chName, filename in zip(posData.loadedChNames, filenames):
            if chName in self.chNamesToSkip:
                continue 
            
            idx = (filename, frame_i)
            try:
                if posData.segmInfo_df.at[idx, 'resegmented_in_gui']:
                    col = 'z_slice_used_gui'
                else:
                    col = 'z_slice_used_dataPrep'
                z_slice = posData.segmInfo_df.at[idx, col]
            except KeyError:
                try:
                    # Try to see if the user already selected z-slice in prev pos
                    segmInfo_df = pd.read_csv(posData.segmInfo_df_csv_path)
                    index_col = ['filename', 'frame_i']
                    posData.segmInfo_df = segmInfo_df.set_index(index_col)
                    col = 'z_slice_used_dataPrep'
                    z_slice = posData.segmInfo_df.at[idx, col]
                except KeyError as e:
                    if saveDataWorker is not None:
                        saveDataWorker.progress.emit(
                            f'z-slice for channel "{chName}" absent. '
                            'Follow instructions on pop-up dialogs.'
                        )
                        saveDataWorker.mutex.lock()
                        saveDataWorker.askZsliceAbsent.emit(filename, posData)
                        saveDataWorker.waitCond.wait(saveDataWorker.mutex)
                        saveDataWorker.mutex.unlock()
                        if saveDataWorker.abort:
                            return False
                        saveDataWorker.progress.emit(
                            f'Saving (check terminal for additional progress info)...'
                        )
                        segmInfo_df = pd.read_csv(posData.segmInfo_df_csv_path)
                        index_col = ['filename', 'frame_i']
                        posData.segmInfo_df = segmInfo_df.set_index(index_col)
                        col = 'z_slice_used_dataPrep'
                        z_slice = posData.segmInfo_df.at[idx, col]
                    else:
                        print(
                            f'[WARNING]: z-slice for channel {chName} absent. '
                            'Using middle z-slice for calculating metrics.'
                        )
                        middle_z = round(np.median(np.arange(posData.SizeZ)))
                        new_row = pd.DataFrame({
                                'z_slice_used_dataPrep': [middle_z],
                                'resegmented_in_gui': [0],
                                'which_z_proj': 'single z-slice',
                                'is_from_dataPrep': [0],
                                'z_slice_used_gui': [-1],
                                'which_z_proj_gui': 'single z-slice',
                            },
                            index=[idx]
                        )
                        posData.segmInfo_df = pd.concat(
                            [posData.segmInfo_df, new_row]
                        )
                        posData.segmInfo_df.to_csv(posData.segmInfo_df_csv_path)
        return True
    
    def _init_calc_metrics(
            self, acdc_df, rp, frame_i, lab, posData, saveDataWorker=None
        ):
        yx_pxl_to_um2 = posData.PhysicalSizeY*posData.PhysicalSizeX
        vox_to_fl_3D = (
            posData.PhysicalSizeY*posData.PhysicalSizeX*posData.PhysicalSizeZ
        )

        manualBackgrLab = posData.manualBackgroundLab
        manualBackgrRp = None
        if manualBackgrLab is not None:
            manualBackgrRp = skimage.measure.regionprops(manualBackgrLab)
        isZstack = posData.SizeZ > 1
        isSegm3D = self.isSegm3D
        # Helper metrics (`_resolve_inputs`) are not pre-filled: their
        # existing values are kept until they are computed. Neither are the
        # combined measurements: a failed equation must not save zeros
        combined_names = getattr(self, '_combined_names', None) or set()
        all_channels_metrics = {
            channel: [col for col in metrics if col not in combined_names]
            for channel, metrics in self.metricsToSave.items()
        }
        size_metrics_to_save = self.sizeMetricsToSave
        size_metrics_to_compute = [
            col for col in (
                getattr(self, '_size_metrics_to_compute', None)
                or size_metrics_to_save
            )
            # Velocity needs the previous frame (`_add_velocity_measurement`)
            if col in size_metrics_to_save or not col.startswith('velocity_')
        ]
        regionprops_to_save = self.regionPropsToSave
        custom_func_dict = self.custom_func_dict
        
        calc_size_for_each_zslice = self.calc_size_for_each_zslice

        # Pre-populate columns with zeros
        all_columns = list(size_metrics_to_save)
        for channel, metrics in all_channels_metrics.items():
            all_columns.extend(metrics)
        all_columns.extend(
            prop for prop in regionprops_to_save
            if measurements.PROPS_DTYPES.get(prop) in (int, float)
            and prop != 'label'
        )

        df_shape = (len(acdc_df), len(all_columns))
        data = np.zeros(df_shape)
        df = pd.DataFrame(data=data, index=acdc_df.index, columns=all_columns)
        # df = df.loc[:, ~df.columns.duplicated()].copy()
        df = df.combine_first(acdc_df)

        # Channels selected (e.g., found in other Positions) but not present
        # in this Position --> NaN instead of 0
        missing_ch_columns = [
            col for channel, metrics in all_channels_metrics.items()
            if channel not in posData.chNames
            for col in metrics
        ]
        if missing_ch_columns:
            df[missing_ch_columns] = np.nan

        # Check if z-slice is present for 3D z-stack data
        proceed = self._check_zSlice(
            posData, frame_i, saveDataWorker=saveDataWorker
        )
        if not proceed:
            return df, []
        
        df = measurements.add_size_metrics(
            df, rp, size_metrics_to_compute, isSegm3D, yx_pxl_to_um2,
            vox_to_fl_3D, calc_size_for_each_zslice=calc_size_for_each_zslice
        )
        
        # Get background masks
        autoBkgr_masks = measurements.get_autoBkgr_mask(
            lab, isSegm3D, posData, frame_i
        )
        # self._emitSigDebug((lab, frame_i, autoBkgr_masks))
        
        autoBkgr_mask, autoBkgr_mask_proj = autoBkgr_masks
        dataPrepBkgrROI_mask = measurements.get_bkgrROI_mask(posData, isSegm3D)
        
        calc_metrics_addtional_args = (
            autoBkgr_mask, 
            autoBkgr_mask_proj, 
            dataPrepBkgrROI_mask,
            manualBackgrRp
        )
    
        return df, calc_metrics_addtional_args
    
    def _init_metrics(self, posData, isSegm3D):
        self.chNamesToSkip = []
        loadedChannels = posData.setLoadedChannelNames(returnList=True)
        self.chNamesToProcess = [posData.user_ch_name, *loadedChannels]
        self.metricsToSkip = {}
        self.calc_for_each_zslice_mapper = {}
        self.calc_size_for_each_zslice = False
        # At the moment we don't know how many channels the user will load -->
        # we set the measurements to save either at setMeasurements dialog
        # or at initMetricsToSave
        self.metricsToSave = None
        self.save_object_counts_table = False
        self.delete_unselected_existing_measurements = None
        self.existing_measurements_to_delete = set()
        self.existing_measurements_answered = set()
        if isSegm3D:
            self.regionPropsToSave = measurements.get_props_names_3D()
        else:
            self.regionPropsToSave = measurements.get_props_names()  

        self.mixedChCombineMetricsToSkip = []
        self.mixedChCombineMetricsToSave = None
        self.chIndipendCustomMetricsToSave = list(
            measurements.ch_indipend_custom_metrics_desc(
                posData.SizeZ>1, isSegm3D=isSegm3D,
            ).keys()
        )
        self.sizeMetricsToSave = list(
            measurements.get_size_metrics_desc(
                isSegm3D, posData.SizeT>1
            ).keys()
        )
        
        exp_path = posData.exp_path
        posFoldernames = filesystem.get_pos_foldernames(exp_path)
        for pos in posFoldernames:
            images_path = os.path.join(exp_path, pos, 'Images')
            for file in filesystem.listdir(images_path):
                if not file.endswith('custom_combine_metrics.ini'):
                    continue
                filePath = os.path.join(images_path, file)
                configPars = load.read_config_metrics(filePath)

                posData.combineMetricsConfig = load.add_configPars_metrics(
                    configPars, posData.combineMetricsConfig
                )
    
    def _add_custom_metrics(
            self, posData, frame_i, isSegm3D, df, rp, custom_metrics_params,
            lab, calc_for_each_zslice_mapper, all_channels_projections=None
        ):
        if all_channels_projections is None:
            all_channels_projections = {}
        iter_channels = zip(
            posData.loadedChNames, 
            posData.fluo_data_dict.items()
        )
        # Add custom measurements
        for channel, (filename, channel_data) in iter_channels:
            if channel in self.chNamesToSkip:
                continue 
            
            foregr_img = channel_data[frame_i]
            
            iter_other_channels = zip(
                posData.loadedChNames, 
                posData.fluo_data_dict.items()
            )
            other_channels_foregr_imgs = {
                ch:ch_data[frame_i] for ch, (_, ch_data) in iter_other_channels
                if ch != channel
            }
            
            # Get the z-slice if we have z-stacks
            z = posData.zSliceSegmentation(filename, frame_i)
            
            foregr_data = measurements.get_foregr_data(foregr_img, isSegm3D, z)
            df = measurements.add_custom_metrics(
                df, rp, channel, foregr_data, 
                custom_metrics_params[channel], 
                isSegm3D, lab, foregr_img, 
                other_channels_foregr_imgs,
                z_slice=z,
                customMetricsCritical=self.customMetricsCritical,
            )
            
            if not calc_for_each_zslice_mapper.get(channel, False):
                continue
            
            # Repeat measureemnts for each z-slice
            pbar_z = tqdm(
                total=posData.SizeZ, desc='Computing for z-slices: ',
                ncols=100, leave=False, unit='z-slice'
            )
            # Only 'zSlice' is used --> pass the projections computed
            # earlier to avoid re-computing them for every z-slice
            projections = all_channels_projections.get(channel)
            for z in range(posData.SizeZ):
                foregr_data = measurements.get_foregr_data(
                    foregr_img, isSegm3D, z, projections=projections
                )
                foregr_data = {'zSlice': foregr_data['zSlice']}

                df = measurements.add_custom_metrics(
                    df, rp, channel, foregr_data, 
                    custom_metrics_params[channel], 
                    isSegm3D, lab, foregr_img, 
                    other_channels_foregr_imgs,
                    z_slice=z,
                    text_to_append_to_col=str(z),
                    customMetricsCritical=self.customMetricsCritical, 
                )
        
        return df
    
    def _calc_metrics_iter_channels(
            self, acdc_df, rp, frame_i, lab, posData, autoBkgr_mask, 
            autoBkgr_mask_proj, dataPrepBkgrROI_mask, manualBackgrRp
        ):
        all_channels_foregr_data = {}
        all_channels_foregr_imgs = {}
        all_channels_z_slices = {}
        all_channels_projections = {}
        bkgr_archive_cache = getattr(self, '_bkgr_archive_cache', None)
        isSegm3D = self.isSegm3D
        bkgr_metrics_params = self.bkgr_metrics_params
        metrics_func = self.metrics_func
        foregr_metrics_params = self.foregr_metrics_params
        calc_for_each_zslice_mapper = self.calc_for_each_zslice_mapper
        concentration_metrics_params = self.concentration_metrics_params
        # Selected region properties and the inputs of combined measurements
        regionprops_to_save = (
            getattr(self, '_regionprops_to_compute', None)
            or self.regionPropsToSave
        )
        custom_metrics_params = self.custom_metrics_params
        ch_indipend_custom_func_params = (
            self.ch_indipend_custom_func_params
        )
        images_path = posData.images_path

        # Iterate channels
        iter_channels = zip(
            posData.loadedChNames, 
            posData.fluo_data_dict.items()
        )
        for channel, (filename, channel_data) in iter_channels:
            if channel in self.chNamesToSkip:
                continue 

            foregr_img = channel_data[frame_i]

            # Get the z-slice if we have z-stacks
            z = posData.zSliceSegmentation(filename, frame_i)

            # Compute z-projections only once per channel
            projections = None
            if foregr_img.ndim == 3:
                projections = measurements.get_zstack_projections(
                    foregr_img
                )
            all_channels_projections[channel] = projections

            # Get the background data
            bkgr_data = measurements.get_bkgr_data(
                foregr_img, posData, filename, frame_i, autoBkgr_mask, z,
                autoBkgr_mask_proj, dataPrepBkgrROI_mask, isSegm3D, lab,
                projections=projections,
                bkgr_archive_cache=bkgr_archive_cache
            )

            foregr_data = measurements.get_foregr_data(
                foregr_img, isSegm3D, z, projections=projections
            )

            all_channels_foregr_data[channel] = foregr_data
            all_channels_foregr_imgs[channel] = foregr_img
            all_channels_z_slices[channel] = z

            # Compute background values
            acdc_df = measurements.add_bkgr_values(
                acdc_df, bkgr_data, bkgr_metrics_params[channel], metrics_func,
                manualBackgrRp=manualBackgrRp, foregr_data=foregr_data
            )

            # Iterate objects and compute foreground metrics
            acdc_df = measurements.add_foregr_standard_metrics(
                acdc_df, rp, channel, foregr_data, 
                foregr_metrics_params[channel], 
                metrics_func, isSegm3D, 
                lab, foregr_img, 
                manualBackgrRp=manualBackgrRp,
                z_slice=z
            )

            if not calc_for_each_zslice_mapper.get(channel, False):
                continue
            
            # Repeat measureemnts for each z-slice
            pbar_z = tqdm(
                total=posData.SizeZ, desc='Computing for z-slices: ', 
                ncols=100, leave=False, unit='z-slice'
            )
            for z in range(posData.SizeZ):
                # Get the background data (only 'zSlice' is used)
                bkgr_data = measurements.get_bkgr_data(
                    foregr_img, posData, filename, frame_i, autoBkgr_mask, z,
                    autoBkgr_mask_proj, dataPrepBkgrROI_mask, isSegm3D, lab,
                    projections=projections,
                    bkgr_archive_cache=bkgr_archive_cache,
                    only_zslice=True
                )
                bkgr_data = {
                    'autoBkgr': {'zSlice': bkgr_data['autoBkgr']['zSlice']},
                    'dataPrepBkgr': {'zSlice': bkgr_data['dataPrepBkgr']['zSlice']}
                }

                foregr_data = measurements.get_foregr_data(
                    foregr_img, isSegm3D, z, projections=projections
                )
                foregr_data = {'zSlice': foregr_data['zSlice']}

                # Compute background values
                acdc_df = measurements.add_bkgr_values(
                    acdc_df, bkgr_data, bkgr_metrics_params[channel], 
                    metrics_func,
                    manualBackgrRp=manualBackgrRp, 
                    foregr_data=foregr_data,
                    text_to_append_to_col=str(z)
                )

                # Iterate objects and compute foreground metrics
                acdc_df = measurements.add_foregr_standard_metrics(
                    acdc_df, rp, channel, foregr_data, 
                    foregr_metrics_params[channel], 
                    metrics_func, isSegm3D, 
                    lab, foregr_img, 
                    manualBackgrRp=manualBackgrRp,
                    z_slice=z, text_to_append_to_col=str(z)
                )
                pbar_z.update()
            pbar_z.close()

        acdc_df = measurements.add_concentration_metrics(
            acdc_df, concentration_metrics_params
        )
        
        # Add region properties
        try:
            acdc_df, rp_errors = measurements.add_regionprops_metrics(
                acdc_df, lab, regionprops_to_save, 
                logger_func=self.logger.exception
            )
            if rp_errors:
                rp_errors['frame_number'] = frame_i + 1
                print('\n')
                err_message = (
                    'WARNING: Some objects had the following errors:\n'
                    f'{rp_errors}\n'
                    'Region properties with errors were saved as `Not A Number`.'
                )
                self.logger.exception(err_message)
                err_txt = 'Morphological properties error'
                self.regionPropsCritical.emit(err_message, err_txt)
        except Exception as error:
            traceback_format = traceback.format_exc()
            self.regionPropsCritical.emit(traceback_format, str(error))

        acdc_df = self._add_custom_metrics(
            posData, frame_i, isSegm3D, acdc_df, rp, custom_metrics_params,
            lab, calc_for_each_zslice_mapper,
            all_channels_projections=all_channels_projections
        )
        
        acdc_df = measurements.add_ch_indipend_custom_metrics(
            acdc_df, rp, all_channels_foregr_data, 
            ch_indipend_custom_func_params, 
            isSegm3D, lab, all_channels_foregr_imgs, 
            all_channels_z_slices=all_channels_z_slices,
            customMetricsCritical=self.customMetricsCritical, 
        )
        
        # Remove 0s columns
        acdc_df = acdc_df.loc[:, (acdc_df != -2).any(axis=0)]

        return acdc_df
    
    def _add_velocity_measurement(self, acdc_df, prev_lab, lab, posData):
        # Selected or input of a combined measurement (`_resolve_inputs`)
        size_metrics = (
            getattr(self, '_size_metrics_to_compute', None)
            or self.sizeMetricsToSave
        )
        if 'velocity_pixel' not in size_metrics:
            if 'velocity_um' not in size_metrics:
                return acdc_df

        if 'velocity_um' not in size_metrics:
            spacing = None 
        elif self.isSegm3D:
            spacing = np.array([
                posData.PhysicalSizeZ, 
                posData.PhysicalSizeY, 
                posData.PhysicalSizeX
            ])
        else:
            spacing = np.array([
                posData.PhysicalSizeY, 
                posData.PhysicalSizeX
            ])
        velocities_pxl, velocities_um = core_tracking.compute_twoframes_velocity(
            prev_lab, lab, spacing=spacing
        )
        # In label order, assigned by ID: the rows of the GUI tables follow
        # the objects, not sorted after ID edits or local updates
        IDs = np.unique(lab[lab > 0])
        acdc_df['velocity_pixel'] = pd.Series(velocities_pxl, index=IDs)
        acdc_df['velocity_um'] = pd.Series(velocities_um, index=IDs)
        return acdc_df
    
    def _add_combined_metrics(
            self, posData, df, saveDataWorker=None, raise_errors=False
        ):
        """Evaluate the selected combined measurements and the combined
        measurements they read, each one after its inputs (see
        `_combined_plan`). Mixed channels combined measurements with missing
        inputs are skipped (e.g. user profile equations of other channels).

        With `raise_errors` (`run(return_table=True)`), a failing equation
        or a mixed channels combined measurement with missing inputs raises
        `ValueError` instead.
        """
        plan = self._combined_plan(posData)
        for newColName, equation, is_mixed in plan.order:
            if is_mixed:
                missing = [
                    name for name, _, _
                    in measurements.equation_variable_spans(equation)
                    if name not in df.columns
                ]
                if missing and raise_errors:
                    raise ValueError(
                        'The mixed channels combined measurement '
                        f'"{newColName}" reads measurements that are not '
                        f'computed: {", ".join(missing)}.'
                    )
                if missing:
                    continue
            self._df_eval_equation(
                df, newColName, equation, saveDataWorker=saveDataWorker,
                source=getattr(posData, 'custom_combine_metrics_path', ''),
                raise_errors=raise_errors
            )

    def _df_eval_equation(
            self, df, newColName, expr, saveDataWorker=None, source='',
            raise_errors=False
        ):
        # Yes/no columns as bool, as in the dialog's test (`~` = logical not)
        evalDf = load.bool_cols_as_plain_bool(df)
        try:
            df[newColName] = _equations.eval_equation(evalDf, expr)
            return
        except Exception as error:
            if raise_errors:
                raise ValueError(
                    f'The combined measurement "{newColName} = {expr}" '
                    f'cannot be evaluated: {error}'
                ) from error
            if isinstance(error, _equations.UnsafeEquationError):
                # Equations come from files (e.g. a shared experiment folder)
                warning = f'{error} File: "{source}"'
                if saveDataWorker is not None:
                    saveDataWorker.sigCombinedMetricsMissingColumn.emit(
                        warning, newColName
                    )
                else:
                    self.log(
                        f'[WARNING]: {warning}. Combined measurement '
                        f'"{newColName}" was skipped.'
                    )
            elif isinstance(error, pd.errors.UndefinedVariableError):
                if saveDataWorker is not None:
                    saveDataWorker.sigCombinedMetricsMissingColumn.emit(
                        str(error), newColName
                    )
            elif saveDataWorker is not None:
                saveDataWorker.customMetricsCritical.emit(
                    traceback.format_exc(), newColName
                )

        # Failed --> existing values are not results of the equation
        if newColName in df.columns:
            df[newColName] = np.nan
    
    def _add_additional_metadata(
            self, posData: load.loadData, df: pd.DataFrame, saved_segm_data,
            frames=None
        ):
        for col, val in posData.additionalMetadataValues().items():
            if col in df.columns:
                df.pop(col)
            df.insert(0, col, val)
        
        try:
            df.pop('time_minutes')
        except Exception as e:
            pass
        try:
            df.pop('time_hours')
        except Exception as e:
            pass
        try:
            time_seconds = df.index.get_level_values('time_seconds')
            df.insert(0, 'time_minutes', time_seconds/60)
            df.insert(1, 'time_hours', time_seconds/3600)
        except Exception as e:
            pass
        
        df = self._add_disappears_before_end(
            df, saved_segm_data, frames=frames,
            loaded_acdc_df=None if frames is None else posData.acdc_df
        )
        return df
    
    def _add_disappears_before_end(
            self, acdc_df: pd.DataFrame, saved_segm_data, frames=None,
            loaded_acdc_df=None
        ):
        """`disappears_before_end` = 1 on the rows of the IDs missing in
        the next frame of `saved_segm_data`, except the parents in its
        `parent_ID_tree`.

        `frames` (`run(frames=)`): each frame with rows is compared with the
        next one, whose parents are read from its rows or, if it has none,
        from `loaded_acdc_df`. None: the frames up to the first frame
        without rows (the end of the frames computed)."""
        acdc_df = acdc_df.drop('time_seconds', axis=1, errors='ignore')
        acdc_df = (
            acdc_df.reset_index()
            .set_index(['frame_i', 'Cell_ID'])
            .sort_index()
        )
        acdc_df['disappears_before_end'] = 0
        table_frames = set(acdc_df.index.get_level_values('frame_i'))
        if frames is None:
            frames = []
            for frame_i in range(1, len(saved_segm_data)):
                if frame_i not in table_frames:
                    break
                frames.append(frame_i - 1)
        # IDs of each frame computed once (also the next frame's)
        frames_IDs = {}

        def frameIDs(frame_i):
            if frame_i not in frames_IDs:
                rp = skimage.measure.regionprops(saved_segm_data[frame_i])
                frames_IDs[frame_i] = [obj.label for obj in rp]
            return frames_IDs[frame_i]

        for frame_i in frames:
            next_i = frame_i + 1
            if next_i >= len(saved_segm_data):
                continue
            next_IDs = set(frameIDs(next_i))
            lost_IDs = [ID for ID in frameIDs(frame_i) if ID not in next_IDs]
            
            next_table = acdc_df if next_i in table_frames else loaded_acdc_df
            if next_table is not None and 'parent_ID_tree' in next_table.columns:
                next_frame_i = next_table.index.get_level_values('frame_i')
                parent_IDs = set(
                    next_table.loc[next_frame_i == next_i, 'parent_ID_tree']
                )
                lost_IDs = [ID for ID in lost_IDs if ID not in parent_IDs]
            
            if not lost_IDs:
                continue
            
            idx = pd.IndexSlice[frame_i, lost_IDs]
            try:
                acdc_df.loc[idx, 'disappears_before_end'] = 1
            except Exception as err:
                printl(next_i, lost_IDs)
                
        return acdc_df
    
    def _add_derived_cell_cycle_columns(self, all_frames_acdc_df):
        try:
            all_frames_acdc_df = cca_functions.add_derived_cell_cycle_columns(
                all_frames_acdc_df.copy()
            )
        except Exception as err:
            self.log(f'\n{traceback.format_exc()}')
        
        return all_frames_acdc_df
