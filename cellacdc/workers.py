import re
import os
import inspect
import shutil
import time
import json
import concurrent.futures
from functools import partial
from collections import defaultdict, deque
import itertools
from copy import deepcopy

from typing import Union, List, Dict, Callable, Any, Tuple, Iterable

from functools import wraps
import numpy as np
import pandas as pd
import h5py
import traceback

import skimage.io
import skimage.measure
import skimage.exposure

import queue

from tqdm import tqdm

from qtpy.QtCore import (
    Signal, QObject, QMutex, QWaitCondition
)

from cellacdc import html_utils

from . import (
    load, myutils, core, prompts, printl, config,
    segm_re_pattern, io
)
from . import transformation, measurements, cca_functions
from . import background_values
from .path import copy_or_move_tree
from . import features, plot
from . import core
from . import cca_df_colnames, lineage_tree_cols, default_annot_df
from . import cca_df_colnames_with_tree
from . import cli
from .utils import resize
from . import segm_utils
from . import measurement_processing
DEBUG = False

def worker_exception_handler(func):
    @wraps(func)
    def run(self):
        try:
            func(self)
        except Exception as error:
            printl(traceback.format_exc())
            try:
                self.dataQ.clear()
            except Exception as err:
                pass
            
            # Some workers have both self.critical and self.signals.critical 
            # errors but only one of them is connected --> emit both just 
            # in case, but each of them only once (emitting the same signal
            # twice shows the error dialog twice)
            for owner in (self, getattr(self, 'signals', None)):
                critical = getattr(owner, 'critical', None)
                if critical is None:
                    continue
                try:
                    critical.emit((self, error))
                except Exception as err:
                    pass
            
            # Release the mutex in case the worker raised while holding it.
            # Unlocking a mutex that is not locked crashes on Qt5, so first
            # lock it if it is free (`tryLock` does nothing and returns
            # False if the mutex is already locked)
            try:
                self.mutex.tryLock()
                self.mutex.unlock()
            except Exception as err:
                pass
    return run

class workerLogger:
    def __init__(self, sigProcess):
        self.sigProcess = sigProcess
    
    def log(self, message, level='INFO'):
        try:
            self.sigProcess.emit(str(message), level)
        except Exception as err:
            print(message, level)
            try:
                traceback_format = traceback.format_exc()
                print(traceback_format)
            except Exception as err:
                pass
            printl(err)
        finally:
            pass
    
    def info(self, message):
        self.log(message, level='INFO')

    def warning(self, message):
        self.log(message, level='WARNING')
    
    def exception(self, message):
        self.log(message, level='EXCEPTION')

class signals(QObject):
    progress = Signal(str, object)
    finished = Signal(object)
    initProgressBar = Signal(int)
    progressBar = Signal(int)
    critical = Signal(object)
    dataIntegrityWarning = Signal(str)
    dataIntegrityCritical = Signal()
    sigLoadingFinished = Signal()
    sigLoadingNewChunk = Signal(object)
    resetInnerPbar = Signal(int)
    progress_tqdm = Signal(int)
    signal_close_tqdm = Signal()
    create_tqdm = Signal(int)
    innerProgressBar = Signal(int)
    sigPermissionError = Signal(str, object)
    sigSelectSegmFiles = Signal(object, object)
    sigSelectAcdcOutputFiles = Signal(object, object, str, bool, bool)
    sigSelectSpotmaxRun = Signal(object, object, object, str, bool, bool)
    sigSetMeasurements = Signal(object)
    sigInitAddMetrics = Signal(object, object)
    sigUpdatePbarDesc = Signal(str)
    sigComputeVolume = Signal(int, object)
    sigAskStopFrame = Signal(object)
    sigWarnMismatchSegmDataShape = Signal(object)
    sigErrorsReport = Signal(dict, dict, dict)
    sigMissingAcdcAnnot = Signal(dict)
    sigRecovery = Signal(object)
    sigInitInnerPbar = Signal(int)
    sigUpdateInnerPbar = Signal(int)
    sigSelectFile = Signal(str, str, str)
    sigAskCopyCca = Signal(str)
    sigSelectFilesWithText = Signal(str, object, str, object)
    sigAskRunNow = Signal(object)
    sigSelectVideoFile = Signal(object, object, bool)

class AutoPilotWorker(QObject):
    finished = Signal()
    critical = Signal(object)
    progress = Signal(str, object)
    sigStarted = Signal()
    sigStopTimer = Signal()

    def __init__(self, guiWin):
        QObject.__init__(self)
        self.logger = workerLogger(self.progress)
        self.guiWin = guiWin
        self.app = guiWin.app
        # self.timer = timer
    
    def timerCallback(self):
        pass
    
    def stop(self):
        self.sigStopTimer.emit()
        self.finished.emit()        
    
    def run(self):
        self.sigStarted.emit()

class FindNextNewIdWorker(QObject):
    def __init__(self, posData, guiWin):
        QObject.__init__(self)
        self.signals = signals()
        self.logger = workerLogger(self.signals.progress)
        self.posData = posData
        self.guiWin = guiWin
    
    @worker_exception_handler
    def run(self):
        prev_IDs = None
        next_frame_i = -1
        for frame_i, data_dict in enumerate(self.posData.allData_li):
            lab = data_dict['labels']
            rp = data_dict['regionprops']
            IDs = data_dict['regionprops'].IDs
            if lab is None:
                lab = self.posData.segm_data[frame_i]
                rp = skimage.measure.regionprops(lab)
                IDs = [obj.label for obj in rp]
            
            if prev_IDs is None:
                prev_IDs = IDs
                continue
            
            newIDs = [ID for ID in IDs if ID not in prev_IDs]
            if newIDs:
                next_frame_i = frame_i
                break            
            prev_IDs = IDs
            
        self.signals.finished.emit(next_frame_i)

class SegForLostIDsWorker(QObject):
    sigAskInit = Signal()
    sigShowImageDebug = Signal(object)
    sigStoreData = Signal(bool)
    sigUpdateRP = Signal(bool, bool)
    sigGetSegForLostIDsInputImg = Signal(str)
    sigSegForLostIDsWorkerAskInstallGPU = Signal(str, bool)
    sigInitModel = Signal(int, str, object)
    sigTrackManuallyAddedObject = Signal(object, object, bool, bool)

    def __init__(self, guiWin, mutex, waitCond, debug=False):
        QObject.__init__(self)
        self.signals = signals()
        self.logger = workerLogger(self.signals.progress)
        self.guiWin = guiWin
        self.mutex = mutex
        self.waitCond = waitCond
        self._debug = debug
        self.inputImgForSegForLostIDs = None
        self.initModelResult = None
        self.initModelError = None
        self.assignments = {}
        self._acks = defaultdict(int)

    def _emit_and_wait(self, ack_key, signal, *args):
        """Emit a signal and wait until the GUI slot acknowledges it.

        This prevents missed wake-ups when wakeAll() happens before wait().
        """
        self.mutex.lock()
        prev_ack = self._acks[ack_key]
        try:
            signal.emit(*args)
            while self._acks[ack_key] == prev_ack:
                self.waitCond.wait(self.mutex)
        finally:
            self.mutex.unlock()

    def ack(self, ack_key):
        self._acks[ack_key] += 1

    def emitSigAskInit(self):
        self._emit_and_wait('ask_init', self.sigAskInit)
    
    def emitSigStoreData(self, autosave):
        self._emit_and_wait('store_data', self.sigStoreData, autosave)
    
    def emitSigUpdateRP(self, wl_update, wl_track_og_curr):
        self._emit_and_wait(
            'update_rp', self.sigUpdateRP, wl_update, wl_track_og_curr
        )
        
    def emitSigInitModel(self, model_idx, base_model_name, init_kwargs):
        """Ask the GUI thread for an initialized model.

        Models may run in an isolated environment, whose startup can show
        dialogs and run a Qt event loop, so it must happen on the GUI thread.
        Returns ``(model, error)``.
        """
        self.initModelResult = None
        self.initModelError = None
        self._emit_and_wait(
            'init_model',
            self.sigInitModel,
            model_idx,
            base_model_name,
            init_kwargs,
        )
        model, error = self.initModelResult, self.initModelError
        self.initModelResult = None
        self.initModelError = None
        return model, error

    def emitGetSegForLostIDsInputImg(self, image_channel_name):
        self._emit_and_wait( # emit and waiting is handled here
            'get_input_img', self.sigGetSegForLostIDsInputImg, image_channel_name
        )
        img = self.inputImgForSegForLostIDs
        self.inputImgForSegForLostIDs = None
        return img
        
    def emitSigAskInstallGPU(self, base_model_name, use_gpu):
        self._emit_and_wait(
            'ask_install_gpu',
            self.sigSegForLostIDsWorkerAskInstallGPU,
            base_model_name,
            use_gpu,
        )
    
    def emitTrackManuallyAddedObject(self, IDs, isLost, wl_update, wl_track_og_curr):
        self.assignments = {}
        self._emit_and_wait(
            'track_manually_added',
            self.sigTrackManuallyAddedObject,
            IDs,
            isLost,
            wl_update,
            wl_track_og_curr,
        )
        return self.assignments
              
    def pause(self):
        self.mutex.lock()
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()
        
    def emitSigImageDebug(self, display_info):
        self._emit_and_wait('image_debug', self.sigShowImageDebug, display_info)
    
    @worker_exception_handler
    def run(self):
        from . import regionprops
        
        posData = self.guiWin.data[self.guiWin.pos_i]
        frame_i = posData.frame_i

        if not self.guiWin.SegForLostIDsSettings:
            self.emitSigAskInit()
        
        if not self.guiWin.SegForLostIDsSettings:
            self.signals.finished.emit(self)
            return

        self.logger.info('Segmentation for lost IDs started.')

        model_settings = self.guiWin.SegForLostIDsSettings['models_settings']

        n_models = len(model_settings)
        total_steps = 2 * n_models
        self.signals.initProgressBar.emit(total_steps)
        
        assigned_IDs = []
        original_lab = posData.lab.copy()
        IDs_bboxs_list = []
        bboxs_list = []
        new_labs = []
        newly_assigned_IDs_list = []
        
        prev_lab = self.guiWin.get_2Dlab(posData.allData_li[frame_i-1]['labels'])
        prev_IDs = posData.allData_li[frame_i-1]['regionprops'].IDs_set
        
        # iteratively go through models, keeping found labs and only feeding remaining lost IDs to the next model
        for model_idx, model_settings_i in enumerate(model_settings):
            base_model_name = model_settings_i['base_model_name']
            # self.logger.info(
            #     f'[SegForLostIDs] Model {model_idx+1}/{n_models}: {base_model_name}'
            # )
            init_kwargs_new = dict(model_settings_i['init_kwargs_new'])
            effective_init_kwargs = dict(init_kwargs_new)
            image_channel_name = init_kwargs_new.pop(
                'image_channel_name', 'Displayed image'
            )
            args_new = model_settings_i['args_new']
            init_kwargs = model_settings_i.get('init_kwargs', {})
            effective_init_kwargs.update(init_kwargs)
            model_kwargs = model_settings_i.get('model_kwargs', {})
            preproc_recipe = model_settings_i.get('preproc_recipe', None)
            applyPostProcessing = model_settings_i.get('applyPostProcessing', False)
            standardPostProcessKwargs = model_settings_i.get('standardPostProcessKwargs', {})
            customPostProcessFeatures = model_settings_i.get('customPostProcessFeatures', None)
            customPostProcessGroupedFeatures = model_settings_i.get('customPostProcessGroupedFeatures', None)

            # Fall back to reading from the live win object when available
            win = model_settings_i.get('win')
            if win is not None:
                init_kwargs = win.init_kwargs
                effective_init_kwargs.update(init_kwargs)
                model_kwargs = win.model_kwargs
                preproc_recipe = win.preproc_recipe
                applyPostProcessing = win.applyPostProcessing
                standardPostProcessKwargs = win.standardPostProcessKwargs
                customPostProcessFeatures = win.customPostProcessFeatures
                customPostProcessGroupedFeatures = win.customPostProcessGroupedFeatures

            use_gpu = myutils.check_gpu_requested_segm_model(effective_init_kwargs)
            use_gpu = use_gpu or effective_init_kwargs.get('device_type', 'cpu').lower() != 'cpu'

            # self.logger.info('[SegForLostIDs] Checking GPU availability...')
            self.emitSigAskInstallGPU(base_model_name, use_gpu)

            if not self.gpu_go:
                self.signals.finished.emit(self)
                return

            if not self.dont_force_cpu:
                changed_smth = False
                if 'device' in effective_init_kwargs:
                    effective_init_kwargs = dict(effective_init_kwargs, device=None)
                    changed_smth = True
                if 'use_gpu' in effective_init_kwargs:
                    effective_init_kwargs = dict(effective_init_kwargs, use_gpu=False)
                    changed_smth = True
                if 'gpu' in effective_init_kwargs:
                    effective_init_kwargs = dict(effective_init_kwargs, gpu=False)
                    changed_smth = True
                if 'device_type' in effective_init_kwargs:
                    effective_init_kwargs = dict(effective_init_kwargs, device_type='cpu')
                    changed_smth = True
                if not changed_smth:
                    self.logger.warning(
                        f'Could not force {base_model_name} model to use CPU. '
                        'Please check the model settings.'
                    )

            effective_init_kwargs.pop('image_channel_name', None)
            model, init_error = self.emitSigInitModel(
                model_idx, base_model_name, effective_init_kwargs
            )
            if init_error is not None:
                self.logger.warning(
                    f'Could not initialize {base_model_name} model.'
                )
                self.signals.critical.emit((self, init_error))
                self.signals.finished.emit(self)
                return
            if model is None:
                self.logger.info('Segmentation model was not initialized correctly!')
                self.signals.critical.emit(
                    (self, 'Segmentation model was not initialized correctly!')
                )
                self.signals.finished.emit(self)
                return
            if self._debug:
                try:
                    model.setupLogger(self.guiWin.logger)
                except Exception:
                    pass

            # self.logger.info('[SegForLostIDs] Fetching input image...')
            curr_img = self.emitGetSegForLostIDsInputImg(image_channel_name)
            # self.logger.info('[SegForLostIDs] Input image ready.')
            if curr_img is None:
                self.signals.critical.emit(
                    (self, 'Could not get input image for SegForLostIDsWorker')
                )
                self.signals.finished.emit(self)
                return

            tracked_lost_IDs = self.guiWin.getTrackedLostIDs()
            new_unique_ID = self.guiWin.setBrushID(useCurrentLab=True, return_val=True)

            missing_IDs = prev_IDs - posData.rp.IDs_set - set(tracked_lost_IDs)

            assigned_IDs_prev = assigned_IDs.copy()
            
            # self.sigShowImageDebug.emit({
            # 'title': f'posData.lab  ({model_idx}) right before running single_cell_seg',
            # 'images': [posData.lab.copy()],
            # 'img_titles': [f'posData.lab ({model_idx}) right before running single_cell_seg']
            #     })
            
            # self.logger.info('[SegForLostIDs] Running single-cell segmentation...')
            
            out = segm_utils.single_cell_seg(
                model, prev_lab, posData.lab, curr_img,
                missing_IDs, new_unique_ID,
                posData,
                distance_filler_growth=args_new['distance_filler_growth'],
                overlap_threshold=args_new['overlap_threshold'],
                padding=args_new['padding'],
                fill_other_cells_with_background=args_new['fill_other_cells_with_background'],
                model_kwargs=model_kwargs,
                preproc_recipe=preproc_recipe,
                applyPostProcessing=applyPostProcessing,
                standardPostProcessKwargs=standardPostProcessKwargs,
                customPostProcessFeatures=customPostProcessFeatures,
                customPostProcessGroupedFeatures=customPostProcessGroupedFeatures,
                debug=self._debug,
                sigShowImageFunc = self.emitSigImageDebug
            )
            if self._debug:
                new_lab, assigned_IDs, IDs_bboxs, bboxs, imgs_to_show = out
            else:
                new_lab, assigned_IDs, IDs_bboxs, bboxs = out
            # self.logger.info('[SegForLostIDs] single-cell segmentation done.')

            bboxs_list.append(bboxs)
            posData.lab = new_lab
            self.emitSigUpdateRP(wl_update=True, wl_track_og_curr=False)
            newly_assigned_IDs = set(assigned_IDs) - set(assigned_IDs_prev)
            assignments = self.emitTrackManuallyAddedObject(
                newly_assigned_IDs, True, True, False
            )
            if assignments is None:
                assignments = {} 

            # update assigned_IDs based on assignments made during tracking
            for i, ID in enumerate(assigned_IDs):
                if ID in assignments:
                    assigned_IDs[i] = assignments[ID]


            IDs_bboxs_list.append(IDs_bboxs)
            newly_assigned_IDs = set(assigned_IDs) - set(assigned_IDs_prev)
            newly_assigned_IDs_list.append(newly_assigned_IDs)

            new_labs.append(posData.lab.copy())
            self.signals.progressBar.emit(1)
            if self._debug:
                print(f'Model {model_idx+1}: Assigned IDs: {assigned_IDs}, assignments: {assignments}, newly assigned IDs: {newly_assigned_IDs}')
            
        global_areas = [obj.area for obj in posData.allData_li[frame_i-1]['regionprops']]
        global_area_mean = np.mean(global_areas)
        
        for i, (IDs_bboxs, bboxs) in enumerate(zip(IDs_bboxs_list, bboxs_list)):
            args_new = model_settings[i]['args_new']
            model_lab = new_labs[i]
            current_model_new_IDs = newly_assigned_IDs_list[i]

            if not current_model_new_IDs:
                self.signals.progressBar.emit(1)
                continue
            
            for j, (IDs_prev_bbox, bbox) in enumerate(zip(IDs_bboxs, bboxs)):
                box_x_min, box_x_max, box_y_min, box_y_max = bbox
    
                
                model_bbox_lab = model_lab[box_x_min:box_x_max, box_y_min:box_y_max]
                model_bbox_lab_cleared = skimage.segmentation.clear_border(model_bbox_lab, buffer_size=1)
                model_lab_rp = regionprops.acdcRegionprops(model_bbox_lab_cleared, precache_centroids=False)

                original_bbox_lab = original_lab[box_x_min:box_x_max, box_y_min:box_y_max]
                area_mean = global_area_mean
                
                skip_size_filter = area_mean is None
                if not skip_size_filter:
                    min_area = (1 - args_new['size_perc_diff']) * area_mean
                    max_area = (1 + args_new['size_perc_diff']) * area_mean

                filtered_IDs = []
                if self._debug:
                    filtered_not_found_curr_model = []
                    filtered_size = []
                    filtered_not_tracked = []

                for obj in model_lab_rp:
                    if obj.label not in current_model_new_IDs: # make sure its an ID actually found by model and not prev model
                        if self._debug:
                            filtered_not_found_curr_model.append(obj.label)
                        continue
                    if not skip_size_filter and not (obj.area > min_area and obj.area < max_area):
                        if self._debug:
                            filtered_size.append(obj.label)
                        continue
                    if args_new['allow_only_tracked_cells'] and obj.label not in prev_IDs:
                        if self._debug:
                            filtered_not_tracked.append(obj.label)
                        continue

                    filtered_IDs.append(obj.label)

                if self._debug:
                    print(f'Filtered IDs for model {i+1}, bbox {j+1}: {filtered_IDs}')
                    print(f'current_model_new_IDs: {current_model_new_IDs}')
                    print(f'Filtered not found in current model: {filtered_not_found_curr_model}')
                    print(f'Filtered by size: {filtered_size}')
                    print(f'Filtered not tracked: {filtered_not_tracked}')
                    
                if filtered_IDs:
                    mask = np.isin(model_bbox_lab, filtered_IDs)
                    # make sure to not overwrite any existing IDs in the original lab
                    mask = np.logical_and(mask, original_bbox_lab == 0)
                    original_bbox_lab[mask] = model_bbox_lab[mask]

            self.signals.progressBar.emit(1)

        posData.lab = original_lab
        
        self.emitSigUpdateRP(wl_update=True, wl_track_og_curr=False)
        self.emitSigStoreData(autosave=True)

        self.logger.info('Segmentation for lost IDs done.')

        self.signals.finished.emit(self)

class AlignDataWorker(QObject):
    sigWarnTifAligned = Signal(object, object, object)
    sigAskAlignSegmData = Signal()
        
    def __init__(self, posData, dataPrepWin, mutex, waitCond):
        QObject.__init__(self)
        self.signals = signals()
        self.logger = workerLogger(self.signals.progress)
        self.posData = posData
        self.dataPrepWin = dataPrepWin
        self.mutex = mutex
        self.waitCond = waitCond
        self.doNotAlignSegmData = False
        self.doAbort = False
    
    def set_attr(self, align, user_ch_name):
        self.align = align
        self.user_ch_name = user_ch_name
    
    def pause(self):
        self.mutex.lock()
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()
    
    def restart(self):
        self.waitCond.wakeAll()
    
    def emitWarnTifAligned(self, numFramesWith0s, tif, posData):
        self.sigWarnTifAligned.emit(numFramesWith0s, tif, posData)
        self.pause()
    
    def emitSigAskAlignSegmData(self):
        self.sigAskAlignSegmData.emit()
        self.pause()
    
    def _align_data(self):
        _zip = zip(self.posData.tif_paths, self.posData.npz_paths)
        aligned = False
        self.posData.all_npz_paths = [
            tif.replace('.tif', '_aligned.npz') for tif in self.posData.tif_paths
        ]
        for i, (tif, npz) in enumerate(_zip):
            doAlign = npz is None or self.posData.loaded_shifts is None

            filename_tif = os.path.basename(tif)
            user_ch_filename = f'{self.posData.basename}{self.user_ch_name}.tif'

            if not doAlign:
                _npz = f'{os.path.splitext(tif)[0]}_aligned.npz'
                if os.path.exists(_npz):
                    self.posData.all_npz_paths[i] = _npz
                continue
            
            if filename_tif != user_ch_filename:
                continue
            
            if not self.align:
                continue

            # Align based on user_ch_name
            aligned = True
            self.logger.log(f'Aligning: {tif}')

            tif_data = load.imread(tif)
            numFramesWith0s = self.dataPrepWin.detectTifAlignment(
                tif_data, self.posData
            )
            if self.align:
                self.emitWarnTifAligned(
                    numFramesWith0s, tif, self.posData
                )
                if self.doAbort:
                    return

            # Alignment routine
            if self.posData.SizeZ>1:
                align_func = core.align_frames_3D
                df = self.posData.segmInfo_df.loc[self.posData.filename]
                zz = df['z_slice_used_dataPrep'].to_list()
                if not self.posData.filename.endswith('aligned') and self.align:
                    # Add aligned channel to segmInfo
                    df_aligned = self.posData.segmInfo_df.rename(
                        index={self.posData.filename: f'{self.posData.filename}_aligned'}
                    )
                    self.posData.segmInfo_df = pd.concat(
                        [self.posData.segmInfo_df, df_aligned]
                    )
                    self.posData.segmInfo_df.to_csv(self.posData.segmInfo_df_csv_path)
            else:
                align_func = core.align_frames_2D
                zz = None
            
            if self.align:
                self.signals.initProgressBar.emit(len(tif_data))
                aligned_frames, shifts = align_func(
                    tif_data, slices=zz, user_shifts=self.posData.loaded_shifts,
                    sigPyqt=self.signals.progressBar
                )
                self.posData.loaded_shifts = shifts
            else:
                aligned_frames = tif_data
                
            if self.align:
                self.signals.initProgressBar.emit(0)
                _npz = f'{os.path.splitext(tif)[0]}_aligned.npz'
                self.logger.log(f'Storing temporary file: {_npz}')
                temp_npz = self.dataPrepWin.getTempfilePath(_npz)
                io.savez_compressed(temp_npz, aligned_frames)
                self.dataPrepWin.storeTempFileMove(temp_npz, _npz)
                np.save(
                    self.posData.align_shifts_path, self.posData.loaded_shifts
                )
                self.posData.all_npz_paths[i] = _npz

                self.logger.log(f'Storing temporary file: {tif}')
                temp_tif = self.dataPrepWin.getTempfilePath(tif)
                myutils.to_tiff(temp_tif, aligned_frames)
                self.dataPrepWin.storeTempFileMove(temp_tif, tif)
                self.posData.img_data = load.imread(temp_tif)

        _zip = zip(self.posData.tif_paths, self.posData.npz_paths)
        for i, (tif, npz) in enumerate(_zip):
            doAlign = npz is None or aligned

            if not doAlign:
                continue
            
            if tif.endswith(f'{self.user_ch_name}.tif'):
                continue
            
            if not self.align:
                continue

            # Align the other channels
            if self.posData.loaded_shifts is None:
                break

            if self.align:
                self.logger.log(f'Aligning: {tif}')
                tif_data = load.imread(tif)

            # Alignment routine
            if self.posData.SizeZ>1:
                align_func = core.align_frames_3D
                df = self.posData.segmInfo_df.loc[self.posData.filename]
                zz = df['z_slice_used_dataPrep'].to_list()
            else:
                align_func = core.align_frames_2D
                zz = None
            if self.align:
                self.signals.initProgressBar.emit(len(tif_data))
                aligned_frames, shifts = align_func(
                    tif_data, slices=zz, user_shifts=self.posData.loaded_shifts,
                    sigPyqt=self.signals.progressBar
                )
            else:
                aligned_frames = tif_data
            
            _npz = f'{os.path.splitext(tif)[0]}_aligned.npz'
            
            if self.align:
                self.signals.initProgressBar.emit(0)
                self.logger.log(f'Saving: {_npz}')
                temp_npz = self.dataPrepWin.getTempfilePath(_npz)
                io.savez_compressed(temp_npz, aligned_frames)
                self.dataPrepWin.storeTempFileMove(temp_npz, _npz)
                self.posData.all_npz_paths[i] = _npz

                self.logger.log(f'Saving: {tif}')
                temp_tif = self.dataPrepWin.getTempfilePath(tif)
                myutils.to_tiff(temp_tif, aligned_frames)
                self.dataPrepWin.storeTempFileMove(temp_tif, tif)

        if not aligned:
            return
        
        if not self.posData.segmFound:
            return
        
        # Align segmentation data accordingly
        self.segmAligned = False
        if self.posData.loaded_shifts is None or not self.align:
            return
        
        self.emitSigAskAlignSegmData()
        if self.doNotAlignSegmData:
            return
        
        self.dataPrepWin.segmAligned = True
        self.logger.log(f'Aligning: {self.posData.segm_npz_path}')
        self.posData.segm_data, shifts = core.align_frames_2D(
            self.posData.segm_data, slices=None,
            user_shifts=self.posData.loaded_shifts
        )
        self.logger.log(f'Saving: {self.posData.segm_npz_path}')
        temp_npz = self.dataPrepWin.getTempfilePath(self.posData.segm_npz_path)
        io.savez_compressed(temp_npz, self.posData.segm_data)
        self.dataPrepWin.storeTempFileMove(temp_npz, self.posData.segm_npz_path)

    @worker_exception_handler
    def run(self):     
        self._align_data()     
        self.signals.finished.emit(self)

class LabelRoiWorker(QObject):
    finished = Signal()
    critical = Signal(object)
    progress = Signal(str, object)
    sigProgressBar = Signal(int)
    sigLabellingDone = Signal(object, bool)

    def __init__(self, Gui):
        QObject.__init__(self)
        self.logger = workerLogger(self.progress)
        self.Gui = Gui
        self.mutex = Gui.labelRoiMutex
        self.waitCond = Gui.labelRoiWaitCond
        self.exit = False
        self.started = False
    
    def pause(self):
        self.logger.log('Draw box around object to start magic labeller.')
        self.mutex.lock()
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()
    
    def start(self, roiImg, posData, roiSecondChannel=None, isTimelapse=False):
        self.posData = posData
        self.isTimelapse = isTimelapse
        self.imageData = roiImg
        self.roiSecondChannel = roiSecondChannel
        self.restart()
    
    def restart(self, log=True):
        if log:
            self.logger.log('Magic labeller started...')
        self.started = True
        self.waitCond.wakeAll()
    
    def _stop(self):
        self.logger.log('Magic labeller backend process done. Closing it...')
        self.exit = True
        self.waitCond.wakeAll()
    
    def _segment_image(self, img, secondChannelImg):
        if secondChannelImg is not None:
            img = self.Gui.labelRoiModel.second_ch_img_to_stack(
                img, secondChannelImg
            )
        
        lab = core.segm_model_segment(
            self.Gui.labelRoiModel, img, self.Gui.model_kwargs, 
            preproc_recipe=self.Gui.preproc_recipe, 
            posData=self.posData
        )
        if self.Gui.applyPostProcessing:
            lab = core.post_process_segm(
                lab, **self.Gui.standardPostProcessKwargs
            )
            if self.Gui.customPostProcessFeatures:
                lab = features.custom_post_process_segm(
                    self.posData, self.Gui.customPostProcessGroupedFeatures, 
                    lab, img, self.posData.frame_i, self.posData.filename, 
                    self.posData.user_ch_name, 
                    self.Gui.customPostProcessFeatures
                )
        return lab
    
    @worker_exception_handler
    def run(self):
        while not self.exit:
            if self.exit:
                break
            elif self.started:
                self.logger.log('Magic labeller is doing its magic...')
                if self.isTimelapse:
                    segmData = np.zeros(self.imageData.shape, dtype=np.uint32)
                    for frame_i, img in enumerate(self.imageData):
                        if self.roiSecondChannel is not None:
                            secondChannelImg = self.roiSecondChannel[frame_i]
                        else:
                            secondChannelImg = None
                        lab = self._segment_image(img, secondChannelImg)
                        segmData[frame_i] = lab
                        self.sigProgressBar.emit(1)
                else:
                    img = self.imageData
                    secondChannelImg = self.roiSecondChannel
                    segmData = self._segment_image(img, secondChannelImg)
                
                self.sigLabellingDone.emit(segmData, self.isTimelapse)
                self.started = False
            self.pause()
        self.finished.emit()

class StoreGuiStateWorker(QObject):
    finished = Signal(object)
    sigDone = Signal()
    progress = Signal(str, object)

    def __init__(self, mutex, waitCond):
        QObject.__init__(self)
        self.mutex = mutex
        self.waitCond = waitCond
        self.exit = False
        self.isFinished = False
        self.q = queue.Queue()
        self.logger = workerLogger(self.progress)
    
    def pause(self):
        self.mutex.lock()
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()
    
    def enqueue(self, posData, img1):
        self.q.put((posData, img1))
        self.waitCond.wakeAll()
    
    def _stop(self):
        self.exit = True
        self.waitCond.wakeAll()
    
    def run(self):
        while True:
            if self.exit:
                self.logger.log('Closing store state worker...')
                break
            elif not self.q.empty():
                posData, img1 = self.q.get()
                # self.logger.log('Storing state...')
                if posData.cca_df is not None:
                    cca_df = posData.cca_df.copy()
                else:
                    cca_df = None

                state = {
                    'image': img1.copy(),
                    'labels': posData.storedLab.copy(),
                    'editID_info': posData.editID_info.copy(),
                    'binnedIDs': posData.binnedIDs.copy(),
                    'ripIDs': posData.ripIDs.copy(),
                    'cca_df': cca_df
                }
                posData.UndoRedoStates[posData.frame_i].insert(0, state)
                if self.q.empty():
                    # self.logger.log('State stored...')
                    self.sigDone.emit()
            else:
                self.pause()
            
        self.isFinished = True
        self.finished.emit(self)

class AutoSaveWorker(QObject):
    finished = Signal(object)
    sigDone = Signal()
    critical = Signal(object)
    progress = Signal(str, object)
    sigStartTimer = Signal(object, object)
    sigStopTimer = Signal()
    sigAutoSaveCannotProceed = Signal()

    def __init__(self, mutex, waitCond, savedSegmData):
        QObject.__init__(self)
        self.savedSegmData = savedSegmData
        self.logger = workerLogger(self.progress)
        self.mutex = mutex
        self.waitCond = waitCond
        self.exit = False
        self.isFinished = False
        self.stopSaving = False
        self.isSaving = False
        self.isPaused = False
        self.dataQ = deque(maxlen=2)
        self.isAutoSaveON = False
        self.isAutoSaveAnnotON = True
        self.debug = False
    
    def pause(self):
        if self.debug:
            self.logger.log('Autosaving is idle.')
        self.mutex.lock()
        self.isPaused = True
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()
        self.isPaused = False
    
    def enqueue(self, posData):
        # First stop previously saving data
        if self.isSaving:
            self.stopSaving = True
        self._enqueue(posData)
    
    def _enqueue(self, posData):
        if self.debug:
            self.logger.log('Enqueing posData autosave...')
        self.dataQ.append(posData)
        if len(self.dataQ) == 1:
            # Wake up worker upon inserting first element
            self.stopSaving = False
            self.waitCond.wakeAll()
    
    def _stop(self):
        self.exit = True
        self.waitCond.wakeAll()
    
    def stop(self):
        self.stopSaving = True
        while not len(self.dataQ) == 0:
            data = self.dataQ.pop()
            del data
        self._stop()
    
    def cancelSaving(self):
        ...
    
    @worker_exception_handler
    def run(self):
        while True:
            if self.exit:
                self.logger.log('Closing autosaving worker...')
                break
            elif not len(self.dataQ) == 0:
                if self.debug:
                    self.logger.log('Autosaving...')
                data = self.dataQ.pop()
                self.isSaving = True
                try:
                    self.saveData(data)
                except Exception as e:
                    error = traceback.format_exc()
                    print('*'*40)
                    self.logger.log(error)
                    print('='*40)
                self.isSaving = False
                
                if len(self.dataQ) == 0:
                    self.sigDone.emit()
            else:
                self.pause()
        self.isFinished = True
        self.finished.emit(self)
        if self.debug:
            self.logger.log('Autosave finished signal emitted')
    
    def getLastTrackedFrame(self, posData):
        last_tracked_i = 0
        for frame_i, data_dict in enumerate(posData.allData_li):
            lab = data_dict['labels']
            if lab is None:
                frame_i -= 1
                break
        if frame_i > 0:
            return frame_i
        else:
            return last_tracked_i
    
    def saveData(self, posData):
        if self.debug:
            self.logger.log('Started autosaving...')
        
        if not self.isAutoSaveON and not self.isAutoSaveAnnotON:
            return
        
        try:
            posData.setTempPaths()
        except Exception as e:
            self.logger.log(
                '[WARNING]: Cell-ACDC cannot create the recovery folder for '
                'the autosaving process. Autosaving will be turned off.'
            )
            self.sigAutoSaveCannotProceed.emit()
            return
        segm_npz_path = posData.segm_npz_temp_path

        end_i = self.getLastTrackedFrame(posData)
        
        saved_segm_data = None
        if self.isAutoSaveON:
            if end_i < len(posData.segm_data):
                saved_segm_data = posData.segm_data
            else:
                frame_shape = posData.segm_data.shape[1:]
                segm_shape = (end_i+1, *frame_shape)
                saved_segm_data = np.zeros(segm_shape, dtype=np.uint32)
        
        keys = []
        acdc_df_li = []
        
        for frame_i, data_dict in enumerate(posData.allData_li[:end_i+1]):
            if self.stopSaving:
                break
            
            # Build saved_segm_data
            lab = data_dict['labels']
            if lab is None:
                break
            
            if self.isAutoSaveON and saved_segm_data is not None:
                if posData.SizeT > 1:
                    saved_segm_data[frame_i] = lab
                else:
                    saved_segm_data = lab

            isAutoSaveAnnotON = self.isAutoSaveAnnotON # make sure that it doesn't change during execution
            if isAutoSaveAnnotON:
                acdc_df = data_dict['acdc_df']
                
                if acdc_df is None:
                    continue

            if not np.any(lab):
                continue
            
            if isAutoSaveAnnotON:
                acdc_df = load.pd_bool_and_float_to_int_to_str(
                    acdc_df, inplace=False, colsToCastInt=[]
                )
                
                acdc_df_li.append(acdc_df)
                key = (frame_i, posData.TimeIncrement*frame_i)
                keys.append(key)

            if self.stopSaving:
                break
        
        if not self.stopSaving:            
            if self.isAutoSaveON:
                segm_data = np.squeeze(saved_segm_data)
                self._saveSegm(segm_npz_path, segm_data)
            
            if acdc_df_li:
                all_frames_acdc_df = pd.concat(
                    acdc_df_li, keys=keys,
                    names=['frame_i', 'time_seconds', 'Cell_ID']
                )
                self._save_acdc_df(all_frames_acdc_df, posData)

        if self.debug:
            self.logger.log(f'Autosaving done.')
            self.logger.log(f'Stopped autosaving {self.stopSaving}.')

        self.stopSaving = False
    
    def _saveSegm(self, recovery_path, data):
        try:
            equalToSavedSegm = np.all(self.savedSegmData == data)
        except Exception as err:
            return
        
        if equalToSavedSegm:
            return
        else:
            io.savez_compressed(recovery_path, np.squeeze(data))
    
    def _save_acdc_df(self, recovery_acdc_df: pd.DataFrame, posData):
        recovery_folderpath = posData.recoveryFolderpath()
        if not os.path.exists(posData.acdc_output_csv_path):
            load.store_unsaved_acdc_df(recovery_folderpath, recovery_acdc_df)
            return

        saved_acdc_df_path = posData.acdc_output_csv_path
        saved_acdc_df = (
            pd.read_csv(saved_acdc_df_path, dtype=load.acdc_df_str_cols)
            .set_index(['frame_i', 'Cell_ID'])
        )
        
        recovery_acdc_df = (
            recovery_acdc_df.reset_index(allow_duplicates=True)
            .set_index(['frame_i', 'Cell_ID'])
        )
        recovery_acdc_df = recovery_acdc_df.loc[
            :, ~recovery_acdc_df.columns.duplicated()
        ]
        try:
            # Try to insert into the recovery_acdc_df any column that was saved
            # but is not in the recovered df (e.g., metrics). Not annotation
            # columns: they are missing because the annotations were removed
            # (e.g. after a segmentation edit from the first frame)
            df_left = recovery_acdc_df
            existing_cols = df_left.columns.intersection(saved_acdc_df.columns)
            annot_cols = [
                col for col in saved_acdc_df.columns
                if col in cca_df_colnames or col in lineage_tree_cols
                or str(col).startswith('sister_ID_tree')
            ]
            df_right = saved_acdc_df.drop(
                columns=existing_cols.union(annot_cols)
            )
            recovery_acdc_df = df_left.join(df_right, how='left')
        except Exception as error:
            self.logger.log(f'[WARNING]: {error}')
        
        # Check if last saved acdc_df is equal
        last_unsaved_csv_path = load.get_last_stored_unsaved_acdc_df_filepath(
            recovery_folderpath
        )
        if last_unsaved_csv_path is None:
            reference_acdc_df = saved_acdc_df
        else:
            try:
                reference_acdc_df = (
                    pd.read_csv(last_unsaved_csv_path, dtype=load.acdc_df_str_cols)
                    .set_index(['frame_i', 'Cell_ID'])
                )
            except Exception as e:
                self.logger.log(f'[WARNING]: {e}')
                reference_acdc_df = saved_acdc_df
        
        if myutils.are_acdc_dfs_equal(recovery_acdc_df, reference_acdc_df):
            return
        
        load.store_unsaved_acdc_df(recovery_folderpath, recovery_acdc_df)

class segmWorker(QObject):
    finished = Signal(np.ndarray, float)
    debug = Signal(object)
    critical = Signal(object)

    def __init__(
            self, mainWin, 
            secondChannelData=None, 
            mutex: QWaitCondition=None, 
            waitCond: QMutex=None
        ):
        QObject.__init__(self)
        self.mainWin = mainWin
        self.logger = self.mainWin.logger
        self.z_range = None
        self.secondChannelData = secondChannelData
        self.mutex = mutex
        self.waitCond = waitCond

    def emitDebug(self, to_debug):
        if self.mutex is None:
            return
        
        self.mutex.lock()
        self.debug.emit(to_debug)
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()
    
    @worker_exception_handler
    def run(self):
        t0 = time.perf_counter()
        if self.mainWin.segment3D:
            img = self.mainWin.getDisplayedZstack()
            if self.z_range is not None:
                startZ, stopZ = self.z_range
                img = img[startZ:stopZ+1]
        else:
            img = self.mainWin.getDisplayedImg1()
        
        posData = self.mainWin.data[self.mainWin.pos_i]
        lab = np.zeros_like(posData.segm_data[0])
        
        # self.emitDebug((img, self.secondChannelData))
        
        if self.secondChannelData is not None:
            img = self.mainWin.model.second_ch_img_to_stack(
                img, self.secondChannelData
            )

        start_z_slice = 0
        if self.z_range is not None:
            start_z_slice, _ = self.z_range
        elif not self.mainWin.segment3D and posData.isSegm3D:
            idx = (posData.filename, posData.frame_i)
            start_z_slice = posData.segmInfo_df.at[idx, 'z_slice_used_gui']
        
        _lab = core.segm_model_segment(
            self.mainWin.model, img, 
            self.mainWin.model_kwargs, 
            frame_i=posData.frame_i, 
            posData=posData, 
            start_z_slice=start_z_slice
        )
        posData.saveSamEmbeddings(logger_func=self.logger.info)

        if self.mainWin.applyPostProcessing:
            _lab = core.post_process_segm(
                _lab, **self.mainWin.standardPostProcessKwargs
            )
            if self.mainWin.customPostProcessFeatures:
                _lab = features.custom_post_process_segm(
                    posData, self.mainWin.customPostProcessGroupedFeatures, 
                    _lab, img, posData.frame_i, posData.filename, 
                    posData.user_ch_name, self.mainWin.customPostProcessFeatures
                )
        
        if self.z_range is not None:
            # 3D segmentation of a z-slices subset
            startZ, stopZ = self.z_range
            lab[startZ:stopZ+1] = _lab
        elif not self.mainWin.segment3D and posData.isSegm3D:
            # 3D segmentation but segmented current z-slice
            idx = (posData.filename, posData.frame_i)
            z = posData.segmInfo_df.at[idx, 'z_slice_used_gui']
            lab[z] = _lab
        else:
            # Either whole z-stack or 2D segmentation
            lab = _lab
        
        t1 = time.perf_counter()
        exec_time = t1-t0
        self.finished.emit(lab, exec_time)

class segmVideoWorker(QObject):
    finished = Signal(float, int, int)
    debug = Signal(object)
    critical = Signal(object)
    progressBar = Signal(int)
    progress = Signal(str, object)

    def __init__(self, posData, paramWin, model, startFrameNum, stopFrameNum):
        QObject.__init__(self)
        self.standardPostProcessKwargs = paramWin.standardPostProcessKwargs
        self.applyPostProcessing = paramWin.applyPostProcessing
        self.customPostProcessFeatures = paramWin.customPostProcessFeatures
        self.customPostProcessGroupedFeatures = (
            paramWin.customPostProcessGroupedFeatures
        )
        self.model_kwargs = paramWin.model_kwargs
        self.preproc_recipe = paramWin.preproc_recipe
        self.secondChannelName = paramWin.secondChannelName
        self.model = model
        self.posData = posData
        self.startFrameNum = startFrameNum
        self.stopFrameNum = stopFrameNum
        self.logger = workerLogger(self.progress)

    def _check_extend_segm_data(self, segm_data, stop_frame_num):
        if stop_frame_num <= len(segm_data):
            return segm_data
        extended_shape = (stop_frame_num, *segm_data.shape[1:])
        extended_segm_data = np.zeros(extended_shape, dtype=segm_data.dtype)
        extended_segm_data[:len(segm_data)] = segm_data
        if len(extended_shape) == 4:
            return extended_segm_data
        if self.posData.SizeZ == 1:
            return extended_segm_data
        else:
            num_added_frames = len(extended_segm_data) - len(segm_data)
            half_z = int(self.posData.SizeZ/2)
            # 2D segm on 3D over time data --> fix segmInfo
            segmInfo_extended = pd.DataFrame({
                'filename': [self.posData.filename]*num_added_frames,
                'frame_i': list(range(len(segm_data), len(extended_segm_data))),
                'z_slice_used_gui': [half_z]*num_added_frames,
                'which_z_proj_gui': ['single z-slice']*num_added_frames
            }).set_index(['filename', 'frame_i'])
            segmInfo_df = pd.concat([self.posData.segmInfo_df, segmInfo_extended])
            self.posData.segmInfo_df = segmInfo_df
            self.posData.segmInfo_df.to_csv(self.posData.segmInfo_df_csv_path)
        return extended_segm_data

    @worker_exception_handler
    def run(self):
        t0 = time.perf_counter()
        self.posData.segm_data = self._check_extend_segm_data(
            self.posData.segm_data, self.stopFrameNum
        )
        img_data = self.posData.img_data[self.startFrameNum-1:self.stopFrameNum]
        is4D = img_data.ndim == 4
        is2D_segm = self.posData.segm_data.ndim == 3
        if is4D and is2D_segm:
            filename = self.posData.filename
            zz = self.posData.segmInfo_df.loc[filename, 'z_slice_used_gui']
        else:
            zz = None
        for i, img in enumerate(img_data):
            frame_i = i+self.startFrameNum-1
            if self.secondChannelData is not None:
                img = self.model.second_ch_img_to_stack(
                    img, self.secondChannelData
                )
            if zz is not None:
                z_slice = zz.loc[frame_i]
                img = img[z_slice]
                
            lab = core.segm_model_segment(
                self.model, img, self.model_kwargs, frame_i=frame_i, 
                preproc_recipe=self.preproc_recipe, 
                posData=self.posData
            )
            self.posData.saveSamEmbeddings(logger_func=self.logger.log)
            if self.applyPostProcessing:
                lab = core.post_process_segm(
                    lab, **self.standardPostProcessKwargs
                )
                if self.customPostProcessFeatures:
                    lab = features.custom_post_process_segm(
                        self.posData, 
                        self.customPostProcessGroupedFeatures, 
                        lab, img, self.posData.frame_i, 
                        self.posData.filename, 
                        self.posData.user_ch_name, 
                        self.customPostProcessFeatures
                    )
            self.posData.segm_data[frame_i] = lab
            self.progressBar.emit(1)
        t1 = time.perf_counter()
        exec_time = t1-t0
        self.finished.emit(exec_time, self.startFrameNum, self.stopFrameNum)

class ComputeMetricsWorker(QObject):
    progressBar = Signal(int, int, float)

    def __init__(self, mainWin):
        QObject.__init__(self)
        self.signals = signals()
        self.abort = False
        self.setup_done = False
        self.logger = workerLogger(self.signals.progress)
        self.mutex = QMutex()
        self.waitCond = QWaitCondition()
        self.mainWin = mainWin
        self.runNowAlreadyAsked = False
        self.doInitKernel = True

    def emitSelectSegmFiles(self, exp_path, pos_foldernames):
        self.mutex.lock()
        self.signals.sigSelectSegmFiles.emit(exp_path, pos_foldernames)
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()
        if self.abort:
            return True
        else:
            return False

    @worker_exception_handler
    def run(self):
        np.seterr(invalid='ignore')
        debugging = False
        expPaths = self.mainWin.expPaths
        tot_exp = len(expPaths)
        self.signals.initProgressBar.emit(0)
        for i, (exp_path, pos_foldernames) in enumerate(expPaths.items()):
            self.standardMetricsErrors = {}
            self.customMetricsErrors = {}
            self.regionPropsErrors = {}
            tot_pos = len(pos_foldernames)
            self.allPosDataInputs = []
            posDatas = []
            self.logger.log('-'*30)
            expFoldername = os.path.basename(exp_path)

            if i == 0:
                abort = self.emitSelectSegmFiles(exp_path, pos_foldernames)
                if abort:
                    self.signals.finished.emit(self)
                    return

            for p, pos in enumerate(pos_foldernames):
                if self.abort:
                    self.signals.finished.emit(self)
                    return

                self.logger.log(
                    f'Processing experiment n. {i+1}/{tot_exp}, '
                    f'{pos} ({p+1}/{tot_pos})'
                )

                pos_path = os.path.join(exp_path, pos)
                images_path = os.path.join(pos_path, 'Images')
                basename, chNames = myutils.getBasenameAndChNames(
                    images_path, useExt=('.tif', '.h5')
                )

                self.signals.sigUpdatePbarDesc.emit(f'Loading {pos_path}...')

                # Use first found channel, it doesn't matter for metrics
                chName = chNames[0]
                file_path = myutils.getChannelFilePath(images_path, chName)

                # Load data
                posData = load.loadData(file_path, chName)
                posData.getBasenameAndChNames(useExt=('.tif', '.h5'))
                posData.buildPaths()

                posData.loadOtherFiles(
                    load_segm_data=False,
                    load_acdc_df=True,
                    load_metadata=True,
                    loadSegmInfo=True,
                    load_customCombineMetrics=True
                )

                posDatas.append(posData)

                self.allPosDataInputs.append({
                    'file_path': file_path,
                    'chName': chName,
                    'chNames': list(posData.chNames),
                    'combineMetricsConfig': posData.combineMetricsConfig,
                    'combineMetricsPath': posData.custom_combine_metrics_path,
                    # Table the kernel will update (the one linked to the
                    # selected segmentation file)
                    'acdcDfColumns': load.get_linked_acdc_df_columns(
                        posData.images_path, posData.basename,
                        self.mainWin.endFilenameSegm
                    ),
                })

            if any([posData.SizeT > 1 for posData in posDatas]):
                self.mutex.lock()
                self.signals.sigAskStopFrame.emit(posDatas)
                self.waitCond.wait(self.mutex)
                self.mutex.unlock()
                if self.abort:
                    self.signals.finished.emit(self)
                    return
                for p, posData in enumerate(posDatas):
                    self.allPosDataInputs[p]['stopFrameNum'] = (
                        posData.stopFrameNum
                    )
            else:
                for p, posData in enumerate(posDatas):
                    self.allPosDataInputs[p]['stopFrameNum'] = 1

            if self.doInitKernel:
                self.kernel = cli.ComputeMeasurementsKernel(
                    self.logger, 
                    self.mainWin.log_path, 
                    False,
                )
            
            # Iterate pos and calculate metrics
            numPos = len(self.allPosDataInputs)
            for p, posDataInputs in enumerate(self.allPosDataInputs):
                self.logger.log('='*40)
                file_path = posDataInputs['file_path']
                chName = posDataInputs['chName']
                stopFrameNum = posDataInputs['stopFrameNum']
                
                self.kernel.run(
                    img_path=file_path, 
                    stop_frame_n=stopFrameNum, 
                    end_filename_segm=self.mainWin.endFilenameSegm,
                    computeMetricsWorker=self,
                    do_init_metrics=p == 0,
                )

                if self.kernel.setup_done:
                    return
                
                if self.abort:
                    self.signals.finished.emit(self)
                    return

            self.logger.log('*'*30)

            self.mutex.lock()
            self.signals.sigErrorsReport.emit(
                self.standardMetricsErrors, 
                self.customMetricsErrors,
                self.regionPropsErrors
            )
            self.waitCond.wait(self.mutex)
            self.mutex.unlock()

        self.signals.finished.emit(self)
    
    def emitSigComputeVolume(self, posData, stop_frame_n):
        # Recreate allData_li attribute of the gui
        posData.allData_li = []
        for frame_i, lab in enumerate(posData.segm_data[:stop_frame_n]):
            data_dict = {
                'labels': lab,
                'regionprops': skimage.measure.regionprops(lab)
            }
            posData.allData_li.append(data_dict)
        self.mutex.lock()
        self.signals.sigComputeVolume.emit(
            stop_frame_n, posData
        )
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()

    def emitSigPermissionErrorAndSave(
            self, posData, traceback_str, all_frames_acdc_df, 
            custom_annot_columns
        ):
        self.mutex.lock()
        self.signals.sigPermissionError.emit(
            traceback_str, posData.acdc_output_csv_path
        )
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()
        load.save_acdc_df_file(
            all_frames_acdc_df, posData.acdc_output_csv_path, 
            custom_annot_columns=custom_annot_columns
        )
    
    def emitSigInitMetricsDialog(self, posData):
        self.mainWin.gui.data = [posData]
        self.mainWin.gui.pos_i = 0
        self.mainWin.gui.isSegm3D = posData.getIsSegm3D()
        self.mutex.lock()
        self.signals.sigInitAddMetrics.emit(
            posData, self.allPosDataInputs
        )
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()
    
    def emitSigAskRunNow(self):
        if self.runNowAlreadyAsked:
            return

        self.mutex.lock()
        self.signals.sigAskRunNow.emit(self)
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()
    
class loadDataWorker(QObject):
    def __init__(self, mainWin, user_ch_file_paths, user_ch_name, firstPosData):
        QObject.__init__(self)
        self.signals = signals()
        self.mainWin = mainWin
        self.user_ch_file_paths = user_ch_file_paths
        self.user_ch_name = user_ch_name
        self.logger = workerLogger(self.signals.progress)
        self.mutex = self.mainWin.loadDataMutex
        self.waitCond = self.mainWin.loadDataWaitCond
        self.firstPosData = firstPosData
        self.abort = False
        self.loadUnsaved = False
        self.recoveryAsked = False
        self.loadSafeOverwriteNpz = False

    def pause(self):
        self.mutex.lock()
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()

    def checkSelectedDataShape(self, posData, numPos):
        skipPos = False
        abort = False
        emitWarning = (
            not posData.segmFound and posData.SizeT > 1
            and not self.mainWin.isNewFile
        )
        if emitWarning:
            self.signals.dataIntegrityWarning.emit(posData.pos_foldername)
            self.pause()
            abort = self.abort
        return skipPos, abort
    
    def warnMismatchSegmDataShape(self, posData):
        self.skipPos = False
        self.mutex.lock()
        self.signals.sigWarnMismatchSegmDataShape.emit(posData)
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()
        return self.skipPos

    @worker_exception_handler
    def run(self):
        data = []
        user_ch_file_paths = self.user_ch_file_paths
        numPos = len(self.user_ch_file_paths)
        user_ch_name = self.user_ch_name
        self.signals.initProgressBar.emit(len(user_ch_file_paths))
        for i, file_path in enumerate(user_ch_file_paths):
            if i == 0:
                posData = self.firstPosData
                segmFound = self.firstPosData.segmFound
                loadSegm = False
            else:
                posData = load.loadData(file_path, user_ch_name)
                loadSegm = True

            self.logger.log(f'Loading {posData.relPath}...')

            posData.loadSizeS = self.mainWin.loadSizeS
            posData.loadSizeT = self.mainWin.loadSizeT
            posData.loadSizeZ = self.mainWin.loadSizeZ
            posData.SizeT = self.mainWin.SizeT
            posData.SizeZ = self.mainWin.SizeZ
            posData.isSegm3D = self.mainWin.isSegm3D

            if i > 0:
                # First pos was already loaded in the main thread
                # see loadSelectedData function in gui.py
                posData.getBasenameAndChNames()
                posData.buildPaths()
                if not self.firstPosData.onlyEditMetadata:
                    posData.loadImgData()

            if self.firstPosData.onlyEditMetadata:
                loadSegm = False

            posData.loadOtherFiles(
                load_segm_data=loadSegm,
                load_acdc_df=True,
                load_shifts=True,
                loadSegmInfo=True,
                load_delROIsInfo=True,
                load_bkgr_data=True,
                loadBkgrROIs=True,
                load_dataPrep_ROIcoords=True,
                load_last_tracked_i=True,
                load_metadata=True,
                load_customAnnot=True,
                load_customCombineMetrics=True,
                end_filename_segm=self.mainWin.selectedSegmEndName,
                create_new_segm=self.mainWin.isNewFile,
                new_endname=self.mainWin.newSegmEndName,
                labelBoolSegm=self.mainWin.labelBoolSegm,
            )
            posData.labelSegmData()

            if i == 0:
                posData.segmFound = segmFound

            posData.addYXcentroidColsIfMissing(show_progress=True)
            
            isPosSegm3D = posData.getIsSegm3D()
            isMismatch = (
                isPosSegm3D != self.mainWin.isSegm3D 
                and isPosSegm3D is not None
                and not self.mainWin.isNewFile
            )
            if isMismatch:
                skipPos = self.warnMismatchSegmDataShape(posData)
                if skipPos:
                    self.logger.log(
                        f'Skipping "{posData.relPath}" because segmentation '
                        'data shape different from first Position loaded.'
                    )
                    continue
                else:
                    data = 'abort'
                    break

            self.logger.log(
                'Loaded paths:\n'
                f'Segmentation file name: {os.path.basename(posData.segm_npz_path)}\n'
                f'ACDC output file name {os.path.basename(posData.acdc_output_csv_path)}'
            )

            posData.SizeT = self.mainWin.SizeT
            if self.mainWin.SizeZ > 1:
                SizeZ = posData.img_data_shape[-3]
                posData.SizeZ = SizeZ
            else:
                posData.SizeZ = 1
            posData.TimeIncrement = self.mainWin.TimeIncrement
            posData.PhysicalSizeZ = self.mainWin.PhysicalSizeZ
            posData.PhysicalSizeY = self.mainWin.PhysicalSizeY
            posData.PhysicalSizeX = self.mainWin.PhysicalSizeX
            posData.isSegm3D = self.mainWin.isSegm3D
            posData.saveMetadata(
                signals=self.signals, mutex=self.mutex, waitCond=self.waitCond,
                additionalMetadata=self.firstPosData._additionalMetadataValues
            )
            if hasattr(posData, 'img_data_shape'):
                SizeY, SizeX = posData.img_data_shape[-2:]

            if posData.SizeZ > 1 and posData.img_data.ndim < 3:
                posData.SizeZ = 1
                posData.segmInfo_df = None
                try:
                    os.remove(posData.segmInfo_df_csv_path)
                except FileNotFoundError:
                    pass

            posData.setBlankSegmData(
                posData.SizeT, posData.SizeZ, SizeY, SizeX
            )
            if not self.firstPosData.onlyEditMetadata:
                skipPos, abort = self.checkSelectedDataShape(posData, numPos)
            else:
                skipPos, abort = False, False

            if skipPos:
                continue
            elif abort:
                data = 'abort'
                break
            
            posData.setTempPaths(createFolder=False)
            isRecoveredDataPresent = (
                os.path.exists(posData.segm_npz_temp_path)
                or posData.isRecoveredAcdcDfPresent()
                or posData.isSafeNpzOverwritePresent()
            )
            if isRecoveredDataPresent and not self.mainWin.newSegmEndName:
                if not self.recoveryAsked:
                    self.mutex.lock()
                    self.signals.sigRecovery.emit(posData)
                    self.waitCond.wait(self.mutex)
                    self.mutex.unlock()
                    self.recoveryAsked = True
                    if self.abort:
                        data = 'abort'
                        break
                if self.loadUnsaved:
                    self.logger.log('Loading unsaved data...')
                    if os.path.exists(posData.segm_npz_temp_path):
                        segm_npz_path = posData.segm_npz_temp_path
                        posData.segm_data = np.load(segm_npz_path)['arr_0']
                        segm_filename = os.path.basename(segm_npz_path)
                        posData.segm_npz_path = os.path.join(
                            posData.images_path, segm_filename
                        )
                    
                    posData.loadMostRecentUnsavedAcdcDf()
                elif self.loadSafeOverwriteNpz:
                    self.logger.log('Loading safe npz overwrite...')
                    segm_safe_npz_path = posData.getSafeNpzOverwritePath()
                    posData.segm_data = np.load(segm_safe_npz_path)['arr_0']

            # Allow single 2D/3D image
            if posData.SizeT == 1:
                posData.img_data = posData.img_data[np.newaxis]
                posData.segm_data = posData.segm_data[np.newaxis]
            if hasattr(posData, 'img_data_shape'):
                img_shape = posData.img_data_shape
            img_shape = 'Not Loaded'
            if hasattr(posData, 'img_data_shape'):
                datasetShape = posData.img_data.shape
            else:
                datasetShape = 'Not Loaded'
            if posData.segm_data is not None:
                posData.segmSizeT = len(posData.segm_data)
            SizeT = posData.SizeT
            SizeZ = posData.SizeZ
            self.logger.log(f'Full dataset shape = {img_shape}')
            self.logger.log(f'Loaded dataset shape = {datasetShape}')
            self.logger.log(f'Number of frames = {SizeT}')
            self.logger.log(f'Number of z-slices per frame = {SizeZ}')
            data.append(posData)
            self.signals.progressBar.emit(1)

        if not data:
            data = None
            self.signals.dataIntegrityCritical.emit()

        self.signals.finished.emit(data)

class trackingWorker(QObject):
    finished = Signal()
    critical = Signal(object)
    progress = Signal(str)
    debug = Signal(object)

    def __init__(self, posData, mainWin, video_to_track):
        QObject.__init__(self)
        self.mainWin = mainWin
        self.posData = posData
        self.mutex = QMutex()
        self.signals = signals()
        self.waitCond = QWaitCondition()
        self.tracker = self.mainWin.tracker
        self.track_params = self.mainWin.track_params
        self.video_to_track = video_to_track
    
    def _get_first_untracked_lab(self):
        start_frame_i = self.mainWin.start_n - 1
        frameData = self.posData.allData_li[start_frame_i]
        lab = frameData['labels']
        if lab is not None:
            return lab
        else:
            return self.posData.segm_data[start_frame_i]

    def _relabel_first_frame_labels(self, tracked_video):
        first_untracked_lab = self._get_first_untracked_lab()
        self.mainWin.setAllIDs()
        max_allIDs = max(self.posData.allIDs, default=0)
        max_tracked_video = tracked_video.max()
        overall_max = max(max_allIDs, max_tracked_video)
        uniqueID = overall_max + 1
        
        tracked_video = transformation.retrack_based_on_untracked_first_frame(
            tracked_video, first_untracked_lab, uniqueID=uniqueID        
        )
        return tracked_video

    def _setProgressBarIndefiniteWait(self):
        try:
            if hasattr(self.signals, 'innerPbar_available'):
                if self.signals.innerPbar_available:
                    # Use inner pbar of the GUI widget (top pbar is for positions)
                    self.signals.sigInitInnerPbar.emit(1)
                    return
            else:
                self.signals.initProgressBar.emit(1)
        except Exception as err:
            pass
    
    @worker_exception_handler
    def run(self):
        self.mutex.lock()        
        self.progress.emit(
            'Tracking process started (more details in the terminal)...')
        
        trackerInputImage = None
        self.track_params['signals'] = self.signals
        if 'image' in self.track_params:
            trackerInputImage = self.track_params.pop('image')
            start_frame_i = self.mainWin.start_n-1
            stop_frame_n = self.mainWin.stop_n

            trackerInputImage = trackerInputImage[start_frame_i:stop_frame_n]
        
        tracked_video = core.tracker_track(
            self.video_to_track, self.tracker, self.track_params, 
            intensity_img=trackerInputImage,
            logger_func=self.progress.emit
        )
        
        self._setProgressBarIndefiniteWait()
        
        # self.debug.emit((tracked_video, self))
        # self.waitCond.wait(self.mutex)
        
        self.progress.emit('Re-tracking first frame to ensure continuity...')
        # Relabel first frame objects back to IDs they had before tracking
        # (to ensure continuity with past untracked frames)
        tracked_video = self._relabel_first_frame_labels(tracked_video)
        
        print('')
        self.progress.emit('Generating annotations...')
        acdc_df = self.posData.fromTrackerToAcdcDf(
            self.tracker, tracked_video, start_frame_i=self.mainWin.start_n-1
        )
        # Store new tracked video
        current_frame_i = self.posData.frame_i
        self.trackingOnNeverVisitedFrames = False
        print('')
        self.progress.emit('Storing tracked video...')
        pbar = tqdm(total=len(tracked_video), ncols=100)
        for rel_frame_i, lab in enumerate(tracked_video):
            frame_i = rel_frame_i + self.mainWin.start_n - 1

            if acdc_df is not None:
                cca_cols = acdc_df.columns.intersection(
                    cca_df_colnames_with_tree
                )
                # Store cca_df if it is an output of the tracker
                cca_df = acdc_df.loc[frame_i][cca_cols]
                self.mainWin.store_cca_df(
                    frame_i=frame_i, cca_df=cca_df, mainThread=False,
                    autosave=False
                )

            if self.posData.allData_li[frame_i]['labels'] is None:
                # repeating tracking on a never visited frame
                # --> modify only raw data and ask later what to do
                self.posData.segm_data[frame_i] = lab
                if frame_i == current_frame_i:
                    self.posData.lab = lab

                self.mainWin.update_rp(
                    frame_i=frame_i,
                    wl_update=False,
                    is_worker_thread=True
                )
                if frame_i == current_frame_i:
                    self.posData.allData_li[frame_i]['regionprops'] = (
                        self.posData.rp
                    )
                self.trackingOnNeverVisitedFrames = True
            else:
                # Get the rest of the stored metadata based on the new lab
                self.posData.allData_li[frame_i]['labels'] = lab
                self.posData.frame_i = frame_i
                self.mainWin.get_data()
                self.mainWin.update_rp(is_worker_thread=True)
                self.mainWin.store_data(autosave=False)
            
            pbar.update()
        pbar.close()

        # Back to current frame
        self.posData.frame_i = current_frame_i
        self.mainWin.get_data()
        self.mainWin.store_data(autosave=True)
        self.mutex.unlock()
        self.finished.emit()

class reapplyDataPrepWorker(QObject):
    finished = Signal()
    debug = Signal(object)
    critical = Signal(object)
    progress = Signal(str)
    initPbar = Signal(int)
    updatePbar = Signal()
    sigCriticalNoChannels = Signal(str)
    sigSelectChannels = Signal(object, object, object, str)

    def __init__(self, expPath, posFoldernames):
        super().__init__()
        self.expPath = expPath
        self.posFoldernames = posFoldernames
        self.abort = False
        self.mutex = QMutex()
        self.waitCond = QWaitCondition()
    
    def raiseSegmInfoNotFound(self, path):
        raise FileNotFoundError(
            'The following file is required for the alignment of 4D data '
            f'but it was not found: "{path}"'
        )
    
    def saveBkgrData(self, imageData, posData, isAligned=False):
        bkgrROI_data = {}
        for r, roi in enumerate(posData.bkgrROIs):
            xl, yt = [int(round(c)) for c in roi.pos()]
            w, h = [int(round(c)) for c in roi.size()]
            if not yt+h>yt or not xl+w>xl:
                # Prevent 0 height or 0 width roi
                continue
            is4D = posData.SizeT > 1 and posData.SizeZ > 1
            is3Dz = posData.SizeT == 1 and posData.SizeZ > 1
            is3Dt = posData.SizeT > 1 and posData.SizeZ == 1
            is2D = posData.SizeT == 1 and posData.SizeZ == 1
            if is4D:
                bkgr_data = imageData[:, :, yt:yt+h, xl:xl+w]
            elif is3Dz or is3Dt:
                bkgr_data = imageData[:, yt:yt+h, xl:xl+w]
            elif is2D:
                bkgr_data = imageData[yt:yt+h, xl:xl+w]
            bkgrROI_data[f'roi{r}_data'] = bkgr_data

        if not bkgrROI_data:
            return

        if isAligned:
            bkgr_data_fn = f'{posData.filename}_aligned_bkgrRoiData.npz'
        else:
            bkgr_data_fn = f'{posData.filename}_bkgrRoiData.npz'
        bkgr_data_path = os.path.join(posData.images_path, bkgr_data_fn)
        self.progress.emit('Saving background data to:')
        self.progress.emit(bkgr_data_path)
        io.savez_compressed(bkgr_data_path, **bkgrROI_data)

    def run(self):
        ch_name_selector = prompts.select_channel_name(
            which_channel='segm', allow_abort=False
        )
        for p, pos in enumerate(self.posFoldernames):
            if self.abort:
                break
            
            self.progress.emit(f'Processing {pos}...')
                
            posPath = os.path.join(self.expPath, pos)
            imagesPath = os.path.join(posPath, 'Images')

            ls = myutils.listdir(imagesPath)
            if p == 0:
                ch_names, basenameNotFound = (
                    ch_name_selector.get_available_channels(ls, imagesPath)
                )
                if not ch_names:
                    self.sigCriticalNoChannels.emit(imagesPath)
                    break
                self.mutex.lock()
                if len(self.posFoldernames) == 1:
                    # User selected only one pos --> allow selecting and adding
                    # and external .tif file that will be renamed with the basename
                    basename = ch_name_selector.basename
                else:
                    basename = None
                self.sigSelectChannels.emit(
                    ch_name_selector, ch_names, imagesPath, basename
                )
                self.waitCond.wait(self.mutex)
                self.mutex.unlock()
                if self.abort:
                    break
            
                self.progress.emit(
                    f'Selected channels: {self.selectedChannels}'
                )
            
            for chName in self.selectedChannels:
                filePath = load.get_filename_from_channel(imagesPath, chName)
                posData = load.loadData(filePath, chName)
                posData.getBasenameAndChNames()
                posData.buildPaths()
                posData.loadImgData()
                posData.loadOtherFiles(
                    load_segm_data=False, 
                    getTifPath=True,
                    load_metadata=True,
                    load_shifts=True,
                    load_dataPrep_ROIcoords=True,
                    loadBkgrROIs=True
                )

                imageData = posData.img_data

                prepped = False
                isAligned = False
                # Align
                if posData.loaded_shifts is not None:
                    self.progress.emit('Aligning frames...')
                    shifts = posData.loaded_shifts
                    if imageData.ndim == 4:
                        align_func = core.align_frames_3D
                    else:
                        align_func = core.align_frames_2D 
                    imageData, _ = align_func(imageData, user_shifts=shifts)
                    prepped = True
                    isAligned = True
                
                # Crop and save background
                if posData.dataPrep_ROIcoords is not None:
                    df = posData.dataPrep_ROIcoords
                    isCropped = int(df.at['cropped', 'value']) == 1
                    if isCropped:
                        self.saveBkgrData(imageData, posData, isAligned)
                        self.progress.emit('Cropping...')
                        x0 = int(df.at['x_left', 'value']) 
                        y0 = int(df.at['y_top', 'value']) 
                        x1 = int(df.at['x_right', 'value']) 
                        y1 = int(df.at['y_bottom', 'value']) 
                        if imageData.ndim == 4:
                            imageData = imageData[:, :, y0:y1, x0:x1]
                        elif imageData.ndim == 3:
                            imageData = imageData[:, y0:y1, x0:x1]
                        elif imageData.ndim == 2:
                            imageData = imageData[y0:y1, x0:x1]
                        prepped = True
                    else:
                        filename = os.path.basename(posData.dataPrepBkgrROis_path)
                        self.progress.emit(
                            f'WARNING: the file "{filename}" was not found. '
                            'I cannot crop the data.'
                        )
                    
                if prepped:              
                    self.progress.emit('Saving prepped data...')
                    io.savez_compressed(posData.align_npz_path, imageData)
                    if hasattr(posData, 'tif_path'):
                        myutils.to_tiff(
                            posData.tif_path, imageData
                        )

            self.updatePbar.emit()
            if self.abort:
                break
        self.finished.emit()

class LazyLoader(QObject):
    sigLoadingFinished = Signal()

    def __init__(self, mutex, waitCond, readH5mutex, waitReadH5cond):
        QObject.__init__(self)
        self.signals = signals()
        self.mutex = mutex
        self.waitCond = waitCond
        self.exit = False
        self.salute = True
        self.sender = None
        self.H5readWait = False
        self.waitReadH5cond = waitReadH5cond
        self.readH5mutex = readH5mutex

    def setArgs(self, posData, current_idx, axis, updateImgOnFinished):
        self.wait = False
        self.updateImgOnFinished = updateImgOnFinished
        self.posData = posData
        self.current_idx = current_idx
        self.axis = axis

    def pauseH5read(self):
        self.readH5mutex.lock()
        self.waitReadH5cond.wait(self.mutex)
        self.readH5mutex.unlock()

    def pause(self):
        self.mutex.lock()
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()

    @worker_exception_handler
    def run(self):
        while True:
            if self.exit:
                self.signals.progress.emit(
                    'Closing lazy loader...', 'INFO'
                )
                break
            elif self.wait:
                self.signals.progress.emit(
                    'Lazy loader paused.', 'INFO'
                )
                self.pause()
            else:
                self.signals.progress.emit(
                    'Lazy loader resumed.', 'INFO'
                )
                self.posData.loadChannelDataChunk(
                    self.current_idx, axis=self.axis, worker=self
                )
                self.sigLoadingFinished.emit()
                self.wait = True

        self.signals.finished.emit(None)


class ImagesToPositionsWorker(QObject):
    finished = Signal()
    debug = Signal(object)
    critical = Signal(object)
    progress = Signal(str)
    initPbar = Signal(int)
    updatePbar = Signal()

    def __init__(self, folderPath, targetFolderPath, appendText):
        super().__init__()
        self.abort = False
        self.folderPath = folderPath
        self.targetFolderPath = targetFolderPath
        self.appendText = appendText
    
    @worker_exception_handler
    def run(self):
        self.progress.emit(f'Selected folder: "{self.folderPath}"')
        self.progress.emit(f'Target folder: "{self.targetFolderPath}"')
        self.progress.emit(' ')
        ls = myutils.listdir(self.folderPath)
        numFiles = len(ls)
        self.initPbar.emit(numFiles)
        numPosDigits = len(str(numFiles))
        if numPosDigits == 1:
            numPosDigits = 2
        pos = 1
        for file in ls:
            if self.abort:
                break
            
            filePath = os.path.join(self.folderPath, file)
            if os.path.isdir(filePath):
                # Skip directories
                self.updatePbar.emit()
                continue
            
            self.progress.emit(f'Loading file: {file}')
            filename, ext = os.path.splitext(file)
            s0p = str(pos).zfill(numPosDigits)
            try:
                data = load.imread(filePath)
                if data.ndim == 3 and (data.shape[-1] == 3 or data.shape[-1] == 4):
                    self.progress.emit('Converting RGB image to grayscale...')
                    data = skimage.color.rgb2gray(data)
                    data = skimage.img_as_ubyte(data)
                
                posName = f'Position_{pos}'
                posPath = os.path.join(self.targetFolderPath, posName)
                imagesPath = os.path.join(posPath, 'Images')
                if not os.path.exists(imagesPath):
                    os.makedirs(imagesPath, exist_ok=True)
                newFilename = f's{s0p}_{filename}_{self.appendText}.tif'
                relPath = os.path.join(posName, 'Images', newFilename)
                tifFilePath = os.path.join(imagesPath, newFilename)
                self.progress.emit(f'Saving to file: ...{os.sep}{relPath}')
                myutils.to_tiff(
                    tifFilePath, data
                )
                pos += 1
            except Exception as e:
                self.progress.emit(
                    f'WARNING: {file} is not a valid image file. Skipping it.'
                )
            
            self.progress.emit(' ')
            self.updatePbar.emit()

            if self.abort:
                break
        self.finished.emit()

class AnswerWaitCondition(QWaitCondition):
    """Wait condition of a worker that asks the GUI and waits for the answer.

    The worker asks with `mutex.lock()`, `<question signal>.emit(...)`,
    `waitCond.wait(mutex)`, `mutex.unlock()` (`mutex` is a `QuestionMutex`
    of this wait condition) and the slot answers with `waitCond.wakeAll()`.
    A plain QWaitCondition loses an answer given before the worker reaches
    `wait` (the slot can run as soon as the worker thread releases the GIL
    after the emit, e.g. when the slot answers without asking the user), and
    the worker then waits forever. Here `wakeAll` is remembered until the
    worker asks again (`mutex.lock()`), and `wait` checks it at short
    intervals, so it returns at the latest `POLL_MS` after an early answer.
    A `wakeAll` before the question is still ignored.
    """
    POLL_MS = 100

    def __init__(self):
        super().__init__()
        self._answered = False

    def newQuestion(self):
        self._answered = False

    def wakeAll(self):
        self._answered = True
        super().wakeAll()

    def wait(self, mutex):
        while not self._answered:
            super().wait(mutex, self.POLL_MS)
        return True

class QuestionMutex(QMutex):
    """Mutex of a worker using `AnswerWaitCondition`: `lock()` starts a new
    question (answers given before it are not taken)."""
    def __init__(self, waitCond: AnswerWaitCondition):
        super().__init__()
        self._waitCond = waitCond

    def lock(self):
        super().lock()
        self._waitCond.newQuestion()

class BaseWorkerUtil(QObject):
    progressBar = Signal(int, int, float)

    def __init__(self, mainWin):
        QObject.__init__(self)
        self.signals = signals()
        self.abort = False
        self.skipExp = False
        self.logger = workerLogger(self.signals.progress)
        # The GUI answers questions with `waitCond.wakeAll()`, possibly
        # before the worker waits: see `AnswerWaitCondition`
        self.waitCond = AnswerWaitCondition()
        self.mutex = QuestionMutex(self.waitCond)
        self.mainWin = mainWin

    def emitSelectSegmFiles(self, exp_path, pos_foldernames):
        self.mutex.lock()
        self.signals.sigSelectSegmFiles.emit(exp_path, pos_foldernames)
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()
        return self.abort
    
    def emitSelectVideoFile(self, exp_path, pos_foldernames, multiSelection):
        self.mutex.lock()
        self.signals.sigSelectVideoFile.emit(
            exp_path, pos_foldernames, multiSelection
        )
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()
        return self.abort

    def emitSelectFilesWithText(
            self, exp_path, pos_foldernames, with_text, ext=None
        ):
        self.mutex.lock()
        self.signals.sigSelectFilesWithText.emit(
            exp_path, pos_foldernames, with_text, ext
        )
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()
        return self.abort
    
    def emitSelectFile(self, start_dir, caption='', filters='All files (*.)'):
        self.mutex.lock()
        self.signals.sigSelectFile.emit(start_dir, caption, filters)
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()
        return self.abort
        
    def emitSelectAcdcOutputFiles(
            self, exp_path, pos_foldernames, infoText='', 
            allowSingleSelection=False, multiSelection=True
        ):
        self.mutex.lock()
        self.signals.sigSelectAcdcOutputFiles.emit(
            exp_path, pos_foldernames, infoText, allowSingleSelection,
            multiSelection
        )
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()
        return self.abort

    def emitSelectSpotmaxRun(
            self, exp_path, pos_foldernames, all_runs, infoText='', 
            allowSingleSelection=True, multiSelection=True
        ):
        self.mutex.lock()
        self.signals.sigSelectSpotmaxRun.emit(
            exp_path, pos_foldernames, all_runs, infoText, allowSingleSelection,
            multiSelection
        )
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()
        return self.abort

class DataPrepSaveBkgrDataWorker(QObject):
    def __init__(self, posData, dataPrepWin):
        QObject.__init__(self)
        self.signals = signals()
        self.logger = workerLogger(self.signals.progress)
        self.posData = posData
        self.dataPrepWin = dataPrepWin
    
    @worker_exception_handler
    def run(self):
        self.dataPrepWin.saveBkgrData(self.posData)
        self.signals.finished.emit(self)

class DataPrepCropWorker(QObject):
    def __init__(self, posData, dataPrepWin, dstPath):
        QObject.__init__(self)
        self.signals = signals()
        self.logger = workerLogger(self.signals.progress)
        self.posData = posData
        self.dataPrepWin = dataPrepWin
        self.dstPath = dstPath
    
    @worker_exception_handler
    def run(self):
        self.dataPrepWin.saveSingleCrop(
            self.posData, self.posData.cropROIs[0], self.dstPath
        )
        self.signals.finished.emit(self)

class TrackSubCellObjectsWorker(BaseWorkerUtil):
    sigAskAppendName = Signal(str, list)
    sigCriticalNotEnoughSegmFiles = Signal(str)
    sigAborted = Signal()

    def __init__(self, mainWin):
        super().__init__(mainWin)
        if mainWin.trackingMode.find('Delete both') != -1:
            self.trackingMode = 'delete_both'
        elif mainWin.trackingMode.find('Delete sub-cellular') != -1:
            self.trackingMode = 'delete_sub'
        elif mainWin.trackingMode.find('Delete cells') != -1:
            self.trackingMode = 'delete_cells'
        elif mainWin.trackingMode.find('Only track') != -1:
            self.trackingMode = 'only_track'
        
        self.relabelSubObjLab = mainWin.relabelSubObjLab
        self.IoAthresh = mainWin.IoAthresh
        self.createThirdSegm = mainWin.createThirdSegm
        self.thirdSegmAppendedText = mainWin.thirdSegmAppendedText

    @worker_exception_handler
    def run(self):
        debugging = False
        expPaths = self.mainWin.expPaths
        tot_exp = len(expPaths)
        self.signals.initProgressBar.emit(0)
        for i, (exp_path, pos_foldernames) in enumerate(expPaths.items()):
            self.errors = {}
            tot_pos = len(pos_foldernames)

            red_text = html_utils.span('OF THE CELLs')
            self.mainWin.infoText = f'Select <b>segmentation file {red_text}</b>'
            abort = self.emitSelectSegmFiles(exp_path, pos_foldernames)
            if abort:
                self.sigAborted.emit()
                return
            
            # Critical --> there are not enough segm files
            if len(self.mainWin.existingSegmEndNames) < 2:
                self.mutex.lock()
                self.sigCriticalNotEnoughSegmFiles.emit(exp_path)
                self.waitCond.wait(self.mutex)
                self.mutex.unlock()
                self.sigAborted.emit()
                return

            self.cellsSegmEndFilename = self.mainWin.endFilenameSegm
            
            red_text = html_utils.span('OF THE SUB-CELLULAR OBJECTS')
            self.mainWin.infoText = (
                f'Select <b>segmentation file {red_text}</b>'
            )
            abort = self.emitSelectSegmFiles(exp_path, pos_foldernames)
            if abort:
                self.sigAborted.emit()
                return
            
            # Ask appendend name
            self.mutex.lock()
            self.sigAskAppendName.emit(
                self.mainWin.endFilenameSegm, self.mainWin.existingSegmEndNames
            )
            self.waitCond.wait(self.mutex)
            self.mutex.unlock()
            if self.abort:
                self.sigAborted.emit()
                return

            appendedName = self.appendedName
            self.signals.initProgressBar.emit(len(pos_foldernames))
            for p, pos in enumerate(pos_foldernames):
                if self.abort:
                    self.sigAborted.emit()
                    return

                self.logger.log(
                    f'Processing experiment n. {i+1}/{tot_exp}, '
                    f'{pos} ({p+1}/{tot_pos})'
                )

                images_path = os.path.join(exp_path, pos, 'Images')
                endFilenameSegm = self.mainWin.endFilenameSegm
                ls = myutils.listdir(images_path)
                file_path = [
                    os.path.join(images_path, f) for f in ls 
                    if f.endswith(f'{endFilenameSegm}.npz')
                ][0]
                
                posData = load.loadData(file_path, '')

                self.signals.sigUpdatePbarDesc.emit(f'Processing {posData.pos_path}')

                posData.getBasenameAndChNames()
                posData.buildPaths()

                posData.loadOtherFiles(
                    load_segm_data=True,
                    load_acdc_df=True,
                    load_metadata=True,
                    end_filename_segm=endFilenameSegm
                )

                # Load cells segmentation file
                segmDataCells, segmCellsPath = load.load_segm_file(
                    images_path, end_name_segm_file=self.cellsSegmEndFilename,
                    return_path=True
                )
                acdc_df_cells_endname = self.cellsSegmEndFilename.replace(
                    '_segm', '_acdc_output'
                )
                acdc_df_cell, acdc_df_cells_path = load.load_acdc_df_file(
                    images_path, end_name_acdc_df_file=acdc_df_cells_endname,
                    return_path=True
                )

                if posData.SizeT > 1:
                    numFrames = min((len(segmDataCells), len(posData.segm_data)))
                    segmDataCells = segmDataCells[:numFrames]
                    posData.segm_data = posData.segm_data[:numFrames]
                else:
                    numFrames = 1
                
                self.signals.sigInitInnerPbar.emit(numFrames*2)
                
                self.logger.log('Tracking sub-cellular objects...')
                tracked = core.track_sub_cell_objects(
                    segmDataCells, posData.segm_data, self.IoAthresh, 
                    how=self.trackingMode, SizeT=numFrames, 
                    sigProgress=self.signals.sigUpdateInnerPbar,
                    relabel_sub_obj_lab=self.relabelSubObjLab
                )
                (trackedSubSegmData, trackedCellsSegmData, numSubObjPerCell, 
                replacedSubIds) = tracked
       
                self.logger.log('Saving tracked segmentation files...')
                subSegmFilename, ext = os.path.splitext(posData.segm_npz_path)
                trackedSubPath = f'{subSegmFilename}_{appendedName}.npz'
                io.savez_compressed(trackedSubPath, trackedSubSegmData)
                posData.saveIsSegm3Dmetadata(trackedSubPath)

                if trackedCellsSegmData is not None:
                    cellsSegmFilename, ext = os.path.splitext(segmCellsPath)
                    trackedCellsPath = f'{cellsSegmFilename}_{appendedName}.npz'
                    io.savez_compressed(trackedCellsPath, trackedCellsSegmData)
                
                if self.createThirdSegm:
                    self.logger.log(
                        f'Generating segmentation from '
                        f'"{self.cellsSegmEndFilename} - {appendedName}" '
                        'difference...'
                    )
                    if trackedCellsSegmData is not None:
                        parentSegmData = trackedCellsSegmData
                    else:
                        parentSegmData = segmDataCells
                    diffSegmData = parentSegmData.copy()
                    diffSegmData[trackedSubSegmData != 0] = 0

                    self.logger.log('Saving difference segmentation file...')
                    diffSegmPath = (
                        f'{subSegmFilename}_{appendedName}'
                        f'_{self.thirdSegmAppendedText}.npz'
                    )
                    io.savez_compressed(diffSegmPath, diffSegmData)
                    posData.saveIsSegm3Dmetadata(diffSegmPath)
                    del diffSegmData
                
                if self.relabelSubObjLab:
                    # When we relabel the sub-cell objs acdc_df is not valid anymore
                    # because IDs could be different
                    posData.acdc_df = None
                
                self.logger.log('Generating acdc_output tables...')  
                # Update or create acdc_df for sub-cellular objects                
                acdc_dfs_tracked = core.track_sub_cell_objects_acdc_df(
                    trackedSubSegmData, posData.acdc_df, 
                    replacedSubIds, numSubObjPerCell,
                    tracked_cells_segm_data=trackedCellsSegmData,
                    cells_acdc_df=acdc_df_cell, SizeT=posData.SizeT, 
                    sigProgress=self.signals.sigUpdateInnerPbar
                )
                subTrackedAcdcDf, trackedAcdcDf = acdc_dfs_tracked

                self.logger.log('Saving acdc_output tables...')  
                subAcdcDfFilename, _ = os.path.splitext(
                    posData.acdc_output_csv_path
                )
                subTrackedAcdcDfPath = f'{subAcdcDfFilename}_{appendedName}.csv'
                subTrackedAcdcDf.to_csv(subTrackedAcdcDfPath)

                if trackedAcdcDf is not None:
                    basen = posData.basename
                    cellsSegmFilename = os.path.basename(segmCellsPath)
                    cellsSegmFilename, ext = os.path.splitext(cellsSegmFilename)
                    cellsSegmEndname = cellsSegmFilename[len(basen):]
                    trackedAcdcDfEndname = cellsSegmEndname.replace(
                        'segm', 'acdc_output'
                    )
                    trackedAcdcDfFilename = f'{basen}{trackedAcdcDfEndname}'
                    trackedAcdcDfFilename = f'{trackedAcdcDfFilename}_{appendedName}.csv'
                    trackedAcdcDfPath = os.path.join(
                        posData.images_path, trackedAcdcDfFilename
                    )
                    trackedAcdcDf.to_csv(trackedAcdcDfPath)
                    
                    if self.createThirdSegm:
                        if posData.SizeT == 1:
                            parentSegmData = parentSegmData[np.newaxis]
                        subAcdcDfFilename = (
                            subSegmFilename.replace('.npz', '.csv')
                            .replace('segm', 'acdc_output')
                        )
                        diffAcdcDfPath = (
                            f'{subAcdcDfFilename}_{appendedName}'
                            f'_{self.thirdSegmAppendedText}.csv'
                        )
                        third_segm_acdc_df = (
                            core.track_sub_cell_objects_third_segm_acdc_df(
                                parentSegmData, trackedAcdcDf
                            )
                        )
                        third_segm_acdc_df.to_csv(diffAcdcDfPath)

                self.signals.progressBar.emit(1)

        self.signals.finished.emit(self)

class PostProcessSegmWorker(QObject):
    def __init__(
            self, 
            postProcessKwargs, 
            customPostProcessGroupedFeatures, 
            customPostProcessFeatures,
            mainWin
        ):
        super().__init__()
        self.signals = signals()
        self.logger = workerLogger(self.signals.progress)
        self.kwargs = postProcessKwargs
        self.customPostProcessGroupedFeatures = customPostProcessGroupedFeatures
        self.customPostProcessFeatures = customPostProcessFeatures
        self.mainWin = mainWin
    
    @worker_exception_handler
    def run(self):
        mainWin = self.mainWin
        data = mainWin.data
        posData = data[mainWin.pos_i]
        if len(data) > 1:
            self.signals.initProgressBar.emit(len(data))
        else:
            current_frame_i = posData.frame_i
            self.signals.initProgressBar.emit(posData.SizeT - current_frame_i)
        
        self.logger.log('Post-process segmentation process started.')
        self._run()
        self.signals.finished.emit(None)
    
    def _run(self):
        kwargs = self.kwargs
        mainWin = self.mainWin
        data = mainWin.data

        for posData in data:
            current_frame_i = posData.frame_i
            data_li = posData.allData_li[current_frame_i:]
            for i, data_dict in enumerate(data_li):
                frame_i = current_frame_i + i
                visited = True
                lab = data_dict['labels']
                if lab is None:
                    visited = False
                    try:
                        lab = posData.segm_data[frame_i]
                    except Exception as e:
                        return

                image = posData.img_data[frame_i]
                
                processed_lab = core.post_process_segm(
                    lab, return_delIDs=False, **kwargs
                )
                if self.customPostProcessFeatures:
                    processed_lab = features.custom_post_process_segm(
                        posData, 
                        self.customPostProcessGroupedFeatures, 
                        processed_lab, 
                        image, 
                        posData.frame_i, 
                        posData.filename, 
                        posData.user_ch_name, 
                        self.customPostProcessFeatures
                    )
                if visited:
                    posData.allData_li[frame_i]['labels'] = processed_lab
                    # Get the rest of the stored metadata based on the new lab
                    posData.frame_i = frame_i
                    mainWin.get_data()
                    mainWin.update_rp(is_worker_thread=True)
                    mainWin.store_data(autosave=False)
                else:
                    posData.segm_data[frame_i] = processed_lab
                    mainWin.update_rp(
                        frame_i=frame_i, 
                        is_worker_thread=True,
                        wl_update=False
                    )

                self.signals.progressBar.emit(1)
            
            posData.frame_i = current_frame_i

class CreateConnected3Dsegm(BaseWorkerUtil):
    sigAskAppendName = Signal(str, list)
    sigAborted = Signal()

    def __init__(self, mainWin):
        super().__init__(mainWin)

    def criticalSegmIsNot3D(self):
        raise TypeError(
            'Input segmentation masks are not 3D. You can use this utility '
            'only on 3D z-stack data or 4D z-stack over time data.'
        )
    
    @worker_exception_handler
    def run(self):
        debugging = False
        expPaths = self.mainWin.expPaths
        tot_exp = len(expPaths)
        self.signals.initProgressBar.emit(0)
        for i, (exp_path, pos_foldernames) in enumerate(expPaths.items()):
            self.errors = {}
            tot_pos = len(pos_foldernames)

            self.mainWin.infoText = f'Select <b>3D segmentation file to connect</b>'
            abort = self.emitSelectSegmFiles(exp_path, pos_foldernames)
            if abort:
                self.sigAborted.emit()
                return
            
            # Ask appendend name
            self.mutex.lock()
            self.sigAskAppendName.emit(
                self.mainWin.endFilenameSegm, self.mainWin.existingSegmEndNames
            )
            self.waitCond.wait(self.mutex)
            self.mutex.unlock()
            if self.abort:
                self.sigAborted.emit()
                return

            appendedName = self.appendedName
            self.signals.initProgressBar.emit(len(pos_foldernames))
            for p, pos in enumerate(pos_foldernames):
                if self.abort:
                    self.sigAborted.emit()
                    return

                self.logger.log(
                    f'Processing experiment n. {i+1}/{tot_exp}, '
                    f'{pos} ({p+1}/{tot_pos})'
                )

                images_path = os.path.join(exp_path, pos, 'Images')
                endFilenameSegm = self.mainWin.endFilenameSegm
                ls = myutils.listdir(images_path)
                file_path = [
                    os.path.join(images_path, f) for f in ls 
                    if f.endswith(f'{endFilenameSegm}.npz')
                ][0]
                
                posData = load.loadData(file_path, '')

                self.signals.sigUpdatePbarDesc.emit(
                    f'Processing {posData.pos_path}')

                posData.getBasenameAndChNames()
                posData.buildPaths()

                posData.loadOtherFiles(
                    load_segm_data=True,
                    load_acdc_df=True,
                    load_metadata=True,
                    end_filename_segm=endFilenameSegm
                )
                if posData.segm_data.ndim == 3:
                    posData.segm_data = posData.segm_data[np.newaxis]
                
                self.logger.log('Connecting 3D objects...')
                
                numFrames = len(posData.segm_data)
                self.signals.sigInitInnerPbar.emit(numFrames)
                connectedSegmData = np.zeros_like(posData.segm_data)
                for frame_i, lab in enumerate(posData.segm_data):
                    if lab.ndim != 3:
                        self.criticalSegmIsNot3D()
                        
                    connected_lab = core.connect_3Dlab_zboundaries(lab)
                    connectedSegmData[frame_i] = connected_lab

                    self.signals.sigUpdateInnerPbar.emit(1)

                self.logger.log('Saving connected 3D segmentation file...')
                segmFilename, ext = os.path.splitext(posData.segm_npz_path)
                newSegmFilepath = f'{segmFilename}_{appendedName}.npz'
                connectedSegmData = np.squeeze(connectedSegmData)
                io.savez_compressed(newSegmFilepath, connectedSegmData)
                
                self.signals.progressBar.emit(1)

        self.signals.finished.emit(self)

class ApplyTrackInfoWorker(BaseWorkerUtil):
    def __init__(
            self, parentWin, endFilenameSegm, trackInfoCsvPath, 
            trackedSegmFilename, trackColsInfo, posPath
        ):
        super().__init__(parentWin)
        self.endFilenameSegm = endFilenameSegm
        self.trackInfoCsvPath = trackInfoCsvPath
        self.trackedSegmFilename = trackedSegmFilename
        self.trackColsInfo = trackColsInfo
        self.posPath = posPath
    
    @worker_exception_handler
    def run(self):
        self.logger.log('Loading segmentation file...')  
        self.signals.initProgressBar.emit(0)
        imagesPath = os.path.join(self.posPath, 'Images')
        segmFilename = [
            f for f in myutils.listdir(imagesPath) 
            if f.endswith(f'{self.endFilenameSegm}.npz')
        ][0]
        segmFilePath = os.path.join(imagesPath, segmFilename)
        segmData = np.load(segmFilePath)['arr_0']

        self.logger.log('Loading table containing tracking info...') 
        df = pd.read_csv(self.trackInfoCsvPath)

        frameIndexCol = self.trackColsInfo['frameIndexCol']

        parentIDcol = self.trackColsInfo['parentIDcol']
        pbarMax = len(df[frameIndexCol].unique())
        self.signals.initProgressBar.emit(pbarMax)

        # Apply tracking info
        result = core.apply_tracking_from_table(
            segmData, self.trackColsInfo, df, signal=self.signals.progressBar,
            logger=self.logger.log, pbarMax=pbarMax
        )
        trackedData, trackedIDsMapper, deleteIDsMapper = result

        if self.trackedSegmFilename:
            trackedSegmFilepath = os.path.join(
                imagesPath, self.trackedSegmFilename
            )
        else:
            trackedSegmFilepath = os.path.join(segmFilePath)
        
        self.signals.initProgressBar.emit(0)
        self.logger.log('Saving tracked segmentation file...') 
        io.savez_compressed(trackedSegmFilepath, trackedData)

        
        mapperPath = os.path.splitext(trackedSegmFilepath)[0]
        mapperJsonPath = f'{mapperPath}_deletedIDs_mapper.json'
        mapperJsonName = os.path.basename(mapperJsonPath)
        self.logger.log(f'Saving deleted IDs to {mapperJsonName}...')
        with open(mapperJsonPath, 'w') as file:
            file.write(json.dumps(deleteIDsMapper))

        mapperPath = os.path.splitext(trackedSegmFilepath)[0]
        mapperJsonPath = f'{mapperPath}_replacedIDs_mapper.json'
        mapperJsonName = os.path.basename(mapperJsonPath)
        self.logger.log(f'Saving IDs replacements to {mapperJsonName}...')
        with open(mapperJsonPath, 'w') as file:
            file.write(json.dumps(trackedIDsMapper))

        self.logger.log('Generating acdc_output table...')
        acdc_df = None
        if not self.trackedSegmFilename:
            # Fix existing acdc_df
            acdcEndname = self.endFilenameSegm.replace('_segm', '_acdc_output')
            acdcFilename = [
                f for f in myutils.listdir(imagesPath) 
                if f.endswith(f'{acdcEndname}.csv')
            ]
            if acdcFilename:
                acdcFilePath = os.path.join(imagesPath, acdcFilename[0])
                acdc_df = pd.read_csv(
                    acdcFilePath, index_col=['frame_i', 'Cell_ID']
                )

        if acdc_df is not None:
            acdc_df = core.apply_trackedIDs_mapper_to_acdc_df(
                trackedIDsMapper, deleteIDsMapper, acdc_df
            )
        else:
            acdc_dfs = []
            keys = []
            for frame_i, lab in enumerate(trackedData):            
                rp = skimage.measure.regionprops(lab)
                acdc_df_frame_i = myutils.getBaseAcdcDf(rp)
                acdc_dfs.append(acdc_df_frame_i)
                keys.append(frame_i)
            
            acdc_df = pd.concat(acdc_dfs, keys=keys, names=['frame_i', 'Cell_ID'])
            segmFilename = os.path.basename(trackedSegmFilepath)
            acdcFilename = re.sub(segm_re_pattern, '_acdc_output', segmFilename)
            acdcFilePath = os.path.join(imagesPath, acdcFilename)
        
        self.signals.initProgressBar.emit(pbarMax)
        parentIDcol = self.trackColsInfo['parentIDcol']
        trackIDsCol = self.trackColsInfo['trackIDsCol']
        if parentIDcol != 'None':
            self.logger.log(f'Adding lineage info from "{parentIDcol}" column...')
            acdc_df = core.add_cca_info_from_parentID_col(
                df, acdc_df, frameIndexCol, trackIDsCol, parentIDcol, 
                len(segmData), signal=self.signals.progressBar,
                maskID_colname=self.trackColsInfo['maskIDsCol'], 
                x_colname=self.trackColsInfo['xCentroidCol'], 
                y_colname=self.trackColsInfo['yCentroidCol']
            )     
        
        self.logger.log('Saving acdc_output table...')
        acdc_df.to_csv(acdcFilePath)

        self.signals.finished.emit(self)

class ComputeMetricsMultiChannelWorker(BaseWorkerUtil):
    sigAskAppendName = Signal(str, list, list)
    sigCriticalNotEnoughSegmFiles = Signal(str)
    sigAborted = Signal()
    sigHowCombineMetrics = Signal(str, list, list, list)

    def __init__(self, mainWin):
        super().__init__(mainWin)
    
    def emitHowCombineMetrics(
            self, imagesPath, selectedAcdcOutputEndnames, 
            existingAcdcOutputEndnames, allChNames
        ):
        self.mutex.lock()
        self.sigHowCombineMetrics.emit(
            imagesPath, selectedAcdcOutputEndnames, 
            existingAcdcOutputEndnames, allChNames
        )
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()
        return self.abort
    
    def loadAcdcDfs(self, imagesPath, selectedAcdcOutputEndnames):
        for end in selectedAcdcOutputEndnames:
            filePath, _ = load.get_path_from_endname(end, imagesPath)
            acdc_df = pd.read_csv(filePath)
            yield acdc_df
    
    def run_iter_exp(self, exp_path, pos_foldernames, i, tot_exp):
        tot_pos = len(pos_foldernames)
        
        cancel = self.emitSelectAcdcOutputFiles(
            exp_path, pos_foldernames, infoText=' to combine',
            allowSingleSelection=False
        )
        if cancel:
            self.sigAborted.emit()
            return
        
        # Ask appendend name
        self.mutex.lock()
        self.sigAskAppendName.emit(
            f'{self.mainWin.basename_pos1}acdc_output', 
            self.mainWin.existingAcdcOutputEndnames,
            self.mainWin.selectedAcdcOutputEndnames
        )
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()
        if self.abort:
            self.sigAborted.emit()
            return

        selectedAcdcOutputEndnames = self.mainWin.selectedAcdcOutputEndnames
        existingAcdcOutputEndnames = self.mainWin.existingAcdcOutputEndnames
        appendedName = self.appendedName

        self.signals.initProgressBar.emit(len(pos_foldernames))
        for p, pos in enumerate(pos_foldernames):
            if self.abort:
                self.sigAborted.emit()
                return

            self.logger.log(
                f'Processing experiment n. {i+1}/{tot_exp}, '
                f'{pos} ({p+1}/{tot_pos})'
            )

            imagesPath = os.path.join(exp_path, pos, 'Images')
            basename, chNames = myutils.getBasenameAndChNames(
                imagesPath, useExt=('.tif', '.h5')
            )

            if p == 0:
                abort = self.emitHowCombineMetrics(
                    imagesPath, selectedAcdcOutputEndnames, 
                    existingAcdcOutputEndnames, chNames
                )
                if abort:
                    self.sigAborted.emit()
                    return
                acdcDfs = self.acdcDfs.values()
                # Update selected acdc_dfs since the user could have 
                # loaded additional ones inside the emitHowCombineMetrics
                # dialog
                selectedAcdcOutputEndnames = self.acdcDfs.keys()
            else:
                acdcDfs = self.loadAcdcDfs(
                    imagesPath, selectedAcdcOutputEndnames
                )

            dfs = []
            for i, acdc_df in enumerate(acdcDfs):
                dfs.append(acdc_df.add_suffix(f'_table{i+1}'))
            combined_df = pd.concat(dfs, axis=1)

            newAcdcDf = pd.DataFrame(index=combined_df.index)
            for newColname, equation in self.equations.items():
                newAcdcDf[newColname] = combined_df.eval(equation)
            
            newAcdcDfPath = os.path.join(
                imagesPath, f'{basename}acdc_output_{appendedName}.csv'
            )
            newAcdcDf.to_csv(newAcdcDfPath)

            equationsIniPath = os.path.join(
                imagesPath, f'{basename}equations_{appendedName}.ini'
            )
            equationsConfig = config.ConfigParser()
            if os.path.exists(equationsIniPath):
                equationsConfig.read(equationsIniPath)
            equationsConfig = self.addEquationsToConfigPars(
                equationsConfig, selectedAcdcOutputEndnames, self.equations
            )
            with open(equationsIniPath, 'w') as configfile:
                equationsConfig.write(configfile)

            self.signals.progressBar.emit(1)
        
        return True
    
    def addEquationsToConfigPars(self, cp, selectedAcdcOutputEndnames, equations):
        section = [
            f'df{i+1}:{end}' for i, end in enumerate(selectedAcdcOutputEndnames)
        ]
        section = ';'.join(section)
        if section not in cp:
            cp[section] = {}
        
        for metricName, expression in equations.items():
            cp[section][metricName] = expression
        
        return cp
         
    @worker_exception_handler
    def run(self):
        debugging = False
        expPaths = self.mainWin.expPaths
        tot_exp = len(expPaths)
        self.signals.initProgressBar.emit(0)
        self.errors = {}
        for i, (exp_path, pos_foldernames) in enumerate(expPaths.items()):
            try:
                result = self.run_iter_exp(exp_path, pos_foldernames, i, tot_exp)
                if result is None:
                    return
            except Exception as e:
                traceback_str = traceback.format_exc()
                self.errors[e] = traceback_str
                self.logger.log(traceback_str)

        self.signals.finished.emit(self)

class ConcatAcdcDfsWorker(BaseWorkerUtil):
    sigAborted = Signal()
    sigAskFolder = Signal(str)
    sigSetMeasurements = Signal(object)
    sigAskAppendName = Signal(str, list)

    def __init__(self, mainWin, format='CSV'):
        super().__init__(mainWin)
        if format.startswith('CSV'):
            self._to_format = 'to_csv'
        elif format.startswith('XLS'):
            self._to_format = 'to_excel'
    
    def emitSetMeasurements(self, kwargs):
        self.mutex.lock()
        self.sigSetMeasurements.emit(kwargs)
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()
    
    def emitAskAppendName(self, allPos_acdc_df_basename):
        # Ask appendend name
        self.mutex.lock()
        self.sigAskAppendName.emit(allPos_acdc_df_basename, [])
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()

    @worker_exception_handler
    def run(self):
        debugging = False
        expPaths = self.mainWin.expPaths
        tot_exp = len(expPaths)
        
        self.signals.initProgressBar.emit(0)
        acdc_dfs_allexp = []
        acdc_objs_count_dfs_allexp = {}
        keys_exp = []
        for i, (exp_path, pos_foldernames) in enumerate(expPaths.items()):
            self.errors = {}
            tot_pos = len(pos_foldernames)
            
            if i == 0:
                abort = self.emitSelectAcdcOutputFiles(
                    exp_path, pos_foldernames, infoText=' to combine',
                    allowSingleSelection=True, multiSelection=False
                )
                if abort:
                    self.sigAborted.emit()
                    return

            selectedAcdcOutputEndname = self.mainWin.selectedAcdcOutputEndnames[0]
            selectedAcdcObjsCountEndname = selectedAcdcOutputEndname.replace(
                'acdc_output', 'acdc_objects_count'
            )

            self.signals.initProgressBar.emit(len(pos_foldernames))
            acdc_dfs = []
            acdc_objs_count_dfs = {}
            keys = []
            for p, pos in enumerate(pos_foldernames):
                if self.abort:
                    self.sigAborted.emit()
                    return

                self.logger.log(
                    f'Processing experiment n. {i+1}/{tot_exp}, '
                    f'{pos} ({p+1}/{tot_pos})'
                )

                images_path = os.path.join(exp_path, pos, 'Images')

                ls = myutils.listdir(images_path)

                acdc_output_file = [
                    f for f in ls 
                    if f.endswith(f'{selectedAcdcOutputEndname}.csv')
                ]
                if not acdc_output_file:
                    self.logger.log(
                        f'{pos} does not contain any '
                        f'{selectedAcdcOutputEndname}.csv file. '
                        'Skipping it.'
                    )
                    self.signals.progressBar.emit(1)
                    continue
                
                acdc_objs_count_file = [
                    f for f in ls 
                    if f.endswith(f'{selectedAcdcObjsCountEndname}.csv')
                ]
                if acdc_objs_count_file:
                    df_count_filepath = os.path.join(
                        images_path, acdc_objs_count_file[0]
                    )
                    df_count = pd.read_csv(df_count_filepath)
                    acdc_objs_count_dfs[pos] = df_count
                
                acdc_df_filepath = os.path.join(images_path, acdc_output_file[0])
                acdc_df = pd.read_csv(acdc_df_filepath).set_index('Cell_ID')
                acdc_dfs.append(acdc_df)
                keys.append(pos)

                self.signals.progressBar.emit(1)

            self.signals.initProgressBar.emit(0)
            acdc_df_allpos = pd.concat(
                acdc_dfs, keys=keys, names=['Position_n', 'Cell_ID']
            )
            acdc_df_allpos['experiment_folderpath'] = exp_path
            
            basename, chNames = myutils.getBasenameAndChNames(
                images_path, useExt=('.tif', '.h5')
            )
            df_metadata = load.load_metadata_df(images_path)
            SizeZ = df_metadata.at['SizeZ', 'values']
            SizeZ = int(float(SizeZ))
            existing_colnames = acdc_df_allpos.columns
            isSegm3D = any([col.endswith('3D') for col in existing_colnames])
            
            if i == 0:
                kwargs = {
                    'loadedChNames': chNames, 
                    'notLoadedChNames': [],
                    'isZstack': SizeZ > 1,
                    'isSegm3D': isSegm3D,
                    'existing_colnames': existing_colnames
                }
                self.emitSetMeasurements(kwargs)
                if self.abort:
                    self.sigAborted.emit()
                    return
            
            selected_cols = [
                col for col in self.selectedColumns 
                if col in acdc_df_allpos.columns
            ]
            acdc_df_allpos = acdc_df_allpos[selected_cols]
            acdc_dfs_allexp.append(acdc_df_allpos)
            exp_name = os.path.basename(exp_path)
            keys_exp.append((exp_path, exp_name))

            allpos_dir = os.path.join(exp_path, 'AllPos_acdc_output')
            if not os.path.exists(allpos_dir):
                os.mkdir(allpos_dir)
            
            allPos_acdc_df_basename = f'AllPos_{selectedAcdcOutputEndname}'
            if i == 0:
                self.emitAskAppendName(allPos_acdc_df_basename)
                if self.abort:
                    self.sigAborted.emit()
                    return
            
            acdc_objs_count_df_allpos_filename = (
                self.concat_df_filename.replace(
                    'acdc_output', 'acdc_objects_count'
                )
            )
            
            acdc_dfs_allpos_filepath = os.path.join(
                allpos_dir, self.concat_df_filename
            )

            self.logger.log(
                'Saving all positions concatenated file to '
                f'"{acdc_dfs_allpos_filepath}"'
            )
            to_format_func = getattr(acdc_df_allpos, self._to_format)
            to_format_func(acdc_dfs_allpos_filepath)
            self.acdc_dfs_allpos_filepath = acdc_dfs_allpos_filepath
            
            if not acdc_objs_count_dfs:
                continue
            
            acdc_objs_count_df_allpos = pd.concat(
                acdc_objs_count_dfs, names=['Position_n']
            )
            acdc_objs_count_df_allpos['experiment_folderpath'] = exp_path
            
            acdc_objs_count_df_allpos_filepath = os.path.join(
                allpos_dir, acdc_objs_count_df_allpos_filename
            )
            
            self.logger.log(
                'Saving all positions objects count file to '
                f'"{acdc_objs_count_df_allpos_filepath}"'
            )
            to_format_func = getattr(acdc_objs_count_df_allpos, self._to_format)
            to_format_func(acdc_objs_count_df_allpos_filepath)
            
            acdc_objs_count_dfs_allexp[(exp_path, exp_name)] = (
                acdc_objs_count_df_allpos
            )
        
        if len(keys_exp) <= 1:
            self.signals.finished.emit(self)
            return
        
        allExp_filename = f'multiExp_{self.concat_df_filename}'
        self.mutex.lock()
        self.sigAskFolder.emit(allExp_filename)
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()
        if self.abort:
            self.sigAborted.emit()
            return
        
        acdc_df_allexp = pd.concat(
            acdc_dfs_allexp, keys=keys_exp, 
            names=['experiment_folderpath', 'experiment_foldername']
        )
        acdc_dfs_allexp_filepath = os.path.join(
            self.allExpSaveFolder, allExp_filename
        )
        self.logger.log(
            'Saving multiple experiments concatenated file to '
            f'"{acdc_dfs_allexp_filepath}"'
        )
        to_format_func = getattr(acdc_df_allexp, self._to_format)
        to_format_func(acdc_dfs_allexp_filepath)
        
        if acdc_objs_count_dfs_allexp:
            allexp_count_df_filename = (
                f'multiExp_{acdc_objs_count_df_allpos_filename}'
            )
            acdc_objs_count_df_allexp = pd.concat(
                acdc_objs_count_dfs_allexp,
                names=['experiment_folderpath', 'experiment_foldername']
            )
            acdc_objs_count_df_allexp_filepath = os.path.join(
                self.allExpSaveFolder, allexp_count_df_filename
            )
            self.logger.log(
                'Saving multiple experiments concatenated file to '
                f'"{acdc_objs_count_df_allexp_filepath}"'
            )
            to_format_func = getattr(acdc_objs_count_df_allexp, self._to_format)
            to_format_func(acdc_objs_count_df_allexp_filepath)

        self.signals.finished.emit(self)

class FromImajeJroiToSegmNpzWorker(BaseWorkerUtil):
    sigSelectRoisProps = Signal(str, object, bool)
    
    def __init__(self, mainWin):
        super().__init__(mainWin)
    
    def emitSelectRoisProps(self, roi_filepath, TZYX_shape, is_multi_pos):
        self.mutex.lock()
        self.sigSelectRoisProps.emit(roi_filepath, TZYX_shape, is_multi_pos)
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()
        return self.abort
    
    @worker_exception_handler
    def run(self):
        import roifile
        expPaths = self.mainWin.expPaths
        tot_exp = len(expPaths)
        self.signals.initProgressBar.emit(0)
        for i, (exp_path, pos_foldernames) in enumerate(expPaths.items()):
            self.errors = {}
            tot_pos = len(pos_foldernames)

            cancel = self.emitSelectFilesWithText(
                exp_path, pos_foldernames, 'imagej_rois', ext=('.zip', '.roi')
            )
            if cancel:
                self.signals.finished.emit(self)
                return
            
            self.askRoiPreferences = True
            self.repeatRoisZslicesRange = None
            for p, pos in enumerate(pos_foldernames):
                if self.abort:
                    self.signals.finished.emit(self)
                    return

                self.logger.log(
                    f'Processing experiment n. {i+1}/{tot_exp}, '
                    f'{pos} ({p+1}/{tot_pos})'
                )

                images_path = os.path.join(exp_path, pos, 'Images')
                endFilenameRoi = self.mainWin.endFilenameWithText
                ls = myutils.listdir(images_path)
                rois_filepaths = [
                    os.path.join(images_path, f) for f in ls 
                    if (
                        f.endswith(f'{endFilenameRoi}.zip')
                        or f.endswith(f'{endFilenameRoi}.roi')
                    )
                ]
                
                if not rois_filepaths:
                    self.logger.log(
                        '[WARNING]: The following Position folder does not '
                        f'contain any file ending with {endFilenameRoi}. '
                        f'Skipping it. "{os.path.join(exp_path, pos)}")'
                    )
                    continue
                    
                rois_filepath = rois_filepaths[0]
                
                if self.askRoiPreferences:
                    is_multi_pos = len(pos_foldernames) > 1
                    self.logger.log('Loading image data to get image shape...')
                    TZYX_shape = load.get_tzyx_shape(images_path)
                    cancel = self.emitSelectRoisProps(
                        rois_filepath, TZYX_shape, is_multi_pos
                    )
                    if cancel:
                        self.signals.finished.emit(self)
                        return
                    
                    self.askRoiPreferences = not self.useSamePropsForNextPos
                elif self.areAllRoisSelected:
                    rois = roifile.roiread(rois_filepath)
                    if not isinstance(rois, list):
                        rois = [rois]
                    self.IDsToRoisMapper = {
                        i+1: roi for i, roi in enumerate(rois)
                    }
                else:
                    # Use same ID of previous position
                    rois = roifile.roiread(rois_filepath)
                    if not isinstance(rois, list):
                        rois = [rois]
                    self.IDsToRoisMapper = {
                        ID: rois[i]
                        for i, ID in enumerate(self.IDsToRoisMapper.keys())
                    }

                self.logger.log('Generating segm mask from ROIs...')
                segm_data = myutils.from_imagej_rois_to_segm_data(
                    TZYX_shape, self.IDsToRoisMapper, self.rescaleRoisSizes, 
                    self.repeatRoisZslicesRange
                ) 
                
                segm_filepath = (rois_filepath
                    .replace('imagej_rois', 'segm')
                    .replace('.zip', '.npz')
                    .replace('.roi', '.npz')
                )
                self.logger.log(f'Saving segm mask to "{segm_filepath}"...')
                io.savez_compressed(segm_filepath, segm_data)
        
        self.signals.finished.emit(self)
                
        
class ToImajeJroiWorker(BaseWorkerUtil):
    def __init__(self, mainWin):
        super().__init__(mainWin)
        
    @worker_exception_handler
    def run(self):
        from roifile import ImagejRoi, roiwrite

        debugging = False
        expPaths = self.mainWin.expPaths
        tot_exp = len(expPaths)
        self.signals.initProgressBar.emit(0)
        for i, (exp_path, pos_foldernames) in enumerate(expPaths.items()):
            self.errors = {}
            tot_pos = len(pos_foldernames)

            abort = self.emitSelectSegmFiles(exp_path, pos_foldernames)
            if abort:
                self.signals.finished.emit(self)
                return
            
            for p, pos in enumerate(pos_foldernames):
                if self.abort:
                    self.signals.finished.emit(self)
                    return

                self.logger.log(
                    f'Processing experiment n. {i+1}/{tot_exp}, '
                    f'{pos} ({p+1}/{tot_pos})'
                )

                images_path = os.path.join(exp_path, pos, 'Images')
                endFilenameSegm = self.mainWin.endFilenameSegm
                ls = myutils.listdir(images_path)
                
                files_path = [
                    os.path.join(images_path, f) for f in ls 
                    if f.endswith(f'{endFilenameSegm}.npz')
                ]
                
                if not files_path:
                    self.logger.log(
                        '[WARNING]: The following Position folder does not '
                        f'contain any file ending with {endFilenameSegm}. '
                        f'Skipping it. "{os.path.join(exp_path, pos)}")'
                    )
                    continue
                
                file_path = files_path[0]
                
                posData = load.loadData(file_path, '')

                self.signals.sigUpdatePbarDesc.emit(f'Processing {posData.pos_path}')

                posData.getBasenameAndChNames()
                posData.buildPaths()

                posData.loadOtherFiles(
                    load_segm_data=True,
                    load_metadata=True,
                    end_filename_segm=endFilenameSegm
                )
    
                if posData.SizeT > 1:
                    rois = []
                    max_ID = posData.segm_data.max()
                    for t, lab in enumerate(posData.segm_data):
                        rois_t = myutils.from_lab_to_imagej_rois(
                            lab, ImagejRoi, t=t, SizeT=posData.SizeT, 
                            max_ID=max_ID
                        )
                        rois.extend(rois_t)
                else:
                    rois = myutils.from_lab_to_imagej_rois(
                        posData.segm_data, ImagejRoi
                    )

                roi_filepath = posData.segm_npz_path.replace('.npz', '.zip')
                roi_filepath = roi_filepath.replace('_segm', '_imagej_rois')

                try:
                    os.remove(roi_filepath)
                except Exception as e:
                    pass

                roiwrite(roi_filepath, rois)
                        
        self.signals.finished.emit(self)


class ToSymDivWorker(QObject):
    progressBar = Signal(int, int, float)

    def __init__(self, mainWin):
        QObject.__init__(self)
        self.signals = signals()
        self.abort = False
        self.logger = workerLogger(self.signals.progress)
        self.mutex = QMutex()
        self.waitCond = QWaitCondition()
        self.mainWin = mainWin

    def emitSelectSegmFiles(self, exp_path, pos_foldernames):
        self.mutex.lock()
        self.signals.sigSelectSegmFiles.emit(exp_path, pos_foldernames)
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()
        return self.abort

    @worker_exception_handler
    def run(self):
        debugging = False
        expPaths = self.mainWin.expPaths
        tot_exp = len(expPaths)
        self.signals.initProgressBar.emit(0)
        for i, (exp_path, pos_foldernames) in enumerate(expPaths.items()):
            self.errors = {}
            self.missingAnnotErrors = {}
            tot_pos = len(pos_foldernames)
            self.allPosDataInputs = []
            posDatas = []
            self.logger.log('-'*30)
            expFoldername = os.path.basename(exp_path)

            abort = self.emitSelectSegmFiles(exp_path, pos_foldernames)
            if abort:
                self.signals.finished.emit(self)
                return

            self.signals.initProgressBar.emit(len(pos_foldernames))
            for p, pos in enumerate(pos_foldernames):
                if self.abort:
                    self.signals.finished.emit(self)
                    return

                self.logger.log(
                    f'Processing experiment n. {i+1}/{tot_exp}, '
                    f'{pos} ({p+1}/{tot_pos})'
                )

                pos_path = os.path.join(exp_path, pos)
                images_path = os.path.join(pos_path, 'Images')
                basename, chNames = myutils.getBasenameAndChNames(
                    images_path, useExt=('.tif', '.h5')
                )

                self.signals.sigUpdatePbarDesc.emit(f'Loading {pos_path}...')

                # Use first found channel, it doesn't matter for metrics
                for chName in chNames:
                    file_path = myutils.getChannelFilePath(images_path, chName)
                    if file_path:
                        break
                else:
                    raise FileNotFoundError(
                        f'None of the channels "{chNames}" were found in the path '
                        f'"{images_path}".'
                    )

                # Load data
                posData = load.loadData(file_path, chName)
                posData.getBasenameAndChNames(useExt=('.tif', '.h5'))

                posData.loadOtherFiles(
                    load_segm_data=False,
                    load_acdc_df=True,
                    load_metadata=True,
                    loadSegmInfo=True
                )

                posDatas.append(posData)

                self.allPosDataInputs.append({
                    'file_path': file_path,
                    'chName': chName
                })
            
            # Iterate pos and calculate metrics
            numPos = len(self.allPosDataInputs)
            for p, posDataInputs in enumerate(self.allPosDataInputs):
                file_path = posDataInputs['file_path']
                chName = posDataInputs['chName']

                posData = load.loadData(file_path, chName)

                self.signals.sigUpdatePbarDesc.emit(f'Processing {posData.pos_path}')

                posData.getBasenameAndChNames(useExt=('.tif', '.h5'))
                posData.buildPaths()
                posData.loadImgData()

                posData.loadOtherFiles(
                    load_segm_data=False,
                    load_acdc_df=True,
                    end_filename_segm=self.mainWin.endFilenameSegm
                )
                if not posData.acdc_df_found:
                    relPath = (
                        f'...{os.sep}{expFoldername}'
                        f'{os.sep}{posData.pos_foldername}'
                    )
                    self.logger.log(
                        f'WARNING: Skipping "{relPath}" '
                        f'because acdc_output.csv file was not found.'
                    )
                    self.missingAnnotErrors[relPath] = (
                        f'<br>FileNotFoundError: the Positon "{relPath}" '
                        'does not have the <code>acdc_output.csv</code> file.<br>')
                    
                    continue
                
                acdc_df_filename = os.path.basename(posData.acdc_output_csv_path)
                self.logger.log(
                    'Loaded path:\n'
                    f'ACDC output file name: "{acdc_df_filename}"'
                )

                self.logger.log('Building tree...')
                try:
                    tree = core.LineageTree(posData.acdc_df)
                    error = tree.build()
                    if isinstance(error, KeyError):
                        self.logger.log(str(error))
                        
                        self.logger.log(
                            'WARNING: Annotations missing in '
                            f'"{posData.acdc_output_csv_path}"'
                        )
                        self.missingAnnotErrors[acdc_df_filename] = str(error)
                        continue
                    elif error is not None:
                        raise error
                    posData.acdc_df = tree.df
                except Exception as error:
                    traceback_format = traceback.format_exc()
                    self.logger.log(traceback_format)
                    self.errors[error] = traceback_format
                
                try:
                    posData.acdc_df.to_csv(posData.acdc_output_csv_path)
                except PermissionError:
                    traceback_str = traceback.format_exc()
                    self.mutex.lock()
                    self.signals.sigPermissionError.emit(
                        traceback_str, posData.acdc_output_csv_path
                    )
                    self.waitCond.wait(self.mutex)
                    self.mutex.unlock()
                    posData.acdc_df.to_csv(posData.acdc_output_csv_path)
                
                self.signals.progressBar.emit(1)
                
        self.signals.finished.emit(self)

class AlignWorker(BaseWorkerUtil):
    sigAborted = Signal()
    sigAskUseSavedShifts = Signal(str, str)
    sigAskSelectChannel = Signal(list)

    def __init__(self, mainWin):
        super().__init__(mainWin)
    
    def emitAskUseSavedShifts(self, expPath, basename):
        self.mutex.lock()
        self.sigAskUseSavedShifts.emit(expPath, basename)
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()
        return self.abort
    
    def emitAskSelectChannel(self, channels):
        self.mutex.lock()
        self.sigAskSelectChannel.emit(channels)
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()
        return self.abort

    @worker_exception_handler
    def run(self):
        expPaths = self.mainWin.expPaths
        tot_exp = len(expPaths)
        self.signals.initProgressBar.emit(0)
        for i, (exp_path, pos_foldernames) in enumerate(expPaths.items()):
            self.errors = {}
            tot_pos = len(pos_foldernames)

            shiftsFound = False
            for pos in pos_foldernames:
                images_path = os.path.join(exp_path, pos, 'Images')
                ls = myutils.listdir(images_path)
                for file in ls:
                    if file.endswith('align_shift.npy'):
                        shiftsFound = True
                        basename, chNames = myutils.getBasenameAndChNames(
                            images_path, useExt=('.tif', '.h5')
                        )
                        break
                if shiftsFound:
                    break
            
            savedShiftsHow = None
            if shiftsFound:
                basename_ch0 = f'{basename}{chNames[0]}_'
                abort = self.emitAskUseSavedShifts(exp_path, basename_ch0)
                if abort:
                    self.sigAborted.emit()
                    return

                savedShiftsHow = self.savedShiftsHow

            self.signals.initProgressBar.emit(len(pos_foldernames))
            for p, pos in enumerate(pos_foldernames):
                if self.abort:
                    self.sigAborted.emit()
                    return

                self.logger.log('*'*40)
                self.logger.log(
                    f'Processing experiment n. {i+1}/{tot_exp}, '
                    f'{pos} ({p+1}/{tot_pos})'
                )

                pos_path = os.path.join(exp_path, pos)
                images_path = os.path.join(pos_path, 'Images')
                basename, chNames = myutils.getBasenameAndChNames(
                    images_path, useExt=('.tif', '.h5')
                )

                self.signals.sigUpdatePbarDesc.emit(f'Loading {pos_path}...')

                if p == 0:
                    self.logger.log(f'Asking to select reference channel...')
                    abort = self.emitAskSelectChannel(chNames)
                    if abort:
                        self.sigAborted.emit()
                        return
                    chName = self.chName
                
                file_path = myutils.getChannelFilePath(images_path, chName)

                # Load data
                posData = load.loadData(file_path, chName)
                posData.getBasenameAndChNames(useExt=('.tif', '.h5'))
                posData.buildPaths()
                posData.loadImgData()

                posData.loadOtherFiles(
                    load_segm_data=False, 
                    load_shifts=True,
                    loadSegmInfo=True
                )

                if posData.img_data.ndim == 4:
                    align_func = core.align_frames_3D
                    if posData.segmInfo_df is None:
                        raise FileNotFoundError(
                            'To align 4D data you need to select which z-slice '
                            'you want to use for alignment. Please run the module '
                            '`Launch data prep module...` before aligning the '
                            'frames. (z-slice info MISSING from position '
                            f'"{posData.relPath}")'
                        )
                    df = posData.segmInfo_df.loc[posData.filename]
                    zz = df['z_slice_used_dataPrep'].to_list()
                elif posData.img_data.ndim == 3:
                    align_func = core.align_frames_2D
                    zz = None
                
                useSavedShifts = (
                    savedShiftsHow == 'use_saved_shifts'
                    and posData.loaded_shifts is not None
                )
                if useSavedShifts:
                    user_shifts = posData.loaded_shifts
                else:
                    user_shifts = None
                
                if savedShiftsHow == 'rever_alignment':
                    if posData.loaded_shifts is None:
                        self.logger.log(
                            f'WARNING: Cannot revert alignment in "{posData.relPath}" '
                            'since it is missing previously computed shifts. '
                            'Skipping this positon.'
                        )
                        continue
                    
                    # Revert alignment and save selected channel
                    for chName in chNames:
                        self.logger.log(
                            f'Reverting alignment on "{chName}"...'
                        )
                        if chName == posData.user_ch_name:
                            data = posData.img_data
                        else:
                            file_path = myutils.getChannelFilePath(
                                images_path, chName
                            )
                            data = load.load_image_file(file_path)
                        
                        self.signals.sigInitInnerPbar.emit(len(data)-1)
                        revertedData = core.revert_alignment(
                            posData.loaded_shifts, data, 
                            sigPyqt=self.signals.sigUpdateInnerPbar
                        )
                        self.logger.log(
                            f'Saving "{chName}"...'
                        )
                        self.signals.sigInitInnerPbar.emit(0)
                        self.saveAlignedData(
                            revertedData, images_path, posData.basename, 
                            chName, self.revertedAlignEndname,
                            ext=posData.ext
                        )
                        del revertedData, data
                else:
                    for chName in chNames:
                        self.logger.log(
                            f'Aligning "{chName}"...'
                        )
                        if chName == posData.user_ch_name:
                            data = posData.img_data
                        else:
                            file_path = myutils.getChannelFilePath(
                                images_path, chName
                            )
                            data = load.load_image_file(file_path)
                        self.signals.sigInitInnerPbar.emit(len(data)-1)
                        
                        alignedImgData, shifts = align_func(
                            data, slices=zz, user_shifts=user_shifts,
                            sigPyqt=self.signals.sigUpdateInnerPbar
                        )
                        self.logger.log(f'Saving "{chName}"...')
                        np.save(posData.align_shifts_path, shifts)
                        
                        self.signals.sigInitInnerPbar.emit(0)
                        self.saveAlignedData(
                            alignedImgData, images_path, posData.basename, 
                            chName, '', ext=posData.non_aligned_ext
                        )
                        self.saveAlignedData(
                            alignedImgData, images_path, posData.basename, 
                            chName, 'aligned', ext='.npz'
                        )
                        del alignedImgData, data
                
        self.signals.finished.emit(self)
    
    def saveAlignedData(
            self, data, imagesPath, basename, chName, endname, ext='.tif'
        ):
        if endname:
            newFilename = f'{basename}{chName}_{endname}{ext}'
        else:
            newFilename = f'{basename}{chName}{ext}'
        
        filePath = os.path.join(imagesPath, newFilename)

        if ext == '.tif':
            SizeT = data.shape[0]
            SizeZ = 1
            if data.ndim == 4:
                SizeZ = data.shape[1]
            myutils.to_tiff(filePath, data)
        elif ext == '.npz':
            io.savez_compressed(filePath, data)
        elif ext == '.h5':
            load.save_to_h5(filePath, data)

class ToObjCoordsWorker(BaseWorkerUtil):
    def __init__(self, mainWin):
        super().__init__(mainWin)
        
    @worker_exception_handler
    def run(self):
        debugging = False
        expPaths = self.mainWin.expPaths
        tot_exp = len(expPaths)
        self.signals.initProgressBar.emit(0)
        for i, (exp_path, pos_foldernames) in enumerate(expPaths.items()):
            self.errors = {}
            tot_pos = len(pos_foldernames)

            abort = self.emitSelectSegmFiles(exp_path, pos_foldernames)
            if abort:
                self.signals.finished.emit(self)
                return
            
            for p, pos in enumerate(pos_foldernames):
                if self.abort:
                    self.signals.finished.emit(self)
                    return

                self.logger.log(
                    f'Processing experiment n. {i+1}/{tot_exp}, '
                    f'{pos} ({p+1}/{tot_pos})'
                )

                images_path = os.path.join(exp_path, pos, 'Images')
                endFilenameSegm = self.mainWin.endFilenameSegm
                ls = myutils.listdir(images_path)
                file_path = [
                    os.path.join(images_path, f) for f in ls 
                    if f.endswith(f'{endFilenameSegm}.npz')
                ][0]
                
                posData = load.loadData(file_path, '')

                self.signals.sigUpdatePbarDesc.emit(f'Processing {posData.pos_path}')

                posData.getBasenameAndChNames()
                posData.buildPaths()

                posData.loadOtherFiles(
                    load_segm_data=True,
                    load_metadata=True,
                    end_filename_segm=endFilenameSegm
                )

                if posData.SizeT == 1:
                    posData.segm_data = posData.segm_data[np.newaxis]
                
                dfs = []
                n_frames = len(posData.segm_data)
                self.signals.initProgressBar.emit(n_frames)
                for frame_i, lab in enumerate(posData.segm_data):
                    df_coords_i = myutils.from_lab_to_obj_coords(lab)
                    dfs.append(df_coords_i)
                    self.signals.progressBar.emit(1)
                df_filepath = posData.segm_npz_path.replace('.npz', '.csv')
                df_filepath = df_filepath.replace('_segm', '_objects_coordinates')

                keys = list(range(len(posData.segm_data)))
                df = pd.concat(dfs, keys=keys, names=['frame_i'])
                
                self.signals.initProgressBar.emit(0)
                df.to_csv(df_filepath)

        self.signals.finished.emit(self)

class EditMetadataWorker(BaseWorkerUtil):
    sigAskEditMetadata = Signal(object, object)

    def __init__(self, mainWin):
        super().__init__(mainWin)
        # Set by the main thread in the slot connected to sigAskEditMetadata
        self.newMetadata = None
        self.numEditedFiles = 0

    def _scanMetadata(self, expPaths):
        scannedMetadata = {}
        missingMetadataPaths = []
        tot_pos = sum(len(pos_foldernames) for pos_foldernames in expPaths.values())
        self.signals.initProgressBar.emit(tot_pos)
        self.signals.sigUpdatePbarDesc.emit('Scanning metadata files...')
        for exp_path, pos_foldernames in expPaths.items():
            for pos in pos_foldernames:
                if self.abort:
                    return None, None

                images_path = os.path.join(exp_path, pos, 'Images')
                metadata_csv_path = load.get_metadata_csv_filepath(images_path)
                if metadata_csv_path is None:
                    self.logger.log(
                        f'[WARNING]: metadata.csv file not found in '
                        f'"{images_path}"'
                    )
                    missingMetadataPaths.append(images_path)
                    self.signals.progressBar.emit(1)
                    continue

                self.logger.log(f'Reading "{metadata_csv_path}"...')
                df_metadata = load.read_metadata_csv(metadata_csv_path)
                scannedMetadata[metadata_csv_path] = (
                    load.get_editable_metadata_values(df_metadata)
                )
                self.signals.progressBar.emit(1)

        return scannedMetadata, missingMetadataPaths

    def _saveMetadataCsv(self, df_metadata, metadata_csv_path):
        while True:
            try:
                df_metadata.to_csv(metadata_csv_path)
                return
            except PermissionError:
                traceback_str = traceback.format_exc()
                self.mutex.lock()
                self.signals.sigPermissionError.emit(
                    traceback_str, metadata_csv_path
                )
                self.waitCond.wait(self.mutex)
                self.mutex.unlock()

    def _updateMetadataCsv(self, metadata_csv_path, newMetadata):
        df_metadata = load.read_metadata_csv(metadata_csv_path)
        for key in load.EDITABLE_METADATA_KEYS:
            df_metadata.at[key, 'values'] = newMetadata[key]

        additionalValues = newMetadata['additionalValues']
        for key, value in additionalValues.items():
            df_metadata.at[key, 'values'] = value

        # Remove custom fields that the user removed from the dialog
        idx_to_drop = [
            key for key in df_metadata.index
            if key.startswith('__') and key not in additionalValues
        ]
        df_metadata = df_metadata.drop(idx_to_drop)

        self._saveMetadataCsv(df_metadata, metadata_csv_path)

    @worker_exception_handler
    def run(self):
        expPaths = self.mainWin.expPaths

        # 1. Scan metadata files of all selected Positions
        scannedMetadata, missingMetadataPaths = self._scanMetadata(expPaths)
        if self.abort:
            self.signals.finished.emit(self)
            return

        # 2. Ask (in main thread) the new metadata to apply
        self.mutex.lock()
        self.sigAskEditMetadata.emit(scannedMetadata, missingMetadataPaths)
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()
        if self.abort or self.newMetadata is None:
            self.abort = True
            self.signals.finished.emit(self)
            return

        # 3. Write new metadata to every metadata.csv file
        self.signals.initProgressBar.emit(len(scannedMetadata))
        self.signals.sigUpdatePbarDesc.emit('Saving metadata files...')
        for metadata_csv_path in scannedMetadata.keys():
            if self.abort:
                self.signals.finished.emit(self)
                return

            self.logger.log(f'Updating "{metadata_csv_path}"...')
            self._updateMetadataCsv(metadata_csv_path, self.newMetadata)
            self.numEditedFiles += 1
            self.signals.progressBar.emit(1)

        self.signals.finished.emit(self)

class Stack2DsegmTo3Dsegm(BaseWorkerUtil):
    sigAskAppendName = Signal(str, list)
    sigAborted = Signal()

    def __init__(self, mainWin, SizeZ):
        super().__init__(mainWin)
        self.SizeZ = SizeZ

    @worker_exception_handler
    def run(self):
        debugging = False
        expPaths = self.mainWin.expPaths
        tot_exp = len(expPaths)
        self.signals.initProgressBar.emit(0)
        for i, (exp_path, pos_foldernames) in enumerate(expPaths.items()):
            self.errors = {}
            tot_pos = len(pos_foldernames)

            self.mainWin.infoText = f'Select <b>2D segmentation file to stack</b>'
            abort = self.emitSelectSegmFiles(exp_path, pos_foldernames)
            if abort:
                self.sigAborted.emit()
                return
            
            # Ask appendend name
            self.mutex.lock()
            self.sigAskAppendName.emit(
                self.mainWin.endFilenameSegm, self.mainWin.existingSegmEndNames
            )
            self.waitCond.wait(self.mutex)
            self.mutex.unlock()
            if self.abort:
                self.sigAborted.emit()
                return

            appendedName = self.appendedName
            self.signals.initProgressBar.emit(len(pos_foldernames))
            for p, pos in enumerate(pos_foldernames):
                if self.abort:
                    self.sigAborted.emit()
                    return

                self.logger.log(
                    f'Processing experiment n. {i+1}/{tot_exp}, '
                    f'{pos} ({p+1}/{tot_pos})'
                )

                images_path = os.path.join(exp_path, pos, 'Images')
                endFilenameSegm = self.mainWin.endFilenameSegm
                ls = myutils.listdir(images_path)
                file_path = [
                    os.path.join(images_path, f) for f in ls 
                    if f.endswith(f'{endFilenameSegm}.npz')
                ][0]
                
                posData = load.loadData(file_path, '')

                self.signals.sigUpdatePbarDesc.emit(f'Processing {posData.pos_path}')

                posData.getBasenameAndChNames()
                posData.buildPaths()

                posData.loadOtherFiles(
                    load_segm_data=True,
                    load_acdc_df=True,
                    load_metadata=True,
                    end_filename_segm=endFilenameSegm
                )
                if posData.segm_data.ndim == 2:
                    posData.segm_data = posData.segm_data[np.newaxis]
                
                self.logger.log('Stacking 2D into 3D objects...')
                
                numFrames = len(posData.segm_data)
                self.signals.sigInitInnerPbar.emit(numFrames)
                T, Y, X = posData.segm_data.shape
                newShape = (T, self.SizeZ, Y, X)
                segmData2D = np.zeros(newShape, dtype=np.uint32)
                for frame_i, lab in enumerate(posData.segm_data):
                    stacked_lab = core.stack_2Dlab_to_3D(lab, self.SizeZ)
                    segmData2D[frame_i] = stacked_lab

                    self.signals.sigUpdateInnerPbar.emit(1)

                self.logger.log('Saving stacked 3D segmentation file...')
                segmFilename, ext = os.path.splitext(posData.segm_npz_path)
                newSegmFilepath = f'{segmFilename}_{appendedName}.npz'
                segmData2D = np.squeeze(segmData2D)
                io.savez_compressed(newSegmFilepath, segmData2D)
                
                self.signals.progressBar.emit(1)

        self.signals.finished.emit(self)

class MigrateUserProfileWorker(QObject):
    finished = Signal(object)
    critical = Signal(object)
    progress = Signal(str)
    debug = Signal(object)

    def __init__(self, src_path, dst_path, acdc_folders):
        QObject.__init__(self)
        self.signals = signals()
        self.src_path = src_path
        self.dst_path = dst_path
        self.acdc_folders = acdc_folders
    
    @worker_exception_handler
    def run(self):
        import shutil
        from . import models_path

        self.progress.emit(
            'Migrating user profile data from '
            f'"{self.src_path}" to "{self.dst_path}"...'
        )
        acdc_folders = self.acdc_folders
        self.signals.initProgressBar.emit(2*len(acdc_folders))
        dst_folder = os.path.basename(self.dst_path)
        folders_to_remove = []
        for acdc_folder in acdc_folders:
            if acdc_folder == dst_folder:
                # Skip the destination folder that would be picked up if the 
                # user called it with acdc at the start of the name
                self.signals.progressBar.emit(2)
                continue
            src = os.path.join(self.src_path, acdc_folder)
            dst = os.path.join(self.dst_path, acdc_folder)
            self.progress.emit(f'Copying {src} to {dst}...')
            files_failed_move = copy_or_move_tree(
                src, dst, copy=False,
                sigInitPbar=self.signals.sigInitInnerPbar, 
                sigUpdatePbar=self.signals.sigUpdateInnerPbar
            )
            folders_to_remove.append(src)
            self.signals.progressBar.emit(1)
        
        for to_remove in folders_to_remove:
            try:
                self.progress.emit(f'Removing "{to_remove}"...')
                shutil.rmtree(to_remove)
            except Exception as err:
                self.progress.emit(
                    '--------------------------------------------------------\n'
                    f'[WARNING]: Removal of the folder "{to_remove}" failed. '
                    'Please remove manually.\n'
                    '--------------------------------------------------------'
                )
            finally:
                self.signals.progressBar.emit(1)
        
        # Update model's paths
        load.migrate_models_paths(self.dst_path)        
        
        # Store user profile data folder path
        from . import user_profile_path_txt
        os.makedirs(os.path.dirname(user_profile_path_txt), exist_ok=True)
        with open(user_profile_path_txt, 'w') as txt:
            txt.write(self.dst_path)
        
        self.finished.emit(self)

class DelObjectsOutsideSegmROIWorker(QObject):
    finished = Signal(object)
    critical = Signal(object)
    progress = Signal(str)
    debug = Signal(object)

    def __init__(
            self, 
            segm_roi_endname: os.PathLike, 
            segm_data: np.ndarray,
            images_path: os.PathLike
        ):
        QObject.__init__(self)
        self.signals = signals()
        self.segm_roi_endname = segm_roi_endname
        self.segm_data = segm_data
        self.images_path = images_path
        
    @worker_exception_handler
    def run(self):
        segm_roi_endname = self.segm_roi_endname
        segm_roi_filepath, _ = load.get_path_from_endname(
            segm_roi_endname, self.images_path
        )
        self.progress.emit(f'Loading segmentation file "{segm_roi_filepath}"...')
        segm_roi_data = load.load_image_file(segm_roi_filepath)
        
        self.progress.emit(f'Deleting objects outside of selected ROIs...')
        cleared_segm_data, delIDs = transformation.del_objs_outside_segm_roi(
            segm_roi_data, self.segm_data
        )
        
        self.finished.emit((self, cleared_segm_data, delIDs))

class ConcatSpotmaxDfsWorker(BaseWorkerUtil):
    sigAborted = Signal()
    sigAskFolder = Signal(str)
    sigSetMeasurements = Signal(object)
    sigAskAppendName = Signal(str, list)

    def __init__(self, mainWin, format='CSV'):
        super().__init__(mainWin)
        if format.startswith('CSV'):
            self._final_ext = '.csv'
        elif format.startswith('XLS'):
            self._final_ext = '.xlsx'
        self.acdcOutputEndname = None
    
    def emitSetMeasurements(self, kwargs):
        self.mutex.lock()
        self.sigSetMeasurements.emit(kwargs)
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()
    
    def emitAskAppendName(self, allPos_spotmax_df_basename):
        # Ask appendend name
        self.mutex.lock()
        self.sigAskAppendName.emit(allPos_spotmax_df_basename, [])
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()

    def emitAskCopyCca(self, images_path):
        self.mutex.lock()
        self.signals.sigAskCopyCca.emit(images_path)
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()
    
    def setAcdcOutputEndname(self, acdcOutputEndname):
        self.acdcOutputEndname = acdcOutputEndname
    
    def getAcdcDf(self, images_path):
        if self.acdcOutputEndname is None:
            return
        
        for file in myutils.listdir(images_path):
            if not file.endswith(self.acdcOutputEndname):
                continue
            
            filepath = os.path.join(images_path, file)
            acdc_df = pd.read_csv(filepath, index_col=['frame_i', 'Cell_ID'])
            return acdc_df
    
    def copyCcaColsFromAcdcDf(self, df, acdc_df, debug=False):
        if acdc_df is None:
            return df
        
        if debug:
            printl(acdc_df.columns.to_list(), pretty=True)
        
        idx = df.index.intersection(acdc_df.index)
        for col in cca_df_colnames:
            if col not in acdc_df.columns:
                continue
        
            if col not in self.selectedColumns:
                continue
            
            df.loc[idx, col] = acdc_df.loc[idx, col]
        
        for col in lineage_tree_cols:
            if col not in acdc_df.columns:
                continue
            
            if col not in self.selectedColumns:
                continue
            
            df.loc[idx, col] = acdc_df.loc[idx, col]
        
        for col in default_annot_df.keys():
            if col not in acdc_df.columns:
                continue
            
            if col not in self.selectedColumns:
                continue
            
            df.loc[idx, col] = acdc_df.loc[idx, col]
        
        for col in self.selectedColumns:
            if col not in acdc_df.columns:
                continue
            
            df.loc[idx, col] = acdc_df.loc[idx, col]
            
            if debug and col == 'cell_vol_fl':
                printl(df[[col]])
        
        return df
    
    def emitAskFolderWhereToSaveMultiExp(self):
        self.mutex.lock()
        self.sigAskFolder.emit('')
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()
        if self.abort:
            self.sigAborted.emit()
            return

        return self.allExpSaveFolder
    
    def askSelectMeasurements(self, exp_path, posFoldernames):
        acdc_dfs = []
        keys = []
        for p, pos in enumerate(posFoldernames):
            if self.abort:
                self.sigAborted.emit()
                return False

            images_path = os.path.join(exp_path, pos, 'Images')
            acdc_df = self.getAcdcDf(images_path)
            if acdc_df is None:
                continue
            
            acdc_dfs.append(acdc_df)
            keys.append(pos)
        
        if not acdc_dfs:
            return True
        
        acdc_df_allpos = pd.concat(
            acdc_dfs, keys=keys, names=['Position_n', 'frame_i', 'Cell_ID']
        )
        acdc_df_allpos['experiment_folderpath'] = exp_path
        basename, chNames = myutils.getBasenameAndChNames(
            images_path, useExt=('.tif', '.h5')
        )
        df_metadata = load.load_metadata_df(images_path)
        SizeZ = df_metadata.at['SizeZ', 'values']
        SizeZ = int(float(SizeZ))
        existing_colnames = acdc_df_allpos.columns
        isSegm3D = any([col.endswith('3D') for col in existing_colnames])
        
        kwargs = {
            'loadedChNames': chNames, 
            'notLoadedChNames': [],
            'isZstack': SizeZ > 1,
            'isSegm3D': isSegm3D,
            'existing_colnames': existing_colnames
        }
        self.emitSetMeasurements(kwargs)
        if self.abort:
            self.sigAborted.emit()
            return False
        
        return True
    
    @worker_exception_handler
    def run(self):
        from spotmax import DFs_FILENAMES, DF_REF_CH_FILENAME
        from spotmax.utils import get_runs_num_and_desc
        import spotmax.io
        
        self.selectedColumns = None
        debugging = False
        expPaths = self.mainWin.expPaths
        tot_exp = len(expPaths)
        self.signals.initProgressBar.emit(0)
        spotmax_dfs_spots_allexp = defaultdict(lambda: defaultdict(list))
        spotmax_dfs_aggr_allexp = defaultdict(lambda: defaultdict(list))
        ref_ch_dfs_allexp = defaultdict(lambda: defaultdict(list))
        runNumberAlreadyAsked = False
        copyFromCcaAlreadyAsked = False
        for i, (exp_path, pos_foldernames) in enumerate(expPaths.items()):
            self.errors = {}
            tot_pos = len(pos_foldernames)
            
            all_runs = get_runs_num_and_desc(
                exp_path, pos_foldernames=pos_foldernames
            )
            if not all_runs:
                self.logger.log(
                    '[WARNING] The following experiment does not contain '
                    f'valid spotMAX output files. Skipping it. "{exp_path}"'
                )
                continue
            
            if not runNumberAlreadyAsked:
                abort = self.emitSelectSpotmaxRun(
                    exp_path, pos_foldernames, all_runs, 
                    infoText=' to combine',
                    allowSingleSelection=True, 
                    multiSelection=False
                )
                if abort:
                    self.sigAborted.emit()
                    return
                runNumberAlreadyAsked = True
            
            selectedSpotmaxRuns = self.mainWin.selectedSpotmaxRuns

            self.signals.initProgressBar.emit(len(pos_foldernames))
            dfs_spots = defaultdict(list)
            dfs_aggr = defaultdict(list)
            dfs_ref_ch = defaultdict(list)
            pos_runs = defaultdict(list)
            pos_runs_ref_ch = defaultdict(list)
            pos_ini_filepaths = {}
            for p, pos in enumerate(pos_foldernames):
                if self.abort:
                    self.sigAborted.emit()
                    return
                
                pos_path = os.path.join(exp_path, pos)
                spotmax_output_path = os.path.join(pos_path, 'spotMAX_output')
                
                if not os.path.exists(spotmax_output_path):
                    self.logger.log(
                        '[WARNING] The following Position folder does not contain '
                        f'valid spotMAX output files. Skipping it. "{pos_path}"'
                    )
                    continue
                
                images_path = os.path.join(exp_path, pos, 'Images')
                
                if not copyFromCcaAlreadyAsked:
                    self.emitAskCopyCca(images_path)
                    if self.abort:
                        self.sigAborted.emit()
                        return
                    
                    self.askSelectMeasurements(exp_path, pos_foldernames)
                    if self.abort:
                        return  
                    copyFromCcaAlreadyAsked = True            
                    
                acdc_df = self.getAcdcDf(images_path)
                
                self.logger.log(
                    f'Processing experiment n. {i+1}/{tot_exp}, '
                    f'{pos} ({p+1}/{tot_pos})'
                )

                
                for run_desc in selectedSpotmaxRuns:
                    run, desc = run_desc.split('_...')
                    ini_filename = f'{run}_analysis_parameters{desc}.ini'
                    ini_filepath = os.path.join(
                        spotmax_output_path, ini_filename
                    )
                    if not os.path.exists(ini_filepath):
                        self.logger.log(
                            '[WARNING] The following Position folder does not contain '
                            f'the spotMAX output file for run number {run}. '
                            f'Skipping it. "{pos_path}"'
                        )
                        continue
                        
                    pos_ini_filepaths[(run, desc)] = ini_filepath
                    for _, pattern_filename in DFs_FILENAMES.items():
                        run_filename = pattern_filename.replace('*rn*', run)
                        run_filename = run_filename.replace('*desc*', desc)
                        aggr_filename = f'{run_filename}_aggregated.csv'
                        aggr_filepath = os.path.join(
                            spotmax_output_path, aggr_filename
                        )
                        if not os.path.exists(aggr_filepath):
                            continue                        
                        
                        df_spots_filename = f'{run_filename}.h5'
                        spots_filepath = os.path.join(
                            spotmax_output_path, df_spots_filename
                        )
                        ext_spots = '.h5'
                        if not os.path.exists(spots_filepath):
                            df_spots_filename = f'{run_filename}.csv'
                            spots_filepath = os.path.join(
                                spotmax_output_path, df_spots_filename
                            )
                            ext_spots = '.csv'
                        
                        if not os.path.exists(spots_filepath):
                            continue
                        
                        analysis_step = re.findall(
                            r'\*rn\*(.*)\*desc\*', pattern_filename
                        )[0]
                        key = (run, analysis_step, desc, ext_spots)
                        try:
                            df_spots = spotmax.io.load_spots_table(
                                spotmax_output_path, df_spots_filename
                            ).reset_index().set_index(['frame_i', 'Cell_ID'])
                            df_spots = self.copyCcaColsFromAcdcDf(
                                df_spots, acdc_df, debug=False
                            )
                            df_spots = (
                                df_spots.reset_index()
                                .set_index(['frame_i', 'Cell_ID', 'spot_id'])
                            )
                            dfs_spots[key].append(df_spots)
                        except Exception as err:
                            self.logger.log(str(err), level='ERROR')
                            self.logger.log(
                                'WARNING: Error when reading single-spots '
                                'tables (possibly because there are no spots). '
                                'Skipping this Position.', 
                                level='WARNING'
                            )
                            pass
                        
                        df_aggregated = pd.read_csv(
                            aggr_filepath, index_col=['frame_i', 'Cell_ID']
                        )
                        df_aggregated = self.copyCcaColsFromAcdcDf(
                            df_aggregated, acdc_df
                        )
                        dfs_aggr[key].append(df_aggregated)
                        pos_runs[key].append(pos)
                    
                    ref_ch_id_text = re.findall(
                        r'\*rn\*(.*)\*desc\*', DF_REF_CH_FILENAME
                    )[0]
                    ref_ch_filename = (
                        DF_REF_CH_FILENAME.replace('*rn*', run)
                    )
                    ref_ch_filename = (
                        ref_ch_filename.replace('*desc*', desc)
                    )
                    ref_ch_filepath = os.path.join(
                        spotmax_output_path, ref_ch_filename
                    )
                    if not os.path.exists(ref_ch_filepath):
                        continue
                    
                    df_ref_ch = pd.read_csv(
                        ref_ch_filepath, index_col=['frame_i', 'Cell_ID']
                    )
                    df_ref_ch = self.copyCcaColsFromAcdcDf(df_ref_ch, acdc_df)
                    ref_ch_key = (run, ref_ch_id_text, desc)
                    dfs_ref_ch[ref_ch_key].append(df_ref_ch)
                    pos_runs_ref_ch[ref_ch_key].append(pos)

                self.signals.progressBar.emit(1)        
            
            self.signals.initProgressBar.emit(0)
            
            self.logger.log('Saving concatenated files...')
            
            allpos_folderpath = os.path.join(exp_path, 'spotMAX_multipos_output')
            os.makedirs(allpos_folderpath, exist_ok=True)
            
            exp_name = os.path.basename(exp_path)
            for key, dfs in dfs_spots.items():
                pos_keys = pos_runs[key]
                run, analysis_step, desc, ext_spots = key
                
                if ext_spots == '.csv':
                    ext_spots = self._final_ext
                filename = f'multipos_{run}{analysis_step}{desc}{ext_spots}'
                all_exp_key = filename
                df_spots_concat = spotmax.io.save_concat_dfs(
                    dfs, pos_keys, allpos_folderpath, filename, ext_spots, 
                    names=['Position_n'], return_concat_df=True
                )
                df_spots_concat['experiment_foldername'] = exp_name
                df_spots_concat['experiment_folderpath'] = exp_path
                spotmax_dfs_spots_allexp[all_exp_key]['dfs'].append(
                    df_spots_concat
                )
                spotmax_dfs_spots_allexp[all_exp_key]['keys'].append(
                    exp_path
                )
                ini_filepath = pos_ini_filepaths[(run, desc)]
                ini_filename = os.path.basename(ini_filepath)
                dst_ini_filepath = os.path.join(allpos_folderpath, ini_filename)
                if not os.path.exists(dst_ini_filepath):
                    shutil.copy2(ini_filepath, dst_ini_filepath)
                    
                spotmax_dfs_spots_allexp[all_exp_key]['ini_filepath'].append(
                    dst_ini_filepath
                )
            
            for key, dfs in dfs_aggr.items():
                pos_keys = pos_runs[key]
                run, analysis_step, desc, _ = key
                filename = (
                    f'multipos_{run}{analysis_step}{desc}'
                    f'_aggregated{self._final_ext}'
                )
                all_exp_aggr_key = filename
                df_aggr_concat = spotmax.io.save_concat_dfs(
                    dfs, pos_keys, allpos_folderpath, filename, self._final_ext, 
                    names=['Position_n'], return_concat_df=True
                )
                spotmax_dfs_aggr_allexp[all_exp_aggr_key]['dfs'].append(
                    df_aggr_concat
                )
                spotmax_dfs_aggr_allexp[all_exp_aggr_key]['keys'].append(
                    (exp_path, exp_name)
                )
            
            for key, dfs in dfs_ref_ch.items():
                run, ref_ch_id_text, desc = key
                pos_keys = pos_runs_ref_ch[key]
                filename = (
                    f'multipos_{run}{ref_ch_id_text}{desc}{self._final_ext}'
                )
                all_exp_ref_ch_key = filename
                df_ref_ch_concat = spotmax.io.save_concat_dfs(
                    dfs, pos_keys, allpos_folderpath, filename, self._final_ext,
                    names=['Position_n'], return_concat_df=True
                )
                ref_ch_dfs_allexp[all_exp_ref_ch_key]['dfs'].append(
                    df_ref_ch_concat
                )
                ref_ch_dfs_allexp[all_exp_ref_ch_key]['keys'].append(
                    (exp_path, exp_name)
                )
        
        multiexp_dst_folderpath = ''
        if len(expPaths) == 1:
            self.signals.finished.emit(self)
            return
        
        multiexp_dst_folderpath = self.emitAskFolderWhereToSaveMultiExp()
        printl(multiexp_dst_folderpath)
        if multiexp_dst_folderpath is None:
            return
        
        self.logger.log(
            f'Saving multi-experiment files to "{multiexp_dst_folderpath}"...'
        )
        names = ['experiment_folderpath', 'experiment_foldername']
        for filename, items in spotmax_dfs_spots_allexp.items():
            keys = items['keys']
            dfs = items['dfs']
            multiexp_filename = f'multiexp_{filename}'
            extension = os.path.splitext(filename)[-1]
            spotmax.io.save_concat_dfs(
                dfs, keys, multiexp_dst_folderpath, 
                multiexp_filename, 
                extension,
                names=['experiment_folderpath']
            )
            ini_filepath = items['ini_filepath'][0]
            ini_filename = os.path.basename(ini_filepath)
            dst_ini_filepath = os.path.join(
                multiexp_dst_folderpath, ini_filename
            )
            if not os.path.exists(dst_ini_filepath):
                shutil.copy2(ini_filepath, dst_ini_filepath)
            
        for filename, items in spotmax_dfs_aggr_allexp.items():
            keys = items['keys']
            dfs = items['dfs']
            printl(keys, pretty=True)
            multiexp_filename = f'multiexp_{filename}'
            extension = os.path.splitext(filename)[-1]
            spotmax.io.save_concat_dfs(
                dfs, keys, multiexp_dst_folderpath, 
                multiexp_filename, 
                extension,
                names=names
            )
        
        for filename, items in ref_ch_dfs_allexp.items():
            keys = items['keys']
            dfs = items['dfs']
            multiexp_filename = f'multiexp_{filename}'
            extension = os.path.splitext(filename)[-1]
            spotmax.io.save_concat_dfs(
                dfs, keys, multiexp_dst_folderpath, 
                multiexp_filename, 
                extension,
                names=names
            )
        
        self.signals.finished.emit(self)

class FilterObjsFromCoordsTable(BaseWorkerUtil):
    sigAskAppendName = Signal(str, list)
    sigAborted = Signal()
    sigSetColumnsNames = Signal(object, object, object)

    def __init__(self, mainWin):
        super().__init__(mainWin)

    def emitSetColumnsNames(self, columns, categories, optionalCategories):
        self.mutex.lock()
        self.sigSetColumnsNames.emit(columns, categories, optionalCategories)
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()
        return self.abort 
    
    def getColumnsCategories(
            self, df_coords, exp_path, pos_foldernames, endFilenameSegm
        ):
        columns = df_coords.columns.to_list()
        categories = ['X coord. column', 'Y coord. column']
        optionalCategories = []
        
        images_path = os.path.join(exp_path, pos_foldernames[0], 'Images')
        metadata_df = load.load_metadata_df(images_path)
        SizeT = float(metadata_df.at['SizeT', 'values'])
        SizeZ = float(metadata_df.at['SizeZ', 'values'])
        
        segmData = load.load_segm_file(
            images_path, end_name_segm_file=endFilenameSegm
        )
        
        if segmData.ndim == 4:
            categories.append('Z coord. column')
            categories.append('Frame index column')
        elif segmData.ndim == 3:
            if SizeZ > 1 and SizeT == 1:
                # 3D z-stack data
                categories.append('Z coord. column')
            else:
                optionalCategories.append('Z coord. column')
                
            if SizeT > 1:
                # 3D time-lapse
                categories.append('Frame index column')
            else:
                optionalCategories.append('Frame index column')
        else:
            optionalCategories.append('Z coord. column')
            optionalCategories.append('Frame index column')
        
        if len(pos_foldernames) > 1:
            categories.append('Position_n')
        else:
            optionalCategories.append('Position_n')
        
        return columns, categories, optionalCategories
        
    def getDfCoords(
            self, df_coords, selectedColumnsPerCategory, pos_foldername, frame_i
        ):
        pos_col = selectedColumnsPerCategory.get('Position_n', 'None')
        frame_i_col = selectedColumnsPerCategory.get(
            'Frame index column', 'None'
        )
        x_col = selectedColumnsPerCategory['X coord. column']
        y_col = selectedColumnsPerCategory['Y coord. column']
        if pos_col != 'None':
            df_coords = df_coords[df_coords[pos_col] == pos_foldername]
        if frame_i_col != 'None':
            df_coords = df_coords[df_coords[frame_i_col] == frame_i]
        
        xy_cols = [x_col, y_col]
        
        df_out = pd.DataFrame(
            index=df_coords.index, 
            data=df_coords[xy_cols].values,
            columns=['x', 'y']
        )
        z_col = selectedColumnsPerCategory.get('Z coord. column', 'None')
        if z_col != 'None':
            df_out['z'] =  df_coords[z_col]
        
        return df_out
    
    @worker_exception_handler
    def run(self):
        debugging = False
        expPaths = self.mainWin.expPaths
        tot_exp = len(expPaths)
        self.signals.initProgressBar.emit(0)
        for i, (exp_path, pos_foldernames) in enumerate(expPaths.items()):
            self.errors = {}
            tot_pos = len(pos_foldernames)

            self.mainWin.infoText = f'Select <b>segmentation file to filter</b>'
            abort = self.emitSelectSegmFiles(exp_path, pos_foldernames)
            if abort:
                self.sigAborted.emit()
                return
            endFilenameSegm = self.mainWin.endFilenameSegm
            
            self.logger.log('Asking to select the CSV table file...')
            
            cancel = self.emitSelectFile(
                exp_path, 'Select CSV table file with coordinates to filter',
                'CSV (*.csv)'
            )
            if cancel:
                self.sigAborted.emit()
                return
            
            self.logger.log(
                f'Loading table file `{self.mainWin.selectedFilepath}`..'
            )
            df_coords = pd.read_csv(self.mainWin.selectedFilepath)
            
            columns, categories, optionalCategories = self.getColumnsCategories(
                df_coords, exp_path, pos_foldernames, endFilenameSegm
            )            
            
            abort = self.emitSetColumnsNames(
                columns, categories, optionalCategories
            )
            if abort:
                self.sigAborted.emit()
                return
            
            selectedColumnsPerCategory = self.mainWin.selectedColumnsPerCategory
            
            # Ask appendend name
            self.mutex.lock()
            self.sigAskAppendName.emit(
                self.mainWin.endFilenameSegm, 
                self.mainWin.existingSegmEndNames
            )
            self.waitCond.wait(self.mutex)
            self.mutex.unlock()
            if self.abort:
                self.sigAborted.emit()
                return

            appendedName = self.appendedName
            self.signals.initProgressBar.emit(len(pos_foldernames))
            for p, pos in enumerate(pos_foldernames):
                if self.abort:
                    self.sigAborted.emit()
                    return

                self.logger.log(
                    f'Processing experiment n. {i+1}/{tot_exp}, '
                    f'{pos} ({p+1}/{tot_pos})'
                )

                images_path = os.path.join(exp_path, pos, 'Images')
                ls = myutils.listdir(images_path)
                file_path = [
                    os.path.join(images_path, f) for f in ls 
                    if f.endswith(f'{endFilenameSegm}.npz')
                ][0]
                
                posData = load.loadData(file_path, '')

                self.signals.sigUpdatePbarDesc.emit(f'Processing {posData.pos_path}')

                posData.getBasenameAndChNames()
                posData.buildPaths()

                posData.loadOtherFiles(
                    load_segm_data=True,
                    load_acdc_df=True,
                    load_metadata=True,
                    end_filename_segm=endFilenameSegm
                )
                if posData.SizeT == 1:
                    posData.segm_data = posData.segm_data[np.newaxis]
                
                self.logger.log('Filtering objects...')
                
                numFrames = len(posData.segm_data)
                self.signals.sigInitInnerPbar.emit(numFrames)
                filteredSegmData = np.zeros_like(posData.segm_data)
                for frame_i, lab in enumerate(posData.segm_data):
                    df_coords_frame_i = self.getDfCoords(
                        df_coords, selectedColumnsPerCategory, pos, frame_i
                    )
                    if df_coords_frame_i.empty:
                        num_frames_missing = len(posData.segm_data[frame_i:])
                        self.signals.sigUpdateInnerPbar.emit(num_frames_missing)
                        filteredSegmData = filteredSegmData[:frame_i]
                        break
                    
                    filtered_lab = core.filter_segm_objs_from_table_coords(
                        lab, df_coords_frame_i
                    )
                    filteredSegmData[frame_i] = filtered_lab

                    self.signals.sigUpdateInnerPbar.emit(1)

                self.logger.log('Saving filtered segmentation file...')
                segmFilename, ext = os.path.splitext(posData.segm_npz_path)
                newSegmFilepath = f'{segmFilename}_{appendedName}.npz'
                filteredSegmData = np.squeeze(filteredSegmData)
                io.savez_compressed(newSegmFilepath, filteredSegmData)
                
                self.signals.progressBar.emit(1)

        self.signals.finished.emit(self)

class ScreenRecorderWorker(QObject):
    sigGrabScreen = Signal()
    finished = Signal()

    def __init__(self, screenRecorderWin, folder_path):
        QObject.__init__(self)
        self.screenRecorderWin = screenRecorderWin
        self.folder_path = folder_path
    
    def run(self):
        for i in range(4):
            fn = f'shot_{i:03}.jpg'
            grab_path = os.path.join(self.folder_path, fn)
            screen = self.screenRecorderWin.screen()
            screenshot = screen.grabWindow(self.screenRecorderWin.winId())
            screenshot.save(grab_path, 'jpg')
            print(grab_path)
            time.sleep(0.2)

        self.finished.emit()

class CcaIntegrityCheckerWorker(QObject):
    finished = Signal(object)
    critical = Signal(object)
    progress = Signal(str, object)
    sigDone = Signal()
    sigWarning = Signal(str, str)
    sigFixWillDivide = Signal(str, list)
    
    def __init__(self, mutex, waitCond):
        QObject.__init__(self)
        self.logger = workerLogger(self.progress)
        self.mutex = mutex
        self.waitCond = waitCond
        self.exit = False
        self.isFinished = False
        self.abortChecking = False
        self.isChecking = False
        self.isPaused = False
        self.debug = False
        self.dataQ = deque(maxlen=10)
    
    def pause(self):
        if self.debug:
            self.logger.log('Cell cycle annotations checker is idle.')
        self.mutex.lock()
        # Re-check under the mutex. Without this, a wake-up sent by `_stop`
        # or `_enqueue` between the check in `run` and the `wait` below
        # would be lost and the worker would sleep forever
        if not self.exit and len(self.dataQ) == 0:
            self.isPaused = True
            self.waitCond.wait(self.mutex)
        self.mutex.unlock()
        self.isPaused = False
    
    def enqueue(self, posData):
        # First stop previous checking
        if self.isChecking:
            self.abortChecking = True
        self._enqueue(posData)
    
    def _enqueue(self, posData):
        if self.exit:
            # Worker is stopping --> do not enqueue, otherwise
            # `abortChecking` would be reset and the current check would
            # run until the end
            return

        if self.debug:
            self.logger.log('Enqueing posData...')
        self.mutex.lock()
        self.dataQ.append(posData)
        if len(self.dataQ) == 1:
            # Wake worker upon inserting first element
            self.abortChecking = False
            self.waitCond.wakeAll()
        self.mutex.unlock()
    
    def clearQueue(self):
        self.dataQ.clear()
    
    def _stop(self):
        self.mutex.lock()
        self.exit = True
        self.waitCond.wakeAll()
        self.mutex.unlock()
    
    def abort(self):
        self.abortChecking = True
        self.mutex.lock()
        self.dataQ.clear()
        self.mutex.unlock()
        self._stop()
    
    def _check_equality_num_mothers_buds_in_S(self, checker, frame_i):
        num_moth_S, num_buds = checker.get_num_mothers_and_buds_in_S()
        
        if num_moth_S == num_buds:
            return True
        
        category = 'number of buds different from number of mothers in S phase'
        ul_items = [
            f'Number of buds = {num_buds}', 
            f'Number of mothers in S phase = {num_moth_S}'
        ]
        txt = html_utils.paragraph(
            f'At frame n. {frame_i+1} the number of buds and number of '
            'mother cells in S phase are different!'
            f'{html_utils.to_list(ul_items)}'
        )
        self.sigWarning.emit(txt, category)
        return False
    
    def _check_mothers_multiple_buds(self, checker, frame_i):
        mother_IDs_with_multiple_buds = (
            checker.get_mother_IDs_with_multiple_buds()
        )
        if len(mother_IDs_with_multiple_buds) == 0:
            return True

        category = 'mother cells with multiple buds'
        txt = html_utils.paragraph(
            f'At frame n. {frame_i+1} '
            'the following mother cells have <b>multiple buds</b> assigned to it'
            f'<br><br>{mother_IDs_with_multiple_buds}'
        )
        self.sigWarning.emit(txt, category)
        return False
    
    def _check_cells_without_G1(self, checker, global_cca_df):
        IDs_cycles_without_G1 = (
            checker.get_IDs_cycles_without_G1(global_cca_df)
        )
        if len(IDs_cycles_without_G1) == 0:
            return True

        category = 'cell cycles without G1'
        txt = html_utils.paragraph(
            'Cell-ACDC requires that every cell cycle has at least '
            'one frame in G1.<br>'
            'The following pairs of <code>(ID, generation number)</code> '
            'do not satisfy this condition:<br><br>'
            f'{IDs_cycles_without_G1}'
        )
        self.sigWarning.emit(txt, category)
        return False
    
    def _check_will_divide_is_true(self, checker, global_cca_df):
        # NOTE: unfortunately this function performs pandas manipulations 
        # that are either not thread-safe or in any case are freezing the 
        # GUI. For now we don't run this until we find a solution
        return True
    
        IDs_will_divide_wrong = (
            checker.get_IDs_gen_num_will_divide_wrong(global_cca_df)
        )
        if len(IDs_will_divide_wrong) == 0:
            return True

        txt = html_utils.paragraph(
            'Cell-ACDC found that `will_divide` is annotated as True on the '
            'following <code>(ID, generation number)</code> cell<br>'
            'despite the fact that division is still not annotated on '
            'these cells <br><br>:'
            f'{IDs_will_divide_wrong}'
        )
        self.sigFixWillDivide.emit(txt, IDs_will_divide_wrong)
        return False
    
    def _check_buds_gen_num_zero(self, checker, frame_i):
        bud_IDs_gen_num_nonzero = (
            checker.get_bud_IDs_gen_num_nonzero()
        )
        if len(bud_IDs_gen_num_nonzero) == 0:
            return True

        category = 'buds whose generation number is not zero'
        txt = html_utils.paragraph(
            f'At frame n. {frame_i+1} '
            'the following bud IDs have generation number different from 0:'
            f'<br><br>{bud_IDs_gen_num_nonzero}'
        )
        self.sigWarning.emit(txt, category)
        return False
    
    def _check_mothers_gen_num_greater_one(self, checker, frame_i):
        moth_IDs_gen_num_non_greater_one = (
            checker.get_moth_IDs_gen_num_non_greater_one()
        )
        if len(moth_IDs_gen_num_non_greater_one) == 0:
            return True

        category = 'mothers whose generation number is < 1'
        txt = html_utils.paragraph(
            f'At frame n. {frame_i+1} '
            'the following mother cells have generation number &lt; 1:'
            f'<br><br>{moth_IDs_gen_num_non_greater_one}'
        )
        self.sigWarning.emit(txt, category)
        return False
    
    def _check_buds_G1(self, checker, frame_i):
        buds_G1 = (
            checker.get_buds_G1()
        )
        if len(buds_G1) == 0:
            return True

        category = 'buds in G1'
        txt = html_utils.paragraph(
            f'At frame n. {frame_i+1} '
            'the following bud IDs are in G1 (buds must be in S):'
            f'<br><br>{buds_G1}'
        )
        self.sigWarning.emit(txt, category)
        return False
    
    def _check_cell_S_rel_ID_zero(self, checker, frame_i):
        cell_S_rel_ID_zero = (
            checker.get_cell_S_rel_ID_zero()
        )
        if len(cell_S_rel_ID_zero) == 0:
            return True

        category = 'buds in G1'
        txt = html_utils.paragraph(
            f'At frame n. {frame_i+1} '
            'the following cell IDs in S phase do not have '
            '<code>relative_ID > 0</code>:'
            f'<br><br>{cell_S_rel_ID_zero}'
        )
        self.sigWarning.emit(txt, category)
        return False
    
    def _check_ID_rel_ID_mismatches(self, checker, frame_i):
        ID_rel_ID_mismatches = checker.get_ID_rel_ID_mismatches()
        if len(ID_rel_ID_mismatches) == 0:
            return True

        items = [
            f'Cell ID {ID} has relative ID = {relID}, '
            f'while cell ID {relID} has relative ID = {relID_of_relID}'
            for ID, relID, relID_of_relID in ID_rel_ID_mismatches
        ]
        category = '`ID-relative_ID` mismatches'
        txt = html_utils.paragraph(
            f'At frame n. {frame_i+1} '
            'there are the following `ID-relative_ID` mismatches:'
            f'{html_utils.to_list(items)}'
        )
        self.sigWarning.emit(txt, category)
        return False
    
    def _check_lonely_cells_in_S(self, checker, frame_i):
        lonely_cells_in_S = checker.get_lonely_cells_in_S()
        if len(lonely_cells_in_S) == 0:
            return True

        category = 'Lovely cells in S phase'
        txt = html_utils.paragraph(
            f'At frame n. {frame_i+1} '
            'the following cell IDs are in `S` phase but their `relative_ID` '
            f'does not exist:<br><br>'
            f'{lonely_cells_in_S}'
        )
        self.sigWarning.emit(txt, category)
        return False
    
    def _get_cca_df_copy(self, acdc_df):
        try:
            cca_df = pd.DataFrame(
                data=acdc_df[cca_df_colnames].values,
                columns=cca_df_colnames,
                index=acdc_df.index
            )
            return cca_df
        except KeyError as error:
            return 
        
    def check(self, posData):    
        self.isChecking = True
        checkpoints = (
            '_check_lonely_cells_in_S',
            '_check_equality_num_mothers_buds_in_S',
            '_check_mothers_multiple_buds',
            '_check_buds_gen_num_zero',
            '_check_mothers_gen_num_greater_one',
            '_check_buds_G1',
            '_check_cell_S_rel_ID_zero',
            '_check_ID_rel_ID_mismatches'
        )
        cca_dfs = []
        keys = []
        check_integrity_globally = True
        for frame_i, data_dict in enumerate(posData.allData_li):
            if self.abortChecking:
                check_integrity_globally = False
                break
            
            lab = data_dict['labels']
            if lab is None:
                break
            
            cca_df = data_dict.get('cca_df_checker')
            if cca_df is None:
                # There are no annotations at frame_i --> stop
                break
            
            IDs = data_dict['regionprops'].IDs
            checker = core.CcaIntegrityChecker(cca_df, lab, IDs)
            
            for checkpoint in checkpoints:
                proceed = getattr(self, checkpoint)(checker, frame_i)
                if not proceed:
                    break
            
            if not proceed:
                check_integrity_globally = False
                break
            
            cca_dfs.append(cca_df)
            keys.append(frame_i)
        
        if check_integrity_globally and len(cca_dfs)>1:
            global_checkpoints = [
                '_check_cells_without_G1',
                # '_check_will_divide_is_true'
            ]
            # Check integrity globally
            global_cca_df = pd.concat(cca_dfs, keys=keys, names=['frame_i'])
            for checkpoint in global_checkpoints:
                proceed = getattr(self, checkpoint)(checker, global_cca_df)
                if not proceed:
                    break
        
        self.abortChecking = False
        self.isChecking = False
    
        # Throttle checks, but return early when stopped so that the thread
        # can be quickly joined (see `guiWin.stopCcaIntegrityCheckerWorker`)
        for _ in range(10):
            if self.exit:
                break
            time.sleep(0.1)

    def run(self):
        try:
            self._run()
        except Exception as error:
            # Do not use `worker_exception_handler` because it unlocks
            # `self.mutex`, which this worker never holds when raising.
            # Unlocking a mutex that is not locked crashes on Qt5 and it
            # could release the lock held by the GUI thread
            printl(traceback.format_exc())
            self.dataQ.clear()
            self.critical.emit((self, error))

        # Always emit `finished`, also after an exception, otherwise the
        # thread's event loop is never quit and the QThread would be
        # destroyed while still running --> hard crash (GitHub issue #1299)
        self.isFinished = True
        self.finished.emit(self)

    def _run(self):
        while True:
            if self.exit:
                self.logger.log('Closing cell cycle integrity checker worker...')
                break
            elif not len(self.dataQ) == 0:
                if self.debug:
                    self.logger.log(
                        'Checking integrity of cell cycle annotations '
                        f'({len(self.dataQ)})...'
                    )
                try:
                    data = self.dataQ.pop()
                except IndexError:
                    # Queue cleared by the GUI thread in the meantime
                    continue
                self.check(data)
                if len(self.dataQ) == 0:
                    self.sigDone.emit()
            else:
                self.pause()
    
class ApplyImageFilterWorker(QObject):
    finished = Signal(object)
    critical = Signal(object)
    progress = Signal(str)
    
    def __init__(self, filter_func, input_data):
        QObject.__init__(self)
        self.filter_func = filter_func
        self.input_data = input_data
    
    @worker_exception_handler
    def run(self):
        self.progress.emit('Filtering image...')
        filtered_data = self.filter_func(self.input_data)
        self.finished.emit(filtered_data)

class MoveTempFilesWorker(QObject):
    def __init__(self, temp_files_to_move: Dict[os.PathLike, os.PathLike]):
        QObject.__init__(self)
        self.signals = signals()
        self.logger = workerLogger(self.signals.progress)
        self.temp_files_to_move = temp_files_to_move
    
    @worker_exception_handler
    def run(self):
        for src, dst in self.temp_files_to_move.items():
            self.logger.log(f'Saving channel data to: {dst}...')
            shutil.move(src, dst)
            tempDir = os.path.dirname(src)
            shutil.rmtree(tempDir)
            self.signals.progressBar.emit(1)
        self.signals.finished.emit(self)

class ResizeUtilWorker(BaseWorkerUtil):
    sigSetResizeProps = Signal(str)
    
    def emitSetResizeProps(self, input_path):
        self.mutex.lock()
        self.sigSetResizeProps.emit(input_path)
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()
        return self.abort
    
    def __init__(self, mainWin):
        super().__init__(mainWin)
    
    def validateOutputPath(self, path):
        if path is None:
            return
        
        images_path = myutils.validate_images_path(path, create_dirs_tree=True)
        return images_path
    
    @worker_exception_handler
    def run(self):
        expPaths = self.mainWin.expPaths
        tot_exp = len(expPaths)
        
        self.signals.initProgressBar.emit(0)
        for i, (exp_path, pos_foldernames) in enumerate(expPaths.items()):
            abort = self.emitSetResizeProps(exp_path)
            if abort:
                self.signals.finished.emit(self)
                return
            
            tot_pos = len(pos_foldernames)
            for p, pos in enumerate(pos_foldernames):
                if self.abort:
                    self.signals.finished.emit(self)
                    return

                self.logger.log(
                    f'Processing experiment n. {i+1}/{tot_exp}, '
                    f'{pos} ({p+1}/{tot_pos})'
                )
                images_path = os.path.join(exp_path, pos, 'Images')
                
                
                rf = self.resizeFactor
                text_to_append = self.textToAppend
                images_path_out = self.validateOutputPath(self.expFolderpathOut)
                if images_path_out is None:
                    images_path_out = images_path
                resize.run(
                    images_path, rf, 
                    text_to_append=text_to_append, 
                    images_path_out=images_path_out
                )                
                
        self.signals.finished.emit(self)

class FucciPreprocessWorker(BaseWorkerUtil):
    sigAskAppendName = Signal(str)
    sigAskParams = Signal(object, object)
    sigAborted = Signal()

    def __init__(self, mainWin):
        super().__init__(mainWin)
    
    def emitAskParams(self, exp_path, pos_foldernames):
        self.mutex.lock()
        self.sigAskParams.emit(exp_path, pos_foldernames)
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()
        return self.abort
    
    def applyPipeline(self, first_ch_data, second_ch_data, filter_kwargs):
        processed_data = np.zeros(first_ch_data.shape, dtype=np.uint8)
        pbar = tqdm(total=len(processed_data), ncols=100)
        with concurrent.futures.ThreadPoolExecutor() as executor:
            iterable = enumerate(zip(first_ch_data, second_ch_data))
            func = partial(
                core.fucci_pipeline_executor_map, **filter_kwargs
            )
            result = executor.map(func, iterable)
            for frame_i, processed_img in result:
                processed_img = skimage.exposure.rescale_intensity(
                    processed_img, out_range=(0, 255)
                )
                processed_img = processed_img.astype(np.uint8)
                processed_data[frame_i] = processed_img
                pbar.update()
        pbar.close()
        
        return processed_data
    
    @worker_exception_handler
    def run(self):
        debugging = False
        expPaths = self.mainWin.expPaths
        tot_exp = len(expPaths)
        self.signals.initProgressBar.emit(0)
        for i, (exp_path, pos_foldernames) in enumerate(expPaths.items()):
            self.errors = {}
            tot_pos = len(pos_foldernames)

            self.mainWin.infoText = f'Setup parameters'
            
            if i == 0:
                abort = self.emitAskParams(exp_path, pos_foldernames)
                if abort:
                    self.sigAborted.emit()
                    return
            
            # Ask appendend name
            self.mutex.lock()
            self.sigAskAppendName.emit(self.basename)
            self.waitCond.wait(self.mutex)
            self.mutex.unlock()
            if self.abort:
                self.sigAborted.emit()
                return

            appendedName = self.appendedName
            self.signals.initProgressBar.emit(len(pos_foldernames))
            for p, pos in enumerate(pos_foldernames):
                if self.abort:
                    self.sigAborted.emit()
                    return

                self.logger.log(
                    f'Processing experiment n. {i+1}/{tot_exp}, '
                    f'{pos} ({p+1}/{tot_pos})'
                )

                images_path = os.path.join(exp_path, pos, 'Images')
                
                self.logger.log(
                    f'Loading {self.firstChannelName} channel data...'
                )
                first_ch_filepath = load.get_filename_from_channel(
                    images_path, self.firstChannelName
                )
                first_ch_data = load.load_image_file(first_ch_filepath)
                
                self.logger.log(
                    f'Loading {self.secondChannelName} channel data...'
                )
                second_ch_filepath = load.get_filename_from_channel(
                    images_path, self.secondChannelName
                )
                second_ch_data = load.load_image_file(second_ch_filepath)
                
                self.logger.log(
                    'Applying FUCCI pre-processing pipeline...\n'
                )
                processed_data = self.applyPipeline(
                    first_ch_data, second_ch_data, self.fucciFilterKwargs
                )
                
                basename, chNames = myutils.getBasenameAndChNames(images_path)
                _, ext = os.path.splitext(first_ch_filepath)
                processed_filename = f'{basename}{appendedName}{ext}'
                processed_filepath = os.path.join(
                    images_path, processed_filename
                )
                self.logger.log(
                    f'Saving pre-processed images to "{processed_filepath}"...'
                )
                io.save_image_data(processed_filepath, processed_data)
                                
                self.signals.progressBar.emit(1)

        self.signals.finished.emit(self)

class SimpleWorker(QObject):
    def __init__(self, posData, func, func_args=None, func_kwargs=None):
        QObject.__init__(self)
        self.posData = posData
        self.signals = signals()
        self.output = {}
        
        if func_args is None:
            func_args = []
        
        if func_kwargs is None:
            func_kwargs = {}
        
        self.func = func
        self.func_args = func_args
        self.func_kwargs = func_kwargs
        self.posData = posData
    
    def set_func_kwargs(self, func_kwargs: dict[str, Any]):
        self.func_kwargs = func_kwargs
    
    @worker_exception_handler
    def run(self):
        if self.posData is None:
            self.output = self.func(*self.func_args, **self.func_kwargs)
        else:
            self.output = self.func(
                self.posData, *self.func_args, **self.func_kwargs
            )
        self.signals.finished.emit(self.output)

class CopyAllLostObjectsWorker(QObject):
    navigateToFrame = Signal(int)
    returnToFrame = Signal(int)
    copyLostObjectMask = Signal(int)
    refreshRp = Signal()
    progressBar = Signal(int)
    finished = Signal(object)
    critical = Signal(object)

    def __init__(self, gui, posData, for_future_frame_n, max_overlap_perc):
        super().__init__()
        self.gui = gui
        self.posData = posData
        self.for_future_frame_n = for_future_frame_n
        self.max_overlap_perc = max_overlap_perc

    @worker_exception_handler
    def run(self):
        current_frame_i = self.posData.frame_i
        last_visited_frame_i = self.gui.get_last_tracked_i()
        last_copied_frame_i = current_frame_i + self.for_future_frame_n + 1
        frames_range = (current_frame_i, last_copied_frame_i)
        overlap_warning = False
        output = {}

        for frame_i in range(*frames_range):
            if frame_i == self.posData.SizeT:
                break

            if frame_i > self.posData.frame_i:
                # Main thread navigates, runs tracking, updates rp/IDs, etc
                self.navigateToFrame.emit(frame_i)

            for lostObj in skimage.measure.regionprops(self.gui.lostObjImage):
                overlap = np.count_nonzero(
                    self.gui.currentLab2D[lostObj.slice][lostObj.image]
                )
                overlap_perc = overlap / lostObj.area * 100
                if overlap_perc > self.max_overlap_perc:
                    overlap_warning = True
                    continue

                self.copyLostObjectMask.emit(lostObj.label)

            # Refresh rp so the next frame's updateLostNewCurrentIDs sees the
            # copied IDs as belonging to this frame and marks them lost there.
            self.refreshRp.emit()

            self.progressBar.emit(1)

        if self.for_future_frame_n == 0:
            output['overlap_warning'] = overlap_warning
            self.finished.emit(output)
            return

        # Back to current frame
        self.returnToFrame.emit(current_frame_i)

        if last_visited_frame_i < last_copied_frame_i:
            output['doReinitLastSegmFrame'] = True
            output['last_visited_frame_i'] = last_visited_frame_i

        output['overlap_warning'] = overlap_warning
        self.finished.emit(output)

class SaveProcessedDataWorker(QObject):
    def __init__(
            self, 
            allPosData: Iterable['load.loadData'], 
            appended_text_filename: str,
            ext: str = None
        ):
        QObject.__init__(self)
        self.allPosData = allPosData
        self.signals = signals()
        self.logger = workerLogger(self.signals.progress)
        self.appended_text_filename = appended_text_filename
        self.ext = ext

    @worker_exception_handler
    def run(self):
        self.signals.initProgressBar.emit(0)
        for posData in self.allPosData:
            ext_loc = self.ext if self.ext is not None else posData.ext
            processed_filename = (
                f'{posData.basename}{posData.user_ch_name}_'
                f'{self.appended_text_filename}{ext_loc}'
            )
            processed_filepath = os.path.join(
                posData.images_path, processed_filename
            )
            self.logger.log(f'Saving {processed_filepath}...')
            processed_data = posData.preprocessedDataArray()
            if processed_data is None:
                self.logger.log(
                    f'[WARNING]: {posData.pos_foldername} does not have '
                    'preprocessed data. Skipping it.'
                )
                continue
                
            io.save_image_data(processed_filepath, processed_data)
        
        self.signals.finished.emit(self)

class SaveCombinedChannelsWorker(QObject):
    sigDebugShowImg = Signal(object)
    def __init__(
            self, 
            allPosData: Iterable['load.loadData'], 
            filename: str,
            debug: bool = False
        ):
        QObject.__init__(self)
        self.allPosData = allPosData
        self.signals = signals()
        self.logger = workerLogger(self.signals.progress)
        self.filename = filename
        self.debug = debug
    
    @worker_exception_handler
    def run(self):
        self.signals.initProgressBar.emit(0)
        for posData in self.allPosData:
            processed_filepath = os.path.join(
                posData.images_path, self.filename
            )
            self.logger.log(f'Saving {processed_filepath}...')
            processed_data = posData.combinedChannelsDataArray()
            if processed_data is None:
                self.logger.log(
                    f'[WARNING]: {posData.pos_foldername} does not have '
                    'combined channels data. Skipping it.'
                )
                continue
            if self.debug:
                printl(processed_data.shape)
                printl(processed_data.dtype)
                printl(processed_data.min())
                printl(processed_data.max())
                printl(processed_filepath)
                self.sigDebugShowImg.emit(processed_data)
            # cellacdc.plot.imshow(processed_data) 
            io.save_image_data(processed_filepath, processed_data)
        
        self.signals.finished.emit(self)

class CustomPreprocessWorkerGUI(QObject):
    sigDone = Signal(object, str)
    sigPreviewDone = Signal(object, tuple)
    sigIsQueueEmpty = Signal(bool)
    
    def __init__(self, mutex, waitCond):
        QObject.__init__(self)
        self.signals = signals()
        self.mutex = mutex
        self.waitCond = waitCond
        self.logger = workerLogger(self.signals.progress)
        self.dataQ = deque(maxlen=2)
        self.exit = False
        self.wait = True
        self._abort = False
    
    def enqueue(
            self, 
            func: Callable,
            image: np.ndarray, 
            recipe: Dict[str, Any],
            key: Tuple[int, int, Union[int, str]]
        ):
        self.dataQ.append((func, image, recipe, key))
        if len(self.dataQ) == 1:
            self.sigIsQueueEmpty.emit(False)
            # Wake up worker upon inserting first element
            self.wakeUp()
    
    def wakeUp(self):
        self.wait = False
        self.waitCond.wakeAll()
    
    def pause(self):
        self.wait = True
        self.mutex.lock()
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()
    
    def abort(self):
        self._abort = True
    
    def stop(self):
        self.abort()
        self.exit = True
        self.waitCond.wakeAll()
        self.signals.finished.emit(self)
    
    def setupJob(
            self, 
            func: Callable, 
            image_data: np.ndarray, 
            recipe: Dict[str, Any],
            how: str
        ):
        self._func = func
        self._image_data = image_data
        self._recipe = recipe
        self._how = how
    
    def runJob(self, image=None, recipe=None):
        if image is None:
            image = self._image_data.copy()
        if recipe is None:
            recipe = self._recipe
        
        return self.applyRecipe(self._func, image, recipe)
        
    def applyRecipe(
            self, 
            func: Callable, 
            image: np.ndarray, 
            recipe: List[Dict[str, Any]]
        ):
        preprocessed_data = func(image, recipe)

        keep_input_data_type = recipe[0].get('keep_input_data_type', True)
        if not keep_input_data_type:
            return preprocessed_data

        try:
            preprocessed_data = myutils.convert_to_dtype(
                preprocessed_data, image.dtype
            )
        except Exception as err:
            preprocessed_data = preprocessed_data.astype(image.dtype)
        return preprocessed_data
        
    @worker_exception_handler
    def run(self):
        while True:
            if self.exit:
                self.logger.log('Closing pre-processing worker...')
                break
            elif self.wait:
                self.logger.log('Pre-processing worker paused.')
                self.pause()
            elif len(self.dataQ) > 0:
                func, image, recipe, key = self.dataQ.pop()
                processed_data = self.applyRecipe(func, image, recipe)
                self.sigPreviewDone.emit(processed_data, key)
                if len(self.dataQ) == 0:
                    self.wait = True
                    self.sigIsQueueEmpty.emit(True)
            else:
                self.logger.log('Pre-processing worker resumed.')
                processed_data = self.runJob()
                self.sigDone.emit(processed_data, self._how)
                self.wait = True

        self.signals.finished.emit(self)

class MeasurementProcessingWorkerGUI(CustomPreprocessWorkerGUI):
    """One-shot measurement job using the preprocessing worker's job API.

    ``max_frame_i`` (plain int or None, given to ``setupJob``) is passed to
    ``measurement_processing.apply_recipe``: only rows up to that frame are
    processed (the worker never reads GUI state).
    """
    sigDone = Signal(object)
    def applyRecipe(self, df, cols, recipe, new_colnames, max_frame_i=None):
        return measurement_processing.apply_recipe(
            df, cols, recipe, new_colnames, max_frame_i=max_frame_i
        )
            
    def setupJob(self, df, cols, recipe, new_colnames, max_frame_i=None):
        self._df = df
        self._cols = cols
        self._recipe = recipe
        self._new_colnames = new_colnames
        self._max_frame_i = max_frame_i
        
    def runJob(self):
        try:
            df = self.applyRecipe(
                self._df,
                self._cols,
                self._recipe,
                self._new_colnames,
                max_frame_i=self._max_frame_i
            )
            self.sigDone.emit(df)
            return
        except Exception as error:
            self.logger.exception(traceback.format_exc())
            self.signals.critical.emit((self, error))
        finally:
            self.signals.finished.emit(self)
        
    def run(self):
        # One-shot job (no preview queue): the result is emitted by runJob 
        # through `sigDone`, errors through `signals.critical`.
        self.runJob()
    
    def enqueue(self, *args, **kwargs):
        raise NotImplementedError(
            'MeasurementProcessingWorkerGUI runs a single job, use setupJob'
        )


class CombineChannelsWorkerGUI(CustomPreprocessWorkerGUI):
    sigDone = Signal(object, list)
    sigPreviewDone = Signal(object, list)
    sigAskLoadChannels = Signal(set, object)

    def __init__(self, mutex, waitCond, logger_func: Callable,):
#                 signals_parent=None):
        super().__init__(mutex, waitCond)

        self.waitCondLoadFluoChannels = QWaitCondition()
        self.logger_func = logger_func

        # if not signals_parent:
        #     signals_parent = signals()

        # self.signals = signals_parent

    def enqueue(
            self,
            data,
            steps: Dict[str, Any],
            key: Tuple[int, int, Union[int, str]],
            keep_input_data_type: bool,
            output_as_segm: bool,
            formula: str,
        ):
        self.dataQ.append((data, steps, key, keep_input_data_type,output_as_segm, formula))
        if len(self.dataQ) == 1:
            self.sigIsQueueEmpty.emit(False)
            # Wake up worker upon inserting first element
            self.wakeUp()

    def setupJob(
            self, 
            data: Dict[str, np.ndarray], 
            steps: Dict[str, Any],
            keep_input_data_type: bool,
            key: Tuple[Union[int, None], Union[int, None], Union[int, None]],
            output_as_segm: bool,
            formula: str,
        ):
        self._key = key
        self._steps = steps
        self._data = data
        self._keep_input_data_type = keep_input_data_type
        self._output_as_segm = output_as_segm
        self._formula = formula

    def runJob(self, data=None, steps=None, keep_input_data_type=None, key=None,
               output_as_segm=None, formula=None):
        if data is None:
            data = self._data
        if steps is None:
            steps = self._steps
        if keep_input_data_type is None:
            keep_input_data_type = self._keep_input_data_type
        if key is None:
            key = self._key
        if output_as_segm is None:
            output_as_segm = self._output_as_segm
        if formula is None:
            formula = self._formula

        if not steps and formula is None:
            return

        return self.applySteps(data, steps, keep_input_data_type, key, output_as_segm, formula=formula)
    
    def applySteps(
            self, 
            data: Dict[str, np.ndarray], 
            steps: List[Dict[str, Any]],
            keep_input_data_type: bool,
            key: Tuple[Union[int, None], Union[int, None], Union[int, None]],
            output_as_segm: bool,
            formula: str,
        ):

        new_keys = []
        key = list(key)
        if key[0] is None:
            pos_number = len(data)
            key[0] = list(range(pos_number))
        else:
            key[0] = [key[0]]

        for pos_i in key[0]:
            new_keys_per_pos = [[pos_i]]
            if key[1] is None:
                frames = data[pos_i].SizeT
                new_keys_per_pos.append(list(range(frames)))
            else:
                new_keys_per_pos.append([key[1]])
            
            if key[2] is None:
                z_slices = data[pos_i].SizeZ
                if not z_slices:
                    z_slices = 1
                new_keys_per_pos.append(list(range(z_slices)))
            else:
                new_keys_per_pos.append([key[2]])

            new_keys_per_pos = list(itertools.product(*new_keys_per_pos))
            new_keys.extend(new_keys_per_pos)
        
        output_imgs, out_keys = core.combine_channels_multithread_return_imgs(
            steps=steps,
            data=data,
            keep_input_data_type=keep_input_data_type,
            keys=new_keys,
            logger_func=self.logger,
            signals=self.signals,
            output_as_segm=output_as_segm,
            formula=formula,

        )
        return output_imgs, out_keys

    def requiredChannels(self, steps=None, pos_i=None):
        if steps is None:
            steps = self._steps
        
        required_channels = core.get_selected_channels(steps)
        if pos_i is None:
            pos_i = self._key[0]

        return required_channels, pos_i

    @worker_exception_handler
    def run(self):
        while True:
            if self.exit:
                self.logger.log('Closing combining channels worker...')
                break
            elif self.wait:
                self.logger.log('Combining channels worker paused.')
                self.pause()
            elif len(self.dataQ) > 0:
                data, steps, key, keep_input_data_type, output_as_segm, formula = self.dataQ.pop()
                requ_steps, pos_i = self.requiredChannels(steps, key[0])
                self.emitsigAskLoadChannels(requ_steps, pos_i)
                output_imgs, out_keys = self.applySteps(
                    data, steps, keep_input_data_type, key,
                    output_as_segm=output_as_segm, formula=formula
                )
                self.sigPreviewDone.emit(output_imgs, out_keys)
                if len(self.dataQ) == 0:
                    self.wait = True
                    self.sigIsQueueEmpty.emit(True)
            else:
                self.logger.log('Combining channels worker resumed.')
                requ_steps, pos_i = self.requiredChannels()
                self.emitsigAskLoadChannels(requ_steps, pos_i)
                output_imgs, out_keys = self.runJob()
                self.sigDone.emit(output_imgs, out_keys)
                self.wait = True

        self.signals.finished.emit(self)
    
    def emitsigAskLoadChannels(self, requChannels, pos_i):
        self.mutex.lock()
        self.sigAskLoadChannels.emit(requChannels, pos_i)
        self.waitCondLoadFluoChannels.wait(self.mutex)
        self.mutex.unlock()
        return self.abort

    def wake_waitCondLoadFluoChannels(self):
        self.mutex.lock()
        self.waitCondLoadFluoChannels.wakeAll()
        self.mutex.unlock()
        
class CustomPreprocessWorkerUtil(BaseWorkerUtil):
    sigAskAppendName = Signal(str)
    sigAskSetupRecipe = Signal(object, object)
    sigAborted = Signal()

    def __init__(self, mainWin):
        super().__init__(mainWin)
    
    def emitAskSetupRecipe(self, exp_path, pos_foldernames):
        self.mutex.lock()
        self.sigAskSetupRecipe.emit(exp_path, pos_foldernames)
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()
        return self.abort
    
    def applyPipeline(
            self, 
            images_path: os.PathLike,
            channel_names: Iterable[str],
            recipe: List[Dict[str, Any]],
            appended_text_filename: str
        ):
        posData = None        
        preprocessed_data = {}
        for channel in channel_names:
            self.logger.log(f'Loading {channel} channel data...')
            ch_filepath = load.get_filename_from_channel(images_path, channel)
            ch_image_data = load.load_image_file(ch_filepath)
            if posData is None:
                posData = load.loadData(ch_filepath, channel)
                posData.getBasenameAndChNames()
                posData.buildPaths()
                posData.loadOtherFiles(
                    load_segm_data=False,
                    load_metadata=True,
                )
            if posData.SizeT == 1:
                ch_image_data = (ch_image_data,)

            preprocessed_ch_data = core.preprocess_image_from_recipe_multithread(
                ch_image_data, recipe
            )
            
            keep_input_data_type = recipe[0].get('keep_input_data_type', True)
            if keep_input_data_type:
                preprocessed_ch_data = myutils.convert_to_dtype(
                    preprocessed_ch_data, ch_image_data.dtype
                )

            _, ext = os.path.splitext(ch_filepath)
            basename = posData.basename
            processed_filename = (
                f'{basename}{channel}_{appended_text_filename}{ext}'
            )
            preprocessed_data[processed_filename] = preprocessed_ch_data
            
        return preprocessed_data
    
    @worker_exception_handler
    def run(self):
        debugging = False
        expPaths = self.mainWin.expPaths
        tot_exp = len(expPaths)
        self.signals.initProgressBar.emit(0)
        for i, (exp_path, pos_foldernames) in enumerate(expPaths.items()):
            self.errors = {}
            tot_pos = len(pos_foldernames)

            self.mainWin.infoText = 'Setup recipe'
            
            if i == 0:
                abort = self.emitAskSetupRecipe(exp_path, pos_foldernames)
                if abort:
                    self.sigAborted.emit()
                    return
            
                # Ask append name
                self.mutex.lock()
                basename = f'{self.basename}{self.selectedChannels[0]}_'
                self.sigAskAppendName.emit(basename)
                self.waitCond.wait(self.mutex)
                self.mutex.unlock()
                if self.abort:
                    self.sigAborted.emit()
                    return
            
            appendedName = self.appendedName
            self.signals.initProgressBar.emit(len(pos_foldernames))
            for p, pos in enumerate(pos_foldernames):
                if self.abort:
                    self.sigAborted.emit()
                    return

                self.logger.log(
                    f'Processing experiment n. {i+1}/{tot_exp}, '
                    f'{pos} ({p+1}/{tot_pos})'
                )

                images_path = os.path.join(exp_path, pos, 'Images')                
                self.logger.log(
                    'Applying custom pre-processing recipe...\n'
                )
                processed_data = self.applyPipeline(
                    images_path, self.selectedChannels, 
                    self.recipe, appendedName
                )
                
                for filename, preprocessed_ch_data in processed_data.items():
                    preprocessed_filepath = os.path.join(images_path, filename)
                    self.logger.log(
                        f'Saving pre-processed images to '
                        f'"{preprocessed_filepath}"...'
                    )
                    
                    io.save_image_data(
                        preprocessed_filepath, preprocessed_ch_data
                    )                                
                self.signals.progressBar.emit(1)

        self.signals.finished.emit(self)

class CombineChannelsWorkerUtil(BaseWorkerUtil):
    sigAskAppendName = Signal(str)
    sigAskSetup = Signal(object)
    sigAborted = Signal()

    def __init__(self, mainWin, mutex=None, waitCond=None):
        super().__init__(mainWin)
    
    def emitAskSetup(self, expPaths):
        self.mutex.lock()
        self.sigAskSetup.emit(expPaths)
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()
        return self.abort
    
    def applyPipeline(
            self, 
            image_paths: os.PathLike,
            steps:  Dict[str, Dict[str, Any]],
            appended_text_filename: str,
            keep_input_data_type: bool,
            n_threads: int = None,
            formula: str = None,
        ):
        save_filepaths = []
        images_path_to_process = []
        if self.saveAsSegm:
            out_ext = '.npz'
            basename_ext = 'segm_'
        else:
            out_ext = '.tif'
            basename_ext = ''
        
        for images_path in image_paths:
            basename, channels = myutils.getBasenameAndChNames(images_path)
            
            savename = (
                f'{basename}{basename_ext}{appended_text_filename}{out_ext}'
            )

            images_path_to_process.append(images_path)
            save_filepaths.append(os.path.join(images_path, savename))
        
        core.combine_channels_multithread(
            inputs_info=steps,
            images_paths=images_path_to_process,
            keep_input_data_type=keep_input_data_type,
            save_filepaths=save_filepaths,
            signals=self.signals,
            logger_func=self.logger.log,
            n_threads=n_threads,
            output_as_segm=self.saveAsSegm,
            formula=formula,
        )
    
    @worker_exception_handler
    def run(self):

        self.signals.initProgressBar.emit(0)

        expPaths = self.mainWin.expPaths
        abort = self.emitAskSetup(expPaths)
        if abort:
            self.sigAborted.emit()
            return
    
        # Ask append name
        self.mutex.lock()
        basename = f'{self.basename}'
        self.sigAskAppendName.emit(basename)
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()
        if self.abort:
            self.sigAborted.emit()
            return

        appendedName = self.appendedName

        selectedSteps = self.selectedSteps

        self.logger.log('Applying pipeline...')
        self.logger.log('Selected steps:')
        for step in selectedSteps.values():
            self.logger.log(step)
            
        image_paths = []
        for exp_path, pos_foldernames in expPaths.items():
            image_paths += [os.path.join(exp_path, pos, 'Images') for pos in pos_foldernames]

        self.signals.initProgressBar.emit(len(pos_foldernames))
        formula = self.formula
        self.applyPipeline(
            image_paths,
            selectedSteps,
            appendedName,
            self.keepInputDataType,
            n_threads=self.nThreads,
            formula=formula,
        )

        self.signals.finished.emit(self)

class saveDataWorker(QObject):
    finished = Signal()
    progress = Signal(str)
    sigLog = Signal(str)
    progressBar = Signal(int, int, float)
    critical = Signal(object)
    addMetricsCritical = Signal(str, str)
    regionPropsCritical = Signal(str, str)
    criticalPermissionError = Signal(str)
    metricsPbarProgress = Signal(int, int)
    askZsliceAbsent = Signal(str, object)
    customMetricsCritical = Signal(str, str)
    sigCombinedMetricsMissingColumn = Signal(str, str)
    sigDebug = Signal(object)

    def __init__(self, mainWin):
        QObject.__init__(self)
        self.mainWin = mainWin
        self.saveWin = mainWin.saveWin
        self.mutex = mainWin.mutex
        self.waitCond = mainWin.waitCond
        self.customMetricsErrors = {}
        self.addMetricsErrors = {}
        self.regionPropsErrors = {}
        self.abort = False
        self.saveSMBPCcaInfo = False
    
    def checkAbort(self):
        if self.saveWin.aborted:
            self.finished.emit()
            return True
        return False
    
    def saveManualBackgroundData(self, posData, frame_i):
        data_dict = posData.allData_li[frame_i]
        if 'manualBackgroundLab' not in data_dict:
            return
        
        manualBackgrData = data_dict['manualBackgroundLab']
        posData.saveManualBackgroundData(manualBackgrData)
    
    def emitSigPermissionErrorAndSave(
            self, all_frames_acdc_df, acdc_output_csv_path,
            custom_annot_columns
        ):
        err_msg = (
            'The below file is open in another app '
            '(Excel maybe?).\n\n'
            f'{acdc_output_csv_path}\n\n'
            'Close file and then press "Ok".'
        )
        self.mutex.lock()
        self.criticalPermissionError.emit(err_msg)
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()

        # Save segmentation metadata
        load.save_acdc_df_file(
            all_frames_acdc_df, acdc_output_csv_path, 
            custom_annot_columns=custom_annot_columns, 
            last_cca_frame_i=self.mainWin.save_cca_until_frame_i
        )
        
    def _emitSigDebug(self, stuff_to_debug):
        self.mutex.lock()
        self.sigDebug.emit(stuff_to_debug)
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()

    def emitUpdateProgressBar(self):
        t = time.perf_counter()
        exec_time = t - self.time_last_pbar_update
        self.progressBar.emit(1, -1, exec_time)
        self.time_last_pbar_update = t
    
    def addSingleMotherBudPairCcaInfo(
            self, 
            acdc_df_frame_i: pd.DataFrame, 
            posData: load.loadData,
            frame_i: int
        ):
        acdc_df_frame_i['is_single_mother_bud_annotation'] = 0

        if not self.saveSMBPCcaInfo:
            return acdc_df_frame_i
        
        moth_bud_pairs_cca = (
            posData.allData_li[frame_i].get('moth_bud_pairs_cca', None)
        )
        if moth_bud_pairs_cca is None:
            return acdc_df_frame_i

        try:
            idx = moth_bud_pairs_cca.index
            acdc_df_frame_i.loc[idx, cca_df_colnames] = (
                moth_bud_pairs_cca.loc[idx, cca_df_colnames]
            )
            if acdc_df_frame_i['cell_cycle_stage'].isna().any():
                acdc_df_frame_i.loc[idx, 'is_single_mother_bud_annotation'] = 1
        except Exception as err:
            printl(traceback.format_exc())

        return acdc_df_frame_i

    def saveAcdcDf(self, posData: load.loadData, end_i):
        acdc_dfs_li = []
        keys = []
        self.progress.emit(f'Saving annotations for {posData.relPath}...')
        for frame_i, data_dict in enumerate(posData.allData_li[:end_i+1]):
            if self.saveWin.aborted:
                self.finished.emit()
                return

            # Build saved_segm_data
            lab = data_dict['labels']
            if lab is None:
                break
            
            acdc_df = posData.allData_li[frame_i]['acdc_df']
            if acdc_df is None:
                continue
            
            acdc_df = self.addSingleMotherBudPairCcaInfo(
                acdc_df, posData, frame_i
            )

            acdc_dfs_li.append(acdc_df)
            keys.append((frame_i, posData.TimeIncrement*frame_i))
        
        if not acdc_dfs_li:
            return
        
        self.mainWin._measurements_kernel._concat_and_save_acdc_df(
            acdc_dfs_li, keys, posData, self.mainWin.save_metrics,
            saveDataWorker=self, 
            last_cca_frame_i=self.mainWin.save_cca_until_frame_i
        )
    
    def saveSegmData(self, posData: load.loadData, end_i, saved_segm_data):
        self.progress.emit(f'Saving segmentation data for {posData.relPath}...')
        
        
        # extend saved_segm_data if needed
        if posData.SizeT > 1:
            missing_frames_number = end_i + 1 - len(saved_segm_data)
            if missing_frames_number > 0:
                saved_segm_data = np.concatenate(
                    (
                        saved_segm_data,
                        np.zeros(
                            (missing_frames_number, *saved_segm_data.shape[1:]),
                            dtype=saved_segm_data.dtype
                        )
                    ),
                )

        
        for frame_i, data_dict in enumerate(posData.allData_li[:end_i+1]):
            if self.saveWin.aborted:
                self.finished.emit()
                return

            # Build saved_segm_data
            lab = data_dict['labels']
            if lab is None:
                break
            
            posData.lab = lab

            if posData.SizeT > 1:
                saved_segm_data[frame_i] = lab
            else:
                saved_segm_data = lab
                if 'manualBackgroundLab' in data_dict:
                    manualBackgrData = data_dict['manualBackgroundLab']
                    posData.saveManualBackgroundData(manualBackgrData)  
            
        # Save segmentation file
        io.savez_compressed(
            posData.segm_npz_path, np.squeeze(saved_segm_data)
        )
        
        # save information about the segmention
        posData.updateSegmMetadata(all=True)
        posData.saveSegmMetadataIni()
        
        # save rp info about segm
        self.progress.emit(f'Saving additional data for {posData.relPath}...')
        posData.segm_data = saved_segm_data
        # Allow single 2D/3D image
        if posData.SizeT == 1:
            posData.segm_data = posData.segm_data[np.newaxis]
        
        try:
            os.remove(posData.segm_npz_temp_path)
        except Exception as e:
            pass

    @worker_exception_handler
    def run(self):
        posToSave = self.mainWin.posToSave
        if posToSave is None:
            numPosToSave = 1
        else:
            numPosToSave = len(posToSave)
        save_metrics = self.mainWin.save_metrics
        if self.isQuickSave:
            save_metrics = False
        self.time_last_pbar_update = time.perf_counter()
        mode = self.mode
        for p, posData in enumerate(self.mainWin.data):
            if self.saveWin.aborted:
                self.finished.emit()
                return
            
            if posToSave is not None:
                if posData.pos_foldername not in posToSave:
                    self.progress.emit(f'Skipping {posData.relPath}')
                    continue
            
            last_tracked_i_path = posData.last_tracked_i_path
            end_i = self.mainWin.save_until_frame_i                
            self.saveSegmData(posData, end_i, posData.segm_data)
            
            posData.saveCustomAnnotationParams()
            current_frame_i = posData.frame_i

            posData.trackedLostCentroidsPath()
            posData.saveTrackedLostCentroids()
            
            
            posData.saveROIInfo()

            if not self.mainWin.isSnapshot:
                last_tracked_i = self.mainWin.last_tracked_i
                if last_tracked_i is None:
                    self.mainWin.saveWin.aborted = True
                    self.finished.emit()
                    return
            elif self.mainWin.isSnapshot:
                last_tracked_i = 0

            if p == 0:
                self.progressBar.emit(0, numPosToSave*(last_tracked_i+1), 0)

            acdc_output_csv_path = posData.acdc_output_csv_path
            delROIs_info_path = posData.delROIs_info_path

            # Add segmented channel data for calc metrics if requested
            add_user_channel_data = True
            for chName in self.mainWin._measurements_kernel.chNamesToSkip:
                skipUserChannel = (
                    posData.filename.endswith(chName)
                    or posData.filename.endswith(f'{chName}_aligned')
                )
                if skipUserChannel:
                    add_user_channel_data = False

            if add_user_channel_data and not self.isQuickSave:
                posData.fluo_data_dict[posData.filename] = posData.img_data
            
            if not self.isQuickSave:
                posData.fluo_bkgrData_dict[posData.filename] = posData.bkgrData
            
            posData.setLoadedChannelNames()
            
            if not self.isQuickSave:
                self.mainWin.initMetricsToSave(posData)
                self.mainWin._measurements_kernel.run(
                    posData=posData, 
                    stop_frame_n=end_i+1,
                    saveDataWorker=self,
                    save_metrics=self.mainWin.save_metrics,
                    last_cca_frame_i=self.mainWin.save_cca_until_frame_i
                )
            else:
                self.saveAcdcDf(posData, end_i)
                
            self.progress.emit(f'Saving {posData.relPath}')

            if not self.do_not_save_og_whitelist:
                og_save_path = os.path.join(
                    posData.images_path,  self.append_name_og_whitelist
                )
                posData.whitelist.saveOGLabs(og_save_path)
            
            if posData.whitelist:
                whitelistIDs_path = posData.segm_npz_path.replace(
                    '.npz', '_whitelistIDs.json'
                )
                new_centroids_path = posData.segm_npz_path.replace(
                    '.npz', '_new_centroids.json'
                )
                posData.whitelist.save(
                    whitelistIDs_path, new_centroids_path=new_centroids_path
                )

            if posData.segmInfo_df is not None:
                try:
                    posData.segmInfo_df.to_csv(posData.segmInfo_df_csv_path)
                except PermissionError:
                    err_msg = (
                        'The below file is open in another app '
                        '(Excel maybe?).\n\n'
                        f'{posData.segmInfo_df_csv_path}\n\n'
                        'Close file and then press "Ok".'
                    )
                    self.mutex.lock()
                    self.criticalPermissionError.emit(err_msg)
                    self.waitCond.wait(self.mutex)
                    self.mutex.unlock()
                    posData.segmInfo_df.to_csv(posData.segmInfo_df_csv_path)

            posData.fluo_data_dict.pop(posData.filename, None)

            if not self.isQuickSave:
                posData.fluo_bkgrData_dict.pop(posData.filename)

            if posData.SizeT > 1:
                self.progress.emit('Almost done...')
                self.progressBar.emit(0, 0, 0)

            if self.isQuickSave:
                # Go back to current frame
                posData.frame_i = current_frame_i
                self.mainWin.get_data()
                continue
            
            with open(last_tracked_i_path, 'w+') as txt:
                txt.write(str(end_i))

            # Save combined metrics equations
            posData.saveCombineMetrics()
            self.mainWin.pointsLayerDataToDf(posData)
            posData.saveClickEntryPointsDfs()

            posData.last_tracked_i = last_tracked_i

            # Go back to current frame
            posData.frame_i = current_frame_i
            self.mainWin.get_data()

            if mode == 'Segmentation and Tracking' or mode == 'Viewer':
                self.progress.emit(
                    f'Saved data until frame number {end_i+1}'
                )
            elif mode == 'Cell cycle analysis':
                self.progress.emit(
                    'Saved cell cycle annotations until frame '
                    f'number {self.mainWin.save_cca_until_frame_i+1}'
                )
            # self.progressBar.emit(1)
        if self.mainWin.isSnapshot:
            self.progress.emit(f'Saved all {p+1} Positions!')
        
        self.finished.emit()
 
class relabelSequentialWorker(QObject):
    finished = Signal()
    critical = Signal(object)
    progress = Signal(str)
    sigRemoveItemsGUI = Signal(int)
    debug = Signal(object)

    def __init__(self, mainWin, posFoldernames):
        QObject.__init__(self)
        self.mainWin = mainWin
        self.data = mainWin.data
        self.posFoldernames = posFoldernames
        self.mutex = QMutex()
        self.waitCond = QWaitCondition()

    def progressNewIDs(self, oldIDs, newIDs):
        li = list(zip(oldIDs, newIDs))
        s = '\n'.join([str(pair).replace(',', ' -->') for pair in li])
        s = f'IDs relabelled as follows:\n{s}'
        self.progress.emit(s)

    @worker_exception_handler
    def run(self):
        self.mutex.lock()

        self.progress.emit('Relabelling process started...')
        mainWin = self.mainWin

        current_pos_i = mainWin.pos_i
        
        for p, posData in enumerate(self.data):
            if posData.pos_foldername not in self.posFoldernames:
                continue
            
            mainWin.pos_i = p
            current_lab = mainWin.get_2Dlab(posData.lab).copy()
            current_frame_i = posData.frame_i
            segm_data = []
            for frame_i, data_dict in enumerate(posData.allData_li):
                lab = data_dict['labels']
                if lab is None:
                    break
                segm_data.append(lab)
                # if frame_i == current_frame_i:
                #     break

            if not segm_data:
                segm_data = np.array([current_lab])

            segm_data = np.array(segm_data)
            segm_data, oldIDs, newIDs = core.relabel_sequential(
                segm_data, is_timelapse=posData.SizeT>1
            )
            self.progressNewIDs(oldIDs, newIDs)
            self.sigRemoveItemsGUI.emit(np.max(segm_data))

            self.progress.emit(
                'Updating stored data and cell cycle annotations '
                '(if present)...'
            )

            mainWin.updateAnnotatedIDs(oldIDs, newIDs, logger=self.progress.emit)
            mainWin.store_data(mainThread=False)

            for frame_i, lab in enumerate(segm_data):
                posData.frame_i = frame_i
                posData.lab = lab
                mainWin.get_cca_df()
                if posData.cca_df is not None:
                    mainWin.update_cca_df_relabelling(
                        posData, oldIDs, newIDs
                    )
                mainWin.update_rp(
                    is_worker_thread=True
                )
                mainWin.store_data(mainThread=False)

        # Go back to current frame
        mainWin.pos_i = current_pos_i
        posData = self.data[mainWin.pos_i]
        posData.frame_i = current_frame_i
        mainWin.get_data()

        self.mutex.unlock()
        self.finished.emit()       

class MagicPromptsWorker(QObject):
    def __init__(
            self, posData, image, df_points, model, model_segment_kwargs,
            image_origin=(0, 0, 0), global_image=None, id_offset=0,
            z_slice=None, df_boxes=None
        ):
        QObject.__init__(self)

        self.signals = signals()
        self.posData = posData
        self.image = image
        if global_image is not None:
            self.global_image = global_image
        else:
            self.global_image = image
        # `df_points` is None for prompts that are not points
        # (e.g., brush strokes already used to train the model)
        self.df_points = df_points
        # Box prompts (columns 'id', 'z', 'ymin', 'xmin', 'ymax', 'xmax'),
        # None if there are no boxes
        self.df_boxes = df_boxes
        self.image_origin = image_origin
        self.model = model
        self.model_segment_kwargs = model_segment_kwargs
        # Added to the IDs of model output (e.g., to avoid collisions of
        # new objects with existing IDs)
        self.id_offset = id_offset
        # If not None, only this z-slice of the z-stack `global_image` is
        # segmented (passed to the model as `z_slice`) and combined with the
        # same z-slice of the 3D labels
        self.z_slice = z_slice

    @staticmethod
    def _accepts_kwarg(func, name):
        try:
            params = inspect.signature(func).parameters
        except (TypeError, ValueError):
            return True
        if name in params:
            return True
        return any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )

    def _canOmitPromptImage(self):
        """True if `add_prompt` can receive `image=None` instead of the
        image (the prompts then refer to the image passed to `segment`).

        Only for the built-in promptable models running in their isolated
        environment (`ModelClient`), where it avoids sending the image to
        the model worker with every prompt. In-process models (e.g., custom
        models) receive the image as before (no copy is involved).
        """
        from cellacdc import promptable_models_path
        from cellacdc.service.client import ModelClient

        if not isinstance(self.model, ModelClient):
            return False
        model_name = getattr(self.model, 'model_name', None)
        if not model_name:
            return False
        # Exact (case-sensitive) folder name, like the import of the model
        # by the worker (e.g., a custom model "SAM2" is not "sam2")
        try:
            builtin_names = os.listdir(promptable_models_path)
        except OSError:
            return False
        if model_name not in builtin_names:
            return False
        module_path = os.path.join(
            promptable_models_path, model_name, 'acdcPromptSegment.py'
        )
        if not os.path.isfile(module_path):
            return False
        return self._isPromptImageSegmentedImage()

    def _isPromptImageSegmentedImage(self):
        """True if the prompts refer to the image passed to `segment` (i.e.,
        not to a crop of it, see "Compute on zoomed area")."""
        if tuple(self.image_origin) != (0, 0, 0):
            return False
        if self.image is self.global_image:
            return True
        image = np.asarray(self.image)
        global_image = np.asarray(self.global_image)
        return (
            image.shape == global_image.shape
            and np.may_share_memory(image, global_image)
        )

    @worker_exception_handler
    def run(self):
        from cellacdc.promptable_models import utils

        # With `image=None` the prompts refer to the image passed to
        # `segment`. This avoids sending the image with every prompt to the
        # model worker process (see `_canOmitPromptImage`)
        prompt_image = self.image
        if self._canOmitPromptImage():
            prompt_image = None

        edited_IDs = []
        if self.df_points is not None:
            for row in self.df_points.itertuples():
                prompt_id = row.id
                point = (row.z, row.y, row.x)
                print(f'Adding point prompt {point} with id = {prompt_id}...')
                parent_obj_id = row.Cell_ID if row.Cell_ID == prompt_id else 0
                self.model.add_prompt(
                    prompt=point,
                    prompt_id=prompt_id,
                    parent_obj_id=parent_obj_id,
                    image=prompt_image,
                    image_origin=self.image_origin,
                    prompt_type='point'
                )
            edited_IDs = list(self.df_points['Cell_ID'].unique())

        if self.df_boxes is not None:
            for row in self.df_boxes.itertuples():
                z = None if pd.isna(row.z) else int(row.z)
                box = (
                    z, float(row.ymin), float(row.xmin), float(row.ymax),
                    float(row.xmax)
                )
                prompt_id = int(row.id)
                print(f'Adding box prompt {box} with id = {prompt_id}...')
                self.model.add_prompt(
                    prompt=box,
                    prompt_id=prompt_id,
                    image=prompt_image,
                    image_origin=self.image_origin,
                    prompt_type='box'
                )
            edited_IDs.extend(self.df_boxes['id'].unique())

        lab = self.posData.lab
        image = self.global_image
        segment_kwargs = dict(self.model_segment_kwargs)
        if self.z_slice is not None:
            lab = lab[self.z_slice]
            if self._accepts_kwarg(self.model.segment, 'z_slice'):
                segment_kwargs['z_slice'] = self.z_slice
            else:
                # The model cannot segment one z-slice of a z-stack (e.g.,
                # a custom model) --> give it only the z-slice
                image = image[self.z_slice]

        lab_out = self.model.segment(
            image,
            lab=lab,
            **segment_kwargs
        )

        lab_out = np.asarray(lab_out)
        is_whole_zstack = (
            self.z_slice is not None
            and lab_out.ndim == lab.ndim + 1
            and lab_out.shape[1:] == lab.shape
        )
        if is_whole_zstack:
            # The model ignored `z_slice` (e.g., dropped by the model server
            # because the model does not accept it) and segmented the
            # entire z-stack
            lab_out = lab_out[self.z_slice]
        if lab_out.shape != lab.shape:
            raise ValueError(
                f'The model output has shape {lab_out.shape} which is '
                f'different from the segmentation masks shape {lab.shape}.'
            )

        if self.id_offset:
            max_output_id = int(lab_out.max()) if lab_out.size else 0
            if int(self.id_offset) + max_output_id > np.iinfo(np.uint32).max:
                raise ValueError(
                    'Cannot add new objects: their IDs would exceed the uint32 '
                    'range. Relabel the existing objects before segmenting.'
                )
            lab_out = lab_out.astype(np.uint32)
            lab_out[lab_out > 0] += np.uint32(self.id_offset)

        lab_new, lab_union, lab_interesection = (
            utils.insert_model_output_into_labels(
                lab,
                lab_out,
                edited_IDs=edited_IDs
            )
        )

        self.signals.finished.emit((lab_new, lab_union, lab_interesection))

class MagicPromptsSegmStackWorker(segmVideoWorker):
    """Segment a range of frames with a trained promptable model (e.g.,
    ConvPaint trained on brush strokes). Reuses the signals of
    `segmVideoWorker` so that `guiWin.segmVideoWorkerFinished` can be used.
    """
    def __init__(
            self, posData, model, model_segment_kwargs, startFrameNum,
            stopFrameNum, annot_ndim
        ):
        QObject.__init__(self)
        self.posData = posData
        self.model = model
        self.model_kwargs = model_segment_kwargs
        self.startFrameNum = startFrameNum
        self.stopFrameNum = stopFrameNum
        self.annot_ndim = annot_ndim
        self.logger = workerLogger(self.progress)

    @worker_exception_handler
    def run(self):
        from cellacdc.promptable_models import utils

        t0 = time.perf_counter()
        self.posData.segm_data = self._check_extend_segm_data(
            self.posData.segm_data, self.stopFrameNum
        )
        lab_shape = self.posData.segm_data.shape[1:]
        for frame_i in range(self.startFrameNum-1, self.stopFrameNum):
            img = utils.get_brush_strokes_image(
                self.posData, frame_i, self.annot_ndim
            )
            segment_kwargs = {**self.model_kwargs, 'frame_i': frame_i}
            lab = self.model.segment(img, **segment_kwargs)
            lab = np.asarray(lab)
            if lab.shape != lab_shape:
                raise ValueError(
                    f'The model output of frame n. {frame_i+1} has shape '
                    f'{lab.shape} which is different from the segmentation '
                    f'masks shape {lab_shape}.'
                )
            self.posData.segm_data[frame_i] = lab
            self.progressBar.emit(1)
        t1 = time.perf_counter()
        exec_time = t1-t0
        self.finished.emit(exec_time, self.startFrameNum, self.stopFrameNum)

class FillHolesInSegWorker(BaseWorkerUtil):
    sigAskAppendName = Signal(str)
    sigAborted = Signal()
    sigSelectSegmFiles = Signal(str, list)


    def __init__(self, mainWin):
        super().__init__(mainWin)
        
    def emitSelectSegmFiles(self, exp_path, pos_foldernames):
        self.mutex.lock()
        self.sigSelectSegmFiles.emit(exp_path, pos_foldernames)
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()
        return self.abort

    def emitAskAppendName(self, basename):
        self.mutex.lock()
        self.sigAskAppendName.emit(basename)
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()
        return self.abort

    @worker_exception_handler
    def run(self):
        expPaths = self.mainWin.expPaths
        lab_paths_dict = dict()
        unique_segm_files = set()
        tot_segm_files = 0
        for exp_path, pos_foldernames in expPaths.items():
            abort = self.emitSelectSegmFiles(exp_path, pos_foldernames)
            if abort:
                self.sigAborted.emit()
                return
            for pos_folder in pos_foldernames:
                imgs_path = os.path.join(exp_path, 
                                         pos_folder, 
                                         "Images")
                lab_paths_dict[imgs_path] = self.endFilenameSegmTemp
                tot_segm_files += len(self.endFilenameSegmTemp)
                unique_segm_files.update(self.endFilenameSegmTemp)

        self.logger.info('Filling holes in segmentation masks...')
        abort = self.emitAskAppendName("/".join(unique_segm_files))
        if abort:
            self.sigAborted.emit()
            return
        self.signals.initProgressBar.emit(tot_segm_files)
        for images_path, segm_file_names in lab_paths_dict.items():
            for segm_file_name in segm_file_names:
                segm_data, segm_data_path = load.load_segm_file(
                    images_path, end_name_segm_file=segm_file_name, return_path=True
                )
                segm_data_shape = segm_data.shape
                segm_data_ndim = len(segm_data_shape)
                if segm_data_ndim == 2:
                    segm_data = segm_data[np.newaxis, np.newaxis, ...]
                elif segm_data_ndim == 3:
                    segm_data = segm_data[np.newaxis, ...]
                elif segm_data_ndim == 4:
                    segm_data = segm_data
                else:
                    raise NotImplementedError(
                        "This ndim is not supported!"
                    )
                for i, stack in enumerate(segm_data):
                    for j, lab in enumerate(stack):
                        segm_data[i, j] = core.fill_holes_in_segmentation(lab)
                
                segm_data_save_path = (segm_data_path
                                       .replace(segm_file_name,
                                                f"{segm_file_name}{self.appendedName}"))
                io.savez_compressed(segm_data_save_path, segm_data)
                self.signals.progressBar.emit(1)
        self.signals.finished.emit(self)

class GenerateMotherBudTotalTableWorker(BaseWorkerUtil):
    def __init__(
            self, parentWin, input_csv_filepath, selected_options, 
            out_csv_filepath
        ):
        super().__init__(parentWin)
        self.input_csv_filepath = input_csv_filepath
        self.selected_options = selected_options
        self.out_csv_filepath = out_csv_filepath
    
    @worker_exception_handler
    def run(self):
        self.logger.log(f'Loading table "{self.input_csv_filepath}"...')  
        self.signals.initProgressBar.emit(0)
        
        input_df = pd.read_csv(self.input_csv_filepath)
        
        self.logger.log('Generating output table...')
        out_df = cca_functions.generate_mother_bud_total_df(
            input_df, **self.selected_options
        )
        
        self.logger.log(f'Saving output table to "{self.out_csv_filepath}"...')  
        
        out_df.to_csv(self.out_csv_filepath)
        
        self.signals.finished.emit(self)
    
class CountObjectsInSegm(BaseWorkerUtil):
    sigAskAppendName = Signal(str, list)
    sigAborted = Signal()

    def __init__(self, mainWin):
        super().__init__(mainWin)
    
    @worker_exception_handler
    def run(self):
        debugging = False
        expPaths = self.mainWin.expPaths
        tot_exp = len(expPaths)
        self.signals.initProgressBar.emit(0)
        for i, (exp_path, pos_foldernames) in enumerate(expPaths.items()):
            self.errors = {}
            tot_pos = len(pos_foldernames)

            self.mainWin.infoText = f'Select <b>segmentation file to count</b>'
            abort = self.emitSelectSegmFiles(exp_path, pos_foldernames)
            if abort:
                self.sigAborted.emit()
                return

            self.signals.initProgressBar.emit(len(pos_foldernames))
            for p, pos in enumerate(pos_foldernames):
                if self.abort:
                    self.sigAborted.emit()
                    return

                self.logger.log(
                    f'Processing experiment n. {i+1}/{tot_exp}, '
                    f'{pos} ({p+1}/{tot_pos})'
                )

                images_path = os.path.join(exp_path, pos, 'Images')
                endFilenameSegm = self.mainWin.endFilenameSegm
                ls = myutils.listdir(images_path)
                file_path = [
                    os.path.join(images_path, f) for f in ls 
                    if f.endswith(f'{endFilenameSegm}.npz')
                ][0]
                
                posData = load.loadData(file_path, '')

                self.signals.sigUpdatePbarDesc.emit(
                    f'Processing {posData.pos_path}')

                posData.getBasenameAndChNames()
                posData.buildPaths()

                posData.loadOtherFiles(
                    load_segm_data=True,
                    load_acdc_df=False,
                    load_metadata=True,
                    end_filename_segm=endFilenameSegm
                )
                if posData.segm_data.ndim == 3:
                    posData.segm_data = posData.segm_data[np.newaxis]
                
                self.logger.log('Counting objects...')
                
                countMapper, numObjsPerFrame = posData.countObjectsInSegm()
                countMapper.pop('In current frame', None)
                df_count_endname = posData.saveObjCounts(
                    countMapper, numObjsPerFrame
                )
                
                self.logger.log(
                    'Saved object counts table to file ending with: '
                    f'"{df_count_endname}"'
                )
                
                self.signals.progressBar.emit(1)

        self.signals.finished.emit(self)

class ComputeBackgroundValuesWorker(BaseWorkerUtil):
    """Worker of `utils.computeBackgroundValues.ComputeBackgroundValuesUtil`.

    See `cellacdc.background_values` for the method. The GUI answers
    `sigAskParams` by setting `self.params` (dict with the keys `channels`,
    `statistic`, `exclude_zero_pixels`, `output_name`, `use_acdc_output`,
    `low_percentile`, `high_percentile`) or `self.abort`. With
    `use_acdc_output`, the mean intensities of the cells are read from a
    selected acdc_output table (not modified) for the normalization
    constants.
    """
    sigAskParams = Signal(object)
    sigAborted = Signal()
    sigSummary = Signal(object, object)

    def __init__(self, mainWin):
        super().__init__(mainWin)
        self.params = None

    def emitAskParams(self, expPaths):
        self.mutex.lock()
        self.sigAskParams.emit(expPaths)
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()
        return self.abort

    def _saveCsv(self, df, csv_path, index=False):
        while True:
            try:
                df.to_csv(csv_path, index=index)
                return
            except PermissionError:
                traceback_str = traceback.format_exc()
                self.mutex.lock()
                self.signals.sigPermissionError.emit(traceback_str, csv_path)
                self.waitCond.wait(self.mutex)
                self.mutex.unlock()

    def _selectFiles(self, expPaths, use_acdc_output):
        """Ask the segmentation file (and acdc_output table) per experiment.

        Returns None when the user cancelled, otherwise
        {exp_path: (segm_endname, acdc_output_endname or None)}. Experiments
        without segmentation files are skipped.
        """
        selections = {}
        for exp_path, pos_foldernames in expPaths.items():
            has_segm = has_acdc_output = False
            for pos in pos_foldernames:
                images_path = os.path.join(exp_path, pos, 'Images')
                has_segm = has_segm or bool(load.get_segm_files(images_path))
                has_acdc_output = has_acdc_output or bool(
                    load.get_acdc_output_files(images_path)
                )
            if not has_segm:
                self.logger.log(
                    f'[WARNING]: No segmentation file found in "{exp_path}". '
                    'Experiment skipped.'
                )
                continue

            self.mainWin.infoText = (
                'Select the segmentation file that defines the '
                '<b>background</b> (pixels outside of the segmented objects).'
                '<br>Ideally, <b>all cells are segmented</b> in this file.'
            )
            abort = self.emitSelectSegmFiles(exp_path, pos_foldernames)
            if abort:
                return
            segm_endname = self.mainWin.endFilenameSegm

            acdc_output_endname = None
            if use_acdc_output and not has_acdc_output:
                self.logger.log(
                    f'[WARNING]: No acdc_output table found in "{exp_path}". '
                    'Only the background values will be computed.'
                )
            elif use_acdc_output:
                abort = self.emitSelectAcdcOutputFiles(
                    exp_path, pos_foldernames,
                    infoText=(
                        ' with the mean intensities for the normalization '
                        'constants'
                    ),
                    allowSingleSelection=True, multiSelection=False
                )
                if abort or not self.mainWin.selectedAcdcOutputEndnames:
                    return
                acdc_output_endname = (
                    self.mainWin.selectedAcdcOutputEndnames[0]
                )
            selections[exp_path] = (segm_endname, acdc_output_endname)
        return selections

    def _loadPositionData(self, images_path, segm_endname, channels):
        """Load the segmentation and channel images of one Position.

        Returns (images, segm, basename) with data shaped (T, [Z,] Y, X).
        Raises FileNotFoundError with a message for the log when the Position
        cannot be processed.
        """
        basename, _ = myutils.getBasenameAndChNames(images_path)
        segm_filenames = {
            f'{basename}{segm_endname}.npz', f'{basename}{segm_endname}.npy'
        }
        segm_files = [
            file for file in load.get_segm_files(images_path)
            if file in segm_filenames
        ]
        if not segm_files:
            raise FileNotFoundError(
                f'Segmentation file "{basename}{segm_endname}.npz" not found.'
            )
        segm_filepath = os.path.join(images_path, segm_files[0])

        channel_filepaths = {}
        for channel in channels:
            # Match '<basename><channel>' so that e.g. 'GFP' is not
            # loaded from 'mGFP'
            filepath = load.get_filename_from_channel(
                images_path, channel, basename=basename
            )
            if filepath:
                channel_filepaths[channel] = filepath
        if not channel_filepaths:
            raise FileNotFoundError(
                f'None of the channels {list(channels)} found.'
            )

        first_channel, first_filepath = next(iter(channel_filepaths.items()))
        posData = load.loadData(first_filepath, first_channel)
        posData.getBasenameAndChNames()
        posData.buildPaths()
        posData.loadOtherFiles(load_segm_data=False, load_metadata=True)
        size_t = int(posData.SizeT)

        if segm_filepath.endswith('.npy'):
            segm = np.load(segm_filepath)
        else:
            with np.load(segm_filepath) as archive:
                segm = archive[archive.files[0]]
        segm = background_values.as_frames(segm, size_t)

        images = {}
        for channel, filepath in channel_filepaths.items():
            img = load.load_image_file(filepath)
            images[channel] = background_values.as_frames(img, size_t)
        return images, segm, basename

    def _processPosition(
            self, images_path, segm_endname, acdc_endname, params,
            raw_means, backgrounds
        ):
        """Compute, save and pool the background of one Position.

        Returns True if the Position was processed.
        """
        statistic = params['statistic']
        try:
            images, segm, basename = self._loadPositionData(
                images_path, segm_endname, params['channels']
            )
        except FileNotFoundError as err:
            self.logger.log(
                f'[WARNING]: {err} Position "{images_path}" skipped.'
            )
            return False

        missing = [ch for ch in params['channels'] if ch not in images]
        if missing:
            self.logger.log(
                f'[WARNING]: Channels {missing} not found in "{images_path}".'
            )
        num_frames = min([len(segm), *[len(img) for img in images.values()]])
        self.signals.sigInitInnerPbar.emit(num_frames)
        try:
            bkgr_df = background_values.compute_background_values(
                images, segm,
                exclude_zero_pixels=params['exclude_zero_pixels'],
                progress_callback=(
                    lambda: self.signals.sigUpdateInnerPbar.emit(1)
                )
            )
        except ValueError as err:
            self.logger.log(
                f'[WARNING]: {err} Position "{images_path}" skipped.'
            )
            return False

        num_empty = int((bkgr_df['num_objects'] == 0).sum())
        if num_empty:
            self.logger.log(
                f'[WARNING]: {num_empty} frame(s) without segmented objects: '
                'their background is left empty (NaN).'
            )
        bkgr_csv_path = os.path.join(
            images_path, f'{basename}{params["output_name"]}.csv'
        )
        self._saveCsv(bkgr_df, bkgr_csv_path)
        self.logger.log(f'Background values saved to "{bkgr_csv_path}"')
        for channel in images:
            col = background_values.background_colname(channel, statistic)
            backgrounds[channel].append(bkgr_df[col].to_numpy())

        if acdc_endname is not None:
            acdc_csv_path = os.path.join(
                images_path, f'{basename}{acdc_endname}.csv'
            )
            self._collectCellMeans(
                acdc_csv_path, list(images), segm.ndim == 4, raw_means
            )
        return True

    @worker_exception_handler
    def run(self):
        expPaths = self.mainWin.expPaths
        self.signals.initProgressBar.emit(0)

        abort = self.emitAskParams(expPaths)
        if abort or self.params is None:
            self.sigAborted.emit()
            return
        params = self.params

        selections = self._selectFiles(
            expPaths, params['use_acdc_output']
        )
        if selections is None:
            self.sigAborted.emit()
            return

        raw_means = defaultdict(list)
        backgrounds = defaultdict(list)
        num_positions = 0
        tot_pos = sum(len(expPaths[exp_path]) for exp_path in selections)
        self.signals.initProgressBar.emit(tot_pos)
        for i, (exp_path, (segm_endname, acdc_endname)) in enumerate(
                selections.items()
            ):
            pos_foldernames = expPaths[exp_path]
            for p, pos in enumerate(pos_foldernames):
                if self.abort:
                    self.sigAborted.emit()
                    return

                self.logger.log(
                    f'Processing experiment n. {i+1}/{len(selections)}, '
                    f'{pos} ({p+1}/{len(pos_foldernames)})'
                )
                images_path = os.path.join(exp_path, pos, 'Images')
                self.signals.sigUpdatePbarDesc.emit(
                    f'Processing {os.path.join(exp_path, pos)}'
                )
                processed = self._processPosition(
                    images_path, segm_endname, acdc_endname, params,
                    raw_means, backgrounds
                )
                num_positions += int(processed)
                self.signals.progressBar.emit(1)

        if self.abort:
            # Cancelled during the last Position: no summary
            self.sigAborted.emit()
            return

        if num_positions == 0:
            self.sigSummary.emit(pd.DataFrame(), {'num_positions': 0})
            self.signals.finished.emit(self)
            return

        summary_df = background_values.normalization_constants(
            raw_means, backgrounds,
            low_percentile=params['low_percentile'],
            high_percentile=params['high_percentile']
        )
        summary_df.insert(1, 'background_statistic', params['statistic'])
        summary_df['exclude_zero_pixels'] = params['exclude_zero_pixels']
        summary_df['num_positions'] = num_positions
        summary_df['experiment_folders'] = ';'.join(selections)
        for exp_path in selections:
            summary_csv_path = os.path.join(
                exp_path, f'{params["output_name"]}_summary.csv'
            )
            self._saveCsv(summary_df, summary_csv_path)
            self.logger.log(f'Summary saved to "{summary_csv_path}"')
        self.sigSummary.emit(summary_df, {'num_positions': num_positions})
        self.signals.finished.emit(self)

    def _collectCellMeans(
            self, acdc_csv_path, channels, is_segm_3D, raw_means
        ):
        """Pool the mean intensities of the included cells of `channels`
        from an acdc_output table (read only) into `raw_means`."""
        if not os.path.exists(acdc_csv_path):
            self.logger.log(
                f'[WARNING]: Table "{acdc_csv_path}" not found. '
                'Its cells are not used for the normalization constants.'
            )
            return
        acdc_df = load.read_acdc_df_csv(acdc_csv_path)
        missing = []
        for channel in channels:
            source_col, values = background_values.cell_mean_values(
                acdc_df, channel, is_segm_3D=is_segm_3D
            )
            if source_col is None:
                missing.append(channel)
                continue
            raw_means[channel].append(values)
        if missing:
            expected = [
                ' or '.join(
                    background_values.mean_source_columns(ch, is_segm_3D)
                )
                for ch in missing
            ]
            self.logger.log(
                f'[WARNING]: Columns {expected} not found in '
                f'"{acdc_csv_path}". Compute the mean intensity of these '
                'channels first (e.g., with the "Compute measurements" '
                'utility).'
            )

    # Disabled for now (not used): added per-frame background-corrected
    # columns to the acdc_output table. See `background_values`.
    # def _correctAcdcOutput(
    #         self, acdc_csv_path, bkgr_df, channels, statistic, is_segm_3D,
    #         raw_means, corrected_means
    #     ):
    #     if not os.path.exists(acdc_csv_path):
    #         self.logger.log(
    #             f'[WARNING]: Table "{acdc_csv_path}" not found. '
    #             'Background correction skipped.'
    #         )
    #         return
    #     acdc_df = load.read_acdc_df_csv(acdc_csv_path)
    #     acdc_df, corrected, skipped = (
    #         background_values.add_background_corrected_columns(
    #             acdc_df, bkgr_df, channels, statistic, is_segm_3D=is_segm_3D
    #         )
    #     )
    #     if skipped:
    #         expected = [
    #             ' or '.join(
    #                 background_values.mean_source_columns(ch, is_segm_3D)
    #             )
    #             for ch in skipped
    #         ]
    #         self.logger.log(
    #             f'[WARNING]: Columns {expected} not found in '
    #             f'"{acdc_csv_path}". Compute the mean intensity of these '
    #             'channels first (e.g., with the "Compute measurements" '
    #             'utility).'
    #         )
    #     if not corrected:
    #         return
    #     self._saveCsv(acdc_df, acdc_csv_path)
    #     included = background_values.included_cells_mask(acdc_df)
    #     for channel, source_col in corrected.items():
    #         corrected_col = background_values.corrected_colname(source_col)
    #         raw = pd.to_numeric(acdc_df[source_col], errors='coerce')
    #         num_nan = int((raw.notna() & acdc_df[corrected_col].isna()).sum())
    #         self.logger.log(
    #             f'Added column "{corrected_col}" to "{acdc_csv_path}"'
    #         )
    #         if num_nan:
    #             self.logger.log(
    #                 f'[WARNING]: "{corrected_col}" is empty for {num_nan} '
    #                 'row(s) of frames without a background value. Cell-ACDC '
    #                 'reads these as 0 when the table has cell cycle '
    #                 'annotations.'
    #             )
    #         raw_means[channel].append(raw[included].to_numpy())
    #         corrected_means[channel].append(
    #             acdc_df.loc[included, corrected_col].to_numpy()
    #         )


class CreateSymLinkToPosWinWorker(QObject):
    def __init__(
            self, 
            exp_pos_mapper, 
            dst_folderpath, 
            exp_segm_files_to_copy_mapper
        ):
        QObject.__init__(self)
        self.signals = signals()
        self.logger = workerLogger(self.signals.progress)
        
        self._exp_pos_mapper = exp_pos_mapper
        self._dst_folderpath = dst_folderpath
        self._exp_segm_files_to_copy_mapper = exp_segm_files_to_copy_mapper
    
    def log_current_pos(self, src_pos_path, dst_pos_path):
        sep = '-'*100
        text = (
            f'{sep}\nLinking following positions:\n\n'
            f'{src_pos_path}\n'
            f'--> {dst_pos_path}\n'
        )
        self.logger.log(text)
    
    @worker_exception_handler
    def run(self):
        for exp_path, pos_foldernames in self._exp_pos_mapper.items():
            exp_foldername = os.path.basename(exp_path)
            dst_exp_path = os.path.join(self._dst_folderpath, exp_foldername)
            if os.path.exists(dst_exp_path):
                raise FileExistsError(
                    'The destination folder path already exists. '
                    'Please, select a destination folder where '
                    'the experiment folders do not exist. '
                    f'Existing folder: "{dst_exp_path}"'
                )
            
            segm_endanmes_to_copy = self._exp_segm_files_to_copy_mapper.get(
                exp_path, []
            )
            for pos in pos_foldernames:
                src_pos_path = os.path.join(exp_path, pos)
                dst_pos_path = os.path.join(dst_exp_path, pos)
                self.log_current_pos(src_pos_path, dst_pos_path)
                load.create_symlinked_pos_folder(
                    src_pos_path, 
                    dst_pos_path, 
                    segm_endanmes_to_copy
                )
                self.signals.progressBar.emit(1)
                
        self.signals.finished.emit(self)

class SplitVideoIntoFrameTiffs(BaseWorkerUtil):
    sigAskSetup = Signal(object)
    sigCancelled = Signal()
    sigAskDstFolderExist = Signal(str)

    def __init__(self, mainWin):
        super().__init__(mainWin)

    def emitAskSetup(self, exp_path, pos_foldernames, video_endname):
        self.mutex.lock()
        self.sigAskSetup.emit((exp_path, pos_foldernames, video_endname))
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()
        return self.abort

    def emitAskDstFolderExist(self, videoDstFolderPath):
        self.mutex.lock()
        self.sigAskDstFolderExist.emit(videoDstFolderPath)
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()
        return self.abort

    @worker_exception_handler
    def run(self):
        debugging = False
        expPaths = self.mainWin.expPaths
        tot_exp = len(expPaths)
        self.signals.initProgressBar.emit(0)
        tot_num_pos = 0
        for exp_path, pos_foldernames in expPaths.items():
            tot_num_pos += len(pos_foldernames)
        tot_digits = max(2, len(str(tot_num_pos)))
        k = 0
        for i, (exp_path, pos_foldernames) in enumerate(expPaths.items()):
            self.errors = {}
            tot_pos = len(pos_foldernames)

            if i == 0:
                self.mainWin.infoText = 'Select <b>video file to split</b>'
                cancel = self.emitSelectVideoFile(
                    exp_path, pos_foldernames, False
                )
                if cancel:
                    self.sigCancelled.emit()
                    return
                
                selectedVideoEndname = self.selectedVideoEndname

                # Emit ask setup parameters
                self.mainWin.infoText = 'Setup video splitting process'
                self.emitAskSetup(
                    exp_path, pos_foldernames, selectedVideoEndname
                )
                if self.abort:
                    self.sigCancelled.emit()
                    return
            
            dtype = self.dtypeOut
            prefix = self.prefixText
            onlyUntilTracked = self.onlyUntilTracked
            onlyUntilAnnotated = self.onlyUntilAnnotated
            acdcOutputEndname = self.acdcOutputEndname
            dstFolderPath = self.dstFolderPath

            self.signals.initProgressBar.emit(len(pos_foldernames))
            for p, pos in enumerate(pos_foldernames):
                if self.abort:
                    self.sigCancelled.emit()
                    return

                self.logger.log(
                    f'Processing experiment n. {i+1}/{tot_exp}, '
                    f'{pos} ({p+1}/{tot_pos})'
                )

                pos_num_str = f'{k+1}'.zfill(tot_digits)
                videoDstFolderPath = os.path.join(
                    dstFolderPath, pos_num_str
                )

                if os.path.exists(videoDstFolderPath):
                    self.emitAskDstFolderExist(videoDstFolderPath)
                    if self.abort:
                        self.sigCancelled.emit()
                        return
                    
                    io.delete_folder_content(videoDstFolderPath)

                images_path = os.path.join(exp_path, pos, 'Images')
                basename, chNames = myutils.getBasenameAndChNames(images_path)
                ls = myutils.listdir(images_path)
                imageFilepath = [
                    os.path.join(images_path, f) for f in ls 
                    if f == f'{basename}{selectedVideoEndname}'
                ][0]
                image_data = load.load_image_file(imageFilepath)

                numFrames = len(image_data)
                if onlyUntilTracked or onlyUntilAnnotated:
                    acdc_df = load.load_acdc_df_file(
                        images_path, 
                        end_name_acdc_df_file=acdcOutputEndname
                    )

                if self.numFramesToSplit is not None:
                    numFrames = self.numFramesToSplit
                elif onlyUntilTracked:
                    numFrames = acdc_df['frame_i'].max() + 1
                elif onlyUntilAnnotated:
                    try:
                        ccs = acdc_df[['cell_cycle_stage']]
                    except KeyError:
                        ccs = acdc_df[['generation_num_tree']]
                    last_index_cca_df = ccs.last_valid_index()
                    numFrames = (
                        acdc_df.loc[:last_index_cca_df, 'frame_i'].max() + 1
                    )

                self.logger.log(
                    f'Splitting video into single-frame TIFF files '
                    f'until frame n. {numFrames}...'
                )
                
                self.signals.sigInitInnerPbar.emit(numFrames)
                for frame_i in range(numFrames):
                    img = myutils.convert_to_dtype(image_data[frame_i], dtype)
                    t_str = str(frame_i).zfill(3)
                    frame_filename = f'{prefix}{t_str}.tif'
                    frame_filepath = os.path.join(
                        videoDstFolderPath, frame_filename
                    )
                    skimage.io.imsave(frame_filepath, img)
                    self.signals.sigUpdateInnerPbar.emit(1)
                
                self.signals.progressBar.emit(1)

                k += 1

        self.signals.finished.emit(self)

class CreateCtcTableFromAcdcOutput(BaseWorkerUtil):
    sigCancelled = Signal()

    def __init__(self, mainWin):
        super().__init__(mainWin)

    @worker_exception_handler
    def run(self):
        debugging = False
        expPaths = self.mainWin.expPaths
        tot_exp = len(expPaths)
        self.signals.initProgressBar.emit(0)
        for i, (exp_path, pos_foldernames) in enumerate(expPaths.items()):
            self.errors = {}
            tot_pos = len(pos_foldernames)

            self.mainWin.infoText = (
                'Select <code>acdc_output</code> file(s) '
                '<b>to convert to CTC table(s)</b>'
            )
            cancel = self.emitSelectAcdcOutputFiles(
                exp_path, pos_foldernames, 
                infoText=' to convert to CTC table',
                allowSingleSelection=True
            )
            if cancel:
                self.sigCancelled.emit()
                return
            
            selectedAcdcOutputEndnames = self.mainWin.selectedAcdcOutputEndnames

            self.signals.initProgressBar.emit(len(pos_foldernames))
            for p, pos in enumerate(pos_foldernames):
                if self.abort:
                    self.sigCancelled.emit()
                    return

                self.logger.log(
                    f'Processing experiment n. {i+1}/{tot_exp}, '
                    f'{pos} ({p+1}/{tot_pos})'
                )

                images_path = os.path.join(exp_path, pos, 'Images')
                basename, chNames = myutils.getBasenameAndChNames(images_path)
                for acdcOutEndname in selectedAcdcOutputEndnames:
                    df_ctc, df_ctc_filepath = (
                        load.create_ctc_table_from_images_path(
                            images_path,
                            acdc_output_endname=acdcOutEndname
                        )
                    )
                    self.logger.log(f'CTC table saved at "{df_ctc_filepath}"')
                
                self.signals.progressBar.emit(1)

        self.signals.finished.emit(self)

class CreateTrackastraInputDataWorker(BaseWorkerUtil):
    sigAskSetup = Signal(object)
    sigWarnPartialDstPosFolderFound = Signal(str, str)
    sigAskDstFolderExist = Signal(str)
    sigCancelled = Signal()

    def __init__(self, mainWin):
        super().__init__(mainWin)

    def emitAskSetup(self, exp_path, pos_foldernames, video_endname):
        self.mutex.lock()
        self.sigAskSetup.emit((exp_path, pos_foldernames, video_endname))
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()
        return self.abort

    def emitWarnPartialDstPosFolderFound(self, dstFolderPath, pos_num_str):
        self.mutex.lock()
        self.sigWarnPartialDstPosFolderFound.emit(dstFolderPath, pos_num_str)
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()
        return self.abort
    
    def emitAskDstFolderExist(self, videoDstFolderPath):
        self.mutex.lock()
        self.sigAskDstFolderExist.emit(videoDstFolderPath)
        self.waitCond.wait(self.mutex)
        self.mutex.unlock()
        return self.abort

    @worker_exception_handler
    def run(self):
        debugging = False
        expPaths = self.mainWin.expPaths
        tot_exp = len(expPaths)
        self.signals.initProgressBar.emit(0)
        tot_num_pos = 0
        for exp_path, pos_foldernames in expPaths.items():
            tot_num_pos += len(pos_foldernames)
        tot_digits = max(2, len(str(tot_num_pos)))
        src_paths_info = {
            'generated_folder': [],
            'source_position_folder': []    
        }
        self._warnings = defaultdict(dict)
        k = 0
        for i, (exp_path, pos_foldernames) in enumerate(expPaths.items()):
            self.errors = {}
            tot_pos = len(pos_foldernames)

            if i == 0:
                self.mainWin.infoText = 'Select <b>input video file</b>'
                cancel = self.emitSelectVideoFile(
                    exp_path, pos_foldernames, False
                )
                if cancel:
                    self.sigCancelled.emit()
                    return
                
                selectedVideoEndname = self.selectedVideoEndname

                # Emit ask setup parameters
                self.mainWin.infoText = 'Setup Trackastra data creation process'
                self.emitAskSetup(
                    exp_path, pos_foldernames, selectedVideoEndname
                )
                if self.abort:
                    self.sigCancelled.emit()
                    return
                
                dtype = self.dtypeOut
                prefix = self.prefixText
                onlyUntilTracked = self.onlyUntilTracked
                onlyUntilAnnotated = self.onlyUntilAnnotated
                acdcOutputEndname = self.acdcOutputEndname
                dstFolderPath = self.dstFolderPath

            self.signals.initProgressBar.emit(len(pos_foldernames))
            for p, pos in enumerate(pos_foldernames):
                if self.abort:
                    self.sigCancelled.emit()
                    return

                pos_path = os.path.join(exp_path, pos)
                pos_num_str = f'{k+1}'.zfill(tot_digits)
                videoDstFolderPath = os.path.join(
                    dstFolderPath, pos_num_str
                )
                gtDstFolderPath = os.path.join(
                    dstFolderPath, f'{pos_num_str}_GT', 'TRA'
                )

                partial_dst_pos_found = (
                    os.path.exists(videoDstFolderPath)
                    ^ os.path.exists(gtDstFolderPath)
                ) 
                if partial_dst_pos_found:
                    self.emitWarnPartialDstPosFolderFound(
                        dstFolderPath, pos_num_str
                    )
                    self.sigCancelled.emit()
                    return

                if os.path.exists(videoDstFolderPath):
                    self.emitAskDstFolderExist(videoDstFolderPath)
                    if self.abort:
                        self.sigCancelled.emit()
                        return
                    
                    io.delete_folder_content(videoDstFolderPath)
                    io.delete_folder_content(gtDstFolderPath)

                src_paths_info['generated_folder'].append(videoDstFolderPath)
                src_paths_info['source_position_folder'].append(pos_path)
            
                self.logger.log(
                    f'Processing experiment n. {i+1}/{tot_exp}, '
                    f'{pos} ({p+1}/{tot_pos})'
                )

                images_path = os.path.join(pos_path, 'Images')
                basename, chNames = myutils.getBasenameAndChNames(images_path)
                ls = myutils.listdir(images_path)
                imageFilepath = [
                    os.path.join(images_path, f) for f in ls 
                    if f == f'{basename}{selectedVideoEndname}'
                ][0]
                image_data = load.load_image_file(imageFilepath)
                segmEndname = (
                    acdcOutputEndname
                        .replace(
                            'acdc_output', 'segm'
                        )
                        .replace(
                            '.csv', '.npz'
                        )
                )
                segm_data = load.load_segm_file(
                    images_path,
                    end_name_segm_file=segmEndname
                )
                if segm_data is None:
                    warning_class = (
                        f'Segmentation file ending with "{segmEndname}" not found'
                    )
                    self.logger.log(
                        f'---------------------------------\n'
                        f'[WARNING]: {warning_class} in "{images_path}".'
                        f'\n================================='
                    )
                    
                    self._warnings[images_path] = warning_class
                    continue

                numFrames = len(image_data)
                acdc_df = load.load_acdc_df_file(
                    images_path, 
                    end_name_acdc_df_file=acdcOutputEndname
                )

                if acdc_df is None:
                    warning_class = (
                        '`acdc_output` CSV file ending with '
                        f'"{acdcOutputEndname}" not found'
                    )
                    self.logger.log(
                        f'---------------------------------\n'
                        f'[WARNING]: {warning_class} in "{images_path}".\n\n'
                        'Skipping this position.'
                        f'\n================================='
                    )
                    self._warnings[images_path] = warning_class
                    continue

                if 'generation_num_tree' not in acdc_df.columns:
                    warning_class = (
                        '`acdc_output` CSV file ending with '
                        f'"{acdcOutputEndname}" does not have lineage '
                        'tree annotations'
                    )
                    self.logger.log(
                        f'---------------------------------\n'
                        f'[WARNING]: {warning_class} in \n\n'
                        f'"{images_path}".\n\n'
                        'Skipping this position.'
                        f'\n================================='
                    )
                    self._warnings[images_path] = warning_class
                    continue
                
                os.makedirs(videoDstFolderPath, exist_ok=True)
                os.makedirs(gtDstFolderPath, exist_ok=True)

                if self.numFramesToSplit is not None:
                    numFrames = self.numFramesToSplit
                else:
                    try:
                        ccs = acdc_df[['cell_cycle_stage']]
                    except KeyError:
                        ccs = acdc_df[['generation_num_tree']]
                    last_index_cca_df = ccs.last_valid_index()
                    numFrames = (
                        acdc_df.loc[:last_index_cca_df, 'frame_i'].max() + 1
                    )

                self.logger.log(
                    f'Splitting video into single-frame TIFF files '
                    f'until frame n. {numFrames}...'
                )

                t_digits = max(3, len(str(numFrames)))
                self.signals.sigInitInnerPbar.emit(numFrames*2)
                for frame_i in range(numFrames):
                    img = myutils.convert_to_dtype(image_data[frame_i], dtype)
                    t_str = str(frame_i).zfill(t_digits)
                    frame_filename = f'{prefix}{t_str}.tif'
                    frame_filepath = os.path.join(
                        videoDstFolderPath, frame_filename
                    )
                    skimage.io.imsave(frame_filepath, img, check_contrast=False)
                    self.signals.sigUpdateInnerPbar.emit(1)

                self.logger.log(
                    f'Splitting segmentation into single-frame GT TIFF files '
                    f'until frame n. {numFrames}...'
                )
                acdc_df = acdc_df.set_index('frame_i')
                for frame_i in range(numFrames):
                    cca_df_frame_i = acdc_df.loc[[frame_i]]
                    lab = segm_data[frame_i]
                    lab = core.replace_Cell_ID_with_Cell_ID_tree(
                        lab, cca_df_frame_i
                    )
                    if np.any(lab > np.iinfo(np.uint16).max):
                        raise ValueError(
                            'Segmentation IDs exceed the uint16 range; '
                            'remap mask and CTC IDs consistently before export.'
                        )
                    
                    lab = lab.astype(np.uint16)
                    t_str = str(frame_i).zfill(t_digits)
                    lab_filename = f'man_track{t_str}.tif'
                    lab_filepath = os.path.join(
                        gtDstFolderPath, lab_filename
                    )
                    skimage.io.imsave(lab_filepath, lab, check_contrast=False)
                    self.signals.sigUpdateInnerPbar.emit(1)

                df_ctc_filepath = os.path.join(gtDstFolderPath, 'man_track.txt')
                self.logger.log(
                    f'Saving CTC table to {df_ctc_filepath}...'
                )
                df_ctc = core.acdc_df_to_ctc(
                    acdc_df,
                    last_training_frame_i=numFrames-1
                )
                df_ctc.to_csv(
                    df_ctc_filepath,
                    sep=" ",
                    header=False,
                    index=False,
                )
                
                self.signals.progressBar.emit(1)

                k += 1

        df_src_path = pd.DataFrame(src_paths_info)
        df_src_path.to_csv(
            os.path.join(dstFolderPath, '_source_paths.txt'),
            index=False
        )

        self.signals.finished.emit(self)