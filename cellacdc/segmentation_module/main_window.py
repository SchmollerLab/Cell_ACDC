"""The segmentation and tracking window segmWin, which segments and tracks
the selected Positions with the chosen model and tracker in a worker
thread (SegmWorker), outside the GUI.
"""
import sys
import inspect
import os
import re
import traceback
import time
import datetime
from typing import Tuple

import numpy as np
import pandas as pd

from importlib import import_module
from functools import partial

import skimage.exposure
import skimage.morphology

from qtpy.QtWidgets import (
    QApplication, QMainWindow, QFileDialog,
    QVBoxLayout, QPushButton, QLabel, QProgressBar, QHBoxLayout,
    QStyleFactory, QWidget, QMessageBox, QTextEdit
)
from qtpy.QtCore import (
    Qt, QEventLoop, Signal, QObject, QMutex, QWaitCondition, QThread, 
    QTimer
)
from qtpy import QtGui
import qtpy.compat

# Custom modules
from cellacdc import prompts, load
from cellacdc.myutils import (
    app_info,
    filesystem,
    misc,
    model_installs,
    segm_models,
    segm_progress,
)
from cellacdc.shared.dialogs import (
    file_selection as dialogs_file_selection,
    model_params as dialogs_model_params,
    model_selection as dialogs_model_selection,
)
from . import dialogs as segm_dialogs
from . import widgets as segm_widgets
from cellacdc.data_prep import main_window as dataPrep
from cellacdc.shared.widgets import (
    basic_widgets as widgets_basic_widgets,
    item_views as widgets_item_views,
    message_box as widgets_message_box,
    push_buttons as widgets_push_buttons,
)
from cellacdc import html_utils, printl
from cellacdc import exception_handler
from cellacdc.shared.workers import base as workers_base
from cellacdc import config
from cellacdc import urls

if os.name == 'nt':
    try:
        # Set taskbar icon in windows
        import ctypes
        myappid = 'schmollerlab.cellacdc.pyqt.v1' # arbitrary string
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(myappid)
    except:
        pass

# Segmentation worker threads that did not stop in time (see
# `segmWin.stopSegmWorkerThread`). Stored at module level and not on the
# window, because destroying a QThread that is still running aborts the
# process ("QThread: Destroyed while thread is still running")
SEGM_ORPHAN_THREADS = []

class QTerminal(QTextEdit):
    """The log window. Its last line can be a live line (the run's step
    clock), redrawn in place in a fixed-width font (its frame bar keeps its
    width), with the lines appended above it. While the view is at the
    bottom, it stays there when the text grows or the window shrinks."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Read-only keeps undo on, and each redraw of the live line would
        # add two steps, every second of the run
        self.setUndoRedoEnabled(False)
        self.liveCursor = None
        self.atBottom = True
        scrollBar = self.verticalScrollBar()
        scrollBar.valueChanged.connect(self.rememberBottom)
        scrollBar.rangeChanged.connect(self.followBottom)

    def rememberBottom(self, value):
        self.atBottom = value >= self.verticalScrollBar().maximum()

    def followBottom(self, minimum, maximum):
        if self.atBottom:
            self.verticalScrollBar().setValue(maximum)

    def setLiveLine(self, text):
        if self.liveCursor is None:
            self.append('')
            self.liveCursor = QtGui.QTextCursor(self.document().lastBlock())
        font = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont)
        font.setPointSize(self.font().pointSize())
        liveFormat = QtGui.QTextCharFormat()
        liveFormat.setFont(font)
        self.liveCursor.movePosition(QtGui.QTextCursor.StartOfBlock)
        self.liveCursor.movePosition(
            QtGui.QTextCursor.EndOfBlock, QtGui.QTextCursor.KeepAnchor
        )
        self.liveCursor.insertText(text, liveFormat)

    def clearLiveLine(self):
        if self.liveCursor is None:
            return
        cursor = QtGui.QTextCursor(self.liveCursor.block())
        # With the line break before it
        cursor.select(QtGui.QTextCursor.BlockUnderCursor)
        cursor.removeSelectedText()
        self.liveCursor = None

    def appendLine(self, text):
        """Append `text`, above the live line while there is one."""
        if self.liveCursor is None:
            self.append(text)
            return
        cursor = QtGui.QTextCursor(self.liveCursor.block())
        # Not in the live line's font
        cursor.insertText(text, QtGui.QTextCharFormat())
        cursor.insertBlock()

class SegmWorkerSignals(QObject):
    finished = Signal(object)
    progress = Signal(str)
    progressBar = Signal(int)
    innerProgressBar = Signal(int)
    resetInnerPbar = Signal(int)
    # The step the kernel starts: 'load', 'segm', 'postprocess', 'track',
    # 'save' or 'measurements'
    sigStep = Signal(str)
    progress_tqdm = Signal(int)
    signal_close_tqdm = Signal()
    create_tqdm = Signal(int)
    debug = Signal(object)
    critical = Signal(object)

import os
import time

import numpy as np
import pandas as pd

from cellacdc import load, features, cli
from cellacdc.service import ModelClient
from cellacdc.service.model_execution import ModelExecution, run_in_background

class SegmWorker(QObject):
    def __init__(
            self, img_path, mainWin, stop_frame_n
        ):
        QObject.__init__(self)
        self.signals = SegmWorkerSignals()
        self.img_path = img_path
        self.stop_frame_n = stop_frame_n
        self.mainWin = mainWin
        self.init_kernel(mainWin)
    
    def init_kernel(self, mainWin):
        use_ROI = not mainWin.ROIdeactivatedByUser
        self.kernel = cli.SegmKernel(
            mainWin.logger, mainWin.log_path, is_cli=False
        )
        self.kernel.init_args(
            mainWin.user_ch_name, 
            mainWin.endFilenameSegm,
            mainWin.model_name, 
            mainWin.do_tracking,
            mainWin.applyPostProcessing, 
            mainWin.save,
            mainWin.image_chName_tracker,
            mainWin.standardPostProcessKwargs,
            mainWin.customPostProcessGroupedFeatures,
            mainWin.customPostProcessFeatures,
            mainWin.isSegm3D,
            use_ROI,
            mainWin.secondChannelName,
            mainWin.use3DdataFor2Dsegm,
            mainWin.model_kwargs,
            mainWin.track_params,
            mainWin.SizeT, 
            mainWin.SizeZ,
            model=mainWin.model,
            tracker=mainWin.tracker,
            tracker_name=mainWin.trackerName,
            signals=self.signals,
            logger_func=self.signals.progress.emit,
            innerPbar_available=mainWin.innerPbar_available,
            is_segment3DT_available=mainWin.is_segment3DT_available, 
            preproc_recipe=mainWin.preproc_recipe, 
            reduce_memory_usage=mainWin.reduce_memory_usage,
            use_freehand_ROI=mainWin.useFreeHandROI,
            backend_type=getattr(mainWin, 'backend_type', 'in_process'),
            backend_url=getattr(mainWin, 'backend_url', None),
            env_python=getattr(mainWin, 'env_python', None),
        )
    
    def run_kernels(self):
        try:
            self.kernel.run(
                self.img_path, 
                self.stop_frame_n
            )
            if self.mainWin._measurements_kernel is None:
                return
            
            segm_endname = self.kernel.segm_endname.replace('.npz', '')
            self.signals.sigStep.emit('measurements')
            self.mainWin._measurements_kernel.run(
                img_path=self.img_path, 
                stop_frame_n=self.stop_frame_n, 
                end_filename_segm=segm_endname,
            )
        finally:
            self.kernel.close()

    @workers_base.worker_exception_handler
    def _run(self):
        self.run_kernels()

    def run(self):
        try:
            self._run()
        finally:
            # Hand the worker back to the main thread, where Python
            # destroys it once the caller releases it (see
            # `segmWin.startSegmWorker`). An object left in a finished
            # thread would never be destroyed (PyQt defers its deletion to
            # its thread)
            self.moveToThread(QApplication.instance().thread())
            # Always emit `finished`, also after an error
            # (`worker_exception_handler` emits only `critical`), so that
            # the thread is quit and the wait loop of the caller is exited
            self.signals.finished.emit(self)
    
class segmWin(QMainWindow):
    sigClosed = Signal()
    # A line printed by the model worker, emitted from its reader thread
    sigWorkerOutput = Signal(str)

    # Maximum time to wait for the thread of a finished segmentation worker
    # to stop (see `stopSegmWorkerThread`)
    SEGM_THREAD_STOP_TIMEOUT_MS = 30000
    
    def __init__(
            self, parent=None, allowExit=False, buttonToRestore=None, 
            mainWin=None, version=None
        ):
        super().__init__(parent)

        self.allowExit = allowExit
        self.buttonToRestore = buttonToRestore
        self.sigWorkerOutput.connect(self.appendWorkerOutput)
        self.mainWin = mainWin
        if mainWin is not None:
            self.app = mainWin.app
            
        self._version = version

        logger, logs_path, log_path, log_filename = app_info.setupLogger(
            module='segm'
        )
        self.logger = logger
        self.log_path = log_path
        self.log_filename = log_filename
        self.logs_path = logs_path

        if self._version is not None:
            logger.info(f'Initializing Segmentation module v{self._version}...')
        else:
            logger.info(f'Initializing Segmentation module...')

        self.setWindowTitle(f'Cell-ACDC v{self._version} - Segment')
        self.setWindowIcon(QtGui.QIcon(":icon.ico"))

        mainContainer = QWidget()
        self.setCentralWidget(mainContainer)

        mainLayout = QVBoxLayout()
        buttonsLayout = QHBoxLayout()
        self.mainLayout = mainLayout

        label = QLabel("""
        <p style="font-size:16px">
            <b>Segmentation routine running...</b>
        </p>
        """)

        label.setStyleSheet("padding:5px 10px 10px 10px;")
        label.setAlignment(Qt.AlignCenter)
        mainLayout.addWidget(label)

        self.progressLabel = widgets_basic_widgets.Label(self, force_html=True)
        self.mainLayout.addWidget(self.progressLabel)
        # Inserted under the bars in `main`
        self.stepsWidget = segm_widgets.SegmStepsWidget()
        # The model's own bar: in the terminal or in the clock line
        self.modelBar = cli.TerminalProgressBar()
        # Set by `main`, which adds the inner bar for several Positions
        self.innerPbar_available = False

        abortButton = widgets_push_buttons.cancelPushButton('Stop processs')
        abortButton.clicked.connect(self.close)
        buttonsLayout.addStretch(1)
        buttonsLayout.addWidget(abortButton)

        mainLayout.addLayout(buttonsLayout)

        mainLayout.setContentsMargins(20, 0, 20, 20)
        mainContainer.setLayout(mainLayout)

    def addPbar(self, add_inner=False):
        pBarLayout = QHBoxLayout()
        QPbar = widgets_basic_widgets.ProgressBar(self)
        # A new QProgressBar holds -1, and the slots add each step to it
        QPbar.setValue(0)
        pBarLayout.addWidget(QPbar)
        ETA_label = QLabel()
        pBarLayout.addWidget(ETA_label)
        if add_inner:
            self.innerQPbar = QPbar
            self.innerETA_label = ETA_label
            self.mainLayout.insertLayout(3, pBarLayout)
        else:
            self.QPbar = QPbar
            self.ETA_label = ETA_label
            self.mainLayout.insertLayout(2, pBarLayout)
        if not add_inner:
            screen = self.screen()
            screenHeight = screen.size().height()
            screenWidth = screen.size().width()
            self.resize(int(screenWidth*0.5), int(screenHeight*0.6))

    def askHowToHandleROI(self):
        if len(self.posData.dataPrepFreeRoiPoints) > 0:
            txt = html_utils.paragraph(f"""
                Cell-ACDC detected a free-hand ROI from Data-prep module.<br><br>
                Do you want to use it?<br><br>
                If yes, the segmentation will be performed only in the 
                selected region.
            """)
            msg = widgets_message_box.myMessageBox(wrapText=False)
            _, noButton, yesButton = msg.question(
                self, 'Use the free-hand ROI?', txt,
                buttonsTexts = (
                    'Cancel', 
                    'No, segment the entire image', 
                    'Yes, use the free-hand ROI'
                )
            )
            return False, False, msg.clickedButton == yesButton
        
        idx_slice = pd.IndexSlice[:, 'cropped']
        df_ROI = self.posData.dataPrep_ROIcoords
        if df_ROI is None:
            href = html_utils.href_tag('here', urls.dataprep_docs)
            txt = html_utils.paragraph(f"""
                Do you want to segment only a rectangluar sub-region (ROI) of 
                the image?<br><br>
                If yes, Cell-ACDC will launch the Data-prep module later.<br><br>
                See {href} for more details on how to use the Data-prep module.       
            """)
        elif int(df_ROI.loc[idx_slice, 'value'].iloc[0]) > 0:
            # Data is cropped, do not ask to segment a roi
            return False, False, False
        else:
            xl_slice = pd.IndexSlice[:, 'x_left']
            xr_slice = pd.IndexSlice[:, 'x_right']
            yt_slice = pd.IndexSlice[:, 'y_top']
            yb_slice = pd.IndexSlice[:, 'y_bottom']
            SizeY, SizeX = self.posData.img_data.shape[-2:]
            x0 = int(df_ROI.loc[xl_slice, 'value'].iloc[0])
            x1 = int(df_ROI.loc[xr_slice, 'value'].iloc[0])
            y0 = int(df_ROI.loc[yt_slice, 'value'].iloc[0])
            y1 = int(df_ROI.loc[yb_slice, 'value'].iloc[0])
            if x0 == 0 and y0 == 0 and x1 == SizeX and y1 == SizeY:
                # ROI is present but with same shape as image --> ignore
                return False, False, False
            
            note = html_utils.to_admonition("""
                If you need to modify the existing ROI, cancel the process 
                now and launch Data-prep again.
            """)
            txt = html_utils.paragraph(f"""
                Cell-ACDC detected a ROI from Data-prep step.<br><br>
                Do you want to use it to segment only in this ROI region you 
                selected in the Data-prep step?<br><br>
                {note}             
            """)
        msg = widgets_message_box.myMessageBox(showCentered=False, wrapText=False)
        _, yesButton, noButton = msg.question(self, 'ROI?', txt,
            buttonsTexts = ('Cancel','Yes','No')
        )
        return msg.cancel, msg.clickedButton == yesButton, False
    
    @exception_handler
    def main(self):
        selectFoldersWin = dialogs_file_selection.SelectFoldersToAnalyse(
            parent=self, 
            instructionsText=
                'Select experiment folders to analyse using '
                'the same set of parameters',
            askSelectPosFolders=True
        )
        selectFoldersWin.exec_()
        if selectFoldersWin.cancel:
            self.processStopped()
            return
        
        expToPosFoldersMapper = (
            selectFoldersWin.selectedExpFolderToPosFoldernamesMapper
        )

        font = QtGui.QFont()
        font.setPixelSize(13)

        self.setWindowTitle(
            f'Cell-ACDC v{self._version} - Segmentation and Tracking workflow'
        )

        self.addPbar()
        self.addlogTerminal()
        self.mainLayout.insertWidget(3, self.stepsWidget)

        self.log('Loading data...')
        self.progressLabel.setText('Loading data...')

        ch_name_selector = prompts.select_channel_name(
            which_channel='segm', allow_abort=True
        )

        images_paths = []
        for exp_path, pos_foldernames in expToPosFoldersMapper.items():
            for pos_foldername in pos_foldernames:
                images_path = os.path.join(
                    exp_path, pos_foldername, 'Images'
                )
                images_paths.append(images_path)

        user_ch_file_paths = []
        for images_path in images_paths:
            print('')
            self.log(f'Processing {images_path}')
            filenames = filesystem.listdir(images_path)
            if not filenames:
                self.criticalImagesFolderEmpty(images_path)
                self.close()
                return

        if len(images_paths) == 0:
            self.criticalEmptySelection()
            self.close()
            return
            
        ref_images_path = images_paths[0]
        filenames = filesystem.listdir(ref_images_path)
        ch_names, warn = (
            ch_name_selector.get_available_channels(
                filenames, ref_images_path
        ))
        if not ch_names:
            self.criticalNoTifFound(ref_images_path)
            self.close()
            return
        elif len(ch_names) > 1:
            ch_name_selector.QtPrompt(self, ch_names)
        else:
            ch_name_selector.channel_name = ch_names[0]
        ch_name_selector.setUserChannelName()
        if ch_name_selector.was_aborted:
            self.processStopped()
            return
        else:
            user_ch_name = ch_name_selector.channel_name

        user_ch_file_paths = load.get_user_ch_paths(
            images_paths, user_ch_name
        )
        
        self.numPos = len(user_ch_file_paths)

        selectROI = False
        # Ask other questions based on first position
        img_path = user_ch_file_paths[0]
        self.posData = load.loadData(img_path, user_ch_name, QParent=self)
        self.posData.getBasenameAndChNames(qparent=self)
        self.posData.buildPaths()
        self.posData.loadImgData()
        self.posData.loadOtherFiles(
            load_segm_data=True,
            load_acdc_df=False,
            load_shifts=True,
            loadSegmInfo=True,
            load_delROIsInfo=False,
            load_dataPrep_ROIcoords=True,
            load_bkgr_data=False,
            load_last_tracked_i=False,
            load_metadata=True,
            load_dataprep_free_roi=True,
            load_customCombineMetrics=True
        )
        proceed = self.posData.askInputMetadata(
            self.numPos,
            ask_SizeT=True,
            ask_TimeIncrement=False,
            ask_PhysicalSizes=False,
            save=True,
            forceEnableAskSegm3D=True
        )
        # Store metadata for all other positions loaded
        for other_img_path in user_ch_file_paths[1:]:
            self._posData = load.loadData(other_img_path, user_ch_name, QParent=self)
            self._posData.getBasenameAndChNames(qparent=self)
            self._posData.buildPaths()
            self._posData.loadOtherFiles(
                load_segm_data=False,
                load_metadata=True,
            )
            self._posData.isSegm3D = self.posData.isSegm3D
            try:
                _SizeT = int(self._posData.metadata_df.at['SizeT', 'values'])
                if _SizeT == self.posData.SizeT:
                    continue
                
                self._posData.metadata_df.at['SizeT', 'values'] = self.posData.SizeT
                self._posData.SizeT = self.posData.SizeT
            except Exception as err:
                self._posData.SizeT = self.posData.SizeT
            
            self._posData.saveMetadata()
            
        self.isSegm3D = self.posData.isSegm3D
        self.SizeT = self.posData.SizeT
        self.SizeZ = self.posData.SizeZ
        if not proceed:
            self.processStopped()
            return
        
        # Ask which model
        win = dialogs_model_selection.QDialogSelectModel(
            parent=self, addSkipSegmButton=self.posData.SizeT>1
        )
        win.exec_()
        if win.cancel:
            self.processStopped()
            return
        
        model_name = win.selectedModel

        if model_name == 'thresholding':
            win = dialogs_model_params.QDialogAutomaticThresholding(
                parent=self, isSegm3D=self.isSegm3D
            )
            win.exec_()
            if win.cancel:
                self.processStopped()
                return
            self.model_kwargs = win.segment_kwargs

        self.log(f'Downloading {model_name} (if needed)...')
        self.downloadWin = dialogs_model_selection.downloadModel(model_name, parent=self)
        self.downloadWin.download()
        
        model_spec = self.prepareModelExecution(model_name)
        if model_spec is None:
            self.processStopped()
            return
        init_params, segment_params, url = model_spec

        # Prompt user to enter the model parameters
        out = dialogs_model_params.init_segm_model_params(
            self.posData, model_name, init_params, segment_params, 
            help_url=url, qparent=self, init_last_params=False,
            add_additional_segm_params=True
        )
        win = out.get('win')
        if win.cancel:
            self.modelExecution.cancel_preparation()
            self.processStopped()
            return
        
        if model_name != 'thresholding':
            self.model_kwargs = win.model_kwargs
        self.standardPostProcessKwargs = win.standardPostProcessKwargs
        self.customPostProcessFeatures = win.customPostProcessFeatures
        self.customPostProcessGroupedFeatures = (
            win.customPostProcessGroupedFeatures
        )

        self.applyPostProcessing = win.applyPostProcessing
        self.secondChannelName = win.secondChannelName
        
        segm_models.log_segm_params(
            model_name, win.init_kwargs, win.model_kwargs, 
            logger_func=self.logger.info, 
            preproc_recipe=win.preproc_recipe, 
            apply_post_process=self.applyPostProcessing, 
            standard_postprocess_kwargs=self.standardPostProcessKwargs, 
            custom_postprocess_features=self.customPostProcessFeatures
        )

        init_kwargs = win.init_kwargs
        self.init_model_kwargs = init_kwargs
        self.preproc_recipe = win.preproc_recipe
        self.reduce_memory_usage = win.reduceMemoryUsage
        
        if self.secondChannelName is not None:
            init_kwargs['is_rgb'] = True
        
        self.model = self.initModelExecution(init_kwargs)

        if self.model is None:
            self.logger.info('Segmentation model was not initialized correctly!')
            self.processStopped()
            return
        self.stepsWidget.setModelStart(self.model_name, self.modelStartTime)
        try:
            self.model.setupLogger(self.logger)
        except Exception as e:
            pass
        
        self.predictCcaState_model = None

        self.is_segment3DT_available = False
        if hasattr(self.model, 'is_segment3DT_available'):
            self.is_segment3DT_available = self.model.is_segment3DT_available
        elif self.acdcSegment is not None and self.posData.SizeT>1 and not self.isSegm3D:
            self.is_segment3DT_available = any(
                [name=='segment3DT' for name in dir(self.acdcSegment.Model)]
            )

        self.innerPbar_available = False
        if len(user_ch_file_paths)>1 and self.posData.SizeT>1:
            self.addPbar(add_inner=True)
            self.innerPbar_available = True
            
        # Check if there are segmentation already computed
        self.selectedSegmFile = None
        self.endFilenameSegm = 'segm.npz'
        self.isNewSegmFile = False
        askNewName = True
        isMultiSegm = False
        for img_path in user_ch_file_paths:
            images_path = os.path.dirname(img_path)
            segm_files = load.get_segm_files(images_path)
            if len(segm_files) > 0:
                isMultiSegm = True
                break
        
        sam_only_embeddings = self.model_kwargs.get('only_embeddings', False)
        self.save = not sam_only_embeddings
        if isMultiSegm and not sam_only_embeddings:
            askNewName = self.askMultipleSegm(
                segm_files, isTimelapse=self.posData.SizeT>1
            )
            if askNewName is None:
                self.save = False
                self.processStopped()
                return
        
        if self.selectedSegmFile is not None:
            self.endFilenameSegm = self.selectedSegmFile[len(self.posData.basename):]
        
        if askNewName and self.save:
            self.isNewSegmFile = True
            win = dialogs_file_selection.filenameDialog(
                basename=f'{self.posData.basename}segm',
                hintText='Insert a <b>filename</b> for the segmentation file:<br>',
                existingNames=segm_files, parent=self
            )
            win.exec_()
            if win.cancel:
                self.processStopped()
                return
            if win.entryText:
                self.endFilenameSegm = f'segm_{win.entryText}.npz'
            else:
                self.endFilenameSegm = f'segm.npz'

        # Save hyperparams
        post_process_params = {
            'applied_postprocessing': self.applyPostProcessing
        }
        post_process_params = {
            **post_process_params, 
            **self.standardPostProcessKwargs,
            **self.customPostProcessFeatures
        }
        
        for other_img_path in user_ch_file_paths:
            self._posData = load.loadData(other_img_path, user_ch_name, QParent=self)
            self._posData.getBasenameAndChNames(qparent=self)
            self._posData.buildPaths(segm_endname=self.endFilenameSegm)
            self._posData.saveSegmHyperparams(
                model_name, self.init_model_kwargs, self.model_kwargs, 
                post_process_params=post_process_params, 
                preproc_recipe=self.preproc_recipe
            )

        # Ask ROI
        selectROI = False
        cancel, useROI, useFreeHandROI = self.askHowToHandleROI()
        if cancel:
            self.processStopped()
            return

        self.useFreeHandROI = useFreeHandROI
        self.ROIdeactivatedByUser = False
        if useROI:
            # User requested ROI but it was not present --> ask later
            selectROI = self.posData.dataPrep_ROIcoords is None
        else:
            # User did not requested ROI --> discard existing ones
            self.ROIdeactivatedByUser = True

        # Check if we should launch the data prep module:
        #   1. 2D segmentation on z-stack data that was never visualized
        #      with the data prep module
        #   2. Select a ROI to segment
        isSegmInfoPresent = True
        for img_path in user_ch_file_paths:
            self._posData = load.loadData(img_path, user_ch_name, QParent=self)
            self._posData.getBasenameAndChNames(qparent=self)
            self._posData.loadOtherFiles(
                load_segm_data=False,
                loadSegmInfo=True,
            )
            if self._posData.segmInfo_df is None:
                isSegmInfoPresent = False
                break
        
        self.use3DdataFor2Dsegm = False
        if self.posData.SizeZ > 1 and not self.isSegm3D:
            cancel, use3DdataFor2Dsegm = self.askHowToHandle2DsegmOn3Ddata()
            if cancel:
                self.processStopped()
                return
            
            self.use3DdataFor2Dsegm = use3DdataFor2Dsegm
        
        segm2Don3DzPlaneViewMissing = (
            not self.isSegm3D
            and self.posData.SizeZ > 1
            and not isSegmInfoPresent
            and not self.use3DdataFor2Dsegm
        )
        segm2D_on_3D_visualized = (
            not self.isSegm3D
            and self.posData.SizeZ > 1
            and isSegmInfoPresent
            and not self.use3DdataFor2Dsegm
        )
        if segm2D_on_3D_visualized:
            # segmInfo_df exists --> check if it has channel z-slice info
            filenames = self.posData.segmInfo_df.index.get_level_values(0).unique()
            for _filename in filenames:
                if _filename.endswith(user_ch_name):
                    break
            else:
                segm2Don3DzPlaneViewMissing = True

        if segm2Don3DzPlaneViewMissing:
            win = segm_dialogs.askZPlaneView(
                user_ch_file_paths, user_ch_name, 
                self.mainWin, self._version, parent=self,
                logger_func=self.log
            )
            win.exec_()
            if win.cancel:
                self.processStopped()
                return

        elif selectROI:
            if self.posData.SizeT > 1:
                for img_path in user_ch_file_paths: 
                    dataPrep.launchDataPrepSelectROI(
                        exp_path, 
                        [img_path],
                        user_ch_name,
                        self.posData.SizeZ, 
                        mainWin=self.mainWin,
                        parent=self,
                        version=self._version,
                        logger_func=self.log
                    )
            else:
                dataPrep.launchDataPrepSelectROI(
                    exp_path, 
                    user_ch_file_paths,
                    user_ch_name,
                    self.posData.SizeZ, 
                    mainWin=self.mainWin,
                    parent=self,
                    version=self._version,
                    logger_func=self.log
                )


        if segm2Don3DzPlaneViewMissing or selectROI:
            # If data was aligned then we make sure to load it here
            user_ch_file_paths = load.get_user_ch_paths(
                images_paths,
                user_ch_name
            )
            img_path = user_ch_file_paths[0]

            self.posData = load.loadData(img_path, user_ch_name, QParent=self)
            self.posData.getBasenameAndChNames(qparent=self)
            self.posData.buildPaths()
            self.posData.loadImgData()
            self.posData.loadOtherFiles(
                load_segm_data=True,
                load_acdc_df=False,
                load_shifts=False,
                loadSegmInfo=True,
                load_delROIsInfo=False,
                load_dataPrep_ROIcoords=True,
                load_bkgr_data=False,
                load_last_tracked_i=False,
                load_metadata=True
            )
            self.posData.isSegm3D = self.isSegm3D

        isROIactive = False
        if (
                self.posData.dataPrep_ROIcoords is not None 
                and not self.ROIdeactivatedByUser
            ):
            df_roi = self.posData.dataPrep_ROIcoords.loc[0]
            isROIactive = df_roi.at['cropped', 'value'] == 0
            x0, x1, y0, y1 = df_roi['value'][:4]
            df_roi = self.posData.dataPrep_ROIcoords.loc[0]
            isROIactive = df_roi.at['cropped', 'value'] == 0
            x0, x1, y0, y1 = df_roi['value'][:4]

        self.image_chName_tracker = None
        self.do_tracking = False
        self.tracker = None
        self.track_params = {}
        self.tracker_init_params = {}
        self.trackerName = ''
        self.stopFrames = [1 for _ in range(len(user_ch_file_paths))]
        if self.posData.SizeT > 1:
            win = segm_dialogs.askStopFrameSegm(
                user_ch_file_paths, user_ch_name, parent=self
            )
            win.setFont(font)
            win.exec_()
            if win.cancel:
                self.processStopped()
                return

            self.stopFrames = win.stopFrames

            # Ask whether to track the frames
            trackers = segm_models.get_list_of_trackers()
            txt = html_utils.paragraph('''
                Do you want to track the objects?<br><br>
                If yes, <b>select the tracker</b> to use<br><br>
            ''')
            # "Do not track" answers without a selection (only OK needs one)
            win = widgets_item_views.QDialogListbox(
                'Track objects?', txt,
                trackers, additionalButtons=['Do not track'],
                multiSelection=False,
                parent=self,
                allowEmptySelection=False
            )
            win.exec_()
            if win.cancel:
                self.processStopped()
                return

            self.image_chName_tracker = None
            if win.clickedButton in win._additionalButtons:
                self.do_tracking = False
                trackerName = ''
                self.trackerName = trackerName
            else:
                self.do_tracking = True
                trackerName = win.selectedItemsText[0]
                self.trackerName = trackerName
                init_tracker_output = segm_models.init_tracker(
                    self.posData, trackerName, return_init_params=True,
                    qparent=self, execution=self.newTrackerExecution(
                        trackerName
                    )
                )
                self.tracker, self.track_params, self.tracker_init_params = (
                    init_tracker_output
                )
                if self.track_params is None:
                    self.processStopped()
                    return
                
                if 'image_channel_name' in self.track_params:
                    # Store the channel name for the tracker for loading it 
                    # in case of multiple pos
                    self.image_chName_tracker = self.track_params.pop(
                        'image_channel_name'
                    )

        self.progressLabel.setText('Starting main worker...')

        self.exp_path = exp_path
        self.user_ch_file_paths = user_ch_file_paths
        self.user_ch_name = user_ch_name
        
        proceed, measurements_kernel = self.askSaveMeasurements()
        if not proceed:
            self.logger.info('Segmentation process interrupted.')
            self.close()
            return
        self._measurements_kernel = measurements_kernel
        
        proceed = self.askRunNowOrSaveConfigFile()
        if not proceed:
            self.logger.info('Segmentation process interrupted.')
            self.close()
            return
        
        self.startRunProgress()
        t0 = time.perf_counter()
        status = self.runSegmWorkers()
        t1 = time.perf_counter()

        self.segmRunEnded(status, t1-t0)

    def segmRunEnded(self, status, total_exec_time):
        """Report the end of the segmentation run and close the window.

        Parameters
        ----------
        status : str
            Return value of `runSegmWorkers`.
        total_exec_time : float
            Execution time of the run in seconds.
        """
        if status == 'interrupted':
            # The wait loop was exited before the worker finished (e.g.,
            # the app is quitting): do not report the run as finished and
            # do not open a dialog
            self.logger.info('Segmentation process interrupted.')
            self.close()
            return

        if status == 'thread_timeout':
            # Not behind the warning
            self.stepsWidget.endRun()
            self.warnSegmWorkerThreadTimeout()
            self.close()
            return

        # 'finished' or 'error' (the error was already reported by
        # `workerCritical`)
        self.processFinished(total_exec_time)

    def startRunProgress(self):
        """Set the bars up for the run, show its steps under them and start
        their clocks."""
        if self.innerPbar_available:
            # A step per Position, the inner bar counts the frames
            self.QPbar.setMaximum(len(self.stopFrames))
        else:
            # Segmentation and tracking move the bar once per frame
            stepsPerFrame = 2 if self.do_tracking else 1
            self.QPbar.setMaximum(sum(self.stopFrames)*stepsPerFrame)
        keys = segm_progress.step_keys(
            postprocess=self.applyPostProcessing,
            track=self.do_tracking,
            save=self.save,
            measurements=self._measurements_kernel is not None,
        )
        innerEtaLabel = self.innerETA_label if self.innerPbar_available else None
        self.stepsWidget.startRun(
            segm_progress.SegmRunClock(keys, self.stopFrames),
            self.user_ch_file_paths, self.trackerName,
            self.progressLabel, self.ETA_label, self.logTerminal,
            self.modelBar, innerEtaLabel
        )

    def runSegmWorkers(self):
        """Segment the positions in `self.user_ch_file_paths` one after the
        other, each one with a new `SegmWorker` running in its own thread.

        Stops at the first error, or if a worker thread could not be
        stopped.

        Returns
        -------
        str
            How the run ended:
            - 'finished': all positions were segmented.
            - 'error': a worker raised an error (already reported by
              `workerCritical`). The remaining positions were skipped.
            - 'interrupted': the wait loop was exited before the worker
              finished (e.g., the app is quitting). The remaining positions
              were skipped.
            - 'thread_timeout': the worker finished but its thread did not
              stop within `SEGM_THREAD_STOP_TIMEOUT_MS`. The thread is kept
              in `SEGM_ORPHAN_THREADS` and the remaining positions were
              skipped.
        """
        for pos_idx, img_path in enumerate(self.user_ch_file_paths):
            stop_frame_n = self.stopFrames[pos_idx]
            segmWorker, segmThread = self.startSegmWorker(
                img_path, stop_frame_n
            )
            self.waitSegmWorker(segmWorker)
            is_error = segmWorker.is_error
            # `is_done` is False if the wait loop was exited before the
            # worker finished (e.g., when the app is quitting)
            is_done = segmWorker.is_done

            # Release the thread only after it has finished, because
            # destroying a running QThread aborts the process (see
            # `stopSegmWorkerThread`). Release it before starting the
            # next worker
            timeout_ms = self.SEGM_THREAD_STOP_TIMEOUT_MS if is_done else 1000
            stopped = self.stopSegmWorkerThread(
                segmWorker, segmThread, timeout_ms=timeout_ms
            )
            del segmWorker, segmThread

            if not is_done:
                return 'interrupted'

            if is_error:
                return 'error'

            record = self.stepsWidget.positionLine(pos_idx)
            if record is not None:
                self.log(record)
            skipped_paths = self.user_ch_file_paths[pos_idx+1:]
            if not stopped and skipped_paths:
                # If this was the last position, all positions were
                # segmented and the run is finished
                skipped_paths_txt = '\n'.join(
                    f'  - {path}' for path in skipped_paths
                )
                self.logger.warning(
                    f'Segmentation stopped after "{img_path}". '
                    f'Positions not segmented:\n{skipped_paths_txt}'
                )
                return 'thread_timeout'

        return 'finished'

    def warnSegmWorkerThreadTimeout(self):
        txt = html_utils.paragraph(f"""
            The segmentation worker thread <b>did not stop</b> within
            {self.SEGM_THREAD_STOP_TIMEOUT_MS/1000:.0f} seconds
            after segmenting a position.<br><br>
            The segmentation process was <b>stopped</b> and any remaining
            positions were <b>not segmented</b>
            (see the log for the list of positions).<br><br>
            You can run the segmentation again on the remaining positions.
        """)
        msg = widgets_message_box.myMessageBox(wrapText=False)
        msg.warning(self, 'Segmentation process stopped', txt)

    def criticalImagesFolderEmpty(self, images_path):
        err_title = 'The images folder is empty'
        err_msg = html_utils.paragraph(
            'The following folder<br><br>'
            f'<code>{images_path}</code><br><br>'
            '<b>is empty</b>.<br><br>'
        )
        msg = widgets_message_box.myMessageBox()
        msg.addShowInFileManagerButton(images_path)
        msg.critical(self, err_title, err_msg)

    def criticalEmptySelection(self):
        err_title = 'Empty selection of folders'
        err_msg = html_utils.paragraph(
            'Please select at least one experiment folder to analyse.<br><br>'
        )
        msg = widgets_message_box.myMessageBox()
        msg.critical(self, err_title, err_msg)
    
    def criticalNoTifFound(self, images_path):
        err_title = 'No .tif files found in folder.'
        err_msg = html_utils.paragraph(
            'The following folder<br><br>'
            f'<code>{images_path}</code><br><br>'
            '<b>does not contain .tif or .h5 files</b>.<br><br>'
            'Only .tif or .h5 files can be loaded with "Open Folder" button.<br><br>'
            'Try with <code>File --> Open image/video file...</code> '
            'and directly select the file you want to load.'
        )
        msg = widgets_message_box.myMessageBox()
        msg.addShowInFileManagerButton(images_path)
        msg.critical(self, err_title, err_msg)
    
    def waitSegmWorker(self, worker):
        if worker.is_done:
            return
        worker.loop.exec_()

    def stopSegmWorkerThread(self, worker, thread, timeout_ms=30000):
        """Quit the thread of a segmentation worker and wait until it has
        finished.

        Must be called before releasing the last reference to the thread,
        because destroying a QThread that is still running aborts the
        process ("QThread: Destroyed while thread is still running"). The
        worker emitting `finished` is not enough, because the thread still
        needs the GIL to finish after that.

        Parameters
        ----------
        worker : SegmWorker
            The worker running in `thread`.
        thread : QThread
            The thread to stop.
        timeout_ms : int, optional
            Maximum time in milliseconds to wait for the thread. Default
            is 30000

        Returns
        -------
        bool
            True if the thread finished. If it is still running after
            `timeout_ms`, the thread and the worker are kept alive in
            `SEGM_ORPHAN_THREADS` and False is returned.
        """
        try:
            # Needed if the wait loop was exited before the worker emitted
            # `finished` (connected to `thread.quit`)
            thread.quit()

            # Always wait, without checking `isRunning` first: `isRunning`
            # is already False while the thread is still finishing. `wait`
            # releases the GIL, which the thread needs to finish
            if thread.wait(timeout_ms):
                return True
        except RuntimeError:
            # The C++ thread was already deleted
            return True

        self.logger.warning(
            f'Segmentation worker thread did not stop within {timeout_ms} ms.'
        )
        # Keep a reference to prevent destroying a running thread
        SEGM_ORPHAN_THREADS.append((thread, worker))
        return False
    
    def _saveConfigurationFile(self, filepath):
        init_args = {
            'user_ch_name': self.user_ch_name, 
            'segm_endname': self.endFilenameSegm,
            'model_name': self.model_name,
            'tracker_name': self.trackerName, 
            'do_tracking': self.do_tracking,
            'do_postprocess': self.applyPostProcessing,
            'do_save': self.save,
            'image_channel_tracker': self.image_chName_tracker,
            'isSegm3D': self.isSegm3D,
            'use_ROI': not self.ROIdeactivatedByUser,
            'second_channel_name': self.secondChannelName,
            'use3DdataFor2Dsegm': self.use3DdataFor2Dsegm,
            'reduce_memory_usage': self.reduce_memory_usage,
            # No backend: `acdc -p` chooses the environment of the model and
            # the tracker as the GUI does (`SegmKernel.new_model_execution`)
        }
        metadata_params = {
            'SizeT': self.SizeT,
            'SizeZ': self.SizeZ
        }
        track_params = {
            key:value for key, value in self.track_params.items()
            if key != 'image'
        }
        ini_items = {
            'workflow': {'type': 'segmentation and/or tracking'},
            'initialization': init_args,
            'metadata': metadata_params,
            'init_segmentation_model_params': self.init_model_kwargs,
            'segmentation_model_params': self.model_kwargs,
            'init_tracker_params': self.tracker_init_params,
            'tracker_params': track_params,
            'standard_postprocess_features': self.standardPostProcessKwargs,
            'custom_postprocess_features': self.customPostProcessFeatures, 
        }
        preprocessing_items = config.preprocess_recipe_to_ini_items(
            self.preproc_recipe
        )
        ini_items = {**ini_items, **preprocessing_items}
                
        grouped_features = self.customPostProcessGroupedFeatures
        for category, metrics_names in grouped_features.items():
            category_params = {}
            if isinstance(metrics_names, dict):
                for channel, channel_metrics in metrics_names.items():
                    values = '\n'.join(channel_metrics)
                    values = f'\n{values}'
                    category_params[channel] = values
            else:
                values = '\n'.join(metrics_names)
                values = f'\n{values}'
                category_params['names'] = values
            ini_items[f'postprocess_features.{category}'] = category_params

        if self._measurements_kernel is not None:
            ini_items['measurements'] = (
                self._measurements_kernel.to_workflow_config_params()
            )
        
        load.save_workflow_to_config(
            filepath, ini_items, self.user_ch_file_paths, self.stopFrames
        )
        
        self.logger.info(f'Segmentation workflow saved to "{filepath}"')
        
        txt = html_utils.paragraph(
            'Segmentation workflow successfully saved to the following location:<br><br>'
            f'<code>{filepath}</code><br><br>'
            'You can run the segmentation workflow with the following command:'
        )
        command = f'acdc -p "{filepath}"'
        msg = widgets_message_box.myMessageBox(wrapText=False)
        msg.information(
            self, 'Workflow save', txt, 
            commands=(command,),
            path_to_browse=os.path.dirname(filepath)
        )
    
    def saveWorkflowToConfigFile(self):
        timestamp = datetime.datetime.now().strftime(
            r'%Y-%m-%d_%H-%M'
        )
        win = dialogs_file_selection.filenameDialog(
            parent=self, 
            ext='.ini', 
            title='Insert filename for configuration file',
            hintText='Insert filename for the configuration file',
            allowEmpty=False, 
            defaultEntry=f'{timestamp}_acdc_segm_track_workflow'
        )
        win.exec_()
        if win.cancel:
            return False
        
        config_filename = win.filename
        mostRecentPath = filesystem.getMostRecentPath()
        folder_path = dialogs_file_selection.get_existing_directory(
            allow_images_path=False,
            parent=self, 
            caption='Select folder where to save configuration file',
            basedir=mostRecentPath,
            # options=QFileDialog.DontUseNativeDialog
        )
        if not folder_path:
            return False
        
        config_filepath = os.path.join(folder_path, config_filename)
        self._saveConfigurationFile(config_filepath)
    
    def showHelpSaveMeasurements(self, parent=None):
        msg = widgets_message_box.myMessageBox(wrapText=False)
        txt = html_utils.paragraph(f"""
            If you choose to save the measurements, you will be asked to select 
            which measurements to compute and save after segmentation.<br><br>
            We recommend saving measurements <b>only if you do not plan to 
            visualize or correct the segmentations results</b>.<br><br>
            If you plan to visualize and correct segmentation results, and 
            you need the measurements, you will anyway need to compute<br>
            and save them after correcting the segmentations.
        """
        )
        msg.information(parent, 'Help - Save measurements', txt)
    
    def askSaveMeasurements(self):
        measurements_kernel = None
        
        if not self.save:
            return True, measurements_kernel
        
        acdcOutputEndname = (
            self.endFilenameSegm.replace('segm', 'acdc_output')
            .replace('.npz', '.csv')
        )
        txt = html_utils.paragraph(f"""
            Do you also want to <b>save measurements</b> in the 
            <code>{acdcOutputEndname}</code> table after segmentation?
        """)
        msg = widgets_message_box.myMessageBox(wrapText=False)
        saveButton = widgets_push_buttons.savePushButton('Yes, save measurements')
        noSaveButton = widgets_push_buttons.noPushButton('Do not save measurements')
        helpButton = widgets_push_buttons.helpPushButton('Help...')
        msg.question(
            self, 'Save measurements?', txt, 
            buttonsTexts=(
                'Cancel', helpButton, noSaveButton, saveButton
            ),
            showDialog=False
        )
        helpButton.clicked.disconnect()
        helpButton.clicked.connect(
            partial(self.showHelpSaveMeasurements, parent=msg)
        )
        msg.exec_()
        if msg.cancel:
            return False, measurements_kernel
        
        if not msg.clickedButton == saveButton:
            return True, measurements_kernel
        
        self.logger.info('Setting up measurements...')
        
        segmEndname = self.endFilenameSegm.replace('.npz', '')
        images_path = os.path.dirname(self.user_ch_file_paths[0])
        pos_path = os.path.dirname(images_path)
        exp_path = os.path.dirname(pos_path)
        pos_foldernames = [
            os.path.basename(os.path.dirname(os.path.dirname(img_path))) 
            for img_path in self.user_ch_file_paths
        ]
        selectedExpPaths = {exp_path: pos_foldernames}
        
        from cellacdc.utils import compute as utilsCompute
        self.calcMeasUtility = utilsCompute.computeMeasurmentsUtilWin(
            selectedExpPaths, self.app, segmEndname=segmEndname, 
            parent=self, doRunComputation=False
        )
        self.calcMeasUtility.runWorker(
            showProgress=False, 
            stopFrameNumber=self.stopFrames
        )
        self.waitCalcMeasUtility()
        
        measurements_kernel = self.calcMeasUtility.worker.kernel
        
        return not self.calcMeasUtility.cancel, measurements_kernel
    
    def waitCalcMeasUtility(self):
        self.waitCalcMeasUtilityTimer = QTimer(self)
        self.waitCalcMeasUtilityTimer.timeout.connect(
            partial(self.checkCalcMeasUtilityFinished, self.calcMeasUtility)
        )
        self.waitCalcMeasUtilityTimer.start(100)
        self.waitCalcMeasUtilityLoop = QEventLoop()
        self.waitCalcMeasUtilityLoop.exec_()

    def checkCalcMeasUtilityFinished(self, calcMeasUtility):
        if calcMeasUtility.isWorkerFinished:
            self.waitCalcMeasUtilityLoop.exit()
            self.waitCalcMeasUtilityTimer.stop()
    
    def askRunNowOrSaveConfigFile(self):
        txt = html_utils.paragraph("""
            Do you want to <b>run</b> the segmentation process <b>now</b><br>
            or save the  workflow to a <b>configuration file</b> and run it 
            <b>later?</b><br><br>
            With the configuration file you can also run the workflow on a<br>
            computing cluster that does not support GUI elements 
            (i.e., headless).<br>
        """)
        msg = widgets_message_box.myMessageBox(wrapText=False)
        saveButton = widgets_push_buttons.savePushButton('Save and run later')
        runNowButton = widgets_push_buttons.playPushButton('Run now')
        _, saveButton, runNowButton = msg.question(
            self, 'Run workflow now?', txt, 
            buttonsTexts=(
                'Cancel', saveButton, runNowButton
            )
        )
        if msg.cancel:
            return False
        
        if msg.clickedButton == saveButton:
            saved = self.saveWorkflowToConfigFile()
            if not saved:
                return False
        
        return msg.clickedButton == runNowButton
        
    def askMultipleSegm(self, segm_files, isTimelapse=True):
        txt = html_utils.paragraph("""
            At least one of the loaded positions <b>already contains a
            segmentation file</b>.<br><br>
            What do you want me to do?<br><br>
            <i>NOTE: you will be able to choose a stop frame later.</i><br>
        """)
        msg = widgets_message_box.myMessageBox(resizeButtons=False)
        msg.setWindowTitle('Multiple segmentation files')
        msg.addText(txt)
        if len(segm_files) > 1:
            overWriteText = 'Select segm. file to overwrite...'
        else:
            overWriteText = 'Overwrite existing segmentation file'
        overWriteButton = widgets_push_buttons.savePushButton(overWriteText)
        doNotSaveButton = widgets_push_buttons.noPushButton('Do not save')
        newButton = widgets_push_buttons.newFilePushButton('Save as...')
        msg.addCancelButton(connect=True)
        msg.addButton(overWriteButton)
        msg.addButton(newButton)
        msg.addButton(doNotSaveButton)
        if len(segm_files)>1:
            overWriteButton.clicked.disconnect()
            func = partial(
                self.selectSegmFile, segm_files, True, msg,
                overWriteButton
            )
            overWriteButton.clicked.connect(func)
        else:
            self.selectedSegmFile = segm_files[0]

        msg.exec_()
        if msg.cancel:
            return None
        elif msg.clickedButton == doNotSaveButton:
            self.save = False
            return False
        elif msg.clickedButton == newButton:
            askNewName = True
            return askNewName
        elif msg.clickedButton == overWriteButton:
            askNewName = False
            return askNewName

    def askHowToHandle2DsegmOn3Ddata(self):
        # "All z-slices" works only for models that return 2D masks from a
        # z-stack (BABY); the kernel refuses 3D masks (#1361).
        txt = html_utils.paragraph(f"""
            The data has <b>{self.posData.SizeZ} z-slices</b>, but you
            selected <b>2D segmentation masks</b>.<br><br>
            Which images should the model get?<br><br>
            <b>One z-slice or a projection</b> (selected in the Data prep
            module): works with every model.<br><br>
            <b>All z-slices</b>: only for models that make 2D masks from
            a whole z-stack, e.g., BABY. Other models return 3D masks, and
            the run stops with an error after segmenting.<br><br>
            To segment the whole z-stack with 3D masks, cancel and
            activate "Work with 3D segmentation masks (z-stack)".
        """)
        use3DButton = widgets_push_buttons.threeDPushButton(
            'Pass all z-slices to the model (e.g., BABY)'
        )
        convertTo2DButton = widgets_push_buttons.twoDPushButton(
            'Use a z-slice or projection from Data prep'
        )
        buttons = (
            'Cancel', use3DButton, convertTo2DButton
        )
        msg = widgets_message_box.myMessageBox()
        msg.question(
            self, '2D masks of z-stack data', txt, buttonsTexts=buttons
        )

        return msg.cancel, msg.clickedButton == use3DButton
    
    def selectSegmFile(self, segm_files, isOverwrite, msg, button):
        action = 'overwrite' if isOverwrite else 'concatenate to'
        selectSegmFileWin = widgets_item_views.QDialogListbox(
            'Select segmentation file',
            f'Select segmentation file to {action}:\n',
            segm_files, multiSelection=False, parent=msg,
            allowEmptySelection=False
        )
        selectSegmFileWin.exec_()
        if selectSegmFileWin.cancel:
            msg.cancel = True
            msg.cancelButton.click()
            return

        self.selectedSegmFile = selectSegmFileWin.selectedItemsText[0]
        button.clicked.disconnect()
        button.clicked.connect(msg.buttonCallBack)
        button.click()
    
    def prepareModelExecution(self, model_name):
        """Choose where `model_name` runs; see `service/model_execution.py`.

        Returns `(init_params, segment_params, url)` or None if cancelled.
        """
        from cellacdc.service import prompts as service_prompts
        self.model_name = model_name
        self.modelExecution = ModelExecution(
            model_name,
            run_in_background=self.runInBackground,
            prompt_func=lambda p: service_prompts.QtHandler(self).ask(p),
            log_func=self.log,
            output_func=self.sigWorkerOutput.emit,
        )
        spec = self.modelExecution.prepare()
        self._syncModelExecution()
        return spec

    def initModelExecution(self, init_kwargs):
        """Check the requested GPU backend in the model environment before init."""
        use_gpu = model_installs.check_gpu_requested_segm_model(init_kwargs)
        device_type = init_kwargs.get('device_type', 'cpu').lower()
        proceed = model_installs.check_gpu_available(
            self.model_name, use_gpu, qparent=self,
            cuda=device_type == 'gpu',
            directML=device_type == 'directml_gpu',
            python_exec=self.modelExecution.env_python,
        )
        if not proceed:
            self.modelExecution.cancel_preparation()
            self.logger.info('Segmentation process cancelled.')
            return None
        t0 = time.monotonic()
        model = self.modelExecution.init_model(
            init_kwargs, getattr(self, 'posData', None)
        )
        # Shown in the step list by `main`
        self.modelStartTime = time.monotonic() - t0
        self._syncModelExecution()
        return model

    def _syncModelExecution(self):
        # Read by the segmentation workers and saved in the workflow config
        execution = self.modelExecution
        self.backend_type = execution.backend_type
        self.env_python = execution.env_python
        self.acdcSegment = execution.acdcSegment
        self.backend = execution.backend
        self.backend_url = execution.backend_url

    def newTrackerExecution(self, trackerName):
        """The `ModelExecution` of a tracker that runs in a worker (stopped
        with `stopModelExecution`), or None for the trackers of the main
        environment, which run in-process."""
        from cellacdc.service import environment, prompts as service_prompts

        previous = getattr(self, 'trackerExecution', None)
        if previous is not None:
            previous.stop()
        self.trackerExecution = None
        if environment.tracker_env_name(trackerName) is None:
            return None
        self.trackerExecution = ModelExecution(
            trackerName,
            run_in_background=self.runInBackground,
            prompt_func=lambda p: service_prompts.QtHandler(self).ask(p),
            log_func=self.log,
            model_kind='tracker',
            output_func=self.sigWorkerOutput.emit,
        )
        return self.trackerExecution

    def stopModelExecution(self):
        for name in ('modelExecution', 'trackerExecution'):
            execution = getattr(self, name, None)
            if execution is not None:
                execution.stop()
        self.backend = None

    def runInBackground(self, func, *args, **kwargs):
        """Run `func` in a worker thread while keeping the GUI responsive.

        See `service.model_execution.run_in_background`.
        """
        return run_in_background(self, func, *args, log_func=self.log, **kwargs)

    def log(self, text):
        self.logger.info(text)
        try:
            self.logTerminal.appendLine(text)
            self.logTerminal.appendLine('-'*30)
        except AttributeError:
            pass

    def appendWorkerOutput(self, text):
        # Not `self.log`: the worker's lines are already in the terminal
        self.logTerminal.appendLine(text)

    def addlogTerminal(self):
        self.logTerminal = QTerminal()
        self.logTerminal.setReadOnly(True)
        font = QtGui.QFont()
        font.setPointSize(10)
        self.logTerminal.setFont(font)
        self.mainLayout.insertWidget(3, self.logTerminal)

    def reset_innerQPbar(self, num_frames):
        self.innerQPbar.setValue(0)
        self.innerQPbar.setMaximum(num_frames)

    def setPredictBuddingModel(self):
        self.downloadYeastMate = dialogs_model_selection.downloadModel('YeastMate', parent=self)
        self.downloadYeastMate.download()
        import models.YeastMate.acdcSegment as yeastmate
        self.predictCcaState_model = yeastmate.Model()

    def startSegmWorker(self, img_path, stop_frame_n):
        thread = QThread()
        # macOS gives a QThread 512 KiB of stack, too little for OpenBLAS in
        # numpy < 2 (`np.linalg.inv` in the cell volume): bus error
        thread.setStackSize(16 * 1024 * 1024)
        
        worker = SegmWorker(img_path, self, stop_frame_n)
        worker.is_error = False
        worker.is_done = False
        # Created before starting the thread so that it exists when the
        # `finished` and `critical` slots call `worker.loop.exit()`
        worker.loop = QEventLoop()

        worker.moveToThread(thread)
        worker.signals.finished.connect(thread.quit)
        # NOTE: do not connect `thread.finished` to `thread.deleteLater`. The
        # thread is owned by Python and released by the caller only after
        # `stopSegmWorkerThread` waited for it to finish.
        # Do not connect `worker.signals.finished` to `worker.deleteLater`
        # either: `SegmWorker.run` moves the worker back to the main
        # thread, where Python destroys it when the caller releases it
        # (also after `stopSegmWorkerThread`). Destroying it in the worker
        # thread can deadlock: `~QObject` holds a Qt signal-slot mutex
        # while calling `disconnectNotify` of `worker.signals` (a Python
        # subclass, so the call waits for the GIL), and the main thread
        # can hold the GIL while waiting for the same mutex (e.g., while
        # building the error dialog of `workerCritical`)

        worker.signals.finished.connect(self.segmWorkerFinished)
        worker.signals.progress.connect(self.segmWorkerProgress)
        worker.signals.progressBar.connect(self.segmWorkerProgressBar)
        worker.signals.innerProgressBar.connect(self.segmWorkerInnerProgressBar)
        worker.signals.resetInnerPbar.connect(self.reset_innerQPbar)
        worker.signals.sigStep.connect(self.stepsWidget.setStep)
        worker.signals.create_tqdm.connect(self.modelBar.create)
        worker.signals.progress_tqdm.connect(self.modelBar.update)
        worker.signals.signal_close_tqdm.connect(self.modelBar.close)
        worker.signals.critical.connect(self.workerCritical)
        
        thread.started.connect(worker.run)
        thread.start()
        
        return worker, thread
    
    @exception_handler
    def workerCritical(self, out: Tuple[QObject, Exception]):
        worker, error = out
        worker.is_error = True
        worker.is_done = True
        worker.loop.exit()
        # Not behind the error dialog
        self.stepsWidget.endRun(failed=True)
        if isinstance(error, cli.MasksNot2DError):
            # A choice of the user, not a bug: no error dialog
            self.logger.warning(str(error))
            msg = widgets_message_box.myMessageBox()
            msg.warning(
                self, 'Segmentation stopped', html_utils.paragraph(str(error))
            )
            return
        raise error

    def segmWorkerProgress(self, text):
        print('-----------------------------------------')
        self.logger.info(text)

    def segmWorkerProgressBar(self, step):
        self.QPbar.setValue(self.QPbar.value()+step)
        # With several Positions over time, this is a Position done
        # segmenting, not a frame
        if not self.innerPbar_available:
            self.stepsWidget.addFrames(step)

    def segmWorkerInnerProgressBar(self, step):
        self.stepsWidget.addFrames(step)
        # Segmentation's frames, then tracking's from the first one on
        clock = self.stepsWidget.clock
        self.innerQPbar.setValue(clock.bar_frames(clock.running))

    def segmWorkerFinished(self, worker):
        if self.innerPbar_available:
            # Some trackers don't report every frame
            self.innerQPbar.setValue(self.innerQPbar.maximum())
        worker.is_done = True
        worker.loop.exit()
    
    def processFinished(self, total_exec_time):
        short_txt = 'Segmentation process finished!'
        exec_time = round(total_exec_time)
        delta = datetime.timedelta(seconds=exec_time)
        exec_time_delta = str(delta).split(',')[-1].strip()
        h, m, s = str(exec_time_delta).split(':')
        exec_time_delta = f'{int(h):02}h:{int(m):02}m:{int(s):02}s'
        items = (
            f'Total execution time: <code>{exec_time_delta}</code><br>',
            f'Selected folder: <code>{self.exp_path}</code>'
        )
        txt = (
            'Segmentation task ended.'
            f'{html_utils.to_list(items)}'
        )
        self.stepsWidget.endRun()
        steps_left = self.QPbar.maximum()-self.QPbar.value()
        self.QPbar.setValue(self.QPbar.value()+steps_left)
        
        txt = html_utils.paragraph(
            f'{txt}<br>{misc.get_salute_string()}'
        )
        self.progressLabel.setText(short_txt)
        msg = widgets_message_box.myMessageBox(self, wrapText=False)
        msg.information(
            self, 'Segmentation task ended.', txt,
            path_to_browse=self.exp_path
        )
        try:
            del self.posData
            self.posData = None
            # from . import debugutils
            # debugutils.showRefGraph('segmWin')
        except AttributeError:
            pass
        try:
            del self._posData
            self._posData = None

        except AttributeError:
            pass
        self.close()

    def processStopped(self):
        # from . import debugutils
        # debugutils.showRefGraph('segmWin')

        self.stopModelExecution()

        msg = widgets_message_box.myMessageBox(showCentered=False)
        closeAnswer = msg.warning(
            self, 'Execution cancelled', 'Segmentation task cancelled.'
        )
        try:
            del self.posData
            self.posData = None
            # from . import debugutils
            # debugutils.showRefGraph('segmWin')
        except AttributeError:
            pass
        try:
            del self._posData
            self._posData = None
        except AttributeError:
            pass
        self.close()
    

    
    def warnSegmWorkerStillRunning(self):
        msg = widgets_message_box.myMessageBox(wrapText=False)
        txt = html_utils.paragraph("""
            Segmentation/tracking process is <b>still running.</b><br><br>
            The only way to stop the process is to <b>close Cell-ACDC</b>.<br><br>
            Are you sure you want to continue?
        """)
        noButton, yesButton = msg.warning(
            self, 'Process still running', txt, 
            buttonsTexts=(
                'No, wait for the process to end', 
                'Yes, close Cell-ACDC'
            )
        )
        if msg.cancel:
            return False
        return msg.clickedButton == yesButton

    def closeEvent(self, event):
        print('')
        self.log('Closing segmentation module...')
        if self.buttonToRestore is not None:
            button, color, text = self.buttonToRestore
            button.setText(text)
            button.setStyleSheet(
                f'QPushButton {{background-color: {color};}}')
            self.mainWin.setWindowState(Qt.WindowNoState)
            self.mainWin.setWindowState(Qt.WindowActive)
            self.mainWin.raise_()
        
        self.log('Closing segmentation module logger...')
        handlers = self.logger.handlers[:]
        for handler in handlers:
            handler.close()
            self.logger.removeHandler(handler)
        
        try:
            self.model.closeLogger()
        except Exception as e:
            pass
        
        self.stopModelExecution()
        self.stepsWidget.timer.stop()
        self.stepsWidget.clearClockLine()
        
        self.log('Segmentation module closed.')
        self.sigClosed.emit()
