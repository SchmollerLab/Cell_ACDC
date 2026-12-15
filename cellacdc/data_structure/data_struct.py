"""The data structure window createDataStructWin, which converts raw
microscopy files into the Cell-ACDC Position structure with Bio-Formats
(bioFormatsWorker, with its own worker_exception_handler that emits
critical), the symlinked-Positions window CreateSymLinkToPosWin and the
Fiji macro conversion setup InitFijiMacro.
"""
import sys
import os
import html
import logging

from typing import Literal

import shutil
import re
import traceback
import time
import datetime
import tempfile
import h5py
import uuid
import difflib
import pathlib
import numpy as np
import pandas as pd
from collections import Counter
from tqdm import tqdm
from natsort import natsorted
from pprint import pprint
from functools import wraps, partial
from itertools import permutations

from qtpy.QtWidgets import (
    QApplication, QMainWindow, QFileDialog,
    QVBoxLayout, QPushButton, QLabel, QStyleFactory,
    QWidget, QMessageBox, QPlainTextEdit, QHBoxLayout
)
from qtpy.QtCore import (
    Qt, QObject, Signal, QThread, QMutex, QWaitCondition,
    QEventLoop
)
from qtpy import QtGui

# Here we use from cellacdc because this script is laucnhed in
# a separate process that doesn't have a parent package
from cellacdc import issues_url
from cellacdc import exception_handler
from cellacdc import html_utils, printl
from cellacdc.myutils import app_info, filesystem, image_utils, installs
from cellacdc.shared.dialogs import file_selection as dialogs_file_selection
from cellacdc.shared.widgets import (
    basic_widgets as widgets_basic_widgets,
    message_box as widgets_message_box,
    push_buttons as widgets_push_buttons,
)
from . import helpers as data_structure_helpers
from .dialogs import (
    metadata as data_structure_dialogs_metadata,
    setup as data_structure_dialogs_setup,
)
from cellacdc import load, settings_csv_path
from cellacdc import cellacdc_path
from cellacdc import _palettes
from cellacdc import urls
from cellacdc import acdc_fiji_path
from cellacdc import fiji_macros
from cellacdc import acdc_regex
from cellacdc import io
from . import workers as data_structure_workers
from cellacdc.acdc_datastruct import (
    backends, convert, errors, metadata, planning, sources, workflow
)

if os.name == 'nt':
    try:
        # Set taskbar icon in windows
        import ctypes
        myappid = 'schmollerlab.cellacdc.pyqt.v1' # arbitrary string
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(myappid)
    except:
        pass

def worker_exception_handler(func):
    @wraps(func)
    def run(self):
        try:
            result = func(self)
        except Exception as error:
            result = None
            self.critical.emit(error)
            # The error dialog replaces the "task ended/cancelled" messages
            # and `finished` lets the thread quit
            self.isCriticalError = True
            self.cancelled = True
            self.finished.emit()
        return result
    return run

def make_convert_backend():
    """Backend that runs the reading and writing tasks of the GUI
    conversions in worker child processes."""
    return backends.default_backend(for_gui=True)

def _legacy_sample_dict(arrays):
    """Sample image data (one array per channel) as the metadata dialog
    expects it: the same arrays under every 'zct' dimension order."""
    return {''.join(dimsOrd): arrays for dimsOrd in permutations('zct', 3)}

class bioFormatsWorker(QObject):
    finished = Signal()
    progress = Signal(str)
    progressPbar = Signal(int)
    initPbar = Signal(int)
    criticalError = Signal(str, str, str)
    sigMoveRawMicrFilesFailed = Signal(str)
    confirmMetadata = Signal(
        str, float, int, int, int, int,
        float, str, float, float, float,
        str, list, list, str, str, object
    )
    critical = Signal(object)
    sigFinishedReadingSampleImageData = Signal(object)
    sigAskRunNowOrSaveWorkflow = Signal(object)

    def __init__(
            self, raw_src_path, rawFilenames, exp_dst_path,
            mutex, waitCond, rawDataStruct, 
            bioformats_backend: Literal['bioio', 'python-bioformats'],
            lazy_load=True, move_raw_microscopy_files=True,
            overwrite=False, add_files=False, create_new=False,
            start_pos_n=1, *, backend=None
        ):
        """`backend` runs the reading and writing tasks of the BioIO
        conversion (default: `make_convert_backend()`, worker child
        processes)."""
        QObject.__init__(self)
        self.raw_src_path = raw_src_path
        self.exp_dst_path = exp_dst_path
        self.rawFilenames = rawFilenames
        self.mutex = mutex
        self.waitCond = waitCond
        self.askReplacePosFiles = True
        self.overWriteMetadata = False
        self.trustMetadataReader = False
        self.rawDataStruct = rawDataStruct
        self.overwritePos = overwrite
        self.addFiles = add_files
        self.createNew = create_new
        self.cancel = False
        self.start_pos_n = start_pos_n
        self.bioformats_backend = bioformats_backend
        self.lazy_load = lazy_load
        self.move_raw_microscopy_files = move_raw_microscopy_files
        if backend is None:
            backend = make_convert_backend()
        self.backend = backend
        # Set by createDataStructWin.main: after the first metadata dialog
        # ask (sigAskRunNowOrSaveWorkflow) whether to convert now or save
        # a workflow file
        self.offerSaveWorkflow = False
        self._workflowOffered = False
        self.runNow = True
    
    def _readSampleDataPythonBioformats(
            self, bioformats, rawFilePath, sampleImgData, SizeC, SizeT, SizeZ,
            sampleSizeT, sampleSizeZ
        ):
        dimsIdx = {}
        allChannelsData = None
        with bioformats.ImageReader(rawFilePath) as reader:
            permut_pbar = tqdm(total=6, ncols=100)
            for dimsOrd in permutations('zct', 3):
                if allChannelsData is not None and self.bioformats_backend == 'bioio':
                    sampleImgData[''.join(dimsOrd)] = allChannelsData
                    permut_pbar.update(1)
                    continue
                
                allChannelsData = []
                idxs = self.buildIndexes(SizeC, SizeT, SizeZ, dimsOrd)
                numIter = SizeC*sampleSizeT*sampleSizeZ
                pbar = tqdm(total=numIter, ncols=100, leave=False)
                skipPermutation = False
                for c in range(SizeC):
                    dimsIdx['c'] = c
                    imgData_tz = []
                    for t in range(sampleSizeT):   
                        dimsIdx['t'] = t
                        imgData_z = []
                        for z in range(sampleSizeZ):
                            dimsIdx['z'] = z
                            try:
                                idx = self.getIndex(idxs, dimsIdx, dimsOrd)
                                imgData = reader.read(
                                    c=c, z=z, t=t, rescale=False, index=idx
                                )
                            except Exception as e:
                                skipPermutation = True
                                break
                            imgData_z.append(imgData) 
                            pbar.update()
                        if skipPermutation:
                            break               
                        imgData_z = np.array(imgData_z, dtype=imgData.dtype)
                        imgData_z = np.squeeze(imgData_z)
                        imgData_tz.append(imgData_z)
                    if not skipPermutation:
                        imgData_tz = np.array(imgData_tz, dtype=imgData.dtype)
                        imgData_tz = np.squeeze(imgData_tz)
                        allChannelsData.append(imgData_tz)
                pbar.close()
                permut_pbar.update(1)
                if not skipPermutation:
                    sampleImgData[''.join(dimsOrd)] = allChannelsData
            permut_pbar.close()

        return sampleImgData
    
    def readSampleData(self, rawFilePath, SizeC, SizeT, SizeZ):
        if self.bioformats_backend == 'bioio':
            from cellacdc import acdc_bioio_bioformats as bioformats
        else:
            import javabridge
            from cellacdc import bioformats
             
        sampleImgData = {}
        self.progress.emit('Reading sample image data...')
        
        if self.bioformats_backend == 'bioio':
            # To avoid running Java in the main process, we spawn a new 
            # process that runs a python script to read sample data, save
            # it to disk, and then load it back here.
            import subprocess
            from . import _process
            from cellacdc import bioio_sample_data_folderpath
            
            read_sample_data_py_filepath = os.path.join(
                os.path.dirname(bioformats.__file__), '_read_sample_data.py'
            )
            uuid4 = uuid.uuid4()
            command = (
                f'{sys.executable}, '
                f'{read_sample_data_py_filepath}, '
                f'-f, {rawFilePath}, '
                f'-c, {SizeC}, '
                f'-t, {SizeT}, '
                f'-z, {SizeZ},'
                f'-uuid, {uuid4}'
            )
            if not self.lazy_load:
                command = f'{command}, -a'
            
            args = [sys.executable, _process.__file__, '-c', command]
            subprocess.run(args)
            
            bioformats._utils.check_raise_exception(uuid4)
            
            allChannelsData = []
            for c in range(SizeC):
                filepath = os.path.join(
                    bioio_sample_data_folderpath, f"sample_channel_{c}.npy"
                )
                channel_data = np.load(filepath)
                allChannelsData.append(channel_data)
                os.remove(filepath)
            
            for dimsOrd in permutations('zct', 3):
                sampleImgData[''.join(dimsOrd)] = allChannelsData
        else:
            if SizeT >= 4:
                sampleSizeT = 4
            else:
                sampleSizeT = SizeT 
            if SizeZ > 20:
                sampleSizeZ = 20
            else:
                sampleSizeZ = SizeZ
            sampleImgData = self._readSampleDataPythonBioformats(
                bioformats, rawFilePath, sampleImgData, SizeC, SizeT, SizeZ,
                sampleSizeT, sampleSizeZ
            )
            
        self.sigFinishedReadingSampleImageData.emit(sampleImgData)
        return sampleImgData

    def getSizeZ(self, rawFilePath):
        if self.bioformats_backend == 'bioio':
            from cellacdc import acdc_bioio_bioformats as bioformats
        else:
            import javabridge
            from cellacdc import bioformats
            
        try:
            if rawFilePath.endswith('.ome.tif'):
                metadata = load.OMEXML(rawFilePath)
                metadataXML = metadata.omexml_string
            else:
                metadata, metadataXML = self._readMetadataBioIO(rawFilePath)
            SizeZ = int(metadata.image().Pixels.SizeZ)
            return SizeZ
        except Exception as e:
            return self.SizeZ

    def _readMetadataBioIO(self, rawFilePath):
        from cellacdc import bioio_sample_data_folderpath
        from . import _process
        from cellacdc import acdc_bioio_bioformats as bioformats
        
        import subprocess
        
        read_metadata_py_filepath = os.path.join(
            os.path.dirname(bioformats.__file__), '_read_metadata.py'
        )
        uuid4 = uuid.uuid4()
        command = (
            f'{sys.executable}, {read_metadata_py_filepath}, '
            f'-f, {rawFilePath}, '
            f'-uuid, {uuid4}'
        )
        
        args = [sys.executable, _process.__file__, '-c', command]
        subprocess.run(args)
        
        bioformats._utils.check_raise_exception(uuid4)

        metadataXML_filepath = os.path.join(
            bioio_sample_data_folderpath, 'metadataXML.txt'
        )
        metadataXML = bioformats.Metadata().init_from_file(metadataXML_filepath)

        metadata_filepath = os.path.join(
            bioio_sample_data_folderpath, 'metadata.txt'
        )
        metadata = bioformats.OMEXML().init_from_file(
            metadata_filepath, rawFilePath
        )
        return metadata, metadataXML
        
    
    def readMetadata(self, raw_src_path, filename):
        if self.bioformats_backend == 'bioio':
            from cellacdc import acdc_bioio_bioformats as bioformats
        else:
            import javabridge
            from cellacdc import bioformats
            
        rawFilePath = os.path.join(raw_src_path, filename)

        self.progress.emit('Reading OME metadata...')

        try:
            if rawFilePath.endswith('.ome.tif'):
                metadata = load.OMEXML(rawFilePath)
                metadataXML = metadata.omexml_string
            else:
                metadata, metadataXML = self._readMetadataBioIO(rawFilePath)
            self.metadata = metadata
            self.metadataXML = metadataXML
        except Exception as e:
            traceback.print_exc()
            self.isCriticalError = True
            self.criticalError.emit(
                'reading image data or metadata',
                traceback.format_exc(), filename
            )
            return True

        try:
            LensNA = float(metadata.instrument().Objective.LensNA)
        except Exception as e:
            self.progress.emit(
                '===================================================')
            self.progress.emit(rawFilePath)
            self.progress.emit('WARNING: LensNA not found in metadata.')
            self.progress.emit(
                '===================================================')
            LensNA = 1.4

        if self.rawDataStruct != 2:
            try:
                SizeS = int(metadata.get_image_count())
            except Exception as e:
                self.progress.emit(
                    '===================================================')
                self.progress.emit(rawFilePath)
                self.progress.emit('WARNING: SizeS not found in metadata.')
                self.progress.emit(
                    '===================================================')
                SizeS = 1
        else:
            SizeS = self.SizeS

        try:
            SizeZ = int(metadata.image().Pixels.SizeZ)
        except Exception as e:
            self.progress.emit(
                '===================================================')
            self.progress.emit(rawFilePath)
            self.progress.emit('WARNING: SizeZ not found in metadata.')
            self.progress.emit(
                '===================================================')
            SizeZ = 1

        try:
            SizeT = int(metadata.image().Pixels.SizeT)
        except Exception as e:
            self.progress.emit(
                '===================================================')
            self.progress.emit(rawFilePath)
            self.progress.emit('WARNING: SizeT not found in metadata.')
            self.progress.emit(
                '===================================================')
            SizeT = 1

        try:
            Pixels = metadata.image().Pixels
            TimeIncrement = float(Pixels.node.get('TimeIncrement'))
        except Exception as e:
            self.progress.emit(
                '===================================================')
            self.progress.emit(rawFilePath)
            self.progress.emit('WARNING: TimeIncrement not found in metadata.')
            self.progress.emit(
                '===================================================')
            TimeIncrement = 1.0

        try:
            Pixels = metadata.image().Pixels
            TimeIncrementUnit = Pixels.node.get('TimeIncrementUnit')
            if TimeIncrementUnit is None:
                raise
        except Exception as e:
            self.progress.emit(
                '===================================================')
            self.progress.emit(rawFilePath)
            self.progress.emit('WARNING: TimeIncrementUnit not found in metadata.')
            self.progress.emit(
                '===================================================')
            TimeIncrementUnit = 's'

        try:
            SizeC = int(metadata.image().Pixels.SizeC)
        except Exception as e:
            self.progress.emit(
                '===================================================')
            self.progress.emit(rawFilePath)
            self.progress.emit('WARNING: SizeC not found in metadata.')
            self.progress.emit(
                '===================================================')
            SizeC = 1

        try:
            PhysicalSizeX = float(metadata.image().Pixels.PhysicalSizeX)
        except Exception as e:
            self.progress.emit(
                '===================================================')
            self.progress.emit(rawFilePath)
            self.progress.emit('WARNING: PhysicalSizeX not found in metadata.')
            self.progress.emit(
                '===================================================')
            PhysicalSizeX = 1.0

        try:
            PhysicalSizeY = float(metadata.image().Pixels.PhysicalSizeY)
        except Exception as e:
            self.progress.emit(
                '===================================================')
            self.progress.emit(rawFilePath)
            self.progress.emit('WARNING: PhysicalSizeY not found in metadata.')
            self.progress.emit(
                '===================================================')
            PhysicalSizeY = 1.0

        try:
            PhysicalSizeZ = float(metadata.image().Pixels.PhysicalSizeZ)
        except Exception as e:
            self.progress.emit(
                '===================================================')
            self.progress.emit(rawFilePath)
            self.progress.emit('WARNING: PhysicalSizeZ not found in metadata.')
            self.progress.emit(
                '===================================================')
            PhysicalSizeZ = 1.0

        try:
            Pixels = metadata.image().Pixels
            PhysicalSizeUnit = Pixels.node.get('PhysicalSizeXUnit')
            if PhysicalSizeUnit is None:
                raise
        except Exception as e:
            self.progress.emit(
                '===================================================')
            self.progress.emit(rawFilePath)
            self.progress.emit('WARNING: PhysicalSizeUnit not found in metadata.')
            self.progress.emit(
                '===================================================')
            PhysicalSizeUnit = 'μm'

        try:
            ImageName = metadata.image().Name
            if ImageName is None:
                raise
        except Exception as e:
            self.progress.emit(
                '===================================================')
            self.progress.emit(rawFilePath)
            self.progress.emit('WARNING: Image Name not found in metadata.')
            self.progress.emit(
                '===================================================')
            ImageName = ''


        if self.rawDataStruct != 2:
            try:
                chNames = ['']*SizeC
                for c in range(SizeC):
                    try:
                        chNames[c] = metadata.image().Pixels.Channel(c).Name
                    except Exception as e:
                        pass
            except Exception as e:
                self.progress.emit(
                    '===================================================')
                self.progress.emit(rawFilePath)
                self.progress.emit('WARNING: chNames not found in metadata.')
                self.progress.emit(
                    '===================================================')
                chNames = ['']*SizeC
        else:
            chNames = self.chNames
            SizeC = len(self.chNames)

        if self.rawDataStruct != 2:
            try:
                emWavelens = [500.0]*SizeC
                for c in range(SizeC):
                    try:
                        Channel = metadata.image().Pixels.Channel(c)
                        emWavelen = Channel.node.get("EmissionWavelength")
                        emWavelens[c] = float(emWavelen)
                    except Exception as e:
                        emWavelens[c] = 0.0
            except Exception as e:
                traceback.print_exc()
                self.progress.emit(
                    '===================================================')
                self.progress.emit(rawFilePath)
                self.progress.emit('WARNING: EmissionWavelength not found in metadata.')
                self.progress.emit(
                    '===================================================')
                emWavelens = [500.0]*SizeC
        else:
            emWavelens = [500.0]*SizeC

        if self.trustMetadataReader:
            self.LensNA = LensNA
            self.SizeT = SizeT
            self.SizeZ = SizeZ
            self.SizeC = SizeC
            self.SizeS = SizeS
            self.TimeIncrement = TimeIncrement
            self.PhysicalSizeX = PhysicalSizeX
            self.PhysicalSizeY = PhysicalSizeY
            self.PhysicalSizeZ = PhysicalSizeZ
            # self.chNames = chNames
            self.emWavelens = emWavelens
            return False

        sampleImgData = None
        while True:
            self.mutex.lock()
            if self.rawDataStruct != 2:
                sampleImgData = self.readSampleData(
                    rawFilePath, SizeC, SizeT, SizeZ
                )
            self.confirmMetadata.emit(
                filename, LensNA, SizeT, SizeZ, SizeC, SizeS,
                TimeIncrement, TimeIncrementUnit, PhysicalSizeX, PhysicalSizeY,
                PhysicalSizeZ, PhysicalSizeUnit, chNames, emWavelens, ImageName,
                rawFilePath, sampleImgData
            )
            self.waitCond.wait(self.mutex)
            self.mutex.unlock()

            if self.metadataWin.cancel:
                return True
            
            if not self.metadataWin.requestedReadingSampleImageDataAgain:
                break
            LensNA = self.metadataWin.LensNA
            SizeT = self.metadataWin.SizeT
            SizeZ = self.metadataWin.SizeZ
            SizeC = self.metadataWin.SizeC
            SizeS = self.metadataWin.SizeS
            TimeIncrement = self.metadataWin.TimeIncrement
            PhysicalSizeX = self.metadataWin.PhysicalSizeX
            PhysicalSizeY = self.metadataWin.PhysicalSizeY
            PhysicalSizeZ = self.metadataWin.PhysicalSizeZ
            chNames = self.metadataWin.chNames
            emWavelens = self.metadataWin.emWavelens

        if self.metadataWin.cancel:
            return True
        elif self.metadataWin.overWrite:
            self.overWriteMetadata = True
        elif self.metadataWin.trust:
            self.trustMetadataReader = True

        self.to_h5 = self.metadataWin.to_h5
        self.LensNA = self.metadataWin.LensNA
        self.SizeT = self.metadataWin.SizeT
        self.SizeZ = self.metadataWin.SizeZ
        self.SizeC = self.metadataWin.SizeC
        self.SizeS = self.metadataWin.SizeS
        self.TimeIncrement = self.metadataWin.TimeIncrement
        self.PhysicalSizeX = self.metadataWin.PhysicalSizeX
        self.PhysicalSizeY = self.metadataWin.PhysicalSizeY
        self.PhysicalSizeZ = self.metadataWin.PhysicalSizeZ
        self.selectedPos = self.metadataWin.selectedPos
        self.chNames = self.metadataWin.chNames
        self.timeRangeToSave = self.metadataWin.timeRangeToSave
        self.saveChannels = self.metadataWin.saveChannels
        self.emWavelens = self.metadataWin.emWavelens
        self.addImageName = self.metadataWin.addImageName
        
        return False

    def saveToPosFolder(
            self, p, raw_src_path, exp_dst_path, filename, series, pos_n,
            p_idx=0,
        ):
        rawFilePath = os.path.join(raw_src_path, filename)

        if os.path.basename(raw_src_path) == 'raw_microscopy_files':
            raw_src_path = os.path.dirname(raw_src_path)

        in_file_pos_name = f'Position_{p+1}'
        savePos = (
            'All Positions' in self.selectedPos 
            or in_file_pos_name in self.selectedPos
        )
        
        if not savePos:
            self.progressPbar.emit(self.SizeC)
            return False

        pos_path = os.path.join(exp_dst_path, f'Position_{pos_n}')
        images_path = os.path.join(pos_path, 'Images')

        if os.path.exists(images_path) and self.overwritePos:
            shutil.rmtree(images_path)
        
        if os.path.exists(images_path) and self.createNew:
            images_path = re.sub(
                r'Position_\d+', f'Position_{pos_n}', images_path
            )
        
        if not os.path.exists(images_path):
            os.makedirs(images_path, exist_ok=True)
        
        self.saveData(
            images_path, rawFilePath, filename, p, series, pos_n, p_idx=p_idx,
        )
        
        return False

    def _saveDataPythonBioformats(
            self, bioformats, rawFilePath, series, images_path, filenameNOext, 
            s0p, idxs
        ):
        SizeZ = self.getSizeZ(rawFilePath)
        with bioformats.ImageReader(rawFilePath) as reader:
            iter = enumerate(zip(self.chNames, self.saveChannels))
            for c, (chName, saveCh) in iter:
                self.progressPbar.emit(1)
                if not saveCh:
                    continue

                self.progress.emit(
                    f'  Saving channel {c+1}/{len(self.chNames)} ({chName})'
                )
                self.saveImgDataChannel(
                    reader, series, images_path, filenameNOext, s0p,
                    chName, c, idxs, SizeZ
                )
    
    def _saveDataPythonBioformatsSingleChannel(
            self, bioformats, rawFilePath, series, images_path, filenameNOext, 
            s0p, idxs, chName, c_idx
        ):
        SizeZ = self.getSizeZ(rawFilePath)
        with bioformats.ImageReader(rawFilePath) as reader:
            self.progress.emit(
                f'  Saving channel {c_idx+1}/{len(self.chNames)} ({chName})'
            )
            imgData_ch = []
            self.saveImgDataChannel(
                reader, series, images_path, filenameNOext, s0p,
                chName, 0, idxs, SizeZ
            )
    
    def removeInvalidCharacters(self, chName_in):
        # Remove invalid charachters
        chName = "".join(
            c if c.isalnum() or c=='_' or c=='' else '_' for c in chName_in
        )
        trim_ = chName.endswith('_')
        while trim_:
            chName = chName[:-1]
            trim_ = chName.endswith('_')

    def getFilename(
            self, filenameNOext, s0p, appendTxt, series, ext, 
            return_basename=False
        ):
        # Do not allow dots in the filename since it breaks stuff here and there
        filenameNOext = filenameNOext.replace('.', '_')
        if self.addImageName:
            try:
                ImageName = self.metadata.image(index=series).Name
                if not isinstance(ImageName, str):
                    raise
            except Exception as e:
                ImageName = ''
            self.removeInvalidCharacters(ImageName)
            basename = f'{filenameNOext}_{ImageName}_s{s0p}_'
            filename = f'{basename}{appendTxt}{ext}'
        else:
            basename = f'{filenameNOext}_s{s0p}_'
            filename = f'{basename}{appendTxt}{ext}'
        if return_basename:
            return filename, basename
        else:
            return filename
    
    def buildIndexes(self, SizeC, SizeT, SizeZ):
        SizesCTZ = {'c': SizeC, 't': SizeT, 'z': SizeZ}
        idxs = {}
        k_key, i_key, j_key = 'ztc'
        idx = 0

        for k in range(SizesCTZ[k_key]):
            for i in range(SizesCTZ[i_key]):
                for j in range(SizesCTZ[j_key]):
                    idxs[(k,i,j)] = idx
                    idx += 1
        return idxs

    def getIndex(self, idxs, dimsIdx):
        dims = tuple([dimsIdx.get(v, 0) for v in 'ztc'])
        return idxs[dims]
            
    def saveImgDataChannel(
            self, reader, series, images_path, filenameNOext, s0p, chName,
            ch_idx, idxs, SizeZ
        ):
        savedSizeT = self.timeRangeToSave[1] - self.timeRangeToSave[0] + 1
        if self.to_h5:
            filename = self.getFilename(
                filenameNOext, s0p, chName, series, '.h5'
            )
            tempDir = tempfile.mkdtemp()
            tempFilepath = os.path.join(tempDir, filename)
            print('==========================================================')
            print(f'.h5 tempfile: "{tempFilepath}"')
            print('==========================================================')
            h5f = h5py.File(tempFilepath, 'w')
            # Read SizeX and SizeY from the shape of one image
            imgData = reader.read(
                c=ch_idx, z=0, t=0, series=series, rescale=False
            )
            shape = (savedSizeT, SizeZ, *imgData.shape)
            chunks = (1,1,*imgData.shape)
            imgData_ch = h5f.create_dataset(
                'data', shape, dtype=imgData.dtype,
                chunks=chunks, shuffle=False
            )
        else:
            filename = self.getFilename(
                filenameNOext, s0p, chName, series, '.tif'
            )
            imgData_ch = []

        framesRange = range(
            self.timeRangeToSave[0]-1, 
            self.timeRangeToSave[1]
        )
        filePath = os.path.join(images_path, filename)
        dimsIdx = {'c': ch_idx} 
        numFrames = len(framesRange)
        num_imgs = numFrames*SizeZ
        pbar = tqdm(
            total=num_imgs, 
            ncols=100, 
            desc=f'Reading image (z 0/{SizeZ}, t 0/{numFrames})'
        )
        for out_t, t in enumerate(framesRange):
            imgData_z = []
            dimsIdx['t'] = t
            for z in range(SizeZ):
                pbar.set_description(
                    f'Reading image (z {z+1}/{SizeZ}, t {out_t+1}/{numFrames})'
                )
                dimsIdx['z'] = z
                if self.rawDataStruct != 2:
                    idx = self.getIndex(idxs, dimsIdx)
                else:
                    idx = None
                imgData = reader.read(
                    c=ch_idx, z=z, t=t, series=series, rescale=False,
                    index=idx
                )
                if self.to_h5:
                    imgData_ch[out_t, z] = imgData
                else:
                    imgData_z.append(imgData)
                
                pbar.update()

            if not self.to_h5:
                imgData_z = np.squeeze(np.array(imgData_z, dtype=imgData.dtype))
                imgData_ch.append(imgData_z)
        pbar.close()
        
        if not self.to_h5:
            imgData_ch = np.squeeze(np.array(imgData_ch, dtype=imgData.dtype))
            image_utils.to_tiff(
                filePath, imgData_ch, 
                SizeT=savedSizeT,
                SizeZ=self.SizeZ,
                TimeIncrement=self.TimeIncrement,
                PhysicalSizeZ=self.PhysicalSizeZ,
                PhysicalSizeY=self.PhysicalSizeY,
                PhysicalSizeX=self.PhysicalSizeX,
            )
        else:
            h5f.close()
            shutil.move(tempFilepath, filePath)
            shutil.rmtree(tempDir)

    def saveData(
            self, images_path, rawFilePath, filename, p, series, pos_n,
            p_idx=0
        ):
        if self.bioformats_backend == 'bioio':
            from cellacdc import acdc_bioio_bioformats as bioformats
        else:
            import javabridge
            from cellacdc import bioformats
        
        s0p = str(pos_n).zfill(self.numPosDigits)
        self.progress.emit(
            f'Position {pos_n}/{self.numPos}: saving data to {images_path}...'
        )
        filenameNOext, ext = os.path.splitext(filename)

        metadataXML_path = os.path.join(
            images_path,
            self.getFilename(filenameNOext, s0p, 'metadataXML', series, '.txt')
        )
        with open(metadataXML_path, 'w', encoding="utf-8") as txt:
            txt.write(str(self.metadataXML))

        metadata_filename, basename = self.getFilename(
            filenameNOext, s0p, 'metadata', series, '.csv', 
            return_basename=True
        )
        metadata_csv_path = os.path.join(images_path, metadata_filename)
        savedSizeT = (
            self.timeRangeToSave[1] - self.timeRangeToSave[0] + 1
        )
        df = pd.DataFrame({
            'LensNA': self.LensNA,
            'SizeT': savedSizeT,
            'SizeZ': self.SizeZ,
            'TimeIncrement': self.TimeIncrement,
            'PhysicalSizeZ': self.PhysicalSizeZ,
            'PhysicalSizeY': self.PhysicalSizeY,
            'PhysicalSizeX': self.PhysicalSizeX,
            'basename': basename
        }, index=['values']).T
        df.index.name = 'Description'

        ch_metadata = [
            chName for c, chName in enumerate(self.chNames)
            if self.saveChannels[c]
        ]
        description = [
            f'channel_{c}_name' for c in range(self.SizeC) 
            if self.saveChannels[c]
        ]
        ch_metadata.extend([
            wavelen for c, wavelen in enumerate(self.emWavelens)
            if self.saveChannels[c]
        ])
        description.extend([
            f'channel_{c}_emWavelen' for c in range(self.SizeC)
            if self.saveChannels[c]
        ])

        df_channelNames = pd.DataFrame({
            'Description': description,
            'values': ch_metadata
        }).set_index('Description')

        df = pd.concat([df, df_channelNames])

        if os.path.exists(metadata_csv_path):
            # Keep channel names already existing and not saved now
            existing_df = pd.read_csv(metadata_csv_path).set_index('Description')
            for c, chName in enumerate(self.chNames):
                if self.saveChannels[c]:
                    continue
                chName_idx = f'channel_{c}_name'
                chWavelen_idx = f'channel_{c}_emWavelen'
                try:
                    existing_chName = existing_df.at[chName_idx, 'values']
                    df.at[chName_idx, 'values'] = existing_chName
                except Exception as e:
                    traceback.print_exc()
                    pass
                
                try:
                    existing_chWavelen = existing_df.at[chWavelen_idx, 'values']
                    df.at[chWavelen_idx, 'values'] = existing_chWavelen
                except Exception as e:
                    traceback.print_exc()
                    pass

        df.to_csv(metadata_csv_path)

        idxs = self.buildIndexes(self.SizeC, self.SizeT, self.SizeZ)
        if self.rawDataStruct != 2:     
            if self.bioformats_backend == 'bioio':
                import subprocess
                from . import _process
                
                save_data_py_filepath = os.path.join(
                    os.path.dirname(bioformats.__file__), '_save_data.py'
                )
                zyx_physical_sizes = (
                    self.PhysicalSizeZ, self.PhysicalSizeY, self.PhysicalSizeX
                )
                zyx_physical_sizes = " ".join(
                    [str(val) for val in zyx_physical_sizes]
                )
                uuid4 = uuid.uuid4()
                command = (
                    f'{sys.executable}, {save_data_py_filepath}, '
                    f'-f, {rawFilePath}, '
                    f'-d, {" ".join([str(val) for val in self.saveChannels])}, '
                    f'-c, {" ".join(self.chNames)}, '
                    f'-s, {series}, '
                    f'-i, {images_path}, '
                    f'-p, {filenameNOext}, '
                    f'-pos, {s0p}, '
                    f'-t, {self.SizeT}, '
                    f'-z, {self.getSizeZ(rawFilePath)}, '
                    f'-time_increment, {self.TimeIncrement}, '
                    f'-zyx, {zyx_physical_sizes}, '
                    f'-r, {" ".join([str(val) for val in self.timeRangeToSave])}, '
                    f'-uuid, {uuid4}'
                )
                if self.to_h5:
                    command = f'{command}, -to_h5'
                
                if not self.lazy_load:
                    command = f'{command}, -a'
                
                if self.useSymLink:
                    command = f'{command}, -u'
                    
                args = [sys.executable, _process.__file__, '-c', command]
                subprocess.run(args)
                
                bioformats._utils.check_raise_exception(uuid4)
                
                self.progressPbar.emit(len(self.chNames))
            else:  
                self._saveDataPythonBioformats(
                    bioformats, rawFilePath, series, images_path, 
                    filenameNOext, s0p, idxs
                )

        elif self.rawDataStruct == 2:
            iter = enumerate(zip(self.chNames, self.saveChannels))
            pos_rawFilenames = []
            basename = filename
            for c, (chName, saveCh) in iter:
                self.progressPbar.emit(1)
                if not saveCh:
                    continue

                rawFilename = f'{basename}{pos_n}_{chName}'
                pos_rawFilenames.append(rawFilename)
                raw_src_path = os.path.dirname(rawFilePath)
                rawFilePath = [
                    os.path.join(raw_src_path, f)
                    for f in filesystem.listdir(raw_src_path)
                    if f.find(rawFilename)!=-1
                ][0]

                if self.bioformats_backend == 'bioio':
                    import subprocess
                    from . import _process
                    
                    save_data_py_filepath = os.path.join(
                        os.path.dirname(bioformats.__file__), 
                        '_save_data_single_channel.py'
                    )
                    zyx_physical_sizes = (
                        self.PhysicalSizeZ, 
                        self.PhysicalSizeY, 
                        self.PhysicalSizeX
                    )
                    zyx_physical_sizes = " ".join(
                        [str(val) for val in zyx_physical_sizes]
                    )
                    uuid4 = uuid.uuid4()
                    command = (
                        f'{sys.executable}, {save_data_py_filepath}, '
                        f'-f, {rawFilePath}, '
                        f'-d, {" ".join([str(val) for val in self.saveChannels])}, '
                        f'-c, {chName}, '
                        f'-ch_idx, {c}, '
                        f'-s, {series}, '
                        f'-i, {images_path}, '
                        f'-p, {filenameNOext}, '
                        f'-pos, {s0p}, '
                        f'-t, {self.SizeT}, '
                        f'-z, {self.getSizeZ(rawFilePath)}, '
                        f'-time_increment, {self.TimeIncrement}, '
                        f'-zyx, {zyx_physical_sizes}, '
                        f'-r, {" ".join([str(val) for val in self.timeRangeToSave])}, '
                        f'-uuid, {uuid4}'
                    )
                    if self.to_h5:
                        command = f'{command}, -to_h5'
                    
                    if self.useSymLink:
                        command = f'{command}, -u'
                    
                    args = [sys.executable, _process.__file__, '-c', command]
                    subprocess.run(args)
                    
                    bioformats._utils.check_raise_exception(uuid4)
                    
                    self.progressPbar.emit(1)
                else:  
                    self._saveDataPythonBioformatsSingleChannel(
                        bioformats, rawFilePath, series, images_path, 
                        filenameNOext, s0p, idxs, chName, c
                    )

            if self.moveOtherFiles or self.copyOtherFiles:
                # Move the other files present in the folder if they
                # contain "otherFilename" in the name
                otherFilename = f'{basename}{pos_n}'
                rawFilePath = set()
                for f in filesystem.listdir(raw_src_path):
                    notRawFile = all(
                        [f.find(rawName)==-1 for rawName in pos_rawFilenames]
                    )
                    isPosFile = f.find(otherFilename)!=-1
                    if isPosFile and notRawFile:
                        rawFilePath.add(os.path.join(raw_src_path, f))

                for file in rawFilePath:
                    # Determine basename, posNum and chName to build
                    # filename as "basename_s01_chName.ext"
                    _filename = os.path.basename(file)
                    m = re.findall(fr'{basename}(\d+)_(.+)', _filename)
                    if not m or len(m[0])!=2:
                        dst = os.path.join(images_path, _filename)
                    else:
                        _chNameWithExt = m[0][1]
                        _filename = f'{filenameNOext}_s{s0p}_{_chNameWithExt}'
                        dst = os.path.join(images_path, _filename)
                    if self.moveOtherFiles:
                        try:
                            shutil.move(file, dst)
                        except Exception as e:
                            self.progress.emit(e)
                    elif self.copyOtherFiles:
                        try:
                            shutil.copy(file, dst)
                        except Exception as e:
                            self.progress.emit(e)
    
    @worker_exception_handler
    def run(self):
        if self.bioformats_backend != 'bioio':
            return self._run_legacy_python_bioformats()

        self.cancelled = False
        self.isCriticalError = False
        if getattr(self, 'moveOtherFiles', False):
            other_files = 'move'
        elif getattr(self, 'copyOtherFiles', False):
            other_files = 'copy'
        else:
            other_files = 'leave'
        request = convert.ConvertRequest(
            src_dir=self.raw_src_path,
            dst_dir=self.exp_dst_path,
            layout=sources.RawLayout(self.rawDataStruct),
            files=tuple(self.rawFilenames),
            on_existing=planning.OnExisting.from_gui_flags(
                overwrite=self.overwritePos, add_files=self.addFiles,
                create_new=self.createNew
            ),
            start_pos_n=self.start_pos_n,
            move_raw=self.move_raw_microscopy_files,
            use_symlinks=getattr(self, 'useSymLink', False),
            lazy_load=self.lazy_load,
            other_files=other_files,
            one_per_channel=getattr(self, 'one_per_channel', None),
            schedule='interactive',
        )
        self.request = request
        callbacks = convert.ConvertCallbacks(
            log=self._emit_log,
            progress_init=self.initPbar.emit,
            progress_step=self.progressPbar.emit,
            confirm=self._confirm_settings,
            warn=self._emit_metadata_warning,
        )
        try:
            result = convert.convert(
                request, callbacks=callbacks, backend=self.backend
            )
            self.cancelled = result.cancelled
        except errors.ConversionCancelled:
            self.cancelled = True
        except errors.MetadataReadError as err:
            self.isCriticalError = True
            self.cancelled = True
            self.criticalError.emit(
                'reading image data or metadata', err.details, err.filename
            )
        except errors.MoveRawFilesError as err:
            if not err.permission:
                raise
            self.cancelled = True
            # createDataStructWin.moveRawMicroscopyFilesFailed emits finished
            self.sigMoveRawMicrFilesFailed.emit(err.details)
            return
        self.finished.emit()

    def _emit_log(self, text, level='INFO'):
        self.progress.emit(text)

    def _emit_metadata_warning(self, warning):
        for line in warning.gui_lines():
            self.progress.emit(line)

    def _confirm_settings(self, ctx):
        """Confirm hook of `convert` (runs in the worker thread): show the
        metadata dialog of one file through `confirmMetadata` (answered by
        `createDataStructWin.askConfirmMetadata`) and wait for it.

        After SizeT, SizeZ or SizeC were edited, the preview (eye) button
        closes the dialog: the sample image data is read again with the
        edited values and the dialog is shown again. Returns None when the
        user cancels.
        """
        resolved = ctx.resolved
        values = dict(
            LensNA=resolved.lens_na, SizeT=resolved.size_t,
            SizeZ=resolved.size_z, SizeC=resolved.size_c,
            SizeS=resolved.size_s, TimeIncrement=resolved.time_increment,
            PhysicalSizeX=resolved.physical_size_x,
            PhysicalSizeY=resolved.physical_size_y,
            PhysicalSizeZ=resolved.physical_size_z,
            chNames=list(resolved.channel_names),
            emWavelens=list(resolved.em_wavelens)
        )
        while True:
            sampleImgData = None
            if self.rawDataStruct != 2:
                # Read before locking the mutex (a failing read must not
                # leave it locked)
                self.progress.emit('Reading sample image data...')
                arrays = ctx.read_sample(
                    values['SizeC'], values['SizeT'], values['SizeZ']
                )
                sampleImgData = _legacy_sample_dict(arrays)
                self.sigFinishedReadingSampleImageData.emit(sampleImgData)
            args = metadata.confirm_signal_args(
                resolved, filename=ctx.filename, raw_path=ctx.raw_path,
                sample=sampleImgData, values=values
            )
            # The mutex is held from the emit until `wait` releases it, so
            # the GUI thread can wake this thread only once it waits
            self.mutex.lock()
            try:
                self.confirmMetadata.emit(*args)
                self.waitCond.wait(self.mutex)
            finally:
                self.mutex.unlock()

            metadataWin = self.metadataWin
            if metadataWin.cancel:
                return None

            if not metadataWin.requestedReadingSampleImageDataAgain:
                break

            # Values as edited (units are converted only by "Ok")
            values = {key: getattr(metadataWin, key) for key in values}

        settings, apply_to_next = metadata.settings_from_dialog_values(
            metadataWin, file_size_t=ctx.raw.size_t
        )
        if self.offerSaveWorkflow and not self._workflowOffered:
            self._workflowOffered = True
            if not self._askRunNow(ctx, settings, apply_to_next):
                return None
        return convert.ConfirmResult(settings, apply_to_next)

    def _askRunNow(self, ctx, settings, apply_to_next):
        """After the first metadata dialog (before any file is moved or
        written): ask the GUI (`sigAskRunNowOrSaveWorkflow`, answered by
        `createDataStructWin.askRunNowOrSaveWorkflow`) whether to convert
        now or to save a workflow file and stop, and wait for the answer.

        The signal carries the `workflow.ConvertWorkflow` of the conversion,
        or the exception that building it raised (the GUI then offers only
        "Run now"). Returns False when the conversion must stop (workflow
        saved or cancelled)."""
        try:
            convertWorkflow = workflow.gui_convert_workflow(
                self.request, ctx, settings, apply_to_next
            )
        except Exception as err:
            convertWorkflow = err
        self.runNow = False
        self.mutex.lock()
        try:
            self.sigAskRunNowOrSaveWorkflow.emit(convertWorkflow)
            self.waitCond.wait(self.mutex)
        finally:
            self.mutex.unlock()
        return self.runNow

    def _run_legacy_python_bioformats(self):
        """Conversion with the python-bioformats (Java) backend, unchanged
        (the BioIO backend converts with `convert` in `run`)."""
        exp_dst_path = self.exp_dst_path
        raw_src_path = self.raw_src_path
        
        if self.bioformats_backend == 'python-bioformats':
            import javabridge
            from cellacdc import bioformats
            javabridge.start_vm(class_path=bioformats.JARS, run_headless=True)
            self.progress.emit('Java VM running.')
            
        self.cancelled = False
        self.isCriticalError = False

        for filename in self.rawFilenames:
            raw_src_path, error = self.move_to_raw_microscopy_files_folder(
                self.raw_src_path, exp_dst_path, filename    
            )
            if error:
                if self.bioformats_backend == 'python-bioformats':
                    javabridge.kill_vm()
                self.cancelled = True
                self.sigMoveRawMicrFilesFailed.emit(error)
                return

        for p, filename in enumerate(self.rawFilenames):
            pos_n = p + self.start_pos_n
            if self.rawDataStruct == 0:
                if not self.overWriteMetadata:
                    cancel = self.readMetadata(raw_src_path, filename)
                    if cancel:
                        self.cancelled = True
                        break
                
                self.numPos = self.SizeS
                self.numPosDigits = len(str(self.numPos))
                if p == 0:
                    self.initPbar.emit(self.numPos*self.SizeC)
                
                for in_file_p in range(self.SizeS):
                    cancel = self.saveToPosFolder(
                        in_file_p, raw_src_path, exp_dst_path, filename, 
                        in_file_p, pos_n+in_file_p
                    )
                    if cancel:
                        self.cancelled = True
                        break

            elif self.rawDataStruct == 1:
                if not self.overWriteMetadata:
                    cancel = self.readMetadata(raw_src_path, filename)
                    if cancel:
                        self.cancelled = True
                        break
                
                self.numPos = len(self.rawFilenames)
                self.numPosDigits = len(str(self.numPos))
                if p == 0:
                    self.initPbar.emit(self.numPos*self.SizeC)
                cancel = self.saveToPosFolder(
                    p, raw_src_path, exp_dst_path, filename, 0, pos_n
                )
                if cancel:
                    self.cancelled = True
                    break

            else:
                break

        if self.rawDataStruct == 2:
            filename = self.rawFilenames[0]
            if not self.overWriteMetadata:
                cancel = self.readMetadata(raw_src_path, filename)
                if cancel:
                    self.cancelled = True
                    if self.bioformats_backend == 'python-bioformats':
                        javabridge.kill_vm()
                    self.finished.emit()
                    return
            
            self.numPos = len(self.posNums)
            self.numPosDigits = len(str(self.numPos))
            self.initPbar.emit(self.numPos*self.SizeC)
            for p_idx, pos in enumerate(self.posNums):
                p = pos-1
                abort = self.saveToPosFolder(
                    p, raw_src_path, exp_dst_path, self.basename, 0,
                    pos, p_idx=p_idx
                )
                if abort:
                    self.cancelled = True
                    break

        if self.bioformats_backend == 'python-bioformats':
            javabridge.kill_vm()
        self.finished.emit()
    
    def move_to_raw_microscopy_files_folder(
            self, raw_src_path, dst_folder_path, filename
        ):    
        # Move files to raw_microscopy_files folder
        if self.cancelled:
            return raw_src_path, ''
        
        if not self.move_raw_microscopy_files:
            return raw_src_path, ''
        
        foldername = os.path.basename(raw_src_path)
        if foldername == 'raw_microscopy_files':
            return raw_src_path, ''
        
        rawFilePath = os.path.join(raw_src_path, filename)
        raw_dst_path = os.path.join(dst_folder_path, 'raw_microscopy_files')
        try:
            io.move_raw_microscopy_file(rawFilePath, raw_dst_path)
            return raw_dst_path, ''
        except PermissionError as e:
            return raw_src_path, traceback.format_exc()

class createDataStructWin(QMainWindow):
    def __init__(
            self, parent=None, allowExit=False, buttonToRestore=None, 
            mainWin=None, start_JVM=True, version=None
        ):
        super().__init__(parent)

        if version is None:
            version = app_info.read_version()
        
        self._version = version

        logger, logs_path, log_path, log_filename = app_info.setupLogger(
            module='dataStruct-bioformats'
        )
        self.logger = logger
        self.log_path = log_path
        self.log_filename = log_filename
        self.logs_path = logs_path

        logger.info(f'Initializing Data structure module v{self._version}...')

        self.start_JVM = start_JVM
        self.allowExit = allowExit
        self.processFinished = False
        self.buttonToRestore = buttonToRestore
        self.mainWin = mainWin
        self.metadataDialogIsOpen = False
        self.df_settings = pd.read_csv(
            settings_csv_path, index_col='setting'
        )

        self.setWindowTitle(f"Cell-ACDC v{version} - Data structure")
        self.setWindowIcon(QtGui.QIcon(":icon.ico"))

        mainContainer = QWidget()
        self.setCentralWidget(mainContainer)

        mainLayout = QVBoxLayout()

        label = QLabel(
            'Creating data structure from raw microscopy file(s)...'
        )

        label.setStyleSheet("padding:5px 10px 10px 10px;")
        label.setAlignment(Qt.AlignCenter)
        font = QtGui.QFont()
        font.setPixelSize(14)
        font.setBold(True)
        label.setFont(font)
        mainLayout.addWidget(label)

        informativeHtml = (
        """
        <html>
        <head>
        <title></title>
        <style type="text/css">
        blockquote {
         margin: 5;
         padding: 0;
        }
        </style>
        </head>
        <body>
        <blockquote>
        <p style="font-size:14px; line-height:1.2">
            This <b>wizard</b> will guide you through the <b>creation of the required
            data structure</b><br> starting from the raw microscopy file(s)
        </p>
        <p style="font-size:12px; line-height:1.2">
            Follow the instructions in the pop-up windows.<br>
            Note that pop-ups might be minimized or behind other open windows.<br>
            Keep an eye on the terminal/console in case of any error.
        </p>
        <p style="font-size:12px; line-height:1.2">
            Progress will be displayed below.
        </p>
        </blockquote>
        </body>
        </html>
        """
        )

        informativeText = QLabel(self)

        informativeText.setTextFormat(Qt.RichText)
        informativeText.setText(informativeHtml)
        informativeText.setStyleSheet("padding:5px 0px 10px 0px;")
        mainLayout.addWidget(informativeText)

        self.logWin = QPlainTextEdit()
        self.logWin.setReadOnly(True)
        mainLayout.addWidget(self.logWin)

        cancelButton = widgets_push_buttons.cancelPushButton(' Stop process ')
        cancelButton.clicked.connect(self.close)
        self.cancelButton = cancelButton
        
        buttonsLayout = QHBoxLayout()
        buttonsLayout.addStretch(1)
        buttonsLayout.addWidget(cancelButton)
        
        mainLayout.addLayout(buttonsLayout)

        mainLayout.setContentsMargins(20, 0, 20, 20)
        mainContainer.setLayout(mainLayout)

        self.mainLayout = mainLayout
        
        try:
            import javabridge
            from cellacdc import bioformats
            self.bioformats_backend = 'python-bioformats'
        except Exception as e:
            pass
        
        self.bioformats_backend = 'bioio'
        success = self.checkInstallBioIO(parent)
        if success:
            return
        
        self.bioformats_backend = 'python-bioformats'
        self.checkInstallPythonBioformats(parent)

    def checkInstallBioIO(self, parent):
        installs.check_install_package(
            'BioIO', 
            import_pkg_name='bioio', 
            pypi_name='bioio', 
            min_version='0.1.0',
            parent=parent,
        )
        
        return True
    
    def checkInstallPythonBioformats(self, parent):
        from cellacdc import is_win, is_mac
        
        if not is_win and not is_mac:
            if parent is None:
                self.show()
            self.criticalOSnotSupported()
            self.close()
            raise OSError('This module is supported ONLY on Windows 10/10 and macOS')

        success, jar_dst_path = data_structure_helpers.download_bioformats_jar(
            qparent=self, logger_info=self.logger.info, 
            logger_exception=self.logger.exception
        )
        self.logger.info('Checking if Java is installed...')
        data_structure_helpers.check_upgrade_javabridge()
        try:
            import javabridge
        except ModuleNotFoundError as e:
            print('======================================')
            traceback_str = traceback.format_exc()
            self.logger.exception(traceback_str)
            print('======================================')
            cancel = data_structure_helpers.install_javabridge_help(parent=self)
            if cancel:
                raise ModuleNotFoundError(
                    'User aborted javabridge installation'
                )

            isGitInstalled = data_structure_helpers.check_git_installed(parent=self)
            if not isGitInstalled:
                raise ModuleNotFoundError(
                    'Git is not installed. Install from '
                    'https://git-scm.com/book/en/v2/Getting-Started-Installing-Git'
                )

            try:
                jre_path, jdk_path, url = data_structure_helpers.download_java()
            except Exception as e:
                print('======================================')
                traceback_str = traceback.format_exc()
                self.logger.exception(traceback_str)
                print('======================================')
                java_info = data_structure_helpers.get_java_url()
                url, file_size, os_foldername, unzipped_foldername = java_info
                acdc_java_path, _ = data_structure_helpers.get_acdc_java_path()
                java_href = f'<a href="{url}">this</a>'
                s = (
                    f'1. Download {java_href} .zip file and unzip it.<br>'
                    '2. Inside the unzipped folder there should be a folder called '
                    f'"{unzipped_foldername}". Open that folder and copy its '
                    'content to the following path:<br><br>'
                    f'{os.path.join(acdc_java_path, os_foldername)}'
                )
                note = (
                    '<br><br><i>NOTE: if clicking on the link above does not work '
                    'copy the link below and paste it into the browser</i><br><br>'
                    f'{url}'
                )
                msg = widgets_message_box.myMessageBox(wrapText=False)
                txt = html_utils.paragraph(f"""
                    This module requires Java to work.<br><br>
                    Follow the instructions below and then try
                    launching this module again.<br><br>
                    {s}{note}
                """)
                msg.warning(self, 'Java not found', txt)
                
                err = s.replace('<br>', ' ')
                err = err.replace('<a href=', '')
                err = err.replace('>this</a>', '')
                raise ModuleNotFoundError(
                    'Installation of module "javabridge" failed. '
                    f'{err}'
                )

            if not is_win:
                cancel = data_structure_helpers.install_java()
                if cancel:
                    raise ModuleNotFoundError(
                        'User aborted Java installation'
                    )
                    return

            data_structure_helpers.install_javabridge()

        except Exception as e:
            print('======================================')
            traceback_str = traceback.format_exc()
            self.logger.exception(traceback_str)
            print('======================================')
            cancel = data_structure_helpers.install_java()
            if cancel:
                raise ModuleNotFoundError(
                    'User aborted Java installation'
                )
                return
            data_structure_helpers.install_javabridge(
                force_compile=True, attempt_uninstall_first=True
            )

        try:
            import javabridge
            from cellacdc import bioformats
        except Exception as e:
            print('===============================================================')
            traceback_str = traceback.format_exc()
            self.logger.exception(traceback_str)
            error_msg = (
                'Error while importing "javabridge" and "bioformats".\n\n'
                f'Please report error here: {issues_url}\n'
            )
            print(error_msg)
            print('===============================================================')

            title = 'Import javabridge/bioformats error'
            txt = error_msg.replace('\n', '<br>')
            txt = txt.replace(
                issues_url, html_utils.href_tag(issues_url, issues_url)
            )
            txt = html_utils.paragraph(txt)
            msg = widgets_message_box.myMessageBox(wrapText=False)
            msg.critical(
                self, title, txt, detailsText=traceback_str
            )
            raise ModuleNotFoundError(
                'Error when importing javabridge. See above for details.'
            )

    def criticalOSnotSupported(self):
        from cellacdc.shared.widgets import message_box as widgets_message_box
        if self.parent() is None:
            msg = widgets_message_box.myMessageBox(self)
        else:
            msg = widgets_message_box.myMessageBox(self.parent())
        msg.setIcon(iconName='SP_MessageBoxCritical')
        msg.setWindowTitle('Not a supported OS')
        msg.addButton('    Ok     ')
        err_msg = (f"""
        <p style="font-size:12px">
        Unfortunately, the module "Create data structure from microscopy file(s)"
        is functional <b>only on Windows 10/11 and macOS</b>.<br><br>
        We are working on extending support to other Operating Systems.<br><br>
        Please open an issue on our
        <a href="https://github.com/SchmollerLab/Cell_ACDC/issues">
            GitHub page
        </a> to request this feature.<br>
        Note that <b>all other modules are functional</b> on
        macOS, Linux and Windows.<br><br>
        In the meantine, to create the required data structure,
        you can use an <b>automated Fiji macro</b> that you can download from
        <a href="https://github.com/SchmollerLab/Cell_ACDC/tree/main/FijiMacros">
            here
        </a>.<br><br>
        Check out the <b>instructions</b> on how to use the macros
        in the section  <b>"Create data structure using Fiji Macros"</b> of the
        user manual.<br><br>
        You can download the user manual from
        <a href="https://github.com/SchmollerLab/Cell_ACDC/blob/main/UserManual/Cell-ACDC_User_Manual.pdf">
            here
        </a>.
        </p>
        """)
        msg.addText(err_msg)
        # msg_label = msg.findChild(QLabel, "qt_msgbox_label")
        # msg_label.setOpenExternalLinks(False)
        # msg_label.linkActivated.connect(self.on_linkActivated)
        msg.exec_()


    def on_linkActivated(self, link):
        if link == 'manual':
            systems = {
                'nt': os.startfile,
                'posix': lambda foldername: os.system('xdg-open "%s"' % foldername),
                'os2': lambda foldername: os.system('open "%s"' % foldername)
                 }

            main_path = pathlib.Path(cellacdc_path).resolve().parent
            userManual_path = main_path / 'UserManual'
            systems.get(os.name, os.startfile)(userManual_path)
        elif link == 'fiji':
            systems = {
                'nt': os.startfile,
                'posix': lambda foldername: os.system('xdg-open "%s"' % foldername),
                'os2': lambda foldername: os.system('open "%s"' % foldername)
                 }

            main_path = pathlib.Path(cellacdc_path).resolve().parent
            fijiMacros_path = main_path / 'FijiMacros'
            systems.get(os.name, os.startfile)(fijiMacros_path)

    @exception_handler
    def main(self):
        self.log('Asking to setup conversion process...')
        win = data_structure_dialogs_setup.DataStructureSetupDialogue(
            logger_func=self.log, parent=self
        )
        win.exec_()
        if win.cancel:
            self.close()
            return
        
        rawDataStruct = win.selectedOptions['Raw data structure']
        raw_src_path = win.selectedOptions['Source folder with raw files']
        exp_dst_path = win.selectedOptions['Destination folder']
        loadEntirePosIntoRam = win.selectedOptions[
            'Load entire field of view in RAM at once'
        ]
        move_raw_microscopy_files = win.selectedOptions[
            'Move raw microscopy files'
        ]
        useSymLink = win.selectedOptions['Use symbolic links']

        overwrite = win.actionsPosFoldersExisting['overwrite']
        add_files = win.actionsPosFoldersExisting['add_files']
        create_new = win.actionsPosFoldersExisting['create_new']
        start_pos_n = win.actionsPosFoldersExisting['start_pos_n']

        rawFilenames = win.actionsFilesSourceFolder['files']
        self.moveOtherFiles = win.actionsFilesSourceFolder['moveOtherFiles']
        self.copyOtherFiles = win.actionsFilesSourceFolder['copyOtherFiles']

        self.rawDataStruct = rawDataStruct

        if rawDataStruct == 3:
            self.instructManualStruct()
            self.close()
            return
        
        self.log(f'Selected folder: "{raw_src_path}"')

        if rawDataStruct == 2:
            proceed = self.attemptSeparateMultiChannel(rawFilenames)
            if not proceed:
                self.close()
                return
        
        if not loadEntirePosIntoRam:
            self._installLazyLoadModules()
        
        self.loadEntirePosIntoRam = loadEntirePosIntoRam

        filesystem.addToRecentPaths(exp_dst_path)
        self.addPbar()
        self.initBioIO(raw_src_path, rawFilenames)

        self.cancelButton.setEnabled(False)
        
        # Set up separate thread for bioFormatsWorker class
        self.mutex = QMutex()
        self.waitCond = QWaitCondition()
        self.thread = QThread()
        self.worker = bioFormatsWorker(
            raw_src_path, rawFilenames, exp_dst_path,
            self.mutex, self.waitCond, rawDataStruct, 
            self.bioformats_backend, 
            lazy_load=not self.loadEntirePosIntoRam,
            move_raw_microscopy_files=move_raw_microscopy_files,
            overwrite=overwrite,
            add_files=add_files,
            create_new=create_new,
            start_pos_n=start_pos_n,
            backend=make_convert_backend(),
        )
        self.worker.useSymLink = useSymLink
        self.worker.offerSaveWorkflow = self.bioformats_backend == 'bioio'
        self.savedWorkflowFilepath = None
        if self.rawDataStruct == 2:
            self.worker.one_per_channel = self.one_per_channel
            self.worker.basename = self.basename
            self.worker.SizeS = self.SizeS
            self.worker.posNums = self.posNums
            self.worker.chNames = self.chNames
            self.worker.moveOtherFiles = self.moveOtherFiles
            self.worker.copyOtherFiles = self.copyOtherFiles

        self.worker.moveToThread(self.thread)

        self.worker.finished.connect(self.thread.quit)
        self.worker.finished.connect(self.worker.deleteLater)
        self.worker.finished.connect(self.taskEnded)
        self.thread.finished.connect(self.thread.deleteLater)
        self.worker.initPbar.connect(self.setPbarMax)
        self.worker.progressPbar.connect(self.updatePbar)
        self.worker.progress.connect(self.log)
        self.worker.critical.connect(self.workerCritical)
        self.worker.criticalError.connect(self.criticalBioFormats)
        self.worker.sigMoveRawMicrFilesFailed.connect(
            self.moveRawMicroscopyFilesFailed
        )
        self.worker.confirmMetadata.connect(self.askConfirmMetadata)
        self.worker.sigAskRunNowOrSaveWorkflow.connect(
            self.askRunNowOrSaveWorkflow
        )
        self.thread.started.connect(self.worker.run)

        self.thread.start()
    
    def moveRawMicroscopyFilesFailed(self, traceback_text):
        txt = html_utils.paragraph(f"""
            <b>Moving raw microscopy files failed</b> because of a permission error (see details below).<br><br>
            Please, double-check your files 
            (manually undoing the move, if needed)<br>
            and try again without letting Cell-ACDC move the files.<br><br>
            Thank you for your patience!
        """)
        msg = widgets_message_box.myMessageBox(wrapText=False)
        msg.warning(self, 'Moving files failed', txt, detailsText=traceback_text)
        self.worker.finished.emit()

    def _installLazyLoadModules(self):
        installs.check_install_package(
            'zarr',
            installer='pip', 
            is_cli=False,
            parent=self,
        )
    
    def workerCritical(self, error):
        """Show the error that stopped the worker, then close the window
        (the worker ends after `critical`, so nothing is left to do: the
        window used to stay open with "Stop process" disabled). Invalid
        settings or metadata (`errors.SettingsError`, e.g. SizeT edited in
        the metadata dialog beyond the frames of the file) get a polite
        warning, other errors (also other `UsageError`s, e.g. raw files
        that cannot be moved) the error dialog."""
        if isinstance(error, errors.SettingsError):
            self.warnInvalidSettings(error)
        else:
            self.showWorkerError(error)
        self.close()

    @exception_handler
    def showWorkerError(self, error):
        raise error

    def warnInvalidSettings(self, error):
        message = html.escape(error.message, quote=False)
        if error.hint and '--' not in error.hint:
            # Hints naming command line flags are for acdc-data only
            message = f'{message}\n\n{html.escape(error.hint, quote=False)}'
        message = message.replace('\n', '<br>')
        txt = html_utils.paragraph(f"""
            <b>The conversion was stopped</b> because the settings or the
            metadata do not fit the raw files:<br><br>
            {message}<br><br>
            Please, check the metadata (e.g., the number of frames,
            z-slices and channels) and try again.<br><br>
            Thank you for your patience!
        """)
        msg = widgets_message_box.myMessageBox()
        msg.warning(
            self, 'Invalid settings or metadata', txt,
            detailsText=error.details
        )

    def instructManualStruct(self):
        manual_url = 'https://github.com/SchmollerLab/Cell_ACDC/blob/main/UserManual/Cell-ACDC_User_Manual.pdf'
        txt = (
        f"""
        <p style="font-size:11px;">
        If you would like to add compatibility with your raw microscopy files,<br>
        you can request a new feature <a href=\"{issues_url}">here</a>.<br><br>
        Please label the issue as "enhancement" and provide as many details as
        possible about how your raw microscopy files are structured.<br><br>
        A second option is to create the required data structure manually.
        Please have a look at the instruction on the
        <a href=\"{manual_url}">User manual</a> at the section called
        "Manually create data structure from microscopy file(s)"
        </p>
        """
        )
        msg = QMessageBox(self)
        msg.setWindowTitle('Data structure not available')
        msg.setIcon(msg.Information)
        msg.setText(txt)
        msg.setTextInteractionFlags(Qt.TextBrowserInteraction)
        msg.setTextFormat(Qt.RichText)
        msg.exec_()

    def initBioIO(self, raw_src_path, raw_filenames):
        if self.bioformats_backend == 'python-bioformats':
            return
        
        from cellacdc import acdc_bioio_bioformats as bioformats

        # The worker processes cannot install packages: install the reader
        # of every file extension now (with the usual dialogs)
        for filename in sources.one_file_per_extension(raw_filenames):
            bioformats.install.install_reader_dependencies(
                os.path.join(raw_src_path, filename),
                exception=Exception(
                    'Failed installing reader dependencies from the GUI, '
                    'trying from terminal...'
                ),
                qparent=self
            )

        raw_filepath = os.path.join(raw_src_path, raw_filenames[0])
        make_convert_backend().init_reader(raw_filepath)
    
    def addPbar(self):
        self.QPbar = widgets_basic_widgets.ProgressBar(self)
        self.QPbar.setValue(0)
        self.mainLayout.insertWidget(3, self.QPbar)

    def updatePbar(self, deltaPbar):
        self.QPbar.setValue(self.QPbar.value()+deltaPbar)

    def setPbarMax(self, max):
        self.QPbar.setMaximum(max)

    def taskEnded(self):
        savedWorkflowFilepath = getattr(self, 'savedWorkflowFilepath', None)
        if savedWorkflowFilepath is not None:
            self.showWorkflowSaved(savedWorkflowFilepath)
            self.close()
            return

        if self.worker.cancelled and not self.worker.isCriticalError:
            msg = widgets_message_box.myMessageBox(wrapText=False)
            txt = html_utils.paragraph(
                'Conversion task cancelled.'
            )
            msg.critical(
               self, 'Conversion task cancelled.', txt
            )
            self.close()
        elif not self.worker.cancelled:
            msg = widgets_message_box.myMessageBox(wrapText=False)
            txt = html_utils.paragraph(
                'Conversion task ended.<br><br>'
                'Files saved to'
            )
            abort = msg.information(
               self, 'Conversion task ended.', txt,
               commands=(self.worker.exp_dst_path,),
               path_to_browse=self.worker.exp_dst_path
            )
            self.close()

    def log(self, text):
        self.logWin.appendPlainText(text)
        self.logger.info(text)

    def attemptSeparateMultiChannel(self, rawFilenames):
        try:
            one_per_channel = sources.parse_one_per_channel_filenames(
                rawFilenames
            )
        except errors.FilenamePatternError as err:
            self.logger.info(err.message)
            self.criticalNoFilenamePattern(error=err.details)
            return False

        self.one_per_channel = one_per_channel
        self.basename = one_per_channel.basename
        self.posNums = list(one_per_channel.position_ids)
        self.chNames = list(one_per_channel.channel_tokens)
        self.SizeS = len(one_per_channel.position_ids)
        return True


    def criticalNoFilenamePattern(self, error=''):
        txt = (
        """
        <b>Files are named with a non-compatible pattern.</b><br><br>
        In order to automatically generate the required data structure
        from "Multiple files, one for each channel" the filenames must
        be named with a specific pattern:<br><br>
        - basenameN_channelName1, e.g., [ASY015_1_GFP, ASY015_1_mNeon]<br><br>
        where "ASY015" is the basename common to ALL files, "1" is the Position number
        and ["GFP", "mNeon"] are the channel names.<br><br>
        <i>Note that the channel MUST be separated
        from the rest of the name by an underscore "_"</i>
        """
        )
        msg = QMessageBox(self)
        msg.setWindowTitle('Non-compatible pattern')
        msg.setIcon(msg.Critical)
        msg.setText(txt)
        if error:
            msg.setDetailedText(error)
        msg.exec_()

    def criticalBioFormats(self, actionTxt, tracebackFormat, filename):
        msg = widgets_message_box.myMessageBox(self, wrapText=True)

        url = 'https://docs.openmicroscopy.org/bio-formats/6.7.0/supported-formats.html'
        seeHere = f'<a href=\"{url}">here</a>'

        _, ext = os.path.splitext(filename)
        txt = html_utils.paragraph(
            f"""
            Error while {actionTxt} with Bio-Formats.<br><br>

            This is most likely because the <b>file format {ext} is not fully supported</b>
            by the Bio-Formats library.<br><br>

            See {seeHere} for details about supported formats.<br><br>

            Try loading file in Fiji and create the data structure manually.<br><br>
            Alternatively, if you are trying to load a video file, you can try
            to open the main GUI and then go to "File --> Open image/video file..."<br><br>
            You were trying to read file: {filename}
            """
        )
        
        msg.critical(
            self, 'Error with Bio-Formats', txt, detailsText=tracebackFormat
        )

        self.close()

    def askConfirmMetadata(
            self, filename, LensNA, SizeT, SizeZ, SizeC, SizeS,
            TimeIncrement, TimeIncrementUnit, PhysicalSizeX, PhysicalSizeY,
            PhysicalSizeZ, PhysicalSizeUnit, chNames, emWavelens, ImageName,
            rawFilePath, sampleImgData
        ):
        if self.rawDataStruct == 2:
            filename = self.basename
        self.metadataDialogIsOpen = True
        self.metadataWin = data_structure_dialogs_metadata.QDialogMetadataXML(
            title=f'Metadata for {filename}', rawFilename=filename,
            LensNA=LensNA, SizeT=SizeT, SizeZ=SizeZ, SizeC=SizeC, SizeS=SizeS,
            TimeIncrement=TimeIncrement, TimeIncrementUnit=TimeIncrementUnit,
            PhysicalSizeX=PhysicalSizeX, PhysicalSizeY=PhysicalSizeY,
            PhysicalSizeZ=PhysicalSizeZ, PhysicalSizeUnit=PhysicalSizeUnit,
            ImageName=ImageName, chNames=chNames, emWavelens=emWavelens,
            parent=self, rawDataStruct=self.rawDataStruct,
            sampleImgData=sampleImgData, rawFilePath=rawFilePath
        )
        self.metadataWin.exec_()
        self.metadataDialogIsOpen = False
        # The worker holds the mutex until it waits: locking here makes sure
        # it is waiting before it is woken up
        self.mutex.lock()
        self.worker.metadataWin = self.metadataWin
        self.waitCond.wakeAll()
        self.mutex.unlock()

    @exception_handler
    def askRunNowOrSaveWorkflow(self, convertWorkflow):
        """Answer `bioFormatsWorker.sigAskRunNowOrSaveWorkflow`, asked once
        after the first metadata dialog, before any file is moved or
        written. "Run now" converts as before; "Save and run later" writes
        a workflow file (`acdc_datastruct.workflow`) to run later with
        `acdc -p <file>` and converts nothing; "Cancel" stops.

        `convertWorkflow` is the `workflow.ConvertWorkflow` of the
        conversion, or the exception raised while building it."""
        runNow = False
        try:
            runNow = self._askRunNowOrSaveWorkflow(convertWorkflow)
        finally:
            # As in askConfirmMetadata: the worker holds the mutex until it
            # waits, so it cannot miss the wake-up
            self.mutex.lock()
            self.worker.runNow = runNow
            self.waitCond.wakeAll()
            self.mutex.unlock()

    def _askRunNowOrSaveWorkflow(self, convertWorkflow):
        while True:
            msg = widgets_message_box.myMessageBox(wrapText=False)
            saveButton = widgets_push_buttons.savePushButton(
                'Save and run later'
            )
            runNowButton = widgets_push_buttons.playPushButton('Run now')
            _, saveButton, runNowButton = msg.question(
                self, 'Run conversion now?',
                self._runNowOrSaveWorkflowText(convertWorkflow),
                buttonsTexts=('Cancel', saveButton, runNowButton)
            )
            if msg.cancel:
                self.log('Conversion process cancelled.')
                return False

            if msg.clickedButton == runNowButton:
                return True

            if self.warnWorkflowCannotBeSaved(convertWorkflow):
                continue

            if self.saveWorkflowToConfigFile(convertWorkflow):
                return False

    def _runNowOrSaveWorkflowText(self, convertWorkflow):
        note = ''
        numFiles = getattr(convertWorkflow, 'num_files', 1)
        if numFiles > 1:
            others = f'the other {numFiles-1} file(s)'
            mode = convertWorkflow.apply_to_next
            if mode == 'reuse':
                note = (
                    f'The workflow converts {others} with the metadata '
                    'above,<br>as "Use the above metadata for all the next '
                    'positions".'
                )
            else:
                note = (
                    'The workflow does not show the metadata dialog for '
                    f'{others}:<br>each file uses its own metadata with the '
                    'changes made above.'
                )
            note = f'<br><br><i>NOTE: {note}</i>'
            notes = getattr(convertWorkflow, 'notes', ())
            if notes:
                import textwrap
                items = [
                    '<br>'.join(textwrap.wrap(text, 80)) for text in notes
                ]
                note = (
                    f'{note}<br><br>Differences from "Run now":'
                    f'{html_utils.to_list(items)}'
                )
        return html_utils.paragraph(f"""
            Do you want to <b>run</b> the conversion <b>now</b><br>
            or save it to a <b>workflow file</b> and run it <b>later</b>?
            <br><br>
            Nothing has been moved or written yet.<br><br>
            You can run the workflow file in a terminal with the command<br>
            <code>acdc -p "path/to/workflow_file.ini"</code>,<br>
            also on a computer without a display (headless), e.g., a
            computing cluster.{note}
        """)

    def warnWorkflowCannotBeSaved(self, convertWorkflow):
        """Warn and return True when `convertWorkflow` cannot be saved: an
        exception, or settings that the command line cannot reproduce
        (`ConvertWorkflow.unsupported`)."""
        detailsText = None
        if isinstance(convertWorkflow, Exception):
            reasons = [
                f'{type(convertWorkflow).__name__}: {convertWorkflow}'
            ]
            detailsText = ''.join(traceback.format_exception(
                type(convertWorkflow), convertWorkflow,
                convertWorkflow.__traceback__
            ))
        else:
            reasons = list(convertWorkflow.unsupported)
        if not reasons:
            return False

        import textwrap
        reasons = ['<br>'.join(textwrap.wrap(text, 80)) for text in reasons]

        txt = html_utils.paragraph(f"""
            This conversion <b>cannot be saved to a workflow file</b>:<br>
            {html_utils.to_list(reasons)}
            You can run it now, or cancel and set it up again.
        """)
        msg = widgets_message_box.myMessageBox(wrapText=False)
        msg.warning(
            self, 'Workflow file not available', txt,
            detailsText=detailsText
        )
        return True

    def saveWorkflowToConfigFile(self, convertWorkflow):
        """Ask the file name and folder (as the segmentation module does),
        write the workflow file and check that `acdc -p` can run it.
        Returns True when it was saved; an existing file is kept unless
        the new one was written and accepted."""
        from cellacdc import data_cli

        win = dialogs_file_selection.filenameDialog(
            parent=self,
            ext='.ini',
            title='Insert filename for the workflow file',
            hintText='Insert filename for the workflow file',
            allowEmpty=False,
            defaultEntry=workflow.default_filename()
        )
        win.exec_()
        if win.cancel:
            return False

        dstFolderPath = convertWorkflow.option('output', '')
        if os.path.isdir(dstFolderPath):
            basedir = dstFolderPath
        else:
            basedir = filesystem.getMostRecentPath()
        folder_path = dialogs_file_selection.get_existing_directory(
            allow_images_path=False,
            parent=self,
            caption='Select folder where to save the workflow file',
            basedir=basedir,
        )
        if not folder_path:
            return False

        filepath = os.path.join(folder_path, win.filename)
        if os.path.exists(filepath):
            msg = widgets_message_box.myMessageBox(wrapText=False)
            txt = html_utils.paragraph(
                'The following file <b>already exists</b>:<br><br>'
                f'<code>{filepath}</code><br><br>'
                'Do you want to <b>overwrite</b> it?'
            )
            _, overwriteButton = msg.warning(
                self, 'File exists', txt,
                buttonsTexts=('Cancel', 'Overwrite')
            )
            if msg.clickedButton != overwriteButton:
                return False

        def checkedArgv(path):
            # What `acdc -p` will run; raises UsageError if it would refuse
            argv = data_cli.workflow_argv(path)
            data_cli.check_argv(argv)
            return argv

        try:
            argv = workflow.write_workflow_file(
                filepath, convertWorkflow, check=checkedArgv
            )
        except errors.UsageError as err:
            msg = widgets_message_box.myMessageBox(wrapText=False)
            txt = html_utils.paragraph(
                'The workflow file <b>was not saved</b> because the '
                'command line would refuse it (see details).'
            )
            details = err.message if err.hint is None else \
                f'{err.message}\n{err.hint}'
            msg.critical(
                self, 'Workflow file not saved', txt, detailsText=details
            )
            return False
        except OSError as err:
            msg = widgets_message_box.myMessageBox(wrapText=False)
            txt = html_utils.paragraph(
                'The workflow file <b>could not be written</b> to the '
                f'folder<br><br><code>{folder_path}</code><br><br>'
                'Please, choose another folder.<br><br>'
                'Thank you for your patience!'
            )
            msg.warning(
                self, 'Workflow file not saved', txt, detailsText=str(err)
            )
            return False

        self.savedWorkflowFilepath = filepath
        self.log(f'Data structure workflow saved to "{filepath}"')
        self.log(f'Run it with: acdc -p "{filepath}"')
        self.log(f'Equivalent command: {data_cli.command_line(argv)}')
        return True

    def showWorkflowSaved(self, filepath):
        msg = widgets_message_box.myMessageBox(wrapText=False)
        txt = html_utils.paragraph(
            'The workflow file was <b>saved</b> (nothing was converted).'
            '<br><br>'
            'To run the conversion, run the following command '
            'in a terminal:'
        )
        msg.information(
            self, 'Workflow saved', txt,
            commands=(f'acdc -p "{filepath}"',),
            path_to_browse=os.path.dirname(filepath)
        )

    def closeEvent(self, event):
        self.logger.info('Closing data structure logger...')
        handlers = self.logger.handlers[:]
        for handler in handlers:
            handler.close()
            self.logger.removeHandler(handler)

        if self.buttonToRestore is not None:
            button, color = self.buttonToRestore
            button.setText('0. Attempt "Create data structure" again')
            button.setStyleSheet(
                f'QPushButton {{background-color: {color};}}')
            self.mainWin.setWindowState(Qt.WindowNoState)
            self.mainWin.setWindowState(Qt.WindowActive)
            self.mainWin.raise_()

class InitFijiMacro:
    def __init__(self, acdcLauncher):
        self.acdcLauncher = acdcLauncher
        self.logger = self.acdcLauncher.logger
    
    def askSelectInstalledFiji(self):
        if os.path.exists(fiji_macros.get_fiji_exec_folderpath()):
            return False, False
        
        txt = html_utils.paragraph(f"""    
            Do you already have Fiji (ImageJ)?<br><br>
            If yes, click on the <code>Select Fiji location</code> button below 
            and select where you have the Fiji app.<br><br>
            Alternatively, you can ignore this and let Cell-ACDC automatically 
            download Fiji for you.
        """)
        selectFijiButton = (
            widgets_push_buttons.OpenFilePushButton('Select Fiji.app location')
        )
        downloadFijiButton = (
            widgets_push_buttons.DownloadPushButton('Download Fiji.app')
        )
        msg = widgets_message_box.myMessageBox(wrapText=False)
        msg.did_user_selected_fiji = False
        msg.question(
            self.acdcLauncher, 'Select Fiji location', txt, 
            buttonsTexts=(
                'Cancel', selectFijiButton, downloadFijiButton
            ), 
            showDialog=False
        )
        selectFijiButton.clicked.disconnect()
        selectFijiButton.clicked.connect(
            partial(self.selectFijiLocation, messagebox=msg)
        )
        msg.exec_()
        
        return msg.cancel, msg.did_user_selected_fiji
    
    def selectFijiLocation(self, checked=True, messagebox=None):
        import qtpy.compat
        filepath = qtpy.compat.getopenfilename(
            parent=messagebox, 
            caption='Select Fiji.app location', 
            filters='Application (*.app);;All Files (*)'
        )[0]
        if not filepath:
            return
        
        from cellacdc import fiji_location_filepath
        with open(fiji_location_filepath, 'w') as txt:
            txt.write(os.path.join(filepath))
        
        messagebox.did_user_selected_fiji = True
        messagebox.cancel = False
        messagebox.close()
    
    def run(self):
        cancel, did_user_selected_fiji = self.askSelectInstalledFiji()
        if cancel:
            self.cancel()
            return
        
        txt = (f"""    
            In order to run Bio-Formats on your system, Cell-ACDC will use 
            <b>Fiji (ImageJ) from the command line</b>.<br><br>
            The process entails the creation of a macro (.ijm) file and 
            its execution from the command line.<br><br>
            If you prefer to run the macro yourself, you can go through 
            its creation process and cancel its execution later.
        """)
        self.logger.info('Testing Fiji command...')
        fiji_success = fiji_macros.test_fiji_base_command(self.logger.info)
        commands = None
        if not fiji_success:
            if not did_user_selected_fiji:
                try:
                    shutil.rmtree(acdc_fiji_path)
                except Exception as err:
                    pass
            
            href = html_utils.href_tag('here', urls.fiji_downloads)
            note_download_txt = (f"""
                Before continuing, Fiji will be <b>automatically downloaded
                now</b>.<br><br>
                If the download fails, please download the zip file from {href} 
                and unzip it in the following location:
            """)
            admon = html_utils.to_admonition(
                note_download_txt, admonition_type='note'
            )
            txt = f'{txt}<br>{admon}'
            commands = (acdc_fiji_path,)
            
        txt = html_utils.paragraph(txt)
        msg = widgets_message_box.myMessageBox(wrapText=False)
        msg.information(
            self.acdcLauncher, 'Running Fiji in the command line', txt, 
            buttonsTexts=('Cancel', 'Ok'),
            commands=commands
        )
        if msg.cancel:
            self.cancel()
            return
        
        fiji_macros.download_fiji(logger_func=self.logger.info)
        
        win = data_structure_dialogs_metadata.InitFijiMacroDialog(parent=self.acdcLauncher)
        win.exec_()
        if win.cancel:
            self.cancel()
            return
        
        init_macro_args = win.init_macro_args
        is_separate_channels = init_macro_args[2]
        macro_filepath = fiji_macros.init_macro(*init_macro_args)
        macro_command = fiji_macros.command_run_macro(macro_filepath)
        
        txt = ("""
            Cell-ACDC will now run the macro in the terminal.<br><br>
            During the process, the <b>GUI will be unresponsive</b>, while 
            progress will be displayed in the terminal.<br><br>
            If you prefer, you can stop the process now and run the command 
            yourself, or even run the macro directly from the Fiji GUI.<br>
        """)
        
        if is_separate_channels:
            important_admon = html_utils.to_admonition(
                'There are still steps to run after the macro finishes, so '
                'if you run it yourself, '
                'please close this dialogue only after the macro completes.',
                admonition_type='important'
            )
            txt = f'{txt}{important_admon}'
        
        txt = f'{txt}<br>Command to run the macro:'
        
        txt = html_utils.paragraph(txt)
        msg = widgets_message_box.myMessageBox(wrapText=False)
        # It waits while users run the macro themselves (minutes to hours):
        # the launcher and its utilities stay usable
        msg.blocksParent = False
        _, _, okButton = msg.information(
            self.acdcLauncher, 'Fiji macro command', txt,
            buttonsTexts=('Cancel', 'I already ran the macro', 'Ok'),
            commands=(macro_filepath),
            path_to_browse=os.path.dirname(macro_filepath)
        )
        if msg.cancel:
            self.cancel()
            return
        
        success = True
        if msg.clickedButton == okButton:
            success = fiji_macros.run_macro(macro_command)            
        
        files_folderpath = init_macro_args[0]
        dst_folderpath = init_macro_args[3]
        channels = init_macro_args[4]
        if success and is_separate_channels:
            self.logger.info('Moving files to Position folders...')
            success = io.move_separate_channels_tiffs_to_pos_folders(
                dst_folderpath, channels
            )
        
        if success:
            txt = html_utils.paragraph("""
                Macro execution completed. 
                Path to the macro file:
            """)
            msg_func = 'information'
        else:
            href = html_utils.href_tag('GitHub page', urls.issues_url)
            txt = html_utils.paragraph(f"""
                Macro execution completed with errors. More details in the 
                terminal.<br><br> 
                If you cannot solve this, please report the issue on our 
                {href}<br><br>
                Path to the macro file:
            """)
            msg_func = 'information'
        
        msg = widgets_message_box.myMessageBox(wrapText=False)
        getattr(msg, msg_func)(
            self.acdcLauncher, 'Macro execution completed', txt, 
            commands=(macro_filepath,)
        )
    
    def cancel(self):
        self.logger.info('Running Bio-Formats from Fiji process cancelled.')
        
class CreateSymLinkToPosWin(QMainWindow):
    def __init__(
            self, 
            parent=None, 
            version=None
        ):
        super().__init__(parent)
        
        self.cancel = True

        self._version = version
        
        self.logWin = QPlainTextEdit()
        self.logWin.setReadOnly(True)

        logger, logs_path, log_path, log_filename = app_info.setupLogger(
            module='dataStruct-symLinkToPos', QLogWidget=self.logWin
        )
        self.logger = logger
        self.log_path = log_path
        self.log_filename = log_filename
        self.logs_path = logs_path     
        
        logger.info(
            'Initializing Data structure module (symbolic link to Positions) '
            f'v{self._version}...'
        )

        mainContainer = QWidget()
        self.setCentralWidget(mainContainer)
        
        mainLayout = QVBoxLayout()
        
        mainContainer.setLayout(mainLayout)
        
        infoText = html_utils.paragraph("""
            This module allows you to create symbolic links to your 
            existing Position folders, instead of copying the raw microscopy files into them.<br><br>
            To do so, follow the instructions in the pop-up windows.<br><br>
            Progress will be displayed below.
        """)
        
        infoLabel = QLabel(infoText)
        
        self.pbar = widgets_basic_widgets.ProgressBarWithETA()
        self.pbar.setValue(0)
        self.pbar.setMaximum(0)
        
        mainLayout.addWidget(infoLabel)
        mainLayout.addWidget(self.pbar)
        mainLayout.addWidget(self.logWin)
        
        buttonsLayout = QHBoxLayout()
        cancelButton = widgets_push_buttons.cancelPushButton(' Close ')
        cancelButton.clicked.connect(self.cancelProcess)
        self.cancelButton = cancelButton
        
        buttonsLayout.addStretch(1)
        buttonsLayout.addWidget(cancelButton)
        
        mainLayout.addSpacing(20)
        mainLayout.addLayout(buttonsLayout)
    
    def main(self):
        self.logger.info('Creating symbolic links to Position folders started.')
        self.logger.info('Asking to select Position folders...')
        selectFoldersWin = dialogs_file_selection.SelectFoldersToAnalyse(
            parent=self, 
            instructionsText=
                'Select experiment or specific <b>Position folders '
                'to link</b>',
            askSelectPosFolders=True,
            title='Select Position folders to link'
        )
        selectFoldersWin.exec_()
        if selectFoldersWin.cancel:
            self.cancelProcess()
            return
        
        expToPosFoldersMapper = (
            selectFoldersWin.selectedExpFolderToPosFoldernamesMapper
        )
        
        tot_num_pos = sum([
            len(pos_folders) 
            for _, pos_folders in expToPosFoldersMapper.items()
        ])
        self.pbar.setMaximum(tot_num_pos)
        
        text = html_utils.paragraph("""
            The newly created folders with the symbolic links will 
            have the <b>same folder structure of the source folders</b>.<br><br>
            You will now be asked to <b>select the destination folder</b> where to 
            create all new experiment folders.
        """)
        msg = widgets_message_box.myMessageBox(wrapText=False)
        msg.information(self, 'Select destination folder', text)
        if msg.cancel:
            self.cancelProcess()
            return
        
        dst_folderpath = dialogs_file_selection.get_existing_directory(
            allow_images_path=False,
            parent=self, 
            caption='Select folder where to save configuration file',
            basedir=filesystem.getMostRecentPath(),
            # options=QFileDialog.DontUseNativeDialog
        )
        if not dst_folderpath:
            self.cancelProcess()
            return
        
        exp_segm_files_to_copy_mapper = self.askSegmFilesToCopy(
            expToPosFoldersMapper
        )
        if exp_segm_files_to_copy_mapper is None:
            self.cancelProcess()
            return
        
        self.cancelButton.setEnabled(False)
        self.startWorker(
            expToPosFoldersMapper, 
            dst_folderpath, 
            exp_segm_files_to_copy_mapper
        )
        success = self.waitWorker()
        
        if success:
            self.log_succes(dst_folderpath)
        else:
            self.log_failure()
        
        self.cancel = False
        self.close()
    
    def log_succes(self, dst_folderpath):
        self.logger.info('Symbolic links created successfully!')
        
        text = html_utils.paragraph(f"""
            Symbolic links created successfully!<br><br>
            Destination folder:
            <copiable>{dst_folderpath}</copiable>
        """)
        msg = widgets_message_box.myMessageBox(wrapText=False)
        msg.information(
            self, 'Symbolic links created successfully!', text,
            path_to_browse=dst_folderpath
        )
    
    def log_failure(self):
        self.logger.info('Failed creating symbolic links to Position folders.')
        
        text = html_utils.paragraph(f"""
            Failed creating symbolic links to Position folders :(.<br><br>
            More information in the terminal or in the following log file:
            <copiable>{self.log_path}</copiable>
        """)
        msg = widgets_message_box.myMessageBox(wrapText=False)
        msg.warning(
            self, 'Symbolic links creation failed', text,
            path_to_browse=self.logs_path,
            browse_button_text='Browse log files folder'
        )
    
    def closeEvent(self, event):
        try:
            self.loop.exit()
        except Exception as err:
            pass
    
    def askSegmFilesToCopy(self, exp_pos_mapper):
        text = html_utils.paragraph("""
            If existing, Cell-ACDC can <b>copy the segmentation files</b> to 
            the newly created Position folders<br><br>
            You can choose to copy all of them, or let Cell-ACDC ask you 
            specific files to copy.<br><br>
            How do you want to proceed?
        """)
        msg = widgets_message_box.myMessageBox(wrapText=False)
        _, noButton, copyAllButton, selectButton = msg.question(
            self, 
            'Copy segmentation files?', 
            text,
            buttonsTexts=(
                'Cancel', 
                'No, do not copy segm. files', 
                widgets_push_buttons.copyPushButton('Copy all segm. files'), 
                widgets_push_buttons.setPushButton('Let me select segm. files to copy')
            )
        )
        if msg.cancel:
            return
        
        if msg.clickedButton == noButton:
            exp_segm_files_mapper = {
                exp_path: [] for exp_path in exp_pos_mapper.keys()
            }
            return exp_segm_files_mapper
        
        exp_segm_files_mapper = {}
        copy_all = msg.clickedButton == copyAllButton
        for exp_path, pos_foldernames in exp_pos_mapper.items():
            existingSegmEndNames = load.get_segm_endnames_from_exp_path(
                exp_path
            )
            
            if copy_all:
                exp_segm_files_mapper[exp_path] = list(existingSegmEndNames)
                continue
            
            images_path = os.path.join(exp_path, pos_foldernames[0], 'Images')
            basename = load.get_basename(images_path)
            
            win = dialogs_file_selection.SelectSegmFileDialog(
                existingSegmEndNames, 
                exp_path, 
                parent=self,
                basename=basename,
                allowMultipleSelection=True
            )
            win.exec_()
            if win.cancel:
                return
            
            exp_segm_files_mapper[exp_path] = list(win.selectedItemTexts)
        
        return exp_segm_files_mapper
    
    def startWorker(
            self, 
            exp_pos_mapper, 
            dst_folderpath, 
            exp_segm_files_to_copy_mapper
        ):
        self._worker_thread = QThread()
        
        self._worker = data_structure_workers.CreateSymLinkToPosWinWorker(
            exp_pos_mapper, 
            dst_folderpath, 
            exp_segm_files_to_copy_mapper
        )
        self._worker.moveToThread(self._worker_thread)
        self._worker.success = False

        self._worker.signals.finished.connect(
            self._worker_thread.quit
        )
        self._worker.signals.finished.connect(
            self._worker.deleteLater
        )
        self._worker.signals.finished.connect(self._worker_thread.deleteLater)
        
        self._worker.signals.progress.connect(self.workerProgress)
        self._worker.signals.progressBar.connect(self.workerUpdateProgressbar)
        self._worker.signals.finished.connect(self.workerFinished)
        self._worker.signals.critical.connect(self.workerCritical)
        
        self._worker_thread.started.connect( self._worker.run)
        self._worker_thread.start()
    
    def workerProgress(self, text, loggerLevel='INFO'):
        self.logger.log(getattr(logging, loggerLevel), text)
    
    def workerUpdateProgressbar(self, step):
        self.pbar.update(step)
    
    @exception_handler
    def workerCritical(self, worker_out: tuple[QObject, Exception]):
        worker, error = worker_out
        self._worker.success = False
        try:
            self.loop.exit()
        except Exception as err:
            pass
        
        try:
            self._worker.thread().quit()
            self._worker.deleteLater()
            self._worker.thread().deleteLater()
        except Exception as err:
            # Worker already closed
            pass
        
        raise error
    
    def waitWorker(self):
        self.loop = QEventLoop()
        self.loop.exec_()
        
        return self._worker.success
    
    def workerFinished(self):
        self._worker.success = True
        try:
            self.loop.exit()
        except Exception as err:
            pass
    
    def cancelProcess(self):
        try:
            self.loop.exit()
        except Exception as err:
            pass
        
        text = html_utils.paragraph(f"""
            Creating symbolic links to Position folders process cancelled.
        """)
        msg = widgets_message_box.myMessageBox(wrapText=False)
        msg.warning(
            self, 'Symbolic links creation cancelled', text,
            path_to_browse=self.logs_path,
            browse_button_text='Browse log files folder'
        )

        self.close()
