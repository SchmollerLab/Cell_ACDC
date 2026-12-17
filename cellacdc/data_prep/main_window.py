"""The data prep window dataPrepWin: selecting the z-slices and the frames
to analyse, cropping (also into sub-crops), aligning frames and drawing
background ROIs before segmentation. launchDataPrepSelectZPlane and
launchDataPrepSelectROI open it from other modules.
"""
import gc
import os
import sys
import traceback
import re
import logging
import datetime
import tempfile
import shutil
import json
import numpy as np
import pandas as pd
import scipy.interpolate
import skimage
import skimage.io
from tqdm import tqdm
from functools import partial, wraps
from types import SimpleNamespace
from tifffile.tifffile import TiffWriter, TiffFile

from qtpy.QtCore import (
    Qt, QFile, QEventLoop, QSize, QRect, QRectF, QPointF,
    QObject, QThread, Signal, QSettings, QMutex, QWaitCondition
)
from qtpy.QtGui import (
    QIcon, QKeySequence, QCursor, QTextBlockFormat,
    QTextCursor, QFont
)
from qtpy.QtWidgets import (
    QAction, QLabel, QWidget, QMainWindow, QMenu, QToolBar, QGridLayout,
    QScrollBar, QComboBox, QFileDialog, QAbstractSlider, QMessageBox
)
from qtpy.compat import getexistingdirectory

import pyqtgraph as pg
pg.setConfigOption('imageAxisOrder', 'row-major')

# Custom modules
from cellacdc import exception_handler
from cellacdc import load, prompts
from cellacdc.myutils import app_info, filesystem, image_utils, table_utils
from cellacdc.shared.dialogs import (
    generic as dialogs_generic,
    image_tools as dialogs_image_tools,
)
from . import dialogs as data_prep_dialogs
from cellacdc.shared.widgets import (
    basic_widgets as widgets_basic_widgets,
    lut_items as widgets_lut_items,
    message_box as widgets_message_box,
    numeric_inputs as widgets_numeric_inputs,
    plot_items as widgets_plot_items,
    push_buttons as widgets_push_buttons,
)
from cellacdc import html_utils, darkBkgrColor, printl
from cellacdc import _palettes
from cellacdc.shared.dialogs import autopilot as dialogs_autopilot
from . import workers as data_prep_workers
from cellacdc import urls
from cellacdc import io
from cellacdc import qutils
from cellacdc.help import about
from cellacdc import fonts
from cellacdc import settings_csv_path
from cellacdc import path as acdc_path

if os.name == 'nt':
    try:
        # Set taskbar icon in windows
        import ctypes
        myappid = 'schmollerlab.cellacdc.pyqt.v1' # arbitrary string
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(myappid)
    except Exception as e:
        pass

class toCsvWorker(QObject):
    finished = Signal()
    progress = Signal(int)

    def setData(self, data):
        self.data = data

    def run(self):
        for posData in self.data:
            posData.segmInfo_df.to_csv(posData.segmInfo_df_csv_path)
        self.finished.emit()

def movePointInsideBounds(
        roi, handle, pos, modifiers=None, finish=True, coords='parent'
    ):
    # pyqtgraph refuses a whole resize step that leaves `maxBounds`, so a
    # handle dragged out of the image stopped short of the image border
    if coords == 'scene':
        pos = roi.mapSceneToParent(pos)
    bounds = roi.maxBounds
    pos = QPointF(
        min(max(pos.x(), bounds.left()), bounds.right()),
        min(max(pos.y(), bounds.top()), bounds.bottom())
    )
    pg.ROI.movePoint(roi, handle, pos, modifiers, finish, coords='parent')

class dataPrepWin(QMainWindow):
    sigClose = Signal(object)

    def __init__(
            self, parent=None, buttonToRestore=None, mainWin=None,
            version=None
        ):
        from cellacdc.config import parser_args
        self.debug = parser_args['debug']

        super().__init__(parent)

        self._version = version

        logger, logs_path, log_path, log_filename = app_info.setupLogger(
            module='dataPrep'
        )
        self.logger = logger

        if self._version is not None:
            logger.info(f'Initializing Data Prep module v{self._version}...')
        else:
            logger.info(f'Initializing Data Prep module...')

        self.log_path = log_path
        self.log_filename = log_filename
        self.logs_path = logs_path

        self.loadLastSessionSettings()

        self.buttonToRestore = buttonToRestore
        self.mainWin = mainWin
        if mainWin is not None:
            self.app = mainWin.app

        self._acdc_version = app_info.read_version()
        self.setWindowTitle(f"Cell-ACDC v{self._acdc_version} - data prep")
        self.setGeometry(100, 50, 850, 800)
        self.setWindowIcon(QIcon(":icon.ico"))

        self.gui_createActions()
        self.gui_createMenuBar()
        self.gui_createToolBars()

        self.gui_connectActions()
        self.gui_createStatusBar()

        self.gui_addGraphicsItems()

        self.gui_createImgWidgets()
        self.num_frames = 0
        self.frame_i = 0
        self.loop = None
        self.titleText = None
        self.metadataAlreadyAsked = False
        self.cropZtool = None
        self.AutoPilotProfile = dialogs_autopilot.AutoPilotProfile()
        self.AutoPilot = None
        self.isDataLoaded = False

        # When we load dataprep from other modules we usually disable
        # start because we only want to select the z-slice
        # However, if start is disabled removeBkgrROIs will be triggered
        # and cause errors --> set self.onlySelectingZslice = True
        # when dataprep is launched from the other modules
        self.onlySelectingZslice = False

        mainContainer = QWidget()
        self.setCentralWidget(mainContainer)

        mainLayout = QGridLayout()
        mainLayout.addWidget(self.graphLayout, 0, 0, 1, 1)
        mainLayout.addWidget(self.bottomContainer, 1, 0)

        mainContainer.setLayout(mainLayout)

    @exception_handler
    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Q and self.debug:
            posData = self.data[self.pos_i]
            posData.loadDataPrepFreeRoi()
            printl(posData.dataPrepFreeRoiLocalMask.shape)
            printl(self.freeRoiItem.bbox())
            printl(self.freeRoiItem.mask().shape)
            from cellacdc.plot import imshow
            
            imshow(
                posData.dataPrepFreeRoiLocalMask, self.freeRoiItem.mask()
            )
            cropROI = posData.cropROIs[0]
            x0, y0 = [int(round(c)) for c in cropROI.pos()]
            w, h = [int(round(c)) for c in cropROI.size()]
            x1, y1 = x0+w, y0+h
            
            printl(x0, y0)
            
            # printl(posData.all_npz_paths)
            # printl(posData.tif_paths)
            # for r, roi in enumerate(posData.bkgrROIs):
            #     print(roi.pos(), roi.size())
            #     xl, yt = [int(round(c)) for c in roi.pos()]
            #     w, h = [int(round(c)) for c in roi.size()]
            #     print('-'*20)
            #     print(yt, yt+h, yt+h>yt)
            #     print(xl, xl+w, xl+w>xl)
        if event.key() == Qt.Key_Left and self.navigateScrollbar.isEnabled():
            self.navigateScrollbar.triggerAction(
                QAbstractSlider.SliderAction.SliderSingleStepSub
            )
        elif event.key() == Qt.Key_Right and self.navigateScrollbar.isEnabled():
            self.navigateScrollbar.triggerAction(
                QAbstractSlider.SliderAction.SliderSingleStepAdd
            )
        elif event.key() == Qt.Key_Up and self.zSliceScrollBar.isEnabled():
            self.zSliceScrollBar.triggerAction(
                QAbstractSlider.SliderAction.SliderSingleStepAdd
            )
        elif event.key() == Qt.Key_Down and self.zSliceScrollBar.isEnabled():
            self.zSliceScrollBar.triggerAction(
                QAbstractSlider.SliderAction.SliderSingleStepSub
            )
        elif event.key() == Qt.Key_H:
            self.ax1.autoRange()

    def gui_createActions(self):
        # File actions
        self.aboutAction = QAction("About Cell-ACDC", self)
        self.infoAction = (
            QAction(QIcon(":info.svg"), "&How to prep the data...", self)
        )
        self.openFolderAction = QAction(
            QIcon(":folder-open.svg"), "&Open...", self
        )
        self.exitAction = QAction("&Exit", self)
        self.showInExplorerAction = QAction(QIcon(":drawer.svg"),
                                    "&Show in Explorer/Finder", self)
        self.showInExplorerAction.setDisabled(True)

        # Toolbar actions
        # self.jumpForwardAction = QAction(QIcon(":arrow-up.svg"),
        #                                 "Jump to 10 frames ahead", self)
        # self.jumpBackwardAction = QAction(QIcon(":arrow-down.svg"),
        #                                 "Jump to 10 frames back", self)
        self.openFolderAction.setShortcut("Ctrl+O")
        # self.jumpForwardAction.setShortcut("up")
        # self.jumpBackwardAction.setShortcut("down")
        self.openFolderAction.setShortcut("Ctrl+O")

        self.loadPosAction = QAction("Load different Position...", self)
        self.loadPosAction.setShortcut("Shift+P")
        
        toolTip = (
            "Add crop ROI for multiple crops\n\n"
            "Multiple crops will be saved as Position_1, Position_2 "
            "as sub-folders in the current Position."
        )
        self.addCropRoiActon = QAction(QIcon(":add_crop_ROI.svg"), toolTip, self)
        self.addCropRoiActon.setDisabled(True)

        toolTip = "Add ROI where to calculate background intensity"
        self.addBkrgRoiActon = QAction(QIcon(":bkgrRoi.svg"), toolTip, self)
        self.addBkrgRoiActon.setDisabled(True)

        self.ZbackAction = QAction(
            QIcon(":zback.svg"),
            "Use the same z-slice or projection from first frame to current frame",
            self
        )
        self.ZbackAction.setEnabled(False)
        self.ZforwAction = QAction(
            QIcon(":zforw.svg"),
            "Use the same z-slice or projection from current frame to last frame",
            self
        )
        self.ZforwAction.setEnabled(False)

        self.interpAction = QAction(
            QIcon(":interp.svg"),
            "Interpolate the z-slice from first frame to current frame",
            self
        )
        self.interpAction.setEnabled(False)


        self.cropAction = QAction(QIcon(":crop.svg"), "Crop XY", self)
        self.cropAction.setToolTip(
            'Crop XY.\n\n'
            'If the button is disabled you need to click on the Start button '
            'first.\n\n'
            'You can add as many crop ROIs as needed. If you use more than '
            'one, the cropped data will be saved into sub-folders of each '
            'cropped Position\n\n'
            'After adjusting the crop ROIs, click this button to apply the '
            'crop and activate the save button.\n\n'
            'To save the cropped data click the Save button.'
        )

        self.cropZaction = QAction(QIcon(":cropZ.svg"), "Crop z-slices", self)
        self.cropZaction.setToolTip(
            'Crop upper and bottom Z-slices.\n\n'
            'If the button is disabled you need to click on the Start button '
            'first.\n\n'
            'USAGE: Click this button, adjust the lower and upper z-slices '
            'and click on "Apply crop" to activate the save button.\n\n'
            'To save the cropped data click the Save button.'
        )
        self.cropZaction.setEnabled(False)
        self.cropZaction.setCheckable(True)
        
        self.cropTaction = QAction(
            QIcon(":cropT.svg"), "Crop frames (time points)", self
        )
        self.cropTaction.setToolTip(
            'Crop a specified time range.\n\n'
            'If the button is disabled you need to click on the Start button '
            'first.\n\n'
            'USAGE: Click this button, adjust the start and end frame numbers '
            'and click on "Apply crop" to activate the save button.\n\n'
            'To save the cropped data click the Save button.'
        )
        self.cropTaction.setEnabled(False)
        self.cropTaction.setCheckable(True)
        
        self.freeRoiAction = QAction(
            QIcon(':drawFreeRoi.svg'), "Draw a freehand ROI", self
        )
        self.freeRoiAction.setToolTip(
            'Draw a freehand ROI.\n\n'
            'Press and drag the left button to draw it, and release to close it.\n'
            'The ROI is saved right away, and drawing a new one replaces it.\n\n'
            'The ROI turns yellow under the cursor: press inside it and drag to move\n'
            'it. To remove it, right-click on it and select "Remove free-hand ROI".\n\n'
            'Switching the tool off only hides the ROI:\n'
            'it stays saved and it is still applied.\n\n'
            'The button is green when the current Position has a saved\n'
            'free-hand ROI (a file ending with "dataPrepFreeRoi.npz").\n\n'
            'While the tool is on, the rectangular ROIs cannot\n'
            'be dragged: switch it off to move or resize them.\n\n'
            'When running segmentation later in the segmentation module, the objects\n'
            'outside of this ROI will be automatically removed from the segmentation masks.'
        )
        self.freeRoiAction.setEnabled(False)
        self.freeRoiAction.setCheckable(True)
        
        self.saveAction = QAction(
            QIcon(":file-save.svg"), "Crop and save", self)
        self.saveAction.setEnabled(False)
        self.saveAction.setToolTip(
            'Save the image data.\n\n'
            'Saving is needed only to save the aligned (timelapse) and/or '
            'cropped image data.\n\n'
            'If you did not align and you do not need cropping, there is '
            'no need to save. The information about the z-slice to use for '
            'segmentation, the background ROIs, and the ROI has already '
            'been saved automatically.\n\n'
            'If the button is disabled you need to click on the Start button '
            'first.'
        )

        self.startAction = QAction(QIcon(":start.svg"), "Start process!", self)
        self.startAction.setDisabled(True)

        self.setEnabledCropActions(False)

    def gui_createMenuBar(self):
        menuBar = self.menuBar()
        menuBar.setNativeMenuBar(False)
        
        # File menu
        fileMenu = QMenu("&File", self)
        menuBar.addMenu(fileMenu)
        fileMenu.addAction(self.openFolderAction)
        # Open Recent submenu
        self.openRecentMenu = fileMenu.addMenu("Open Recent")

        fileMenu.addAction(self.loadPosAction)
        fileMenu.addSeparator()
        fileMenu.addAction(self.exitAction)
        
        # Help menu
        helpMenu = menuBar.addMenu("&Help")
        helpMenu.addAction(self.infoAction)
        helpMenu.addSeparator()
        helpMenu.addAction(self.aboutAction)

    def gui_createToolBars(self):
        toolbarSize = 34

        # File toolbar
        fileToolBar = self.addToolBar("File")
        # fileToolBar.setIconSize(QSize(toolbarSize, toolbarSize))
        fileToolBar.setMovable(False)

        fileToolBar.addAction(self.infoAction)
        fileToolBar.addAction(self.openFolderAction)
        fileToolBar.addAction(self.showInExplorerAction)
        fileToolBar.addAction(self.saveAction)
        
        editToolbar = self.addToolBar("Edit")
        # fileToolBar.setIconSize(QSize(toolbarSize, toolbarSize))
        editToolbar.setMovable(False)
        
        editToolbar.addAction(self.startAction)
        editToolbar.addAction(self.cropAction)
        editToolbar.addAction(self.cropZaction)
        editToolbar.addAction(self.cropTaction)
        editToolbar.addAction(self.freeRoiAction)
        self.freeRoiButton = editToolbar.widgetForAction(self.freeRoiAction)
        
        navigateToolbar = QToolBar("Navigate", self)
        # navigateToolbar.setIconSize(QSize(toolbarSize, toolbarSize))
        self.addToolBar(navigateToolbar)

        # navigateToolbar.addAction(self.jumpBackwardAction)
        # navigateToolbar.addAction(self.jumpForwardAction)
        navigateToolbar.addAction(self.addCropRoiActon)
        navigateToolbar.addAction(self.addBkrgRoiActon)

        navigateToolbar.addAction(self.ZbackAction)
        navigateToolbar.addAction(self.ZforwAction)
        navigateToolbar.addAction(self.interpAction)

        self.ROIshapeComboBox = QComboBox()
        self.ROIshapeComboBox.setFont(fonts.font)
        # Wider for "Entire image" (items are set after Start)
        self.ROIshapeComboBox.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.ROIshapeComboBox.addItems(['  256x256  '])
        ROIshapeLabel = QLabel(html_utils.paragraph(
            '&nbsp;&nbsp;&nbsp;ROI standard shape: ')
        )
        ROIshapeLabel.setBuddy(self.ROIshapeComboBox)
        navigateToolbar.addWidget(ROIshapeLabel)
        navigateToolbar.addWidget(self.ROIshapeComboBox)

        self.ROIshapeLabel = QLabel('   Current ROI shape: 256 x 256')
        navigateToolbar.addWidget(self.ROIshapeLabel)

    def gui_connectActions(self):
        self.openFolderAction.triggered.connect(self.openFolder)
        # Connect Open Recent to dynamically populate it
        self.openRecentMenu.aboutToShow.connect(self.populateOpenRecent)
        self.exitAction.triggered.connect(self.close)
        self.aboutAction.triggered.connect(self.showAbout)
        self.infoAction.triggered.connect(self.showHowToDataPrep)
        self.showInExplorerAction.triggered.connect(self.showInExplorer)
        self.addCropRoiActon.triggered.connect(self.addCropROI)
        self.addBkrgRoiActon.triggered.connect(self.addDefaultBkgrROI)
        self.cropAction.triggered.connect(self.applyCropYX)
        self.saveAction.triggered.connect(self.saveActionTriggered)
        self.cropZaction.toggled.connect(self.openCropZtool)
        self.cropTaction.toggled.connect(self.openCropTtool)
        self.freeRoiAction.toggled.connect(self.freeRoiActionToggled)
        self.startAction.triggered.connect(self.prepData)
        self.interpAction.triggered.connect(self.interp_z)
        self.ZbackAction.triggered.connect(self.useSameZ_fromHereBack)
        self.ZforwAction.triggered.connect(self.useSameZ_fromHereForw)
        self.loadPosAction.triggered.connect(self.loadPosTriggered)

    def gui_createStatusBar(self):
        self.statusbar = self.statusBar()
        # Temporary message
        self.statusbar.showMessage("Ready", 3000)
        # Permanent widget
        self.wcLabel = QLabel(f"")
        self.statusbar.addPermanentWidget(self.wcLabel)

    def gui_addGraphicsItems(self):
        self.graphLayout = pg.GraphicsLayoutWidget()

        self.graphLayout.setBackground(darkBkgrColor)

        # Plot Item container for image
        self.ax1 = pg.PlotItem()
        self.ax1.invertY(True)
        self.ax1.setAspectLocked(True)
        self.ax1.hideAxis('bottom')
        self.ax1.hideAxis('left')
        self.graphLayout.addItem(self.ax1, row=1, col=1)

        #Image histogram
        self.hist = widgets_lut_items.myHistogramLUTitem()
        self.graphLayout.addItem(self.hist, row=1, col=0)

        # Title
        self.titleLabel = pg.LabelItem(justify='center', color='w', size='14pt')
        self.titleLabel.setText(
            'File --> Open or Open recent to start the process')
        self.graphLayout.addItem(self.titleLabel, row=0, col=1)

    def gui_addPlotItems(self):
        # Image Item
        # blankImage = np.full((512,512,3), darkBkgrColor)
        self.img = widgets_plot_items.BaseImageItem()
        self.ax1.addItem(self.img)
        self.hist.setImageItem(self.img)

    def removeAllItems(self):
        self.ax1.clear()

    def removeFreeRoi(self):
        self.freeRoiItem.clear()
        self.freeRoiMask = None
        posData = self.data[self.pos_i]
        posData.removeDataPrepFreeRoi(logger_func=self.logger.info)
        self.updateFreeRoiButton()
    
    def updateFreeRoiButton(self):
        # Green while the current Position has a saved free-hand ROI
        posData = self.data[self.pos_i]
        exists = os.path.exists(posData.dataPrepFreeRoiPath())
        style = f'background-color: {_palettes.green()}' if exists else ''
        self.freeRoiButton.setStyleSheet(style)
    
    def isFreeRoiHovered(self, xdata, ydata):
        if self.freeRoiMoveStart is not None:
            return True
        # While drawing, the mask is the one of the previous ROI
        if self.isFreeRoiDrag or self.freeRoiMask is None:
            return False
        if not self.freeRoiAction.isChecked():
            return False
        return self.isClickOnFreeRoi(xdata, ydata)

    def setFreeRoiHighlighted(self, highlighted):
        if highlighted == self.isFreeRoiHighlighted:
            return
        self.isFreeRoiHighlighted = highlighted
        color = (255, 255, 0) if highlighted else 'r'
        self.freeRoiItem.setPen(pg.mkPen(color=color, width=2))
        # Size all: the ROI can be dragged
        if highlighted:
            self.img.setCursor(Qt.CursorShape.SizeAllCursor)
        else:
            self.img.unsetCursor()
    
    def showRemoveFreeRoiContextMenu(self, event):
        self.removeFreeRoiMenu = QMenu(self)
        action = QAction('Remove free-hand ROI')
        action.triggered.connect(self.removeFreeRoi)
        self.removeFreeRoiMenu.addAction(action)
        self.removeFreeRoiMenu.exec_(event.screenPos())
    
    def gui_connectGraphicsEvents(self):
        self.img.hoverEvent = self.gui_hoverEventImg
        self.img.mousePressEvent = self.gui_mousePressEventImg
        self.img.mouseMoveEvent = self.gui_mouseDragEventImg
        self.img.mouseReleaseEvent = self.gui_mouseReleaseEventImg

    def gui_createImgWidgets(self):
        self.img_Widglayout = QGridLayout()
        self.bottomContainer = QWidget()
        self.bottomContainer.setLayout(self.img_Widglayout)

        _font = QFont()
        _font.setPixelSize(13)

        self.bottomLayoutContextMenu = QMenu('Bottom layout', self)

        self.navigateScrollbar = QScrollBar(Qt.Horizontal)
        self.navigateScrollbar.setFixedHeight(20)
        self.navigateScrollbar.setDisabled(True)
        self.navSpinBox = widgets_numeric_inputs.SpinBox(disableKeyPress=True)
        self.navSpinBox.setMinimum(1)
        self.navSpinBox.setMaximum(100)
        self.navSizeLabel = QLabel('/ND')
        navSB_label = QLabel('')
        navSB_label.setFont(_font)
        self.navigateSB_label = navSB_label

        self.zSliceScrollBar = QScrollBar(Qt.Horizontal)
        self.zSliceScrollBar.setFixedHeight(20)
        self.zSliceSpinbox = widgets_numeric_inputs.SpinBox(disableKeyPress=True)
        self.zSliceSpinbox.setMinimum(1)
        self.SizeZlabel = QLabel('/ND')
        _z_label = widgets_basic_widgets.Label('z-slice  ')
        _z_label.setFont(_font)
        self.z_label = _z_label

        self.zProjComboBox = QComboBox()
        self.zProjComboBox.addItems(['single z-slice',
                                     'max z-projection',
                                     'mean z-projection',
                                     'median z-proj.'])

        self.zProjLockViewButton = widgets_push_buttons.LockPushButton()
        self.zProjLockViewButton.setCheckable(True)
        self.zProjLockViewButton.setToolTip(
            'If active (lock closed), '
            'the selected z-slice view will be applied to the frames or Positions you will visit.\n\n'
            'IMPORTANT: The z-slice/projection mode are stored as the view '
            'to use for segmentation\n'
            'only when you visit the frame/Position.\n\n'
            'To apply the selected view to all frames, use the tools on the top '
            'toolbar.'
        )

        self.img_Widglayout.addWidget(navSB_label, 0, 0, alignment=Qt.AlignCenter)
        self.img_Widglayout.addWidget(self.navSpinBox, 0, 1)
        self.img_Widglayout.addWidget(self.navSizeLabel, 0, 2)
        self.img_Widglayout.addWidget(self.navigateScrollbar, 0, 3)

        self.img_Widglayout.addWidget(_z_label, 1, 0, alignment=Qt.AlignCenter)
        self.img_Widglayout.addWidget(self.zSliceSpinbox, 1, 1)
        self.img_Widglayout.addWidget(self.SizeZlabel, 1, 2)
        self.img_Widglayout.addWidget(self.zSliceScrollBar, 1, 3)

        self.img_Widglayout.addWidget(self.zProjComboBox, 1, 4)

        self.img_Widglayout.addWidget(self.zProjLockViewButton, 1, 5)

        self.img_Widglayout.setColumnStretch(0, 0)
        self.img_Widglayout.setColumnStretch(1, 0)
        self.img_Widglayout.setColumnStretch(2, 0)
        self.img_Widglayout.setColumnStretch(3, 1)
        self.img_Widglayout.setColumnStretch(4, 0)
        self.img_Widglayout.setColumnStretch(5, 0)

        self.img_Widglayout.setContentsMargins(100, 0, 20, 0)

        self.showFrameIndexAction = (
                self.bottomLayoutContextMenu.addAction(
                    'Show frame index (starts at 0)'
            )
        )
        self.showFrameIndexAction.setCheckable(True)
        self.showZsliceIndexAction = (
                self.bottomLayoutContextMenu.addAction(
                    'Show z-slice index (starts at 0)'
            )
        )
        self.showZsliceIndexAction.setCheckable(True)

        self.showFrameIndexAction.toggled.connect(self.showFrameIndexToggled)
        self.showZsliceIndexAction.toggled.connect(self.showZsliceIndexToggled)

        self.bottomContainer.setVisible(False)
    
    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.RightButton:
            pos = self.bottomContainer.mapFromGlobal(event.globalPos())
            if pos.y()>=0:
                self.gui_raiseBottomLayoutContextMenu(event)
    
    def showFrameIndexToggled(self, checked):
        start_value = 0 if checked else 1
        self.navSpinBox.setStartValue(start_value)

        correction = start_value - self.navSpinBox.minimum()
        maximum = self.navSpinBox.maximum()
        self.navSizeLabel.setText(f'/{maximum + correction}')

        value = 'Yes' if checked else 'No'
        self.df_settings.at['showFrameIndex_dataPrep', 'value'] = value
        self.df_settings.to_csv(self.settings_csv_path)
    
    def showZsliceIndexToggled(self, checked):
        start_value = 0 if checked else 1
        self.zSliceSpinbox.setStartValue(start_value)

        correction = start_value - self.zSliceSpinbox.minimum()
        maximum = self.zSliceSpinbox.maximum()
        self.SizeZlabel.setText(f'/{maximum + correction}')

        value = 'Yes' if checked else 'No'
        self.df_settings.at['showZsliceIndex_dataPrep', 'value'] = value
        self.df_settings.to_csv(self.settings_csv_path)
    
    def gui_raiseBottomLayoutContextMenu(self, event):
        try:
            # Convert QPointF to QPoint
            self.bottomLayoutContextMenu.popup(event.globalPos().toPoint())
        except AttributeError:
            self.bottomLayoutContextMenu.popup(event.globalPos())

    def gui_hoverEventImg(self, event):
        if event.isExit():
            # A drag of the ROI goes on outside of the image
            self.setFreeRoiHighlighted(self.freeRoiMoveStart is not None)
        else:
            x, y = event.pos()
            self.setFreeRoiHighlighted(self.isFreeRoiHovered(int(x), int(y)))
        # Update x, y, value label bottom right
        try:
            x, y = event.pos()
            xdata, ydata = int(round(x)), int(round(y))
            _img = self.img.image
            Y, X = _img.shape
            if xdata >= 0 and xdata < X and ydata >= 0 and ydata < Y:
                val = _img[ydata, xdata]
                self.wcLabel.setText(
                    f'(x={xdata:.2f}, y={ydata:.2f}, value={val:.2f})'
                )
            else:
                self.wcLabel.setText(f'')
        except Exception as e:
            self.wcLabel.setText(f'')

    def showInExplorer(self):
        try:
            posData = self.data[self.pos_i]
            filesystem.showInExplorer(posData.images_path)
        except AttributeError:
            pass
    
    def loadPosTriggered(self):
        if not self.isDataLoaded:
            return
        
        self.startAutomaticLoadingPos()
    
    def startAutomaticLoadingPos(self):
        self.AutoPilot = dialogs_autopilot.AutoPilot(self)
        self.AutoPilot.execLoadPos()
    
    def stopAutomaticLoadingPos(self):
        if self.AutoPilot is None:
            return
        
        if self.AutoPilot.timer.isActive():
            self.AutoPilot.timer.stop()
        self.AutoPilot = None
    
    def updatePos(self):
        self.updateCropZtool()
        self.setImageNameText()
        self.update_img()
        self.addAndConnectCropROIs()
        self.updateFreeRoiItem()
        self.updateBkgrROIs()
        self.saveBkgrROIs(self.data[self.pos_i])
    
    def clearCurrentPos(self):
        self.removeBkgrROIs()
        self.removeCropROIs()

    def skip10ahead_frames(self):
        if self.frame_i < self.num_frames-10:
            self.frame_i += 10
        else:
            self.frame_i = 0
        self.update_img()

    def skip10back_frames(self):
        if self.frame_i > 9:
            self.frame_i -= 10
        else:
            self.frame_i = self.num_frames-1
        self.update_img()

    def zSlice(self, posData, frame_i):
        df = posData.segmInfo_df
        idx = (posData.filename, frame_i)
        try:
            stored_z = df.at[idx, 'z_slice_used_dataPrep']
        except Exception as e:
            duplicated_idx = df.index.duplicated()
            posData.segmInfo_df = df[~duplicated_idx]
            stored_z = posData.segmInfo_df.at[idx, 'z_slice_used_dataPrep']
        
        if not self.zProjLockViewButton.isChecked():
            self.zSliceScrollBar.blockSignals(True)
            self.zSliceScrollBar.setSliderPosition(stored_z)
            self.zSliceScrollBar.blockSignals(False)
            return stored_z
        
        current_z = self.zSliceScrollBar.sliderPosition()
        if stored_z == current_z:
            return stored_z
        
        # With lock button we use the z-slice of the slider and we store it
        posData.segmInfo_df.at[idx, 'z_slice_used_dataPrep'] = current_z
        self.save_segmInfo_df_pos()

        return current_z

    def zProjHow(self, posData, frame_i):
        idx = (posData.filename, frame_i)
        storedZprojHow = posData.segmInfo_df.at[idx, 'which_z_proj']
        if not self.zProjLockViewButton.isChecked():
            self.zProjComboBox.blockSignals(True)
            self.zProjComboBox.setCurrentText(storedZprojHow)
            self.zProjComboBox.blockSignals(False)
            return storedZprojHow
        
        currentZprojHow = self.zProjComboBox.currentText()
        if storedZprojHow == currentZprojHow:
            return storedZprojHow
        
        # With lock button we use the projection of the combobox and we store it
        posData.segmInfo_df.at[idx, 'which_z_proj'] = currentZprojHow
        posData.segmInfo_df.at[idx, 'which_z_proj_gui'] = currentZprojHow
        self.save_segmInfo_df_pos()

        return currentZprojHow

    def getImage(self, posData, img_data, frame_i, force_z=None):
        if posData.SizeT > 1:
            img = img_data[frame_i].copy()
        else:
            img = img_data.copy()
        if posData.SizeZ > 1:
            if force_z is not None:
                img = img[force_z]
                return img
            
            df =  posData.segmInfo_df
            idx = (posData.filename, frame_i)
            z = self.zSlice(posData, frame_i)
            zProjHow = self.zProjHow(posData, frame_i)
            if zProjHow == 'single z-slice':
                img = img[z]
            elif zProjHow == 'max z-projection':
                img = img.max(axis=0)
            elif zProjHow == 'mean z-projection':
                img = img.mean(axis=0)
            elif zProjHow == 'median z-proj.':
                img = np.median(img, axis=0)
        return img

    def zProjLockViewToggled(self, checked):
        ...

    @exception_handler
    def update_img(self):
        posData = self.data[self.pos_i]
        img = self.getImage(posData, posData.img_data, self.frame_i)
        if self.zProjComboBox.currentText() == 'single z-slice':
            zslice = self.zSliceScrollBar.sliderPosition()
        else:
            zslice = None
            
        self.img.setCurrentZsliceIndex(zslice)
        self.img.setCurrentPosIndex(self.pos_i)
        self.img.setCurrentFrameIndex(self.frame_i)
        self.img.setImage(img)
        self.zSliceScrollBar.setMaximum(posData.SizeZ-1)

    def addAndConnectROI(self, roi):
        if roi not in self.ax1.items:
            self.ax1.addItem(roi.label)
            self.ax1.addItem(roi)

        roi.sigRegionChanged.connect(self.updateCurrentRoiShape)
        roi.sigRegionChangeFinished.connect(self.ROImovingFinished)
    
    def addAndConnectCropROIs(self):
        if self.startAction.isEnabled() or self.onlySelectingZslice:
            return

        posData = self.data[self.pos_i]
        if not hasattr(posData, 'cropROIs'):
            return
        
        for cropROI in posData.cropROIs:
            self.addAndConnectROI(cropROI)

    def removeCropROIs(self):
        if self.startAction.isEnabled() or self.onlySelectingZslice:
            return

        posData = self.data[self.pos_i]
        if not hasattr(posData, 'cropROIs'):
            return 
        
        if posData.cropROIs is None:
            return

        for cropROI in posData.cropROIs:
            self.ax1.removeItem(cropROI.label)
            self.ax1.removeItem(cropROI)

            try:
                cropROI.sigRegionChanged.disconnect()
                cropROI.sigRegionChangeFinished.disconnect()
            except TypeError:
                pass
        
        for c, cropROI in enumerate(posData.cropROIs):
            cropROI.label.setText(f'ROI n. {c+1}')

    def updateBkgrROIs(self):
        if self.startAction.isEnabled() or self.onlySelectingZslice:
            return

        posData = self.data[self.pos_i]
        for roi in posData.bkgrROIs:
            if roi not in self.ax1.items:
                self.ax1.addItem(roi.label)
                self.ax1.addItem(roi)
            roi.sigRegionChanged.connect(self.bkgrROIMoving)
            roi.sigRegionChangeFinished.connect(self.bkgrROImovingFinished)

    def removeBkgrROIs(self):
        if self.startAction.isEnabled() or self.onlySelectingZslice:
            return

        posData = self.data[self.pos_i]
        for roi in posData.bkgrROIs:
            self.ax1.removeItem(roi.label)
            self.ax1.removeItem(roi)

            try:
                roi.sigRegionChanged.disconnect()
                roi.sigRegionChangeFinished.disconnect()
            except TypeError:
                pass

    def init_attr(self):
        self.startFrameIdxCrop = 0
        self.endFrameIdxCrop = None
        self.isFreeRoiDrag = False
        # (x, y, curve points) of the press that started a drag of the ROI
        self.freeRoiMoveStart = None

    def navigateScrollbarValueChanged(self, value):
        if self.num_pos > 1:
            self.removeBkgrROIs()
            self.removeCropROIs()
            self.pos_i = value-1
            self.updatePos()
        else:
            self.frame_i = value-1
            self.update_img()
        
        self.navSpinBox.blockSignals(True)
        self.navSpinBox.setValue(value)
        self.navSpinBox.blockSignals(False)

    @exception_handler
    def crop(self, data, posData, cropROI):
        croppedData = data
        x0, y0 = [int(round(c)) for c in cropROI.pos()]
        w, h = [int(round(c)) for c in cropROI.size()]
        if data.ndim == 4:
            croppedData = croppedData[:, :, y0:y0+h, x0:x0+w]
        elif data.ndim == 3:
            croppedData = croppedData[:, y0:y0+h, x0:x0+w]
        elif data.ndim == 2:
            croppedData = croppedData[y0:y0+h, x0:x0+w]
        
        SizeZ = posData.SizeZ

        if posData.SizeZ > 1:
            idx = (posData.filename, 0)
            try:
                lower_z = int(posData.segmInfo_df['crop_lower_z_slice'].iloc[0])
            except KeyError:
                lower_z = 0

            try:
                upper_z = int(posData.segmInfo_df['crop_upper_z_slice'].iloc[0])
            except KeyError:
                upper_z = posData.SizeZ-1
            if croppedData.ndim == 4:
                croppedData = croppedData[:, lower_z:upper_z+1]
            elif croppedData.ndim == 3:
                croppedData = croppedData[lower_z:upper_z+1]
            SizeZ = (upper_z-lower_z)+1
        
        if posData.SizeT > 1:
            croppedData = croppedData[
                self.startFrameIdxCrop:self.endFrameIdxCrop
            ]
        
        return croppedData, SizeZ

    def saveBkgrROIs(self, posData):
        if not posData.bkgrROIs:
            return

        ROIstates = [roi.saveState() for roi in posData.bkgrROIs]
        with open(posData.dataPrepBkgrROis_path, 'w') as json_fp:
            json.dump(ROIstates, json_fp)

    def saveBkgrData(self, posData):
        # try:
        #     os.remove(posData.dataPrepBkgrROis_path)
        # except FileNotFoundError:
        #     pass

        # If we crop we save data from background ROI for each bkgrROI
        for chName in posData.chNames:
            alignedFound = False
            tifFound = False
            for file in filesystem.listdir(posData.images_path):
                filePath = os.path.join(posData.images_path, file)
                filenameNOext, _ = os.path.splitext(file)
                if file.endswith(f'{chName}_aligned.npz'):
                    aligned_filename = filenameNOext
                    aligned_filePath = filePath
                    alignedFound = True
                elif file.find(f'{chName}.tif') != -1:
                    tif_filename = filenameNOext
                    tif_path = filePath
                    tifFound = True

            if alignedFound:
                filename = aligned_filename
                chData = np.load(aligned_filePath)['arr_0']
            elif tifFound:
                filename = tif_filename
                chData = load.imread(tif_path)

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
                    bkgr_data = chData[:, :, yt:yt+h, xl:xl+w]
                elif is3Dz or is3Dt:
                    bkgr_data = chData[:, yt:yt+h, xl:xl+w]
                elif is2D:
                    bkgr_data = chData[yt:yt+h, xl:xl+w]
                bkgrROI_data[f'roi{r}_data'] = bkgr_data

            if bkgrROI_data:
                bkgr_data_fn = f'{filename}_bkgrRoiData.npz'
                bkgr_data_path = os.path.join(posData.images_path, bkgr_data_fn)
                print('---------------------------------')
                self.logger.info('Saving background data to:')
                self.logger.info(bkgr_data_path)
                print('*********************************')
                print('')
                io.savez_compressed(bkgr_data_path, **bkgrROI_data)

    def removeAllROIs(self, event):
        for posData in self.data:
            for roi in posData.bkgrROIs:
                self.ax1.removeItem(roi.label)
                self.ax1.removeItem(roi)

            posData.bkgrROIs = []
            try:
                os.remove(posData.dataPrepBkgrROis_path)
            except FileNotFoundError:
                pass

    def removeROI(self, event):
        posData = self.data[self.pos_i]
        try:
            posData.bkgrROIs.remove(self.roi_to_del)
        except Exception as e:
            posData.cropROIs.remove(self.roi_to_del)
            for c, cropROI in enumerate(posData.cropROIs):
                cropROI.label.setText(f'ROI n. {c+1}')
            # The segmentation module reads ROI n. 1 from the saved coords
            self.saveROIcoords(False, posData)

        self.ax1.removeItem(self.roi_to_del.label)
        self.ax1.removeItem(self.roi_to_del)
        if not posData.bkgrROIs:
            try:
                os.remove(posData.dataPrepBkgrROis_path)
            except FileNotFoundError:
                pass
        else:
            self.saveBkgrROIs(posData)
    
    def gui_raiseContextMenuRoi(self, roi, event, is_bkgr_ROI=True):
        posData = self.data[self.pos_i]
        self.roi_to_del = roi
        self.roiContextMenu = QMenu(self)
        separator = QAction(self)
        separator.setSeparator(True)
        self.roiContextMenu.addAction(separator)
        if is_bkgr_ROI:
            action1 = QAction('Remove background ROI')
            action1.triggered.connect(self.removeROI)
            self.roiContextMenu.addAction(action1)
            action2 = QAction('Remove ALL background ROIs')
            action2.triggered.connect(self.removeAllROIs)
            self.roiContextMenu.addAction(action2)
        elif len(posData.cropROIs) > 1:
            # The last crop ROI left is kept
            action1 = QAction('Remove crop ROI')
            action1.triggered.connect(self.removeROI)
            self.roiContextMenu.addAction(action1)
        if not is_bkgr_ROI and roi is posData.cropROIs[0]:
            action3 = QAction('Resize to entire image')
            action3.triggered.connect(partial(self.resizeCropRoiToImage, roi))
            self.roiContextMenu.addAction(action3)
        self.roiContextMenu.exec_(event.screenPos())
    
    def resizeCropRoiToImage(self, roi, checked=False):
        Y, X = self.data[self.pos_i].img_data.shape[-2:]
        # One `sigRegionChangeFinished` (saves the coords), not one per step
        roi.setPos([0, 0], finish=False)
        roi.setSize([X, Y])
        
    def gui_mousePressEventImg(self, event):
        posData = self.data[self.pos_i]
        right_click = event.button() == Qt.MouseButton.RightButton
        left_click = event.button() == Qt.MouseButton.LeftButton

        freeRoiActive = self.freeRoiAction.isChecked()
        isFreeRoiDragged = self.isFreeRoiDrag or self.freeRoiMoveStart is not None
        if freeRoiActive and isFreeRoiDragged and not left_click:
            # No menu while the left button draws or drags the ROI: it would
            # take the left release
            return
        if left_click and isFreeRoiDragged:
            # The last left release was lost (e.g., a dialog opened while the
            # button was held): back to the saved ROI
            self.updateFreeRoiItem()
        dragImg = left_click and not freeRoiActive
        
        if dragImg:
            pg.ImageItem.mousePressEvent(self.img, event)
            event.ignore()
            return

        x, y = event.pos().x(), event.pos().y()
        xdata, ydata = int(x), int(y)
        
        if freeRoiActive and self.freeRoiMask is not None and right_click:
            if self.isClickOnFreeRoi(xdata, ydata):
                self.showRemoveFreeRoiContextMenu(event)
                return
        
        if left_click and freeRoiActive:
            if self.freeRoiMask is not None and self.isClickOnFreeRoi(xdata, ydata):
                # Drag the ROI instead of drawing a new one
                self.isFreeRoiDrag = False
                xx, yy = self.freeRoiItem.getData()
                self.freeRoiMoveStart = (xdata, ydata, xx, yy)
                return
            self.freeRoiMoveStart = None
            self.isFreeRoiDrag = True
            self.freeRoiItem.clear()
            # A click without a drag must leave a curve to close on release
            self.freeRoiItem.addPoint(xdata, ydata)
            return
        
        if not right_click:
            return
        
        # Shown once Start made them (`addROIs`): before, or after a cancelled
        # Start, the loaded background ROIs are hidden and have no label
        if not hasattr(posData, 'cropROIs'):
            return
        
        rois = posData.bkgrROIs + posData.cropROIs
        if not rois:
            return
        
        # The ROI that a left drag would move: the topmost ROI or ROI handle
        # under the cursor, in pyqtgraph's order (`raiseSmallerRois`)
        cursor = SimpleNamespace(scenePos=event.scenePos)
        for item in self.ax1.scene().itemsNearEvent(cursor):
            if isinstance(item, pg.graphicsItems.ROI.Handle):
                item = item.rois[0]
            if item in rois and self.raiseContextMenuRoiIfEnabled(item, event):
                return
        
        # Else the topmost ROI near the cursor
        handleSize = 7
        rois = sorted(reversed(rois), key=lambda roi: roi.zValue(), reverse=True)
        for roi in rois:
            x0, y0 = [int(c) for c in roi.pos()]
            w, h = [int(c) for c in roi.size()]
            x1, y1 = x0+w, y0+h
            clickedOnROI = (
                x>=x0-handleSize and x<=x1+handleSize
                and y>=y0-handleSize and y<=y1+handleSize
            )
            if clickedOnROI and self.raiseContextMenuRoiIfEnabled(roi, event):
                return
    
    def raiseContextMenuRoiIfEnabled(self, roi, event):
        posData = self.data[self.pos_i]
        is_bkgr_ROI = roi in posData.bkgrROIs
        if not is_bkgr_ROI and not self.addCropRoiActon.isEnabled():
            # Crop ROIs until cropping froze them (removing or resizing one
            # would overwrite the saved crop with `cropped=0`)
            return False
        self.gui_raiseContextMenuRoi(roi, event, is_bkgr_ROI=is_bkgr_ROI)
        return True
    
    def gui_mouseDragEventImg(self, event):
        posData = self.data[self.pos_i]
        x, y = event.pos().x(), event.pos().y()
        Y, X = posData.img_data.shape[-2:]
        xdata, ydata = int(x), int(y)
        if self.freeRoiMoveStart is not None:
            # Also outside of the image: the ROI's mask stops at its border
            x0, y0, xx, yy = self.freeRoiMoveStart
            ry0, rx0 = self.freeRoiYXorigin
            h, w = self.freeRoiMask.shape
            dx = np.clip(xdata - x0, -rx0, X - w - rx0)
            dy = np.clip(ydata - y0, -ry0, Y - h - ry0)
            self.freeRoiItem.setData(xx + dx, yy + dy)
            return
    
        if not image_utils.is_in_bounds(xdata, ydata, X, Y):
            return
        
        if self.isFreeRoiDrag:
            self.freeRoiItem.addPoint(xdata, ydata)
    
    def saveFreeRoi(self):
        self.isFreeRoiDrag = False
        mask = self.freeRoiItem.mask()
        if not mask.any():
            # No region inside the curve (e.g., a click or a straight drag):
            # the press cleared the previous ROI
            self.removeFreeRoi()
            return

        posData = self.data[self.pos_i]
        xx, yy = self.freeRoiItem.getData()
        self.freeRoiYXorigin = (yy.min(), xx.min())
        self.freeRoiMask = mask
        # Redrawn by `updateFreeRoiItem` when coming back to this Position
        posData.dataPrepFreeRoiPoints = np.column_stack((xx, yy))
        posData.dataPrepFreeRoiLocalMask = mask
        posData.dataPrepFreeRoiBbox = self.freeRoiItem.bbox()
        posData.saveDataPrepFreeRoi(
            self.freeRoiItem, logger_func=self.logger.info, local_mask=mask
        )
        self.updateFreeRoiButton()
        self.dataPrepFreeRoiSaved()
    
    def gui_mouseReleaseEventImg(self, event):
        posData = self.data[self.pos_i]
        if event.button() != Qt.MouseButton.LeftButton:
            return

        if self.freeRoiMoveStart is not None:
            _, _, xx0, yy0 = self.freeRoiMoveStart
            self.freeRoiMoveStart = None
            xx, yy = self.freeRoiItem.getData()
            dx, dy = xx[0] - xx0[0], yy[0] - yy0[0]
            if dx or dy:
                # The saved mask, not the one of the outline: a crop can leave
                # holes and parts that the outline lacks
                y0, x0 = self.freeRoiYXorigin
                y0, x0 = y0 + dy, x0 + dx
                h, w = self.freeRoiMask.shape
                self.freeRoiYXorigin = (y0, x0)
                posData.dataPrepFreeRoiPoints = np.column_stack((xx, yy))
                posData.dataPrepFreeRoiBbox = (y0, x0, y0 + h - 1, x0 + w - 1)
                posData.saveDataPrepFreeRoi(
                    None, logger_func=self.logger.info,
                    bbox=posData.dataPrepFreeRoiBbox,
                    local_mask=self.freeRoiMask
                )
            x, y = event.pos().x(), event.pos().y()
            self.setFreeRoiHighlighted(self.isFreeRoiHovered(int(x), int(y)))
            return
    
        if self.isFreeRoiDrag:
            self.freeRoiItem.closeCurve()
            self.saveFreeRoi()
    
    def dataPrepFreeRoiSaved(self):
        msg = widgets_message_box.myMessageBox(wrapText=False)
        txt = html_utils.paragraph(
            'Free-hand ROI saved.<br><br>'
            'When you segment the data, the objects outside of this ROI will be '
            'automatically removed from the segmentation masks.<br><br>'
            'To remove the free-hand ROI, right-click on it and select '
            '"Remove free-hand ROI".<br><br>'
            'See you at the next one!'
        )
        msg.information(self, 'Free-hand ROI saved', txt)
    
    def isClickOnFreeRoi(self, xdata, ydata):
        y0, x0 = self.freeRoiYXorigin
        local_x = xdata - x0
        local_y = ydata - y0
        if local_x < 0 or local_x >= self.freeRoiMask.shape[1]:
            return False
        if local_y < 0 or local_y >= self.freeRoiMask.shape[0]:
            return False
        
        return self.freeRoiMask[local_y, local_x]
    
    def getAllChannelsPaths(self, posData):
        _zip = zip(posData.tif_paths, posData.all_npz_paths)
        for tif_path, npz_path in _zip:
            if self.align:
                uncropped_data = np.load(npz_path)['arr_0']
            else:
                uncropped_data = load.imread(tif_path)
            
            yield uncropped_data, npz_path, tif_path
    
    def saveCroppedChannel(self, cropped_data, npz_path, tif_path, posData):
        self.logger.info(
            f'Saving cropped data with shape {cropped_data.shape}'
        )

        if self.align or os.path.exists(npz_path):
            self.logger.info(f'Saving: {npz_path}')
            temp_npz = self.getTempfilePath(npz_path)
            io.savez_compressed(temp_npz, cropped_data)
            self.moveTempFile(temp_npz, npz_path)

        self.logger.info(f'Saving: {tif_path}')
        temp_tif = self.getTempfilePath(tif_path)
        image_utils.to_tiff(
            temp_tif, cropped_data,
            SizeT=getattr(posData, 'SizeT', None),
            SizeZ=getattr(posData, 'SizeZ', None),
            TimeIncrement=getattr(posData, 'TimeIncrement', None),
            PhysicalSizeZ=getattr(posData, 'PhysicalSizeZ', None),
            PhysicalSizeY=getattr(posData, 'PhysicalSizeY', None),
            PhysicalSizeX=getattr(posData, 'PhysicalSizeX', None),
        )
        self.moveTempFile(temp_tif, tif_path)
    
    def saveCroppedSegmData(self, posData, segm_npz_path, cropROI):
        if not posData.segmFound:
            return
        self.logger.info(f'Saving: {segm_npz_path}')
        croppedSegm, _ = self.crop(posData.segm_data, posData, cropROI)
        temp_npz = self.getTempfilePath(segm_npz_path)
        io.savez_compressed(temp_npz, croppedSegm)
        self.moveTempFile(temp_npz, segm_npz_path)
    
    def correctAcdcDfCrop(self, posData, acdc_output_csv_path, cropROI):
        try:
            # Correct acdc_df if present and save
            if posData.acdc_df is not None:
                x0, y0 = [int(round(c)) for c in cropROI.pos()]
                self.logger.info(f'Saving: {acdc_output_csv_path}')
                # posData.acdc_df stays uncropped: saveMultiCrops crops it per ROI
                df = table_utils.shift_xy_centroids(posData.acdc_df, -y0, -x0)
                try:
                    df.to_csv(acdc_output_csv_path)
                except PermissionError:
                    self.permissionErrorCritical(acdc_output_csv_path)
                    df.to_csv(acdc_output_csv_path)
        except Exception as e:
            pass
    
    def copyAdditionalFilesToCropFolder(
            self, posData, subImagesPath, cropBasename, cropIdx=0
        ):
        subImagesPath = subImagesPath.replace('\\', '/')
        parentImagesPath = posData.images_path.replace('\\', '/')
        if parentImagesPath == subImagesPath:
            return
        
        basename = posData.basename
        try:
            df_roi = posData.dataPrep_ROIcoords.loc[[cropIdx]]
            df_roi_filename = os.path.basename(
                posData.dataPrepROI_coords_path
            )
            df_roi_endname = df_roi_filename[len(basename):]
            crop_df_roi_filename = f'{cropBasename}{df_roi_endname}'
            df_roi_filepath = os.path.join(
                subImagesPath, crop_df_roi_filename
            )
            df_roi.to_csv(df_roi_filepath)
        except (IndexError, KeyError, AttributeError):
            # No coords for this crop, or none at all (None): no ROI
            pass
        
        for file in filesystem.listdir(posData.images_path):                
            copy_file = (
                file.endswith('bkgrRoiData.npz')
                or file.endswith('dataPrep_bkgrROIs.json')
                or file.endswith('segmInfo.csv')
            )
            is_metadata_file = file.endswith('metadata.csv')
            if not copy_file and not is_metadata_file:
                continue
            
            src_filepath = os.path.join(posData.images_path, file)
            endname = file[len(basename):]                
            crop_filename = f'{cropBasename}{endname}'
            sub_filepath = os.path.join(subImagesPath, crop_filename)
            if os.path.exists(sub_filepath):
                continue
            
            if copy_file:
                shutil.copyfile(src_filepath, sub_filepath)
            elif is_metadata_file:
                df_metadata = pd.read_csv(
                    src_filepath, index_col='Description'
                )       
                df_metadata.at['basename', 'values'] = cropBasename
                df_metadata.to_csv(sub_filepath)
    
    def saveSingleCrop(self, posData, cropROI, dstPath):
        if dstPath != posData.images_path:
            currentSubPosFolders = filesystem.get_pos_foldernames(dstPath)
            currentSubPosNumbers = [
                int(pos.split('_')[-1]) for pos in currentSubPosFolders
            ]
            startPosNumber = max(currentSubPosNumbers, default=0) + 1
            cropNum = startPosNumber
            subPosFolder = f'Position_{cropNum}'
            subPosFolderPath = os.path.join(dstPath, subPosFolder)
            subImagesPath = os.path.join(subPosFolderPath, 'Images')
            os.makedirs(subImagesPath)
            cropBasename = f'{posData.basename}crop{cropNum}_'
        else:
            subImagesPath = dstPath
            cropBasename = posData.basename
        
        self._saveCroppedData(posData, subImagesPath, cropROI, cropBasename)
    
    def _saveCroppedData(
            self, posData, subImagesPath, cropROI, cropBasename, cropIdx=0
        ):
        basename = posData.basename
        _iter = self.getAllChannelsPaths(posData)
        for uncropped_data, npz_path, tif_path in _iter:
            cropped_data, _ = self.crop(uncropped_data, posData, cropROI)
            npz_filename = os.path.basename(npz_path)
            tif_filename = os.path.basename(tif_path)
            npz_endname = npz_filename[len(basename):]
            tif_endname = tif_filename[len(basename):]
            crop_npz_filename = f'{cropBasename}{npz_endname}'
            crop_tif_filename = f'{cropBasename}{tif_endname}'
            sub_npz_filepath = os.path.join(subImagesPath, crop_npz_filename)
            sub_tif_filepath = os.path.join(subImagesPath, crop_tif_filename)
            self.saveCroppedChannel(
                cropped_data, sub_npz_filepath, sub_tif_filepath, 
                posData
            )
        
        segm_filename = os.path.basename(posData.segm_npz_path)
        segm_endname = segm_filename[len(basename):]
        crop_segm_filename = f'{cropBasename}{segm_endname}'
        sub_segm_filepath = os.path.join(subImagesPath, crop_segm_filename)
        self.saveCroppedSegmData(posData, sub_segm_filepath, cropROI)
        
        acdc_df_filename = os.path.basename(posData.acdc_output_csv_path)
        acdc_df_endname = acdc_df_filename[len(basename):]
        crop_acdc_df_filename = f'{cropBasename}{acdc_df_endname}'
        acdc_df_filepath = os.path.join(subImagesPath, crop_acdc_df_filename)
        self.correctAcdcDfCrop(posData, acdc_df_filepath, cropROI)
        
        self.saveMasterFolderPathTxt(
            posData, subImagesPath, basename=cropBasename
        )
        
        self.copyAdditionalFilesToCropFolder(
            posData, subImagesPath, cropBasename, cropIdx=cropIdx
        )
        self.saveCroppedFreeRoi(posData, subImagesPath, cropROI, cropBasename)
    
    def saveMasterFolderPathTxt(self, posData, subImagesPath, basename=None):
        subImagesPath = subImagesPath.replace('\\', '/')
        parentImagesPath = posData.images_path.replace('\\', '/')
        if parentImagesPath == subImagesPath:
            return
        
        if basename is None:
            basename = posData.basename
            
        filename = f'{basename}master_position.txt'
        filepath = os.path.join(subImagesPath, filename)
        masterPos = posData.pos_path.replace('\\', os.sep).replace('/', os.sep)
        with open(filepath, 'w') as txt:
            txt.write(masterPos)
    
    def startCropWorker(self, posData, dstPath):
        # Disable clicks on image during alignment
        self.img.mousePressEvent = None
        
        if posData.SizeT > 1:
            self.progressWin = dialogs_generic.QDialogWorkerProgress(
                title='Saving cropped data', 
                parent=self,
                pbarDesc=f'Saving cropped data...'
            )
            self.progressWin.show(self.app)
            self.progressWin.mainPbar.setMaximum(0)
        
        self._thread = QThread()
        
        self.cropWorker = data_prep_workers.DataPrepCropWorker(posData, self, dstPath)
        self.cropWorker.moveToThread(self._thread)
        
        self.cropWorker.moveToThread(self._thread)
        self.cropWorker.signals.finished.connect(self._thread.quit)
        self.cropWorker.signals.finished.connect(
            self.cropWorker.deleteLater
        )
        self._thread.finished.connect(self._thread.deleteLater)

        self.cropWorker.signals.finished.connect(
            self.cropWorkerFinished
        )
        self.cropWorker.signals.progress.connect(self.workerProgress)
        self.cropWorker.signals.initProgressBar.connect(
            self.workerInitProgressbar
        )
        self.cropWorker.signals.progressBar.connect(
            self.workerUpdateProgressbar
        )
        self.cropWorker.signals.critical.connect(
            self.workerCritical
        )
        
        self._thread.started.connect(self.cropWorker.run)
        self._thread.start()
        return self.cropWorker
    
    def startSaveBkgrDataWorker(self, posData):
        # Disable clicks on image during alignment
        self.img.mousePressEvent = None
        
        if posData.SizeT > 1:
            self.progressWin = dialogs_generic.QDialogWorkerProgress(
                title='Saving background data', 
                parent=self,
                pbarDesc=f'Saving background data...'
            )
            self.progressWin.show(self.app)
            self.progressWin.mainPbar.setMaximum(0)
        
        self._thread = QThread()
        
        self.saveBkgrDataWorker = data_prep_workers.DataPrepSaveBkgrDataWorker(
            posData, self
        )
        self.saveBkgrDataWorker.moveToThread(self._thread)
        
        self.saveBkgrDataWorker.moveToThread(self._thread)
        self.saveBkgrDataWorker.signals.finished.connect(self._thread.quit)
        self.saveBkgrDataWorker.signals.finished.connect(
            self.saveBkgrDataWorker.deleteLater
        )
        self._thread.finished.connect(self._thread.deleteLater)

        self.saveBkgrDataWorker.signals.finished.connect(
            self.saveBkgrDataWorkerFinished
        )
        self.saveBkgrDataWorker.signals.progress.connect(self.workerProgress)
        self.saveBkgrDataWorker.signals.initProgressBar.connect(
            self.workerInitProgressbar
        )
        self.saveBkgrDataWorker.signals.progressBar.connect(
            self.workerUpdateProgressbar
        )
        self.saveBkgrDataWorker.signals.critical.connect(
            self.workerCritical
        )
        
        self._thread.started.connect(self.saveBkgrDataWorker.run)
        self._thread.start()
        return self.saveBkgrDataWorker
    
    def saveCroppedData(self, posData, cropDstPaths):
        if len(posData.cropROIs) == 1:
            worker = self.startCropWorker(posData, cropDstPaths[0])
            self.waitWorker(worker)
        else:
            self.saveMultiCrops(posData, cropDstPaths)

        self.logger.info(f'{posData.pos_foldername} saved!')
        print(f'--------------------------------')
        print('')
    
    def saveMultiCrops(self, posData, cropDstPaths):        
        # The user was warned that multiple crops remove the free-hand ROI
        posData.removeDataPrepFreeRoi(logger_func=self.logger.info)
        # The curve shows the current Position, maybe not this one
        self.updateFreeRoiItem()
        basename = posData.basename
        for p, cropROI in enumerate(posData.cropROIs):
            parentSubPosPath = cropDstPaths[p]
            currentSubPosFolders = filesystem.get_pos_foldernames(parentSubPosPath)
            currentSubPosNumbers = [
                int(pos.split('_')[-1]) for pos in currentSubPosFolders
            ]
            startPosNumber = max(currentSubPosNumbers, default=0) + 1
            cropNum = startPosNumber
            subPosFolder = f'Position_{cropNum}'
            subPosFolderPath = os.path.join(parentSubPosPath, subPosFolder)
            subImagesPath = os.path.join(subPosFolderPath, 'Images')
            os.makedirs(subImagesPath)
            
            cropBasename = f'{basename}crop{cropNum}_'
            
            self._saveCroppedData(
                posData, subImagesPath, cropROI, cropBasename, cropIdx=p
            )
                    
    def saveROIcoords(self, doCrop, posData):
        dfs = []
        isEntireImage = []
        for c, cropROI in enumerate(posData.cropROIs):
            x0, y0 = [int(round(c)) for c in cropROI.pos()]
            w, h = [int(round(c)) for c in cropROI.size()]

            Y, X = self.img.image.shape
            x1, y1 = x0+w, y0+h

            x0 = x0 if x0>0 else 0
            y0 = y0 if y0>0 else 0
            x1 = x1 if x1<X else X
            y1 = y1 if y1<Y else Y

            isEntireImage.append(x0<=0 and y0<=0 and x1>=X and y1>=Y)

            description = ['x_left', 'x_right', 'y_top', 'y_bottom', 'cropped']
            values = [x0, x1, y0, y1, int(doCrop)]
            df_roi = (
                pd.DataFrame({'description': description, 'value': values})
                .set_index('description')
            )
            
            dfs.append(df_roi)
        
        path = posData.dataPrepROI_coords_path
        if all(isEntireImage):
            # No ROI to save, but saved coords would still restrict the
            # segmentation to the previous ROI n. 1 (crop records stay)
            if posData.dataPrep_ROIcoords is None or posData.isCropped():
                return
            self.logger.info(f'Removing ROI coords file "{path}"')
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
            except PermissionError:
                self.permissionErrorCritical(path)
                os.remove(path)
            posData.dataPrep_ROIcoords = None
            return
        
        # Every ROI, also of the entire image: readers take ROI n. 1 as roi_id 0
        df = pd.concat(dfs, keys=range(len(dfs)), names=['roi_id'])

        self.logger.info(
                f'Saving ROI coords '
                f'to "{posData.dataPrepROI_coords_path}"'
            )
        try:
            df.to_csv(posData.dataPrepROI_coords_path)
        except PermissionError:
            self.permissionErrorCritical(posData.dataPrepROI_coords_path)
            df.to_csv(posData.dataPrepROI_coords_path)
        
        posData.dataPrep_ROIcoords = df

    def openCropZtool(self, checked):
        posData = self.data[self.pos_i]
        if checked:
            self.cropZtool = dialogs_image_tools.QCropZtool(posData.SizeZ, parent=self)
            self.cropZtool.sigClose.connect(self.cropZtoolClosed)
            self.cropZtool.sigZvalueChanged.connect(self.cropZtoolvalueChanged)
            self.cropZtool.sigCrop.connect(self.applyCropZslices)
            self.cropZtool.show()
        else:
            self.cropZtool.close()
            self.cropZtool = None
            # Restore original z-slice
            df = posData.segmInfo_df
            idx = (posData.filename, self.frame_i)
            z = posData.segmInfo_df.at[idx, 'z_slice_used_dataPrep']
            self.zSliceScrollBar.setValue(z)

    def openCropTtool(self, checked):
        posData = self.data[self.pos_i]
        if checked:
            self.cropTtool = data_prep_dialogs.QCropTrangeTool(posData.SizeT, parent=self)
            self.cropTtool.sigClose.connect(self.cropTtoolClosed)
            self.cropTtool.sigTvalueChanged.connect(self.cropTtoolvalueChanged)
            self.cropTtool.sigCrop.connect(self.applyCropTrange)
            self.cropTtool.show()
        else:
            self.cropZtool.close()
            self.cropZtool = None
    
    def cropZtoolvalueChanged(self, whichZ, z):
        self.zSliceScrollBar.blockSignals(True)
        self.zSliceScrollBar.setValue(z)
        self.zSliceScrollBar.blockSignals(False)
        posData = self.data[self.pos_i]
        img = self.getImage(posData, posData.img_data, self.frame_i, force_z=z)
        self.img.setImage(img)

    def cropZtoolReset(self):
        posData = self.data[self.pos_i]
        self.cropZtool.blockSignals(True)
        self.cropZtool.updateScrollbars(0, posData.SizeZ)
        self.cropZtool.blockSignals(False)

    def updateCropZtool(self):
        posData = self.data[self.pos_i]
        if posData.SizeZ == 1:
            return
        if self.cropZtool is None:
            return

        try:
            lower_z = int(posData.segmInfo_df['crop_lower_z_slice'].iloc[0])
        except KeyError:
            lower_z = 0

        try:
            upper_z = int(posData.segmInfo_df['crop_upper_z_slice'].iloc[0])
        except KeyError:
            upper_z = posData.SizeZ

        self.cropZtool.blockSignals(True)
        self.cropZtool.updateScrollbars(lower_z, upper_z)
        self.cropZtool.blockSignals(False)

    def cropZtoolClosed(self):
        self.cropZtool = None
        posData = self.data[self.pos_i]
        idx = (posData.filename, self.frame_i)
        z = posData.segmInfo_df.at[idx, 'z_slice_used_dataPrep']
        self.zSliceScrollBar.setSliderPosition(z)
        self.cropZaction.toggled.disconnect()
        self.cropZaction.setChecked(False)
        self.cropZaction.toggled.connect(self.openCropZtool)
    
    def cropTtoolClosed(self):
        self.cropTtool = None
        self.cropTaction.toggled.disconnect()
        self.cropTaction.setChecked(False)
        self.cropTaction.toggled.connect(self.openCropTtool)
    
    def cropTtoolvalueChanged(self, frame_i):
        self.navigateScrollbar.setValue(frame_i+1)
    
    def applyCropTrange(self, start_frame_i, end_frame_i):
        self.startFrameIdxCrop = start_frame_i
        self.endFrameIdxCrop = end_frame_i + 1
        self.logger.info(
            f'Previewing cropped frames ({start_frame_i+1},{end_frame_i+1})...'
        )
        for posData in self.data:
            posData.img_data[:start_frame_i] = 0
            posData.img_data[end_frame_i+1:] = 0
        
        self.update_img()
        note_text = (
            f'Done. Frames outside of the range ({start_frame_i+1},{end_frame_i+1}) '
            'will appear black now. To save cropped data, click on the "Save" '
            'button on the top toolbar.'
        )
        self.logger.info(note_text)
        
        txt = html_utils.paragraph(f"""
            Cropping frames applied.<br><br>
            Note that this is just a preview where the frames outside of the 
            range ({start_frame_i+1},{end_frame_i+1}) will look black.<br><br>
            <b>To save cropped data</b>, click on the <code>Save cropped data</code> 
            button on the top toolbar.
        """)
        msg = widgets_message_box.myMessageBox(wrapText=False)
        msg.information(self, 'Preview cropped frames', txt)

    def addFreeRoiItem(self):
        if self.freeRoiItem is not None:
            return
        
        self.freeRoiItem = widgets_plot_items.PlotCurveItem(
            pen=pg.mkPen(color='r', width=2)
        )
        # Shown only while the tool is on
        self.freeRoiItem.setVisible(self.freeRoiAction.isChecked())
        self.ax1.addItem(self.freeRoiItem)
        self.updateFreeRoiItem()
    
    def updateFreeRoiItem(self):
        self.updateFreeRoiButton()
        if self.freeRoiItem is None:
            # Positions browsed before Start: `addFreeRoiItem` draws it
            return

        # A Position change (Left/Right keys) ends a drag on the previous one
        self.isFreeRoiDrag = False
        self.freeRoiMoveStart = None
        self.setFreeRoiHighlighted(False)
        posData = self.data[self.pos_i]
        # The item is shared by all Positions
        self.freeRoiItem.clear()
        for point in posData.dataPrepFreeRoiPoints:
            self.freeRoiItem.addPoint(*point)

        if len(posData.dataPrepFreeRoiPoints) == 0:
            self.freeRoiMask = None
            return
        
        # The saved mask: a crop can leave holes and parts that the outline
        # (`loadDataPrepFreeRoi`) lacks
        y0, x0, _, _ = posData.dataPrepFreeRoiBbox
        self.freeRoiYXorigin = (y0, x0)
        self.freeRoiMask = posData.dataPrepFreeRoiLocalMask
        
    def freeRoiActionToggled(self, checked):
        if checked:
            self.addFreeRoiItem()
        if self.freeRoiItem is not None:
            self.freeRoiItem.setVisible(checked)
            # Also cancels a drag whose release was lost
            self.updateFreeRoiItem()
        # Rectangles stay visible but ignore the mouse while the tool is on:
        # a press anywhere draws the free-hand ROI
        for posData in self.data:
            # No crop ROIs if Start was cancelled
            rois = getattr(posData, 'cropROIs', []) + posData.bkgrROIs
            for roi in rois:
                roi.translatable = not checked
                for handle in roi.getHandles():
                    handle.setVisible(not checked)
            
    def getCroppedData(self, askCropping=True, doValidateFreeRoi=False):
        for p, posData in enumerate(self.data):
            self.saveBkgrROIs(posData)

            # Get crop shape and print it
            data = posData.img_data
            
            allCropsData = []
            for cropROI in posData.cropROIs:
                croppedData, SizeZ = self.crop(data, posData, cropROI)
                allCropsData.append(croppedData)

            croppedShapes = [cropped.shape for cropped in allCropsData]
            isCropped = any([shape != data.shape for shape in croppedShapes])
            
            proceed = True
            if isCropped:
                if p == 0 and askCropping:
                    proceed = self.askCropping(
                        data.shape, croppedShapes
                    )
                    doCrop = proceed
                else:
                    doCrop = True
            else:
                doCrop = False
            
            if not proceed:
                self.setEnabledCropActions(True)
                txt = ('Cropping cancelled.')
                self.titleLabel.setText(txt, color='r')
                self.logger.info(txt)
                yield None
            elif not isCropped:
                self.setEnabledCropActions(True)
                txt = (
                    'Crop ROI has same shape of the image --> no need to crop. '
                    'Process stopped.'
                )
                self.titleLabel.setText(txt, color='r')
                self.logger.info(txt)
                yield 'continue'
            elif not doValidateFreeRoi:
                yield croppedShapes, posData, SizeZ, doCrop
            else:
                proceed = self.validateFreeRoi(posData, warn=p==0)
                if not proceed:
                    self.setEnabledCropActions(True)
                    txt = ('Cropping cancelled because overlaps with free roi.')
                    self.titleLabel.setText(txt, color='r')
                    self.logger.info(txt)
                    yield None
                else:
                    yield croppedShapes, posData, SizeZ, doCrop
    
    def validateFreeRoi(self, posData, warn=True):
        # Only asks: the free-hand ROI is cropped with the data, once the user
        # chose where to save it (`saveCroppedFreeRoi`)
        if not warn:
            return True

        posData.loadDataPrepFreeRoi(logger_func=self.logger.info)
        if len(posData.dataPrepFreeRoiPoints) == 0:
            return True
        
        if len(posData.cropROIs) > 1:
            return self.warnMultiCropsWithFreeRoi()
        
        cropROI = posData.cropROIs[0]
        x0, y0 = [int(round(c)) for c in cropROI.pos()]
        w, h = [int(round(c)) for c in cropROI.size()]
        x1, y1 = x0+w, y0+h

        # The free-hand ROI's bbox includes its last row and column, the crop
        # (`[y0:y1, x0:x1]`) does not
        y0f, x0f, y1f, x1f = posData.dataPrepFreeRoiBbox

        is_free_roi_in_crop_bounds = (
            x0f >= x0 and x1f < x1 and y0f >= y0 and y1f < y1
        )
        if is_free_roi_in_crop_bounds:
            return True

        return self.warnFreeRoiOverlapsWithCropRoi()

    def saveCroppedFreeRoi(self, posData, subImagesPath, cropROI, cropBasename):
        # Called from the crop worker: no widgets here
        posData.loadDataPrepFreeRoi(logger_func=self.logger.info)
        if len(posData.dataPrepFreeRoiPoints) == 0:
            return

        x0, y0 = [int(round(c)) for c in cropROI.pos()]
        w, h = [int(round(c)) for c in cropROI.size()]

        # Keep the part of the free-hand ROI inside the crop ROI. Its bbox
        # includes its last row and column, the crop (`[y0:y0+h, x0:x0+w]`)
        # does not
        y0f, x0f, y1f, x1f = posData.dataPrepFreeRoiBbox
        cy0, cx0 = max(y0f, y0), max(x0f, x0)
        cy1, cx1 = min(y1f, y0+h-1), min(x1f, x0+w-1)
        local_mask = np.zeros((0, 0), dtype=bool)
        if cy0 <= cy1 and cx0 <= cx1:
            local_mask = posData.dataPrepFreeRoiLocalMask[
                cy0-y0f:cy1-y0f+1, cx0-x0f:cx1-x0f+1
            ]

        filepath = os.path.join(
            subImagesPath, f'{cropBasename}dataPrepFreeRoi.npz'
        )
        if not local_mask.any():
            # Nothing left inside the crop (an empty mask cannot be loaded):
            # remove the uncropped ROI when the crop overwrites the Position
            if os.path.exists(filepath):
                os.remove(filepath)
            return

        # Coordinates of the cropped image
        bbox = (cy0-y0, cx0-x0, cy1-y0, cx1-x0)
        posData.saveDataPrepFreeRoi(
            None, logger_func=self.logger.info,
            bbox=bbox, local_mask=local_mask, filepath=filepath
        )
    
    def warnFreeRoiOverlapsWithCropRoi(self):
        txt = html_utils.paragraph(f"""
            The crop ROI is smaller than the free-hand ROI.<br><br>
            Are you sure you want to proceed with cropping?
        """)
        msg = widgets_message_box.myMessageBox(wrapText=False)
        noButton, yesButton = msg.warning(
            self, 'Crop ROI is smaller than free-hand ROI', txt,
            buttonsTexts=(
                'No, stop cropping process', 
                'Yes, continue with cropping'
            ),
        )
        return msg.clickedButton == yesButton
    
    def warnMultiCropsWithFreeRoi(self):
        txt = html_utils.paragraph(f"""
            You are about to create multiple crops and you also have a 
            free-hand ROI.<br><br>
            If you continue, the free-hand ROI will be removed. You can then 
            create a new free-hand ROI for each cropped position 
            individually.<br><br>
            Do you want to continue?
        """)
        msg = widgets_message_box.myMessageBox(wrapText=False)
        noButton, yesButton = msg.warning(
            self, 'Multiple crops with free-hand ROI', txt,
            buttonsTexts=(
                'No, stop cropping process', 
                'Yes, continue with cropping'
            ),
        )
        return msg.clickedButton == yesButton
    
    def applyCropZslices(self, low_z, high_z):
        self.logger.info(
            f'Previewing cropped z-slices in the range ({low_z+1},{high_z+1})...'
        )
        for posData in self.data:
            posData.segmInfo_df['crop_lower_z_slice'] = low_z
            posData.segmInfo_df['crop_upper_z_slice'] = high_z
            if posData.SizeT > 1:
                posData.img_data[:, :low_z] = 0
                posData.img_data[:, high_z+1:] = 0
            else:
                posData.img_data[:low_z] = 0
                posData.img_data[high_z+1:] = 0
        
        self.update_img()
        note_text = (
            f'Done. Z-slices outside of the range ({low_z+1},{high_z+1}) '
            'will appear black now. To save cropped data, click on the "Save" '
            'button on the top toolbar.'
        )
        self.logger.info(note_text)
        
        txt = html_utils.paragraph(f"""
            Cropping z-slice applied.<br><br>
            Note that this is just a preview where the z-slices outside of the 
            range ({low_z+1},{high_z+1}) will look black.<br><br>
            <b>To save cropped data</b>, click on the <code>Save cropped data</code> 
            button on the top toolbar.
        """)
        msg = widgets_message_box.myMessageBox(wrapText=False)
        msg.information(self, 'Preview cropped z-slices', txt)
    
    def applyCropYX(self):
        for posData in self.data:
            for cropROI in posData.cropROIs:
                x0, y0 = [int(round(c)) for c in cropROI.pos()]
                w, h = [int(round(c)) for c in cropROI.size()]
                cropMask = np.zeros(posData.img_data.shape, dtype=bool)
                cropMask[..., y0:y0+h, x0:x0+w] = True
                posData.img_data[~cropMask] = 0
        self.update_img()              
    
    def saveActionTriggered(self):
        if self.tempFilesToMove:
            cancel = self.warnSaveAlignedNotReversible()
            if not cancel:
                self.startMoveTempFilesWorker()
                self.waitMoveTempFilesWorker()
            
        self.cropAndSave()
    
    @exception_handler
    def cropAndSave(self):
        cropPaths = {}
        for cropInfo in self.getCroppedData(
                askCropping=True, doValidateFreeRoi=True
            ):
            if cropInfo is None:
                # Process cancelled by the user
                return

            if cropInfo == 'continue':
                continue
            
            croppedShapes, posData, SizeZ, doCrop = cropInfo
            if len(croppedShapes) == 1:
                masterPath = posData.images_path
            else:
                masterPath = posData.pos_path
            
            cropPaths[masterPath] = len(croppedShapes)
        
        if not cropPaths:
            return
        
        win = data_prep_dialogs.DataPrepSubCropsPathsDialog(
            cropPaths=cropPaths, parent=self
        )
        win.exec_()
        if win.cancel:
            txt = 'Cropping cancelled.'
            self.titleLabel.setText(txt, color='r')
            return

        dstPaths = win.folderPaths
        self.cropAction.setDisabled(True)
        for cropInfo in self.getCroppedData(askCropping=False):
            if cropInfo is None:
                # Process cancelled by the user
                return
            
            if cropInfo == 'continue':
                continue
            
            croppedShapes, posData, SizeZ, doCrop = cropInfo
            posData.SizeZ = SizeZ

            # Update metadata with cropped SizeZ
            posData.metadata_df.at['SizeZ', 'values'] = SizeZ
            posData.metadata_df.to_csv(posData.metadata_csv_path)

            self.logger.info(f'Cropping {posData.relPath}...')
            self.titleLabel.setText(
                'Cropping... (check progress in the terminal)',
                color='w')

            croppedShapesFormat = [f'  --> {shape}' for shape in croppedShapes]
            croppedShapesFormat = '\n'.join(croppedShapesFormat)
            self.logger.info(f'Cropped data shape:\n{croppedShapesFormat}')
            self.saveROIcoords(doCrop, posData)

            self.logger.info('Saving background data...')
            
            worker = self.startSaveBkgrDataWorker(posData)
            self.waitWorker(worker)
            
            if len(croppedShapes) == 1:
                masterPath = posData.images_path
            else:
                masterPath = posData.pos_path
            
            self.logger.info('Cropping...')
            self.saveCroppedData(posData, dstPaths[masterPath])
        
        # An in-place crop rewrote or removed the free-hand ROI file
        self.updateFreeRoiButton()
        for posData in self.data:
            self.disconnectROIs(posData)
            if posData.SizeZ > 1:
                # Save segmInfo
                try:
                    low_z = posData.segmInfo_df['crop_lower_z_slice']
                    posData.segmInfo_df['z_slice_used_dataPrep'] -= low_z
                except Exception as err:
                    pass 
                
                posData.segmInfo_df = posData.segmInfo_df.drop(
                    columns=['crop_lower_z_slice', 'crop_upper_z_slice'], 
                    errors='ignore'
                )
                posData.segmInfo_df.to_csv(posData.segmInfo_df_csv_path)

        txt = (
            'Saved! You can close the program or load another position.'
        )
        self.titleLabel.setText(txt, color='g')
        msg = widgets_message_box.myMessageBox()
        txt = html_utils.paragraph(txt.replace('! ', '!<br><br>'))
        msg.information(self, 'Data prep done', txt)
        
        self.saveAction.setEnabled(False) 
    
    def setEnabledCropActions(self, enabled):
        self.cropAction.setEnabled(enabled)
        self.cropZaction.setEnabled(enabled)
        self.saveAction.setEnabled(enabled)
        self.cropTaction.setEnabled(enabled)
        self.freeRoiAction.setEnabled(enabled)
        
        if not hasattr(self, 'data'):
            return
        
        posData = self.data[self.pos_i]
        if posData.SizeZ == 1:
            self.cropZaction.setEnabled(False)
        
        if posData.SizeT == 1:
            self.cropTaction.setEnabled(False)
    
    def removeAllHandles(self, roi):
        for handle in roi.handles:
            item = handle['item']
            item.disconnectROI(roi)
            if item.rois:
                continue
            if roi.scene() is not None:
                roi.scene().removeItem(item)
            else:
                # ROI of a Position not shown: the handle would come back
                # with it, without a ROI to resize
                item.setParentItem(None)
        roi.handles = []
        roi.stateChanged()
    
    def disconnectROIs(self, posData):
        # Else it would draw on the uncropped view and save that ROI
        self.freeRoiAction.setChecked(False)
        for cropROI in posData.cropROIs:
            try:
                cropROI.disconnect()
            except Exception as err:
                pass
            cropROI.translatable = False
            cropROI.resizable = False
            self.removeAllHandles(cropROI)

        for roi in posData.bkgrROIs:
            try:
                roi.disconnect()
            except Exception as err:
                pass
            roi.translatable = False
            roi.resizable = False
            roi.removable = False

            self.removeAllHandles(roi)
        
        self.addCropRoiActon.setDisabled(True)
        self.addBkrgRoiActon.setDisabled(True)
        self.cropTaction.setDisabled(True)
        self.freeRoiAction.setDisabled(True)
        
        self.logger.info('ROIs disconnected.')

    def permissionErrorCritical(self, path):
        msg = QMessageBox()
        msg.critical(
            self, 'Permission denied',
            f'The below file is open in another app (Excel maybe?).\n\n'
            f'{path}\n\n'
            'Close file and then press "Ok".',
            msg.Ok
        )

    def askCropping(self, dataShape, croppedShapes):
        header_text = (f"""
            Data-prep information saved.<br><br>
        """)
        if len(self.data) > 1:
            info_text = ("""
                Do you also want to save <b>cropped</b> data?<br><br>
            """)
        else:
            info_text = (f"""
                Do you also want to save <b>cropped</b> data from shape 
                {dataShape} to the following shapes: 
                {html_utils.to_list(croppedShapes, ordered=True)}
            """)
        important = html_utils.to_admonition(
            'Saving cropped data <b>cannot be undone</b>.', 
            admonition_type='Important'
        )
        msg = widgets_message_box.myMessageBox(wrapText=False)
        txt = html_utils.paragraph(f"""
            {info_text}<br>
            {important}<br>
            The ROI coordinates were already saved in the file ending with <br>
            <code>dataPrepROIs_coords.csv</code>.<br><br>
            You can use them in the segmentation process to segment only in the 
            ROI without cropping.<br><br>
            Do you want to continue with saving cropped data?
        """)
        noButton, yesButton = msg.warning(
            self, 'Crop?', txt, 
            buttonsTexts=('No, do not crop.', 'Yes, crop please.')
        )
        return msg.clickedButton == yesButton

    def getDefaultROI(self, shrinkFactor=1):
        Y, X = self.img.image.shape
        w, h = int(X*shrinkFactor), int(Y*shrinkFactor)

        xc, yc = int(round(X/2)), int(round(Y/2))
        # yt, xl = int(round(xc-w/2)), int(round(yc-h/2))
        yt, xl = 0, 0

        # Add ROI Rectangle
        cropROI = pg.ROI(
            [xl, yt], [w, h],
            rotatable=False,
            removable=False,
            pen=pg.mkPen(color='r'),
            maxBounds=QRectF(QRect(0,0,X,Y)),
            scaleSnap=True,
            translateSnap=True
        )
        return cropROI

    def setROIprops(self, roi, roiNumber=1):
        xl, yt = [int(round(c)) for c in roi.pos()]

        roi.handleSize = 7
        roi.label = pg.TextItem(f'ROI n. {roiNumber}', color='r')
        roi.label.setFont(self.roiLabelFont)
        # hLabel = roi.label.rect().bottom()
        roi.label.setPos(xl, yt)

        ## handles scaling horizontally around center
        roi.addScaleHandle([1, 0.5], [0, 0.5])
        roi.addScaleHandle([0, 0.5], [1, 0.5])

        ## handles scaling vertically from opposite edge
        roi.addScaleHandle([0.5, 0], [0.5, 1])
        roi.addScaleHandle([0.5, 1], [0.5, 0])

        ## handles scaling both vertically and horizontally
        roi.addScaleHandle([1, 1], [0, 0])
        roi.addScaleHandle([0, 0], [1, 1])
        roi.addScaleHandle([1, 0], [0, 1])
        roi.addScaleHandle([0, 1], [1, 0])
        roi.movePoint = partial(movePointInsideBounds, roi)

    def init_data(self, user_ch_file_paths, user_ch_name):
        # Iterate pos and load_data
        data = []
        for f, file_path in enumerate(tqdm(user_ch_file_paths, ncols=100)):
            try:
                posData = load.loadData(file_path, user_ch_name, QParent=self)
                posData.getBasenameAndChNames(qparent=self)
                posData.buildPaths()
                posData.loadImgData()
                posData.loadOtherFiles(
                    load_segm_data=True,
                    load_acdc_df=True,
                    load_shifts=True,
                    loadSegmInfo=True,
                    load_dataPrep_ROIcoords=True,
                    load_delROIsInfo=False,
                    load_bkgr_data=False,
                    loadBkgrROIs=True,
                    load_last_tracked_i=False,
                    load_metadata=True,
                    load_dataprep_free_roi=True,
                    getTifPath=True
                )

                # If data was cropped then dataPrep_ROIcoords are useless
                if posData.isCropped():
                    posData.dataPrep_ROIcoords = None

                posData.loadAllImgPaths()
                if f==0 and not self.metadataAlreadyAsked:
                    proceed = posData.askInputMetadata(
                        self.num_pos,
                        ask_SizeT=self.num_pos==1,
                        ask_TimeIncrement=False,
                        ask_PhysicalSizes=False,
                        save=True,
                        askSegm3D=False
                    )
                    self.isSegm3D = posData.isSegm3D
                    self.SizeT = posData.SizeT
                    self.SizeZ = posData.SizeZ
                    if not proceed:
                        self.titleLabel.setText(
                            'File --> Open or Open recent to start the process',
                            color='w')
                        return False
                    self.AutoPilotProfile.storeOkAskInputMetadata()
                else:
                    posData.isSegm3D = self.isSegm3D
                    posData.SizeT = self.SizeT
                    if self.SizeZ > 1:
                        # In case we know we are loading single 3D z-stacks
                        # we alwways use the third dimensins as SizeZ because
                        # SizeZ in some positions might be different than
                        # first loaded pos
                        SizeZ = posData.img_data.shape[-3]
                        posData.SizeZ = SizeZ
                    else:
                        posData.SizeZ = 1
                    if self.SizeT > 1:
                        posData.SizeT = self.SizeT
                    else:
                        posData.SizeT = 1
                    posData.saveMetadata()
            except AttributeError:
                print('')
                print('====================================')
                traceback.print_exc()
                print('====================================')
                print('')
                self.titleLabel.setText(
                    'File --> Open or Open recent to start the process',
                    color='w')
                return False

            if posData is None:
                self.titleLabel.setText(
                    'File --> Open or Open recent to start the process',
                    color='w')
                return False

            img_shape = posData.img_data.shape
            self.num_frames = posData.SizeT
            self.user_ch_name = user_ch_name
            SizeT = posData.SizeT
            SizeZ = posData.SizeZ
            if f==0:
                print('')
                self.logger.info(f'Data shape = {img_shape}')
                self.logger.info(f'Number of frames = {SizeT}')
                self.logger.info(f'Number of z-slices per frame = {SizeZ}')
            data.append(posData)

            if SizeT>1 and self.num_pos>1:
                path = os.path.normpath(file_path)
                path_li = path.split(os.sep)
                rel_path = f'.../{"/".join(path_li[-3:])}'
                msg = QMessageBox()
                msg.critical(
                    self, 'Multiple Pos loading not allowed.',
                    f'The file {rel_path} has multiple frames over time.\n\n'
                    'Loading multiple positions that contain frames over time '
                    'is not allowed.\n\n'
                    'To analyse frames over time load one position at the time',
                    msg.Ok
                )
                self.titleLabel.setText(
                    'File --> Open or Open recent to start the process',
                    color='w')
                return False
        
        self.data = data
        self.init_segmInfo_df()
        self.init_attr()

        return True

    def init_segmInfo_df(self):
        self._saving_segmInfo_df = False
        self._save_segmInfo_pending = False
        
        self.pos_i = 0
        self.frame_i = 0
        for posData in self.data:
            NO_segmInfo = (
                posData.segmInfo_df is None
                or posData.filename not in posData.segmInfo_df.index
            )
            if NO_segmInfo and posData.SizeZ > 1:
                filename = posData.filename
                df = table_utils.getDefault_SegmInfo_df(posData, filename)
                if posData.segmInfo_df is None:
                    posData.segmInfo_df = df
                else:
                    posData.segmInfo_df = pd.concat([df, posData.segmInfo_df])
                posData.segmInfo_df.to_csv(posData.segmInfo_df_csv_path)

    def update_z_slice(self, z):
        if self.zProjComboBox.currentText() != 'single z-slice':
            return

        self.zSliceSpinbox.blockSignals(True)
        self.zSliceSpinbox.setValue(z+1)
        self.zSliceSpinbox.blockSignals(False)

        posData = self.data[self.pos_i]
        df = posData.segmInfo_df
        idx = (posData.filename, self.frame_i)
        posData.segmInfo_df.at[idx, 'z_slice_used_dataPrep'] = z
        self.update_img()
        self.save_segmInfo_df_pos()


    def updateZproj(self, how):
        posData = self.data[self.pos_i]
        idx = (posData.filename, self.frame_i)
        posData.segmInfo_df.at[idx, 'which_z_proj'] = how
        posData.segmInfo_df.at[idx, 'which_z_proj_gui'] = how
        
        if how == 'single z-slice':
            self.update_z_slice(self.zSliceScrollBar.sliderPosition())
        else:
            self.update_img()

        self.save_segmInfo_df_pos()

    def saveSegmInfoDfWorkerFinished(self):
        self._saving_segmInfo_df = False

        if self._save_segmInfo_pending:
            self._save_segmInfo_pending = False
            self.save_segmInfo_df_pos()
        
    def save_segmInfo_df_pos(self):
        # If a save is already running, just mark that another save is pending.
        if self._saving_segmInfo_df:
            self._save_segmInfo_pending = True
            return

        self._save_segmInfo_pending = False
        self._saving_segmInfo_df = True

        thread = QThread()
        worker = toCsvWorker()
        worker.setData(self.data)
        worker.moveToThread(thread)

        thread.started.connect(worker.run)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        worker.finished.connect(self.saveSegmInfoDfWorkerFinished)
        thread.finished.connect(thread.deleteLater)

        thread.start()

        self.saveSegmInfoWorkers.append((thread, worker))

    def useSameZ_fromHereBack(self, event):
        how = self.zProjComboBox.currentText()
        posData = self.data[self.pos_i]
        df = posData.segmInfo_df
        z = df.at[(posData.filename, self.frame_i), 'z_slice_used_dataPrep']
        if posData.SizeT > 1:
            for i in range(0, self.frame_i):
                df.at[(posData.filename, i), 'z_slice_used_dataPrep'] = z
                df.at[(posData.filename, i), 'z_slice_used_gui'] = z
                df.at[(posData.filename, i), 'which_z_proj'] = how
                df.at[(posData.filename, i), 'which_z_proj_gui'] = how
            posData.segmInfo_df.to_csv(posData.segmInfo_df_csv_path)
        elif posData.SizeZ > 1:
            for _posData in self.data[:self.pos_i]:
                df = _posData.segmInfo_df
                df.at[(_posData.filename, 0), 'z_slice_used_dataPrep'] = z
                df.at[(_posData.filename, 0), 'z_slice_used_gui'] = z
                df.at[(_posData.filename, 0), 'which_z_proj'] = how
                df.at[(_posData.filename, 0), 'which_z_proj_gui'] = how
            self.save_segmInfo_df_pos()

    def useSameZ_fromHereForw(self, event):
        how = self.zProjComboBox.currentText()
        posData = self.data[self.pos_i]
        df = posData.segmInfo_df
        z = df.at[(posData.filename, self.frame_i), 'z_slice_used_dataPrep']
        if posData.SizeT > 1:
            for i in range(self.frame_i, posData.SizeT):
                df.at[(posData.filename, i), 'z_slice_used_dataPrep'] = z
                df.at[(posData.filename, i), 'z_slice_used_gui'] = z
                df.at[(posData.filename, i), 'which_z_proj'] = how
                df.at[(posData.filename, i), 'which_z_proj_gui'] = how
            posData.segmInfo_df.to_csv(posData.segmInfo_df_csv_path)
        elif posData.SizeZ > 1:
            for _posData in self.data[self.pos_i:]:
                df = _posData.segmInfo_df
                df.at[(_posData.filename, 0), 'z_slice_used_dataPrep'] = z
                df.at[(_posData.filename, 0), 'z_slice_used_gui'] = z
                df.at[(_posData.filename, 0), 'which_z_proj'] = how
                df.at[(_posData.filename, 0), 'which_z_proj_gui'] = how

            self.save_segmInfo_df_pos()

    def interp_z(self, event):
        posData = self.data[self.pos_i]
        df = posData.segmInfo_df
        x0, z0 = 0, df.at[(posData.filename, 0), 'z_slice_used_dataPrep']
        x1 = self.frame_i
        z1 = df.at[(posData.filename, x1), 'z_slice_used_dataPrep']
        f = scipy.interpolate.interp1d([x0, x1], [z0, z1])
        xx = np.arange(0, self.frame_i)
        zz = np.round(f(xx)).astype(int)
        for i in range(self.frame_i):
            df.at[(posData.filename, i), 'z_slice_used_dataPrep'] = zz[i]
            df.at[(posData.filename, i), 'z_slice_used_gui'] = zz[i]
            df.at[(posData.filename, i), 'which_z_proj'] = 'single z-slice'
            df.at[(posData.filename, i), 'which_z_proj_gui'] = 'single z-slice'
        posData.segmInfo_df.to_csv(posData.segmInfo_df_csv_path)
    
    def waitAlignDataWorker(self):
        self.alignDataWorkerLoop = QEventLoop(self)
        self.alignDataWorkerLoop.exec_()
    
    def waitWorker(self, worker):
        worker.loop = QEventLoop(self)
        worker.loop.exec_()
    
    def workerProgress(self, text, loggerLevel='INFO'):
        if self.progressWin is not None:
            self.progressWin.logConsole.append('-'*60)
            self.progressWin.logConsole.append(text)
        self.logger.log(getattr(logging, loggerLevel), text)
    
    def startAlignDataWorker(self, posData, align, user_ch_name, progressText):
        # Disable clicks on image during alignment
        self.img.mousePressEvent = None
        
        if posData.SizeT > 1:
            self.progressWin = dialogs_generic.QDialogWorkerProgress(
                title='Aligning data', 
                parent=self,
                pbarDesc=progressText
            )
            self.progressWin.show(self.app)
            self.progressWin.mainPbar.setMaximum(0)
        
        self._thread = QThread()
        self.alignDataWorkerMutex = QMutex()
        self.alignDataWorkerWaitCond = QWaitCondition()
        
        self.alignDataWorker = data_prep_workers.AlignDataWorker(
            posData, self, self.alignDataWorkerMutex, 
            self.alignDataWorkerWaitCond
        )
        self.alignDataWorker.set_attr(align, user_ch_name)
        self.alignDataWorker.moveToThread(self._thread)
        
        self.alignDataWorker.signals.finished.connect(self._thread.quit)
        self.alignDataWorker.signals.finished.connect(
            self.alignDataWorker.deleteLater
        )
        self._thread.finished.connect(self._thread.deleteLater)

        self.alignDataWorker.signals.finished.connect(
            self.alignDataWorkerFinished
        )
        self.alignDataWorker.signals.progress.connect(self.workerProgress)
        self.alignDataWorker.signals.initProgressBar.connect(
            self.workerInitProgressbar
        )
        self.alignDataWorker.signals.progressBar.connect(
            self.workerUpdateProgressbar
        )
        self.alignDataWorker.signals.critical.connect(
            self.workerCritical
        )

        self.alignDataWorker.sigAskAlignSegmData.connect(
            self.askAlignSegmData
        )
        self.alignDataWorker.sigWarnTifAligned.connect(
            self.warnTifAligned
        )
        
        self._thread.started.connect(self.alignDataWorker.run)
        self._thread.start()
    
    @exception_handler
    def prepData(self, event):
        self.titleLabel.setText(
            'Prepping data... (check progress in the terminal)',
            color='w')

        self.tempFilesToMove = {}
        doZip = False
        for p, posData in enumerate(self.data):
            self.startAction.setDisabled(True)
            nonTifFound = (
                any([npz is not None for npz in posData.npz_paths]) or
                any([npy is not None for npy in posData.npy_paths]) or
                posData.segmFound
            )
            imagesPath = posData.images_path
            zipPath = f'{imagesPath}.zip'
            if nonTifFound and p==0:
                txt = (
                    'Additional <b>NON-tif files detected.</b><br><br>'
                    'The requested experiment folder <b>already contains .npy '
                    'or .npz files</b> '
                    'most likely from previous analysis runs.<br><br>'
                    'To <b>avoid data losses</b> we recommend zipping the '
                    '"Images" folder.<br><br>'
                    'If everything looks fine after prepping the data, '
                    'you can manually '
                    'delete the zip archive.<br><br>'
                    'Do you want to <b>automatically zip now?</b><br><br>'
                    'PS: Zip archive location:<br><br>'
                    f'{zipPath}'
                )
                txt = html_utils.paragraph(txt)
                msg = widgets_message_box.myMessageBox()
                _, yes, no = msg.warning(
                   self, 'NON-Tif data detected!', txt,
                   buttonsTexts=('Cancel', 'Yes', 'No')
                )
                if msg.cancel:
                    self.setEnabledCropActions(True)
                    self.titleLabel.setText('Process aborted', color='w')
                    return
                if yes == msg.clickedButton:
                    doZip = True
            if doZip:
                self.logger.info(f'Zipping Images folder: {zipPath}')
                shutil.make_archive(imagesPath, 'zip', imagesPath)
            success = self.alignData(self.user_ch_name, posData)
            if not success:
                self.titleLabel.setText('Data prep cancelled.', color='r')
                return
            if posData.SizeZ>1:
                posData.segmInfo_df.to_csv(posData.segmInfo_df_csv_path)

        # For loop did not break, proceed with the rest
        self.update_img()
        self.logger.info('Done.')
        self.addROIs()
        self.saveROIcoords(False, self.data[self.pos_i])
        self.saveBkgrROIs(self.data[self.pos_i])
        self.setEnabledCropActions(True)
        txt = (
            'Data successfully prepped. You can now crop the images, '
            'place the background ROIs, or close the program'
        )
        self.titleLabel.setText(txt, color='w')
        msg = widgets_message_box.myMessageBox(wrapText=False)
        txt = html_utils.paragraph(txt)
        msg.information(self, 'Dataprep completed', txt)

    def setStandardRoiShape(self, text):
        posData = self.data[self.pos_i]
        if not hasattr(posData, 'cropROIs'):
            return 
        
        if posData.cropROIs is None:
            return
        if len(posData.cropROIs)>1:
            return
        if text == 'Entire image':
            self.resizeCropRoiToImage(posData.cropROIs[0])
            return
        m = re.findall(r'(\d+)x(\d+)', text)
        w, h = int(m[0][0]), int(m[0][1])
        # xc, yc = int(round(X/2)), int(round(Y/2))
        # yt, xl = int(round(xc-w/2)), int(round(yc-h/2))
        posData.cropROIs[0].setPos([0, 0])
        posData.cropROIs[0].setSize([w, h])

    def addROIs(self):
        Y, X = self.img.image.shape

        max_size = round(int(np.log2(min([Y, X])/16)))
        items = [f'{16*(2**i)}x{16*(2**i)}' for i in range(1, max_size+1)]
        items.append('Entire image')
        self.ROIshapeComboBox.clear()
        self.ROIshapeComboBox.addItems(items)
        self.ROIshapeComboBox.setCurrentText(items[-1])

        for posData in self.data:
            posData.cropROIs = []
            if posData.dataPrep_ROIcoords is None:
                cropROI = self.getDefaultROI()
                self.setROIprops(cropROI, roiNumber=1)
                posData.cropROIs.append(cropROI)
            else:
                df = posData.dataPrep_ROIcoords
                grouped = df.groupby(level=0)
                n = 1
                for roi_id, df_roi in grouped:
                    df_roi = df_roi.loc[roi_id]
                    xl = df_roi.at['x_left', 'value']
                    yt = df_roi.at['y_top', 'value']
                    w = df_roi.at['x_right', 'value'] - xl
                    h = df_roi.at['y_bottom', 'value'] - yt
                    cropROI = pg.ROI(
                        [xl, yt], [w, h],
                        rotatable=False,
                        removable=False,
                        pen=pg.mkPen(color='r'),
                        maxBounds=QRectF(QRect(0,0,X,Y)),
                        scaleSnap=True,
                        translateSnap=True
                    )
                    self.setROIprops(cropROI, roiNumber=n)
                    posData.cropROIs.append(cropROI)
                    n += 1
             
        self.addAndConnectCropROIs()

        try:
            self.ROIshapeComboBox.textActivated.disconnect()
        except Exception as e:
            pass
        # Also when the current shape is chosen again (e.g. "Entire image"
        # after resizing the ROI by hand)
        self.ROIshapeComboBox.textActivated.connect(
            self.setStandardRoiShape
        )

        self.addBkrgRoiActon.setDisabled(False)
        self.addCropRoiActon.setDisabled(False)

        for posData in self.data:
            if not posData.bkgrROIs and not posData.bkgrDataExists:
                bkgrROI = self.getDefaultBkgrROI()
                self.setBkgrROIprops(bkgrROI)
                posData.bkgrROIs.append(bkgrROI)
            else:
                for bkgrROI in posData.bkgrROIs:
                    self.setBkgrROIprops(bkgrROI)
            self.raiseSmallerRois(posData)

        self.addFreeRoiItem()
        self.updateBkgrROIs()

    def getDefaultBkgrROI(self):
        Y, X = self.img.image.shape
        xRange, yRange = self.ax1.viewRange()
        xl, yt = abs(xRange[0]), abs(yRange[0])
        w, h = int(X/8), int(Y/8)
        bkgrROI = pg.ROI(
            [xl, yt], [w, h],
            rotatable=False,
            removable=False,
            pen=pg.mkPen(color=(255,255,255)),
            maxBounds=QRectF(QRect(0,0,X,Y)),
            scaleSnap=True,
            translateSnap=True
        )
        return bkgrROI

    def setBkgrROIprops(self, bkgrROI):
        bkgrROI.handleSize = 7
        # On the pixel grid (the default one is placed at the view's corner):
        # with snapping, a handle of a ROI at a fractional position never
        # reaches the image border (`movePointInsideBounds`)
        bkgrROI.setPos([round(c) for c in bkgrROI.pos()])

        xl, yt = [int(round(c)) for c in bkgrROI.pos()]
        bkgrROI.label = pg.TextItem('Bkgr. ROI', color=(255,255,255))
        bkgrROI.label.setFont(self.roiLabelFont)
        # hLabel = bkgrROI.label.rect().bottom()
        bkgrROI.label.setPos(xl, yt)

        ## handles scaling horizontally around center
        bkgrROI.addScaleHandle([1, 0.5], [0, 0.5])
        bkgrROI.addScaleHandle([0, 0.5], [1, 0.5])

        ## handles scaling vertically from opposite edge
        bkgrROI.addScaleHandle([0.5, 0], [0.5, 1])
        bkgrROI.addScaleHandle([0.5, 1], [0.5, 0])

        ## handles scaling both vertically and horizontally
        bkgrROI.addScaleHandle([1, 1], [0, 0])
        bkgrROI.addScaleHandle([0, 0], [1, 1])
        bkgrROI.addScaleHandle([1, 0], [0, 1])
        bkgrROI.addScaleHandle([0, 1], [1, 0])
        bkgrROI.movePoint = partial(movePointInsideBounds, bkgrROI)

        # bkgrROI.sigRegionChanged.connect(self.bkgrROIMoving)
        # bkgrROI.sigRegionChangeFinished.connect(self.bkgrROImovingFinished)

    def addCropROI(self):
        # The free-hand tool would make the new ROI ignore the mouse
        self.freeRoiAction.setChecked(False)
        cropROI = self.getDefaultROI(shrinkFactor=0.5)
        posData = self.data[self.pos_i]
        self.setROIprops(cropROI, roiNumber=len(posData.cropROIs)+1)
        posData.cropROIs.append(cropROI)
        self.addAndConnectROI(cropROI)
        self.raiseSmallerRois(posData)

    def addDefaultBkgrROI(self, checked=False):
        # The free-hand tool would make the new ROI ignore the mouse
        self.freeRoiAction.setChecked(False)
        bkgrROI = self.getDefaultBkgrROI()
        self.setBkgrROIprops(bkgrROI)
        self.ax1.addItem(bkgrROI)
        self.ax1.addItem(bkgrROI.label)
        posData = self.data[self.pos_i]
        posData.bkgrROIs.append(bkgrROI)
        self.raiseSmallerRois(posData)
        self.saveBkgrROIs(posData)

        bkgrROI.sigRegionChanged.connect(self.bkgrROIMoving)
        bkgrROI.sigRegionChangeFinished.connect(self.bkgrROImovingFinished)

    def bkgrROIMoving(self, roi):
        roi.setPen(color=(255,255,0))
        roi.label.setColor((255,255,0))
        # roi.label.setText(txt, color=(255,255,0), size=self.roiLabelSize)
        xl, yt = [int(round(c)) for c in roi.pos()]
        # hLabel = roi.label.rect().bottom()
        roi.label.setPos(xl, yt)

    def bkgrROImovingFinished(self, roi):
        txt = roi.label.toPlainText()
        roi.setPen(color=(255,255,255))
        roi.label.setColor((255,255,255))
        # roi.label.setText(txt, color=(150,150,150), size=self.roiLabelSize)
        posData = self.data[self.pos_i]
        idx = posData.bkgrROIs.index(roi)
        posData.bkgrROIs[idx] = roi
        self.saveBkgrROIs(posData)
        self.raiseSmallerRois(posData)

    def ROImovingFinished(self, roi):
        txt = roi.label.toPlainText()
        roi.setPen(color='r')
        roi.label.setColor('r')
        # roi.label.setText(txt, color='r', size=self.roiLabelSize)
        posData = self.data[self.pos_i]
        self.saveROIcoords(False, posData)
        self.raiseSmallerRois(posData)

    def raiseSmallerRois(self, posData):
        # A ROI inside another one stays reachable: drags and menus go to the
        # topmost ROI (among equal z values, Qt puts the last added on top)
        rois = getattr(posData, 'cropROIs', []) + posData.bkgrROIs
        rois = sorted(
            rois, key=lambda roi: roi.size()[0]*roi.size()[1], reverse=True
        )
        # 10 is the z value of pyqtgraph ROIs
        for z, roi in enumerate(rois, start=10):
            roi.setZValue(z)

    def updateCurrentRoiShape(self, roi):
        roi.setPen(color=(255,255,0))
        roi.label.setColor((255,255,0))
        # roi.label.setText('ROI', color=(255,255,0), size=self.roiLabelSize)
        xl, yt = [int(round(c)) for c in roi.pos()]
        # hLabel = roi.label.rect().bottom()
        roi.label.setPos(xl, yt)
        w, h = [int(round(c)) for c in roi.size()]
        self.ROIshapeLabel.setText(f'   Current ROI shape: {w} x {h}')
    
    def alignDataWorkerFinished(self, result):
        if self.progressWin is not None:
            self.progressWin.workerFinished = True
            self.progressWin.close()
            self.progressWin = None
        self.alignDataWorkerLoop.exit()
        self.img.mousePressEvent = self.gui_mousePressEventImg
    
    def saveBkgrDataWorkerFinished(self, result):
        if self.progressWin is not None:
            self.progressWin.workerFinished = True
            self.progressWin.close()
            self.progressWin = None
        self.saveBkgrDataWorker.loop.exit()
        self.img.mousePressEvent = self.gui_mousePressEventImg
    
    def cropWorkerFinished(self, result):
        if self.progressWin is not None:
            self.progressWin.workerFinished = True
            self.progressWin.close()
            self.progressWin = None
        self.cropWorker.loop.exit()
        self.img.mousePressEvent = self.gui_mousePressEventImg
    
    def workerInitProgressbar(self, totalIter):
        self.progressWin.mainPbar.setValue(0)
        if totalIter == 1:
            totalIter = 0
        self.progressWin.mainPbar.setMaximum(totalIter)
    
    def workerUpdateProgressbar(self, step):
        self.progressWin.mainPbar.update(step)
    
    @exception_handler
    def workerCritical(self, error):
        if self.progressWin is not None:
            self.progressWin.workerFinished = True
            self.progressWin.close()
        raise error
    
    def warnZeroPaddingAlignment(self):
        txt = html_utils.paragraph("""
            To align the frames, Cell-ACDC needs to <b>shift the images</b> 
            according to the shifts computed by the alignment algorithm.<br><br>
            This result in <b>padding</b> of the shifted rows and columns with 
            <b>0-valued pixels</b>.<br><br>
            For this reason, we <b>recommend cropping</b> 
            after aligning (you can do it in this GUI after the alignment 
            is completed).<br><br>
            If you choose to not crop, these 0-valued pixels will be automatically 
            excluded from the automatic background estimation.
        """)
        msg = widgets_message_box.myMessageBox(showCentered=False, wrapText=False)
        msg.information(
            self, 'Padding alignment shifts', txt, 
            buttonsTexts=('Cancel', 'Ok')
        )
        if msg.cancel:
            return False
        return True
    
    def alignData(self, user_ch_name, posData):
        align = False
        progressText = 'Aligning data...'
        if posData.SizeT > 1:
            msg = widgets_message_box.myMessageBox(showCentered=False)
            if posData.loaded_shifts is not None:
                txt = html_utils.paragraph(f"""
                    This Position was <b>already aligned</b>.<br><br>
                    Do you want to <b>repeat the alignment?</b><br>
                """)
            elif user_ch_name:
                txt = html_utils.paragraph(f"""
                    Do you want to <b>align data</b> based on 
                    <code>{user_ch_name}</code> channel?<br><br>
                    NOTE: Alignment will improve tracking performance, but 
                    sometimes it can fail completely.<br>
                    If it fails, you can choose to not save the aligned data 
                    and keep the raw data.
                """)
            else:
                txt = html_utils.paragraph(f"""
                    Do you want to <b>align</b> the frames over time?<br><br>
                    NOTE: If you don't know what to choose, we <b>reccommend</b> 
                    aligning.
                """)
            _, yesButton, noButton = msg.question(
                self, 'Align frames?', txt,
                buttonsTexts=('Cancel', 'Yes', 'No')
            )
            if msg.cancel:
                return False
            elif msg.clickedButton == noButton:
                align = False
                # Create 0, 0 shifts to perform 0 alignment
                posData.loaded_shifts = np.zeros((self.num_frames,2), int)
                progressText = 'Skipping alignment...'
            else:
                if posData.loaded_shifts is not None:
                    # Discard current shifts since we want to repeat it
                    posData.loaded_shifts = None
                align = True
        elif posData.SizeT == 1:
            align = False
            # Create 0, 0 shifts to perform 0 alignment
            posData.loaded_shifts = np.zeros((self.num_frames,2), int)
        
        if align:
            proceed = self.warnZeroPaddingAlignment()
            if not proceed:
                return False

        self.align = align

        if align:
            self.logger.info(progressText)
            self.titleLabel.setText(progressText, color='w')

        self.startAlignDataWorker(posData, align, user_ch_name, progressText)
        self.waitAlignDataWorker()
        
        return not self.alignDataWorker.doAbort

    def askAlignSegmData(self):
        msg = widgets_message_box.myMessageBox()
        txt = html_utils.paragraph(
            'Cell-ACDC found an existing segmentation mask.<br><br>'
            'Do you need to <b>align that</b> too?<b>'
        )
        _, noButton = msg.question(
            self, 'Align segmentation data?', txt,
            buttonsTexts=('Yes', 'No')
        )
        self.alignDataWorker.doNotAlignSegmData = msg.clickedButton == noButton
        self.alignDataWorker.restart()

    def detectTifAlignment(self, tif_data, posData):
        numFramesWith0s = 0
        if posData.SizeT == 1:
            tif_data = [tif_data]
        for img in tif_data:
            if posData.SizeZ > 1:
                firtsCol = img[:, :, 0]
                lastCol = img[:, : -1]
                firstRow = img[:, 0]
                lastRow = img[:, -1]
            else:
                firtsCol = img[:, 0]
                lastCol = img[: -1]
                firstRow = img[0]
                lastRow = img[-1]
            someZeros = (
                not np.any(firstRow) or not np.any(firtsCol)
                or not np.any(lastRow) or not np.any(lastCol)
            )
            if someZeros:
                numFramesWith0s += 1
        return numFramesWith0s

    def warnTifAligned(self, numFramesWith0s, tifPath, posData):
        if numFramesWith0s>0 and posData.loaded_shifts is not None:
            msg = widgets_message_box.myMessageBox()
            txt = html_utils.paragraph("""
                Cell-ACDC detected that the .tif file contains <b>LREADY 
                aligned data</b>.<br><br>
                Using the found "align_shifts.npy" file to align would result 
                in misalignemnt of the data.<br><br>
                Therefore, the alignment routine will re-calculate the shifts 
                and it will NOT use the saved shifts.<br><br>
                Do you want to continue?
            """)
            msg.warning(
               self, 'Tif data ALREADY aligned!', txt,
               buttonsTexts=('Cancel', 'Yes')
            )
            if msg.cancel:
                self.alignDataWorker.doAbort = True
        self.alignDataWorker.restart()

    def getTempfilePath(self, path):
        temp_dirpath = tempfile.mkdtemp()
        filename = os.path.basename(path)
        tempFilePath = os.path.join(temp_dirpath, filename)
        return tempFilePath

    def moveTempFile(self, source, dst):
        self.logger.info(f'Moving temp file: {source}')
        tempDir = os.path.dirname(source)
        shutil.move(source, dst)
        shutil.rmtree(tempDir)

    def storeTempFileMove(self, source, dst):
        self.tempFilesToMove[source] = dst

    def populateOpenRecent(self):
        # Step 0. Remove the old options from the menu
        self.openRecentMenu.clear()
        # Step 1. Read recent Paths
        recentPaths, dates = filesystem.get_recent_paths()
        actions = []
        for path in recentPaths[:20]:
            path_text = acdc_path.unexpanduser(path)
            action = QAction(path_text, self)
            action.triggered.connect(partial(self.openRecentFile, path))
            actions.append(action)
        # Step 3. Add the actions to the menu
        self.openRecentMenu.addActions(actions)
        
        # Step 4. Create the "More/Search..." dialog and action
        self.openRecentMoreDialog = dialogs_generic.SearchableListboxDialog(
            recentPaths,
            title='Recent paths', 
            searchLineEditText='Search recent paths  (double-click to open)...',
            parent=self,
            dates=dates,
        )
        self.openRecentMoreAction = QAction('More/Search...', self)
        self.openRecentMoreAction.triggered.connect(
            self.showOpenRecentMoreWidget
        )
        self.openRecentMoreDialog.sigOk.connect(self.openRecentFile)
        self.openRecentMenu.addSeparator()
        self.openRecentMenu.addAction(self.openRecentMoreAction)
        
    def showOpenRecentMoreWidget(self):
        self.openRecentMoreDialog.show()
        screenGeometry = self.screen().geometry()
        screenWidth = screenGeometry.width()
        screenHeight = screenGeometry.height()
        windowWidth = round(screenWidth/3)
        windowHeight = round(screenHeight/2)
        self.openRecentMoreDialog.resize(windowWidth, windowHeight)
        
        mainWinPos = self.pos()
        mainWinCenterX = mainWinPos.x() + self.width()/2
        mainWinCenterY = mainWinPos.y() + self.height()/2
        self.openRecentMoreDialog.move(
            int(mainWinCenterX - windowWidth/2), 
            int(mainWinCenterY - windowHeight/2)
            )
        
        self.openRecentMoreDialog.raise_()
        self.openRecentMoreDialog.activateWindow()

    @exception_handler
    def loadFiles(self, exp_path, user_ch_file_paths, user_ch_name):
        self.titleLabel.setText(
            'Loading data (check progress in the terminal)...', 
            color='w'
        )
        version = self._acdc_version
        self.setWindowTitle(f'Cell-ACDC v{version} - Data Prep. - "{exp_path}"')

        self.num_pos = len(user_ch_file_paths)

        proceed = self.init_data(user_ch_file_paths, user_ch_name)

        if not proceed:
            self.openFolderAction.setEnabled(True)
            return False

        self.initNavigateWidgets()

        # Connect events at the end of loading data process
        self.gui_connectGraphicsEvents()
        
        exp_path = self.data[self.pos_i].exp_path
        pos_foldernames = filesystem.get_pos_foldernames(exp_path)
        if len(pos_foldernames) == 1:
            # There is only one position --> disable switch pos action
            self.loadPosAction.setDisabled(True)
        else:
            self.loadPosAction.setDisabled(False)

        if self.titleText is None:
            self.titleLabel.setText(
                'Data successfully loaded.<br>'
                'Press "START" button (top-left) to start prepping your data.',
                color='w')
        else:
            self.titleLabel.setText(
                self.titleText,
                color='w')

        self.openFolderAction.setEnabled(True)
        self.startAction.setEnabled(True)
        self.showInExplorerAction.setEnabled(True)
        self.setImageNameText()
        self.updateFreeRoiButton()
        
        self.img.preComputedMinMaxValues(self.data)
        
        self.update_img()
        self.setFontSizeROIlabels()

        self.stopAutomaticLoadingPos()
        return True

    def initNavigateWidgets(self):
        posData = self.data[self.pos_i]

        self.bottomContainer.setVisible(True)
        
        self.z_label.setVisible(posData.SizeZ > 1)
        self.zSliceScrollBar.setVisible(posData.SizeZ > 1)
        self.zSliceSpinbox.setVisible(posData.SizeZ > 1)
        self.SizeZlabel.setVisible(posData.SizeZ > 1)
        self.zProjComboBox.setVisible(posData.SizeZ > 1)
        self.zProjLockViewButton.setVisible(posData.SizeZ > 1)
        self.SizeZlabel.setText(f'/{posData.SizeZ}')

        self.navigateScrollbar.setMinimum(1)
        self.navSpinBox.setMinimum(1)
        self.navigateSB_label.setDisabled(False)
        self.navSizeLabel.setDisabled(False)
        self.navigateScrollbar.setDisabled(False)
        self.navSpinBox.setDisabled(False)
        if posData.SizeT > 1:
            self.navigateSB_label.setText('Frame ')
            self.navSizeLabel.setText(f'/{posData.SizeT}')
            self.navigateScrollbar.setMaximum(posData.SizeT)
            self.navSpinBox.setMaximum(posData.SizeT)
        elif self.num_pos > 1:
            self.navigateSB_label.setText('Position ')
            self.navSizeLabel.setText(f'/{len(self.data)}')
            self.navigateScrollbar.setMaximum(self.num_pos)
            self.navSpinBox.setMaximum(self.num_pos)
        else:
            self.navigateSB_label.setDisabled(True)
            self.navSizeLabel.setDisabled(True)
            self.navigateScrollbar.setDisabled(True)
            self.navSpinBox.setDisabled(True)

        self.navigateScrollbar.setValue(1)
        self.navSpinBox.setValue(1)
        self.navSpinBox.valueChanged.connect(
            self.navigateScrollbarValueChanged
        )   
        self.navigateScrollbar.valueChanged.connect(
            self.navigateScrollbarValueChanged
        )   
        
        qutils.tryDisconnectSignal(self.zSliceScrollBar, 'valueChanged')
        qutils.tryDisconnectSignal(self.zProjComboBox, 'currentTextChanged')
        qutils.tryDisconnectSignal(self.zProjLockViewButton, 'sigToggled')

        if posData.SizeZ > 1:
            self.zSliceSpinbox.setValue(1)
            self.zSliceSpinbox.setMinimum(1)
            self.zSliceScrollBar.valueChanged.connect(self.update_z_slice)
            self.zProjComboBox.currentTextChanged.connect(self.updateZproj)
            self.zProjLockViewButton.sigToggled.connect(
                self.zProjLockViewToggled
            )
            self.zSliceScrollBar.setMaximum(posData.SizeZ-1)
            self.zSliceSpinbox.setMaximum(posData.SizeZ)
            if posData.SizeT > 1:
                self.interpAction.setDisabled(False)
            self.ZbackAction.setDisabled(False)
            self.ZforwAction.setDisabled(False)
            df = posData.segmInfo_df
            idx = (posData.filename, self.frame_i)
            how = posData.segmInfo_df.at[idx, 'which_z_proj']
            self.zProjComboBox.setCurrentText(how)        

        if 'showFrameIndex_dataPrep' in self.df_settings.index:
            checked = (
                self.df_settings.at['showFrameIndex_dataPrep', 'value']
                == 'Yes'
            )
            if checked:
                self.showFrameIndexAction.setChecked(True)
        
        if 'showZsliceIndex_dataPrep' in self.df_settings.index:
            checked = (
                self.df_settings.at['showZsliceIndex_dataPrep', 'value'] 
                == 'Yes'
            )
            if checked:
                self.showZsliceIndexAction.setChecked(True) 

    def setImageNameText(self):
        self.statusbar.clearMessage()
        posData = self.data[self.pos_i]
        txt = (
            f'{posData.pos_foldername} || '
            f'Basename: {posData.basename} || '
            f'Loaded channel: {posData.filename_ext}'
        )
        self.statusbar.showMessage(txt)

    def initLoading(self):
        self.freeRoiAction.setChecked(False)
        self.progressWin = None
        self.isDataLoaded = False
        # Remove all items from a previous session if open is pressed again
        self.removeAllItems()
        self.gui_addPlotItems()

        self.setCenterAlignmentTitle()
        self.openFolderAction.setEnabled(False)
        self.setEnabledCropActions(False)
        
        self.freeRoiItem = None
        self.freeRoiMask = None
        self.isFreeRoiHighlighted = False
        self.freeRoiButton.setStyleSheet('')
        
        self.saveSegmInfoWorkers = []

    def showAbout(self):
        self.aboutWin = about.QDialogAbout(parent=self)
        self.aboutWin.show()
    
    def showHowToDataPrep(self):
        filesystem.browse_url(urls.dataprep_docs)
    
    def openRecentFile(self, path):
        self.logger.info(f'Opening recent folder: {path}')
        self.openFolder(exp_path=path)

    def openFolder(self, checked=False, exp_path=None):
        self.initLoading()

        if exp_path is None:
            self.mostRecentPath = filesystem.getMostRecentPath()
            exp_path = QFileDialog.getExistingDirectory(
                self, 'Select experiment folder containing Position_n folders '
                      'or specific Position_n folder', self.mostRecentPath)

        filesystem.addToRecentPaths(exp_path)

        if exp_path == '':
            self.openFolderAction.setEnabled(True)
            self.titleLabel.setText(
                'File --> Open or Open recent to start the process',
                color='w')
            return

        folder_type = filesystem.determine_folder_type(exp_path)
        is_pos_folder, is_images_folder, exp_path = folder_type

        self.titleLabel.setText('Loading data...', color='w')
        self.setWindowTitle(
            f'Cell-ACDC v{self._acdc_version} - Data Prep - "{exp_path}"'
        )
        self.setCenterAlignmentTitle()

        ch_name_selector = prompts.select_channel_name(
            which_channel='segm', allow_abort=False
        )

        if not is_pos_folder and not is_images_folder:
            select_folder = load.select_exp_folder()
            values = select_folder.get_values_dataprep(exp_path)
            if not values:
                txt = (
                    'The selected folder:\n\n '
                    f'{exp_path}\n\n'
                    'is not a valid folder. '
                    'Select a folder that contains the Position_n folders'
                )
                msg = QMessageBox()
                msg.critical(
                    self, 'Incompatible folder', txt, msg.Ok
                )
                self.titleLabel.setText(
                    'File --> Open or Open recent to start the process',
                    color='w')
                self.openFolderAction.setEnabled(True)
                return

            select_folder.QtPrompt(self, values, allow_cancel=False)
            if select_folder.cancel:
                self.titleLabel.setText(
                    'File --> Open or Open recent to start the process',
                    color='w')
                self.openFolderAction.setEnabled(True)
                return

            images_paths = []
            for pos in select_folder.selected_pos:
                images_paths.append(os.path.join(exp_path, pos, 'Images'))

            if select_folder.cancel:
                self.titleLabel.setText(
                    'File --> Open or Open recent to start the process',
                    color='w')
                self.openFolderAction.setEnabled(True)
                return

        elif is_pos_folder:
            pos_foldername = os.path.basename(exp_path)
            exp_path = os.path.dirname(exp_path)
            images_paths = [os.path.join(exp_path, pos_foldername, 'Images')]

        elif is_images_folder:
            images_paths = [exp_path]

        self.images_paths = images_paths

        # Get info from first position selected
        images_path = self.images_paths[0]
        filenames = filesystem.listdir(images_path)
        if ch_name_selector.is_first_call:
            ch_names, warn = (
                ch_name_selector.get_available_channels(filenames, images_path)
            )
            ch_names = ch_name_selector.askChannelName(
                filenames, images_path, warn, ch_names
            )
            if ch_name_selector.was_aborted:
                self.titleLabel.setText(
                    'File --> Open or Open recent to start the process',
                    color='w')
                self.openFolderAction.setEnabled(True)
                return
            
            if not ch_names:
                self.criticalNoTifFound(images_path)
            elif len(ch_names) > 1:
                ch_name_selector.QtPrompt(self, ch_names)
            else:
                ch_name_selector.channel_name = ch_names[0]
            ch_name_selector.setUserChannelName()
            if ch_name_selector.was_aborted:
                self.titleLabel.setText(
                    'File --> Open or Open recent to start the process',
                    color='w')
                self.openFolderAction.setEnabled(True)
                return
            user_ch_name = ch_name_selector.user_ch_name

        user_ch_file_paths = load.get_user_ch_paths(
            self.images_paths, user_ch_name
        )
        self.AutoPilotProfile.storeSelectedChannel(user_ch_name)

        self.loadFiles(exp_path, user_ch_file_paths, user_ch_name)
        self.setCenterAlignmentTitle()

        self.isDataLoaded = True

    def setFontSizeROIlabels(self):
        Y, X = self.img.image.shape
        factor = 50
        self.pt = int(X/factor)
        self.roiLabelSize = '11px'
        self.roiLabelFont = QFont()
        self.roiLabelFont.setPixelSize(13)

    def criticalNoTifFound(self, images_path):
        err_title = f'No .tif files found in folder.'
        err_msg = (
            f'The folder "{images_path}" does not contain .tif files.\n\n'
            'Only .tif files can be loaded with "Open Folder" button.\n\n'
            'Try with "File --> Open image/video file..." and directly select '
            'the file you want to load.'
        )
        msg = QMessageBox()
        msg.critical(self, err_title, err_msg, msg.Ok)
        return

    def setCenterAlignmentTitle(self):
        pass
        # self.titleLabel.item.setTextWidth(self.img.width())
        # fmt = QTextBlockFormat()
        # fmt.setAlignment(Qt.AlignHCenter)
        # cursor = self.titleLabel.item.textCursor()
        # cursor.select(QTextCursor.SelectionType.Document)
        # cursor.mergeBlockFormat(fmt)
        # cursor.clearSelection()
        # self.titleLabel.item.setTextCursor(cursor)

    def askSaveAlignedData(self):
        msg = widgets_message_box.myMessageBox(wrapText=False)
        txt = html_utils.paragraph("""
            Cell-ACDC detected <b>aligned data that was not saved</b>.<br><br> 
            Do you want to save the aligned data?
        """)
        buttonsTexts = (
            'Cancel', 'No, close data-prep', 'Yes, save aligned data'
        )
        _, noButton, yesAlignButton = msg.question(
            self, 'Save cropped data?', txt, buttonsTexts=buttonsTexts
        )
        return msg.clickedButton == yesAlignButton, msg.cancel
    
    def startMoveTempFilesWorker(self):
        self.progressWin = dialogs_generic.QDialogWorkerProgress(
            title='Saving aligned data', 
            parent=self,
            pbarDesc='Saving aligned data'
        )
        self.progressWin.show(self.app)
        self.progressWin.mainPbar.setMaximum(len(self.tempFilesToMove))
        
        self.saveAlignedThread = QThread()
        self.saveAlignedWorker = data_prep_workers.MoveTempFilesWorker(
            self.tempFilesToMove
        )
        
        self.saveAlignedWorker.moveToThread(self.saveAlignedThread)
        self.saveAlignedWorker.signals.finished.connect(
            self.saveAlignedThread.quit
        )
        self.saveAlignedWorker.signals.finished.connect(
            self.saveAlignedWorker.deleteLater
        )
        self.saveAlignedThread.finished.connect(
            self.saveAlignedThread.deleteLater
        )
        
        self.saveAlignedWorker.signals.finished.connect(
            self.saveAlignedWorkerFinished
        )
        self.saveAlignedWorker.signals.progress.connect(self.workerProgress)
        self.saveAlignedWorker.signals.initProgressBar.connect(
            self.workerInitProgressbar
        )
        self.saveAlignedWorker.signals.progressBar.connect(
            self.workerUpdateProgressbar
        )
        self.saveAlignedWorker.signals.critical.connect(
            self.workerCritical
        )
        
        self.saveAlignedThread.started.connect(self.saveAlignedWorker.run)
        self.saveAlignedThread.start()

    def saveAlignedWorkerFinished(self):
        if self.progressWin is not None:
            self.progressWin.workerFinished = True
            self.progressWin.close()
            self.progressWin = None
        self.saveAlignedWorkerLoop.exit()
        self.tempFilesToMove = {}
    
    def waitMoveTempFilesWorker(self):
        self.saveAlignedWorkerLoop = QEventLoop(self)
        self.saveAlignedWorkerLoop.exec_()
    
    def removeAlignShiftsFile(self):
        for posData in self.data:
            posData = self.data[self.pos_i]
            if posData.align_shifts_path is None:
                continue
            
            if not os.path.exists(posData.align_shifts_path):
                continue
            
            self.logger.info(
                f'Removing align shifts file: {posData.align_shifts_path}'
            )
            try:
                os.remove(posData.align_shifts_path)
            except Exception as e:
                pass
            
    def handleAlignedDataOnClosing(self):
        if not hasattr(self, 'tempFilesToMove'):
            return True
        
        if not self.tempFilesToMove:
            return True
        
        saveAligned, cancel = self.askSaveAlignedData()
        if cancel:
            return False
        
        if not saveAligned:
            self.removeAlignShiftsFile()
            return True
        
        cancel = self.warnSaveAlignedNotReversible()
        if cancel:
            return True
    
        self.startMoveTempFilesWorker()
        self.waitMoveTempFilesWorker()
        return True
    
    def warnSaveAlignedNotReversible(self):
        msg = widgets_message_box.myMessageBox(wrapText=False)
        txt = html_utils.paragraph("""
            WARNING: Saving the aligned data <b>cannot be undone!</b>.<br><br> 
            Do you want to continue with saving the aligned data?
        """)
        _, yesButton = msg.warning(
            self, 'Save aligned data?', txt, 
            buttonsTexts=('Cancel', 'Yes, save aligned data')
        )
        return msg.cancel
    
    def askCropAndSave(self):
        if not self.saveAction.isEnabled():
            return True
        
        isCropped = False
        for p, posData in enumerate(self.data):
            data = posData.img_data            
            allCropsData = []
            for cropROI in posData.cropROIs:
                croppedData, SizeZ = self.crop(data, posData, cropROI)
                allCropsData.append(croppedData)

            isCropped = any(
                [cropped.shape != data.shape for cropped in allCropsData]
            )
            if isCropped:
                break
        
        if not isCropped:
            return True
        
        msg = widgets_message_box.myMessageBox(wrapText=False)
        txt = html_utils.paragraph("""
            You seem to have cropping information that you did not save.<br><br> 
            Do you want to save cropped data?
        """)
        buttonsTexts = (
            'Cancel', 'No, close data-prep', 'Yes, save cropped data'
        )
        _, noButton, yesButton = msg.question(
            self, 'Save cropped data?', txt, buttonsTexts=buttonsTexts
        )
        if msg.cancel:
            return False
        
        if msg.clickedButton == yesButton:
            self.cropAndSave()
        
        return True
    
    def closeEvent(self, event):
        self.saveWindowGeometry()
        
        proceed = self.handleAlignedDataOnClosing()
        if not proceed:
            event.ignore()
            return
        
        proceed = self.askCropAndSave()
        if not proceed:
            event.ignore()
            return

        if self.buttonToRestore is not None:
            button, color, text = self.buttonToRestore
            button.setText(text)
            button.setStyleSheet(
                f'QPushButton {{background-color: {color};}}')
            self.mainWin.setWindowState(Qt.WindowNoState)
            self.mainWin.setWindowState(Qt.WindowActive)
            self.mainWin.raise_()
            # Discard close and simply hide window
            event.ignore()
            self.hide()

        self.logger.info('Closing data prep module logger...')
        handlers = self.logger.handlers[:]
        for handler in handlers:
            handler.close()
            self.logger.removeHandler(handler)

        if self.loop is not None:
            self.loop.exit()
        
        self.sigClose.emit(self)
        gc.collect()

    def saveWindowGeometry(self):
        settings = QSettings('schmollerlab', 'acdc_dataPrep')
        settings.setValue("geometry", self.saveGeometry())

    def readSettings(self):
        settings = QSettings('schmollerlab', 'acdc_dataPrep')
        if settings.value('geometry') is not None:
            self.restoreGeometry(settings.value("geometry"))

    def show(self):
        QMainWindow.show(self)
        self.readSettings()
        self.graphLayout.setFocus()

    def loadLastSessionSettings(self):
        self.settings_csv_path = settings_csv_path
        if os.path.exists(settings_csv_path):
            self.df_settings = pd.read_csv(
                settings_csv_path, index_col='setting'
            )

def launchDataPrepSelectZPlane(
        exp_path, 
        user_ch_file_paths, 
        user_ch_name, 
        mainWin=None, 
        parent=None,
        version: str | None=None,
        logger_func=print
    ):
    win = dataPrepWin(
        mainWin=mainWin, version=version
    )
    win.show()

    logger_func(
        'WARNING: The image data in is 3D but '
        '_segmInfo.csv file not found. Launching the data prep module...'
    )

    msg = widgets_message_box.myMessageBox()
    txt = html_utils.paragraph(f"""
        You loaded 3D z-stacks, but (in some or all Positions) 
        you <b>never selected which
        z-slice or projection method to use for segmentation</b>
        (this is required for 2D segmentation of 3D data).<br><br>
        I opened a window where you can visualize
        your z-stacks and <b>select an appropriate z-slice
        or projection for each Position or frame</b>.
    """)
    msg.warning(
        parent, '3D z-stacks info missing', txt, 
        buttonsTexts=('Cancel', 'Ok')
    )
    if msg.cancel:
        return True
    
    win.titleText = (
        """
        Select z-slice (or projection) for each frame/position.<br>
        Then, if you want to segment the entire field of view,
        close the window.<br>
        Otherwise, if you need to select a ROI,
        press the "Start" button, draw the ROI<br>
        and confirm with the green tick button.
        """
    )

    win.initLoading()
    win.loadFiles(
        exp_path, user_ch_file_paths, user_ch_name
    )

    loop = QEventLoop(parent)
    win.loop = loop
    loop.exec_()

    return False

def launchDataPrepSelectROI(
        exp_path, 
        user_ch_file_paths, 
        user_ch_name, 
        SizeZ,
        mainWin=None, 
        parent=None,
        version: str | None=None,
        logger_func=print
    ):
    win = dataPrepWin(
        mainWin=mainWin, version=version
    )
    win.show()
    
    win.titleText = (
        """
        If you need to crop press the green tick button,<br>
        otherwise you can close the window.
        """
    )

    win.initLoading()
    loaded = win.loadFiles(
        exp_path, user_ch_file_paths, user_ch_name
    )
    # Not loaded (e.g. metadata dialog cancelled): nothing to prep
    if loaded and SizeZ == 1:
        win.prepData(None)

    loop = QEventLoop(parent)
    win.loop = loop
    loop.exec_()