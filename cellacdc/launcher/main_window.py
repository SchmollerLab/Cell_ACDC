"""The launcher window mainWin: the module buttons (data structure, data
prep, segmentation and tracking, GUI, measurements viewer, spotMAX), the
Utilities and Help menus that start the batch utilities and guides, the
settings and user profile actions, and the self-update helpers.
"""
import os
import sys
import traceback
import re
import logging

import pandas as pd

from functools import partial

import gc
import html

from qtpy import QtCore, QtWidgets
from qtpy.QtWidgets import (
    QMainWindow, QVBoxLayout, QPushButton, QLabel, QAction,
    QMenu, QHBoxLayout, QFileDialog, QGroupBox, QCheckBox, QSplashScreen
)
from qtpy.QtCore import (
    Qt, QProcess, Signal, Slot, QTimer, QSize,
    QSettings, QUrl, QCoreApplication
)
from qtpy.QtGui import (
    QFontDatabase, QIcon, QDesktopServices, QFont, QColor, 
    QPalette, QGuiApplication, QPixmap
)
import qtpy.compat

from cellacdc.data_prep import main_window as dataPrep
from cellacdc.segmentation_module import main_window as segm
from cellacdc.gui.main_window import window as gui_window
from cellacdc.data_structure import data_struct as dataStruct
from cellacdc import load, help, cite_url, html_utils
from cellacdc.myutils import app_info, filesystem, misc
from cellacdc.shared.dialogs import (
    file_selection as dialogs_file_selection,
    generic as dialogs_generic,
)
from cellacdc.shared.widgets import (
    message_box as widgets_message_box,
    push_buttons as widgets_push_buttons,
)
from . import dialogs as launcher_dialogs
from cellacdc.data_structure import data_restruct as dataReStruct
from cellacdc.help import about
from cellacdc.utils import concat as utilsConcat
from cellacdc.utils import convert as utilsConvert
from cellacdc.utils import rename as utilsRename
from cellacdc.utils import align as utilsAlign
from cellacdc.utils import compute as utilsCompute
from cellacdc.utils import repeat as utilsRepeat
from cellacdc.utils import toImageJroi as utilsToImageJroi
from cellacdc.utils.resize import util as utilsResizePositionsUtil
from cellacdc.utils import fromImageJroiToSegm as utilsFromImageJroi
from cellacdc.utils import toObjCoords as utilsToObjCoords
from cellacdc.utils import acdcToSymDiv as utilsSymDiv
from cellacdc.utils import trackSubCellObjects as utilsTrackSubCell
from cellacdc.utils import createConnected3Dsegm as utilsConnected3Dsegm
from cellacdc.utils import countObjects as utilsCountObjectsInSegm
from cellacdc.utils import fucciPreprocess as utilsFucciPreprocess
from cellacdc.utils import customPreprocess as utilsCustomPreprocess
from cellacdc.utils import combineChannels as utilsCombineChannels
from cellacdc.utils import filterObjFromCoordsTable as utilsFilterObjsFromTable
from cellacdc.utils import stack2Dinto3Dsegm as utilsStack2Dto3D
from cellacdc.utils import computeMultiChannel as utilsComputeMultiCh
from cellacdc.utils import applyTrackFromTable as utilsApplyTrackFromTab
from cellacdc.utils import applyTrackFromTrackMateXML as utilsApplyTrackFromTrackMate
from cellacdc.utils import fillHolesInSegm
from cellacdc.utils import generateMothBudTotalTable as utilsGenerateMothBudTotTable
from cellacdc.utils import splitVideoIntoFrameTiffs as utilSplitVideoTiffs
from cellacdc.utils import acdcOutputToCtcTable as utilAcdcToCtc
from cellacdc.utils import toTrackastraInputData as ultilToTrackastra
from cellacdc.utils import editMetadata as utilsEditMetadata
from cellacdc.utils import computeBackgroundValues as utilsComputeBackgroundValues
from .utils_info import utilsInfo
from cellacdc import is_win, is_linux, settings_folderpath, issues_url, is_mac
from cellacdc import settings_csv_path
from cellacdc import path, _palettes
from cellacdc import printl
from cellacdc.shared.dialogs import warning_boxes as dialogs_warning_boxes
from cellacdc import exception_handler
from cellacdc import user_profile_path
from cellacdc import cellacdc_path
from cellacdc import favourite_func_metrics_csv_path, shortcut_filepath
from cellacdc.config import parser_args
import shutil
import subprocess
from cellacdc.myutils import installs

try:
    import spotmax
    from spotmax import _run as spotmaxRun
    spotmax_filepath = os.path.dirname(os.path.abspath(spotmax.__file__))
    spotmax_logo_path = os.path.join(
        spotmax_filepath, 'resources', 'spotMAX_logo.svg'
    )
    SPOTMAX_INSTALLED = True
except Exception as e:
    # traceback.print_exc()
    if not isinstance(e, ModuleNotFoundError):
        traceback.print_exc()
    SPOTMAX_INSTALLED = False

def restart():
    QCoreApplication.quit()
    process = QtCore.QProcess()
    process.setProgram(sys.argv[0])
    # process.setStandardOutputFile(QProcess.nullDevice())
    status = process.startDetached()
    if status:
        print('Restarting Cell-ACDC...')

class mainWin(QMainWindow):
    def __init__(self, app, parent=None):
        self.checkConfigFiles()
        self.app = app
        scheme = self.getColorScheme()
        self.welcomeGuide = None
        self._do_restart = False
        
        super().__init__(parent)
        self.setWindowTitle("Cell-ACDC")
        self.setWindowIcon(QIcon(":icon.ico"))
        self.setAcceptDrops(True)
        
        self.checkUserDataFolderPath = True

        logger, logs_path, log_path, log_filename = app_info.setupLogger(
            module='main'
        )
        self.logger = logger
        self.log_path = log_path
        self.log_filename = log_filename
        self.logs_path = logs_path        
        
        if not is_linux:
            self.loadFonts()

        self.addStatusBar(scheme)
        self.createActions()
        self.createMenuBar()
        self.connectActions()

        mainContainer = QtWidgets.QWidget()
        self.setCentralWidget(mainContainer)

        mainLayout = QVBoxLayout()
        mainLayout.addStretch()

        welcomeLabel = QLabel(html_utils.paragraph(
            '<b>Welcome to Cell-ACDC!</b>',
            center=True, font_size='18px'
        ))
        # padding: top, left, bottom, right
        welcomeLabel.setStyleSheet("padding:0px 0px 5px 0px;")
        mainLayout.addWidget(welcomeLabel)

        label = QLabel(html_utils.paragraph(
            'Press any of the following buttons<br>'
            'to <b>launch</b> the respective module',
            center=True, font_size='14px'
        ))
        # padding: top, left, bottom, right
        label.setStyleSheet("padding:0px 0px 10px 0px;")
        mainLayout.addWidget(label)

        mainLayout.addStretch()

        iconSize = 26
        font = QFont()
        font.setPixelSize(13)

        # Module buttons in vertically stacked group boxes, one per analysis
        # step, in the order of a typical analysis. Buttons, docs and messages
        # name the modules (e.g. "the GUI"), never by number (list in
        # docs/source/getting-started.rst, checked by
        # tests/test_launcher_layout.py)
        self.moduleButtons = []

        self.preprocessingGroupBox, layout = self.addModulesGroupBox(
            mainLayout, 'Image preprocessing'
        )
        self.dataStructButton = self.addModuleButton(
            layout, widgets_push_buttons.setPushButton(
                'Create data structure from microscopy/image file(s)...  '
            ),
            self.launchDataStruct, font, iconSize
        )
        self.dataPrepButton = self.addModuleButton(
            layout, QPushButton('Launch data prep module...'),
            self.launchDataPrep, font, iconSize, icon=QIcon(':prep.svg')
        )

        self.segmTrackingGroupBox, layout = self.addModulesGroupBox(
            mainLayout, 'Segmentation and tracking'
        )
        self.segmButton = self.addModuleButton(
            layout,
            QPushButton(
                'Automatic: launch segmentation and tracking module...'
            ),
            self.launchSegm, font, iconSize, icon=QIcon(':segment.svg')
        )
        self.workflowButton = self.addModuleButton(
            layout,
            QPushButton('Automatic workflow: launch workflow module...'),
            self.launchWorkflowGui, font, iconSize,
            icon=QIcon(':workflow.svg')
        )
        self.guiButton = self.addModuleButton(
            layout,
            QPushButton(
                'Correct segmentation/tracking and annotate: launch GUI...'
            ),
            self.launchGui, font, iconSize, icon=QIcon(':logo.svg')
        )

        self.measurementsGroupBox, layout = self.addModulesGroupBox(
            mainLayout, 'Downstream analysis'
        )
        self.measurementsViewerButton = self.addModuleButton(
            layout, QPushButton('Launch measurements viewer...'),
            self.launchMeasurementsViewer, font, iconSize,
            icon=QIcon(':graphs.svg')
        )
        if SPOTMAX_INSTALLED:
            self.spotmaxButton = self.addModuleButton(
                layout, QPushButton('Launch SpotMAX...'),
                self.launchSpotmaxGui, font, iconSize,
                icon=QIcon(spotmax_logo_path)
            )

        mainLayout.addSpacing(10)
        
        controlsButtonsGroupBox = QGroupBox()
        controlsButtonsGroupBox.setTitle('Controls')
        self.controlsGroupBox = controlsButtonsGroupBox
        controlsButtonsGroupBoxLayout = QVBoxLayout()
        controlsButtonsGroupBox.setLayout(controlsButtonsGroupBoxLayout)
        
        showAllWindowsButton = QPushButton('  Restore open windows')
        showAllWindowsButton.setIcon(QIcon(':eye.svg'))
        showAllWindowsButton.setIconSize(QSize(iconSize,iconSize))
        showAllWindowsButton.setFont(font)
        self.showAllWindowsButton = showAllWindowsButton
        showAllWindowsButton.clicked.connect(self.showAllWindows)
        # showAllWindowsButton.setDisabled(True)

        font = QFont()
        font.setPixelSize(13)

        closeLayout = QHBoxLayout()
        restartButton = QPushButton(
            QIcon(":reload.svg"),
            '  Restart Cell-ACDC'
        )
        restartButton.setFont(font)
        restartButton.setIconSize(QSize(iconSize, iconSize))
        restartButton.clicked.connect(self.close)
        self.restartButton = restartButton
        self.restartButton.hide()
        closeLayout.addWidget(restartButton)
        
        closeLayout.addWidget(showAllWindowsButton)

        closeButton = QPushButton(QIcon(":close.svg"), '  Close application')
        closeButton.setIconSize(QSize(iconSize, iconSize))
        self.closeButton = closeButton
        # closeButton.setIconSize(QSize(24,24))
        closeButton.setFont(font)
        closeButton.clicked.connect(self.close)
        closeLayout.addWidget(closeButton)

        controlsButtonsGroupBoxLayout.addLayout(closeLayout)
        
        mainLayout.addWidget(controlsButtonsGroupBox)
        
        mainContainer.setLayout(mainLayout)

        self.guiWins = []
        self.spotmaxWins = []
        self.dataPrepWins = []
        self.workflowWins = []
        self.measurementsViewerWins = []
        self._version = None
        self.progressWin = None
        self.forceClose = False

    def addModulesGroupBox(self, mainLayout, title):
        """Add a group box of module buttons below the previous ones and
        return it with its (vertical) layout."""
        groupBox = QGroupBox(title)
        layout = QVBoxLayout()
        groupBox.setLayout(layout)
        mainLayout.addWidget(groupBox)
        return groupBox, layout

    def addModuleButton(
            self, layout, button, slot, font, iconSize, icon=None
        ):
        """Set up a button that launches a module and add it to `layout` and
        `self.moduleButtons` (heights are set in `show`)."""
        if icon is not None:
            button.setIcon(icon)
        button.setIconSize(QSize(iconSize, iconSize))
        button.setFont(font)
        button.clicked.connect(slot)
        layout.addWidget(button)
        self.moduleButtons.append(button)
        return button

    def addStatusBar(self, scheme):
        self.statusbar = self.statusBar()
        widget = QtWidgets.QWidget()
        layout = QHBoxLayout()
        widget.setLayout(layout)
        # layout.addWidget(label)
        self.darkModeToggle = widgets_push_buttons.Toggle(
            label_text='Dark mode',
            label_spacing=10,
            )
        self.darkModeToggle.warnMessageBox  = True
        # Initial state before connecting: it is not a user choice
        self.darkModeToggle.setChecked(scheme == 'dark')
        self.darkModeToggle.toggled.connect(self.onDarkModeToggled)
        layout.addWidget(self.darkModeToggle)
        layout.addStretch()
        self.statusBarLayout = layout
        self.statusbar.addWidget(widget)
    
    def getColorScheme(self):
        from cellacdc._palettes import get_color_scheme
        return get_color_scheme()
    
    def onDarkModeToggled(self, checked):
        scheme = 'dark' if checked else 'light'
        load.rename_qrc_resources_file(scheme)
        _palettes.save_color_scheme(scheme)
        if self.darkModeToggle.warnMessageBox:
            dialogs_warning_boxes.warnRestartCellACDCcolorModeToggled(
                scheme, app_name='Cell-ACDC', parent=self
            )
            self.darkModeToggle.warnMessageBox = True
        self.setStatusBarRestartCellACDC()
        self.darkModeToggle.setDisabled(True)
    
    def setStatusBarRestartCellACDC(self):
        self.statusBarLayout.addWidget(QLabel(html_utils.paragraph(
            '<i>Restart Cell-ACDC for the change to take effect</i>', 
            font_color='red'
        )))
    
    def checkConfigFiles(self):
        print('Loading configuration files...')
        paths_to_check = [
            favourite_func_metrics_csv_path, 
            # gui_custom_annotations.custom_annot_path, 
            shortcut_filepath, 
            os.path.join(settings_folderpath, 'recentPaths.csv'), 
            load.last_entries_metadata_path, 
            load.additional_metadata_path, 
            load.last_selected_measurements_ini_path
        ]
        for path in paths_to_check:
            load.remove_duplicates_file(path)
    
    def dragEnterEvent(self, event) -> None:
        ...
    
    def log(self, text):
        self.logger.info(text)
        
        if self.progressWin is None:
            return
    
        self.progressWin.log(text)

    def setVersion(self, version):
        self._version = version

    def loadFonts(self):
        font = QFont()
        # font.setFamily('Ubuntu')
        QFontDatabase.addApplicationFont(":Ubuntu-Regular.ttf")
        QFontDatabase.addApplicationFont(":Ubuntu-Bold.ttf")
        QFontDatabase.addApplicationFont(":Ubuntu-Italic.ttf")
        QFontDatabase.addApplicationFont(":Ubuntu-BoldItalic.ttf")
        QFontDatabase.addApplicationFont(":Calibri-Regular.ttf")
        QFontDatabase.addApplicationFont(":Calibri-Bold.ttf")
        QFontDatabase.addApplicationFont(":Calibri-Italic.ttf")
        QFontDatabase.addApplicationFont(":Calibri-BoldItalic.ttf")
        QFontDatabase.addApplicationFont(":ArialMT-Regular.ttf")
        QFontDatabase.addApplicationFont(":ArialMT-Bold.otf")
        QFontDatabase.addApplicationFont(":ArialMT-Italic.otf")
        QFontDatabase.addApplicationFont(":ArialMT-BoldItalic.otf")
        QFontDatabase.addApplicationFont(":Helvetica-Regular.ttf")
        QFontDatabase.addApplicationFont(":Helvetica-Bold.ttf")
        QFontDatabase.addApplicationFont(":Helvetica-Italic.ttf")
        QFontDatabase.addApplicationFont(":Helvetica-BoldItalic.ttf")

    def launchWelcomeGuide(self, checked=False):
        if not os.path.exists(settings_csv_path):
            idx = ['showWelcomeGuide']
            values = ['Yes']
            self.df_settings = pd.DataFrame(
                {'setting': idx, 'value': values}).set_index('setting')
            self.df_settings.to_csv(settings_csv_path)
        self.df_settings = pd.read_csv(settings_csv_path, index_col='setting')
        if 'showWelcomeGuide' not in self.df_settings.index:
            self.df_settings.at['showWelcomeGuide', 'value'] = 'Yes'
            self.df_settings.to_csv(settings_csv_path)

        show = (
            self.df_settings.at['showWelcomeGuide', 'value'] == 'Yes'
            or self.sender() is not None
        )
        if not show:
            return

        self.welcomeGuide = help.welcome.welcomeWin(mainWin=self)
        self.welcomeGuide.showAndSetSize()
        self.welcomeGuide.showPage(self.welcomeGuide.welcomeItem)

    def setColorsAndText(self):
        self.moduleLaunchedColor = '#f1dd00'
        self.moduleLaunchedQColor = QColor(self.moduleLaunchedColor)
        defaultColor = self.guiButton.palette().button().color().name()
        self.defaultButtonPalette = self.guiButton.palette()
        self.defaultPushButtonColor = defaultColor
        self.defaultTextDataStructButton = self.dataStructButton.text()
        self.defaultTextGuiButton = self.guiButton.text()
        self.defaultTextDataPrepButton = self.dataPrepButton.text()
        self.defaultTextSegmButton = self.segmButton.text()
        self.moduleLaunchedPalette = self.guiButton.palette()
        self.moduleLaunchedPalette.setColor(
            QPalette.Button, self.moduleLaunchedQColor
        )
        self.moduleLaunchedPalette.setColor(
            QPalette.ButtonText, QColor(0, 0, 0)
        )

    def createMenuBar(self):
        menuBar = self.menuBar()
        menuBar.setNativeMenuBar(False)

        self.recentPathsMenu = QMenu("&Recent paths", self)
        # On macOS an empty menu would not appear --> add dummy action
        self.recentPathsMenu.addAction('dummy macos')
        menuBar.addMenu(self.recentPathsMenu)

        utilsMenu = menuBar.addMenu("&Utilities")

        convertMenu = utilsMenu.addMenu('Convert file formats')
        convertMenu.addAction(self.npzToNpyAction)
        convertMenu.addAction(self.npzToTiffAction)
        convertMenu.addAction(self.TiffToNpzAction)
        convertMenu.addAction(self.h5ToNpzAction)
        convertMenu.addAction(self.toImageJroiAction)
        convertMenu.addAction(self.fromImageJroiAction)
        convertMenu.addAction(self.toObjsCoordsAction)
        convertMenu.addAction(self.splitVideoTiffsAction)
        convertMenu.addAction(self.acdcOutputToCtcAction)
        convertMenu.addAction(self.toTrackastraDataAction)

        segmMenu = utilsMenu.addMenu('Segmentation')
        segmMenu.addAction(self.createConnected3Dsegm)
        segmMenu.addAction(self.stack2Dto3DsegmAction)
        segmMenu.addAction(self.filterObjsFromTableAction)
        segmMenu.addAction(self.fillHolesInSegmAction)

        trackingMenu = utilsMenu.addMenu('Tracking and lineage')
        trackingMenu.addAction(self.trackSubCellFeaturesAction)
        trackingMenu.addAction(self.applyTrackingFromTableAction)
        trackingMenu.addAction(self.applyTrackingFromTrackMateXMLAction)
        trackingMenu.addAction(self.toSymDivAction)     
        trackingMenu.addAction(self.splitVideoTiffsAction)   
        trackingMenu.addAction(self.acdcOutputToCtcAction)
        trackingMenu.addAction(self.toTrackastraDataAction)
        
        self.trackingMenu = trackingMenu

        measurementsMenu = utilsMenu.addMenu('Measurements')
        measurementsMenu.addAction(self.calcMetricsAcdcDf)
        measurementsMenu.addAction(self.countObjectsInSegmAction)
        measurementsMenu.addAction(self.combineMetricsMultiChannelAction) 
        measurementsMenu.addAction(self.generateMothBudTotTableAction) 
        measurementsMenu.addAction(self.launchMeasurementsViewerAction)
        measurementsMenu.addAction(self.computeBackgroundValuesAction)

        concatMenu = utilsMenu.addMenu('Concatenate')
        concatMenu.addAction(self.concatAcdcDfsAction)    
        if SPOTMAX_INSTALLED:
            concatMenu.addAction(self.concatSpotmaxDfsAction) 
            
        folderDataStructMenu = utilsMenu.addMenu(
            'Folder structure'
        )
        folderDataStructMenu.addAction(self.batchConverterAction)
        folderDataStructMenu.addAction(self.symLinkPosAction)

        dataPrepMenu = utilsMenu.addMenu(
            'Image and segmentation files preprocessing'
        )
        dataPrepMenu.addAction(self.repeatDataPrepAction)
        dataPrepMenu.addAction(self.alignAction)
        dataPrepMenu.addAction(self.resizeImagesAction)
        dataPrepMenu.addAction(self.fucciPreprocessAction)
        dataPrepMenu.addAction(self.customPreprocessAction)
        dataPrepMenu.addAction(self.combineChannelsAction)

        utilsMenu.addAction(self.renameAction)
        utilsMenu.addAction(self.editMetadataAction)

        self.utilsMenu = utilsMenu

        utilsMenu.addSeparator()
        utilsHelpAction = utilsMenu.addAction('Help...')
        utilsHelpAction.triggered.connect(self.showUtilsHelp)
    
        menuBar.addMenu(utilsMenu)
        
        self.settingsMenu = QMenu("&Settings", self)
        self.settingsMenu.addAction(self.changeUserProfileFolderPathAction)
        self.settingsMenu.addAction(self.openUserProfileFolderAction)
        self.settingsMenu.addAction(self.openSettingsFolderAction)
        self.settingsMenu.addAction(self.resetUserProfileFolderPathAction)
        menuBar.addMenu(self.settingsMenu)

        napariMenu = QMenu("&napari", self)
        napariMenu.addAction(self.arboretumAction)
        napariMenu.triggered.connect(self.launchNapariUtil)
        menuBar.addMenu(napariMenu)

        helpMenu = QMenu("&Help", self)
        helpMenu.addAction(self.welcomeGuideAction)
        helpMenu.addAction(self.userManualAction)
        helpMenu.addAction(self.citeAction)
        helpMenu.addAction(self.contributeAction)
        helpMenu.addAction(self.showLogsAction)
        helpMenu.addAction(self.openUserProfileFolderAction)
        helpMenu.addSeparator()
        helpMenu.addAction(self.updateACDCAction)
        if SPOTMAX_INSTALLED:
            helpMenu.addAction(self.updateSPOTMAXAction)

        helpMenu.addSeparator()
        helpMenu.addAction(self.aboutAction)
        if SPOTMAX_INSTALLED:
            helpMenu.addAction(self.aboutSmaxAction)
        
        utilsMenu.addAction(self.debugAction)
        self.debugAction.setVisible(parser_args['debug'])

        menuBar.addMenu(helpMenu)
    
    def showUtilsHelp(self):
        treeInfo = {}
        for action in self.utilsMenu.actions():
            if action.menu() is not None:
                menu = action.menu()
                for sub_action in menu.actions():
                    treeInfo = self._addActionToTree(
                        sub_action, treeInfo, parentMenu=menu
                    )
            else:
                treeInfo = self._addActionToTree(action, treeInfo)
         
        self.utilsHelpWin = dialogs_generic.TreeSelectorDialog(
            title='Utilities help', 
            infoTxt="Double click on a utility's name to get help about it<br>",
            parent=self, multiSelection=False, widthFactor=2, heightFactor=1.5
        )
        self.utilsHelpWin.addTree(treeInfo)
        self.utilsHelpWin.sigItemDoubleClicked.connect(self._showUtilHelp)
        # Modal, it would block the running utilities (launcher's children)
        self.utilsHelpWin.blocksParent = False
        self.utilsHelpWin.exec_()
    
    def resetUserProfileFolderPath(self):
        from cellacdc import user_profile_path, user_home_path
        
        if os.path.samefile(user_profile_path, user_home_path):
            msg = widgets_message_box.myMessageBox()
            txt = html_utils.paragraph(
                'The user profile data is already in the default folder.'
            )
            msg.warning(self, 'Reset user profile data', txt)
            return
        
        acdc_folders = load.get_all_acdc_folders(user_profile_path)
        acdc_folders_format = [
            f'&nbsp;&nbsp;&nbsp;{folder}' for folder in acdc_folders
        ]
        acdc_folders_format = '<br>'.join(acdc_folders_format)
        
        txt = (f"""
            Current user profile path:<br><br>
            <code>{user_profile_path}</code><br><br>
            The user profile contains the following Cell-ACDC folders:<br><br>
            <code>{acdc_folders_format}</code><br><br>
            After clicking "Ok" you <b>Cell-ACDC will migrate</b> 
            the user profile data to the following folder:<br><br>
            <code>{user_home_path}</code>.<br>
        """)
        
        txt = html_utils.paragraph(txt)
        
        msg = widgets_message_box.myMessageBox(wrapText=False)
        msg.information(
            self, 'Reset default user profile folder path', txt, 
            buttonsTexts=('Cancel', 'Ok')
        )
        if msg.cancel:
            self.logger.info('Resetting user profile folder path cancelled.')
            return
        
        
        new_user_profile_path = user_home_path
        
        self.startMigrateUserProfileWorker(
            user_profile_path, new_user_profile_path, acdc_folders
        )
    
    def changeUserProfileFolderPath(self):        
        acdc_folders = load.get_all_acdc_folders(user_profile_path)
        acdc_folders_format = [
            f'&nbsp;&nbsp;&nbsp;{folder}' for folder in acdc_folders
        ]
        acdc_folders_format = '<br>'.join(acdc_folders_format)
        
        txt = (f"""
            Current user profile path:<br><br>
            <code>{user_profile_path}</code><br><br>
            The user profile contains the following Cell-ACDC folders:<br><br>
            <code>{acdc_folders_format}</code><br><br>
            After clicking "Ok" you will be <b>asked to select the folder</b> where 
            you want to <b>migrate</b> the user profile data.<br>
        """)
        
        txt = html_utils.paragraph(txt)
        
        msg = widgets_message_box.myMessageBox(wrapText=False)
        msg.information(
            self, 'Change user profile folder path', txt, 
            buttonsTexts=('Cancel', 'Ok')
        )
        if msg.cancel:
            self.logger.info('Changing user profile folder path cancelled.')
            return

        from qtpy.compat import getexistingdirectory
        new_user_profile_path = getexistingdirectory(
            parent=self,
            caption='Select folder for user profile data', 
            basedir=user_profile_path
        )
        if not new_user_profile_path:
            self.logger.info('Changing user profile folder path cancelled.')
            return
        
        if os.path.samefile(user_profile_path, new_user_profile_path):
            msg = widgets_message_box.myMessageBox()
            txt = html_utils.paragraph(
                'The user profile data is already in the selected folder.'
            )
            msg.warning(self, 'Change user profile data folder', txt)
            return
        
        self.startMigrateUserProfileWorker(
            user_profile_path, new_user_profile_path, acdc_folders
        )
        
    def startMigrateUserProfileWorker(self, src_path, dst_path, acdc_folders):
        self.progressWin = dialogs_generic.QDialogWorkerProgress(
            title='Migrate user profile data', parent=self,
            pbarDesc='Migrating user profile data...',
            showInnerPbar=True
        )
        self.progressWin.sigClosed.connect(self.progressWinClosed)
        self.progressWin.show(self.app)
        
        from . import workers as launcher_workers
        self.workerName = 'Migrating user profile data'
        self._thread = QtCore.QThread()
        self.migrateWorker = launcher_workers.MigrateUserProfileWorker(
            src_path, dst_path, acdc_folders
        )
        self.migrateWorker.moveToThread(self._thread)
        self.migrateWorker.finished.connect(self._thread.quit)
        self.migrateWorker.finished.connect(self.migrateWorker.deleteLater)
        self._thread.finished.connect(self._thread.deleteLater)
        
        self.migrateWorker.progress.connect(self.workerProgress)
        self.migrateWorker.critical.connect(self.workerCritical)
        self.migrateWorker.finished.connect(self.migrateWorkerFinished)
        
        self.migrateWorker.signals.initProgressBar.connect(
            self.workerInitProgressbar
        )
        self.migrateWorker.signals.progressBar.connect(
            self.workerUpdateProgressbar
        )
        self.migrateWorker.signals.sigInitInnerPbar.connect(
            self.workerInitInnerPbar
        )
        self.migrateWorker.signals.sigUpdateInnerPbar.connect(
            self.workerUpdateInnerPbar
        )
        
        self._thread.started.connect(self.migrateWorker.run)
        self._thread.start()
    
    def workerInitProgressbar(self, totalIter):
        self.progressWin.mainPbar.setValue(0)
        if totalIter == 1:
            totalIter = 0
        self.progressWin.mainPbar.setMaximum(totalIter)

    def workerUpdateProgressbar(self, step):
        self.progressWin.mainPbar.update(step)
    
    def workerInitInnerPbar(self, totalIter):
        self.progressWin.innerPbar.setValue(0)
        if totalIter == 1:
            totalIter = 0
        self.progressWin.innerPbar.setMaximum(totalIter)
    
    def workerUpdateInnerPbar(self, step):
        self.progressWin.innerPbar.update(step)
    
    def migrateWorkerFinished(self, worker):
        self.workerFinished()
        msg = widgets_message_box.myMessageBox(wrapText=False)
        txt = html_utils.paragraph("""
            To make this change effective, please <b>restart</b> Cell-ACDC.<br><br>
            Thanks!
        """)
        self.statusBarLayout.addWidget(QLabel(html_utils.paragraph(
            '<i>Restart Cell-ACDC for the change to take effect</i>', 
            font_color='red'
        )))
        msg.information(self, 'Restart Cell-ACDC', txt)
    
    def _showUtilHelp(self, item):
        if item.parent() is None:
            return
        utilityName = item.text(0)
        infoText = html_utils.paragraph(utilsInfo[utilityName])
        runUtilityButton = widgets_push_buttons.playPushButton('Run utility...')
        msg = widgets_message_box.myMessageBox(showCentered=False, wrapText=False)
        msg.information(
            self.utilsHelpWin, f'"{utilityName}" help', infoText,
            buttonsTexts=(runUtilityButton, 'Close'), showDialog=False
        )
        runUtilityButton.utilityName = utilityName
        runUtilityButton.clicked.connect(self._runUtility)
        msg.exec_()
    
    def _runUtility(self):
        self.utilsHelpWin.ok_cb()
        utilityName = self.sender().utilityName
        for action in self.utilsMenu.actions():
            if action.menu() is not None:
                menu = action.menu()
                for sub_action in menu.actions():
                    if sub_action.text() == utilityName:
                        sub_action.trigger()
                        break
                else:
                    continue
                break
            else:
                action.trigger()
                break
    
    def _addActionToTree(self, action, treeInfo, parentMenu=None):
        if action.isSeparator():
            return treeInfo
        
        text = action.text()
        if text not in utilsInfo:
            return treeInfo
        
        if parentMenu is None:
            treeInfo[text] = []
        elif parentMenu.title() not in treeInfo:
            treeInfo[parentMenu.title()] = [text]
        else:
            treeInfo[parentMenu.title()].append(text)
        return treeInfo

    def createActions(self):
        self.changeUserProfileFolderPathAction = QAction(
            'Change user profile path...'
        )
        self.resetUserProfileFolderPathAction = QAction(
            'Reset default user profile path'
        )
        self.npzToNpyAction = QAction('Convert .npz file(s) to .npy...')
        self.npzToTiffAction = QAction('Convert .npz file(s) to .tif...')
        self.TiffToNpzAction = QAction('Convert .tif file(s) to _segm.npz...')
        self.h5ToNpzAction = QAction('Convert .h5 file(s) to _segm.npz...')
        self.toImageJroiAction = QAction(
            'Convert Cell-ACDC segmentation file(s) (segm.npz) to ImageJ ROIs...'
        )
        self.fromImageJroiAction = QAction(
            'Convert ImageJ ROIs to Cell-ACDC segmentation file(s) (segm.npz)...'
        )
        self.toObjsCoordsAction = QAction(
            'Convert .npz segmentation file(s) to object coordinates (CSV)...'
        )
        
        self.fucciPreprocessAction = QAction(
            'Combine FUCCI channels and enhance nuclear signal...'
        ) 
        
        self.customPreprocessAction = QAction(
            'Setup and run custom image preprocessing...'
        )

        self.combineChannelsAction = QAction(
            'Combine and manipulate channels and/or segmentation files...'
        )
        
        self.countObjectsInSegmAction = QAction(
            'Count objects in segmentation mask and save to CSV file...'
        )
        
        self.createConnected3Dsegm = QAction(
            'Create connected 3D segmentation mask from z-slices segmentation...'
        )
        self.fillHolesInSegmAction = QAction(
            'Fill holes in segmentation masks...'
        )
        self.filterObjsFromTableAction = QAction(
            'Filter segmented objects using a table of coordinates (e.g., centroids)...'
        ) 
        self.stack2Dto3DsegmAction = QAction(
            'Stack 2D segmentation objects into 3D objects...'
        )  
        self.splitVideoTiffsAction = QAction(
            'Split video files into single-frame TIFFs...'
        )  
        self.acdcOutputToCtcAction = QAction(
            'Create Cell Tracking Challenge (CTC) table from `acdc_output`...'
        )
        self.toTrackastraDataAction = QAction(
            'Create input data to train Trackastra...'
        )
        self.trackSubCellFeaturesAction = QAction(
            'Track and/or count sub-cellular objects (assign same ID as the '
            'cell they belong to)...'
        )    
        self.applyTrackingFromTableAction = QAction(
            'Apply tracking info from tabular data...'
        )
        self.applyTrackingFromTrackMateXMLAction = QAction(
            'Apply tracking info from TrackMate XML file...'
        )
        self.batchConverterAction = QAction(
            'Create required data structure from image files...'
        )
        self.symLinkPosAction = QAction(
            'Create new folders with symbolic link to existing Position folders...'
        )
        
        self.repeatDataPrepAction = QAction(
            'Re-apply data prep steps to selected channels...'
        )
        # self.TiffToHDFAction = QAction('Convert .tif file(s) to .h5py...')
        self.concatAcdcDfsAction = QAction(
            'Concatenate acdc output tables from multiple Positions and experiments...'
        )
        if SPOTMAX_INSTALLED:
            self.concatSpotmaxDfsAction = QAction(
                'Concatenate spotMAX output tables from multiple Positions and experiments...'
            )
        self.calcMetricsAcdcDf = QAction(
            'Compute measurements for one or more experiments...'
        )
        self.combineMetricsMultiChannelAction = QAction(
            'Combine measurements from multiple segmentation files...'
        )
        self.generateMothBudTotTableAction = QAction(
            'Generate mothers, buds, and total cell table...'
        )
        self.launchMeasurementsViewerAction = QAction(
            'Measurements viewer...'
        )
        self.toSymDivAction = QAction(
            'Add lineage tree table to one or more experiments...'
        )
        self.renameAction = QAction('Rename files by appending additional text...')
        self.editMetadataAction = QAction(
            'Edit metadata of one or more experiments...'
        )
        self.computeBackgroundValuesAction = QAction(
            'Compute background intensity outside of segmented objects...'
        )
        self.alignAction = QAction('Align or revert alignment...')

        self.arboretumAction = QAction(
            'View lineage tree in napari-arboretum...'
        )

        self.resizeImagesAction = QAction(
            'Resize images (downscale or upscale) in one or more experiments...'
        )
        self.welcomeGuideAction = QAction('Welcome Guide')
        self.userManualAction = QAction('User documentation...')
        self.aboutAction = QAction('About Cell-ACDC')
        self.citeAction = QAction('Cite us...')
        self.contributeAction = QAction('Contribute...')
        self.showLogsAction = QAction('Show log files...')
        self.openUserProfileFolderAction = QAction('Open user profile path...')
        self.openSettingsFolderAction = QAction('Open settings folder...')
        self.updateACDCAction = QAction('Update Cell-ACDC...')
        self.updateSPOTMAXAction = QAction('Update SpotMAX...')
        
        if SPOTMAX_INSTALLED:
            self.aboutSmaxAction = QAction('About SpotMAX')
        
        self.debugAction = QAction('Daje de mac')

    def connectActions(self):
        self.changeUserProfileFolderPathAction.triggered.connect(
            self.changeUserProfileFolderPath
        )
        self.resetUserProfileFolderPathAction.triggered.connect(
            self.resetUserProfileFolderPath
        )
        self.alignAction.triggered.connect(self.launchAlignUtil)
        self.concatAcdcDfsAction.triggered.connect(self.launchConcatUtil)
        if SPOTMAX_INSTALLED:
            self.concatSpotmaxDfsAction.triggered.connect(
                self.launchConcatSpotmaxUtil
            )
        self.npzToNpyAction.triggered.connect(self.launchConvertFormatUtil)
        self.npzToTiffAction.triggered.connect(self.launchConvertFormatUtil)
        self.TiffToNpzAction.triggered.connect(self.launchConvertFormatUtil)
        self.h5ToNpzAction.triggered.connect(self.launchConvertFormatUtil)
        self.fromImageJroiAction.triggered.connect(
            self.launchFromImageJroiToSegmUtil
        )
        self.resizeImagesAction.triggered.connect(self.launchResizeUtil)
        self.toImageJroiAction.triggered.connect(self.launchToImageJroiUtil)
        self.toObjsCoordsAction.triggered.connect(
            self.launchToObjectsCoordsUtil
        )
        
        self.fucciPreprocessAction.triggered.connect(
            self.launchFucciPreprocessUtil
        )
        
        self.customPreprocessAction.triggered.connect(
            self.launchCustomPreprocessUtil
        )

        self.combineChannelsAction.triggered.connect(
            self.launchCombineChannelsUtil
        )
        
        
        self.countObjectsInSegmAction.triggered.connect(
            self.launchCountObjectsInSegmActionUtil
        )
        
        self.createConnected3Dsegm.triggered.connect(
            self.launchConnected3DsegmActionUtil
        )
        self.filterObjsFromTableAction.triggered.connect(
            self.launchFilterObjsFromTableActionUtil
        )
        self.stack2Dto3DsegmAction.triggered.connect(
            self.launchStack2Dto3DsegmActionUtil
        )
        self.splitVideoTiffsAction.triggered.connect(
            self.launchSplitVideoIntoFrameTiffsUtil
        )
        self.acdcOutputToCtcAction.triggered.connect(
            self.launchAcdcOutputToCtcTableUtil
        )
        self.toTrackastraDataAction.triggered.connect(
            self.launchCreateTrackastraDataUtil
        )
        self.fillHolesInSegmAction.triggered.connect(
            self.launchFillHolesActionUtil
        )
        self.trackSubCellFeaturesAction.triggered.connect(
            self.launchTrackSubCellFeaturesUtil
        )
        self.combineMetricsMultiChannelAction.triggered.connect(
            self.launchCombineMeatricsMultiChanneliUtil
        )
        self.generateMothBudTotTableAction.triggered.connect(
            self.launchGenerateMothBudTotTableUtil
        )        
        self.launchMeasurementsViewerAction.triggered.connect(
            self.launchMeasurementsViewer
        )
        
        self.batchConverterAction.triggered.connect(
            self.launchImageBatchConverter
        )
        self.symLinkPosAction.triggered.connect(
            self.launchSymLinkPosProcess
        )
        
        self.repeatDataPrepAction.triggered.connect(
            self.launchRepeatDataPrep
        )
        self.welcomeGuideAction.triggered.connect(self.launchWelcomeGuide)
        self.toSymDivAction.triggered.connect(self.launchToSymDicUtil)
        self.calcMetricsAcdcDf.triggered.connect(self.launchCalcMetricsUtil)
        self.aboutAction.triggered.connect(self.showAbout)
        self.renameAction.triggered.connect(self.launchRenameUtil)
        self.editMetadataAction.triggered.connect(self.launchEditMetadataUtil)
        self.computeBackgroundValuesAction.triggered.connect(
            self.launchComputeBackgroundValuesUtil
        )
        if SPOTMAX_INSTALLED:
            self.aboutSmaxAction.triggered.connect(self.showAboutSmax)

        self.userManualAction.triggered.connect(filesystem.browse_docs)
        self.contributeAction.triggered.connect(self.showContribute)
        self.citeAction.triggered.connect(
            partial(QDesktopServices.openUrl, QUrl(cite_url))
        )
        self.recentPathsMenu.aboutToShow.connect(self.populateOpenRecent)
        self.showLogsAction.triggered.connect(self.showLogFiles)
        self.openUserProfileFolderAction.triggered.connect(
            self.openUserProfileFolder
        )
        self.openSettingsFolderAction.triggered.connect(self.openSettingsFolder)
        self.updateACDCAction.triggered.connect(self.launchUpdateACDC)
        if SPOTMAX_INSTALLED:
            self.updateSPOTMAXAction.triggered.connect(self.launchUpdateSpotmax)
        self.applyTrackingFromTableAction.triggered.connect(
            self.launchApplyTrackingFromTableUtil
        )
        self.applyTrackingFromTrackMateXMLAction.triggered.connect(
            self.launchApplyTrackingFromTrackMateXML
        )
        
        self.debugAction.triggered.connect(self._debug)
    
    def openSettingsFolder(self):
        from cellacdc import settings_folderpath
        filesystem.showInExplorer(settings_folderpath)
    
    def openUserProfileFolder(self):
        from cellacdc import user_profile_path
        filesystem.showInExplorer(user_profile_path)
    
    def showLogFiles(self):
        logs_path = app_info.get_logs_path()
        filesystem.showInExplorer(logs_path)
    
    def launchUpdateSpotmax(self):
        res = update_package(self, 'spotmax',)
        if res:
            self.showUpdateInfo('spotMAX')
        else:
            self.showNoUpdateInfo('spotMAX')

    def launchUpdateACDC(self):
        res = update_package(self, 'cellacdc')
        if res:
            self.showUpdateInfo('Cell-ACDC')
        else:
            self.showNoUpdateInfo('Cell-ACDC')
    
    def showNoUpdateInfo(self, package_name):
        msg = widgets_message_box.myMessageBox()
        txt = html_utils.paragraph(f"""
            {package_name} is already up to date, or operation has failed.<br>
            It is recommended to install git for a better update experience.<br>
            <a href="https://git-scm.com/downloads">Download Git</a>
        """)
        msg.information(self, f'No update for {package_name} performed', txt)

    def showUpdateInfo(self, package_name):
        msg = widgets_message_box.myMessageBox()
        txt = html_utils.paragraph(f"""
            {package_name} has been updated.<br>
            Please <b>restart</b> the application for the changes to take effect.
        """)
        msg.information(self, f'Update {package_name}', txt)

    def populateOpenRecent(self):
        # Step 0. Remove the old options from the menu
        self.recentPathsMenu.clear()
        # Step 1. Read recent Paths
        recentPaths, dates = filesystem.get_recent_paths()
        # Step 2. Dynamically create the actions
        actions = []
        for path in recentPaths[:20]:
            action = QAction(path, self)
            action.triggered.connect(partial(filesystem.showInExplorer, path))
            actions.append(action)

        # Step 3. Add the actions to the menu
        self.recentPathsMenu.addActions(actions)
        
        # Step 4. Create the "More/Search..." dialog and action
        self.openRecentMoreDialog = dialogs_generic.SearchableListboxDialog(
            recentPaths,
            title='Recent paths',
            dates=dates,
            searchLineEditText='Search recent paths  (double-click to open)...',
            parent=self,
        )
        self.openRecentMoreAction = QAction('More/Search...', self)
        self.openRecentMoreAction.triggered.connect(
            self.showOpenRecentMoreWidget
        )
        self.openRecentMoreDialog.sigOk.connect(
            filesystem.showInExplorer
        )
        self.recentPathsMenu.addSeparator()
        self.recentPathsMenu.addAction(self.openRecentMoreAction)
        
    def showOpenRecentMoreWidget(self):
        self.openRecentMoreDialog.show()
        
    def showContribute(self):
        self.launchWelcomeGuide()
        self.welcomeGuide.showPage(self.welcomeGuide.contributeItem)

    def showAbout(self):
        self.aboutWin = about.QDialogAbout(parent=self)
        self.aboutWin.show()
    
    def showAboutSmax(self):
        from spotmax.dialogs import AboutSpotMAXDialog
        win = AboutSpotMAXDialog(parent=self)
        win.exec_()
    
    def getSelectedPosPath(self, utilityName):
        msg = widgets_message_box.myMessageBox()
        txt = html_utils.paragraph("""
            After you click "Ok" on this dialog you will be asked
            to <b>select one position folder</b> that contains timelapse
            data.
        """)
        msg.information(
            self, f'{utilityName}', txt,
            buttonsTexts=('Cancel', 'Ok')
        )
        if msg.cancel:
            print(f'{utilityName} aborted by the user.')
            return
        
        mostRecentPath = filesystem.getMostRecentPath()
        exp_path = QFileDialog.getExistingDirectory(
            self, 'Select Position_n folder',
            mostRecentPath
        )
        if not exp_path:
            print(f'{utilityName} aborted by the user.')
            return
        
        filesystem.addToRecentPaths(exp_path)
        baseFolder = os.path.basename(exp_path)
        isPosFolder = re.search(r'Position_(\d+)$', baseFolder) is not None
        isImagesFolder = baseFolder == 'Images'
        if isImagesFolder:
            posPath = os.path.dirname(exp_path)
            posFolders = [os.path.basename(posPath)]
            exp_path = os.path.dirname(posPath)
        elif isPosFolder:
            posPath = exp_path
            posFolders = [os.path.basename(posPath)]
            exp_path = os.path.dirname(exp_path)
        else:
            posFolders = filesystem.get_pos_foldernames(exp_path)
            if not posFolders:
                msg = widgets_message_box.myMessageBox()
                msg.addShowInFileManagerButton(
                    exp_path, txt='Show selected folder...'
                )
                _ls = "\n".join(os.listdir(exp_path))
                msg.setDetailedText(f'Files present in the folder:\n{_ls}')
                txt = html_utils.paragraph(f"""
                    The selected folder:<br><br>
                    <code>{exp_path}</code><br><br>
                    does not contain any valid Position folders.<br>
                """)
                msg.warning(
                    self, 'Not valid folder', txt,
                    buttonsTexts=('Cancel', 'Try again')
                )
                if msg.cancel:
                    print(f'{utilityName} aborted by the user.')
                    return

        if len(posFolders) > 1:
            win = dialogs_generic.QDialogCombobox(
                'Select position folder', posFolders, 'Select position folder',
                'Positions: ', parent=self
            )
            win.exec_()
            posPath = os.path.join(exp_path, win.selectedItemText)
        else:
            posPath = os.path.join(exp_path, posFolders[0])
        
        return posPath

    def getSelectedExpPaths(self, utilityName, **kwargs):
        selectFoldersWin = dialogs_file_selection.SelectFoldersToAnalyse(
            parent=self, 
            instructionsText=
                'Select experiment folders to process',
            askSelectPosFolders=True,
            title='Cell-ACDC utility - Select experiment folders to process',
            callingModule='Utility'
        )
        exp_folderpath = kwargs.get('exp_folderpath')
        if exp_folderpath is not None:
            selectFoldersWin.addFolderPath(exp_folderpath)
        selectFoldersWin.exec_()
        if selectFoldersWin.cancel:
            self.logger.info(f'{utilityName} cancelled by the user.')
            return
        
        selectedExpPaths = (
            selectFoldersWin.selectedExpFolderToPosFoldernamesMapper
        )

        return selectedExpPaths
    
    def warnNoValidExpPaths(self, selected_path):
        msg = widgets_message_box.myMessageBox(wrapText=False)
        txt = html_utils.paragraph("""
            The selected folder does 
            <b>not contain any valid experiment folders</b>.
        """)
        command = selected_path.replace('\\', os.sep)
        command = selected_path.replace('/', os.sep)
        msg.warning(
            self, 'No valid folders found', txt,
            buttonsTexts=('Cancel', 'Try again'), 
            commands=(command,), 
            path_to_browse=selected_path
        )
        return msg.cancel
    
    def warnExpPathAlreadySelected(self, selected_path, exp_path):
        selected_text = to_relative_path(selected_path)
        exp_text = to_relative_path(exp_path)
        txt = html_utils.paragraph(f""" 
            The experiment folder of the selected path was already previously selected.<br><br>
            Are you adding Position folders one by one? If yes, you do not 
            need to do that.<br><br>
            Simply select the parent folder containing the Position 
            folders and<br>
            Cell-ACDC will ask you later which Positions you want 
            to concatenate.<br><br>
            Do you want to continue?<br><br>
            Selected path: <code>{selected_text}</code><br><br>
            Experiment path: <code>{exp_text}</code>
        """)
        msg = widgets_message_box.myMessageBox(wrapText=False)
        msg.warning(
            self, 'Folder already selected!', txt, 
            buttonsTexts=('Cancel', 'Yes'), 
            path_to_browse=selected_path
        )
        return not msg.cancel
    
    def _debug(self):
        try:
            from cellacdc import _q_debug
            _q_debug.q_debug(self)
        except Exception as err:
            raise err
    
    def askRestartAcdc(self):
        txt = html_utils.paragraph(
            'Are you sure you want to restart Cell-ACDC?<br>'
        )
        msg = widgets_message_box.myMessageBox(wrapText=False)
        msg.warning(self, 'Restart?', txt, buttonsTexts=('Cancel', 'Yes'))
        return msg.cancel
    
    def keyPressEvent(self, event):
        modifiers = QGuiApplication.keyboardModifiers()
        ctrl_shift = modifiers == Qt.ControlModifier | Qt.ShiftModifier
        if ctrl_shift and event.key() == Qt.Key_R:
            cancel = self.askRestartAcdc()
            if not cancel:
                event.ignore()
                self._do_restart = True
                self.close()
                return
        return super().keyPressEvent(event)
    
    def launchApplyTrackingFromTrackMateXML(self):
        posPath = self.getSelectedPosPath('Apply tracking info from tabular data')
        if posPath is None:
            return
        
        title = 'Apply tracking info from TrackMate XML file utility'
        infoText = 'Launching apply tracking info from from TrackMate XML data...'
        self.applyTrackMateXMLWin = (
            utilsApplyTrackFromTrackMate.ApplyTrackingInfoFromTrackMateUtil(
                self.app, title, infoText, parent=self, 
                callbackOnFinished=self.applyTrackingFromTackmateXMLFinished
            )
        )
        self.applyTrackMateXMLWin.show()
        func = partial(
            self._runApplyTrackingFromTrackMateXML, posPath, 
            self.applyTrackMateXMLWin
        )
        QTimer.singleShot(200, func)
    
    def _runApplyTrackingFromTrackMateXML(self, posPath, win):
        success = win.run(posPath)
        if not success:
            self.logger.info(
                'Apply tracking info from TrackMate XML cancelled by the user.'
            )
            win.close()  
    
    def launchApplyTrackingFromTableUtil(self):
        posPath = self.getSelectedPosPath('Apply tracking info from tabular data')
        if posPath is None:
            return
        
        title = 'Apply tracking info from tabular data utility'
        infoText = 'Launching apply tracking info from tabular data...'
        self.applyTrackWin = (
            utilsApplyTrackFromTab.ApplyTrackingInfoFromTableUtil(
                self.app, title, infoText, parent=self, 
                callbackOnFinished=self.applyTrackingFromTableFinished
            )
        )
        self.applyTrackWin.show()
        func = partial(
            self._runApplyTrackingFromTableUtil, posPath, self.applyTrackWin
        )
        QTimer.singleShot(200, func)

    def _runApplyTrackingFromTableUtil(self, posPath, win):
        success = win.run(posPath)
        if not success:
            self.logger.info(
                'Apply tracking info from tabular data cancelled by the user.'
            )
            win.close()          
        
    def applyTrackingFromTackmateXMLFinished(self):
        msg = widgets_message_box.myMessageBox(showCentered=False, wrapText=False)
        txt = html_utils.paragraph(
            'Apply tracking info from TrackMate XML data completed.'
        )
        msg.information(self, 'Process completed', txt)
        self.logger.info('Apply tracking info from TrackMate XML data completed.')
        self.applyTrackMateXMLWin.close()
    
    def applyTrackingFromTableFinished(self):
        msg = widgets_message_box.myMessageBox(showCentered=False, wrapText=False)
        txt = html_utils.paragraph(
            'Apply tracking info from tabular data completed.'
        )
        msg.information(self, 'Process completed', txt)
        self.logger.info('Apply tracking info from tabular data completed.')
        self.applyTrackWin.close()
    
    def launchNapariUtil(self, action):
        installs.check_install_package('napari', parent=self)
        if action == self.arboretumAction:
            self._launchArboretum()

    def _launchArboretum(self):
        installs.check_install_package('napari_arboretum', parent=self)

        from cellacdc.napari_utils import arboretum
        
        posPath = self.getSelectedPosPath('napari-arboretum')
        if posPath is None:
            return

        title = 'napari-arboretum utility'
        infoText = 'Launching napari-arboretum to visualize lineage tree...'
        self.arboretumWindow = arboretum.NapariArboretumDialog(
            posPath, self.app, title, infoText, parent=self
        )
        self.arboretumWindow.show()
    
    def launchToObjectsCoordsUtil(self):
        self.logger.info(f'Launching utility "{self.sender().text()}"')

        selectedExpPaths = self.getSelectedExpPaths(
            'From _segm.npz to objects coordinates (CSV)'
        )
        if selectedExpPaths is None:
            return
        
        title = 'Convert _segm.npz file(s) to objects coordinates (CSV)'
        infoText = 'Launching to to objects coordinates process...'
        progressDialogueTitle = (
            'Converting _segm.npz file(s) to to objects coordinates (CSV)'
        )
        self.toObjCoordsWin = utilsToObjCoords.toObjCoordsUtil(
            selectedExpPaths, self.app, title, infoText, progressDialogueTitle,
            parent=self
        )
        self.toObjCoordsWin.show()
    
    def launchFromImageJroiToSegmUtil(self):
        self.logger.info(f'Launching utility "{self.sender().text()}"')
        installs.check_install_package('roifile', parent=self)

        import roifile

        selectedExpPaths = self.getSelectedExpPaths(
            'From ImageJ ROIs to _segm.npz'
        )
        if selectedExpPaths is None:
            return
        
        title = 'Convert ImageJ ROIs to _segm.npz file(s)'
        infoText = 'Launching ImageJ ROIs conversion process...'
        progressDialogueTitle = 'Converting ImageJ ROIs to _segm.npz file(s)'
        self.toImageJroiWin = utilsFromImageJroi.fromImageJRoiToSegmUtil(
            selectedExpPaths, self.app, title, infoText, progressDialogueTitle,
            parent=self
        )
        self.toImageJroiWin.show() 
    
    def launchResizeUtil(self):
        self.logger.info(f'Launching utility "{self.sender().text()}"')
        
        selectedExpPaths = self.getSelectedExpPaths(
            'From _segm.npz to ImageJ ROIs'
        )
        if selectedExpPaths is None:
            return
        
        title = 'Resize images'
        infoText = 'Launching resizing images process...'
        progressDialogueTitle = 'Resize images'
        self.resizeUtilWin = utilsResizePositionsUtil.ResizePositionsUtil(
            selectedExpPaths, self.app, title, infoText, progressDialogueTitle,
            parent=self
        )
        self.resizeUtilWin.show()
    
    def launchToImageJroiUtil(self):
        self.logger.info(f'Launching utility "{self.sender().text()}"')
        installs.check_install_package('roifile', parent=self)

        import roifile

        selectedExpPaths = self.getSelectedExpPaths(
            'From _segm.npz to ImageJ ROIs'
        )
        if selectedExpPaths is None:
            return
        
        title = 'Convert _segm.npz file(s) to ImageJ ROIs'
        infoText = 'Launching to ImageJ ROIs process...'
        progressDialogueTitle = 'Converting _segm.npz file(s) to ImageJ ROIs'
        self.toImageJroiWin = utilsToImageJroi.toImageRoiUtil(
            selectedExpPaths, self.app, title, infoText, progressDialogueTitle,
            parent=self
        )
        self.toImageJroiWin.show()
    
    def launchGenerateMothBudTotTableUtil(self):
        self.logger.info(f'Launching utility "{self.sender().text()}"')
        
        title = 'Generate mothers, buds, and total cell table'
        infoText = 'Launching generate mothers, buds, and total cell table...'
        self.genMothBudTotalTableWin = (
            utilsGenerateMothBudTotTable.GenerateMothBudTotalUtil(
                self.app, title, infoText, parent=self, 
                callbackOnFinished=self.generateMothBudTotTableFinished
            )
        )
        self.genMothBudTotalTableWin.show()
        func = partial(
            self._runGenerateMothBudTotTableUtil, self.genMothBudTotalTableWin
        )
        QTimer.singleShot(200, func)
    
    def _runGenerateMothBudTotTableUtil(self, win):
        success = win.run()
        if not success:
            self.logger.info(
                'Generating mothers, buds, and total cell table cancelled by the user.'
            )
            win.close()  
    
    def generateMothBudTotTableFinished(self):
        msg = widgets_message_box.myMessageBox(showCentered=False, wrapText=False)
        txt = html_utils.paragraph(
            'Generating mothers, buds, and total cell table completed.'
        )
        msg.information(self, 'Process completed', txt)
        self.logger.info(
            'Generating mothers, buds, and total cell table completed.'
        )
        self.genMothBudTotalTableWin.close()
    
    def launchCombineMeatricsMultiChanneliUtil(self):
        self.logger.info(f'Launching utility "{self.sender().text()}"')
        selectedExpPaths = self.getSelectedExpPaths(
            'Combine measurements from multiple channels'
        )
        if selectedExpPaths is None:
            return
        
        title = 'Compute measurements from multiple channels'
        infoText = 'Launching compute measurements from multiple channels process...'
        progressDialogueTitle = 'Compute measurements from multiple channels'
        self.multiChannelWin = utilsComputeMultiCh.ComputeMetricsMultiChannel(
            selectedExpPaths, self.app, title, infoText, progressDialogueTitle,
            parent=self
        )
        self.multiChannelWin.show()
    
    def launchFucciPreprocessUtil(self):
        self.logger.info(f'Launching utility "{self.sender().text()}"')
        selectedExpPaths = self.getSelectedExpPaths(
            'Combine FUCCI channels'
        )
        if selectedExpPaths is None:
            return
        
        title = 'Combine FUCCI channels'
        infoText = 'Launching Combine FUCCI channels process...'
        progressDialogueTitle = 'Combining FUCCI channels'
        self.fucciPreprocessWin = utilsFucciPreprocess.FucciPreprocessUtil(
            selectedExpPaths, self.app, title, infoText, progressDialogueTitle,
            parent=self
        )
        self.fucciPreprocessWin.show()
    
    def launchCustomPreprocessUtil(self):
        self.logger.info(f'Launching utility "{self.sender().text()}"')
        selectedExpPaths = self.getSelectedExpPaths(
            'Pre-process images with custom recipe'
        )
        if selectedExpPaths is None:
            return
        
        title = 'Pre-process images with custom recipe' 
        infoText = 'Launching Pre-process images with custom recipe process...'
        progressDialogueTitle = 'Pre-process images'
        self.customPreprocessWin = utilsCustomPreprocess.CustomPreprocessUtil(
            selectedExpPaths, self.app, title, infoText, progressDialogueTitle,
            parent=self
        )
        self.customPreprocessWin.show()

    def launchCombineChannelsUtil(self):
        self.logger.info(f'Launching utility "{self.sender().text()}"')
        selectedExpPaths = self.getSelectedExpPaths(
            'Combine and manipulate channels and/or segmentation files',
        )
        if selectedExpPaths is None:
            return
        
        title = 'Combine and manipulate channels and/or segmentation files' 
        infoText = 'Launching combine and manipulate channels utility...'
        progressDialogueTitle = 'Combine and manipulate channels and/or segmentation files'
        self.CombineChannelsWin = utilsCombineChannels.CombineChannelsUtil(
            selectedExpPaths, self.app, title, infoText, progressDialogueTitle,
            parent=self
        )
        self.CombineChannelsWin.show()
    
    def launchConnected3DsegmActionUtil(self):
        self.logger.info(f'Launching utility "{self.sender().text()}"')
        selectedExpPaths = self.getSelectedExpPaths(
            'Create connected 3D segmentation mask'
        )
        if selectedExpPaths is None:
            return
        
        title = 'Create connected 3D segmentation mask'
        infoText = 'Launching connected 3D segmentation mask creation process...'
        progressDialogueTitle = 'Creating connected 3D segmentation mask'
        self.connected3DsegmWin = utilsConnected3Dsegm.CreateConnected3Dsegm(
            selectedExpPaths, self.app, title, infoText, progressDialogueTitle,
            parent=self
        )
        self.connected3DsegmWin.show()
    
    def launchCountObjectsInSegmActionUtil(self):
        self.logger.info(f'Launching utility "{self.sender().text()}"')
        selectedExpPaths = self.getSelectedExpPaths(
            'Create connected 3D segmentation mask'
        )
        if selectedExpPaths is None:
            return
        
        title = 'Count objects in segmentation mask'
        infoText = 'Launching count objects in segmentation masks process...'
        progressDialogueTitle = 'Counting objects in segmentation mask'
        self.connected3DsegmWin = utilsCountObjectsInSegm.CountObjectsInsegm(
            selectedExpPaths, self.app, title, infoText, progressDialogueTitle,
            parent=self
        )
        self.connected3DsegmWin.show()
    
    def launchFillHolesActionUtil(self):
        self.logger.info(f'Launching utility "{self.sender().text()}"')
        selectedExpPaths = self.getSelectedExpPaths(
            'Fill holes in segmentation masks'
        )
        if selectedExpPaths is None:
            return

        title = 'Fill holes in segmentation masks'
        infoText = 'Launching fill holes in segmentation masks process...'
        progressDialogueTitle = 'Filling holes in segmentation masks'
        self.fillHolesWin = fillHolesInSegm.fillHolesInSegm(
            selectedExpPaths, self.app, title, infoText, progressDialogueTitle,
            parent=self
        )
        self.fillHolesWin.show()

    def launchFilterObjsFromTableActionUtil(self):
        self.logger.info(f'Launching utility "{self.sender().text()}"')
        selectedExpPaths = self.getSelectedExpPaths(
            'Create connected 3D segmentation mask'
        )
        if selectedExpPaths is None:
            return
        
        title = 'Filter segmented objects from coordinates'
        infoText = 'Launching Filter segmented objects from coordinates process...'
        progressDialogueTitle = 'Filtering objects'
        self.filterObjsFromTableWin = (
                utilsFilterObjsFromTable.FilterObjsFromCoordsTable(
                selectedExpPaths, self.app, title, infoText, 
                progressDialogueTitle, parent=self
            )
        )
        self.filterObjsFromTableWin.show()
    
    def launchStack2Dto3DsegmActionUtil(self):
        self.logger.info(f'Launching utility "{self.sender().text()}"')
        selectedExpPaths = self.getSelectedExpPaths(
            'Create 3D segmentation mask from 2D'
        )
        if selectedExpPaths is None:
            return
        
        SizeZwin = dialogs_generic.NumericEntryDialog(
            title='Number of z-slices', 
            instructions='Enter number of z-slices required',
            currentValue=1, parent=self, 
            stretch=True
        )
        SizeZwin.exec_()
        if SizeZwin.cancel:
            return
        
        title = 'Create stacked 3D segmentation mask'
        infoText = 'Launching stacked 3D segmentation mask creation process...'
        progressDialogueTitle = 'Creating stacked 3D segmentation mask'
        self.stack2DsegmWin = utilsStack2Dto3D.Stack2DsegmTo3Dsegm(
            selectedExpPaths, self.app, title, infoText, progressDialogueTitle,
            SizeZwin.value, parent=self
        )
        self.stack2DsegmWin.show()
    
    def launchSplitVideoIntoFrameTiffsUtil(self):
        self.logger.info(f'Launching utility "{self.sender().text()}"')
        selectedExpPaths = self.getSelectedExpPaths(
            'Split video into single-frame TIFFs'
        )
        if selectedExpPaths is None:
            return
        
        title = 'Split video into single-frame TIFFs'
        infoText = 'Launching splitting video into single-frame TIFFs process...'
        progressDialogueTitle = 'Splitting video into single-frame TIFFs'
        self.splitVideoWin = utilSplitVideoTiffs.SplitVideoIntoFrameTiffsUtil(
            selectedExpPaths, self.app, title, infoText, progressDialogueTitle,
            parent=self
        )
        self.splitVideoWin.show()

    def launchAcdcOutputToCtcTableUtil(self):
        self.logger.info(f'Launching utility "{self.sender().text()}"')
        selectedExpPaths = self.getSelectedExpPaths(
            'Split video into single-frame TIFFs'
        )
        if selectedExpPaths is None:
            return
        
        title = 'Create CTC table from `acdc_output` table'
        infoText = 'Creating CTC table from `acdc_output` table...'
        progressDialogueTitle = 'Creating CTC table from `acdc_output` table'
        self.splitVideoWin = utilAcdcToCtc.ConvertAcdcOutputToCtcTableUtil(
            selectedExpPaths, self.app, title, infoText, progressDialogueTitle,
            parent=self
        )
        self.splitVideoWin.show()

    def launchCreateTrackastraDataUtil(self):
        self.logger.info(f'Launching utility "{self.sender().text()}"')
        selectedExpPaths = self.getSelectedExpPaths(
            'Split video into single-frame TIFFs'
        )
        if selectedExpPaths is None:
            return
        
        title = 'Create Trackastra input data for training'
        infoText = 'Creating Trackastra input data for training...'
        progressDialogueTitle = 'Creating Trackastra input data for training'
        self.splitVideoWin = ultilToTrackastra.CreateTrackastraInputData(
            selectedExpPaths, self.app, title, infoText, progressDialogueTitle,
            parent=self
        )
        self.splitVideoWin.show()

    def launchTrackSubCellFeaturesUtil(self):
        self.logger.info(f'Launching utility "{self.sender().text()}"')
        selectedExpPaths = self.getSelectedExpPaths(
            'Track sub-cellular objects'
        )
        if selectedExpPaths is None:
            return
        
        win = launcher_dialogs.TrackSubCellObjectsDialog()
        win.exec_()
        if win.cancel:
            return
        
        title = 'Track sub-cellular objects'
        infoText = 'Launching sub-cellular objects tracker...'
        progressDialogueTitle = 'Tracking sub-cellular objects'
        self.trackSubCellObjWin = utilsTrackSubCell.TrackSubCellFeatures(
            selectedExpPaths, self.app, title, infoText, progressDialogueTitle,
            win.trackSubCellObjParams, parent=self
        )
        self.trackSubCellObjWin.show()

    
    def launchCalcMetricsUtil(self):
        self.logger.info(f'Launching utility "{self.sender().text()}"')
        selectedExpPaths = self.getSelectedExpPaths('Compute measurements utility')
        if selectedExpPaths is None:
            return
        
        self._lauchCalcMetricsUtil(selectedExpPaths)

    def _lauchCalcMetricsUtil(self, selectedExpPaths):
        self.calcMeasWin = utilsCompute.computeMeasurmentsUtilWin(
            selectedExpPaths, self.app, parent=self
        )
        self.calcMeasWin.show()
    
    def launchEditMetadataUtil(self):
        self.logger.info(f'Launching utility "{self.sender().text()}"')
        selectedExpPaths = self.getSelectedExpPaths('Edit metadata utility')
        if selectedExpPaths is None:
            return

        title = 'Edit metadata utility'
        infoText = 'Editing metadata routine running...'
        progressDialogueTitle = 'Editing metadata'
        self.editMetadataWin = utilsEditMetadata.EditMetadataUtil(
            selectedExpPaths, self.app, title, infoText, progressDialogueTitle,
            parent=self
        )
        self.editMetadataWin.show()

    def launchComputeBackgroundValuesUtil(self):
        self.logger.info(f'Launching utility "{self.sender().text()}"')
        selectedExpPaths = self.getSelectedExpPaths(
            'Compute background intensity'
        )
        if selectedExpPaths is None:
            return

        title = 'Compute background intensity'
        infoText = 'Launching compute background intensity process...'
        progressDialogueTitle = 'Computing background intensity'
        self.computeBackgroundValuesWin = (
            utilsComputeBackgroundValues.ComputeBackgroundValuesUtil(
                selectedExpPaths, self.app, title, infoText,
                progressDialogueTitle, parent=self
            )
        )
        self.computeBackgroundValuesWin.show()

    def launchToSymDicUtil(self):
        self.logger.info(f'Launching utility "{self.sender().text()}"')
        selectedExpPaths = self.getSelectedExpPaths('Lineage tree utility')
        if selectedExpPaths is None:
            return

        self.toSymDivWin = utilsSymDiv.AcdcToSymDivUtil(
            selectedExpPaths, self.app, parent=self
        )
        self.toSymDivWin.show()
    
    def getInfoPosStatus(self, expPaths, utilityName):
        if 'spotmax' in utilityName.lower():
            caller = 'SpotMAX'
        else:
            caller = 'Cell-ACDC'
        infoPaths = {}
        for exp_path, posFoldernames in expPaths.items():
            posFoldersInfo = {}
            for pos in posFoldernames:
                pos_path = os.path.join(exp_path, pos)
                status = filesystem.get_pos_status(pos_path, caller=caller)
                posFoldersInfo[pos] = status
            infoPaths[exp_path] = posFoldersInfo
        return infoPaths

    def launchRenameUtil(self):
        isUtilnabled = self.sender().isEnabled()
        if isUtilnabled:
            self.sender().setDisabled(True)
            self.renameWin = utilsRename.renameFilesWin(
                parent=self,
                actionToEnable=self.sender(),
                mainWin=self
            )
            self.renameWin.show()
            self.renameWin.main()
        else:
            geometry = self.renameWin.saveGeometry()
            self.renameWin.setWindowState(Qt.WindowActive)
            self.renameWin.restoreGeometry(geometry)

    def launchConvertFormatUtil(self, checked=False):
        s = self.sender().text()
        m = re.findall(r'Convert \.(\w+) file\(s\) to (.*)\.(\w+)...', s)
        from_, info, to = m[0]
        isConvertEnabled = self.sender().isEnabled()
        if isConvertEnabled:
            self.sender().setDisabled(True)
            self.convertWin = utilsConvert.convertFileFormatWin(
                parent=self,
                actionToEnable=self.sender(),
                mainWin=self, from_=from_, to=to,
                info=info
            )
            self.convertWin.show()
            self.convertWin.main()
        else:
            geometry = self.convertWin.saveGeometry()
            self.convertWin.setWindowState(Qt.WindowActive)
            self.convertWin.restoreGeometry(geometry)
    
    def launchImageBatchConverter(self):
        self.batchConverterWin = utilsConvert.ImagesToPositions(parent=self)
        self.batchConverterWin.show()
    
    def launchSymLinkPosProcess(self):
        self.dataStructWin = dataStruct.CreateSymLinkToPosWin(
            parent=self, version=self._version
        )
        self.dataStructWin.show()
        self.dataStructWin.main()
    
    def launchRepeatDataPrep(self):
        self.repeatDataPrepWin = utilsRepeat.repeatDataPrepWindow(parent=self)
        self.repeatDataPrepWin.show()

    def launchDataStruct(self, checked=False):
        self.dataStructButton.setPalette(self.moduleLaunchedPalette)
        self.dataStructButton.setText('Creating data structure running...')

        QTimer.singleShot(100, self._showDataStructWin)

    def _showDataStructWin(self):
        msg = widgets_message_box.myMessageBox(wrapText=False, showCentered=False)
        bioformats_url = 'https://www.openmicroscopy.org/bio-formats/'
        bioformats_href = html_utils.href_tag(
            '<b>Bio-Formats</b>', bioformats_url
        )
        
        bioio_url = 'https://bioio-devs.github.io/bioio/'
        bioio_href = html_utils.href_tag('<b>BioIO</b>', bioio_url)
        
        aicsimageio_url = 'https://allencellmodeling.github.io/aicsimageio/#'
        aicsimageio_href = html_utils.href_tag('<b>AICSImageIO</b>', aicsimageio_url)
        
        acdc_fiji_macros_url = 'https://cell-acdc.readthedocs.io/en/latest/data-structure-fiji.html'
        acdc_fiji_macros_href = html_utils.href_tag(
            'Cell-ACDC Fiji macros guide', acdc_fiji_macros_url
        )
        
        conda_important_admon = html_utils.to_admonition(
            f"""
            Java can be installed only using <code>conda</code>! 
            If you are not using conda and the file format of your files requires Bio-Formats,<br>
            you will need to use the provided ImageJ/Fiji macros.<br>
            See this guide for more information: {acdc_fiji_macros_href}
            """, 'important'
        )
        
        symlink_info_admon = html_utils.to_admonition(
            f"""
            A symbolic link is a special type of file that acts as a pointer or alias, 
            referring to another file by its path rather than its content.<br>
            If you already created a Cell-ACDC compatible data structure and you just want to re-use the same Position folders,<br> 
            you can create symbolic links to them.
            """, 'note'
        )
        
        issues_href = f'<a href="{issues_url}">GitHub page</a>'
        txt = html_utils.paragraph(f"""
    To process microscopy files, Cell-ACDC uses the {bioio_href} library.<br><br>
    
    Depending on the file format, BioIO requires additional dependencies 
    that will be automatically installed.<br><br>
    
    If there is no Python library available for your file format, 
    Cell-ACDC will install the {bioformats_href} library.<br>
    <b>Bio-Formats requires Java</b> and a python package called 
    <code>bioio-bioformats</code>,<br> that will be automatically installed.<br>
    
    {conda_important_admon}<br>
    
    Alternatively, you can choose to create new Position folders with 
    symbolic links to existing Position folders.<br>
    
    {symlink_info_admon}<br>
    
    Finally, if you <b>already pre-processed your microscopy files into .tif 
    files</b>,<br>
    you can choose to simply re-structure them into the Cell-ACDC compatible 
    format.<br><br>
    
    If nothing works, open an issue on our {issues_href} and we 
    will be happy to help you out.<br><br>
    How do you want to proceed?          
        """)
        # useAICSImageIO = QPushButton(
        #     QIcon(':AICS_logo.svg'), ' Use AICSImageIO ', msg
        # )
        useBioFormatsButton = QPushButton(
            QIcon(':ome.svg'), ' Use BioIO ', msg
        )
        symLinkToPosButton = QPushButton(
            QIcon(':segment.svg'), 
            'Create a symbolic link to existing Position(s) ', 
            msg
        )
        restructButton = QPushButton(
            QIcon(':folders.svg'), ' Re-structure image files ', msg
        )
        buttons = [useBioFormatsButton, symLinkToPosButton, restructButton]
        if is_mac:
            useFijiMacroButton = QPushButton(
                QIcon(':fiji-logo.svg'), ' Use Fiji Macro ', msg
            )
            buttons.insert(1, useFijiMacroButton)
        msg.question(
            self, 'How to structure files', txt, 
            buttonsTexts=('Cancel', *buttons)
        )
        if msg.cancel:
            self.logger.info('Creating data structure process aborted by the user.')
            self.restoreDefaultButtons()
            return
        
        useBioFormats = msg.clickedButton == useBioFormatsButton
        useFijiMacro = False
        if is_mac:
            useFijiMacro = msg.clickedButton == useFijiMacroButton
        if self.dataStructButton.isEnabled():
            if useBioFormats:
                self.dataStructWin = dataStruct.createDataStructWin(
                    parent=self, version=self._version
                )
                if self.dataStructWin.bioformats_backend == 'python-bioformats':
                    self.dataStructButton.setPalette(self.defaultButtonPalette)
                    self.dataStructButton.setText(
                        'Restart Cell-ACDC to create a data structure again'
                    )
                    self.dataStructButton.setToolTip(
                        'Due to an internal limitation of the Java Virtual '
                        'Machine, the data structure\n'
                        'module can be launched only once. To use it again, '
                        'close and reopen Cell-ACDC.'
                    )
                    self.dataStructButton.setDisabled(True)
                
                self.dataStructWin.show()
                self.dataStructWin.main()
                if self.dataStructWin.bioformats_backend != 'python-bioformats': 
                    self.restoreDefaultButtons()
            elif useFijiMacro:
                self.runFijiMacroWorkflow()
        
        if msg.clickedButton == symLinkToPosButton:
            self.dataStructWin = dataStruct.CreateSymLinkToPosWin(
                parent=self, version=self._version
            )
            self.dataStructWin.show()
            self.dataStructWin.main()
            self.restoreDefaultButtons()
        
        elif msg.clickedButton == restructButton:
            self.progressWin = dialogs_generic.QDialogWorkerProgress(
                title='Re-structure image files log', parent=self,
                pbarDesc='Re-structuring image files running...'
            )
            self.progressWin.sigClosed.connect(self.progressWinClosed)
            self.progressWin.show(self.app)
            self.workerName = 'Re-structure image files'
            success = dataReStruct.run(self)
            if not success:
                self.progressWin.workerFinished = True
                self.progressWin.close()
                self.restoreDefaultButtons()
                self.logger.info('Re-structuring files NOT completed.')
    
    def runFijiMacroWorkflow(self):
        self.progressWin = dialogs_generic.QDialogWorkerProgress(
            title='Initialising Fiji', 
            parent=self,
            pbarDesc='Initialising Fiji...'
        )
        self.progressWin.show(self.app)
        self.progressWin.mainPbar.setMaximum(0)
        
        QTimer.singleShot(100, self._runFijiMacroWindow)
    
    def _runFijiMacroWindow(self):
        self.dataStructWin = (
            dataStruct.InitFijiMacro(self)
        )
        self.dataStructWin.run()
        self.progressWin.workerFinished = True
        self.progressWin.close()
        self.restoreDefaultButtons()
        self.progressWin = None
    
    def progressWinClosed(self):
        self.progressWin = None
        self._gc_collect()
    
    def workerInitProgressbar(self, totalIter):
        if self.progressWin is None:
            return

        self.progressWin.mainPbar.setValue(0)
        if totalIter == 1:
            totalIter = 0
        self.progressWin.mainPbar.setMaximum(totalIter)
    
    def workerFinished(self, worker=None):
        msg = widgets_message_box.myMessageBox(showCentered=False, wrapText=False)
        txt = html_utils.paragraph(
            f'{self.workerName} process finished.'
        )
        msg.information(self, 'Process finished', txt)

        if self.progressWin is not None:
            self.progressWin.workerFinished = True
            self.progressWin.close()
        
        self.restoreDefaultButtons()
    
    @exception_handler
    def workerCritical(self, out):
        if self.progressWin is not None:
            self.progressWin.workerFinished = True
            self.progressWin.close()

        try:
            worker, error = out
        except TypeError as err:
            error = out

        from cellacdc.acdc_datastruct import errors as datastruct_errors
        if isinstance(error, datastruct_errors.UsageError):
            self.warnWorkerRejected(error)
            return

        raise error

    def warnWorkerRejected(self, error):
        """A plain warning instead of the traceback for a run that the data
        structure core refused before writing anything (e.g. a channel file
        missing for a position)."""
        hint = error.hint or 'Please, check the settings and try again.'
        self.logger.warning(f'{error.message} {hint}')
        txt = html_utils.paragraph(
            f'{self.workerName} stopped before writing any file:<br><br>'
            f'{html.escape(error.message)}<br><br>'
            f'{html.escape(hint)}<br><br>'
            'Thank you for your patience!'
        )
        msg = widgets_message_box.myMessageBox()
        msg.warning(self, f'{self.workerName} stopped', txt)
        self.restoreDefaultButtons()
    
    def workerUpdateProgressbar(self, step):
        if self.progressWin is None:
            return

        self.progressWin.mainPbar.update(step)
    
    def workerProgress(self, text, loggerLevel='INFO'):
        if self.progressWin is not None:
            self.progressWin.logConsole.append(text)
        self.logger.log(getattr(logging, loggerLevel), text)

    def restoreDefaultButtons(self):
        # The initial label (stored by `setColorsAndText`, run by `show`)
        self.dataStructButton.setText(self.defaultTextDataStructButton)
        self.dataStructButton.setPalette(self.defaultButtonPalette)

    def launchDataPrep(self, checked=False):
        dataPrepWin = dataPrep.dataPrepWin(
            mainWin=self, version=self._version
        )
        dataPrepWin.sigClose.connect(self.dataPrepClosed)
        dataPrepWin.show()
        self.dataPrepWins.append(dataPrepWin)
    
    def dataPrepClosed(self, dataPrepWin):
        try:
            self.dataPrepWins.remove(dataPrepWin)
        except ValueError:
            pass
        self._gc_collect()

    def launchSegm(self, checked=False):
        c = self.segmButton.palette().button().color().name()
        launchedColor = self.moduleLaunchedColor
        defaultColor = self.defaultPushButtonColor
        defaultText = self.defaultTextSegmButton
        if c != self.moduleLaunchedColor:
            self.segmButton.setPalette(self.moduleLaunchedPalette)
            self.segmButton.setText('Segmentation is running. '
                                    'Check progress in the terminal/console')
            self.segmWin = segm.segmWin(
                buttonToRestore=(self.segmButton, defaultColor, defaultText),
                mainWin=self, version=self._version
            )
            self.segmWin.sigClosed.connect(self.segmWinClosed) 
            self.segmWin.show()
            self.segmWin.main()
        else:
            geometry = self.segmWin.saveGeometry()
            self.segmWin.setWindowState(Qt.WindowActive)
            self.segmWin.restoreGeometry(geometry)

    def segmWinClosed(self):
        self.segmButton.setPalette(self.defaultButtonPalette)
        self._gc_collect()

    def launchGui(self, checked=False):
        self.logger.info('Opening GUI...')
        guiWin = gui_window.guiWin(
            self.app, mainWin=self, version=self._version, 
            launcherSlot=self.launchGui
        )
        self.guiWins.append(guiWin)
        guiWin.sigClosed.connect(self.guiClosed)
        guiWin.run()
        
    def launchWorkflowGui(self, checked=False):
        self.logger.info('Opening workflow GUI...')
        # Imported lazily: the workflow GUI is large and only needed here
        from cellacdc.workflow_gui import main_window as workflow_window
        workflowWin = workflow_window.WorkflowGui(version=self._version)
        self.workflowWins.append(workflowWin)
        workflowWin.sigClosed.connect(self.workflowGuiClosed)
        workflowWin.run()
    
    def launchSpotmaxGui(self, checked=False):
        from spotmax import icon_path, logo_path
        # logoDialog = launcher_dialogs.LogoDialog(logo_path, icon_path, parent=self)
        
        splashScreen = QSplashScreen()
        splashScreen.setPixmap(QPixmap(logo_path))
        splashScreen.show()

        QTimer.singleShot(300, partial(self._launchSpotMaxGui, splashScreen))
    
    def _launchSpotMaxGui(self, splashScreen):
        self.logger.info('Launching spotMAX...')
        spotmaxWin = spotmaxRun.run_gui(
            app=self.app, mainWin=self, launcherSlot=self.launchSpotmaxGui, 
            
        )
        spotmaxWin.sigClosed.connect(self.spotmaxGuiClosed)
        self.spotmaxWins.append(spotmaxWin)
        splashScreen.close()
    
    def spotmaxGuiClosed(self, spotmaxWin):
        self.spotmaxWins.remove(spotmaxWin)
        self._gc_collect()
        
    def guiClosed(self, guiWin):
        try:
            self.guiWins.remove(guiWin)
        except ValueError:
            pass
        self._gc_collect()

    def launchMeasurementsViewer(self, checked=False):
        self.logger.info('Opening measurements viewer...')
        # Imported lazily: the viewer module is large and only needed here
        from cellacdc.measurements_viewer.main_window import window as viewer_window
        win = viewer_window.MeasurementsViewerWin()
        self.measurementsViewerWins.append(win)
        win.sigClosed.connect(self.measurementsViewerClosed)
        win.show()

    def measurementsViewerClosed(self, win):
        try:
            self.measurementsViewerWins.remove(win)
        except ValueError:
            pass
        self._gc_collect()
        
    def workflowGuiClosed(self, workflowWin):
        try:
            self.workflowWins.remove(workflowWin)
        except ValueError:
            pass
        self._gc_collect()
        
        
    def _gc_collect(self):
        QTimer.singleShot(100, gc.collect)

    def launchAlignUtil(self, checked=False):
        self.logger.info(f'Launching utility "{self.sender().text()}"')
        selectedExpPaths = self.getSelectedExpPaths(
            'Align frames in X and Y with phase cross-correlation'
        )
        if selectedExpPaths is None:
            return
        
        title = 'Align frames'
        infoText = 'Aligning frames in X and Y with phase cross-correlation...'
        progressDialogueTitle = 'Align frames'
        self.alignWindow = utilsAlign.alignWin(
            selectedExpPaths, self.app, title, infoText, progressDialogueTitle,
            parent=self
        )
        self.alignWindow.show()

    def launchConcatUtil(self, checked=False, exp_folderpath=None):
        self.logger.info(
            f'Launching utility "Concatenate tables from multipe positions"'
        )
        selectedExpPaths = self.getSelectedExpPaths(
            'Concatenate acdc_output files', exp_folderpath=exp_folderpath
        )
        if selectedExpPaths is None:
            return
        
        title = 'Concatenate acdc_output files'
        infoText = 'Launching concatenate acdc_output files process...'
        progressDialogueTitle = 'Concatenate acdc_output files'
        self.concatWindow = utilsConcat.ConcatWin(
            selectedExpPaths, self.app, title, infoText, progressDialogueTitle,
            parent=self
        )
        self.concatWindow.show()
    
    def launchConcatSpotmaxUtil(self, checked=False, exp_folderpath=None):
        self.logger.info(
            f'Launching utility "Concatenate tables from multipe positions"'
        )
        selectedExpPaths = self.getSelectedExpPaths(
            'Concatenate spotMAX output files', 
            exp_folderpath=exp_folderpath,
        )
        if selectedExpPaths is None:
            return
        
        title = 'Concatenate spotMAX output files'
        infoText = 'Launching concatenate spotMAX output files process...'
        progressDialogueTitle = 'Concatenate spotMAX output files'
        self.concatWindow = utilsConcat.ConcatWin(
            selectedExpPaths, self.app, title, infoText, progressDialogueTitle,
            parent=self
        )
        self.concatWindow.show()
    
    def showEvent(self, event):
        self.showAllWindows()
        # self.setFocus()
        self.activateWindow()
        if not self.checkUserDataFolderPath:
            return
        self.checkMigrateUserDataFolderPath()
    
    def checkMigrateUserDataFolderPath(self):
        from cellacdc import user_home_path
        user_home_acdc_folders = load.get_all_acdc_folders(user_home_path)
        if not user_home_acdc_folders:
            self.checkUserDataFolderPath = False
            return

        if 'doNotAskMigrate' in self.df_settings.index:
            if str(self.df_settings.at['doNotAskMigrate', 'value']) == 'Yes':
                return
        
        msg = widgets_message_box.myMessageBox(wrapText=False)
        txt = html_utils.paragraph(
            'Starting from version 1.4.0, Cell-ACDC default <b>user profile path</b> '
            f'has been <b>changed</b> to <code>{user_profile_path}</code><br><br>'
            'Since you have some profile data saved in the old path, Cell-ACDC '
            'can now migrate everything to the new folder.<br><br>'
            'Do you want to <b>migrate now?</b><br>'
        )
        acdc_folders_format = [
            f'&nbsp;&nbsp;&nbsp;<code>{os.path.join(user_home_path, folder)}</code>' 
            for folder in user_home_acdc_folders
        ]
        acdc_folders_format = '<br>'.join(acdc_folders_format)
        detailsText = (
            f'Folders found in the previous location:<br><br>{acdc_folders_format}'
        )
        doNotAskAgainCheckbox = QCheckBox('Do not ask again')
        msg.warning(
            self, 'Migrate old user profile', txt, 
            buttonsTexts=('Cancel', 'Yes'),
            detailsText=detailsText,
            widgets=doNotAskAgainCheckbox
        )
        if doNotAskAgainCheckbox.isChecked():
            self.df_settings.at['doNotAskMigrate', 'value'] = 'Yes'
            self.df_settings.to_csv(settings_csv_path)
        if msg.cancel:
            self.logger.info(
                'Migrating old user profile cancelled.'
            )
            self.checkUserDataFolderPath = False
            return
        self.startMigrateUserProfileWorker(
            user_home_path, user_profile_path, user_home_acdc_folders
        )
        self.checkUserDataFolderPath = False
        
    def showAllWindows(self):
        openModules = self.getOpenModules()
        for win in openModules:
            if not win.isMinimized():
                continue
            geometry = win.saveGeometry()
            win.setWindowState(Qt.WindowNoState)
            win.restoreGeometry(geometry)
        self.raise_()
        # self.setFocus()
        self.activateWindow()

    def show(self):
        self.setColorsAndText()
        super().show()
        h = self.dataPrepButton.geometry().height()
        f = 1.5
        for moduleButton in self.moduleButtons:
            moduleButton.setMinimumHeight(int(h*f))
        self.showAllWindowsButton.setMinimumHeight(int(h*f))
        self.restartButton.setMinimumHeight(int(int(h*f)))
        self.closeButton.setMinimumHeight(int(int(h*f)))
        # iconWidth = int(self.closeButton.iconSize().width()*1.3)
        # self.closeButton.setIconSize(QSize(iconWidth, iconWidth))
        self.setColorsAndText()
        self.readSettings()
        if self.app.toggle_dark_mode:
            self.darkModeToggle.warnMessageBox  = False
            self.darkModeToggle.setChecked(True)

    def saveWindowGeometry(self):
        settings = QSettings('schmollerlab', 'acdc_main')
        settings.setValue("geometry", self.saveGeometry())

    def readSettings(self):
        settings = QSettings('schmollerlab', 'acdc_main')
        if settings.value('geometry') is not None:
            self.restoreGeometry(settings.value("geometry"))
    
    def getOpenModules(self):
        c2 = self.segmButton.palette().button().color().name()
        launchedColor = self.moduleLaunchedColor

        openModules = []
        if self.dataPrepWins:
            openModules.extend(self.dataPrepWins)
        if c2 == launchedColor:
            openModules.append(self.segmWin)
        if self.guiWins:
            openModules.extend(self.guiWins)
        if self.spotmaxWins:
            openModules.extend(self.spotmaxWins)
        if self.workflowWins:
            openModules.extend(self.workflowWins)
        if self.measurementsViewerWins:
            openModules.extend(self.measurementsViewerWins)
        return openModules


    def checkOpenModules(self):
        openModules = self.getOpenModules()

        if not openModules:
            return True, openModules

        msg = widgets_message_box.myMessageBox()
        warn_txt = html_utils.paragraph(
            'There are still <b>other Cell-ACDC windows open</b>.<br><br>'
            'Are you sure you want to close everything?'
        )
        _, yesButton = msg.warning(
           self, 'Modules still open!', warn_txt, buttonsTexts=('Cancel', 'Yes')
        )

        return msg.clickedButton == yesButton, openModules

    def closeEvent(self, event):
        if self.welcomeGuide is not None:
            self.welcomeGuide.close()

        self.saveWindowGeometry()

        if not self.forceClose:
            acceptClose, openModules = self.checkOpenModules()
            if acceptClose:
                for openModule in openModules:
                    geometry = openModule.saveGeometry()
                    openModule.setWindowState(Qt.WindowActive)
                    openModule.restoreGeometry(geometry)
                    openModule.close()
                    if openModule.isVisible():
                        event.ignore()
                        return
            else:
                event.ignore()
                return

        if self._do_restart:
            try:
                restart()
            except Exception as e:
                traceback.print_exc()
                print('-----------------------------------------')
                print('Failed to restart Cell-ACDC. Please restart manually')
        else:
            self.logger.info('**********************************************')
            self.logger.info(f'Cell-ACDC closed. {misc.get_salute_string()}')
            self.logger.info('**********************************************')


def to_relative_path(path, levels=3, prefix='...'):
    path = path.replace('\\', '/')
    parts = path.split('/')
    if levels >= len(parts):
        return path
    parts = parts[-levels:]
    rel_path = '/'.join(parts)
    rel_path.replace('/', os.sep)
    if prefix:
        rel_path = f'{prefix}{os.sep}{rel_path}'
    return rel_path


def get_package_info(package_name):
    try:
        result = subprocess.run([
            sys.executable, '-m', 'pip', 'show', package_name
        ], capture_output=True, text=True, check=True)
        
        info = {}
        for line in result.stdout.split('\n'):
            if ':' in line:
                key, value = line.split(':', 1)
                info[key.strip()] = value.strip()
        
        # Check if it's editable by looking at the location
        location = info.get('Location', '')
        editable_location = info.get('Editable project location', '')
        
        return {
            'installed': True,
            'editable': bool(editable_location),
            'location': location,
            'editable_location': editable_location
        }
        
    except subprocess.CalledProcessError:
        return {'installed': False, 'editable': False}

# Usage
def update_package(parent, package_name):
    package_info = get_package_info(package_name)
    if not package_info['installed']:
        printl(f"Package {package_name} is not installed.")
        return False
    editable = package_info.get('editable', False)
    if editable:
        return update_editable_package(parent, package_name, package_info)
    else:
        return update_not_editable_package(package_name, package_info)

def update_editable_package(parent, package_name, package_info):
    repo_location = package_info.get('editable_location', '')
    
    if not repo_location or not os.path.exists(repo_location):
        print(f"Repository location not found for {package_name}")
        return False

    return _update_repo_with_git_command(package_name, repo_location)

def _update_repo_with_git_command(package_name, repo_location):
    """Update repository using git command"""
    try:
        print(f"Updating {package_name} repository at {repo_location} using git command...")
        
        # Change to repository directory
        original_cwd = os.getcwd()
        os.chdir(repo_location)
        
        stashed_changes = False

        # check if there is a portable git
        from cellacdc.config import parser_args
        try:
            cp = parser_args
            if cp["install_details"] is not None:
                no_cli_install = True
                install_details = cp["install_details"]
                target_dir = install_details.get('target_dir', '') 
                target_dir = target_dir.strip().strip('"').strip("'")
                target_dir = os.path.abspath(target_dir)
            else:
                no_cli_install = False
        except:
            no_cli_install = False
            pass

        if is_win and no_cli_install:
            git_loc = os.path.join(target_dir,
                                   "portable_git",
                                   "cmd",
                                   "git.exe")
            if not os.path.exists(git_loc):
                print(f"Portable git not found at {git_loc}. Using system git.")
                git_loc = 'git'
        else:
            git_loc = 'git'
        
        # Check if git is available
        if not shutil.which(git_loc):
            print(f"Git command not found. Please install git to update {package_name}.")
            return False
        
        try:
            # Check for uncommitted changes

            branch_result = subprocess.run([git_loc, 'branch', '--show-current'], 
                                         capture_output=True, text=True, check=True)
            current_branch = branch_result.stdout.strip()
            print(f"Current branch: {current_branch}")

            result = subprocess.run([git_loc, 'status', '--porcelain'], 
                                  capture_output=True, text=True, check=True)
            if result.stdout.strip():
                print(f"Repository {package_name} has uncommitted changes")
                print("Stashing changes before update...")
                subprocess.run([git_loc, 'stash'], check=True)
                stashed_changes = True
            
            # Pull changes
            subprocess.run([git_loc, 'pull'], check=True)
            print(f"Successfully updated {package_name}")
            
            # Pop stashed changes if any were stashed
            if stashed_changes:
                try:
                    subprocess.run([git_loc, 'stash', 'pop'], check=True)
                    print("Restored stashed changes")
                except subprocess.CalledProcessError as pop_error:
                    print(f"Warning: Could not restore stashed changes: {pop_error}")
            
            return True
            
        except subprocess.CalledProcessError as e:
            print(f"Git command failed for {package_name}: {e}")
            return False
        finally:
            os.chdir(original_cwd)
            
    except Exception as e:
        print(f"Error updating {package_name} with git command: {e}")
        return False

def update_not_editable_package(package_name, package_info):
    """Update a non-editable package using pip"""
    try:
        _, pip_list = installs.get_pip_conda_prefix(list_return=True)
        command = pip_list + ["--upgrade ", package_name]
        
        print(f"Updating {package_name} using pip...")
        result = subprocess.run(command, shell=True, capture_output=True, text=True)
        
        if result.returncode == 0:
            print(f"Successfully updated {package_name}")
            return True
        else:
            print(f"Failed to update {package_name}: {result.stderr}")
            return False
            
    except Exception as e:
        print(f"Error updating {package_name}: {e}")
        return False
