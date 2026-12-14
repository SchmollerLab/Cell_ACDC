"""Main window of the workflow GUI (`WorkflowGui`): card sidebar,
canvas, toolbar and menus; saving, loading and validating workflows.
"""
from qtpy.QtGui import QIcon, QGuiApplication
from qtpy.QtWidgets import (
    QMainWindow, QWidget, QHBoxLayout, QListWidgetItem, QLabel, QVBoxLayout,
    QSizePolicy, QPlainTextEdit, QAbstractItemView, QAction,
    QPushButton, QApplication, QDialog, QDockWidget,
)
from qtpy.QtCore import Signal, Qt, QTimer

import os
import re
import html
import shutil
import copy
import logging
import traceback
import pandas as pd
from contextlib import contextmanager
from datetime import datetime

from cellacdc import load, qutils, html_utils, acdc_regex
from cellacdc import workflow_default_save_folderpath, recentWorkflowPaths_path
from cellacdc.myutils import app_info, filesystem
from cellacdc.shared.dialogs import file_selection as dialogs_file_selection
from cellacdc.shared.widgets import (
    message_box as widgets_message_box,
    toolbars as widgets_toolbars,
)
from . import cards as workflow_cards
from . import data_types as workflow_data_types
from . import widgets as workflow_widgets


SUPPORTED_EXTENSIONS_CARD_SETTINGS = ['.json', '.txt', '.ini']


FUNCTIONS_TO_ADD = [
            workflow_cards.WorkflowInputImgFunctions(),
            workflow_cards.WorkflowInputSegmFunctions(),
            
            workflow_cards.WorkflowCombineChannelsFunctions(),
            workflow_cards.WorkflowPreProcessFunctions(),
            workflow_cards.WorkflowZStackManipulationFunctions(),
            workflow_cards.WorkflowCropImagesFunctions(),
            
            workflow_cards.SegmentFunctions(),
            workflow_cards.TrackingFunctions(),
            workflow_cards.WorkflowPostProcessSegmFunctions(),

            workflow_cards.WorkflowSetMeasurementsFunctions(),

            ]


def _resolveSidebarGroupName(functions: workflow_cards.WorkflowBaseFunctions):
    """Return the accordion subgroup name for a workflow sidebar card."""
    card_key = str(getattr(functions, 'card_key', '') or '').strip().lower()

    if card_key in ('input_image', 'input_segmentation'):
        return 'Inputs'

    if card_key in ('preprocess_image', 'combine_channels', 'zstack_manipulation', 'crop_images'):
        return 'Image processing'

    if card_key in ('segment', 'track', 'postprocess_segmentation'):
        return 'Segmentation'
    
    if card_key in ('set_measurements', 'export_measurements'):
        return 'Measurements'

    if 'input' in card_key or 'load' in card_key:
        return 'Inputs'
    if 'segment' in card_key or 'track' in card_key:
        return 'Segmentation'
    if 'measure' in card_key or 'export' in card_key:
        return 'Measurements'


    return 'Other'


class WorkflowGui(QMainWindow):
    """Main window for the workflow editor GUI.
    
    Provides a complete workflow editing interface with:
    - Sidebar showing available workflow cards
    - Workflow zone for arranging and connecting cards
    - Automatic data type propagation and compatibility checking
    - Dialog-based configuration for each workflow step
    
    The workflow is built by dragging cards from the sidebar onto the zone,
    connecting them by clicking ports, and configuring each card.
    
    Args:
        app: The QApplication instance.
        parent: Parent widget (optional).
        buttonToRestore: Button to re-enable when GUI closes (optional).
        mainWin: Reference to the main Cell-ACDC window (optional).
        version (str): GUI version string (optional).
        launcherSlot (callable): Callback to invoke when GUI closes (optional).
        selectedExpPaths (dict): {path: [positions]} data directories to process (optional).
    
    Attributes:
        data (dict): Loaded position data indexed by position number.
        posData: The first position's data (used for UI defaults).
        img_channels (set): Available image channel names.
        segm_channels (set): Available segmentation data names.
        sidebar (WorkflowSidebar): The available cards panel.
        dropZone (WorkflowZone): The workflow editing area.
        debug (bool): Debug mode flag from configuration.
    
    Signals:
        sigClosed(object): Emitted when the GUI window is closed.
    """
    sigClosed = Signal(object)
        
    def __init__(
            self, app, parent=None, buttonToRestore=None,
            mainWin=None, version=None, launcherSlot=None,
        ):
        """Initialize the workflow GUI.
        
        Loads data from selected positions, discovers available image and
        segmentation channels, and builds the UI.
        
        Args:
            app: The QApplication instance.
            parent: Parent widget (optional).
            buttonToRestore: Button to re-enable when closing (optional).
            mainWin: Main window reference (optional).
            version: Version string (optional).
            launcherSlot: Callback for GUI close (optional).
            selectedExpPaths: Dict mapping paths to position lists (optional).
        """

        super().__init__(parent)
        
        from cellacdc.config import parser_args
        self.debug = parser_args['debug']
        
        self.buttonToRestore = buttonToRestore
        self.launcherSlot = launcherSlot
        self.mainWin = mainWin
        self.app = app
        self.closeGUI = False
        self._acdc_version = app_info.read_version()
        self._version = version
        self.selectedExpPaths = None 
        self.loadedWorkflowPath = None
        self.logDisplay = None
        self._guiLogHandler = None
        self.unsaved_work = False
        self._suspend_unsaved_tracking = False
        self._isAskingSaveBeforeClosing = False
        self._history_restoring = False
        self._undo_stack = []
        self._redo_stack = []
        self._history_max_steps = 100
        self._io_actions_lock_depth = 0
        self.data_loaded = False

        self.setAcceptDrops(True)
        self._appName = 'Cell-ACDC'
                

        
    def initData(self):
        """Load and analyze data from selected experiments.
        
        Loads position data and discovers available image and segmentation
        channels, keeping only channels common to all selected positions.
        Stores the first position's data in self.posData for UI defaults.
        """
        self.data = {}
        self.posData = None # store first data loaded, as this is relevant for UI.
        # all other data is only relevant for running the workflow
        self.img_channels = set()
        self.segm_channels = set()
        
        i = 0
        for path, positions in self.selectedExpPaths.items():
            for pos in positions:
                path_loc = os.path.join(path, pos, 'Images')
                self._logInfo(f'Loading data from {path_loc}')

                posData = load.loadData(path_loc)
                posData.total_path = path_loc
                if self.posData is None:
                    # Keep a first loaded reference for dialogs that need
                    # current position metadata defaults.
                    self.posData = posData

                # Safely try to load all useful side metadata once at init.
                    posData.loadOtherFiles(
                        load_metadata=True,
                        load_customCombineMetrics=True,
                        load_customAnnot=True,
                        loadSegmInfo=True,
                        loadBkgrROIs=True,
                        load_segm_data=False,
                        load_dataPrep_ROIcoords=True,
                        load_dataprep_free_roi=True,
                    )

                self.data[i] = posData
                i += 1

        for i, posData in enumerate(self.data.values()):
            basename, chNames_loc = filesystem.getBasenameAndChNames(
                posData.total_path
            )
            segm_files = load.get_segm_files(posData.total_path)
            segm_endnames = load.get_endnames(posData.total_path, segm_files)
            basename, chNames_loc = filesystem.getBasenameAndChNames(
                posData.total_path
            )
            segm_files = load.get_segm_files(posData.total_path)
            segm_endnames = load.get_endnames(
                basename, segm_files
            )
            if i == 0:
                self.img_channels = set(chNames_loc)
                self.segm_channels = set(segm_endnames)
                continue

            self.img_channels = self.img_channels.intersection(chNames_loc)
            self.segm_channels = self.segm_channels.intersection(segm_endnames)



    def _setupDragCard(self, functions: workflow_cards.WorkflowBaseFunctions, build_widget=True, group_name=None):
        """Add a workflow card to the sidebar.
        
        Creates a list item and optionally attaches the full preview widget.
        When data is not loaded yet, we keep the sidebar lightweight by
        skipping full widget initialization.
        
        Args:
            functions (WorkflowBaseFunctions): The workflow operation to add.
            build_widget (bool): If True, create full list widget with preview.
            group_name (str): Accordion subgroup where the card is placed.
        """
        group_name = group_name or _resolveSidebarGroupName(functions)

        channels_card = QListWidgetItem()
        channels_card.setData(Qt.UserRole, functions)
        self.sidebar.addItem(channels_card)
        self.sidebar.registerGroupItem(group_name, channels_card)
        
        if not build_widget:
            channels_card.setText(getattr(functions, 'title', 'Workflow Card'))
            return

        # Custom item widget handles title/preview painting.
        channels_card.setText('')
        card_widget = workflow_widgets.WorkflowCardListWidget(functions, parent=self, posData=self.posData)
        channels_card.setSizeHint(card_widget.sizeHint())
        self.sidebar.setItemWidget(channels_card, card_widget)

    def _rebuildSidebarCards(self, build_widgets):
        """Recreate sidebar cards.

        Args:
            build_widgets (bool): If True attach full card widgets, otherwise
                create lightweight text-only items.
        """
        if not hasattr(self, 'sidebar') or self.sidebar is None:
            return

        self.sidebar.clear()
        functions_to_add = FUNCTIONS_TO_ADD
        group_order = []
        grouped_functions = {}

        for functions in functions_to_add:
            group_name = _resolveSidebarGroupName(functions)
            if group_name not in grouped_functions:
                grouped_functions[group_name] = []
                group_order.append(group_name)
            grouped_functions[group_name].append(functions)

        for idx, group_name in enumerate(group_order):
            # Start with the first group expanded; other groups collapsed.
            self.sidebar.addGroupHeader(group_name, expanded=(idx == 0))
            for functions in grouped_functions[group_name]:
                self._setupDragCard(
                    functions,
                    build_widget=build_widgets,
                    group_name=group_name,
                )

    def _buildWorkflowHelpText(self):
        """Build short help text for the workflow info message box."""
        lines = [
            'Quick guide',
            '',
            '- Start by creating a new workflow file or loading an existing one. (Ctrl+N/Ctrl+O)',
            '- Change loaded experiment data with the "Open New Image Folder..." action.',
            '- Drag cards from the sidebar into the workflow area.',
            '- Make connections by clicking an output circle, then an input circle.',
            '- Open or edit a card by right-clicking it in the workflow area.',
            '',
            'Cards',
        ]

        functions_to_add = FUNCTIONS_TO_ADD
        for functions in functions_to_add:
            title = getattr(functions, 'title', type(functions).__name__)

            info = getattr(functions, 'info', '')
            if callable(info):
                try:
                    info = info()
                except Exception:
                    info = ''

            if not info:
                doc = getattr(type(functions), '__doc__', '') or ''
                doc_lines = [line.strip() for line in doc.splitlines() if line.strip()]
                info = doc_lines[0] if doc_lines else ''

            if not info:
                info = 'Configure this card and connect it within the workflow.'

            lines.append(f'- {title}: {str(info).strip()}')

        return '\n'.join(lines)

    def _onWorkflowInfoTriggered(self):
        """Show short usage instructions for the workflow GUI."""
        txt = html.escape(self._buildWorkflowHelpText()).replace('\n', '<br>')
        msg = widgets_message_box.myMessageBox(wrapText=False, parent=self)
        msg.information(self, 'Workflow help', html_utils.paragraph(txt))

    def _onOpenLogFileLocationTriggered(self):
        """Open the folder containing workflow GUI log files."""
        logs_path = getattr(self, 'logs_path', None)
        if not logs_path or not os.path.isdir(logs_path):
            msg = widgets_message_box.myMessageBox(wrapText=False, parent=self)
            msg.information(
                self,
                'Log file location unavailable',
                html_utils.paragraph('Log file location is not available yet.'),
            )
            return

        filesystem.showInExplorer(logs_path)

    def _onAboutCellAcdcTriggered(self):
        """Show the standard Cell-ACDC About dialog."""
        from cellacdc.help import about

        self.aboutWin = about.QDialogAbout(parent=self)
        self.aboutWin.show()

    def addDroppedCard(self, card: str, x: int, y: int):
        """Handle a card dropped into the WorkflowZone at position (x, y).
        
        Finds the card definition from the sidebar, creates a zone card widget,
        and adds it at the specified position.
        
        Args:
            card (str): The name/title of the card dropped.
            x (int): X coordinate in the zone.
            y (int): Y coordinate in the zone.
        """
        previous_state = self._captureWorkflowState()

        # Find the card data from the sidebar
        card_data = None
        for i in range(self.sidebar.count()):
            item = self.sidebar.item(i)
            data = item.data(Qt.UserRole)
            if data and hasattr(data, 'title') and data.title == card:
                card_data = data
                break
        
        if not card_data:
            return
        
        # Create a fresh functions instance for each dropped card to avoid
        # cross-card state/signal leakage from shared function objects.
        try:
            card_functions = type(card_data)()
        except Exception:
            card_functions = card_data

        # Create a new zone card widget with the card data, passing zone reference
        card_widget = workflow_widgets.WorkflowCardZoneWidget(card_functions, posData=self.posData, 
                                              zone=self.dropZone, workflowGui=self, 
                                              logger=self.logger)

        if getattr(card_widget, '_creation_aborted', False):
            return
        
        # Add it directly to the drop zone at the specified position
        self.dropZone.addCard(card_widget, x, y)
        self.setUnsavedWork(True)
        self._registerWorkflowChange(previous_state)
        self._refreshWorkflowValidationLabel()

    def _createToolbarIoLegend(self):
        """Create a compact legend for I/O port circle colors in the toolbar."""
        legend_widget = QWidget(self)
        legend_layout = QHBoxLayout(legend_widget)
        legend_layout.setContentsMargins(6, 0, 0, 0)
        legend_layout.setSpacing(8)

        io_label = QLabel('I/O:', legend_widget)
        legend_layout.addWidget(io_label)

        def add_legend_item(color_name, text):
            circle = QLabel(legend_widget)
            circle.setFixedSize(12, 12)
            circle.setStyleSheet(
                "QLabel {"
                "border: 2px solid %s;"
                "border-radius: 6px;"
                "background-color: transparent;"
                "}" % color_name
            )

            text_label = QLabel(text, legend_widget)
            legend_layout.addWidget(circle)
            legend_layout.addWidget(text_label)

        add_legend_item(workflow_data_types.WfSegmDC().color, 'segm.')
        add_legend_item(workflow_data_types.WfImageDC().color, 'image')
        add_legend_item(workflow_data_types.WfMetricsDC().color, 'metrics')

        return legend_widget

    def _refreshWorkflowValidationLabel(self):
        """Refresh toolbar validation label from current graph state."""
        if not hasattr(self, 'validationStatusLabel') or self.validationStatusLabel is None:
            return

        is_valid, errors = self.validateWorkflowGraph(log_errors=False)
        if is_valid:
            self.validationStatusLabel.setText('Looking good!')
            self.validationStatusLabel.setStyleSheet(
                'QPushButton { color: #1f7a1f; font-weight: bold; }'
            )
        else:
            self.validationStatusLabel.setText(f'{len(errors)} issue(s) in Workflow')
            self.validationStatusLabel.setStyleSheet(
                'QPushButton { color: #b22222; font-weight: bold; }'
            )

    def _onValidationStatusLabelClicked(self):
        """Re-run validation and show current issues when toolbar label is clicked."""
        is_valid, errors = self.validateWorkflowGraph(log_errors=True)
        self._refreshWorkflowValidationLabel()
        if not is_valid:
            _errors, issue_card_ids, issue_line_keys = self._analyzeWorkflowGraphIssues()
            self._highlightWorkflowIssues(issue_card_ids, issue_line_keys)
            self._showWorkflowValidationErrors(errors)

    def _blinkWidgetControl(self, widget, duration_ms=2000):
        """Start a blink effect on a widget and keep the blinker referenced."""
        if widget is None:
            return

        # Parented to the widget: a card deleted while blinking takes the
        # timers along (a slot styling a deleted widget aborts the app)
        blinker = qutils.QControlBlink(
            widget, duration_ms=duration_ms, qparent=widget
        )
        blinker.start()
        setattr(widget, '_workflow_issue_blinker', blinker)

    def _highlightWorkflowIssues(self, issue_card_ids, issue_line_keys):
        """Blink cards, settings buttons and invalid connections after validation."""
        if hasattr(self, 'dropZone') and self.dropZone is not None:
            self.dropZone.clearConnectionErrorHighlights()

        for card_id in sorted(issue_card_ids):
            proxy = self.dropZone.cards.get(card_id) if hasattr(self, 'dropZone') else None
            card_widget = proxy.widget() if proxy is not None else None
            if card_widget is None:
                continue

            self._blinkWidgetControl(card_widget, duration_ms=2200)
            settings_btn = getattr(card_widget, 'settingsButton', None)
            self._blinkWidgetControl(settings_btn, duration_ms=2200)

            # Bring problematic card into view to make issues easier to locate.
            proxy_item = getattr(card_widget, 'graphics_proxy', None)
            if proxy_item is not None and hasattr(self, 'dropZone'):
                self.dropZone.ensureVisible(proxy_item)

        if hasattr(self, 'dropZone') and self.dropZone is not None:
            self.dropZone.highlightConnectionKeys(issue_line_keys, duration_ms=2200)

    def setupUI(self):
        """Build the user interface.
        
        Creates:
        - Sidebar with available workflow cards
        - Main workflow zone for editing
        - Connects signals for drag-and-drop
        """
        # Create and add toolbar first, before setting up central widget layout
        folder_toolbar = widgets_toolbars.ToolBar("File", parent=self)
        
        self.newAction = QAction(self)
        self.newAction.setText("&New workflow file...")
        self.newAction.setIcon(QIcon(":file-new.svg"))
        self.newAction.setShortcut('Ctrl+N')
        self.newAction.triggered.connect(self._onNewWorkflowTriggered)
        
        self.loadWorkflowAction = QAction(
            QIcon(":folder-open.svg"), "&Load Workflow...", self
        )
        self.loadWorkflowAction.setShortcut('Ctrl+O')
        self.loadWorkflowAction.triggered.connect(self._onLoadWorkflowTriggered)
        
        self.saveAction = QAction(
            QIcon(":file-save.svg"), "&Save Workflow...", self
        )
        self.saveAction.setShortcut('Ctrl+S')
        self.saveAction.triggered.connect(self._onSaveWorkflowTriggered)
        
        self.saveNewAction = QAction(
            QIcon(":file_new_save.svg"), "Save Workflow &As...", self
        )
        self.saveNewAction.setShortcut('Ctrl+Shift+S')
        self.saveNewAction.triggered.connect(self._onSaveWorkflowAsTriggered)
        
        self.openImagesAction = QAction(
            QIcon(":image.svg"), "Open New Image Folder...", self
        )
        self.openImagesAction.triggered.connect(self._onLoadImagesTriggered)

        self.infoAction = QAction(
            QIcon(":info.svg"), "Workflow &Info", self
        )
        self.infoAction.setToolTip('Show brief workflow usage help')
        self.infoAction.triggered.connect(self._onWorkflowInfoTriggered)

        self.openLogFileLocationAction = QAction(
            'Open log file location', self
        )
        self.openLogFileLocationAction.triggered.connect(
            self._onOpenLogFileLocationTriggered
        )

        self.aboutAction = QAction('About Cell-ACDC', self)
        self.aboutAction.triggered.connect(self._onAboutCellAcdcTriggered)

        self.undoAction = QAction('Undo', self)
        self.undoAction.setShortcut('Ctrl+Z')
        self.undoAction.triggered.connect(self._onUndoTriggered)

        self.redoAction = QAction('Redo', self)
        self.redoAction.setShortcut('Ctrl+Y')
        self.redoAction.triggered.connect(self._onRedoTriggered)

        menuBar = self.menuBar()
        menuBar.setNativeMenuBar(False)

        fileMenu = menuBar.addMenu('&File')
        fileMenu.addAction(self.newAction)
        fileMenu.addAction(self.loadWorkflowAction)
        self.openRecentWorkflowMenu = fileMenu.addMenu('Open Recent Workflow')
        fileMenu.addSeparator()
        fileMenu.addAction(self.saveAction)
        fileMenu.addAction(self.saveNewAction)
        fileMenu.addSeparator()
        fileMenu.addAction(self.openImagesAction)

        helpMenu = menuBar.addMenu('&Help')
        helpMenu.addAction(self.infoAction)
        helpMenu.addAction(self.openLogFileLocationAction)
        helpMenu.addSeparator()
        helpMenu.addAction(self.aboutAction)

        # Populate recent workflow entries only when opening the submenu.
        self.openRecentWorkflowMenu.aboutToShow.connect(
            self._populateOpenRecentWorkflowsMenu
        )
        
        folder_toolbar.addAction(self.newAction)
        folder_toolbar.addAction(self.loadWorkflowAction)
        folder_toolbar.addAction(self.saveAction)
        folder_toolbar.addAction(self.saveNewAction)
        folder_toolbar.addAction(self.openImagesAction)
        folder_toolbar.addAction(self.infoAction)
        folder_toolbar.addAction(self.undoAction)
        folder_toolbar.addAction(self.redoAction)
        folder_toolbar.addSeparator()
        self.validationStatusLabel = QPushButton('Looking good!', self)
        self.validationStatusLabel.setStyleSheet(
            'QPushButton { color: #1f7a1f; font-weight: bold; }'
        )
        self.validationStatusLabel.setCursor(Qt.PointingHandCursor)
        self.validationStatusLabel.setToolTip('Click to show workflow validation issues')
        self.validationStatusLabel.clicked.connect(self._onValidationStatusLabelClicked)
        folder_toolbar.addWidget(self.validationStatusLabel)
        folder_toolbar.addSeparator()
        folder_toolbar.addWidget(self._createToolbarIoLegend())
        self._updateIoActionsEnabledState()
        self._updateUndoRedoActions()
        
        self.addToolBar(folder_toolbar)

        # Now set up central widget and layout
        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)
        
        # Sidebar
        self.sidebar = workflow_widgets.WorkflowSidebar()
        self.sidebar.setDragEnabled(True)
        self.sidebar.setMinimumWidth(200)
        self.sidebar.setDragDropMode(QAbstractItemView.DragOnly)
        self.sidebar.setSelectionMode(QAbstractItemView.SingleSelection)
        self.sidebar.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        # Keep sidebar lightweight until experiment data is loaded.
        self._rebuildSidebarCards(build_widgets=False)

        self.sidebarDock = QDockWidget('Cards', self)
        self.sidebarDock.setObjectName('workflowSidebarDock')
        self.sidebarDock.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)
        self.sidebarDock.setFeatures(
            QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable
        )
        self.sidebarDock.setWidget(self.sidebar)
        self.addDockWidget(Qt.LeftDockWidgetArea, self.sidebarDock)
        
        # Main panel
        self.mainPanel = QWidget()
        self.mainPanel.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        mainLayout = QVBoxLayout(self.mainPanel)

        # Create the drop zone that will directly hold dropped cards
        self.dropZone = workflow_widgets.WorkflowZone(logger=self.logger, parent=self)
        self.dropZone.sigItemDropped.connect(self.addDroppedCard)
        mainLayout.addWidget(self.dropZone)

        logLabel = QLabel('Logs')
        mainLayout.addWidget(logLabel)

        self.logDisplay = QPlainTextEdit(self)
        self.logDisplay.setReadOnly(True)
        self.logDisplay.setMaximumBlockCount(500)
        self.logDisplay.setFixedHeight(120)
        self.logDisplay.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        mainLayout.addWidget(self.logDisplay)
        mainLayout.setStretch(0, 1)
        mainLayout.setStretch(1, 0)

        layout.addWidget(self.mainPanel)

        # Initially disable sidebar and dropZone until data is loaded
        self.sidebar.setEnabled(False)
        self.dropZone.setEnabled(False)
        self._refreshWorkflowValidationLabel()

        # Set window size based on screen resolution
        screen = QGuiApplication.primaryScreen().availableGeometry()
        width = int(screen.width() * 0.8)
        height = int(screen.height() * 0.8)
        self.setGeometry((screen.width() - width) // 2, (screen.height() - height) // 2, width, height)

    def run(self, module='acdc_workflow', logs_path=None):
        """Display the window and setup logging.
        
        Args:
            module (str): Module name for logging. Defaults to 'acdc_workflow'.
            logs_path (str): Path for log files (optional).
        """
        self.setWindowIcon()
        self.setWindowTitle()
        
        logger, logs_path, log_path, log_filename = app_info.setupLogger(
            module=module, logs_path=logs_path, caller=self._appName
        )

        self.curr_save_loaded = None
        self.module = module
        self.logger = logger
        self.log_path = log_path
        self.log_filename = log_filename
        self.logs_path = logs_path
        
        self.setupUI()
        self._attachGuiLogHandler()

        if self._version is not None:
            self.logger.info(f'Initializing GUI v{self._version}')
        else:
            self.logger.info('Initializing GUI...')
        
        self.show()

    def _attachGuiLogHandler(self):
        """Attach a logging handler that streams records to the GUI panel."""
        if self.logDisplay is None:
            return

        if self._guiLogHandler is not None:
            try:
                self.logger.removeHandler(self._guiLogHandler)
            except Exception:
                pass

        if not hasattr(self.logger, 'addHandler'):
            return

        handler = workflow_widgets.WorkflowGuiLogHandler(self.logDisplay)
        handler.setLevel(logging.INFO)
        handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
        self.logger.addHandler(handler)
        self._guiLogHandler = handler

    def _logInfo(self, message):
        """Log message supporting both Logger objects and callables."""
        try:
            if hasattr(self.logger, 'info'):
                self.logger.info(message)
            elif callable(self.logger):
                self.logger(message)
        except Exception:
            pass

    def _setWorkflowUIEnabled(self, enabled=True):
        """Enable or disable the workflow sidebar and dropzone."""
        if hasattr(self, 'sidebar') and self.sidebar is not None:
            self.sidebar.setEnabled(enabled)
        if hasattr(self, 'dropZone') and self.dropZone is not None:
            self.dropZone.setEnabled(enabled)

    def _setSaveActionsEnabled(self, enabled=True):
        """Enable or disable workflow save actions."""
        enabled = bool(enabled) and not self._ioActionsLocked()
        if hasattr(self, 'saveAction') and self.saveAction is not None:
            self.saveAction.setEnabled(enabled)
        if hasattr(self, 'saveNewAction') and self.saveNewAction is not None:
            self.saveNewAction.setEnabled(enabled)

    def _setLoadImagesActionEnabled(self, enabled=True):
        """Enable or disable the load-images action."""
        enabled = bool(enabled) and not self._ioActionsLocked()
        if hasattr(self, 'openImagesAction') and self.openImagesAction is not None:
            self.openImagesAction.setEnabled(enabled)

    def _ioActionsLocked(self):
        """Return True when toolbar I/O actions are temporarily locked."""
        return self._io_actions_lock_depth > 0

    def _updateIoActionsEnabledState(self):
        """Recompute enabled state for New/Load/Save/Save As/Load Images actions."""
        actions_enabled = not self._ioActionsLocked()
        if hasattr(self, 'newAction') and self.newAction is not None:
            self.newAction.setEnabled(actions_enabled)
        if hasattr(self, 'loadWorkflowAction') and self.loadWorkflowAction is not None:
            self.loadWorkflowAction.setEnabled(actions_enabled)

        self._setSaveActionsEnabled(self.data_loaded)
        self._setLoadImagesActionEnabled(self.data_loaded)

    @contextmanager
    def _lockIoActions(self):
        """Temporarily disable toolbar I/O actions during an active I/O handler."""
        self._io_actions_lock_depth += 1
        self._updateIoActionsEnabledState()
        try:
            yield
        finally:
            self._io_actions_lock_depth = max(0, self._io_actions_lock_depth - 1)
            self._updateIoActionsEnabledState()

    def _captureWorkflowState(self):
        """Capture cards, dialog content and connections for undo/redo."""
        state = {'cards': {}, 'lines': []}
        if not hasattr(self, 'dropZone') or self.dropZone is None:
            return state

        for card_id, proxy in self.dropZone.cards.items():
            card_widget = proxy.widget()
            if card_widget is None:
                continue

            dialog = getattr(card_widget, 'dialog', None)
            content = None
            if dialog is not None and hasattr(dialog, 'getContent'):
                content = copy.deepcopy(dialog.getContent())

            pos = proxy.pos()
            card_functions = getattr(card_widget, 'functions', None)
            state['cards'][str(card_id)] = {
                'kind': getattr(card_widget, 'title', '') or '',
                'card_key': getattr(card_functions, 'card_key', None),
                'position': {'x': pos.x(), 'y': pos.y()},
                'preInitWorkflow_res': getattr(card_widget, 'preInitWorkflow_res', None),
                'content': content,
            }

        state['lines'] = [
            {
                'from': {'card_id': start_card_id, 'port': start_idx},
                'to': {'card_id': end_card_id, 'port': end_idx},
            }
            for (start_card_id, start_idx), (end_card_id, end_idx) in self.dropZone.lines
        ]
        return state

    def _restoreWorkflowState(self, state):
        """Restore cards, dialog content and connections from a snapshot."""
        if not hasattr(self, 'dropZone') or self.dropZone is None:
            return

        cards_data = (state or {}).get('cards', {}) or {}
        lines_data = (state or {}).get('lines', []) or []

        prev_history_restoring = self._history_restoring
        prev_suspend_state = self._suspend_unsaved_tracking
        self._history_restoring = True
        self._suspend_unsaved_tracking = True
        try:
            self._clearWorkflow()

            saved_to_new_id = {}

            def _sort_key(card_id_text):
                try:
                    return int(card_id_text)
                except Exception:
                    return card_id_text

            for saved_card_id in sorted(cards_data.keys(), key=_sort_key):
                card_info = cards_data[saved_card_id] or {}
                kind = card_info.get('kind', '')
                card_key = card_info.get('card_key', None)
                pre_init_workflow_res = card_info.get('preInitWorkflow_res', None)

                functions = self._resolveWorkflowCardFunctions(kind, card_key=card_key)
                if functions is None:
                    continue

                position = card_info.get('position', {}) or {}
                x = position.get('x', 0)
                y = position.get('y', 0)

                card_widget = workflow_widgets.WorkflowCardZoneWidget(
                    functions,
                    posData=self.posData,
                    zone=self.dropZone,
                    workflowGui=self,
                    logger=self.logger,
                    show_initial_dialog=False,
                    preInitWorkflow_res=pre_init_workflow_res,
                )
                self.dropZone.addCard(card_widget, x, y)

                new_card_id = getattr(card_widget, 'card_id', None)
                if new_card_id is None:
                    continue

                saved_to_new_id[str(saved_card_id)] = new_card_id

                dialog = getattr(card_widget, 'dialog', None)
                content = card_info.get('content', None)
                if content is not None and dialog is not None and hasattr(dialog, 'setContent'):
                    dialog.setContent(copy.deepcopy(content))
                    card_widget.updatePreview()

            for line_info in lines_data:
                from_info = (line_info or {}).get('from', {}) or {}
                to_info = (line_info or {}).get('to', {}) or {}

                saved_from_id = str(from_info.get('card_id'))
                saved_to_id = str(to_info.get('card_id'))
                new_from_id = saved_to_new_id.get(saved_from_id)
                new_to_id = saved_to_new_id.get(saved_to_id)
                if new_from_id is None or new_to_id is None:
                    continue

                from_port = int(from_info.get('port', 0))
                to_port = int(to_info.get('port', 0))

                start_proxy = self.dropZone.cards.get(new_from_id)
                end_proxy = self.dropZone.cards.get(new_to_id)
                if start_proxy is None or end_proxy is None:
                    continue

                start_card = start_proxy.widget()
                end_card = end_proxy.widget()
                if start_card is None or end_card is None:
                    continue

                self.dropZone.createConnection(
                    start_card,
                    True,
                    from_port,
                    end_card,
                    False,
                    to_port,
                )
        finally:
            self._history_restoring = prev_history_restoring
            self._suspend_unsaved_tracking = prev_suspend_state

        self._refreshWorkflowValidationLabel()

    def _registerWorkflowChange(self, previous_state):
        """Register a committed workflow mutation into the undo history."""
        if self._history_restoring or previous_state is None:
            return

        current_state = self._captureWorkflowState()
        if previous_state == current_state:
            return

        self._undo_stack.append(copy.deepcopy(previous_state))
        if len(self._undo_stack) > self._history_max_steps:
            self._undo_stack = self._undo_stack[-self._history_max_steps:]

        self._redo_stack.clear()
        self._updateUndoRedoActions()

    def _resetHistory(self):
        """Clear undo/redo stacks."""
        self._undo_stack.clear()
        self._redo_stack.clear()
        self._updateUndoRedoActions()

    def _updateUndoRedoActions(self):
        """Enable/disable undo-redo actions from current stack states."""
        if hasattr(self, 'undoAction') and self.undoAction is not None:
            self.undoAction.setEnabled(bool(self._undo_stack))
        if hasattr(self, 'redoAction') and self.redoAction is not None:
            self.redoAction.setEnabled(bool(self._redo_stack))

    def _onUndoTriggered(self):
        """Restore previous workflow snapshot (Ctrl+Z)."""
        if not self._undo_stack:
            return

        current_state = self._captureWorkflowState()
        target_state = self._undo_stack.pop()
        self._redo_stack.append(current_state)
        self._restoreWorkflowState(target_state)
        self.setUnsavedWork(True)
        self._updateUndoRedoActions()

    def _onRedoTriggered(self):
        """Re-apply reverted workflow snapshot (Ctrl+Y)."""
        if not self._redo_stack:
            return

        current_state = self._captureWorkflowState()
        target_state = self._redo_stack.pop()
        self._undo_stack.append(current_state)
        self._restoreWorkflowState(target_state)
        self.setUnsavedWork(True)
        self._updateUndoRedoActions()

    def _getOpenDialog(self):
        """Return a visible top-level dialog if one is currently open."""
        app = QApplication.instance()
        if app is None:
            return None

        for widget in app.topLevelWidgets():
            if widget is None or widget is self:
                continue
            if not widget.isVisible():
                continue
            if isinstance(widget, QDialog):
                return widget

        return None

    def _canSaveWorkflow(self):
        """Return True when save operations are allowed."""
        open_dialog = self._getOpenDialog()
        if open_dialog is None:
            return True

        dialog_title = open_dialog.windowTitle() or type(open_dialog).__name__
        self._logInfo(
            f'Save blocked while dialog "{dialog_title}" is open. '
            'Close it before saving.'
        )
        try:
            open_dialog.raise_()
            open_dialog.activateWindow()
        except Exception:
            pass

        parent = open_dialog if open_dialog is not None else self
        msg = widgets_message_box.myMessageBox(wrapText=False, parent=parent)
        txt = html_utils.paragraph(
            'Please, <b>close the currently open dialog</b> '
            f'("{html.escape(dialog_title)}") before saving the workflow.<br><br>'
            'Thank you for your patience!'
        )
        msg.warning(parent, 'Save blocked', txt)
        return False

    def _onCardSelectionInvalid(self, card_widget, value):
        """Called when a dialog reports an invalid or failed configuration.

        Starts a ``QControlBlink`` on the card to attract attention and marks
        the card with a red background while the issue persists.

        Args:
            card_widget (WorkflowCardZoneWidget): The card whose configuration is invalid.
            value (str): Human-readable description of the invalid state.
        """
        self._logInfo(
            f"Card '{card_widget.title}' reported an invalid state: {value}"
        )
        card_widget._has_invalid_selection = True
        card_widget._invalid_selection_value = value

        # Blink the card widget to alert the user. Blinker and timer are
        # children of the card: deleting it (Delete, Undo, New) before they
        # fire must not leave a slot styling a deleted widget (aborts the app)
        blinker = qutils.QControlBlink(card_widget, qparent=card_widget)
        blinker.start()
        # Keep blinker alive on the card so it is not garbage-collected mid-blink
        card_widget._selection_invalid_blinker = blinker

        # Re-apply invalid highlight after blink stops (blink toggles stylesheet).
        duration_ms = getattr(blinker, 'duration_ms', 2000)
        def _apply_invalid_style_if_needed():
            if getattr(card_widget, '_has_invalid_selection', False):
                card_widget.setStyleSheet("background-color: rgba(255, 0, 0, 50);")
        timer = QTimer(card_widget)
        timer.setSingleShot(True)
        timer.timeout.connect(_apply_invalid_style_if_needed)
        timer.start(duration_ms + 50)

    def _onCardSelectionValid(self, card_widget):
        """Clear invalid-selection visual state after a valid selection is confirmed."""
        card_widget._has_invalid_selection = False
        card_widget._invalid_selection_value = None
        card_widget.setStyleSheet('')

    def _notifyDialogsNewImageLoaded(self):
        """Notify existing workflow card dialogs that image data changed."""
        if not hasattr(self, 'dropZone') or self.dropZone is None:
            return

        for proxy in self.dropZone.cards.values():
            card_widget = proxy.widget() if proxy is not None else None
            if card_widget is None:
                continue

            dialog = getattr(card_widget, 'dialog', None)
            if dialog is None:
                continue

            if hasattr(dialog, 'new_image_loaded'):
                try:
                    dialog.new_image_loaded()
                except TypeError:
                    try:
                        dialog.new_image_loaded(self.posData)
                    except Exception as e:
                        self._logInfo(f"Error in new_image_loaded for '{card_widget.title}': {e}")
                except Exception as e:
                    self._logInfo(f"Error in new_image_loaded for '{card_widget.title}': {e}")

            try:
                card_widget.updatePreview()
            except Exception:
                pass

    def _raiseGuiToFront(self):
        """Bring workflow window in front of other windows after load actions."""
        if not self.isVisible():
            return

        try:
            if self.isMinimized():
                self.showNormal()
            else:
                self.show()

            # On Windows, a temporary top-most toggle makes the raise reliable.
            self.raise_()
            self.activateWindow()
            self.setWindowFlag(Qt.WindowStaysOnTopHint, True)
            self.show()
            self.setWindowFlag(Qt.WindowStaysOnTopHint, False)
            self.show()
            self.raise_()
            self.activateWindow()
        except Exception as e:
            self._logInfo(f'Could not raise workflow GUI to front: {e}')

    def _loadExperimentData(self):
        """Load experiment data by prompting user to select folders.
        
        Shows dialog with instructions and lets user select experiment folders.
        Initializes data and enables the workflow UI if successful.
        
        Returns:
            bool: True if data was successfully loaded, False otherwise.
        """
        selectFoldersWin = dialogs_file_selection.SelectFoldersToAnalyse(
            parent=self,
            instructionsText=(
                'Select the <b>experiment folders</b> with the images '
                'for the workflow cards.<br>'
                'To proceed <b>without images</b>, click <code>Ok</code> '
                'with an empty list (you can load folders later).'
            ),
            askSelectPosFolders=True,
            title='Workflow GUI - Select experiment folders',
            callingModule='Utility',
            allowEmptySelection=True,
        )
        selectFoldersWin.exec_()
        if selectFoldersWin.cancel:
            self._logInfo('Selection of experiment folders cancelled.')
            return False

        selectedExpPaths = (
            selectFoldersWin.selectedExpFolderToPosFoldernamesMapper
        )
        if not selectedExpPaths:
            self.selectedExpPaths = {}
            self.initData()
            self._rebuildSidebarCards(build_widgets=True)
            self._notifyDialogsNewImageLoaded()
            self.data_loaded = True
            self._setWorkflowUIEnabled(True)
            self._setSaveActionsEnabled(True)
            self._setLoadImagesActionEnabled(True)
            self.setUnsavedWork(False)
            self._logInfo('Proceeding without loaded images. You can load folders later.')
            QTimer.singleShot(50, self._raiseGuiToFront)
            return True
        
        try:
            self.selectedExpPaths = selectedExpPaths
            self.initData()
            self._rebuildSidebarCards(build_widgets=True)
            self._notifyDialogsNewImageLoaded()
            self.data_loaded = True
            self._setWorkflowUIEnabled(True)
            self._setSaveActionsEnabled(True)
            self._setLoadImagesActionEnabled(True)
            self.setUnsavedWork(False)
            self._logInfo(f'Loaded data from {len(self.data)} positions.')
            QTimer.singleShot(50, self._raiseGuiToFront)
            return True
        except Exception as e:
            self._logInfo(f'Error loading experiment data: {e}')
            self._setWorkflowUIEnabled(False)
            return False

    def setUnsavedWork(self, unsaved=True):
        """Update the unsaved-work flag, respecting temporary tracking suspension."""
        unsaved = bool(unsaved)
        if unsaved and self._suspend_unsaved_tracking:
            return
        self.unsaved_work = unsaved

    def _askSaveBeforeClosing(self):
        """Ask user how to proceed when there are unsaved workflow changes."""
        if self._isAskingSaveBeforeClosing:
            return False

        self._isAskingSaveBeforeClosing = True
        msg = widgets_message_box.myMessageBox(wrapText=False, parent=self)
        txt = html_utils.paragraph(
            'There are unsaved workflow changes.<br><br>'
            'Do you want to <b>save them</b> first?'
        )
        try:
            _, discardButton, saveButton = msg.warning(
                self,
                'Unsaved workflow changes',
                txt,
                buttonsTexts=('Cancel', 'Do not save', 'Save')
            )

            if msg.cancel:
                return False

            if msg.clickedButton == saveButton:
                self._onSaveWorkflowTriggered()
                return not self.unsaved_work

            if msg.clickedButton == discardButton:
                return True

            return False
        finally:
            self._isAskingSaveBeforeClosing = False
    
    def closeEvent(self, event):
        """Handle window close event.
        
        Emits the sigClosed signal and prompts to save if there are
        unsaved workflow changes.
        
        Args:
            event: The close event.
        """
        if self._isAskingSaveBeforeClosing:
            event.ignore()
            return

        if self.closeGUI:
            event.ignore()
            return

        if self.unsaved_work and not self._askSaveBeforeClosing():
            event.ignore()
            return

        self.closeGUI = True
        self.sigClosed.emit(self)
        
    def setWindowIcon(self, icon=None):
        """Set the window icon.
        
        Args:
            icon (QIcon, optional): Icon to set. Defaults to embedded icon.ico.
        """
        if icon is None:
            icon = QIcon(":icon.ico")
        super().setWindowIcon(icon)
    
    def setWindowTitle(self, title=None):
        """Set the window title.
        
        Args:
            title (str, optional): Title to set. Defaults to version and 'workflow GUI'.
        """
        if title is None:
            title = f'Cell-ACDC v{self._acdc_version} - workflow GUI'
        super().setWindowTitle(title)

    def _previousWorkflowFiles(self, save_dir):
        """Return the existing files of the workflow saved in `save_dir`.

        These are its ``main.json`` and the card settings files that it
        lists, only those directly in `save_dir` (where `saveWorkflow`
        writes them). Other files of the folder are never included.
        """
        main_json_path = os.path.join(save_dir, 'main.json')
        if not os.path.isfile(main_json_path):
            return []

        files = [main_json_path]
        main_data = load.read_json(
            main_json_path, logger_func=self._logInfo, desc='workflow data'
        )
        cards_data = None
        if isinstance(main_data, dict):
            cards_data = main_data.get('cards')
        if not isinstance(cards_data, dict):
            return files

        save_dir_key = os.path.normcase(os.path.abspath(save_dir))
        extensions = tuple(SUPPORTED_EXTENSIONS_CARD_SETTINGS)
        for card_info in cards_data.values():
            if not isinstance(card_info, dict):
                continue
            save_path = card_info.get('save_path')
            if not isinstance(save_path, str) or not save_path.strip():
                continue
            candidates = self._getCardSavePathCandidates(save_dir, save_path)
            for candidate in candidates:
                candidate_dir = os.path.dirname(os.path.abspath(candidate))
                is_card_file = (
                    candidate.lower().endswith(extensions)
                    and os.path.normcase(candidate_dir) == save_dir_key
                    and os.path.isfile(candidate)
                )
                if is_card_file:
                    files.append(candidate)

        return list(dict.fromkeys(files))

    def _backupExistingWorkflow(self, save_dir, files, max_backups=5):
        """Copy the previous workflow `files` before they are replaced.

        Backups are stored in ``<save_dir>/backups`` as timestamped folders.
        Only the latest ``max_backups`` of these folders are kept (other
        folders in ``backups`` are never removed).
        """
        if not files:
            return

        backups_dir = os.path.join(save_dir, 'backups')
        os.makedirs(backups_dir, exist_ok=True)

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        backup_name = f'workflow_{timestamp}'
        backup_path = os.path.join(backups_dir, backup_name)
        suffix = 1
        while os.path.exists(backup_path):
            backup_name = f'workflow_{timestamp}_{suffix}'
            backup_path = os.path.join(backups_dir, backup_name)
            suffix += 1

        os.makedirs(backup_path, exist_ok=False)
        for file_path in files:
            dst_path = os.path.join(backup_path, os.path.basename(file_path))
            shutil.copy2(file_path, dst_path)

        self._logInfo(f'Created workflow backup: {backup_path}')

        backup_dirs = [
            os.path.join(backups_dir, name)
            for name in os.listdir(backups_dir)
            if re.fullmatch(r'workflow_\d{8}_\d{6}(_\d+)?', name)
            and os.path.isdir(os.path.join(backups_dir, name))
        ]
        backup_dirs.sort(key=os.path.getmtime, reverse=True)
        for old_backup in backup_dirs[max_backups:]:
            try:
                shutil.rmtree(old_backup)
                self._logInfo(f'Removed old workflow backup: {old_backup}')
            except Exception as e:
                self._logInfo(f'Failed to remove old backup {old_backup}: {e}')

    def _readRecentWorkflowPaths(self):
        """Read recent workflow folder paths sorted by latest opened timestamp."""
        if not os.path.exists(recentWorkflowPaths_path):
            return []

        try:
            df = pd.read_csv(recentWorkflowPaths_path, index_col='index')
            if 'opened_last_on' in df.columns:
                df = df.sort_values('opened_last_on', ascending=False)
            return [
                str(path).strip()
                for path in df.get('path', pd.Series(dtype='object')).to_list()
                if str(path).strip()
            ]
        except Exception as e:
            self._logInfo(f'Failed to read recent workflows list: {e}')
            return []

    def _addToRecentWorkflowPaths(self, workflow_path):
        """Insert workflow folder into recent-workflows CSV history."""
        if not workflow_path or not os.path.exists(workflow_path):
            return

        workflow_path = workflow_path.replace('\\', '/')
        if os.path.exists(recentWorkflowPaths_path):
            try:
                df = pd.read_csv(recentWorkflowPaths_path, index_col='index')
                recent_paths = df['path'].to_list()
                if 'opened_last_on' in df.columns:
                    opened_on = df['opened_last_on'].to_list()
                else:
                    opened_on = [None] * len(recent_paths)

                if workflow_path in recent_paths:
                    pop_idx = recent_paths.index(workflow_path)
                    recent_paths.pop(pop_idx)
                    opened_on.pop(pop_idx)

                recent_paths.insert(0, workflow_path)
                opened_on.insert(0, datetime.now())

                # Keep max 40 recent workflow folders.
                if len(recent_paths) > 40:
                    recent_paths.pop(-1)
                    opened_on.pop(-1)
            except Exception:
                recent_paths = [workflow_path]
                opened_on = [datetime.now()]
        else:
            recent_paths = [workflow_path]
            opened_on = [datetime.now()]

        df = pd.DataFrame({
            'path': recent_paths,
            'opened_last_on': pd.Series(opened_on, dtype='datetime64[ns]')
        })
        df.index.name = 'index'
        df.to_csv(recentWorkflowPaths_path)

    def _populateOpenRecentWorkflowsMenu(self):
        """Populate the Open Recent Workflow submenu from CSV history."""
        menu = getattr(self, 'openRecentWorkflowMenu', None)
        if menu is None:
            return

        menu.clear()
        actions = []
        for workflow_path in self._readRecentWorkflowPaths():
            if not os.path.isdir(workflow_path):
                continue

            # Parented to the menu: menu.clear() deletes them at the next show
            action = QAction(workflow_path, menu)
            action.triggered.connect(
                lambda _checked=False, path=workflow_path: self._openRecentWorkflow(path)
            )
            actions.append(action)

        if not actions:
            empty_action = QAction('No recent workflows', menu)
            empty_action.setEnabled(False)
            actions.append(empty_action)

        menu.addActions(actions)

    def _loadWorkflowFromPath(self, save_dir):
        """Load a workflow folder and update the recent-workflows history."""
        if self.verifyWorkflowSaveFiles(save_dir):
            if self.loadWorkflow(save_dir):
                self.loadedWorkflowPath = save_dir
                self._resetHistory()
                self._addToRecentWorkflowPaths(save_dir)
                QTimer.singleShot(50, self._raiseGuiToFront)
                return True
        else:
            self._logInfo(
                'Selected folder is missing expected workflow files. '
                'Please select a valid workflow folder.'
            )

        return False

    def _openRecentWorkflow(self, workflow_path):
        """Open a workflow folder selected from the recent submenu."""
        if not workflow_path:
            return

        with self._lockIoActions():
            if self.unsaved_work and not self._askSaveBeforeClosing():
                return

            if not os.path.isdir(workflow_path):
                self._logInfo(f'Recent workflow path not found: {workflow_path}')
                msg = widgets_message_box.myMessageBox(wrapText=False, parent=self)
                txt = html_utils.paragraph(
                    'The workflow folder below <b>does not exist anymore</b>.'
                )
                msg.warning(
                    self, 'Workflow folder not found', txt,
                    commands=(workflow_path,)
                )
                return

            self._loadWorkflowFromPath(workflow_path)

    def saveWorkflow(self, save_dir):
        """Save the current workflow to disk.

        Creates `save_dir` and writes a `main.json` manifest containing cards
        metadata and connection lines. Each card also saves its own dialog
        content through `dialog.saveContent(path)`.

        Args:
            save_dir (str): Destination folder for workflow files.

        Returns:
            str or None: Path to the written `main.json` file.
        """
        if not self._canSaveWorkflow():
            return None

        os.makedirs(save_dir, exist_ok=True)
        # Remove the files of the previous save (else the cards removed
        # since stay as orphans), never other files of the folder
        previous_files = self._previousWorkflowFiles(save_dir)
        self._backupExistingWorkflow(save_dir, previous_files, max_backups=5)
        for file_path in previous_files:
            os.remove(file_path)
        self.logger.info(f"Saving workflow to: {save_dir}")
        cards_data = {}
        for card_id, proxy in self.dropZone.cards.items():
            card_widget = proxy.widget()
            if card_widget is None:
                continue

            title = getattr(card_widget, 'title', '') or ''
            # Reuse shared helper for filesystem-safe text.
            safe_title = acdc_regex.to_alphanumeric(title).strip('_').lower()
            if not safe_title:
                safe_title = 'card'
            save_filename = f'{card_id}_{safe_title}'
            save_path = os.path.join(save_dir, save_filename)

            dialog = getattr(card_widget, 'dialog', None)
            if dialog is not None and hasattr(dialog, 'saveContent'):
                dialog.saveContent(save_path)

            pos = proxy.pos()
            card_functions = getattr(card_widget, 'functions', None)
            cards_data[str(card_id)] = {
                'kind': title,
                'card_key': getattr(card_functions, 'card_key', None),
                'position': {'x': pos.x(), 'y': pos.y()},
                'preInitWorkflow_res': getattr(card_widget, 'preInitWorkflow_res', None),
                'save_path': save_filename,
            }

        lines_data = [
            {
                'from': {'card_id': start_card_id, 'port': start_idx},
                'to': {'card_id': end_card_id, 'port': end_idx},
            }
            for (start_card_id, start_idx), (end_card_id, end_idx) in self.dropZone.lines
        ]

        main_data = {
            'cards': cards_data,
            'lines': lines_data,
            'selectedExpPaths': self.selectedExpPaths or {},
        }

        main_json_path = os.path.join(save_dir, 'main.json')
        load.write_json(main_data, main_json_path, indent=2)
        self.setUnsavedWork(False)

        return main_json_path

    def _getCardSavePathCandidates(self, save_dir, save_path):
        """Return candidate filesystem paths for a card settings save path."""
        base_path = (
            save_path if os.path.isabs(save_path)
            else os.path.join(save_dir, save_path)
        )

        candidates = [base_path]
        base_path_lower = base_path.lower()
        has_supported_extension = any(
            base_path_lower.endswith(ext)
            for ext in SUPPORTED_EXTENSIONS_CARD_SETTINGS
        )
        if not has_supported_extension:
            for ext in SUPPORTED_EXTENSIONS_CARD_SETTINGS:
                candidates.append(f'{base_path}{ext}')

        # Remove duplicates while preserving order.
        return list(dict.fromkeys(candidates))

    def _findExistingCardSavePath(self, save_dir, save_path):
        """Return the first existing card settings path, if any."""
        candidates = self._getCardSavePathCandidates(save_dir, save_path)
        for candidate in candidates:
            if os.path.exists(candidate):
                return candidate
        return None

    def verifyWorkflowFolderStructure(self, save_dir, require_card_files=True):
        """Verify the workflow save folder structure and manifest schema.

        Args:
            save_dir (str): Folder expected to contain workflow save files.
            require_card_files (bool): If True, verify that each card save file exists.

        Returns:
            tuple: (is_valid, errors, main_data)
                is_valid (bool): True if structure is valid.
                errors (list[str]): Validation errors.
                main_data (dict or None): Parsed main.json if available.
        """
        errors = []
        main_data = None

        if not os.path.isdir(save_dir):
            errors.append(f"Workflow folder not found: {save_dir}")
            return False, errors, main_data

        main_json_path = os.path.join(save_dir, 'main.json')
        if not os.path.exists(main_json_path):
            errors.append(f"Missing workflow manifest: {main_json_path}")
            return False, errors, main_data

        main_data = load.read_json(
            main_json_path, logger_func=self._logInfo, desc='workflow data'
        )
        if not isinstance(main_data, dict):
            errors.append(f"Invalid workflow manifest format: {main_json_path}")
            return False, errors, None

        cards_data = main_data.get('cards')
        lines_data = main_data.get('lines')

        if not isinstance(cards_data, dict):
            errors.append("Invalid 'cards' section in main.json (expected dict).")
        if not isinstance(lines_data, list):
            errors.append("Invalid 'lines' section in main.json (expected list).")

        if isinstance(cards_data, dict):
            for card_id, card_info in cards_data.items():
                if not isinstance(card_info, dict):
                    errors.append(f"Card '{card_id}' entry is invalid (expected dict).")
                    continue

                kind = card_info.get('kind')
                if not isinstance(kind, str) or not kind.strip():
                    errors.append(f"Card '{card_id}' has invalid or missing 'kind'.")

                position = card_info.get('position')
                if not isinstance(position, dict):
                    errors.append(f"Card '{card_id}' has invalid or missing 'position'.")
                else:
                    x = position.get('x')
                    y = position.get('y')
                    if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
                        errors.append(f"Card '{card_id}' position must contain numeric 'x' and 'y'.")

                save_path = card_info.get('save_path')
                if not isinstance(save_path, str) or not save_path.strip():
                    errors.append(f"Card '{card_id}' has invalid or missing 'save_path'.")
                    continue

                if require_card_files:
                    card_save_path = self._findExistingCardSavePath(save_dir, save_path)
                    if card_save_path is None:
                        candidates = self._getCardSavePathCandidates(save_dir, save_path)
                        errors.append(
                            f"Card '{card_id}' save file not found. "
                            f"Tried: {', '.join(candidates)}"
                        )

        if isinstance(lines_data, list):
            for idx, line_info in enumerate(lines_data):
                if not isinstance(line_info, dict):
                    errors.append(f"Line entry at index {idx} is invalid (expected dict).")
                    continue

                from_info = line_info.get('from')
                to_info = line_info.get('to')
                if not isinstance(from_info, dict) or not isinstance(to_info, dict):
                    errors.append(f"Line entry at index {idx} must contain dict 'from' and 'to'.")
                    continue

                for endpoint_name, endpoint in (('from', from_info), ('to', to_info)):
                    if 'card_id' not in endpoint or 'port' not in endpoint:
                        errors.append(
                            f"Line entry at index {idx} endpoint '{endpoint_name}' "
                            "must contain 'card_id' and 'port'."
                        )

        return len(errors) == 0, errors, main_data

    def _resolveWorkflowCardFunctions(self, kind, card_key=None):
        """Resolve saved card type to a sidebar workflow functions object.

        Resolution order:
        1) Stable internal `card_key` (preferred)
        2) Backward-compatible title-based matching
        """
        available_functions = []
        for i in range(self.sidebar.count()):
            item = self.sidebar.item(i)
            functions = item.data(Qt.UserRole)
            if functions is not None:
                available_functions.append(functions)

        if not available_functions:
            return None

        card_key_text = str(card_key or '').strip().lower()
        if card_key_text:
            for functions in available_functions:
                functions_key = str(getattr(functions, 'card_key', '') or '').strip().lower()
                if functions_key and functions_key == card_key_text:
                    return type(functions)()

        kind_text = str(kind or '').strip()
        kind_lower = kind_text.lower()

        # First pass: exact title match.
        for functions in available_functions:
            if getattr(functions, 'title', '') == kind_text:
                return type(functions)()

        # Second pass: support dynamic titles like "image: CH1".
        if ':' in kind_lower:
            prefix = kind_lower.split(':', 1)[0].strip()
            if prefix == 'image':
                for functions in available_functions:
                    title_lower = getattr(functions, 'title', '').lower()
                    if 'image' in title_lower:
                        return type(functions)()
            if prefix in ('segmentation', 'segm'):
                for functions in available_functions:
                    title_lower = getattr(functions, 'title', '').lower()
                    if 'segmentation' in title_lower or 'segm' in title_lower:
                        return type(functions)()

        # Final pass: fuzzy containment.
        for functions in available_functions:
            title = getattr(functions, 'title', '')
            title_lower = title.lower()
            if kind_lower and (kind_lower in title_lower or title_lower in kind_lower):
                return type(functions)()

        return None

    def _clearWorkflow(self):
        """Remove all cards and connections from the current workflow zone."""
        if not hasattr(self, 'dropZone') or self.dropZone is None:
            return
        card_ids = list(self.dropZone.cards.keys())
        for card_id in card_ids:
            proxy = self.dropZone.cards.get(card_id)
            if proxy is None:
                continue
            card_widget = proxy.widget()
            if card_widget is not None:
                self.dropZone.removeCard(card_widget) # also removes connections
        self._refreshWorkflowValidationLabel()

    def loadWorkflow(self, save_dir):
        """Load a saved workflow from disk and restore cards and connections.

        Args:
            save_dir (str): Folder containing `main.json` and per-card files.

        Returns:
            bool: True if loading completed successfully, False otherwise.
        """
        is_valid, errors, main_data = self.verifyWorkflowFolderStructure(
            save_dir, require_card_files=True
        )
        if not is_valid:
            self._logInfo('Invalid workflow folder structure:')
            for error in errors:
                self._logInfo(f' - {error}')
            return False

        cards_data = main_data.get('cards', {})
        lines_data = main_data.get('lines', [])
        saved_selected_paths = main_data.get('selectedExpPaths', {})
        
        # Restore selectedExpPaths and reload data if they exist
        if saved_selected_paths:
            try:
                self.selectedExpPaths = saved_selected_paths
                self.initData()
                self._rebuildSidebarCards(build_widgets=True)
                self.data_loaded = True
                self._setWorkflowUIEnabled(True)
                self._setSaveActionsEnabled(True)
                self._setLoadImagesActionEnabled(True)
            except Exception as e:
                self._logInfo(f'Error restoring experiment data: {e}')
                self._setWorkflowUIEnabled(False)
                return False
        else:
            self.selectedExpPaths = {}
            self.initData()
            self._rebuildSidebarCards(build_widgets=True)
            self.data_loaded = True
            self._setWorkflowUIEnabled(True)
            self._setSaveActionsEnabled(True)
            self._setLoadImagesActionEnabled(True)

        prev_suspend_state = self._suspend_unsaved_tracking
        self._suspend_unsaved_tracking = True
        try:
            self._clearWorkflow()

            saved_to_new_id = {}

            def _sort_key(card_id_text):
                try:
                    return int(card_id_text)
                except Exception:
                    return card_id_text

            for saved_card_id in sorted(cards_data.keys(), key=_sort_key):
                card_info = cards_data[saved_card_id] or {}
                kind = card_info.get('kind', '')
                card_key = card_info.get('card_key', None)
                pre_init_workflow_res = card_info.get('preInitWorkflow_res', None)

                functions = self._resolveWorkflowCardFunctions(kind, card_key=card_key)
                if functions is None:
                    self._logInfo(
                        f"Could not resolve workflow card kind '{kind}'. "
                        f"Skipping card {saved_card_id}."
                    )
                    continue

                position = card_info.get('position', {}) or {}
                x = position.get('x', 0)
                y = position.get('y', 0)

                try:
                    card_widget = workflow_widgets.WorkflowCardZoneWidget(
                        functions,
                        posData=self.posData,
                        zone=self.dropZone,
                        workflowGui=self,
                        logger=self.logger,
                        show_initial_dialog=False,
                        preInitWorkflow_res=pre_init_workflow_res,
                    )
                    self.dropZone.addCard(card_widget, x, y)
                except Exception as e:
                    self._logInfo(f"Failed to create card '{kind}' ({saved_card_id}): {e}")
                    self._logInfo(traceback.format_exc())
                    continue

                new_card_id = getattr(card_widget, 'card_id', None)
                if new_card_id is None:
                    continue

                saved_to_new_id[str(saved_card_id)] = new_card_id

                save_path = card_info.get('save_path')
                if save_path:
                    card_save_path = self._findExistingCardSavePath(save_dir, save_path)
                    dialog = getattr(card_widget, 'dialog', None)
                    try:
                        dialog.loadContent(card_save_path)
                    except Exception as e:
                        self._logInfo(f"Failed to load card content from {card_save_path}: {e}")
                        self._logInfo(traceback.format_exc())

            for line_info in lines_data:
                from_info = (line_info or {}).get('from', {}) or {}
                to_info = (line_info or {}).get('to', {}) or {}

                saved_from_id = str(from_info.get('card_id'))
                saved_to_id = str(to_info.get('card_id'))
                new_from_id = saved_to_new_id.get(saved_from_id)
                new_to_id = saved_to_new_id.get(saved_to_id)

                if new_from_id is None or new_to_id is None:
                    continue

                from_port = from_info.get('port', 0)
                to_port = to_info.get('port', 0)

                try:
                    from_port = int(from_port)
                    to_port = int(to_port)
                except Exception:
                    continue

                start_proxy = self.dropZone.cards.get(new_from_id)
                end_proxy = self.dropZone.cards.get(new_to_id)
                if start_proxy is None or end_proxy is None:
                    continue

                start_card = start_proxy.widget()
                end_card = end_proxy.widget()
                if start_card is None or end_card is None:
                    continue

                self.dropZone.createConnection(
                    start_card,
                    True,
                    from_port,
                    end_card,
                    False,
                    to_port,
                )
        finally:
            self._suspend_unsaved_tracking = prev_suspend_state

        self._notifyDialogsNewImageLoaded()
        # Re-apply connector colors once all post-load updates have completed.
        for proxy in self.dropZone.cards.values():
            card = proxy.widget()
            if card is not None and hasattr(card, 'refreshPortColors'):
                card.refreshPortColors()
        self._setSaveActionsEnabled(True)
        self.setUnsavedWork(False)
        self._refreshWorkflowValidationLabel()
        return True
    
    def verifyWorkflowSaveFiles(self, save_dir):
        """Verify that all expected card save files exist in the workflow folder.

        Args:
            save_dir (str): Folder containing `main.json` and per-card files.   
            
        Returns:
            bool: True if all expected card files exist, False otherwise.
        """
        main_json_path = os.path.join(save_dir, 'main.json')
        if not os.path.exists(main_json_path):
            self._logInfo(f"Workflow manifest not found: {main_json_path}")
            return False

        main_data = load.read_json(
            main_json_path, logger_func=self._logInfo, desc='workflow data'
        )
        if not isinstance(main_data, dict):
            self._logInfo(f"Invalid workflow manifest format: {main_json_path}")
            return False

        cards_data = main_data.get('cards')
        if not isinstance(cards_data, dict):
            self._logInfo("Invalid 'cards' section in main.json (expected dict).")
            return False

        all_files_exist = True
        for card_id, card_info in cards_data.items():
            save_path = card_info.get('save_path')
            if not isinstance(save_path, str) or not save_path.strip():
                self._logInfo(f"Card '{card_id}' has invalid or missing 'save_path'.")
                all_files_exist = False
                continue

            card_save_path = self._findExistingCardSavePath(save_dir, save_path)
            if card_save_path is None:
                candidates = self._getCardSavePathCandidates(save_dir, save_path)
                self._logInfo(
                    f"Card '{card_id}' save file not found. "
                    f"Tried: {', '.join(candidates)}"
                )
                all_files_exist = False

        return all_files_exist

    def _getCardOptionalInputIndices(self, card_widget):
        """Return optional input indices declared by the card dialog.

        Supported ``dialog.optional_inputs_n`` values:
        - missing/None: no optional inputs
        - bool: apply value to all inputs (True=all optional, False=none)
        - dict[int, bool]: per-input optional flags

        Parsing is intentionally permissive: malformed dict entries are skipped.
        """
        dialog = getattr(card_widget, 'dialog', None)
        optional_inputs_n = getattr(dialog, 'optional_inputs_n', None)
        n_inputs = len(getattr(card_widget, 'input_circles', []))
        if n_inputs <= 0:
            return set()

        if optional_inputs_n is None:
            return set()

        if isinstance(optional_inputs_n, bool):
            return set(range(n_inputs)) if optional_inputs_n else set()

        return set(
            idx for idx, is_optional in (optional_inputs_n or {}).items()
            if is_optional and isinstance(idx, int) and (0 <= idx < n_inputs)
        )

    def _formatCardLabel(self, card_id):
        """Return a short human-readable card label."""
        proxy = self.dropZone.cards.get(card_id) if hasattr(self, 'dropZone') else None
        card = proxy.widget() if proxy is not None else None
        title = getattr(card, 'title', '') if card is not None else ''
        if title:
            return f"ID={card_id} ('{title}')"
        return f"ID={card_id}"

    def _analyzeWorkflowGraphIssues(self):
        """Analyze workflow graph and return errors plus issue targets.

        Returns:
            tuple: (errors, issue_card_ids, issue_line_keys)
        """
        errors = []
        issue_card_ids = set()
        issue_line_keys = []

        if not hasattr(self, 'dropZone') or self.dropZone is None:
            return errors, issue_card_ids, issue_line_keys

        card_ids = set(self.dropZone.cards.keys())
        incoming_by_card = {card_id: set() for card_id in card_ids}
        adjacency = {card_id: set() for card_id in card_ids}

        for line_data in self.dropZone.lines:
            (from_card_id, _from_port), (to_card_id, to_port) = line_data
            if to_card_id in incoming_by_card:
                incoming_by_card[to_card_id].add(to_port)
            if from_card_id in adjacency and to_card_id in adjacency:
                adjacency[from_card_id].add(to_card_id)

        for card_id in card_ids:
            proxy = self.dropZone.cards.get(card_id)
            card_widget = proxy.widget() if proxy is not None else None
            if card_widget is None:
                continue

            invalid_value = getattr(card_widget, '_invalid_selection_value', None)
            if getattr(card_widget, '_has_invalid_selection', False) and invalid_value:
                errors.append(
                    f"Card {self._formatCardLabel(card_id)} has invalid configuration: {invalid_value}."
                )

            n_inputs = len(getattr(card_widget, 'input_circles', []))
            if n_inputs <= 0:
                continue

            optional_indices = self._getCardOptionalInputIndices(card_widget)
            connected_inputs = incoming_by_card.get(card_id, set())

            missing_required = [
                idx for idx in range(n_inputs)
                if idx not in connected_inputs and idx not in optional_indices
            ]
            if not missing_required:
                continue

            missing_ports = ', '.join(str(idx + 1) for idx in missing_required)
            errors.append(
                f"Card {self._formatCardLabel(card_id)} has missing required input port(s): {missing_ports}."
            )
            issue_card_ids.add(card_id)

        for line_data in self.dropZone.lines:
            (from_card_id, from_port), (to_card_id, to_port) = line_data

            from_proxy = self.dropZone.cards.get(from_card_id)
            to_proxy = self.dropZone.cards.get(to_card_id)
            from_card = from_proxy.widget() if from_proxy is not None else None
            to_card = to_proxy.widget() if to_proxy is not None else None
            if from_card is None or to_card is None:
                continue

            output_type = from_card.output_types.get(from_port)
            input_type_accepted = to_card._getDialogInputTypesAccepted().get(to_port)
            if self.dropZone._areTypesCompatible(output_type, input_type_accepted):
                continue

            errors.append(
                'Type mismatch: '
                f"{self._formatCardLabel(from_card_id)} output {from_port + 1} "
                f"(type={output_type}) -> "
                f"{self._formatCardLabel(to_card_id)} input {to_port + 1} "
                f"(accepts={input_type_accepted})."
            )
            issue_line_keys.append(line_data)
            issue_card_ids.add(from_card_id)
            issue_card_ids.add(to_card_id)

        for card_id in card_ids:
            proxy = self.dropZone.cards.get(card_id)
            card_widget = proxy.widget() if proxy is not None else None
            if card_widget is None:
                continue
            dialog = getattr(card_widget, 'dialog', None)
            if dialog is not None and hasattr(dialog, 'hasInvalidContent') and dialog.hasInvalidContent():
                errors.append(
                    f"{self._formatCardLabel(card_id)} has stale feature selections. "
                    "Update or remove the highlighted metrics."
                )
                issue_card_ids.add(card_id)

        visit_state = {card_id: 0 for card_id in card_ids}  # 0=unvisited, 1=visiting, 2=done
        recursion_stack = []
        found_cycles = []
        seen_cycle_signatures = set()

        def _dfs(card_id):
            visit_state[card_id] = 1
            recursion_stack.append(card_id)

            for downstream_id in adjacency.get(card_id, ()):
                state = visit_state.get(downstream_id, 2)
                if state == 0:
                    _dfs(downstream_id)
                elif state == 1:
                    try:
                        start_idx = recursion_stack.index(downstream_id)
                    except ValueError:
                        start_idx = 0
                    cycle = recursion_stack[start_idx:] + [downstream_id]
                    signature = tuple(cycle)
                    if signature not in seen_cycle_signatures:
                        seen_cycle_signatures.add(signature)
                        found_cycles.append(cycle)

            recursion_stack.pop()
            visit_state[card_id] = 2

        for card_id in card_ids:
            if visit_state[card_id] == 0:
                _dfs(card_id)

        for cycle in found_cycles:
            cycle_labels = ' -> '.join(self._formatCardLabel(card_id) for card_id in cycle)
            errors.append(f"Workflow loop detected: {cycle_labels}.")
            issue_card_ids.update(cycle)

        return errors, issue_card_ids, issue_line_keys

    def validateWorkflowGraph(self, log_errors=True):
        """Validate workflow graph for required inputs, type mismatches, and cycles.

        Returns:
            tuple: (is_valid, errors)
                is_valid (bool): True when no validation issue was found.
                errors (list[str]): Human-readable validation messages.
        """
        errors, _issue_card_ids, _issue_line_keys = self._analyzeWorkflowGraphIssues()
        is_valid = len(errors) == 0
        if (not is_valid) and log_errors:
            self._logInfo('Workflow validation failed:')
            for error in errors:
                self._logInfo(f' - {error}')

        return is_valid, errors

    def _showWorkflowValidationErrors(self, errors):
        """Show workflow validation errors in a compact warning dialog."""
        if not errors:
            return

        max_errors_to_show = 12
        visible_errors = errors[:max_errors_to_show]
        bullet_list = '<br>'.join(
            f'- {html.escape(error)}' for error in visible_errors
        )
        hidden_count = max(0, len(errors) - len(visible_errors))
        suffix = '' if hidden_count == 0 else f'<br>... and {hidden_count} more issue(s).'
        txt = html_utils.paragraph(
            'Workflow validation issues:<br><br>'
            f'{bullet_list}{suffix}'
        )
        previous_msg = getattr(self, '_validationErrorsMsgBox', None)
        if previous_msg is not None:
            try:
                previous_msg.close()
            except Exception:
                # Already closed and deleted (WA_DeleteOnClose)
                pass

        # Non-blocking, as before: the cards with issues blink behind it
        msg = widgets_message_box.myMessageBox(wrapText=False, parent=self)
        msg.setAttribute(Qt.WA_DeleteOnClose, True)
        msg.warning(self, 'Invalid workflow', txt, showDialog=False)
        self._validationErrorsMsgBox = msg
        msg.show()
        msg.raise_()
        msg.activateWindow()

    def _onNewWorkflowTriggered(self):
        """Load experiment data and create a new workflow."""
        with self._lockIoActions():
            # check for unsaved work before clearing
            if self.unsaved_work and not self._askSaveBeforeClosing():
                return
            
            # Load experiment data first
            if not self._loadExperimentData():
                return
            
            self._clearWorkflow()
            self.loadedWorkflowPath = None
            self.setUnsavedWork(False)
            self._resetHistory()
            self._logInfo('Created new empty workflow.')

    def _onLoadWorkflowTriggered(self):
        """Prompt for a workflow folder and load it."""
        with self._lockIoActions():
            save_dir = self.selectSaveFolder(save=False)
            if save_dir is None:
                return

            self._loadWorkflowFromPath(save_dir)

    def _onSaveWorkflowAsTriggered(self):
        """Prompt for a destination and save the workflow there."""
        # Qt5 triggers disabled actions too (disabled until data is loaded)
        if not self.data_loaded:
            return

        with self._lockIoActions():
            if not self._canSaveWorkflow():
                return

            save_dir = self.selectSaveFolder(save=True)
            if not save_dir:
                return

            main_json_path = self.saveWorkflow(save_dir)
            if main_json_path is not None:
                self.loadedWorkflowPath = save_dir
                self._addToRecentWorkflowPaths(save_dir)

    def _onSaveWorkflowTriggered(self):
        """Save to current workflow path or prompt if not yet set."""
        # Qt5 triggers disabled actions too (disabled until data is loaded)
        if not self.data_loaded:
            return

        with self._lockIoActions():
            if not self._canSaveWorkflow():
                return

            if self.loadedWorkflowPath is None:
                self._onSaveWorkflowAsTriggered()
                return

            main_json_path = self.saveWorkflow(self.loadedWorkflowPath)
            if main_json_path is not None:
                self._addToRecentWorkflowPaths(self.loadedWorkflowPath)

    def _onLoadImagesTriggered(self):
        """Load or change experiment data."""
        with self._lockIoActions():
            self._loadExperimentData()
        
    # handle key press events for shortcuts
    def keyPressEvent(self, event):
        """Handle keyboard shortcuts.
        
        In debug mode, pressing 'Q' prints the workflow connection data.
        
        Args:
            event: The key event.
        """
        if event.key() == Qt.Key_Q and self.debug:
            # print each curr_input_types for each card in the workflow if dialog has attr
            import pdb; pdb.set_trace()

        super().keyPressEvent(event)
        
    def selectSaveFolder(self, save=True):
        """Select workflow folder.

        For saving, first select a parent folder and then ask for the workflow
        subfolder name using the existing filename dialog.
        """
        os.makedirs(workflow_default_save_folderpath, exist_ok=True)
        base_dir = dialogs_file_selection.get_existing_directory(
            parent=self,
            caption=(
                'Select parent folder where to save the workflow'
                if save else 'Select workflow folder to load'
            ),
            basedir=workflow_default_save_folderpath,
            allow_images_path=False,
        )

        if not base_dir:
            return None

        if not save:
            return base_dir

        existing_names = [
            name
            for name in os.listdir(base_dir)
            if os.path.isdir(os.path.join(base_dir, name))
        ]

        name_win = dialogs_file_selection.filenameDialog(
            basename='',
            ext='',
            title='Save workflow',
            hintText='Insert a name for the workflow folder:',
            existingNames=existing_names,
            defaultEntry='workflow',
            allowEmpty=False,
            parent=self,
        )
        name_win.exec_()
        if name_win.cancel:
            return None
        
        path = os.path.join(base_dir, name_win.entryText)
        # check if path is empty
        # if os.path.exists(path) and os.listdir(path):
        #     msg = widgets.myMessageBox(wrapText=False, parent=self)
        #     txt = (
        #         f"The folder <br>'{path}'<br>already exists and is not empty. "
        #         "Saving the workflow here may overwrite existing files. "
        #         "Do you want to proceed?"
        #     )
        #     _, noButton, yesButton = msg.warning(
        #         self, 'Folder not empty', txt, 
        #         buttonsTexts=('No', 'Yes'),
        #     )
        #     if msg.cancel or msg.clickedButton == noButton:
        #         return None
        return path
