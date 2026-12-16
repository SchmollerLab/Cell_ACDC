"""Main window of the workflow GUI (`WorkflowGui`): card sidebar,
canvas, toolbar and menus; saving, loading and validating workflows.
"""
from qtpy.QtGui import QIcon, QGuiApplication
from qtpy.QtWidgets import (
    QMainWindow, QWidget, QHBoxLayout, QListWidgetItem, QLabel, QVBoxLayout,
    QSizePolicy, QPlainTextEdit, QAbstractItemView, QAction,
    QPushButton, QDockWidget, QApplication,
)
from qtpy.QtCore import Signal, Qt, QTimer, QThread, QSettings

import os
import re
import html
import shutil
import copy
import tempfile
import logging
import traceback
from collections import deque
from contextlib import contextmanager
from datetime import datetime

from cellacdc import load, qutils, html_utils, acdc_regex
from cellacdc import workflow_default_save_folderpath, recentWorkflowPaths_path
from cellacdc.myutils import app_info, filesystem
from cellacdc.service import model_execution
from cellacdc.shared.dialogs import (
    file_selection as dialogs_file_selection, generic as dialogs_generic,
)
from cellacdc.shared.widgets import (
    message_box as widgets_message_box,
    toolbars as widgets_toolbars,
)
from . import cards as workflow_cards
from . import data_types as workflow_data_types
from . import preview as workflow_preview
from . import widgets as workflow_widgets
from . import workers as workflow_workers
from .dialogs import metadata as workflow_dialogs_metadata
from .execution import data as workflow_execution_data
from .execution import engine as workflow_execution_engine
from .execution import metadata as workflow_execution_metadata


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

    workflow_cards.SaveImageFunctions(),
    workflow_cards.SaveSegmentationFunctions(),

    workflow_cards.PreviewFunctions(),
]

# Sidebar group of each card (`card_key`), other cards go to 'Other'
_SIDEBAR_GROUPS = {
    'input_image': 'Inputs',
    'input_segmentation': 'Inputs',
    'combine_channels': 'Image processing',
    'preprocess_image': 'Image processing',
    'zstack_manipulation': 'Image processing',
    'crop_images': 'Image processing',
    'segment': 'Segmentation',
    'track': 'Segmentation',
    'postprocess_segmentation': 'Segmentation',
    'set_measurements': 'Measurements',
    'save_image': 'Save',
    'save_segmentation': 'Save',
    'preview': 'Preview',
}


def _savedCardIdSortKey(card_id):
    """Numeric order of saved card IDs ('10' after '9'); IDs of edited
    main.json files that are not numbers sort as text."""
    try:
        return int(card_id)
    except ValueError:
        return card_id


def _upstreamFirst(lines_data):
    """The connections of `lines_data` (main.json entries) with those into
    a card before those out of it: a card outputs the sizes of its input,
    the dialogs downstream adapt their content to it (z-slice lowered to
    the maximum of an unconnected card). Cycles keep their order."""
    ordered, pending = [], list(lines_data)
    while pending:
        targets = {str(line['to']['card_id']) for line in pending}
        ready = [
            line for line in pending
            if str(line['from']['card_id']) not in targets
        ] or pending
        ordered.extend(ready)
        pending = [line for line in pending if line not in ready]
    return ordered


class WorkflowGui(QMainWindow):
    """Main window of the workflow editor.

    Cards are dragged from the sidebar onto the canvas (`dropZone`),
    connected by clicking an output circle and an input circle, and
    configured in their dialog.

    Args:
        parent (QWidget): Parent widget (optional).
        version (str): GUI version string (optional).

    Attributes:
        data (list): Images folder of each loaded Position.
        preview (preview.WorkflowPreview): Previews of the card outputs
            and their result cache.
        posData: The first Position's data (sizes and defaults of the
            dialogs).
        img_channels (list): Image channels that every Position has, in
            the order of the first Position.
        segm_channels (list): Segmentation end names that every Position
            has, in the order of the first Position.
        img_channels_any_pos, segm_channels_any_pos (list): The image
            channels and segmentation end names of any Position (the names
            that the Save cards warn about).
        positionsMetadata (list): `execution.metadata.PositionMetadata`
            of each loaded Position (metadata.csv and file headers): the
            prompt after loading, "Metadata of the Positions..." and the
            validation of the workflow on every Position.
        sidebar (WorkflowSidebar): The available cards.
        dropZone (WorkflowZone): The canvas.

    Signals:
        sigClosed(object): Emitted when the window is closed.
    """
    sigClosed = Signal(object)

    def __init__(self, parent=None, version=None):
        super().__init__(parent)

        self._version = version
        self.closeGUI = False
        self.selectedExpPaths = None
        # Folders of the loaded workflow that could not be loaded ('Continue
        # without images'): saved again until other folders are selected
        self._unloadedExpPaths = {}
        self.loadedWorkflowPath = None
        self.unsaved_work = False
        # The canvas is being rebuilt (undo/redo, loading a workflow): its
        # edits are neither user changes nor undo steps
        self._history_restoring = False
        self._isAskingSaveBeforeClosing = False
        self._undo_stack = deque(maxlen=100)
        self._redo_stack = []
        # Counts the undo steps (the stack is capped: its length stops)
        self._undo_steps_registered = 0
        self._io_actions_lock_depth = 0
        self._validationErrorsMsgBox = None
        self.data_loaded = False
        self.data = []
        self.positionsMetadata = []
        self._positionsMetadataDialog = None
        # (positionsMetadata, workflow state, issues) of the last
        # `_workflowMetadataIssues`
        self._metadataIssuesCache = None
        # The running workflow (`_startWorkflowRun`), else None
        self._runExecution = None
        self._runThread = None
        self._runWorker = None
        self._runAborted = False

        self.setAcceptDrops(True)

    def initData(self):
        """Load the Positions of `self.selectedExpPaths` and the channels
        and segmentation files that all of them have, in the order of the
        first Position, and those of any Position (the data loaded before is
        replaced only once every Position is loaded).

        Only the first Position is loaded (`_loadFirstPosition`): it gives
        the sizes and defaults of the dialogs, the others are only needed
        to run the workflow. The metadata of every Position is read from
        its metadata.csv and file headers (`positionsMetadata`)."""
        images_paths = [
            os.path.join(path, pos, 'Images')
            for path, positions in self.selectedExpPaths.items()
            for pos in positions
        ]
        firstPosData = None
        img_channels, segm_channels = [], []
        # dict: ordered union
        img_channels_any_pos, segm_channels_any_pos = {}, {}
        for images_path in images_paths:
            self.logger.info(f'Loading data from {images_path}')
            basename, chNames = filesystem.getBasenameAndChNames(images_path)
            segm_endnames = load.get_endnames(
                basename, load.get_segm_files(images_path)
            )
            img_channels_any_pos.update(dict.fromkeys(chNames))
            segm_channels_any_pos.update(dict.fromkeys(segm_endnames))
            if firstPosData is None:
                firstPosData = self._loadFirstPosition(images_path)
                img_channels = list(chNames)
                # dict: an old segm.npy next to its .npz has the same end name
                segm_channels = list(dict.fromkeys(segm_endnames))
                continue

            img_channels = [ch for ch in img_channels if ch in chNames]
            segm_channels = [
                endname for endname in segm_channels
                if endname in segm_endnames
            ]

        self.data, self.posData = images_paths, firstPosData
        self.img_channels, self.segm_channels = img_channels, segm_channels
        self.img_channels_any_pos = list(img_channels_any_pos)
        self.segm_channels_any_pos = list(segm_channels_any_pos)
        self.positionsMetadata = workflow_execution_metadata.collect(images_paths)

    def _loadFirstPosition(self, images_path):
        """posData of the Position in `images_path`, loaded as the
        segmentation module loads its first Position: its first channel
        file (`execution.data.first_channel_file`), the image (its shape
        gives SizeY/SizeX and, without metadata.csv, SizeT/SizeZ), the
        metadata and the data prep files. The pixels are not kept
        (`img_data` and `dset` are None).

        Raises:
            FileNotFoundError: The Position has no channel file.
        """
        filePath, chName = workflow_execution_data.first_channel_file(images_path)
        # No QParent: loading errors are raised (`_setExperimentData` reports
        # them) instead of shown in a prompt that loading would ignore
        posData = load.loadData(filePath, chName)
        posData.getBasenameAndChNames()
        posData.buildPaths()
        posData.loadImgData()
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
        # Only `img_data_shape` is used: the pixels would stay in memory
        # while the window is open
        posData.img_data = None
        posData.dset = None
        return posData

    def _rebuildSidebarCards(self, build_widgets):
        """Fill the sidebar with the cards of `FUNCTIONS_TO_ADD` by group
        (the first group expanded).

        Args:
            build_widgets (bool): If True the cards show the preview of their
                dialog, else they are text items (before data is loaded).
        """
        self.sidebar.clear()
        groups = {}
        for functions in FUNCTIONS_TO_ADD:
            group_name = _SIDEBAR_GROUPS.get(functions.card_key, 'Other')
            groups.setdefault(group_name, []).append(functions)

        for idx, (group_name, group_functions) in enumerate(groups.items()):
            self.sidebar.addGroupHeader(group_name, expanded=(idx == 0))
            for functions in group_functions:
                item = QListWidgetItem()
                item.setData(Qt.UserRole, functions)
                self.sidebar.addItem(item)
                self.sidebar.registerGroupItem(group_name, item)
                if not build_widgets:
                    item.setText(functions.title)
                    continue

                # The item widget shows the title and the preview
                card_widget = workflow_widgets.WorkflowCardListWidget(
                    functions, parent=self, posData=self.posData
                )
                item.setSizeHint(card_widget.sizeHint())
                self.sidebar.setItemWidget(item, card_widget)

    def _onWorkflowInfoTriggered(self):
        """Show short usage instructions and the cards of the workflow GUI."""
        lines = [
            'Quick guide',
            '',
            '- Start by creating a new workflow file or loading an existing one. (Ctrl+N/Ctrl+O)',
            '- Change loaded experiment data with the "Open New Image Folder..." action.',
            '- Drag cards from the sidebar into the workflow area.',
            '- Make connections by clicking an output circle, then an input circle.',
            '- Open the settings of a card by double-clicking it, right-click it for more actions.',
            '- Remove a connection by right-clicking its arrow.',
            '- Connect every output: the results are saved by the "Save" cards.',
            '- Run the workflow on its Positions with "Run workflow..." (Ctrl+R),',
            '  or without the GUI with acdc -p <workflow folder>/workflow.ini.',
            '',
            'Cards',
        ]
        for functions in FUNCTIONS_TO_ADD:
            # First line of the card class docstring
            doc = (type(functions).__doc__ or '').strip()
            info = (
                doc.splitlines()[0] if doc
                else 'Configure this card and connect it within the workflow.'
            )
            lines.append(f'- {functions.title}: {info}')

        txt = html.escape('\n'.join(lines)).replace('\n', '<br>')
        msg = widgets_message_box.myMessageBox(wrapText=False, parent=self)
        msg.information(self, 'Workflow help', html_utils.paragraph(txt))

    def _onAboutCellAcdcTriggered(self):
        """Show the standard Cell-ACDC About dialog."""
        from cellacdc.help import about

        self.aboutWin = about.QDialogAbout(parent=self)
        self.aboutWin.show()

    def addDroppedCard(self, card: str, x: int, y: int):
        """Add a card of the type titled `card` (dropped from the sidebar)
        to the canvas at (x, y). The first OK of its dialog is the undo
        step that adds it."""
        sidebar_functions = next(
            functions for functions in FUNCTIONS_TO_ADD
            if functions.title == card
        )
        # A new functions object per card: cards share no state or signals
        card_widget = workflow_widgets.WorkflowCardZoneWidget(
            type(sidebar_functions)(), posData=self.posData,
            zone=self.dropZone, workflowGui=self, logger=self.logger
        )
        if card_widget._creation_aborted:
            return

        self.dropZone.addCard(card_widget, x, y)
        self._refreshWorkflowValidationLabel()
        # Its first dialog is open: in the snapshot once confirmed
        self.preview.updateCardMarks()

    def _createToolbarIoLegend(self):
        """Create a compact legend for I/O port circle colors and the cache
        marks of the cards in the toolbar."""
        legend_widget = QWidget(self)
        legend_layout = QHBoxLayout(legend_widget)
        legend_layout.setContentsMargins(6, 0, 0, 0)
        legend_layout.setSpacing(8)
        legend_layout.addWidget(QLabel('I/O:', legend_widget))

        legend_items = (
            (workflow_data_types.WfSegmDC(), 'segm.'),
            (workflow_data_types.WfImageDC(), 'image'),
            (workflow_data_types.WfMetricsDC(), 'metrics'),
        )
        for data_class, text in legend_items:
            circle = QLabel(legend_widget)
            circle.setFixedSize(12, 12)
            circle.setStyleSheet(
                "QLabel {"
                "border: 2px solid %s;"
                "border-radius: 6px;"
                "background-color: transparent;"
                "}" % data_class.color
            )
            legend_layout.addWidget(circle)
            legend_layout.addWidget(QLabel(text, legend_widget))

        cacheLabel = QLabel('Preview:', legend_widget)
        cacheLabel.setToolTip(
            'Cache state of the cards on the preview\n'
            'Position (details in the tool tip of each card)'
        )
        legend_layout.addSpacing(8)
        legend_layout.addWidget(cacheLabel)
        for text, color in workflow_widgets.NODE_MARKS.values():
            mark = QLabel(legend_widget)
            mark.setFixedSize(10, 10)
            mark.setStyleSheet(
                "QLabel {"
                "border: 2px solid %s;"
                "border-radius: 5px;"
                "background-color: %s;"
                "}" % (
                    color or workflow_widgets.NODE_MARK_RING_COLOR,
                    color or 'transparent'
                )
            )
            legend_layout.addWidget(mark)
            legend_layout.addWidget(QLabel(text, legend_widget))

        return legend_widget

    def _refreshWorkflowValidationLabel(self):
        """Show the number of workflow issues (else of warnings, which do
        not block runs) on the toolbar button."""
        is_valid, errors = self.validateWorkflowGraph(log_errors=False)
        warnings = self._workflowWarnings() if is_valid else []
        if warnings:
            text, color = f'{len(warnings)} warning(s) in Workflow', '#b8860b'
        elif is_valid:
            text, color = 'Looking good!', '#1f7a1f'
        else:
            text, color = f'{len(errors)} issue(s) in Workflow', '#b22222'
        self.validationStatusLabel.setText(text)
        self.validationStatusLabel.setStyleSheet(
            f'QPushButton {{ color: {color}; font-weight: bold; }}'
        )

    def _onValidationStatusLabelClicked(self):
        """Re-run validation and show current issues when toolbar label is clicked."""
        self._checkWorkflowIssues()

    def _checkWorkflowIssues(self, showWarnings=True):
        """Validate the workflow; show and highlight its issues (with
        `showWarnings` also its warnings, which do not block runs). Return
        True if it has no issues. The metadata of the Positions is read
        again: the user may have fixed the files as the issues say (if it
        changed, the preview loads its Position again and an open table of
        the metadata is shown again)."""
        old_records = self.positionsMetadata
        self.positionsMetadata = workflow_execution_metadata.collect(self.data)
        if self.positionsMetadata != old_records:
            self.preview.workflowChanged()
            if self._positionsMetadataDialog is not None:
                self._showPositionsMetadata()
        is_valid, errors = self.validateWorkflowGraph(log_errors=True)
        warnings = self._workflowWarnings() if showWarnings else []
        self._refreshWorkflowValidationLabel()
        if not is_valid:
            _errors, issue_card_ids, issue_line_keys = self._analyzeWorkflowGraphIssues()
            self._highlightWorkflowIssues(issue_card_ids, issue_line_keys)
        if errors or warnings:
            self._showWorkflowValidationErrors(errors, warnings)
        return is_valid

    def _highlightWorkflowIssues(self, issue_card_ids, issue_line_keys):
        """Blink cards, settings buttons and invalid connections after validation."""
        self.dropZone.clearConnectionErrorHighlights()

        for card_id in sorted(issue_card_ids):
            proxy = self.dropZone.cards[card_id]
            card_widget = proxy.widget()
            for widget in (card_widget, card_widget.settingsButton):
                # Parented to the widget: a card deleted while blinking
                # takes the timers along (a slot styling a deleted widget
                # aborts the app)
                blinker = qutils.QControlBlink(
                    widget, duration_ms=2200, qparent=widget
                )
                blinker.start()
                widget._workflow_issue_blinker = blinker

            # Bring problematic card into view to make issues easier to locate.
            self.dropZone.ensureVisible(proxy)

        self.dropZone.highlightConnectionKeys(issue_line_keys, duration_ms=2200)

    def setupUI(self):
        """Build the toolbar, menus, card sidebar, canvas and log panel."""
        folder_toolbar = widgets_toolbars.ToolBar("File", parent=self)

        self.newAction = QAction(
            QIcon(":file-new.svg"), "&New workflow file...", self
        )
        self.newAction.setShortcut('Ctrl+N')
        self.newAction.triggered.connect(self._onNewWorkflowTriggered)

        self.loadWorkflowAction = QAction(
            QIcon(":file-open.svg"), "&Load Workflow...", self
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
            QIcon(":folder-open.svg"), "Open New Image Folder...", self
        )
        self.openImagesAction.triggered.connect(self._onLoadImagesTriggered)

        self.positionsMetadataAction = QAction(
            'Metadata of the Positions...', self
        )
        self.positionsMetadataAction.triggered.connect(
            self._showPositionsMetadata
        )

        self.runAction = QAction(
            QIcon(":cog_play.svg"), "&Run workflow...", self
        )
        self.runAction.setShortcut('Ctrl+R')
        self.runAction.setToolTip(
            'Run the saved workflow on its Positions (Ctrl+R)'
        )
        self.runAction.triggered.connect(self._onRunWorkflowTriggered)

        self.infoAction = QAction(
            QIcon(":info.svg"), "Workflow &Info", self
        )
        self.infoAction.setToolTip('Show brief workflow usage help')
        self.infoAction.triggered.connect(self._onWorkflowInfoTriggered)

        self.openLogFileLocationAction = QAction('Show log files...', self)
        self.openLogFileLocationAction.triggered.connect(
            lambda: filesystem.showInExplorer(self.logs_path)
        )

        self.aboutAction = QAction('About Cell-ACDC', self)
        self.aboutAction.triggered.connect(self._onAboutCellAcdcTriggered)

        self.undoAction = QAction(QIcon(':undo.svg'), 'Undo', self)
        self.undoAction.setShortcut('Ctrl+Z')
        self.undoAction.triggered.connect(self._onUndoTriggered)

        self.redoAction = QAction(QIcon(':redo.svg'), 'Redo', self)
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
        fileMenu.addAction(self.positionsMetadataAction)
        fileMenu.addSeparator()
        fileMenu.addAction(self.runAction)

        helpMenu = menuBar.addMenu('&Help')
        helpMenu.addAction(self.infoAction)
        helpMenu.addAction(self.openLogFileLocationAction)
        helpMenu.addSeparator()
        helpMenu.addAction(self.aboutAction)

        # Populate recent workflow entries only when opening the submenu.
        self.openRecentWorkflowMenu.aboutToShow.connect(
            self._populateOpenRecentWorkflowsMenu
        )

        folder_toolbar.addActions([
            self.newAction, self.loadWorkflowAction, self.saveAction,
            self.saveNewAction, self.openImagesAction, self.runAction,
            self.infoAction, self.undoAction, self.redoAction,
        ])
        folder_toolbar.addSeparator()
        # Text and color set by _refreshWorkflowValidationLabel
        self.validationStatusLabel = QPushButton(self)
        self.validationStatusLabel.setCursor(Qt.PointingHandCursor)
        self.validationStatusLabel.setToolTip('Click to show workflow validation issues')
        self.validationStatusLabel.clicked.connect(self._onValidationStatusLabelClicked)
        folder_toolbar.addWidget(self.validationStatusLabel)
        folder_toolbar.addSeparator()
        folder_toolbar.addWidget(self._createToolbarIoLegend())
        self._updateIoActionsEnabledState()
        self._updateUndoRedoActions()

        self.addToolBar(folder_toolbar)

        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)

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

        self.mainPanel = QWidget()
        self.mainPanel.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        mainLayout = QVBoxLayout(self.mainPanel)

        self.dropZone = workflow_widgets.WorkflowZone(logger=self.logger, parent=self)
        self.dropZone.sigItemDropped.connect(self.addDroppedCard)
        self.preview = workflow_preview.WorkflowPreview(self)
        mainLayout.addWidget(self.dropZone)

        mainLayout.addWidget(QLabel('Logs'))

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
        self._setWorkflowUIEnabled(False)
        self._refreshWorkflowValidationLabel()

        # Set window size based on screen resolution
        screen = QGuiApplication.primaryScreen().availableGeometry()
        width = int(screen.width() * 0.8)
        height = int(screen.height() * 0.8)
        self.setGeometry((screen.width() - width) // 2, (screen.height() - height) // 2, width, height)
        # Size and position of the last session (saved in closeEvent)
        geometry = QSettings('schmollerlab', 'acdc_workflow').value('geometry')
        if geometry is not None:
            self.restoreGeometry(geometry)

    def run(self, module='acdc_workflow', logs_path=None):
        """Set up the logger, build the window and show it.

        Args:
            module (str): Module name for logging. Defaults to 'acdc_workflow'.
            logs_path (str): Path for log files (optional).
        """
        self.setWindowIcon(QIcon(":icon.ico"))
        self.setWindowTitle(
            f'Cell-ACDC v{app_info.read_version()} - workflow GUI'
        )
        self.logger, self.logs_path, _log_path, _log_filename = (
            app_info.setupLogger(
                module=module, logs_path=logs_path, caller='Cell-ACDC'
            )
        )

        self.setupUI()

        # The log records also go to the log panel of the window
        handler = workflow_widgets.WorkflowGuiLogHandler(self.logDisplay)
        handler.setLevel(logging.INFO)
        handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
        self.logger.addHandler(handler)

        if self._version is not None:
            self.logger.info(f'Initializing GUI v{self._version}')
        else:
            self.logger.info('Initializing GUI...')

        self.show()

    def _setWorkflowUIEnabled(self, enabled=True):
        """Enable or disable the workflow sidebar and dropzone."""
        self.sidebar.setEnabled(enabled)
        self.dropZone.setEnabled(enabled)
        self.dropZone.setDataLoaded(enabled)

    def _updateIoActionsEnabledState(self):
        """Enable New/Load when no I/O action runs, Save/Save As/Load
        images/Run also only once data is loaded."""
        unlocked = self._io_actions_lock_depth == 0
        for action in (self.newAction, self.loadWorkflowAction):
            action.setEnabled(unlocked)
        data_actions = (
            self.saveAction, self.saveNewAction, self.openImagesAction,
            self.runAction,
        )
        for action in data_actions:
            action.setEnabled(unlocked and self.data_loaded)
        self.positionsMetadataAction.setEnabled(
            unlocked and bool(self.positionsMetadata)
        )

    @contextmanager
    def _lockIoActions(self):
        """Temporarily disable toolbar I/O actions during an active I/O handler."""
        self._io_actions_lock_depth += 1
        self._updateIoActionsEnabledState()
        try:
            yield
        finally:
            self._io_actions_lock_depth -= 1
            self._updateIoActionsEnabledState()

    def _cardState(self, proxy):
        """Entry of the card of `proxy` in main.json and undo snapshots."""
        card_widget = proxy.widget()
        pos = proxy.pos()
        return {
            'kind': card_widget.title,
            'card_key': card_widget.functions.card_key,
            'position': {'x': pos.x(), 'y': pos.y()},
            'preInitWorkflow_res': card_widget.preInitWorkflow_res,
        }

    def _linesState(self):
        """Connections as saved in main.json and undo snapshots."""
        return [
            {
                'from': {'card_id': start_card_id, 'port': start_idx},
                'to': {'card_id': end_card_id, 'port': end_idx},
            }
            for (start_card_id, start_idx), (end_card_id, end_idx) in self.dropZone.lines
        ]

    def _captureWorkflowState(self):
        """Capture cards, their confirmed content and connections for
        undo/redo, without the new cards whose first dialog is still open
        (Cancel removes them) and their connections."""
        cards = {
            str(card_id): {
                **self._cardState(proxy),
                'content': copy.deepcopy(proxy.widget()._confirmed_content),
            }
            for card_id, proxy in self.dropZone.cards.items()
            if not proxy.widget()._is_first_dialog_interaction_pending
        }
        lines = [
            line for line in self._linesState()
            if str(line['from']['card_id']) in cards
            and str(line['to']['card_id']) in cards
        ]
        return {'cards': cards, 'lines': lines}

    def _addSavedWorkflow(self, cards_data, lines_data, save_dir=None):
        """Replace the canvas with the cards and connections of a workflow
        state: an undo snapshot (the dialogs get its `content`) or, with
        `save_dir`, a saved workflow (the dialogs load their settings file).

        Cards that cannot be created (unknown type, model preparation
        cancelled) are skipped with their connections; cards whose settings
        file cannot be read keep the default settings.

        Returns:
            list[str]: The problems of these cards.
        """
        problems = []
        prev_restoring = self._history_restoring
        self._history_restoring = True
        try:
            self._clearWorkflow()

            saved_to_new_id = {}
            for saved_card_id in sorted(cards_data, key=_savedCardIdSortKey):
                card_info = cards_data[saved_card_id]
                kind = card_info['kind']
                functions = self._resolveWorkflowCardFunctions(
                    kind, card_key=card_info.get('card_key')
                )
                card_label = f"Card {saved_card_id} ('{kind}')"
                if functions is None:
                    self.logger.info(
                        f"Could not resolve workflow card kind '{kind}'. "
                        f"Skipping card {saved_card_id}."
                    )
                    problems.append(f'{card_label}: unknown card type, not loaded')
                    continue

                position = card_info['position']
                try:
                    card_widget = workflow_widgets.WorkflowCardZoneWidget(
                        functions,
                        posData=self.posData,
                        zone=self.dropZone,
                        workflowGui=self,
                        logger=self.logger,
                        show_initial_dialog=False,
                        preInitWorkflow_res=card_info.get('preInitWorkflow_res'),
                    )
                    # Undo/redo keep the canvas IDs (the preview's node
                    # infos and window refer to them)
                    self.dropZone.addCard(
                        card_widget, position['x'], position['y'],
                        card_id=None if save_dir is not None else int(saved_card_id),
                    )
                except Exception as e:
                    # E.g. the preparation of the Segment card's model
                    # cancelled by the user
                    self.logger.info(f"Failed to create card '{kind}' ({saved_card_id}): {e}")
                    self.logger.info(traceback.format_exc())
                    problems.append(f'{card_label}: not loaded ({e})')
                    continue

                saved_to_new_id[str(saved_card_id)] = card_widget.card_id

                if save_dir is None:
                    card_widget.dialog.setContent(copy.deepcopy(card_info['content']))
                    card_widget.updatePreview()
                    continue

                card_save_path = workflow_execution_engine.find_card_file(
                    save_dir, card_info['save_path']
                )
                try:
                    card_widget.dialog.loadContent(card_save_path)
                except Exception as e:
                    # The settings file may be malformed or gone
                    self.logger.info(f"Failed to load card content from {card_save_path}: {e}")
                    self.logger.info(traceback.format_exc())
                    problems.append(
                        f'{card_label}: default settings, its settings file '
                        f'could not be read ({e})'
                    )

            for line_info in _upstreamFirst(lines_data):
                from_info, to_info = line_info['from'], line_info['to']
                new_from_id = saved_to_new_id.get(str(from_info['card_id']))
                new_to_id = saved_to_new_id.get(str(to_info['card_id']))
                if new_from_id is None or new_to_id is None:
                    # A card skipped above
                    continue

                try:
                    from_port = int(from_info['port'])
                    to_port = int(to_info['port'])
                except (TypeError, ValueError):
                    # Malformed main.json
                    continue

                self.dropZone.createConnection(
                    self.dropZone.cards[new_from_id].widget(), True, from_port,
                    self.dropZone.cards[new_to_id].widget(), False, to_port,
                )

            for proxy in self.dropZone.cards.values():
                proxy.widget()._confirmContent()
        finally:
            self._history_restoring = prev_restoring
        return problems

    def _registerWorkflowChange(self, previous_state, previewChanged=True):
        """Register a committed workflow mutation into the undo history
        and mark the workflow as modified (nothing if `previous_state` is
        the current state); `previewChanged=False`: the change cannot
        change the previews (a card move), the preview keeps its
        snapshot."""
        if self._history_restoring:
            return

        if previous_state == self._captureWorkflowState():
            return

        self._undo_stack.append(previous_state)
        self._undo_steps_registered += 1
        self._redo_stack.clear()
        self._updateUndoRedoActions()
        self.setUnsavedWork(True)
        if previewChanged:
            self.preview.workflowChanged()
        # E.g. a z-slice confirmed in a dialog
        self._refreshWorkflowValidationLabel()

    def _resetHistory(self):
        """Clear undo/redo stacks."""
        self._undo_stack.clear()
        self._redo_stack.clear()
        self._updateUndoRedoActions()

    def _updateUndoRedoActions(self):
        """Enable/disable undo-redo actions from current stack states."""
        self.undoAction.setEnabled(bool(self._undo_stack))
        self.redoAction.setEnabled(bool(self._redo_stack))

    def _onUndoTriggered(self):
        """Restore previous workflow snapshot (Ctrl+Z)."""
        self._stepHistory(self._undo_stack, self._redo_stack)

    def _onRedoTriggered(self):
        """Re-apply reverted workflow snapshot (Ctrl+Y)."""
        self._stepHistory(self._redo_stack, self._undo_stack)

    def _stepHistory(self, source, target):
        """Restore the last snapshot of `source`, the current workflow goes
        to `target`."""
        if not source:
            return

        target.append(self._captureWorkflowState())
        state = source.pop()
        self._addSavedWorkflow(state['cards'], state['lines'])
        self._refreshWorkflowValidationLabel()
        self.setUnsavedWork(True)
        self._updateUndoRedoActions()
        self.preview.workflowChanged()

    def _canSaveWorkflow(self):
        """Return True if no card dialog is open (its edits are not
        confirmed yet), else ask to close it first."""
        open_dialog = next((
            proxy.widget().dialog for proxy in self.dropZone.cards.values()
            if proxy.widget().dialog.isVisible()
        ), None)
        if open_dialog is None:
            return True

        dialog_title = open_dialog.windowTitle() or type(open_dialog).__name__
        self.logger.info(
            f'Save blocked while dialog "{dialog_title}" is open. '
            'Close it before saving.'
        )
        open_dialog.raise_()
        open_dialog.activateWindow()

        msg = widgets_message_box.myMessageBox(wrapText=False, parent=open_dialog)
        txt = html_utils.paragraph(
            'Please, <b>close the currently open dialog</b> '
            f'("{html.escape(dialog_title)}") before saving the workflow.<br><br>'
            'Thank you for your patience!'
        )
        msg.warning(open_dialog, 'Save blocked', txt)
        return False

    def _onCardSelectionInvalid(self, card_widget, value):
        """A card's dialog reported an invalid selection (`value`): the card
        blinks, then stays red until the selection is valid again."""
        self.logger.info(
            f"Card '{card_widget.title}' reported an invalid state: {value}"
        )
        card_widget._has_invalid_selection = True
        card_widget._invalid_selection_value = value

        # Blinker and timer are children of the card: deleting it (Delete,
        # Undo, New) before they fire must not leave a slot styling a
        # deleted widget (aborts the app). Kept on the card: not
        # garbage-collected mid-blink
        blinker = qutils.QControlBlink(card_widget, qparent=card_widget)
        blinker.start()
        card_widget._selection_invalid_blinker = blinker

        def _apply_invalid_style_if_needed():
            # The blink resets the stylesheet
            if card_widget._has_invalid_selection:
                card_widget.setStyleSheet("background-color: rgba(255, 0, 0, 50);")
        timer = QTimer(card_widget)
        timer.setSingleShot(True)
        timer.timeout.connect(_apply_invalid_style_if_needed)
        timer.start(blinker.duration_ms + 50)

    def _onCardSelectionValid(self, card_widget):
        """Clear invalid-selection visual state after a valid selection is confirmed."""
        card_widget._has_invalid_selection = False
        card_widget._invalid_selection_value = None
        card_widget.setStyleSheet('')

    def _notifyDialogsNewImageLoaded(self):
        """Tell the cards' dialogs that the experiment data changed."""
        for proxy in self.dropZone.cards.values():
            card_widget = proxy.widget()
            card_widget.updatePreviewButton()
            # Only the dialogs that depend on the data have it
            if hasattr(card_widget.dialog, 'new_image_loaded'):
                card_widget.dialog.new_image_loaded(self.posData)
                if not card_widget.dialog.isVisible():
                    card_widget._confirmContent()
            card_widget.updatePreview()
        self.preview.workflowChanged()

    def _raiseGuiToFront(self):
        """Bring workflow window in front of other windows after load actions."""
        if not self.isVisible():
            return

        if self.isMinimized():
            self.showNormal()

        # On Windows, a temporary top-most toggle makes the raise reliable.
        self.raise_()
        self.activateWindow()
        self.setWindowFlag(Qt.WindowStaysOnTopHint, True)
        self.show()
        self.setWindowFlag(Qt.WindowStaysOnTopHint, False)
        self.show()
        self.raise_()
        self.activateWindow()

    def _setExperimentData(self, selectedExpPaths, offerWithoutImages=False):
        """Load the Positions of `selectedExpPaths` ({exp_path: [Position
        folders]}) and enable the workflow UI.

        If their files cannot be loaded, the user is warned and the data
        loaded before is kept; with `offerWithoutImages` the user can
        proceed without images instead.

        Returns:
            bool: False if no data was loaded.
        """
        previousExpPaths = self.selectedExpPaths
        self.selectedExpPaths = selectedExpPaths
        try:
            self.initData()
        except Exception as e:
            # The experiment folders may have been moved or hold malformed
            # files
            self.selectedExpPaths = previousExpPaths
            self.logger.info(traceback.format_exc())
            if self._warnExperimentDataNotLoaded(
                    selectedExpPaths, e, offerWithoutImages
                ):
                loaded = self._setExperimentData({})
                self._unloadedExpPaths = selectedExpPaths
                return loaded
            return False

        self._unloadedExpPaths = {}
        # It shows the previous Positions
        self._closePositionsMetadataDialog()
        # New data, a new or loaded workflow: models released, cache emptied
        self.preview.reset()
        self._rebuildSidebarCards(build_widgets=True)
        self.data_loaded = True
        self._setWorkflowUIEnabled(True)
        self._updateIoActionsEnabledState()
        self._warnPositionsMetadata()
        return True

    def _warnExperimentDataNotLoaded(
            self, selectedExpPaths, error, offerWithoutImages
        ):
        """Tell that the folders of `selectedExpPaths` could not be loaded.
        Return True if the user chose to proceed without images."""
        txt = (
            'The <b>experiment data could not be loaded</b>:<br><br>'
            f'<code>{html.escape(str(error), quote=False)}</code><br><br>'
            'Please, check that the experiment folders below exist and '
            'contain the Position folders'
        )
        buttonsTexts = None
        if offerWithoutImages:
            txt += (
                ', or continue without images (you can select the moved '
                'folders later with "Open New Image Folder...")'
            )
            buttonsTexts = ('Cancel', 'Continue without images')
        msg = widgets_message_box.myMessageBox(wrapText=False, parent=self)
        msg.warning(
            self, 'Experiment data not loaded',
            html_utils.paragraph(f'{txt}.<br><br>Thank you for your patience!'),
            commands=list(selectedExpPaths), buttonsTexts=buttonsTexts,
        )
        return offerWithoutImages and not msg.cancel

    def _warnPositionsMetadata(self):
        """Log the mismatches of the metadata of the loaded Positions
        (`execution.metadata.data_mismatches`) and show the warnings in one
        prompt, which can open the table of the metadata
        (`_showPositionsMetadata`)."""
        mismatches = workflow_execution_metadata.data_mismatches(
            self.positionsMetadata
        )
        if not mismatches:
            return
        self._logErrors('Metadata of the Positions:', [
            f'[{issue.level.upper()}]: {issue.message}' for issue in mismatches
        ])
        warnings = [issue for issue in mismatches if issue.level == 'warning']
        if not warnings:
            return

        # The messages name up to 10 Positions: listed in the details
        txt = html_utils.paragraph(
            'The metadata of the loaded Positions has '
            f'<b>{len(warnings)} mismatch(es)</b> that may give wrong '
            'results (listed below and in the log).<br><br>'
            'The workflow reads the sizes of each Position as listed in '
            '"Metadata of the Positions..." (File menu). Please, check them '
            'and correct the metadata.csv files if needed.<br><br>'
            'Thank you for your patience!'
        )
        msg = widgets_message_box.myMessageBox(wrapText=False, parent=self)
        showButton, _okButton = msg.warning(
            self, 'Metadata of the Positions', txt,
            buttonsTexts=('Show metadata table...', 'Ok'),
            # Read as HTML
            detailsText='\n\n'.join(
                html.escape(issue.message, quote=False) for issue in warnings
            ),
        )
        if msg.clickedButton is showButton:
            self._showPositionsMetadata()

    def _showPositionsMetadata(self):
        """Show the table of the metadata of the loaded Positions with their
        mismatches (`dialogs.metadata.PositionsMetadataDialog`, not
        modal)."""
        # Qt5 triggers disabled actions too (disabled without Positions)
        if not self.positionsMetadata:
            return
        self._closePositionsMetadataDialog()
        records = self.positionsMetadata
        self._positionsMetadataDialog = (
            workflow_dialogs_metadata.PositionsMetadataDialog(
                records, workflow_execution_metadata.data_mismatches(records),
                parent=self
            )
        )
        self._positionsMetadataDialog.show()

    def _closePositionsMetadataDialog(self):
        """Close and delete the table of the metadata of the Positions, if
        any."""
        if self._positionsMetadataDialog is None:
            return
        self._positionsMetadataDialog.close()
        self._positionsMetadataDialog.deleteLater()
        self._positionsMetadataDialog = None

    def _loadExperimentData(self):
        """Ask for the experiment folders and load them (an empty selection
        proceeds without images).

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
            self.logger.info('Selection of experiment folders cancelled.')
            return False

        selectedExpPaths = (
            selectFoldersWin.selectedExpFolderToPosFoldernamesMapper
        )
        if not self._setExperimentData(selectedExpPaths or {}):
            return False

        self._notifyDialogsNewImageLoaded()
        # The workflow on the new Positions
        self._refreshWorkflowValidationLabel()
        if selectedExpPaths:
            self.logger.info(f'Loaded data from {len(self.data)} positions.')
        else:
            self.logger.info('Proceeding without loaded images. You can load folders later.')
        QTimer.singleShot(50, self._raiseGuiToFront)
        return True

    def setUnsavedWork(self, unsaved=True):
        """Set the unsaved-changes flag (edits while the canvas is rebuilt
        are not user changes)."""
        if unsaved and self._history_restoring:
            return
        self.unsaved_work = unsaved

    def _askSaveBeforeClosing(self):
        """Ask whether to save the unsaved changes. Return True to proceed
        (saved or not to be saved), False to cancel."""
        if self._isAskingSaveBeforeClosing:
            return False

        self._isAskingSaveBeforeClosing = True
        msg = widgets_message_box.myMessageBox(wrapText=False, parent=self)
        txt = html_utils.paragraph(
            'There are unsaved workflow changes.<br><br>'
            'Do you want to <b>save them</b> first?'
        )
        try:
            _, _discardButton, saveButton = msg.warning(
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

            return True
        finally:
            self._isAskingSaveBeforeClosing = False

    def closeEvent(self, event):
        """Ask to save unsaved changes, then emit `sigClosed`."""
        # A run ends first (its models are released when it finishes), an
        # I/O action too (e.g. the prompts of Run workflow, not modal)
        if (
                self._isAskingSaveBeforeClosing or self.closeGUI
                or self._runExecution is not None
                or self._io_actions_lock_depth
            ):
            event.ignore()
            return

        if self.unsaved_work and not self._askSaveBeforeClosing():
            event.ignore()
            return

        self.closeGUI = True
        # Stops a preview (after its current card) and releases its models
        self.preview.reset()
        QSettings('schmollerlab', 'acdc_workflow').setValue(
            'geometry', self.saveGeometry()
        )
        self.logger.info('Closing workflow GUI logger...')
        self.logger.close()
        self.sigClosed.emit(self)

    def _previousWorkflowFiles(self, save_dir):
        """Return the existing files of the workflow saved in `save_dir`.

        These are its ``main.json``, its ``workflow.ini`` and the card
        settings files that it lists, only those directly in `save_dir`
        (where `saveWorkflow` writes them). Other files of the folder are
        never included.
        """
        main_json_path = os.path.join(save_dir, 'main.json')
        if not os.path.isfile(main_json_path):
            return []

        files = [main_json_path]
        ini_path = os.path.join(save_dir, workflow_execution_engine.INI_FILENAME)
        # Saved before workflow.ini existed
        if os.path.isfile(ini_path):
            files.append(ini_path)
        main_data = load.read_json(
            main_json_path, logger_func=self.logger.info, desc='workflow data'
        )
        # main.json may be malformed (edited by hand, other programs)
        cards_data = main_data.get('cards') if isinstance(main_data, dict) else None
        if not isinstance(cards_data, dict):
            return files

        save_dir_key = os.path.normcase(os.path.abspath(save_dir))
        for card_info in cards_data.values():
            save_path = card_info.get('save_path') if isinstance(card_info, dict) else None
            if not isinstance(save_path, str) or not save_path.strip():
                continue
            files.extend(
                candidate
                for candidate in workflow_execution_engine.card_file_candidates(
                    save_dir, save_path
                )
                if candidate.lower().endswith(
                    workflow_execution_engine.CARD_FILE_EXTENSIONS
                )
                and os.path.normcase(os.path.dirname(os.path.abspath(candidate))) == save_dir_key
                and os.path.isfile(candidate)
            )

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
        backup_path = os.path.join(backups_dir, f'workflow_{timestamp}')
        suffix = 1
        while os.path.exists(backup_path):
            backup_path = os.path.join(backups_dir, f'workflow_{timestamp}_{suffix}')
            suffix += 1

        os.makedirs(backup_path, exist_ok=False)
        for file_path in files:
            shutil.copy2(file_path, os.path.join(backup_path, os.path.basename(file_path)))

        self.logger.info(f'Created workflow backup: {backup_path}')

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
                self.logger.info(f'Removed old workflow backup: {old_backup}')
            except Exception as e:
                # E.g. a file of the backup open in another program
                self.logger.info(f'Failed to remove old backup {old_backup}: {e}')

    def _populateOpenRecentWorkflowsMenu(self):
        """Populate the Open Recent Workflow submenu from CSV history."""
        menu = self.openRecentWorkflowMenu
        menu.clear()
        recent_paths, _ = filesystem.get_recent_paths(
            csv_path=recentWorkflowPaths_path
        )
        for workflow_path in recent_paths:
            # Owned by the menu: menu.clear() deletes them at the next show
            action = menu.addAction(workflow_path)
            action.triggered.connect(
                lambda _checked=False, path=workflow_path: self._openRecentWorkflow(path)
            )

        if not recent_paths:
            menu.addAction('No recent workflows').setEnabled(False)

    def _loadWorkflowFromPath(self, save_dir):
        """Load a workflow folder and update the recent-workflows history."""
        if not self.loadWorkflow(save_dir):
            return False

        self.loadedWorkflowPath = save_dir
        self._resetHistory()
        filesystem.addToRecentPaths(save_dir, csv_path=recentWorkflowPaths_path)
        QTimer.singleShot(50, self._raiseGuiToFront)
        return True

    def _openRecentWorkflow(self, workflow_path):
        """Open a workflow folder selected from the recent submenu."""
        with self._lockIoActions():
            if self.unsaved_work and not self._askSaveBeforeClosing():
                return

            if not os.path.isdir(workflow_path):
                self.logger.info(f'Recent workflow path not found: {workflow_path}')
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

        Each card saves its dialog content through `dialog.saveContent(path)`
        into a temporary folder first. Then the previous save is copied to
        `<save_dir>/backups`, the card files and a `main.json` manifest
        (cards metadata and connection lines) are written to `save_dir`,
        and the files of the previous save that were not rewritten are
        removed (never other files of the folder). If saving fails, the
        user is warned.

        Args:
            save_dir (str): Destination folder for workflow files.

        Returns:
            str or None: Path to the written `main.json` file, None if a
            card dialog is open or saving failed.
        """
        if not self._canSaveWorkflow():
            return None

        self.logger.info(f"Saving workflow to: {save_dir}")
        try:
            main_json_path = self._writeWorkflowFiles(save_dir)
        except Exception as e:
            # E.g. disk full, folder not writable or a dialog that cannot
            # save its content
            self.logger.info(traceback.format_exc())
            msg = widgets_message_box.myMessageBox(wrapText=False, parent=self)
            txt = html_utils.paragraph(
                'The workflow <b>could not be saved</b> to the folder below:'
                f'<br><br><code>{html.escape(str(e))}</code><br><br>'
                'Please, check the settings of the cards, that the folder is '
                'writable and that the disk has space, then save again '
                '(details in the log). Files of the previous save that were '
                'already replaced are in its <code>backups</code> folder.<br><br>'
                'Thank you for your patience!'
            )
            msg.addShowInFileManagerButton(
                self.logs_path, txt='Show log file...'
            )
            msg.warning(self, 'Workflow not saved', txt, commands=(save_dir,))
            return None

        self.setUnsavedWork(False)
        ini_path = os.path.join(save_dir, workflow_execution_engine.INI_FILENAME)
        self.logger.info(
            'Workflow saved. To run it without the GUI, run the command '
            f'acdc -p "{ini_path}"'
        )
        return main_json_path

    def writeWorkflowFolder(self, folder):
        """Write the workflow (the card files, main.json and workflow.ini)
        into the existing empty `folder`: the files of a save, also the
        snapshots of the previews (`preview.WorkflowPreview`)."""
        cards_data = {}
        for card_id, proxy in self.dropZone.cards.items():
            card_widget = proxy.widget()
            safe_title = acdc_regex.to_alphanumeric(card_widget.title).strip('_').lower()
            save_filename = f'{card_id}_{safe_title or "card"}'
            card_widget.dialog.saveContent(os.path.join(folder, save_filename))
            cards_data[str(card_id)] = {
                **self._cardState(proxy), 'save_path': save_filename
            }

        main_data = {
            'cards': cards_data,
            'lines': self._linesState(),
            'selectedExpPaths': self.selectedExpPaths or self._unloadedExpPaths,
        }
        load.write_json(main_data, os.path.join(folder, 'main.json'), indent=2)
        workflow_execution_engine.write_ini(folder)

    def _writeWorkflowFiles(self, save_dir):
        """Write the files of `saveWorkflow`, return the path of main.json."""
        with tempfile.TemporaryDirectory() as staging_dir:
            # A card that cannot be saved leaves the previous save as it is
            self.writeWorkflowFolder(staging_dir)
            os.makedirs(save_dir, exist_ok=True)
            previous_files = self._previousWorkflowFiles(save_dir)
            self._backupExistingWorkflow(save_dir, previous_files)
            written_files = []
            for filename in os.listdir(staging_dir):
                file_path = os.path.join(save_dir, filename)
                shutil.move(os.path.join(staging_dir, filename), file_path)
                written_files.append(file_path)
        main_json_path = os.path.join(save_dir, 'main.json')

        # Else the cards removed since the previous save leave orphan files
        for file_path in previous_files:
            if not any(
                os.path.samefile(file_path, path) for path in written_files
            ):
                os.remove(file_path)

        return main_json_path

    def verifyWorkflowFolderStructure(self, save_dir):
        """Verify a workflow save folder: `main.json`, its schema and the
        settings file of every card.

        Args:
            save_dir (str): Folder expected to contain workflow save files.

        Returns:
            tuple: (is_valid, errors, main_data)
                is_valid (bool): True if structure is valid.
                errors (list[str]): Validation errors.
                main_data (dict or None): Parsed main.json if available.
        """
        if not os.path.isdir(save_dir):
            return False, [f"Workflow folder not found: {save_dir}"], None

        main_json_path = os.path.join(save_dir, 'main.json')
        if not os.path.exists(main_json_path):
            return False, [f"Missing workflow manifest: {main_json_path}"], None

        main_data = load.read_json(
            main_json_path, logger_func=self.logger.info, desc='workflow data'
        )
        if not isinstance(main_data, dict):
            return False, [f"Invalid workflow manifest format: {main_json_path}"], None

        errors = []
        cards_data = main_data.get('cards')
        lines_data = main_data.get('lines')
        if not isinstance(cards_data, dict):
            errors.append("Invalid 'cards' section in main.json (expected dict).")
            cards_data = {}
        if not isinstance(lines_data, list):
            errors.append("Invalid 'lines' section in main.json (expected list).")
            lines_data = []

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
            elif not all(isinstance(position.get(axis), (int, float)) for axis in 'xy'):
                errors.append(f"Card '{card_id}' position must contain numeric 'x' and 'y'.")

            save_path = card_info.get('save_path')
            if not isinstance(save_path, str) or not save_path.strip():
                errors.append(f"Card '{card_id}' has invalid or missing 'save_path'.")
            elif workflow_execution_engine.find_card_file(save_dir, save_path) is None:
                candidates = workflow_execution_engine.card_file_candidates(
                    save_dir, save_path
                )
                errors.append(
                    f"Card '{card_id}' save file not found. "
                    f"Tried: {', '.join(candidates)}"
                )

        for idx, line_info in enumerate(lines_data):
            if not isinstance(line_info, dict):
                errors.append(f"Line entry at index {idx} is invalid (expected dict).")
                continue

            endpoints = {'from': line_info.get('from'), 'to': line_info.get('to')}
            if not all(isinstance(endpoint, dict) for endpoint in endpoints.values()):
                errors.append(f"Line entry at index {idx} must contain dict 'from' and 'to'.")
                continue

            for endpoint_name, endpoint in endpoints.items():
                if 'card_id' not in endpoint or 'port' not in endpoint:
                    errors.append(
                        f"Line entry at index {idx} endpoint '{endpoint_name}' "
                        "must contain 'card_id' and 'port'."
                    )

        return not errors, errors, main_data

    def _resolveWorkflowCardFunctions(self, kind, card_key=None):
        """Return a new functions object of the saved card type.

        Matched by `card_key`, else (workflows saved without it) by the
        title `kind`: exact, then the prefix of titles that the cards change
        ("image: CH1"), then containment. None if no card type matches.
        """
        # `card_key` comes from main.json: any value
        card_key = str(card_key or '').strip().lower()
        if card_key:
            for functions in FUNCTIONS_TO_ADD:
                if functions.card_key == card_key:
                    return type(functions)()

        kind = kind.strip()
        kind_lower = kind.lower()
        prefix = kind_lower.split(':', 1)[0].strip() if ':' in kind_lower else None
        matchers = (
            lambda title: title == kind,
            lambda title: prefix == 'image' and 'image' in title.lower(),
            lambda title: (
                prefix in ('segmentation', 'segm') and 'segm' in title.lower()
            ),
            lambda title: kind_lower and (
                kind_lower in title.lower() or title.lower() in kind_lower
            ),
        )
        for matcher in matchers:
            for functions in FUNCTIONS_TO_ADD:
                if matcher(functions.title):
                    return type(functions)()

        return None

    def _clearWorkflow(self):
        """Remove all cards and connections from the current workflow zone."""
        for proxy in list(self.dropZone.cards.values()):
            # Also removes its connections
            self.dropZone.removeCard(proxy.widget())
        self._refreshWorkflowValidationLabel()

    def _logErrors(self, header, errors):
        """Log `header` and each of `errors` as a bullet."""
        self.logger.info(header)
        for error in errors:
            self.logger.info(f' - {error}')

    def loadWorkflow(self, save_dir):
        """Load a saved workflow from disk and restore cards and connections.

        Args:
            save_dir (str): Folder containing `main.json` and per-card files.

        Returns:
            bool: True if loading completed successfully, False otherwise.
        """
        is_valid, errors, main_data = self.verifyWorkflowFolderStructure(save_dir)
        if not is_valid:
            self._logErrors('Invalid workflow folder structure:', errors)
            items = '<br>'.join(f'- {html.escape(error)}' for error in errors)
            msg = widgets_message_box.myMessageBox(wrapText=False, parent=self)
            txt = html_utils.paragraph(
                'The folder below is <b>not a valid saved workflow</b>:'
                f'<br><br>{items}<br><br>'
                'Please, select a folder saved with "Save Workflow".'
            )
            msg.warning(
                self, 'Workflow not loaded', txt, commands=(save_dir,),
                path_to_browse=save_dir
            )
            return False

        if not self._setExperimentData(
                main_data.get('selectedExpPaths') or {},
                offerWithoutImages=True
            ):
            return False

        problems = self._addSavedWorkflow(
            main_data['cards'], main_data['lines'], save_dir=save_dir
        )
        self._notifyDialogsNewImageLoaded()
        self.setUnsavedWork(False)
        self._refreshWorkflowValidationLabel()
        if problems:
            self._warnCardsNotLoaded(problems)
        return True

    def _warnCardsNotLoaded(self, problems):
        """Tell which cards of the loaded workflow are missing or have the
        default settings (`problems` of `_addSavedWorkflow`)."""
        items = '<br>'.join(f'- {html.escape(problem)}' for problem in problems)
        msg = widgets_message_box.myMessageBox(wrapText=False, parent=self)
        txt = html_utils.paragraph(
            'Some cards of the workflow <b>could not be loaded</b> (details '
            f'in the log):<br><br>{items}<br><br>'
            '<b>Saving</b> the workflow to its folder <b>removes</b> the cards '
            'not loaded and saves the default settings of the others listed '
            '(a copy of the previous save is kept in its '
            '<code>backups</code> folder).<br><br>'
            'To keep them, please, do not save this workflow and load it '
            'again once the problem is solved. Thank you for your patience!'
        )
        msg.addShowInFileManagerButton(self.logs_path, txt='Show log file...')
        msg.warning(self, 'Workflow cards not loaded', txt)

    def verifyWorkflowSaveFiles(self, save_dir):
        """Return True if `save_dir` holds a valid saved workflow (with every
        card settings file), else log its problems and return False."""
        is_valid, errors, _main_data = self.verifyWorkflowFolderStructure(save_dir)
        if not is_valid:
            self._logErrors('Invalid workflow folder structure:', errors)
        return is_valid

    def _formatCardLabel(self, card_id):
        """Return a short human-readable card label."""
        title = self.dropZone.cards[card_id].widget().title
        return f"ID={card_id} ('{title}')"

    def _analyzeWorkflowGraphIssues(self):
        """Analyze workflow graph and return errors plus issue targets.

        Issues: invalid selections reported by the dialogs, required inputs
        not connected, outputs not connected (open ends: only the save
        cards save results), connections between incompatible types, stale
        feature selections, Save cards writing the same files
        (`execution.engine.duplicateSaveNames`), measurements of another
        segmentation (`execution.engine.measuredOtherSegm`), loops and the
        errors of the workflow on the loaded Positions
        (`_workflowMetadataIssues`: the run would stop there).

        Returns:
            tuple: (errors, issue_card_ids, issue_line_keys)
        """
        errors = []
        issue_card_ids = set()
        issue_line_keys = []

        cards = {
            card_id: proxy.widget()
            for card_id, proxy in self.dropZone.cards.items()
        }
        card_ids = set(cards)
        incoming_by_card = {card_id: set() for card_id in card_ids}
        outgoing_by_card = {card_id: set() for card_id in card_ids}
        adjacency = {card_id: set() for card_id in card_ids}
        for (from_card_id, from_port), (to_card_id, to_port) in self.dropZone.lines:
            incoming_by_card[to_card_id].add(to_port)
            outgoing_by_card[from_card_id].add(from_port)
            adjacency[from_card_id].add(to_card_id)

        for card_id in card_ids:
            open_ports = [
                idx for idx in range(len(cards[card_id].output_circles))
                if idx not in outgoing_by_card[card_id]
            ]
            if not open_ports:
                continue

            ports = ', '.join(str(idx + 1) for idx in open_ports)
            errors.append(
                f"Card {self._formatCardLabel(card_id)} has unconnected "
                f"output port(s): {ports}. Connect them to a Save card "
                "(only the Save cards save results) or to another card."
            )
            issue_card_ids.add(card_id)

        for card_id in card_ids:
            card_widget = cards[card_id]
            # Set when the card's dialog reports its selection
            invalid_value = card_widget._invalid_selection_value
            if invalid_value:
                errors.append(
                    f"Card {self._formatCardLabel(card_id)} has invalid configuration: {invalid_value}."
                )

            # Only some dialogs have optional inputs ({index: True})
            optional_inputs = getattr(card_widget.dialog, 'optional_inputs_n', {})
            missing_required = [
                idx for idx in range(len(card_widget.input_circles))
                if idx not in incoming_by_card[card_id]
                and not optional_inputs.get(idx)
            ]
            if not missing_required:
                continue

            missing_ports = ', '.join(str(idx + 1) for idx in missing_required)
            errors.append(
                f"Card {self._formatCardLabel(card_id)} has missing required input port(s): {missing_ports}."
            )
            issue_card_ids.add(card_id)

        for line_key in self.dropZone.lines:
            (from_card_id, from_port), (to_card_id, to_port) = line_key
            output_type = cards[from_card_id].output_types.get(from_port)
            input_type_accepted = (
                cards[to_card_id]._getDialogInputTypesAccepted().get(to_port)
            )
            if self.dropZone._areTypesCompatible(output_type, input_type_accepted):
                continue

            errors.append(
                'Type mismatch: '
                f"{self._formatCardLabel(from_card_id)} output {from_port + 1} "
                f"(type={output_type}) -> "
                f"{self._formatCardLabel(to_card_id)} input {to_port + 1} "
                f"(accepts={input_type_accepted})."
            )
            issue_line_keys.append(line_key)
            issue_card_ids.update((from_card_id, to_card_id))

        for card_id in card_ids:
            dialog = cards[card_id].dialog
            # Only the dialogs with feature selections can have stale ones
            if hasattr(dialog, 'hasInvalidContent') and dialog.hasInvalidContent():
                errors.append(
                    f"{self._formatCardLabel(card_id)} has stale feature selections. "
                    "Update or remove the highlighted metrics."
                )
                issue_card_ids.add(card_id)

        # Save cards writing the same files (the last one would win); the
        # run saves the confirmed names, not the text of an open dialog
        save_cards = [
            (card_id, card.functions.card_key, card._confirmed_content['end_name'])
            for card_id, card in cards.items()
            if card.functions.card_key
            in workflow_execution_engine.SAVE_CARD_FILENAMES
        ]
        for group in workflow_execution_engine.duplicateSaveNames(save_cards):
            labels = ', '.join(self._formatCardLabel(card_id) for card_id in group)
            end_name = cards[group[0]]._confirmed_content['end_name']
            errors.append(
                f'Cards {labels} save files with the same name "{end_name}": '
                'each one would overwrite the files of the others. Give each '
                'card its own name.'
            )
            issue_card_ids.update(group)

        card_keys = {
            card_id: card.functions.card_key for card_id, card in cards.items()
        }
        for card_id, measure_id in workflow_execution_engine.measuredOtherSegm(
                card_keys, self.dropZone.lines
            ):
            errors.append(
                f'The measurements connected to input 2 of card '
                f'{self._formatCardLabel(card_id)} are computed by card '
                f'{self._formatCardLabel(measure_id)} on another '
                'segmentation than the one connected to input 1: connect '
                'input 1 of both cards to the same output.'
            )
            issue_card_ids.update((card_id, measure_id))

        # Loops, by depth-first search (each back edge closes one loop)
        visit_state = dict.fromkeys(card_ids, 0)  # 0=unvisited, 1=visiting, 2=done
        recursion_stack = []
        found_cycles = []

        def _dfs(card_id):
            visit_state[card_id] = 1
            recursion_stack.append(card_id)
            for downstream_id in adjacency[card_id]:
                if visit_state[downstream_id] == 0:
                    _dfs(downstream_id)
                elif visit_state[downstream_id] == 1:
                    start_idx = recursion_stack.index(downstream_id)
                    found_cycles.append(
                        recursion_stack[start_idx:] + [downstream_id]
                    )
            recursion_stack.pop()
            visit_state[card_id] = 2

        for card_id in card_ids:
            if visit_state[card_id] == 0:
                _dfs(card_id)

        for cycle in found_cycles:
            cycle_labels = ' -> '.join(self._formatCardLabel(card_id) for card_id in cycle)
            errors.append(f"Workflow loop detected: {cycle_labels}.")
            issue_card_ids.update(cycle)

        for issue in self._workflowMetadataIssues():
            if issue.level != 'error':
                continue
            errors.append(issue.message)
            # None: sizes of the input cards (the message names them)
            if issue.card_id is not None:
                issue_card_ids.add(int(issue.card_id))

        return errors, issue_card_ids, issue_line_keys

    def validateWorkflowGraph(self, log_errors=True):
        """Validate workflow graph for required inputs, type mismatches, and cycles.

        Returns:
            tuple: (is_valid, errors)
                is_valid (bool): True when no validation issue was found.
                errors (list[str]): Human-readable validation messages.
        """
        errors = self._analyzeWorkflowGraphIssues()[0]
        if errors and log_errors:
            self._logErrors('Workflow validation failed:', errors)
        return not errors, errors

    def _workflowMetadataIssues(self):
        """`execution.metadata.workflow_issues` of the window's workflow
        (written into a temporary folder as a save and read back, as the
        previews read it) on the loaded Positions, after the warnings of
        the Positions that cannot be read; [] without Positions or
        cards, or when the workflow cannot be read (its other validation
        issues or its save tell why). Computed again only when the data or
        what is written changed: every card (also those whose first dialog
        is open) with the live content of its dialog, and the
        connections."""
        if not self.positionsMetadata or not self.dropZone.cards:
            return []
        key = repr((
            self._linesState(),
            [
                (
                    card_id, {**self._cardState(proxy), 'position': None},
                    proxy.widget().dialog.getContent(),
                )
                for card_id, proxy in self.dropZone.cards.items()
            ],
        ))
        cache = self._metadataIssuesCache
        # The validation asks several times per change: a snapshot takes
        # tens of ms (files)
        if cache is not None and cache[0] is self.positionsMetadata:
            if cache[1] == key:
                return cache[2]
        workflow = None
        try:
            with tempfile.TemporaryDirectory() as folder:
                self.writeWorkflowFolder(folder)
                workflow = workflow_execution_engine.Workflow(folder)
        except workflow_execution_engine.WorkflowError:
            # A loop, Save cards with the same name, ...: validation issues
            pass
        except Exception:
            # A dialog that cannot save its content: saving reports it
            self.logger.info(traceback.format_exc())
        issues = [] if workflow is None else (
            # Warnings: a run stops there, after the Positions before
            workflow_execution_metadata.unreadable_positions(
                self.positionsMetadata
            ) + workflow_execution_metadata.workflow_issues(
                workflow, self.positionsMetadata
            )
        )
        self._metadataIssuesCache = (self.positionsMetadata, key, issues)
        return issues

    def _workflowWarnings(self):
        """Messages of the warnings of the workflow on the loaded Positions
        (`_workflowMetadataIssues`): they do not block runs."""
        return [
            issue.message for issue in self._workflowMetadataIssues()
            if issue.level == 'warning'
        ]

    def _askRunWithWarnings(self):
        """Return True if the workflow has no warnings on the loaded
        Positions (`_workflowWarnings`) or the user chose to run it
        anyway."""
        warnings = self._workflowWarnings()
        if not warnings:
            return True

        self._logErrors('Workflow warnings:', warnings)
        msg = widgets_message_box.myMessageBox(wrapText=False, parent=self)
        txt = html_utils.paragraph(
            f'The workflow has <b>{len(warnings)} warning(s)</b> on the '
            'loaded Positions (listed below and in the log).<br><br>'
            'Do you want to <b>run</b> it anyway?'
        )
        msg.warning(
            self, 'Run anyway?', txt, buttonsTexts=('Cancel', 'Run anyway'),
            # Read as HTML
            detailsText='\n\n'.join(
                html.escape(warning, quote=False) for warning in warnings
            ),
        )
        return not msg.cancel

    def _showWorkflowValidationErrors(self, errors, warnings=()):
        """Show the first 12 validation `errors` and `warnings` in a
        non-blocking warning (the cards with issues blink behind it)."""
        max_errors_to_show = 12
        sections = []
        for header, items in (
                ('Workflow validation issues', errors),
                ('Warnings (they do not block runs)', warnings)):
            if not items:
                continue
            bullet_list = '<br>'.join(
                f'- {html.escape(item)}' for item in items[:max_errors_to_show]
            )
            hidden_count = len(items) - max_errors_to_show
            if hidden_count > 0:
                bullet_list += f'<br>... and {hidden_count} more.'
            sections.append(f'{header}:<br><br>{bullet_list}')
        txt = html_utils.paragraph('<br><br>'.join(sections))
        if self._validationErrorsMsgBox is not None:
            try:
                self._validationErrorsMsgBox.close()
            except RuntimeError:
                # Already closed and deleted (WA_DeleteOnClose)
                pass

        msg = widgets_message_box.myMessageBox(wrapText=False, parent=self)
        msg.setAttribute(Qt.WA_DeleteOnClose, True)
        title = 'Invalid workflow' if errors else 'Workflow warnings'
        msg.warning(self, title, txt, showDialog=False)
        self._validationErrorsMsgBox = msg
        msg.show()
        msg.raise_()
        msg.activateWindow()

    def _onNewWorkflowTriggered(self):
        """Load experiment data and create a new workflow."""
        with self._lockIoActions():
            if self.unsaved_work and not self._askSaveBeforeClosing():
                return

            if not self._loadExperimentData():
                return

            self._clearWorkflow()
            self.preview.workflowChanged()
            self.loadedWorkflowPath = None
            self.setUnsavedWork(False)
            self._resetHistory()
            self.logger.info('Created new empty workflow.')

    def _onLoadWorkflowTriggered(self):
        """Prompt for a workflow folder and load it."""
        with self._lockIoActions():
            if self.unsaved_work and not self._askSaveBeforeClosing():
                return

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
            # Before asking for the folder (saveWorkflow checks it again)
            if not self._canSaveWorkflow():
                return

            save_dir = self.selectSaveFolder(save=True)
            if not save_dir:
                return

            if self.saveWorkflow(save_dir) is not None:
                self.loadedWorkflowPath = save_dir
                filesystem.addToRecentPaths(
                    save_dir, csv_path=recentWorkflowPaths_path
                )

    def _onSaveWorkflowTriggered(self):
        """Save to current workflow path or prompt if not yet set."""
        # Qt5 triggers disabled actions too (disabled until data is loaded)
        if not self.data_loaded:
            return

        if self.loadedWorkflowPath is None:
            self._onSaveWorkflowAsTriggered()
            return

        with self._lockIoActions():
            if self.saveWorkflow(self.loadedWorkflowPath) is not None:
                filesystem.addToRecentPaths(
                    self.loadedWorkflowPath, csv_path=recentWorkflowPaths_path
                )

    def _onRunWorkflowTriggered(self):
        """Run the workflow on its Positions: refused while a card dialog is
        open (the checks would read its unconfirmed content, the run the
        saved files) or while it has issues, saved first (the run reads the
        saved folder, as `acdc -p` does), then `_startWorkflowRun`."""
        # Qt5 triggers disabled actions too (disabled until data is loaded
        # and while a run disables the window)
        if not self.data_loaded or self._runExecution is not None:
            return

        with self._lockIoActions():
            if not self._canSaveWorkflow():
                return

            if not self._checkWorkflowIssues(showWarnings=False):
                self.logger.info(
                    'The workflow cannot run before its issues are fixed.'
                )
                return

            if not self._askRunWithWarnings():
                self.logger.info('Workflow run cancelled.')
                return

            if not self._saveBeforeRun():
                self.logger.info('Workflow run cancelled.')
                return

            # Locked: `closeEvent` refuses while its prompts are open
            self._startWorkflowRun(self.loadedWorkflowPath)

    def _saveBeforeRun(self):
        """Return True once the workflow is saved with its current changes
        (if never saved or changed, ask to save it first)."""
        if self.loadedWorkflowPath is not None and not self.unsaved_work:
            return True

        msg = widgets_message_box.myMessageBox(wrapText=False, parent=self)
        txt = html_utils.paragraph(
            'The workflow runs from its <b>saved files</b> (the files that '
            '<code>acdc -p</code> runs without the GUI), so it needs to be '
            '<b>saved</b> with its current changes first.<br><br>'
            'Do you want to <b>save</b> the workflow and run it?'
        )
        msg.question(
            self, 'Save the workflow first', txt,
            buttonsTexts=('Cancel', 'Save and run')
        )
        if msg.cancel:
            return False

        self._onSaveWorkflowTriggered()
        return self.loadedWorkflowPath is not None and not self.unsaved_work

    def _askOverwriteExistingFiles(self, paths):
        """Return True if nothing exists at `paths` (the files of the Save
        cards in every Position) or the user chose to overwrite them."""
        if not paths:
            return True

        max_files_to_show = 15
        self._logErrors('Files that the Save cards overwrite:', paths)
        files = '<br>'.join(
            f'<code>{html.escape(path, quote=False)}</code>'
            for path in paths[:max_files_to_show]
        )
        if len(paths) > max_files_to_show:
            files += (
                f'<br>... and {len(paths) - max_files_to_show} more (listed '
                'in the log).'
            )
        msg = widgets_message_box.myMessageBox(wrapText=False, parent=self)
        txt = html_utils.paragraph(
            'The Save cards of the workflow write files that <b>already '
            f'exist</b>:<br><br>{files}<br><br>'
            'Do you want to <b>overwrite</b> them?'
        )
        msg.warning(
            self, 'Overwrite existing files?', txt,
            buttonsTexts=('Cancel', 'Overwrite')
        )
        return not msg.cancel

    def _startWorkflowRun(self, save_dir):
        """Run the workflow saved in `save_dir` (`execution` package): ask
        before overwriting files of the Positions with the Save cards'
        files, prepare its cards on the GUI thread (models may ask
        questions), run them in a worker thread with a progress window
        (Ctrl+Alt+C stops the run after the current card), release them in
        `_finishWorkflowRun`."""
        self.logger.info(f'Running the workflow saved in "{save_dir}"...')
        # A second run would replace the running QThread (crash):
        # re-enabled in `_finishWorkflowRun`. Disabled first, so that the
        # model prompts and the progress window stay enabled
        self.setDisabled(True)
        self._runAborted = False
        # The run fills the preview's cache (its results are previewable)
        caches = self.preview.runStarting()
        context = self.runContext(lambda: self._runAborted)
        try:
            workflow = workflow_execution_engine.Workflow(save_dir)
            if not self._askOverwriteExistingFiles(workflow.existingSaveFiles()):
                raise workflow_execution_engine.WorkflowAborted(
                    'Workflow run cancelled.'
                )
            self._runExecution = workflow_execution_engine.WorkflowExecution(
                workflow, context=context
            )
            if not self._runExecution.prepare():
                raise workflow_execution_engine.WorkflowAborted(
                    'Workflow run cancelled.'
                )
        except Exception as err:
            self._finishWorkflowRun(err)
            return

        self.progressWin = dialogs_generic.QDialogWorkerProgress(
            title='Running workflow', parent=self,
            pbarDesc=f'Running the workflow saved in "{save_dir}"...'
        )
        self.progressWin.sigClosed.connect(self._workflowRunProgressClosed)
        self.progressWin.show(QApplication.instance())

        self._runThread = QThread()
        # macOS gives a QThread 512 KiB of stack, too little for OpenBLAS
        # in numpy < 2 (`np.linalg.inv`): bus error
        self._runThread.setStackSize(16 * 1024 * 1024)
        self._runWorker = workflow_workers.WorkflowRunWorker(
            self._runExecution, caches
        )
        self._runWorker.moveToThread(self._runThread)
        self._runWorker.sigProgress.connect(self._workflowRunProgress)
        self._runWorker.sigFinished.connect(self._workflowRunFinished)
        self._runThread.started.connect(self._runWorker.run)
        self._runThread.start()

    def runContext(self, is_aborted, logger_func=None):
        """`execution.engine.RunContext` of the runs and previews: models
        ask their questions in Qt (`ModelExecution.for_qt`), lines go to
        `logger_func` (default: the log)."""
        return workflow_execution_engine.RunContext(
            logger_func=logger_func or self.logger.info,
            model_execution_factory=lambda model_name: (
                model_execution.ModelExecution.for_qt(
                    model_name, self, log_func=self.logger.info
                )
            ),
            is_aborted=is_aborted,
        )

    def _workflowRunProgress(self, done, total):
        self.progressWin.mainPbar.setMaximum(total)
        self.progressWin.mainPbar.update(1)

    def _workflowRunProgressClosed(self, aborted):
        """Stop the run after the current card if the user aborted it."""
        if aborted:
            self.logger.info('Stopping the workflow run after the current card...')
            self._runAborted = True

    def _workflowRunFinished(self, error):
        """Stop the worker thread, close the progress window and finish
        the run (`error`: None if the run completed)."""
        # The worker emitted its last signal: the thread ends now
        self._runThread.quit()
        self._runThread.wait()
        self._runThread = self._runWorker = None
        self.progressWin.workerFinished = True
        self.progressWin.close()
        self._finishWorkflowRun(error)

    def _finishWorkflowRun(self, error):
        """Release the cards prepared for the run (e.g. stop models),
        enable the window and report the run's end (`error`: None if it
        completed, `WorkflowAborted` if the user stopped it)."""
        execution = self._runExecution
        try:
            if execution is not None:
                execution.release()
        finally:
            self._runExecution = None
            self.setDisabled(False)
        if execution is not None:
            self.preview.runFinished(execution)

        msg = widgets_message_box.myMessageBox(wrapText=False, parent=self)
        if error is None:
            msg.information(
                self, 'Workflow run completed', html_utils.paragraph(
                    'The workflow <b>ran on every Position</b>.<br><br>'
                    'The Save cards saved their files into the Images '
                    'folder of each Position.'
                )
            )
            return

        if isinstance(error, workflow_execution_engine.WorkflowAborted):
            self.logger.info(str(error))
            return

        if isinstance(error, workflow_execution_engine.WorkflowError):
            self.logger.info(f'[ERROR]: The workflow cannot run: {error}')
            txt = (
                'The workflow <b>cannot run</b>:<br><br>'
                f'{html.escape(str(error), quote=False)}<br><br>'
                'Please, correct the workflow or its data and run it again.'
            )
        else:
            self.logger.info(''.join(traceback.format_exception(error)))
            txt = (
                'The workflow run <b>failed</b> with this error:<br><br>'
                f'<code>{html.escape(str(error), quote=False)}</code><br><br>'
                'More details are in the log.'
            )
        msg.warning(
            self, 'Workflow run failed',
            html_utils.paragraph(f'{txt}<br><br>Thank you for your patience!')
        )

    def _onLoadImagesTriggered(self):
        """Load or change experiment data."""
        with self._lockIoActions():
            # main.json saves the selected folders
            loaded = self._loadExperimentData()
            if loaded and (self.dropZone.cards or self.loadedWorkflowPath):
                self.setUnsavedWork(True)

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
            # Its refusal says 'You cannot save to the Images folder'
            allow_images_path=not save,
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

        return os.path.join(base_dir, name_win.entryText)
