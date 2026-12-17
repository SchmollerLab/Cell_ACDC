"""Widgets of the workflow GUI canvas: the card sidebar, the cards with
their input/output circles, the connection lines and the canvas.
"""
from qtpy.QtGui import (
    QIcon, QDrag, QCursor, QPen, QColor, QPolygonF, QPainter,
)
from qtpy.QtWidgets import (
    QWidget, QHBoxLayout, QListWidget, QListWidgetItem, QLabel, QVBoxLayout,
    QSizePolicy, QGraphicsView, QGraphicsScene, QGraphicsLineItem, QPushButton,
    QMenu,
)
from qtpy.QtCore import Signal, Qt, QMimeData, QPointF, QTimer, QObject, QEvent

import copy
import dataclasses
import logging
from contextlib import contextmanager
from functools import partial

from cellacdc import _palettes, qutils

from . import cards as workflow_cards
from . import data_types as workflow_data_types

# Default for cards and canvas created without the window's logger (the card
# dialogs call `logger.info`)
_logger = logging.getLogger(__name__)

_SIZE_DIMS = 'ZTYX'
# Cache marks of the cards (`setNodeInfo`, `preview.WorkflowPreview`):
# {mark: (legend text, fill color; None: a ring of NODE_MARK_RING_COLOR)}
NODE_MARKS = {
    'none': ('not computed', None),
    'cached': ('cached', '#2e7d32'),
    'stale': ('outdated', '#9e9e9e'),
    'error': ('error', '#c62828'),
}
NODE_MARK_RING_COLOR = '#9e9e9e'
_SIZED_TYPES = (workflow_data_types.WfImageDC, workflow_data_types.WfSegmDC)


def _sizes(type_value):
    """The sizes set on a workflow type, e.g. {'Z': 1, 'T': 2} (metrics
    types have none)."""
    sizes = {
        dim: getattr(type_value, f'Size{dim}', None) for dim in _SIZE_DIMS
    }
    return {dim: size for dim, size in sizes.items() if size is not None}


def _formatTypeInfo(type_info):
    """Tooltip text of a port type, e.g. 'img (Z=1, T=2)'; alternatives are
    joined by ' | '."""
    if isinstance(type_info, (list, tuple)):
        return ' | '.join(map(_formatTypeInfo, type_info)) or 'Any/Unknown'
    if type_info is None:
        return 'Any/Unknown'
    details = ', '.join(
        f'{dim}={size}' for dim, size in _sizes(type_info).items()
    )
    return f'{type_info} ({details})' if details else str(type_info)


def _cardLabel(card):
    label = f'Card {card.card_id}'
    return f'{label} ({card.title})' if card.title else label


def _normalizeTypeInfo(type_info):
    """Return `type_info` (tuples as lists) after checking that it is None,
    a workflow data class or a list of them (TypeError otherwise)."""
    is_list = isinstance(type_info, (list, tuple))
    for value in (type_info if is_list else [type_info]):
        if (
            value is not None
            and not workflow_data_types.is_workflow_data_class(value)
        ):
            raise TypeError(
                f'Invalid workflow type payload: {value!r}. '
                'Only workflow data-class instances are supported.'
            )
    return list(type_info) if is_list else type_info


class _WorkflowGuiLogEmitter(QObject):
    sigLogMessage = Signal(str)


class WorkflowGuiLogHandler(logging.Handler):
    """Logging handler that appends records to a QPlainTextEdit (through a
    signal, so that other threads can log)."""

    def __init__(self, text_edit):
        super().__init__()
        self._text_edit = text_edit
        self._emitter = _WorkflowGuiLogEmitter()
        self._emitter.sigLogMessage.connect(self._appendText)

    def _appendText(self, text):
        self._text_edit.appendPlainText(text)
        scroll_bar = self._text_edit.verticalScrollBar()
        scroll_bar.setValue(scroll_bar.maximum())

    def emit(self, record):
        self._emitter.sigLogMessage.emit(self.format(record))


class WorkflowCardListWidget(QWidget):
    """Card of the sidebar: title and preview of the card's dialog. Dragged
    onto the canvas (`WorkflowSidebar.startDrag`) it adds the card.

    Args:
        functions (WorkflowBaseFunctions): The card type.
        parent: The workflow GUI (also used to render the preview).
        posData: Position data for the preview.
    """
    def __init__(
            self, functions: workflow_cards.WorkflowBaseFunctions,
            parent=None, posData=None
        ):
        super().__init__(parent=parent)

        self.functions = functions
        self._drag_pixmap = None

        self.thumbnail = QLabel(parent=self)
        self.thumbnail.setAlignment(Qt.AlignCenter)
        self.thumbnail.setPixmap(functions.renderDialogPreview(
            workflowGui=parent, posData=posData
        ))

        self.titleLabel = QLabel(functions.title, parent=self)
        self.titleLabel.setAlignment(Qt.AlignCenter)

        self.thumbnail.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.titleLabel.setAttribute(Qt.WA_TransparentForMouseEvents)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)
        layout.addWidget(self.titleLabel)
        layout.addWidget(self.thumbnail)

    def getDragPixmap(self):
        """Image of this card shown while dragging it (grabbed once)."""
        if self._drag_pixmap is None:
            self._drag_pixmap = self.grab()
        return self._drag_pixmap


class _WorkflowSidebarGroupHeaderWidget(QPushButton):
    """Clickable header used to expand/collapse a workflow sidebar subgroup."""

    def __init__(self, title, expanded=True, parent=None):
        super().__init__(parent=parent)
        self._title = title
        self.setCheckable(True)
        self.setChecked(expanded)
        self.setCursor(Qt.PointingHandCursor)
        self.setStyleSheet(
            "QPushButton {"
            "text-align: left;"
            "font-weight: bold;"
            "padding: 6px 8px;"
            "border: 2px solid #bdbdbd;"
            "border-radius: 4px;"
            "}"
        )
        self.toggled.connect(self._updateLabel)
        self._updateLabel(self.isChecked())

    def _updateLabel(self, expanded):
        prefix = '[ - ]' if expanded else '[ + ]'
        self.setText(f'{prefix} {self._title}')


class _ConnectionLine(QGraphicsLineItem):
    """Arrow of a connection, from an output circle to an input circle.
    Right-click shows its menu (Remove connection), middle-click removes it;
    while a connection is drawn, right-click cancels it.

    Args:
        line_key: The connection, ((output card ID, port), (input card ID,
            port)).
        start_circle (_InputOutputCircle): The output circle.
        end_circle (_InputOutputCircle): The input circle.
        zone (WorkflowZone): The canvas.
    """
    def __init__(self, line_key, start_circle, end_circle, zone):
        super().__init__()
        self.line_key = line_key
        self.start_circle = start_circle
        self.end_circle = end_circle
        self.workflowZone = zone
        self.setAcceptHoverEvents(True)
        pen = QPen(zone.painterColor)
        pen.setWidth(2)
        self.setPen(pen)
        self._blink_timer = None
        self._blink_stop_timer = None
        self._error_highlight_on = False
        self._original_pen_for_highlight = None
        self.updatePosition()

    def updatePosition(self):
        """Move the line to the current positions of its circles."""
        start = self.workflowZone.circleScenePos(self.start_circle)
        end = self.workflowZone.circleScenePos(self.end_circle)
        self.setLine(start.x(), start.y(), end.x(), end.y())

    def hasStaleCircles(self):
        """True once a card recreated its circles (`setAcceptedInputs`,
        `setOutputs`)."""
        return (
            self.start_circle not in self.start_circle.card.output_circles
            or self.end_circle not in self.end_circle.card.input_circles
        )

    def _buildTooltipText(self):
        output_card, output_port = self.start_circle.card, self.start_circle.index
        input_card, input_port = self.end_circle.card, self.end_circle.index
        input_accepted = input_card._getDialogInputTypesAccepted().get(input_port)
        input_current = input_card.dialog.curr_input_types.get(input_port)
        return qutils.wrap_tooltip(
            f"{_cardLabel(output_card)} output {output_port + 1} -> "
            f"{_cardLabel(input_card)} input {input_port + 1}\n"
            f"Output type: {_formatTypeInfo(output_card.output_types.get(output_port))}\n"
            f"Input accepts: {_formatTypeInfo(input_accepted)}\n"
            f"Input current: {_formatTypeInfo(input_current)}\n"
            "Right-click to remove the connection."
        )

    def _arrowSize(self):
        return max(8.0, self.pen().widthF() * 4.0)

    def boundingRect(self):
        # The arrowhead is wider than the pen: without this, removing or
        # moving the line leaves the arrowhead drawn on the canvas
        extra = self._arrowSize()
        return super().boundingRect().adjusted(-extra, -extra, extra, extra)

    def hoverEnterEvent(self, event):
        self.setToolTip(self._buildTooltipText())
        super().hoverEnterEvent(event)

    def hoverMoveEvent(self, event):
        # Keep tooltip synced with live type updates while hovering.
        self.setToolTip(self._buildTooltipText())
        super().hoverMoveEvent(event)

    def paint(self, painter, option, widget=None):
        """Paint the line with an arrowhead at the input end."""
        line = self.line()
        pen = self.pen()
        painter.setRenderHint(painter.Antialiasing, True)
        painter.setPen(pen)

        length = line.length()
        if length < 1e-6:
            return

        direction = QPointF(line.dx() / length, line.dy() / length)
        arrow_size = self._arrowSize()
        tip = line.p2()
        # Draw the shaft slightly shorter so the arrowhead is visually clear.
        painter.drawLine(line.p1(), tip - direction * (arrow_size * 0.8))

        base = tip - direction * arrow_size
        half_width = QPointF(-direction.y(), direction.x()) * (arrow_size * 0.5)
        painter.setBrush(pen.color())
        painter.drawPolygon(QPolygonF([tip, base + half_width, base - half_width]))

    def mousePressEvent(self, event):
        zone = self.workflowZone
        if event.button() == Qt.MiddleButton:
            zone.removeConnectionLine(self)
        elif event.button() == Qt.RightButton and zone.connection_start is not None:
            zone.cancelConnection()
        elif event.button() == Qt.RightButton:
            self._showContextMenu(event.screenPos())
        else:
            super().mousePressEvent(event)
            return
        event.accept()

    def _showContextMenu(self, screen_pos):
        """Show the menu of the connection (macOS has no middle button)."""
        menu = QMenu(self.workflowZone)
        removeAction = menu.addAction('Remove connection')
        if menu.exec_(screen_pos) is removeAction:
            self.workflowZone.removeConnectionLine(self)

    def highlightError(self, duration_ms=2200):
        """Blink the line in red to draw attention to an invalid connection."""
        # Restore the pen of a blink still running (it may be red)
        self.clearErrorHighlight()
        self._original_pen_for_highlight = QPen(self.pen())

        self._blink_timer = QTimer(self.workflowZone)
        self._blink_timer.timeout.connect(self._toggleErrorHighlightPen)
        self._blink_timer.start(120)

        self._blink_stop_timer = QTimer(self.workflowZone)
        self._blink_stop_timer.setSingleShot(True)
        self._blink_stop_timer.timeout.connect(self.clearErrorHighlight)
        self._blink_stop_timer.start(duration_ms)

    def _toggleErrorHighlightPen(self):
        pen = QPen(self._original_pen_for_highlight)
        self._error_highlight_on = not self._error_highlight_on
        if self._error_highlight_on:
            pen.setColor(QColor('#c62828'))
            pen.setWidth(max(3, pen.width() + 1))
        self.setPen(pen)

    def clearErrorHighlight(self, reset_pen=True):
        """Stop the error blink and optionally restore the original pen."""
        for timer in (self._blink_timer, self._blink_stop_timer):
            if timer is not None:
                timer.stop()
                timer.deleteLater()  # Parented to the canvas
        self._blink_timer = self._blink_stop_timer = None
        self._error_highlight_on = False
        if reset_pen and self._original_pen_for_highlight is not None:
            self.setPen(self._original_pen_for_highlight)
        self._original_pen_for_highlight = None


class _InputOutputCircle(QLabel):
    """Input or output port of a card, showing the port number. Click an
    output and then an input (or the other way round) to connect them;
    right-click cancels.

    The border has the color of the type (`_portColor`; the text color of
    the color scheme if untyped);
    ports accepting several types alternate the colors of the first two.

    Args:
        index (int): The 0-based port index.
        is_output (bool): True for an output port, False for an input.
        card (WorkflowCardZoneWidget): The card of the port.
        type_info: Workflow data class, list of them, or None.
    """
    def __init__(self, index: int, is_output: bool, card, type_info=None):
        super().__init__(str(index + 1))
        if isinstance(type_info, (list, tuple)) and len(type_info) == 1:
            type_info = type_info[0]
        self.index = index
        self.is_output = is_output
        self.card = card
        self.type_info = type_info
        self.is_alternating = (
            isinstance(type_info, (list, tuple)) and len(type_info) > 1
        )

        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet(
            "QLabel { min-width: 24px; min-height: 24px; "
            "padding: 2px; font-weight: bold; background-color: transparent; }"
        )
        self.setCursor(Qt.PointingHandCursor)

    def _buildPortTooltipText(self):
        zone = self.card.workflowZone
        port = (self.card.card_id, self.index)
        lines = [
            f"{'Output' if self.is_output else 'Input'} port {self.index + 1} "
            f"on {_cardLabel(self.card)}"
        ]
        if self.is_output:
            lines.append(
                f'Type: {_formatTypeInfo(self.card.output_types.get(self.index))}'
            )
            targets = [
                f' - {_cardLabel(zone.cardById(end_id))} input {end_idx + 1}'
                for start, (end_id, end_idx) in zone.lines if start == port
            ]
            lines.extend(
                ['Connected to:', *targets] if targets
                else ['Connected to: none']
            )
            lines.append('How to connect:')
            lines.append(
                ' - Click this output, then click a target input on another card.'
            )
        else:
            accepted = self.card._getDialogInputTypesAccepted().get(self.index)
            current = self.card.dialog.curr_input_types.get(self.index)
            lines.append(f'Accepts: {_formatTypeInfo(accepted)}')
            lines.append(f'Current: {_formatTypeInfo(current)}')
            sources = [
                f'{_cardLabel(zone.cardById(start_id))} output {start_idx + 1}'
                for (start_id, start_idx), end in zone.lines if end == port
            ]
            lines.append(
                f"Connected from: {sources[0] if sources else 'none'}"
            )
            lines.append('How to connect:')
            lines.append(' - Click a source output first, then click this input.')
            lines.append(
                ' - The images and segmentations of the experiment come from '
                f'the cards "{workflow_cards.WorkflowInputImgFunctions.title}" '
                f'and "{workflow_cards.WorkflowInputSegmFunctions.title}".'
            )
        lines.append(' - Right-click while connecting to cancel.')

        return qutils.wrap_tooltip('\n'.join(lines))

    def _portColor(self, type_value):
        """Border color for `type_value`: the type's color, the canvas'
        `painterColor` if untyped."""
        if type_value is None:
            return self.card.workflowZone.painterColor
        return QColor(type_value.color)

    def enterEvent(self, event):
        # Built when shown: types and connections change
        self.setToolTip(self._buildPortTooltipText())
        super().enterEvent(event)

    def paintEvent(self, event):
        """Paint the circle: solid, or dashes alternating two type colors."""
        super().paintEvent(event)
        rect = self.rect().adjusted(1, 1, -1, -1)
        radius = rect.width() / 2
        center = rect.center()

        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        if self.is_alternating:
            colors = [
                self._portColor(type_value) for type_value in self.type_info[:2]
            ]
            num_dashes = 12
            angle_step = 360.0 / num_dashes
            for i in range(num_dashes):
                pen = QPen(colors[i % 2])
                pen.setWidth(2)
                pen.setCapStyle(Qt.RoundCap)
                painter.setPen(pen)
                painter.drawArc(
                    int(center.x() - radius), int(center.y() - radius),
                    int(radius * 2), int(radius * 2),
                    int(i * angle_step * 16), int(angle_step * 16)
                )
        else:
            pen = QPen(self._portColor(self.type_info))
            pen.setWidth(2)
            painter.setPen(pen)
            painter.drawEllipse(center, int(radius), int(radius))
        painter.end()

    def mousePressEvent(self, event):
        """Left-click starts or completes a connection, right-click cancels
        the connection being drawn."""
        zone = self.card.workflowZone
        if event.button() == Qt.LeftButton:
            zone.handleCircleClick(
                self.card, self.is_output, self.index,
                zone.circleScenePos(self)
            )
            event.accept()
        elif event.button() == Qt.RightButton:
            zone.cancelConnection()
            event.accept()
        else:
            super().mousePressEvent(event)


class WorkflowCardZoneWidget(QWidget):
    """A card on the canvas: one workflow step with its dialog, preview and
    input/output circles. Left-drag moves it, double-click or the cog
    button opens its dialog, right-click shows its menu, middle-click
    deletes it.

    The mark in the top-left corner and the tool tip show the card's cache
    state on the preview Position (`setNodeInfo`, set by
    `preview.WorkflowPreview`); the eye button and the menu open the
    preview of its output (Preview card: of the output connected to its
    input, whose image the preview window also shows as its thumbnail).

    The card type (`functions`) gets the card's callbacks (`setAcceptedInputs`,
    `setOutputs`, `updatePreview`, ...) as attributes.

    The card's settings in the workflow are its confirmed content: the dialog
    content when the card was created or restored, at each OK, and after the
    workflow changed a closed dialog (input types, new experiment data). The
    undo states hold only confirmed content, and Cancel restores it in the
    dialog. A new card is unconfirmed until the first OK of its dialog: the
    undo states leave it out, so that OK is the undo step that adds it, and
    Cancel removes it. The undo step of an OK is the workflow when the
    dialog opened (its edits may remove connections and change dialogs
    downstream), or the current one if other undo steps came meanwhile.

    Args:
        functions (WorkflowBaseFunctions): The card type.
        posData: Position data of the loaded experiment, for the dialog.
        zone (WorkflowZone): The canvas.
        workflowGui (WorkflowGui): The workflow GUI.
        logger: Logger of the card and its dialog.
        show_initial_dialog (bool): Ask the card type's first question
            (`preInitWorkflowDialog`, if any) and open the dialog; False when
            restoring a saved card.
        preInitWorkflow_res: Saved answer to the first question.

    Attributes:
        dialog: The card's dialog; `dialog.curr_input_types_accepted` and
            `dialog.curr_input_types` map input index to the accepted and
            the connected type.
        output_types (dict): Maps output index to type.
        card_id (int): ID given by the canvas (None until added).
        graphics_proxy: Proxy of the card in the canvas scene.
    """
    def __init__(
            self, functions: workflow_cards.WorkflowBaseFunctions, posData,
            zone, workflowGui, logger=_logger, show_initial_dialog=True,
            preInitWorkflow_res=None
        ):
        super().__init__()

        self.workflowGui = workflowGui
        self.functions = functions
        self.logger = logger
        self.title = functions.title
        self.card_id = None
        self._drag_start_pos = None
        self.graphics_proxy = None
        self.workflowZone = zone
        self.input_circles = []
        self.output_circles = []
        self.output_types = {}
        # Set by the window when the dialog reports its selection
        self._has_invalid_selection = False
        self._invalid_selection_value = None
        self._creation_aborted = False
        # Cache mark (a key of NODE_MARKS, None: none)
        self._node_mark = None
        # Preview card: (card ID (str), signature) of the output whose image
        # the thumbnail shows (`preview.WorkflowPreviewWindow`), None: the
        # dialog
        self.thumbnailSource = None
        # When restoring state the card is already configured — no initial dialog.
        self._is_first_dialog_interaction_pending = show_initial_dialog
        # (workflow state, undo steps registered) when the dialog opened,
        # None if never opened (loading accepts the dialogs)
        self._workflow_at_open = None

        self.functions.setAcceptedInputs = self.setAcceptedInputs
        self.functions.setOutputs = self.setOutputs
        self.functions.getCurrentOutputs = lambda: copy.deepcopy(self.output_types)
        self.functions.updatePreview = self.updatePreview
        self.functions.updateTitle = self.updateTitle
        self.functions.notifySelectionInvalid = self._onDialogSelectionInvalid
        self.functions.notifySelectionValid = self._onDialogSelectionValid
        # Only some card types ask a first question (e.g. the model of the
        # Segment card) before their dialog is set up
        preInitWorkflowDialog = getattr(self.functions, 'preInitWorkflowDialog', None)

        # Restores pass the previously captured preInitWorkflow_res directly.
        if (
            preInitWorkflow_res is None
            and show_initial_dialog
            and preInitWorkflowDialog is not None
        ):
            preInitWorkflow_res = preInitWorkflowDialog(workflowGui=workflowGui)
            if preInitWorkflow_res is None:
                # Card is not in the scene yet; mark creation as aborted so callers
                # can skip adding this partially initialized widget.
                self._creation_aborted = True
                self.deleteLater()
                return
        self.preInitWorkflow_res = preInitWorkflow_res

        # Needed for stylesheet-driven background highlights and blink feedback.
        self.setAttribute(Qt.WA_StyledBackground, True)

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(6, 6, 6, 6)
        main_layout.setSpacing(6)

        self.inputs_container = QWidget()
        self.inputs_layout = QHBoxLayout(self.inputs_container)
        self.inputs_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.addWidget(self.inputs_container)

        title_layout = QHBoxLayout()
        self.idLabel = QLabel()
        self.idLabel.setAlignment(Qt.AlignCenter)
        self.idLabel.setAttribute(Qt.WA_TransparentForMouseEvents)
        title_layout.addWidget(self.idLabel)

        title_layout.addStretch()

        self.titleLabel = QLabel(functions.title)
        self.titleLabel.setAlignment(Qt.AlignCenter)
        self.titleLabel.setAttribute(Qt.WA_TransparentForMouseEvents)
        title_layout.addWidget(self.titleLabel)

        title_layout.addStretch()

        _btn_style = (
            "QPushButton { "
            "min-width: 18px; max-width: 18px; "
            "min-height: 18px; max-height: 18px; "
            "padding: 0px; border-radius: 9px; "
            "} "
        )
        self.settingsButton = QPushButton(parent=self)
        self.settingsButton.setIcon(QIcon(':cog.svg'))
        self.settingsButton.setToolTip('Open settings')
        self.settingsButton.setStyleSheet(_btn_style)
        self.settingsButton.clicked.connect(self._openDialog)
        title_layout.addWidget(self.settingsButton)

        self.previewButton = QPushButton(parent=self)
        self.previewButton.setIcon(QIcon(':eye.svg'))
        self.previewButton.setStyleSheet(_btn_style)
        self.previewButton.clicked.connect(self._previewOutput)
        title_layout.addWidget(self.previewButton)
        # Shown once the card has outputs (`setOutputs`)
        self.previewButton.hide()

        self.deleteButton = QPushButton(parent=self)
        self.deleteButton.setIcon(QIcon(':file-exit.svg'))
        self.deleteButton.setToolTip('Delete card')
        self.deleteButton.setStyleSheet(_btn_style)
        self.deleteButton.clicked.connect(self._deleteCard)
        title_layout.addWidget(self.deleteButton)

        main_layout.addLayout(title_layout)

        self.thumbnail = QLabel()
        self.thumbnail.setAlignment(Qt.AlignCenter)
        self.thumbnail.setAttribute(Qt.WA_TransparentForMouseEvents)
        main_layout.addWidget(self.thumbnail)

        self.outputs_container = QWidget()
        self.outputs_layout = QHBoxLayout(self.outputs_container)
        self.outputs_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.addWidget(self.outputs_container)

        self.dialog = self.functions.setupDialog_cb(
            workflowGui=workflowGui, posData=posData, logger=self.logger,
            preInitWorkflow_res=preInitWorkflow_res
        )
        self.functions.initializeDialog_cb(self.dialog)
        self._confirmContent()

        self.dialog.sigCancelClicked.connect(self._onDialogCancelled)
        self.dialog.sigOkClicked.connect(self._onDialogAccepted)
        # The dialogs hide after OK and Cancel (`eventFilter`)
        self.dialog.installEventFilter(self)
        # open the dialog immediately for user-driven card creation, but not when restoring
        if show_initial_dialog:
            self._openDialog()

    def _confirmContent(self):
        """Make the dialog content the card's confirmed content (its
        settings in the undo states, restored by Cancel)."""
        self._confirmed_content = copy.deepcopy(self.dialog.getContent())

    def _onDialogCancelled(self):
        """Restore the confirmed content in the dialog; cancelling the first
        dialog removes the card (it is in no undo state: no undo step, and
        the workflow stays saved if nothing else changed)."""
        if self._is_first_dialog_interaction_pending:
            self.workflowZone.removeCard(self)
            # Its Hide event comes after the removal (`eventFilter`): the
            # snapshot may have waited for this dialog
            self.workflowGui.preview.dialogHidden()
            return

        self.dialog.setContent(copy.deepcopy(self._confirmed_content))
        # The label may count issues of the discarded content (refreshed
        # meanwhile by changes elsewhere)
        self.workflowGui._refreshWorkflowValidationLabel()
        # The Preview card keeps the image it shows (content: {})
        if not self.functions.previews_input:
            self.updatePreview()

    def _onDialogAccepted(self):
        """Confirm the dialog content. The undo step reverts the workflow
        to when the dialog opened (also the connections and the dialogs
        downstream that its edits changed), or, if other undo steps came
        meanwhile, only this card's content (at the first OK: removes the
        card)."""
        # The workflow with the previous content (without the card if new)
        previous_state = self.workflowGui._captureWorkflowState()
        if self._workflow_at_open is not None:
            state_at_open, steps_at_open = self._workflow_at_open
            if steps_at_open == self.workflowGui._undo_steps_registered:
                previous_state = state_at_open
        # Only the first OK: the Preview card keeps the image it shows
        # (`PreviewFunctions.initializeDialog_cb`)
        if (
                self.functions.previews_input
                and self._is_first_dialog_interaction_pending
            ):
            self.updatePreview()
        self._is_first_dialog_interaction_pending = False
        self._confirmContent()
        self.workflowGui._registerWorkflowChange(previous_state)

    def eventFilter(self, obj, event):
        """A closed dialog confirmed or restored its content: the preview
        can take a new snapshot of the workflow."""
        if (
                obj is self.dialog and event.type() == QEvent.Hide
                and self.card_id in self.workflowZone.cards
            ):
            self.workflowGui.preview.dialogHidden()
        return super().eventFilter(obj, event)

    def setNodeInfo(self, mark, tooltip):
        """Show the cache state on the preview Position: `mark` (a key of
        `NODE_MARKS`, None for none) as a dot in the top-left corner and
        `tooltip` as the card's tool tip."""
        self._node_mark = mark
        self.setToolTip(tooltip)
        self.update()

    def _getDialogInputTypesAccepted(self):
        """Return dialog accepted input types."""
        return self.dialog.curr_input_types_accepted

    def _inheritDimensionsFromFirstInput(self, type_value):
        """Return `type_value` with the sizes it leaves unset taken from the
        type connected to input 0 (both image or segmentation types)."""
        first_input_type = _normalizeTypeInfo(self.dialog.curr_input_types.get(0))
        if not (
            isinstance(type_value, _SIZED_TYPES)
            and isinstance(first_input_type, _SIZED_TYPES)
        ):
            return type_value

        own_sizes = _sizes(type_value)
        inherited = {
            f'Size{dim}': size
            for dim, size in _sizes(first_input_type).items()
            if dim not in own_sizes
        }
        return dataclasses.replace(type_value, **inherited)

    def _verifyAcceptedInputTypes(self, input_types_accepted):
        """Log the connected input types that the new accepted types refuse."""
        for input_idx, accepted in input_types_accepted.items():
            concrete = _normalizeTypeInfo(self.dialog.curr_input_types.get(input_idx))
            if concrete is None:
                continue
            if not self.workflowZone._areTypesCompatible(concrete, accepted):
                accepted_values = accepted if isinstance(accepted, list) else [accepted]
                self.logger.info(
                    f"Input {input_idx + 1} type verification failed: "
                    f"connected type '{concrete}' does not match accepted types {accepted_values}."
                )

    def updateTitle(self, new_title):
        self.title = new_title
        self.titleLabel.setText(new_title)

    def _onDialogSelectionInvalid(self, value):
        """Forward a dialog-level invalid-selection notification to WorkflowGui."""
        self.workflowGui._onCardSelectionInvalid(self, value)

    def _onDialogSelectionValid(self):
        """Forward a dialog-level valid-selection notification to WorkflowGui."""
        self.workflowGui._onCardSelectionValid(self)

    def paintEvent(self, event):
        """Paint the card with a rounded border."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        pen = QPen(QColor("#555"))
        pen.setWidth(2)
        painter.setPen(pen)
        painter.drawRoundedRect(self.rect().adjusted(0, 0, -1, -1), 8, 8)
        if self._node_mark is not None:
            color = NODE_MARKS[self._node_mark][1]
            if color is None:
                ring = QPen(QColor(NODE_MARK_RING_COLOR))
                ring.setWidth(2)
                painter.setPen(ring)
                painter.setBrush(Qt.NoBrush)
            else:
                painter.setPen(Qt.NoPen)
                painter.setBrush(QColor(color))
            painter.drawEllipse(5, 5, 8, 8)
        painter.end()
        super().paintEvent(event)

    def _rebuildCircles(self, layout, circles, types, is_output):
        """Replace the circles in `layout` by one per port of `types`
        ({index: type})."""
        while layout.count():
            widget = layout.takeAt(0).widget()
            if widget is not None:  # Stretches have no widget
                widget.deleteLater()
        circles.clear()
        layout.addStretch()
        for i, type_info in types.items():
            circle = _InputOutputCircle(i, is_output, self, type_info=type_info)
            circles.append(circle)
            layout.addWidget(circle)
            layout.addStretch()

    def setAcceptedInputs(self, inputs=None):
        """Set the input ports and the types they accept.

        Args:
            inputs: {index: accepted type(s)}, a number of untyped inputs, or
                None for no inputs. Connections to inputs that are gone are
                removed.
        """
        if isinstance(inputs, dict):
            n = max(inputs) + 1 if inputs else 0
            input_types_accepted = {
                idx: _normalizeTypeInfo(inputs.get(idx)) for idx in range(n)
            }
        else:
            n = inputs or 0
            input_types_accepted = dict.fromkeys(range(n))

        # Kept up to date by updateInputTypes; not every dialog sets it up
        if not hasattr(self.dialog, 'curr_input_types'):
            self.dialog.curr_input_types = dict.fromkeys(range(n))
        self._verifyAcceptedInputTypes(input_types_accepted)
        self.dialog.curr_input_types_accepted = input_types_accepted
        self._rebuildCircles(
            self.inputs_layout, self.input_circles, input_types_accepted,
            is_output=False
        )

        if self.card_id is None:
            return  # Not on the canvas yet

        self.workflowZone.removeLineKeys([
            line_key for line_key in self.workflowZone.lines
            if line_key[1][0] == self.card_id and line_key[1][1] >= n
        ])
        self.workflowZone.syncCardInputTypes(self.card_id)
        # Defer rebuild until layout has been processed
        QTimer.singleShot(0, self.workflowZone.rebuildConnectionLines)

    def setOutputs(self, outputs=None):
        """Set the output ports and their types.

        Sizes the types leave unset are taken from the type of input 0.
        Connections from outputs that are gone are removed and the cards
        downstream get the new types.

        Args:
            outputs (dict or None): {index: type}, or None for no outputs.
        """
        if outputs is None:
            outputs = {}
        elif not isinstance(outputs, dict):
            raise ValueError("Output specification must be a dict mapping index to type, or None to clear outputs.")

        n = max(outputs) + 1 if outputs else 0
        output_types = {
            idx: self._inheritDimensionsFromFirstInput(
                _normalizeTypeInfo(outputs.get(idx))
            )
            for idx in range(n)
        }
        outputs_changed = output_types != self.output_types
        self.output_types = output_types
        self.updatePreviewButton()
        self._rebuildCircles(
            self.outputs_layout, self.output_circles, output_types,
            is_output=True
        )

        if self.card_id is None:
            return  # Not on the canvas yet

        self.workflowZone.removeLineKeys([
            line_key for line_key in self.workflowZone.lines
            if line_key[0][0] == self.card_id and line_key[0][1] >= n
        ])
        if outputs_changed:
            # Let direct downstream dialogs react first; any further
            # propagation happens when they emit their own output changes.
            self.workflowZone.updateDownstreamInputTypes(self.card_id)
        # Defer rebuild until layout has been processed
        QTimer.singleShot(0, self.workflowZone.rebuildConnectionLines)

    def updateInputTypes(self, input_types):
        """For updating what input a card actually gets (not what it accepts)!

        Args:
            input_types (dict): Maps input index to the type of data currently connected.
        """
        self.functions.updateInputTypes(self.dialog, input_types)
        # The dialog may adapt its content (e.g. the z-slice maximum);
        # an open dialog keeps the confirmed content until OK
        if not self.dialog.isVisible():
            self._confirmContent()

    def mousePressEvent(self, event):
        """Left button drags the card, middle button deletes it, right
        button opens its menu."""
        if event.button() == Qt.LeftButton:
            self._drag_start_pos = event.globalPos()
            # main.json saves the positions: a move is a change to undo
            self._proxy_pos_before_drag = self.graphics_proxy.pos()
            self._state_before_drag = self.workflowGui._captureWorkflowState()
            event.accept()
        elif event.button() == Qt.MiddleButton:
            self._deleteCard()
            event.accept()
        elif event.button() == Qt.RightButton:
            self._showContextMenu(event.globalPos())
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event):
        """Open card settings on left-button double-click."""
        if event.button() == Qt.LeftButton:
            # Stop the drag started by the first click.
            self._drag_start_pos = None
            self._openDialog()
            event.accept()
        else:
            super().mouseDoubleClickEvent(event)

    def _showContextMenu(self, global_pos):
        """Show card context menu with common card/connection actions."""
        menu = QMenu(self)
        actions = {
            menu.addAction('Open dialog'): self._openDialog,
            menu.addAction('Delete card'): self._deleteCard,
        }
        if self.output_types or self.functions.previews_input:
            previewAction = menu.addAction('Preview output...')
            previewAction.setEnabled(bool(self.workflowGui.data))
            actions[previewAction] = self._previewOutput
        menu.addSeparator()
        removeConnections = partial(
            self.workflowZone.removeCardConnections, self.card_id
        )
        actions[menu.addAction('Delete all incoming connections')] = partial(
            removeConnections, remove_incoming=True, remove_outgoing=False
        )
        actions[menu.addAction('Delete all outgoing connections')] = partial(
            removeConnections, remove_incoming=False, remove_outgoing=True
        )

        selected_action = menu.exec_(global_pos)
        if selected_action is not None:
            actions[selected_action]()

    def mouseMoveEvent(self, event):
        """Move the card and its connection lines while left-dragging."""
        if self._drag_start_pos is not None:
            delta = event.globalPos() - self._drag_start_pos
            self.graphics_proxy.moveBy(delta.x(), delta.y())
            self._drag_start_pos = event.globalPos()
            self.workflowZone.updateConnectionLines()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            if (
                self._drag_start_pos is not None
                and self.graphics_proxy.pos() != self._proxy_pos_before_drag
            ):
                # Positions change no signature: no new preview snapshot
                self.workflowGui._registerWorkflowChange(
                    self._state_before_drag, previewChanged=False
                )
            self._drag_start_pos = None
            self.workflowZone.updateConnectionLines()
        super().mouseReleaseEvent(event)

    def _openDialog(self):
        """Open the configuration dialog for this card."""
        # Reopening an open dialog keeps the workflow from its first opening
        if not self.dialog.isVisible():
            self._workflow_at_open = (
                self.workflowGui._captureWorkflowState(),
                self.workflowGui._undo_steps_registered,
            )
        self.functions.runDialog_cb(self.dialog)

    def updatePreviewButton(self):
        """Show the preview button on cards with outputs and on the Preview
        card, enabled while the window has data (`WorkflowGui.data`)."""
        self.previewButton.setVisible(
            bool(self.output_types) or self.functions.previews_input
        )
        hasData = bool(self.workflowGui.data)
        self.previewButton.setEnabled(hasData)
        self.previewButton.setToolTip(
            'Preview output' if hasData
            else 'Preview output (load images first)'
        )

    def _previewOutput(self):
        """Open the preview of this card's output (`WorkflowPreview`; of a
        Preview card, the output connected to its input)."""
        self.workflowGui.preview.showCard(self.card_id)

    def _deleteCard(self):
        """Delete this card and its dialog from the workflow zone."""
        self.workflowZone.removeCard(self)

    def updatePreview(self):
        """Update the preview image by capturing the current dialog state."""
        self.thumbnail.setPixmap(self.functions.getDialogPreview(self.dialog))
        self.thumbnailSource = None


class WorkflowSidebar(QListWidget):
    """Sidebar with the card types, in collapsible groups. Cards are dragged
    from here onto the canvas (`WorkflowZone`) with their preview as drag
    image."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._groups = {}  # group name: (header button, card items)

    def clear(self):
        """Clear sidebar items and reset accordion bookkeeping."""
        self._groups.clear()
        super().clear()

    def addGroupHeader(self, group_name, expanded=True):
        """Add an accordion header item for a subgroup."""
        header_item = QListWidgetItem()
        header_item.setFlags(Qt.ItemIsEnabled)
        self.addItem(header_item)

        header_widget = _WorkflowSidebarGroupHeaderWidget(
            group_name, expanded=expanded, parent=self,
        )
        header_widget.toggled.connect(
            partial(self._setGroupExpanded, group_name)
        )
        header_item.setSizeHint(header_widget.sizeHint())
        self.setItemWidget(header_item, header_widget)
        self._groups[group_name] = (header_widget, [])

    def registerGroupItem(self, group_name, item):
        """Associate a card item with an existing subgroup."""
        header_widget, items = self._groups[group_name]
        items.append(item)
        item.setHidden(not header_widget.isChecked())

    def _setGroupExpanded(self, group_name, expanded):
        """Hide/show the card items of a subgroup."""
        for item in self._groups[group_name][1]:
            item.setHidden(not expanded)

    def startDrag(self, supportedActions):
        """Drag the selected card with its preview as drag image."""
        items = self.selectedItems()
        if not items:
            return

        item = items[0]
        card_data = item.data(Qt.UserRole)
        if card_data is None:  # Group header
            return

        widget = self.itemWidget(item)
        if widget is None:  # Sidebar built without the card previews
            return super().startDrag(supportedActions)

        drag = QDrag(self)
        drag.setPixmap(widget.getDragPixmap())
        mimedata = QMimeData()
        mimedata.setText(card_data.title)
        mimedata.setData(
            'application/x-workflow-card', card_data.title.encode('utf-8')
        )
        drag.setMimeData(mimedata)
        # Keep the cursor where it grabbed the card
        drag.setHotSpot(QCursor.pos() - widget.mapToGlobal(widget.rect().topLeft()))
        drag.exec_(supportedActions)


class WorkflowZone(QGraphicsView):
    """The canvas where cards are arranged and connected.

    Cards are dropped from the sidebar, dragged around and connected by
    clicking an output and an input circle. Right-click on a line shows its
    menu (Remove connection), middle-click removes it.

    Signals:
        sigItemDropped(str, int, int): Card title and scene position of a
            card dropped from the sidebar.

    Attributes:
        cards (dict): Maps card_id to graphics proxy widget.
        lines (list): Connections as ((from_id, from_port), (to_id, to_port)).
        line_to_visual_line_mapping (dict): Maps connections to their
            `_ConnectionLine` (none for ports a card does not have).
        unique_card_id (int): ID of the next card added.
        connection_start (tuple): (card, is_output, index, scene_pos) of the
            first circle clicked while connecting.
        temp_line: Dashed line drawn while connecting.
    """
    sigItemDropped = Signal(str, int, int)

    def __init__(self, parent=None, logger=_logger):
        """
        Args:
            parent (WorkflowGui): The workflow GUI.
            logger: Logger of the canvas actions.
        """
        self.logger = logger
        self.workflowGui = parent
        super().__init__(parent)
        # Lines and untyped ports (black is invisible in the dark scheme);
        # read once: the color scheme changes after a restart
        self.painterColor = QColor(*_palettes.getPainterColor())
        self.scene = QGraphicsScene()
        self.setScene(self.scene)
        self.setStyleSheet("QGraphicsView { border: 3px dashed gray }")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setDragMode(QGraphicsView.NoDrag)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.MinimalViewportUpdate)
        self.setAcceptDrops(True)
        self.cards = dict()  # {unique_card_id: proxy_widget}
        self.lines = []  # List of tuples: ((card_id_from, out_idx), (card_id_to, in_idx))
        self.unique_card_id = 0
        self.line_to_visual_line_mapping = {}

        self.connection_start = None
        self.temp_line = None

        self.placeholder = QLabel()
        self.placeholder.setTextFormat(Qt.RichText)
        self.setDataLoaded(False)
        self.placeholder.setAlignment(Qt.AlignCenter)
        self.placeholder_proxy = self.scene.addWidget(self.placeholder)
        self.placeholder_proxy.setPos(0, 0)

    def setDataLoaded(self, loaded):
        """Show what to do next on the empty canvas: create or load a
        workflow, or (once experiment data is loaded) drop cards."""
        if loaded:
            text = (
                'To create your workflow, drag cards from the "Cards" '
                'sidebar on the left and drop them here.'
            )
        else:
            text = (
                'To create a new workflow, click '
                '<img src=":file-new.svg" width="16" height="16"> '
                '("New workflow file...") in the top-left toolbar, or click '
                '<img src=":file-open.svg" width="16" height="16"> to load '
                'one. Click <img src=":info.svg" width="16" height="16"> for '
                'help.'
            )
        self.placeholder.setText(text)
        self.placeholder.adjustSize()

    @property
    def connection_lines(self):
        """The drawn connection lines (`_ConnectionLine`)."""
        return list(self.line_to_visual_line_mapping.values())

    def cardById(self, card_id):
        return self.cards[card_id].widget()

    def circleScenePos(self, circle):
        """Scene position of the center of a port circle."""
        center = circle.mapToGlobal(circle.rect().center())
        return self.mapToScene(self.mapFromGlobal(center))

    @contextmanager
    def _undoableChange(self):
        """Record the workflow change made in the `with` block for undo and
        mark the workflow as modified (nothing while the history restores a
        state)."""
        if self.workflowGui._history_restoring:
            yield
            return
        previous_state = self.workflowGui._captureWorkflowState()
        yield
        self.workflowGui._refreshWorkflowValidationLabel()
        self.workflowGui._registerWorkflowChange(previous_state)

    def addCard(self, card_widget, x, y, card_id=None):
        """Add a card to the canvas at the scene position (x, y), with the
        ID `card_id` (int, not on the canvas; default: a new one)."""
        proxy = self.scene.addWidget(card_widget)
        proxy.setPos(QPointF(x, y))
        proxy.setCacheMode(proxy.CacheMode.DeviceCoordinateCache)
        if card_id is None:
            card_id = self.unique_card_id
        self.unique_card_id = max(self.unique_card_id, card_id + 1)
        card_widget.graphics_proxy = proxy
        card_widget.card_id = card_id
        card_widget.idLabel.setText(f"ID: {card_id}")
        self.cards[card_id] = proxy
        self.placeholder_proxy.hide()
        self.logger.info(
            f"Added card ID={card_id} title='{card_widget.title}' at ({x}, {y})."
        )

    def syncCardInputTypes(self, card_id):
        """Sync a card's concrete input types from its incoming connections."""
        if card_id not in self.cards:
            return  # removeCard removes the card before its connections

        card = self.cardById(card_id)
        input_types = dict.fromkeys(range(len(card.input_circles)))
        for (start_card_id, start_idx), (end_card_id, end_idx) in self.lines:
            # A loaded workflow may connect inputs the card does not have
            if end_card_id == card_id and end_idx in input_types:
                start_card = self.cardById(start_card_id)
                input_types[end_idx] = start_card.output_types.get(start_idx)
        card.updateInputTypes(input_types)

    def removeLineKeys(self, line_keys):
        """Remove connections (and their lines), then sync the inputs they
        fed."""
        for line_key in line_keys:
            self.lines.remove(line_key)
            visual_line = self.line_to_visual_line_mapping.pop(line_key, None)
            if visual_line is not None:  # None: port not on the card (drawConnection)
                self.scene.removeItem(visual_line)
            (start_card_id, start_port), (end_card_id, end_port) = line_key
            self.logger.info(
                f"Removed connection: card {start_card_id} output {start_port + 1} -> "
                f"card {end_card_id} input {end_port + 1}."
            )

        for card_id in {line_key[1][0] for line_key in line_keys}:
            self.syncCardInputTypes(card_id)

    def removeCardConnections(self, card_id, remove_incoming=True, remove_outgoing=True):
        """Remove incoming/outgoing connections for a card and track history."""
        lines_to_remove = [
            line_key for line_key in self.lines
            if (remove_outgoing and line_key[0][0] == card_id)
            or (remove_incoming and line_key[1][0] == card_id)
        ]
        if not lines_to_remove:
            return

        with self._undoableChange():
            self.removeLineKeys(lines_to_remove)

    def removeCard(self, card_widget):
        """Remove a card and all its connections from the canvas."""
        card_id = card_widget.card_id
        if card_id not in self.cards:
            return  # Not added (first dialog cancelled early) or removed already

        if self.connection_start is not None and self.connection_start[0] is card_widget:
            self.cancelConnection()
        with self._undoableChange():
            self.scene.removeItem(self.cards.pop(card_id))
            self.removeLineKeys([
                line_key for line_key in self.lines
                if line_key[0][0] == card_id or line_key[1][0] == card_id
            ])
            # The dialog is parented to the window, not to the card
            card_widget.dialog.deleteLater()
            card_widget.deleteLater()
            if not self.cards:
                self.placeholder_proxy.show()
            self.logger.info(f"Removed card ID={card_id} title='{card_widget.title}'.")

    def handleCircleClick(self, card, is_output, index, scene_pos):
        """The first click on a circle starts a connection, the second one
        connects the two ports if one is an output and the other an input of
        another card (else the connection is cancelled)."""
        if self.connection_start is None:
            self.connection_start = (card, is_output, index, scene_pos)
            return

        start_card, start_is_output, start_index, _ = self.connection_start
        if start_is_output != is_output and start_card != card:
            # createConnection refuses occupied inputs
            self.createConnection(start_card, start_is_output, start_index, card, is_output, index)
        self.cancelConnection()

    def _areTypesCompatible(self, output_type, input_type_accepted):
        """Whether an output type fits the accepted input type(s).

        Untyped (None) sides always fit. Otherwise the kind must match one of
        the accepted types and the sizes set on both sides must be equal.
        Raises TypeError for values that are not workflow data classes.
        """
        accepted_values = (
            input_type_accepted if isinstance(input_type_accepted, (list, tuple))
            else [input_type_accepted]
        )
        for value in (output_type, *accepted_values):
            if value is not None and not workflow_data_types.is_workflow_data_class(value):
                raise TypeError(f'Unsupported workflow type: {value!r}')

        if output_type is None or input_type_accepted is None:
            return True

        output_type_name = workflow_data_types.workflow_type_name(output_type)
        output_sizes = _sizes(output_type)

        def fits(accepted):
            if accepted is None:
                return True
            if workflow_data_types.workflow_type_name(accepted) != output_type_name:
                return False
            return all(
                output_sizes[dim] == size
                for dim, size in _sizes(accepted).items() if dim in output_sizes
            )

        return any(fits(accepted) for accepted in accepted_values)

    def createConnection(self, card1, is_out1, idx1, card2, is_out2, idx2):
        """Connect an output and an input port (given in either order)."""
        if is_out1:
            line_key = ((card1.card_id, idx1), (card2.card_id, idx2))
        else:
            line_key = ((card2.card_id, idx2), (card1.card_id, idx1))
        input_card_id, input_idx = line_key[1]

        # Inputs take one connection. Checked here for both click orders and
        # for loaded workflows: a second key for the same input kept the
        # input occupied and its arrow drawn after "Removed connection".
        if any(key[1] == line_key[1] for key in self.lines):
            self.logger.info(
                f"Input {input_idx + 1} of card {input_card_id} "
                "already has a connection. Inputs can only have one "
                "connection."
            )
            return

        with self._undoableChange():
            self.lines.append(line_key)
            self.syncCardInputTypes(input_card_id)
            self.drawConnection(line_key)
        self.logger.info(
            f"Created connection: card {line_key[0][0]} output {line_key[0][1] + 1} -> "
            f"card {input_card_id} input {input_idx + 1}."
        )

    def drawConnection(self, line_key):
        """Draw the line of a connection, from the output to the input."""
        (start_card_id, start_idx), (end_card_id, end_idx) = line_key
        output_circles = self.cardById(start_card_id).output_circles
        input_circles = self.cardById(end_card_id).input_circles
        # A loaded workflow may connect ports the cards do not have
        if start_idx >= len(output_circles) or end_idx >= len(input_circles):
            return

        line = _ConnectionLine(
            line_key, output_circles[start_idx], input_circles[end_idx], self
        )
        self.scene.addItem(line)
        self.line_to_visual_line_mapping[line_key] = line

    def removeConnectionLine(self, line):
        """Remove the connection of a line (its menu or middle-click)."""
        line.clearErrorHighlight(reset_pen=False)
        with self._undoableChange():
            self.removeLineKeys([line.line_key])

    def updateConnectionLines(self):
        """Move the lines to the current circle positions."""
        lines = self.connection_lines
        if any(line.hasStaleCircles() for line in lines):
            # The circles were recreated (setAcceptedInputs/setOutputs, which
            # remove the connections of ports that are gone): redraw, never
            # remove the connections themselves
            self.rebuildConnectionLines()
            return
        for line in lines:
            line.updatePosition()

    def rebuildConnectionLines(self):
        """Redraw every connection line (circles were recreated)."""
        for line in self.connection_lines:
            line.clearErrorHighlight(reset_pen=False)
            self.scene.removeItem(line)
        self.line_to_visual_line_mapping.clear()
        for line_key in self.lines:
            self.drawConnection(line_key)

    def clearConnectionErrorHighlights(self):
        """Stop error animations on all visual connection lines."""
        for line in self.connection_lines:
            line.clearErrorHighlight(reset_pen=True)

    def highlightConnectionKeys(self, line_keys, duration_ms=2200):
        """Blink the lines of connections (that have one)."""
        for line_key in line_keys:
            visual_line = self.line_to_visual_line_mapping.get(line_key)
            if visual_line is not None:
                visual_line.highlightError(duration_ms=duration_ms)

    def updateDownstreamInputTypes(self, source_card_id):
        """Sync the concrete input types of directly connected downstream cards.

        Further propagation is intentionally dialog-driven: each downstream card
        reacts in updatedInputTypes(), may emit output-type changes, and its own
        setOutputs() call will then trigger the next downstream sync.
        """
        downstream_card_ids = {
            end_card_id
            for (start_card_id, _), (end_card_id, _) in self.lines
            if start_card_id == source_card_id
        }
        for downstream_card_id in downstream_card_ids:
            self.syncCardInputTypes(downstream_card_id)

    def cancelConnection(self):
        """Cancel the current connection being drawn"""
        if self.temp_line is not None:
            self.scene.removeItem(self.temp_line)
            self.temp_line = None
        self.connection_start = None

    def mouseMoveEvent(self, event):
        """Draw a dashed line to the cursor while connecting."""
        if self.connection_start is not None:
            start_pos = self.connection_start[3]
            current_scene_pos = self.mapToScene(event.pos())
            if self.temp_line is None:
                self.temp_line = QGraphicsLineItem()
                pen = QPen(QColor(100, 100, 100))
                pen.setWidth(2)
                pen.setStyle(Qt.DashLine)
                self.temp_line.setPen(pen)
                self.scene.addItem(self.temp_line)
            self.temp_line.setLine(
                start_pos.x(), start_pos.y(),
                current_scene_pos.x(), current_scene_pos.y()
            )

        super().mouseMoveEvent(event)

    def dragEnterEvent(self, event):
        mime = event.mimeData()
        if mime.hasFormat('application/x-workflow-card') or mime.hasText():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event):
        # Without this, the drop is rejected
        self.dragEnterEvent(event)

    def dropEvent(self, event):
        scene_pos = self.mapToScene(event.pos())
        mime = event.mimeData()
        if mime.hasFormat('application/x-workflow-card'):
            card_name = bytes(mime.data('application/x-workflow-card')).decode('utf-8')
            self.sigItemDropped.emit(card_name, int(scene_pos.x()), int(scene_pos.y()))
            event.acceptProposedAction()
        else:
            event.ignore()

    def mousePressEvent(self, event):
        """Right-click cancels the connection being drawn."""
        if event.button() == Qt.RightButton and self.connection_start is not None:
            self.cancelConnection()
            event.accept()
        else:
            super().mousePressEvent(event)
