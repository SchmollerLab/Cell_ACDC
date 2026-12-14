"""Widgets of the workflow GUI canvas: the card sidebar, the cards with
their input/output circles, the connection lines and the canvas.
"""
from qtpy.QtGui import (
    QIcon, QDrag, QCursor, QPainterPath, QPen, QColor, QPolygonF, QPainter,
)
from qtpy.QtWidgets import (
    QWidget, QHBoxLayout, QListWidget, QListWidgetItem, QLabel, QVBoxLayout,
    QSizePolicy, QGraphicsView, QGraphicsScene, QGraphicsLineItem, QPushButton,
    QMenu,
)
from qtpy.QtCore import Signal, Qt, QMimeData, QPointF, QTimer, QObject

import copy
import logging

from cellacdc import qutils

from . import cards as workflow_cards
from . import data_types as workflow_data_types

# Default for cards and canvas created without the window's logger (the card
# dialogs call `logger.info`)
_logger = logging.getLogger(__name__)


class _WorkflowGuiLogEmitter(QObject):
    sigLogMessage = Signal(str)


class WorkflowGuiLogHandler(logging.Handler):
    """Logging handler that appends records to a QPlainTextEdit."""

    def __init__(self, text_edit):
        super().__init__()
        self._text_edit = text_edit
        self._emitter = _WorkflowGuiLogEmitter()
        self._emitter.sigLogMessage.connect(self._appendText)

    def _appendText(self, text):
        if self._text_edit is None:
            return
        self._text_edit.appendPlainText(text)
        scroll_bar = self._text_edit.verticalScrollBar()
        scroll_bar.setValue(scroll_bar.maximum())

    def emit(self, record):
        try:
            text = self.format(record)
        except Exception:
            text = record.getMessage()
        self._emitter.sigLogMessage.emit(str(text))


class WorkflowCardListWidget(QWidget):
    """Widget representing a workflow card item in the sidebar.
    
    Displays a preview thumbnail and title for a workflow card in the sidebar.
    This widget is used in the WorkflowSidebar and supports drag-and-drop
    operations to add cards to the workflow zone.
    
    Args:
        functions (WorkflowBaseFunctions): The workflow functions object containing
            the dialog class and title.
        parent: Parent widget.
        render_preview (bool): Whether to render a preview image. Defaults to True.
        posData: Position data for preview rendering.
    
    Attributes:
        functions (WorkflowBaseFunctions): The associated workflow functions.
        thumbnail (QLabel): Label displaying the preview image.
        titleLabel (QLabel): Label displaying the card title.
    """
    def __init__(self, functions: workflow_cards.WorkflowBaseFunctions, parent=None,
                 render_preview=True, posData=None):
        super().__init__(parent=parent)
        
        self.functions = functions
        self.title = functions.title
        self._drag_pixmap = None  # Cache the drag pixmap
        
        self.thumbnail = QLabel(parent=self)
        self.thumbnail.setAlignment(Qt.AlignCenter)
        
        if render_preview:
            preview = functions.renderDialogPreview(parent=self, 
                                                    workflowGui=parent, 
                                                    posData=posData)
            self.thumbnail.setPixmap(preview)
        
        self.titleLabel = QLabel(functions.title, parent=self)
        self.titleLabel.setAlignment(Qt.AlignCenter)
        
        self.thumbnail.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.titleLabel.setAttribute(Qt.WA_TransparentForMouseEvents)
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)
        layout.addWidget(self.titleLabel)
        layout.addWidget(self.thumbnail)
        
        self.setLayout(layout)
    
    def getDragPixmap(self):
        """Get or create the cached drag pixmap for this card.
        
        The pixmap is created once and cached for efficiency, so subsequent
        drag operations don't need to re-render the widget.
        
        Returns:
            QPixmap: A screenshot/rendering of this card widget.
        """
        if self._drag_pixmap is None:
            self._drag_pixmap = self.grab()
        return self._drag_pixmap


class _WorkflowSidebarGroupHeaderWidget(QPushButton):
    """Clickable header used to expand/collapse a workflow sidebar subgroup."""

    def __init__(self, title, expanded=True, parent=None):
        super().__init__(parent=parent)
        self._title = str(title)
        self.setCheckable(True)
        self.setChecked(bool(expanded))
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
    """Visual representation of a connection between workflow card ports.
    
    An interactive line that connects output and input circles between workflow cards.
    Can be deleted by right-clicking on it. The line updates dynamically as cards
    are moved around the workflow zone.
    
    Args:
        *args: Arguments passed to QGraphicsLineItem.
        zone (WorkflowZone): Reference to the parent WorkflowZone.
        **kwargs: Keyword arguments passed to QGraphicsLineItem.
    
    Attributes:
        zone (WorkflowZone): The parent workflow zone.
        start_circle (_InputOutputCircle): The source output circle.
        end_circle (_InputOutputCircle): The target input circle.
    """
    def __init__(self, *args, zone=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.workflowZone = zone
        self.setAcceptHoverEvents(True)
        self.setZValue(0)
        self._blink_timer = None
        self._blink_stop_timer = None
        self._error_highlight_on = False
        self._original_pen_for_highlight = None

    def _formatTypeInfo(self, type_info):
        """Convert workflow type payloads to concise tooltip text."""
        if type_info is None:
            return 'Any/Unknown'

        if isinstance(type_info, (list, tuple)):
            if len(type_info) == 0:
                return 'Any/Unknown'
            return ' | '.join(self._formatTypeInfo(t) for t in type_info)

        if not workflow_data_types.is_workflow_data_class(type_info):
            return str(type_info)

        type_name = workflow_data_types.workflow_type_name(type_info)
        size_z = getattr(type_info, 'SizeZ', None)
        size_t = getattr(type_info, 'SizeT', None)
        size_y = getattr(type_info, 'SizeY', None)
        size_x = getattr(type_info, 'SizeX', None)

        details = []
        if size_z is not None:
            details.append(f'Z={size_z}')
        if size_t is not None:
            details.append(f'T={size_t}')
        if size_y is not None:
            details.append(f'Y={size_y}')
        if size_x is not None:
            details.append(f'X={size_x}')
        if details:
            return f"{type_name} ({', '.join(details)})"
        return type_name

    def _buildTooltipText(self):
        """Build tooltip text from current source/target port typing."""
        start_circle = getattr(self, 'start_circle', None)
        end_circle = getattr(self, 'end_circle', None)
        if start_circle is None or end_circle is None:
            return 'Connection'

        output_card = getattr(start_circle, 'card', None)
        input_card = getattr(end_circle, 'card', None)
        if output_card is None or input_card is None:
            return 'Connection'

        output_port = getattr(start_circle, 'index', 0)
        input_port = getattr(end_circle, 'index', 0)

        output_type = getattr(output_card, 'output_types', {}).get(output_port)
        input_accepted = input_card._getDialogInputTypesAccepted().get(input_port)
        input_current = input_card._getDialogInputTypes().get(input_port)

        output_card_id = getattr(output_card, 'card_id', '?')
        input_card_id = getattr(input_card, 'card_id', '?')
        output_card_title = getattr(output_card, 'title', '')
        input_card_title = getattr(input_card, 'title', '')

        output_label = f"Card {output_card_id}"
        input_label = f"Card {input_card_id}"
        if output_card_title:
            output_label += f" ({output_card_title})"
        if input_card_title:
            input_label += f" ({input_card_title})"

        return qutils.wrap_tooltip(
            f"{output_label} output {output_port + 1} -> {input_label} input {input_port + 1}\n"
            f"Output type: {self._formatTypeInfo(output_type)}\n"
            f"Input accepts: {self._formatTypeInfo(input_accepted)}\n"
            f"Input current: {self._formatTypeInfo(input_current)}"
        )

    def boundingRect(self):
        # The arrowhead is wider than the pen: without this, removing or
        # moving the line leaves the arrowhead drawn on the canvas
        extra = max(8.0, self.pen().widthF() * 4.0)
        return super().boundingRect().adjusted(-extra, -extra, extra, extra)

    def hoverEnterEvent(self, event):
        self.setToolTip(self._buildTooltipText())
        super().hoverEnterEvent(event)

    def hoverMoveEvent(self, event):
        # Keep tooltip synced with live type updates while hovering.
        self.setToolTip(self._buildTooltipText())
        super().hoverMoveEvent(event)

    def paint(self, painter, option, widget=None):
        """Paint a directed connection with an arrowhead at the target end."""
        line = self.line()
        pen = self.pen()

        painter.setRenderHint(painter.Antialiasing, True)
        painter.setPen(pen)

        dx = line.dx()
        dy = line.dy()
        length = (dx * dx + dy * dy) ** 0.5
        if length < 1e-6:
            return

        ux = dx / length
        uy = dy / length
        px = -uy
        py = ux

        arrow_size = max(8.0, pen.widthF() * 4.0)
        arrow_half_width = arrow_size * 0.5

        tip = line.p2()
        line_end = QPointF(tip.x() - ux * (arrow_size * 0.8), tip.y() - uy * (arrow_size * 0.8))

        # Draw the shaft slightly shorter so the arrowhead is visually clear.
        painter.drawLine(line.p1(), line_end)

        base = QPointF(tip.x() - ux * arrow_size, tip.y() - uy * arrow_size)
        left = QPointF(base.x() + px * arrow_half_width, base.y() + py * arrow_half_width)
        right = QPointF(base.x() - px * arrow_half_width, base.y() - py * arrow_half_width)

        arrow_head = QPolygonF([tip, left, right])
        painter.setBrush(pen.color())
        painter.drawPolygon(arrow_head)
    
    def mousePressEvent(self, event):
        """Handle mouse press to delete the connection line on right-click.
        
        Args:
            event: The mouse event.
        """
        if event.button() == Qt.RightButton and self.workflowZone:
            self.workflowZone.removeConnectionLine(self)
            event.accept()
        elif event.button() == Qt.MiddleButton and self.workflowZone:
            self.workflowZone.removeConnectionLine(self)
            event.accept()
        else:
            super().mousePressEvent(event)

    def highlightError(self, duration_ms=2200):
        """Blink the line in red to draw attention to an invalid connection."""
        self.clearErrorHighlight(reset_pen=False)
        self._original_pen_for_highlight = QPen(self.pen())
        self._error_highlight_on = False

        parent_obj = self.workflowZone if self.workflowZone is not None else None
        self._blink_timer = QTimer(parent_obj)
        self._blink_timer.timeout.connect(self._toggleErrorHighlightPen)
        self._blink_timer.start(120)

        self._blink_stop_timer = QTimer(parent_obj)
        self._blink_stop_timer.setSingleShot(True)
        self._blink_stop_timer.timeout.connect(self.clearErrorHighlight)
        self._blink_stop_timer.start(duration_ms)

    def _toggleErrorHighlightPen(self):
        if self._original_pen_for_highlight is None:
            return

        if self._error_highlight_on:
            self.setPen(QPen(self._original_pen_for_highlight))
        else:
            highlight_pen = QPen(self._original_pen_for_highlight)
            highlight_pen.setColor(QColor('#c62828'))
            highlight_pen.setWidth(max(3, self._original_pen_for_highlight.width() + 1))
            self.setPen(highlight_pen)

        self._error_highlight_on = not self._error_highlight_on
        self.update()

    def clearErrorHighlight(self, reset_pen=True):
        """Stop line error blink animation and optionally restore original style."""
        if self._blink_timer is not None:
            self._blink_timer.stop()
            self._blink_timer = None

        if self._blink_stop_timer is not None:
            self._blink_stop_timer.stop()
            self._blink_stop_timer = None

        self._error_highlight_on = False
        if reset_pen and self._original_pen_for_highlight is not None:
            self.setPen(QPen(self._original_pen_for_highlight))
            self.update()

        self._original_pen_for_highlight = None


class _InputOutputCircle(QLabel):
    """Interactive circular port for workflow card input/output connections.
    
    Represents an input or output port on a workflow card. Users can click on
    a circle to start/complete a connection. The circle displays the port index
    and is colored based on the data type it accepts or provides.
    
    Circle border colors:
        - Blue: Image type
        - Red: Segmentation type
        - Green: Metrics type
        - Black: Untyped or multiple types
    
    Args:
        index (int): The 0-based port index.
        is_output (bool): True if this is an output port, False for input.
        card (WorkflowCardZoneWidget): The parent card widget.
        zone (WorkflowZone, optional): Reference to the parent workflow zone.
        type_info: Type constraint(s) - data class instance or list of instances.
    
    Attributes:
        index (int): The port index.
        is_output (bool): Whether this is an output port.
        card: The parent card.
        zone: The parent workflow zone.
        type_info: The type constraint for this port.
        is_alternating (bool): True if port accepts multiple types.
    """
    def __init__(self, index: int, is_output: bool, card, zone=None, type_info=None):
        super().__init__(str(index + 1))
        self.index = index
        self.is_output = is_output
        self.card = card
        self.workflowZone = zone
        self.type_info = type_info
        self.is_alternating = isinstance(type_info, (list, tuple)) and len(type_info) > 1
        
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet(
            "QLabel { min-width: 24px; min-height: 24px; "
            "padding: 2px; font-weight: bold; background-color: transparent; }"
        )
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip(self._buildPortTooltipText())

    def _formatTypeInfo(self, type_info):
        """Convert workflow type payloads to concise tooltip text."""
        if type_info is None:
            return 'Any/Unknown'

        if isinstance(type_info, (list, tuple)):
            if len(type_info) == 0:
                return 'Any/Unknown'
            return ' | '.join(self._formatTypeInfo(t) for t in type_info)

        if not workflow_data_types.is_workflow_data_class(type_info):
            return str(type_info)

        type_name = workflow_data_types.workflow_type_name(type_info)
        size_z = getattr(type_info, 'SizeZ', None)
        size_t = getattr(type_info, 'SizeT', None)
        size_y = getattr(type_info, 'SizeY', None)
        size_x = getattr(type_info, 'SizeX', None)

        details = []
        if size_z is not None:
            details.append(f'Z={size_z}')
        if size_t is not None:
            details.append(f'T={size_t}')
        if size_y is not None:
            details.append(f'Y={size_y}')
        if size_x is not None:
            details.append(f'X={size_x}')

        if details:
            return f"{type_name} ({', '.join(details)})"
        return type_name

    def _cardLabel(self, card_obj):
        card_id = getattr(card_obj, 'card_id', '?')
        title = getattr(card_obj, 'title', '')
        label = f'Card {card_id}'
        if title:
            label += f' ({title})'
        return label

    def _resolveCardById(self, card_id):
        zone = getattr(self, 'workflowZone', None)
        if zone is None:
            return None
        proxy = getattr(zone, 'cards', {}).get(card_id)
        if proxy is None:
            return None
        return proxy.widget()

    def _buildPortTooltipText(self):
        """Build dynamic tooltip text for this input/output port."""
        port_kind = 'Output' if self.is_output else 'Input'
        card_label = self._cardLabel(self.card)

        lines = [
            f'{port_kind} port {self.index + 1} on {card_label}'
        ]

        if self.is_output:
            output_type = getattr(self.card, 'output_types', {}).get(self.index)
            lines.append(f'Type: {self._formatTypeInfo(output_type)}')
        else:
            accepted = self.card._getDialogInputTypesAccepted().get(self.index)
            current = self.card._getDialogInputTypes().get(self.index)
            lines.append(f'Accepts: {self._formatTypeInfo(accepted)}')
            lines.append(f'Current: {self._formatTypeInfo(current)}')

        zone = getattr(self, 'workflowZone', None)
        if zone is not None:
            card_id = getattr(self.card, 'card_id', None)
            if self.is_output:
                outgoing = [
                    line_key for line_key in zone.lines
                    if line_key[0][0] == card_id and line_key[0][1] == self.index
                ]
                if outgoing:
                    lines.append('Connected to:')
                    for line_key in outgoing:
                        end_card_id, end_idx = line_key[1]
                        end_card = self._resolveCardById(end_card_id)
                        end_label = self._cardLabel(end_card) if end_card is not None else f'Card {end_card_id}'
                        lines.append(f' - {end_label} input {end_idx + 1}')
                else:
                    lines.append('Connected to: none')
            else:
                incoming = [
                    line_key for line_key in zone.lines
                    if line_key[1][0] == card_id and line_key[1][1] == self.index
                ]
                if incoming:
                    start_card_id, start_idx = incoming[0][0]
                    start_card = self._resolveCardById(start_card_id)
                    start_label = self._cardLabel(start_card) if start_card is not None else f'Card {start_card_id}'
                    lines.append(f'Connected from: {start_label} output {start_idx + 1}')
                else:
                    lines.append('Connected from: none')

        lines.append('How to connect:')
        if self.is_output:
            lines.append(' - Click this output, then click a target input on another card.')
        else:
            lines.append(' - Click a source output first, then click this input.')
        lines.append(' - Right-click while connecting to cancel.')

        return qutils.wrap_tooltip('\n'.join(lines))

    def hoverEnterEvent(self, event):
        self.setToolTip(self._buildPortTooltipText())
        super().hoverEnterEvent(event)

    def hoverMoveEvent(self, event):
        # Keep tooltip synced with live type/connection updates while hovering.
        self.setToolTip(self._buildPortTooltipText())
        super().hoverMoveEvent(event)

    def enterEvent(self, event):
        # QLabel tooltip display is enter-event driven in many styles/platforms.
        self.setToolTip(self._buildPortTooltipText())
        super().enterEvent(event)
    
    def _getColorForType(self, type_value):
        """Get the border color for a data type.
        
        Args:
            type_value (str, data class, or None): The data type.
        
        Returns:
            QColor: The color to use for the circle border.
        """
        if type_value is None:
            return QColor("black")

        # # Support legacy/serialized payloads that may appear during load.
        # if isinstance(type_value, str):
        #     normalized = type_value.strip().lower()
        #     if normalized in ('img', 'image'):
        #         return QColor('blue')
        #     if normalized in ('segm', 'segmentation', 'mask'):
        #         return QColor('red')
        #     if normalized in ('metrics', 'metric'):
        #         return QColor('#2e8b57')

        # if isinstance(type_value, dict):
        #     normalized = str(
        #         type_value.get('type')
        #         or type_value.get('type_name')
        #         or type_value.get('kind')
        #         or ''
        #     ).strip().lower()
        #     if normalized in ('img', 'image'):
        #         return QColor('blue')
        #     if normalized in ('segm', 'segmentation', 'mask'):
        #         return QColor('red')
        #     if normalized in ('metrics', 'metric'):
        #         return QColor('#2e8b57')

        color = getattr(type_value, 'color', None)
        if color:
            return QColor(color)

        type_name = workflow_data_types.workflow_type_name(type_value)
        if type_name == 'img':
            return QColor('blue')
        if type_name == 'segm':
            return QColor('red')
        if type_name == 'metrics':
            return QColor('#2e8b57')

        return QColor("black")
    
    def paintEvent(self, event):
        """Paint the circle with custom styled border.
        
        Draws either a solid or alternating dashed border depending on whether
        the port accepts a single type or multiple types.
        
        Args:
            event: The paint event.
        """
        super().paintEvent(event)
        # Draw the custom border
        rect = self.rect().adjusted(1, 1, -1, -1)
        
        if self.is_alternating and isinstance(self.type_info, (list, tuple)):
            # Draw alternating dashed border
            from qtpy.QtGui import QPainter
            qpainter = QPainter(self)
            qpainter.setRenderHint(QPainter.Antialiasing, True)
            
            # Draw circle with alternating colored dashes
            radius = rect.width() / 2
            center = rect.center()
            
            # Create path for circle
            path = QPainterPath()
            path.addEllipse(center.x() - radius, center.y() - radius, radius * 2, radius * 2)
            
            # Draw alternating dashes around the circle
            num_dashes = 12
            angle_step = 360.0 / num_dashes
            color1 = self._getColorForType(self.type_info[0])
            color2 = self._getColorForType(self.type_info[1])
            
            for i in range(num_dashes):
                angle = i * angle_step
                next_angle = (i + 1) * angle_step
                
                # Convert angles to radians
                import math
                rad1 = math.radians(angle)
                rad2 = math.radians(next_angle)
                
                # # Calculate start and end points
                # x1 = center.x() + radius * math.cos(rad1)
                # y1 = center.y() + radius * math.sin(rad1)
                # x2 = center.x() + radius * math.cos(rad2)
                # y2 = center.y() + radius * math.sin(rad2)
                
                # Alternate colors
                color = color1 if i % 2 == 0 else color2
                pen = QPen(color)
                pen.setWidth(2)
                pen.setCapStyle(Qt.RoundCap)
                qpainter.setPen(pen)
                
                qpainter.drawArc(int(center.x() - radius), int(center.y() - radius), 
                               int(radius * 2), int(radius * 2), 
                               int(angle * 16), int(angle_step * 16))
            
            qpainter.end()
        else:
            # Draw solid border
            from qtpy.QtGui import QPainter
            qpainter = QPainter(self)
            qpainter.setRenderHint(QPainter.Antialiasing, True)
            
            color = self._getColorForType(self.type_info)
            pen = QPen(color)
            pen.setWidth(2)
            qpainter.setPen(pen)
            
            radius = rect.width() / 2
            center = rect.center()
            qpainter.drawEllipse(center, int(radius), int(radius))
            qpainter.end()
    
    def updateTypeInfo(self, type_info):
        """Update the type constraint and refresh the visual appearance.
        
        Args:
            type_info: New type constraint (string or list).
        """
        if isinstance(type_info, (list, tuple)) and len(type_info) == 1:
            type_info = type_info[0]
        self.type_info = type_info
        self.is_alternating = isinstance(type_info, (list, tuple)) and len(type_info) > 1
        self.setToolTip(self._buildPortTooltipText())
        self.update()
    
    def mousePressEvent(self, event):
        """Handle mouse press to create/complete connections or cancel.
        
        - Left-click: Start or complete a connection.
        - Right-click: Cancel the current connection being drawn.
        
        Args:
            event: The mouse event.
        """
        if self.workflowZone is None:
            super().mousePressEvent(event)
            return
            
        if event.button() == Qt.LeftButton:
            # Get global position and convert to scene coordinates
            global_pos = self.mapToGlobal(self.rect().center())
            widget_pos = self.workflowZone.mapFromGlobal(global_pos)
            scene_pos = self.workflowZone.mapToScene(widget_pos)
            
            # Start connection or complete it
            self.workflowZone.handleCircleClick(self.card, self.is_output, self.index, scene_pos)
            event.accept()
        elif event.button() == Qt.RightButton:
            self.workflowZone.cancelConnection()
            event.accept()
        else:
            super().mousePressEvent(event)


class WorkflowCardZoneWidget(QWidget):

    """A workflow card widget that appears in the workflow zone.
    
    Represents a single workflow operation in the zone. Displays the operation's
    preview image, input/output ports, and associated dialog. Cards can be:
    - Moved by left-dragging
    - Configured by right-clicking
    - Deleted by middle-clicking
    
    Ports are represented as colored circles (blue=image, red=segmentation, green=metrics).
    Connections between ports propagate data types through the workflow.
    
    Args:
        functions (WorkflowBaseFunctions): The workflow operation functions.
        posData: Position/experiment data for the workflow.
        zone (WorkflowZone, optional): Parent workflow zone.
        workflowGui (WorkflowGui, optional): Reference to the main GUI.
    
    Attributes:
        functions: The workflow operation functions.
        posData: Position data.
        dialog: The operation's configuration dialog.
        input_circles (list): List of input port circles.
        output_circles (list): List of output port circles.
        dialog.curr_input_types_accepted (dict): Maps input index to accepted types.
        dialog.curr_input_types (dict): Maps input index to currently connected type.
        output_types (dict): Maps output index to type.
        card_id (int): Unique ID assigned by the zone.
        graphics_proxy: Graphics proxy for positioning in the scene.
    """
    def __init__(self, functions: workflow_cards.WorkflowBaseFunctions, posData, 
                 zone=None, workflowGui=None, logger=_logger,
                 show_initial_dialog=True, preInitWorkflow_res=None):
        QWidget.__init__(self, parent=None)

        if workflowGui is None:
            raise ValueError('WorkflowCardZoneWidget requires a valid workflowGui')
        if zone is None:
            raise ValueError('WorkflowCardZoneWidget requires a valid workflowZone')
        
        self.posData = posData
        self.workflowGui = workflowGui
        self.functions = functions
        self.logger = logger
        self.title = functions.title
        self._drag_start_pos = None
        self.graphics_proxy = None
        self.workflowZone = zone
        self.is_dragging = False
        self.input_circles = []
        self.output_circles = []
        self._dialog_content_snapshot = None
        self._dialog_workflow_snapshot_before_open = None
        self._creation_aborted = False
        # When restoring state the card is already configured — no initial dialog.
        self._is_first_dialog_interaction_pending = show_initial_dialog
        self._unsaved_work_before_first_dialog = bool(self.workflowGui.unsaved_work)
        
        self.functions.posData = posData
        self.functions.setAcceptedInputs = self.setAcceptedInputs
        self.functions.setOutputs = self.setOutputs
        self.functions.getCurrentOutputs = lambda: copy.deepcopy(getattr(self, 'output_types', {}))
        self.functions.updatePreview = self.updatePreview
        self.functions.updateTitle = self.updateTitle
        self.functions.notifySelectionInvalid = self._onDialogSelectionInvalid
        self.functions.notifySelectionValid = self._onDialogSelectionValid
        self.functions._onDialogCancelled = self._onDialogCancelled
        preInitWorkflowDialog = getattr(self.functions, 'preInitWorkflowDialog', None) # optional, for example getting model choices before dialog setup

        # Run pre-init only for user-driven card creation. Restores pass the
        # previously captured preInitWorkflow_res directly.
        if (
            preInitWorkflow_res is None
            and show_initial_dialog
            and callable(preInitWorkflowDialog)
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
        # set cellacdc/resources/icons/cog.svg as icon
        self.settingsButton = QPushButton(parent=self)
        self.settingsButton.setIcon(QIcon(':cog.svg'))
        self.settingsButton.setToolTip('Open settings')
        self.settingsButton.setStyleSheet(_btn_style)
        self.settingsButton.clicked.connect(self._openDialog)
        title_layout.addWidget(self.settingsButton)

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
                
        self.dialog = self.functions.setupDialog_cb(parent=self, 
                                                    workflowGui=workflowGui, 
                                                    posData=self.posData,
                                                    logger=self.logger,
                                                    preInitWorkflow_res=preInitWorkflow_res)
        self.functions.initializeDialog_cb(self.dialog,
                                           parent=self,
                                           workflowGui=workflowGui,
                                           posData=self.posData,
                                           preInitWorkflow_res=preInitWorkflow_res,
                                           logger=self.logger)

        self.dialog.sigCancelClicked.connect(self._onDialogCancelled)
        self.dialog.sigOkClicked.connect(self._onDialogAccepted)
        # open the dialog immediately for user-driven card creation, but not when restoring
        if show_initial_dialog:
            self._captureDialogContentSnapshot()
            self._openDialog()

    def _captureDialogContentSnapshot(self):
        """Capture dialog content before opening, if supported."""
        self._dialog_workflow_snapshot_before_open = self.workflowGui._captureWorkflowState()

        content = self.dialog.getContent()
        self._dialog_content_snapshot = copy.deepcopy(content)

    def _restoreDialogContentSnapshot(self):
        """Restore dialog content captured before opening, if available."""
        if self._dialog_content_snapshot is None:
            return

        self.dialog.setContent(copy.deepcopy(self._dialog_content_snapshot))

    def _onDialogCancelled(self):
        """Revert unsaved dialog edits when cancel is clicked."""
        if self._is_first_dialog_interaction_pending:
            self._is_first_dialog_interaction_pending = False
            self._dialog_workflow_snapshot_before_open = None
            prev_restoring = getattr(self.workflowGui, '_history_restoring', False)
            self.workflowGui._history_restoring = True
            try:
                self.workflowZone.removeCard(self)
            finally:
                self.workflowGui._history_restoring = prev_restoring
            self.workflowGui.setUnsavedWork(self._unsaved_work_before_first_dialog)
            self.workflowGui._refreshWorkflowValidationLabel()
            return

        self._restoreDialogContentSnapshot()
        self._dialog_workflow_snapshot_before_open = None
        self.updatePreview()

    def _onDialogAccepted(self):
        """Mark workflow as modified only when dialog changes are accepted."""
        self._is_first_dialog_interaction_pending = False
        self.workflowGui._registerWorkflowChange(self._dialog_workflow_snapshot_before_open)
        self.workflowGui.setUnsavedWork(True)
        self._dialog_workflow_snapshot_before_open = None

    def _getDialogInputTypes(self):
        """Return dialog concrete input types."""
        curr_input_types = getattr(self.dialog, 'curr_input_types', None)
        if isinstance(curr_input_types, dict):
            return curr_input_types
        return {}

    def _getDialogInputTypesAccepted(self):
        """Return dialog accepted input types."""
        # `curr_input_types_accepted` is the runtime source-of-truth used by
        # setAcceptedInputs(); fall back to legacy/static attribute if needed.
        input_types_accepted = getattr(self.dialog, 'curr_input_types_accepted', None)
        if isinstance(input_types_accepted, dict):
            return input_types_accepted

        # input_types_accepted = getattr(self.dialog, 'input_types_accepted', None)
        # if isinstance(input_types_accepted, dict):
        #     return input_types_accepted
        return {}

    def _normalizeTypeInfo(self, type_info):
        """Validate and normalize type payloads to workflow data classes."""
        if isinstance(type_info, (list, tuple)):
            normalized = []
            for value in type_info:
                if value is not None and not workflow_data_types.is_workflow_data_class(value):
                    raise TypeError(
                        f'Invalid workflow type payload: {value!r}. '
                        'Only workflow data-class instances are supported.'
                    )
                normalized.append(value)
            return normalized

        if type_info is not None and not workflow_data_types.is_workflow_data_class(type_info):
            raise TypeError(
                f'Invalid workflow type payload: {type_info!r}. '
                'Only workflow data-class instances are supported.'
            )
        return type_info

    def _firstConnectedInputType(self):
        """Return normalized type flowing into input 0 (if any)."""
        first_input = self._getDialogInputTypes().get(0)
        return self._normalizeTypeInfo(first_input)

    def _inheritDimensionsFromFirstInput(self, type_value):
        """Propagate dimension metadata from first input unless explicitly provided."""
        normalized = self._normalizeTypeInfo(type_value)
        first_input_type = self._firstConnectedInputType()
        if normalized is None or first_input_type is None:
            return normalized

        required_attrs = ('SizeZ', 'SizeT', 'SizeY', 'SizeX')
        if any(not hasattr(normalized, attr) for attr in required_attrs):
            return normalized
        if any(not hasattr(first_input_type, attr) for attr in required_attrs):
            return normalized

        inherited_size_z = normalized.SizeZ if normalized.SizeZ is not None else first_input_type.SizeZ
        inherited_size_t = normalized.SizeT if normalized.SizeT is not None else first_input_type.SizeT
        inherited_size_y = normalized.SizeY if normalized.SizeY is not None else first_input_type.SizeY
        inherited_size_x = normalized.SizeX if normalized.SizeX is not None else first_input_type.SizeX
        type_name = workflow_data_types.workflow_type_name(normalized)
        return workflow_data_types.make_workflow_data_class(
            type_name,
            SizeZ=inherited_size_z,
            SizeT=inherited_size_t,
            SizeY=inherited_size_y,
            SizeX=inherited_size_x,
        )

    def _verifyAcceptedInputTypes(self, input_types_accepted):
        """Verify that accepted input constraints are valid and dimension-compatible."""
        concrete_input_types = self._getDialogInputTypes()
        for input_idx, accepted in input_types_accepted.items():
            accepted_values = accepted if isinstance(accepted, (list, tuple)) else [accepted]
            accepted_values = [self._normalizeTypeInfo(v) for v in accepted_values]

            concrete = self._normalizeTypeInfo(concrete_input_types.get(input_idx))
            if concrete is None:
                continue

            if not any(self.workflowZone._areTypesCompatible(concrete, a) for a in accepted_values):
                self._logInfo(
                    f"Input {input_idx + 1} type verification failed: "
                    f"connected type '{concrete}' does not match accepted types {accepted_values}."
                )
        
    def updateTitle(self, new_title):
        """Update the card's display title.
        
        Args:
            new_title (str): The new title to display.
        """
        self.title = new_title
        self.titleLabel.setText(new_title)

    def _onDialogSelectionInvalid(self, value):
        """Forward a dialog-level invalid-selection notification to WorkflowGui."""
        self.workflowGui._onCardSelectionInvalid(self, value)

    def _onDialogSelectionValid(self):
        """Forward a dialog-level valid-selection notification to WorkflowGui."""
        self.workflowGui._onCardSelectionValid(self)
    
    def paintEvent(self, event):
        """Paint the card with a rounded border.
        
        Args:
            event: The paint event.
        """
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        
        # Draw rounded rectangle border
        rect = self.rect().adjusted(0, 0, -1, -1)
        pen = QPen(QColor("#555"))
        pen.setWidth(2)
        painter.setPen(pen)
        painter.drawRoundedRect(rect, 8, 8)
        
        painter.end()
        super().paintEvent(event)

    def setZoneOnCircles(self):
        """Assign the zone reference to all input/output circles.
        
        Called after the card is added to the zone to enable circles
        to interact with the zone for connection creation.
        """
        for circle in self.input_circles + self.output_circles:
            circle.workflowZone = self.workflowZone

    def setAcceptedInputs(self, n=None):
        """Set the number and types of input ports accepted by the card.
        
        Can be called with:
        - A dict: {index: type} to set both count and accepted types
        - An int: Just sets count (accepted types will be None)
        - None: Clears all inputs
        
        Automatically removes connections for inputs that no longer exist and
        rebuilds visual lines.
        
        Args:
            n: Input count/types specification.
        """
            # Extract count and types from dict
        if isinstance(n, dict):
            type_info = n
            n = max(type_info.keys()) + 1 if type_info else 0
            input_types_accepted = {
                idx: self._normalizeTypeInfo(type_info.get(idx)) for idx in range(n)
            }
        elif n is None:
            # None means no inputs
            n = 0
            input_types_accepted = {}
        else:
            # Simple number, clear accepted types
            input_types_accepted = {i: None for i in range(n)}

        self._verifyAcceptedInputTypes(input_types_accepted)
        self.dialog.curr_input_types_accepted = input_types_accepted
        if not hasattr(self.dialog, 'curr_input_types'):
            self.dialog.curr_input_types = {i: None for i in range(n)}

        while self.inputs_layout.count():
            child = self.inputs_layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()
        self.input_circles.clear()
        self.inputs_layout.addStretch()
        for i in range(n):
            type_value = input_types_accepted.get(i)
            if isinstance(type_value, (list, tuple)) and len(type_value) == 1:
                type_value = type_value[0]
            circle = _InputOutputCircle(i, False, self, self.workflowZone, type_info=type_value)
            self.input_circles.append(circle)
            self.inputs_layout.addWidget(circle)
            self.inputs_layout.addStretch()


        # Validate and remove invalid connections for inputs that no longer exist
        card_id = getattr(self, 'card_id', None)
        if card_id is not None:
            # Remove connections to inputs that no longer exist.
            lines_to_remove = [line for line in self.workflowZone.lines
                               if line[1][0] == card_id and line[1][1] >= n]
            self.workflowZone.removeLineKeys(lines_to_remove)
            self.workflowZone.syncCardInputTypes(card_id)
            # Defer rebuild until layout has been processed
            QTimer.singleShot(0, self.workflowZone.rebuildConnectionLines)
            return

        # # Keep dialog input state in sync even before the card is attached to a zone.
        # self.functions.updateInputTypes(self.dialog, {i: None for i in range(n)})
   
    def setOutputs(self, n=None):
        """Set the number and types of output ports.
        
        Can be called with:
        - A dict: {index: type} to set both count and types
        - An int: Just sets count (types will be None)
        - None: Clears all outputs
        
        Automatically removes connections for outputs that no longer exist and
        rebuilds visual lines.
        Updates downstream cards about type changes.
        
        Args:
            n: Output count/types specification.
        """
        previous_output_types = getattr(self, 'output_types', None)

        if isinstance(n, dict):
            # Extract count and types from dict
            type_info = n
            n = max(type_info.keys()) + 1 if type_info else 0
            output_types = {
                idx: self._inheritDimensionsFromFirstInput(self._normalizeTypeInfo(type_info.get(idx)))
                for idx in range(n)
            }
        elif n is None:
            # None means no outputs
            n = 0
            output_types = {}
        else:
            # Simple number, clear types
            raise ValueError("Output specification must be a dict mapping index to type, or None to clear outputs.")

        outputs_changed = previous_output_types != output_types
        self.output_types = output_types
        
        while self.outputs_layout.count():
            child = self.outputs_layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()
        self.output_circles.clear()
        self.outputs_layout.addStretch()
        for i in range(n):
            type_value = self.output_types.get(i)
            if isinstance(type_value, (list, tuple)) and len(type_value) == 1:
                type_value = type_value[0]
            circle = _InputOutputCircle(i, True, self, self.workflowZone, type_info=type_value)
            self.output_circles.append(circle)
            self.outputs_layout.addWidget(circle)
            self.outputs_layout.addStretch()
        
        # Validate and remove invalid connections for outputs that no longer exist
        card_id = getattr(self, 'card_id', None)
        if card_id is not None:
            # Remove connections from outputs that no longer exist
            lines_to_remove = [line for line in self.workflowZone.lines
                               if line[0][0] == card_id and line[0][1] >= n]
            self.workflowZone.removeLineKeys(lines_to_remove)
            if outputs_changed:
                # Let direct downstream dialogs react first; any further
                # propagation happens when they emit their own output changes.
                self.workflowZone.updateDownstreamInputTypes(card_id)
            # Defer rebuild until layout has been processed
            QTimer.singleShot(0, self.workflowZone.rebuildConnectionLines)
                
    def updateInputTypes(self, input_types):
        """For updating what input a card actually gets (not what it accepts)!

        Args:
            input_types (dict): Maps input index to the type of data currently connected.
        """
        self.functions.updateInputTypes(self.dialog, input_types)

    def _logInfo(self, message):
        """Log message supporting both Logger objects and callables."""
        try:
            if hasattr(self.logger, 'info'):
                self.logger.info(message)
            elif callable(self.logger):
                self.logger(message)
        except Exception:
            pass

    def mousePressEvent(self, event):
        """Handle mouse press events for card interaction.
        
        - Left button: Start dragging the card
        - Middle button: Delete the card
        - Right button: Open context menu
        
        Args:
            event: The mouse event.
        """
        if event.button() == Qt.LeftButton:
            self._drag_start_pos = event.globalPos()
            self.is_dragging = True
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
            # Stop an active drag start triggered by the first click.
            self.is_dragging = False
            self._drag_start_pos = None
            self._openDialog()
            event.accept()
            return

        super().mouseDoubleClickEvent(event)

    def _showContextMenu(self, global_pos):
        """Show card context menu with common card/connection actions."""
        menu = QMenu(self)
        open_action = menu.addAction('Open dialog')
        delete_action = menu.addAction('Delete card')
        menu.addSeparator()
        remove_incoming_action = menu.addAction('Delete all incoming connections')
        remove_outgoing_action = menu.addAction('Delete all outgoing connections')

        selected_action = menu.exec_(global_pos)
        if selected_action is None:
            return

        if selected_action == open_action:
            self._openDialog()
        elif selected_action == delete_action:
            self._deleteCard()
        elif selected_action == remove_incoming_action:
            self.workflowZone.removeCardConnections(self.card_id, remove_incoming=True, remove_outgoing=False)
        elif selected_action == remove_outgoing_action:
            self.workflowZone.removeCardConnections(self.card_id, remove_incoming=False, remove_outgoing=True)

    def mouseMoveEvent(self, event):
        """Update card position and connection lines while dragging.
        
        Args:
            event: The mouse event.
        """
        if self.is_dragging and self._drag_start_pos is not None and self.graphics_proxy is not None:
            delta = event.globalPos() - self._drag_start_pos
            self.graphics_proxy.moveBy(delta.x(), delta.y())
            self._drag_start_pos = event.globalPos()
            # Update connection lines in real-time while dragging
            self.workflowZone.updateConnectionLines()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        """Finalize card position and update connection lines after dragging.
        
        Args:
            event: The mouse event.
        """
        if event.button() == Qt.LeftButton:
            self.is_dragging = False
            self._drag_start_pos = None
            # Update all connection lines after card is repositioned
            self.workflowZone.updateConnectionLines()
        super().mouseReleaseEvent(event)

    def _openDialog(self):
        """Open the configuration dialog for this card."""
        try:
            self._captureDialogContentSnapshot()
            self.functions.runDialog_cb(self.dialog)
        except Exception as e:
            self._logInfo(f"Error running dialog: {e}")

    def _deleteCard(self):
        """Delete this card from the workflow zone."""
        self.workflowGui.setUnsavedWork(True)
        self.workflowZone.removeCard(self)
        # clean up dialog and widget
        if hasattr(self, 'dialog') and self.dialog is not None:
            self.dialog.deleteLater()
            self.dialog = None

    def updatePreview(self):
        """Update the preview image by capturing the current dialog state."""
        if not hasattr(self, 'dialog') or self.dialog is None:
            return
        preview = self.functions.getDialogPreview(self.dialog)
        if preview is not None:
            self.thumbnail.setPixmap(preview)


class WorkflowSidebar(QListWidget):
    """Sidebar list widget showing available workflow cards for drag-and-drop.
    
    Displays workflow card options (e.g., "Combine channels", "Select image")
    that users can drag onto the workflow zone. Shows a preview thumbnail and
    title for each card type.
    
    Features:
    - Custom drag-and-drop with preview pixmap
    - Caches pixmaps for better performance
    - Emits sigItemDropped signal when a card is dropped in the zone
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._group_data = {}

    def clear(self):
        """Clear sidebar items and reset accordion bookkeeping."""
        self._group_data.clear()
        super().clear()

    def addGroupHeader(self, group_name, expanded=True):
        """Add an accordion header item for a subgroup."""
        if group_name in self._group_data:
            return self._group_data[group_name]['header_item']

        header_item = QListWidgetItem()
        header_item.setFlags(Qt.ItemIsEnabled)
        header_item.setData(Qt.UserRole, None)
        self.addItem(header_item)

        header_widget = _WorkflowSidebarGroupHeaderWidget(
            group_name,
            expanded=expanded,
            parent=self,
        )
        header_widget.toggled.connect(
            lambda is_expanded, name=group_name: self._onHeaderToggled(name, is_expanded)
        )
        header_item.setSizeHint(header_widget.sizeHint())
        self.setItemWidget(header_item, header_widget)

        self._group_data[group_name] = {
            'header_item': header_item,
            'header_widget': header_widget,
            'items': [],
            'expanded': bool(expanded),
        }
        return header_item

    def registerGroupItem(self, group_name, item):
        """Associate a card item with an existing subgroup."""
        group = self._group_data.get(group_name)
        if group is None:
            return

        group['items'].append(item)
        item.setHidden(not group['expanded'])

    def _setGroupExpanded(self, group_name, expanded):
        """Set subgroup expansion and hide/show its card items."""
        group = self._group_data.get(group_name)
        if group is None:
            return

        expanded = bool(expanded)
        group['expanded'] = expanded
        for item in group['items']:
            item.setHidden(not expanded)

    def _onHeaderToggled(self, group_name, expanded):
        """Handle subgroup header toggle (non-exclusive expansion)."""
        self._setGroupExpanded(group_name, expanded)
    
    def startDrag(self, supportedActions):
        """Initiate drag operation with custom preview pixmap.
        
        Overrides default drag behavior to use the cached card preview
        as the drag image instead of a generic widget icon.
        
        Args:
            supportedActions: Supported drop actions.
        """
        items = self.selectedItems()
        if not items:
            return
        
        item = items[0]
        widget = self.itemWidget(item)
        card_data = item.data(Qt.UserRole)

        if card_data is None:
            return
        
        if widget is None:
            # Fallback to default behavior
            return super().startDrag(supportedActions)
        
        # Get cached pixmap (much faster than grabbing every time)
        drag_pixmap = widget.getDragPixmap() if hasattr(widget, 'getDragPixmap') else widget.grab()
        
        # Create a drag object
        drag = QDrag(self)
        
        # Set the pixmap that will be shown while dragging
        drag.setPixmap(drag_pixmap)
        
        # Set the mime data with card information
        mimedata = QMimeData()
        mimedata.setText(card_data.title if hasattr(card_data, 'title') else "Workflow Card")
        # Store card data for drop handling
        mimedata.setData('application/x-workflow-card', 
                        card_data.title.encode('utf-8') if hasattr(card_data, 'title') else b"Card")
        mimedata.widget = widget  # Store the widget reference for later use
        drag.setMimeData(mimedata)
        
        # Set hot spot based on cursor position relative to the widget
        global_pos = QCursor.pos()
        widget_global_pos = widget.mapToGlobal(widget.rect().topLeft())
        hot_spot = global_pos - widget_global_pos
        drag.setHotSpot(hot_spot)
        
        # Execute the drag
        drag.exec_(supportedActions)


class WorkflowZone(QGraphicsView):
    """The main canvas where workflow cards are arranged and connected.
    
    A graphics view that displays workflow cards and the connections between them.
    Users can:
    - Drop cards from the sidebar
    - Drag cards to reposition them
    - Click on input/output circles to create connections
    - Right-click on lines to delete connections
    - Right-click on cards to configure them
    - Middle-click on cards to delete them
    
    The zone maintains:
    - A list of cards and their unique IDs
    - A list of connections (port-to-port links)
    - Type compatibility checking
    - Visual connection lines
    
    Signals:
        sigItemDropped(str, int, int): Emitted when a card is dropped.
            Args: card_name, x_position, y_position
    
    Attributes:
        cards (dict): Maps card_id to graphics proxy widget.
        lines (list): List of connections as ((from_id, from_port), (to_id, to_port)).
        connection_lines (list): Visual QGraphicsLineItem objects.
        unique_card_id (int): Counter for assigning unique IDs to cards.
        connection_start (tuple): State of connection being drawn.
        temp_line: Visual line being drawn while creating a connection.
    """
    sigItemDropped = Signal(str, int, int)

    def __init__(self, parent=None, logger=_logger):
        """Initialize the workflow zone.
        
        Args:
            parent: Parent widget.
        """
        self.logger = logger
        self.parent = parent
        super().__init__(parent)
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
        
        # Connection drawing state
        self.connection_start = None  # (card, is_output, index, scene_pos)
        self.temp_line = None
        self.connection_lines = []  # List of visual connection line items
        
        self.placeholder = QLabel(
            'Click <img src=":file-new.svg" width="16" height="16"> '
            'in the top toolbar to create new workflow, or click '
            '<img src=":folder-open.svg" width="16" height="16"> to load. '
            'Click <img src=":info.svg" width="16" height="16"> for help.'
        )
        self.placeholder.setTextFormat(Qt.RichText)
        self.placeholder.setAlignment(Qt.AlignCenter)
        self.placeholder_proxy = self.scene.addWidget(self.placeholder)
        self.placeholder_proxy.setPos(0, 0)
        self.line_to_visual_line_mapping = {}
        self.visual_line_to_line_mapping = {}

    def _logInfo(self, message):
        """Log an info message for workflow-zone actions."""
        try:
            if hasattr(self.logger, 'info'):
                self.logger.info(message)
            elif callable(self.logger):
                self.logger(message)
        except Exception:
            pass

    def _markWorkflowChanged(self, previous_state=None):
        """Notify parent workflow GUI about user-driven workflow mutations."""
        if getattr(self.parent, '_history_restoring', False):
            return
        self.parent.setUnsavedWork(True)
        self.parent._refreshWorkflowValidationLabel()
        if previous_state is not None and hasattr(self.parent, '_registerWorkflowChange'):
            self.parent._registerWorkflowChange(previous_state)

    def addCard(self, card_widget, x, y):
        """Add a workflow card to the zone at the specified position.
        
        Args:
            card_widget (WorkflowCardZoneWidget): The card to add.
            x (int): X coordinate in the scene.
            y (int): Y coordinate in the scene.
        """
        proxy = self.scene.addWidget(card_widget)
        proxy.setPos(QPointF(x, y))
        proxy.setCacheMode(proxy.CacheMode.DeviceCoordinateCache)
        card_widget.graphics_proxy = proxy
        card_widget.workflowZone = self
        card_widget.card_id = self.unique_card_id  # Store the ID on the card widget
        card_widget.idLabel.setText(f"ID: {self.unique_card_id}")  # Display the ID in the label
        card_widget.setZoneOnCircles()
        self.cards[self.unique_card_id] = proxy
        card_id = self.unique_card_id
        self.unique_card_id += 1
        if len(self.cards) == 1:
            self.placeholder_proxy.hide()

        title = getattr(card_widget, 'title', '')
        self._logInfo(f"Added card ID={card_id} title='{title}' at ({x}, {y}).")

    def _computeCardInputTypes(self, card):
        """Compute concrete input types for a card from current connections."""
        card_id = getattr(card, 'card_id', None)
        input_types = {i: None for i in range(len(card.input_circles))}

        if card_id is None:
            return input_types

        for (start_card_id, start_idx), (end_card_id, end_idx) in self.lines:
            if end_card_id != card_id or end_idx not in input_types:
                continue

            start_proxy = self.cards.get(start_card_id)
            if start_proxy is None:
                continue

            start_card = start_proxy.widget()
            if start_card is None:
                continue

            input_types[end_idx] = start_card.output_types.get(start_idx)

        return input_types

    def syncCardInputTypes(self, card_id):
        """Sync a card's concrete input types from its incoming connections."""
        proxy = self.cards.get(card_id)
        if proxy is None:
            return

        card = proxy.widget()
        if card is None:
            return

        input_types = self._computeCardInputTypes(card)

        card.functions.updateInputTypes(card.dialog, input_types)

    def removeLineKeys(self, line_keys):
        """Remove logical and visual connections and resync affected inputs."""
        affected_input_card_ids = set()
        removed_line_keys = []

        for line_key in line_keys:
            if line_key in self.lines:
                self.lines.remove(line_key)
                removed_line_keys.append(line_key)
            self._removeVisualLineByKey(line_key)
            affected_input_card_ids.add(line_key[1][0])

        for line_key in removed_line_keys:
            (start_card_id, start_port), (end_card_id, end_port) = line_key
            self._logInfo(
                f"Removed connection: card {start_card_id} output {start_port + 1} -> "
                f"card {end_card_id} input {end_port + 1}."
            )

        for card_id in affected_input_card_ids:
            self.syncCardInputTypes(card_id)

    def removeCardConnections(self, card_id, remove_incoming=True, remove_outgoing=True):
        """Remove incoming/outgoing connections for a card and track history."""
        if card_id is None:
            return

        lines_to_remove = []
        for line_key in self.lines:
            (start_card_id, _start_port), (end_card_id, _end_port) = line_key
            if remove_outgoing and start_card_id == card_id:
                lines_to_remove.append(line_key)
                continue
            if remove_incoming and end_card_id == card_id:
                lines_to_remove.append(line_key)

        if not lines_to_remove:
            return

        previous_state = None
        if not getattr(self.parent, '_history_restoring', False):
            previous_state = self.parent._captureWorkflowState()

        self.removeLineKeys(lines_to_remove)
        self._markWorkflowChanged(previous_state)

    def _removeVisualLineByKey(self, line_key):
        """Remove visual line corresponding to a model line key."""
        visual_line = self.line_to_visual_line_mapping.pop(line_key, None)
        if visual_line is None:
            return
        self.visual_line_to_line_mapping.pop(visual_line, None)
        if visual_line in self.connection_lines:
            self.connection_lines.remove(visual_line)
        self.scene.removeItem(visual_line)

    def removeCard(self, card_widget):
        """Remove a workflow card and all its connections from the zone.
        
        Args:
            card_widget (WorkflowCardZoneWidget): The card to remove.
        """
        card_id = getattr(card_widget, 'card_id', None)
        if card_id is not None and card_id in self.cards:
            proxy = self.cards[card_id]
            if proxy.widget() == card_widget:
                previous_state = None
                if not getattr(self.parent, '_history_restoring', False):
                    previous_state = self.parent._captureWorkflowState()
                self.scene.removeItem(proxy)
                del self.cards[card_id]
                # Remove all connections involving this card.
                lines_to_remove = [line_key for line_key in self.lines
                                   if line_key[0][0] == card_id or line_key[1][0] == card_id]
                self.removeLineKeys(lines_to_remove)
                card_widget.deleteLater()
                if not self.cards:
                    self.placeholder_proxy.show()

                title = getattr(card_widget, 'title', '')
                self._logInfo(f"Removed card ID={card_id} title='{title}'.")
                self._markWorkflowChanged(previous_state)

    def handleCircleClick(self, card, is_output, index, scene_pos):
        """Handle a click on an input/output circle to create/complete a connection.
        
        Handles the state machine for connection creation:
        - First click: Start a connection from this port
        - Second click: Complete connection if valid
        - Invalid connections are rejected with feedback
        
        Args:
            card (WorkflowCardZoneWidget): The card containing the circle.
            is_output (bool): True if output port, False if input.
            index (int): The 0-based port index.
            scene_pos (QPointF): Position in the scene where the click occurred.
        """
        if self.connection_start is None:
            # Start a new connection
            self.connection_start = (card, is_output, index, scene_pos)
        else:
            # Complete the connection
            start_card, start_is_output, start_index, start_pos = self.connection_start
            
            # Validate connection (can't connect input to input or output to output)
            if start_is_output != is_output and start_card != card:
                # Valid connection (createConnection refuses occupied inputs)
                self.createConnection(start_card, start_is_output, start_index, card, is_output, index)
            
            # Clear connection state regardless
            self.cancelConnection()

    def _areTypesCompatible(self, output_type, input_type_accepted):
        """Check if output type is compatible with accepted input type requirement.
        
        Compatibility rules:
        - If either type is None, they are compatible
        - If input accepts multiple types (list), output must match one
        - If input expects a specific type, class kind must match
        
        Args:
            output_type: The output port's workflow data class.
            input_type_accepted: Accepted workflow data class constraint(s).
        
        Returns:
            bool: True if types are compatible.
        """
        if output_type is not None and not workflow_data_types.is_workflow_data_class(output_type):
            raise TypeError(f'Unsupported output type: {output_type!r}')
        if input_type_accepted is not None and not isinstance(input_type_accepted, (list, tuple)) and not workflow_data_types.is_workflow_data_class(input_type_accepted):
            raise TypeError(f'Unsupported accepted input type: {input_type_accepted!r}')

        if output_type is None or input_type_accepted is None:
            return True
        
        if isinstance(input_type_accepted, (list, tuple)):
            # Input accepts a list of types
            for accepted_type in input_type_accepted:
                if accepted_type is not None and not workflow_data_types.is_workflow_data_class(accepted_type):
                    raise TypeError(f'Unsupported accepted input type in list: {accepted_type!r}')
            return any(
                self._areTypesCompatible(output_type, accepted_type)
                for accepted_type in input_type_accepted
            )

        output_type_name = workflow_data_types.workflow_type_name(output_type)
        accepted_type_name = workflow_data_types.workflow_type_name(input_type_accepted)
        if output_type_name != accepted_type_name:
            return False

        # Accepted constraints with explicit dimensions must be respected.
        accepted_size_z = getattr(input_type_accepted, 'SizeZ', None)
        accepted_size_t = getattr(input_type_accepted, 'SizeT', None)
        accepted_size_y = getattr(input_type_accepted, 'SizeY', None)
        accepted_size_x = getattr(input_type_accepted, 'SizeX', None)
        output_size_z = getattr(output_type, 'SizeZ', None)
        output_size_t = getattr(output_type, 'SizeT', None)
        output_size_y = getattr(output_type, 'SizeY', None)
        output_size_x = getattr(output_type, 'SizeX', None)

        if accepted_size_z is not None and output_size_z is not None and accepted_size_z != output_size_z:
            return False
        if accepted_size_t is not None and output_size_t is not None and accepted_size_t != output_size_t:
            return False
        if accepted_size_y is not None and output_size_y is not None and accepted_size_y != output_size_y:
            return False
        if accepted_size_x is not None and output_size_x is not None and accepted_size_x != output_size_x:
            return False

        return True

    def createConnection(self, card1, is_out1, idx1, card2, is_out2, idx2):
        """Create a visual connection between two circles"""
        previous_state = None
        if not getattr(self.parent, '_history_restoring', False):
            previous_state = self.parent._captureWorkflowState()

        # Store connection with card IDs
        card1_id = getattr(card1, 'card_id', None)
        card2_id = getattr(card2, 'card_id', None)
        
        if card1_id is None or card2_id is None:
            return
        
        # Determine which is output and which is input
        if is_out1:  # card1 is output, card2 is input
            output_card = card1
            output_idx = idx1
            input_card = card2
            input_idx = idx2
        else:  # card1 is input, card2 is output - swap them
            output_card = card2
            output_idx = idx2
            input_card = card1
            input_idx = idx1
        
        # Store connection with card IDs
        if is_out1:  # card1 is output, card2 is input
            line_key = ((card1_id, idx1), (card2_id, idx2))
        else:  # card1 is input, card2 is output - swap them
            line_key = ((card2_id, idx2), (card1_id, idx1))

        # Inputs take one connection. Checked here for both click orders and
        # for loaded workflows: a second key for the same input kept the
        # input occupied and its arrow drawn after "Removed connection".
        if any(key[1] == line_key[1] for key in self.lines):
            self._logInfo(
                f"Input {input_idx + 1} of card {input_card.card_id} "
                "already has a connection. Inputs can only have one "
                "connection."
            )
            return

        self.lines.append(line_key)
        self.syncCardInputTypes(input_card.card_id)
        self.drawConnection(card1, is_out1, idx1, card2, is_out2, idx2, line_key=line_key)
        self._markWorkflowChanged(previous_state)
        self._logInfo(
            f"Created connection: card {line_key[0][0]} output {line_key[0][1] + 1} -> "
            f"card {line_key[1][0]} input {line_key[1][1] + 1}."
        )

    def drawConnection(self, card1, is_out1, idx1, card2, is_out2, idx2, line_key=None):
        """Draw a connection line between two circles"""
        # Get the global positions of the circles
        proxy1 = card1.graphics_proxy
        proxy2 = card2.graphics_proxy
        
        if is_out1:
            circles1 = card1.output_circles
            start_circle = circles1[idx1] if idx1 < len(circles1) else None
        else:
            circles1 = card1.input_circles
            start_circle = circles1[idx1] if idx1 < len(circles1) else None
        
        if is_out2:
            circles2 = card2.output_circles
            end_circle = circles2[idx2] if idx2 < len(circles2) else None
        else:
            circles2 = card2.input_circles
            end_circle = circles2[idx2] if idx2 < len(circles2) else None
        
        if start_circle and end_circle:
            start_global = start_circle.mapToGlobal(start_circle.rect().center())
            end_global = end_circle.mapToGlobal(end_circle.rect().center())
            
            start_scene = self.mapToScene(self.mapFromGlobal(start_global))
            end_scene = self.mapToScene(self.mapFromGlobal(end_global))
            
            # Create line using custom ConnectionLine class
            line = _ConnectionLine(start_scene.x(), start_scene.y(), end_scene.x(), end_scene.y(), zone=self)
            pen = QPen(QColor(0, 0, 0))
            pen.setWidth(2)
            line.setPen(pen)
            
            # Store circle references for later updates
            line.start_circle = start_circle
            line.end_circle = end_circle
            
            self.scene.addItem(line)
            self.connection_lines.append(line)
            if line_key is not None:
                self.line_to_visual_line_mapping[line_key] = line
                self.visual_line_to_line_mapping[line] = line_key

    def removeConnectionLine(self, line):
        """Remove a connection line when right-clicked"""
        if line not in self.connection_lines:
            return

        if hasattr(line, 'clearErrorHighlight'):
            line.clearErrorHighlight(reset_pen=False)

        previous_state = None
        if not getattr(self.parent, '_history_restoring', False):
            previous_state = self.parent._captureWorkflowState()

        line_key_to_remove = self.visual_line_to_line_mapping.get(line)

        if line_key_to_remove is not None:
            self.removeLineKeys([line_key_to_remove])
            self._markWorkflowChanged(previous_state)
            return

        # Fallback if mapping is out-of-sync.
        self.visual_line_to_line_mapping.pop(line, None)
        self.scene.removeItem(line)
        self.connection_lines.remove(line)
        self._markWorkflowChanged(previous_state)

    def updateConnectionLines(self):
        """Update all connection line positions based on current circle positions"""
        lines_to_remove = []
        for line in self.connection_lines:
            if hasattr(line, 'start_circle') and hasattr(line, 'end_circle'):
                start_circle = line.start_circle
                end_circle = line.end_circle
                
                # Check if circles still exist
                if start_circle not in start_circle.card.output_circles + start_circle.card.input_circles:
                    lines_to_remove.append(line)
                    continue
                if end_circle not in end_circle.card.output_circles + end_circle.card.input_circles:
                    lines_to_remove.append(line)
                    continue
                
                # Get current global positions
                start_global = start_circle.mapToGlobal(start_circle.rect().center())
                end_global = end_circle.mapToGlobal(end_circle.rect().center())
                
                # Convert to scene coordinates
                start_scene = self.mapToScene(self.mapFromGlobal(start_global))
                end_scene = self.mapToScene(self.mapFromGlobal(end_global))
                
                # Update line
                line.setLine(start_scene.x(), start_scene.y(), end_scene.x(), end_scene.y())
        
        # The circles were recreated (setAcceptedInputs/setOutputs, which
        # remove the connections of ports that are gone): redraw, never
        # remove the connections themselves
        if lines_to_remove:
            self.rebuildConnectionLines()

    def rebuildConnectionLines(self):
        """Rebuild all visual connection lines from the lines data structure.
        Used when circles are recreated due to port count changes."""
        # Remove all existing visual lines
        for line in self.connection_lines[:]:
            if hasattr(line, 'clearErrorHighlight'):
                line.clearErrorHighlight(reset_pen=False)
            self.scene.removeItem(line)
        self.connection_lines.clear()
        self.line_to_visual_line_mapping.clear()
        self.visual_line_to_line_mapping.clear()
        
        # Recreate visual lines for all valid connections in self.lines
        for line_data in self.lines:
            (start_card_id, start_idx), (end_card_id, end_idx) = line_data
            
            # Get the card widgets
            start_proxy = self.cards.get(start_card_id)
            end_proxy = self.cards.get(end_card_id)
            
            if start_proxy is None or end_proxy is None:
                continue
            
            start_card = start_proxy.widget()
            end_card = end_proxy.widget()
            
            if start_card is None or end_card is None:
                continue
            
            # Get the circles
            start_circle = start_card.output_circles[start_idx] if start_idx < len(start_card.output_circles) else None
            end_circle = end_card.input_circles[end_idx] if end_idx < len(end_card.input_circles) else None
            
            if start_circle is None or end_circle is None:
                continue
            
            self.drawConnection(start_card, True, start_idx, end_card, False, end_idx, line_key=line_data)

    def validateConnectionTypes(self):
        """Return type-incompatible connections without mutating the graph."""
        mismatches = []
        for line_data in self.lines:
            (start_card_id, start_idx), (end_card_id, end_idx) = line_data

            start_proxy = self.cards.get(start_card_id)
            end_proxy = self.cards.get(end_card_id)
            if start_proxy is None or end_proxy is None:
                continue

            start_card = start_proxy.widget()
            end_card = end_proxy.widget()
            if start_card is None or end_card is None:
                continue

            output_type = start_card.output_types.get(start_idx)
            input_type_accepted = end_card._getDialogInputTypesAccepted().get(end_idx)
            if not self._areTypesCompatible(output_type, input_type_accepted):
                mismatches.append((line_data, output_type, input_type_accepted))

        return mismatches

    def clearConnectionErrorHighlights(self):
        """Stop error animations on all visual connection lines."""
        for line in self.connection_lines:
            if hasattr(line, 'clearErrorHighlight'):
                line.clearErrorHighlight(reset_pen=True)

    def highlightConnectionKeys(self, line_keys, duration_ms=2200):
        """Blink visual lines corresponding to model connection keys."""
        for line_key in line_keys:
            visual_line = self.line_to_visual_line_mapping.get(line_key)
            if visual_line is None:
                continue
            if hasattr(visual_line, 'highlightError'):
                visual_line.highlightError(duration_ms=duration_ms)

    def updateDownstreamInputTypes(self, source_card_id):
        """Sync the concrete input types of directly connected downstream cards.

        Further propagation is intentionally dialog-driven: each downstream card
        reacts in updatedInputTypes(), may emit output-type changes, and its own
        setOutputs() call will then trigger the next downstream sync.
        """
        downstream_card_ids = set()

        # Find all direct downstream cards connected to this source card.
        for line_data in self.lines:
            (start_card_id, _start_idx), (end_card_id, _end_idx) = line_data
            if start_card_id != source_card_id:
                continue

            downstream_card_ids.add(end_card_id)

        # Only sync direct children here. If a child changes its outputs in
        # response, its own setOutputs() call will continue propagation.
        for downstream_card_id in downstream_card_ids:
            self.syncCardInputTypes(downstream_card_id)

    def cancelConnection(self):
        """Cancel the current connection being drawn"""
        if self.temp_line is not None:
            self.scene.removeItem(self.temp_line)
            self.temp_line = None
        self.connection_start = None

    def mouseMoveEvent(self, event):
        """Update the temporary connection line while dragging"""
        if self.connection_start is not None:
            start_card, start_is_output, start_index, start_pos = self.connection_start
            current_scene_pos = self.mapToScene(event.pos())
            
            # Remove old temporary line
            if self.temp_line is not None:
                self.scene.removeItem(self.temp_line)
            
            # Draw new temporary line
            self.temp_line = QGraphicsLineItem(start_pos.x(), start_pos.y(), 
                                               current_scene_pos.x(), current_scene_pos.y())
            pen = QPen(QColor(100, 100, 100))
            pen.setWidth(2)
            pen.setStyle(Qt.DashLine)
            self.temp_line.setPen(pen)
            self.scene.addItem(self.temp_line)
        
        super().mouseMoveEvent(event)

    def dragEnterEvent(self, event):
        if event.mimeData().hasFormat('application/x-workflow-card') or event.mimeData().hasText():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event):  # without this, drop gets rejected
        if event.mimeData().hasFormat('application/x-workflow-card') or event.mimeData().hasText():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):
        scene_pos = self.mapToScene(event.pos())
        mime = event.mimeData()
        if mime.hasFormat('application/x-workflow-card'):
            # Decode card name from custom MIME data
            card_name = bytes(mime.data('application/x-workflow-card')).decode('utf-8')
            self.sigItemDropped.emit(card_name, int(scene_pos.x()), int(scene_pos.y()))
            event.acceptProposedAction()
        else:
            event.ignore()

    def mousePressEvent(self, event):
        """Handle right-click to cancel connection"""
        if event.button() == Qt.RightButton and self.connection_start is not None:
            self.cancelConnection()
            event.accept()
        else:
            super().mousePressEvent(event)
