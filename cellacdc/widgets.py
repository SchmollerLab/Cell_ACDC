from collections import defaultdict, deque
from typing import Dict, List, Union, Iterable, Sequence, get_args
import os
import sys
import operator
import time
import re
import datetime
import numpy as np
import pandas as pd
import math
import traceback
import logging
import textwrap
import random
import cv2
from difflib import SequenceMatcher
from functools import partial
from math import ceil

import html

import skimage.draw
import skimage.morphology
import skimage.segmentation

from matplotlib.colors import ListedColormap, LinearSegmentedColormap
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.backends.backend_agg import FigureCanvasAgg
import natsort

from qtpy.QtCore import (
    Signal, QTimer, Qt, QPoint, QUrl, Property,
    QPropertyAnimation, QEasingCurve, QLocale,
    QSize, QRect, QPointF, QRect, QPoint, QEasingCurve, QRegularExpression,
    QEvent, QEventLoop, QPropertyAnimation, QObject,
    QItemSelectionModel, QAbstractListModel, QModelIndex,
    QByteArray, QDataStream, QMimeData, QAbstractItemModel, 
    QIODevice, QItemSelection, PYQT6, QRectF, QLineF, QSortFilterProxyModel,
    QAbstractAnimation, Slot
)
from qtpy.QtGui import (
    QFont, QPalette, QColor, QPen, QKeyEvent, QBrush, QPainter,
    QRegularExpressionValidator, QIcon, QPixmap, QKeySequence, QLinearGradient,
    QShowEvent, QDesktopServices, QFontMetrics, QGuiApplication, QLinearGradient,
    QImage, QCursor, QPicture, QStandardItemModel, QStandardItem, QTextDocument,
    QValidator, QIntValidator, QMouseEvent, QPainterPath, QTransform
)
from qtpy.QtWidgets import (
    QColorDialog, QTextEdit, QLabel, QProgressBar, QHBoxLayout, QToolButton, QCheckBox,
    QApplication, QWidget, QVBoxLayout, QMainWindow, QTreeWidgetItemIterator,
    QLineEdit, QSlider, QSpinBox, QGridLayout, QRadioButton,
    QScrollArea, QSizePolicy, QComboBox, QPushButton, QScrollBar,
    QGroupBox, QAbstractSlider, QDoubleSpinBox, QWidgetAction,
    QAction, QTabWidget, QAbstractSpinBox, QToolBar, QStyleOptionSpinBox,
    QStyle, QDialog, QSpacerItem, QFrame, QMenu, QActionGroup,
    QListWidget, QPlainTextEdit, QFileDialog, QListView, QAbstractItemView,
    QTreeWidget, QTreeWidgetItem, QListWidgetItem, QLayout, QStylePainter,
    QGraphicsBlurEffect, QGraphicsProxyWidget, QGraphicsObject,
    QGraphicsPathItem,
    QButtonGroup, QStyleOptionSlider, QStyledItemDelegate,
    QStyleOptionViewItem, QAbstractButton, QTreeView, QShortcut
)
import qtpy.compat

import pyqtgraph as pg
pg.setConfigOption('imageAxisOrder', 'row-major')

from . import _window_stacking
from . import myutils, measurements, is_mac, is_win, html_utils, is_linux
from . import printl, settings_folderpath
from . import colors, config
from . import html_path
from . import _palettes
from . import load
from . import apps
from . import plot
from . import annotate
from . import urls
from . import _core, core
from . import QtScoped
from . import prompts
from . import fonts
from .acdc_regex import float_regex
from .config import PREPROCESS_MAPPER, STANDARD_MOUSE_BUTTONS
from . import _base_widgets
from . import debugutils
from . import rst_utils
from . import tooltips_rst_filepath
from . import path as acdc_path

LINEEDIT_WARNING_STYLESHEET = _palettes.lineedit_warning_stylesheet()
LINEEDIT_INVALID_ENTRY_STYLESHEET = _palettes.lineedit_invalid_entry_stylesheet()
TREEWIDGET_STYLESHEET = _palettes.TreeWidgetStyleSheet()
LISTWIDGET_STYLESHEET = _palettes.ListWidgetStyleSheet()
BASE_COLOR = _palettes.base_color()
PROGRESSBAR_QCOLOR = _palettes.QProgressBarColor()
PROGRESSBAR_HIGHLIGHTEDTEXT_QCOLOR = _palettes.QProgressBarHighlightedTextColor()
TEXT_COLOR = _palettes.text_float_rgba()

font = fonts.font

custom_cmaps_filepath = os.path.join(settings_folderpath, 'custom_colormaps.ini')

str_to_operator_mapper = {
    "+": operator.add, 
    "-": operator.sub 
}

sign_int_mapper = {
    '+': 1, '-': -1
}

def removeHSVcmaps():
    hsv_cmaps = []
    for g, grad in pg.graphicsItems.GradientEditorItem.Gradients.items():
        if grad['mode'] == 'hsv':
            hsv_cmaps.append(g)
    for g in hsv_cmaps:
        del pg.graphicsItems.GradientEditorItem.Gradients[g]

def renamePgCmaps():
    Gradients = pg.graphicsItems.GradientEditorItem.Gradients
    try:
        Gradients['hot'] = Gradients.pop('thermal')
    except KeyError:
        pass
    try:
        Gradients.pop('greyclip')
    except KeyError:
        pass

def _tab20gradient():
    cmap = plt.get_cmap('tab20')
    ticks = [
        (t, tuple([int(v*255) for v in cmap(t)])) for t in np.linspace(0,1,20)
    ]
    gradient = {'ticks': ticks, 'mode': 'rgb'}
    return gradient

def _tab10gradient():
    cmap = plt.get_cmap('tab10')
    ticks = [
        (t, tuple([int(v*255) for v in cmap(t)])) for t in np.linspace(0,1,20)
    ]
    gradient = {'ticks': ticks, 'mode': 'rgb'}
    return gradient

def getCustomGradients(name='image'):
    CustomGradients = {}
    if not os.path.exists(custom_cmaps_filepath):
        return CustomGradients
    
    cp = config.ConfigParser()
    cp.read(custom_cmaps_filepath)
    for section in cp.sections():
        if not section.startswith(f'{name}'):
            continue
        
        cmap_name = section[len(f'{name}.'):]
        CustomGradients[cmap_name] = {'ticks': [], 'mode': 'rgb'}
        for option in cp.options(section):
            value = cp[section][option]
            pos, *rgb = value.split(',')
            rgb = tuple([int(c) for c in rgb])
            pos = float(pos)
            CustomGradients[cmap_name]['ticks'].append((pos, rgb))
    return CustomGradients

def addGradients():
    Gradients = pg.graphicsItems.GradientEditorItem.Gradients
    Gradients['cividis'] = {
        'ticks': [
            (0.0, (0, 34, 78, 255)),
            (0.25, (66, 78, 108, 255)),
            (0.5, (124, 123, 120, 255)),
            (0.75, (187, 173, 108, 255)),
            (1.0, (254, 232, 56, 255))],
        'mode': 'rgb'
    }
    Gradients['cool'] = {
        'ticks': [
            (0.0, (0, 255, 255, 255)),
            (1.0, (255, 0, 255, 255))],
        'mode': 'rgb'
    }
    Gradients['sunset'] = {
        'ticks': [
            (0.0, (71, 118, 148, 255)),
            (0.4, (222, 213, 141, 255)),
            (0.8, (229, 184, 155, 255)),
            (1.0, (240, 127, 97, 255))],
        'mode': 'rgb'
    }
    Gradients['tab20'] = _tab20gradient()
    Gradients['tab10'] = _tab10gradient()
    cmaps = {}
    for name, gradient in Gradients.items():
        ticks = gradient['ticks']
        colors = [tuple([v/255 for v in tick[1]]) for tick in ticks]
        cmaps[name] = LinearSegmentedColormap.from_list(name, colors, N=256)
    return cmaps, Gradients

nonInvertibleCmaps = ['cool', 'sunset', 'bipolar']

renamePgCmaps()
removeHSVcmaps()
cmaps, Gradients = addGradients()
GradientsLabels = Gradients.copy()
GradientsImage = Gradients.copy()

class XStream(QObject):
    _stdout = None
    _stderr = None
    messageWritten = Signal(str)
    
    def flush( self ):
        pass
   
    def fileno( self ):
        return -1
    
    def write(self, msg):
        if not self.signalsBlocked():
            self.messageWritten.emit(msg)
    
    @staticmethod
    def stdout():
        if not XStream._stdout:
            XStream._stdout = XStream()
            sys.stdout = XStream._stdout
        return XStream._stdout
    
    @staticmethod
    def stderr():
        if not XStream._stderr:
            XStream._stderr = XStream()
            sys.stderr = XStream._stderr
        return XStream._stderr

class QtHandler(logging.Handler):
    def __init__(self):
        super().__init__()
    
    def emit(self, record):
        record = self.format(record)
        if record: 
            XStream.stdout().write('%s\n'%record)

class QLog(QPlainTextEdit):
    sigClose = Signal()

    def __init__(self, *args, logger=None):
        super().__init__(*args)
        self.logger = logger
        self.setReadOnly(True)

    def connect(self):
        XStream.stdout().messageWritten.connect(self.writeStdOutput)
        # XStream.stderr().messageWritten.connect(self.writeStdErr)
    
    def writeStdOutput(self, text: str) -> None:
        super().insertPlainText(text)
        self.verticalScrollBar().setValue(self.verticalScrollBar().maximum())

    def writeStdErr(self, text: str) -> None:
        super().insertPlainText(text)
        self.verticalScrollBar().setValue(self.verticalScrollBar().maximum())
        if self.logger is not None:
            self.logger.exception(text)
    
    def insertPlainText(self, text: str) -> None:
        super().insertPlainText(f'{text}\n')
        self.verticalScrollBar().setValue(self.verticalScrollBar().maximum())
    
    def closeEvent(self, event) -> None:
        super().closeEvent(event)
        self.sigClose.emit()

class ValidLineEdit(QLineEdit):
    def __init__(self, parent=None):
        super().__init__(parent)

    def setInvalidStyleSheet(self):
        if not hasattr(self, '_validStyleSheet'):
            self._validStyleSheet = self.styleSheet()
            
        self.setStyleSheet(LINEEDIT_INVALID_ENTRY_STYLESHEET)
    
    def setValidStyleSheet(self):
        if not hasattr(self, '_validStyleSheet'):
            self._validStyleSheet = self.styleSheet()

        self.setStyleSheet(self._validStyleSheet)

class PushButton(QPushButton):
    def __init__(
            self, *args, icon=None, alignIconLeft=False, 
            flat=False, hoverable=False
        ):
        super().__init__(*args)
        if icon is not None:
            self.setIcon(icon)
        self.alignIconLeft = alignIconLeft
        self._text = None
        if flat:
            self.setFlat(True)
        if hoverable:
            self.installEventFilter(self)
    
    def setRetainSizeWhenHidden(self, retainSize):
        sp = self.sizePolicy()
        sp.setRetainSizeWhenHidden(retainSize)
        self.setSizePolicy(sp)
    
    def eventFilter(self, object, event):
        if event.type() == QtScoped.QEventTypeAttribute('HoverEnter'):
            self.setFlat(False)
        elif event.type() == QtScoped.QEventTypeAttribute('HoverLeave'):
            self.setFlat(True)
        return False
    
    def show(self):
        text = self.text()
        if not self.alignIconLeft:
            super().show()
            return 

        self._text = text
        self.setStyleSheet('text-align:left;')
        self.setLayout(QGridLayout())

        self.textLabel = QLabel(self._text)
        self.textLabel.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.textLabel.setAttribute(
            Qt.WA_TransparentForMouseEvents,
            True
        )

        self._layout().addWidget(self.textLabel)

        super().show()
    
    def confirmAction(self):
        self.baseIcon = self.icon()
        self.setIcon(QIcon(':greenTick.svg'))
        QTimer.singleShot(2000, self.resetButton)
    
    def resetButton(self):
        self.setIcon(self.baseIcon)
    
    def setText(self, text):
        if self._text is None:
            super().setText(text)
        else:
            super().setText(self._text)

class LoadPushButton(PushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':fork_lift.svg'))

class mergePushButton(PushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':merge-IDs.svg'))

class okPushButton(PushButton):
    def __init__(self, *args, isDefault=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':yesGray.svg'))
        if isDefault:
            self.setDefault(True)

class MagnifyingGlassPushButton(PushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':magnGlass.svg'))
    
class MagnifyingGlassAllPushButton(PushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':magnGlass_all.svg'))

class AssignNewIDButton(PushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':assign_new_id.svg'))

class dataPrepButton(PushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':prep.svg'))

class LockPushButton(PushButton):
    sigToggled = Signal(bool)
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':lock.svg'))
        self.toggled.connect(self.onToggled)
    
    def onToggled(self, checked):
        if not self.isCheckable():
            return
        
        if checked:
            self.setIcon(QIcon(':lock_closed.svg'))
        else:
            self.setIcon(QIcon(':lock_open.svg'))
        
        self.sigToggled.emit(checked)
    
    def setCheckable(self, checkable: bool):
        super().setCheckable(checkable)
        if checkable:
            self.setIcon(QIcon(':lock_open.svg'))
        else:
            self.setIcon(QIcon(':lock.svg'))


class SkipPushButton(PushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':skip_arrow.svg'))

class BedPushButton(PushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':bed.svg'))

class BedPlusLabelPushButton(PushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':bed_plus_label.svg'))
        iconH = self.iconSize().height()
        iconW = int(iconH*2.5)
        self.setIconSize(QSize(iconW, iconH))

class NoBedPushButton(PushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':no_bed.svg'))

class NavigatePushButton(PushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':navigate.svg'))

class SwitchPlaneButton(PushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':switch_2d_plane.svg'))
        self._planes = ('xy', 'zy', 'zx')
        self._idx = 0
    
    def switchPlane(self):
        self._idx += 1
    
    def setPlane(self, plane):
        self._idx = self._planes.index(plane)
    
    def plane(self):
        return self._planes[self._idx % 3]

    def depthAxes(self):
        plane = self.plane()
        for axes in 'xyz':
            if axes not in plane:
                return axes

class zoomPushButton(PushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':zoom_out.svg'))
    
    def setIconZoomOut(self):
        self.setIcon(QIcon(':zoom_out.svg'))
    
    def setIconZoomIn(self):
        self.setIcon(QIcon(':zoom_in.svg'))

class WarningButton(PushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':warning.svg'))

class reloadPushButton(PushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':reload.svg'))

class SegmentPushButton(PushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':segment.svg'))


class savePushButton(PushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':file-save.svg'))

class autoPushButton(PushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':cog_play.svg'))

class newFilePushButton(PushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':file-new.svg'))

class helpPushButton(PushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':help.svg'))

class viewPushButton(PushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':eye.svg'))

class infoPushButton(PushButton):
    def __init__(self, *args, **kwargs):
        """
        Button for displaying info. Provide `info_text` in kwargs to display a 
        message box with the info text when clicked.
        Provide `info_title` in kwargs to set the title of the message box. If 
        `info_text` is not provided, the button will not display any message 
        box.
        """
        if 'info_text' in kwargs:
            self.info_text = kwargs.pop('info_text')
        else:
            self.info_text = None
        if 'info_title' in kwargs:
            self.info_title = kwargs.pop('info_title')
        else:
            self.info_title = 'Information'

        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':info.svg'))
        if self.info_text is not None:
            self.clicked.connect(self.show_info)

        
    def show_info(self):
        if self.info_text is None:
            return
        msg = myMessageBox(parent=self.parent())
        txt = html_utils.paragraph(self.info_text)
        msg.information(
            self, self.info_title, txt
        )

class threeDPushButton(PushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':3d.svg'))

class twoDPushButton(PushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':2d.svg'))

class addPushButton(PushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':add.svg'))

class futurePushButton(PushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':arrow_future.svg'))

class FutureAllPushButton(PushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':arrow_future_all.svg'))

class currentPushButton(PushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':arrow_current.svg'))

class arrowUpPushButton(PushButton):
    def __init__(self, *args, **kwargs):
        alignIconLeft = kwargs.get('alignIconLeft', False)
        super().__init__(
            *args, icon=QIcon(':arrow-up.svg'), alignIconLeft=alignIconLeft
        )

class arrowDownPushButton(PushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':arrow-down.svg'))

class selectAllPushButton(PushButton):
    sigClicked = Signal(object, bool)
    
    def __init__(
            self,
            *args,
            suffix_text_select='all', 
            suffix_text_deselect='all',
            **kwargs
        ):
        super().__init__(*args, **kwargs)
        self._status = 'deselect'
        self._suffix_text_select = suffix_text_select
        self._suffix_text_deselect = suffix_text_deselect
        self.setIcon(QIcon(':deselect_all.svg'))
        self.setText(f'Deselect {suffix_text_deselect}')
        self.clicked.connect(self.onClicked)
        self.setMinimumWidth(self.sizeHint().width())
    
    def isChecked(self):
        return self._status == 'deselect'

    def setChecked(self, checked):
        if self.isChecked() == checked:
            self.sigClicked.emit(self, checked)
            return

        if checked:
            self._status == 'deselect'
        else:
            self._status == 'select'
        self.click()
    
    def onClicked(self):
        if self._status == 'select':
            icon_fn = ':deselect_all.svg'
            self._status = 'deselect'
            checked = True
            text = f'Deselect {self._suffix_text_deselect}'
        else:
            icon_fn = ':select_all.svg'
            text = f'Select {self._suffix_text_select}'
            self._status = 'select'
            checked = False
        self.setIcon(QIcon(icon_fn))
        self.setText(text)
        self.sigClicked.emit(self, checked)

class subtractPushButton(PushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':subtract.svg'))

class continuePushButton(PushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':continue.svg'))

class calcPushButton(PushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':calc.svg'))

class playPushButton(PushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':play.svg'))

class stopPushButton(PushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':stop.svg'))

class copyPushButton(PushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':edit-copy.svg'))
        self.clicked.connect(self.onClicked)
        self._text_to_copy = None
    
    def setTextToCopy(self, text):
        self._text_to_copy = text
    
    def onClicked(self):
        self._original_text = self.text()
        if self._text_to_copy is not None:
            cb = QApplication.clipboard()
            cb.clear(mode=cb.Clipboard)
            cb.setText(self._text_to_copy, mode=cb.Clipboard)
            
        super().setText('Copied!')
        self.setIcon(QIcon(':greenTick.svg'))
        QTimer.singleShot(2000, self.resetButton)
    
    def resetButton(self):
        self.setText(self._original_text)
        self.setIcon(QIcon(':edit-copy.svg'))

class OpenFilePushButton(PushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':folder-open.svg'))

class movePushButton(PushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':folder-move.svg'))

class DownloadPushButton(PushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':download.svg'))

class showInFileManagerButton(PushButton):
    def __init__(self, *args, setDefaultText=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':drawer.svg'))
        self._path_to_browse = None
        if setDefaultText:
            self.setDefaultText()
    
    def setDefaultText(self):
        self._text = myutils.get_show_in_file_manager_text()
        self.setText(self._text)

    def setPathToBrowse(self, path: os.PathLike):
        self._path_to_browse = path
        self.clicked.connect(partial(myutils.showInExplorer, path))
    
        
    
class OpenUrlButton(PushButton):
    def __init__(self, url, *args, **kwargs):
        self._url = url
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':browser.svg'))
        self.clicked.connect(self.openUrl)
    
    def openUrl(self):
        QDesktopServices.openUrl(QUrl(self._url))

class LessThanPushButton(PushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':less_than.svg'))
        flat = kwargs.get('flat')
        if flat is not None:
            self.setFlat(True)

class showDetailsButton(PushButton):
    sigToggled = Signal(bool)

    def __init__(
            self, *args, txt='Show details...', parent=None, underline=False
        ):
        super().__init__(parent)

        self.txt = txt
        self.checkedText = txt.replace('Show', 'Hide')

        self.checkedIcon = QIcon(':hideUp.svg')
        self.uncheckedIcon = QIcon(':showDown.svg')

        self.setCheckable(True)

        # Keep the button from using QPushButton's icon/text layout
        self.setIcon(QIcon())
        self.setText('')

        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.setSpacing(4)

        # Fixed-size icon area
        self.iconLabel = QLabel()
        self.iconLabel.setFixedSize(12, 8)
        self.iconLabel.setAlignment(Qt.AlignCenter)
        self.iconLabel.setAttribute(Qt.WA_TransparentForMouseEvents)

        # Text
        self.textLabel = QLabel(self.txt)
        self.textLabel.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.textLabel.setAttribute(Qt.WA_TransparentForMouseEvents)

        if underline:
            font = self.textLabel.font()
            font.setUnderline(True)
            self.textLabel.setFont(font)

        layout.addWidget(self.iconLabel)
        layout.addWidget(self.textLabel)
        layout.addStretch()

        self.setIconSize(QSize(12, 8))

        self._setIcon(self.uncheckedIcon)

        self.toggled.connect(self.onClicked)

    def _setIcon(self, icon):
        pixmap = icon.pixmap(QSize(12, 8))
        self.iconLabel.setPixmap(pixmap)

    def _widestTextExtraWidth(self):
        # Extra width needed to fit the widest of the "Show" and "Hide"
        # texts, so that the button does not change width when toggled
        fm = self.textLabel.fontMetrics()
        currentWidth = fm.horizontalAdvance(self.textLabel.text())
        widestWidth = max(
            fm.horizontalAdvance(self.txt),
            fm.horizontalAdvance(self.checkedText)
        )
        return max(0, widestWidth - currentWidth)

    def sizeHint(self):
        # QPushButton.sizeHint ignores the internal layout (text is set on
        # the child label) --> include the layout's size hint
        layoutHint = self.layout().sizeHint()
        layoutHint.setWidth(
            layoutHint.width() + self._widestTextExtraWidth()
        )
        return super().sizeHint().expandedTo(layoutHint)

    def minimumSizeHint(self):
        layoutMinSize = self.layout().minimumSize()
        layoutMinSize.setWidth(
            layoutMinSize.width() + self._widestTextExtraWidth()
        )
        return super().minimumSizeHint().expandedTo(layoutMinSize)

    def onClicked(self, checked):
        if checked:
            self.textLabel.setText(self.checkedText)
            self._setIcon(self.checkedIcon)
        else:
            self.textLabel.setText(self.txt)
            self._setIcon(self.uncheckedIcon)

        self.updateGeometry()
        self.sigToggled.emit(checked)

class cancelPushButton(PushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':cancelButton.svg'))

class setPushButton(PushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':cog.svg'))

class TrainPushButton(PushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':train.svg'))

class noPushButton(PushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':no.svg'))

class editPushButton(PushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':edit-id.svg'))

class delPushButton(PushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':bin.svg'))

class eraserPushButton(PushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':eraser.svg'))

class CrossCursorPointButton(PushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':cross_cursor.svg'))

class TestPushButton(PushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':test.svg'))

class browseFileButton(PushButton):
    sigPathSelected = Signal(str)

    def __init__(
            self, *args, ext=None, title='Select file', start_dir='', 
            openFolder=False, get_start_dir_func=None, **kwargs
        ):
        """PushButton with sigPathSelected Signal to select file or folder

        Parameters
        ----------
        ext : dict or None, optional
            If not None, this is a dictionary of 
            {'FILE NAME': ['.ext1', '.ext2', ...]}. 
            For example, to allow only selection of CSV files, 
            pass {'CSV': ['.csv']}. 
            
            Note that the 'FILE NAME' is arbitrary. Default is None
        title : str, optional
            Title of the File Manager window. Default is 'Select file'
        start_dir : str, optional
            Directory where the File Manager window will initially be open. 
            Default is ''
        openFolder : bool, optional
            If True, allows for selection of folders instead of files. 
            Default is False
        get_start_dir_func : callable, optional
            If a callable function without arguments, it will be used to retrieve the directory where the file manager window will initially open. 
            If the retrieved directory is not valid or not existing, `start_dir` will be used instead.
        """        
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':folder-open.svg'))
        self.clicked.connect(self.browse)
        
        self._title = title
        self._start_dir = start_dir
        self._openFolder = openFolder
        self._get_start_dir_func = get_start_dir_func
        self._file_types = 'All Files (*)'
        if ext is not None:
            s_li = []
            for name, extensions in ext.items():
                _s = ''
                if isinstance(extensions, str):
                    extensions = [extensions]
                for ext in extensions:
                    _s = f'{_s}*{ext} '
                s_li.append(f'{name} {_s.strip()}')

            self._file_types = ';;'.join(s_li)
            self._file_types = f'{self._file_types};;All Files (*)'

    def setStartPath(self, start_path):
        self._start_dir = start_path
    
    def getStartPath(self):
        if self._get_start_dir_func is None:
            return self._start_dir
        
        try:
            start_dir = str(self._get_start_dir_func())
            if os.path.exists(start_dir):
                return start_dir
        except Exception as err:
            return self._start_dir
    
    def browse(self):
        if self._openFolder:
            fileDialog = QFileDialog.getExistingDirectory
            args = (self, self._title, self.getStartPath())
        else:
            fileDialog = QFileDialog.getOpenFileName
            args = (self, self._title, self.getStartPath(), self._file_types)
        file_path = fileDialog(*args)
        if not isinstance(file_path, str):
            file_path = file_path[0]
        if file_path:
            self.sigPathSelected.emit(file_path)

def getPushButton(buttonText, qparent=None):
    isCancelButton = (
        buttonText.lower().find('cancel') != -1
        or buttonText.lower().find('abort') != -1
    )
    isYesButton = (
        buttonText.lower().find('yes') != -1
        or buttonText.lower().find('ok') != -1
        or buttonText.lower().find('continue') != -1
        or buttonText.lower().find('recommended') != -1
    )
    isSettingsButton = buttonText.lower().find('set') != -1
    isNoButton = (
        buttonText.replace(' ', '').lower() == 'no'
        or buttonText.lower().find('do not ') != -1
        or buttonText.lower().find("don't ") != -1
        or buttonText.lower().find('no, ') != -1
    )
    isDelButton = buttonText.lower().find('delete') != -1
    isAddButton = buttonText.lower().find('add ') != -1
    is3Dbutton = buttonText.find(' 3D ') != -1
    is2Dbutton = buttonText.find(' 2D ') != -1
    isSaveButton = (
        buttonText.lower().find('overwrite') != -1
        or buttonText.lower().lstrip().startswith('save')
    )
    isNewFileButton = buttonText.lower().find('rename') != -1
    isTryAgainButton = buttonText.lower().find('try again') != -1

    if isCancelButton:
        button = cancelPushButton(buttonText, qparent)
        if qparent is not None:
            qparent.addCancelButton(button=button)
    elif isYesButton:
        button = okPushButton(buttonText, qparent)
        if qparent is not None:
            qparent.okButton = button
    elif isSettingsButton:
        button = setPushButton(buttonText, qparent)
    elif isNoButton:
        button = noPushButton(buttonText, qparent)
    elif isDelButton:
        button = delPushButton(buttonText, qparent)
    elif isAddButton:
        button = addPushButton(buttonText, qparent)
    elif is3Dbutton:
        button = threeDPushButton(buttonText, qparent)
    elif is2Dbutton:
        button = twoDPushButton(buttonText, qparent)
    elif isSaveButton:
        button = savePushButton(buttonText, qparent)
    elif isNewFileButton:
        button = newFilePushButton(buttonText, qparent)
    elif isTryAgainButton:
        button = reloadPushButton(buttonText, qparent)
    else:
        button = QPushButton(buttonText, qparent)
    
    return button, isCancelButton

def CustomGradientMenuAction(gradient: QLinearGradient, name: str, parent):
    pixmap = QPixmap(100, 15)
    painter = QPainter(pixmap)
    brush = QBrush(gradient)
    painter.fillRect(QRect(0, 0, 100, 15), brush)
    painter.end()
    label = QLabel()
    label.setPixmap(pixmap)
    label.setContentsMargins(1, 1, 1, 1)
    labelName = QLabel(name)
    hbox = QHBoxLayout()
    delButton = delPushButton()
    hbox.addWidget(labelName)
    hbox.addStretch(1)
    hbox.addWidget(label)
    hbox.addWidget(delButton)
    widget = QWidget()
    widget.setLayout(hbox)
    action = QWidgetAction(parent)
    action.name = name
    action.setDefaultWidget(widget)
    action.delButton = delButton
    delButton.action = action
    return action

class ContourItem(pg.PlotCurveItem):
    def __init__(self, *args, **kargs):
        super().__init__(*args, **kargs)
        self._prevData = None
    
    def clear(self):
        try:
            self.setData([], [])
        except AttributeError as e:
            pass
    
    def tempClear(self):
        try:
            self._prevData = [d.copy() for d in self.getData()]
            self.clear()
        except Exception as e:
            pass
    
    def restore(self):
        if self._prevData is not None:
            if self._prevData[0] is not None:
                self.setData(*self._prevData)

class BaseScatterPlotItem(pg.ScatterPlotItem):
    def __init__(self, *args, **kargs):
        super().__init__(*args, **kargs)
    
    def tempClear(self):
        try:
            self._prevData = [d.copy() for d in self.getData()]
            self.setData([], [])
        except Exception as e:
            pass
    
    def restore(self):
        if self._prevData is not None:
            if self._prevData[0] is not None:
                self.setData(*self._prevData)

class VerticalSpacerEmptyWidget(QWidget):
    def __init__(self, parent=None, height=5) -> None:
        super().__init__(parent)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum
        )
        self.setFixedHeight(height)

class CustomAnnotationScatterPlotItem(BaseScatterPlotItem):
    def __init__(self, *args, **kargs):
        super().__init__(*args, **kargs)

class ElidingLineEdit(ValidLineEdit):    
    def __init__(self, parent=None, minWidth=None):
        super().__init__(parent)
        self._text = ''
        self._minWidth = minWidth
        if minWidth is not None:
            self.setMinimumWidth(minWidth)
        
        self.textEdited.connect(self.setText)
        self.installEventFilter(self)
        self._elide = True
    
    def setText(self, text: str, width=None, elide=True) -> None:
        if width is None:
            width = self._minWidth
        
        if width is None:
            try:
                textToPrevRatio = len(text)/len(self.text())
                width = round(self.width()*textToPrevRatio)
            except ZeroDivisionError:
                width = self.width()

        if width > self.width():
            width = self.width()
            
        self._text = text
        if not elide or not self._elide:
            super().setText(text)
            return
        
        fm = QFontMetrics(self.font())
        elidedText = fm.elidedText(text, Qt.ElideLeft, width)
        
        super().setText(elidedText)
        self.setToolTip(text)
    
    def text(self):
        return self._text

    def resizeEvent(self, event):
        newWidth = event.size().width()
        self.setText(self._text, width=newWidth)
        event.accept()
    
    def eventFilter(self, a0: 'QObject', a1: 'QEvent') -> bool:
        isFocusIn = a1.type() == QtScoped.QEventTypeAttribute('FocusIn')
        if isFocusIn and (self.isReadOnly() or not self.isEnabled()):
            self.clearFocus()
            return True
        return super().eventFilter(a0, a1)
    
    def focusInEvent(self, event):
        super().focusInEvent(event)
        self._elide = False
        self.setText(self._text, elide=False)
        self.setCursorPosition(len(self.text()))

    def focusOutEvent(self, event):
        self._elide = True
        super().focusOutEvent(event)
        self.setText(self._text)

class KeepIDsLineEdit(ValidLineEdit):
    sigIDsChanged = Signal(list)
    sigSort = Signal()
    sigEnterPressed = Signal()

    def __init__(self, instructionsLabel, parent=None):
        super().__init__(parent)

        self.validPattern = '^[0-9-, ]+$'
        regExpr = QRegularExpression(self.validPattern)
        self.setValidator(QRegularExpressionValidator(regExpr))

        self.textChanged.connect(self.onTextChanged)
        self.editingFinished.connect(self.onEditingFinished)

        self.instructionsText = instructionsLabel.text()
        self._label = instructionsLabel
    
    def keyPressEvent(self, event) -> None:
        super().keyPressEvent(event)
        if event.text() == ',':
            self.sigSort.emit()
        elif event.key() == Qt.Key.Key_Return or event.key() == Qt.Key.Key_Enter:
            # QLineEdit ignores Enter --> the event would be propagated to
            # the parent widgets (e.g., `guiWin.keyPressEvent`) and Enter
            # would be handled twice. Note that checking the focus in the
            # parent is not enough because the slots connected to
            # `sigEnterPressed` can open dialogs that take the focus.
            event.accept()
            self.sigEnterPressed.emit()
    
    def values(self) -> set:
        text = self.text()
        IDs = []
        rangesMatch = re.findall(r'(\d+-\d+)', text)
        if rangesMatch:
            for rangeText in rangesMatch:
                start, stop = rangeText.split('-')
                start, stop = int(start), int(stop)
                IDs.extend(range(start, stop+1))
            text = re.sub(r'(\d+)-(\d+)', '', text)
        IDsMatch = re.findall(r'(\d+)', text)
        if IDsMatch:
            for ID in IDsMatch:
                IDs.append(int(ID))
        return set(IDs)
    
    def onTextChanged(self, text):
        IDs = self.values()
        self.IDs = sorted(list(set(IDs)))
        self.sigIDsChanged.emit(self.IDs)
    
    def onEditingFinished(self):
        self.sigSort.emit()
    
    def warnNotExistingID(self):
        self.setInvalidStyleSheet()
        self._label.setText(
            '  Some of the IDs are not existing --> they will be IGNORED'
        )
        self._label.setStyleSheet('color: red')

    def warnNoIDsSelected(self):
        self.setInvalidStyleSheet()
        self._label.setText(
            '  No existing IDs selected --> nothing to apply'
        )
        self._label.setStyleSheet('color: red')

    def setInstructionsText(self):
        self.setValidStyleSheet()
        self._label.setText(self.instructionsText)
        self._label.setStyleSheet('')

class ScrollBar(QScrollBar):
    def __init__(self, *args):
        super().__init__(*args)
        self.installEventFilter(self)
        self.setContextMenuPolicy(Qt.NoContextMenu)
    
    def eventFilter(self, object, event) -> bool:
        if event.type() == QtScoped.QEventTypeAttribute('Wheel'):
            return True
        elif event.type() == QtScoped.QEventTypeAttribute('MouseButtonPress'):
            # Filter right-click to prevent context menu
            return event.button() == Qt.MouseButton.RightButton
        elif event.type() == QtScoped.QEventTypeAttribute('MouseButtonRelease'):
            # Filter right-click to prevent context menu
            return event.button() == Qt.MouseButton.RightButton
        return False

class _ReorderableListModel(QAbstractListModel):
    '''
    ReorderableListModel is a list model which implements reordering of its
    items via drag-n-drop
    '''
    dragDropFinished = Signal()

    def __init__(self, items, parent=None):
        QAbstractItemModel.__init__(self, parent)
        self.nodes = list(items)
        self.lastDroppedItems = []
        self.pendingRemoveRowsAfterDrop = False

    def rowForItem(self, text):
        '''
        rowForItem method returns the row corresponding to the passed in item
        or None if no such item exists in the model
        '''
        try:
            row = self.nodes.index(text)
        except ValueError:
            return None
        return row

    def index(self, row, column, parent):
        if row < 0 or row >= len(self.nodes):
            return QModelIndex()
        return self.createIndex(row, column)

    def parent(self, index):
        return QModelIndex()

    def rowCount(self, index):
        if index.isValid():
            return 0
        return len(self.nodes)

    def data(self, index, role):
        if not index.isValid():
            return None
        if role == Qt.DisplayRole:
            row = index.row()
            if row < 0 or row >= len(self.nodes):
                return None
            return self.nodes[row]
        elif role == Qt.SizeHintRole:
            return QSize(48, 32)
        else:
            return None

    def supportedDropActions(self):
        return Qt.MoveAction

    def flags(self, index):
        if not index.isValid():
            return Qt.ItemIsEnabled
        return Qt.ItemIsEnabled | Qt.ItemIsSelectable | \
               Qt.ItemIsDragEnabled | Qt.ItemIsDropEnabled

    def insertRows(self, row, count, index):
        if index.isValid():
            return False
        if count <= 0:
            return False
        # inserting 'count' empty rows starting at 'row'
        self.beginInsertRows(QModelIndex(), row, row + count - 1)
        for i in range(0, count):
            self.nodes.insert(row + i, '')
        self.endInsertRows()
        return True

    def removeRows(self, row, count, index):
        if index.isValid():
            return False
        if count <= 0:
            return False
        num_rows = self.rowCount(QModelIndex())
        self.beginRemoveRows(QModelIndex(), row, row + count - 1)
        for i in range(count, 0, -1):
            self.nodes.pop(row - i + 1)
        self.endRemoveRows()

        if self.pendingRemoveRowsAfterDrop:
            '''
            If we got here, it means this call to removeRows is the automatic
            'cleanup' action after drag-n-drop performed by Qt
            '''
            self.pendingRemoveRowsAfterDrop = False
            self.dragDropFinished.emit()

        return True

    def setData(self, index, value, role):
        if not index.isValid():
            return False
        if index.row() < 0 or index.row() > len(self.nodes):
            return False
        self.nodes[index.row()] = str(value)
        self.dataChanged.emit(index, index)
        return True

    def mimeTypes(self):
        return ['application/vnd.treeviewdragdrop.list']

    def mimeData(self, indexes):
        mimedata = QMimeData()
        encoded_data = QByteArray()
        stream = QDataStream(encoded_data, QIODevice.WriteOnly)
        for index in indexes:
            if index.isValid():
                text = self.data(index, 0)
        stream << QByteArray(text.encode('utf-8'))
        mimedata.setData('application/vnd.treeviewdragdrop.list', encoded_data)
        return mimedata

    def dropMimeData(self, data, action, row, column, parent):
        if action == Qt.IgnoreAction:
            return True
        if not data.hasFormat('application/vnd.treeviewdragdrop.list'):
            return False
        if column > 0:
            return False

        num_rows = self.rowCount(QModelIndex())
        if num_rows <= 0:
            return False

        if row < 0:
            if parent.isValid():
                row = parent.row()
            else:
                return False

        encoded_data = data.data('application/vnd.treeviewdragdrop.list')
        stream = QDataStream(encoded_data, QIODevice.ReadOnly)

        new_items = []
        rows = 0
        while not stream.atEnd():
            text = QByteArray()
            stream >> text
            text = bytes(text).decode('utf-8')
            index = self.nodes.index(text)
            new_items.append((text, index))
            rows += 1

        self.lastDroppedItems = []
        for (text, index) in new_items:
            target_row = row
            if index < row:
                target_row += 1
            self.beginInsertRows(QModelIndex(), target_row, target_row)
            self.nodes.insert(target_row, self.nodes[index])
            self.endInsertRows()
            self.lastDroppedItems.append(text)
            row += 1

        self.pendingRemoveRowsAfterDrop = True
        return True

class _SelectionModel(QItemSelectionModel):
    def __init__(self, parent=None, isSingleSelection=False):
        QItemSelectionModel.__init__(self, parent)
        self.isSingleSelection = isSingleSelection

    def onModelItemsReordered(self):
        new_selection = QItemSelection()
        new_index = QModelIndex()
        for item in self.model().lastDroppedItems:
            row = self.model().rowForItem(item)
            if row is None:
                continue
            new_index = self.model().index(row, 0, QModelIndex())
            new_selection.select(new_index, new_index)

        self.clearSelection()
        flags = (
            QItemSelectionModel.SelectionFlag.ClearAndSelect 
            | QItemSelectionModel.SelectionFlag.Rows 
            | QItemSelectionModel.SelectionFlag.Current
        )
        self.select(new_selection, flags)
        self.setCurrentIndex(new_index, flags)
        if not self.isSingleSelection:
            self.reset()

class ReorderableListView(QListView):
    def __init__(
            self, items=None, parent=None, isSingleSelection=False
        ) -> None:
        super().__init__(parent)
        if items is None:
            items = []

        self.isSingleSelection = isSingleSelection
        self._model = _ReorderableListModel(items)
        self._selectionModel = _SelectionModel(self._model)
        self._model.dragDropFinished.connect(
            self._selectionModel.onModelItemsReordered
        )
        self.setModel(self._model)
        self.setSelectionModel(self._selectionModel)
        self.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.setDragDropOverwriteMode(False)
        styleSheet = (f"""
            QListView {{
                selection-background-color: rgba(200, 200, 200, 0.30);
                selection-color: black;
                show-decoration-selected: 1;
            }}
            QListView::item {{
                border-bottom: 1px solid rgba(180, 180, 180, 0.5);
            }}
            QListView::item:hover {{
                background-color: rgba(200, 200, 200, 0.30);
            }}
        """)
        self.setStyleSheet(styleSheet)
    
    def setItems(self, items):
        self._model.nodes = list(items)
    
    def items(self):
        return self._model.nodes
    
    # def mouseReleaseEvent(self, e: QMouseEvent) -> None:
    #     super().mouseReleaseEvent(e)
    #     self._selectionModel.reset()

class QDialogListbox(QDialog):
    sigSelectionConfirmed = Signal(list)

    def __init__(
            self, title, text, items, cancelText='Cancel',
            multiSelection=True, parent=None,
            additionalButtons=(), includeSelectionHelp=False,
            allowSingleSelection=True, preSelectedItems=None, 
            allowEmptySelection=True
        ):
        self.cancel = True
        # Also when closed with the title bar button (no ok_cb/cancel_cb)
        self.selectedItemsText = None
        items = list(items)
        
        super().__init__(parent)
        self.setWindowTitle(title)
        
        if preSelectedItems is None:
            if items:
                preSelectedItems = (items[0],)
            else:
                preSelectedItems = set()

        self.allowSingleSelection = allowSingleSelection
        self.allowEmptySelection = allowEmptySelection
        self.multiSelection = multiSelection

        mainLayout = QVBoxLayout()
        topLayout = QVBoxLayout()
        bottomLayout = QHBoxLayout()

        self.mainLayout = mainLayout

        label = QLabel(text)
        _font = QFont()
        _font.setPixelSize(13)
        label.setFont(_font)
        # padding: top, left, bottom, right
        label.setStyleSheet("padding:0px 0px 3px 0px;")
        topLayout.addWidget(label, alignment=Qt.AlignCenter)

        if includeSelectionHelp:
            selectionHelpLabel = QLabel()
            txt = html_utils.paragraph("""<br>
                <code>Ctrl+Click</code> <i>to select multiple items</i><br>
                <code>Shift+Click</code> <i>to select a range of items</i><br>
            """)
            selectionHelpLabel.setText(txt)
            topLayout.addWidget(label, alignment=Qt.AlignCenter)

        listBox = listWidget()
        listBox.setFont(_font)
        listBox.addItems(items)            
        if multiSelection:
            listBox.setSelectionMode(
                QAbstractItemView.SelectionMode.ExtendedSelection)
        else:
            listBox.setSelectionMode(
                QAbstractItemView.SelectionMode.SingleSelection)
        listBox.setCurrentRow(0)
        for i in range(listBox.count()):
            item = listBox.item(i)
            item.setSelected(item.text() in preSelectedItems)
            
        self.listBox = listBox
        if not multiSelection:
            listBox.itemDoubleClicked.connect(self.ok_cb)
        topLayout.addWidget(listBox)

        if cancelText.lower().find('cancel') != -1:
            cancelButton = cancelPushButton(cancelText)
        else:
            cancelButton = QPushButton(cancelText)
        okButton = okPushButton(' Ok ')
        self.okButton = okButton

        bottomLayout.addStretch(1)
        bottomLayout.addWidget(cancelButton)
        bottomLayout.addSpacing(20)

        if additionalButtons:
            self._additionalButtons = []
            for button in additionalButtons:
                if isinstance(button, str):
                    _button, isCancelButton = getPushButton(button)
                    self._additionalButtons.append(_button)
                    bottomLayout.addWidget(_button)
                    # The button is passed explicitly: ok_cb never reads
                    # `sender()` (see `ok_cb`)
                    _button.clicked.connect(
                        partial(self.ok_cb, button=_button)
                    )
                else:
                    bottomLayout.addWidget(button)

        bottomLayout.addWidget(okButton)
        bottomLayout.setContentsMargins(0, 10, 0, 0)

        mainLayout.addLayout(topLayout)
        mainLayout.addLayout(bottomLayout)
        self.setLayout(mainLayout)

        # Connect events
        okButton.clicked.connect(self.ok_cb)
        cancelButton.clicked.connect(self.cancel_cb)

        if multiSelection:
            listBox.itemClicked.connect(self.onItemClicked)
            listBox.itemSelectionChanged.connect(self.onItemSelectionChanged)

        self.setStyleSheet(LISTWIDGET_STYLESHEET)
        self.areItemsSelected = [
            listBox.item(i).isSelected() for i in range(listBox.count())
        ]
        self.setFont(font)
    
    def keyPressEvent(self, event) -> None:
        mod = event.modifiers()
        isModifier = mod == Qt.ShiftModifier or mod == Qt.ControlModifier
        if isModifier and self.multiSelection:
            self.listBox.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        elif event.key() == Qt.Key_Escape:
            if not self.multiSelection:
                # Single choice: Escape cancels (as the Cancel button)
                # instead of emptying the choice. Not `reject()`: only
                # `closeEvent` exits the loop of `exec_`
                self.cancel_cb(None)
                return
            self.listBox.clearSelection()
            event.ignore()
            return
        super().keyPressEvent(event)
    
    def onItemSelectionChanged(self):
        if not self.listBox.selectedItems():
            self.areItemsSelected = [
                False for i in range(self.listBox.count())
            ]
    
    def onItemClicked(self, item):
        mod = QGuiApplication.keyboardModifiers()
        if mod == Qt.ShiftModifier or mod == Qt.ControlModifier:
            self.listBox.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
            return
        
        self.listBox.setSelectionMode(QAbstractItemView.SelectionMode.MultiSelection)
        itemIdx = self.listBox.row(item)
        wasSelected = self.areItemsSelected[itemIdx]
        if wasSelected:
            item.setSelected(False)
        
        self.areItemsSelected = [
            self.listBox.item(i).isSelected() 
            for i in range(self.listBox.count())
        ]
        # self.listBox.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        # else:
        #     selectedItems.append(item)
        
        # self.listBox.clearSelection()
        # for i in range(self.listBox.count()):
        #     item = self.listBox.item(i).setSelected(True)
        
        # print(self.listBox.selectedItems())
    
    def setSelectedItems(self, itemsTexts):
        for i in range(self.listBox.count()):
            item = self.listBox.item(i)
            if item.text() in itemsTexts:
                item.setSelected(True)
        self.listBox.update()

    def warnSelectionEmpty(self):
        msg = myMessageBox(wrapText=False, showCentered=False)
        if self.multiSelection:
            txt = html_utils.paragraph(
                'You need to <b>select at least one item!</b>.<br><br>'
                'Use <code>Ctrl+Click</code> to select multiple items<br>'
                'or <code>Shift+Click</code> to select a range of items'
            )
        else:
            # E.g., after Ctrl+Click on the selected item
            txt = html_utils.paragraph(
                'You need to <b>select an item!</b><br><br>'
                'Click an item of the list to select it.'
            )
        msg.warning(self, 'Selection cannot be empty!', txt)
    
    def ok_cb(self, checked=False, button=None):
        """Confirm the selection and close.

        `button` is the clicked button: None means the OK button (also for a
        double-click on an item and for direct calls by code or tests), else
        an additional button (connected with `partial`; buttons passed as
        widgets must be connected the same way to be reported). The clicked
        button is stored as `clickedButton`. Never `self.sender()` here:
        outside a slot of this dialog, PyQt returns its last proxy sender,
        possibly a deleted object, and touching it segfaults.

        `allowEmptySelection=False` refuses an empty selection only when
        confirming with OK: additional buttons (e.g. "Do not track") answer
        without needing a selection.
        """
        if button is None:
            button = self.okButton
        self.clickedButton = button
        selectedItems = self.listBox.selectedItems()
        selectedItemsText = [item.text() for item in selectedItems]
        if not self.allowSingleSelection and len(selectedItemsText) < 2:
            msg = myMessageBox(wrapText=False, showCentered=False)
            txt = html_utils.paragraph(
                'You need to <b>select two or more items</b>.<br><br>'
                'Use <code>Ctrl+Click</code> to select multiple items<br>, or<br>'
                '<code>Shift+Click</code> to select a range of items'
            )
            msg.warning(self, 'Select two or more items', txt)
            return

        isOkButton = button is self.okButton
        isEmpty = not selectedItemsText
        if isOkButton and isEmpty and not self.allowEmptySelection:
            self.warnSelectionEmpty()
            return

        self.cancel = False
        self.selectedItemsText = selectedItemsText
        
        self.sigSelectionConfirmed.emit(self.selectedItemsText)
        self.close()

    def cancel_cb(self, event):
        self.cancel = True
        self.selectedItemsText = None
        self.close()

    def exec_(self):
        self.show(block=True)

    def show(self, block=False):
        _window_stacking.set_window_flags_on_top(self, Qt.Window)
        super().show()

        horizontal_sb = self.listBox.horizontalScrollBar()
        while horizontal_sb.isVisible():
            self.resize(self.height(), self.width() + 10)

        if block:
            self.loop = QEventLoop()
            self.loop.exec_()

    def closeEvent(self, event):
        if hasattr(self, 'loop'):
            self.loop.exit()


class ExpandableListBox(QComboBox):
    def __init__(self, parent=None, centered=True) -> None:
        super().__init__(parent)

        self.setEditable(True)
        self.lineEdit().setReadOnly(True)

        infoTxt = html_utils.paragraph(
            'Select <b>Positions to save</b><br><br>'
            '<code>Ctrl+Click</code> <i>to select multiple items</i><br>'
            '<code>Shift+Click</code> <i>to select a range of items</i><br>',
            center=True
        )

        self.listW = QDialogListbox(
            'Select Positions to save', infoTxt,
            [], multiSelection=True, parent=self
        )

        self.listW.listBox.itemClicked.connect(self.listItemClicked)
        self.listW.sigSelectionConfirmed.connect(self.updateCombobox)

        self.centered = centered 

    def listItemClicked(self, item):
        if item.text().find('All') == -1:
            return
        
        for i in range(self.listW.listBox.count()):
            _item = self.listW.listBox.item(i)
            _item.setSelected(True)

    def clear(self) -> None:
        self.listW.listBox.clear()
        return super().clear()
    
    def setItems(self, items):
        self.clear()
        self.addItems(items)
    
    def addItems(self, items):
        super().addItems(items)
        self.listW.listBox.addItems(items)
        self.listW.listBox.setCurrentRow(self.currentIndex())
        self.listItemClicked(self.listW.listBox.currentItem())
        if self.centered:
            self.centerItems()
    
    def updateCombobox(self, selectedItemsText):
        isAllItem = [
            i for i, t in enumerate(selectedItemsText) if t.find('All') != -1
        ]
        if len(selectedItemsText) == 1:
            self.setCurrentText(selectedItemsText[0])
        elif isAllItem:
            idx = isAllItem[0]
            self.setCurrentText(selectedItemsText[idx])
        else:
            super().clear()
            super().addItems(['Custom selection'])
    
    def centerItems(self, idx=None):
        self.lineEdit().setAlignment(Qt.AlignCenter)
    
    def selectedItems(self):
        return self.listW.listBox.selectedItems()
    
    def selectedItemsText(self):
        return [item.text() for item in self.selectedItems()]
    
    def showPopup(self) -> None:
        self.listW.show()

class filePathControl(QFrame):
    sigValueChanged = Signal(str)
    
    def __init__(
            self, parent=None, browseFolder=False, 
            fileManagerTitle='Select file', 
            validExtensions=None, 
            startFolder='', 
            elide=False,
            add_browse_recent=False,
            add_open_in_file_manager=False
        ):
        super().__init__(parent)

        layout = QHBoxLayout()
        if elide:
            self.le = ElidingLineEdit()
        else:
            self.le = ValidLineEdit()
            
        self.browseButton = browseFileButton(
            openFolder=browseFolder, 
            title=fileManagerTitle, 
            ext=validExtensions, 
            start_dir=startFolder,
            get_start_dir_func=self.le.text
        )

        layout.addWidget(self.le)
        layout.addWidget(self.browseButton)

        if add_browse_recent and browseFolder:
            recentPathsButton = PushButton()
            recentPathsButton.setIcon(QIcon(':open_file.svg'))
            recentPathsButton.setToolTip(
                'Select one existing folder from recent paths.'
            )
            layout.addWidget(recentPathsButton)
            self.recentPathsButton = recentPathsButton
            self.recentPathsButton.clicked.connect(self.browseRecentPaths)

        if add_open_in_file_manager:
            openInFileManagerButton = showInFileManagerButton()
            openInFileManagerButton.setToolTip(
                'Open the current path in file manager...'
            )
            layout.addWidget(openInFileManagerButton)
            self.openInFileManagerButton = openInFileManagerButton
            self.openInFileManagerButton.clicked.connect(self.showInFileManager)

        self.setLayout(layout)

        self.le.editingFinished.connect(self.setTextTooltip)
        self.browseButton.sigPathSelected.connect(self.setText)
    
        self.setFrameStyle(QFrame.Shape.StyledPanel)
    
    def showInFileManager(self):
        path = self.path()
        if not path or not os.path.exists(path):
            print(f'WARNING: {path} is not a valid path')
            msg = myMessageBox(wrapText=False, showCentered=False)
            txt = html_utils.paragraph(
                f'{path} is not a valid path :(.'
            )
            msg.warning(self, 'Not a valid path', txt)
            return

        if not os.path.isdir(path):
            path = os.path.dirname(path)
        
        myutils.showInExplorer(path)      

    def browseRecentPaths(self):
        recent_paths, dates = myutils.get_recent_paths(self)
        if not recent_paths:
            msg = myMessageBox(wrapText=False, showCentered=False)
            txt = html_utils.paragraph(
                'There are no existing recent paths :(.<br><br>'
            )
            msg.warning(self, 'No existing recent paths', txt)
            return
        
        try:
            self.recentPathsDialog.cancel = True
            self.recentPathsDialog.close()
        except Exception as err:
            pass

        self.recentPathsDialog = apps.SearchableListboxDialog(
            recent_paths,
            title='Select recent paths',
            searchLineEditText='Search recent paths...',
            parent=self,
            multiSelection=False,
            dates=dates,
        )
        self.recentPathsDialog.sigOk.connect(
            self.setFromRecentPath
        )
        self.recentPathsDialog.hide()
        self.recentPathsDialog.show()
        self.recentPathsDialog.raise_()
        self.recentPathsDialog.activateWindow()
    
    def setFromRecentPath(self, recent_path: os.PathLike):
        self.setText(recent_path)

    def setText(self, text):
        self.le.setText(text)
        self.le.setToolTip(text)
        self.sigValueChanged.emit(self.le.text())

    def setTextTooltip(self):
        self.le.setToolTip(self.le.text())
        self.sigValueChanged.emit(self.le.text())
    
    def path(self):
        return self.le.text()
    
    def showEvent(self, a0: QShowEvent) -> None:
        self.le.setFixedHeight(self.browseButton.height())
        return super().showEvent(a0)

    def setInvalid(self, invalid: bool):
        if invalid:
            self.le.setInvalidStyleSheet()
        else:
            self.le.setValidStyleSheet()

class FolderPathControl(filePathControl):
    def __init__(self, **kwargs):
        super().__init__(
            browseFolder=True, 
            **kwargs
        )

class CsvFilePathControl(filePathControl):
    def __init__(self, **kwargs):
        super().__init__(
            browseFolder=False,
            fileManagerTitle='Select a CSV file',
            validExtensions={'CSV files': ['.csv', '.CSV']},
            **kwargs
        )

    # Custom-widget protocol used by the automatic model parameters GUI,
    # where getter/setter may be called with the widget as first argument.
    def setValue(self, *args):
        self.setText(str(args[-1]))

    def value(self, *args):
        return self.path()

    @staticmethod
    def cast_dtype(value) -> str:
        return str(value)

class QHWidgetSpacer(QWidget):
    def __init__(self, width=10, parent=None) -> None:
        super().__init__(parent)
        self.setFixedWidth(width)

class QVWidgetSpacer(QWidget):
    def __init__(self, height=10, parent=None) -> None:
        super().__init__(parent)
        self.setFixedHeight(height)

class QHLine(QFrame):
    def __init__(self, shadow='Sunken', parent=None, color=None):
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.HLine)
        self.setFrameShadow(getattr(QFrame, shadow))
        if color is not None:
            self.setColor(color)
    
    def setColor(self, color):
        qcolor = pg.mkColor(color)
        pal = self.palette()
        pal.setColor(QPalette.ColorRole.WindowText, qcolor)
        self.setPalette(pal)

class QVLine(QFrame):
    def __init__(self, shadow='Plain', parent=None, color=None):
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.VLine)
        self.setFrameShadow(getattr(QFrame.Shadow, shadow))
        if color is not None:
            self.setColor(color)
    
    def setColor(self, color):
        qcolor = pg.mkColor(color)
        pal = self.palette()
        pal.setColor(QPalette.ColorRole.WindowText, qcolor)
        self.setPalette(pal)

class VerticalResizeHline(QFrame):
    dragged = Signal(object)
    clicked = Signal(object)
    released = Signal(object)

    def __init__(self):
        super().__init__()
        self.setCursor(Qt.SplitVCursor)
        self.setFrameShape(QFrame.Shape.HLine)
        self.setFrameShadow(QFrame.Shadow.Sunken)
        self.installEventFilter(self)
        self.isMousePressed = False
        self._height = 4
        self.setMinimumHeight(self._height)
    
    def mousePressEvent(self, event) -> None:
        self.isMousePressed = True
        self.clicked.emit(event)
        return super().mousePressEvent(event)
    
    def mouseMoveEvent(self, event) -> None:
        self.dragged.emit(event)
        return super().mouseMoveEvent(event)
    
    def mouseReleaseEvent(self, event) -> None:
        self.isMousePressed = False
        self.released.emit(event)
        return super().mouseReleaseEvent(event)
    
    def eventFilter(self, object, event):
        if event.type() == QtScoped.QEventTypeAttribute('Enter'):
            self.setLineWidth(0)
            self.setMidLineWidth(self._height)
            pal = self.palette()
            pal.setColor(QPalette.ColorRole.WindowText, QColor(BASE_COLOR))
            self.setPalette(pal)
            # self.setStyleSheet('background-color: #4d4d4d') 
        elif event.type() == QtScoped.QEventTypeAttribute('Leave'):
            self.setMidLineWidth(0)
            self.setLineWidth(1)
        return False

class GroupBox(QGroupBox):
    def __init__(self, *args, keyPressCallback=None):
        super().__init__(*args)
        self.keyPressCallback = keyPressCallback
        self.setFocusPolicy(Qt.NoFocus)
    
    def keyPressEvent(self, event) -> None:
        event.ignore()
        if self.keyPressCallback is None:
            return

        self.keyPressCallback()

class CheckBox(QCheckBox):
    sigToggled = Signal(bool, object)

    def __init__(self, *args, keyPressCallback=None,
                 # rightclick_menu_func=None
                 ):
        super().__init__(*args)
        self.keyPressCallback = keyPressCallback
        self.setFocusPolicy(Qt.NoFocus)
        self.toggled.connect(self.onToggled)
        self._exclusiveCheckboxes: list[QCheckBox] = []
        self._linkedCheckboxes: dict[str, QCheckBox] = {}
        self.exclusiveCheckboxesStates: dict[str, bool] = {}
        # if rightclick_menu_func is not None:
        #     self.rightclick_menu = rightclick_menu_func(self)
    
    def keyPressEvent(self, event) -> None:
        event.ignore()
        if self.keyPressCallback is None:
            return

        self.keyPressCallback()
    
    def setExclusiveOnCheckCheckbox(self, checkbox: QCheckBox):
        # Keep a list of checkboxes that needs to be unchecked when the `self`
        # checkbox is checked --> see `onToggled` method
        self._exclusiveCheckboxes.append(checkbox)
    
    def onToggled(self, checked: bool):
        for checkbox in self._exclusiveCheckboxes:
            name = checkbox.text()
            self.exclusiveCheckboxesStates[name] = checkbox.isChecked()

            if not checked:
                continue
            
            checkbox.setChecked(False)
        
        for checkbox in self._linkedCheckboxes.values():
            checkbox.setChecked(checked)
        
        self.sigToggled.emit(checked, self)
    
    def setCheckedNoSignal(self, checked: bool):
        self.blockSignals(True)
        self.setChecked(checked)
        self.blockSignals(False)

    def setCheckedAlwaysEmit(self, checked: bool):
        """Set the checked state and emit `sigToggled` even if the state
        does not change.

        `setChecked` emits `toggled` (and hence `sigToggled`) only when the
        state actually changes. Use this method when the slots connected to
        `sigToggled` must run regardless (e.g., to refresh what they display).
        Linked checkboxes are treated the same way.
        """
        if self.isChecked() != checked:
            self.setChecked(checked)
            return

        for checkbox in self._linkedCheckboxes.values():
            if checkbox.isChecked() != checked:
                checkbox.setChecked(checked)
            elif isinstance(checkbox, CheckBox):
                checkbox.sigToggled.emit(checked, checkbox)

        self.sigToggled.emit(checked, self)

    def isLinkedTo(self, checkbox: QCheckBox):
        return self._linkedCheckboxes.get(checkbox.text()) is checkbox

    def setLinkedCheckbox(self, checkbox: QCheckBox, linked: bool):
        if linked:
            self._linkedCheckboxes[checkbox.text()] = checkbox
        else:
            self._linkedCheckboxes.pop(checkbox.text(), None)
            

class ScrollArea(QScrollArea):
    sigLeaveEvent = Signal()

    def __init__(
            self, parent=None, resizeVerticalOnShow=False, 
            dropArrowKeyEvents=False
        ) -> None:
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFrameStyle(QFrame.Shape.NoFrame)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.containerWidget = None
        self.resizeVerticalOnShow = resizeVerticalOnShow
        self.isOnlyVertical = False
        self.dropArrowKeyEvents = dropArrowKeyEvents
    
    def setVerticalLayout(self, layout, widget=None):
        if widget is None:
            self.containerWidget = QWidget()
        else:
            self.containerWidget = widget
        self.containerWidget.setLayout(layout)
        self.containerWidget.setSizePolicy(
            QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred
        )
        self.setWidget(self.containerWidget)
        self.containerWidget.installEventFilter(self)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.isOnlyVertical = True
    
    def setWidget(self, widget):
        self.containerWidget = widget
        super().setWidget(widget)
    
    def _resizeHorizontal(self):
        self.setMinimumWidth(
            self.containerWidget.minimumSizeHint().width()
            + self.verticalScrollBar().width()
        )
    
    def minimumWidthNoScrollbar(self) -> int:
        width = ( 
            self.containerWidget.minimumSizeHint().width()
            + self.verticalScrollBar().width()
        )
        return width
    
    def minimumHeightNoScrollbar(self) -> int:
        height = (
            self.containerWidget.minimumSizeHint().height()
            + self.horizontalScrollBar().height()
        )
        return height
    
    def _resizeVertical(self):
        height = (
            self.containerWidget.minimumSizeHint().height()
            + self.horizontalScrollBar().height()
        )
        self.containerWidget.setSizePolicy(
            QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred
        )
        self.setFixedHeight(height)

    def eventFilter(self, object, event: QEvent):
        if event.type() == QtScoped.QEventTypeAttribute('Leave'):
            self.sigLeaveEvent.emit()

        if object != self.containerWidget:
            return False
        
        isResize = event.type() == QtScoped.QEventTypeAttribute('Resize')
        isShow = event.type() == QtScoped.QEventTypeAttribute('Show')
        if isResize and self.isOnlyVertical:
            self._resizeHorizontal()
        elif isShow and self.resizeVerticalOnShow:
            self._resizeVertical()
        return False

class QClickableLabel(QLabel):
    clicked = Signal(object)

    def __init__(self, parent=None):
        self._parent = parent
        super().__init__(parent)
        self._checkableItem = None
    
    def setCheckableItem(self, widget):
        self._checkableItem = widget

    def mousePressEvent(self, event):
        self.clicked.emit(self)
        if self._checkableItem is not None:
            status = not self._checkableItem.isChecked()
            self._checkableItem.setChecked(status)

    def setChecked(self, checked):
        self._checkableItem.setChecked(checked)

class QCenteredComboBox(QComboBox):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)

        self.setEditable(True)
        self.lineEdit().setReadOnly(True)
        self.lineEdit().setAlignment(Qt.AlignCenter)
        self.lineEdit().installEventFilter(self)

        self.currentIndexChanged.connect(self.centerItems)

        self._isPopupVisibile = False
    
    def centerItems(self, idx):
        for i in range(self.count()):
            self.setItemData(i, Qt.AlignCenter, Qt.TextAlignmentRole)
    
    def eventFilter(self, lineEdit, event):
        # Reimplement show popup on click
        if event.type() == QtScoped.QEventTypeAttribute('MouseButtonPress') and self.isEnabled():
            if self._isPopupVisibile:
                self.hidePopup()
                self._isPopupVisibile = False
            else:
                self.showPopup()
                self._isPopupVisibile = True
            return True
        return False

class AlphaNumericComboBox(QCenteredComboBox):
    def __init__(self, parent=None) -> None:
        super().__init__(parent=parent)
    
    def addItems(self, items):
        self._dtype = type(items[0])
        super().addItems([str(item) for item in items])
    
    def setCurrentValue(self, value):
        super().setCurrentText(str(value))
    
    def currentValue(self):
        return self._dtype(super().currentText())

class statusBarPermanentLabel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)

        self.rightLabel = QLabel('')
        self.leftLabel = QLabel('')

        layout = QHBoxLayout()
        layout.addWidget(self.leftLabel)
        layout.addStretch(10)
        layout.addWidget(self.rightLabel)

        self.setLayout(layout)

class _RichTextItemEventFilter(QObject):
    def __init__(self, item):
        super().__init__()
        self.item = item

    def eventFilter(self, obj, event):
        listWidget = self.item._listWidget

        if listWidget is None:
            return super().eventFilter(obj, event)

        if event.type() == QEvent.MouseMove:
            pos = (
                event.position().toPoint()
                if hasattr(event, 'position')
                else event.pos()
            )            
            hoveredItem = listWidget.itemAt(pos)
            self.item.setHovered(hoveredItem is self.item)

        elif event.type() == QEvent.Leave:
            self.item.setHovered(False)

        return super().eventFilter(obj, event)


class RichTextListWidgetItem(QListWidgetItem):
    def __init__(self, text='', parent=None):
        super().__init__(parent)

        self._plainText = ''
        self._listWidget = None
        self._hovered = False

        self.label = QLabel()
        self.label.setTextFormat(Qt.RichText)
        self.label.setAlignment(Qt.AlignVCenter | Qt.AlignLeft)
        self.label.setAttribute(
            Qt.WA_TransparentForMouseEvents
        )

        self._eventFilter = _RichTextItemEventFilter(self)

        self.setText(text)

    def setText(self, text):
        """Set rich text while keeping the plain text separately."""
        doc = QTextDocument()
        doc.setHtml(text)

        self._plainText = doc.toPlainText()

        # Do NOT let QListWidgetItem paint its own text.
        super().setText('')

        # Rich representation is painted by the QLabel.
        self.label.setText(text)

    def text(self):
        return self._plainText

    def setListWidget(self, listWidget):
        self._listWidget = listWidget

        listWidget.viewport().installEventFilter(
            self._eventFilter
        )

        self._updateLabelStyle()

    def setHovered(self, hovered):
        if self._hovered == hovered:
            return

        self._hovered = hovered
        self._updateLabelStyle()

    def _updateLabelStyle(self):
        if self._listWidget is None:
            return

        if self._hovered or self.isSelected():
            color = 'black'
        else:
            color = self._listWidget.palette().color(
                self._listWidget.foregroundRole()
            ).name()

        self.label.setStyleSheet(
            f'background: transparent; color: {color};'
        )

class listWidget(QListWidget):
    def __init__(
            self, 
            *args, 
            isMultipleSelection=False, 
            minimizeHeight=False, 
            **kwargs
        ):
        super().__init__(*args, **kwargs)
        self.itemHeight = None
        self.setStyleSheet(LISTWIDGET_STYLESHEET)
        self.setFont(font)
        if isMultipleSelection:
            self.setSelectionMode(
                QAbstractItemView.SelectionMode.ExtendedSelection
            )
        
        self.minimizeHeight = minimizeHeight
    
    def addRichTextItem(self, text: str):
        item = RichTextListWidgetItem(text)

        self.addItem(item)
        self.setItemWidget(item, item.label)

        item.setListWidget(self)

        return item

    def setSelectedAll(self, selected):
        for i in range(self.count()):
            self.item(i).setSelected(selected)
    
    def setSelectedItems(self, itemsText):
        for i in range(self.count()):
            item = self.item(i)
            item.setSelected(item.text() in itemsText)
    
    def addItems(self, labels) -> None:
        super().addItems(labels)        
        if self.itemHeight is not None:
            self.setItemHeight()
        
        if self.minimizeHeight:
            itemHeight = self.sizeHintForRow(0)
            self.setMaximumHeight(itemHeight * self.count() + itemHeight*2)
    
    def addItem(self, text):
        super().addItem(text)
        if self.itemHeight is None:
            return
        self.setItemHeight()
    
    def setItemHeight(self, height=40):
        self.itemHeight = height
        for i in range(self.count()):
            item = self.item(i)
            item.setSizeHint(QSize(0, height))
    
    def selectedItemsText(self):
        return [item.text() for item in self.selectedItems()]

class OrderableListWidget(QWidget):
    sigEnterEvent = Signal(object)
    
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._labels = []
    
    def setParentItem(self, item):
        self._item = item
    
    def setLabelsColor(self, selected):
        if selected:
            stylesheet = 'color : black'
        else:
            stylesheet = ''
            
        for label in self._labels:
            label.setStyleSheet(stylesheet)
    
    def enterEvent(self, event):
        super().enterEvent(event)
        self.setLabelsColor(True)
        self.sigEnterEvent.emit(self._item)
    
    # def leaveEvent(self, event):
    #     super().leaveEvent(event)
    #     self.setLabelsColor(self._item.isSelected())
    #     printl('leave', self._item.isSelected())
    
    def addLabel(self, label):
        self._labels.append(label)

class OrderableList(listWidget):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.setMouseTracking(True)
        self.itemEntered.connect(self.onItemEntered)
    
    def onItemEntered(self, enteredItem):
        enteredRow = self.row(enteredItem)
        for i in range(self.count()):
            item = self.item(i)
            item._container.setLabelsColor(i == enteredRow or item.isSelected())
    
    def leaveEvent(self, event):
        super().leaveEvent(event)
        for i in range(self.count()):
            item = self.item(i)
            item._container.setLabelsColor(item.isSelected())
    
    def addItems(self, items):
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        nr_items = len(items)
        nn = [str(n) for n in range(1, nr_items+1)]
        for i, item in enumerate(items):
            itemW = QListWidgetItem()
            itemContainer = OrderableListWidget()
            itemContainer.setParentItem(itemW)
            itemText = QLabel(item)
            tableNrLabel = QLabel('| Table nr.')
            itemContainer.addLabel(tableNrLabel)
            itemContainer.addLabel(itemText)
            itemLayout = QHBoxLayout()
            itemNumberWidget = QComboBox()
            itemNumberWidget.addItems(nn)
            itemLayout.addWidget(itemText)
            itemLayout.addWidget(tableNrLabel)
            itemLayout.addWidget(itemNumberWidget)
            itemContainer.setLayout(itemLayout)
            itemLayout.setSizeConstraint(QLayout.SizeConstraint.SetFixedSize)
            itemW.setSizeHint(itemContainer.sizeHint())
            self.addItem(itemW)
            self.setItemWidget(itemW, itemContainer)
            itemW._text = item
            itemW._nrWidget = itemNumberWidget
            itemW._container = itemContainer
            itemNumberWidget.setDisabled(True)
            itemNumberWidget.textActivated.connect(self.onTextActivated)
            itemNumberWidget._currentNr = 1
            itemNumberWidget.row = i
            itemContainer.sigEnterEvent.connect(self.onItemEntered)
        
        self.itemSelectionChanged.connect(self.onItemSelectionChanged)
        
    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key_Escape:
            self.clearSelection()
            event.ignore()
            return
        super().keyPressEvent(event)
    
    def updateNr(self):
        for i in range(self.count()):
            item = self.item(i)
            item._currentNr = int(item._nrWidget.currentText())
    
    def onItemSelectionChanged(self):
        for i in range(self.count()):
            item = self.item(i)
            item._container.setLabelsColor(item.isSelected())
            item._nrWidget.setDisabled(not item.isSelected())
            if item._nrWidget.currentText() != '1':
                item._nrWidget.setCurrentText('1')
                item._currentNr = 1
        
        for i, item in enumerate(self.selectedItems()):
            item._nrWidget.setCurrentText(f'{i+1}')
            item._currentNr = i+1
        
    def onTextActivated(self, text):
        changedNr = self.sender()._currentNr
        for item in self.selectedItems():
            row = self.row(item)
            if self.sender().row == row:
                changedNr = item._currentNr
                continue
        
        for item in self.selectedItems():
            row = self.row(item)
            if self.sender().row == row:
                continue
            nr = int(item._nrWidget.currentText())
            if nr == int(text):
                item._nrWidget.setCurrentText(str(changedNr))
                break
        
        self.updateNr()
            

class TreeWidget(QTreeWidget):
    def __init__(self, *args, multiSelection=False):
        super().__init__(*args)    
        self.setStyleSheet(TREEWIDGET_STYLESHEET)
        self.setFont(font)
        if multiSelection:
            self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
            self.itemClicked.connect(self.selectAllChildren)
        
        self.isCtrlDown = False
        self.isShiftDown = False
    
    def keyPressEvent(self, ev):
        if ev.key() == Qt.Key_Escape:
            self.clearSelection()
        elif ev.key() == Qt.Key_Control:
            self.isCtrlDown = True
        elif ev.key() == Qt.Key_Shift:
            self.isShiftDown = True

    def keyReleaseEvent(self, ev):
        if ev.key() == Qt.Key_Control:
            self.isCtrlDown = False
        elif ev.key() == Qt.Key_Shift:
            self.isShiftDown = False
    
    def onFocusChanged(self):
        self.isCtrlDown = False
        self.isShiftDown = False
    
    def selectAllChildren(self, item_or_label):
        label = None
        if isinstance(item_or_label, QLabel):
            label = item_or_label
        else:
            item = item_or_label
            if item.childCount() == 0:
                return

        if label is not None:
            if not self.isCtrlDown and not self.isShiftDown:
                self.clearSelection()
            label.item.setSelected(True)
            if self.isShiftDown:
                selectionStarted = False
                it = QTreeWidgetItemIterator(self)
                while it:
                    item = it.value()
                    if item is None:
                        break
                    if item.isSelected():
                        selectionStarted = not selectionStarted
                    if selectionStarted:
                        item.setSelected(True)
                    it += 1

        for item in self.selectedItems():
            if item.parent() is None:
                for i in range(item.childCount()):
                    item.child(i).setSelected(True)

class CancelOkButtonsLayout(QHBoxLayout):
    def __init__(self, *args, additionalButtons=None):
        super().__init__(*args)

        self.cancelButton = cancelPushButton('Cancel')
        self.okButton = okPushButton(' Ok ')

        self.addStretch(1)
        self.addWidget(self.cancelButton)
        self.addSpacing(20)
        
        if additionalButtons is not None:
            for button in additionalButtons:
                self.addWidget(button)
        
        self.addWidget(self.okButton)

class TreeWidgetItem(QTreeWidgetItem):
    def __init__(self, *args, columnColors=None):
        super().__init__(*args)

        if columnColors is not None:
            for c, color in enumerate(columnColors):
                if color is None:
                    continue
                self.setBackground(c, QBrush(color))
    
class FilterObject(QObject):
    sigFilteredEvent = Signal(object, object)

    def __init__(self) -> None:
        super().__init__()
    
    def eventFilter(self, object, event):
        self.sigFilteredEvent.emit(object, event)
        return super().eventFilter(object, event)

class readOnlyQList(QTextEdit):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setReadOnly(True)
        self.items = []

    def addItems(self, items):
        self.items.extend(items)
        items = [str(item) for item in self.items]
        columnList = html_utils.paragraph('<br>'.join(items))
        self.setText(columnList)
        
    def clear(self):
        self.items = []
        self.setText('')

class pgScatterSymbolsCombobox(QComboBox):
    def __init__(self, parent=None):
        super().__init__(parent)

        symbols = [
            "'o' circle (default)",
            "'s' square",
            "'t' triangle",
            "'d' diamond",
            "'+' plus",
            "'t1' triangle pointing upwards",
            "'t2' triangle pointing right side",
            "'t3' triangle pointing left side",
            "'p' pentagon",
            "'h' hexagon",
            "'star'",
            "'x' cross",
            "'arrow_up'",
            "'arrow_right'",
            "'arrow_down'",
            "'arrow_left'",
            "'crosshair'"
        ]
        self.addItems(symbols)

class VisPyMarkersSymbolsCombobox(QComboBox):
    def __init__(self, parent=None):
        super().__init__(parent)

        symbols = get_args(plot.VisPyMarkerSymbols)
        self.addItems(symbols)

class alphaNumericLineEdit(QLineEdit):
    sigInvalidCharacterPressed = Signal(str)
    sigInvalidCharactersEntered = Signal(object)
    
    def __init__(self, parent=None, additionalChars='', onlyWarn=False, 
                 formatter: callable = None, ignore_file_ext=False):
        super().__init__(parent)
        self.validPattern = fr'^[a-zA-Z0-9{additionalChars}_\-]+$'
        self.invalidPattern = fr'[^a-zA-Z0-9{additionalChars}_\-]'
        # Typed spaces become underscores only when spaces are not allowed
        self._replaceTypedSpace = (
            re.search(self.invalidPattern, ' ') is not None
        )
        self.formatter = formatter
        self.ignore_file_ext = ignore_file_ext

        if not onlyWarn:
            regExp = QRegularExpression(self.validPattern)
            self.setValidator(QRegularExpressionValidator(regExp))
        else:
            self.textChanged.connect(self.emitInvalidCharactersEntered)

    def emitInvalidCharactersEntered(self, text):
        invalidCharacters = self.invalidCharacters()
        if not invalidCharacters:
            return
        
        self.sigInvalidCharactersEntered.emit(set(invalidCharacters))
    
    def invalidCharacters(self):
        text = self.text()
        if self.formatter is not None:
            text = self.formatter(text)
        ext = self.ignore_file_ext
        if isinstance(ext, str) and ext and text.endswith(ext):
            text = text[:-len(ext)]
        return re.findall(fr'{self.invalidPattern}', text)
    
    def keyPressEvent(self, event: QKeyEvent):
        text = event.text()

        if not text:
            return super().keyPressEvent(event)

        if event.modifiers() & (
            Qt.KeyboardModifier.ControlModifier
            | Qt.KeyboardModifier.AltModifier
            | Qt.KeyboardModifier.MetaModifier
        ):
            return super().keyPressEvent(event)

        if not text.isprintable():
            return super().keyPressEvent(event)

        if text == ' ' and self._replaceTypedSpace:
            # replace the invalid space with an underscore before QLineEdit
            # processes it (spaces allowed by `additionalChars` are kept)
            event = QKeyEvent(
                event.type(),
                Qt.Key.Key_Underscore,
                event.modifiers(),
                '_',
            )

        super().keyPressEvent(event)

        if event.text() in self.text():
            return

        self.sigInvalidCharacterPressed.emit(event.text())

class NumericCommaLineEdit(QLineEdit):
    def __init__(self, parent=None):
        super().__init__(parent)

        self.validPattern = r'^[0-9,\.]+$'
        regExp = QRegularExpression(self.validPattern)
        self.setValidator(QRegularExpressionValidator(regExp))
    
    def values(self):
        try:
            vals = [float(c) for c in self.text().split(',')]
        except Exception as e:
            vals = []
        return vals

class KeptObjectIDsList(list):
    def __init__(self, lineEdit, confirmSelectionAction, *args):
        self.lineEdit = lineEdit
        self.lineEdit.setText('')
        self.confirmSelectionAction = confirmSelectionAction
        confirmSelectionAction.setDisabled(True)
        super().__init__(*args)
    
    def setText(self):
        text  = myutils.format_IDs(self)
        
        self.lineEdit.setText(text)
    
    def append(self, element, editText=True):
        super().append(element)
        if editText:
            self.setText()
        # `setText` triggers the slots connected to the line edit (e.g.,
        # `guiWin.updateKeepIDs`) that can remove the element again
        self.confirmSelectionAction.setEnabled(len(self) > 0)

    def remove(self, element, editText=True):
        super().remove(element)
        if editText:
            self.setText()
        self.confirmSelectionAction.setEnabled(len(self) > 0)

class ScatterPlotItem(pg.ScatterPlotItem):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.updateBrushAndPen(**kwargs)
        
    def updateBrushAndPen(self, **kwargs):
        brush = kwargs.get('brush')
        if brush is not None:
            self._itemBrush = brush
        pen = kwargs.get('pen')
        if pen is not None:
            self._itemPen = pen
    
    def setData(self, *args, **kwargs):
        super().setData(*args, **kwargs)
        self.updateBrushAndPen(**kwargs)        
    
    def itemBrush(self):
        return self._itemBrush
    
    def itemPen(self):
        return self._itemPen
    
    def removePoint(self, index):
        newData = np.delete(self.data, index)
        # Update the index of current points
        for i in range(index, len(newData)):
            spotItem = newData[i]['item']
            spotItem._index = i
            newData[i]['item'] = spotItem
        
        self.data = newData
        self.prepareGeometryChange()
        self.informViewBoundsChanged()
        self.bounds = [None, None]
        self.invalidate()
        self.updateSpots(newData)
        self.sigPlotChanged.emit(self)
    
    def coordsToNumpy(self, includeData=False, rounded=True, decimals=None):
        points = self.points()
        nrows = len(points)
        coords_arr = np.zeros((nrows, 2))
        data_arr = None
        for p, point in enumerate(points):
            pos = point.pos()
            x, y = pos.x(), pos.y()
            if includeData:
                data = point.data()
                if data_arr is None:
                    try:
                        ncols = len(data)
                    except Exception as e:
                        data = [data]
                        ncols = 1
                    data_arr = np.zeros((nrows, ncols))
                for j, data_j in enumerate(data):
                    data_arr[p, j] = data_j
            
            coords_arr[p, 0] = y
            coords_arr[p, 1] = x
        if not includeData:
            out_arr = coords_arr
        elif data_arr is not None:
            out_arr = np.column_stack((data_arr, coords_arr))
        else:
            out_arr = coords_arr
        cast_to_int = decimals is None
        decimals = decimals if decimals is not None else 0
        if rounded:
            out_arr = np.round(out_arr, decimals)
        if cast_to_int:
            out_arr = out_arr.astype(int)
        return out_arr

class myLabelItem(pg.LabelItem):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._prevText = ''

    def setText(self, text, **args):
        self.text = text
        opts = self.opts
        for k in args:
            opts[k] = args[k]
        
        if 'size' in self.opts:
            size = self.opts['size']
            if size == '0pt' or size == '0px':
                self.opts['size'] = '1pt'
                super().setText('', size='1pt')
                return

        optlist = []

        color = self.opts['color']
        if color is None:
            color = pg.getConfigOption('foreground')
        color = pg.functions.mkColor(color)
        optlist.append('color: ' + color.name(QColor.NameFormat.HexArgb))
        if 'size' in opts:
            size = opts['size']
            if not isinstance(size, str):
                size = f'{size}px'
            optlist.append('font-size: ' + size)
        if 'bold' in opts and opts['bold'] in [True, False]:
            optlist.append('font-weight: ' + {True:'bold', False:'normal'}[opts['bold']])
        if 'italic' in opts and opts['italic'] in [True, False]:
            optlist.append('font-style: ' + {True:'italic', False:'normal'}[opts['italic']])
        full = "<span style='%s'>%s</span>" % ('; '.join(optlist), text)
        #print full
        self.item.setHtml(full)
        self.updateMin()
        self.resizeEvent(None)
        self.updateGeometry()
    
    def tempClearText(self):
        if self.text:
            self._prevText = self.text
            self.setText('')
    
    def restoreText(self):
        if self._prevText:
            self.setText(self._prevText)


class myMessageBox(_base_widgets.QBaseDialog):
    def __init__(
            self, parent=None, showCentered=True, wrapText=True,
            scrollableText=False, enlargeWidthFactor=0,
            resizeButtons=True, allowClose=True
        ):
        super().__init__(parent)

        self.wrapText = wrapText
        self.enlargeWidthFactor = enlargeWidthFactor
        self.resizeButtons = resizeButtons

        self.cancel = True
        self.cancelButton = None
        self.okButton = None
        self.clickedButton = None
        self.alreadyShown = False
        self.allowClose = allowClose

        self.showCentered = showCentered

        self.scrollableText = scrollableText

        self._layout = QGridLayout()
        self.commandsLayout = None
        self._layout.setHorizontalSpacing(20)
        self.buttonsLayout = QHBoxLayout()
        self.buttonsLayout.setSpacing(2)
        self.buttons = []
        self.widgets = []
        self.layouts = []
        self.labels = []
        self.labelsWidgets = []
        self._pixmapLabels = []
        self.detailsTextWidget = None
        self.showInFileManagButton = None
        self.visibleDetails = False
        self.doNotShowAgainCheckbox = None

        self.currentRow = 0
        self.textWidget = None
        self._w = None

        self.textLayout = QVBoxLayout()
        
        self._layout.setColumnStretch(1, 1)
        self.setLayout(self._layout)
        
        self.setFont(font)

    def mousePressEvent(self, event):
        for label in self.labels:
            label.setTextInteractionFlags(
                Qt.TextBrowserInteraction | Qt.TextSelectableByKeyboard
            )

    def setIcon(self, iconName='SP_MessageBoxInformation'):
        label = QLabel(self)

        standardIcon = getattr(QStyle, iconName)
        icon = self.style().standardIcon(standardIcon)
        pixmap = icon.pixmap(60, 60)
        label.setPixmap(pixmap)

        self._layout.addWidget(label, 0, 0, alignment=Qt.AlignTop)

    def addImage(self, image_path):
        pixmap = QPixmap(image_path)
        label = QLabel()
        label.setPixmap(pixmap)
        self._layout.addWidget(label, self.currentRow, 1)
        self.currentRow += 1
    
    def addShowInFileManagerButton(self, path, txt=None):
        if txt is None:
            txt = 'Reveal in Finder...' if is_mac else 'Show in Explorer...'
        self.showInFileManagButton = showInFileManagerButton(txt)
        self.buttonsLayout.addWidget(self.showInFileManagButton)
        func = partial(myutils.showInExplorer, path)
        self.showInFileManagButton.clicked.connect(func)
    
    def addBrowseUrlButton(self, url, button_text=''):
        self.openUrlButton = OpenUrlButton(url, button_text)
        self.buttonsLayout.addWidget(self.openUrlButton)

    def addCancelButton(self, button=None, connect=False):
        if button is None:
            self.cancelButton = cancelPushButton('Cancel')
        else:
            self.cancelButton = button
            self.cancelButton.setIcon(QIcon(':cancelButton.svg'))

        # NOTE: final position of the cancel button is set in
        # `_arrangeButtonsLayout` when the dialog is shown
        self.buttonsLayout.insertWidget(0, self.cancelButton)
        if connect:
            self.cancelButton.clicked.connect(self.buttonCallBack)

    def splitLatexBlocks(self, text):
        texts = re.split(r"(<latex.*?>.+?)</latex>", text)
        return texts        
    
    def splitCopiableBlocks(self, texts: Sequence[str] | str):
        if isinstance(texts, str):
            texts = (texts,)
        
        texts_out = []
        for text in texts:
            texts_out.extend(re.split(r"(<copiable>.+?)</copiable>", text))
        return texts_out  

    def addText(self, text):
        texts = self.splitLatexBlocks(text)
        texts = self.splitCopiableBlocks(texts)
        
        labelsWidget = LabelsWidget(texts, wrapText=self.wrapText)
        self.labelsWidgets.append(labelsWidget)
        self.labels.extend(labelsWidget.labels)
        if self.scrollableText:
            textWidget = QScrollArea()
            textWidget.setFrameStyle(QFrame.Shape.NoFrame)
            textWidget.setWidget(labelsWidget)
        else:
            textWidget = labelsWidget

        self.textLayout.addWidget(textWidget)
        
        if self.textWidget is None:
            self.textWidget = QWidget()
            self.textWidget.setLayout(self.textLayout)
            self._layout.addWidget(self.textWidget, self.currentRow, 1)
            self.textRow = self.currentRow
            self.currentRow += 1
            
        return labelsWidget
    
    def addCopiableCommand(self, command):
        copiableCommandWidget = CopiableCommandWidget(command)
        screenWidth = self.screen().size().width()
        maxWidth = int(0.75*screenWidth)
        sizeHint = copiableCommandWidget.sizeHint()
        width = sizeHint.width()
        if width > maxWidth:
            copiableCommandWidget = addWidgetToScrollArea(
                copiableCommandWidget, 
                resizeMinHeightNoVerticalScrollbar=True
            )
        self._layout.addWidget(copiableCommandWidget, self.currentRow, 1)
        self.currentRow += 1
    
    def copyToClipboard(self):
        cb = QApplication.clipboard()
        cb.clear(mode=cb.Clipboard)
        plain_text = html.unescape(self.sender()._command).replace("\xa0", " ")
        cb.setText(plain_text, mode=cb.Clipboard)
        print('Command copied!')

    def addButton(self, buttonText):
        if not isinstance(buttonText, str):
            # Passing button directly
            button = buttonText
            self.buttonsLayout.addWidget(button)
            button.clicked.connect(self.buttonCallBack)
            self.buttons.append(button)
            return button
        
        button, isCancelButton = getPushButton(buttonText, qparent=self)
        if not isCancelButton:
            self.buttonsLayout.addWidget(button)

        button.clicked.connect(self.buttonCallBack)
        self.buttons.append(button)
        return button

    def addDoNotShowAgainCheckbox(self, text='Do not show again'):
        self.doNotShowAgainCheckbox = QCheckBox(text)

    def addWidget(self, widget):
        self._layout.addWidget(widget, self.currentRow, 1)
        self.widgets.append(widget)
        self.currentRow += 1

    def addLayout(self, layout):
        self._layout.addLayout(layout, self.currentRow, 1)
        self.layouts.append(layout)
        self.currentRow += 1

    def setWidth(self, w):
        self._w = w

    def show(self, block=False):
        self.endOfScrollableRow = self.currentRow
        
        _window_stacking.set_window_flags_on_top(self, Qt.Window)
        # spacer
        spacer = QSpacerItem(10, 10)
        self._layout.addItem(spacer, self.currentRow, 1)
        self._layout.setRowStretch(self.currentRow, 0)

        # buttons
        self.currentRow += 1

        self._arrangeButtonsLayout()

        # Do not show again checkbox
        if self.doNotShowAgainCheckbox is not None:
            self._layout.addWidget(
                self.doNotShowAgainCheckbox, self.currentRow, 1, 1, 2
            )
            self.currentRow += 1
        
        # spacer
        self._layout.addItem(QSpacerItem(10, 10), self.currentRow, 1)
        self.currentRow += 1
        
        # buttons
        self._layout.addLayout(
            self.buttonsLayout, self.currentRow, 0, 1, 2,
            alignment=Qt.AlignRight
        )

        # Details
        if self.detailsTextWidget is not None:
            # spacer
            self.currentRow += 1
            self._layout.addItem(QSpacerItem(20, 20), self.currentRow, 1)
            
            # detailsTextWidget
            self.currentRow += 1
            self._layout.addWidget(
                self.detailsTextWidget, self.currentRow, 0, 1, 2
            )

        # spacer
        self.currentRow += 1
        spacer = QSpacerItem(10, 10)
        self._layout.addItem(spacer, self.currentRow, 1)
        self._layout.setRowStretch(self.currentRow, 0)
        
        screenHeight = self.screen().size().height()
        dialogHeight = self.sizeHint().height()
        dialogWidth = self.sizeHint().width()
        screenWidth = self.screen().size().width()
        
        # Check if scrollbar is needed
        if dialogHeight > screenHeight and self.textWidget is not None:
            textScrollArea = ScrollArea()
            textScrollArea.setWidget(self.textWidget)
            scrollAreaWidthNoSB = textScrollArea.minimumWidthNoScrollbar()
            scrollAreaWidth = textScrollArea.sizeHint().width()
            desiredDeltaWidth = scrollAreaWidthNoSB - scrollAreaWidth
            if desiredDeltaWidth > 0:
                desiredWidth = dialogWidth + desiredDeltaWidth
                if desiredWidth < screenWidth:
                    self._w = desiredWidth
                    
            self._layout.removeWidget(self.textWidget)
            self._layout.addWidget(textScrollArea, self.textRow, 1)
            
        super().show()
        QTimer.singleShot(5, self._resize)
        
        self.alreadyShown = True

        if block:
            self._block()

    def _arrangeButtonsLayout(self):
        """Arrange buttons as: stretch, cancel button (if any), 20 px
        spacing, show details button (if any), and then all the other
        buttons in the order they were added.

        The stretch on the left also prevents the show details button from
        expanding (its internal layout has a stretch that makes it
        horizontally expanding).
        """
        detailsButton = None
        if self.detailsTextWidget is not None:
            detailsButton = self.detailsButton

        otherItems = []
        while self.buttonsLayout.count() > 0:
            item = self.buttonsLayout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                if widget is self.cancelButton or widget is detailsButton:
                    continue
                otherItems.append(widget)
            elif item.layout() is not None:
                otherItems.append(item.layout())
            # Spacers and stretches are dropped and re-added below

        self.buttonsLayout.addStretch(1)

        if self.cancelButton is not None:
            self.buttonsLayout.addWidget(self.cancelButton)
            if detailsButton is not None or otherItems:
                self.buttonsLayout.addSpacing(20)

        if detailsButton is not None:
            self.buttonsLayout.addWidget(detailsButton)

        for item in otherItems:
            if isinstance(item, QWidget):
                self.buttonsLayout.addWidget(item)
            else:
                self.buttonsLayout.addLayout(item)

    def setDetailedText(self, text, visible=False, wrap=True):
        text = text.replace('\n', '<br>')
        self.detailsTextWidget = QTextEdit(text)
        self.detailsTextWidget.setReadOnly(True)
        if not wrap:
            self.detailsTextWidget.setLineWrapMode(QTextEdit.NoWrap)
        self.detailsButton = showDetailsButton()
        self.detailsButton.setCheckable(True)
        self.detailsButton.clicked.connect(self._showDetails)
        self.detailsTextWidget.hide()
        self.visibleDetails = visible

    def _showDetails(self, checked):
        if checked:
            self.origHeight = self.height()
            self.resize(self.width(), self.height()+300)
            self.detailsTextWidget.show()
        else:
            self.detailsTextWidget.hide()
            func = partial(self.resize, self.width(), self.origHeight)
            QTimer.singleShot(10, func)

    def _resize(self):
        if self.resizeButtons:
            widths = [button.width() for button in self.buttons]
            if widths:
                max_width = max(widths)
                for button in self.buttons:
                    if button == self.cancelButton:
                        continue
                    button.setMinimumWidth(max_width)

        heights = [button.height() for button in self.buttons]
        if heights:
            max_h = max(heights)
            for button in self.buttons:
                button.setMinimumHeight(max_h)
            if self.detailsTextWidget is not None:
                self.detailsButton.setMinimumHeight(max_h)
            if self.showInFileManagButton is not None:
                self.showInFileManagButton.setMinimumHeight(max_h)

        if self._w is not None and self.width() < self._w:
            self.resize(self._w, self.height())

        if self.width() < 350:
            self.resize(350, self.height())

        if self.enlargeWidthFactor > 0:
            self.resize(int(self.width()*self.enlargeWidthFactor), self.height())

        if self.visibleDetails:
            self.detailsButton.click()

        if self.showCentered:
            screen = self.screen()
            screenWidth = screen.size().width()
            screenHeight = screen.size().height()
            screenLeft = screen.geometry().x()
            screenTop = screen.geometry().y()
            w, h = self.width(), self.height()
            left = int(screenLeft + screenWidth/2 - w/2)
            top = int(screenTop + screenHeight/2 - h/2)
            if top < screenTop:
                top = screenTop
            if left < screenLeft:
                left = screenLeft
            self.move(left, top)

        self._h = self.height()

        if self.okButton is not None:
            self.okButton.setFocus()

        screen = self.screen()
        screenWidth = screen.size().width()
        screenHeight = screen.size().height()
        
        # Check Force wrap Text
        for labelWidget in self.labelsWidgets:
            textWidth = labelWidget.width()
            if not textWidth > screenWidth-10:
                continue
            factor = np.ceil(textWidth/screenWidth)
            lineLength = int(labelWidget.nCharsLongestLine/factor)
            for label in labelWidget.labels:
                if isinstance(label, CopiableCommandWidget):
                    continue
                
                text = label.text()
                chunks = textwrap.wrap(text, lineLength)
                text = '<br>'.join(chunks)
                label.setText(text)
            
            QTimer.singleShot(100, self._resizeWrappedText)
        
        if self.widgets:
            return

        if self.layouts:
            return

        # # Start resizing height every 1 ms
        # self.resizeCallsCount = 0
        # self.timer = QTimer()
        # from config import warningHandler
        # warningHandler.sigGeometryWarning.connect(self.timer.stop)
        # self.timer.timeout.connect(self._resizeHeight)
        # self.timer.start(1)

    def _resizeWrappedText(self):
        screenWidth = self.screen().size().width() - 5
        self.resize(screenWidth, self.height())
        screenLeft = self.screen().geometry().left()
        self.move(screenLeft, self.geometry().top())
    
    def _resizeHeight(self):
        try:
            # Resize until a "Unable to set geometry" warning is captured
            # by copnfig.warningHandler._resizeWarningHandler or #
            # height doesn't change anymore
            self.resize(self.width(), self.height()-1)
            if self.height() == self._h or self.resizeCallsCount > 100:
                self.timer.stop()
                return

            self.resizeCallsCount += 1
            self._h = self.height()
        except Exception as e:
            # traceback.format_exc()
            self.timer.stop()

    def _template(
            self, parent, title, message, detailsText=None,
            buttonsTexts=None, layouts=None, widgets=None,
            commands=None, path_to_browse=None, browse_button_text=None,
            url_to_open=None, open_url_button_text='Open url', 
            image_paths=None, wrapDetails=True,
            add_do_not_show_again_checkbox=False,
            details_expanded=True
        ):
        if parent is not None:
            self.setParent(parent)
        self.setWindowTitle(title)
        self.addText(message)
        if commands is not None:
            if isinstance(commands, str):
                commands = (commands,)
            for command in commands:
                self.addCopiableCommand(command)
        
        if image_paths is not None:
            if isinstance(image_paths, str):
                image_paths = (image_paths,)
            for image_path in image_paths:
                self.addImage(image_path)
        
        if layouts is not None:
            if myutils.is_iterable(layouts):
                for layout in layouts:
                    self.addLayout(layout)
            else:
                self.addLayout(layout)

        if widgets is not None:
            self._layout.addItem(QSpacerItem(20, 20), self.currentRow, 1)
            self.currentRow += 1
            if myutils.is_iterable(widgets):
                for widget in widgets:
                    self.addWidget(widget)
            else:
                self.addWidget(widgets)

        if path_to_browse is not None:
            self.addShowInFileManagerButton(
                path_to_browse, txt=browse_button_text
            )
        
        if url_to_open is not None:
            self.addBrowseUrlButton(
                url_to_open, button_text=open_url_button_text
            )
        
        buttons = []
        if buttonsTexts is None:
            okButton = self.addButton('  Ok  ')
            buttons.append(okButton)
        elif isinstance(buttonsTexts, str):
            button = self.addButton(buttonsTexts)
            buttons.append(button)
        else:
            for buttonText in buttonsTexts:
                button = self.addButton(buttonText)
                buttons.append(button)
        
        if detailsText is not None:
            self.setDetailedText(
                detailsText, visible=details_expanded, wrap=wrapDetails
            )
        
        if add_do_not_show_again_checkbox:
            self.addDoNotShowAgainCheckbox()
        
        return buttons

    def critical(self, *args, showDialog=True, **kwargs):
        self.setIcon(iconName='SP_MessageBoxCritical')
        buttons = self._template(*args, **kwargs)
        if showDialog:
            self.exec_()
        return buttons

    def information(self, *args, showDialog=True, **kwargs):
        self.setIcon(iconName='SP_MessageBoxInformation')
        buttons = self._template(*args, **kwargs)
        if showDialog:
            self.exec_()
        return buttons

    def warning(self, *args, showDialog=True, **kwargs):
        self.setIcon(iconName='SP_MessageBoxWarning')
        buttons = self._template(*args, **kwargs)
        if showDialog:
            self.exec_()
        return buttons

    def question(self, *args, showDialog=True, **kwargs):
        self.setIcon(iconName='SP_MessageBoxQuestion')
        buttons = self._template(*args, **kwargs)
        if showDialog:
            self.exec_()
        return buttons

    def _block(self):
        self.loop = QEventLoop()
        self.loop.exec_()

    def exec_(self):
        self.show(block=True)
    
    def clickButtonFromText(self, buttonText):
        for button in self.buttons:
            if button.text() == buttonText:
                button.click()
                return

    def buttonCallBack(self, checked=True):
        self.clickedButton = self.sender()
        if self.clickedButton != self.cancelButton:
            self.cancel = False
        self.allowClose = True
        self.close()

    def closeEvent(self, event):
        if not self.allowClose:
            event.ignore()
            return
        super().closeEvent(event)

class FormLayout(QGridLayout):
    def __init__(self):
        QGridLayout.__init__(self)

    def addFormWidget(
            self, formWidget, 
            leftLabelAlignment=Qt.AlignRight, 
            align=None, 
            row=0
        ):
        for col, item in enumerate(formWidget.items):
            if col==0:
                alignment = leftLabelAlignment
            elif col==2:
                alignment = Qt.AlignLeft
            else:
                alignment = align
            try:
                if alignment is None:
                    self.addWidget(item, row, col)
                else:
                    self.addWidget(item, row, col, alignment=alignment)
            except TypeError:
                self.addLayout(item, row, col)
        
        self.setColumnStretch(0, 0)
        self.setColumnStretch(1, 1)

def macShortcutToWindows(shortcut: str):
    if shortcut is None:
        return
    
    s = (shortcut
        .replace('Control', 'Meta')
        .replace('Option', 'Alt')
        .replace('Command', 'Ctrl')
    )
    return s

def windowsShortcutToMac(shortcut: str):
    if shortcut is None:
        return
    
    if not is_mac:
        return shortcut
    
    s = (shortcut
        .replace('Meta', 'Control')
        .replace('Alt', 'Option')
        .replace('Ctrl', 'Command')
    )
    return s

class ToolBarSeparator:
    def __init__(self, width=5, toolbar: QToolBar=None):
        self._parts = (
            QHWidgetSpacer(width=width), 
            QVLine(),
            QHWidgetSpacer(width=width)
        )
        self._actions = []
        self._toolbar = None
        if toolbar is not None:
            self.addToToolbar(toolbar)
    
    def addToToolbar(self, toolbar):
        self._toolbar = toolbar
        for part in self._parts:
            action = toolbar.addWidget(part)
            self._actions.append(action)
    
    def removeFromToolbar(self):
        if self._toolbar is None:
            return
        
        for action in self._actions:
            self._toolbar.removeAction(action)

def _isHiddenByOverflow(toolbar: QToolBar, action: QAction, widget: QWidget):
    """True if `widget` (added to `toolbar` with `addWidget`, returning
    `action`) is hidden only because it does not fit in the toolbar: it
    would be visible in a wider toolbar (action visible, widget enabled)
    and the extension button ">>" is shown."""
    if widget.isVisible():
        return False
    if not action.isVisible() or not widget.isEnabled():
        return False
    extendButton = getattr(toolbar, 'extendButton', None)
    if extendButton is None:
        return True
    # A widget hidden while the toolbar does not overflow is hidden on
    # purpose (e.g., with `widget.hide()`): treat it as hidden
    return extendButton.isVisible()

class _ToolBarOverflowShortcut(QObject):
    """Shortcut of a button added with `QToolBar.addWidget` that works while
    the toolbar overflows and hides the button (see `ToolBar`).

    Qt triggers the shortcut of a widget (`QAbstractButton.setShortcut`)
    only while the widget is visible, and `QToolBar` hides the widgets that
    do not fit (shown again only when the extension button ">>" is
    expanded). This object owns a `QShortcut` of the toolbar (active while
    the toolbar is visible) with the same key as the button, enabled only
    while the button is hidden by the overflow: action visible, button
    enabled, extension button shown. When the button is visible its own
    shortcut works and this one must be disabled, otherwise Qt would find
    two shortcuts for the same key and trigger neither of them.

    The key is copied from the button whenever its visibility or enabled
    state changes; after changing the shortcut of a button that might be
    hidden, call `ToolBar.updateOverflowShortcuts`
    (see `updateToolbarsOverflowShortcuts`).
    """
    _UPDATE_EVENTS = (
        QEvent.Type.Show, QEvent.Type.Hide, QEvent.Type.EnabledChange
    )

    def __init__(self, toolbar: QToolBar, action: QAction, button):
        super().__init__(toolbar)
        self._toolbar = toolbar
        self._action = action
        self._button = button
        self._extendButton = getattr(toolbar, 'extendButton', None)
        self.shortcut = QShortcut(toolbar)
        self.shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
        # Holding the key must not toggle the button repeatedly
        self.shortcut.setAutoRepeat(False)
        self.shortcut.setEnabled(False)
        self.shortcut.activated.connect(self._activated)
        button.installEventFilter(self)
        if self._extendButton is not None:
            self._extendButton.installEventFilter(self)
        action.changed.connect(self.update)
        self.update()

    def eventFilter(self, watched, event):
        if event.type() in self._UPDATE_EVENTS:
            self.update()
        return False

    def isButtonHiddenByOverflow(self):
        return _isHiddenByOverflow(self._toolbar, self._action, self._button)

    def update(self):
        try:
            key = self._button.shortcut()
            enabled = not key.isEmpty() and self.isButtonHiddenByOverflow()
        except RuntimeError:
            # Button already deleted
            self.shortcut.setEnabled(False)
            return
        if self.shortcut.key() != key:
            self.shortcut.setKey(key)
        if self.shortcut.isEnabled() != enabled:
            self.shortcut.setEnabled(enabled)

    def _activated(self):
        if self._button.shortcut() != self.shortcut.key():
            # Shortcut of the button changed without an update: the new
            # key is set now, the old one must not click the button
            self.update()
            return
        if not self.isButtonHiddenByOverflow():
            return
        self._button.click()

    def remove(self):
        self.shortcut.setEnabled(False)
        try:
            self._action.changed.disconnect(self.update)
        except (TypeError, RuntimeError):
            pass
        for widget in (self._button, self._extendButton):
            if widget is None:
                continue
            try:
                widget.removeEventFilter(self)
            except RuntimeError:
                pass
        self.shortcut.deleteLater()
        self.deleteLater()

def updateToolbarsOverflowShortcuts(window: QWidget):
    """Copy the current shortcuts of the buttons of every `ToolBar` of
    `window` to the shortcuts that work while the toolbars overflow. Call
    it after changing the shortcuts of toolbar buttons (see
    `_ToolBarOverflowShortcut`)."""
    for toolbar in window.findChildren(ToolBar):
        toolbar.updateOverflowShortcuts()

class ToolBar(QToolBar):
    """`QToolBar` with helpers to add widgets.

    Buttons added with `addWidget` keep their shortcut
    (`QAbstractButton.setShortcut`) while the toolbar overflows and hides
    them, as `QAction`s added with `addAction` do (see
    `_ToolBarOverflowShortcut`). Hide such buttons through the action
    returned by `addWidget` (`action.setVisible(False)`, as Qt requires
    for toolbar widgets), not with `button.hide()`.
    """
    def __init__(self, *args, **kwargs) -> None:
        self._log_func = kwargs.pop('log_func', None)

        super().__init__(*args, **kwargs)

        self.widgetsWithShortcut = {}
        self.widgetsForActions = {}
        self._overflowShortcuts = {}

        for child in self.children():
            if child.objectName() == 'qt_toolbar_ext_button':
                self.extendButton = child
                self.extendButton.setIcon(QIcon(":expand.svg"))
                break

        self._logLabelAdded = False

    def actionEvent(self, event):
        super().actionEvent(event)
        overflowShortcuts = getattr(self, '_overflowShortcuts', None)
        if overflowShortcuts is None:
            return

        action = event.action()
        if event.type() == QEvent.Type.ActionRemoved:
            overflowShortcut = overflowShortcuts.pop(action, None)
            if overflowShortcut is not None:
                overflowShortcut.remove()
            return

        if event.type() != QEvent.Type.ActionAdded:
            return

        if not isinstance(action, QWidgetAction):
            # Buttons of QActions: the action shortcut works already
            return

        button = self.widgetForAction(action)
        if not isinstance(button, QAbstractButton):
            return

        overflowShortcuts[action] = _ToolBarOverflowShortcut(
            self, action, button
        )

    def updateOverflowShortcuts(self):
        """Copy the current button shortcuts to the shortcuts that work
        while the toolbar overflows (see `_ToolBarOverflowShortcut`)."""
        for overflowShortcut in self._overflowShortcuts.values():
            overflowShortcut.update()

    def isWidgetHiddenByOverflow(self, widget: QWidget):
        """True if `widget` (added with `addWidget`) is hidden only because
        the toolbar overflows, i.e. it would be visible if the toolbar were
        wider. Key handlers that require a visible tool button should
        accept it too (e.g., the brush/eraser keys of the main GUI)."""
        for action in self.actions():
            if self.widgetForAction(action) is widget:
                return _isHiddenByOverflow(self, action, widget)
        return False

    def showEvent(self, event):
        if self._log_func is None:
            return super().showEvent(event)
        
        if self._logLabelAdded:
            return super().showEvent(event)
        
        self.addSeparator()
        self._logLabel = self.addLabel()
        self._logLabelAdded = True
        return super().showEvent(event)

    def log(self, msg):
        try:
            self._logLabel.setText(html_utils.span(msg, color='r'))   
        except Exception as err:
            pass
            
        try:
            self._log_func(msg)
        except Exception as err:
            print(msg)
                 
    def addSeparator(self, width=5):
        separator = ToolBarSeparator(width=width, toolbar=self)
        return separator
    
    def removeSeparator(self, separator):
        separator.removeFromToolbar()
    
    def addSpinBox(self, label='', fixedWidth=False):
        spinbox = SpinBox(disableKeyPress=True)
        if label:
            spinbox.label = QLabel(label)
            spinbox.labelAction = self.addWidget(spinbox.label)
        
        if fixedWidth:
            spinbox.setFixedWidth(spinbox.sizeHint().width())
        spinbox.action = self.addWidget(spinbox)
        return spinbox
    
    def addButton(
            self, icon_str: str, text='', checkable=False, ret_widget=False
        ):
        action = QAction(QIcon(icon_str), text, self)
        action.setCheckable(checkable)
        widget = self.addAction(action)
        if widget is None:
            widget = self.widgetForAction(action)
        if ret_widget:
            return action, widget
        return action

    def addComboBox(self, items=None, label=''):
        combobox = ComboBox()
        
        if items is not None:
            combobox.addItems(items)
            
        if label:
            combobox.label = QLabel(label)
            combobox.labelAction = self.addWidget(combobox.label)
        
        combobox.action = self.addWidget(combobox)
        return combobox

    def addLabel(self, text=''):
        label = QLabel(text)
        label.action = self.addWidget(label)
        return label
    
    def addCheckBox(self, text='', checked=False):
        checkbox = QCheckBox(text)
        checkbox.setChecked(checked)
        checkbox.action = self.addWidget(checkbox)
        return checkbox
    
    def addSpacing(self, width=5):
        spacer = QWidget()
        spacer.setFixedWidth(width)
        spacer.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Maximum)
        action = self.addWidget(spacer)
        return action
    
    def addStretch(self, stretch=1):
        stretchItem = QWidget()
        stretchItem.setMinimumWidth(stretch)
        stretchItem.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        action = self.addWidget(stretchItem)
        return action
    
    def addRadioButton(self, text: str, checked=False, buttonsGroup=None):
        if buttonsGroup is None:
            buttonsGroup = QButtonGroup()
            buttonsGroup.setExclusive(True)
        radioButton = QRadioButton(text)
        radioButton.setChecked(checked)
        radioButton.action = self.addWidget(radioButton)
        buttonsGroup.addButton(radioButton)
        return radioButton, buttonsGroup
    
class ManualTrackingToolBar(ToolBar):
    sigIDchanged = Signal(int)
    sigDisableGhost = Signal()
    sigClearGhostContour = Signal()
    sigClearGhostMask = Signal()
    sigGhostOpacityChanged = Signal(int)

    def __init__(self, *args) -> None:
        super().__init__(*args)
        self.spinboxID = self.addSpinBox(label='ID to track: ')
        self.spinboxID.setMinimum(1)

        self.addSeparator()

        self.showGhostCheckbox = QCheckBox('Show ghost object')
        self.showGhostCheckbox.setChecked(True)
        self.addWidget(self.showGhostCheckbox)

        self.ghostContourRadiobutton = QRadioButton('Contour')
        self.ghostMaskRadiobutton = QRadioButton('Mask ; ')
        self.ghostMaskRadiobutton.setChecked(True)
        self.addWidget(self.ghostContourRadiobutton)
        self.addWidget(self.ghostMaskRadiobutton)

        self.ghostMaskOpacitySpinbox = self.addSpinBox('Mask opacity:  ')
        self.ghostMaskOpacitySpinbox.setMaximum(100)
        self.ghostMaskOpacitySpinbox.setValue(30)

        self.showGhostCheckbox.toggled.connect(self.showGhostCheckboxToggled)
        self.ghostContourRadiobutton.toggled.connect(
            self.ghostContourRadiobuttonToggled
        )
        self.spinboxID.valueChanged.connect(self.IDchanged)

        self.ghostMaskOpacitySpinbox.valueChanged.connect(
            self.ghostOpacityValueChanged
        )

        self.addSeparator()

        self.infoLabel = QLabel('')
        self.addWidget(self.infoLabel)
    
    def showInfo(self, text):
        text = html_utils.paragraph(text, font_color='black')
        self.infoLabel.setText(text)

    def showWarning(self, text):
        text = html_utils.paragraph(f'WARNING: {text}', font_color='red')
        self.infoLabel.setText(text)
    
    def clearInfoText(self):
        self.infoLabel.setText('')
    
    def IDchanged(self, value):
        self.sigIDchanged.emit(value)
    
    def showGhostCheckboxToggled(self, checked):
        disabled = not checked
        self.ghostContourRadiobutton.setDisabled(disabled)
        self.ghostMaskRadiobutton.setDisabled(disabled)
        self.ghostMaskOpacitySpinbox.setDisabled(disabled)
        self.ghostMaskOpacitySpinbox.label.setDisabled(disabled)
        if disabled:
            self.sigDisableGhost.emit()
    
    def ghostContourRadiobuttonToggled(self, checked):
        self.ghostMaskOpacitySpinbox.setDisabled(checked)
        self.ghostMaskOpacitySpinbox.label.setDisabled(checked)
        if checked:
            self.sigClearGhostMask.emit()      
        else:
            self.sigClearGhostContour.emit()
    
    def ghostOpacityValueChanged(self, value):
        self.sigGhostOpacityChanged.emit(value)

class CopyLostObjectToolbar(ToolBar):
    sigCopyAllObjects = Signal(int, int)
    
    def __init__(self, *args) -> None:
        super().__init__(*args)
        
        action, widget = self.addButton(':copyContour_all.svg', ret_widget=True)
        # action.setShortcut('Alt+C')
        action.keyPressShortcut = KeySequenceFromText('Alt+C')
        action.setToolTip(
            'Copy all lost objects\n\n'
            'Shortcut: Alt+C'
        )
        self.widgetsWithShortcut['Copy all lost objects'] = action
        self.widgetsForActions['Copy all lost objects'] = widget
        
        action.triggered.connect(self.emitSigCopyAllObjects)
        
        self.addSeparator()
        
        self.maxOverlapNumberControl = self.addSpinBox(
            label='Maximum overlap to accept lost object [%]: '
        )
        self.maxOverlapNumberControl.setMinimum(0)
        self.maxOverlapNumberControl.setValue(10)
        tooltip = (
            'Maximum overlap to accept lost object [%]\n\n'
            'If the overlap between the lost object and an object already '
            'existing is greater than this value,\n'
            'the lost object will not be added.'
        )
        self.maxOverlapNumberControl.setToolTip(tooltip)
        self.maxOverlapNumberControl.label.setToolTip(tooltip)
        
        self.addSeparator()
        
        self.untilFrameNumberControl = self.addSpinBox(
            label='Copy lost object(s) for the next number of frames: '
        )
        self.untilFrameNumberControl.setMinimum(0)
        self.untilFrameNumberControl.setValue(0)

    def emitSigCopyAllObjects(self):
        self.sigCopyAllObjects.emit(
            self.untilFrameNumberControl.value(), 
            self.maxOverlapNumberControl.value()
        )

class ClearRegionToolbar(ToolBar):
    def __init__(self, *args) -> None:
        super().__init__(*args)
        
        group = QButtonGroup()
        group.setExclusive(True)
        self.clearTouchingObjsRadioButton = QRadioButton(
            'Clear all touching objects'
        )
        self.clearOnlyEnclosedObjsRadioButton = QRadioButton(
            'Clear only fully enclosed objects'
        )
        self.clearOnlyEnclosedObjsRadioButton.setChecked(True)
        group.addButton(self.clearTouchingObjsRadioButton)
        group.addButton(self.clearOnlyEnclosedObjsRadioButton)
        
        self.addWidget(self.clearTouchingObjsRadioButton)
        self.addWidget(self.clearOnlyEnclosedObjsRadioButton)
        
        self.addSeparator()
        
        self.numZslicesUpSpinbox = self.addSpinBox(
            label='Num. of z-slices to clear upwards: '
        )
        self.numZslicesUpSpinbox.setMinimum(0)
        self.numZslicesUpSpinbox.setValue(0)
        
        self.numZslicesDownSpinbox = self.addSpinBox(
            label='Num. of z-slices to clear downwards: '
        )
        self.numZslicesDownSpinbox.setMinimum(0)
        self.numZslicesDownSpinbox.setValue(0)
    
    def setZslicesControlEnabled(self, enabled, SizeZ=None):
        self.numZslicesUpSpinbox.labelAction.setVisible(enabled)
        self.numZslicesUpSpinbox.action.setVisible(enabled)
        
        self.numZslicesDownSpinbox.labelAction.setVisible(enabled)
        self.numZslicesDownSpinbox.action.setVisible(enabled)
        
        if SizeZ is None:
            return
        
        self.numZslicesUpSpinbox.setMaximum(SizeZ)
        self.numZslicesDownSpinbox.setMaximum(SizeZ)
    
    def zRange(self, z_slice, SizeZ):
        if z_slice is None:
            zRange = (0, SizeZ)
            return zRange
        
        numZslicesUp = self.numZslicesUpSpinbox.value()
        numZslicesDown = self.numZslicesDownSpinbox.value()
        
        zmin = z_slice - numZslicesDown
        zmax = z_slice + numZslicesDown + 1
        
        zmin = zmin if zmin >= 0 else 0
        zmax = zmax if zmax <= SizeZ else SizeZ
        
        return (zmin, zmax)

class ManualBackgroundToolBar(ToolBar):
    sigIDchanged = Signal(int)

    def __init__(self, *args) -> None:
        super().__init__(*args)
        self.spinboxID = self.addSpinBox(label='Set background of ID ')
        self.spinboxID.setMinimum(1)
        self.spinboxID.valueChanged.connect(self.IDchanged)
        
        self.infoLabel = QLabel('')
        self.addWidget(self.infoLabel)
    
    def IDchanged(self, value):
        self.sigIDchanged.emit(value)
    
    def showWarning(self, text):
        text = html_utils.paragraph(f'WARNING: {text}', font_color='red')
        self.infoLabel.setText(text)
    
    def clearInfoText(self):
        self.infoLabel.setText('')
    
    def doesIDexist(self):
        return not bool(self.infoLabel.text())
    

class rightClickToolButton(QToolButton):
    sigRightClick = Signal(object)
    sigLeftClick = Signal(object, object)

    def __init__(self, parent=None):
        super().__init__(parent)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            self.sigLeftClick.emit(self, event)
        elif event.button() == Qt.MouseButton.RightButton:
            self.sigRightClick.emit(event)

class SavePointsLayerButton(rightClickToolButton):
    sigRenameTableAction = Signal(object, str)
    
    def __init__(self, table_endname, parent=None):
        super().__init__(parent=parent)
        self.setIcon(QIcon(':file-save.svg'))
        
        self.table_endname = table_endname
        
        self.setToolTip(
            "Save annotated points in the CSV file ending "
            f"with '{self.table_endname}.csv'"
        )
                
        self.sigRightClick.connect(self.showContextMenu)
    
    def showContextMenu(self, event):
        contextMenu = QMenu(self)
        contextMenu.addSeparator()
        
        renameAction = QAction('Rename points layer table')
        renameAction.triggered.connect(self.renameTable)
        contextMenu.addAction(renameAction)
        
        contextMenu.exec(event.globalPos())
    
    def renameTable(self):
        win = apps.filenameDialog(
            parent=self,
            title='Rename points layer table file',
            allowEmpty=False,
            defaultEntry=self.table_endname,
            ext='.csv',
        )
        win.exec_()
        if win.cancel:
            return
        
        self.table_endname = win.entryText
        self.setToolTip(
            "Save annotated points in the CSV file ending "
            f"with '{self.table_endname}.csv'"
        )
        self.sigRenameTableAction.emit(self, self.table_endname)

class ToolButtonCustomColor(rightClickToolButton):
    def __init__(self, symbol, color='r', parent=None):
        super().__init__(parent=parent)
        if not isinstance(color, QColor):
            color = pg.mkColor(color)

        self.symbol = symbol
        self.setColor(color)

    def setColor(self, color):
        self.penColor = color
        self.brushColor = [0, 0, 0, 100]
        self.brushColor[:3] = color.getRgb()[:3]
    
    def updateSymbol(self, symbol, update=True):
        self.symbol = symbol
        if not update:
            return
        self.update()
    
    def updateColor(self, color, update=True):
        self.setColor(color)
        if not update:
            return
        self.update()
    
    def updateIcon(self, symbol, color):
        self.updateSymbol(symbol)
        self.updateColor(color)
        self.update()

    def paintEvent(self, event):
        QToolButton.paintEvent(self, event)
        try:
            p = QPainter(self)
            w, h = self.width(), self.height()
            sf = 0.6
            p.scale(w*sf, h*sf)
            p.translate(0.5/sf, 0.5/sf)
            symbol = plot.PyQtGraphScatterPlotSymbolPathMatter[self.symbol]
            pen = pg.mkPen(color=self.penColor, width=2)
            brush = pg.mkBrush(color=self.brushColor)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setPen(pen)
            p.setBrush(brush)
            p.drawPath(symbol)
        except Exception as e:
            traceback.print_exc()
        finally:
            p.end()

class GradientToolButton(rightClickToolButton):
    def __init__(self, colors=((255, 0, 0),), parent=None):
        super().__init__(parent=parent)
        self._qcolors = [pg.mkColor(c) for c in colors]
        if len(self._qcolors) < 2:
            self._qcolors.append(self._qcolors[0])
    
    def paintEvent(self, event):
        super().paintEvent(event)

        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        
        pen = pg.mkPen(color=self._qcolors[-1], width=2)

        pad = 7
        
        rect = self.rect().adjusted(pad, pad, -pad, -pad)  # A little padding

        # Gradient: bottom to top
        gradient = QLinearGradient(
            QPointF(rect.bottomLeft()), QPointF(rect.topLeft())
        )
        
         # Set color stops evenly distributed
        num_colors = len(self._qcolors)
        for i, color in enumerate(self._qcolors):
            gradient.setColorAt(i / (num_colors - 1), color)
        
        if not self.isChecked():
            painter.setOpacity(0.4)

        painter.setBrush(gradient)
        painter.setPen(pen)
        painter.drawRect(rect)
        
        painter.end()

class PointsLayerToolButton(ToolButtonCustomColor):
    sigEditAppearance = Signal(object)
    sigShowIdsToggled = Signal(object, bool)
    sigRemove = Signal(object)

    def __init__(self, symbol, color='r', parent=None):
        super().__init__(symbol, color=color, parent=parent)
        self.sigRightClick.connect(self.showContextMenu)
        self.initContextMenu()
    
    def initContextMenu(self):
        contextMenu = QMenu(self)
        contextMenu.addSeparator()

        editAction = QAction('Edit points appearance...')
        editAction.triggered.connect(self.editAppearance)
        contextMenu.addAction(editAction)
        
        removeAction = QAction('Remove points')
        removeAction.triggered.connect(self.emitRemove)
        contextMenu.addAction(removeAction)
        
        showIdsAction = QAction('Show point ids')
        showIdsAction.setCheckable(True)
        showIdsAction.setChecked(True)
        contextMenu.addAction(showIdsAction)
        showIdsAction.toggled.connect(self.emitShowIdsToggled)
        
        self._contextMenu = contextMenu
    
    def showContextMenu(self, event):
        self._contextMenu.exec(event.globalPos())
    
    def emitRemove(self):
        self.sigRemove.emit(self)
    
    def emitShowIdsToggled(self, checked):
        self.sigShowIdsToggled.emit(self, checked)
    
    def editAppearance(self):
        self.sigEditAppearance.emit(self)

class CustomAnnotToolButton(ToolButtonCustomColor):
    sigRemoveAction = Signal(object)
    sigKeepActiveAction = Signal(object)
    sigModifyAction = Signal(object)
    sigHideAction = Signal(object)

    def __init__(
            self, symbol, color, keepToolActive=True, parent=None,
            isHideChecked=True
        ):
        super().__init__(symbol, color=color, parent=parent)
        self.symbol = symbol
        self.keepToolActive = keepToolActive
        self.isHideChecked = isHideChecked
        # List of (text, callback) added on top of the context menu
        self.extraContextMenuActions = []
        self.sigRightClick.connect(self.showContextMenu)

    def showContextMenu(self, event):
        contextMenu = QMenu(self)
        for text, callback in self.extraContextMenuActions:
            extraAction = QAction(text, contextMenu)
            extraAction.triggered.connect(
                lambda checked=False, callback=callback: callback(self)
            )
            contextMenu.addAction(extraAction)
        contextMenu.addSeparator()

        removeAction = QAction('Remove annotation')
        removeAction.triggered.connect(self.removeAction)
        contextMenu.addAction(removeAction)

        editAction = QAction('Modify annotation parameters...')
        editAction.triggered.connect(self.modifyAction)
        contextMenu.addAction(editAction)

        hideAction = QAction('Hide annotations')
        hideAction.setCheckable(True)
        hideAction.setChecked(self.isHideChecked)
        hideAction.triggered.connect(self.hideAction)
        contextMenu.addAction(hideAction)

        keepActiveAction = QAction('Keep tool active after using it')
        keepActiveAction.setCheckable(True)
        keepActiveAction.setChecked(self.keepToolActive)
        keepActiveAction.triggered.connect(self.keepToolActiveActionToggled)
        contextMenu.addAction(keepActiveAction)

        contextMenu.exec(event.globalPos())

    def keepToolActiveActionToggled(self, checked):
        self.keepToolActive = checked
        self.sigKeepActiveAction.emit(self)

    def modifyAction(self):
        self.sigModifyAction.emit(self)

    def removeAction(self):
        self.sigRemoveAction.emit(self)

    def hideAction(self, checked):
        # The host window stores the option as a user setting
        # (`CustomAnnotationsGuiElements.customAnnotHide`)
        self.isHideChecked = checked
        self.sigHideAction.emit(self)

class LabelRoiCircularItem(pg.ScatterPlotItem):
    def __init__(self, *args, **kargs):
        super().__init__(*args, **kargs)
    
    def setImageShape(self, shape):
        self._shape = shape
    
    def slice(self, zRange=None, tRange=None):
        self.mask()
        if zRange is None:
            _slice = self._slice
        else:
            zmin, zmax = zRange
            _slice = (slice(zmin, zmax), *self._slice)
        
        if tRange is not None:
            tmin, tmax = tRange
            _slice = (slice(tmin, tmax), *_slice)
        
        return _slice

    def mask(self):
        shape = self._shape
        radius = int(self.opts['size']/2)
        mask = skimage.morphology.disk(radius, dtype=bool)
        xx, yy = self.getData()
        Yc, Xc = yy[0], xx[0]
        mask, self._slice = myutils.clipSelemMask(mask, shape, Yc, Xc, copy=False)
        return mask

class Toggle(QAbstractButton):
    toggled = Signal(bool)
    clicked = Signal(bool)

    def __init__(
            self,
            label_text='',
            initial=False,
            width=36,
            height=18,
            bg_color='#b3b3b3',
            circle_color='#ffffff',
            active_color='#26dd66',
            animation_curve=QEasingCurve.Type.InOutQuad,
            parent=None,
            label_spacing=6,
        ):
        super().__init__(parent)

        self._label_text = label_text
        self._label = None
        self._label_spacing = label_spacing

        self._toggle_width = width
        self._toggle_height = height

        self._bg_color = bg_color
        self._circle_color = circle_color
        self._active_color = active_color

        self._disabled_active_color = (
            colors.lighten_color(active_color)
        )
        self._disabled_circle_color = (
            colors.lighten_color(circle_color)
        )
        self._disabled_bg_color = (
            colors.lighten_color(
                bg_color,
                amount=0.5
            )
        )

        self._circle_margin = 4

        self._checked = bool(initial)

        # Will be initialized when the widget gets its
        # actual geometry.
        self._circle_position = 0

        self.animation = QPropertyAnimation(
            self,
            b'circle_position',
            self
        )
        self.animation.setEasingCurve(animation_curve)
        self.animation.setDuration(200)

        # --------------------------------------------------
        # Label
        # --------------------------------------------------
        if label_text:
            self._label = QClickableLabel(self._label_text)
            self._label.setAlignment(
                Qt.AlignLeft | Qt.AlignVCenter
            )
            self._label.setAttribute(
                Qt.WA_TransparentForMouseEvents
            )
            self._label.clicked.connect(self._on_label_clicked)

        # --------------------------------------------------
        # Layout
        # --------------------------------------------------

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        
        if label_text:
            layout.setSpacing(self._label_spacing)
            layout.addWidget(self._label)
            layout.addStretch()

        self.setCursor(Qt.PointingHandCursor)

    def _on_label_clicked(self):
        self.clicked.emit(self.isChecked())

    # ------------------------------------------------------
    # Text
    # ------------------------------------------------------

    def text(self):
        return self._label_text

    def setText(self, text):
        if self._label is None:
            return

        self._label_text = text
        self._label.setText(text)

    # ------------------------------------------------------
    # State
    # ------------------------------------------------------

    def isChecked(self):
        return self._checked

    def setChecked(self, checked):
        checked = bool(checked)

        if self._checked == checked:
            return

        self._checked = checked

        # If we already have valid geometry, animate.
        if self.width() > 0 and self.height() > 0:
            self._startTransition()

        self.toggled.emit(checked)

        self.update()

    def toggle(self):
        self.setChecked(not self._checked)
    
    def click(self):
        if not self.isEnabled():
            return
        self.toggle()
        self.clicked.emit(self.isChecked())

    # ------------------------------------------------------
    # Geometry
    # ------------------------------------------------------

    def sizeHint(self):
        if self._label is None:
            return QSize(
                self._toggle_width,
                self._toggle_height,
            )

        label_size = self._label.sizeHint()

        return QSize(
            label_size.width() + self._label_spacing + self._toggle_width,
            max(
                label_size.height(),
                self._toggle_height,
            )
        )

    def toggleRect(self):
        x = self.width() - self._toggle_width

        y = int(
            (self.height() - self._toggle_height) / 2
        )

        return QRect(
            x,
            y,
            self._toggle_width,
            self._toggle_height,
        )

    def circleDiameter(self):
        return (
            self._toggle_height
            - self._circle_margin
        )

    def circlePos(self, checked):
        rect = self.toggleRect()
        diameter = rect.height() - self._circle_margin
        margin = self._circle_margin / 2

        if checked:
            pos = rect.x() + rect.width() - margin - diameter
        else:
            pos = rect.x() + margin

        return pos

    def _updateCirclePosition(self):
        self._circle_position = self.circlePos(self._checked)
        self.update()

    # ------------------------------------------------------
    # Show / resize
    # ------------------------------------------------------

    def showEvent(self, event):
        super().showEvent(event)

        # At this point Qt has assigned the real geometry.
        self.animation.stop()
        self._updateCirclePosition()

    def resizeEvent(self, event):
        super().resizeEvent(event)

        # Keep the circle correctly positioned if the widget
        # is resized.
        if self.animation.state() != QAbstractAnimation.State.Running:
            self._updateCirclePosition()

    # ------------------------------------------------------
    # Animation
    # ------------------------------------------------------

    @Property(float)
    def circle_position(self):
        return self._circle_position

    @circle_position.setter
    def circle_position(self, pos):
        self._circle_position = pos
        self.update()

    def _startTransition(self):
        self.animation.stop()

        self.animation.setStartValue(
            self._circle_position
        )
        self.animation.setEndValue(
            self.circlePos(self._checked)
        )

        self.animation.start()

    # ------------------------------------------------------
    # Interaction
    # ------------------------------------------------------

    def mousePressEvent(self, event):
        if (
            event.button() == Qt.LeftButton
            and self.isEnabled()
        ):
            self.toggle()
            self.clicked.emit(self.isChecked())
            event.accept()
            return

        super().mousePressEvent(event)

    # ------------------------------------------------------
    # Enabled state
    # ------------------------------------------------------

    def setDisabled(self, disabled):
        super().setDisabled(disabled)
        if self._label is not None:
            self._label.setDisabled(disabled)
        self.update()

    # ------------------------------------------------------
    # Painting
    # ------------------------------------------------------

    def paintEvent(self, event):
        if self.isEnabled():
            circle_color = self._circle_color
            active_color = self._active_color
            unchecked_color = self._bg_color
        else:
            circle_color = self._disabled_circle_color
            active_color = self._disabled_active_color
            unchecked_color = self._disabled_bg_color

        rect = self.toggleRect()

        p = QPainter(self)
        p.setRenderHint(
            QPainter.RenderHint.Antialiasing
        )
        p.setPen(Qt.NoPen)

        width = self.sizeHint().width()
        height = self.sizeHint().height()

        # --------------------------------------------------
        # Background
        # --------------------------------------------------

        background_color = (
            active_color
            if self._checked
            else unchecked_color
        )

        p.setBrush(QColor(background_color))

        p.drawRoundedRect(
            rect,
            rect.height() / 2,
            rect.height() / 2,
        )

        # --------------------------------------------------
        # Circle
        # --------------------------------------------------

        p.setBrush(QColor(circle_color))

        diameter = self.circleDiameter()

        p.drawEllipse(
            int(self._circle_position),
            int(
                rect.y()
                + self._circle_margin / 2
            ),
            diameter,
            diameter,
        )

        p.end()

def QKeyEventToString(event: QKeyEvent, notAllowedModifier=None):
    isAltKey = event.key()==Qt.Key_Alt
    isCtrlKey = event.key()==Qt.Key_Control
    isShiftKey = event.key()==Qt.Key_Shift
    isModifierKey = isAltKey or isCtrlKey or isShiftKey
    
    modifiers = event.modifiers()
    isNotAllowedMod = (
        notAllowedModifier is not None and modifiers == notAllowedModifier
    )
    if isNotAllowedMod:
        return 
    
    modifers_value = modifiers.value if PYQT6 else modifiers
    if isModifierKey:
        keySequenceText = KeySequenceFromText(modifers_value).toString()
    else:
        keySequenceText = QKeySequence(modifers_value | event.key()).toString()
    
    keySequenceText = keySequenceText.encode('ascii', 'ignore').decode('utf-8')
    
    return keySequenceText

class ShortcutLineEdit(QLineEdit):
    clicked = Signal()
    def __init__(
            self, parent=None, allowModifiers=False, notAllowedModifier=None,
            allowMouseButtons=False
        ):
        self.keySequence = None
        super().__init__(parent)
        self._allowModifiers = allowModifiers
        self._notAllowedModifier = notAllowedModifier
        self.setAlignment(Qt.AlignCenter)
        self._allowMouseButtons = allowMouseButtons
        
    def eventFilter(self, obj, event):
        if event.type() == QtScoped.QEventTypeAttribute('MouseButtonPress'):
            button = event.button()
            if (
                    self._allowMouseButtons 
                    and button not in STANDARD_MOUSE_BUTTONS
                ):
                btn_name = QtScoped.mouse_button_name(button)
                self.setText(f'Mouse {btn_name}')
                return True  
            
        return super().eventFilter(obj, event) 
    
    def text(self):
        text = macShortcutToWindows(super().text())
        
        return text
    
    def setText(self, text):
        text = windowsShortcutToMac(text)
        
        super().setText(text)
        if not text:
            self.keySequence = None
            return
        if 'Mouse ' in text:
            self.keySequence = None
            return
        try:
            self.keySequence = KeySequenceFromText(self.text())
        except Exception as e:
            pass

    def keyPressEvent(self, event: QKeyEvent):
        if event.key() == Qt.Key_Backspace or event.key() == Qt.Key_Delete:
            self.setText('')
            return

        keySequenceText = QKeyEventToString(
            event, notAllowedModifier=self._notAllowedModifier
        )
        self.setText(keySequenceText)
        self.key = event.key()
    
    def keyReleaseEvent(self, event: QKeyEvent) -> None:
        if self.text().endswith('+'):
            if not self._allowModifiers:
                self.setText('')
            else:
                self.setText(self.text().rstrip('+').strip())
                
    # catch mouse press events
    def mousePressEvent(self, event):
        button = event.button()

        if button in STANDARD_MOUSE_BUTTONS or not self._allowMouseButtons:
            super().mousePressEvent(event)
        else:
            # covers XButton1, XButton2, and any further extra buttons
            btn_name = QtScoped.mouse_button_name(button)
            self.setText(f'Mouse {btn_name}')
            
    def focusInEvent(self, event):
        super().focusInEvent(event)
        self.clicked.emit()  # or call your filter-install logic directly

    # def focusOutEvent(self, event):
    #     self.editingFinished.emit()  # or call your filter-release logic directly
    #     super().focusOutEvent(event)
        
    def sizeHint(self):
        size_hint = super().sizeHint()
        width = int(size_hint.width() * 1.5)
        size_hint.setWidth(width)
        return size_hint

class selectStartStopFrames(QGroupBox):
    def __init__(self, SizeT, currentFrameNum=0, parent=None):
        super().__init__(parent)
        selectFramesLayout = QGridLayout()

        self.startFrame_SB = QSpinBox()
        self.startFrame_SB.setAlignment(Qt.AlignCenter)
        self.startFrame_SB.setMinimum(1)
        self.startFrame_SB.setMaximum(SizeT-1)
        self.startFrame_SB.setValue(currentFrameNum)

        self.stopFrame_SB = QSpinBox()
        self.stopFrame_SB.setAlignment(Qt.AlignCenter)
        self.stopFrame_SB.setMinimum(1)
        self.stopFrame_SB.setMaximum(SizeT)
        self.stopFrame_SB.setValue(SizeT)

        selectFramesLayout.addWidget(QLabel('Start frame n.'), 0, 0)
        selectFramesLayout.addWidget(self.startFrame_SB, 1, 0)

        selectFramesLayout.addWidget(QLabel('Stop frame n.'), 0, 1)
        selectFramesLayout.addWidget(self.stopFrame_SB, 1, 1)

        self.warningLabel = QLabel()
        palette = self.warningLabel.palette()
        palette.setColor(self.warningLabel.backgroundRole(), Qt.red)
        palette.setColor(self.warningLabel.foregroundRole(), Qt.red)
        self.warningLabel.setPalette(palette)
        selectFramesLayout.addWidget(
            self.warningLabel, 2, 0, 1, 2, alignment=Qt.AlignCenter
        )

        self.setLayout(selectFramesLayout)

        self.stopFrame_SB.valueChanged.connect(self._checkRange)

    def _checkRange(self):
        start = self.startFrame_SB.value()
        stop = self.stopFrame_SB.value()
        if stop <= start:
            self.warningLabel.setText(
                'stop frame smaller than start frame'
            )
        else:
            self.warningLabel.setText('')

class formWidget(QWidget):
    sigApplyButtonClicked = Signal(object)
    sigComputeButtonClicked = Signal(object)
    sigCogButtonClicked = Signal(object)

    def __init__(
            self, widget,
            initialVal=None,
            stretchWidget=True,
            widgetAlignment=None,
            labelTextLeft='',
            labelTextRight='',
            font=None,
            addInfoButton=False,
            addApplyButton=False,
            addComputeButton=False,
            addActivateCheckbox=False,
            addCogButton=False,
            key='',
            infoTxt='',
            valueGetterName='value',
            toolTip='',
            wrapInfoTxt=False,
            labelLeftSuffix='',
            parent=None
        ):
        QWidget.__init__(self, parent)
        self.widget = widget
        self.key = key
        self.infoTxt = infoTxt
        self.wrapInfoTxt = wrapInfoTxt
        self.widgetAlignment = widgetAlignment
        self.valueGetterName = valueGetterName

        widget.setParent(self)

        if isinstance(initialVal, bool):
            widget.setChecked(initialVal)
        elif isinstance(initialVal, str):
            widget.setCurrentText(initialVal)
        elif isinstance(initialVal, float) or isinstance(initialVal, int):
            widget.setValue(initialVal)

        self.items = []

        if font is None:
            font = QFont()
            font.setPixelSize(13)

        self.labelTextLeft = labelTextLeft
        self.labelLeft = QClickableLabel(widget)
        self.labelLeft.setText(f'{labelTextLeft}{labelLeftSuffix}')
        self.labelLeft.setFont(font)
        self.items.append(self.labelLeft)

        if not stretchWidget:
            widgetLayout = QHBoxLayout()
            if widgetAlignment != 'left':
                widgetLayout.addStretch(1)
            widgetLayout.addWidget(widget)
            if widgetAlignment != 'right':
                widgetLayout.addStretch(1)
            self.items.append(widgetLayout)
        else:
            self.items.append(widget)

        self.labelRight = QClickableLabel(widget)
        self.labelRight.setText(labelTextRight)
        self.labelRight.setFont(font)
        self.items.append(self.labelRight)
        
        if toolTip:
            self.labelLeft.setToolTip(toolTip)
            self.widget.setToolTip(toolTip)
            self.labelRight.setToolTip(toolTip)

        if addInfoButton:
            infoButton = QPushButton(self)
            infoButton.setCursor(Qt.WhatsThisCursor)
            infoButton.setIcon(QIcon(":info.svg"))
            if labelTextLeft:
                infoButton.setToolTip(
                    f'Info about "{self.labelLeft.text()}" parameter'
                )
            else:
                infoButton.setToolTip(
                    f'Info about "{self.labelRight.text()}" measurement'
                )
            infoButton.clicked.connect(self.showInfo)
            self.infoButton = infoButton
            self.items.append(infoButton)

        if addApplyButton:
            applyButton = QPushButton(self)
            applyButton.setCursor(Qt.PointingHandCursor)
            applyButton.setCheckable(True)
            applyButton.setIcon(QIcon(":apply.svg"))
            applyButton.setToolTip(f'Apply this step and visualize results')
            applyButton.clicked.connect(self.applyButtonClicked)
            self.items.append(applyButton)

        if addComputeButton:
            computeButton = QPushButton(self)
            computeButton.setCursor(Qt.BusyCursor)
            computeButton.setIcon(QIcon(":compute.svg"))
            computeButton.setToolTip(f'Compute this step and visualize results')
            computeButton.clicked.connect(self.computeButtonClicked)
            self.items.append(computeButton)
        
        if addCogButton:
            cogButton = setPushButton(self)
            cogButton.clicked.connect(self.cogButtonClicked)
            self.cogButton = cogButton
            self.items.append(cogButton)

        self.activateCheckbox = None
        if addActivateCheckbox:
            self.activateCheckbox = QCheckBox('Activate')
            self.activateCheckbox.setChecked(False)
            self.widget.setDisabled(True)
            self.activateCheckbox.toggled.connect(self.setWidgetEnabled)
            self.items.append(self.activateCheckbox)

        self.labelLeft.clicked.connect(self.tryChecking)
        self.labelRight.clicked.connect(self.tryChecking)
    
    def setWidgetEnabled(self, checked):
        self.widget.setDisabled(not checked)
    
    def value(self):
        if self.activateCheckbox is None:
            return getattr(self.widget, self.valueGetterName)()
        
        if not self.activateCheckbox.isChecked():
            return
        
        return getattr(self.widget, self.valueGetterName)()

    def tryChecking(self, label):
        try:
            self.widget.setChecked(not self.widget.isChecked())
        except AttributeError as e:
            pass

    def applyButtonClicked(self):
        self.sigApplyButtonClicked.emit(self)

    def computeButtonClicked(self):
        self.sigComputeButtonClicked.emit(self)
    
    def cogButtonClicked(self):
        self.sigCogButtonClicked.emit(self)

    def showInfo(self):
        msg = myMessageBox(wrapText=self.wrapInfoTxt)
        msg.setIcon()
        msg.setWindowTitle(f'{self.labelLeft.text()} info')
        msg.addText(self.infoTxt)
        msg.addButton('   Ok   ')
        msg.exec_()
    
    def setDisabled(self, disabled: bool) -> None:
        for item in self.items:
            if isinstance(item, QHBoxLayout):
                for i in range(item.count()):
                    widget = item.itemAt(i).widget()
                    try:
                        widget.setDisabled(disabled)
                    except Exception as err:
                        pass
            else:
                try:
                    item.setDisabled(disabled)
                except Exception as err:
                    pass

class ToggleTerminalButton(PushButton):
    sigClicked = Signal(bool)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setIcon(QIcon(':terminal_up.svg'))
        self.setFixedSize(34,18)
        self.setIconSize(QSize(30, 14))
        self.setFlat(True)
        self.terminalVisible = False
        self.clicked.connect(self.mouseClick)
    
    def mouseClick(self):
        if self.terminalVisible:
            self.setIcon(QIcon(':terminal_up.svg'))
            self.terminalVisible = False
        else:
            self.setIcon(QIcon(':terminal_down.svg'))
            self.terminalVisible = True
        self.sigClicked.emit(self.terminalVisible)
    
    def showEvent(self, a0) -> None:
        self.idlePalette = self.palette()
        return super().showEvent(a0)
    
    def enterEvent(self, event) -> None:
        self.setFlat(False)
        # pal = self.palette()
        # pal.setColor(QPalette.ColorRole.Button, QColor(200, 200, 200))
        # self.setAutoFillBackground(True)
        # self.setPalette(pal)
        self.update()
        return super().enterEvent(event)
    
    def leaveEvent(self, event) -> None:
        self.setFlat(True)
        # self.setPalette(self.idlePalette)
        self.update()
        return super().leaveEvent(event)

class CenteredDoubleSpinbox(QDoubleSpinBox):
    def __init__(self, parent=None):
        super().__init__(parent=parent)
        self.setAlignment(Qt.AlignCenter)
        self.setMaximum(2**31-1)

class readOnlyDoubleSpinbox(QDoubleSpinBox):
    def __init__(self, parent=None):
        super().__init__(parent=parent)
        self.setReadOnly(True)
        self.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.setAlignment(Qt.AlignCenter)
        self.setMaximum(2**31-1)
        # self.setStyleSheet('background-color: rgba(240, 240, 240, 200);')

class readOnlySpinbox(QSpinBox):
    def __init__(self, parent=None):
        super().__init__(parent=parent)
        self.setReadOnly(True)
        self.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.setAlignment(Qt.AlignCenter)
        self.setMaximum(2**31-1)
        # self.setStyleSheet('background-color: rgba(240, 240, 240, 200);')

def _isTemporaryFocusChange(event):
    """Return True if the focus event is due to switching to another window
    (and back), or to opening (and closing) a popup like a context menu: the
    focus then returns to the same widget (it is not a new edit)
    """
    return event.reason() in (
        Qt.FocusReason.ActiveWindowFocusReason,
        Qt.FocusReason.PopupFocusReason
    )

class DoubleSpinBox(QDoubleSpinBox):
    sigValueChanged = Signal(int)

    def __init__(self, parent=None, disableKeyPress=False):
        super().__init__(parent=parent)
        self.setAlignment(Qt.AlignCenter)
        self.setMaximum(2**31-1)
        self.setMinimum(-2**31)
        self._valueChangedFunction = None
        self.disableKeyPress = disableKeyPress
        self._isValueTyped = False
        self.lineEdit().textEdited.connect(self._setValueTyped)

    def _setValueTyped(self, text):
        self._isValueTyped = True

    def isValueTyped(self):
        """See `SpinBox.isValueTyped`"""
        return self._isValueTyped

    def focusInEvent(self, event):
        if not _isTemporaryFocusChange(event):
            self._isValueTyped = False
        super().focusInEvent(event)

    def focusOutEvent(self, event):
        if not _isTemporaryFocusChange(event):
            self._isValueTyped = False
        super().focusOutEvent(event)

    def keyPressEvent(self, event) -> None:
        isBackSpaceKey = event.key() == Qt.Key_Backspace
        isDeleteKey = event.key() == Qt.Key_Delete
        isEnterKey = event.key() in (Qt.Key_Enter, Qt.Key_Return)
        try:
            int(event.text())
            isIntegerKey = True
        except:
            isIntegerKey = False
        acceptEvent = isBackSpaceKey or isDeleteKey or isIntegerKey
        if self.disableKeyPress and isEnterKey and self._isValueTyped:
            # See `SpinBox.keyPressEvent`
            event.accept()
            self.clearFocus()
        elif self.disableKeyPress and not acceptEvent:
            event.ignore()
            self.clearFocus()
        else:
            super().keyPressEvent(event)

    def valueFromText(self, text: str) -> float:
        text = text.replace(',', '.')
        return super().valueFromText(text)

class SpinBox(QSpinBox):
    sigUpClicked = Signal()
    sigDownClicked = Signal()
    sigTabEvent = Signal(object, object)
    sigValueChanged = Signal(int)

    def __init__(
        self,
        parent=None,
        disableKeyPress=False,
        allowNegative=True,
    ):
        super().__init__(parent=parent)

        self.setAlignment(Qt.AlignCenter)
        self.setMaximum(2**31 - 1)

        if allowNegative:
            self.setMinimum(-(2**31))
        else:
            self.setMinimum(0)

        self._valueChangedFunction = None
        self.disableKeyPress = disableKeyPress
        self._linkedWidget = None
        self._start_value = None
        self._display_correction = 0
        self.valueChanged.connect(self.sigValueChanged.emit)
        self._isValueTyped = False
        # Emitted only when the user edits the text (not with the arrows)
        self.lineEdit().textEdited.connect(self._setValueTyped)

    def _setValueTyped(self, text):
        self._isValueTyped = True

    def isValueTyped(self):
        """Return True if the user typed in the spin box since it got the
        focus (Enter then confirms the typed value), False if the value was
        changed only with the arrows (or not changed).

        Switching to another window and back, or opening and closing a popup
        (e.g., the context menu) does not reset it.
        """
        return self._isValueTyped

    def focusInEvent(self, event):
        if not _isTemporaryFocusChange(event):
            self._isValueTyped = False
        super().focusInEvent(event)

    def focusOutEvent(self, event):
        if not _isTemporaryFocusChange(event):
            self._isValueTyped = False
        super().focusOutEvent(event)

    def mousePressEvent(self, event):
        super().mousePressEvent(event)

        opt = QStyleOptionSpinBox()
        self.initStyleOption(opt)

        control = self.style().hitTestComplexControl(
            QStyle.ComplexControl.CC_SpinBox,
            opt,
            event.pos(),
            self,
        )

        if control == QStyle.SubControl.SC_SpinBoxUp:
            self.sigUpClicked.emit()
        elif control == QStyle.SubControl.SC_SpinBoxDown:
            self.sigDownClicked.emit()

    def setStartValue(self, value: int):
        if value is None:
            value = self.minimum()

        self._start_value = int(value)
        self._updateDisplayCorrection()
    
    def getStartValue(self):
        if self._start_value is None:
            return self.minimum()
        
        return self._start_value
    
    def startValue(self):
        return self._start_value

    def _updateDisplayCorrection(self):
        self._display_correction = (
            self._start_value - self.minimum()
            if self._start_value is not None
            else 0
        )
        self.update()
        self.lineEdit().setText(self.textFromValue(self.value()))

    def textFromValue(self, value: int) -> str:
        return str(value + self._display_correction)

    def valueFromText(self, text: str) -> int:
        text = text.strip()

        try:
            displayed_value = int(text)
        except ValueError:
            return self.value()

        return displayed_value - self._display_correction

    def validate(self, text: str, pos: int):
        state, text, pos = super().validate(text, pos)

        # Allow the user to type the displayed value even if its
        # corresponding internal value differs from the minimum.
        try:
            displayed_value = int(text)
        except ValueError:
            return state, text, pos

        internal_value = displayed_value - self._display_correction

        if self.minimum() <= internal_value <= self.maximum():
            return QValidator.State.Acceptable, text, pos

        return state, text, pos

    def keyPressEvent(self, event):
        isBackSpaceKey = event.key() == Qt.Key.Key_Backspace
        isDeleteKey = event.key() == Qt.Key.Key_Delete
        isTabKeyPress = event.key() == Qt.Key.Key_Tab
        isEnterKey = event.key() in (Qt.Key.Key_Enter, Qt.Key.Key_Return)

        if isTabKeyPress:
            self.sigTabEvent.emit(event, self)

        try:
            int(event.text())
            isIntegerKey = True
        except (ValueError, TypeError):
            isIntegerKey = False

        acceptEvent = isBackSpaceKey or isDeleteKey or isIntegerKey

        if self.disableKeyPress and isEnterKey and self._isValueTyped:
            # Enter only confirms the typed value (leaving the spin box):
            # do not pass it on to the parent window like the other keys,
            # since in the main window Enter applies the active tool (e.g.,
            # "Keep IDs" with the IDs selected so far). Without typing
            # (e.g., after clicking the arrows) Enter is passed on
            event.accept()
            self.clearFocus()
        elif self.disableKeyPress and not acceptEvent:
            event.ignore()
            self.clearFocus()
        else:
            super().keyPressEvent(event)

    def connectValueChanged(self, function):
        self._valueChangedFunction = function
        self.valueChanged.connect(function)

    def setValue(self, value, setLinkedWidget=True):
        super().setValue(int(value))

        if self._linkedWidget is not None and setLinkedWidget:
            self._linkedWidget.setValue(value)

    def setValueNoEmit(self, value):
        if self._valueChangedFunction is None:
            self.setValue(value)
            return

        try:
            self.valueChanged.disconnect()
        except TypeError:
            pass

        self.setValue(value)
        self.valueChanged.connect(self._valueChangedFunction)

    def wheelEvent(self, event):
        event.ignore()

    def setLinkedValueWidget(self, widget):
        self._linkedWidget = widget

    def minimumChanged(self, minimum):
        self._updateDisplayCorrection()

class ReadOnlyLineEdit(QLineEdit):
    def __init__(self, parent=None):
        super().__init__(parent=parent)
        self.setReadOnly(True)
        # self.setStyleSheet(
        #     'background-color: rgba(240, 240, 240, 200);'
        # )
        self.installEventFilter(self)
    
    def eventFilter(self, a0: 'QObject', a1: 'QEvent') -> bool:
        if a1.type() == QtScoped.QEventTypeAttribute('FocusIn'):
            return True
        return super().eventFilter(a0, a1)

    def setValue(self, value):
        self.setText(str(value))
    
    def value(self, casting_func: callable = None):
        text = self.text()
        if casting_func is not None:
            return casting_func(text)
        return text

class FloatLineEdit(QLineEdit):
    valueChanged = Signal(float)

    def __init__(
            self, *args, notAllowed=None, allowNegative=True, initial=None,
            readOnly=False, decimals=6, warningValues=None
        ):
        QLineEdit.__init__(self, *args)
        if readOnly:
            self.setReadOnly(readOnly)
        self.notAllowed = notAllowed
        self.warningValues = warningValues
        self._maximum = np.inf
        self._minimum = -np.inf
        self._decimals = decimals

        self.isNumericRegExp = rf'^{float_regex(allow_negative=allowNegative)}$'
        regExp = QRegularExpression(self.isNumericRegExp)
        self.setValidator(QRegularExpressionValidator(regExp))
        self.setAlignment(Qt.AlignCenter)

        font = QFont()
        font.setPixelSize(11)
        self.setFont(font)

        self.textChanged.connect(self.emitValueChanged)
        
        if initial is not None:
            self.setValue(initial)
        else:
            self.setValue(0)  
    
    def setDecimals(self, decimals):
        self._decimals = decimals

    def castMinMax(self, value: int):
        if value > self._maximum:
            value = self._maximum
        if value < self._minimum:
            value = self._minimum
        return value
    
    def setValue(self, value: float):
        value = self.castMinMax(value)
        self.setText(str(round(value, self._decimals)))

    def value(self):
        m = re.match(self.isNumericRegExp, self.text())
        if m is not None:
            text = m.group(0)
            try:
                val = float(text)
            except ValueError:
                val = 0.0
        else:
            val = 0.0
        
        return self.castMinMax(val)
    
    def setMaximum(self, maximum):
        self._maximum = maximum
        self.setValue(self.value())
    
    def setMinimum(self, minimum):
        self._minimum = minimum
        self.setValue(self.value())

    def emitValueChanged(self, text):
        val = self.value()
        reset_stylesheet = True
        if self.warningValues is not None and val in self.warningValues:
            self.setStyleSheet(LINEEDIT_WARNING_STYLESHEET)
            reset_stylesheet = False
        
        if self.notAllowed is not None and val in self.notAllowed:
            self.setStyleSheet(LINEEDIT_INVALID_ENTRY_STYLESHEET)
            reset_stylesheet = False
        else:
            self.valueChanged.emit(self.value())
        
        if reset_stylesheet:
            self.setStyleSheet('')

class IntLineEdit(QLineEdit):
    valueChanged = Signal(float)

    def __init__(
            self, *args, notAllowed=None, allowNegative=True, initial=None,
            readOnly=False, maximum=None, minimum=None
        ):
        QLineEdit.__init__(self, *args)
        self.notAllowed = notAllowed
        if readOnly:
            self.setReadOnly(readOnly)

        maximum = maximum if maximum is not None else np.inf
        minimum = minimum if minimum is not None else -np.inf
        self._maximum = maximum
        self._minimum = minimum
        
        self._regExp = r'\d+'
        if allowNegative:
            self._regExp = r'-?\d+'

        regExp = QRegularExpression(self._regExp)
        self.setValidator(QRegularExpressionValidator(regExp))
        self.setAlignment(Qt.AlignCenter)

        font = QFont()
        font.setPixelSize(11)
        self.setFont(font)

        self.textChanged.connect(self.emitValueChanged)
        
        if initial is not None:
            self.setValue(initial)
        else:
            self.setValue(0)    
    
    def setMaximum(self, maximum):
        self._maximum = maximum
        self.setValue(self.value())
    
    def setMinimum(self, minimum):
        self._minimum = minimum
        self.setValue(self.value())

    def castMinMax(self, value: int):
        if value > self._maximum:
            value = self._maximum
        if value < self._minimum:
            value = self._minimum
        return value
    
    def setValue(self, value: int):
        value = self.castMinMax(value)
        self.setText(str(value))

    def value(self):
        m = re.match(self._regExp, self.text())
        if m is not None:
            text = m.group(0)
            try:
                val = int(text)
            except ValueError:
                val = 0
        else:
            val = 0
        
        return self.castMinMax(val)

    def emitValueChanged(self, text):
        if not text:
            return
        
        val = self.value()
        self.setValue(val)
        if self.notAllowed is not None and val in self.notAllowed:
            self.setStyleSheet(LINEEDIT_INVALID_ENTRY_STYLESHEET)
        else:
            self.setStyleSheet('')
            self.valueChanged.emit(self.value())

class CheckboxesGroupBox(QGroupBox):
    def __init__(
            self, texts, title='', checkable=False, parent=None
        ):
        super().__init__(parent)
        
        self.setTitle(title)
        self.setCheckable(checkable)
        layout = QVBoxLayout()

        scrollLayout = QVBoxLayout()
        container = QWidget()
        scrollarea = QScrollArea()
        
        self.checkBoxes = []
        for text in texts:
            checkbox = QCheckBox(text)
            checkbox.setChecked(True)
            scrollLayout.addWidget(checkbox)
            self.checkBoxes.append(checkbox)
        
        container.setLayout(scrollLayout)
        scrollarea.setWidget(container)
        layout.addWidget(scrollarea)
        
        buttonsLayout = QHBoxLayout()
        selectAllButton = selectAllPushButton()
        selectAllButton.sigClicked.connect(self.checkAll)
        buttonsLayout.addStretch(1)
        buttonsLayout.addWidget(selectAllButton)
        layout.addLayout(buttonsLayout)
        
        self.setLayout(layout)
    
    def checkAll(self, button, checked):
        for checkBox in self.checkBoxes:
            checkBox.setChecked(checked)
            
class _metricsQGBox(QGroupBox):
    sigDelClicked = Signal(str, object)

    def __init__(
            self, desc_dict, title, favourite_funcs=None, isZstack=False,
            equations=None, addDelButton=False, delButtonMetricsDesc=None,
            parent=None, addCalcForEachZsliceToggle=False, 
            doesWarnOnUncheck=False,
            isSegm3D=False
        ):
        QGroupBox.__init__(self, parent)
        
        highlightRgba = _palettes._highlight_rgba()
        r, g, b, a = highlightRgba
        self._highlightStylesheetColor = f'rgb({r}, {g}, {b})'
        
        self._updatingCheckboxes = False
        self._parent = parent
        self.doesWarnOnUncheck = doesWarnOnUncheck
        self.scrollArea = QScrollArea()
        self.scrollAreaWidget = QWidget()
        self.favourite_funcs = favourite_funcs

        self.doNotWarn = False
        self._infoButtons = {}

        layout = QVBoxLayout()
        inner_layout = QVBoxLayout()
        self.inner_layout = inner_layout
        if delButtonMetricsDesc is None:
            delButtonMetricsDesc = []

        self.checkBoxes = []
        self.checkedState = {}
        self.metricDescriptions = desc_dict
        for metric_colname, metric_desc in desc_dict.items():
            rowLayout = QHBoxLayout()

            checkBox = QCheckBox(metric_colname)
            checkBox.setChecked(True)
            checkBox.scrollArea = self.scrollArea
            self.checkBoxes.append(checkBox)
            self.checkedState[checkBox] = True

            try:
                checkBox.equation = equations[metric_colname]
            except Exception as e:
                pass
            
            if addDelButton or metric_colname in delButtonMetricsDesc:
                delButton = delPushButton()
                delButton.setToolTip('Delete custom combined measurement')
                delButton.colname = metric_colname
                delButton.checkbox = checkBox
                delButton.clicked.connect(self.onDelClicked)
                delButton._layout = rowLayout
                rowLayout.addWidget(delButton)

            infoButton = infoPushButton()
            infoButton.setCursor(Qt.WhatsThisCursor)
            infoButton.info = metric_desc
            infoButton.colname = metric_colname
            infoButton.clicked.connect(self.showInfo)
            self._infoButtons[metric_colname] = infoButton

            rowLayout.addWidget(infoButton)
            rowLayout.addWidget(checkBox)   
            rowLayout.addStretch(1)          

            inner_layout.addLayout(rowLayout)

        self.scrollAreaWidget.setLayout(inner_layout)
        self.scrollArea.setWidget(self.scrollAreaWidget)
        layout.addWidget(self.scrollArea)

        buttonsLayout = QHBoxLayout()    
            
        buttonsLayout.addStretch(1)

        if isSegm3D:
            selectAll3DButton = selectAllPushButton(
                suffix_text_select='only 3D metrics',
                suffix_text_deselect='all 3D metrics'
            )
            selectAll3DButton.setChecked(False)
            selectAll3DButton.sigClicked.connect(self.checkAll3D)
            self.selectAll3DButton = selectAll3DButton
            buttonsLayout.addWidget(selectAll3DButton)
        
        self.selectAllButton = selectAllPushButton()
        self.selectAllButton.sigClicked.connect(self.checkAll)
        
        buttonsLayout.addWidget(self.selectAllButton)

        if favourite_funcs is not None:
            self.loadFavouritesButton = reloadPushButton(
                '  Load last selection...  '
            )
            self.loadFavouritesButton.clicked.connect(self.checkFavouriteFuncs)
            # self.checkFavouriteFuncs()
            buttonsLayout.addWidget(self.loadFavouritesButton)

        layout.addLayout(buttonsLayout)
        
        self.calcForEachZsliceToggle = None
        if addCalcForEachZsliceToggle:
            buttonsLayout = QHBoxLayout()
            self.calcForEachZsliceToggle = Toggle()
            tooltip = (
                'Calculate `cell_area` for each z-slice.\n\n'
                'The measurements will be saved in the column with name\n'
                'ending with `_zsliceN` where N is the z-slice number\n'
                '(starting from 0).'
            )
            calcForEachZsliceLabel = QClickableLabel(
                'Calculate for each z-slice'
            )
            calcForEachZsliceLabel.setToolTip(tooltip)
            self.calcForEachZsliceToggle.setToolTip(tooltip)
            buttonsLayout.addWidget(self.calcForEachZsliceToggle)
            buttonsLayout.addWidget(calcForEachZsliceLabel)
            buttonsLayout.addStretch(1) 
            layout.addLayout(buttonsLayout)
            calcForEachZsliceLabel.clicked.connect(
                partial(
                    self.toggleCalcForEachZslice, 
                    toggle=self.calcForEachZsliceToggle
                )
            )

        self.setTitle(title)
        self.setCheckable(True)
        self.setLayout(layout)
        _font = QFont()
        _font.setPixelSize(11)
        self.setFont(_font)

        self.toggled.connect(self.toggled_cb)
    
    def toggleCalcForEachZslice(self, label, toggle=None):
        if toggle is None:
            toggle = self.calcForEachZsliceToggle
        
        toggle.setChecked(not toggle.isChecked())
    
    def isCalcForEachZsliceRequested(self):
        if self.calcForEachZsliceToggle is None:
            return False
        
        return self.calcForEachZsliceToggle.isChecked()

    def updateMetricDescriptions(self, desc_dict):
        for metric_colname, infoButton in self._infoButtons.items():
            if metric_colname not in desc_dict:
                continue

            infoButton.info = desc_dict[metric_colname]
    
    def highlightCheckboxesFromSearchText(self, text):
        for checkbox in self.checkBoxes:
            highlighted = _matchesSearchText(text, checkbox.text())
            self.setCheckboxHighlighted(highlighted, checkbox)
    
    def setCheckboxHighlighted(self, highlighted, checkbox):
        if highlighted:
            checkbox.setStyleSheet(
                f'background: {self._highlightStylesheetColor}; color: black'
            )
            self.scrollArea.ensureWidgetVisible(checkbox)
        else:
            checkbox.setStyleSheet('')
    
    def onDelClicked(self):
        button = self.sender()
        button.checkbox.setChecked(False)
        self.sigDelClicked.emit(button.colname, button._layout)
    
    def toggled_cb(self, checked):
        alreadyWarnedRequired = False
        for checkbox in self.checkBoxes:
            if getattr(checkbox, 'forcedByCombined', False):
                # Input of a checked combined measurement --> stays checked
                # (see `SetMeasurementsDialog.setDisabledMetricsRequestedForCombined`)
                continue

            if self.doesWarnOnUncheck and alreadyWarnedRequired:
                checkbox.blockSignals(True)

            if not checked:
                self.checkedState[checkbox] = checkbox.isChecked()
                checkbox.setChecked(False)
            else:
                checkbox.setChecked(
                    self.checkedState[checkbox]
                )
            
            cannotBeUnchecked = (
                hasattr(checkbox, 'isRequired')
                and checkbox.isRequired
                and not checked
            )
            if not alreadyWarnedRequired:
                alreadyWarnedRequired = cannotBeUnchecked
            
            if cannotBeUnchecked and alreadyWarnedRequired:
                checkbox.setChecked(True)
            
            checkbox.blockSignals(False)

    def checkFavouriteFuncs(self, checked=True, isZstack=False):
        self.doNotWarn = True
        if self._parent is not None:
            self._parent.doNotWarn = True
        for checkBox in self.checkBoxes:
            checkBox.setChecked(False)
            for favourite_func in self.favourite_funcs:
                func_name = checkBox.text()
                if func_name.endswith(favourite_func):
                    checkBox.setChecked(True)
                    break
        self.doNotWarn = False
        if self._parent is not None:
            self._parent.doNotWarn = False

    def checkAll3D(self, button, checked):
        if self._parent is not None:
            self._parent.doNotWarn = True

        for checkBox in self.checkBoxes:
            if not checkBox.text().endswith('_3D'):
                if checked:
                    # Deselect non-3D 
                    checkBox.setChecked(False)
                continue

            checkBox.setChecked(checked)
        if self._parent is not None:
            self._parent.doNotWarn = False
        
        self.selectAllButton.sigClicked.disconnect()
        self.selectAllButton.setChecked(checked)
        self.selectAllButton.sigClicked.connect(self.checkAll)

    def checkAll(self, button, checked):
        if self._parent is not None:
            self._parent.doNotWarn = True
        for checkBox in self.checkBoxes:
            if checkBox.isHidden():
                # Deleted (e.g. combined measurement)
                continue
            checkBox.setChecked(checked)
            if not self.isChecked():
                # Restored by `toggled_cb` when the group is checked again
                self.checkedState[checkBox] = checkBox.isChecked()
        if self._parent is not None:
            self._parent.doNotWarn = False

    def selectedMetrics(self):
        """Names of the selected metrics, in display order.

        A metric is selected when its checkbox is checked and the group is
        checked. Checked metrics of an unchecked group are selected only
        when another selected measurement requires them (`isRequired`, e.g.
        the background median of an amount) or a checked combined
        measurement uses them (`forcedByCombined`).
        """
        selected = []
        for checkBox in self.checkBoxes:
            if not checkBox.isChecked() or checkBox.isHidden():
                continue
            isNeeded = (
                getattr(checkBox, 'isRequired', False)
                or getattr(checkBox, 'forcedByCombined', False)
            )
            if not self.isChecked() and not isNeeded:
                continue
            selected.append(checkBox.text())
        return selected

    def showInfo(self, checked=False):
        info_txt = self.sender().info
        msg = myMessageBox()
        msg.setWidth(600)
        msg.setIcon()
        msg.setWindowTitle(f'{self.sender().colname} info')
        msg.addText(info_txt)
        msg.addButton('   Ok   ')
        msg.exec_()

    def show(self):
        super().show()
        fw = self.inner_layout.contentsRect().width()
        sw = self.scrollArea.verticalScrollBar().sizeHint().width()
        self.minWidth = fw + sw

class channelMetricsQGBox(QGroupBox):
    sigDelClicked = Signal(str, object)
    sigCheckboxToggled = Signal(object)

    def __init__(
            self, isZstack, chName, isSegm3D, is_concat=False,
            posData=None, favourite_funcs=None,
            add_custom_metrics=False
        ):
        QGroupBox.__init__(self)
        self.chName = chName
        self.posData = posData
        self.customMetricsQGBox = None
        self.doNotWarn = False
        self.is_concat = is_concat
        isManualBackgrPresent = False
        if posData is not None:
            if posData.manualBackgroundLab is not None:
                isManualBackgrPresent = True

        layout = QVBoxLayout()
        metrics_desc, bkgr_val_desc = measurements.standard_metrics_desc(
            isZstack, chName, isSegm3D=isSegm3D, 
            isManualBackgrPresent=isManualBackgrPresent
        )

        metricsQGBox = _metricsQGBox(
            metrics_desc, 'Standard measurements',
            favourite_funcs=favourite_funcs, 
            parent=self, isZstack=isZstack,
            isSegm3D=isSegm3D
        )
        self.metricsQGBox = metricsQGBox
        
        bkgrValsQGBox = _metricsQGBox(
            bkgr_val_desc, 'Background values',
            favourite_funcs=favourite_funcs, 
            parent=self, isZstack=isZstack,
            doesWarnOnUncheck=True,
            isSegm3D=isSegm3D
        )
        self.bkgrValsQGBox = bkgrValsQGBox

        self.checkBoxes = metricsQGBox.checkBoxes.copy()
        self.checkBoxes.extend(bkgrValsQGBox.checkBoxes)

        self.uncheckAndDisableDataPrepIfPosNotPrepped(posData)
        self.uncheckAndDisableManualBkgrIfNotPresent(posData)

        self.groupboxes = [metricsQGBox, bkgrValsQGBox]

        for checkbox in metricsQGBox.checkBoxes:
            checkbox.toggled.connect(self.standardMetricToggled)
            self.standardMetricToggled(checkbox.isChecked(), checkbox=checkbox)
        
        for bkgrCheckbox in bkgrValsQGBox.checkBoxes:
            bkgrCheckbox.toggled.connect(self.backgroundMetricToggled)

        layout.addWidget(metricsQGBox)
        layout.addWidget(bkgrValsQGBox)

        items = measurements.custom_metrics_desc(
            isZstack, chName, posData=posData, isSegm3D=isSegm3D,
            return_combine=True
        )
        custom_metrics_desc, combine_metrics_desc = items

        if custom_metrics_desc:
            customMetricsQGBox = _metricsQGBox(
                custom_metrics_desc, 'Custom measurements', 
                delButtonMetricsDesc=combine_metrics_desc,
                favourite_funcs=favourite_funcs,
                isZstack=isZstack,
                isSegm3D=isSegm3D
            )
            layout.addWidget(customMetricsQGBox)
            self.checkBoxes.extend(customMetricsQGBox.checkBoxes)
            customMetricsQGBox.sigDelClicked.connect(self.onDelClicked)
            self.customMetricsQGBox = customMetricsQGBox

        self.calcForEachZsliceToggle = None
        if isZstack or add_custom_metrics:
            buttonsLayout = QHBoxLayout()
            self.calcForEachZsliceToggle = Toggle()
            tooltip = (
                'Calculate the selected measurements for each z-slice.\n\n'
                'The measurements will be saved in the column with name\n'
                'ending with `_zsliceN` where N is the z-slice number\n'
                '(starting from 0).'
            )
            calcForEachZsliceLabel = QClickableLabel(
                'Calculate for each z-slice'
            )
            calcForEachZsliceLabel.setToolTip(tooltip)
            self.calcForEachZsliceToggle.setToolTip(tooltip)
            buttonsLayout.addWidget(self.calcForEachZsliceToggle)
            buttonsLayout.addWidget(calcForEachZsliceLabel)   
            buttonsLayout.addStretch(1) 
            layout.addLayout(buttonsLayout)
            calcForEachZsliceLabel.clicked.connect(
                partial(
                    self.toggleCalcForEachZslice, 
                    toggle=self.calcForEachZsliceToggle
                )
            )
                
        
        self.setTitle(f'{chName} metrics')
        self.setCheckable(True)
        self.setLayout(layout)
        
    def updateZmode(self, isZstack, isSegm3D):
        if self.calcForEachZsliceToggle is not None:
            if isZstack:
                self.calcForEachZsliceToggle.setEnabled(True)
                self.calcForEachZsliceToggle.setChecked(False)
            else:
                self.calcForEachZsliceToggle.setEnabled(False)
                self.calcForEachZsliceToggle.setChecked(False)

        isManualBackgrPresent = False
        if self.posData is not None:
            if self.posData.manualBackgroundLab is not None:
                isManualBackgrPresent = True

        metrics_desc, bkgr_val_desc = measurements.standard_metrics_desc(
            isZstack,
            self.chName,
            isSegm3D=isSegm3D,
            isManualBackgrPresent=isManualBackgrPresent
        )
        self.metricsQGBox.updateMetricDescriptions(metrics_desc)
        self.bkgrValsQGBox.updateMetricDescriptions(bkgr_val_desc)

        if self.customMetricsQGBox is not None:
            custom_metrics_desc = measurements.custom_metrics_desc(
                isZstack,
                self.chName,
                posData=self.posData,
                isSegm3D=isSegm3D
            )
            self.customMetricsQGBox.updateMetricDescriptions(custom_metrics_desc)
    
    def toggleCalcForEachZslice(self, label, toggle=None):
        if toggle is None:
            toggle = self.calcForEachZsliceToggle

        toggle.setChecked(not toggle.isChecked())

    def isCalcForEachZsliceRequested(self):
        if self.calcForEachZsliceToggle is None:
            return False

        return self.calcForEachZsliceToggle.isChecked()

    def subGroupboxes(self):
        """Standard, background and (if present) custom measurements groups"""
        groupboxes = list(self.groupboxes)
        customMetricsQGBox = getattr(self, 'customMetricsQGBox', None)
        if customMetricsQGBox is not None:
            groupboxes.append(customMetricsQGBox)
        return groupboxes

    def selectedMetrics(self):
        """Names of the selected metrics of this channel, in display order.

        Nothing is selected when the channel group is unchecked. Otherwise
        see `_metricsQGBox.selectedMetrics` for each sub-group (checkboxes
        left checked in an unchecked sub-group are not selected).
        """
        if not self.isChecked():
            return []

        selected = []
        for groupbox in self.subGroupboxes():
            selected.extend(groupbox.selectedMetrics())
        return selected

    def uncheckAndDisableDataPrepIfPosNotPrepped(self, posData):
        # Uncheck and disable dataprep metrics if pos is not prepped
        if posData is None:
            return

        if posData.isBkgrROIpresent():
            return

        for checkbox in self.checkBoxes:
            if checkbox.text().find('dataPrep') == -1:
                continue

            checkbox.setChecked(False)
            checkbox.isDataPrepDisabled = True
    
    def uncheckAndDisableManualBkgrIfNotPresent(self, posData):
        # Uncheck and disable dataprep metrics if pos is not prepped
        if posData is None:
            return

        if posData.manualBackgroundLab is not None:
            return

        for checkbox in self.checkBoxes:
            if checkbox.text().find('manualBkgr') == -1:
                continue

            checkbox.setChecked(False)
            checkbox.isManualBkgrDisabled = True
    
    def _warnDataPrepCannotBeChecked(self):
        if self.doNotWarn:
            return
        txt = html_utils.paragraph("""
            <b>Data prep measurements cannot be saved</b> because you did 
            not select any background ROI at the data prep step.<br><br>

            You can read more details about data prep metrics by clicking 
            on the info button besides the measurement's name.<br><br>

            Thank you for you patience!
        """)
        msg = myMessageBox(showCentered=False)
        msg.warning(self, 'Metric cannot be saved', txt)
    
    def _warnManualBkgrCannotBeChecked(self):
        if self.doNotWarn:
            return
        txt = html_utils.paragraph("""
            <b>Measurements requiring manual background cannot be saved</b> because you did not setup any manual background ROI in the GUI.<br><br>

            You can read more details about manual background metrics by clicking 
            on the info button besides the measurement's name.<br><br>

            Thank you for you patience!
        """)
        msg = myMessageBox(showCentered=False)
        msg.warning(self, 'Metric cannot be saved', txt)

    def standardMetricToggled(self, checked, checkbox=None):
        """Method called when a check-box is toggled. It performs the following 
        actions:
            1. If the user try to check a data prep measurement, such as 
            dataPrep_amount, and this cannot be saved (checkbox has the attr 
            `isDataPrepDisabled`) then it warns and explains why it cannot be saved
            2. Make sure that background value median is checked if the user 
            requires amount or concentration metric.
            3. Do not allow unchecking background value median and explain why.

        Parameters
        ----------
        checked : bool
            State of the checkbox toggled
        checkbox : QtWidgets.QCheckBox, optional
            The checkbox that has been toggled. Default is None. If None 
            use `self.sender()`
        """        
        if self.is_concat:
            return
        
        if checkbox is None:
            checkbox = self.sender()

        if hasattr(checkbox, 'isDataPrepDisabled'):
            # Warn that user cannot check data prep metrics and uncheck it
            if not checkbox.isChecked():
                return
            checkbox.setChecked(False)
            self._warnDataPrepCannotBeChecked()
            return
        
        if hasattr(checkbox, 'isManualBkgrDisabled'):
            # Warn that user cannot check data prep metrics and uncheck it
            if not checkbox.isChecked():
                return
            checkbox.setChecked(False)
            self._warnManualBkgrCannotBeChecked()
            return

        self.sigCheckboxToggled.emit(checkbox)
        if checkbox.text().find('amount_') == -1:
            return
        pattern = r'amount_([A-Za-z]+)(_?[A-Za-z0-9]*)'
        repl = r'\g<1>_bkgrVal_median\g<2>'
        bkgrValMetric = s1 = re.sub(pattern, repl, checkbox.text())
        for bkgrCheckbox in self.groupboxes[1].checkBoxes:
            if bkgrCheckbox.text() == bkgrValMetric:
                break
        else:
            # Make sure to not check for similarly named custom metrics
            return
        
        if checked:
            if not bkgrCheckbox.isChecked():
                # Checked only because it is required --> uncheck it again
                # when it is not required anymore
                bkgrCheckbox.uncheckWhenNotRequired = True
            bkgrCheckbox.isRequired = True
            bkgrCheckbox.setChecked(True)
        else:
            bkgrCheckbox.setDisabled(False)
            bkgrCheckbox.isRequired = False
            bkgrValsQGBox = self.groupboxes[1]
            uncheck = (
                getattr(bkgrCheckbox, 'uncheckWhenNotRequired', False)
                or not bkgrValsQGBox.isChecked()
            )
            bkgrCheckbox.uncheckWhenNotRequired = False
            if uncheck:
                # The user unchecked it (or its group) while it was
                # required --> do not keep it checked
                bkgrCheckbox.setChecked(False)
                if not bkgrValsQGBox.isChecked():
                    bkgrValsQGBox.checkedState[bkgrCheckbox] = False
    
    def backgroundMetricToggled(self, checked):
        """Method called when a checkbox of a background metric is toggled.
        Check if the background value is required and explain why it cannot be 
        unchecked.

        Parameters
        ----------
        checked : bool
            State of the checkbox toggled
        """
        if self.is_concat:
            return
        
        checkbox = self.sender()
        if not getattr(checkbox, 'isRequired', False):
            # Toggled while not required --> the state is the user's choice
            checkbox.uncheckWhenNotRequired = False
            return

        if checkbox.isChecked():
            return

        checkbox.setChecked(True)
        # The user wanted it unchecked --> uncheck it when the measurement
        # requiring it is unchecked
        checkbox.uncheckWhenNotRequired = True
        if self.doNotWarn:
            return

        txt = html_utils.paragraph("""
            <b>This background value cannot be unchecked</b> because it is required 
            by the <code>_amount</code> and <code>_concentration</code> measurements 
            that you requested to save.<br><br>

            Thank you for you patience!
        """)
        msg = myMessageBox(showCentered=False)
        msg.warning(self, 'Background value required', txt)
    
    def onDelClicked(self, colname_to_del, hlayout):
        self.sigDelClicked.emit(colname_to_del, hlayout)
    
    def checkFavouriteFuncs(self):
        self.doNotWarn = True
        for groupbox in self.groupboxes:
            groupbox.checkFavouriteFuncs()
        self.doNotWarn = False

class PixelSizeGroupbox(QGroupBox):
    sigValueChanged = Signal(float, float, float)
    sigReset = Signal()
    
    def __init__(self, parent=None):
        super().__init__('Pixel size', parent)
        
        mainLayout = QGridLayout()
        
        row = 0
        label = QLabel('Pixel width (μm): ')
        self.pixelWidthWidget = FloatLineEdit(initial=1.0)
        mainLayout.addWidget(label, row, 0)
        mainLayout.addWidget(self.pixelWidthWidget, row, 1)
        
        row += 1
        label = QLabel('Pixel height (μm): ')
        self.pixelHeightWidget = FloatLineEdit(initial=1.0)
        mainLayout.addWidget(label, row, 0)
        mainLayout.addWidget(self.pixelHeightWidget, row, 1)
        
        row += 1
        label = QLabel('Voxel depth (μm): ')
        self.voxelDepthWidget = FloatLineEdit(initial=1.0)
        mainLayout.addWidget(label, row, 0)
        mainLayout.addWidget(self.voxelDepthWidget, row, 1)
        
        row += 1
        resetButton = reloadPushButton('Reset')
        mainLayout.addWidget(
            resetButton, row, 1, alignment=Qt.AlignRight
        )
        
        row += 1
        mainLayout.addWidget(QHLine(), row, 0, 1, 2)
        
        mainLayout.setColumnStretch(0, 0)
        mainLayout.setColumnStretch(1, 1)

        self.setLayout(mainLayout)
        
        self.pixelWidthWidget.valueChanged.connect(self.emitValueChanged)
        self.pixelHeightWidget.valueChanged.connect(self.emitValueChanged)
        self.voxelDepthWidget.valueChanged.connect(self.emitValueChanged)
        resetButton.clicked.connect(self.emitReset)
    
    def emitReset(self):
        self.sigReset.emit()
    
    def emitValueChanged(self, value):
        PhysicalSizeX = self.pixelWidthWidget.value()
        PhysicalSizeY = self.pixelHeightWidget.value()
        PhysicalSizeZ = self.voxelDepthWidget.value()
        self.sigValueChanged.emit(PhysicalSizeX, PhysicalSizeY, PhysicalSizeZ)

class objPropsQGBox(QGroupBox):
    def __init__(self, parent=None):
        QGroupBox.__init__(self, 'Properties', parent)

        mainLayout = QGridLayout()

        row = 0
        label = QLabel('Object ID: ')
        self.idSB = IntLineEdit()
        mainLayout.addWidget(label, row, 0)
        mainLayout.addWidget(self.idSB, row, 1)

        row += 1
        mainLayout.addWidget(QHLine(), row, 0, 1, 2)

        row += 1
        self.notExistingIDLabel = QLabel()
        self.notExistingIDLabel.setStyleSheet(
            'font-size:11px; color: rgb(255, 0, 0);'
        )
        mainLayout.addWidget(
            self.notExistingIDLabel, row, 0, 1, 2, alignment=Qt.AlignCenter
        )

        row += 1
        label = QLabel('Area (pixel): ')
        self.cellAreaPxlSB = IntLineEdit(readOnly=True)
        mainLayout.addWidget(label, row, 0)
        mainLayout.addWidget(self.cellAreaPxlSB, row, 1)

        row += 1
        label = QLabel('Area (<span>&#181;</span>m<sup>2</sup>): ')
        self.cellAreaUm2DSB = FloatLineEdit(readOnly=True)
        mainLayout.addWidget(label, row, 0)
        mainLayout.addWidget(self.cellAreaUm2DSB, row, 1)

        row += 1
        mainLayout.addWidget(QHLine(), row, 0, 1, 2)

        row += 1
        label = QLabel('Rotational volume (voxel): ')
        self.cellVolVoxSB = IntLineEdit(readOnly=True)
        mainLayout.addWidget(label, row, 0)
        mainLayout.addWidget(self.cellVolVoxSB, row, 1)

        row += 1
        label = QLabel('3D volume (voxel): ')
        self.cellVolVox3D_SB = IntLineEdit(readOnly=True)
        self.cellVolVox3D_SB.label = label
        mainLayout.addWidget(label, row, 0)
        mainLayout.addWidget(self.cellVolVox3D_SB, row, 1)

        row += 1
        label = QLabel('Rotational volume (fl): ')
        self.cellVolFlDSB = FloatLineEdit(readOnly=True)
        mainLayout.addWidget(label, row, 0)
        mainLayout.addWidget(self.cellVolFlDSB, row, 1)

        row += 1
        label = QLabel('3D volume (fl): ')
        self.cellVolFl3D_DSB = FloatLineEdit(readOnly=True)
        self.cellVolFl3D_DSB.label = label
        mainLayout.addWidget(label, row, 0)
        mainLayout.addWidget(self.cellVolFl3D_DSB, row, 1)

        row += 1
        mainLayout.addWidget(QHLine(), row, 0, 1, 2)

        row += 1
        label = QLabel('Solidity: ')
        self.solidityDSB = FloatLineEdit(readOnly=True)
        self.solidityDSB.setMaximum(1)
        mainLayout.addWidget(label, row, 0)
        mainLayout.addWidget(self.solidityDSB, row, 1)

        row += 1
        label = QLabel('Elongation: ')
        self.elongationDSB = FloatLineEdit(readOnly=True)
        mainLayout.addWidget(label, row, 0)
        mainLayout.addWidget(self.elongationDSB, row, 1)

        row += 1
        mainLayout.addWidget(QHLine(), row, 0, 1, 2)

        row += 1
        propsNames = measurements.get_props_names()[1:]
        self.additionalPropsCombobox = QComboBox()
        self.additionalPropsCombobox.addItems(propsNames)
        self.additionalPropsCombobox.indicator = FloatLineEdit(readOnly=True)
        mainLayout.addWidget(self.additionalPropsCombobox, row, 0)
        mainLayout.addWidget(self.additionalPropsCombobox.indicator, row, 1)

        row += 1
        mainLayout.addWidget(QHLine(), row, 0, 1, 2)
        
        mainLayout.setColumnStretch(0, 0)
        mainLayout.setColumnStretch(1, 1)

        self.setLayout(mainLayout)

class objIntesityMeasurQGBox(QGroupBox):
    def __init__(self, parent=None):
        QGroupBox.__init__(self, 'Intensity measurements', parent)

        mainLayout = QGridLayout()

        row = 0
        label = QLabel('Raw intensity measurements')

        row += 1
        label = QLabel('Channel: ')
        self.channelCombobox = QComboBox()
        self.channelCombobox.addItem('placeholderlong')
        mainLayout.addWidget(label, row, 0)
        mainLayout.addWidget(self.channelCombobox, row, 1)

        row += 1
        label = QLabel('Minimum: ')
        self.minimumDSB = FloatLineEdit(readOnly=True)
        mainLayout.addWidget(label, row, 0)
        mainLayout.addWidget(self.minimumDSB, row, 1)

        row += 1
        label = QLabel('Maximum: ')
        self.maximumDSB = FloatLineEdit(readOnly=True)
        mainLayout.addWidget(label, row, 0)
        mainLayout.addWidget(self.maximumDSB, row, 1)

        row += 1
        label = QLabel('Mean: ')
        self.meanDSB = FloatLineEdit(readOnly=True)
        mainLayout.addWidget(label, row, 0)
        mainLayout.addWidget(self.meanDSB, row, 1)

        row += 1
        label = QLabel('Median: ')
        self.medianDSB = FloatLineEdit(readOnly=True)
        mainLayout.addWidget(label, row, 0)
        mainLayout.addWidget(self.medianDSB, row, 1)

        row += 1
        metricsDesc = measurements._get_metrics_names()
        metricsFunc, _ = measurements.standard_metrics_func()
        items = list(set([metricsDesc[key] for key in metricsFunc.keys()]))
        items.append('Concentration')
        items.sort()
        nameFuncDict = {}
        for name, desc in metricsDesc.items():
            if name.find('_dataPrepBkgr')!=-1 or  name.find('_manualBkgr')!=-1:
                # Skip dataPrepBkgr and manualBkgr since in the dock widget 
                # we display only autoBkgr metrics
                continue
            if name.startswith('concentration_'):
                # We use amount function because dividing by volume is taken 
                # care in the GUI
                name = 'amount_autoBkgr'
            nameFuncDict[desc] = metricsFunc[name]

        funcionCombobox = QComboBox()
        funcionCombobox.addItems(items)
        self.additionalMeasCombobox = funcionCombobox
        self.additionalMeasCombobox.indicator = FloatLineEdit(readOnly=True)
        self.additionalMeasCombobox.functions = nameFuncDict
        mainLayout.addWidget(funcionCombobox, row, 0)
        mainLayout.addWidget(self.additionalMeasCombobox.indicator, row, 1)

        self.setLayout(mainLayout)

    def addChannels(self, channels):
        self.channelCombobox.clear()
        self.channelCombobox.addItems(channels)

class guiTabControl(QTabWidget):
    def __init__(self, *args):
        super().__init__(args[0])

        self._defaultPixelSize = None
        
        self.propsTab = QScrollArea(self)

        container = QWidget()
        layout = QVBoxLayout()

        self.pixelSizeQGBox = PixelSizeGroupbox(parent=self.propsTab)
        self.propsQGBox = objPropsQGBox(parent=self.propsTab)
        self.intensMeasurQGBox = objIntesityMeasurQGBox(parent=self.propsTab)

        self.highlightCheckbox = QCheckBox('Highlight objects on mouse hover')
        self.highlightCheckbox.setChecked(False)
        
        self.highlightSearchedCheckbox = QCheckBox('Highlight searched object')
        self.highlightSearchedCheckbox.setChecked(True)

        highlightLayout = QHBoxLayout()
        highlightLayout.addWidget(self.highlightCheckbox)
        highlightLayout.addStretch(1)
        highlightLayout.addWidget(QLabel('|'))
        highlightLayout.addStretch(1)
        highlightLayout.addWidget(self.highlightSearchedCheckbox)
        
        layout.addLayout(highlightLayout)
        layout.addWidget(self.pixelSizeQGBox)
        layout.addWidget(self.propsQGBox)
        layout.addWidget(self.intensMeasurQGBox)  
        layout.addStretch(1)     
        container.setLayout(layout)

        self.propsTab.setWidgetResizable(True)
        self.propsTab.setWidget(container)
        self.addTab(self.propsTab, 'Measurements')
        
        self.pixelSizeQGBox.sigValueChanged.connect(self.pixelSizeChanged)
        self.pixelSizeQGBox.sigReset.connect(self.resetPixelSize)
    
    def addChannels(self, channels):
        self.intensMeasurQGBox.addChannels(channels)
    
    def resetPixelSize(self):
        if self._defaultPixelSize is None:
            return
        
        self.initPixelSize(*self._defaultPixelSize)
    
    def initPixelSize(self, PhysicalSizeX, PhysicalSizeY, PhysicalSizeZ):
        self.pixelSizeQGBox.pixelWidthWidget.setValue(PhysicalSizeX)
        self.pixelSizeQGBox.pixelHeightWidget.setValue(PhysicalSizeY)
        self.pixelSizeQGBox.voxelDepthWidget.setValue(PhysicalSizeZ)
        self._defaultPixelSize = (PhysicalSizeX, PhysicalSizeY, PhysicalSizeZ)
    
    def pixelSizeChanged(self, PhysicalSizeX, PhysicalSizeY, PhysicalSizeZ):
        propsQGBox = self.propsQGBox
        yx_pxl_to_um2 = PhysicalSizeY*PhysicalSizeX
        vox_rot_to_fl = float(PhysicalSizeY)*pow(float(PhysicalSizeX), 2)
        vox_3D_to_fl = PhysicalSizeZ*PhysicalSizeY*PhysicalSizeX
        
        area_pxl = propsQGBox.cellAreaPxlSB.value()
        area_um2 = area_pxl*yx_pxl_to_um2
        propsQGBox.cellAreaUm2DSB.setValue(area_um2)
        
        vol_rot_vox = propsQGBox.cellVolVoxSB.value()
        vol_rot_fl = vol_rot_vox*vox_rot_to_fl
        propsQGBox.cellVolFlDSB.setValue(vol_rot_fl)
        
        vol_3D_vox = propsQGBox.cellVolVox3D_SB.value()
        vol_3D_fl = vol_3D_vox*vox_3D_to_fl
        propsQGBox.cellVolFl3D_DSB.setValue(vol_3D_fl)
        

class expandCollapseButton(PushButton):
    sigClicked = Signal()

    def __init__(self, parent=None, **kwargs):
        super().__init__(parent, **kwargs)
        self.setIcon(QIcon(":expand.svg"))
        self.setFlat(True)
        self.installEventFilter(self)
        self.isExpand = True
        self.clicked.connect(self.buttonClicked)

    def buttonClicked(self, checked=False):
        if self.isExpand:
            self.setIcon(QIcon(":collapse.svg"))
            self.isExpand = False
            if self.text():
                self.setText(self.text().replace('Hide', 'Show'))
        else:
            self.setIcon(QIcon(":expand.svg"))
            self.isExpand = True
            if self.text():
                self.setText(self.text().replace('Show', 'Hide'))
        self.sigClicked.emit()

    def eventFilter(self, object, event):
        if event.type() == QtScoped.QEventTypeAttribute('HoverEnter'):
            self.setFlat(False)
        elif event.type() == QtScoped.QEventTypeAttribute('HoverLeave'):
            self.setFlat(True)
        return False

class view_visualcpp_screenshot(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout()

        self.setWindowTitle('Visual Studio Builld Tools installation')

        pixmap = QPixmap(':visualcpp.png')
        label = QLabel()
        label.setPixmap(pixmap)

        layout.addWidget(label)
        self.setLayout(layout)

class PolyLineROI(pg.PolyLineROI):
    def __init__(self, positions, closed=False, pos=None, **args):
        super().__init__(positions, closed, pos, **args)

class BaseGradientEditorItemImage(pg.GradientEditorItem):
    def __init__(self, *args, **kargs):
        super().__init__(*args, **kargs)
    
    def restoreState(self, state):
        pg.graphicsItems.GradientEditorItem.Gradients = GradientsImage
        return super().restoreState(state)

class MouseCursor(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._x = None
        self._y = None
        self.setMouseTracking(True)
    
    def mouseMoveEvent(self, event) -> None:
        self.move(event.pos())
        self.update()
        return super().mouseMoveEvent(event)
    
    # def drawAtPos(self, x, y):
    #     self._x = x
    #     self._y = y
    #     self.update()
    
    def paintEvent(self, event) -> None:
        p = QPainter(self)
        # p.setPen(QPen(QColor(0,0,0)))
        # p.setBrush(QBrush(QColor(70,70,70,200)))
        p.drawLine(0,0,200,0)
        p.end()

class BaseGradientEditorItemLabels(pg.GradientEditorItem):
    def __init__(self, *args, **kargs):
        super().__init__(*args, **kargs)
    
    def restoreState(self, state):
        pg.graphicsItems.GradientEditorItem.Gradients = GradientsLabels
        return super().restoreState(state)

class baseHistogramLUTitem(pg.HistogramLUTItem):
    sigAddColormap = Signal(object, str)
    sigRescaleIntes = Signal(object)
    sigGradientChanged = Signal(object)

    def __init__(self, name='image', axisLabel='', parent=None, **kwargs):
        pg.GradientEditorItem = BaseGradientEditorItemLabels

        super().__init__(**kwargs)

        self._defaultState = super().saveState()
        self.labelStyle = {'color': '#ffffff', 'font-size': '11px'}

        if axisLabel:
            self.setAxisLabel(axisLabel)

        self.cmaps = cmaps
        self._parent = parent
        self.name = name

        _window_stacking.set_window_flags_on_top(
            self.gradient.colorDialog, Qt.Dialog, parent=parent
        )
        self.gradient.colorDialog.accepted.disconnect()
        self.gradient.colorDialog.accepted.connect(self.tickColorAccepted)

        self.isInverted = False
        self.lastGradientName = 'grey'
        self.lastGradient = Gradients['grey']

        # Colormaps picked in the LUT menu (pyqtgraph `ColorMapMenu`, also
        # in pyqtgraph 0.13.7) go through `colorMapMenuClicked`
        colorMapTriggered = getattr(
            self.gradient.menu, 'sigColorMapTriggered', None
        )
        if colorMapTriggered is not None:
            try:
                colorMapTriggered.disconnect(self.gradient.colorMapMenuClicked)
            except (TypeError, RuntimeError):
                # Not connected: keep pyqtgraph's own handling
                pass
            else:
                colorMapTriggered.connect(self.colorMapMenuClicked)

        for action in self.gradient.menu.actions():
            if action.text() == 'HSV':
                HSV_action = action
            elif action.text() == 'RGB':
                RGB_ation = action
        self.gradient.menu.removeAction(HSV_action)
        self.gradient.menu.removeAction(RGB_ation)
        
        # Rescale intensities (LUT)
        rescaleIntensMenu = self.gradient.menu.addMenu(
            'Rescale intensities (LUT)'
        )
        rescaleActionGroup = QActionGroup(self)
        rescaleActionGroup.setExclusive(True)
        
        self.rescaleEach2DimgAction = QAction(
            'Rescale each 2D image', rescaleIntensMenu
        )
        self.rescaleEach2DimgAction.setCheckable(True)
        self.rescaleEach2DimgAction.setChecked(True)
        rescaleActionGroup.addAction(self.rescaleEach2DimgAction)
        rescaleIntensMenu.addAction(self.rescaleEach2DimgAction)
        
        self.rescaleAcrossZstackAction = QAction(
            'Rescale across z-stack', rescaleIntensMenu
        )
        self.rescaleAcrossZstackAction.setCheckable(True)
        self.rescaleAcrossZstackAction.setChecked(False)
        rescaleActionGroup.addAction(self.rescaleAcrossZstackAction)
        rescaleIntensMenu.addAction(self.rescaleAcrossZstackAction)
        
        self.rescaleAcrossTimeAction = QAction(
            'Rescale across time frames', rescaleIntensMenu
        )
        self.rescaleAcrossTimeAction.setCheckable(True)
        self.rescaleAcrossTimeAction.setChecked(False)
        rescaleActionGroup.addAction(self.rescaleAcrossTimeAction)
        rescaleIntensMenu.addAction(self.rescaleAcrossTimeAction)
        
        self.customRescaleAction = QAction(
            'Choose custom levels...', rescaleIntensMenu
        )
        self.customRescaleAction.setCheckable(True)
        rescaleActionGroup.addAction(self.customRescaleAction)
        rescaleIntensMenu.addAction(self.customRescaleAction)
        
        self.doNotRescaleAction = QAction(
            'Do no rescale, display raw image', rescaleIntensMenu
        )
        self.doNotRescaleAction.setCheckable(True)
        rescaleActionGroup.addAction(self.doNotRescaleAction)
        rescaleIntensMenu.addAction(self.doNotRescaleAction)
        
        self.rescaleActionGroup = rescaleActionGroup
        rescaleActionGroup.triggered.connect(self.rescaleActionTriggered)

        # Add custom colormap action
        self.customCmapsMenu = self.gradient.menu.addMenu('Custom colormaps')
        self.customCmapsMenu.aboutToShow.connect(self.onShowCustomCmapsMenu)
        self.customCmapsMenu.triggered.connect(self.customCmapsMenuTriggered)
        
        self.saveColormapAction = QAction(
            'Save current colormap...', self
        )
        self.gradient.menu.addAction(self.saveColormapAction)
        self.saveColormapAction.triggered.connect(
            self.saveColormap
        )

        self.addCustomGradients()

        # Set inverted gradients for invert bw action
        self.addInvertedColorMaps()

        self.gradient.menu.addSeparator()

        # hide histogram tool
        self.vb.hide()
        
        # Disable moving the axis up and down
        self.axis.unlinkFromView()

        # Disable histogram default context Menu event
        self.vb.raiseContextMenu = lambda x: None
    
    def rescaleActionTriggered(self, action):
        self.sigRescaleIntes.emit(action)
    
    def onShowCustomCmapsMenu(self):
        self.customCmapsMenu.show()
        
    def gradientChanged(self):
        super().gradientChanged()
        self.sigGradientChanged.emit(self)
    
    def customCmapsMenuTriggered(self, action):
        cmap = action.cmap
        self.gradient.colorMapMenuClicked(cmap)
        self.gradient.showTicks(True)
        self.allowAddingShownTicks()

    def colorMapMenuClicked(self, cmap):
        """Colormap `cmap` picked in the LUT menu
        (`ColorMapMenu.sigColorMapTriggered`, connected instead of the
        gradient's own `colorMapMenuClicked`). For colormaps that are not
        preset gradients pyqtgraph hides the ticks (one per colormap
        position) only after `setColorMap` emitted
        `sigGradientChangeFinished`: emit it again once they are hidden, so
        that the slots saving the LUT save hidden ticks."""
        self.gradient.colorMapMenuClicked(cmap)
        if str(cmap.name).startswith('preset-gradient:'):
            self.allowAddingShownTicks()
            return
        self.gradient.sigGradientChangeFinished.emit(self.gradient)

    def allowAddingShownTicks(self):
        """Allow adding ticks (clicking the gradient) when its ticks are
        shown. pyqtgraph's `showTicks(False)` backs up `allowAdd` once per
        tick (i.e. False from the second tick on), so its `showTicks(True)`
        never allows adding ticks again after a colormap with hidden
        ticks."""
        ticks = list(self.gradient.ticks)
        if ticks and ticks[0].isVisibleTo(self.gradient):
            self.gradient.allowAdd = True
    
    def setAxisLabel(self, text):
        self.labelText = text
        self.axis.setLabel(text, **self.labelStyle)
    
    def updateAxisLabel(self):
        text = self.axis.label.toPlainText()
        if not text:
            return
        self.setAxisLabel(text)
    
    def setGradient(self, gradient):
        self.gradient.restoreState(gradient)
        self.lastGradient = gradient
        self.allowAddingShownTicks()
    
    def colormapClicked(self, checked=False, name=None):
        name = self.sender().name
        self.lastGradientName = name
        if self.isInverted:
            self.setGradient(self.invertedGradients[name])
        else:
            self.setGradient(Gradients[name])

    def sortTicks(self, ticks):
        sortedTicks = sorted(ticks, key=operator.itemgetter(0))
        return sortedTicks
    
    def resetState(self):
        self.restoreState(self._defaultState)
    
    def getInvertedGradients(self):
        invertedGradients = {}
        for name, gradient in Gradients.items():
            ticks = gradient['ticks']
            sortedTicks = self.sortTicks(ticks)
            if name in nonInvertibleCmaps:
                invertedColors = sortedTicks
            else:
                invertedColors = [
                    (t[0], ti[1]) 
                    for t, ti in zip(sortedTicks, sortedTicks[::-1])
                ]
            invertedGradient = {}
            invertedGradient['ticks'] = invertedColors
            invertedGradient['mode'] = gradient['mode']
            invertedGradients[name] = invertedGradient
        return invertedGradients
    
    def addInvertedColorMaps(self):
        self.invertedGradients = self.getInvertedGradients()
        for action in self.gradient.menu.actions():
            if not hasattr(action, 'name'):
                continue
            
            if action.name not in self.cmaps:
                continue
            
            action.triggered.disconnect()
            action.triggered.connect(self.colormapClicked)

            px = QPixmap(100, 15)
            p = QPainter(px)
            invertedGradient = self.invertedGradients[action.name]
            qtGradient = QLinearGradient(QPointF(0,0), QPointF(100,0))
            ticks = self.sortTicks(invertedGradient['ticks'])
            qtGradient.setStops([(x, QColor(*color)) for x,color in ticks])
            brush = QBrush(qtGradient)
            p.fillRect(QRect(0, 0, 100, 15), brush)
            p.end()
            widget = action.defaultWidget()
            hbox = widget.layout()
            rectLabelWidget = QLabel()
            rectLabelWidget.setPixmap(px)
            hbox.addWidget(rectLabelWidget)
            rectLabelWidget.hide()
    
    def setInvertedColorMaps(self, inverted):
        if inverted:
            showIdx = 2
            hideIdx = 1
            self.labelStyle['color'] = '#000000'
        else:
            showIdx = 1
            hideIdx = 2
            self.labelStyle['color'] = '#ffffff'
        
        for action in self.gradient.menu.actions():
            if not hasattr(action, 'name'):
                continue
            
            if action.name not in self.cmaps:
                continue

            widget = action.defaultWidget()
            hbox = widget.layout()
            hideCmapRect = hbox.itemAt(hideIdx).widget()
            showCmapRect = hbox.itemAt(showIdx).widget()
            hideCmapRect.hide()
            showCmapRect.show()
        
        self.updateAxisLabel()
        self.isInverted = inverted
    
    def invertGradient(self, gradient):
        ticks = gradient['ticks']
        sortedTicks = self.sortTicks(ticks)
        invertedColors = [
            (t[0], ti[1]) 
            for t, ti in zip(sortedTicks, sortedTicks[::-1])
        ]
        invertedGradient = {}
        invertedGradient['ticks'] = invertedColors
        invertedGradient['mode'] = gradient['mode']
        if 'ticksVisible' in gradient:
            # E.g., colormaps with hidden ticks (`colorMapMenuClicked`)
            invertedGradient['ticksVisible'] = gradient['ticksVisible']
        return invertedGradient
    
    def invertCurrentColormap(self, inverted, debug=False):
        self.setGradient(self.invertGradient(self.lastGradient))
    
    def addCustomGradient(self, gradient_name, gradient_ticks, restore=True):
        self.originalLength = self.gradient.length
        self.gradient.length = 100
        if restore:
            self.gradient.restoreState(gradient_ticks)
        gradient = self.gradient.getGradient()
        action = CustomGradientMenuAction(gradient, gradient_name, self.gradient)
        # action.triggered.connect(self.gradient.contextMenuClicked)
        action.delButton.clicked.connect(self.removeCustomGradient)
        action.cmap = colors.pg_ticks_to_colormap(gradient_ticks['ticks'])
        # self.gradient.menu.insertAction(self.saveColormapAction, action)
        self.customCmapsMenu.addAction(action)
        self.gradient.length = self.originalLength
        GradientsImage[gradient_name] = gradient_ticks
    
    def removeCustomGradient(self):
        button = self.sender()
        action = button.action
        self.customCmapsMenu.removeAction(action)
        cp = config.ConfigParser()
        cp.read(custom_cmaps_filepath)
        cp.remove_section(f'image.{action.name}')
        with open(custom_cmaps_filepath, mode='w') as file:
            cp.write(file)
    
    def addCustomGradients(self):
        try:
            CustomGradients = getCustomGradients(name='image')
            if not CustomGradients:
                return
            for gradient_name, gradient_ticks in CustomGradients.items():
                self.addCustomGradient(gradient_name, gradient_ticks)
        except Exception as e:
            printl(traceback.format_exc())
            pass
    
    def _askNameColormap(self):
        inputWin = apps.QInput(parent=self._parent, title='Colormap name')
        inputWin.askText('Insert a name for the colormap: ', allowEmpty=False)
        if inputWin.cancel:
            return
        cmapName = inputWin.answer
        return cmapName
    
    def saveColormap(self):
        cmapName = self._askNameColormap()
        if cmapName is None:
            return
        
        cp = config.ConfigParser()
        if os.path.exists(custom_cmaps_filepath):
            cp.read(custom_cmaps_filepath)
        
        SECTION = f'{self.name}.{cmapName}'
        cp[SECTION] = {}

        # gradient_ticks = []
        state = self.gradient.saveState()
        for key, value in state.items():
            if key != 'ticks':
                continue
            for t, tick in enumerate(value):
                pos, rgb = tick
                # gradient_ticks.append((pos, rgb))
                rgb = ','.join([str(c) for c in rgb])
                val = f'{pos},{rgb}'
                cp[SECTION][f'tick_{t}_pos_rgb'] = val
        
        with open(custom_cmaps_filepath, mode='w') as file:
            cp.write(file)
        
        self.addCustomGradient(cmapName, state, restore=False)
    
    def tickColorAccepted(self):
        self.gradient.currentColorAccepted()
        # self.sigTickColorAccepted.emit(self.gradient.colorDialog.color().getRgb())
    
    def setRescaleIntensitiesHow(self, how):
        for action in self.rescaleActionGroup.actions():
            if action.text() == how:
                action.setChecked(True)
                return
    
    def setColormap(
            self, 
            cmap: colors.AcdcColorMap
        ) -> None:
        if isinstance(cmap, str):
            self.gradient.loadPreset(cmap)
            return
        
        lut = []
        for color in cmap:
            qcolor = pg.mkColor(color)
            rgba_float = qcolor.getRgbF()
            rgba_uint = [int(c*255) for c in rgba_float]
            lut.append(rgba_uint)
        
        ncolors = len(lut)
        positions = np.linspace(0, 1, len(lut))
        state = {
            "mode": "rgb",
            "ticks": [
                (float(pos), tuple(color))
                for pos, color in zip(positions, lut)
            ]
        }
        
        self.gradient.restoreState(state)

class ROI(pg.ROI):
    def __init__(
            self, pos, size=pg.Point(1, 1), angle=0, invertible=False, 
            maxBounds=None, snapSize=1, scaleSnap=False, translateSnap=False, 
            rotateSnap=False, parent=None, pen=None, hoverPen=None, 
            handlePen=None, handleHoverPen=None, movable=True, rotatable=True, 
            resizable=True, removable=False, aspectLocked=False
        ):
        super().__init__(
            pos, size, angle, invertible, maxBounds, snapSize, scaleSnap, 
            translateSnap, rotateSnap, parent, pen, hoverPen, handlePen, 
            handleHoverPen, movable, rotatable, resizable, removable, 
            aspectLocked
        )
    
    def slice(self, zRange=None, tRange=None):
        x0, y0 = [int(round(c)) for c in self.pos()]
        w, h = [int(round(c)) for c in self.size()]
        xmin, xmax = x0, x0+w
        if xmin > xmax:
            xmin, xmax = xmax, xmin
        ymin, ymax = y0, y0+h
        if ymin > ymax:
            ymin, ymax = ymax, ymin
        if zRange is not None:
            zmin, zmax = zRange
            _slice = (slice(zmin, zmax), slice(ymin, ymax), slice(xmin, xmax))
        else:
            _slice = (slice(ymin, ymax), slice(xmin, xmax))
        if tRange is not None:
            tmin, tmax = tRange
            _slice = (slice(tmin, tmax), *_slice)
        return _slice

    def bbox(self):
        x0, y0 = [int(round(c)) for c in self.pos()]
        w, h = [int(round(c)) for c in self.size()]
        xmin, xmax = x0, x0+w
        if xmin > xmax:
            xmin, xmax = xmax, xmin
        ymin, ymax = y0, y0+h
        if ymin > ymax:
            ymin, ymax = ymax, ymin
        
        return ymin, xmin, ymax, xmax

class _PromptBoxHandle(pg.graphicsItems.ROI.Handle):
    """Corner handle of `PromptBoxROI`: Alt+drag is left to the view (pan
    the image, like on the rest of the image)."""
    def mouseDragEvent(self, ev):
        isAltStart = (
            ev.isStart()
            and ev.modifiers() == Qt.KeyboardModifier.AltModifier
        )
        if isAltStart:
            ev.ignore()
            return
        super().mouseDragEvent(ev)

class PromptBoxROI(ROI):
    """Box prompt of the promptable models (e.g., micro-sam).

    When the box is editable (see `setEditable`), it can be moved by
    dragging its border, resized with the corner handles, and removed with
    the right-click context menu of its border. Only the border catches the
    mouse, so that new boxes can be drawn inside existing ones (e.g.,
    touching objects). The ID of the object is displayed at the top-left
    corner. `boxData` is the dictionary of the box in the GUI prompts data.
    """
    # Width in screen pixels of the border that catches the mouse
    BORDER_WIDTH_PX = 10

    def __init__(
            self, pos, size, box_id, color, maxBounds=None, editable=True,
            boxData=None
        ):
        rgb = tuple(int(c) for c in color[:3])
        penEditable = pg.mkPen(rgb, width=2)
        super().__init__(
            pos, size, maxBounds=maxBounds, scaleSnap=True,
            translateSnap=True, pen=penEditable,
            hoverPen=pg.mkPen(rgb, width=4), rotatable=False,
            removable=True
        )
        self.box_id = box_id
        self.boxData = boxData
        self._editable = True
        self._penEditable = penEditable
        self._penNotEditable = pg.mkPen(rgb, width=2, style=Qt.DashLine)
        # Resize only with the handles (they respect `maxBounds`, while
        # pyqtgraph's Shift+drag scaling does not)
        self.mouseDragHandler.scaleModifier = None
        self.labelItem = pg.TextItem(str(box_id), color=rgb, anchor=(0, 1))
        self.labelItem.setParentItem(self)
        for pos, center in (
                ([1, 1], [0, 0]), ([0, 0], [1, 1]),
                ([1, 0], [0, 1]), ([0, 1], [1, 0])):
            handle = _PromptBoxHandle(
                self.handleSize, typ='s', pen=self.handlePen,
                hoverPen=self.handleHoverPen, parent=self,
                antialias=self._antialias
            )
            self.addScaleHandle(pos, center, item=handle)
        self.setEditable(editable)

    def setEditable(self, editable):
        # The shape (mouse area) depends on the editability
        self.prepareGeometryChange()
        self._editable = bool(editable)
        self.translatable = self._editable
        # The handles resize the box (see `__init__`)
        self.resizable = False
        for handle in self.getHandles():
            handle.setVisible(self._editable)
        self.setPen(
            self._penEditable if self._editable else self._penNotEditable
        )
        if not self._editable:
            self.setMouseHover(False)

    def isEditable(self):
        return self._editable

    def _boxRect(self):
        return QRectF(
            0, 0, self.state['size'][0], self.state['size'][1]
        ).normalized()

    def _bandWidth(self):
        """Width (in item coordinates) of the band around the border that
        catches the mouse, constant on screen."""
        try:
            pixelLength = self.pixelLength(pg.Point(1, 0))
        except Exception as err:
            pixelLength = None
        if pixelLength:
            return self.BORDER_WIDTH_PX*pixelLength
        rect = self._boxRect()
        return max(min(rect.width(), rect.height())*0.1, 1)

    def boundingRect(self):
        # Include the outer half of the band (`paint` uses the box size)
        margin = self._bandWidth()/2
        return self._boxRect().adjusted(-margin, -margin, margin, margin)

    def shape(self):
        """Only a band centered on the border catches the mouse (hover,
        drag and context menu)."""
        from qtpy.QtGui import QPainterPathStroker

        path = QPainterPath()
        if not getattr(self, '_editable', True):
            # Read-only boxes do not catch the mouse (e.g., pans starting on
            # their border)
            return path
        path.addRect(self._boxRect())
        stroker = QPainterPathStroker()
        stroker.setWidth(self._bandWidth())
        return stroker.createStroke(path)

    def viewTransformChanged(self):
        # The band width depends on the zoom
        self.prepareGeometryChange()
        super().viewTransformChanged()

    def contextMenuEnabled(self):
        return self._editable

    def setSelected(self, s):
        # pyqtgraph selects the ROI (and shows its handles) at the start of
        # every left drag --> keep the handles hidden when not editable
        if s and not getattr(self, "_editable", True):
            return
        super().setSelected(s)

    def mouseClickEvent(self, ev):
        if ev.button() == Qt.MouseButton.RightButton and self.isMoving:
            # Right-click while moving only cancels the move (no menu)
            ev.accept()
            self.cancelMove()
            return
        super().mouseClickEvent(ev)

    def raiseContextMenu(self, ev):
        # Only the box menu (without the menus of the parent items, e.g.,
        # the view and the plot)
        if not self.contextMenuEnabled():
            return
        pos = ev.screenPos()
        self.getMenu().popup(QPoint(int(pos.x()), int(pos.y())))

    def getMenu(self):
        if self.menu is None:
            self.menu = QMenu()
            removeAction = QAction(
                f'Remove box prompt (ID {self.box_id})', self.menu
            )
            removeAction.triggered.connect(self.removeClicked)
            self.menu.addAction(removeAction)
            self.menu.remAct = removeAction
        return self.menu

class ZoomROI(ROI):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        self.viewRangesQueue = deque()
        
    def getLastRange(self):
        xRange, yRange = self.viewRangesQueue.pop()
        return xRange, yRange
    
    def storeLastRange(self, xRange, yRange):
        self.viewRangesQueue.append((xRange, yRange))

class DelROI(pg.ROI):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setCursor(Qt.SizeAllCursor)
    
    def clearPoints(self):
        """
        Remove all handles and segments.
        """
        while len(self.handles) > 0:
            self.removeHandle(self.handles[0]['item'])

class PlotCurveItem(pg.PlotCurveItem):    
    def __init__(self, *args, **kargs):
        super().__init__(*args, **kargs)
    
    def addPoint(self, x, y, **kargs):
        _xx, _yy = self.getData()
        if _xx is None or len(_xx) == 0:
            self.xData = np.array([x], dtype=int)
            self.yData = np.array([y], dtype=int)
            return
        if _xx[-1] == x and _yy[-1] == y:
            # Do not append same point
            return
        
        # Pre-allocate array and insert data (faster than append)
        xx = np.zeros(len(_xx)+1, dtype=_xx.dtype)
        xx[:-1] = _xx
        xx[-1] = x
        yy = np.zeros(len(_yy)+1, dtype=_xx.dtype)
        yy[:-1] = _yy
        yy[-1] = y
        self.setData(xx, yy, **kargs)
    
    def clear(self):
        try:
            self.setData([], [])
        except Exception as e:
            pass
        super().clear()
        
    
    def closeCurve(self):
        _xx, _yy = self.getData()
        self.addPoint(_xx[0], _yy[0])
    
    def mask(self):
        ymin, xmin, ymax, xmax = self.bbox()
        _mask = np.zeros((ymax-ymin+1, xmax-xmin+1), dtype=bool)
        local_xx, local_yy = self.getLocalData()
        rr, cc = skimage.draw.polygon(local_yy, local_xx)
        _mask[rr, cc] = True
        return _mask
    
    def getLocalData(self):
        _xx, _yy = self.getData()
        return _xx - _xx.min(), _yy - _yy.min()

    def slice(self, zRange=None, tRange=None):
        ymin, xmin, ymax, xmax = self.bbox()
        if zRange is not None:
            zmin, zmax = zRange
            _slice = (slice(zmin, zmax), slice(ymin, ymax+1), slice(xmin, xmax+1))
        else:
            _slice = (slice(ymin, ymax+1), slice(xmin, xmax+1))
        if tRange is not None:
            tmin, tmax = tRange
            _slice = (slice(tmin, tmax), *_slice)
        return _slice
    
    def bbox(self):
        _xx, _yy = self.getData()
        return _yy.min(), _xx.min(), _yy.max(), _xx.max()

class ToggleVisibilityButton(PushButton):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setFlat(True)
        # self.setCheckable(True)
        self._state = False
        self.setIcon(QIcon(':unchecked.svg'))
        self.clicked.connect(self.onClicked)
        self.setStyleSheet("""
            QPushButton::pressed {
                background-color: none;
                border-style: none;
            }
        """)
        
    def onClicked(self):
        self._state = not self._state
        if self._state:
            self.setIcon(QIcon(':eye-checked.svg'))
        else:
            self.setIcon(QIcon(':unchecked.svg'))

class ToggleVisibilityCheckBox(QCheckBox):
    def __init__(self, *args, pixelSize=24):
        super().__init__(*args)
        self._pixelSize = pixelSize
        self.onToggled(False)
        self.toggled.connect(self.onToggled)
        
    def setPixelSize(self, pixelSize):
        self._pixelSize = pixelSize
        
    def onToggled(self, checked):
        if checked:
            self.setStyleSheet(f"""
                QCheckBox::indicator {{
                    width: {self._pixelSize}px;
                    height: {self._pixelSize}px;
                }}

                QCheckBox::indicator:checked
                {{
                    image: url(:eye-checked.svg);
                }}
            """)
        else:
            self.setStyleSheet(f"""
                QCheckBox::indicator {{
                    width: {self._pixelSize}px;
                    height: {self._pixelSize}px;
                }}
                
                QCheckBox::indicator:unchecked
                {{
                    image: url(:unchecked.svg);
                }}
            """)


class myHistogramLUTitem(baseHistogramLUTitem):
    sigGradientMenuEvent = Signal(object)
    sigTickColorAccepted = Signal(object)
    sigAddScaleBar = Signal(bool)
    sigAddTimestamp = Signal(bool)
    sigFontSizeChanged = Signal(int)

    def __init__(
            self, parent=None, name='image', axisLabel='', isViewer=False, 
            **kwargs
        ):
        super().__init__(
            parent=parent, name=name, axisLabel=axisLabel, **kwargs
        )

        self.name = name
        self._parent = parent
        
        self.childLutItem = None

        self.isViewer = isViewer
        if isViewer:
            # In the viewer we don't allow additional settings from the menu
            return
        
        # Add scale bar action
        self.addScaleBarAction = QAction('Add scale bar', self)
        self.addScaleBarAction.setCheckable(True)
        self.addScaleBarAction.triggered.connect(self.emitAddScaleBar)
        self.gradient.menu.addAction(self.addScaleBarAction)
        
        # Add timestamp action
        self.addTimestampAction = QAction('Add timestamp', self)
        self.addTimestampAction.setCheckable(True)
        self.addTimestampAction.triggered.connect(self.emitAddTimestamp)
        self.gradient.menu.addAction(self.addTimestampAction)

        # Invert bw action
        self.invertBwAction = QAction('Invert black/white', self)
        self.invertBwAction.setCheckable(True)
        self.gradient.menu.addAction(self.invertBwAction)

        # Font size menu action
        self.fontSizeMenu = FontSizeQMenu(prefix='Text ')
        self.fontSizeMenu.sigFontSizeChanged.connect(
            self.sigFontSizeChanged.emit
        )
        self.gradient.menu.addMenu(self.fontSizeMenu) 

        # Text color button
        hbox = QHBoxLayout()
        hbox.addWidget(QLabel('Text color: '))
        self.textColorButton = myColorButton(color=(255,255,255))
        hbox.addStretch(1)
        hbox.addWidget(self.textColorButton)
        widget = QWidget()
        widget.setLayout(hbox)
        act = highlightableQWidgetAction(self)
        act.setDefaultWidget(widget)
        act.triggered.connect(self.textColorButton.click)
        self.gradient.menu.addAction(act)

        # Contours line weight
        contLineWeightMenu = QMenu('Contours line weight', self.gradient.menu)
        self.contLineWightActionGroup = QActionGroup(self)
        self.contLineWightActionGroup.setExclusionPolicy(
            QActionGroup.ExclusionPolicy.Exclusive
        )
        for w in range(1, 11):
            action = QAction(str(w))
            action.setCheckable(True)
            if w == 2:
                action.setChecked(True)
            action.lineWeight = w
            self.contLineWightActionGroup.addAction(action)
            action = contLineWeightMenu.addAction(action)
        self.gradient.menu.addMenu(contLineWeightMenu)

        # Contours color button
        hbox = QHBoxLayout()
        hbox.addWidget(QLabel('Contours color: '))
        self.contoursColorButton = myColorButton(color=(25,25,25))
        hbox.addStretch(1)
        hbox.addWidget(self.contoursColorButton)
        widget = QWidget()
        widget.setLayout(hbox)
        act = highlightableQWidgetAction(self)
        act.setDefaultWidget(widget)
        act.triggered.connect(self.contoursColorButton.click)
        self.gradient.menu.addAction(act)

        # Mother-bud line weight
        mothBudLineWeightMenu = QMenu('Mother-bud line weight', self.gradient.menu)
        self.mothBudLineWightActionGroup = QActionGroup(self)
        self.mothBudLineWightActionGroup.setExclusionPolicy(
            QActionGroup.ExclusionPolicy.Exclusive
        )
        for w in range(1, 11):
            action = QAction(str(w))
            action.setCheckable(True)
            if w == 2:
                action.setChecked(True)
            action.lineWeight = w
            self.mothBudLineWightActionGroup.addAction(action)
            action = mothBudLineWeightMenu.addAction(action)
        self.gradient.menu.addMenu(mothBudLineWeightMenu)

        # Mother-bud line color
        hbox = QHBoxLayout()
        hbox.addWidget(QLabel('Mother-bud line color: '))
        self.mothBudLineColorButton = myColorButton(color=(255,0,0))
        hbox.addStretch(1)
        hbox.addWidget(self.mothBudLineColorButton)
        widget = QWidget()
        widget.setLayout(hbox)
        act = highlightableQWidgetAction(self)
        act.setDefaultWidget(widget)
        act.triggered.connect(self.mothBudLineColorButton.click)
        self.gradient.menu.addAction(act)

        self.labelsAlphaMenu = self.gradient.menu.addMenu(
            'Segm. masks overlay alpha...'
        )
        # self.labelsAlphaMenu.setDisabled(True)
        hbox = QHBoxLayout()
        self.labelsAlphaSlider = sliderWithSpinBox(
            title='Alpha', title_loc='in_line', isFloat=True,
            normalize=True
        )
        self.labelsAlphaSlider.setMaximum(100)
        self.labelsAlphaSlider.setSingleStep(0.05)
        self.labelsAlphaSlider.setValue(0.3)
        hbox.addWidget(self.labelsAlphaSlider)
        shortCutText = 'Command+Up/Down' if is_mac else 'Ctrl+Up/Down'
        hbox.addWidget(QLabel(f'({shortCutText})'))
        widget = QWidget()
        widget.setLayout(hbox)
        act = QWidgetAction(self)
        act.setDefaultWidget(widget)
        self.labelsAlphaMenu.addSeparator()
        self.labelsAlphaMenu.addAction(act)

        # Default settings
        self.defaultSettingsAction = QAction('Restore default settings...', self)
        self.gradient.menu.addAction(self.defaultSettingsAction)

        self.filterObject = FilterObject()
        self.filterObject.sigFilteredEvent.connect(self.gradientMenuEventFilter)
        self.gradient.menu.installEventFilter(self.filterObject)
        self.highlightedAction = None
        self.lastHoveredAction = None
    
    def setFontSize(self, font_size: int, blockSignal=False):
        if blockSignal:
            self.fontSizeMenu.blockSignals(True)
        
        self.fontSizeMenu.setFontSize(font_size)

        if blockSignal:
            self.fontSizeMenu.blockSignals(False)
    
    def setChildLutItem(self, childLutItem):
        self.childLutItem = childLutItem
    
    def removeAddScaleBarAction(self):
        self.gradient.menu.removeAction(self.addScaleBarAction)
    
    def removeAddTimestampAction(self):
        self.gradient.menu.removeAction(self.addTimestampAction)
    
    def emitAddScaleBar(self):
        self.sigAddScaleBar.emit(self.addScaleBarAction.isChecked())
    
    def emitAddTimestamp(self):
        self.sigAddTimestamp.emit(self.addTimestampAction.isChecked())
    
    def gradientMenuEventFilter(self, object, event):
        if event.type() == QtScoped.QEventTypeAttribute('MouseMove'):
            hoveredAction = self.gradient.menu.actionAt(event.pos())
            isActionEntered = (
                hoveredAction != self.lastHoveredAction
            )
            if isActionEntered:
                if isinstance(hoveredAction, highlightableQWidgetAction):
                    # print('Entered a custom action')
                    pass
                isActionLeft = (
                    self.highlightedAction is not None
                    and self.highlightedAction != hoveredAction
                ) 
                if isActionLeft:
                    if isinstance(
                            self.highlightedAction, highlightableQWidgetAction
                        ):
                        # print('Left a custom action')
                        pass
                self.highlightedAction = hoveredAction

            self.lastHoveredAction = hoveredAction
    
    def addOverlayColorButton(self, rgbColor, channelName):
        # Overlay color button
        hbox = QHBoxLayout()
        hbox.addWidget(QLabel('Overlay color: '))
        self.overlayColorButton = myColorButton(color=rgbColor)
        self.overlayColorButton.channel = channelName
        hbox.addStretch(1)
        hbox.addWidget(self.overlayColorButton)
        widget = QWidget()
        widget.setLayout(hbox)
        act = highlightableQWidgetAction(self)
        act.setDefaultWidget(widget)
        act.triggered.connect(self.overlayColorButton.click)
        self.gradient.menu.addAction(act)

    def uncheckContLineWeightActions(self):
        for act in self.contLineWightActionGroup.actions():
            try:
                act.toggled.disconnect()
            except Exception as e:
                pass
            act.setChecked(False)

    def uncheckMothBudLineLineWeightActions(self):
        for act in self.mothBudLineWightActionGroup.actions():
            try:
                act.toggled.disconnect()
            except Exception as e:
                pass
            act.setChecked(False)

    def restoreState(self, df):
        if 'textIDsColor' in df.index:
            rgbString = df.at['textIDsColor', 'value']
            r, g, b = colors.rgb_str_to_values(rgbString)
            self.textColorButton.setColor((r, g, b))

        if 'contLineColor' in df.index:
            rgba_str = df.at['contLineColor', 'value']
            rgb = colors.rgba_str_to_values(rgba_str)[:3]
            self.contoursColorButton.setColor(rgb)
        
        if 'contLineWeight' in df.index:
            w = df.at['contLineWeight', 'value']
            w = int(w)
            for action in self.contLineWightActionGroup.actions():
                if action.lineWeight == w:
                    action.setChecked(True)
                    break
        
        if 'mothBudLineWeight' in df.index:
            w = df.at['mothBudLineWeight', 'value']
            w = int(w)
            for action in self.mothBudLineWightActionGroup.actions():
                if action.lineWeight == w:
                    action.setChecked(True)
                    break

        if 'overlaySegmMasksAlpha' in df.index:
            alpha = df.at['overlaySegmMasksAlpha', 'value']
            self.labelsAlphaSlider.setValue(float(alpha))
        
        if 'mothBudLineColor' in df.index:
            rgba_str = df.at['mothBudLineColor', 'value']
            rgb = colors.rgba_str_to_values(rgba_str)[:3]
            self.mothBudLineColorButton.setColor(rgb)
        
        checked = df.at['is_bw_inverted', 'value'] == 'Yes'
        self.invertBwAction.setChecked(checked)

        self.restoreColormap(df)
    
    def super_saveState(self):
        return super().saveState()
    
    def saveState(self, df):
        # remove previous state
        df = df[~df.index.str.contains('img_cmap')].copy()

        state = self.gradient.saveState()
        for key, value in state.items():
            if key == 'ticks':
                for t, tick in enumerate(value):
                    pos, rgb = tick
                    df.at[f'img_cmap_tick{t}_rgb', 'value'] = rgb
                    df.at[f'img_cmap_tick{t}_pos', 'value'] = pos
            else:
                if isinstance(value, bool):
                    value = 'Yes' if value else 'No'
                df.at[f'img_cmap_{key}', 'value'] = value
        return df
    
    def restoreColormap(self, df):
        state = {'mode': 'rgb', 'ticksVisible': True, 'ticks': []}
        ticks_pos = {}
        ticks_rgb = {}
        stateFound = False
        for setting, value in df.itertuples():
            idx = setting.find('img_cmap_')
            if idx == -1:
                continue

            stateFound = True
            m = re.findall(r'tick(\d+)_(\w+)', setting)
            if m:
                tick_idx, tick_type = m[0]
                if tick_type == 'pos':
                    ticks_pos[int(tick_idx)] = float(value)
                elif tick_type == 'rgb':
                    ticks_rgb[int(tick_idx)] = colors.rgba_str_to_values(value)
            else:
                key = setting[9:]
                if value == 'Yes':
                    value = True
                elif value == 'No':
                    value = False
                state[key] = value

        if stateFound:
            ticks = [(0, 0)]*len(ticks_pos)
            for idx, val in ticks_pos.items():
                pos = val
                rgb = ticks_rgb[idx]
                ticks[idx] = (pos, rgb)

            state['ticks'] = ticks
            self.gradient.restoreState(state)

    def regionChanged(self):
        super().regionChanged()
        if self.childLutItem is None:
            return
        
        imageItem = self.imageItem()
        try:
            mn, mx = imageItem.quickMinMax(targetSize=65536)
            # mn and mx can still be NaN if the data is all-NaN
            if mn == mx or imageItem._xp.isnan(mn) or imageItem._xp.isnan(mx):
                mn = 0
                mx = 255
        except AttributeError as err:
            mn, mx = self.getLevels() 
        
        self.childLutItem.setLevels(min=mn, max=mx)
    
    
class labelledQScrollbar(ScrollBar):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._label = None

    def setLabel(self, label):
        self._label = label

    def updateLabel(self):
        if self._label is not None:
            position = self.sliderPosition()
            s = self._label.text()
            s = re.sub(r'(\d+)/(\d+)', fr'{position+1:02}/\2', s)
            self._label.setText(s)

    def setSliderPosition(self, position):
        QScrollBar.setSliderPosition(self, position)
        self.updateLabel()

    def setValue(self, value):
        QScrollBar.setValue(self, value)
        self.updateLabel()

class navigateQScrollBar(ScrollBar):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._disableCustomPressEvent = False
        self.signal_slot_mapper = {}
        self._absoluteMaximum = None

    def disableCustomPressEvent(self):
        self._disableCustomPressEvent = True

    def enableCustomPressEvent(self):
        self._disableCustomPressEvent = False

    def setAbsoluteMaximum(self, absoluteMaximum):
        self._absoluteMaximum = absoluteMaximum

    def absoluteMaximum(self):
        return self._absoluteMaximum
    
    def setValueNoSignal(self, value):
        for signal_name, slot in self.signal_slot_mapper.items():
            signal = getattr(self, signal_name)
            try:
                signal.disconnect()
            except Exception as e:
                pass
        
        self.setSliderPosition(value)
        self.connectEvents(self.signal_slot_mapper)
    
    def handleMousePressEventFromAppFilter(self, event):
        opt = QStyleOptionSlider()
        self.initStyleOption(opt)

        control = self.style().hitTestComplexControl(
            QStyle.CC_ScrollBar,
            opt,
            event.position().toPoint(),
            self,
        )
        isSliderSingleStepAddAction = (
            event.button() == Qt.MouseButton.LeftButton 
            and control == QStyle.SC_ScrollBarAddLine
        )
        isRangeZero = (self.maximum() - self.minimum()) == 0
        if isSliderSingleStepAddAction and isRangeZero:
            # Force trigger action step add when range is 0
            self.triggerAction(QAbstractSlider.SliderSingleStepAdd)
    
    def connectEvents(self, signal_slot_mapper: dict):
        self.signal_slot_mapper = signal_slot_mapper
        for signal_name, slot in signal_slot_mapper.items():
            signal = getattr(self, signal_name)
            try:
                signal.disconnect()
            except Exception as e:
                pass
            signal.connect(slot)

class linkedQScrollbar(ScrollBar):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._linkedScrollBar = None

    def linkScrollBar(self, scrollbar):
        self._linkedScrollBar = scrollbar
        scrollbar.setSliderPosition(self.sliderPosition())

    def unlinkScrollBar(self):
        self._linkedScrollBar = None

    def setSliderPosition(self, position):
        QScrollBar.setSliderPosition(self, position)
        if self._linkedScrollBar is not None:
            self._linkedScrollBar.setSliderPosition(position)

    def setMaximum(self, max):
        QScrollBar.setMaximum(self, max)
        if self._linkedScrollBar is not None:
            self._linkedScrollBar.setMaximum(max)

class myColorButton(pg.ColorButton):
    # Cancel in the color dialog, after the preview (`sigColorChanging`) of
    # the color it started from. Connect here, not to `colorDialog.rejected`:
    # `selectColor` may replace the dialog (`_make_dialog`)
    sigColorRejected = Signal(object)

    def __init__(self, parent=None, color=(128,128,128), padding=5):
        super().__init__(parent=parent, color=color)
        if isinstance(padding, (int, float)):
            self.padding = (padding, padding, -padding, -padding)  
        else:
            self.padding = padding
        self._c = 225
        self._hoverDeltaC = 30
        self._alpha = 100
        self._bkgrColor = QColor(self._c, self._c, self._c, self._alpha) 
        self._borderColor = QColor(171, 171, 171)      
        self._rectBorderPen = QPen(QBrush(QColor(0,0,0)), 0.3)
   
    def paintEvent(self, event):
        # QPushButton.paintEvent(self, ev)
        p = QStylePainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.rect()
        p.setBrush(QBrush(self._bkgrColor))
        p.setPen(QPen(self._borderColor))
        p.drawRoundedRect(rect, 5, 5)
        # p.fillRect(self.rect(), self._bkgrColor)
        rect = self.rect().adjusted(*self.padding)
        ## draw white base, then texture for indicating transparency, then actual color
        p.setBrush(pg.mkBrush('w'))
        p.drawRect(rect)
        p.setBrush(QBrush(Qt.BrushStyle.DiagCrossPattern))
        p.drawRect(rect)
        p.setPen(self._rectBorderPen)
        p.setBrush(pg.mkBrush(self._color))
        p.drawRect(rect)
        p.end()
    
    def enterEvent(self, event):
        QApplication.instance().setOverrideCursor(Qt.PointingHandCursor)
        c = self._c + self._hoverDeltaC
        self._bkgrColor = QColor(c, c, c, self._alpha) 
        self.update()
    
    def leaveEvent(self, event):
        QApplication.instance().restoreOverrideCursor()
        c = self._c
        self._bkgrColor = QColor(c, c, c, self._alpha) 
        self.update()
        
    def _make_dialog(self):
        # Replaces pyqtgraph's parentless dialog so that it opens window-modal
        # on top of the enclosing window (e.g. a modal dialog). It must keep
        # the same connections as pg.ColorButton.__init__: live preview
        # (sigColorChanging), restore on reject and commit on accept
        # (colorSelected -> sigColorChanged).
        dlg = QColorDialog(self.window())  # parent = enclosing dialog
        dlg.setOption(QColorDialog.ColorDialogOption.ShowAlphaChannel, True)
        dlg.setOption(QColorDialog.ColorDialogOption.DontUseNativeDialog, True)
        dlg.setWindowModality(Qt.WindowModality.WindowModal)
        dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
        dlg.currentColorChanged.connect(self.dialogColorChanged)
        dlg.rejected.connect(self.colorRejected)
        dlg.colorSelected.connect(self.colorSelected)
        return dlg
        
    @Slot()
    def colorRejected(self):
        # After the preview of the color the dialog started from
        super().colorRejected()
        self.sigColorRejected.emit(self)

    # edit show color dialog on click
    @Slot()
    def selectColor(self):
        # Re-parent every time, in case the button moved to another window
        if self.colorDialog is None or self.colorDialog.parent() is not self.window():
            if self.colorDialog is not None:
                self.colorDialog.deleteLater()
            self.colorDialog = self._make_dialog()

        self.origColor = self.color()
        self.colorDialog.setCurrentColor(self.color())
        self.colorDialog.open()
        self.colorDialog.raise_()
        self.colorDialog.activateWindow()
        
        
class highlightableQWidgetAction(QWidgetAction):
    def __init__(self, parent) -> None:
        super().__init__(parent)

class overlayLabelsGradientWidget(pg.GradientWidget):
    def __init__(
            self, imageItem, selectActionGroup, segmEndname, 
            parent=None, orientation='right'
        ):
        pg.GradientWidget.__init__(self, parent=parent, orientation=orientation)

        self.imageItem = imageItem
        self.selectActionGroup = selectActionGroup

        for action in self.menu.actions():
            if action.text() == 'HSV':
                HSV_action = action
            elif action.text() == 'RGB':
                RGB_ation = action
        self.menu.removeAction(HSV_action)
        self.menu.removeAction(RGB_ation)

        # Shuffle colors action
        self.shuffleCmapAction =  QAction(
            'Randomly shuffle colormap   (Shift+S)', self
        )
        self.menu.addAction(self.shuffleCmapAction)

        # Drawing mode
        drawModeMenu = QMenu('Drawing mode', self)
        self.drawModeActionGroup = QActionGroup(self)
        contoursDrawModeAction = QAction('Draw contours', drawModeMenu)
        contoursDrawModeAction.setCheckable(True)
        contoursDrawModeAction.setChecked(True)
        contoursDrawModeAction.segmEndname = segmEndname
        self.drawModeActionGroup.addAction(contoursDrawModeAction)
        drawModeMenu.addAction(contoursDrawModeAction)
        olDrawModeAction = QAction('Overlay labels', drawModeMenu)
        olDrawModeAction.setCheckable(True)
        olDrawModeAction.segmEndname = segmEndname
        self.drawModeActionGroup.addAction(olDrawModeAction)
        drawModeMenu.addAction(olDrawModeAction)
        self.menu.addMenu(drawModeMenu)

        self.labelsAlphaMenu = self.menu.addMenu(
            'Overlay labels alpha...'
        )
        hbox = QHBoxLayout()
        self.labelsAlphaSlider = sliderWithSpinBox(
            title='Alpha', title_loc='in_line', isFloat=True,
            normalize=True
        )
        self.labelsAlphaSlider.setMaximum(100)
        self.labelsAlphaSlider.setSingleStep(0.05)
        self.labelsAlphaSlider.setValue(0.3)
        hbox.addWidget(self.labelsAlphaSlider)
        widget = QWidget()
        widget.setLayout(hbox)
        act = QWidgetAction(self)
        act.setDefaultWidget(widget)
        self.labelsAlphaMenu.addSeparator()
        self.labelsAlphaMenu.addAction(act)

        self.menu.addSeparator()
        self.menu.addSection('Select segm. file to adjust:')
        for action in selectActionGroup.actions():
            self.menu.addAction(action)
        
        self.item.loadPreset('viridis')
        self.updateImageLut(None)
        self.updateImageOpacity(0.3)

        # Connect events
        self.sigGradientChangeFinished.connect(self.updateImageLut)
        self.labelsAlphaSlider.valueChanged.connect(self.updateImageOpacity)
        self.shuffleCmapAction.triggered.connect(self.shuffleCmap)
    
    def shuffleCmap(self):
        lut = self.imageItem.lut
        np.random.shuffle(lut)
        lut[0] = [0,0,0,0]
        self.imageItem.setLookupTable(lut)
        self.imageItem.update()
    
    def updateImageLut(self, gradientItem):
        lut = np.zeros((255, 4), dtype=np.uint8)
        lut[:,-1] = 255
        lut[:,:-1] = self.item.colorMap().getLookupTable(0,1,255)
        np.random.shuffle(lut)
        lut[0] = [0,0,0,0]
        self.imageItem.setLookupTable(lut)
        self.imageItem.setLevels([0, 255])
    
    def updateImageOpacity(self, value):
        self.imageItem.setOpacity(value)

class BaseLabelsGradientWidget(pg.GradientWidget):
    sigShuffleCmap = Signal()
    sigGreeedyShuffleCmap = Signal()
    
    def __init__( self, *args, parent=None, orientation='right', **kargs):
        pg.GradientEditorItem = BaseGradientEditorItemLabels
        
        pg.GradientWidget.__init__(
            self, *args, parent=parent, orientation=orientation, **kargs
        )

        self._parent = parent
        self.name = 'labels'

        for action in self.menu.actions():
            if action.text() == 'HSV':
                HSV_action = action
            elif action.text() == 'RGB':
                RGB_ation = action
        self.menu.removeAction(HSV_action)
        self.menu.removeAction(RGB_ation)

        # Add custom colormap action
        self.customCmapsMenu = self.menu.addMenu('Custom colormaps')
        self.customCmapsMenu.aboutToShow.connect(self.onShowCustomCmapsMenu)
        self.customCmapsMenu.triggered.connect(self.customCmapsMenuTriggered)
        
        self.saveColormapAction = QAction(
            'Save current colormap...', self
        )
        self.menu.addAction(self.saveColormapAction)
        self.saveColormapAction.triggered.connect(
            self.saveColormap
        )
        
        self.menu.addSeparator()
        
        # Shuffle colors action
        self.shuffleCmapAction =  QAction(
            'Randomly shuffle colormap (Shift+S)', self
        )
        self.menu.addAction(self.shuffleCmapAction)

        self.greedyShuffleCmapAction = QAction(
            'Greedily shuffle colormap (Alt+Shift+S)', self
        )
        self.menu.addAction(self.greedyShuffleCmapAction)

        self.addCustomGradients()
        
        # Background color button
        hbox = QHBoxLayout()
        hbox.addWidget(QLabel('Background color: '))
        self.colorButton = myColorButton(color=(25,25,25))
        hbox.addStretch(1)
        hbox.addWidget(self.colorButton)
        widget = QWidget()
        widget.setLayout(hbox)
        act = highlightableQWidgetAction(self)
        act.setDefaultWidget(widget)
        act.triggered.connect(self.colorButton.click)
        self.menu.addAction(act)
        
        self.shuffleCmapAction.triggered.connect(self.sigShuffleCmap.emit)
        self.greedyShuffleCmapAction.triggered.connect(
            self.sigGreeedyShuffleCmap.emit
        )
    
    def onShowCustomCmapsMenu(self):
        self.customCmapsMenu.show()
        
    def customCmapsMenuTriggered(self, action):
        cmap = action.cmap
        self.item.colorMapMenuClicked(cmap)
        self.item.showTicks(True)
    
    def saveColormap(self):
        cmapName = self._askNameColormap()
        if cmapName is None:
            return
        
        cp = config.ConfigParser()
        if os.path.exists(custom_cmaps_filepath):
            cp.read(custom_cmaps_filepath)
        
        SECTION = f'{self.name}.{cmapName}'
        cp[SECTION] = {}

        state = self.item.saveState()
        for key, value in state.items():
            if key != 'ticks':
                continue
            for t, tick in enumerate(value):
                pos, rgb = tick
                rgb = ','.join([str(c) for c in rgb])
                val = f'{pos},{rgb}'
                cp[SECTION][f'tick_{t}_pos_rgb'] = val
        
        with open(custom_cmaps_filepath, mode='w') as file:
            cp.write(file)
        
        self.addCustomGradient(cmapName, state, restore=False)
    
    def addCustomGradients(self):
        try:
            CustomGradients = getCustomGradients(name='labels')
            if not CustomGradients:
                return
            for gradient_name, gradient_ticks in CustomGradients.items():
                self.addCustomGradient(gradient_name, gradient_ticks)
        except Exception as e:
            printl(traceback.format_exc())
            pass
    
    def _askNameColormap(self):
        inputWin = apps.QInput(parent=self._parent, title='Colormap name')
        inputWin.askText('Insert a name for the colormap: ', allowEmpty=False)
        if inputWin.cancel:
            return
        cmapName = inputWin.answer
        return cmapName

    def addCustomGradient(self, gradient_name, gradient_ticks, restore=True):
        currentState = self.item.saveState()
        self.originalLength = self.item.length
        self.item.length = 100
        if restore:
            self.item.restoreState(gradient_ticks)
        gradient = self.item.getGradient()
        action = CustomGradientMenuAction(gradient, gradient_name, self.item)
        # action.triggered.connect(self.item.contextMenuClicked)
        action.delButton.clicked.connect(self.removeCustomGradient)
        action.cmap = colors.pg_ticks_to_colormap(gradient_ticks['ticks'])
        # self.item.menu.insertAction(self.saveColormapAction, action)
        self.customCmapsMenu.addAction(action)
        self.item.length = self.originalLength
        self.item.restoreState(currentState)
        GradientsLabels[gradient_name] = gradient_ticks

class labelsGradientWidget(BaseLabelsGradientWidget):
    sigShowRightImgToggled = Signal(bool)
    sigShowLabelsImgToggled = Signal(bool)
    sigShowNextFrameToggled = Signal(bool)
    sigFontSizeChanged = Signal(int)

    def __init__( self, *args, parent=None, orientation='right', **kargs):
        super().__init__(
            *args, parent=parent, orientation=orientation, **kargs)

        # Font size menu action
        self.fontSizeMenu = FontSizeQMenu(prefix='Text ')
        self.fontSizeMenu.sigFontSizeChanged.connect(
            self.sigFontSizeChanged.emit
        )
        self.menu.addMenu(self.fontSizeMenu)   

        # IDs color button
        hbox = QHBoxLayout()
        hbox.addWidget(QLabel('Text color: '))
        self.textColorButton = myColorButton(color=(25,25,25))
        hbox.addStretch(1)
        hbox.addWidget(self.textColorButton)
        widget = QWidget()
        widget.setLayout(hbox)
        act = highlightableQWidgetAction(self)
        act.setDefaultWidget(widget)
        act.triggered.connect(self.textColorButton.click)
        self.menu.addAction(act)   
        self.menu.addSeparator()  
        
        self.permanentGreedyCmapAction = QAction(
            'Always use greedy colormap', self
        )
        self.permanentGreedyCmapAction.setCheckable(True)
        self.menu.addAction(self.permanentGreedyCmapAction)

        # Invert bw action
        self.invertBwAction = QAction('Invert black/white', self)
        self.invertBwAction.setCheckable(True)
        self.menu.addAction(self.invertBwAction)

        # Show labels action
        self.showLabelsImgAction = QAction('Show segmentation image', self)
        self.showLabelsImgAction.setCheckable(True)
        self.menu.addAction(self.showLabelsImgAction)

        # Show right image action
        self.showRightImgAction = QAction('Show duplicated left image', self)
        self.showRightImgAction.setCheckable(True)
        self.menu.addAction(self.showRightImgAction)
        
        # Show next frame action
        self.showNextFrameAction = QAction('Show next frame', self)
        self.showNextFrameAction.setCheckable(True)
        self.menu.addAction(self.showNextFrameAction)

        # Default settings
        self.defaultSettingsAction = QAction(
            'Restore default settings...', self)
        self.menu.addAction(self.defaultSettingsAction)

        self.menu.addSeparator()

        self.showRightImgAction.toggled.connect(self.showRightImageToggled)
        self.showLabelsImgAction.toggled.connect(self.showLabelsImageToggled)
        self.showNextFrameAction.toggled.connect(self.showNextFrameToggled)
    
    def setFontSize(self, font_size: int, blockSignal=False):
        if blockSignal:
            self.fontSizeMenu.blockSignals(True)
        
        self.fontSizeMenu.setFontSize(font_size)

        if blockSignal:
            self.fontSizeMenu.blockSignals(False)
    
    def removeCustomGradient(self):
        button = self.sender()
        action = button.action
        self.customCmapsMenu.removeAction(action)
        cp = config.ConfigParser()
        cp.read(custom_cmaps_filepath)
        cp.remove_section(f'labels.{action.name}')
        with open(custom_cmaps_filepath, mode='w') as file:
            cp.write(file)
    
    def isRightImageVisible(self):
        return (
            self.showLabelsImgAction.isChecked() 
            or self.showNextFrameAction.isChecked() 
        )

    def showRightImageToggled(self, checked):
        if checked and self.isRightImageVisible():
            # Hide the right labels image before showing right image
            self.showLabelsImgAction.setChecked(False)
            self.showNextFrameAction.setChecked(False)
            self.sigShowLabelsImgToggled.emit(False)
            self.sigShowNextFrameToggled.emit(checked)
        self.sigShowRightImgToggled.emit(checked)
    
    def showLabelsImageToggled(self, checked):
        if checked and self.isRightImageVisible():
            # Hide the right image before showing labels image
            self.showRightImgAction.setChecked(False)
            self.showNextFrameAction.setChecked(False)
            self.sigShowRightImgToggled.emit(False)
            self.sigShowNextFrameToggled.emit(False)
        self.sigShowLabelsImgToggled.emit(checked)
    
    def showNextFrameToggled(self, checked):
        if checked and self.isRightImageVisible():
            # Hide the right image before showing labels image
            self.showRightImgAction.setChecked(False)
            self.showLabelsImgAction.setChecked(False)
            self.sigShowRightImgToggled.emit(False)
            self.sigShowLabelsImgToggled.emit(False)
        self.sigShowNextFrameToggled.emit(checked)

    def saveState(self, df):
        # remove previous state
        df = df[~df.index.str.contains('lab_cmap')].copy()

        state = self.item.saveState()
        for key, value in state.items():
            if key == 'ticks':
                for t, tick in enumerate(value):
                    pos, rgb = tick
                    df.at[f'lab_cmap_tick{t}_rgb', 'value'] = rgb
                    df.at[f'lab_cmap_tick{t}_pos', 'value'] = pos
            else:
                if isinstance(value, bool):
                    value = 'Yes' if value else 'No'
                df.at[f'lab_cmap_{key}', 'value'] = value
        return df

    def restoreState(self, df, loadCmap=True):
        # Insert background color
        if 'labels_bkgrColor' in df.index:
            rgbString = df.at['labels_bkgrColor', 'value']
            r, g, b = colors.rgb_str_to_values(rgbString)
            self.colorButton.setColor((r, g, b))

        if 'labels_text_color' in df.index:
            rgbString = df.at['labels_text_color', 'value']
            r, g, b = colors.rgb_str_to_values(rgbString)
            self.textColorButton.setColor((r, g, b))
        else:
            self.textColorButton.setColor((255, 0, 0))

        checked = df.at['is_bw_inverted', 'value'] == 'Yes'
        self.invertBwAction.setChecked(checked)

        if not loadCmap:
            return

        state = {'mode': 'rgb', 'ticksVisible': True, 'ticks': []}
        ticks_pos = {}
        ticks_rgb = {}
        stateFound = False
        for setting, value in df.itertuples():
            idx = setting.find('lab_cmap_')
            if idx == -1:
                continue

            stateFound = True
            m = re.findall(r'tick(\d+)_(\w+)', setting)
            if m:
                tick_idx, tick_type = m[0]
                if tick_type == 'pos':
                    ticks_pos[int(tick_idx)] = float(value)
                elif tick_type == 'rgb':
                    ticks_rgb[int(tick_idx)] = colors.rgba_str_to_values(value)
            else:
                key = setting[9:]
                if value == 'Yes':
                    value = True
                elif value == 'No':
                    value = False
                state[key] = value

        if stateFound:
            ticks = [(0, 0)]*len(ticks_pos)
            for idx, val in ticks_pos.items():
                pos = val
                rgb = ticks_rgb[idx]
                ticks[idx] = (pos, rgb)

            state['ticks'] = ticks
            self.item.restoreState(state)
        else:
            self.item.loadPreset('viridis')

        return stateFound

    def showMenu(self, ev):
        try:
            # Convert QPointF to QPoint
            self.menu.popup(ev.screenPos().toPoint())
        except AttributeError:
            self.menu.popup(ev.screenPos())

class QLogConsole(QTextEdit):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setReadOnly(True)
        font = QFont()
        font.setPixelSize(13)
        self.setFont(font)

    def write(self, message):
        # Method required by tqdm pbar
        message = message.replace('\r ', '')
        if message:
            self.apppendText(message)
        
    def append(self, text: str) -> None:
        super().append(text)
        self.verticalScrollBar().setValue(self.verticalScrollBar().maximum())
    
    def insertPlainText(self, text: str) -> None:
        super().append(text)
        self.verticalScrollBar().setValue(self.verticalScrollBar().maximum())

class ProgressBar(QProgressBar):
    def __init__(self, parent=None):
        super().__init__(parent)
        palette = self.palette()
        palette.setColor(
            QPalette.ColorRole.Highlight, 
            PROGRESSBAR_QCOLOR
        )
        palette.setColor(
            QPalette.ColorRole.HighlightedText, 
            PROGRESSBAR_HIGHLIGHTEDTEXT_QCOLOR
        )
        self.setPalette(palette)

class ProgressBarWithETA(ProgressBar):
    def __init__(self, parent=None):
        self.parent = parent
        super().__init__(parent=parent)
        self.ETA_label = QLabel('NDh:NDm:NDs')

    def update(self, step: int):
        self.setValue(self.value()+step)
        t = time.perf_counter()
        if not hasattr(self, 'last_time_update'):
            self.last_time_update = t
            self.mean_value_duration = None
            return
        seconds_per_value = (t - self.last_time_update)/step
        value_left = self.maximum() - self.value()
        if self.mean_value_duration is None:
            self.mean_value_duration = seconds_per_value
        else:
            self.mean_value_duration = (
                self.mean_value_duration*(self.value()-1) + seconds_per_value
            )/self.value()

        seconds_left = self.mean_value_duration*value_left
        ETA = myutils.seconds_to_ETA(seconds_left)
        self.ETA_label.setText(ETA)
        self.last_time_update = t
        return ETA

    def show(self):
        QProgressBar.show(self)
        self.ETA_label.show()

    def hide(self):
        QProgressBar.hide(self)
        self.ETA_label.hide()

class NoneWidget:
    def __init__(self):
        pass
    
    def value(self):
        return None
    
    def setValue(self, value):
        return

class MainPlotItem(pg.PlotItem):
    def __init__(
            self, parent=None, name=None, labels=None, title=None, 
            viewBox=None, axisItems=None, enableMenu=True, 
            showWelcomeText=False, ax_number=0, **kargs
        ):
        super().__init__(
            parent, name, labels, title, viewBox, axisItems, enableMenu, 
            **kargs
        )
        # Overwrite zoom out button behaviour to disable autoRange after
        # clicking it.
        # If autorange is enabled, it is called everytime the brush or eraser 
        # scatter plot items touches the border causing flickering
        self.disableAutoRange()
        self.autoBtn.mode = 'manual'
        if showWelcomeText:
            self.infoTextItem = pg.TextItem()
            self.addItem(self.infoTextItem)
            html_filepath = os.path.join(html_path, 'gui_welcome.html')
            with open(html_filepath) as html_file:
                htmlText = html_file.read()
            self.infoTextItem.setHtml(htmlText)
            self.infoTextItem.setPos(0,0)
        
        self.delRoiItems = {}
        self.highlightingRectItems = None
        self._baseImageItem = None
        self._imageItems = []
        self.highlightingRectItemsColor = None
        self.ax_number = ax_number
        
    def __eq__(self, other):
        if isinstance(other, int):
            return self.ax_number == other
        return NotImplemented
        
    def __hash__(self):
        return id(self)
        
    def addHighlightingRectItems(self, color=None):
        self.highlightingRectItems = {
            'left': RectItem(QRectF()),
            'right': RectItem(QRectF()),
            'top': RectItem(QRectF()),
            'bottom': RectItem(QRectF())
        }
        for rect in self.highlightingRectItems.values():
            self.addItem(rect)
        
        if color is None:
            return
        
        self.setHighlightingRectItemsColor(color)
    
    def setHighlightingRectItemsColor(self, color):
        if color == self.highlightingRectItemsColor:
            return
        
        for item in self.highlightingRectItems.values():
            item.setColor(color)
        
        self.highlightingRectItemsColor = color
    
    def addBaseImageItem(self, baseImageItem):
        self._baseImageItem = baseImageItem
        self._imageItems.append(baseImageItem)
        self.addItem(baseImageItem)
    
    def addImageItem(self, imageItem):
        self._imageItems.append(imageItem)
        self.addItem(imageItem)
    
    def setHighlighted(self, highlighted, color=None):
        if color is None:
            color = self.highlightingRectItemsColor
        
        if color is None:
            color = 'green'
            
        if self.highlightingRectItems is None:
            self.addHighlightingRectItems(color=color)
        
        if not highlighted:
            for rect in self.highlightingRectItems.values():
                rect.setQRect(QRectF())
            return
        
        self.setHighlightingRectItemsColor(color)
        
        ((xmin, xmax), (ymin, ymax)) = self.viewRange()
        xmin = xmin if xmin >= 0 else 0
        ymin = ymin if ymin >= 0 else 0
        if self._baseImageItem is not None:
            Y, X = self._baseImageItem.image.shape[:2]
            xmax = min(xmax, X)
            ymax = min(ymax, Y)
        
        w = xmax - xmin
        h = ymax - ymin
        
        bs = round(((w + h) / 2) * 0.02)
        if bs < 1:
            bs = 1
        
        x0 = xmin
        x1 = xmin + bs
        x2 = xmax - bs
        x3 = xmax
        
        y0 = ymin
        y1 = ymin + bs
        y2 = ymax - bs
        y3 = ymax
        
        self.highlightingRectItems['left'].setRect(x0, y0, bs, y3-y0)
        self.highlightingRectItems['top'].setRect(x1, y0, x3-x1, bs)
        self.highlightingRectItems['right'].setRect(x2, y1, bs, y3-y1)
        self.highlightingRectItems['bottom'].setRect(x1, y2, x2-x1, bs)
        self.update()
    
    def clear(self):
        super().clear()   
        
        self.delRoiItems = {}
        self.highlightingRectItems = None
        self._baseImageItem = None
        self._imageItems = []
        self.highlightingRectItemsColor = None
                   
        try:
            self.removeItem(self.infoTextItem)
        except Exception as e:
            pass
        
    def autoBtnClicked(self):
        self.vb.autoRange()
        self.autoBtn.hide()
    
    def addDelRoiItem(self, roiItem, key):
        if self.isDelRoiItemPresent(roiItem):
            return
        
        self.delRoiItems[key] = roiItem
        roiItem.key = key
        self.addItem(roiItem)
    
    def removeDelRoiItem(self, roiItem):
        key = roiItem.key
        self.delRoiItems.pop(key, None)
        try:
            self.removeItem(roiItem)
        except Exception as err:
            return
    
    def isDelRoiItemPresent(self, roiItem):
        try:
            key = roiItem.key
        except AttributeError as e:
            return False
        
        try:
            roi = self.delRoiItems[key]
        except Exception as err:
            return False
        
        return True
    
    def viewRange(self, mask_img=None):
        if mask_img is None:
            return super().viewRange()
        
        mask_rp = skimage.measure.regionprops(
            skimage.measure.label(mask_img)
        )
        if not mask_rp:
            return super().viewRange()
        
        mask_obj = mask_rp[0]
        ymin, xmin, ymax, xmax = mask_obj.bbox
        return (xmin, xmax), (ymin, ymax)
    
    def setCenter(self, center):
        center_x, center_y = center
        viewbox = self.getViewBox()
        x_min, x_max = viewbox.viewRange()[0]
        y_min, y_max = viewbox.viewRange()[1]

        x_span = x_max - x_min
        y_span = y_max - y_min

        viewbox.setRange(
            xRange=(int(center_x - x_span/2), int(center_x + x_span/2)),
            yRange=(int(center_y - y_span/2), int(center_y + y_span/2)),
            padding=0
        )
        
class sliderWithSpinBox(QWidget):
    sigValueChange = Signal(object)
    valueChanged = Signal(object)
    editingFinished = Signal()

    def __init__(self, *args, **kwargs):      
        super().__init__(*args)

        layout = QGridLayout()

        title = kwargs.get('title')
        row = 0
        col = 0
        if title is not None:
            titleLabel = QLabel(self)
            titleLabel.setText(title)
            loc = kwargs.get('title_loc', 'top')
            if loc == 'top':
                layout.addWidget(titleLabel, 0, col, alignment=Qt.AlignLeft)
            elif loc=='in_line':
                row = -1
                col = 1
                layout.addWidget(titleLabel, 0, 0, alignment=Qt.AlignLeft)
                layout.setColumnStretch(0, 0)

        self._normalize = False
        normalize = kwargs.get('normalize')
        if normalize is not None and normalize:
            self._normalize = True
            self._isFloat = True

        self._isFloat = False
        isFloat = kwargs.get('isFloat')
        if isFloat is not None and isFloat:
            self._isFloat = True

        self._normalize_factor = kwargs.get('normalize_factor', 1.0)
        
        self.slider = QSlider(Qt.Horizontal, self)

        if self._normalize or self._isFloat:
            self.spinBox = DoubleSpinBox(self)
        else:
            self.spinBox = SpinBox(self)
        self.spinBox.setAlignment(Qt.AlignCenter)
        self.spinBox.setMaximum(2**31-1)

        maximum_on_label = kwargs.get('maximum_on_label')
        spinbox_loc = kwargs.get('spinbox_loc', 'right')
        if spinbox_loc == 'right':
            spinbox_col = col+1
            slider_col = col
            if maximum_on_label is not None:
                maximum_on_label_col = spinbox_col + 1
        elif spinbox_loc == 'left':
            spinbox_col = col
            slider_col = col + 1
            if maximum_on_label is not None:
                maximum_on_label_col = spinbox_col + 1
                slider_col += 1

        if maximum_on_label is not None:
            self.labelMaximum = QLabel()
            layout.addWidget(self.labelMaximum, row+1, maximum_on_label_col)
        layout.addWidget(self.slider, row+1, slider_col)
        layout.addWidget(self.spinBox, row+1, spinbox_col)
        
        if title is not None:
            layout.setRowStretch(0, 1)
        layout.setRowStretch(row+1, 1)
        layout.setColumnStretch(slider_col, 6)
        layout.setColumnStretch(spinbox_col, 1)

        self._layout = layout
        self.lastCol = col+1
        self.sliderCol = slider_col

        self.slider.valueChanged.connect(self.sliderValueChanged)
        self.slider.sliderReleased.connect(self.onEditingFinished)
        self.spinBox.valueChanged.connect(self.spinboxValueChanged)
        self.spinBox.editingFinished.connect(self.onEditingFinished)
        
        layout.setContentsMargins(5, 0, 5, 0)
        
        self.setLayout(layout)

        if maximum_on_label is not None:
            self.setMaximum(maximum_on_label)
            self.labelMaximum.setText(f'/{maximum_on_label}')

    def onEditingFinished(self):
        self.editingFinished.emit()

    def maximum(self):
        return self.slider.maximum()

    def minimum(self):
        return self.slider.minimum()

    def setValue(self, value, emitSignal=False):
        valueInt = value
        if self._normalize:
            valueInt = int(value*self.slider.maximum())
        elif self._isFloat:
            valueInt = int(value*self._normalize_factor)

        self.spinBox.valueChanged.disconnect()
        self.spinBox.setValue(value)
        self.spinBox.valueChanged.connect(self.spinboxValueChanged)

        self.slider.valueChanged.disconnect()
        if valueInt > self.slider.maximum():
            self.slider.setMaximum(valueInt)
        self.slider.setValue(valueInt)
        self.slider.valueChanged.connect(self.sliderValueChanged)

        if emitSignal:
            self.sigValueChange.emit(self.value())
            self.valueChanged.emit(self.value())

    def setMaximum(self, max_val, including_spinbox=False):
        max_val_int = max_val
        if isinstance(max_val, float):
            max_val_int = int(max_val*self._normalize_factor)
            
        self.slider.setMaximum(max_val_int)
        if including_spinbox:
            self.spinBox.setMaximum(max_val)

    def setSingleStep(self, step):
        self.spinBox.setSingleStep(step)

    def setMinimum(self, min_val, including_spinbox=False):
        min_val_int = min_val
        if isinstance(min_val, float):
            min_val_int = int(min_val*self._normalize_factor)
            
        self.slider.setMinimum(min_val_int)
        if including_spinbox:
            self.spinBox.setMinimum(min_val)

    def setRange(self, min_val, max_val, including_spinbox=False):
        self.setMinimum(min_val, including_spinbox=including_spinbox)
        self.setMaximum(max_val, including_spinbox=including_spinbox)

    def setSingleStep(self, step):
        self.spinBox.setSingleStep(step)

    def setDecimals(self, decimals):
        self.spinBox.setDecimals(decimals)

    def setTickPosition(self, position):
        self.slider.setTickPosition(position)

    def setTickInterval(self, interval):
        self.slider.setTickInterval(interval)

    def sliderValueChanged(self, val):
        self.spinBox.blockSignals(True)
        if self._normalize:
            valF = val/self.slider.maximum()
            self.spinBox.setValue(valF)
        elif self._isFloat:
            val_float = val / self._normalize_factor
            self.spinBox.setValue(val_float)
        else:
            self.spinBox.setValue(val)
        self.spinBox.blockSignals(False)
        self.sigValueChange.emit(self.value())
        self.valueChanged.emit(self.value())

    def spinboxValueChanged(self, val):
        if self._normalize:
            val = int(val*self.slider.maximum())
        elif self._isFloat:
            val = int(val*self._normalize_factor)
        
        self.slider.valueChanged.disconnect()
        self.slider.setValue(val)
        self.slider.valueChanged.connect(self.sliderValueChanged)
        self.sigValueChange.emit(self.value())
        self.valueChanged.emit(self.value())

    def value(self):
        return self.spinBox.value()
    
    def setDisabled(self, disabled) -> None:
        self.slider.setDisabled(disabled)
        self.spinBox.setDisabled(disabled)

class BaseImageItem(pg.ImageItem):
    def __init__(
            self, image=None, **kargs
        ):
        self.minMaxValuesMapper = None
        self.minMaxValuesMapperPreproc = None
        self.minMaxValuesMapperCombined = None
        self.minMaxValuesMapperEqualized = None
        self.pos_i = 0
        self.z = 0
        self.frame_i = 0
        self.usePreprocessed = False
        self.useEqualized = False
        self.useCombined = False
        self._isRgba = False
        
        super().__init__(image, **kargs)
        self.autoLevelsEnabled = None
    
    def isRgba(self):
        return self._isRgba
    
    def setEnableAutoLevels(self, enabled: bool):
        self.autoLevelsEnabled = enabled
    
    def setImage(
            self, image=None, autoLevels=None, **kargs
        ):
        if autoLevels is None:
            autoLevels = self.autoLevelsEnabled
        
        if image is not None and image.ndim == 3 and image.shape[2] in (3, 4):
            self._isRgba = True
        
        super().setImage(image, autoLevels=autoLevels, **kargs)
        
    def preComputedMinMaxValues(self, data: List['load.loadData']):
        self.minMaxValuesMapper = {}
        for pos_i, posData in enumerate(data):
            img_data = posData.img_data
            requires_time_dim = (
                posData.img_data.ndim == 2
                or (posData.img_data.ndim == 3 and posData.SizeZ > 1)
            )
            if requires_time_dim:
                img_data = (img_data,)
            
            for frame_i, image in enumerate(img_data):
                if image.ndim == 3:
                    self._updateMinMaxValuesProjections(
                        image, pos_i, frame_i, self.minMaxValuesMapper
                    )
                    
                if image.ndim == 2:
                    image = (image,)
                
                for z, img in enumerate(image):
                    self.minMaxValuesMapper[(pos_i, frame_i, z)] = (
                        np.nanmin(img), np.nanmax(img)
                    )
    
    def updateMinMaxValuesEqualizedData(
            self, 
            data: List['load.loadData'], 
            pos_i: int, 
            frame_i: int, 
            z_slice: Union[int, str],
        ):
        if self.minMaxValuesMapperEqualized is None:
            self.minMaxValuesMapperEqualized = {}

        posData = data[pos_i]
        img = posData.equalized_img_data[frame_i][z_slice]
        key = (pos_i, frame_i, z_slice)
        self.minMaxValuesMapperEqualized[key] = (np.nanmin(img), np.nanmax(img)) 
    
    def updateMinMaxValuesEqualizedDataProjections(
            self, 
            data: List['load.loadData'], 
            pos_i: int, 
            frame_i: int, 
        ):    
        posData = data[pos_i]
        eq_zstack = posData.equalized_img_data[frame_i]
        
        self._updateMinMaxValuesProjections(
            eq_zstack, pos_i, frame_i, self.minMaxValuesMapperEqualized
        )
    
    def _updateMinMaxValuesProjections(self, zstack, pos_i, frame_i, mapper):
        max_proj = zstack.max(axis=0)
        key = (pos_i, frame_i, 'max z-projection')
        mapper[key] = np.nanmin(max_proj), np.nanmax(max_proj)
        
        mean_proj = zstack.mean(axis=0)
        key = (pos_i, frame_i, 'mean z-projection')
        mapper[key] = np.nanmin(mean_proj), np.nanmax(mean_proj)
        
        median_proj = np.median(zstack, axis=0)
        key = (pos_i, frame_i, 'median z-proj.')
        mapper[key] = np.nanmin(median_proj), np.nanmax(median_proj)
    
    def updateMinMaxValuesPreprocessedData(
            self, 
            data: List['load.loadData'], 
            pos_i: int, 
            frame_i: int, 
            z_slice: Union[int, str],
        ):
        if self.minMaxValuesMapperPreproc is None:
            self.minMaxValuesMapperPreproc = {}

        posData = data[pos_i]
        img = posData.preproc_img_data[frame_i][z_slice]
        key = (pos_i, frame_i, z_slice)
        self.minMaxValuesMapperPreproc[key] = (np.nanmin(img), np.nanmax(img))

    def updateMinMaxValuesPreprocessedProjections(
            self, 
            data: List['load.loadData'], 
            pos_i: int, 
            frame_i: int, 
        ):    
        posData = data[pos_i]
        zstack = posData.preproc_img_data[frame_i]
        
        self._updateMinMaxValuesProjections(
            zstack, pos_i, frame_i, self.minMaxValuesMapperPreproc
        )
    
    def updateMinMaxValuesCombinedData(
            self,
            data: List['load.loadData'],
            pos_i: int,
            frame_i: int,
            z_slice: Union[int, str],
        ):
        if self.minMaxValuesMapperCombined is None:
            self.minMaxValuesMapperCombined = {}
        
        posData = data[pos_i]
        img = posData.combine_img_data[frame_i][z_slice]
        key = (pos_i, frame_i, z_slice)
        self.minMaxValuesMapperCombined[key] = (np.nanmin(img), np.nanmax(img))
    
    def updateMinMaxValuesCombinedDataProjections(
            self, 
            data: List['load.loadData'], 
            pos_i: int, 
            frame_i: int, 
        ):    
        posData = data[pos_i]
        zstack = posData.combine_img_data[frame_i]
        
        self._updateMinMaxValuesProjections(
            zstack, pos_i, frame_i, self.minMaxValuesMapperCombined
        )
    
    def setCurrentPosIndex(self, pos_i: int):
        self.pos_i = pos_i
    
    def setCurrentFrameIndex(self, frame_i: int):
        self.frame_i = frame_i
    
    def setCurrentZsliceIndex(self, z: int):
        self.z = z
    
    def quickMinMax(self, targetSize=1e6):
        if self.isRgba():
            return super().quickMinMax(targetSize=targetSize)
            
        if self.usePreprocessed and self.minMaxValuesMapperPreproc is not None:
            minMaxValuesMapper = self.minMaxValuesMapperPreproc
        elif self.useCombined and self.minMaxValuesMapperCombined is not None:
            minMaxValuesMapper = self.minMaxValuesMapperCombined
        elif self.useEqualized and self.minMaxValuesMapperEqualized is not None:
            minMaxValuesMapper = self.minMaxValuesMapperEqualized
        else:
            minMaxValuesMapper = self.minMaxValuesMapper
        
        if minMaxValuesMapper is None:
            return super().quickMinMax(targetSize=targetSize)
        
        try:
            key = (self.pos_i, self.frame_i, self.z)
            levels = minMaxValuesMapper[key]
            return levels
        except Exception as err:
            pass
        
        try:
            key = (self.pos_i, self.frame_i, self.z)
            levels = self.minMaxValuesMapper[key]
            return levels
        except Exception as err:
            return super().quickMinMax(targetSize=targetSize)
    
    def setOpacity(self, value, **kwargs):
        if value == 0:
            value = 0.001
        
        if value == 1:
            value = 0.999
            
        super().setOpacity(value)
        

class BaseLabelsImageItem(pg.ImageItem):
    def __init__(
            self, image=None, **kargs
        ):
        super().__init__(image, **kargs)
    
    def setImage(self, image=None, **kwargs):
        if image is None:
            return
        autoLevels = kwargs.get('autoLevels')
        if autoLevels is None:
            kwargs['autoLevels'] = False
        super().setImage(image, **kwargs)

class OverlayImageItem(pg.ImageItem):
    def __init__(
            self, image=None, **kargs
        ):
        super().__init__(image, **kargs)
        self.autoLevelsEnabled = None
    
    def setEnableAutoLevels(self, enabled: bool):
        self.autoLevelsEnabled = enabled
    
    def setImage(
            self, image=None, autoLevels=None, **kargs
        ):
        if autoLevels is None:
            autoLevels = self.autoLevelsEnabled
        
        super().setImage(image, autoLevels=autoLevels, **kargs)
        
    def setOpacity(self, value, **kwargs):
        if value == 0:
            value = 0.001
        
        if value == 1:
            value = 0.999
            
        super().setOpacity(value)

class ParentImageItem(BaseImageItem):
    def __init__(
            self, image=None, linkedImageItem=None, activatingActions=None,
            debug=False, **kargs
        ):
        super().__init__(image, **kargs)
        self.linkedImageItem = linkedImageItem
        self.activatingActions = activatingActions
        self.debug = debug
        self._forceDoNotUpdateLinked = False
        self.autoLevelsEnabled = None
    
    def clear(self):
        if self.linkedImageItem is not None:
            self.linkedImageItem.clear()
        return super().clear()
    
    def isLinkedImageItemActive(self):
        if self._forceDoNotUpdateLinked:
            return False
        
        if self.linkedImageItem is None:
            return False
        
        if self.activatingActions is None:
            return False
        
        for action in self.activatingActions:
            if action.isChecked():
                return True
            
        return False
    
    def setEnableAutoLevels(self, enabled: bool):
        self.autoLevelsEnabled = enabled
    
    def setUsePreprocessed(self, usePreprocessed):
        self.usePreprocessed = usePreprocessed
        if self.linkedImageItem is None:
            return
        
        self.linkedImageItem.usePreprocessed = usePreprocessed
    
    def setUseCombined(self, useCombined):
        self.useCombined = useCombined
        if self.linkedImageItem is None:
            return
        
        self.linkedImageItem.useCombined = useCombined
    
    def preComputedMinMaxValues(self, *args, **kwargs):
        super().preComputedMinMaxValues(*args, **kwargs)
        if self.linkedImageItem is None:
            return
        
        self.linkedImageItem.minMaxValuesMapper = self.minMaxValuesMapper
    
    def updateMinMaxValuesPreprocessedData(self, *args, **kwargs):
        super().updateMinMaxValuesPreprocessedData(*args, **kwargs)
        
        if self.linkedImageItem is None:
            return
        
        self.linkedImageItem.minMaxValuesMapper = self.minMaxValuesMapper
    
    def updateMinMaxValuesCombinedData(self, *args, **kwargs):
        super().updateMinMaxValuesCombinedData(*args, **kwargs)
        
        if self.linkedImageItem is None:
            return
        
        self.linkedImageItem.minMaxValuesMapperCombined = (
            self.minMaxValuesMapperCombined
        )
    
    def updateMinMaxValuesCombinedDataProjections(self, *args, **kwargs):
        super().updateMinMaxValuesCombinedDataProjections(*args, **kwargs)
        
        if self.linkedImageItem is None:
            return
        
        self.linkedImageItem.minMaxValuesMapperCombined = (
            self.minMaxValuesMapperCombined
        )
    
    def updateMinMaxValuesEqualizedDataProjections(self, *args, **kwargs):
        super().updateMinMaxValuesEqualizedDataProjections(*args, **kwargs)
        
        if self.linkedImageItem is None:
            return
        
        self.linkedImageItem.minMaxValuesMapperEqualized = (
            self.minMaxValuesMapperEqualized
        )
    
    def updateMinMaxValuesEqualizedData(self, *args, **kwargs):
        super().updateMinMaxValuesEqualizedData(*args, **kwargs)
        
        if self.linkedImageItem is None:
            return
        
        self.linkedImageItem.minMaxValuesMapperEqualized = (
            self.minMaxValuesMapperEqualized
        )
    
    def setCurrentPosIndex(self, *args, **kwargs):
        super().setCurrentPosIndex(*args, **kwargs)
        
        if self.linkedImageItem is None:
            return
        
        self.linkedImageItem.pos_i = self.pos_i
    
    def setCurrentFrameIndex(self, *args, **kwargs):
        super().setCurrentFrameIndex(*args, **kwargs)
        
        if self.linkedImageItem is None:
            return
        
        self.linkedImageItem.frame_i = self.frame_i + 1
    
    def setCurrentZsliceIndex(self, *args, **kwargs):
        super().setCurrentZsliceIndex(*args, **kwargs)
        
        if self.linkedImageItem is None:
            return
        
        self.linkedImageItem.z = self.z
    
    def setImage(
            self, image=None, autoLevels=None, next_frame_image=None, 
            scrollbar_value=None, force_set_linked=False, **kargs
        ):
        if autoLevels is None:
            autoLevels = self.autoLevelsEnabled
        
        super().setImage(image, autoLevels=autoLevels, **kargs)
        
        if self.linkedImageItem is None:
            return
        
        if not self.isLinkedImageItemActive() and not force_set_linked:
            return
        
        if next_frame_image is not None:
            self.linkedImageItem.setImage(
                next_frame_image, 
                scrollbar_value=scrollbar_value, 
                autoLevels=autoLevels
            )
        elif image is not None:
            self.linkedImageItem.setImage(image)
    
    def updateImage(self, *args, **kargs):
        if self.isLinkedImageItemActive():
            self.linkedImageItem.image = self.image
            self.linkedImageItem.updateImage(*args, **kargs)
        return super().updateImage(*args, **kargs)
    
    def setOpacity(self, value, applyToLinked=True):
        super().setOpacity(value)
        if not applyToLinked:
            return
        
        if self.linkedImageItem is None:
            return
        
        self.linkedImageItem.setOpacity(value)
    
    def setLookupTable(self, lut):
        super().setLookupTable(lut)
        # if self.linkedImageItem is not None:
        #     self.linkedImageItem.setLookupTable(lut)
    
    def setLevels(self, levels, **kwargs):
        super().setLevels(levels, **kwargs)
        if self.linkedImageItem is None:
            return
        
        self.linkedImageItem.setLevels(levels, **kwargs)

class ChildImageItem(BaseImageItem):
    def __init__(self, *args, linkedScrollbar=None, **kwargs):
        BaseImageItem.__init__(self, *args, **kwargs)
        self.linkedScrollbar = linkedScrollbar
    
    def setImage(self, img=None, z=None, scrollbar_value=None, **kargs):
        autoLevels = kargs.get('autoLevels')
        if autoLevels is None:
            kargs['autoLevels'] = False

        if img is None:
            BaseImageItem.setImage(self, img, **kargs)
            return

        if img.ndim == 3 and img.shape[-1] > 4 and z is not None:
            BaseImageItem.setImage(self, img[z], **kargs)
        else:
            BaseImageItem.setImage(self, img, **kargs)
        
        if self.linkedScrollbar is None:
            return
        
        if not self.linkedScrollbar.isEnabled():
            return
        
        if scrollbar_value is None:
            return
        
        self.linkedScrollbar.setValueNoSignal(scrollbar_value)

class labImageItem(pg.ImageItem):
    def __init__(self, *args, **kwargs):
        pg.ImageItem.__init__(self, *args, **kwargs)

    def setImage(self, img=None, z=None, **kargs):
        autoLevels = kargs.get('autoLevels')
        if autoLevels is None:
            kargs['autoLevels'] = False

        if img is None:
            pg.ImageItem.setImage(self, img, **kargs)
            return

        if img.ndim == 3 and img.shape[-1] > 4 and z is not None:
            pg.ImageItem.setImage(self, img[z], **kargs)
        else:
            pg.ImageItem.setImage(self, img, **kargs)
        
            

class PostProcessSegmSlider(sliderWithSpinBox):
    def __init__(self, *args, label=None, **kwargs):
        super().__init__(*args, **kwargs)

        self.label = label
        self.checkbox = QCheckBox('Disable')
        self._layout.addWidget(self.checkbox, self.sliderCol, self.lastCol+1)
        self.checkbox.toggled.connect(self.onCheckBoxToggled)
        self.valueChanged.connect(self.checkExpandRange)
    
    def onCheckBoxToggled(self, checked: bool) -> None:
        super().setDisabled(checked)
        if self.label is not None:
            self.label.setDisabled(checked)
        self.onValueChanged(None)
        self.onEditingFinished()
    
    def onValueChanged(self, value):
        self.valueChanged.emit(value)
    
    def checkExpandRange(self, value):
        if value == self.maximum():
            range = int(self.maximum() - self.minimum())
            half_range = int(range/2)
            newMinimum = self.minimum() + half_range
            newMaximum = self.maximum() + half_range
            self.setMaximum(newMaximum)
            self.setMinimum(newMinimum)
        elif value == self.minimum():
            range = int(self.maximum() - self.minimum())
            half_range = int(range/2)
            newMinimum = self.minimum() - half_range
            newMaximum = self.maximum() - half_range
            self.setMaximum(newMaximum)
            self.setMinimum(newMinimum)
    
    def onEditingFinished(self):
        self.editingFinished.emit()
    
    def value(self):
        if self.checkbox.isChecked():
            return None
        else:
            return super().value()

class GhostContourItem(pg.PlotDataItem):
    def __init__(
            self, ParentPlotItem, penColor=(245, 184, 0, 100), 
            textColor=(245, 184, 0)
        ):
        super().__init__()
        # Yellow pen
        self.setPen(pg.mkPen(width=2, color=penColor))
        self.label = myLabelItem()
        self.label.setAttr('bold', True)
        self.label.setAttr('color', textColor)
        self._ParentPlotItem = ParentPlotItem
    
    def addToPlotItem(self):
        self._ParentPlotItem.addItem(self)
        self._ParentPlotItem.addItem(self.label)
    
    def removeFromPlotItem(self):
        self._ParentPlotItem.removeItem(self.label)
        self._ParentPlotItem.removeItem(self)
    
    def setData(
            self, xx=None, yy=None, fontSize=11, ID=0,
            y_cursor=None, x_cursor=None
        ):
        if xx is None:
            xx = []
        if yy is None:
            yy = []
        self._is_empty = len(xx) == 0 and ID == 0
        super().setData(xx, yy)
        if not hasattr(self, 'label'):
            return

        if ID == 0:
            self.label.setText('')
        else:
            self.label.setText(f'{ID}', size=fontSize)
            w, h = self.label.itemRect().width(), self.label.itemRect().height()
            self.label.setPos(x_cursor, y_cursor-h)

    def clear(self):
        if getattr(self, '_is_empty', False):
            # Already empty (called at every mouse move)
            return
        self.setData([], [])

class GhostMaskItem(pg.ImageItem):
    def __init__(self, ParentPlotItem):
        super().__init__()
        self.label = myLabelItem()
        self.label.setAttr('bold', True)
        self.label.setAttr('color', (245, 184, 0))
        self._ParentPlotItem = ParentPlotItem
    
    def initImage(self, imgShape):
        image = np.zeros(imgShape, dtype=np.uint32)
        self.setImage(image)
        self._is_cleared = True
    
    def initLookupTable(self, rgbaColor):
        lut = np.zeros((2, 4), dtype=np.uint8)
        lut[1,-1] = 255
        lut[1,:-1] = rgbaColor
        self.setLookupTable(lut)
    
    def addToPlotItem(self):
        self._ParentPlotItem.addItem(self)
        self._ParentPlotItem.addItem(self.label)
    
    def removeFromPlotItem(self):
        self._ParentPlotItem.removeItem(self.label)
        self._ParentPlotItem.removeItem(self)
    
    def updateGhostImage(self, ID=0, y_cursor=None, x_cursor=None, fontSize=None):
        self.setImage(self.image)
        self._is_cleared = False

        if ID == 0:
            self.label.setText('')
            return
        
        self.label.setText(f'{ID}', size=fontSize)
        w, h = self.label.itemRect().width(), self.label.itemRect().height()
        self.label.item.setPos(x_cursor, y_cursor-h)
    
    def clear(self):
        if getattr(self, '_is_cleared', False):
            # Already cleared (called at every mouse move). Zeroing the
            # image and setting it again would redraw the whole image
            return
        if hasattr(self, 'label'):
            self.label.setText('')
        if self.image is None:
            return
        self.image[:] = 0
        self.setImage(self.image)
        self._is_cleared = True

class MirroredCursorItem(QGraphicsPathItem):
    """Cursor mirroring the mouse cursor on another image (same look as a
    `pg.ScatterPlotItem` with one point, symbol `symbol`, size `size` pixels).

    Much faster to move than a `pg.ScatterPlotItem`: moving it only
    repaints its small region and does not change the bounds of the plot.
    It has the same `setData(xx, yy)` method (one or zero points).
    """
    def __init__(self, symbol='d', size=16, pen=None, brush=None):
        super().__init__()
        path = pg.graphicsItems.ScatterPlotItem.Symbols[symbol]
        self.setPath(QTransform.fromScale(size, size).map(path))
        if pen is not None:
            self.setPen(pen)
        if brush is not None:
            self.setBrush(brush)
        # Fixed size in pixels, i.e., independent of the zoom
        self.setFlag(QGraphicsPathItem.GraphicsItemFlag.ItemIgnoresTransformations)
        self.setZValue(1e9)
        # Own state, not `isVisible()` (False whenever the plot is hidden)
        self._isShown = False
        self.hide()

    def setData(self, xx, yy):
        if len(xx) == 0:
            if self._isShown:
                self._isShown = False
                self.hide()
            return

        self.setPos(float(xx[0]), float(yy[0]))
        if not self._isShown:
            self._isShown = True
            self.show()

    def getData(self):
        if not self._isShown:
            return np.array([]), np.array([])
        pos = self.pos()
        return np.array([pos.x()]), np.array([pos.y()])

class AutoGrowFixedSizeLabel(QLabel):
    """QLabel with a fixed size fitting its text, re-sized only when the
    text does not fit or is much shorter.

    Changing the text of a normal QLabel re-layouts its parents (e.g., the
    status bar and the main window with its toolbars), which is slow when
    done at every mouse move (e.g., hover values). With a fixed size this
    happens only when the text length changes a lot. With an empty text
    (e.g., the mouse left the image) the space is released.
    """
    # Shrink when the text is shorter than this fraction of the width
    _SHRINK_FRACTION = 0.7
    # Qt's QWIDGETSIZE_MAX (default maximum size of widgets)
    _QWIDGETSIZE_MAX = (1 << 24) - 1

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._fixedSize = None
        self._measureLabel = None
        self._fitText()

    def setText(self, text):
        super().setText(text)
        self._fitText()

    def _textSizeHint(self):
        # The size hint of a QLabel is at least its minimum width -->
        # measure the text with an unconstrained (hidden) label
        if self._measureLabel is None:
            self._measureLabel = QLabel()
        label = self._measureLabel
        label.setFont(self.font())
        label.setTextFormat(self.textFormat())
        label.setText(self.text())
        return label.sizeHint()

    def _fitText(self):
        if not self.text():
            if self._fixedSize is not None:
                # Release the space for the other widgets (e.g., messages
                # of the status bar)
                self._fixedSize = None
                self.setMinimumSize(0, 0)
                self.setMaximumSize(self._QWIDGETSIZE_MAX, self._QWIDGETSIZE_MAX)
            return

        hint = self._textSizeHint()
        if self._fixedSize is not None:
            fixedWidth, fixedHeight = self._fixedSize
            fits = hint.width() <= fixedWidth and hint.height() <= fixedHeight
            isMuchShorter = hint.width() < self._SHRINK_FRACTION*fixedWidth
            if fits and not isMuchShorter:
                return

        # Some slack so that the label is not re-sized at every small
        # increase of the text length (e.g., one more digit)
        slack = 4*self.fontMetrics().averageCharWidth()
        width = hint.width() + slack
        height = hint.height()
        self._fixedSize = (width, height)
        self.setFixedSize(width, height)

class MouseMoveTrailingEdgeFilter(QObject):
    """Make sure that the last mouse move over a pyqtgraph view is always
    delivered to the items (e.g., hover events).

    pyqtgraph ignores the mouse moves that come less than
    1/`mouseRateLimit` seconds (default 100 Hz) after the last delivered
    one. If the mouse stops right after an ignored move, the hover position
    (e.g., of mirrored cursors) is stale until the mouse moves again.
    This filter sends the last ignored move again when it is allowed.
    """
    def __init__(self, view: pg.GraphicsView):
        super().__init__(view)
        self._view = view
        self._viewport = view.viewport()
        self._lastIgnoredMove = None
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._sendLastIgnoredMove)
        self._viewport.installEventFilter(self)

    def _isMoveIgnoredByScene(self):
        isMoveAllowed = getattr(self._view.scene(), '_moveEventIsAllowed', None)
        if isMoveAllowed is None:
            return False
        return not isMoveAllowed()

    def eventFilter(self, watched, event):
        if watched is not self._viewport:
            return False

        eventType = event.type()
        if eventType == QEvent.Type.MouseMove:
            if not self._isMoveIgnoredByScene():
                self._timer.stop()
                self._lastIgnoredMove = None
                return False

            if PYQT6:
                localPos = QPointF(event.position())
                globalPos = QPointF(event.globalPosition())
            else:
                localPos = QPointF(event.localPos())
                globalPos = QPointF(event.screenPos())
            self._lastIgnoredMove = (localPos, globalPos)
            if not self._timer.isActive():
                rateLimit = pg.getConfigOption('mouseRateLimit')
                self._timer.start(ceil(1000/rateLimit) + 1)
        elif eventType in self._cancellingEventTypes:
            # E.g., a button press/release is delivered at its own position
            # and a move with an outdated button state must not follow it
            self._timer.stop()
            self._lastIgnoredMove = None
        return False

    _cancellingEventTypes = (
        QEvent.Type.Leave, QEvent.Type.Hide, QEvent.Type.MouseButtonPress,
        QEvent.Type.MouseButtonRelease, QEvent.Type.MouseButtonDblClick,
        QEvent.Type.Wheel
    )

    def _sendLastIgnoredMove(self):
        if self._lastIgnoredMove is None:
            return

        localPos, globalPos = self._lastIgnoredMove
        self._lastIgnoredMove = None
        event = QMouseEvent(
            QEvent.Type.MouseMove, localPos, globalPos,
            Qt.MouseButton.NoButton, QApplication.mouseButtons(),
            QApplication.keyboardModifiers()
        )
        QApplication.sendEvent(self._viewport, event)

class PostProcessSegmSpinbox(QWidget):
    valueChanged = Signal(int)
    editingFinished = Signal()
    sigCheckboxToggled = Signal()

    def __init__(self, *args, isFloat=False, label=None, **kwargs):
        super().__init__(*args, **kwargs)

        layout = QHBoxLayout()

        if isFloat:
            self.spinBox = DoubleSpinBox()
        else:
            self.spinBox = SpinBox()

        self.spinBox.valueChanged.connect(self.onValueChanged)
        self.spinBox.editingFinished.connect(self.onEditingFinished)

        layout.addWidget(self.spinBox)
        self.checkbox = QCheckBox('Disable')
        layout.addWidget(self.checkbox)
        layout.setStretch(0,1)
        layout.setStretch(1,0)

        self.label = label

        self.checkbox.toggled.connect(self.onCheckBoxToggled)
        
        layout.setContentsMargins(5, 0, 5, 0)
    
        self.setLayout(layout)
    
    def onCheckBoxToggled(self, checked: bool) -> None:
        self.spinBox.setDisabled(checked)
        if self.label is not None:
            self.label.setDisabled(checked)
        self.onValueChanged(None)
        self.onEditingFinished()
    
    def onValueChanged(self, value):
        self.valueChanged.emit(value)
    
    def onEditingFinished(self):
        self.editingFinished.emit()

    def maximum(self):
        return self.spinBox.maximum()
    
    def setValue(self, value):
        self.spinBox.setValue(value)
    
    def sizeHint(self):
        return self.spinBox.sizeHint()
    
    def setMaximum(self, max):
        self.spinBox.setMaximum(max)

    def setSingleStep(self, step):
        self.spinBox.setSingleStep(step)

    def setMinimum(self, min):
        self.spinBox.setMinimum(min)

    def setSingleStep(self, step):
        self.spinBox.setSingleStep(step)
    
    def setDecimals(self, decimals):
        self.spinBox.setDecimals(decimals)
    
    def value(self):
        if self.checkbox.isChecked():
            return None
        else:
            return self.spinBox.value()

class CopiableCommandWidget(QGroupBox):
    def __init__(self, command='', parent=None, font_size='13px'):
        super().__init__(parent)
        
        layout = QHBoxLayout()
        
        label = QLabel(self)
        self.label = label
        self._font_size = font_size
        self.setCommand(command, font_size=font_size)
        label.setTextInteractionFlags(
            Qt.TextBrowserInteraction | Qt.TextSelectableByKeyboard
        )
        layout.addWidget(label)
        layout.addWidget(QVLine(shadow='Plain', color='#4d4d4d'))
        copyButton = copyPushButton('Copy', flat=True, hoverable=True)
        copyButton.clicked.connect(self.copyToClipboard)
        layout.addWidget(copyButton)
        layout.addStretch(1)
        
        self.setLayout(layout)        
    
    def setWordWrap(self, wordWrap):
        self.label.setWordWrap(wordWrap)
    
    def copyToClipboard(self):        
        cb = QApplication.clipboard()
        cb.clear(mode=cb.Clipboard)
        plain_command = html.unescape(self._command).replace("\xa0", " ")
        cb.setText(plain_command, mode=cb.Clipboard)
        print('Command copied!')
    
    def setCommand(self, command, font_size=None, escape_html=True):
        if font_size is None:
            font_size = self._font_size
        
        self._command = command
        
        command = html.escape(command)
        txt = html_utils.paragraph(
            f'<code>{command}</code>', font_size=font_size
        )
        self.label.setText(txt)
    
    def command(self):
        return self._command
    
    def text(self):
        return self.label.text()
    
    def setTextInteractionFlags(self, flags):
        self.label.setTextInteractionFlags(flags)
    
def PostProcessSegmWidget(
        minimum, maximum, value, useSliders, isFloat=False, normalize=False,
        label=None
    ):
    if useSliders:
        if normalize:
            maximum = int(maximum*100)
        widget = PostProcessSegmSlider(
            normalize=normalize, isFloat=isFloat, label=label
        )
    else:
        widget = PostProcessSegmSpinbox(label=label, isFloat=isFloat)
    widget.setMinimum(minimum)
    widget.setMaximum(maximum)
    widget.setValue(value)
    return widget

# class Spinner(QLabel):
#     def __init__(self, size=150, parent=None):
#         super().__init__(parent)
#         # layout = QHBoxLayout()
        
#         # self._label = QLabel()
#         self.setAlignment(Qt.AlignCenter)
#         # self._label.setText('Ciao')
#         self._pixmap = QPixmap(':spinner.svg')
        
#         self._pixmapSize = size + size%2
#         self._halfPixmapSize = int(self._pixmapSize/2)
#         printl(self._pixmapSize, self._halfPixmapSize)
#         self.setPixmap(self._pixmap.scaled(self._pixmapSize, self._pixmapSize))

#         # self.setFixedSize(160, 160)
#         self._angle = 0
        
#         blurEffect = QGraphicsBlurEffect()
#         blurEffect.setBlurRadius(1.4)
#         self.setGraphicsEffect(blurEffect)
        
#         # layout.addWidget(self._label)
#         # self.setLayout(layout)

#         self.animation = QPropertyAnimation(self, b"angle", self)
#         self.animation.setStartValue(0)
#         self.animation.setEndValue(360)
#         self.animation.setLoopCount(-1)
#         self.animation.setDuration(1700)
#         self.animation.start()

#     @Property(int)
#     def angle(self):
#         return self._angle

#     @angle.setter
#     def angle(self, value):
#         self._angle = value
#         self.update()

#     def paintEvent(self, ev=None):
#         width, height = self.size().width(), self.size().height()
#         radius_x = int(width/2)
#         radius_y = int(height/2)
#         x = radius_x-self._halfPixmapSize
#         y = radius_y-self._halfPixmapSize
#         painter = QPainter(self)
#         painter.setRenderHint(QPainter.Antialiasing)
#         painter.translate(radius_x, radius_y)
#         painter.rotate(self._angle)
#         painter.translate(-radius_x, -radius_y)
#         painter.drawPixmap(x, y, self._pixmap.scaled(self._pixmapSize, self._pixmapSize))
#         painter.end()

class LoadingCircleAnimation(QLabel):
    def __init__(self, size=32, motionBlur=False, parent=None):
        super().__init__(parent)
        # layout = QHBoxLayout()
        
        # self._label = QLabel()
        self.setAlignment(Qt.AlignCenter)
        self._size = size + size%2
        self._radius = int(self._size/2)
        self.setFixedSize(self._size, self._size)
        self._dotDiameter = int(self._size*0.15)
        self._dotDiameter = self._dotDiameter + self._dotDiameter%2
        self._dotRadius = int(self._dotDiameter/2)
        
        self._rgb = _palettes.getPainterColor()[:3]
        self._index = 0
        
        self.setBrushesAndAngles()
        
        if motionBlur:
            blurEffect = QGraphicsBlurEffect()
            blurRadius = self._size*0.02
            if blurRadius < 1:
                blurRadius = 1
            blurEffect.setBlurRadius(blurRadius)
            self.setGraphicsEffect(blurEffect)

        self.animation = QPropertyAnimation(self, b"index", self)
        self.animation.setStartValue(0)
        self.animation.setEndValue(11)
        self.animation.setLoopCount(-1)
        self.animation.setDuration(1200)
        self.animation.start()
        
        self.update()
    
    def setVisible(self, visible):
        if visible:
            self.animation.start()
        else:
            self.animation.stop()
        super().setVisible(visible)
    
    def setBrushesAndAngles(self):
        self._brushes = []
        self._pens = []
        alphas = np.round(np.linspace(0, 255, 12)).astype(int)
        self._angles = np.arange(0, 360, 30)
        for alpha in alphas:
            color = QColor(*self._rgb, alpha)
            self._brushes.append(pg.mkBrush(color))
            self._pens.append(pg.mkPen(color))

    @Property(int)
    def index(self):
        return self._index

    @index.setter
    def index(self, value):
        self._index = value
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.translate(self._radius, self._radius)
        for i in range(12):
            idx = i - self._index
            angle = self._angles[i]
            painter.setBrush(self._brushes[idx])
            painter.setPen(self._pens[idx])
            x = (self._radius-self._dotRadius)*math.cos(angle*math.pi/180)
            y = (self._radius-self._dotRadius)*math.sin(angle*math.pi/180)
            painter.drawEllipse(QPointF(x, y), self._dotRadius, self._dotRadius)
        
        painter.end()

class QBaseWindow(QMainWindow):
    def __init__(self, parent=None):
        super().__init__(parent)

    def exec_(self):
        self.show(block=True)

    def show(self, block=False):
        self.setWindowFlags(Qt.Window)
        _window_stacking.keep_on_top_of_parents(
            self, getattr(self, '_keepOnTopOfParents', True)
        )
        super().show()
        if block:
            self.loop = QEventLoop()
            self.loop.exec_()

    def closeEvent(self, event):
        if hasattr(self, 'loop'):
            self.loop.exit()
    
    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key_Escape:
            event.ignore()
            return
            
        super().keyPressEvent(event)

class ScrollBarWithNumericControl(QWidget):
    sigValueChanged = Signal(int)
    sigMaxProjToggled = Signal(bool, object)
    
    def __init__(
            self, orientation=Qt.Horizontal, add_max_proj_button=False, 
            parent=None, labelText=''
        ) -> None:
        super().__init__(parent)
        
        self._slot = None
    
        layout = QHBoxLayout()
        self.scrollbar = QScrollBar(orientation, self)
        self.spinbox = SpinBox(self)
        self.maxLabel = QLabel(self)
        self.leftLabel = None
        idx = 0
        if labelText:
            self.leftLabel = QLabel(labelText)
            layout.addWidget(self.leftLabel)
            layout.setStretch(idx, 0)
            idx += 1

        layout.addWidget(self.spinbox)
        layout.setStretch(idx,0)
        idx += 1
        
        layout.addWidget(self.maxLabel)
        layout.setStretch(idx,0)
        idx += 1
        
        layout.addWidget(self.scrollbar)
        layout.setStretch(idx,1)
        idx += 1
        
        if add_max_proj_button:
            self.maxProjCheckbox = QCheckBox('MAX')
            self.scrollbar.maxProjCheckbox = self.maxProjCheckbox
            layout.addWidget(self.maxProjCheckbox)
            layout.setStretch(idx,0)
        
        layout.setContentsMargins(5, 0, 5, 0)

        self.setLayout(layout)

        self.spinbox.valueChanged.connect(self.spinboxValueChanged)
        self.scrollbar.valueChanged.connect(self.scrollbarValueChanged)

        if add_max_proj_button:
            self.maxProjCheckbox.toggled.connect(self.maxProjToggled)
    
    def setStartValue(self, start_value: int):
        if start_value is None:
            return

        self.spinbox.setStartValue(start_value)
        if self.leftLabel is None:
            return
        
        label_text = self.leftLabel.text()
        if start_value == 0:
            label_text = label_text.replace('n.', 'idx')
        else:
            label_text = label_text.replace('idx', 'n.')
        self.leftLabel.setText(label_text)
        if not self.maxLabel.text():
            return
        
        correction = start_value - self.spinbox.minimum()
        maximum = self.maximum()
        self.maxLabel.setText(f'/{maximum + correction}')

    def connectValueChanged(self, slot):
        self.sigValueChanged.connect(slot)
        self._slot = slot
    
    def setValueNoSignal(self, value):
        if self._slot is None:
            return
        self.sigValueChanged.disconnect()
        self.setValue(value)
        self.sigValueChanged.connect(self._slot)
    
    def maxProjToggled(self, checked):
        self.scrollbar.setDisabled(checked)
        self.sigMaxProjToggled.emit(checked, self)
    
    def showEvent(self, event) -> None:
        super().showEvent(event)

        self.scrollbar.setMinimumHeight(self.spinbox.height())
    
    def setMaximum(self, maximum):
        self.maxLabel.setText(f'/{maximum}')
        self.scrollbar.setMaximum(maximum)
        self.spinbox.setMaximum(maximum)
        self.setStartValue(self.spinbox._start_value)
    
    def setMinimum(self, minumum):
        self.scrollbar.setMinimum(minumum)
        self.spinbox.setMinimum(minumum)
        self.setStartValue(self.spinbox._start_value)
    
    def spinboxValueChanged(self, value):
        self.scrollbar.setValue(value)
    
    def scrollbarValueChanged(self, value):
        self.spinbox.setValue(value)
        self.sigValueChanged.emit(value)
    
    def setValue(self, value):
        self.scrollbar.setValue(value)
    
    def value(self):
        return self.scrollbar.value()
    
    def maximum(self):
        return self.scrollbar.maximum()

class ImShowPlotItem(pg.PlotItem):
    def __init__(
            self, parent=None, name=None, labels=None, title=None, 
            viewBox=None, axisItems=None, enableMenu=True, **kargs
        ):
        super().__init__(
            parent, name, labels, title, viewBox, axisItems, enableMenu, 
            **kargs
        )
        # Overwrite zoom out button behaviour to disable autoRange after
        # clicking it.
        # If autorange is enabled, it is called everytime the brush or eraser 
        # scatter plot items touches the border causing flickering
        self.disableAutoRange()
        self.autoBtn.mode = 'manual'
        self.invertY(True)
        self.setAspectLocked(True)
        self.addImageItem(kargs.get('imageItem'))
        
        self._selected = False
        self.selectingRects = []
    
    def setSelectableTitle(self, title: QGraphicsProxyWidget, **kwargs):
        self.layout.removeItem(self.titleLabel)
        self.layout.addItem(title, 0, 1, alignment=Qt.AlignCenter)
    
    def isSelected(self):
        return self._selected
    
    def setSelected(
            self, selected: bool, 
            xlim=(-np.inf, np.inf), 
            ylim=(-np.inf, np.inf)
        ):
        if selected == self._selected:
            return
        
        if selected:
            ((xmin, xmax), (ymin, ymax)) = self.viewRange()
            ylim_min, ylim_max = ylim
            xlim_min, xlim_max = xlim
            
            xmin = max(xlim_min, xmin)
            xmax = min(xlim_max, xmax)
            ymin = max(ylim_min, ymin)
            ymax = min(ylim_max, ymax)
            
            w = xmax - xmin
            h = ymax - ymin
            
            bs = round(((w + h) / 2) * 0.02)
            if bs < 1:
                bs = 1
            
            rect_left = RectItem(QRectF(xmin, ymin, bs, h))
            rect_top = RectItem(QRectF(xmin+bs, ymin, w-bs-bs, bs))
            rect_right = RectItem(QRectF(xmax-bs, ymin, bs, h))
            rect_bottom = RectItem(QRectF(xmin+bs, ymax-bs, w-bs-bs, bs))
            self.selectingRects.append(rect_left)
            self.selectingRects.append(rect_top)
            self.selectingRects.append(rect_right)
            self.selectingRects.append(rect_bottom)
            
            self.addItem(rect_left)
            self.addItem(rect_top)
            self.addItem(rect_right)
            self.addItem(rect_bottom)
        else:
            for rect in self.selectingRects:
                self.removeItem(rect)
            self.selectingRects = []
        
        self._selected = selected
    
    def addImageItem(self, imageItem):
        self.imageItem = imageItem
        if imageItem is None:
            return
        
        self.setupContextMenu()
        self.addItem(imageItem)
    
    def setupContextMenu(self):
        shuffleCmapAction = QAction('Shuffle colormap', self.vb.menu)
        shuffleCmapAction.triggered.connect(self.shuffleColormap)
        self.vb.menu.addAction(shuffleCmapAction)
        
        self.resetCmapAction = QAction('Reset colormap', self.vb.menu)
        self.resetCmapAction.triggered.connect(self.resetColormap)
        self.vb.menu.addAction(self.resetCmapAction)
        self.resetCmapAction.setDisabled(True)
    
    def shuffleColormap(self):
        N = self.imageItem._numLevels
        colors = self.imageItem.lut/255
        cmap = LinearSegmentedColormap.from_list('shuffled', colors, N=N)
        lut = plot.matplotlib_cmap_to_lut(cmap, n_colors=N)
        if not self.resetCmapAction.isEnabled():
            self._defaultLut = lut.copy()
        bkgrColor = lut[0].copy()
        np.random.shuffle(lut)
        lut[0] = bkgrColor
        self.imageItem.setLookupTable(lut)
        self.imageItem.update()
        self.resetCmapAction.setDisabled(False)
    
    def resetColormap(self):
        self.imageItem.setLookupTable(self._defaultLut)
    
    def autoBtnClicked(self):
        self.autoRange()
    
    def autoRange(self):
        self.vb.autoRange()
        self.autoBtn.hide()

class _ImShowImageItem(pg.ImageItem):
    sigDataHover = Signal(str)
    sigHoverEvent = Signal(object, object)
    sigMousePressEvent = Signal(object, object)

    def __init__(self, idx) -> None:
        super().__init__()
        self._idx = idx
        self._cursors = []
        self._autoLevels = True
    
    def _getHoverImageValue(self, xdata, ydata):
        try:
            value = self.image[ydata, xdata]
            return value
        except Exception as err:
            return
    
    def setAutoLevels(self, autoLevels):
        self._autoLevels = autoLevels
    
    def mousePressEvent(self, event):
        self.sigMousePressEvent.emit(self, event)
        super().mousePressEvent(event)
    
    def setOtherImagesCursors(self, cursors):
        self._cursors = cursors
    
    def clearCursors(self):
        for p, cursor in enumerate(self._cursors):
            if p == self._idx:
                continue
            
            cursor.setData([], [])
    
    def setImage(self, *args, **kwargs):
        if 'autoLevels' not in kwargs:
            kwargs['autoLevels'] = self._autoLevels
            
        super().setImage(*args, **kwargs)             
        if not args:
            return
        
        if not kwargs['autoLevels']:
            return
        
        image = args[0]
        self._imageMax = image.max()
        self._imageMin = image.min()
        self._numLevels = self._imageMax - self._imageMin
    
    def hoverEvent(self, event):
        self.sigHoverEvent.emit(self, event)
        
        if event.isExit():
            self.clearCursors()
            self.sigDataHover.emit('')
            return
        
        x, y = event.pos()
        xdata, ydata = int(x), int(y)
        value = self._getHoverImageValue(xdata, ydata)
        if value is None:
            self.clearCursors()
            self.sigDataHover.emit('')
            return
        
        try:
            self.sigDataHover.emit(
                f'x={xdata}, y={ydata}, {value = :.4f}'
            )
        except Exception as e:
            self.sigDataHover.emit(
                f'x={xdata}, y={ydata}, {[val for val in value]}'
            )
        
        for p, cursor in enumerate(self._cursors):
            if p == self._idx:
                continue
            
            cursor.setData([x], [y])

class ImShow(QBaseWindow):
    def __init__(
            self, 
            parent=None, 
            link_scrollbars=True, 
            infer_rgb=True, 
            figure_title='',
            selectable_images=False,
            win_stay_on_top=True,
        ):
        super().__init__(parent=parent)
        self._linkedScrollbars = link_scrollbars
        self._infer_rgb = infer_rgb
        self._figure_title = figure_title
        self._selectable_images = selectable_images
        self.selected_idx = None

        self._autoLevels = True

        self.textItems = []
        self.group_to_idx_mapper = {'': 0}
        self._keepOnTopOfParents = win_stay_on_top
    
    def _getGraphicsScrollbar(self, idx, image, imageItem, maximum):
        proxy = QGraphicsProxyWidget(imageItem)
        scrollbar = ScrollBarWithNumericControl(
            orientation=Qt.Horizontal, add_max_proj_button=True
        )
        scrollbar.sigValueChanged.connect(self.OnScrollbarValueChanged)
        scrollbar.sigMaxProjToggled.connect(self.onMaxProjToggled)
        scrollbar.idx = idx
        scrollbar.image = image
        scrollbar.imageItem = imageItem
        scrollbar.setMaximum(maximum)
        proxy.setWidget(scrollbar)
        proxy.scrollbar = scrollbar
        return proxy
    
    def OnScrollbarValueChanged(self, value):
        scrollbar = self.sender()
        imageItem = scrollbar.imageItem
        img = self._get2Dimg(imageItem, scrollbar.image)
        imageItem.setImage(img) # , autoLevels=self._autoLevels)
        
        overlayLab = self._get2DlabOverlay(imageItem)
        if overlayLab is not None:
            imageItem.labImageItem.setImage(overlayLab, autoLevels=False)
            if hasattr(imageItem, 'labContoursImageItem'):
                contours_overlay = self._get2DlabContoursOverlay(imageItem)
                imageItem.labContoursImageItem.setImage(
                    contours_overlay, autoLevels=False
                )
    
        self.setPointsVisible(imageItem)

        self.updateIDs()

        if not self._linkedScrollbars:
            return
        if len(self.ImageItems) == 1:
            return
        
        self._linkedScrollbars = False
        try:
            idx = scrollbar.idx
            for otherImageItem in self.ImageItems:
                if otherImageItem.gridPos == imageItem.gridPos:
                    continue
                if otherImageItem.image.shape != imageItem.image.shape:
                    continue
                for otherScrollbar in otherImageItem.ScrollBars:
                    if otherScrollbar.idx != idx:
                        continue
                    otherScrollbar.setValue(scrollbar.value())
        except Exception as e:
            pass
        finally:
            self._linkedScrollbars = True
    
    def _get2Dimg(self, imageItem, image):
        for scrollbar in imageItem.ScrollBars:
            if scrollbar.maxProjCheckbox.isChecked():
                image = image.max(axis=0)
            else:
                image = image[scrollbar.value()]
        return image
    
    def _get2DlabOverlay(self, imageItem):
        try:
            lab = imageItem.lab
        except Exception as err:
            return 
        
        for scrollbar in imageItem.ScrollBars:
            if scrollbar.maxProjCheckbox.isChecked():
                lab = lab.max(axis=0)
            else:
                lab = lab[scrollbar.value()]
        
        return lab

    def _get2DlabContoursOverlay(self, imageItem):
        from . import regionprops
        
        overlay_lab = self._get2DlabOverlay(imageItem)
        H, W = imageItem.image.shape[:2]
        overlay = np.zeros((H, W, 4), dtype=np.uint8)
        color = (255, 0, 0, 255) # RED
        thickness = 1
        if overlay_lab is None:
            return None

        contours = []
        rp = regionprops.acdcRegionprops(overlay_lab,precache_centroids=False)
        for obj in rp:
            contours_obj = core.get_obj_contours(
                obj,
                all_external=True,
            )
            contours.extend(contours_obj)
        try:
            cv2.drawContours(overlay, contours, -1, color, thickness) 
        except:
            import pdb; pdb.set_trace()
        return overlay
        
    
    def isObjVisible(self, obj, imageItem):
        if len(obj.centroid) == 2:
            return True
        
        z_scrollbar = imageItem.ScrollBars[-1]
        if z_scrollbar.maxProjCheckbox.isChecked():
            return True
        
        z_slice = z_scrollbar.value()
        min_z, min_y, min_x, max_z, max_y, max_x = obj.bbox
        if z_slice >= min_z and z_slice < max_z:
            return True

        return False
    
    def onMaxProjToggled(self, checked, scrollbar):
        imageItem = scrollbar.imageItem
        img = self._get2Dimg(imageItem, scrollbar.image)
        imageItem.setImage(img) # , autoLevels=self._autoLevels)
        overlayLab = self._get2DlabOverlay(imageItem)
        if overlayLab is not None:
            imageItem.labImageItem.setImage(overlayLab, autoLevels=False)
            if hasattr(imageItem, 'labContoursImageItem'):
                contours_overlay = self._get2DlabContoursOverlay(imageItem)
                imageItem.labContoursImageItem.setImage(
                    contours_overlay, autoLevels=False
                )
        self.setPointsVisible(imageItem)
        if not self._linkedScrollbars:
            return
        if len(self.ImageItems) == 1:
            return
        
        self._linkedScrollbars = False
        try:
            idx = scrollbar.idx
            for otherImageItem in self.ImageItems:
                if otherImageItem.gridPos == imageItem.gridPos:
                    continue
                if otherImageItem.image.shape != imageItem.image.shape:
                    continue
                for otherScrollbar in otherImageItem.ScrollBars:
                    if otherScrollbar.idx != idx:
                        continue
                    otherScrollbar.maxProjCheckbox.setChecked(checked)
        except Exception as e:
            pass
        finally:
            self._linkedScrollbars = True
        
        self.updateIDs()

    def _drawPointsTimepoint(self, imageItem):
        t = imageItem.ScrollBars[0].value()
        if t == imageItem._last_t:
            return
        
        timepoint_coords_idx = np.nonzero(self.points_coords[:, 0] == t)
        timepoint_coords = self.points_coords[timepoint_coords_idx]

        for pointsItems in imageItem.pointsItems.values():
            for p, pointsItem in enumerate(pointsItems):
                z = pointsItem.z
                z_coords_idx = np.nonzero(timepoint_coords[:, 1] == z)
                z_coords = timepoint_coords[z_coords_idx]
                xx = z_coords[:, 3] + self._offset
                yy = z_coords[:, 2] + self._offset
                pointsItem.setData(xx, yy)

        imageItem._last_t = t

    def setPointsVisible(self, imageItem):
        if not hasattr(imageItem, 'pointsItems'):
            return
        
        if self._n_dim == 3:
            z_idx = 0
        else:
            z_idx = 1
            self._drawPointsTimepoint(imageItem)

        first_coord = imageItem.ScrollBars[z_idx].value()
        isMaxProj = imageItem.ScrollBars[z_idx].maxProjCheckbox.isChecked()
        for pointsItems in imageItem.pointsItems.values():
            for p, pointsItem in enumerate(pointsItems):
                pointsItem.setVisible((isMaxProj) or (p == first_coord))
    
    def setupStatusBar(self):
        self.statusbar = self.statusBar()
        self.wcLabel = QLabel(f"")
        self.statusbar.addPermanentWidget(self.wcLabel)
    
    def setupMainLayout(self):
        self._layout = QHBoxLayout()
        self._container = QWidget()
        self._container.setLayout(self._layout)
        self.setCentralWidget(self._container)
    
    def setupGraphicLayout(
            self, *images, hide_axes=True, max_ncols=4, color_scheme='light'
        ):
        self.graphicLayout = pg.GraphicsLayoutWidget()
        self._colorScheme = color_scheme

        # Set a light background
        if color_scheme == 'light':
            self.graphicLayout.setBackground((235, 235, 235))
        else:
            self.graphicLayout.setBackground((30, 30, 30))

        ncells = max_ncols * ceil(len(images)/max_ncols)

        nrows = ncells // max_ncols
        nrows = nrows if nrows > 0 else 1
        ncols = max_ncols if len(images) > max_ncols else len(images)
        
        if color_scheme == 'light':
            color = 'black'
        else:
            color = 'white'
            
        self.titleLabel = pg.LabelItem(
            justify='center', color=color, size='14pt'
        )
        self.titleLabel.setText(self._figure_title)
        self.graphicLayout.addItem(self.titleLabel, row=0, col=0, colspan=ncols)
        start_row = 1
        
        # Check if additional rows are needed for the scrollbars
        max_ndim = max([image.ndim for image in images])
        if max_ndim > 4:
            raise TypeError('One or more of the images have more than 4 dimensions.')
        if max_ndim == 4:
            rows_range = range(0, (nrows-1)*3+1, 3)
        elif max_ndim == 3:
            rows_range = range(0, (nrows-1)*2+1, 2)
        else:
            rows_range = range(nrows)
        
        self.PlotItems = []
        self.ImageItems = []
        self.ScrollBars = []
        i = 0
        for r in rows_range:
            row = r + start_row
            for col in range(ncols):
                try:
                    image = images[i]
                except IndexError:
                    break
                plotItem = ImShowPlotItem()
                if hide_axes:
                    plotItem.hideAxis('bottom')
                    plotItem.hideAxis('left')
                self.graphicLayout.addItem(plotItem, row=row, col=col)
                plotItem.loc = (row, col)
                self.PlotItems.append(plotItem)

                imageItem = _ImShowImageItem(i)
                plotItem.addImageItem(imageItem)
                imageItem.plot = plotItem
                imageItem.sigHoverEvent.connect(
                    self.onImageItemHoverEvent
                )
                imageItem.sigMousePressEvent.connect(
                    self.onImageItemMousePressEvent
                )
                self.ImageItems.append(imageItem)
                imageItem.gridPos = (row, col)
                imageItem.ScrollBars = []
                
                is_rgb = image.shape[-1] == 3 and self._infer_rgb
                is_rgba = image.shape[-1] == 4 and self._infer_rgb
                does_not_require_scrollbars = (
                    image.ndim == 2
                    or (image.ndim == 3 and (is_rgb or is_rgba))
                )
                if does_not_require_scrollbars:
                    i += 1
                    continue
                
                idx_image = 3 if (is_rgb or is_rgba) else 2
                for s in range(image.ndim-idx_image):
                    maximum = image.shape[s]-1
                    scrollbarProxy = self._getGraphicsScrollbar(
                        s, image, imageItem, maximum
                    )
                    self.graphicLayout.addItem(
                        scrollbarProxy, row=row+s+1, col=col
                    )
                    imageItem.ScrollBars.append(scrollbarProxy.scrollbar)

                i += 1
        
        self._layout.addWidget(self.graphicLayout)
    
    def onImageItemMousePressEvent(self, imageItem, event):
        if not self._selectable_images:
            return
        
        plotItem = imageItem.plot
        if not plotItem.isSelected():
            return
        
        self.selected_idx = self.PlotItems.index(plotItem)
        event.ignore()
        self.close()
    
    def onImageItemHoverEvent(self, imageItem, event):
        if not self._selectable_images:
            return
        
        modifiers = QGuiApplication.keyboardModifiers()
        isCtrl = modifiers == Qt.ControlModifier
        plotItem = imageItem.plot
        Y, X = imageItem.image.shape[:2]
        plotItem.setSelected(
            isCtrl and not event.isExit(), 
            xlim=(0, X), 
            ylim=(0, Y)
        )
    
    def movePlotItem(self, title):
        combobox = self.sender()
        plotItem = combobox.plotItem
        row, col = plotItem.loc
        
        otherPlotItemIdx = combobox.titles.index(title)
        otherPlotItem = self.PlotItems[otherPlotItemIdx]
        other_row, other_col = otherPlotItem.loc
        
        self.graphicLayout.removeItem(plotItem)
        self.graphicLayout.removeItem(otherPlotItem)
        self.graphicLayout.addItem(otherPlotItem, row=row, col=col)
        self.graphicLayout.addItem(plotItem, row=other_row, col=other_col)
        
        combobox.blockSignals(True)
        combobox.setCurrentText(combobox.default_text)
        combobox.blockSignals(False)
        
        plotItemIdx = combobox.titles.index(combobox.default_text)
        
        otherPlotItem.loc = (row, col)
        plotItem.loc = (other_row, other_col)
    
    def setupTitles(self, *titles):        
        for plotItem, title in zip(self.PlotItems, titles):
            combobox = ComboBox()
            combobox.default_text = title
            combobox.titles = list(titles)
            combobox.addItems(titles)
            combobox.setMaximumWidth(combobox.sizeHint().width())
            combobox.setCurrentText(title)
            comboboxGraphicsItem = QGraphicsProxyWidget()
            comboboxGraphicsItem.setWidget(combobox)
            combobox.plotItem = plotItem
            plotItem.setSelectableTitle(comboboxGraphicsItem)
            combobox.currentTextChanged.connect(self.movePlotItem)
        
        # color = 'k' if self._colorScheme == 'light' else 'w'
        # for plotItem, title in zip(self.PlotItems, titles):
        #     plotItem.setSelectableTitle(title, color=color)
    
    def updateStatusBarLabel(self, text):
        self.wcLabel.setText(text)
    
    def autoRange(self):
        for plot in self.PlotItems:
            plot.autoRange()
    
    def showImages(
            self, *images, 
            labels_overlays: np.ndarray | List[np.ndarray]=None,
            luts=None, 
            labels_overlays_luts=None,
            autoLevels=True, 
            autoLevelsOnScroll=False,
            show_contours=False,
            show_IDs=False,
        ):
        from .plot import matplotlib_cmap_to_lut
        
        images = [np.squeeze(img) for img in images]
        self.luts = luts
        self._autoLevels = autoLevels
        self._autoLevelsOnScroll = autoLevelsOnScroll
        for image in images:
            if image.ndim > 5 or image.ndim < 2:
                raise TypeError(
                    f'Input image has {image.ndim} dimensions. '
                    'Only 2-D, 3-D, and 4-D images are supported'
                )
        
        if isinstance(labels_overlays, np.ndarray):
            labels_overlays = [labels_overlays]
        
        if isinstance(labels_overlays_luts, np.ndarray):
            labels_overlays_luts = [labels_overlays_luts]
        
        if (
                labels_overlays_luts is not None 
                and labels_overlays is not None
                and (len(labels_overlays_luts) != len(labels_overlays))
            ):
            raise TypeError(
                f'Number of lables_overlays_luts is {len(labels_overlays_luts)}, '
                f'while number of labels_overaly is {len(labels_overlays)}. '
                'Pass `None` if you want to use default lut for the labels_overlays.'
            )
        
        if labels_overlays is not None and (len(labels_overlays) != len(images)):
            raise TypeError(
                f'Number of images is {len(images)}, '
                f'while number of labels_overaly is {len(labels_overlays)}. '
                'Pass `None` if you do not need overlaid labeles.'
            )

        annotate_labels_idxs = []
        
        for i, (image, imageItem) in enumerate(zip(images, self.ImageItems)):
            if luts is not None:
                _autoLevels = autoLevels
                lut = luts[i]
                if not autoLevels and lut is not None:
                    imageItem.setLevels([0, len(lut)])
                else:
                    _autoLevels = True
                if lut is None:
                    lut = matplotlib_cmap_to_lut('viridis')
                imageItem.setLookupTable(lut)
            else:
                _autoLevels = True
            
            is_rgb = image.shape[-1] == 3 and self._infer_rgb
            is_rgba = image.shape[-1] == 4 and self._infer_rgb
            does_not_require_scrollbars = (
                image.ndim == 2
                or (image.ndim == 3 and (is_rgb or is_rgba))
            )
            
            if does_not_require_scrollbars:
                imageItem.setAutoLevels(_autoLevels)
                imageItem.setImage(image)
            else:
                if not self._autoLevelsOnScroll and not _autoLevels:
                    imageItem.setAutoLevels(False)
                    imageItem.setLevels([image.min(), image.max()])
                for scrollbar in imageItem.ScrollBars:
                    scrollbar.setValue(int(scrollbar.maximum()/2))
            
            imageItem.sigDataHover.connect(self.updateStatusBarLabel)
            
            if labels_overlays is None:
                continue
            
            lab_overlay = labels_overlays[i]            
            if lab_overlay is None:
                continue
            
            if lab_overlay.shape != image.shape:
                raise TypeError(
                    f'`lab_overlay` at index {i} has shape '
                    f'{lab_overlay.shape} which is different '
                    f'from image shape {image.shape}. '
                    'The image and the `lab_overlay` must '
                    'have the same shape.'
                )
            
            plot = imageItem.plot
            labImageItem = pg.ImageItem()
            labImageItem.setOpacity(0.4)
            plot.addImageItem(labImageItem)
            
            if labels_overlays_luts is not None:
                labels_overlays_lut = labels_overlays_luts[i]
            else:
                labels_overlays_lut = self._getDefaultLabelsOverlayLut(
                    lab_overlay
                )
            
            labImageItem.setLookupTable(labels_overlays_lut)
            labImageItem.setLevels([0, len(labels_overlays_lut)])
            
            imageItem.lab = lab_overlay
            imageItem.labImageItem = labImageItem
            imageItem.labels_overlays_lut = labels_overlays_lut
            
            overlayLab = self._get2DlabOverlay(imageItem)
            labImageItem.setImage(overlayLab, autoLevels=False)

            if show_contours:
                labContoursImageItem = pg.ImageItem()
                labContoursImageItem.setOpacity(1.0)
                plot.addImageItem(labContoursImageItem)
                imageItem.labContoursImageItem = labContoursImageItem
                contours_overlay = self._get2DlabContoursOverlay(imageItem)
                labContoursImageItem.setImage(contours_overlay, autoLevels=False)

            annotate_labels_idxs.append(i)

        if show_IDs and annotate_labels_idxs:
            self.annotateObjectIDs(
                annotate_labels_idxs=annotate_labels_idxs,
                init=True,
            )

        # Share axis between images with same X, Y shape
        all_shapes = [image.shape[-2:] for image in images]
        unique_shapes = set(all_shapes)
        shame_shape_plots = []
        for unique_shape in unique_shapes:
            plots = [
                self.PlotItems[i] for i, shape in enumerate(all_shapes) 
                if shape==unique_shape
            ]
            shame_shape_plots.append(plots)
        
        for plots in shame_shape_plots:
            for plot in plots:
                plot.vb.setYLink(plots[0].vb)
                plot.vb.setXLink(plots[0].vb)
    
    def _getDefaultLabelsOverlayLut(self, lab_overlay):
        IDs = [obj.label for obj in skimage.measure.regionprops(lab_overlay)]
        if not IDs:
            return np.zeros((1, 4), dtype=np.uint8)
        n_objs = len(IDs)
        max_id = max(IDs)
        lut = np.zeros((max_id + 1, 4), dtype=np.uint8)
        rgbas = colors.plt_colormap_to_pg_lut('tab20', ncolors=n_objs)
        np.random.shuffle(rgbas)
        for i, label_id in enumerate(IDs):
            lut[label_id] = rgbas[i]
        return lut
    
    def _createPointsScatterItem(self, xx, yy, group, colors=None, data=None):
        if colors is None:
            cmap = matplotlib.colormaps['jet_r']
            idx = self.group_to_idx_mapper[group]
            r, g, b = [round(c*255) for c in cmap(idx)][:3]
            brush = pg.mkBrush(color=(r,g,b,100))
            pen = pg.mkPen(width=2, color=(r,g,b))
            hoverBrush = pg.mkBrush((r,g,b,200))
        else:
            brush = []
            pen = []
            hoverBrush = None
            for color in colors:
                rgb = matplotlib.colors.to_rgb(color)
                rgb = [round(c*255) for c in rgb]
                _brush = pg.mkBrush(color=(*rgb,100))
                _pen = pg.mkPen(width=2, color=rgb)
                brush.append(_brush)
                pen.append(_pen)
            
        item = pg.ScatterPlotItem(
            xx, yy, symbol='o', pxMode=False, size=3,
            brush=brush, pen=pen,
            hoverable=True, hoverBrush=hoverBrush, 
            data=data
        ) 
        return item

    def drawPointsFromDf(
            self, 
            points_df: pd.DataFrame | List[pd.DataFrame], 
            points_groups=None,
            points_coords_df_time_colname='',
            points_coords_df_zslice_colname='z'
        ):
        if not isinstance(points_df, (list, tuple)):
            points_df = [points_df]*len(self.PlotItems)
        
        for p, df in enumerate(points_df):
            if isinstance(points_groups, str):
                points_groups = [points_groups]
                
            if points_groups is None:
                grouped = [('', df)]
                groups = ['']
            else:
                grouped = df.groupby(points_groups)
                groups = grouped.groups.keys()
            
            idxs_space = np.linspace(0, 1, len(groups))
            self.group_to_idx_mapper = dict(zip(groups, idxs_space))

            for group, df in grouped:
                yy = df['y'].values
                xx = df['x'].values
                points_coords = np.column_stack((yy, xx))
                if points_coords_df_zslice_colname in df.columns:
                    zz = df['z'].values
                    points_coords = np.column_stack((zz, points_coords))
                if len(group) == 1:
                    group = group[0]
                
                colors = None
                if 'color' in df.columns:
                    colors = df['color'].values
                
                data = None
                if 'data' in df.columns:
                    data = df['data'].values
                
                if points_coords_df_time_colname:
                    tt = df[points_coords_df_time_colname].values
                    points_coords = np.column_stack((tt, points_coords))

                self.drawPoints(
                    points_coords, 
                    colors=colors, 
                    group=group, 
                    idx=p,
                    data=data
                )
    
    def drawPoints(
            self, 
            points_coords: np.ndarray, 
            group='', 
            idx=None,
            colors=None, 
            data=None,
        ):  
        offset = 0.5 if np.issubdtype(points_coords.dtype, np.integer) else 0
        n_dim = points_coords.shape[1]
        self._n_dim = n_dim
        self._offset = offset

        if idx is not None:
            PlotItems = [self.PlotItems[idx]]
            ImageItems = [self.ImageItems[idx]]
        else:
            PlotItems = self.PlotItems
            ImageItems = self.ImageItems
        
        if n_dim == 2:
            if data is None:
                data = group
                
            zz = [0]*len(points_coords)
            self.points_coords = np.column_stack((zz, points_coords))
            for p, plotItem in enumerate(PlotItems):
                imageItem = ImageItems[p]
                xx = points_coords[:, 1] + offset
                yy = points_coords[:, 0] + offset  
                pointsItem = self._createPointsScatterItem(
                    xx, yy, group, data=data, colors=colors
                )
                pointsItem.z = 0
                plotItem.addItem(pointsItem)
                imageItem.pointsItems = {group: [pointsItem]}
        elif n_dim == 3:
            self.points_coords = points_coords
            for p, plotItem in enumerate(PlotItems):
                imageItem = ImageItems[p]
                imageItem.pointsItems = defaultdict(list)
                scrollbar = imageItem.ScrollBars[0]
                for first_coord in range(scrollbar.maximum()+1):
                    coords_idx = np.nonzero(points_coords[:,0] == first_coord)
                    coords = points_coords[coords_idx]
                    if colors is None:
                         _colors = None
                    else:
                        _colors = np.asarray(colors)[coords_idx]
                        if len(_colors) == 0:
                            _colors = None
                    
                    _data = group
                    if data is not None:
                        _data = data[coords_idx]
                        if len(_data) == 0:
                            _data = group
                            
                    xx = coords[:, 2] + offset
                    yy = coords[:, 1] + offset
                    pointsItem = self._createPointsScatterItem(
                        xx, yy, group, data=_data, colors=_colors
                    )
                    pointsItem.z = first_coord
                    plotItem.addItem(pointsItem)
                    pointsItem.setVisible(False)
                    imageItem.pointsItems[group].append(pointsItem)
                self.setPointsVisible(imageItem)
        elif n_dim == 4:
            self.points_coords = points_coords
            for p, plotItem in enumerate(PlotItems):
                imageItem = ImageItems[p]
                imageItem.pointsItems = defaultdict(list)
                z_scrollbar = imageItem.ScrollBars[1]
                imageItem._last_t = 0
                for first_coord in range(z_scrollbar.maximum()+1):
                    coords_idx = np.nonzero(points_coords[:, 1] == first_coord)
                    coords = points_coords[coords_idx]
                    if colors is None:
                         _colors = None
                    else:
                        _colors = np.asarray(colors)[coords_idx]
                        if len(_colors) == 0:
                            _colors = None
                    
                    _data = group
                    if data is not None:
                        _data = data[coords_idx]
                        if len(_data) == 0:
                            _data = group
                    
                    timepoint_coords = coords[coords[:, 0] == imageItem._last_t]
                    xx = coords[:, 3] + offset
                    yy = coords[:, 2] + offset
                    pointsItem = self._createPointsScatterItem(
                        xx, yy, group, data=_data, colors=_colors
                    )
                    pointsItem.z = first_coord
                    plotItem.addItem(pointsItem)
                    pointsItem.setVisible(False)
                    imageItem.pointsItems[group].append(pointsItem)
            
                self.setPointsVisible(imageItem)
    
    def setupDuplicatedCursors(self):
        self.cursors = []
        for p, plotItem in enumerate(self.PlotItems):
            cursor = pg.ScatterPlotItem(
                symbol='+', pxMode=True, pen=pg.mkPen('k', width=1),
                brush=pg.mkBrush('w'), size=16, tip=None
            )
            self.cursors.append(cursor)
            plotItem.addItem(cursor)
        
        for imageItem in self.ImageItems:
            imageItem.setOtherImagesCursors(self.cursors)
    
    def setPointsData(self, points_data):
        if self._n_dim == 4:
            time = self.points_coords[:, 0]
            z_idx = 1
        else:
            time = [0]*len(self.points_coords)
            z_idx = 0

        points_df = pd.DataFrame({
            't': time,
            'z': self.points_coords[:, z_idx],
            'y': self.points_coords[:, z_idx+1],
            'x': self.points_coords[:, z_idx+2]
        })
        if isinstance(points_data, pd.Series):
            points_df[points_data.name] = points_data.values
        elif isinstance(points_data, pd.DataFrame):
            points_df = points_df.join(points_data)
        elif isinstance(points_data, np.ndarray):
            if points_data.ndim == 1:
                points_data = points_data[np.newaxis]
            else:
                points_data = points_data.T
            for i, values in enumerate(points_data):
                points_df[f'col_{i}'] = values

        self.points_df = points_df.set_index(['t', 'z', 'y', 'x']).sort_index()
        
        for p, plotItem in enumerate(self.PlotItems):
            imageItem = self.ImageItems[p]
            for pointsItems in imageItem.pointsItems.values():
                for pointsItem in pointsItems:
                    pointsItem.sigClicked.connect(
                        partial(self.pointsClicked, imageItem)
                    )
        
    def pointsClicked(self, item, points, event, imageItem):
        if self._n_dim == 4:
            t = imageItem.ScrollBars[0].value()
        else:
            t = 0

        point = points[0]
        x, y = point.pos()
        coords = (t, item.z, int(y), int(x))
        point_data = self.points_df.loc[[coords]]
        now = datetime.datetime.now().strftime('%H:%M:%S')
        print('*'*60)
        print(f'Point clicked at {now}. Data:')
        print('-'*60)
        print(point_data)
        print('')
        print('*'*60)

    def annotateObjectIDs(self, annotate_labels_idxs=None, init=False):
        if init:
            self.annotate_labels_idxs = annotate_labels_idxs
            self.textItems = [{} for _ in self.PlotItems] 
        if self.annotate_labels_idxs is None:
            return
        for i, plotItem in enumerate(self.PlotItems):
            if i not in self.annotate_labels_idxs:
                continue
            plotTextItems = self.textItems[i]
            imageItem = self.ImageItems[i]
            try:
                if init:
                    # 3D labels (if 3D)
                    lab = imageItem.lab
                else:
                    lab = imageItem.labImageItem.image
            except Exception as err:
                lab = imageItem.image
            
            rp = skimage.measure.regionprops(lab)
            for obj in rp:
                textItem = plotTextItems.get(obj.label)
                yc, xc = obj.centroid[-2:]
                if textItem is None:
                    textItem = pg.TextItem(
                        text='', anchor=(0.5,0.5), color='r'
                    )
                    plotItem.addItem(textItem)
                    plotTextItems[obj.label] = textItem

                if self.isObjVisible(obj, imageItem):
                    text = str(obj.label)
                else:
                    text = ''
                
                textItem.setText(text)
                textItem.setPos(xc, yc)
            
            # plotItem.enableAutoRange()

    def clearLabels(self):
        for textItems in self.textItems:
            for textItem in textItems.values():
                textItem.setText('') 

    def updateIDs(self):
        self.clearLabels()
        try:
            self.annotateObjectIDs(
                annotate_labels_idxs=self.annotate_labels_idxs
            )
        except Exception as err:
            pass

    def show(self, block=False, screenToWindowRatio=None):
        super().show(block=block)
        if screenToWindowRatio is None:
            return
        screenGeometry = self.screen().geometry()
        screenWidth = screenGeometry.width()
        screenHeight = screenGeometry.height()
        finalWidth = int(screenToWindowRatio*screenWidth)
        finalHeight = int(screenToWindowRatio*screenHeight)
        screenTop = screenGeometry.top()
        screenLeft = screenGeometry.left()
        xc, yc = screenLeft + screenWidth/2, screenTop + screenHeight/2
        winLeft = int(xc - finalWidth/2)
        winTop = int(yc - finalHeight/2)
        self.setGeometry(winLeft, winTop, finalWidth, finalHeight)
        
    def run(self, block=False, showMaximised=False, screenToWindowRatio=None):
        if showMaximised:
            self.showMaximized()
        else:
            self.show(screenToWindowRatio=screenToWindowRatio)
        QTimer.singleShot(100, self.autoRange)
        
        if block:
            self.exec_()
    
    def resizeEvent(self, event) -> None:
        self.PlotItems[0].autoRange()       
        return super().resizeEvent(event)

class FeatureSelectorButton(QPushButton):
    def __init__(self, text, parent=None, alignment=''):
        super().__init__(text, parent=parent)
        self._isFeatureSet = False
        self._alignment = alignment
        self.setCursor(Qt.PointingHandCursor)
    
    def setFeatureText(self, text):
        self.setText(text)
        self.setFlat(True)
        self._isFeatureSet = True
        if self._alignment:
            self.setStyleSheet(f'text-align:{self._alignment};')
    
    def enterEvent(self, event) -> None:
        if self._isFeatureSet:
            self.setFlat(False)
        return super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        if self._isFeatureSet:
            self.setFlat(True)
        self.update()
        return super().leaveEvent(event)

    def setSizeLongestText(self, longestText):
        currentText = self.text()
        self.setText(longestText)
        w, h = self.sizeHint().width(), self.sizeHint().height()
        self.setMinimumWidth(w+10)
        # self.setMinimumHeight(h+5)
        self.setText(currentText)

class CheckableSpinBoxWidgets:
    def __init__(self, isFloat=True):
        if isFloat:
            self.spinbox = FloatLineEdit()
        else:
            self.spinbox = SpinBox()
        self.checkbox = QCheckBox('Activate')
        self.spinbox.setEnabled(False)
        self.checkbox.toggled.connect(self.spinbox.setEnabled)
    
    def value(self):
        if not self.checkbox.isChecked():
            return
        return self.spinbox.value()

class Label(QLabel):
    def __init__(self, parent=None, force_html=False):
        super().__init__(parent)
        self._force_html = force_html
        self._is_disabled = False
        self._original_stylesheet = self.styleSheet()
        
    def setText(self, text):
        if self._force_html:
            text = html_utils.paragraph(text)
        super().setText(text)
    
    def setStyleSheet(self):
        if self._is_disabled:
            return
        
        self._original_stylesheet = self.styleSheet()
    
    def setDisabled(self, disabled: bool):
        self._is_disabled = disabled
        if disabled:
            self.z_label.setStyleSheet('color: gray')
        else:
            self.z_label.setStyleSheet(self._original_stylesheet)
        
    def isDisabled(self):
        return self._is_disabled
        
        
class LabelItem(pg.LabelItem):    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
    
    def bbox(self):
        xl, yl = self.pos().x(), self.pos().y()
        wl, hl = self.itemRect().width(), self.itemRect().height()
        return yl, xl, yl+hl, xl+wl
    
    def setBold(self, bold=True):
        self.origPos = self.pos()
        self.setText(self.text, bold=bold)
        self.setPos(self.origPos)

class ScaleBar(QGraphicsObject): 
    sigEditProperties = Signal(object)
    sigRemove = Signal(object)
    
    def __init__(self, imageShape, viewRange, parent=None):
        super().__init__(parent)
        self.SizeY, self.SizeX = imageShape
        self.updateViewRange(viewRange)
        self.plotItem = PlotCurveItem()
        self.labelItem = LabelItem()
        self._x_pad = 5
        self._y_pad = 3
        self._highlighted = False
        self._parent = parent
        self.clicked = False
        self.createContextMenu()
    
    def updateViewRange(self, viewRange):
        xRange, yRange = viewRange
        x0, x1 = xRange
        y0, y1 = yRange
        if x0 < 0:
            x0 = 0
        
        if x1 > self.SizeX:
            x1 = self.SizeX
        
        if y0 < 0:
            y0 = 0
        
        if y1 > self.SizeY:
            y1 = self.SizeY
        
        self.xmax = x1
        self.xmin = x0
        
        self.ymax = y1
        self.ymin = y0
    
    def createContextMenu(self):
        self.contextMenu = QMenu()
        action = QAction('Edit properties...', self.contextMenu)
        action.triggered.connect(self.emitEditProperties)
        self.contextMenu.addAction(action)
        self.contextMenu.addSeparator()
        action = QAction('Remove', self.contextMenu)
        action.triggered.connect(self.emitRemove)
        self.contextMenu.addAction(action)
    
    def emitEditProperties(self):
        self.setHighlighted(False)
        self.sigEditProperties.emit(self.properties())
    
    def emitRemove(self):
        self.sigRemove.emit(self)
    
    def isHighlighted(self):
        return self._highlighted
    
    def setHighlighted(self, highlighted):
        if self._highlighted and highlighted:
            return
        
        if not self._highlighted and not highlighted:
            return
        
        pen = self.highlightPen if highlighted else self.pen
        self.labelItem.setBold(bold=highlighted)
        self.plotItem.setPen(pen)
        
        self._highlighted = highlighted
    
    def showContextMenu(self, x, y):
        self.contextMenu.popup(QPoint(int(x), int(y)))
    
    def properties(self):
        properties = {
            'thickness': self._thickness,
            'length_pixel': self._length,
            'length_unit': self._length_unit,
            'is_text_visible': self._is_text_visible,
            'color': self._color,
            'loc': self._loc,
            'font_size': float(self._font_size[:-2]),
            'unit': self._unit,
            'num_decimals': self._num_decimals,
            'move_with_zoom': self._move_with_zoom,
        }
        return properties
    
    def move(self, xm, ym):
        self._loc = 'Custom'
        
        Dy = ym - self.yc
        Dx = xm - self.xc
        
        x0 = self.x0c + Dx
        x1 = x0 + self._length
        y0 = y1 = self.y0c + Dy
        self.plotItem.setData([x0, x1], [y0, y1])
        self.setTextPos()
    
    def paint(self, painter, option, widget):
        pass
    
    def boundingRect(self):
        ymin, xmin, ymax, xmax = self.bbox()
        return QRectF(xmin, ymin, xmax-xmin, ymax-ymin)
    
    def setLocationProperty(self, loc: str):
        self._loc = loc 
    
    def setMoveWithZoomProperty(self, move_with_zoom):
        self._move_with_zoom = move_with_zoom
    
    def setProperties(
            self, 
            length_pixel, 
            length_unit,
            thickness=3, 
            color='w',
            is_text_visible=True, 
            loc='top-left',
            font_size=12,
            unit='',
            num_decimals=0,
            move_with_zoom=False
        ):
        self._loc = loc
        self._color = color
        self._length = length_pixel
        self._length_unit = length_unit
        self._is_text_visible = is_text_visible
        self._font_size = f'{font_size}px'
        self._unit = unit
        self._num_decimals = num_decimals
        self._move_with_zoom = move_with_zoom
        self._thickness = thickness
        self.pen = pg.mkPen(width=thickness, color=color, cosmetic=False)
        self.highlightPen = pg.mkPen(
            width=thickness+2, color=color, cosmetic=False
        )
        self.pen.setCapStyle(Qt.PenCapStyle.FlatCap)
        self.highlightPen.setCapStyle(Qt.PenCapStyle.FlatCap)
        self.plotItem.setPen(self.pen)
    
    def updatePhysicalLength(self, PhysicalSizeX):
        length_unit = self._length_unit
        unit = self._unit
        length_um = _core.convert_length(length_unit, unit, 'μm')
        length_pixel = length_um/PhysicalSizeX
        self._length = length_pixel
        self.update()
    
    def addToAxis(self, ax):
        # The bar is positioned relative to the view range: it must not
        # extend the bounds used by auto range
        ax.addItem(self.plotItem, ignoreBounds=True)
        ax.addItem(self.labelItem, ignoreBounds=True)

    def setText(self):
        if self._is_text_visible:
            number = round(self._length_unit, self._num_decimals)
            if self._num_decimals == 0:
                number = int(number)
            text = f'{number} {self._unit}'
        else:
            text = ''
        self.labelItem.setText(
            text, color=self._color, size=self._font_size
        )
    
    def setTextPos(self):
        xx, yy = self.plotItem.getData()
        x0 = xx[0]
        y0 = yy[0]
        xc = x0 + self._length/2
        wl = self.labelItem.itemRect().width()
        hl = self.labelItem.itemRect().height()
        xl = xc-wl/2
        yt = y0-hl    
        self.labelItem.setPos(xl, yt)
    
    def updatePosViewRangeChanged(self, viewRange):
        if self._loc == 'custom':
            xx, yy = self.plotItem.getData()
            x0p = xx[0]
            y0p = yy[0]
            xcp = x0p + self._length/2
            hl = self.labelItem.itemRect().height()
            ycp = y0p - hl/2  
            x0 = self.xmin
            y0 = self.ymin
            x_range = self.xmax - x0
            y_range = self.ymax - y0
            Dx_perc = (xcp - x0)/x_range
            Dy_perc = (ycp - y0)/y_range   
            
            self.updateViewRange(viewRange)
            
            X0 = self.xmin
            Y0 = self.ymin
            
            X_range = self.xmax - X0
            Y_range = self.ymax - Y0
            
            Xcp = X0 + (Dx_perc*X_range)
            Ycp = Y0 + (Dy_perc*Y_range)
            X0p = Xcp - (self._length/2)
            Y0p = Ycp + (hl/2)
            
            X1p = X0p + self._length
            Y1p = Y0p
            
            self.plotItem.setData([X0p, X1p], [Y0p, Y1p])
        else:
            self.updateViewRange(viewRange)
            self.update()
    
    def getStartXCoordFromLoc(self, loc):
        if loc == 'custom':
            xx, yy = self.plotItem.getData()
            x0 = xx[0]
            return x0
        
        self.setText()
        wl = self.labelItem.itemRect().width()
        if loc.find('left') != -1:
            x0 = self._x_pad + self.xmin
            xc = x0 + self._length/2
            xl = xc-wl/2
            if xl < x0:
                # Text is larger than line --> move line to the right
                x0 = self._x_pad + abs(xl-self._x_pad)
        else:
            x0 = self.xmax - self._length - self._x_pad
            xc = x0 + self._length/2
            x1 = x0 + self._length      
            xr = xc+wl/2
            if xr > x1:
                # Text is larger than line --> move line to the left
                delta_overshoot = xr - x1
                x0 = x0 - delta_overshoot
        return x0  
    
    def getStartYCoordFromLoc(self, loc):
        if loc == 'custom':
            xx, yy = self.plotItem.getData()
            y0 = yy[0]
            return y0
        
        self.setText()
        textHeight = self.labelItem.itemRect().height()
        if loc.find('top') != -1:
            return textHeight + self._y_pad + self.ymin
        else:
            return self.ymax - self._y_pad - self._thickness
    
    def update(self):
        x0 = self.getStartXCoordFromLoc(self._loc) # + self._thickness/2
        y0 = self.getStartYCoordFromLoc(self._loc)
        
        x1 = x0 + self._length # - self._thickness/2
        self.plotItem.setData([x0, x1], [y0, y0])
        
        self.setText()
        self.setTextPos()
    
    def draw(self, length_pixel, length_unit, **kwargs):
        self.setProperties(length_pixel, length_unit, **kwargs)
        self.update()
        
    def bbox(self):
        y_line_min, x_line_min, y_line_max, x_line_max = self.plotItem.bbox()
        y_lab_min, x_lab_min, y_lab_max, x_lab_max = self.labelItem.bbox()
        ymin = min(y_line_min, y_lab_min)
        xmin = min(x_line_min, x_lab_min)
        ymax = max(y_line_max, y_lab_max)
        xmax = max(x_line_max, x_lab_max)
        return ymin, xmin, ymax, xmax
    
    def mousePressed(self, x, y):
        self.clicked = True
        self.xc, self.yc = x, y
        xx, yy = self.plotItem.getData()
        self.x0c = xx[0]
        self.y0c = yy[0]
    
    def removeFromAxis(self, ax):
        ax.removeItem(self.labelItem)
        ax.removeItem(self.plotItem)

class ComboBox(QComboBox):
    sigTextChanged = Signal(str)
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._previousText = None
        self._valueChanged = False
        self.currentTextChanged.connect(self.emitTextChanged)
        self.installEventFilter(self)
    
    def eventFilter(self, object, event) -> bool:
        if object == self and event.type() == QtScoped.QEventTypeAttribute('Wheel'):
            # Forward event to parent so QScrollArea can scroll
            QApplication.sendEvent(self.parent(), event)
            return True  # Consume for the combo itself
        
        return super().eventFilter(object, event)
    
    def text(self):
        return self.currentText()
    
    def emitTextChanged(self, text):
        self._valueChanged = True
        self.sigTextChanged.emit(text)
    
    def mousePressEvent(self, event):
        self._previousText = self.currentText()
        super().mousePressEvent(event)
    
    def previousText(self):
        return self._previousText

    def addItems(self, items):
        super().addItems(items)
        self._previousText = items[0]
    
    def itemsText(self):
        return [self.itemText(i) for i in range(self.count())]
    
    def setCurrentIndex(self, idx):
        itemsText = self.itemsText()
        currentText = itemsText[idx]
        self._valueChanged = currentText != self._previousText
        self._previousText = self.currentText()
        super().setCurrentIndex(idx)
    
    def setCurrentText(self, text):
        currentText = text
        self._valueChanged = currentText != self._previousText
        self._previousText = self.currentText()
        super().setCurrentText(text)

class SetMeasurementsGroupBox(QGroupBox):
    def __init__(
            self, title, itemsText, checkable=True, itemsInfo=None, 
            lastSelection=None, itemsInfoUrls=None, parent=None
        ):
        super().__init__(parent)
        
        if itemsInfo is None:
            itemsInfo = {}
        
        if itemsInfo is None:
            itemsInfoUrls = {}
        
        highlightRgba = _palettes._highlight_rgba()
        r, g, b, a = highlightRgba
        self._highlightStylesheetColor = f'rgb({r}, {g}, {b})'
        
        self.setTitle(title)
        self.setCheckable(checkable)
        
        mainLayout = QVBoxLayout()
        
        scrollArea = QScrollArea()
        scrollArea.setWidgetResizable(True)
        scrollAreaLayout = QVBoxLayout()
        scrollAreaWidget = QWidget()
        self.scrollAreaWidget = scrollAreaWidget
        self.scrollAreaLayout = scrollAreaLayout
        
        self.checkboxes = {}
        for text in itemsText:
            rowLayout = QHBoxLayout()
            infoText = itemsInfo.get(text)
            infoUrl = itemsInfoUrls.get(text)
            if infoText is not None or infoUrl is not None:
                infoButton = infoPushButton()
                infoButton.setCursor(Qt.WhatsThisCursor)
                rowLayout.addWidget(infoButton)
            
            if infoText is not None:
                infoButton.itemText = text
                infoButton.infoText = infoText
                infoButton.clicked.connect(self.showInfo)
            
            if infoUrl is not None:
                infoButton.itemText = text
                infoButton.infoUrl = infoUrl
                infoButton.clicked.connect(self.openInfoUrl)
                
            checkbox = QCheckBox(text)
            checkbox.setParent(self.scrollAreaWidget)
            checkbox.setChecked(True)
            rowLayout.addWidget(checkbox)
            rowLayout.addStretch(1) 
            
            self.checkboxes[text] = checkbox
            
            scrollAreaLayout.addLayout(rowLayout)

        scrollAreaLayout.addStretch(1)
        
        scrollAreaWidget.setLayout(scrollAreaLayout)
        scrollArea.setWidget(scrollAreaWidget)
        self.scrollArea = scrollArea
        
        buttonsLayout = QHBoxLayout()
        self.selectAllButton = selectAllPushButton()
        self.selectAllButton.sigClicked.connect(self.setCheckedAll)
        
        buttonsLayout.addStretch(1)
        buttonsLayout.addWidget(self.selectAllButton)
        self.buttonsLayout = buttonsLayout
        
        if lastSelection is not None:
            self.lastSelection = lastSelection
            self.loadLastSelButton = reloadPushButton(
                '  Load last selection...  '
            )
            self.loadLastSelButton.clicked.connect(self.loadLastSelection)
            buttonsLayout.addWidget(self.loadLastSelButton)
        
        mainLayout.addWidget(scrollArea)
        mainLayout.addSpacing(10)
        mainLayout.addLayout(buttonsLayout)
        
        self.setLayout(mainLayout)
    
    def openInfoUrl(self):
        url = self.sender().infoUrl
        QDesktopServices.openUrl(QUrl(url))
        # import webbrowser
        # url = self.sender().infoUrl
        # webbrowser.open(url)
    
    def getWidthNoScrollBarNeeded(self):
        width = (
            self.scrollArea.verticalScrollBar().sizeHint().width()
            # self.scrollAreaLayout.contentsRect().width()
            + self.scrollAreaWidget.sizeHint().width() 
            + 30
        )
        buttonsWidth = 0
        for i in range(self.buttonsLayout.count()):
            widget = self.buttonsLayout.itemAt(i).widget()
            if not isinstance(widget, QPushButton):
                continue
            buttonsWidth += widget.sizeHint().width() + 16
        largerWidth = max(width, buttonsWidth)
        return largerWidth
    
    def resizeWidthNoScrollBarNeeded(self):
        width = self.getWidthNoScrollBarNeeded()
        self.setMinimumWidth(width)
        # self.setFixedWidth(width)
    
    def loadLastSelection(self):
        for text, checkbox in self.checkboxes.items():
            checked = self.lastSelection.get(text, False)
            checkbox.setChecked(checked)
            
    def showInfo(self):
        infoText = self.sender().infoText
        itemText = self.sender().itemText
        
        title = f'{itemText} description'
        msg = myMessageBox()
        msg.setWidth(int(self.screen().size().width()/2))
        msg.information(self, title, infoText)
    
    def setCheckedAll(self, button, checked):
        for checkbox in self.checkboxes.values():
            checkbox.setChecked(checked)

    def highlightCheckboxesFromSearchText(self, text):
        for checkbox in self.checkboxes.values():
            highlighted = _matchesSearchText(text, checkbox.text())
            self.setCheckboxHighlighted(highlighted, checkbox)
    
    def setCheckboxHighlighted(self, highlighted, checkbox):
        if highlighted:
            checkbox.setStyleSheet(
                f'background: {self._highlightStylesheetColor}; color: black'
            )
            self.scrollArea.ensureWidgetVisible(checkbox)
        else:
            checkbox.setStyleSheet('')
    
class SearchLineEdit(QLineEdit):
    def __init__(self, text='Search...', parent=None):
        super().__init__(parent)
        
        self._text = text
        self.initSearch()
        self.setFocusPolicy(Qt.ClickFocus)
        
    def focusInEvent(self, event) -> None:
        super().focusInEvent(event)
        if super().text() == self._text:
            self.setText('')
        self.setStyleSheet('')
    
    def focusOutEvent(self, event) -> None:
        super().focusOutEvent(event)
        if not super().text():
            self.initSearch()
    
    def initSearch(self):
        self.setText(self._text)
        self.setStyleSheet('color: rgb(150, 150, 150)')
        self.clearFocus()
    
    def text(self):
        if super().text() == self._text:
            return ''
        return super().text()

class ToolButtonTextIcon(rightClickToolButton):
    def __init__(self, text='', parent=None):
        super().__init__(parent=parent)
        self._text = text
        self._penColor = _palettes.text_pen_color()
    
    def setText(self, text):
        self._text = text
        self.update()
    
    def text(self):
        return self._text
    
    def paintEvent(self, event):
        QToolButton.paintEvent(self, event)
        p = QPainter(self)
        
        pen = pg.mkPen(color=self._penColor, width=2)
        p.setPen(pen)
        
        w, h = self.width(), self.height()
        sf = 0.7
        rect_w = w*sf
        rect_h = h*sf
        x = (w-rect_w)/2
        y = (h-rect_h)/2
        rect = QRectF(x, y, rect_w, rect_h) 
        
        font = p.font()
        font.setBold(True)
        font.setPixelSize(int(h/len(self._text)))
        p.setFont(font)
        
        p.drawText(rect, Qt.AlignCenter, self._text)
        p.end()

class RulerPlotItem(pg.PlotDataItem):
    def __init__(self, *args, **kwargs):
        self.labelItem = pg.LabelItem()
        super().__init__(*args, **kwargs)
        
    def setData(self, *args, lengthText='', **kwargs):
        super().setData(*args, **kwargs)
        self.labelItem.setText('')
        if not lengthText:
            return
        self.setLengthText(lengthText)
    
    def setLengthText(self, lengthText):
        xx, yy = self.getData()
        x0, x1 = sorted(xx)
        y0, y1 = sorted(yy)
        xc = round(x0 + (x1-x0)/2)
        yc = round(y0 + (y1-y0)/2)
        self.labelItem.setText(lengthText, size='11px', color='r')
        # xc = x0 + self._length/2
        wl = self.labelItem.itemRect().width()
        hl = self.labelItem.itemRect().height()
        xl = xc-wl/2
        yt = y0-hl    
        self.labelItem.setPos(xl, yt)

class VectorLineEdit(QLineEdit):
    valueChanged = Signal(object)
    valueChangeFinished = Signal(object)
    
    def __init__(self, parent=None, initial=None):
        super().__init__(parent)
        
        self._minimum = -np.inf
        
        float_re = float_regex()
        vector_regex = fr'\(?\[?{float_re}(,\s?{float_re})+\)?\]?'
        regex = fr'^{vector_regex}$|^{float_re}$'
        self.validRegex = regex
        
        regExp = QRegularExpression(regex)
        self.setValidator(QRegularExpressionValidator(regExp))
        self.setAlignment(Qt.AlignCenter)
        
        self.textChanged.connect(self.emitValueChanged)
        self.editingFinished.connect(self.emitValueChangeFinished)
        if initial is None:
            self.setText('0.0')
        
        font = QFont()
        font.setPixelSize(11)
        self.setFont(font)
    
    def emitValueChangeFinished(self):
        value = self.value()
        self.textChanged.disconnect()
        self.editingFinished.disconnect()
        self.setValue(value)
        self.textChanged.connect(self.emitValueChanged)
        self.editingFinished.connect(self.emitValueChangeFinished)
        
        self.emitValueChanged(self.text(), signal=self.valueChangeFinished)
        
    def emitValueChanged(self, text, signal=None):
        m = re.match(self.validRegex, text)
        if m is None:
            self.setStyleSheet(LINEEDIT_INVALID_ENTRY_STYLESHEET)
            return

        if signal is None:
            signal = self.valueChanged
        
        self.setStyleSheet('')
        signal.emit(self.value())
    
    def increaseValue(self, step):
        value = self.value()
        if isinstance(value, (float, int)):
            value += step
        else:
            value = [val+step for val in value]
            value = str(value).lstrip('[').rstrip(']')
        self.setValue(value)
        self.emitValueChangeFinished()
    
    def decreaseValue(self, step):
        value = self.value()
        if isinstance(value, (float, int)):
            value -= step
        else:
            value = [val-step for val in value]
            value = str(value).lstrip('[').rstrip(']')
        self.setText(value)
        self.emitValueChangeFinished()
    
    def setValue(self, value):
        if isinstance(value, (float, int)):
            if value < self._minimum:
                value = self._minimum
        else:
            clipped = []
            for val in value:
                if val < self._minimum:
                    val = self._minimum
                clipped.append(val)
            value = str(clipped).lstrip('[').rstrip(']')
        self.setText(value)
    
    def setText(self, text):
        super().setText(str(text))
    
    def clipValue(self, val: float):
        if val < self._minimum:
            val = self._minimum
        return val
    
    def value(self):
        m = re.match(self.validRegex, self.text())
        if m is None:
            return 0.0
        
        try: 
            value = self.clipValue(float(self.text()))
            return value
        except Exception as e:
            text = self.text()
            text = text.replace('(', '')
            text = text.replace(')', '')
            text = text.replace('[', '')
            text = text.replace(']', '')
            values = text.split(',')
            return [self.clipValue(float(value)) for value in values]
    
    def setMinimum(self, minimum):
        self._minimum = float(minimum)

class LatexLabel(QLabel):
    def __init__(self, latexText, parent=None):
        super().__init__(parent)
        
        latexText = latexText.replace('<latex>', '$')
        if not latexText.startswith('$'):
            latexText = f'${latexText}'
        
        if not latexText.endswith('$'):
            latexText = f'{latexText}$'
        
        latexText = latexText.replace('<br>', '\n')
        
        pixmap = self.mathTex_to_QPixmap(latexText)
        self.setPixmap(pixmap)
    
    def mathTex_to_QPixmap(self, mathTex):
        #---- set up a mpl figure instance ----

        fig = matplotlib.figure.Figure()
        fig.patch.set_facecolor('none')
        fig.set_canvas(FigureCanvasAgg(fig))
        renderer = fig.canvas.get_renderer()

        #---- plot the mathTex expression ----

        ax = fig.add_axes([0, 0, 1, 1])
        ax.axis('off')
        ax.patch.set_facecolor('none')
        t = ax.text(
            0, 0, mathTex, 
            ha='left', va='bottom', 
            fontsize=13, 
            color=TEXT_COLOR
        )

        #---- fit figure size to text artist ----

        fwidth, fheight = fig.get_size_inches()
        fig_bbox = fig.get_window_extent(renderer)

        text_bbox = t.get_window_extent(renderer)

        tight_fwidth = text_bbox.width * fwidth / fig_bbox.width
        tight_fheight = text_bbox.height * fheight / fig_bbox.height

        fig.set_size_inches(tight_fwidth, tight_fheight)

        #---- convert mpl figure to QPixmap ----

        buf, size = fig.canvas.print_to_buffer()
        qimage = QImage.rgbSwapped(QImage(
            buf, size[0], size[1], QImage.Format_ARGB32)
        )
        qpixmap = QPixmap(qimage)

        return qpixmap
        

class LabelsWidget(QWidget):
    def __init__(self, texts, wrapText=False, parent=None):
        super().__init__(parent=parent)
        
        layout = QVBoxLayout()
        
        texts = self.fixParagraphTags(texts)
        
        self.textLengths = []
        self.labels = []
        for t, text in enumerate(texts):
            if not text:
                continue

            if text.startswith('<latex>'):
                layout.addSpacing(10)
                label = LatexLabel(text)
                layout.addWidget(label, alignment=Qt.AlignCenter)
                try:
                    # Add spacing only if next text is not a formula
                    nextText = texts[t+1]
                    if not nextText.startswith('<latex>'):
                        layout.addSpacing(10)
                except IndexError:
                    layout.addSpacing(10)
            elif text.startswith('<copiable>'):
                text = (
                    text.removeprefix('<copiable>')
                    .removeprefix('</copiable>')
                )
                label = CopiableCommandWidget(command=text, parent=self)
                layout.addWidget(label)
            else:
                label = QLabel(text)
                label.setWordWrap(wrapText)
                label.setOpenExternalLinks(True)
                layout.addWidget(label)
                if wrapText:
                    self.textLengths.append(1)
                self.textLengths.extend(
                    [len(line) for line in text.split('<br>')]
                )
            
            self.labels.append(label)
        
        self.nCharsLongestLine = max(self.textLengths, default=1)
        
        layout.setContentsMargins(0, 0, 0, 0)
        self.setLayout(layout)
    
    def setWordWrap(self, wordWrap):
        for label in self.labels:
            label.setWordWrap(wordWrap)
    
    def fixParagraphTags(self, texts):
        firstText = texts[0]
        if firstText.find('<p style=') == -1:
            return texts
        
        searched = re.search(r'<p style="[\w\-\:\;]+">', firstText)
        if searched is None:
            openTag = '<p style="font-size:13px;">'
        else:
            openTag = searched.group()
        
        not_allowed = {' ', '\n'}
        
        fixedTexts = []
        for text in texts:
            if text.startswith('<latex>') or text.startswith('<copiable>'):
                fixedTexts.append(text)
                continue
            
            if set(text) <= not_allowed:
                # Ignore texts that are made of only \n and spaces
                continue
            
            if text.find('</p>') == -1:
                text = rf'{text}<\p>'
            
            if text.find(openTag) == -1:
                text = f'{openTag}{text}'
            
            text = text.replace('\n', '')
            
            fixedTexts.append(text)
        return fixedTexts

class SwitchPlaneCombobox(QComboBox):
    sigPlaneChanged = Signal(str, str)
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.addItems(['xy', 'zy', 'zx'])
        self._previousPlane = 'xy'
        self.currentTextChanged.connect(self.emitPlaneChanged)
    
    def emitPlaneChanged(self, plane):
        self.sigPlaneChanged.emit(self._previousPlane, plane)
        self._previousPlane = plane
    
    def setPlane(self, plane):
        self.setCurrentText(plane)
    
    def setCurrentText(self, text):
        self._previousPlane = self.plane()
        super().setCurrentText(text)
    
    def plane(self):
        return self.currentText()

    def depthAxes(self):
        plane = self.plane()
        for axes in 'xyz':
            if axes not in plane:
                return axes

class SamInputPointsWidget(QWidget):
    sigValueChanged = Signal(str)
    
    def __init__(self, parent=None):
        super().__init__(parent)
        
        _layout = QHBoxLayout()
        
        self.lineEntry = ElidingLineEdit(parent=self)
        self.lineEntry.setAlignment(Qt.AlignCenter)
        self.lineEntry.editingFinished.connect(self.emitValueChanged)
        
        self.editButton = editPushButton()
        self.browseButton = browseFileButton(
            ext={'CSV': '.csv'}, 
            start_dir=myutils.getMostRecentPath()
        )
        
        _layout.addWidget(self.lineEntry)
        _layout.addWidget(self.editButton)
        _layout.addWidget(self.browseButton)
        
        _layout.setStretch(0, 1)
        _layout.setStretch(1, 0)
        _layout.setStretch(1, 0)
        
        self.browseButton.sigPathSelected.connect(self.browseCsvFiles)
        self.editButton.clicked.connect(self.showInfoEditPoints)
        
        _layout.setContentsMargins(0, 0, 0, 0)
        self.setLayout(_layout)
    
    def emitValueChanged(self, text):
        self.sigValueChanged.emit(text)
    
    def showInfoEditPoints(self):
        note = html_utils.to_note(
            'When adding points with the mouse left button you will create a '
            'new object for each point. To add multiple points for the same '
            'object click the right button.'
        )
        txt = html_utils.paragraph(f"""
            To add input points for Segment Anything open the GUI, 
            load the data, and then click on the button<br>
            on the top toolbar called <code>Add points layer</code>.<br><br>
            Select the option "Add points by clicking" and click on the image 
            to add points.<br><br>
            Finally, save the table and browse to the saved file on this widget.
            <br>{note}
        """)
        msg = myMessageBox(wrapText=False)
        msg.information(self, 'Info edit points', txt)
    
    def criticalMissingColumn(self, filepath, missing_col):
        txt = html_utils.paragraph(f"""
            [ERROR]: The selected table does not contain the column 
            <code>{missing_col}</code>.<br><br>
            A valid table must contain the columns <code>(x, y, id)</code> 
            with an additional <code>z</code> column for 3D z-stacks data.
        """)
        msg = myMessageBox(wrapText=False)
        msg.critical(self, 'Invalid table', txt)
    
    def setValue(self, value: str):
        self.lineEntry.setText(value)
    
    def value(self):
        return self.lineEntry.text()
    
    def cast_dtype(self, value) -> str:
        return str(value)
    
    def browseCsvFiles(self, filepath):
        # Check if metadata.csv file exists with basename and set only the 
        # endname of the file
        df_points = pd.read_csv(filepath)
        for col in ('x', 'y', 'id'):
            if col not in df_points.columns:
                self.criticalMissingColumn(filepath, col)
                return
        
        # Check if basename is present in metadata
        folderpath = os.path.dirname(filepath)
        basename = None
        for file in myutils.listdir(folderpath):
            if file.endswith('metadata.csv'):
                metadata_csv_path = os.path.join(folderpath, file)
                df = pd.read_csv(metadata_csv_path, index_col='Description')
                try:
                    basename = df.at['basename', 'values']
                except Exception as e:
                    basename = None
                break
        
        # Check if file is inside images folder and get basename
        is_images_folder = folderpath.endswith('Images')
        if is_images_folder:
            images_path = folderpath
            img_filepath = None
            for file in myutils.listdir(images_path):
                if file.endswith('.tif'):
                    img_filepath = os.path.join(images_path, file)
                    break
                
                if file.endswith('aligned.npz'):
                    img_filepath = os.path.join(images_path, file)
                    break
                
            if img_filepath is not None:
                posData = load.loadData(img_filepath, '', QParent=self)
                posData.getBasenameAndChNames()
                filename = os.path.basename(filepath)
                if filename.startswith(posData.basename):
                    basename = posData.basename
        
        if basename is None:
            self.lineEntry.setText(filepath)
        else:
            filename = os.path.basename(filepath)
            endname = filename[len(basename):]
            self.lineEntry.setText(endname)

class PointsScatterPlotItem(pg.ScatterPlotItem):
    sigHoverEntered = Signal(object, object, object)
    
    def __init__(self, *args, ax=None, show_data_as_tip=False, **kwargs):
        self.textItem = annotate.TextAnnotationsScatterItem(
            size=12, anchor=(1.0, 1.0)
        )
        self.textItem.createSymbols(
            [str(int_id) for int_id in range(200)], includeBold=False
        )
        # self._textItems = {}
        super().__init__(*args, **kwargs)
        self.textItem.setParentItem(self)
        self._font = QFont()
        self._font.setPixelSize(12)
        self.show_data_as_tip = show_data_as_tip
        self.drawIds = True
        self.ax = ax
        self.sigHovered.connect(self.onHover)
        self.lastHoveredPoint = None
    
    def onHover(self, item, points, event):
        if len(points) == 0:
            vb = self.getViewBox()
            vb.setToolTip('')
            return
        
        if self.lastHoveredPoint != points[0]:
            self.sigHoverEntered.emit(item, points, event)
            self.lastHoveredPoint = points[0]
            
        if not self.opts['hoverable']:
            return
        
        if not self.show_data_as_tip:
            return
        
        tip_li = [str(point.data()) for point in points]
        tip = '\n\n'.join(tip_li)
        
        vb = self.getViewBox()
        vb.setToolTip(tip)
        
    
    def setData(self, *args, **kwargs):
        self.clearTextItems()
        super().setData(*args, **kwargs)
        data = kwargs.get('data')
        if data is None:
            return
        
        if len(data) == 0:
            return
        
        first_point_data = data[0]
        if not isinstance(first_point_data, (int, str)):
            return
        
        if not self.drawIds:
            return
        
        if self.show_data_as_tip:
            return
        
        color = self.opts['brush'].color()
        self.textItem.setColors({'id': color.getRgb()})
        size = self.opts['size']
        radius = size/2
        # xx, yy = args
        # for x, y, point_data in zip(xx, yy, data):
        for point in self.points():
            text = str(point.data())
            if not text:
                continue
            
            x, y = point.pos().x(), point.pos().y()
            xt, yt = x+radius-0.5, y-radius+0.5
            opts = {
                'text': text, 
                'bold': False, 
                'color_name': 'id', 
            }
            data = self.textItem.addObjAnnot(
                (xt, yt), anchor=(-0.3, 1.3), **opts
            )
            self.textItem.appendData(data, opts['text'])
        
        self.textItem.draw()
            # hexColor = color.name()
            # htmlText = html_utils.span(
            #     text, color=hexColor, font_size='13pt', bold=True
            # )
            
            # textItem = self._textItems.get((x, y))
            # if textItem is None:
            #     textItem = pg.TextItem(html=htmlText, anchor=(0, 1))
            #     textItem.setParentItem(self)
            #     self._textItems[(x, y)] = textItem
            #     self.ax.addItem(textItem)
            # else:
            #     textItem.setHtml(htmlText)
            # textItem.setPos(x+radius-0.5, y-radius+0.5)      
        
    def clearTextItems(self):
        self.textItem.clearData()
        # for textItem in self._textItems.values():
        #     textItem.setText('')
    
    def clear(self):
        super().clear()
        self.clearTextItems()
    
    def setVisible(self, visible):
        super().setVisible(visible)
        self.textItem.setVisible(visible)

class installJavaDialog(myMessageBox):
    def __init__(self, parent=None):
        super().__init__(parent)

        self.setWindowTitle('Install Java')
        self.setIcon('SP_MessageBoxWarning')

        txt_macOS = html_utils.paragraph("""
            Your system doesn't have the <code>Java Development Kit</code>
            installed<br> and/or a C++ compiler which is required for the installation of
            <code>javabridge</code><br><br>
            <b>Cell-ACDC is now going to install Java for you</b>.<br><br>
            <i><b>NOTE: After clicking on "Install", follow the instructions<br>
            on the terminal</b>. You will be asked to confirm steps and insert<br>
            your password to allow the installation.</i><br><br>
            If you prefer to do it manually, cancel the process<br>
            and follow the instructions below.
        """)

        txt_windows = html_utils.paragraph("""
            Unfortunately, installing pre-compiled version of
            <code>javabridge</code> <b>failed</b>.<br><br>
            Cell-ACDC is going to <b>try to compile it now</b>.<br><br>
            However, <b>before proceeding</b>, you need to install
            <code>Java Development Kit</code><br> and a <b>C++ compiler</b>.<br><br>
            <b>See instructions below on how to install it.</b>
        """)

        if not is_win:
            self.instructionsButton = self.addButton('Show intructions...')
            self.instructionsButton.setCheckable(True)
            self.instructionsButton.disconnect()
            self.instructionsButton.clicked.connect(self.showInstructions)
            installButton = self.addButton('Install')
            installButton.disconnect()
            installButton.clicked.connect(self.installJava)
            txt = txt_macOS
        else:
            okButton = self.addButton('Ok')
            txt = txt_windows

        self.cancelButton = self.addButton('Cancel')

        label = self.addText(txt)
        label.setWordWrap(False)

        self.resizeCount = 0

    def addInstructionsWindows(self):
        self.scrollArea = QScrollArea()
        _container = QWidget()
        _layout = QVBoxLayout()
        for t, text in enumerate(myutils.install_javabridge_instructions_text()):
            label = QLabel()
            label.setText(text)
            if (t == 1 or t == 2):
                label.setOpenExternalLinks(True)
                label.setTextInteractionFlags(Qt.TextBrowserInteraction)
                code_layout = QHBoxLayout()
                code_layout.addWidget(label)
                copyButton = QToolButton()
                copyButton.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
                copyButton.setIcon(QIcon(':edit-copy.svg'))
                copyButton.setText('Copy link')
                if t==1:
                    copyButton.textToCopy = myutils.jdk_windows_url()
                    code_layout.addWidget(copyButton, alignment=Qt.AlignLeft)
                else:
                    copyButton.textToCopy = myutils.cpp_windows_url()
                    screenshotButton = QToolButton()
                    screenshotButton.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
                    screenshotButton.setIcon(QIcon(':cog.svg'))
                    screenshotButton.setText('See screenshot')
                    code_layout.addWidget(screenshotButton, alignment=Qt.AlignLeft)
                    code_layout.addWidget(copyButton, alignment=Qt.AlignLeft)
                    screenshotButton.clicked.connect(self.viewScreenshot)
                copyButton.clicked.connect(self.copyToClipboard)
                code_layout.setStretch(0, 2)
                code_layout.setStretch(1, 0)
                _layout.addLayout(code_layout)
            else:
                _layout.addWidget(label)


        _container.setLayout(_layout)
        self.scrollArea.setWidget(_container)
        self.currentRow += 1
        self._layout.addWidget(
            self.scrollArea, self.currentRow, 1, alignment=Qt.AlignTop
        )

        # Stretch last row
        self.currentRow += 1
        self._layout.setRowStretch(self.currentRow, 1)

    def viewScreenshot(self, checked=False):
        self.screenShotWin = view_visualcpp_screenshot(parent=self)
        self.screenShotWin.show()

    def addInstructionsMacOS(self):
        self.scrollArea = QScrollArea()
        _container = QWidget()
        _layout = QVBoxLayout()
        for t, text in enumerate(myutils.install_javabridge_instructions_text()):
            label = QLabel()
            label.setText(text)
            # label.setWordWrap(True)
            if (t == 1 or t == 2):
                label.setWordWrap(True)
                code_layout = QHBoxLayout()
                code_layout.addWidget(label)
                copyButton = QToolButton()
                copyButton.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
                copyButton.setIcon(QIcon(':edit-copy.svg'))
                copyButton.setText('Copy')
                if t==1:
                    copyButton.textToCopy = myutils._install_homebrew_command()
                else:
                    copyButton.textToCopy = myutils._brew_install_java_command()
                copyButton.clicked.connect(self.copyToClipboard)
                code_layout.addWidget(copyButton, alignment=Qt.AlignLeft)
                # code_layout.addStretch(1)
                code_layout.setStretch(0, 2)
                code_layout.setStretch(1, 0)
                _layout.addLayout(code_layout)
            else:
                _layout.addWidget(label)
        _container.setLayout(_layout)
        self.scrollArea.setWidget(_container)
        self.currentRow += 1
        self._layout.addWidget(
            self.scrollArea, self.currentRow, 1, alignment=Qt.AlignTop
        )

        # Stretch last row
        self.currentRow += 1
        self._layout.setRowStretch(self.currentRow, 1)
        self.scrollArea.hide()

    def addInstructionsLinux(self):
        self.scrollArea = QScrollArea()
        _container = QWidget()
        _layout = QVBoxLayout()
        for t, text in enumerate(myutils.install_javabridge_instructions_text()):
            label = QLabel()
            label.setText(text)
            # label.setWordWrap(True)
            if (t == 1 or t == 2 or t==3):
                label.setWordWrap(True)
                code_layout = QHBoxLayout()
                code_layout.addWidget(label)
                copyButton = QToolButton()
                copyButton.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
                copyButton.setIcon(QIcon(':edit-copy.svg'))
                copyButton.setText('Copy')
                if t==1:
                    copyButton.textToCopy = myutils._apt_update_command()
                elif t==2:
                    copyButton.textToCopy = myutils._apt_install_java_command()
                elif t==3:
                    copyButton.textToCopy = myutils._apt_gcc_command()
                copyButton.clicked.connect(self.copyToClipboard)
                code_layout.addWidget(copyButton, alignment=Qt.AlignLeft)
                # code_layout.addStretch(1)
                code_layout.setStretch(0, 2)
                code_layout.setStretch(1, 0)
                _layout.addLayout(code_layout)
            else:
                _layout.addWidget(label)
        _container.setLayout(_layout)
        self.scrollArea.setWidget(_container)
        self.currentRow += 1
        self._layout.addWidget(
            self.scrollArea, self.currentRow, 1, alignment=Qt.AlignTop
        )

        # Stretch last row
        self.currentRow += 1
        self._layout.setRowStretch(self.currentRow, 1)
        self.scrollArea.hide()

    def copyToClipboard(self):
        cb = QApplication.clipboard()
        cb.clear(mode=cb.Clipboard)
        plain_text = html.unescape(self.sender().textToCopy).replace("\xa0", " ")
        cb.setText(plain_text, mode=cb.Clipboard)
        print('Command copied!')

    def showInstructions(self, checked):
        if checked:
            self.instructionsButton.setText('Hide instructions')
            self.origHeight = self.height()
            self.resize(self.width(), self.height()+300)
            self.scrollArea.show()
        else:
            self.instructionsButton.setText('Show instructions...')
            self.scrollArea.hide()
            func = partial(self.resize, self.width(), self.origHeight)
            QTimer.singleShot(50, func)

    def installJava(self):
        import subprocess
        try:
            if is_mac:
                try:
                    subprocess.check_call(['brew', 'update'])
                except Exception as e:
                    subprocess.run(
                        myutils._install_homebrew_command(),
                        check=True, text=True, shell=True
                    )
                subprocess.run(
                    myutils._brew_install_java_command(),
                    check=True, text=True, shell=True
                )
            elif is_linux:
                subprocess.run(
                    myutils._apt_gcc_command()(),
                    check=True, text=True, shell=True
                )
                subprocess.run(
                    myutils._apt_update_command()(),
                    check=True, text=True, shell=True
                )
                subprocess.run(
                    myutils._apt_install_java_command()(),
                    check=True, text=True, shell=True
                )
            self.close()
        except Exception as e:
            print('=======================')
            traceback.print_exc()
            print('=======================')
            msg = myMessageBox(wrapText=False)
            err_msg = html_utils.paragraph("""
                Automatic installation of Java failed.<br><br>
                Please, try manually by following the instructions provided
                below (click on "Show instructions..." button). Thanks
            """)
            msg.critical(
               self, 'Java installation failed', err_msg
            )

    def show(self, block=False):
        super().show(block=False)
        print(is_linux)
        if is_win:
            self.addInstructionsWindows()
        elif is_mac:
            self.addInstructionsMacOS()
        elif is_linux:
            self.addInstructionsLinux()
        self.move(self.pos().x(), 20)
        if is_win:
            self.resize(self.width(), self.height()+200)
        if block:
            self._block()

    def exec_(self):
        self.show(block=True)

class selectTrackerGUI(QDialogListbox):
    def __init__(
            self, SizeT, currentFrameNo=1, parent=None
        ):
        trackers = myutils.get_list_of_trackers()
        super().__init__(
            'Select tracker', 'Select one of the following trackers',
            trackers, multiSelection=False, parent=parent,
            allowEmptySelection=False
        )
        self.setWindowTitle('Select tracker')

        self.selectFramesGroupbox = selectStartStopFrames(
            SizeT, currentFrameNum=currentFrameNo, parent=parent
        )

        self.mainLayout.insertWidget(1, self.selectFramesGroupbox)

    def ok_cb(self, checked=False, button=None):
        if self.selectFramesGroupbox.warningLabel.text():
            return
        else:
            self.startFrame = self.selectFramesGroupbox.startFrame_SB.value()
            self.stopFrame = self.selectFramesGroupbox.stopFrame_SB.value()
            super().ok_cb(checked, button=button)

def addWidgetToScrollArea(
        widget, 
        resizeMinWidthNoHorizontalScrollbar=False, 
        resizeMinHeightNoVerticalScrollbar=False
    ):
    container = QWidget()
    layout = QVBoxLayout()
    layout.addWidget(widget)
    layout.addStretch(1)
    container.setLayout(layout)
    scrollArea = QScrollArea()
    scrollArea.setWidgetResizable(True)
    scrollArea.setWidget(container)
    
    if resizeMinWidthNoHorizontalScrollbar:
        scrollArea.setMinimumWidth(
            container.sizeHint().width()
            + scrollArea.verticalScrollBar().sizeHint().width()
        )
    
    if resizeMinHeightNoVerticalScrollbar:
        scrollArea.setMinimumHeight(
            container.sizeHint().height()
            + scrollArea.horizontalScrollBar().sizeHint().height()
        )
    
    return scrollArea

class CheckableAction(QAction):
    clicked = Signal(bool)
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        self.setCheckable(True)
        self.toggled.connect(self.emitClicked)
    
    def emitClicked(self, checked):
        self.clicked.emit(checked)
    
    def setChecked(self, checked):
        self.toggled.disconnect()
        super().setChecked(checked)
        self.toggled.connect(self.emitClicked)

class OddSpinBox(SpinBox):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        self.setSingleStep(2)
        self.editingFinished.connect(self.roundToOdd)
    
    def roundToOdd(self):
        if self.value() % 2 == 1:
            return
        
        self.setValue(self.value()+1)

class TimestampItem(LabelItem):
    sigEditProperties = Signal(object)
    sigRemove = Signal(object)
    
    def __init__(
            self, SizeY, SizeX, viewRange, 
            secondsPerFrame=1, 
            parent=None,
            start_timedelta=None
        ):
        self._secondsPerFrame = secondsPerFrame
        self._x_pad = 3
        self._y_pad = 2
        self.xmin, self.ymin = 0, 0
        self.SizeY = SizeY
        self.SizeX = SizeX
        self._highlighted = False
        self._parent = parent
        if start_timedelta is None:
            start_timedelta = datetime.timedelta(seconds=0)
        self._start_timedelta = start_timedelta
        self.clicked = False
        super().__init__(self)
        self.updateViewRange(viewRange)
        self.createContextMenu()
    
    def setSecondsPerFrame(self, secondsPerFrame):
        self._secondsPerFrame = secondsPerFrame
    
    def getBboxViewRange(self, viewRange):
        xRange, yRange = viewRange
        x0, x1 = xRange
        y0, y1 = yRange
        if x0 < 0:
            x0 = 0
        
        if x1 > self.SizeX:
            x1 = self.SizeX
        
        if y0 < 0:
            y0 = 0
        
        if y1 > self.SizeY:
            y1 = self.SizeY
        
        return x0, y0, x1, y1
   
    def updateViewRange(self, viewRange):
        x0, y0, x1, y1 = self.getBboxViewRange(viewRange)
        
        self.xmax = x1
        self.xmin = x0
        
        self.ymax = y1
        self.ymin = y0
    
    def createContextMenu(self):
        self.contextMenu = QMenu()
        action = QAction('Edit properties...', self.contextMenu)
        action.triggered.connect(self.emitEditProperties)
        self.contextMenu.addAction(action)
        self.contextMenu.addSeparator()
        action = QAction('Remove', self.contextMenu)
        action.triggered.connect(self.emitRemove)
        self.contextMenu.addAction(action)
    
    def emitRemove(self):
        self.sigRemove.emit(self)
    
    def mousePressed(self, x, y):
        self.clicked = True
    
    def emitEditProperties(self):
        self.setHighlighted(False)
        self.sigEditProperties.emit(self.properties())
    
    def isHighlighted(self):
        return self._highlighted
        
    def setHighlighted(self, highlighted):
        if self._highlighted and highlighted:
            return
        
        if not self._highlighted and not highlighted:
            return
        
        super().setText(self.text, bold=highlighted)
        
        self._highlighted = highlighted
    
    def showContextMenu(self, x, y):
        self.contextMenu.popup(QPoint(int(x), int(y)))
    
    def setLocationProperty(self, loc: str):
        self._loc = loc    
    
    def properties(self):
        properties = {
            'color': self._color,
            'loc': self._loc,
            'font_size': int(self._font_size[:-2]),
            'start_timedelta': self._start_timedelta,
            'move_with_zoom': self._move_with_zoom,
        }
        return properties

    def draw(self, frame_i, **kwargs):
        self.setProperties(**kwargs)
        self.update(frame_i)
    
    def update(self, frame_i):
        self.setPosFromLoc()
        self.setText(frame_i)
    
    def setMoveWithZoomProperty(self, move_with_zoom):
        self._move_with_zoom = move_with_zoom
    
    def updatePosViewRangeChanged(self, viewRange):
        if self._loc == 'custom':
            textHeight = self.itemRect().height()
            textWidth = self.itemRect().width()
            x0p = self.pos().x()
            y0p = self.pos().y()
            xcp = x0p + textWidth/2
            ycp = y0p + textHeight/2
            x0 = self.xmin
            y0 = self.ymin
            x_range = self.xmax - x0
            y_range = self.ymax - y0
            Dx_perc = (xcp - x0)/x_range
            Dy_perc = (ycp - y0)/y_range         
            
            self.updateViewRange(viewRange)
            
            X0 = self.xmin
            Y0 = self.ymin
            
            X_range = self.xmax - X0
            Y_range = self.ymax - Y0
            
            Xcp = X0 + (Dx_perc*X_range)
            Ycp = Y0 + (Dy_perc*Y_range)
            X0p = Xcp - (textWidth/2)
            Y0p = Ycp - (textHeight/2)
            
            y_pos_max = self.ymax - textHeight - self._y_pad
            if Y0p > y_pos_max:
                Y0p = y_pos_max
            
            x_pos_max = self.xmax - textWidth - self._x_pad
            if X0p > x_pos_max:
                X0p = x_pos_max
                
            self.setPos(X0p, Y0p)
        else:
            self.updateViewRange(viewRange)
            self.setPosFromLoc()
            
    
    def setPosFromLoc(self):
        textHeight = self.itemRect().height()
        textWidth = self.itemRect().width()
        if self._loc == 'custom':
            return
        
        if self._loc.find('top') != -1:
            y0 = self._y_pad + self.ymin
        else:
            y0 = self.ymax - textHeight - self._y_pad
        
        if self._loc.find('left') != -1:
            x0 = self._x_pad + self.xmin
        else:
            x0 = self.xmax - textWidth - self._x_pad

        self.setPos(x0, y0)
    
    def setProperties(
            self, 
            color=(255, 255, 255), 
            font_size='13px', 
            loc='top-left',
            start_timedelta=None,
            move_with_zoom=False
        ):
        if start_timedelta is not None:
            self._start_timedelta = start_timedelta
        self._color = color
        self._loc = loc
        self._font_size = font_size
        self._move_with_zoom = move_with_zoom

    def move(self, xm, ym):
        Dy = ym - self.yc
        Dx = xm - self.xc
        x0 = self.x0c + Dx
        y0 = self.y0c + Dy
        self.setPos(x0, y0)
    
    def mousePressed(self, x, y):
        self.clicked = True
        self.xc, self.yc = x, y
        self.x0c = self.pos().x()
        self.y0c = self.pos().y()
    
    def setText(self, frame_i):
        if not isinstance(frame_i, int):
            return
        
        seconds = frame_i*self._secondsPerFrame
        timedelta = datetime.timedelta(seconds=round(seconds))
            
        diff_seconds = (
            timedelta.total_seconds() 
            + self._start_timedelta.total_seconds()
        )
        if diff_seconds >= 0:
            timedelta = datetime.timedelta(seconds=round(diff_seconds))
            text = str(timedelta)
        else:
            abs_diff = abs(
                timedelta.total_seconds() 
                + self._start_timedelta.total_seconds()
            )
            abs_timedelta = datetime.timedelta(seconds=round(abs_diff))
            text = f'-{abs_timedelta}'
        
        # printl(timedelta)
        super().setText(
            text, color=self._color, size=self._font_size
        )
    
    def addToAxis(self, ax):
        ax.addItem(self)
    
    def removeFromAxis(self, ax):
        ax.removeItem(self)

class FontSizeWidget(QWidget):
    sigTextChanged = Signal(str)
    
    def __init__(self, parent=None, unit='px', initalVal=12):
        super().__init__(parent)
        
        layout = QHBoxLayout()
        
        self.spinbox = SpinBox()    
        self.spinbox.setValue(initalVal)    
        layout.addWidget(self.spinbox)
        
        self.unitLabel = QLabel(unit)
        layout.addWidget(self.unitLabel)
        
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setStretch(0, 1)
        layout.setStretch(1, 0)
        
        self.setLayout(layout)
        
        self.spinbox.valueChanged.connect(self.emitTextChanged)
    
    def emitTextChanged(self, value):
        self.sigTextChanged.emit(self.text())
    
    def setValue(self, value):
        if isinstance(value, str):
            value = int(value.replace(self.unitLabel.text(), '').strip())
        self.spinbox.setValue(value)
    
    def setText(self, text):
        value = int(text.replace(self.unitLabel.text(), '').strip())
        self.setValue(value)
    
    def text(self):
        return f'{self.spinbox.value()}{self.unitLabel.text()}'
    
    def value(self):
        return self.spinbox.value()

class RangeSelector(QWidget):
    sigRangeChanged = Signal(object, object)
    sigLowValueChanged = Signal(object)
    sigHighValueChanged = Signal(object)
    sigRangeManuallyChanged = Signal(object, object)
    
    def __init__(self, parent=None, integers=False, ordered=True):
        super().__init__(parent)
        
        self._integers = integers
        self._ordered = ordered
        
        layout = QHBoxLayout()
        
        if integers:
            self.lowSpinbox = SpinBox()
            self.highSpinbox = SpinBox()
        else:
            self.lowSpinbox = DoubleSpinBox()
            self.highSpinbox = DoubleSpinBox()
        
        layout.addWidget(self.lowSpinbox)
        layout.addWidget(self.highSpinbox)
        
        layout.setContentsMargins(0, 0, 0, 0)
        self.setLayout(layout)
        
        self.lowSpinbox.valueChanged.connect(self.lowValueChanged)
        self.highSpinbox.valueChanged.connect(self.highValueChanged)
        
        self.lowSpinbox.editingFinished.connect(self.lowValueEditingFinished)
        self.highSpinbox.editingFinished.connect(self.highValueEditingFinished)
    
    def lowValueEditingFinished(self):   
        self.sigRangeManuallyChanged.emit(*self.range())     
        self.emitRangeChanged()
    
    def highValueEditingFinished(self):   
        self.sigRangeManuallyChanged.emit(*self.range())     
        self.emitRangeChanged()
    
    def lowValueChanged(self, value):        
        self.emitRangeChanged()
        self.sigLowValueChanged.emit(value)
        
    def highValueChanged(self, value):
        self.emitRangeChanged()
        self.sigHighValueChanged.emit(value)
    
    def emitRangeChanged(self):
        self.sigRangeChanged.emit(*self.range())
    
    def setRangeNoEmit(self, lowValue, highValue, decimals=3):
        self.lowSpinbox.valueChanged.disconnect()
        self.highSpinbox.valueChanged.disconnect()
        
        self.setRange(round(lowValue, 3), round(highValue, 3))
        
        self.lowSpinbox.valueChanged.connect(self.lowValueChanged)
        self.highSpinbox.valueChanged.connect(self.highValueChanged)
    
    def setRange(self, lowValue, highValue):
        # if lowValue > highValue and self._ordered:
        #     highValue = lowValue + 1
        
        if self._integers:
            lowValue = round(lowValue)
            highValue = round(highValue)
        
        self.lowSpinbox.setValue(lowValue)
        self.highSpinbox.setValue(highValue)
    
    def range(self):
        return self.lowSpinbox.value(), self.highSpinbox.value()

class LineEdit(QLineEdit):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
    
    def value(self):
        return self.text()

    def setValue(self, value):
        self.setText(str(value))

class PreProcessingSelector(QComboBox):
    sigValuesChanged = Signal(dict, int)
    preprocessMapper = PREPROCESS_MAPPER
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self._parent = parent
        
        self.addItems(self.preprocessMapper.keys())
        self.methodToDefaultValuesMapper = {}
        self.step_n = -1
        self.setParamsWindow = None

    def htmlInfo(self):
        href = html_utils.href_tag('GitHub page', urls.issues_url)
        docstring = self.preprocessMapper[self.currentText()]['docstring']
        if docstring is None:
            text = 'This function is not documented, yet. Sorry :('
        else:
            text = html_utils.rst_docstring_to_html(docstring)
        text = (
            f'{text}<br><br>'
            f'Feel free to submit an issue on our {href} if you '
            'need help with this filter.'
        )
        return text
        
    def setParams(self, method: str, kwargToValueMapper: Dict[str, str]):
        self.methodToDefaultValuesMapper[method] = kwargToValueMapper
    
    def askSetParams(self, df_metadata=None, addApplyButton=False):
        method = self.currentText()
        function = self.preprocessMapper[method]['function']
        params_argspecs = myutils.get_function_argspec(
            function, 
            args_to_skip={
                'logger_func', 
                'apply_to_all_zslices',
                'apply_to_all_frames'
            }
        )
        default_values = self.methodToDefaultValuesMapper.get(method, {})
        for kwarg, value in default_values.items():
            for p, param_argspec in enumerate(params_argspecs):
                if param_argspec.name != kwarg:
                    continue
                
                if hasattr(param_argspec.type, 'cast_dtype'):
                    cls = param_argspec.type
                    value = cls.cast_dtype(value)
                else:
                    value = param_argspec.type(value)
                
                if value == param_argspec.default:
                    continue
                param_argspec = param_argspec._replace(default=value)
                params_argspecs[p] = param_argspec
        
        if self.setParamsWindow is not None:
            self.setParamsWindow.raise_()
            self.setParamsWindow.activateWindow()
            return
        
        self.setParamsWindow = apps.FunctionParamsDialog(
            params_argspecs, 
            df_metadata=df_metadata,
            function_name=method,
            addApplyButton=addApplyButton,
            parent=self._parent
        )
        self.setParamsWindow.sigValuesChanged.connect(self.emitValuesChanged)
        self.setParamsWindow.emitValuesChanged()
        self.setParamsWindow.exec_()
        if self.setParamsWindow.cancel:
            # Every edit was already emitted live (step kwargs and preview):
            # Cancel (or closing the window) restores the opening values.
            if self.currentText() == method:
                self.emitValuesChanged(
                    self.setParamsWindow.original_function_kwargs
                )
            self.setParamsWindow = None
            return
        
        self.setParams(method, self.setParamsWindow.function_kwargs)
        
        function_kwargs = self.setParamsWindow.function_kwargs
        self.setParamsWindow = None
        
        return function_kwargs

    def emitValuesChanged(self, functionKwargs: dict):
        self.sigValuesChanged.emit(functionKwargs, self.step_n)
    
class SignalProcessingSelector(PreProcessingSelector):
    from .measurement_processing import MEASUREMENT_PROCESSING_MAPPER as preprocessMapper


class RescaleImageJroisGroupbox(QGroupBox):
    def __init__(self, TZYX_out_shape, parent=None):
        super().__init__(parent)
        
        self.setTitle('Rescale ROIs')
        self.setCheckable(True)
        
        gridLayout = QGridLayout()
        
        dims = ('Z', 'Y', 'X')
        self.widgets = {}
        for row, SizeD in enumerate(TZYX_out_shape[1:]):
            if SizeD == 1:
                continue
            
            dim = dims[row]
            inputSpinbox = SpinBox()
            inputSpinbox.setMinimum(1)
            inputSpinbox.setValue(SizeD)
            
            outZwidget = QLineEdit()
            outZwidget.setReadOnly(True)
            outZwidget.setAlignment(Qt.AlignCenter)
            # outZwidget.setValue(SizeD)
            outZwidget.setText(str(SizeD))

            row0 = row*2
            row1 = row0+1
            gridLayout.addWidget(QLabel(f'{dim}-dimension: '), row1, 0)
            
            gridLayout.addWidget(QLabel('Input size'), row0, 1)
            gridLayout.addWidget(inputSpinbox, row1, 1)
            
            gridLayout.addWidget(QLabel('Output size'), row0, 2)
            gridLayout.addWidget(outZwidget, row1, 2)
            
            self.widgets[dim] = (inputSpinbox, SizeD)
        
        self.setLayout(gridLayout)
    
    def inputOutputSizes(self):
        if not self.isChecked():
            return
        
        sizes = {
            dim: (spinbox.value(), int(SizeD))
            for dim, (spinbox, SizeD) in self.widgets.items()
        }
        return sizes

class IDsLineEdit(KeepIDsLineEdit):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def setText(self, IDs):
        if not isinstance(IDs, set) and not isinstance(IDs, list):
            raise TypeError('IDs must be a set or list')
        
        formatted_text = myutils.format_IDs(IDs)
        super().setText(formatted_text)

class WhitelistIDsToolbar(ToolBar):
    sigWhitelistChanged = Signal(list)
    sigViewOGIDs = Signal(bool)
    sigWhitelistAccepted = Signal(list)
    sigAddNewIDs = Signal(bool)
    sigLoadOGLabs = Signal()
    sigTrackOGagainstPreviousFrame = Signal(bool)
    
    def __init__(self, addNewIDToggleState, *args) -> None:
        super().__init__(*args)

        whitelistLineEditLabel = QLabel('Whitelist IDs: ')
        self.addWidget(whitelistLineEditLabel)
        
        self.whitelistLineEdit = IDsLineEdit(
            whitelistLineEditLabel, parent=self
        )
        self.whitelistLineEdit.sigEnterPressed.connect(self.accept)
        self.whitelistLineEdit.sigIDsChanged.connect(self.emitWhitelistChanged)
        self.addWidget(self.whitelistLineEdit)

        # accept button
        self.acceptButton = self.addButton(':greenTick.svg')
        self.acceptButton.triggered.connect(self.accept)
        
        self.addSeparator()
        
        self.roiToggle = self.addButton(':ROI.svg', checkable=True)
        self.roiToggle.setChecked(False)
        self.roiToggle.setToolTip(
            'Select IDs by drawing a freehand ROI.\n\n'
            'Draw with the mouse left button to include all objects '
            'fully enclosed in the ROI.\n\n'
            'Draw with the mouse right button to include all objects '
            'touched by the ROI.'
        )

        # add a view OG toggle
        self.viewOGToggle, viewOGWidget = self.addButton(':eye.svg', checkable=True, ret_widget=True)
        viewOGTooltip = (
            'View the non-whitelisted segmentation mask.\n\n'
            'You can activate this to add new IDs to the whitelist,\n'
            'correct tracking errors, etc.'
        )
        self.viewOGToggle.setChecked(True)
        self.viewOGToggle.setToolTip(viewOGTooltip)
        self.viewOGToggle.setShortcut('Shift+K')
        key = 'View the non-whitelisted segmentation mask'
        self.widgetsWithShortcut[key] = self.viewOGToggle
        self.widgetsForActions[key] = viewOGWidget
        
        self.viewOGToggle.toggled.connect(self.emitViewOGIDs)
        self.emitViewOGIDs(True)

        # add a Toggle to add new IDs
        self.addNewIDToggle = QCheckBox(
            'Automatically add new IDs to whitelist'
        )
        self.addNewIDToggle.setChecked(addNewIDToggleState)
        self.addWidget(self.addNewIDToggle)
        self.addNewIDToggle.toggled.connect(self.emitAddNewIDs)
        self.emitAddNewIDs(addNewIDToggleState)
        
        self.addSeparator()

        # add a button to load og df
        self.loadOGButton = self.addButton(':open_file.svg')
        self.loadOGButton.triggered.connect(self.sigLoadOGLabs.emit)
        self.loadOGButton.setToolTip(
            'Select which segmentation mask file to load '
            'as the non-whitelisted masks'
        )

        self.TrackOGagainstPreviousFrameButton = self.addButton(':segment.svg')
        self.TrackOGagainstPreviousFrameButton.triggered.connect(
            self.sigTrackOGagainstPreviousFrame.emit
        )
        self.TrackOGagainstPreviousFrameButton.setToolTip(
            'Track the non-whitelisted segmentation masks against the previous frame and copy over successfull tacks'
        )

        self.addSeparator()

        # add an info button
        self.infoButton = self.addButton(':info.svg')
        self.infoButton.triggered.connect(self.showInfo)
        
        # add a spacer to the toolbar
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.addWidget(spacer)

    def isRoiToggled(self):
        return self.roiToggle.isChecked()
    
    def setIDs(self, IDs):
        if not IDs:
            return
        
        self.whitelistLineEdit.setText(IDs)

    def emitWhitelistChanged(self, whitelist):
        self.sigWhitelistChanged.emit(whitelist)

    def emitViewOGIDs(self, checked):
        self.sigViewOGIDs.emit(checked)
    
    def accept(self):
        try:
            whitelist = self.whitelistLineEdit.IDs
        except AttributeError as e:
            if "has no attribute 'IDs'" in str(e):
                whitelist = list()
        self.viewOGToggle.toggled.disconnect()            
        self.viewOGToggle.setChecked(False)
        self.viewOGToggle.toggled.connect(self.emitViewOGIDs)
        self.sigWhitelistAccepted.emit(whitelist)
    
    def emitAddNewIDs(self, checked):
        self.sigAddNewIDs.emit(checked)

    def showInfo(self):
        msg = myMessageBox(wrapText=False)
        txt = html_utils.paragraph("""
            This function is used to track a subset of segmented objects.<br><br>
            
            To add new IDs to the white list, click with left mouse button on the 
            object to add.<br>
            You can also write directly into the <code>Whitelist IDs</code> widget<br>
            and separate the IDs by commas.<br><br>

            You can also use the ROI button to collect all IDs overlapping a region.<br>
            Toggle the ROI button off to keep editing the IDs manually.<br><br>

            On 3D data, the ROI collects IDs across the entire volume.<br><br>
            
            After adding the IDs, click on the "Accept" button to remove the 
            non-whitelisted objects.<br>
            Every time you visit a new frame, the non-whitelisted objects will 
            be removed automatically.<br><br>
            Use the "Eye" button to view the non-whitelisted segmentation masks.<br>
            This will allow you to correct tracking errors, add new IDs to the 
            white list, etc.<br><br>
            
            If you previously saved the whitelisted masks, you can load the 
            non-whitelisted file<br>
            by clicking on the "Load file" button to restart from where you 
            left last time.
        """
        )
        msg.information(self, 'White list IDs', txt)

class MergeIDsToolbar(ToolBar):
    sigIDsChanged = Signal(list)
    sigAccept = Signal(list)
    sigRoiToggled = Signal(bool)

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        mergeLineEditLabel = self.addLabel('IDs to merge: ')

        self.mergeLineEdit = IDsLineEdit(
            mergeLineEditLabel, parent=self
        )
        self.mergeLineEdit.sigEnterPressed.connect(self.accept)
        self.mergeLineEdit.sigIDsChanged.connect(self.sigIDsChanged.emit)
        self.addWidget(self.mergeLineEdit)

        self.acceptButton = self.addButton(':greenTick.svg')
        self.acceptButton.setToolTip(
            'Merge all listed IDs into the first ID in the list'
        )
        self.acceptButton.triggered.connect(self.accept)
        
        self.addSeparator()

        self.onlyCurrentZsliceCheckbox = QCheckBox('Only current z-slice')
        self.onlyCurrentZsliceCheckbox.setToolTip(
            'When active on 3D data, collect and merge IDs only on the '
            'currently displayed z-slice instead of across the entire volume'
        )
        self.addWidget(self.onlyCurrentZsliceCheckbox)

        self.infoButton = self.addButton(':info.svg')
        self.infoButton.triggered.connect(self.showInfo)
        
        self.addSeparator()

        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.addWidget(spacer)
    
    def setIDs(self, IDs):
        if not IDs:
            return
        
        self.mergeLineEdit.setText(IDs)

    def setOnlyCurrentZsliceEnabled(self, enabled):
        self.onlyCurrentZsliceCheckbox.setVisible(enabled)
        self.onlyCurrentZsliceCheckbox.setEnabled(enabled)
        if not enabled:
            self.onlyCurrentZsliceCheckbox.setChecked(False)

    def isOnlyCurrentZslice(self):
        return self.onlyCurrentZsliceCheckbox.isChecked()

    def accept(self):
        try:
            IDs = self.mergeLineEdit.IDs
        except AttributeError as e:
            if "has no attribute 'IDs'" in str(e):
                IDs = list()
            else:
                raise
        self.sigAccept.emit(IDs)

    def showInfo(self):
        msg = myMessageBox(wrapText=False)
        txt = html_utils.paragraph("""
            With this tool, you can merge multiple objects by drawing a freehand 
            ROI.<br><br>
            By drawing with the mouse <b>right button</b>, all objects touched by the 
            ROI will be merged.<br>
            In this mode, the resulting ID will be the last you released the 
            mouse button on.<br><br>
            By drawing with the mouse <b>left button</b>, all objects fully enclosed by the ROI will be merged.<br>
            In this mode, the resulting ID will be the smallest in the selection.<br><br>
            When working with 3D segmentation masks, you can choose whether to 
            merge across the entire volume<br>
            or only on the displayed z-slice.
        """)
        msg.information(self, 'Merge multiple IDs', txt)

class BrushStrokesSelectCellsToolbar(ToolBar):
    """Controls to select cells of the segmentation masks and add them to
    the brush strokes (i.e., the training data) of the promptable models
    trained from brush strokes (e.g., ConvPaint).

    The selection works like the "Keep IDs" controls (same IDs list and
    line edit).
    """
    sigAddToTrainingData = Signal(object)
    sigSelectedIDsEdited = Signal(object, list)

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        self.addToTrainingDataAction = self.addButton(':greenTick.svg')
        self.addToTrainingDataAction.setToolTip(
            'Add the selected cells to the brush strokes (training data) of '
            'the current frame\n\n'
            'The selected cells are added as foreground and the pixels '
            'without segmentation masks as background (pixels that already '
            'have brush strokes are not modified).\n\n'
            'Shortcut: Enter'
        )

        self.addLabel('  Selected IDs: ')
        instructionsText = (
            '  (Click on the cells to select them or press Ctrl+A to select '
            'all. Separate IDs by comma. Use a dash to denote a range of IDs)'
        )
        instructionsLabel = QLabel(instructionsText)
        self.selectedIDsLineEdit = KeepIDsLineEdit(
            instructionsLabel, parent=self
        )
        self.selectedIDsLineEdit.setToolTip(
            'IDs of the selected cells (you can also type them)'
        )
        self.addWidget(self.selectedIDsLineEdit)

        self.addSeparator()

        self.onlyZoomCheckbox = self.addCheckBox(
            'Only in zoomed area', checked=False
        )
        self.onlyZoomCheckbox.setToolTip(
            'If checked, only the cutout of the image that is currently '
            'displayed (zoomed area) is added to the brush strokes.\n\n'
            'This is useful to add only a region where all the cells are '
            'correctly segmented, and to keep the training fast with large '
            'images.'
        )

        self.addWidget(instructionsLabel)
        spacer = QWidget()
        spacer.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        )
        self.addWidget(spacer)

        self.selectedIDs = KeptObjectIDsList(
            self.selectedIDsLineEdit, self.addToTrainingDataAction
        )

        self.addToTrainingDataAction.triggered.connect(
            self.emitSigAddToTrainingData
        )
        self.selectedIDsLineEdit.sigEnterPressed.connect(
            self.emitSigAddToTrainingData
        )
        self.selectedIDsLineEdit.sigIDsChanged.connect(
            self.emitSigSelectedIDsEdited
        )

    def emitSigAddToTrainingData(self):
        if not self.addToTrainingDataAction.isEnabled():
            # No cells selected
            return
        self.sigAddToTrainingData.emit(self)

    def emitSigSelectedIDsEdited(self, IDs):
        self.sigSelectedIDsEdited.emit(self, IDs)

    def setSelectedIDs(self, IDs=None):
        """Replace the selection with `IDs` (empty selection if None)
        without emitting `sigSelectedIDsEdited`."""
        self.selectedIDsLineEdit.blockSignals(True)
        try:
            self.selectedIDs = KeptObjectIDsList(
                self.selectedIDsLineEdit, self.addToTrainingDataAction
            )
            if IDs is not None:
                for ID in IDs:
                    if ID in self.selectedIDs:
                        continue
                    self.selectedIDs.append(int(ID), editText=False)
                self.selectedIDs.setText()
        finally:
            self.selectedIDsLineEdit.blockSignals(False)
        self.selectedIDsLineEdit.setInstructionsText()

    def resetSelection(self):
        self.setSelectedIDs(None)

    def toggleSelectedID(self, ID):
        """Select `ID` or unselect it if it is already selected. Returns
        True if `ID` is selected."""
        ID = int(ID)
        self.selectedIDsLineEdit.blockSignals(True)
        try:
            if ID in self.selectedIDs:
                self.selectedIDs.remove(ID)
                isSelected = False
            else:
                self.selectedIDs.append(ID)
                isSelected = True
        finally:
            self.selectedIDsLineEdit.blockSignals(False)
        self.selectedIDsLineEdit.setInstructionsText()
        return isSelected

    def syncSelectedIDs(self, IDs):
        """Update the selection to `IDs` (e.g., typed in the line edit)
        without modifying the text of the line edit."""
        for ID in list(self.selectedIDs):
            if ID not in IDs:
                self.selectedIDs.remove(ID, editText=False)
        for ID in IDs:
            if ID not in self.selectedIDs:
                self.selectedIDs.append(ID, editText=False)

class MagicPromptsToolbar(ToolBar):
    sigPromptTypeChanged = Signal(object, str)
    sigComputeOnZoom = Signal(object)
    sigComputeOnImage = Signal(object)
    sigClearPoints = Signal(object)
    sigClearPointsOnZmom = Signal(object)
    sigInitSelectedModel = Signal(str)
    sigViewModelParams = Signal(
        str, object, list, list, str, object, object, object
    )
    sigInterpolateZslice = Signal(bool)
    sigTrain = Signal(object)
    sigSegmentImage = Signal(object)
    sigSegmentZstack = Signal(object)
    sigSegmentStack = Signal(object)
    sigClearStrokes = Signal(object)
    sigClearStrokesOnZoom = Signal(object)
    sigSaveModel = Signal(object)
    sigLoadModel = Signal(object)
    sigClearBoxes = Signal(object)
    sigClearBoxesOnZoom = Signal(object)
    sigSelectCellsToggled = Signal(object, bool)
    sigSelectAllCells = Signal(object)

    promptTypeTextToKey = {
        'Points': 'point',
        'Boxes': 'box',
        'Brush strokes': 'brush_stroke',
    }
    promptTypeKeyToText = {
        key: text for text, key in promptTypeTextToKey.items()
    }

    def __init__(self, parent=None):
        super().__init__(parent)

        self._parent = parent
        self.isModelTrained = False

        prompt_types = tuple(self.promptTypeTextToKey.keys())

        self.selectModelAction = self.addButton(':select-list.svg')
        self.selectModelAction.setToolTip(
            'Select the promptable model to use'
        )
        
        self.viewModelParamsAction = self.addButton(':view.svg')
        self.viewModelParamsAction.setToolTip(
            'View the currently selected model parameters'
        )
        self.viewModelParamsAction.setDisabled(True)

        # Only for models that can save and load trained models (ConvPaint)
        self.saveModelAction = self.addButton(':file-save.svg')
        self.saveModelAction.setToolTip(
            'Save the trained model...\n\n'
            'The model is saved in the Cell-ACDC settings folder with the '
            'name you choose, and you can load it later with the "Load '
            'trained model" button.\n\n'
            'NOTE: The model is automatically (re-)trained before saving if '
            'the brush strokes changed since the last training.'
        )
        self.loadModelAction = self.addButton(':folder-open.svg')
        self.loadModelAction.setToolTip(
            'Load a trained model...\n\n'
            'Select one of the saved models or browse for a model file '
            'saved somewhere else (e.g., trained in napari).'
        )
        self.setSaveLoadModelSupported(False)

        self.addSeparator()

        self.promptTypeCombobox = self.addComboBox(
            prompt_types, label='Prompt type: ',
        )
        self.promptTypeCombobox.setToolTip(
            'Type of prompts used by the promptable model.\n\n'
            'The available types depend on the selected model (e.g., '
            'ConvPaint uses brush strokes).\n\n'
            'Points and boxes can be combined (e.g., with micro-sam): switch '
            'type to add the other kind of prompts. Prompts with the same ID '
            'belong to the same object.'
        )

        self.addSeparator()

        self.interpolateZslicesCheckbox = self.addCheckBox(
            'Interpolate points on missing z-slices', checked=False
        )
        self.interpolateZslicesCheckbox.setToolTip(
            'If checked, when working with 3D segmentation masks, you can '
            'add points on some z-slices only and the points on the missing '
            'z-slices will be determined by linear interpolation.\n\n'
            'This is useful when working with 2D models that segments '
            'each z-slice independently.\n\n'
            'NOTE: The points will be added only when running the model and '
            'removed afterwards.'
        )

        interpolateSeparator = self.addSeparator()

        self.computeOnZoomAction = self.addButton(':compute-zoom.svg')
        self.computeOnZoomAction.setToolTip(
            'Compute the segmentation on the zoomed area of the image '
            '(faster)'
        )
        
        self.computeAction = self.addButton(':compute.svg')
        self.computeAction.setToolTip(
            'Compute the segmentation on the whole image'
        )
        
        self.clearPointsAction = self.addButton(':clear-points.svg')
        self.clearPointsAction.setToolTip(
            'Clear all points'
        )
        self.clearPointsAction.setDisabled(True)
        
        self.clearPointsActionOnZoom = self.addButton(':clear-points-zoom.svg')
        self.clearPointsActionOnZoom.setToolTip(
            'Clear all points on the zoomed area of the image'
        )
        self.clearPointsActionOnZoom.setDisabled(True)

        # Box prompts widgets (e.g., micro-sam)
        self.clearBoxesAction = self.addButton(':clear-points.svg')
        self.clearBoxesAction.setToolTip(
            'Clear all the box prompts of the current frame'
        )

        self.clearBoxesOnZoomAction = self.addButton(':clear-points-zoom.svg')
        self.clearBoxesOnZoomAction.setToolTip(
            'Clear the box prompts in the zoomed area of the current frame'
        )

        pointsActionsSeparator = self.addSeparator()

        # Brush strokes widgets (e.g., ConvPaint)
        self.brushSizeSpinbox = self.addSpinBox(label='Brush size: ')
        self.brushSizeSpinbox.setMinimum(1)
        self.brushSizeSpinbox.setMaximum(200)
        self.brushSizeSpinbox.setValue(4)
        self.brushSizeSpinbox.setToolTip(
            'Radius in pixels of the brush used to paint the brush strokes'
        )

        brushSizeSeparator = self.addSeparator()

        self.selectCellsAction = self.addButton(
            ':keep_objects.svg', checkable=True
        )
        self.selectCellsAction.setToolTip(
            'Select cells of the segmentation masks to add them to the '
            'training data\n\n'
            'Click on the cells to select (or unselect) them, then press '
            '"Enter" (or the green tick) to add them to the brush strokes of '
            'the current frame: the selected cells as foreground and the '
            'background of the segmentation masks as background.\n\n'
            'NOTE: Make sure that all the cells in the area are segmented, '
            'because the pixels without masks are used as background (use '
            'the "Only in zoomed area" option to add only a cutout).'
        )

        self.selectAllCellsAction, selectAllCellsButton = self.addButton(
            ':select_all.svg', ret_widget=True
        )
        self.selectAllCellsAction.setShortcut('Ctrl+A')
        self.selectAllCellsAction.setToolTip(
            'Select all the cells of the current frame to add them to the '
            'training data\n\n'
            'Shortcut: "Ctrl+A"'
        )
        self.widgetsWithShortcut['Select all cells (magic prompts)'] = (
            self.selectAllCellsAction
        )
        self.widgetsForActions['Select all cells (magic prompts)'] = (
            selectAllCellsButton
        )

        selectCellsSeparator = self.addSeparator()

        self.segmentImageAction, self.segmentImageButton = self.addButton(
            ':segment.svg', ret_widget=True
        )
        self.segmentImageAction.setToolTip(
            'Segment the current image with the trained model\n\n'
            'With 3D segmentation masks (z-stacks), only the displayed '
            'z-slice is segmented (use "Segment z-stack" to segment all the '
            'z-slices).\n\n'
            'NOTE: The model is automatically (re-)trained if it is not '
            'trained yet or if the brush strokes changed since the last '
            'training.\n\n'
            'Right-click for more options (e.g., "Train only, do not '
            'segment").'
        )
        # Right-click menu of the "Segment image" button
        self.trainAction = QAction(
            QIcon(':train.svg'), 'Train only, do not segment', self
        )
        self.trainAction.setToolTip(
            'Train the model on the brush strokes painted on all the '
            'frames and positions without segmenting (the model is '
            're-trained even if the brush strokes did not change)'
        )
        self.segmentImageContextMenu = QMenu(self)
        self.segmentImageContextMenu.setToolTipsVisible(True)
        self.segmentImageContextMenu.addAction(self.trainAction)
        self.segmentImageButton.setContextMenuPolicy(
            Qt.ContextMenuPolicy.CustomContextMenu
        )
        self.segmentImageButton.customContextMenuRequested.connect(
            self.showSegmentImageContextMenu
        )

        self.segmentZstackAction = self.addButton(':3d.svg')
        self.segmentZstackAction.setToolTip(
            'Segment the entire z-stack of the current frame with the '
            'trained model\n\n'
            'Each z-slice is segmented and the objects are then labelled in '
            '3D. Requires 3D segmentation masks.\n\n'
            'NOTE: The model is automatically (re-)trained if it is not '
            'trained yet or if the brush strokes changed since the last '
            'training.'
        )

        self.segmentStackAction = self.addButton(':frames_end.svg')
        self.segmentStackAction.setToolTip(
            'Segment a range of frames with the trained model '
            '(existing masks will be replaced)\n\n'
            'With 3D segmentation masks, the entire z-stack of each frame '
            'is segmented.\n\n'
            'NOTE: The model is automatically (re-)trained if it is not '
            'trained yet or if the brush strokes changed since the last '
            'training.'
        )

        self.clearStrokesAction = self.addButton(':clear-points.svg')
        self.clearStrokesAction.setToolTip(
            'Clear brush strokes on current frame'
        )

        self.clearStrokesOnZoomAction = self.addButton(
            ':clear-points-zoom.svg'
        )
        self.clearStrokesOnZoomAction.setToolTip(
            'Clear brush strokes in the zoomed area of the current frame'
        )

        brushActionsSeparator = self.addSeparator()

        self.infoAction = self.addButton(':info.svg')
        self.infoAction.setToolTip(
            'Show instructions how to use promptable models'
        )

        self.addSeparator()

        self._pointsOnlyActions = [
            self.interpolateZslicesCheckbox.action,
            *interpolateSeparator._actions,
            self.clearPointsAction,
            self.clearPointsActionOnZoom,
        ]
        # Actions used with both point and box prompts
        self._pointsOrBoxesActions = [
            self.computeOnZoomAction,
            self.computeAction,
            *pointsActionsSeparator._actions,
        ]
        self._boxesOnlyActions = [
            self.clearBoxesAction,
            self.clearBoxesOnZoomAction,
        ]
        self._brushStrokesOnlyActions = [
            self.brushSizeSpinbox.labelAction,
            self.brushSizeSpinbox.action,
            *brushSizeSeparator._actions,
            self.selectCellsAction,
            self.selectAllCellsAction,
            *selectCellsSeparator._actions,
            self.segmentImageAction,
            self.segmentZstackAction,
            self.segmentStackAction,
            self.clearStrokesAction,
            self.clearStrokesOnZoomAction,
            *brushActionsSeparator._actions,
        ]

        self.infoAction.triggered.connect(self.showHelp)
        self.selectModelAction.triggered.connect(self.selectModel)
        self.viewModelParamsAction.triggered.connect(self.viewModelParams)
        self.promptTypeCombobox.sigTextChanged.connect(
            self.emitPromptTypeChanged
        )
        self.computeOnZoomAction.triggered.connect(
            self.emitSigComputeOnZoom
        )
        self.computeAction.triggered.connect(
            self.emitSigComputeOnImage
        )
        self.clearPointsAction.triggered.connect(
            self.emitSigClearPoints
        )
        self.clearPointsActionOnZoom.triggered.connect(
            self.emitSigClearPointsOnZoom
        )
        self.interpolateZslicesCheckbox.toggled.connect(
            self.sigInterpolateZslice.emit
        )
        self.trainAction.triggered.connect(self.emitSigTrain)
        self.selectCellsAction.toggled.connect(self.emitSigSelectCellsToggled)
        self.selectAllCellsAction.triggered.connect(self.emitSigSelectAllCells)
        self.segmentImageAction.triggered.connect(self.emitSigSegmentImage)
        self.segmentZstackAction.triggered.connect(self.emitSigSegmentZstack)
        self.segmentStackAction.triggered.connect(self.emitSigSegmentStack)
        self.clearStrokesAction.triggered.connect(self.emitSigClearStrokes)
        self.clearStrokesOnZoomAction.triggered.connect(
            self.emitSigClearStrokesOnZoom
        )
        self.saveModelAction.triggered.connect(self.emitSigSaveModel)
        self.loadModelAction.triggered.connect(self.emitSigLoadModel)
        self.clearBoxesAction.triggered.connect(self.emitSigClearBoxes)
        self.clearBoxesOnZoomAction.triggered.connect(
            self.emitSigClearBoxesOnZoom
        )

        self._updatePromptTypeActions('point')

    def setSaveLoadModelSupported(self, supported):
        """Show the "Save trained model" and "Load trained model" buttons
        only if the initialized model can save and load trained models."""
        self.saveModelAction.setVisible(supported)
        self.loadModelAction.setVisible(supported)

    def emitSigSaveModel(self):
        self.sigSaveModel.emit(self)

    def emitSigLoadModel(self):
        self.sigLoadModel.emit(self)

    def promptType(self):
        text = self.promptTypeCombobox.currentText()
        return self.promptTypeTextToKey.get(text, 'point')

    def setPromptType(self, prompt_type):
        text = self.promptTypeKeyToText.get(prompt_type)
        if text is None:
            raise ValueError(
                f'Prompt type "{prompt_type}" is not valid. Valid prompt '
                f'types are {list(self.promptTypeKeyToText.keys())}'
            )
        self.promptTypeCombobox.setCurrentText(text)
        # Combobox does not emit if text did not change --> update anyway
        self._updatePromptTypeActions(prompt_type)

    def setSupportedPromptTypes(self, prompt_types=None):
        """Enable only the prompt types in `prompt_types` and keep the
        current prompt type if supported (e.g., re-initializing a model that
        supports points and boxes), otherwise select the first supported
        one. If `prompt_types` is None, enable all the prompt types.
        """
        if prompt_types is None:
            supported = list(self.promptTypeKeyToText.keys())
        else:
            if isinstance(prompt_types, str):
                prompt_types = (prompt_types,)
            supported = [
                prompt_type for prompt_type in prompt_types
                if prompt_type in self.promptTypeKeyToText
            ]
            if not supported:
                supported = ['point']

        model = self.promptTypeCombobox.model()
        for i in range(self.promptTypeCombobox.count()):
            text = self.promptTypeCombobox.itemText(i)
            key = self.promptTypeTextToKey.get(text)
            item = model.item(i) if hasattr(model, 'item') else None
            if item is not None:
                item.setEnabled(key in supported)

        if prompt_types is None:
            self.promptTypeCombobox.setDisabled(False)
            self._updatePromptTypeActions(self.promptType())
            return

        current = self.promptType()
        self.setPromptType(current if current in supported else supported[0])
        self.promptTypeCombobox.setDisabled(len(supported) == 1)

    def _setActionsVisible(self, actions, visible):
        for action in actions:
            action.setVisible(visible)

    def _updatePromptTypeActions(self, prompt_type):
        isBrushStrokes = prompt_type == 'brush_stroke'
        isBoxes = prompt_type == 'box'
        isPoints = not isBrushStrokes and not isBoxes
        if not isBrushStrokes:
            # Selecting cells is only for brush strokes
            self.selectCellsAction.setChecked(False)
        self._setActionsVisible(self._pointsOnlyActions, isPoints)
        self._setActionsVisible(
            self._pointsOrBoxesActions, not isBrushStrokes
        )
        self._setActionsVisible(self._boxesOnlyActions, isBoxes)
        self._setActionsVisible(self._brushStrokesOnlyActions, isBrushStrokes)
        self.segmentZstackAction.setVisible(
            isBrushStrokes and getattr(self, '_isZstackData', True)
        )

    def setZstackData(self, isZstack):
        """Show the "Segment z-stack" button (brush strokes) only if the
        loaded data are z-stacks."""
        self._isZstackData = bool(isZstack)
        self._updatePromptTypeActions(self.promptType())

    def emitSigClearBoxes(self):
        self.sigClearBoxes.emit(self)

    def emitSigClearBoxesOnZoom(self):
        self.sigClearBoxesOnZoom.emit(self)

    def emitSigTrain(self):
        self.sigTrain.emit(self)

    def showSegmentImageContextMenu(self, pos):
        if not self.segmentImageAction.isEnabled():
            return
        self.segmentImageContextMenu.exec(
            self.segmentImageButton.mapToGlobal(pos)
        )

    def emitSigSelectCellsToggled(self, checked):
        self.sigSelectCellsToggled.emit(self, checked)

    def emitSigSelectAllCells(self):
        self.sigSelectAllCells.emit(self)

    def emitSigSegmentImage(self):
        self.sigSegmentImage.emit(self)

    def emitSigSegmentZstack(self):
        self.sigSegmentZstack.emit(self)

    def emitSigSegmentStack(self):
        self.sigSegmentStack.emit(self)

    def emitSigClearStrokes(self):
        self.sigClearStrokes.emit(self)

    def emitSigClearStrokesOnZoom(self):
        self.sigClearStrokesOnZoom.emit(self)

    def showHelp(self):
        msg = myMessageBox(wrapText=False)
        txt = html_utils.paragraph("""
            This toolbar allows you to use <b>promptable models for 
            segmentation</b>.<br><br>
            
            To use a promptable model, first <b>select the model</b> by clicking on the 
            "Select model" button.<br>
            This will open a dialog where you can select the model to use.<br><br>
            
            After selecting the model, you can <b>view the model parameters</b> 
            by clicking on the "View model parameters" button.<br><br>
            
            To add points to the image, make sure you have points layer correctly 
            initialised. You should see controls<br>
            called "Left-click ID" and "Right-click ID".<br><br>
            
            You can <b>add points</b> for a new object by left-clicking on the image, 
            while you can add points<br>
            for the same object by right-clicking. 
            To <b>delete a point</b>, click on it again.<br><br>
            
            To change the right-click ID, 
            you can either type in the corresponding control,<br>
            or type the object id on the keyboard followed by "Enter".<br><br>
            
            To add <b>negative prompts</b> (i.e., for the background), use the 
            same action you use to delete objects<br>
            (default is middle-click on Windows and Cmd+Click on MacOS).<br><br>
            Note that you can also add object-specific negative prompts (i.e., 
            they affect only that object)<br>
            by adding the negative prompt on the newly segmented object 
            directly.<br><br>
            
            Once you are happy with the added points, click either the 
            "<b>Compute on zoomed area</b>"<br>
            button or the "<b>Compute on whole image</b>" button.<br><br>
            
            Finally, you can <b>clear all points</b> by clicking on the 
            "Clear points" button.<br><br>
            
            Note that you can also save the points by clicking on the
            "<b>Save points</b>" button to load them later and start from
            where you left.<br><br>

            <b>Boxes (e.g., micro-sam)</b><br><br>

            Some models (e.g., micro-sam) also accept <b>box prompts</b>.
            Select "Boxes" in the "Prompt type" selector and:<br><br>

            - <b>Left-click and drag</b> to draw a box around a <b>new
            object</b><br>
            - <b>Right-click and drag</b> to draw a box for the object of
            the "Right-click ID" (e.g., an object with point prompts)<br>
            - <b>Drag the border</b> of a box to move it and its
            <b>corners</b> to resize it (dragging inside a box draws a new
            box, e.g., for touching objects)<br>
            - <b>Right-click</b> on a box (without dragging) to remove it<br>
            - Press another mouse button while drawing to cancel the box<br>
            - Press <b>Ctrl+Z</b> to undo the last change to the boxes<br><br>

            Each object can have one box per z-slice (drawing another box
            replaces it). Boxes and points with the same ID are combined
            (switch prompt type to add points to a box, the box ID is set
            as "Right-click ID").<br>
            With z-stacks, draw the boxes in "single z-slice" mode. With 3D
            segmentation masks, micro-sam segments the z-slices with prompts
            and then propagates the masks to the other z-slices.<br><br>

            Then click "<b>Compute on zoomed area</b>" or "<b>Compute on
            whole image</b>" as for points.<br><br>

            <b>Brush strokes (e.g., ConvPaint)</b><br><br>

            Some models (e.g., ConvPaint) are trained from <b>brush
            strokes</b> instead of points.<br>
            When such a model is selected, the prompt type is set to
            "Brush strokes" and you can paint directly on the image:<br><br>

            - <b>Left-click and drag</b> to paint <b>foreground</b>
            (value 2, shown in red)<br>
            - <b>Right-click and drag</b> to paint <b>background</b>
            (value 1, shown in blue)<br>
            - <b>Shift+drag</b> (left or right) to <b>erase</b> brush
            strokes<br>
            - Set the radius of the brush with the "<b>Brush size</b>"
            control<br>
            - Press <b>Ctrl+Z</b> to undo the last brush stroke<br><br>

            You need both foreground and background strokes. You can paint
            on multiple frames and positions.<br>
            With 3D segmentation masks, paint in "single z-slice" mode
            (projections are display-only).<br>
            With 2D masks of z-stacks, the brush strokes of a frame belong to
            the z-slice (or z-projection) they are painted on.<br><br>

            Note that the brush strokes are <b>not meant to cover all the
            cells</b>. They simply provide some <b>example pixels</b> of
            foreground and background<br>
            that the model learns from. A few strokes on some cells and on
            the background are usually enough<br>
            (add strokes where the model makes mistakes, e.g., at the cell
            borders or between touching cells).<br><br>

            <b>Use existing segmentation masks as training data</b><br><br>

            You can also add cells of the current segmentation masks to the
            training data:<br><br>

            - Click on the "<b>Select cells</b>" button and then click on
            the cells to select (or unselect) them<br>
            - Press <b>Ctrl+A</b> (or the "<b>Select all cells</b>" button)
            to select all the cells of the current frame<br>
            - Press <b>Enter</b> (or the green tick) to add them to the
            brush strokes of the current frame:<br>
            &nbsp;&nbsp;the selected cells are added as <b>foreground</b>
            and the pixels without masks as <b>background</b><br>
            - Check "<b>Only in zoomed area</b>" to add only the cutout
            that is currently displayed<br><br>

            Make sure that all the cells in the area are segmented, because
            the pixels without masks are used as background.<br>
            Existing brush strokes are not modified, and you can undo with
            <b>Ctrl+Z</b>. With 3D segmentation masks, only the displayed
            z-slice is added.<br>
            NOTE: The more pixels you add, the slower the training (e.g.,
            use "Only in zoomed area" with large images).<br><br>

            Then use the following buttons:<br><br>

            - "<b>Segment image</b>": segment the current image and choose
            how to combine the result with the existing masks (with 3D
            masks, only the displayed z-slice)<br>
            - "<b>Segment z-stack</b>": segment all the z-slices of the
            current frame (3D masks)<br>
            - "<b>Segment stack</b>": segment a range of frames
            (existing masks of those frames are replaced)<br><br>

            The model is automatically (re-)trained before segmenting if
            it was not trained yet or if the brush strokes changed since
            the last training.<br>
            To train the model without segmenting (e.g., to re-train a
            loaded model on the current brush strokes),<br>
            <b>right-click</b> on the "Segment image" button and select
            "<b>Train only, do not segment</b>".<br><br>

            You can <b>clear the brush strokes</b> of the current
            frame (or only in the zoomed area) with the corresponding
            buttons.<br><br>

            Finally, you can <b>save the trained model</b> with the
            "<b>Save trained model</b>" button and <b>load it</b> later
            (e.g., on other data) with the "<b>Load trained model</b>"
            button.<br>
            When loading, you can also browse for a model saved somewhere
            else (e.g., a ConvPaint model trained in napari).
        """)
        msg.information(
            self, 'Promptable models help', txt
        )
        
    def emitSigClearPoints(self):
        self.sigClearPoints.emit(self)
    
    def emitSigClearPointsOnZoom(self):
        self.sigClearPointsOnZmom.emit(self)
    
    def emitSigComputeOnZoom(self):
        self.sigComputeOnZoom.emit(self)
    
    def emitSigComputeOnImage(self):
        self.sigComputeOnImage.emit(self)
    
    def selectModel(self):
        if getattr(self, '_isSelectingModel', False):
            # Model selection (or initialization) already in progress
            return

        self._isSelectingModel = True
        try:
            self._selectModel()
        finally:
            self._isSelectingModel = False

    def _selectModel(self):
        win = apps.SelectPromptableModelDialog(parent=self._parent)
        win.exec_()
        if win.cancel:
            print('Promptable model selection cancelled')
            return

        model_name = win.model_name
        print(f'Preparing promptable model {model_name}...')

        # `_model_name` (used by "View model parameters") is set by the
        # receiver once the model is initialized
        self.sigInitSelectedModel.emit(model_name)
    
    def setInitializedModel(self, init_kwargs, segment_kwargs):
        self._init_kwargs = init_kwargs
        self._segment_kwargs = segment_kwargs
    
    def viewModelParams(self):
        self.sigViewModelParams.emit(
            self._model_name,
            self._acdcPromptSegment,
            self._init_argspecs,
            self._segment_argspecs,
            self._help_url,
            self._init_kwargs,
            self._segment_kwargs,
            self
        )
    
    def emitPromptTypeChanged(self, text):
        prompt_type = self.promptTypeTextToKey.get(text, 'point')
        self._updatePromptTypeActions(prompt_type)
        self.sigPromptTypeChanged.emit(self, prompt_type)

class KeySequenceFromText(QKeySequence):
    def __init__(self, text: str):
        if isinstance(text, str):
            text = macShortcutToWindows(text)
        super().__init__(text)
        self._text = text
    
    def toString(self):
        if isinstance(self._text, str):
            return windowsShortcutToMac(self._text)
        else:
            return windowsShortcutToMac(super().toString())
    
def modifierKeyToText(modifierKey: int):
    if modifierKey == Qt.ControlModifier:
        return 'Ctrl'
    elif modifierKey == Qt.AltModifier:
        return 'Alt'
    elif modifierKey == Qt.ShiftModifier:
        return 'Shift'
    elif modifierKey == Qt.MetaModifier:
        return 'Meta'
    else:
        return ''

class TimeWidget(QGroupBox):
    sigValueChanged = Signal(object)
    
    def __init__(self, parent=None, orientation='vertical'):
        super().__init__(parent)
        
        mainLayout = QHBoxLayout()
        
        if orientation == 'vertical':
            spinboxesLayout = QVBoxLayout()
        elif orientation == 'horizontal':
            spinboxesLayout = QHBoxLayout()
        else:
            raise ValueError('orientation must be "vertical" or "horizontal"')
                
        self.signCombobox = QComboBox()
        self.signCombobox.addItems(('+', '-'))
        self.signCombobox.currentTextChanged.connect(self.emitValueChanged)
        
        mainLayout.addWidget(self.signCombobox)
        
        self.spinboxesMapper = {}
        units = ('days', 'hours', 'minutes', 'seconds')
        for unit in units:
            layout = QHBoxLayout()
            spinbox = SpinBox()
            spinbox.setMinimum(0)
            label = QLabel(unit)
            layout.addWidget(spinbox)
            layout.addWidget(label)
            spinbox.valueChanged.connect(self.emitValueChanged)
            self.spinboxesMapper[unit] = spinbox
            spinboxesLayout.addLayout(layout)
        
        mainLayout.addLayout(spinboxesLayout)
        
        self.setLayout(mainLayout)
        mainLayout.setContentsMargins(5, 5, 5, 5)
    
    def values(self):
        values = {}
        for unit, spinbox in self.spinboxesMapper.items():
            values[unit] = spinbox.value()
        
        signText = self.signCombobox.currentText()
        return values, sign_int_mapper[signText]
    
    def setValuesFromTimedelta(self, timedelta):
        total_seconds = timedelta.total_seconds()
        sign = 1 if total_seconds > 0 else -1
        days = timedelta.days
        hours, remainder = divmod(timedelta.seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        
        values = {
            'days': days, 
            'hours': hours, 
            'minutes': minutes, 
            'seconds': seconds
        }
        
        self.setValues(values, sign=sign)
    
    def timedelta(self):
        values, sign = self.values()
        return datetime.timedelta(**values)*sign
    
    def setValues(self, values: dict[str, int | float], sign=1):
        signText = '+' if sign > 0 else '-'
        self.signCombobox.setCurrentText(signText)
        for unit, value in values.items():
            spinbox = self.spinboxesMapper[unit]
            spinbox.setValue(value)
    
    def emitValueChanged(self, value):
        self.sigValueChanged.emit(self.values())

class PointsLayersToolbar(ToolBar):
    sigAddPointsLayer = Signal()
    
    def __init__(self, name='Points layers', parent=None):
        
        super().__init__(name, parent)
        
        self.guiWin = parent
        
        self.setContextMenuPolicy(Qt.PreventContextMenu)
        
        self.addPointsLayerAction = self.addButton(':addPointsLayer.svg')
        
        self.addSeparator()
        
        self.pointsLayersLabel = self.addLabel('Points layers: ')
        
        self.addPointsLayerAction.triggered.connect(
            self.emitAddPointsLayer
        )
        self.doAddPointsZslicesInterpolation = False
    
    def emitAddPointsLayer(self):
        self.sigAddPointsLayer.emit()
    
    def fromActionToDataFrame(self, action, posData, isSegm3D=False):
        df = pd.DataFrame(
            columns=['frame_i', 'Cell_ID', 'z', 'y', 'x', 'id']
        )
        frames_vals = []
        IDs = []
        zz = []
        yy = []
        xx = []
        ids = []
        pos_i = self.guiWin.pos_i
        if pos_i not in action.pointsData:
            printl('No points data for position', pos_i) # should really not happen, but its not a disaster if it does
            return df
        pointsDataPos = action.pointsData[pos_i]
        for frame_i, framePointsData in pointsDataPos.items():
            if posData.SizeZ > 1:
                for z, zSlicePointsData in framePointsData.items():
                    yyxx = zip(
                        zSlicePointsData['y'], zSlicePointsData['x']
                    )
                    for y, x in yyxx:
                        if isSegm3D:
                            ID = posData.lab[int(z), int(y), int(x)]
                        else:
                            ID = posData.lab[int(y), int(x)]
                        frames_vals.append(frame_i)
                        IDs.append(ID)
                        zz.append(z)
                        yy.append(y)
                        xx.append(x)
                    ids.extend(zSlicePointsData['id'])
            else:
                yyxx = zip(framePointsData['y'], framePointsData['x'])
                for y, x in yyxx:
                    ID = posData.lab[int(y), int(x)]
                    frames_vals.append(frame_i)
                    IDs.append(ID)
                    yy.append(y)
                    xx.append(x)
                ids.extend(framePointsData['id'])
        df['frame_i'] = frames_vals
        df['Cell_ID'] = IDs
        df['y'] = yy
        df['x'] = xx
        df['id'] = ids
        if zz:
            df['z'] = zz
        
        df = self.addPointsZslicesInterpolation(df, posData.lab, isSegm3D)
        
        return df

    def addPointsZslicesInterpolation(
            self, 
            df: pd.DataFrame, 
            lab: np.ndarray, 
            isSegm3D: bool
        ):
        if not self.doAddPointsZslicesInterpolation:
            return df
        
        if not isSegm3D:
            return df
        
        if 'z' not in df.columns:
            return df
        
        df_new_rows = []
        for (frame_i, point_id), df_id in df.groupby(['frame_i', 'id']):
            xx = df_id['x'].values
            yy = df_id['y'].values
            zz = df_id['z'].values
            
            p0, d = core.linear_fit_3d(xx, yy, zz)
            
            new_row_df = df_id.iloc[[0]].copy()
            
            z0, z1 = int(np.min(zz)), int(np.max(zz))
            for z in range(z0, z1+1):
                if z in zz:
                    continue
                
                t_int = (z - p0[2]) / d[2]
                x_new, y_new, z_new = p0 + t_int * d
                new_row_df['z'] = round(z_new)
                new_row_df['y'] = round(y_new)
                new_row_df['x'] = round(x_new)
                
                Cell_ID = lab[
                    int(round(z_new)),
                    int(round(y_new)),
                    int(round(x_new))
                ]
                new_row_df['Cell_ID'] = Cell_ID
                
                df_new_rows.append(new_row_df.copy())
        
        if not df_new_rows:
            return df
        
        df_new = pd.concat(df_new_rows, ignore_index=True)
        df = pd.concat([df, df_new], ignore_index=True)
        df = df.sort_values(by=['frame_i', 'id', 'z']).reset_index(drop=True)
        
        return df

class PromptableModelPointsLayerToolbar(PointsLayersToolbar):
    def __init__(self, name='Promptable model points layers', parent=None):
        super().__init__(name, parent=parent)
        
        self.isPointsLayerInit = False
        
        self.addPointsLayerAction.setDisabled(True)
        self.addPointsLayerAction.setVisible(False)
    
    def pointsLayerDf(self, posData, isSegm3D=False):
        for action in self.actions()[1:]:
            if not hasattr(action, 'button'):
                continue
            
            df = self.fromActionToDataFrame(
                action, posData, isSegm3D=isSegm3D
            )
            return df
    
    def scatterItem(self):
        for action in self.actions()[1:]:
            if not hasattr(action, 'button'):
                continue
            
            return action.scatterItem

class RectItem(pg.GraphicsObject):
    def __init__(self, rect, pen=None, brush=(255, 0, 0, 100), parent=None):
        super().__init__(parent)
        self._rect = rect
        self._pen = pg.mkPen(pen)
        self._brush = pg.mkBrush(brush)
        self.picture = QPicture()
        self._generate_picture()

    def setColor(self, color):
        rgba = matplotlib.colors.to_rgba(color, alpha=100/255)
        rgba = [round(c*255) for c in rgba]
        self._brush = pg.mkBrush(rgba)
        self._generate_picture()
        self.update()
    
    def setRect(self, x, y, width, height):
        self._rect = QRectF(x, y, width, height)
        self._generate_picture()
        self.update()
    
    def setQRect(self, qrect):
        self._rect = qrect
        self._generate_picture()
        self.update()
    
    @property
    def rect(self):
        return self._rect

    def _generate_picture(self):
        painter = QPainter(self.picture)
        painter.setPen(self._pen)
        painter.setBrush(self._brush)
        painter.drawRect(self._rect)
        painter.end()

    def paint(self, painter, option, widget=None):
        painter.drawPicture(0, 0, self.picture)

    def boundingRect(self):
        return QRectF(self.picture.boundingRect())

def get_min_width_for_no_scrollbar(list_widget: QListWidget) -> int:
    """
    Calculate the minimum width needed for the QListWidget
    so that the horizontal scrollbar will not be required.
    """
    font_metrics = QFontMetrics(list_widget.font())
    max_width = 0

    for i in range(list_widget.count()):
        item = list_widget.item(i)
        text_width = font_metrics.horizontalAdvance(item.text())
        max_width = max(max_width, text_width)

    # Add padding for icon, scrollbar margin, and frame
    padding = 30  # Adjust as needed (depends on style and icons)
    return max_width + padding

class OverlayToolbar(ToolBar):
    sigSetTranspacency = Signal(bool)
    sigSetSingleChannel = Signal(bool)
    # The user clicked an overlay mode (true transparency or alpha-encoded
    # intensity), emitted after both check states were updated. Not emitted
    # when code changes them (e.g., `setTransparent` to export images).
    sigModesClicked = Signal()

    def __init__(self, name='Overlay tools', parent=None):
        
        super().__init__(name, parent)
        
        self.guiWin = parent
        
        self.setContextMenuPolicy(Qt.PreventContextMenu)
        
        self.addSeparator()
        
        self.transparencyCheckbox = self.addCheckBox(
            text='True transparency (RGBA composite)'
        )
        
        self.transparencyCheckbox.setToolTip(
            'Activate to hierarchically blend channels using\n'
            'relative weights derived from the scrollbars.\n\n'
            'Each scrollbar controls the balance between adjacent channels, allowing\n'
            'you to fine-tune their contributions to the final blended image.'
        )

        self.alphaEncodedIntensityCheckbox = self.addCheckBox(
            text='Alpha-encoded intensity (RGBA composite)'
        )
        self.alphaEncodedIntensityCheckbox.setToolTip(
            'Activate to encode pixel intensity as alpha transparency: pixels\n'
            'with zero intensity are fully transparent, 50% intensity\n'
            'corresponds to 50% opacity, and maximum intensity is fully opaque.\n\n'
            'This allows low-intensity regions to appear transparent and\n'
            'creates the perception of seeing through these regions.'
        )
        
        self.addSeparator()
        
        self.singleChannelCheckbox = self.addCheckBox(
            text='Single channel'
        )
        
        self.singleChannelCheckbox.setToolTip(
            'When single channel mode is activated, selecting a\n'
            'channel will display only that channel in the overlay.'
        )
        
        self.transparencyCheckbox.toggled.connect(self.transparencyToggled)
        self.singleChannelCheckbox.toggled.connect(
            self.sigSetSingleChannel.emit
        )
        self.alphaEncodedIntensityCheckbox.toggled.connect(
            self.alphaEncodedIntensityToggled)
        # `clicked` comes after `toggled` (partner checkbox already updated)
        self.transparencyCheckbox.clicked.connect(self.emitModesClicked)
        self.alphaEncodedIntensityCheckbox.clicked.connect(
            self.emitModesClicked
        )

    def emitModesClicked(self, checked=False):
        self.sigModesClicked.emit()

    def setModesChecked(self, transparent=False, alphaEncoded=False):
        """Check the overlay modes without emitting any signal, e.g., to
        restore the check states saved by the user before the overlay is
        on (the host applies them when the overlay is turned on).
        Alpha-encoded intensity implies true transparency, as when clicked.
        """
        states = (
            (self.transparencyCheckbox, transparent or alphaEncoded),
            (self.alphaEncodedIntensityCheckbox, alphaEncoded),
        )
        for checkbox, checked in states:
            wasBlocked = checkbox.blockSignals(True)
            checkbox.setChecked(bool(checked))
            checkbox.blockSignals(wasBlocked)

    def alphaEncodedIntensityToggled(self, checked):
        if checked:
            self.transparencyCheckbox.blockSignals(True)
            self.transparencyCheckbox.setChecked(True)
            self.transparencyCheckbox.blockSignals(False)
        transp_checked = self.transparencyCheckbox.isChecked()
        self.sigSetTranspacency.emit(transp_checked)
        
    def transparencyToggled(self, checked):
        if not checked:
            self.alphaEncodedIntensityCheckbox.blockSignals(True)
            self.alphaEncodedIntensityCheckbox.setChecked(False)
            self.alphaEncodedIntensityCheckbox.blockSignals(False)
        
        self.sigSetTranspacency.emit(checked)
    
    def setTransparent(self, transparent: bool):
        self.transparencyCheckbox.setChecked(transparent)
    
    def isTransparent(self):
        return self.transparencyCheckbox.isChecked()
    
    def isSingleChannel(self):
        return self.singleChannelCheckbox.isChecked()
    
    def isAlphaEncodedIntensity(self):
        return self.alphaEncodedIntensityCheckbox.isChecked()

class OverlayChannelToolButton(GradientToolButton):
    def __init__(
            self, 
            channel_name: str, 
            lut_item: myHistogramLUTitem, 
            shortcut='0',
            parent=None,
        ):
        super().__init__(
            colors=lut_item.gradient.getLookupTable(256), 
            parent=parent
        )
        self._channel_name = channel_name
        
        lut_item.sigGradientChanged.connect(self.updateColors)
        
        self.setToolTip(
            f'Show/hide "{channel_name}" channel\n\n'
            f'Shortcut: {shortcut}'
        )
        
        self.setCheckable(True)
    
    def channelName(self):
        return self._channel_name
    
    def updateColors(self, lut_item):
        colors = lut_item.gradient.getLookupTable(256)
        self._qcolors = [pg.mkColor(c) for c in colors]
        self.update()
    
    def setVisible(self, visible: bool):
        super().setVisible(visible)
        if not hasattr(self, 'action'):
            return
        
        self.action.setVisible(visible)

class YeazV2SelectModelNameCombobox(ComboBox):
    sigValueChanged = Signal(str)
    
    def __init__(
            self, *args, 
            custom_select_item_text='Select custom weights file...', 
            **kwargs
        ):
        super().__init__(*args, **kwargs)
        self._csi_text = custom_select_item_text
        self.sigTextChanged.connect(self.onTextChanged)
        self.initItems()
    
    def initItems(self):
        from cellacdc.models._yeaz_v2_weights import load_models_filepath
        models_name, models_name_filepath_mapper = load_models_filepath()
        self.addItems(models_name)
    
    def onTextChanged(self, text):
        if text != self._csi_text:
            return
        
        start_dir = myutils.getMostRecentPath()
        model_filepath = qtpy.compat.getopenfilename(
            parent=self, 
            caption='Select YeaZ weights file', 
            filters='All Files (*)',
            basedir=start_dir
        )[0]
        if not model_filepath:
            self.setCurrentIndex(0)
            return
        
        msg = html_utils.paragraph(f"""
        Insert a <b>name</b> for the following YeaZ model:<br><br>
        <code>{model_filepath}</code><br>
        """)
        modelNameWindow = apps.QLineEditDialog(
            title='Insert a name for the model',
            msg=msg,
            allowEmpty=False,
            parent=self
        )
        modelNameWindow.exec_()
        if modelNameWindow.cancel:
            self.setCurrentIndex(0)
            return

        model_name = modelNameWindow.enteredValue
        
        from cellacdc.models._yeaz_v2_weights import add_model_filepath
        add_model_filepath(model_name, model_filepath)
        
        self.addItem(model_name)
        self.setCurrentText(model_name)
        
        print(
            'YeaZ_v2 model added!\n\n'
            f'  * Name: {model_name}\n'
            f'  * File path: {model_filepath}\n'
        )
    
    def addItem(self, item):
        idx = self.count() - 1
        self.insertItem(idx, item)
    
    def addItems(self, items):
        super().clear()
        super().addItems(items)
        super().addItem(self._csi_text)
        idx = len(items)
        font = self.font()
        font.setItalic(True)
        self.setItemData(idx, font, Qt.FontRole)
    
    def setValue(self, value: str):
        self.setCurrentText(value)
    
    def value(self, *args):
        return self.currentText()


class HighlightedIDToolbar(ToolBar):
    sigIDChanged = Signal(int)
    
    def __init__(self, name='Highlighted ID', parent=None):
        
        super().__init__(name, parent)
        
        self.spinbox = self.addSpinBox('Highlighted ID: ')
        self.spinbox.valueChanged.connect(self.emitSigIDChanged)
        
        self.addSeparator()
    
    def emitSigIDChanged(self, *args, **kwargs):
        self.sigIDChanged.emit(self.spinbox.value())
    
    def setIDNoSignals(self, ID: int):
        self.spinbox.blockSignals(True)
        self.spinbox.setValue(ID)
        self.spinbox.blockSignals(False)
        
        
class AutoSaveIntervalWidget(QWidget):
    sigValueChanged = Signal(float, str)
    
    def __init__(self, parent=None):
        super().__init__(parent)
        
        layout = QHBoxLayout()
        
        autoSaveIntervalTooltip = (
            'Autosave every minutes or frames specified here.'
        )
        
        self.setToolTip(autoSaveIntervalTooltip)
        
        self.spinbox = DoubleSpinBox()
        self.spinbox.setMinimum(0)
        self.spinbox.setValue(2)
        self.spinbox.setDecimals(2)
        self.spinbox.setSingleStep(1.0)
        
        layout.addWidget(self.spinbox)
        
        self.unitCombobox = ComboBox()
        self.unitCombobox.addItems(['minutes', 'frames'])
        layout.addWidget(self.unitCombobox)
        
        layout.setStretch(0, 1)
        layout.setStretch(1, 0)
        layout.setContentsMargins(5, 0, 5, 0)
    
        self.setLayout(layout)
        
        self.spinbox.sigValueChanged.connect(self.emitSigValueChanged)
        self.unitCombobox.sigTextChanged.connect(self.emitSigValueChanged)
    
    def emitSigValueChanged(self, *args, **kwargs):
        self.sigValueChanged.emit(
            self.spinbox.value(), 
            self.unitCombobox.currentText()
        )

class CheckableWidget(QWidget):
    def __init__(self, widget, valueGetterName='value', parent=None):
        super().__init__(parent)
        
        self.widget = widget
        self.valueGetterName = valueGetterName
        
        widget.setDisabled(True)
        
        layout = QHBoxLayout()
        
        layout.addWidget(widget)
        
        self.checkbox = QCheckBox('Activate')
        self.checkbox.toggled.connect(self.setWidgetEnabled)
        
        layout.addSpacing(5)
        layout.addWidget(self.checkbox)
        
        layout.setContentsMargins(5, 0, 5, 0)

        
        self.setLayout(layout)
    
    def setWidgetEnabled(self, checked):
        self.widget.setDisabled(not checked)
    
    def value(self):
        if not self.checkbox.isChecked():
            return
        
        return getattr(self.widget, self.valueGetterName)()
    
    
class WandControlsToolbar(ToolBar):    
    def __init__(self, name='Magic wand controls', parent=None):
        super().__init__(name, parent)
        
        self.toleranceSpinbox = self.addSpinBox('Tolerance [%]: ')
        self.toleranceSpinbox.setMinimum(0)
        self.toleranceSpinbox.setMaximum(100)
        self.toleranceSpinbox.setValue(5)
        self.toleranceSpinbox.setToolTip(
            'The tolerance is calculated as a percentage of the minimum-maximum '
            'pixel values range of the loaded dataset.\n\n'
            'If tolerance is greater than 0, the pixels adjacent to the added '
            'pixels with value within +- tolerance will be considered part of '
            'the object.'
        )
        self.addLabel(r'% of min-max intensity range ')
        
        self.addSeparator()
        
        self.autoFillHolesCheckbox = self.addCheckBox(
            'Auto-fill holes'
        )
        
        self.addSeparator()
        
        self.useConvexHullCheckbox = self.addCheckBox(
            'Use convex hull mask'
        )
        
        self.addSeparator()
    
class warnVisualCppRequired(myMessageBox):
    def __init__(self, pkg_name='javabridge', parent=None):
        super().__init__(parent)
        self.screenShotWin = None

        self.setIcon(iconName='SP_MessageBoxWarning')
        self.setWindowTitle(f'Installation of {pkg_name} info')
        txt = html_utils.paragraph(f"""
            Installation of {pkg_name} on Windows requires
            Microsoft Visual C++ 14.0 or higher.<br><br>
            Cell-ACDC will anyway try to install {pkg_name} now.<br><br>
            If the installation fails, please <b>close Cell-ACDC</b>,
            then download and install <b>"Microsoft C++ Build Tools"</b>
            from the link below
            before trying this module again.<br><br>
            <a href='https://visualstudio.microsoft.com/visual-cpp-build-tools/'>
                https://visualstudio.microsoft.com/visual-cpp-build-tools/
            </a><br><br>
            <b>IMPORTANT</b>: when installing "Microsoft C++ Build Tools"
            make sure to select <b>"Desktop development with C++"</b>.
            Click "See the screenshot" for more details.
        """)
        seeScreenshotButton = QPushButton('See screenshot...')
        okButton = okPushButton('Ok')
        okButton = self.addButton('Ok')
        okButton.disconnect()
        okButton.clicked.connect(self.ok_cb)
        self.addButton(seeScreenshotButton)
        seeScreenshotButton.disconnect()
        seeScreenshotButton.clicked.connect(
            self.viewScreenshot
        )
        self.addCancelButton(connect=True)
        self.addText(txt)

    def ok_cb(self):
        self.cancel = False
        self.close()
    
    def viewScreenshot(self, checked=False):
        self.screenShotWin = view_visualcpp_screenshot(self)
        self.screenShotWin.show()

    def closeEvent(self, event):
        if self.screenShotWin is not None:
            self.screenShotWin.close()
            
        return super().closeEvent(event)
    
    
class MultiPickListWidget(QWidget):
    """Generic list widget with multi-pick (repeated-selection) support.

    Each pickable row shows ``-  count  +`` controls.  Left-clicking adds
    one instance; right-clicking or Ctrl+left-click removes one.  The same
    item can appear multiple times in :attr:`selectionSequence`.

    Parameters
    ----------
    items:
        Initial list of item labels.
    excludedItems:
        Labels that are shown in the list but *not* given +/- controls
        (e.g. placeholder entries like "Add custom model…").  Click events
        on these are silently ignored.
    parent:
        Optional parent widget.
    """

    sigSelectionChanged = Signal(list)  # emits selectionSequence on every change

    def __init__(self, items=None, excludedItems=None, parent=None):
        super().__init__(parent)

        self._excludedItems = set(excludedItems or [])
        self._itemsMap = {}          # label → QListWidgetItem
        self._countMap = defaultdict(int)
        self._countLabelMap = {}
        self.selectionSequence = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.listBox = listWidget(isMultipleSelection=False)
        self.listBox.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)

        for label in (items or []):
            self._addListItem(label)

        if self._itemsMap:
            self.listBox.setCurrentRow(0)

        self.listBox.itemClicked.connect(self._onItemClicked)
        self.listBox.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.listBox.customContextMenuRequested.connect(self._onRightClick)

        # self.listBox.setStyleSheet(LISTWIDGET_STYLESHEET)
        # self.setStyleSheet(LISTWIDGET_STYLESHEET)
        layout.addWidget(self.listBox)
        

    @property
    def itemsMap(self):
        """Dict mapping label → QListWidgetItem for all pickable items."""
        return dict(self._itemsMap)

    def currentItemName(self):
        """Return the label of the currently highlighted item, or ``None``."""
        item = self.listBox.currentItem()
        return item.text() if item is not None else None

    def addSelection(self, label):
        """Add one instance of *label* to the selection."""
        if label not in self._itemsMap:
            return
        self.selectionSequence.append(label)
        self._countMap[label] += 1
        self._updateCountLabel(label)
        self.listBox.setCurrentItem(self._itemsMap[label])
        self.sigSelectionChanged.emit(list(self.selectionSequence))

    def removeSelection(self, label):
        """Remove the last instance of *label* from the selection."""
        if self._countMap.get(label, 0) <= 0:
            return
        for i in range(len(self.selectionSequence) - 1, -1, -1):
            if self.selectionSequence[i] == label:
                self.selectionSequence.pop(i)
                break
        self._countMap[label] = max(0, self._countMap[label] - 1)
        self._updateCountLabel(label)
        self.sigSelectionChanged.emit(list(self.selectionSequence))

    def resetSelection(self):
        """Clear all selections and reset all counters to zero."""
        self.selectionSequence = []
        self._countMap = defaultdict(int)
        for label in self._countLabelMap:
            self._updateCountLabel(label)
        self.sigSelectionChanged.emit([])

    def setSelectionFromList(self, labels):
        """Set the selection to *labels* (duplicates supported)."""
        self.resetSelection()
        for label in labels:
            self.addSelection(label)

    def registerItem(self, label, insertBeforeLabel=None):
        """Dynamically add a new pickable item.

        Parameters
        ----------
        label:
            Text for the new item.
        insertBeforeLabel:
            If given, insert the new item immediately before this label.
            If not found or not given, the item is appended.

        Returns the created ``QListWidgetItem``.
        """
        if label in self._itemsMap:
            return self._itemsMap[label]

        item = QListWidgetItem(label)

        if insertBeforeLabel is not None:
            target = self._itemsMap.get(insertBeforeLabel)
            if target is None:
                for row in range(self.listBox.count()):
                    row_item = self.listBox.item(row)
                    if row_item is not None and row_item.text() == insertBeforeLabel:
                        target = row_item
                        break
            if target is not None:
                row = self.listBox.row(target)
                self.listBox.insertItem(row, item)
            else:
                self.listBox.addItem(item)
        else:
            self.listBox.addItem(item)

        self._itemsMap[label] = item
        self._addCounterWidget(label, item)
        return item

    def _addListItem(self, label):
        """Create a QListWidgetItem and, if pickable, attach a counter widget."""
        item = QListWidgetItem(label)
        self.listBox.addItem(item)
        if label not in self._excludedItems:
            self._itemsMap[label] = item
            self._addCounterWidget(label, item)

    def _addCounterWidget(self, label, item):
        rowWidget = QWidget()
        rowLayout = QHBoxLayout(rowWidget)
        rowLayout.setContentsMargins(4, 0, 4, 0)
        rowLayout.setSpacing(6)

        nameLabelPlaceholder = QSpacerItem(2, 0)
        minusBtn = QPushButton('-')
        plusBtn = QPushButton('+')
        countLabel = QLabel(str(self._countMap.get(label, 0)))

        minusBtn.setFixedWidth(24)
        plusBtn.setFixedWidth(24)
        countLabel.setMinimumWidth(20)
        countLabel.setAlignment(Qt.AlignCenter)

        minusBtn.clicked.connect(lambda _, lbl=label: self.removeSelection(lbl))
        plusBtn.clicked.connect(lambda _, lbl=label: self.addSelection(lbl))

        rowLayout.addItem(nameLabelPlaceholder)
        rowLayout.addStretch(1)
        rowLayout.addWidget(minusBtn)
        rowLayout.addWidget(countLabel)
        rowLayout.addWidget(plusBtn)

        self._countLabelMap[label] = countLabel
        self._updateCountLabel(label)
        self.listBox.setItemWidget(item, rowWidget)

    def _updateCountLabel(self, label):
        lbl = self._countLabelMap.get(label)
        if lbl is not None:
            count = self._countMap.get(label, 0)
            lbl.setText(str(count))
            if count <= 0:
                lbl.setStyleSheet('color: gray;')
            else:
                lbl.setStyleSheet('')

    def _onItemClicked(self, item):
        label = item.text()
        if label in self._excludedItems:
            return
        modifiers = QApplication.keyboardModifiers()
        if modifiers & Qt.ControlModifier:
            self.removeSelection(label)
        else:
            self.addSelection(label)

    def _onRightClick(self, pos):
        item = self.listBox.itemAt(pos)
        if item is None:
            return
        label = item.text()
        if label in self._excludedItems:
            return
        self.removeSelection(label)


class ModelSelectionWidget(QWidget):
    """List widget for selecting segmentation models.

    Thin wrapper around :class:`MultiPickListWidget` that populates the list
    with the installed models and adds a special "Add custom model…" entry.

    ``sigSelectionChanged`` and ``selectionSequence`` are proxied from the
    underlying :class:`MultiPickListWidget`.
    """

    _ADD_CUSTOM = 'Add custom model...'

    sigSelectionChanged = Signal(list)

    def __init__(self, parent=None, customFirst='', allowMultiSelection=False):
        super().__init__(parent)

        self.allowMultiSelection = allowMultiSelection

        models = myutils.get_list_of_models()
        if customFirst:
            try:
                models.insert(0, models.pop(models.index(customFirst)))
            except ValueError:
                pass

        items = models + [self._ADD_CUSTOM]

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        if allowMultiSelection:
            items = models
            self._picker = MultiPickListWidget(
                items=items,
                excludedItems=[self._ADD_CUSTOM],
                parent=self,
            )
            self._picker.listBox.setFont(font)
            self._picker.sigSelectionChanged.connect(self.sigSelectionChanged)
            self.listBox = self._picker.listBox
            layout.addWidget(self._picker)
        else:
            self.listBox = listWidget(isMultipleSelection=False)
            self.listBox.setFont(font)
            self.listBox.addItems(models)
            add_item = QListWidgetItem(self._ADD_CUSTOM)
            add_item.setFont(fonts.italicFont)
            self.listBox.addItem(add_item)
            self.listBox.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
            self.listBox.setCurrentRow(0)
            self._picker = None
            layout.addWidget(self.listBox)

    # ------------------------------------------------------------------
    # Proxy helpers (multi-selection mode only)
    # ------------------------------------------------------------------

    @property
    def selectionSequence(self):
        return self._picker.selectionSequence if self._picker is not None else []

    @property
    def modelItemsMap(self):
        return self._picker.itemsMap if self._picker is not None else {}

    def currentModelName(self):
        if self._picker is not None:
            return self._picker.currentItemName()
        item = self.listBox.currentItem()
        return item.text() if item is not None else None

    def addModelSelection(self, name):
        if self._picker is not None:
            self._picker.addSelection(name)

    def removeModelSelection(self, name):
        if self._picker is not None:
            self._picker.removeSelection(name)

    def resetSelectionSequence(self):
        if self._picker is not None:
            self._picker.resetSelection()

    def setSelectionFromList(self, models):
        if self._picker is not None:
            self._picker.setSelectionFromList(models)

    def registerCustomModel(self, model_name):
        """Add a newly registered custom model and return its item."""
        if self._picker is not None:
            return self._picker.registerItem(
                model_name, insertBeforeLabel=self._ADD_CUSTOM
            )
        item = QListWidgetItem(model_name)
        self.listBox.insertItem(self.listBox.count() - 1, item)
        return item


class PointsLayerContextMenu(QMenu):
    sigEditProperties = Signal()
    sigRemove = Signal()
    
    def __init__(self, parent=None):
        super().__init__(parent)
        
        editPropertiesAction = QAction('Edit properties...', self)
        self.addAction(editPropertiesAction)
        
        self.addSeparator()
        
        removeAction =  QAction('Remove points layer', self)
        self.addAction(removeAction)
        
        editPropertiesAction.triggered.connect(self.emitSigEditProperties)
        removeAction.triggered.connect(self.emitSigRemoveAction)
    
    def emitSigEditProperties(self):
        self.sigEditProperties.emit()
    
    def emitSigRemoveAction(self):
        self.sigRemove.emit()
        
class DummyWidget:
    def __init__(self, *args, **kwargs):
        pass
    
    def setValue(self, *args, **kwargs):
        pass
    
    def setText(self, *args, **kwargs):
        pass
    
    def text(self):
        return
    
    def value(self):
        return
    
class FadingTrackItem(pg.GraphicsObject):
    def __init__(self, points, frames, color=(255, 100, 0), n_fade=15,
                 max_width=4, min_width=1, max_alpha=255, min_alpha=20):
        super().__init__()
        self.points = points
        self.frames = frames
        self.color = color
        self.n_fade = max(n_fade, 1)
        self.max_width, self.min_width = max_width, min_width
        self.max_alpha, self.min_alpha = max_alpha, min_alpha
        self._generate_picture()

    def _generate_picture(self):
        self.picture = QPicture()
        painter = QPainter(self.picture)
        n = len(self.points)
        if n < 2:
            painter.end()
            return

        head_frame = self.frames[-1]  # most recent frame in this track
        point_cache = {}
        pen_cache = {}

        for i in range(n - 1):
            f0, f1 = self.frames[i], self.frames[i + 1]
            if f1 - f0 > 1:
                # gap in tracking -- don't draw a line across it
                continue

            dist_from_head = head_frame - f1
            frac = max(0.0, 1.0 - dist_from_head / self.n_fade)

            alpha = int(self.min_alpha + frac * (self.max_alpha - self.min_alpha))
            width = self.min_width + frac * (self.max_width - self.min_width)

            pen_key = (alpha, width)
            pen = pen_cache.get(pen_key)
            if pen is None:
                pen = QPen(QColor(*self.color, alpha))
                pen.setWidthF(width)
                pen.setCapStyle(Qt.RoundCap)
                pen_cache[pen_key] = pen
            painter.setPen(pen)

            x0, y0 = self.points[i]
            x1, y1 = self.points[i + 1]
            p0_key = (x0, y0)
            p1_key = (x1, y1)
            p0 = point_cache.get(p0_key)
            if p0 is None:
                p0 = QPointF(x0, y0)
                point_cache[p0_key] = p0
            p1 = point_cache.get(p1_key)
            if p1 is None:
                p1 = QPointF(x1, y1)
                point_cache[p1_key] = p1
            painter.drawLine(p0, p1)
        painter.end()

    def paint(self, painter, *args):
        painter.drawPicture(0, 0, self.picture)

    def boundingRect(self):
        if not self.points:
            return QRectF()
        xs = [p[0] for p in self.points]
        ys = [p[1] for p in self.points]
        return QRectF(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))
    
class GuiCentralWidget(QWidget):
    def __init__(self, parent=None, *args):
        super().__init__(parent, *args)

class ButtonSearchCompleter(QSortFilterProxyModel):
    """Filter model rows using configurable name and tooltip roles."""

    SEARCH_NAME_ROLE = Qt.UserRole + 3
    SYNONYMS_ROLE = Qt.UserRole + 4
    PRIORITY_ROLE = Qt.UserRole + 5
    SECONDARY_NAME_ROLE = Qt.UserRole + 1
    TOOLTIP_ROLE = Qt.UserRole

    def __init__(self, parent=None, searchRoles=None, tooltipRole=TOOLTIP_ROLE):
        super().__init__(parent)
        if searchRoles is None:
            searchRoles = (
                self.SEARCH_NAME_ROLE,
                self.SECONDARY_NAME_ROLE,
                self.SYNONYMS_ROLE,
            )
        self.searchRoles = tuple(searchRoles)
        self.tooltipRole = tooltipRole
        self._filterText = ''
        self.FUZZY_THRESHOLD = 0.5
        self._scoreCache = {}
        self._similarityCache = {}

    def setFilterText(self, text):
        self._filterText = text.strip().casefold()
        self.refresh()

    def refresh(self):
        """Clear query-local caches and re-apply filtering and sorting."""
        self._scoreCache.clear()
        self._similarityCache.clear()
        # self.invalidateFilter()
        self.invalidate()
        
    def _getScore(self, index):
        cache_key = (index.row(), self._filterText)
        score = self._scoreCache.get(cache_key)
        if score is None:
            score = self._matchScore(index)
            self._scoreCache[cache_key] = score
        return score

    def lessThan(self, left, right):
        left_score = self._getScore(left)
        right_score = self._getScore(right)
        
        primary_left, secondary_left = left_score
        primary_right, secondary_right = right_score
        
        if primary_left != primary_right:
            return primary_left < primary_right
        
        if secondary_left != secondary_right:
            return secondary_left < secondary_right
        
        return left.row() < right.row()

    def filterAcceptsRow(self, source_row, source_parent):
        if not self._filterText:
            return True
        
        index = self.sourceModel().index(source_row, 0, source_parent)
        score = self._getScore(index)
        return score[0] < 7
    
    def _matchScore(self, index):
        if index.data(self.PRIORITY_ROLE):
            return -1, 0

        names = []
        for role in self.searchRoles:
            value = index.data(role)
            values = value if isinstance(value, (list, tuple, set)) else (value,)
            names.extend(
                str(name).strip().casefold()
                for name in values
                if name is not None and str(name).strip()
            )

        if any(name == self._filterText for name in names):
            return 0, 0
        if any(name.startswith(self._filterText) for name in names):
            return 1, 0
        if any(self._filterText in name for name in names):
            return 2, 0

        best_similarity = max((self._similarity(name) for name in names), default=0.0)
        if best_similarity >= self.FUZZY_THRESHOLD:
            return 3, -best_similarity

        tooltip = ''
        if self.tooltipRole is not None:
            tooltip = index.data(self.tooltipRole) or ''
            tooltip = str(tooltip).casefold()
        if tooltip.startswith(self._filterText):
            return 4, 0
        if self._filterText in tooltip:
            return 5, 0

        tooltip_similarity = self._similarity(tooltip)
        if tooltip_similarity >= self.FUZZY_THRESHOLD:
            return 6, -tooltip_similarity

        return 7, 0

    def _similarity(self, text):
        cache_key = (text, self.FUZZY_THRESHOLD)
        similarity = self._similarityCache.get(cache_key)
        if similarity is None:
            similarity = _fuzzySearchSimilarity(
                self._filterText, text, self.FUZZY_THRESHOLD
            )
            self._similarityCache[cache_key] = similarity
        return similarity


class MeasurementTreeModel(QStandardItemModel):
    """Shared measurement hierarchy with selectable/checkable leaves only."""

    def populate(self, dataframe, channels=(), checkable=False):
        self.clear()
        nodes = {(): self.invisibleRootItem()}
        for path, columns in measurements.measurement_column_groups(dataframe, channels):
            for depth in range(1, len(path)+1):
                prefix = path[:depth]
                if prefix not in nodes:
                    group = QStandardItem(prefix[-1])
                    group.setFlags(Qt.ItemIsEnabled)
                    nodes[prefix[:-1]].appendRow(group)
                    nodes[prefix] = group
            for column in columns:
                item = QStandardItem(column)
                item.setEditable(False)
                item.setCheckable(checkable)
                item.setData(column, ButtonSearchCompleter.SEARCH_NAME_ROLE)
                nodes[path].appendRow(item)

    def measurementItems(self, parent=None):
        if parent is None:
            parent = self.invisibleRootItem()
        for row in range(parent.rowCount()):
            item = parent.child(row)
            if item.hasChildren():
                yield from self.measurementItems(item)
            else:
                yield item


class MeasurementTreeSearchProxy(ButtonSearchCompleter):
    """Keep ancestors of fuzzy-matched measurement leaves visible."""

    def __init__(self, parent=None):
        super().__init__(
            parent, searchRoles=(self.SEARCH_NAME_ROLE,), tooltipRole=None
        )
        self.setRecursiveFilteringEnabled(True)
        self.setDynamicSortFilter(True)
        self.sort(0, Qt.AscendingOrder)

    def _getScore(self, index):
        # Sibling row numbers repeat across tree branches.
        key = (index, self._filterText)
        if key not in self._scoreCache:
            self._scoreCache[key] = self._matchScore(index)
        return self._scoreCache[key]

    def filterAcceptsRow(self, source_row, source_parent):
        index = self.sourceModel().index(source_row, 0, source_parent)
        if self._filterText and self.sourceModel().hasChildren(index):
            return False
        return super().filterAcceptsRow(source_row, source_parent)

    def lessThan(self, left, right):
        if self.sourceModel().hasChildren(left) or self.sourceModel().hasChildren(right):
            return left.row() < right.row()
        return super().lessThan(left, right)


def _fuzzySearchSimilarity(query, text, minimum_similarity=0.0):
    """Return the best partial ratio, or zero below the requested minimum."""
    if not query or not text:
        return 0.0

    query_length = len(query)
    candidate_length = min(query_length, len(text))
    if (
            2.0 * candidate_length / (query_length + candidate_length)
            < minimum_similarity
        ):
        return 0.0

    matcher = SequenceMatcher(None, query, text)
    blocks = matcher.get_matching_blocks()
    best_ratio = 0.0
    seen_starts = set()
    for query_start, text_start, _ in blocks:
        start = max(text_start - query_start, 0)
        if start in seen_starts:
            continue
        seen_starts.add(start)
        candidate = text[start:start + query_length]
        matcher.set_seq2(candidate)
        # These upper bounds cannot discard a qualifying or better match.
        lower_bound = max(minimum_similarity, best_ratio)
        if matcher.real_quick_ratio() < lower_bound:
            continue
        if matcher.quick_ratio() < lower_bound:
            continue
        ratio = matcher.ratio()
        best_ratio = max(best_ratio, ratio)
        if best_ratio == 1.0:
            break
    return best_ratio if best_ratio >= minimum_similarity else 0.0


def _searchSynonyms():
    synonyms = [
        ('Segm.', 'Segmentation'),
        ('Edit', 'Change'),
        ('ID', 'IDs'),
        ('ID', 'cell'),
        ('ID', 'object'),
        ('bkgr', 'background'),
    ]
    return synonyms + [(synonym, phrase) for phrase, synonym in synonyms]


def _matchesSearchText(query, text):
    """Match checkbox labels literally, including synonym substitutions."""
    query = query.strip().casefold()
    if not query:
        return False

    text = text.casefold()
    query_variants = [query]
    for phrase, synonym in _searchSynonyms():
        phrase = phrase.casefold()
        if phrase in query:
            query_variants.append(query.replace(phrase, synonym.casefold()))

    for query_variant in query_variants:
        if query_variant in text:
            return True
    return False


def _normalizeSearchText(text):
    """Case-fold text and remove non-alphanumeric search separators."""
    return ''.join(
        character.casefold()
        for character in text
        if character.isalnum()
    )


def _searchHighlightRanges(query, text, threshold=0.5):
    """Return display-text ranges for exact or fuzzy search matches."""
    normalized_query = _normalizeSearchText(query)
    if not normalized_query:
        return []

    normalized_text = []
    source_positions = []
    for position, character in enumerate(text):
        if not character.isalnum():
            continue
        folded = character.casefold()
        normalized_text.extend(folded)
        source_positions.extend([position] * len(folded))
    normalized_text = ''.join(normalized_text)
    if not normalized_text:
        return []

    def source_ranges(start, end):
        ranges = []
        for position in source_positions[start:end]:
            if ranges and position <= ranges[-1][1]:
                ranges[-1] = (ranges[-1][0], position + 1)
            else:
                ranges.append((position, position + 1))
        return ranges

    match_start = normalized_text.find(normalized_query)
    if match_start >= 0:
        return source_ranges(
            match_start, match_start + len(normalized_query)
        )

    matcher = SequenceMatcher(None, normalized_query, normalized_text)
    best_ratio = threshold
    best_start = None
    for query_start, text_start, _ in matcher.get_matching_blocks():
        candidate_start = max(text_start - query_start, 0)
        candidate = normalized_text[
            candidate_start:candidate_start + len(normalized_query)
        ]
        ratio = SequenceMatcher(None, normalized_query, candidate).ratio()
        if ratio >= best_ratio and (
                best_start is None or ratio > best_ratio
            ):
            best_ratio = ratio
            best_start = candidate_start

    if best_start is None:
        return []

    candidate = normalized_text[
        best_start:best_start + len(normalized_query)
    ]
    normalized_ranges = []
    for block in SequenceMatcher(
            None, normalized_query, candidate
        ).get_matching_blocks():
        if not block.size:
            continue
        start = best_start + block.b
        end = start + block.size
        if normalized_ranges and start <= normalized_ranges[-1][1]:
            normalized_ranges[-1] = (
                normalized_ranges[-1][0],
                max(normalized_ranges[-1][1], end),
            )
        else:
            normalized_ranges.append((start, end))

    ranges = []
    for start, end in normalized_ranges:
        ranges.extend(source_ranges(start, end))

    merged_ranges = []
    for start, end in ranges:
        if merged_ranges and start <= merged_ranges[-1][1]:
            merged_ranges[-1] = (
                merged_ranges[-1][0],
                max(merged_ranges[-1][1], end),
            )
        else:
            merged_ranges.append((start, end))
    return merged_ranges


def _highlightSearchText(text, ranges, color=None):
    """Return escaped rich text with the requested display-text ranges bolded."""
    parts = []
    previous_end = 0
    for start, end in ranges:
        style = 'font-weight:bold;'
        if color is not None:
            style = f'color:{color}; {style}'
        parts.extend((
            html.escape(text[previous_end:start]),
            (
                f'<span style="{style}">'
                f'{html.escape(text[start:end])}</span>'
            ),
        ))
        previous_end = end
    parts.append(html.escape(text[previous_end:]))
    return ''.join(parts)


class _ButtonSearchHighlightDelegate(QStyledItemDelegate):
    """Paint search matches in list entries using the dialog's highlighting."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._filterText = ''

    def setFilterText(self, text):
        self._filterText = text.strip()

    def _highlightRanges(self, text, threshold):
        return _searchHighlightRanges(
            self._filterText, text, threshold
        )

    def paint(self, painter, option, index):
        text = index.data(Qt.DisplayRole) or ''
        text = str(text)
        proxy_model = index.model()
        threshold = getattr(proxy_model, 'FUZZY_THRESHOLD', 0.5)
        ranges = self._highlightRanges(text, threshold)
        if not ranges:
            return super().paint(painter, option, index)

        item_option = QStyleOptionViewItem(option)
        self.initStyleOption(item_option, index)
        text_color_role = (
            QPalette.HighlightedText
            if item_option.state & QStyle.State_Selected
            else QPalette.Text
        )
        text_color = item_option.palette.color(text_color_role).name()

        item_option.text = ''
        style = (
            item_option.widget.style()
            if item_option.widget is not None
            else QApplication.style()
        )
        style.drawControl(
            QStyle.CE_ItemViewItem,
            item_option,
            painter,
            item_option.widget,
        )
        text_rect = style.subElementRect(
            QStyle.SE_ItemViewItemText,
            item_option,
            item_option.widget,
        )
        document = QTextDocument()
        document.setDocumentMargin(0)
        document.setDefaultFont(item_option.font)
        document.setHtml(
            f'<span style="color:{text_color};">'
            f'{_highlightSearchText(text, ranges)}</span>'
        )
        document.setTextWidth(text_rect.width())

        painter.save()
        vertical_offset = max(
            (text_rect.height() - document.size().height()) / 2,
            0,
        )
        painter.translate(
            text_rect.left(), text_rect.top() + vertical_offset
        )
        painter.setClipRect(
            0, 0, text_rect.width(), text_rect.height()
        )
        document.drawContents(painter)
        painter.restore()


class ButtonSearchWidget(QWidget):
    """Search widget populated from documentation or caller-provided records.

    Parameters
    ----------
    guiWin:
        Optional GUI object used by :meth:`registerSearchControls`.
    loadingType:
        ``'rst'`` loads button metadata from the documentation. ``None``
        starts with no records. Ignored when ``searchRecords`` is provided.
    searchRecords:
        Optional mapping of record keys to dictionaries. Each dictionary may
        contain ``display``, ``search_name``, ``synonyms``, ``tooltip``,
        ``button_id``, and ``target``. All fields are optional: the mapping key
        is used as the default display and search name, while collections of
        strings may be supplied as synonyms. ``target`` may be a widget,
        action, GUI attribute name, or a list/tuple of these to highlight
        together. Toolbar controls also highlight the opener controls
        registered with :meth:`registerToolbarTargets`.
    """

    ACTION_ROLE = Qt.UserRole + 6
    ACTION_VALUE_ROLE = Qt.UserRole + 7

    sigTriggerBlink = Signal(object)
    sigSearchId = Signal(int)

    def __init__(
            self,
            guiWin=None,
            loadingType='rst',
            searchRecords=None,
        ):
        super().__init__()
        self.guiWin = guiWin

        self.buttons_data = {}
        self._toolbar_targets = {}

        self.init_ui(loadingType=loadingType, searchRecords=searchRecords)

    def _loadSearchRecordsFromRst(self):
        buttons = rst_utils.get_tooltips_from_docs(for_search=True)
        records = {}
        for button in buttons:
            name = button['name']
            button_id = button.get('id')
            normalized_name = name.strip().casefold()
            display = f'{name} ({button_id})' if button_id else name
            records[normalized_name] = {
                'display': display,
                'search_name': normalized_name,
                'synonyms': self._synonymsForName(name),
                'tooltip': button.get('tooltip', ''),
                'button_id': button_id,
                'target': None,
            }
            if button_id is not None:
                self.buttons_data[button_id] = button
        return records

    def _loadSearchRecords(self, loadingType, searchRecords):
        if searchRecords is not None:
            records = searchRecords
        elif loadingType == 'rst':
            records = self._loadSearchRecordsFromRst()
        elif loadingType is None:
            records = {}
        else:
            raise ValueError(f'Unsupported search loading type: {loadingType}')

        normalized_records = {}
        for record_key, source_record in records.items():
            record = dict(source_record or {})
            search_name = str(
                record.get('search_name', record_key)
            ).strip().casefold()
            if not search_name:
                continue
            record['display'] = str(record.get('display', record_key))
            record['search_name'] = search_name
            record.setdefault('synonyms', [])
            record.setdefault('tooltip', '')
            record.setdefault('button_id', None)
            record.setdefault('target', None)
            normalized_records[search_name] = record
        return normalized_records

    def init_ui(self, loadingType='rst', searchRecords=None):
        self._search_records = self._loadSearchRecords(
            loadingType, searchRecords
        )

        self.model, self._items_by_name = self._build_source_model()
        self.proxy_model = self._build_proxy_model(self.model)
        self._controls_model = self.model
        self._controls_proxy_model = self.proxy_model
        self._IDs_model = None
        self._IDs_proxy_model = None
        self._IDs_in_model = None

        # Search field
        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("Search for functionality or IDs")
        self.search_input.setFocusPolicy(Qt.ClickFocus)
        # add stretch to make the search input expand
        self.search_input.setFixedWidth(250)
        self.search_input.installEventFilter(self)

        # Custom popup (replaces QCompleter so we can fully control
        # when search vs. navigation happen). Reparented to the actual
        # top-level window right before showing (see show_popup) instead
        # of a separate Qt.Popup window, so it never steals OS-level
        # keyboard focus away from the search field.
        self.popup = QListView()
        self.popup.setFocusPolicy(Qt.NoFocus)
        self.popup.setModel(self.proxy_model)
        self._highlight_delegate = _ButtonSearchHighlightDelegate(self.popup)
        self.popup.setItemDelegate(self._highlight_delegate)
        try:
            self.popup.setEditTriggers(QAbstractItemView.NoEditTriggers)
        except:
            pass
        try:
            self.popup.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        except:
            pass
        self.popup.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.popup.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.popup.setMouseTracking(True)
        self.popup.clicked.connect(self.on_popup_clicked)
        
        # Enable scrollbar when content exceeds max height
        self.popup.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.popup.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        
        self.popup.hide()

        # `textEdited` only fires on actual user keystrokes, not on
        # programmatic setText() (used by arrow-key navigation below),
        # so typing re-filters but navigating doesn't.
        self.search_input.textEdited.connect(
            self.on_search_text_changed
        )

        # Layout
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)  # Remove all margins (left, top, right, bottom)
        layout.setSpacing(0)  # Remove spacing
        layout.addWidget(self.search_input)
        self.setLayout(layout)
        
        QApplication.instance().installEventFilter(self)

        
    def registerSearchControls(self):
        annotation_display_controls = (
            ('Contours', self.guiWin.annotContourCheckbox(0)),
            ('Segm. masks', self.guiWin.annotOverlaySegmMaskCheckbox(0)),
            ('IDs', self.guiWin.annotIDsCheckbox(0)),
            ('Lineage information', self.guiWin.annotLineageInfoCheckbox(0)),
            ('Cell cycle info', self.guiWin.annotCellCycleInfoCheckbox(0)),
            (
                'Mother-daughter line',
                self.guiWin.annotMotherDaughterLineCheckbox(0),
            ),
            ('Object tracks', self.guiWin.annotObjectTracksCheckbox(0)),
            ('Do not annotate', self.guiWin.annotDoNotAnntoateCheckbox(0)),
        )
        quick_settings_controls = (
            ('View pre-processed image', self.guiWin.viewPreprocDataToggle),
            ('View combined channels', self.guiWin.viewCombineChannelDataToggle),
            ('Autosave segmentation', self.guiWin.autoSaveToggle),
            ('Autosave annotations', self.guiWin.autoSaveAnnotToggle),
            ('Autosave interval', self.guiWin.autoSaveIntervalEditButton),
            ('Cell cycle annotation checker', self.guiWin.ccaIntegrCheckerToggle),
            ('Annotate lost objects', self.guiWin.annotLostObjsToggle),
            ('Show all contours', self.guiWin.showAllContoursToggle),
            ('Font size', self.guiWin.fontSizeSpinBox),
        )
        self.addItems(
            annotation_display_controls + quick_settings_controls
        )
        
    def synonyms(self):
        return _searchSynonyms()

    def registerToolbarTargets(self, toolbar, targets):
        """Link a toolbar's controls to the button(s) that open it."""
        self._toolbar_targets[toolbar] = (
            tuple(targets) if isinstance(targets, (list, tuple))
            else (targets,)
        )

    def highlightTargets(self, target):
        """Resolve a search target and include its toolbar opener controls."""
        targets = []

        def add_target(control):
            if isinstance(control, (list, tuple)):
                for member in control:
                    add_target(member)
                return
            if isinstance(control, str):
                control = getattr(self.guiWin, control)
            if not isinstance(control, (QWidget, QAction)):
                raise TypeError('Search targets must be widgets or actions')
            if control in targets:
                return
            targets.append(control)
            if isinstance(control, QAction):
                containers = (
                    control.associatedObjects()
                    if hasattr(control, 'associatedObjects')
                    else control.associatedWidgets()
                )
            else:
                containers = [control]
            for container in containers:
                if not isinstance(container, QWidget):
                    continue
                while container is not None:
                    for opener in self._toolbar_targets.get(container, ()):
                        add_target(opener)
                    container = container.parentWidget()

        add_target(target)
        return targets

    def _synonymsForName(self, name):
        normalized_name = name.strip().casefold()
        aliases = []
        for phrase, synonym in self.synonyms():
            normalized_phrase = phrase.strip().casefold()
            if normalized_phrase not in normalized_name:
                continue
            aliases.append(
                normalized_name.replace(
                    normalized_phrase, synonym.strip().casefold()
                )
            )
        return aliases

    def addItems(self, items):
        """Add ``(name, target)`` entries; targets may be grouped in a list/tuple."""
        for name, target in items:
            normalized_name = name.strip().casefold()
            if not normalized_name:
                continue

            controls = target if isinstance(target, (list, tuple)) else (target,)
            search_texts = []
            for control in controls:
                tooltip_getter = getattr(control, 'toolTip', None)
                tooltip = tooltip_getter() if callable(tooltip_getter) else ''
                search_text = html_utils.to_plain_text(tooltip).strip()
                shortcut_getter = getattr(control, 'shortcut', None)
                shortcut = (
                    shortcut_getter() if callable(shortcut_getter) else None
                )
                shortcut_text = shortcut.toString() if shortcut is not None else ''
                if shortcut_text and shortcut_text not in search_text:
                    search_text = (
                        f'{search_text}\nShortcut: {shortcut_text}'.strip()
                    )
                if search_text and search_text not in search_texts:
                    search_texts.append(search_text)
            search_text = '\n'.join(search_texts)

            record = self._search_records.get(normalized_name)
            if record is None:
                record = {
                    'display': name,
                    'search_name': normalized_name,
                    'synonyms': self._synonymsForName(name),
                    'tooltip': '',
                    'button_id': None,
                    'target': None,
                }
                self._search_records[normalized_name] = record
            elif search_text:
                documented_text = record['tooltip'] or ''
                search_text = f'{documented_text}\n{search_text}'.strip()

            if search_text:
                record['tooltip'] = search_text
            record['target'] = target

        self._rebuild_models()

    def _build_source_model(self):
        model = QStandardItemModel()
        items_by_name = {}
        records = natsort.natsorted(
            self._search_records.items(),
            key=lambda item: item[1]['display'],
        )
        for search_name, record in records:
            item = QStandardItem(record['display'])
            item.setData(
                record.get('tooltip', ''),
                ButtonSearchCompleter.TOOLTIP_ROLE
                )
            item.setData(
                record.get('button_id', None),
                ButtonSearchCompleter.SECONDARY_NAME_ROLE
            )
            item.setData(
                record.get('synonyms', []),
                ButtonSearchCompleter.SYNONYMS_ROLE,
            )
            item.setData(record.get('target', None), Qt.UserRole + 2)
            item.setData(
                search_name,
                ButtonSearchCompleter.SEARCH_NAME_ROLE,
            )
            model.appendRow(item)
            items_by_name[search_name] = item
            
        return model, items_by_name

    def _build_proxy_model(self, model):
        proxy_model = ButtonSearchCompleter()
        proxy_model.setSourceModel(model)
        proxy_model.setFilterCaseSensitivity(Qt.CaseInsensitive)
        proxy_model.setDynamicSortFilter(True)
        proxy_model.sort(0, Qt.AscendingOrder)
        return proxy_model

    def _rebuild_models(self):
        """Rebuild source and proxy models from explicit search records."""
        self.model, self._items_by_name = self._build_source_model()
        self.proxy_model = self._build_proxy_model(self.model)
        self._controls_model = self.model
        self._controls_proxy_model = self.proxy_model
        self.popup.setModel(self.proxy_model)
        self.proxy_model.setFilterText(self.search_input.text())

    def setSearchRecords(self, records):
        """Replace caller-provided records, preserving the current query."""
        self._search_records = self._loadSearchRecords(None, records)
        self._rebuild_models()
        self.on_search_text_changed(self.search_input.text())

    def set_height_based_on(self, reference_widget):
        """Set the height of the search input based on another widget's height."""
        height_curr = reference_widget.sizeHint().height()
        self.search_input.setFixedHeight(int(height_curr / 1.7))

    def on_search_text_changed(self, text):
        """Filter the model and update the popup."""
        query = text.strip()
        self._update_search_models(query)
        self._highlight_delegate.setFilterText(query)
        self.proxy_model.setFilterText(query)
        if not query or self.proxy_model.rowCount() == 0:
            self.popup.hide()
            return

        self.popup.setCurrentIndex(self.proxy_model.index(0, 0))
        self.show_popup()

    def _update_search_models(self, query):
        if self.guiWin is None or not query.isascii() or not query.isdecimal():
            if self.model is not self._controls_model:
                self.model = self._controls_model
                self.proxy_model = self._controls_proxy_model
                self.popup.setModel(self.proxy_model)
            return

        current_IDs = tuple(self._get_curr_IDs())
        if current_IDs != self._IDs_in_model:
            self._rebuild_IDs_model(current_IDs)

        item = self._IDs_model.item(0)
        item.setText(f'Search for ID {query}')
        item.setData(query, ButtonSearchCompleter.SEARCH_NAME_ROLE)
        item.setData(int(query), self.ACTION_VALUE_ROLE)

        self.model = self._IDs_model
        self.proxy_model = self._IDs_proxy_model
        self.popup.setModel(self.proxy_model)

    def _rebuild_IDs_model(self, current_IDs):
        model = QStandardItemModel()
        item = QStandardItem()
        item.setData(True, ButtonSearchCompleter.PRIORITY_ROLE)
        item.setData('search_id', self.ACTION_ROLE)
        model.appendRow(item)

        sorted_IDs = natsort.natsorted(
            current_IDs
        )
        for ID in sorted_IDs:
            item = QStandardItem(f'ID {ID}')
            item.setData(str(ID), ButtonSearchCompleter.SEARCH_NAME_ROLE)
            item.setData('search_id', self.ACTION_ROLE)
            item.setData(int(ID), self.ACTION_VALUE_ROLE)
            model.appendRow(item)

        self._IDs_model = model
        self._IDs_proxy_model = self._build_proxy_model(model)
        self._IDs_in_model = current_IDs

    def show_popup(self):
        """Position and show the popup below the search field."""

        # Reparent to the current top-level window each time: at
        # construction ButtonSearchWidget may not be embedded in its
        # final parent yet, so self.window() could still be itself,
        # clipping the popup to its own small bounds.
        window = self.window()
        if self.popup.parentWidget() is not window:
            self.popup.setParent(window)

        global_point = self.search_input.mapToGlobal(
            self.search_input.rect().bottomLeft()
        )
        point = window.mapFromGlobal(global_point)
        self.popup.move(point)
        self.popup.setFixedWidth(self.search_input.width())
 
        # Calculate height for maximum 5 visible rows
        row_height = self.popup.sizeHintForRow(0)
        if row_height <= 0:
            row_height = 20  # Fallback default height
        
        # Show max 5 items, scrollbar appears if more results
        max_visible_rows = 5
        visible_rows = min(self.proxy_model.rowCount(), max_visible_rows)
        popup_height = row_height * visible_rows + 4  # +4 for spacing/borders
        
        self.popup.setMaximumHeight(popup_height)
        self.popup.setMinimumHeight(popup_height)
 
        self.popup.show()
        self.popup.raise_()

    def navigate(self, direction):
        """Move the popup selection without re-triggering the search."""

        if not self.popup.isVisible():
            return

        row_count = self.proxy_model.rowCount()
        if row_count == 0:
            return

        current_row = self.popup.currentIndex().row()
        new_row = min(max(current_row + direction, 0), row_count - 1)
        new_index = self.proxy_model.index(new_row, 0)

        self.popup.setCurrentIndex(new_index)
        self.popup.scrollTo(new_index)

    def on_popup_clicked(self, index):
        self.confirm_selection(index)

    def confirm_selection(self, index=None):
        """Emit sigTriggerBlink for the currently selected/matched entry."""

        if index is None or not index.isValid():
            index = self.popup.currentIndex() if self.popup.isVisible() else None

        if index is None or not index.isValid():
            # Fall back to the single remaining filtered result, if any.
            if self.proxy_model.rowCount() != 1:
                return
            index = self.proxy_model.index(0, 0)

        if index.data(self.ACTION_ROLE) == 'search_id':
            self.sigSearchId.emit(index.data(self.ACTION_VALUE_ROLE))
            self.search_input.clear()
            self.popup.hide()
            self.search_input.clearFocus()
            return

        target = index.data(Qt.UserRole + 2)
        if target is not None:
            self.search_input.clear()
            self.sigTriggerBlink.emit(target)
        else:
            text = index.data(Qt.DisplayRole)
            self.on_button_selected(text)
        self.popup.hide()
        self.search_input.clearFocus()

    def eventFilter(self, obj, event):
        if event.type() == QEvent.MouseButtonPress:
            try:
                global_pos = event.globalPosition().toPoint()
            except AttributeError:
                global_pos = event.globalPos()

            clicked_search = self.search_input.rect().contains(
                self.search_input.mapFromGlobal(global_pos)
            )
            clicked_popup = self.popup.isVisible() and self.popup.rect().contains(
                self.popup.mapFromGlobal(global_pos)
            )
            if not clicked_search and not clicked_popup:
                self.popup.hide()
                self.search_input.clearFocus()

        if obj is self.search_input and event.type() == QEvent.KeyPress:
            key = event.key()
            popup_visible = self.popup.isVisible()
            if key == Qt.Key_Down and popup_visible:
                self.navigate(1)
                return True
            elif key == Qt.Key_Up and popup_visible:
                self.navigate(-1)
                return True
            elif key in (Qt.Key_Return, Qt.Key_Enter) and popup_visible:
                self.confirm_selection()
                return True
            elif key == Qt.Key_Escape:
                if popup_visible:
                    self.popup.hide()
                self.search_input.clearFocus()
                return True

        elif obj is self.search_input and event.type() == QEvent.FocusOut:
            # The popup is a plain child widget (not an auto-dismissing
            # Qt.Popup), so hide it manually once the field is no longer
            # focused.
            self.popup.hide()
        elif obj is self.search_input and event.type() == QEvent.FocusIn:
            # Show the popup when the search input gains focus
            curr_text = self.search_input.text()
            self.on_search_text_changed(curr_text)

        return super().eventFilter(obj, event)

    def on_button_selected(self, text):
        """Handle when user selects a button from dropdown."""

        if not text:
            text = self.search_input.text()

        # Format:
        # "Button Name (buttonId)"
        #
        # Extract the ID from the final parentheses.
        match = re.search(r'\((\w+)\)$', text)

        if match:
            button_id = match.group(1)

            self.search_input.clear()

            self.sigTriggerBlink.emit(button_id)
            
            
    def _get_curr_IDs(self):
        guiWin = self.guiWin
        if guiWin is None or not getattr(guiWin, 'isDataLoaded', False):
            return ()
        posData = guiWin.data[guiWin.pos_i]
        IDs = posData.IDs
        return IDs
            
            
class FireworksOverlay(QWidget):
    COLORS = (
        (255, 80, 80), (255, 205, 70), (80, 220, 255),
        (110, 255, 130), (255, 110, 220), (245, 245, 255),
    )

    def __init__(self, parent):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WA_NoSystemBackground, True)
        self.hide()
        self.particles = []
        self.timer = QTimer(self)
        self.timer.setInterval(16)
        self.timer.timeout.connect(self._advance)

    def start(self):
        self.setGeometry(self.parentWidget().rect())
        self.particles.clear()
        rng = np.random.default_rng()
        width = max(1, self.width())
        height = max(1, self.height())
        for burst_i in range(6):
            center_x = rng.uniform(width * 0.12, width * 0.88)
            center_y = rng.uniform(height * 0.12, height * 0.65)
            color = self.COLORS[burst_i % len(self.COLORS)]
            delay = burst_i * 0.12
            for angle in np.linspace(0, 2 * np.pi, 32, endpoint=False):
                speed = rng.uniform(90, 230)
                self.particles.append({
                    'x': center_x,
                    'y': center_y,
                    'vx': math.cos(angle) * speed,
                    'vy': math.sin(angle) * speed,
                    'age': -delay,
                    'life': rng.uniform(0.9, 1.5),
                    'color': color,
                    'size': rng.uniform(1.5, 3.5),
                })
        self.show()
        self.raise_()
        self.timer.start()

    def _advance(self):
        delta_time = self.timer.interval() / 1000
        active = False
        for particle in self.particles:
            particle['age'] += delta_time
            if particle['age'] < 0:
                active = True
                continue
            if particle['age'] >= particle['life']:
                continue
            active = True
            particle['x'] += particle['vx'] * delta_time
            particle['y'] += particle['vy'] * delta_time
            particle['vy'] += 150 * delta_time
            particle['vx'] *= 0.985
        if not active:
            self.timer.stop()
            self.hide()
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        for particle in self.particles:
            age = particle['age']
            if age < 0 or age >= particle['life']:
                continue
            opacity = int(255 * (1 - age / particle['life']))
            color = QColor(*particle['color'], opacity)
            painter.setPen(QPen(color, particle['size']))
            tail_scale = 0.035
            painter.drawLine(
                QPointF(particle['x'], particle['y']),
                QPointF(
                    particle['x'] - particle['vx'] * tail_scale,
                    particle['y'] - particle['vy'] * tail_scale,
                ),
            )
            
class SeparateBudToolbar(ToolBar):
    def __init__(self, parent):
        super().__init__(parent)
        self.seg_3D = False
        self.parent = parent

        self.howToPropagateRadioEntireObj, self.howToPropagateButtonsGroup = (
            self.addRadioButton(
                'Entire object'
            )
        )
        self.howToPropagateRadioEntireObj.setChecked(True)
        self.howToPropagateRadioEntireObj.setToolTip(
            'Change the object ID in the entire object.'
        )

        self.howToPropagateRadioCurrent, _ = (
            self.addRadioButton(
                'Current z-slice', 
                buttonsGroup=self.howToPropagateButtonsGroup
            )
        )
        self.howToPropagateRadioCurrent.setToolTip(
            'Change the object ID only in the current z-slice.\n\n'
            'Shortcut: Shift'
        )

        self.howToPropagateRadioToEnd, _ = (
            self.addRadioButton(
                'From current to last z-slice', 
                buttonsGroup=self.howToPropagateButtonsGroup
            )
        )
        self.howToPropagateRadioToEnd.setToolTip(
            'Change the object ID from the current Z-slice to the last '
            "Z-slice of the object's bounding box (inclusive).\n\n"
            'Shortcut: Shift + Ctrl'
        )

        self.howToPropagateRadioToStart, _ = (
            self.addRadioButton(
                'From current to first z-slice', 
                buttonsGroup=self.howToPropagateButtonsGroup
            )
        )
        self.howToPropagateRadioToStart.setToolTip(
            'Change the object ID from the first Z-slice of the '
            "object's bounding box to the current Z-slice (inclusive).\n\n"
            'Shortcut: Alt + Ctrl'
        )

        self.addSeparator()
        
        sepModeSelector = QComboBox(self)
        sepModeSelector.addItems(['Slice by slice', '3D Convexity defects'])
        self.sepModeSelectorAction = self.addWidget(sepModeSelector)
        sepModeSelector.currentIndexChanged.connect(self.onSepModeChanged)
        self.sepModeSelector = sepModeSelector
        
        separator2D = self.addSeparator()

        self.convexity2DParamWidgets = {}
        self.convexity2DControlActions = list(separator2D._actions)
        float_2d_params = (
            ('eps_percent', 'Epsilon fraction:', 0.01, 0.0, 1.0, 0.01,
             'Contour approximation fraction used by 2D convexity splitting.'),
        )
        for name, label_text, default, minimum, maximum, step, tooltip in float_2d_params:
            label = QLabel(label_text, self)
            selector = QDoubleSpinBox(self)
            selector.setRange(minimum, maximum)
            selector.setSingleStep(step)
            selector.setValue(default)
            label.setToolTip(tooltip)
            selector.setToolTip(tooltip)
            self.convexity2DControlActions.append(self.addWidget(label))
            self.convexity2DControlActions.append(self.addWidget(selector))
            self.convexity2DParamWidgets[name] = (selector, default, float)
            self.convexity2DControlActions.append(self.addSpacing())

        splitDisconnected = CheckBox(
            'Split disconnected regions'
        )
        splitDisconnected.setToolTip(
            'Assign separate IDs to disconnected parts before applying '
            'slice-by-slice convexity splitting or 2D splitting.'
        )
        splitDisconnected.setChecked(True)
        self.convexity2DControlActions.append(self.addWidget(splitDisconnected))
        self.convexity2DParamWidgets['split_disconnected2D'] = (
            splitDisconnected, True, bool
        )
        self.convexity2DControlActions.append(self.addSpacing())

        separator3D = self.addSeparator()
        
        float_params = (
            ('smooth_sigma', 'EDT smoothing sigma:', 1.0, 0.0, 1000.0, 0.1,
             'Gaussian smoothing applied to the distance transform in '
             'physical units. Larger values suppress more boundary noise.'),
            ('h_maxima_frac', 'Seed prominence:', 0.25, 0.0, 1.0, 0.01,
             'Minimum seed prominence as a fraction of the maximum distance. '
             'Larger values produce fewer candidate seeds.'),
            ('compactness', 'Compactness:', 0.01, 0.0, 1000.0, 0.01,
             'Watershed compactness weight. Small positive values favor '
             'rounder regions; zero disables the compactness bias.'),
            ('min_volume_frac', 'Min. volume fraction:', 0.1, 0.0, 0.5, 0.01,
             'Reject splits where the smaller child is below this fraction '
             'of the parent volume.'),
            ('min_solidity', 'Min. solidity:', 0.90, 0.0, 1.0, 0.01,
             'Objects at or above this solidity with fewer than two seeds '
             'are not split when the solidity gate is enabled.'),
            ('defect_depth_frac', 'Defect depth fraction:', 0.2, 0.0, 1.0, 0.01,
             'Surface vertices deeper than this fraction of the deepest '
             'convexity defect are used to fit the defect ring.'),
            ('max_ringness', 'Max. ringness:', 0.35, 0.0, 1.0, 0.01,
             'Maximum defect-cloud ringness accepted for plane fitting. '
             'Lower values require a more planar ring.'),
        )
        self.convexity3DParamWidgets = {}
        self.convexityControlActions = []

        self.convexityControlActions.extend(separator3D._actions)

        for name, label_text, default, minimum, maximum, step, tooltip in float_params:
            label = QLabel(label_text, self)
            selector = QDoubleSpinBox(self)
            selector.setRange(minimum, maximum)
            selector.setSingleStep(step)
            label.setToolTip(tooltip)
            selector.setToolTip(tooltip)
            self.convexityControlActions.append(self.addWidget(label))
            self.convexityControlActions.append(self.addWidget(selector))
            self.convexity3DParamWidgets[name] = (selector, default, float)
            spacer = self.addSpacing()
            self.convexityControlActions.append(spacer)

        bool_params = (
            ('split_disconnected3D', 'Split disconnected regions', True,
             'Assign separate IDs to disconnected 3D components before '
             'applying convexity splitting.'),
            ('require_improvement', 'Prefer solidity improvement', True,
             'Prefer candidates where both children are more solid than the '
             'parent. If none improve solidity, rank all valid candidates.'),
            ('gate_on_solidity', 'Gate on solidity', True,
             'Skip objects above the minimum solidity unless the distance '
             'transform contains at least two seeds.'),
        )
        for name, text, default, tooltip in bool_params:
            checkbox = CheckBox(text)
            checkbox.setToolTip(tooltip)
            self.convexityControlActions.append(self.addWidget(checkbox))
            self.convexity3DParamWidgets[name] = (checkbox, default, bool)
            spacer = self.addSpacing()
            self.convexityControlActions.append(spacer)

        self.goToSepSliceSeparator = self.addSeparator()
        
        goToSepSliceCheckBox = CheckBox('Go to separated slice')
        self.goToSepSliceCheckBoxAction = self.addWidget(
            goToSepSliceCheckBox
        )
        self.goToSepSliceCheckBox = goToSepSliceCheckBox
        
        self.setSegm3D(self.seg_3D)
        self.setSettings()

        goToSepSliceCheckBox.stateChanged.connect(self.saveSettings)
        for widget, _, value_type in self.convexity3DParamWidgets.values():
            if value_type is bool:
                widget.stateChanged.connect(self.saveSettings)
            else:
                widget.valueChanged.connect(self.saveSettings)
        for widget, _, value_type in self.convexity2DParamWidgets.values():
            if value_type is bool:
                widget.stateChanged.connect(self.saveSettings)
            else:
                widget.valueChanged.connect(self.saveSettings)
        sepModeSelector.currentIndexChanged.connect(self.saveSettings)

            
    def setSettings(self):
        parent = self.parent 
        mode = parent._get_setting_value(
            'sep_IDs_mode', '3D Convexity defects', str
        )
        self.sepModeSelector.setCurrentText(mode)
        
        go_to_sep_slice = parent._get_setting_value(
            'go_to_sep_slice', False, bool
        )
        self.goToSepSliceCheckBox.setChecked(go_to_sep_slice)

        for name, (widget, default, value_type) in self.convexity3DParamWidgets.items():
            value = parent._get_setting_value(
                name, default, value_type
            )
            if value_type is bool:
                widget.setChecked(value)
            else:
                widget.setValue(value)

        for name, (widget, default, value_type) in self.convexity2DParamWidgets.items():
            value = parent._get_setting_value(
                name, default, value_type
            )
            if value_type is bool:
                widget.setChecked(value)
            else:
                widget.setValue(value)
        
    def saveSettings(self):
        settings_df = self.parent.df_settings
        
        settings_df.loc[
            'sep_IDs_mode', 'value'
            ] = self.sepModeSelector.currentText()
        settings_df.loc[
            'go_to_sep_slice', 'value'
            ] = self.goToSepSliceCheckBox.isChecked()
        for name, (widget, _, value_type) in self.convexity3DParamWidgets.items():
            value = widget.isChecked() if value_type is bool else widget.value()
            settings_df.loc[name, 'value'] = value
        for name, (widget, _, value_type) in self.convexity2DParamWidgets.items():
            value = widget.isChecked() if value_type is bool else widget.value()
            settings_df.loc[name, 'value'] = value
        
        settings_df.to_csv(self.parent.settings_csv_path)
        
    def onSepModeChanged(self, index):
        mode = self.sepModeSelector.currentText()
        self.setConvexity2DControlsVisible(
            not self.seg_3D or mode == 'Slice by slice'
        )
        self.setConvexityControlsVisible(
            self.seg_3D and mode == '3D Convexity defects'
        )

    def setSegm3D(self, seg_3D=False):
        self.seg_3D = seg_3D
        self.sepModeSelectorAction.setVisible(seg_3D)
        self.goToSepSliceCheckBoxAction.setVisible(seg_3D)
        for action in self.goToSepSliceSeparator._actions:
            action.setVisible(seg_3D)

        self.onSepModeChanged(self.sepModeSelector.currentIndex())

    def setConvexityControlsVisible(self, visible):
        for action in self.convexityControlActions:
            action.setVisible(visible)

    def setConvexity2DControlsVisible(self, visible):
        for action in self.convexity2DControlActions:
            action.setVisible(visible)
            
    def goToSepSliceChecked(self):
        return self.goToSepSliceCheckBox.isChecked()

    def separationMode(self):
        return self.sepModeSelector.currentText()
    
    def setSeparationMode(self, mode):
        self.sepModeSelector.setCurrentText(mode)

    def splitConv3DKwargs(self):
        kwargs = {}
        for name, (widget, _, value_type) in self.convexity3DParamWidgets.items():
            if name == 'split_disconnected3D':
                kwargs['split_disconnected'] = widget.isChecked() if value_type is bool else widget.value()
                continue
            kwargs[name] = (
                widget.isChecked() if value_type is bool else widget.value()
            )
        return kwargs

    def splitConv2DKwargs(self):
        kwargs = {}
        for name, (widget, _, value_type) in self.convexity2DParamWidgets.items():
            if name == 'split_disconnected2D':
                kwargs['split_disconnected'] = widget.isChecked() if value_type is bool else widget.value()
                continue
            kwargs[name] = (
                widget.isChecked() if value_type is bool else widget.value()
            )
        return kwargs
    
    def getHowToPropagateZslices(self, current_z: int):
        how = self.howToPropagateButtonsGroup.checkedButton().text()
        if how == 'Entire object':
            return None, None
        
        if how == 'Current z-slice':
            return None, None
        
        if how == 'From current to last z-slice':
            return current_z, None
        
        return None, current_z

    def setHowToPropagateZslicesVisible(self, isSegm3D: bool):
        self.howToPropagateRadioEntireObj.setVisible(isSegm3D)
        self.howToPropagateRadioCurrent.setVisible(isSegm3D)
        self.howToPropagateRadioToEnd.setVisible(isSegm3D)
        self.howToPropagateRadioToStart.setVisible(isSegm3D)

        self.howToPropagateRadioEntireObj.action.setVisible(isSegm3D)
        self.howToPropagateRadioCurrent.action.setVisible(isSegm3D)
        self.howToPropagateRadioToEnd.action.setVisible(isSegm3D)
        self.howToPropagateRadioToStart.action.setVisible(isSegm3D)

class PrefixFilenameLineEdit(QWidget):
    def __init__(self, endNameLabel, *args):      
        super().__init__(*args)

        layout = QHBoxLayout()

        self.le = alphaNumericLineEdit()
        self.endnameLabel = QLabel()
        self.setEndname(endNameLabel)

        layout.addWidget(self.le)
        layout.addWidget(self.endnameLabel)

        layout.setStretch(0, 1)
        layout.setStretch(1, 0)

        layout.setContentsMargins(5, 0, 5, 0)

        self.setLayout(layout)
    
    def setAlignment(self, alignment):
        self.le.setAlignment(alignment)

    def setEndname(self, text: str):
        self.endnameLabel.setText(text)
    
    def setText(self, text: str):
        self.le.setText(text)
    
    def prefix(self):
        return self.le.text()
    
    def fullFilename(self):
        filename = f'{self.le.text()}{self.endnameLabel.text()}'
        return filename

class _RecentItemsSearchCompleter(ButtonSearchCompleter):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.alwaysRecency = False

    def setAlwaysRecency(self, alwaysRecency):
        self.alwaysRecency = alwaysRecency
        self.invalidate()
        self.sort(0, Qt.AscendingOrder)

    def lessThan(self, left, right):
        if self.alwaysRecency:
            return left.row() < right.row()

        left_score = self._getScore(left)
        right_score = self._getScore(right)

        if left_score[0] != right_score[0]:
            return left_score[0] < right_score[0]
        
        if left_score[1] != right_score[1]:
            return left_score[1] < right_score[1]

        return left.row() < right.row()

class ExportCurrentViewToolbar(ToolBar):    
    sigExport = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)

        models = ['Cellpose']

        self.modelCombobox = self.addComboBox(
            models,
            'For the model: '
        )
        self.addSeparator()

        startFolder = myutils.get_export_current_view_gui_most_recent_path()

        self.addWidget(QLabel('Destination folder: '))
        self.dstFolderPathControl = ElidingLineEdit()
        self.dstFolderPathControl.setToolTip(
            'Select destination folder where to export the current view data'
        )
        self.dstFolderPathControl.action = self.addWidget(
            self.dstFolderPathControl
        )
        self.dstFolderPathControl.setText(startFolder)

        self.dstBrowseButton = self.addButton(
            ':folder-open.svg', 
            text='Select destination folder...',
        )
        self.dstBrowseButton.triggered.connect(
            self.selectDstFolder
        )

        self.selectDstFromRecentPathsAction = self.addButton(
            ':open_file.svg', 
            text='Select destination folder from recent paths...',
        )
        self.selectDstFromRecentPathsAction.triggered.connect(
            self.selectDstFromRecentPaths
        )

        self.showInFileManagerAction = self.addButton(
            ':drawer.svg', 
            text='Open folder in file manager',
        )
        self.showInFileManagerAction.triggered.connect(
            self.showInFileManager
        )

        self.addSeparator()

        self.exportAction, button = self.addButton(
            ':file-save.svg', 
            text='Export - Save current view data',
            ret_widget=True
        )
        self.exportAction.setToolTip(
            'Save current view data\n\n'
            'Shortcut: Shift+E'
        )
        self.exportAction.triggered.connect(self.emitExport)
        self.exportAction.keyPressShortcut = KeySequenceFromText('Shift+E')

        self.widgetsWithShortcut['Export - Save current view data'] = (
            self.exportAction
        )
        self.widgetsForActions['Export - Save current view data'] = button

        self.addSpacing(5)

        self.autoExportOnNextCheckbox = self.addCheckBox(
            text='Automatically export when going to next frame/Position'
        )

        self.addSeparator()

        self.infoTextLabel = self.addLabel()
        self.infoTextLabel.setMinimumWidth(50)

        self.addStretch(10)
    
    def selectDstFromRecentPaths(self):
        recent_paths, dates = myutils.get_export_current_view_gui_recent_paths(
            self
        )
        if not recent_paths:
            return
        
        searchLineEditText = (
            'Search recent paths (Ctrl+click to select multiple)...'
        )
        self.recentPathsDialog = apps.SearchableListboxDialog(
            recent_paths,
            title='Select destination folder from recent paths',
            searchLineEditText=searchLineEditText,
            parent=self.parent(),
            multiSelection=False,
            dates=dates,
        )
        self.recentPathsDialog.sigOk.connect(
            self.dstFolderPathControl.setText
        )
        self.recentPathsDialog.show()

    def selectDstFolder(self):
        startFolder = self.dstFolderPathControl.text()
        folder_path = qtpy.compat.getexistingdirectory(
            caption='Select destination folder', 
            basedir=startFolder
        )
        if not folder_path:
            return
        
        self.dstFolderPathControl.setText(folder_path)
        myutils.add_to_export_current_view_gui_recent_paths(folder_path)

    def showInFileManager(self):
        dstFolderPath = self.dstFolderPathControl.text()
        if not os.path.exists(dstFolderPath):
            self.setInfoText(
                html_utils.span('WARNING: Destination folder does not exist')
            )
            return
        
        myutils.showInExplorer(dstFolderPath)

    def isAutoExportOnNext(self):
        return self.autoExportOnNextCheckbox.isChecked()
    
    def dstFolderPath(self):
        return self.dstFolderPathControl.text()
    
    def dstFolderPathSelected(self, folderPath):
        self.dstFolderPathControl.setText(folderPath)
        myutils.addToRecentPaths(folderPath)
    
    def emitExport(self):
        self.sigExport.emit()
    
    def selectedModelName(self):
        return self.modelCombobox.currentText()
    
    def setInfoText(self, text):
        self.infoTextLabel.setText(text)
        
class EditIDToolbar(ToolBar):    
    def __init__(self, parent=None):
        super().__init__(parent)

        self.howToPropagateRadioEntireObj, self.howToPropagateButtonsGroup = (
            self.addRadioButton(
                'Entire object'
            )
        )
        self.howToPropagateRadioEntireObj.setChecked(True)
        self.howToPropagateRadioEntireObj.setToolTip(
            'Change the object ID in the entire object.'
        )

        self.howToPropagateRadioCurrent, _ = (
            self.addRadioButton(
                'Current z-slice', 
                buttonsGroup=self.howToPropagateButtonsGroup
            )
        )
        self.howToPropagateRadioCurrent.setToolTip(
            'Change the object ID only in the current z-slice.\n\n'
            'Shortcut: Shift'
        )

        self.howToPropagateRadioToEnd, _ = (
            self.addRadioButton(
                'From current to last z-slice', 
                buttonsGroup=self.howToPropagateButtonsGroup
            )
        )
        self.howToPropagateRadioToEnd.setToolTip(
            'Change the object ID from the current Z-slice to the last '
            "Z-slice of the object's bounding box (inclusive).\n\n"
            'Shortcut: Shift + Ctrl'
        )

        self.howToPropagateRadioToStart, _ = (
            self.addRadioButton(
                'From current to first z-slice', 
                buttonsGroup=self.howToPropagateButtonsGroup
            )
        )
        self.howToPropagateRadioToStart.setToolTip(
            'Change the object ID from the first Z-slice of the '
            "object's bounding box to the current Z-slice (inclusive).\n\n"
            'Shortcut: Alt + Ctrl'
        )

        self.addSeparator()

        self.howToPropagateRadioRange, _ = (
            self.addRadioButton(
                'Custom range', 
                buttonsGroup=self.howToPropagateButtonsGroup
            )
        )
        self.howToPropagateRadioRange.setToolTip(
            'Change the object ID within a defined range of Z-slices (last included).'
        )

        self.addSpacing(5)

        self.howToPropagateRangeStartZSpinbox = self.addSpinBox(
            'Start z', fixedWidth=True
        )
        self.howToPropagateRangeStartZSpinbox.setMinimum(0)
        self.howToPropagateRangeStartZSpinbox.setStartValue(1)
        self.howToPropagateRangeStartZSpinbox.setDisabled(True)

        self.addSpacing(5)
            
        self.howToPropagateRangeEndZSpinbox = self.addSpinBox(
            'End z', fixedWidth=True
        )
        self.howToPropagateRangeEndZSpinbox.setMinimum(0)
        self.howToPropagateRangeEndZSpinbox.setStartValue(1)
        self.howToPropagateRangeEndZSpinbox.setDisabled(True)

        self.howToPropagateRadioRange.toggled.connect(
            self.howToPropagateRadioRangeToggled
        )
        self.howToPropagateRangeStartZSpinbox.sigValueChanged.connect(
            self.howToPropagateRangeStartZSpinboxValueChanged
        )
    
    def setStartValue(self, start_value):
        self.howToPropagateRangeStartZSpinbox.setStartValue(start_value)
        self.howToPropagateRangeEndZSpinbox.setStartValue(start_value)
    
    def getStartValue(self):
        return self.howToPropagateRangeStartZSpinbox.getStartValue()
    
    def getHowToPropagateZslices(self):
        how = self.howToPropagateButtonsGroup.checkedButton().text()
        z_range = (
            self.howToPropagateRangeStartZSpinbox.value(), 
            self.howToPropagateRangeEndZSpinbox.value()
        )
        return how, z_range 
    
    def setCurrentZslice(self, currentZslice, SizeZ):
        self.howToPropagateRangeStartZSpinbox.setValue(currentZslice)
        self.howToPropagateRangeStartZSpinbox.setMaximum(SizeZ)
        self.howToPropagateRangeEndZSpinbox.setValue(currentZslice)
        self.howToPropagateRangeEndZSpinbox.setMaximum(SizeZ)
    
    def howToPropagateRangeStartZSpinboxValueChanged(self, value):
        self.howToPropagateRangeEndZSpinbox.setMinimum(value)
        if value > self.howToPropagateRangeEndZSpinbox.value():
            self.howToPropagateRangeEndZSpinbox.setValue(value)

    def howToPropagateRadioRangeToggled(self, checked: bool):
        self.howToPropagateRangeStartZSpinbox.setDisabled(not checked)
        self.howToPropagateRangeEndZSpinbox.setDisabled(not checked)
        start_z = self.howToPropagateRangeStartZSpinbox.value()
        end_z = self.howToPropagateRangeEndZSpinbox.value()
        if start_z > end_z:
            self.howToPropagateRangeEndZSpinbox.setValue(start_z)

class StandardItem(QStandardItem):
    def __init__(self, other):
        super().__init__(other)
    
    def setData(self, value, role = ...):
        return super().setData(value, role)

class PathTreeWidgetItem(QTreeWidgetItem):
    def __init__(self, path, strings):
        path = acdc_path.unexpanduser(path)
        strings = [path, *strings]
        super().__init__(strings)
    
    def text(self, column):
        if column == 0:
            path = super().text(column)
            path = os.path.expanduser(path)
            return path
            
        return super().text(column)

class TypableComboBox(QComboBox):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setEditable(True)
        self.setInsertPolicy(QComboBox.NoInsert)
        self.lineEdit().editingFinished.connect(self.commit_text)

    def commit_text(self):
        text = self.currentText()
        index = self.findText(text, Qt.MatchExactly)

        if index < 0:
            self.addItem(text)
            index = self.count() - 1

        self.setCurrentIndex(index)

class FontSizeCombobox(TypableComboBox):
    def __init__(self, parent=None):
        super().__init__(parent)

        self.addItems([
            *[str(i) for i in range(8, 13)],
            *[str(i*2) for i in range(6, 16)],
            *['36', '48', '72']
        ])

        self.lineEdit().setValidator(QIntValidator(1, 9999, self.lineEdit()))

class FontSizeQMenu(QMenu):
    sigFontSizeChanged = Signal(int)

    def __init__(self, prefix='', parent=None):
        super().__init__(parent)

        title = f'{prefix}font size'.capitalize()
        self.setTitle(title)

        self.fontSizeCombobox = FontSizeCombobox(self)
        self.fontSizeAction = QWidgetAction(self)
        self.fontSizeAction.setDefaultWidget(self.fontSizeCombobox)
        self.addAction(self.fontSizeAction)

        self.fontSizeCombobox.currentTextChanged.connect(
            self.emitSigFontSizeChanged
        )
    
    def emitSigFontSizeChanged(self, font_size_str):
        try:
            font_size = int(font_size_str)
        except (TypeError, ValueError):
            return

        self.sigFontSizeChanged.emit(font_size)

    def setFontSize(self, font_size: int):
        text = str(int(font_size))
        combo = self.fontSizeCombobox

        index = combo.findText(text)
        if index < 0:
            combo.addItem(text)
            index = combo.count() - 1

        combo.setCurrentIndex(index)