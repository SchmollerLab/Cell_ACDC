import os
import sys
import re
import keyword
import ast
from typing import Literal, Callable, Dict, Generator, Iterable, List, Tuple
import datetime
import pathlib
from collections import defaultdict
import zipfile
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Circle, PathPatch, Path
import numpy as np
import scipy.interpolate

try:
    import tkinter as tk
except Exception as err:
    pass

import cv2
import traceback
from itertools import combinations, permutations
from collections import namedtuple, Counter
from natsort import natsorted
# from MyWidgets import Slider, Button, MyRadioButtons
from functools import partial
import skimage.filters
import skimage.measure
import skimage.morphology
import skimage.exposure
import skimage.draw
import skimage.registration
import skimage.color
import skimage.segmentation

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import math
import time
import sympy as sp
import json
import html
from types import SimpleNamespace
import tifffile

import pyqtgraph as pg
pg.setConfigOption('imageAxisOrder', 'row-major')

from qtpy import QtCore
from qtpy.QtGui import (
    QIcon, QFontMetrics, QKeySequence, QFont, QRegularExpressionValidator, 
    QCursor, QKeyEvent, QPixmap, QFont, QPalette, QMouseEvent, QColor,
    QTextDocument
)
from qtpy.QtCore import (
    Qt, QSize, QEvent, Signal, QEventLoop, QTimer, QRegularExpression
)
from qtpy.QtWidgets import (
    QFileDialog, QApplication, QMainWindow, QMenu, QLabel, QToolBar,
    QScrollBar, QWidget, QVBoxLayout, QLineEdit, QPushButton,
    QHBoxLayout, QDialog, QFormLayout, QListWidget, QAbstractItemView,
    QButtonGroup, QCheckBox, QSizePolicy, QComboBox, QSlider, QGridLayout,
    QSpinBox, QToolButton, QTableView, QTextBrowser, QDoubleSpinBox,
    QScrollArea, QFrame, QProgressBar, QGroupBox, QRadioButton,
    QDockWidget, QMessageBox, QStyle, QPlainTextEdit, QSpacerItem,
    QTreeWidget, QTreeWidgetItem, QTextEdit, QSplashScreen, QAction,
    QListWidgetItem, QActionGroup, QHeaderView, QStyledItemDelegate,
    QAbstractSlider
)
import qtpy.compat

from . import _window_stacking
from . import exception_handler
from . import load, prompts, core, measurements, html_utils
from . import is_mac, is_win, is_linux, settings_folderpath, config
from . import preproc_recipes_path, segm_recipes_path, combine_channels_recipes_path
from . import is_conda_env
from . import printl
from . import colors
from . import issues_url
from . import myutils
from . import _torch_utils
from ._torch_utils import torch_requirement
from . import qutils
from . import _palettes
from . import base_cca_dict
from . import widgets
from . import user_profile_path, promptable_models_path, models_path
from . import features
from . import _core
from . import _types
from . import plot
from . import urls
from .acdc_regex import float_regex, is_alphanumeric_filename, to_alphanumeric
from . import _base_widgets
from . import io
from . import cca_functions
from . import path
from .workflow_typing import WfSegmDC
from . import fonts
from . import QtScoped
from . import debugutils
from .timepoint_predictors import debug_trace as timepoint_debug_trace
from .timepoint_predictors import TIMEPOINT_PREFIX
from . import disableWindow
from . import core_split_IDs
from . import restruct_files_recipes_path

POSITIVE_FLOAT_REGEX = float_regex(allow_negative=False)
TREEWIDGET_STYLESHEET = _palettes.TreeWidgetStyleSheet()
LISTWIDGET_STYLESHEET = _palettes.ListWidgetStyleSheet()
BACKGROUND_RGBA = _palettes.get_disabled_colors()['Button']
LINEEDIT_WARNING_STYLESHEET = _palettes.lineedit_warning_stylesheet()


class ArgWidget:
    def __init__(self, name, type, widget, defaultVal, valueSetter, valueGetter, changeSig=None):
        self.name = name
        self.type = type
        self.widget = widget
        self.defaultVal = defaultVal
        self.valueSetter = valueSetter
        self.valueGetter = valueGetter
        if changeSig is not None:
            self.changeSig = changeSig


def addCustomModelMessages(QParent=None):
    modelFilePath = None
    msg = widgets.myMessageBox(showCentered=False, wrapText=False)
    txt = html_utils.paragraph("""
    Do you <b>already have</b> the <code>acdcSegment.py</code> file for your code 
    or do you <b>need instructions</b> on how to set-up your custom model?<br>
    """)
    infoButton = widgets.infoPushButton(' I need instructions')
    browseButton = widgets.browseFileButton(' I have the model, let me select it')
    msg.information(
        QParent, 'Add custom model', txt, 
        buttonsTexts=('Cancel', infoButton, browseButton),
        showDialog=False
    )
    browseButton.clicked.disconnect()
    browseButton.clicked.connect(msg.buttonCallBack)
    msg.exec_()
    if msg.cancel:
        return
    if msg.clickedButton == infoButton:           
        txt = myutils.get_add_custom_model_instructions()
        msg = widgets.myMessageBox(showCentered=False, wrapText=False)
        msg.information(
            QParent, 'Custom model instructions', txt, buttonsTexts=('Ok',),
            path_to_browse=models_path,
            browse_button_text='Open models folder...'
        )
    else:
        homePath = pathlib.Path.home()
        modelFilePath = QFileDialog.getOpenFileName(
            QParent, 'Select the acdcSegment.py file of your model',
            str(homePath), 'acdcSegment.py file (*.py);;All files (*)'
        )[0]
        if not modelFilePath:
            return
    
    return modelFilePath

def addCustomPromptModelMessages(QParent=None):
    modelFilePath = None
    msg = widgets.myMessageBox(showCentered=False, wrapText=False)
    txt = html_utils.paragraph("""
    Do you <b>already have</b> the <code>acdcPromptSegment.py</code> file for your code 
    or do you <b>need instructions</b> on how to set-up your custom model?<br>
    """)
    infoButton = widgets.infoPushButton(' I need instructions')
    browseButton = widgets.browseFileButton(' I have the model, let me select it')
    msg.information(
        QParent, 'Add custom promptable model', txt, 
        buttonsTexts=('Cancel', infoButton, browseButton),
        showDialog=False
    )
    browseButton.clicked.disconnect()
    browseButton.clicked.connect(msg.buttonCallBack)
    msg.exec_()
    if msg.cancel:
        return
    if msg.clickedButton == infoButton:           
        txt = myutils.get_add_custom_prompt_model_instructions()
        msg = widgets.myMessageBox(showCentered=False, wrapText=False)
        msg.information(
            QParent, 'Custom promptable model instructions', 
            txt, buttonsTexts=('Ok',),
            path_to_browse=promptable_models_path,
            browse_button_text='Open promptable models folder...'
        )
    else:
        homePath = pathlib.Path.home()
        modelFilePath = QFileDialog.getOpenFileName(
            QParent, 'Select the acdcPromptSegment.py file of your model',
            str(homePath), 'acdcPromptSegment.py file (*.py);;All files (*)'
        )[0]
        if not modelFilePath:
            return
    
    return modelFilePath

class QBaseDialog(_base_widgets.QBaseDialog):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

class customAnnotationDialog(QDialog):
    sigDeleteSelecAnnot = Signal(object)

    def __init__(
            self, savedCustomAnnot, parent=None, state=None, 
            predictorOptions=None, reservedShortcuts=None, existingNames=(),
            allowDeleteSaved=True, columnConflict=None
        ):
        """Dialog to set the parameters of a custom annotation.

        Parameters
        ----------
        savedCustomAnnot : dict
            Previously saved annotations {name: state} that can be loaded.
        parent : QWidget, optional
        state : dict, optional
            State of the annotation to modify.
        predictorOptions : dict, optional
            If not None, add the predictor settings (measurements viewer).
            See `apps_measurements_viewer._CustomAnnotationPredictorGroupbox`.
            The viewer also gets the "Overrides phases" option (state key
            'overridesPhases', always written as a bool).
        reservedShortcuts : dict or callable, optional
            {key sequence text: used by} of shortcuts that cannot be used,
            or a callable returning it. A callable is called on OK, so that
            keys taken while the dialog is open (the window stays usable)
            are refused too.
        existingNames : iterable of str, optional
            Names of other annotations that cannot be used.
        allowDeleteSaved : bool, optional
            If True (default), the dialog listing the saved annotations has
            a button to delete them (`sigDeleteSelecAnnot`). False when the
            host cannot persist the deletion (measurements viewer).
        columnConflict : callable, optional
            `columnConflict(name)` returns why the table column `name`
            cannot store the annotation ('' if it can), checked on OK so
            that the dialog stays open with the entered values (measurements
            viewer: `customAnnotColumnConflict`).
        """
        self.cancel = True
        self.loop = None
        self.clickedButton = None
        self.savedCustomAnnot = savedCustomAnnot
        self.allowDeleteSaved = allowDeleteSaved
        self._reservedShortcuts = reservedShortcuts
        self.existingNames = set(existingNames)
        self.columnConflict = columnConflict
        self.hasPredictor = predictorOptions is not None

        self.internalNames = measurements.get_all_acdc_df_colnames(
            include_custom=False
        )

        super().__init__(parent)

        self.setWindowTitle('Custom annotation')
        _window_stacking.set_window_flags_on_top(self, Qt.Window)

        layout = widgets.FormLayout()

        row = 0
        nameInfoTxt = ("""
        <b>Name of the column</b> that will be saved in the <code>acdc_output.csv</code>
        file.<br><br>
        Valid charachters are letters and numbers separate by underscore
        or dash only.<br><br>
        Additionally, some names are <b>reserved</b> because they are used
        by Cell-ACDC for standard measurements.<br><br>
        Internally reserved names:
        """)
        self.nameInfoTxt = (f'{html_utils.paragraph(nameInfoTxt)}')
        self.nameWidget = widgets.formWidget(
            widgets.alphaNumericLineEdit(), addInfoButton=True,
            labelTextLeft='Name: ', parent=self, infoTxt=self.nameInfoTxt
        )
        self.nameWidget.infoButton.disconnect()
        self.nameWidget.infoButton.clicked.connect(self.showNameInfo)
        if state is not None:
            self.nameWidget.widget.setText(state['name'])
        self.nameWidget.widget.textChanged.connect(self.checkName)
        layout.addFormWidget(self.nameWidget, row=row)

        row += 1
        self.nameInfoLabel = QLabel()
        layout.addWidget(
            self.nameInfoLabel, row, 0, 1, 2, alignment=Qt.AlignCenter
        )

        row += 1
        spacing = QSpacerItem(10, 10)
        layout.addItem(spacing, row, 0)

        row += 1
        symbolInfoTxt = ("""
        <b>Symbol</b> that will be drawn on the annotated cell at
        the requested time frame.
        """)
        symbolInfoTxt = (f'{html_utils.paragraph(symbolInfoTxt)}')
        self.symbolWidget = widgets.formWidget(
            widgets.pgScatterSymbolsCombobox(), addInfoButton=True,
            labelTextLeft='Symbol: ', parent=self, infoTxt=symbolInfoTxt
        )
        if state is not None:
            self.symbolWidget.widget.setCurrentText(state['symbol'])
        layout.addFormWidget(self.symbolWidget, row=row)

        row += 1
        if self.hasPredictor:
            shortcutInfoTxt = ("""
            <b>Shortcut</b> that you can use to <b>annotate/un-annotate</b> 
            the displayed cell across its entire video history.<br><br>
            <b>Shift+Shortcut</b> re-evaluates the predictor on the displayed 
            cell.<br><br>Leave empty if you don't need a shortcut.
            """)
        else:
            shortcutInfoTxt = ("""
            <b>Shortcut</b> that you can use to <b>activate/deactivate</b> annotation
            of this event.<br><br> Leave empty if you don't need a shortcut.
            """)
        shortcutInfoTxt = (f'{html_utils.paragraph(shortcutInfoTxt)}')
        self.shortcutWidget = widgets.formWidget(
            widgets.ShortcutLineEdit(), addInfoButton=True,
            labelTextLeft='Shortcut: ', parent=self, infoTxt=shortcutInfoTxt
        )
        if state is not None:
            self.shortcutWidget.widget.setText(state['shortcut'])
        layout.addFormWidget(self.shortcutWidget, row=row)

        row += 1
        descInfoTxt = ("""
        <b>Description</b> will be used as the <b>tool tip</b> that will be
        displayed when you hover with th mouse cursor on the toolbar button
        specific for this annotation
        """)
        descInfoTxt = (f'{html_utils.paragraph(descInfoTxt)}')
        self.descWidget = widgets.formWidget(
            QPlainTextEdit(), addInfoButton=True,
            labelTextLeft='Description: ', parent=self, infoTxt=descInfoTxt
        )
        if state is not None:
            self.descWidget.widget.setPlainText(state['description'])
        layout.addFormWidget(self.descWidget, row=row)

        row += 1
        optionsGroupBox = QGroupBox('Additional options')
        optionsLayout = QGridLayout()
        toggle = widgets.Toggle()
        toggle.setChecked(True)
        self.keepActiveToggle = toggle
        toggleLabel = QLabel('Keep tool active after using it: ')
        colorButtonLabel = QLabel('Symbol color: ')
        self.hideAnnotTooggle = widgets.Toggle()
        self.hideAnnotTooggle.setChecked(True)
        hideAnnotTooggleLabel = QLabel(
            'Hide annotation when button is not active: '
        )
        self.colorButton = widgets.myColorButton(color=(255, 0, 0))
        self.colorButton.clicked.disconnect()
        self.colorButton.clicked.connect(self.selectColor)

        optionsLayout.setColumnStretch(0, 1)
        optRow = 0
        optionsLayout.addWidget(toggleLabel, optRow, 1)
        optionsLayout.addWidget(toggle, optRow, 2)
        optRow += 1
        optionsLayout.addWidget(hideAnnotTooggleLabel, optRow, 1)
        optionsLayout.addWidget(self.hideAnnotTooggle, optRow, 2)
        optionsLayout.setColumnStretch(3, 1)
        optRow += 1
        optionsLayout.addWidget(colorButtonLabel, optRow, 1)
        optionsLayout.addWidget(self.colorButton, optRow, 2)

        # Measurements viewer only: the annotation replaces the phases
        # of the annotated cells (state key 'overridesPhases')
        self.overridesPhasesToggle = None
        if self.hasPredictor:
            overridesPhasesTooltip = (
                'Annotated cells get the annotation '
                'name as their phase on every frame,\n'
                'regardless of the phase translator '
                'rules. If a cell has several annotations\n'
                'with this option, the first one in the list (toolbar order) wins.'
            )
            self.overridesPhasesToggle = widgets.Toggle()
            self.overridesPhasesToggle.setToolTip(overridesPhasesTooltip)
            overridesPhasesLabel = QLabel('Overrides phases: ')
            overridesPhasesLabel.setToolTip(overridesPhasesTooltip)
            optRow += 1
            optionsLayout.addWidget(overridesPhasesLabel, optRow, 1)
            optionsLayout.addWidget(self.overridesPhasesToggle, optRow, 2)

        if state is not None:
            self.keepActiveToggle.setChecked(state.get('keepActive', True))
            self.hideAnnotTooggle.setChecked(state.get('isHideChecked', True))
            if state.get('symbolColor') is not None:
                self.colorButton.setColor(state['symbolColor'])
            if self.overridesPhasesToggle is not None:
                self.overridesPhasesToggle.setChecked(
                    bool(state.get('overridesPhases', False))
                )

        optionsGroupBox.setLayout(optionsLayout)
        layout.addWidget(optionsGroupBox, row, 1, alignment=Qt.AlignCenter)
        optionsInfoButton = QPushButton(self)
        optionsInfoButton.setCursor(Qt.WhatsThisCursor)
        optionsInfoButton.setIcon(QIcon(":info.svg"))
        optionsInfoButton.clicked.connect(self.showOptionsInfo)
        layout.addWidget(optionsInfoButton, row, 3, alignment=Qt.AlignRight)

        row += 1
        layout.addItem(QSpacerItem(5, 5), row, 0)

        self.predictorGroupbox = None
        if self.hasPredictor:
            row += 1
            predictorOptions = {
                'nameGetter': self.nameWidget.widget.text, **predictorOptions
            }
            # Measurements viewer only; local import avoids a circular
            # import (apps_measurements_viewer imports apps)
            from .apps_measurements_viewer import (
                _CustomAnnotationPredictorGroupbox
            )
            self.predictorGroupbox = _CustomAnnotationPredictorGroupbox(
                predictorOptions, 
                predictor=None if state is None else state.get('predictor'),
                autoApply=(
                    False if state is None else state.get('autoApply', False)
                ),
                parent=self
            )
            layout.addWidget(self.predictorGroupbox, row, 1, 1, 3)

        row += 1
        noteText = (
            '<i>NOTE: you can change these options later with<br>'
            '<b>RIGHT-click</b> on the associated left-side <b>toolbar button<b>.</i>'
        )
        noteLabel = QLabel(html_utils.paragraph(noteText, font_size='11px'))
        layout.addWidget(noteLabel, row, 1, 1, 3)

        buttonsLayout = QHBoxLayout()

        self.loadSavedAnnotButton = widgets.OpenFilePushButton(
            '  Load annotation...  '
        )
        if not savedCustomAnnot:
            self.loadSavedAnnotButton.setDisabled(True)
        self.okButton = widgets.okPushButton('  Ok  ')
        cancelButton = widgets.cancelPushButton('Cancel')

        buttonsLayout.addStretch(1)
        buttonsLayout.addWidget(cancelButton)
        buttonsLayout.addSpacing(20)
        buttonsLayout.addWidget(self.loadSavedAnnotButton)
        buttonsLayout.addWidget(self.okButton)

        cancelButton.clicked.connect(self.cancelCallBack)
        self.cancelButton = cancelButton
        self.loadSavedAnnotButton.clicked.connect(self.loadSavedAnnot)
        self.okButton.clicked.connect(self.ok_cb)
        self.okButton.setFocus()

        mainLayout = QVBoxLayout()

        noteTxt = ("""
        Custom annotations will be <b>saved in the <code>acdc_output.csv</code></b><br>
        file as a column with the name you write in the field <b>Name</b><br>
        """)
        noteTxt = (f'{html_utils.paragraph(noteTxt, font_size="15px")}')
        noteLabel = QLabel(noteTxt)
        noteLabel.setAlignment(Qt.AlignCenter)
        mainLayout.addWidget(noteLabel)

        mainLayout.addLayout(layout)
        mainLayout.addStretch(1)
        mainLayout.addSpacing(20)
        mainLayout.addLayout(buttonsLayout)

        self.setLayout(mainLayout)

    def checkName(self, text):
        if not text:
            txt = 'Name cannot be empty'
            self.nameInfoLabel.setText(
                html_utils.paragraph(
                    txt, font_size='11px', font_color='red'
                )
            )
            return
        for name in self.internalNames:
            if name.find(text) != -1:
                txt = (
                    f'"{text}" cannot be part of the name, '
                    'because <b>reserved<b>.'
                )
                self.nameInfoLabel.setText(
                    html_utils.paragraph(
                        txt, font_size='11px', font_color='red'
                    )
                )
                break
        else:
            self.nameInfoLabel.setText('')

    def loadSavedAnnot(self):
        items = list(self.savedCustomAnnot.keys())
        additionalButtons = (
            ('Delete selected annnotations', ) if self.allowDeleteSaved
            else ()
        )
        self.selectAnnotWin = widgets.QDialogListbox(
            'Load annotation parameters',
            'Select annotation to load:', items,
            additionalButtons=additionalButtons,
            parent=self, multiSelection=False
        )
        for button in getattr(self.selectAnnotWin, '_additionalButtons', ()):
            button.disconnect()
            button.clicked.connect(self.deleteSelectedAnnot)
        self.selectAnnotWin.exec_()
        if self.selectAnnotWin.cancel:
            return
        if self.selectAnnotWin.listBox.count() == 0:
            return
        if not self.selectAnnotWin.selectedItemsText:
            self.warnNoItemsSelected()
            return
        selectedName = self.selectAnnotWin.selectedItemsText[-1]
        selectedAnnot = self.savedCustomAnnot[selectedName]
        self.nameWidget.widget.setText(selectedAnnot['name'])
        self.symbolWidget.widget.setCurrentText(selectedAnnot['symbol'])
        self.shortcutWidget.widget.setText(selectedAnnot['shortcut'])
        self.descWidget.widget.setPlainText(selectedAnnot['description'])
        self.colorButton.setColor(selectedAnnot['symbolColor'])
        keySequence = widgets.macShortcutToWindows(selectedAnnot['shortcut'])
        if keySequence:
            self.shortcutWidget.widget.keySequence = widgets.KeySequenceFromText(keySequence)
        # Same options as restored from `state` in __init__
        self.keepActiveToggle.setChecked(selectedAnnot.get('keepActive', True))
        self.hideAnnotTooggle.setChecked(
            selectedAnnot.get('isHideChecked', True)
        )
        if self.predictorGroupbox is not None:
            self.predictorGroupbox.setPredictor(
                selectedAnnot.get('predictor'),
                selectedAnnot.get('autoApply', False)
            )
        if self.overridesPhasesToggle is not None:
            self.overridesPhasesToggle.setChecked(
                bool(selectedAnnot.get('overridesPhases', False))
            )

    def warnNoItemsSelected(self):
        msg = widgets.myMessageBox(parent=self)
        msg.setIcon(iconName='SP_MessageBoxWarning')
        msg.setWindowTitle('Delete annotation?')
        msg.addText('You didn\'t select any annotation!')
        msg.addButton('  Ok  ')
        msg.exec_()

    def deleteSelectedAnnot(self):
        msg = widgets.myMessageBox(parent=self)
        msg.setIcon(iconName='SP_MessageBoxWarning')
        msg.setWindowTitle('Delete annotation?')
        msg.addText('Are you sure you want to delete the selected annotations?')
        msg.addButton('Yes')
        cancelButton = msg.addButton(' Cancel ')
        msg.exec_()
        if msg.clickedButton == cancelButton:
            return
        for item in self.selectAnnotWin.listBox.selectedItems():
            name = item.text()
            self.savedCustomAnnot.pop(name)
        self.sigDeleteSelecAnnot.emit(self.selectAnnotWin.listBox.selectedItems())
        items = list(self.savedCustomAnnot.keys())
        self.selectAnnotWin.listBox.clear()
        self.selectAnnotWin.listBox.addItems(items)

    def selectColor(self):
        color = self.colorButton.color()
        self.colorButton.origColor = color
        self.colorButton.colorDialog.setCurrentColor(color)
        _window_stacking.set_window_flags_on_top(
            self.colorButton.colorDialog, Qt.Window, parent=self
        )
        self.colorButton.colorDialog.open()
        w = self.width()
        left = self.pos().x()
        colorDialogTop = self.colorButton.colorDialog.pos().y()
        self.colorButton.colorDialog.move(w+left+10, colorDialogTop)

    def showOptionsInfo(self):
        info = ("""
        <b>Keep tool active after using it</b>: Choose whether the tool
        should stay active or not after annotating.<br><br>
        <b>Hide annotation when button is not active</b>: Choose whether
        annotation on the cell/object should be visible only if the
        button is active or also when it is not active.<br>
        <i>NOTE: annotations are <b>always stored</b> no matter whether
        they are visible or not.</i><br><br>
        <b>Symbol color</b>: Choose color of the symbol that will be used
        to label annotated cell/object.
        """)
        if self.overridesPhasesToggle is not None:
            info = (f"""{info}<br><br>
            <b>Overrides phases</b>: Annotated cells get the annotation
            name as their <b>phase on every frame</b>, regardless of the
            time point to phase translator rules (which apply only to the
            other cells). If a cell has several annotations with this
            option, the first one in the list (toolbar order) wins.
            """)
        info = (f'{html_utils.paragraph(info)}')
        msg = widgets.myMessageBox()
        msg.setIcon()
        msg.setWindowTitle(f'Additional options info')
        msg.addText(info)
        msg.addButton('   Ok   ')
        msg.exec_()

    def ok_cb(self, checked=True):
        self.cancel = False
        self.clickedButton = self.okButton
        self.close()

    def cancelCallBack(self, checked=True):
        self.cancel = True
        self.clickedButton = self.cancelButton
        self.close()

    def showNameInfo(self):
        msg = widgets.myMessageBox()
        listView = widgets.readOnlyQList(msg)
        listView.addItems(self.internalNames)
        # listView.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        msg.information(
            self, 'Annotation Name info', self.nameInfoTxt,
            widgets=listView
        )

    def reservedShortcuts(self):
        """Current {key sequence text: used by} (see `__init__`)."""
        reserved = self._reservedShortcuts
        return dict((reserved() if callable(reserved) else reserved) or {})

    def closeEvent(self, event):
        if self.clickedButton is None or self.clickedButton==self.cancelButton:
            # cancel button or closed with 'x' button
            self.cancel = True
            # Return from `exec_` so that the caller sees the cancel
            if self.loop is not None:
                self.loop.exit()
            return

        if self.clickedButton==self.okButton and not self.nameWidget.widget.text():
            msg = QMessageBox()
            msg.critical(
                self, 'Empty name', 'The name cannot be empty!', msg.Ok
            )
            event.ignore()
            self.cancel = True
            return

        if self.clickedButton==self.okButton and self.nameInfoLabel.text():
            msg = widgets.myMessageBox()
            listView = widgets.listWidget(msg)
            listView.addItems(self.internalNames)
            listView.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
            name = self.nameWidget.widget.text()
            txt = (
                f'"{name}" cannot be part of the name, '
                'because it is <b>reserved</b> for standard measurements '
                'saved by Cell-ACDC.<br><br>'
                'Internally reserved names:'
            )
            msg.critical(
                self, 'Not a valid name', html_utils.paragraph(txt),
                widgets=listView
            )
            event.ignore()
            self.cancel = True
            return

        name = self.nameWidget.widget.text()
        if self.clickedButton==self.okButton and name in self.existingNames:
            msg = widgets.myMessageBox(wrapText=False)
            msg.warning(
                self, 'Name already used', html_utils.paragraph(
                    f'A custom annotation called "{name}" already exists.'
                )
            )
            event.ignore()
            self.cancel = True
            return

        conflict = (
            self.columnConflict(name) if self.columnConflict is not None
            else ''
        )
        if self.clickedButton==self.okButton and conflict:
            msg = widgets.myMessageBox()
            msg.warning(
                self, 'Name cannot be used', html_utils.paragraph(
                    f'<code>{html.escape(name)}</code> cannot be used as '
                    f'annotation column: {html.escape(conflict)}<br><br>'
                    'Choose a different name.'
                )
            )
            event.ignore()
            self.cancel = True
            return

        shortcut = self.shortcutWidget.widget.text().strip()
        usedBy = None
        if self.clickedButton==self.okButton and shortcut:
            usedBy = self.reservedShortcuts().get(
                QKeySequence(shortcut).toString()
            )
        if usedBy is not None:
            msg = widgets.myMessageBox(wrapText=False)
            msg.warning(
                self, 'Shortcut already used', html_utils.paragraph(
                    f'The shortcut "{html.escape(shortcut)}" is already used '
                    f'by "{html.escape(usedBy)}". Choose a different shortcut.'
                )
            )
            event.ignore()
            self.cancel = True
            return
        
        predictor = None
        if self.predictorGroupbox is not None:
            try:
                predictor = self.predictorGroupbox.validatePredictor()
            except Exception as err:
                msg = widgets.myMessageBox(wrapText=False)
                msg.warning(
                    self, 'Invalid predictor', 
                    html_utils.paragraph(html.escape(str(err)))
                )
                event.ignore()
                self.cancel = True
                return
        
        if self.hasPredictor:
            usage = (
                'select a cell and press the shortcut '
                '(or activate the button and RIGHT-CLICK\n'
                'on the cell) to annotate it at the all frames of its video history'
            )
        else:
            usage = 'activate the button and RIGHT-CLICK on cell to annotate'
        self.toolTip = qutils.wrap_tooltip(
            f'Name: {self.nameWidget.widget.text()}\n\n'
            f'Usage: {usage}\n\n'
            f'Description: {self.descWidget.widget.toPlainText()}\n\n'
            f'SHORTCUT: "{self.shortcutWidget.widget.text()}"'
        )

        symbol = self.symbolWidget.widget.currentText()
        self.symbol = re.findall(r"\'(.+)\'", symbol)[0]

        self.state = {
            'type': 'Single time-point',
            'name': self.nameWidget.widget.text(),
            'symbol':  self.symbolWidget.widget.currentText(),
            'shortcut': self.shortcutWidget.widget.text(),
            'description': self.descWidget.widget.toPlainText(),
            'keepActive': self.keepActiveToggle.isChecked(),
            'isHideChecked': self.hideAnnotTooggle.isChecked(),
            'symbolColor': self.colorButton.color()
        }
        if self.predictorGroupbox is not None:
            self.state['predictor'] = predictor
            self.state['autoApply'] = (
                self.predictorGroupbox.autoApplyCheckBox.isChecked()
            )
        if self.overridesPhasesToggle is not None:
            # Always written: modifying an annotation replaces its state
            self.state['overridesPhases'] = bool(
                self.overridesPhasesToggle.isChecked()
            )

        if self.loop is not None:
            self.loop.exit()

    def exec_(self):
        self.show(block=True)
    def show(self, block=False):
        super().show()
        if block:
            self.loop = QEventLoop()
            self.loop.exec_()

class _PointsLayerAppearanceGroupbox(QGroupBox):
    sigValueChanged = Signal(object)
    
    def __init__(
            self, 
            *args, 
            backend: Literal['pyqtgraph', 'vispy']='pyqtgraph',
            is_3d=False,
            add_opacity_slider=False
        ):
        super().__init__(*args)

        self._backend = backend
        self._add_opacity_slider = add_opacity_slider
        self._is_3d = is_3d
        
        self.setTitle('Points appearance')

        layout = widgets.FormLayout()

        '----------------------------------------------------------------------' 
        row = 0
        symbolInfoTxt = ("""
            <b>Symbol</b> used to draw the points.
        """)
        symbolInfoTxt = (f'{html_utils.paragraph(symbolInfoTxt)}')
        if backend == 'pyqtgraph':
            symbolCombobox = widgets.pgScatterSymbolsCombobox()
        elif backend == 'vispy':
            symbolCombobox = widgets.VisPyMarkersSymbolsCombobox()
            
        self.symbolWidget = widgets.formWidget(
            symbolCombobox, addInfoButton=True,
            labelTextLeft='Symbol: ', parent=self, infoTxt=symbolInfoTxt,
            stretchWidget=False
        )
        layout.addFormWidget(self.symbolWidget, row=row)
        symbolCombobox.currentTextChanged.connect(self.emitSigValueChanged)
        '----------------------------------------------------------------------' 

        '----------------------------------------------------------------------' 
        row += 1
        self.colorButton = widgets.myColorButton(color=(255, 0, 0))
        self.colorWidget = widgets.formWidget(
            self.colorButton, stretchWidget=True,
            labelTextLeft='Colour: ', parent=self
        )
        layout.addFormWidget(self.colorWidget, align=Qt.AlignLeft, row=row)
        self.colorButton.clicked.disconnect()
        self.colorButton.clicked.connect(self.selectColor)
        self.colorButton.sigColorChanging.connect(self.emitSigValueChanged)
        '----------------------------------------------------------------------' 

        '----------------------------------------------------------------------' 
        row += 1
        self.sizeSpinBox = widgets.SpinBox()
        self.sizeSpinBox.setValue(5)
        self.sizeWidget = widgets.formWidget(
            self.sizeSpinBox, stretchWidget=True,
            labelTextLeft='Size: ', parent=self
        )
        layout.addFormWidget(self.sizeWidget, row=row)
        self.sizeSpinBox.valueChanged.connect(self.emitSigValueChanged)
        '----------------------------------------------------------------------' 
        
        '----------------------------------------------------------------------' 
        self.zHeightSpinBox = widgets.DummyWidget()
        if not is_3d:
            row += 1
            self.addZheightSpinbox(row)
            layout.addFormWidget(self.zHeightWidget, row=row)
        '----------------------------------------------------------------------'

        '----------------------------------------------------------------------' 
        row += 1
        shortcutInfoTxt = ("""
        <b>Shortcut</b> that you can use to <b>hide/show</b> points.
        """)
        shortcutInfoTxt = (f'{html_utils.paragraph(shortcutInfoTxt)}')
        self.shortcutWidget = widgets.formWidget(
            widgets.ShortcutLineEdit(), addInfoButton=True,
            labelTextLeft='Shortcut: ', parent=self, infoTxt=shortcutInfoTxt
        )
        layout.addFormWidget(self.shortcutWidget, row=row)
        '----------------------------------------------------------------------'
        
        '----------------------------------------------------------------------' 
        self.opacitySlider = widgets.DummyWidget()
        if add_opacity_slider:
            row += 1
            self.opacitySlider = widgets.sliderWithSpinBox(
                title_loc='in_line', 
                isFloat=True, 
                parent=self,
                normalize_factor=20
            )
            self.opacitySlider.setValue(0.3)
            self.opacitySlider.setRange(0.0, 1.0)
            self.opacitySlider.setSingleStep(0.05)
            self.opacitySlider.setDecimals(2)
            self.opacityWidget = widgets.formWidget(
                self.opacitySlider, stretchWidget=True,
                labelTextLeft='Opacity: ', parent=self
            )
            layout.addFormWidget(self.opacityWidget, row=row)
            self.opacitySlider.valueChanged.connect(self.emitSigValueChanged)
        '----------------------------------------------------------------------' 

        self.setLayout(layout)
    
    def emitSigValueChanged(self, *args):
        self.sigValueChanged.emit(self.state())
    
    def addZheightSpinbox(self, row: int):
        zHeightTooltip = (
            'If "Z-depth" is greater than 1, the points will be annotated '
            'in all the z-slices in the range '
            '`z - (Z-depth/2) < z < z + (Z-depth/2)`\n'
            'where `z` is the center z-slice of the added point.'
        )
        self.zHeightSpinBox = widgets.OddSpinBox()
        self.zHeightSpinBox.setValue(1)
        self.zHeightSpinBox.setMinimum(1)
        self.zHeightWidget = widgets.formWidget(
            self.zHeightSpinBox, stretchWidget=True,
            labelTextLeft='Z-depth: ', parent=self,
            toolTip=zHeightTooltip
        )
        self.zHeightSpinBox.valueChanged.connect(self.emitSigValueChanged)
    
    def restoreState(self, state: dict):
        key_widget_setter_mapper = {
            'shortcut': self.shortcutWidget.widget.setText,
            'color': self.colorButton.setColor,
            'symbol': self.symbolWidget.widget.setCurrentText,
            'pointSize': self.sizeSpinBox.setValue,
            'zHeight': self.zHeightSpinBox.setValue,
            'opacity': self.opacitySlider.setValue
        }
        for key, setter in key_widget_setter_mapper.items():
            value = state.get(key)
            if value is None:
                continue
            
            setter(value)
    
    def selectColor(self):
        color = self.colorButton.color()
        self.colorButton.origColor = color
        self.colorButton.colorDialog.setCurrentColor(color)
        _window_stacking.set_window_flags_on_top(
            self.colorButton.colorDialog, Qt.Window, parent=self
        )
        self.colorButton.colorDialog.open()    
        w = self.width()
        left = self.pos().x()
        colorDialogTop = self.colorButton.colorDialog.pos().y()
        self.colorButton.colorDialog.move(w+left+10, colorDialogTop)
    
    def state(self):
        r,g,b,a = self.colorButton.color().getRgb()
        _state = {
            'symbol': self.symbolWidget.widget.currentText(), 
            'color': (r,g,b),
            'pointSize': self.sizeSpinBox.value(),
            'shortcut': self.shortcutWidget.widget.text()
        }
        if not self._is_3d:
            _state['zHeight'] = self.zHeightSpinBox.value()
        
        if self._add_opacity_slider:
            _state['opacity'] = self.opacitySlider.value()
        
        return _state

class AddPointsLayerDialog(QBaseDialog):
    sigClosed = Signal()
    sigCriticalReadTable = Signal(str)
    sigLoadedTable = Signal(object, str)
    sigCheckClickEntryTableEndnameExists = Signal(str, bool)

    def __init__(
            self, 
            channelNames=None, 
            imagesPath='', 
            SizeT=1, 
            hideCentroidsSection=False,
            hideWeightedCentroidsSection=False,
            hideFromTableSection=False,
            hideManualEntrySection=False,
            hideWithMouseClicksSection=False,
            parent=None,
            reservedShortcuts=None,
        ):
        """`reservedShortcuts` : {key sequence text: used by} of shortcuts
        that cannot be used (refused on OK, the dialog stays open), or a
        callable returning it, called on OK (the dialog is not modal, so
        keys can be taken while it is open)."""
        self.cancel = True
        super().__init__(parent)

        self._parent = parent
        self._reservedShortcuts = reservedShortcuts

        self.imagesPath = imagesPath

        self.setWindowTitle('Add points layer')
        _window_stacking.set_window_flags_on_top(self, Qt.Window)

        mainLayout = QVBoxLayout()

        scrollArea = widgets.ScrollArea()
        typeGroupbox = QGroupBox('Points to draw')
        typeLayout = QGridLayout()
        typeGroupbox.setLayout(typeLayout)
        typeLayout.addItem(QSpacerItem(10,1), 0, 0)
        typeLayout.setColumnStretch(0, 0)
        typeLayout.setColumnStretch(2, 1)
        vSpacing = 15
        
        row = 0
        
        sections = (
            ('addCentroidsSection', hideCentroidsSection),
            ('addWeightedCentroidsSection', hideWeightedCentroidsSection),
            ('addFromTableSection', hideFromTableSection),
            ('addManualEntrySection', hideManualEntrySection),
            ('addWithMouseClicksSection', hideWithMouseClicksSection)
        )
        radioButtonChecked = False
        for section, hideSection in sections:
            addFunc = getattr(self, section)
            row, sectionWidgets = addFunc(
                row, typeLayout, 
                imagesPath=imagesPath, 
                SizeT=SizeT,
                channelNames=channelNames
            )
            if not hideSection:
                spacer = QSpacerItem(1, vSpacing)
                typeLayout.addItem(spacer, row, 0)
                row += 1
                if not radioButtonChecked:
                    sectionWidgets[0].setChecked(True)
                    radioButtonChecked = True
                continue
            
            for widget in sectionWidgets:
                widget.setVisible(False)

        self.scrollArea = scrollArea
        scrollArea.setWidget(typeGroupbox)

        self.appearanceGroupbox = _PointsLayerAppearanceGroupbox()
        self.appearanceGroupbox.sizeSpinBox.setValue(3)

        buttonsLayout = widgets.CancelOkButtonsLayout()

        buttonsLayout.okButton.clicked.connect(self.ok_cb)
        buttonsLayout.cancelButton.clicked.connect(self.close)
        self.buttonsLayout = buttonsLayout

        mainLayout.addWidget(scrollArea)
        mainLayout.addSpacing(20)
        _layout = QHBoxLayout()
        _layout.addWidget(self.appearanceGroupbox)
        _layout.addStretch(1)
        mainLayout.addLayout(_layout)
        mainLayout.addSpacing(20)
        mainLayout.addLayout(buttonsLayout)

        self.setLayout(mainLayout)

        self.setFont(fonts.font)
    
    def addCentroidsSection(self, row, layout, **kwargs):
        sectionWidgets = []
        self.centroidsRadiobutton = QRadioButton('Centroids')
        layout.addWidget(self.centroidsRadiobutton, row, 0, 1, 2)
        sectionWidgets.append(self.centroidsRadiobutton)
        
        self.centroidsRadiobutton.setChecked(True)
        return row + 1, sectionWidgets
    
    def addWeightedCentroidsSection(
            self, row, layout, channelNames=None, **kwargs
        ):
        if channelNames is None:
            channelNames = []
            
        sectionWidgets = []
        
        self.weightedCentroidsRadiobutton = QRadioButton('Weighted centroids')
        layout.addWidget(self.weightedCentroidsRadiobutton, row, 0, 1, 2)
        sectionWidgets.append(self.weightedCentroidsRadiobutton)

        row += 1
        label = QLabel('Weighing channel: ')
        label.setEnabled(False)
        layout.addWidget(label, row, 1)
        sectionWidgets.append(label)
        
        self.channelNameForWeightedCentr = widgets.QCenteredComboBox()
        if channelNames:
            self.channelNameForWeightedCentr.addItems(channelNames)
        self.channelNameForWeightedCentr.setDisabled(True)
        layout.addWidget(self.channelNameForWeightedCentr, row, 2)
        sectionWidgets.append(self.channelNameForWeightedCentr)

        self.weightedCentroidsRadiobutton.toggled.connect(label.setEnabled)
        self.weightedCentroidsRadiobutton.toggled.connect(
            self.channelNameForWeightedCentr.setEnabled
        )
        
        return row + 1, sectionWidgets
    
    def addFromTableSection(
            self, row, layout, imagesPath='', SizeT=1, **kwargs
        ):
        sectionWidgets = []
        
        self.fromTableRadiobutton = QRadioButton('From table')
        layout.addWidget(self.fromTableRadiobutton, row, 0, 1, 2)
        sectionWidgets.append(self.fromTableRadiobutton)
        self.fromTableRadiobutton.widgets = []
        
        row += 1
        self.tablePath = widgets.ElidingLineEdit()
        self.tablePath.label = QLabel('Table file path: ')
        layout.addWidget(self.tablePath.label, row, 1)
        layout.addWidget(self.tablePath, row, 2)
        self.fromTableRadiobutton.widgets.append(self.tablePath)
        sectionWidgets.append(self.tablePath.label)
        sectionWidgets.append(self.tablePath)

        browseButton = widgets.browseFileButton(
            start_dir=imagesPath, ext={'Table': ['.csv', '.h5']}
        )
        layout.addWidget(browseButton, row, 3)
        browseButton.sigPathSelected.connect(self.tablePathSelected)
        self.browseTableButton = browseButton
        self.fromTableRadiobutton.widgets.append(browseButton)
        sectionWidgets.append(browseButton)

        row += 1
        self.xColName = widgets.QCenteredComboBox()
        self.xColName.addItem('None')
        self.xColName.label = QLabel('X coord. column: ')
        layout.addWidget(self.xColName.label, row, 1)
        layout.addWidget(self.xColName, row, 2)
        self.xColName.currentTextChanged.connect(self.checkColNameX)
        self.fromTableRadiobutton.widgets.append(self.xColName)
        sectionWidgets.append(self.xColName.label)
        sectionWidgets.append(self.xColName)

        row += 1
        self.yColName = widgets.QCenteredComboBox()
        self.yColName.addItem('None')
        self.yColName.label = QLabel('Y coord. column: ')
        layout.addWidget(self.yColName.label, row, 1)
        layout.addWidget(self.yColName, row, 2)
        self.yColName.currentTextChanged.connect(self.checkColNameY)
        self.fromTableRadiobutton.widgets.append(self.yColName)
        sectionWidgets.append(self.yColName.label)
        sectionWidgets.append(self.yColName)

        row += 1
        self.zColName = widgets.QCenteredComboBox()
        self.zColName.addItem('None')
        self.zColName.label = QLabel('Z coord. column: ')
        layout.addWidget(self.zColName.label, row, 1)
        layout.addWidget(self.zColName, row, 2)
        self.zColName.currentTextChanged.connect(self.checkColNameZ)
        self.fromTableRadiobutton.widgets.append(self.zColName)
        sectionWidgets.append(self.zColName.label)
        sectionWidgets.append(self.zColName)

        row += 1
        self.tColName = widgets.QCenteredComboBox()
        self.tColName.addItem('None')
        self.tColName.label = QLabel('Frame index column: ')
        self.tColRequiresGroupingCheckbox = QCheckBox('Group by unique values')
        layout.addWidget(self.tColName.label, row, 1)
        layout.addWidget(self.tColName, row, 2)
        layout.addWidget(self.tColRequiresGroupingCheckbox, row, 4)
        self.fromTableRadiobutton.widgets.append(self.tColName)
        self.fromTableRadiobutton.widgets.append(
            self.tColRequiresGroupingCheckbox
        )
        sectionWidgets.append(self.tColName.label)
        sectionWidgets.append(self.tColName)
        sectionWidgets.append(self.tColRequiresGroupingCheckbox)

        tColNameTooltip = (
'Select the column containing the frame index (starting from 0).\n\n'
'Alternatively, you can select any column whose values identify the rows '
'belonging to each frame.\n'
'Each unique value is treated as a separate frame and assigned a frame index according to its order in the table.\n\n'
'In the latter case, make sure to check the "Group by unique values" checkbox.'
        )
        self.tColName.label.setToolTip(tColNameTooltip)
        self.tColName.setToolTip(tColNameTooltip)

        tColGroupCheckboxTooltip = (
'Check this box if the selected column does not contain frame indices, '
'but rather contains values that identify the rows belonging to each frame.\n\n'
'Each unique value will be treated as a separate frame and assigned a frame index according to its order in the table.'
        )
        self.tColRequiresGroupingCheckbox.setToolTip(tColGroupCheckboxTooltip)

        if SizeT == 1:
            self.tColName.clear()
            self.tColName.addItem('None')
            self.tColName.label.setVisible(False)
            self.tColName.setVisible(False)
            self.tColRequiresGroupingCheckbox.setVisible(False)
        
        self.fromTableRadiobutton.toggled.connect(self.enableRadioButtonWidgets)
        self.enableRadioButtonWidgets(False, sender=self.fromTableRadiobutton)
        
        return row + 1, sectionWidgets
    
    def addManualEntrySection(self, row, layout, SizeT=1, **kwargs):
        sectionWidgets = []
        
        self.manualEntryRadiobutton = QRadioButton('Manual entry')
        layout.addWidget(self.manualEntryRadiobutton, row, 0, 1, 2)
        self.manualEntryRadiobutton.widgets = []
        sectionWidgets.append(self.manualEntryRadiobutton)
        
        row += 1
        self.manualXspinbox = widgets.NumericCommaLineEdit()
        self.manualXspinbox.label = QLabel('X coords: ')
        layout.addWidget(self.manualXspinbox.label, row, 1)
        layout.addWidget(self.manualXspinbox, row, 2)
        self.manualEntryRadiobutton.widgets.append(self.manualXspinbox)
        sectionWidgets.append(self.manualXspinbox.label)
        sectionWidgets.append(self.manualXspinbox)

        row += 1
        self.manualYspinbox = widgets.NumericCommaLineEdit()
        self.manualYspinbox.label = QLabel('Y coords: ')
        layout.addWidget(self.manualYspinbox.label, row, 1)
        layout.addWidget(self.manualYspinbox, row, 2)
        self.manualEntryRadiobutton.widgets.append(self.manualYspinbox)
        sectionWidgets.append(self.manualYspinbox.label)
        sectionWidgets.append(self.manualYspinbox)

        row += 1
        self.manualZspinbox = widgets.NumericCommaLineEdit()
        self.manualZspinbox.label = QLabel('Z coords: ')
        layout.addWidget(self.manualZspinbox.label, row, 1)
        layout.addWidget(self.manualZspinbox, row, 2)
        self.manualEntryRadiobutton.widgets.append(self.manualZspinbox)
        sectionWidgets.append(self.manualZspinbox.label)
        sectionWidgets.append(self.manualZspinbox)

        row += 1
        self.manualTspinbox = widgets.NumericCommaLineEdit()
        self.manualTspinbox.label = QLabel('Frame numbers: ')
        layout.addWidget(self.manualTspinbox.label, row, 1)
        layout.addWidget(self.manualTspinbox, row, 2)
        self.manualEntryRadiobutton.widgets.append(self.manualTspinbox)
        sectionWidgets.append(self.manualTspinbox.label)
        sectionWidgets.append(self.manualTspinbox)

        if SizeT == 1:
            self.manualTspinbox.setVisible(False)
            self.manualTspinbox.label.setVisible(False)
        
        self.manualEntryRadiobutton.toggled.connect(self.enableRadioButtonWidgets)
        self.enableRadioButtonWidgets(False, sender=self.manualEntryRadiobutton)
        
        return row + 1, sectionWidgets
    
    def addWithMouseClicksSection(self, row, layout, imagesPath='', **kwargs):
        sectionWidgets = []
        
        self.clickEntryIsLoadedDf = None
        
        self.clickEntryRadiobutton = QRadioButton('Add points with mouse clicks')
        layout.addWidget(self.clickEntryRadiobutton, row, 0, 1, 2) 
        self.clickEntryRadiobutton.widgets = [] 
        sectionWidgets.append(self.clickEntryRadiobutton)
        
        row += 1
        self.snapToMaxToggle = widgets.Toggle()
        self.snapToMaxToggle.label = QLabel('Snap to closest maximum: ')
        layout.addWidget(self.snapToMaxToggle.label, row, 1)
        layout.addWidget(
            self.snapToMaxToggle, row, 2, alignment=Qt.AlignCenter
        )
        sectionWidgets.append(self.snapToMaxToggle.label)
        sectionWidgets.append(self.snapToMaxToggle)
        
        self.snapToMaxInfoButton = widgets.infoPushButton()
        layout.addWidget(self.snapToMaxInfoButton, row, 3)
        sectionWidgets.append(self.snapToMaxInfoButton)
        
        self.snapToMaxInfoButton.clicked.connect(self.showSnapToMaxButton)
        self.clickEntryRadiobutton.widgets.append(self.snapToMaxToggle)
        self.clickEntryRadiobutton.widgets.append(self.snapToMaxInfoButton)
        
        row += 1
        self.autoPilotToggle = widgets.Toggle()
        self.autoPilotToggle.label = QLabel('Use auto-pilot: ')
        layout.addWidget(self.autoPilotToggle.label, row, 1)
        layout.addWidget(
            self.autoPilotToggle, row, 2, alignment=Qt.AlignCenter
        )
        sectionWidgets.append(self.autoPilotToggle.label)
        sectionWidgets.append(self.autoPilotToggle)
        self.autoPilotInfoButton = widgets.infoPushButton()
        layout.addWidget(self.autoPilotInfoButton, row, 3)
        sectionWidgets.append(self.autoPilotInfoButton)
        
        self.autoPilotInfoButton.clicked.connect(self.showAutoPilotInfo)
        self.clickEntryRadiobutton.widgets.append(self.autoPilotToggle)
        self.clickEntryRadiobutton.widgets.append(self.autoPilotInfoButton)
        
        row += 1
        self.clickEntryTableEndname = widgets.alphaNumericLineEdit()
        self.clickEntryTableEndname.setText('points_added_by_clicking')
        self.clickEntryTableEndname.setAlignment(Qt.AlignCenter)
        self.clickEntryTableEndname.label = QLabel('Table endname: ')
        loadButton = widgets.browseFileButton(
            start_dir=imagesPath, ext={'CSV': '.csv'}
        )
        layout.addWidget(loadButton, row, 3)
        sectionWidgets.append(loadButton)
        
        loadButton.sigPathSelected.connect(self.loadClickEntryTable)
        self.loadButton = loadButton
        self.clickEntryLoadTableButton = loadButton
        layout.addWidget(self.clickEntryTableEndname.label, row, 1)
        layout.addWidget(self.clickEntryTableEndname, row, 2)
        self.clickEntryRadiobutton.widgets.append(self.clickEntryTableEndname)
        self.clickEntryTableEndname.editingFinished.connect(
            self.emitCheckClickEntryTableEndnameExists
        )
        sectionWidgets.append(self.clickEntryTableEndname)
        sectionWidgets.append(self.clickEntryTableEndname.label)
        
        row += 1
        instructionsText = html_utils.paragraph(
            '<br><i>Left-click</i> to annotate a new point with a new id.<br><br>'
            '<i>Right-click</i> to annotate a point with the same id<br><br>'
            '<i>Same click used to delete objects</i> to annotate<br>'
            'a point with id = 0 (negative prompt)<br><br>'
            '<i>Click</i> on point to delete it',
            font_size='11px'
        )
        self.instructionsLabel = QLabel(instructionsText)
        self.instructionsLabel.label = QLabel('Instructions')
        layout.addWidget(self.instructionsLabel.label, row, 1)
        layout.addWidget(self.instructionsLabel, row, 2)
        self.clickEntryRadiobutton.widgets.append(self.instructionsLabel)
        sectionWidgets.append(self.instructionsLabel)
        sectionWidgets.append(self.instructionsLabel.label)
        
        self.clickEntryRadiobutton.toggled.connect(self.enableRadioButtonWidgets)
        self.clickEntryRadiobutton.toggled.connect(
            self.emitCheckClickEntryTableEndnameExists
        )
        self.enableRadioButtonWidgets(False, sender=self.clickEntryRadiobutton)
        
        return row + 1, sectionWidgets
    
    def emitCheckClickEntryTableEndnameExists(self, *args, **kwargs):
        if not self.clickEntryRadiobutton.isChecked():
            return
        self.clickEntryIsLoadedDf = None
        tableEndName = self.clickEntryTableEndname.text()
        self.sigCheckClickEntryTableEndnameExists.emit(
            tableEndName, False
        )
    
    def loadClickEntryTable(self, csv_path):
        self.clickEntryIsLoadedDf = None
        posData = load.loadData(csv_path, 'points')
        posData.getBasenameAndChNames(qparent=self)
        basename = posData.basename
        filename = os.path.basename(csv_path)
        filename, ext = os.path.splitext(filename)
        if not basename.endswith('_'):
            basename = f'{basename}_'
            
        endname = filename[len(basename):]
        self.clickEntryTableEndname.setText(endname)
        self.sigCheckClickEntryTableEndnameExists.emit(
            endname, True
        )
        
    def showAutoPilotInfo(self):
        msg = widgets.myMessageBox(wrapText=False)
        txt = html_utils.paragraph("""
            With <b>Auto-pilot</b> mode active, Cell-ACDC will <b>automatically zoom</b> on 
            to an object<br>
            to allow you clicking on the points you want to add.<br><br>
            You can then go to the <b>next object</b> by pressing the 
            <code>Enter</code> key or go back to the<br>
            <b>previous object</b> by pressing <code>Backspace</code>.
        """)
        msg.information(self, 'Auto-pilot info', txt)
    
    def showSnapToMaxButton(self):
        msg = widgets.myMessageBox(wrapText=False)
        txt = html_utils.paragraph("""
            With <bSnap to closest maximum</b> mode active, Cell-ACDC will 
            <b>automatically add the point</b><br>
            to the closest maximum within the point footprint (defined in 
            the appearance settings).
        """)
        msg.information(self, 'Snap to closest maximum info', txt)
    
    def closeEvent(self, event):
        self.sigClosed.emit()
    
    def enableRadioButtonWidgets(self, enabled, sender=None):
        if sender is None:
            sender = self.sender()
        for widget in sender.widgets:
            widget.setDisabled(not enabled)
            try:
                widget.label.setDisabled(not enabled)
            except:
                pass
    
    def _readTable(self, path):
        return load.load_df_points_layer(path)
    
    def tryAutoFillColNames(self, df):
        if 'x' in df.columns:
            self.xColName.setCurrentText('x')
        
        if 'y' in df.columns:
            self.yColName.setCurrentText('y')
        
        if 'z' in df.columns:
            self.zColName.setCurrentText('z')
        
        if 'frame_i' in df.columns:
            self.tColName.setCurrentText('frame_i')
    
    def tablePathSelected(self, path):
        self.tablePath.setText(path)
        try:
            df = self._readTable(path)
            self.xColName.addItems(df.columns)
            self.yColName.addItems(df.columns)
            self.zColName.addItems(df.columns)
            self.tColName.addItems(df.columns)
            self.tryAutoFillColNames(df)
            self.sigLoadedTable.emit(df, os.path.basename(path))
            self.browseTableButton.confirmAction()
        except Exception as e:
            traceback_format = traceback.format_exc()
            self.sigCriticalReadTable.emit(traceback_format)
            self.criticalReadTable(path, traceback_format)
            self.tablePath.setText('')
        
    
    def criticalLenMismatchManualEntry(self):
        txt = html_utils.paragraph(f"""
            X coords and Y coords must have the <b>same length</b>.
        """)
        msg = widgets.myMessageBox(showCentered=False, wrapText=False)
        msg.critical(self, f'X and Y have different length', txt)
        
    def criticalColNameIsNone(self, axis):        
        txt = html_utils.paragraph(f"""
            The "{axis.upper()} coord. column" <b>cannot be "None"</b>
        """)
        msg = widgets.myMessageBox(showCentered=False, wrapText=False)
        msg.critical(self, f'{axis.upper()} coord. is None', txt)
    
    def criticalReadTable(self, path, traceback_format):
        txt = html_utils.paragraph(f"""
            Something went <b>wrong when reading the table</b> from the 
            following path:<br><br>
            <code>{path}</code><br><br>
            See the <b>error message below</b>.
        """)
        msg = widgets.myMessageBox(showCentered=False, wrapText=False)
        detailsText = traceback_format
        msg.critical(
            self, 'Error when reading table', txt, detailsText=detailsText)

    def criticalEmptyTablePath(self):
        txt = html_utils.paragraph(f"""
            The table file path <b>cannot be empty</b>.
        """)
        msg = widgets.myMessageBox(showCentered=False, wrapText=False)
        msg.critical(self, 'Table file path is empty', txt)   

    def state(self):
        _state = self.appearanceGroupbox.state() 
        return _state

    def _checkSelectedColName(self, colName, label):
        labelsToCheck = ['z', 'y', 'x']
        labelsToCheck.remove(label)
        for labelToCheck in labelsToCheck:
            if colName.find(labelToCheck) != -1:
                break
        else:
            return True

        txt = html_utils.paragraph(f"""
            Are you sure that the {label.upper()} coord. column should contain 
            the letter <code>{labelToCheck}<code>?
        """)
        
        msg = widgets.myMessageBox(wrapText=False)
        _, noButton, yesButton = msg.warning(
            self, 'Check column name', txt, 
            buttonsTexts=('Cancel', 'No, let me correct it', 'Yes, I am')
        )
        if msg.cancel or msg.clickedButton == noButton:
            return False
        return True
    
    def checkColNameX(self, text):
        accepted = self._checkSelectedColName(text, 'x')
        if accepted: 
            return
        self.xColName.setCurrentText('None')
    
    def checkColNameY(self, text):
        accepted = self._checkSelectedColName(text, 'y')
        if accepted: 
            return
        self.yColName.setCurrentText('None')
    
    def checkColNameZ(self, text):
        accepted = self._checkSelectedColName(text, 'z')
        if accepted: 
            return
        self.zColName.setCurrentText('None')

    def warnShortcutAlreadyUsed(self, shortcut, usedBy):
        msg = widgets.myMessageBox(wrapText=False)
        msg.warning(
            self, 'Shortcut already used', html_utils.paragraph(
                f'The shortcut "{html.escape(shortcut)}" is already used by '
                f'"{html.escape(usedBy)}". Choose a different shortcut.'
            )
        )

    def reservedShortcuts(self):
        """Current {key sequence text: used by} (see `__init__`)."""
        reserved = self._reservedShortcuts
        return dict((reserved() if callable(reserved) else reserved) or {})

    def ok_cb(self):
        shortcut = self.appearanceGroupbox.shortcutWidget.widget.text().strip()
        usedBy = None
        if shortcut:
            usedBy = self.reservedShortcuts().get(
                QKeySequence(shortcut).toString()
            )
        if usedBy is not None:
            self.warnShortcutAlreadyUsed(shortcut, usedBy)
            return

        self.pointsData = {}
        self.loadedDfInfo = None
        self.loadedDf = None
        self.weighingChannel = ''
        if self.fromTableRadiobutton.isChecked():
            tablePath = self.tablePath.text()
            if not tablePath:
                self.criticalEmptyTablePath()
                return
            
            try:
                df = self._readTable(tablePath)
                tColName = self.tColName.currentText()
                xColName = self.xColName.currentText()
                yColName = self.yColName.currentText()
                zColName = self.zColName.currentText()

                tColRequiresGrouping = (
                    self.tColRequiresGroupingCheckbox.isChecked()
                )

                self.loadedDfInfo = {
                    'filepath': tablePath,
                    't': tColName, 
                    'z': zColName, 
                    'y': yColName, 
                    'x': xColName,
                    't_col_requires_grouping': tColRequiresGrouping
                }
                
                self._df_to_pointsData(
                    df, tColName, zColName, yColName, xColName, 
                    tColRequiresGrouping=tColRequiresGrouping
                )
                    
            except Exception as e:
                traceback_format = traceback.format_exc()
                self.sigCriticalReadTable.emit(traceback_format)
                self.criticalReadTable(tablePath, traceback_format)
                return
            
            if self.xColName.currentText() == 'None':
                self.criticalColNameIsNone('x')
                return
            if self.yColName.currentText() == 'None':
                self.criticalColNameIsNone('y')
                return
            
            self.layerType = os.path.basename(self.tablePath.text())
            self.layerTypeIdx = 2
        elif self.centroidsRadiobutton.isChecked():
            self.layerType = 'Centroids'
            self.layerTypeIdx = 0
        elif self.weightedCentroidsRadiobutton.isChecked():
            channel = self.channelNameForWeightedCentr.currentText()
            self.weighingChannel = channel
            self.layerType = f'Centroids weighted by channel {channel}'
            self.layerTypeIdx = 1
        elif self.manualEntryRadiobutton.isChecked():
            xx = self.manualXspinbox.values()
            yy = self.manualYspinbox.values()
            if len(xx) != len(yy):
                self.criticalLenMismatchManualEntry()
                return
            zz = self.manualZspinbox.values()
            tt = [t+1 for t in self.manualTspinbox.values()]
            df = pd.DataFrame({'x': xx, 'y': yy, 'id': np.arange(1, len(xx)+1)})
            if tt:
                df['t'] = tt
                tCol = 't'
            else:
                tCol = 'None'
            if zz:
                df['z'] = zz
                zCol = 'z'
            else:
                zCol = 'None'
            
            self._df_to_pointsData(df, tCol, zCol, 'y', 'x')
            
            self.layerType = 'Manual entry'
            self.layerTypeIdx = 3
        elif self.clickEntryRadiobutton.isChecked():
            self.layerType = ('Click to annotate point')
            self.description = (
                'Left-click to add a point, click on point to delete it.\n'
                'With auto-pilot you can navigate through object with Up/Down arrows.'
            )
            self.clickEntryTableEndnameText = self.clickEntryTableEndname.text()
            self.layerTypeIdx = 4
        
        self.cancel = False
        symbol = self.appearanceGroupbox.symbolWidget.widget.currentText()
        self.symbol = re.findall(r"\'(.+)\'", symbol)[0]
        self.symbolText = symbol
        self.color = self.appearanceGroupbox.colorButton.color()
        self.pointSize = self.appearanceGroupbox.sizeSpinBox.value()
        self.zHeight = self.appearanceGroupbox.zHeightSpinBox.value()
        shortcutWidget = self.appearanceGroupbox.shortcutWidget
        self.shortcut = shortcutWidget.widget.text()
        self.keySequence = shortcutWidget.widget.keySequence
        self.close()
    
    def _df_to_pointsData(
            self, df, tColName, zColName, yColName, xColName, 
            tColRequiresGrouping=False
        ):
        self.pointsData = load.loaded_df_to_points_data(
            df, tColName, zColName, yColName, xColName, t_col_requires_grouping=tColRequiresGrouping
        )
    
    def showEvent(self, event) -> None:
        if self._parent is None:
            screen = self.screen()
        else:
            screen = self._parent.screen()
        screenWidth = screen.size().width()
        screenHeight = screen.size().height()
        
        maxHeight = screenHeight - 100
        
        buttonHeight = self.buttonsLayout.okButton.minimumSizeHint().height()
        height = (
            self.scrollArea.minimumHeightNoScrollbar()
            + self.appearanceGroupbox.sizeHint().height()
            + buttonHeight + 70
        )
        width = self.scrollArea.minimumWidthNoScrollbar() + 50
        
        height = min(height, maxHeight)
        
        self.resize(width, height)
        
        screenLeft = screen.geometry().x()
        screenTop = screen.geometry().y()
        w, h = self.width(), self.height()
        left = int(screenLeft + screenWidth/2 - w/2)
        top = int(screenTop + screenHeight/2 - h/2 - 20)

        self.move(left, top)

class EditPointsLayerAppearanceDialog(QBaseDialog):
    sigClosed = Signal()
    sigValueChanged = Signal(object)

    def __init__(
            self, 
            backend: Literal['pyqtgraph', 'vispy']='pyqtgraph', 
            is_3d=False,
            add_opacity_slider=False,
            hide_on_close=False,
            title='Points Layer Properties',
            parent=None
        ):
        self.cancel = True
        super().__init__(parent)

        self._parent = parent
        self._backend = backend
        self._is_3d = is_3d
        self._add_opacity_slider = add_opacity_slider
        self._hide_on_close = hide_on_close

        self.setWindowTitle(title)
        _window_stacking.set_window_flags_on_top(self, Qt.Window)

        mainLayout = QVBoxLayout()

        self.appearanceGroupbox = _PointsLayerAppearanceGroupbox(
            backend=backend, 
            is_3d=is_3d, 
            add_opacity_slider=add_opacity_slider
        )
        
        self.appearanceGroupbox.sigValueChanged.connect(self.emitValueChanged)

        buttonsLayout = widgets.CancelOkButtonsLayout()

        buttonsLayout.okButton.clicked.connect(self.ok_cb)
        buttonsLayout.cancelButton.clicked.connect(self.close)

        mainLayout.addWidget(self.appearanceGroupbox)
        mainLayout.addSpacing(20)
        mainLayout.addLayout(buttonsLayout)

        self.setLayout(mainLayout)

        self.setFont(fonts.font)
    
    def emitValueChanged(self, *args):
        self.sigValueChanged.emit(self.appearanceGroupbox.state())
    
    def restoreState(self, state):
        self.appearanceGroupbox.restoreState(state)
    
    def closeEvent(self, event):
        if self._hide_on_close:
            event.ignore()
            self.hide()
        else:
            super().closeEvent(event)
        self.sigClosed.emit()
    
    def force_close(self):
        self._hide_on_close = False
        self.close()
    
    def state(self):
        _state = self.appearanceGroupbox.state()
        return _state
    
    def ok_cb(self):
        self.cancel = False
        symbol = self.appearanceGroupbox.symbolWidget.widget.currentText()
        self.symbol = symbol
        if self._backend == 'pyqtgraph':
            self.symbol = re.findall(r"\'(.+)\'", symbol)[0]
        self.color = self.appearanceGroupbox.colorButton.color()
        self.pointSize = self.appearanceGroupbox.sizeSpinBox.value()
        
        self.zHeight = None
        if not self._is_3d:
            self.zHeight = self.appearanceGroupbox.zHeightSpinBox.value()
        
        self.opacity = 1.0
        if self._add_opacity_slider:
            self.opacity = self.appearanceGroupbox.opacitySlider.value()
        
        shortcutWidget = self.appearanceGroupbox.shortcutWidget
        self.shortcut = shortcutWidget.widget.text()
        self.keySequence = shortcutWidget.widget.keySequence
        if self._hide_on_close:
            self.hide()
        else:
            self.close()


class FilenameEntryFormatter:
    @staticmethod
    def format_entry_text(text: str) -> str:
        text = to_alphanumeric(text or '')
        text = text.replace(' ', '_')
        return text.replace('.', '_')

    @staticmethod
    def build_filename_preview(basename: str, text: str, ext: str) -> str:
        if not text:
            return f'{basename}{ext}'

        text = text.replace(' ', '_')
        if basename:
            if basename.endswith('_'):
                return f'{basename}{text}{ext}'
            return f'{basename}_{text}{ext}'

        return f'{text}{ext}'

    @staticmethod
    def invalid_chars_warning_text(characters: set[str]) -> str:
        statement = 'is <b>not a valid</b> character'
        if len(characters) > 1:
            statement = 'are <b>not valid</b> characters'

        characters_str = ''.join(characters)
        characters_str = html.escape(characters_str)
        warning_text = html_utils.span(f"""
            WARNING: "<code>{characters_str}</code>" {statement}.<br>
        """)
        return (
            f'{warning_text}'
            '<i>Valid characters are letters, numbers, underscore, and dash.</i>'
        )

    @staticmethod
    def is_valid_name(name: str) -> bool:
        return bool(name) and is_alphanumeric_filename(name)

class filenameDialog(QDialog):
    def __init__(
            self, ext='.npz', basename='', title='Insert file name',
            hintText='', existingNames='', parent=None, allowEmpty=True,
            helpText='', defaultEntry='', resizeOnShow=True,
            additionalButtons=None, addDoNotSaveButton=False,
            caseInsensitiveNames=False
        ):
        self.cancel = True
        super().__init__(parent)

        self.resizeOnShow = resizeOnShow
        # If True, `existingNames` are matched ignoring the case (e.g., names
        # of files on case-insensitive file systems)
        self.caseInsensitiveNames = caseInsensitiveNames

        if hintText.find('segmentation') != -1:
            if helpText:
                helpText = (f'{helpText}')
            helpText_loc = ("""
                With Cell-ACDC you can create as many segmentation files 
                <b>as you want</b>.<br><br>
                If you plan to create <b>only one file</b> then you can leave the 
                text entry <b>empty</b>.<br>
                Cell-ACDC will save the segmentation file with the filename 
                ending with <code>_segm.npz</code>.<br><br>
                However, <b>we recommend to insert some text</b> that will easily 
                allow you <b>to identify</b> what is the segmentation file about.<br><br>
                For example, if you are about to segment the channel 
                <code>phase_contr</code>, you could write 
                <code>phase_contr</code>.<br>
                Cell-ACDC will then save the file with the
                filename ending with <code>_segm_phase_contr.npz</code>.<br><br>
                This way you can create <b>multiple segmentation files</b>, 
                for example one for each channel or one for each segmentation model.<br><br>
                Note that the <b>numerical features and annotations</b> will be saved 
                in a CSV file ending with the same text as the segmentation file,<br> 
                e.g., ending with <code>_acdc_output_phase_contr.csv</code>.
            """)
            helpText = (f'{helpText}{html_utils.paragraph(helpText_loc)}')

        self.isSegmFile = basename.endswith('_segm')
        self.allowEmpty = allowEmpty
        self.basename = basename
        if ext and not ext.startswith('.'):
            ext = f'.{ext}'
        self.ext = ext

        self.setWindowTitle(title)
        _window_stacking.set_window_flags_on_top(self, Qt.Window)

        layout = QVBoxLayout()
        entryLayout = QGridLayout()
        buttonsLayout = QHBoxLayout()

        hintLabel = QLabel(hintText)

        basenameLabel = QLabel(basename)

        self.lineEdit = widgets.alphaNumericLineEdit(onlyWarn=True)
        self.lineEdit.setAlignment(Qt.AlignCenter)
        defaultEntry = FilenameEntryFormatter.format_entry_text(defaultEntry)
        self.lineEdit.setText(defaultEntry)

        extLabel = QLabel(ext)

        self.filenameLabel = QLabel()
        self.filenameLabel.setText(f'{basename}{ext}')

        entryLayout.addWidget(basenameLabel, 0, 1)
        entryLayout.addWidget(self.lineEdit, 0, 2)
        entryLayout.addWidget(extLabel, 0, 3)
        entryLayout.addWidget(
            self.filenameLabel, 1, 1, 1, 3, alignment=Qt.AlignCenter
        )
        # entryLayout.setColumnStretch(0, 1)
        entryLayout.setColumnStretch(2, 1)
        
        self.warningInvalidCharLabel = QLabel()

        okButton = widgets.okPushButton('Ok')
        cancelButton = widgets.cancelPushButton('Cancel')
        self.okButton = okButton

        buttonsLayout.addStretch()
        buttonsLayout.addWidget(cancelButton)

        if addDoNotSaveButton:
            doNotSaveButton = widgets.noPushButton('Do not save')
            doNotSaveButton.clicked.connect(self.doNotSave_cb)
            buttonsLayout.addWidget(doNotSaveButton)
            self.doNotSave = False

        buttonsLayout.addSpacing(20)
        if helpText:
            helpButton = widgets.helpPushButton('Help...')
            helpButton.clicked.connect(partial(self.showHelp, helpText))
            buttonsLayout.addWidget(helpButton)
        if additionalButtons is not None:
            for button in additionalButtons:
                buttonsLayout.addWidget(button)
        buttonsLayout.addWidget(okButton)

        cancelButton.clicked.connect(self.close)
        okButton.clicked.connect(self.ok_cb)
        self.lineEdit.textChanged.connect(self.updateFilename)
        self.lineEdit.sigInvalidCharactersEntered.connect(
            self.warnInvalidCharactersEntered
        )
        
        self.existingNames = []
        if existingNames:
            self.existingNames = existingNames
            # self.lineEdit.editingFinished.connect(self.checkExistingNames)

        layout.addWidget(hintLabel)
        layout.addSpacing(20)
        layout.addLayout(entryLayout)
        layout.addSpacing(10)
        layout.addWidget(self.warningInvalidCharLabel)
        layout.addStretch(1)
        layout.addSpacing(20)
        layout.addLayout(buttonsLayout)

        self.setLayout(layout)
        self.setFont(fonts.font)

        if defaultEntry:
            self.updateFilename(defaultEntry)
    
    def doNotSave_cb(self):
        msg = widgets.myMessageBox()
        txt = html_utils.paragraph(
            'Are you sure you do <b>not</b> want to save the file?'
        )
        noButton, yesButton = msg.warning(
            self, 'Do not save?', txt, buttonsTexts=('No', 'Yes')
        )
        if msg.clickedButton == noButton:
            return
        
        self.doNotSave = True
        self.cancel = False
        self.close()
        
    def showHelp(self, text):
        text = html_utils.paragraph(text)
        msg = widgets.myMessageBox(wrapText=False)
        msg.information(self, 'Filename help', text)

    def _text(self):
        return self.lineEdit.text()
    
    def warnInvalidCharactersEntered(self, characters: set[str]):
        warning_text = FilenameEntryFormatter.invalid_chars_warning_text(
            characters
        )
        self.warningInvalidCharLabel.setText(warning_text)

    def checkExistingNames(self):
        candidates = (self._text(), self.filenameLabel.text())
        existingNames = self.existingNames
        if self.caseInsensitiveNames:
            candidates = [name.casefold() for name in candidates]
            existingNames = [name.casefold() for name in existingNames]
        is_existing = any(name in existingNames for name in candidates)
        if not is_existing:
            return True

        filename = self.filenameLabel.text()
        msg = widgets.myMessageBox()
        txt = html_utils.paragraph(
            'The following file<br><br>'
            f'<code>{filename}</code><br><br>'
            'is <b>already existing</b>.<br><br>'
            'Do you want to <b>overwrite</b> the existing file?'
        )
        noButton, yesButton = msg.warning(
            self, 'File name existing', txt, buttonsTexts=('No', 'Yes')
        )
        return msg.clickedButton == yesButton

    def updateFilename(self, text):
        if self.lineEdit.invalidCharacters():
            return

        self.filenameLabel.setText(
            FilenameEntryFormatter.build_filename_preview(
                self.basename, text, self.ext
            )
        )
        
        self.warningInvalidCharLabel.setText('')

    def checkEmptyText(self):
        if self.allowEmpty:
            return True
        
        if self._text():
            return True
       
        msg = widgets.myMessageBox()
        msg.critical(
            self, 'Empty text', 
            html_utils.paragraph('Text entry field <b>cannot be empty</b>')
        )
        return False
    
    def checkSegmFilename(self):
        if not self.isSegmFile:
            return True
        
        if 'segm' not in self._text():
            return True
       
        msg = widgets.myMessageBox()
        txt = html_utils.paragraph(
            'The text appended to the filename cannot contain the text '
            '"segm".<br><br>'
            'Sorry, that would confuse me. Thank you for your patience!'
        )
        msg.critical(
            self, 'Cannot use "segm" in filename', txt
        )
        return False
    
    def ok_cb(self, checked=True):
        if self.warningInvalidCharLabel.text():
            return
        
        valid = self.checkExistingNames()
        if not valid:
            return
        
        valid = self.checkEmptyText()
        if not valid:
            return
        
        valid = self.checkSegmFilename()
        if not valid:
            return
        
        self.filename = self.filenameLabel.text()
        self.entryText = self._text()
        self.cancel = False
        self.close()

    def closeEvent(self, event):
        if hasattr(self, 'loop'):
            self.loop.exit()

    def exec_(self):
        self.show(block=True)

    def show(self, block=False):
        super().show()
        if self.resizeOnShow:
            self.lineEdit.setMinimumWidth(self.lineEdit.width()*2)
        self.okButton.setDefault(True)
        if block:
            self.loop = QEventLoop()
            self.loop.exec_()
        

class wandToleranceWidget(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)

        self.slider = widgets.sliderWithSpinBox(title='Tolerance')
        self.slider.setMaximum(255)
        self.slider._layout.setColumnStretch(2, 21)

        self.setLayout(self.slider.layout)

class TrackSubCellObjectsDialog(QBaseDialog):
    def __init__(self, basename='', parent=None):
        self.cancel = True
        super().__init__(parent=parent)
    
        self.setWindowTitle('Track sub-cellular objects parameters')

        mainLayout = QVBoxLayout()
        entriesLayout = widgets.FormLayout()

        row = 0
        infoTxt = html_utils.paragraph("""
            Select <b>behaviour with untracked objects</b>:<br><br>
            NOTE: this utility <b>always create new files</b>.
            Original segmentation masks <br>are not modified</b>.
        """)
        options = (
            'Delete sub-cellular objects that do not belong to any cell',
            'Delete cells that do not have any sub-cellular object',
            'Delete both cells and sub-cellular objects without an assignment',
            'Only track the objects and keep all the non-tracked objects'
        )
        combobox = widgets.QCenteredComboBox()
        combobox.addItems(options)
        self.optionsWidget = widgets.formWidget(
            combobox, addInfoButton=True, labelTextLeft='Tracking mode: ',
            infoTxt=infoTxt
        )
        entriesLayout.addFormWidget(self.optionsWidget, row=row)
        
        row += 1
        infoTxt = html_utils.paragraph("""
            Re-label sub-cellular objects before assigning them to the cell.<br><br> 
            Activate this option if you have <b>merged sub-cellular objects</b>   
            that must be separated, or the segmentation is a <b>boolean mask</b> 
            (i.e., semantic segmentation).
        """)
        self.relabelSubObjLab = widgets.formWidget(
            widgets.Toggle(), addInfoButton=True, stretchWidget=False,
            labelTextLeft='Re-label sub-cellular objects before tracking: ', 
            infoTxt=infoTxt
        )
        entriesLayout.addFormWidget(self.relabelSubObjLab, row=row)

        row += 1
        IoAtext = html_utils.paragraph("""
            Enter a <b>minimum percentage (0-1) of the sub-cellular object's area</b><br>
            that MUST overlap with the parent cell to be considered belonging to a cell:
        """)
        spinbox = widgets.CenteredDoubleSpinbox()
        spinbox.setMaximum(1)
        spinbox.setValue(0.5)
        spinbox.setSingleStep(0.1)
        self.IoAwidget = widgets.formWidget(
            spinbox, addInfoButton=True, labelTextLeft='IoA threshold: ',
            infoTxt=IoAtext
        )
        entriesLayout.addFormWidget(self.IoAwidget, row=row)

        row += 1
        infoTxt = html_utils.paragraph("""
            The third segmentation file is the result of <b>subtracting the 
            sub-cellular objects from the parent objects</b><br><br>
            This is useful if, for example, you need to compute measurements 
            only from the cytoplasm (i.e., the sub-cellular object is the nucleus).
        """)
        self.createThirdSegmWidget = widgets.formWidget(
            widgets.Toggle(), addInfoButton=True, stretchWidget=False,
            labelTextLeft='Create third segmentation: ', infoTxt=infoTxt
        )
        entriesLayout.addFormWidget(self.createThirdSegmWidget, row=row)

        row += 1
        infoTxt = html_utils.paragraph("""
            Text to append at the end of the third segmentation file.<br><br>
            The third segmentation file is the result of <b>subtracting the 
            sub-cellular objects from the parent objects</b><br><br>
            This is useful if, for example, you need to compute measurements 
            only from the cytoplasm (i.e., the sub-cellular object is the nucleus).
        """)
        lineEdit = widgets.alphaNumericLineEdit()
        lineEdit.setText('difference')
        lineEdit.setAlignment(Qt.AlignCenter)
        self.appendTextWidget = widgets.formWidget(
            lineEdit, addInfoButton=True, labelTextLeft='Text to append: ', 
            infoTxt=infoTxt
        )
        entriesLayout.addFormWidget(self.appendTextWidget, row=row)
        self.appendTextWidget.setDisabled(True)
        

        self.createThirdSegmWidget.widget.toggled.connect(
            self.createThirdSegmToggled
        )

        buttonsLayout = widgets.CancelOkButtonsLayout()

        buttonsLayout.okButton.clicked.connect(self.ok_cb)
        buttonsLayout.cancelButton.clicked.connect(self.close)

        mainLayout.addLayout(entriesLayout)
        mainLayout.addSpacing(20)
        mainLayout.addLayout(buttonsLayout)

        self.setLayout(mainLayout)
        self.setFont(fonts.font)
    
    def createThirdSegmToggled(self, checked):
        self.appendTextWidget.setDisabled(not checked)
    
    def ok_cb(self):
        self.cancel = False
        if self.createThirdSegmWidget.widget.isChecked():
            if not self.appendTextWidget.widget.text():
                msg = widgets.myMessageBox(showCentered=False, wrapText=False)
                txt = html_utils.paragraph(
                    'When creating the third segmentation file, '
                    '<b>the name to append cannot be empty!</b>'
                )
                msg.critical(self, 'Empty name', txt)
                return
                
        self.trackSubCellObjParams = {
            'how': self.optionsWidget.widget.currentText(),
            'IoA': self.IoAwidget.widget.value(),
            'createThirdSegm': self.createThirdSegmWidget.widget.isChecked(),
            'relabelSubObjLab': self.relabelSubObjLab.widget.isChecked(),
            'thirdSegmAppendedText': self.appendTextWidget.widget.text()
        }
        self.close()

def askDeleteUncheckedExistingMeasurements(
        parent, unchecked_existing_colnames, acdc_df_path=None,
        locations=None, num_positions=None, exp_foldername=None
    ):
    """Ask whether to delete the existing measurement columns that the
    user did not select. Only the listed columns are deleted. Returns
    `(cancel, delete)`.

    `locations` (`{colname: [Position folder names]}`) and `num_positions`
    (number of Positions checked) show which Positions have a column, when
    not all of them. `exp_foldername` is the experiment folder of the tables.
    """
    msg = widgets.myMessageBox()
    msg.setWidth(500)
    if acdc_df_path:
        msg.addShowInFileManagerButton(acdc_df_path)
    folder_txt = ''
    if exp_foldername:
        folder_txt = (
            f'Experiment folder: <code>{html.escape(exp_foldername)}</code>'
            '<br><br>'
        )
    txt = html_utils.paragraph(
        f'{folder_txt}'
        'You chose to <b>not save</b> some measurements that are '
        '<b>already present</b> in the saved <code>acdc_output.csv</code> '
        'file.<br><br>'
        'Do you want to <b>delete</b> these measurements or '
        '<b>keep</b> them?<br><br>'
        'Only the listed measurements are deleted.<br><br>'
        'Existing measurements not selected:'
    )
    items = []
    for colname in unchecked_existing_colnames:
        positions = (locations or {}).get(colname) or []
        positions = [pos for pos in positions if pos]
        is_partial = (
            num_positions is not None and num_positions > 1
            and 0 < len(positions) < num_positions
        )
        if is_partial:
            colname = f'{colname}   (only in {", ".join(positions)})'
        items.append(colname)
    listView = widgets.readOnlyQList(msg)
    listView.addItems(items)
    _, delButton, keepButton = msg.warning(
        parent, 'Unchecked existing measurements', txt,
        widgets=listView, buttonsTexts=('Cancel', 'Delete', 'Keep')
    )
    return msg.cancel, msg.clickedButton == delButton

class SetMeasurementsDialog(QBaseDialog):
    sigClosed = Signal()
    sigCancel = Signal()
    sigRestart = Signal()
    sigNumberChannelsRequested = Signal(int)
    sigSelectedMetricsChanged = Signal()

    def __init__(
            self, loadedChNames, notLoadedChNames, 
            isZstack=None, isSegm3D=None,
            favourite_funcs=None, parent=None, allPos_acdc_df_cols=None,
            acdc_df_path=None, posData=None, addCombineMetricCallback=None,
            allPosData=None, is_concat=False, isSingleSelection=False,
            state=None, addDoNotAskAgainCheckbox=False,
            allPos_acdc_df_cols_per_pos=None,
            addCustomChannels=False
        ):
        """`allPos_acdc_df_cols` are the columns of the existing tables: on
        OK the dialog asks whether to delete the ones that are measurements
        and are not selected. `allPos_acdc_df_cols_per_pos` (optional) are
        the columns of each table, in the order of `allPosData`: each table
        is then checked with the combined measurements of its Position."""
        super().__init__(parent=parent)
        
        if (isZstack is None or isSegm3D is None) and not addCustomChannels:
            raise ValueError('isZstack and isSegm3D cannot be None if addCustomChannels is False')
                
        self.checkBoxedGroup = QButtonGroup()
        self.checkBoxedGroup.setExclusive(isSingleSelection)

        _window_stacking.set_window_flags_on_top(self, Qt.Window)

        self.cancel = True

        self.delExistingCols = False
        # True when the user answered the Delete/Keep question about
        # existing measurements that are not selected (see `ok_cb`)
        self.uncheckedExistingAsked = False
        self.existingUncheckedColnames = []
        self.existingUncheckedRps = []
        self.okClicked = False
        self.is_concat = is_concat
        self.allPos_acdc_df_cols = allPos_acdc_df_cols
        self.allPos_acdc_df_cols_per_pos = allPos_acdc_df_cols_per_pos
        self.existingUncheckedLocations = {}
        self.acdc_df_path = acdc_df_path
        self.allPosData = allPosData
        self._posData = posData
        self._isSegm3D = isSegm3D
        self.doNotWarn = False
        self.doNotAskAgain = False
        self.addCustomChannels = addCustomChannels
        # Store dialog parameters for dynamic widget creation
        self.isZstack = isZstack
        self.isSegm3D = isSegm3D
        self.favourite_funcs = favourite_funcs
        self.posData = posData
        self.custom_channels_added = 0

        self.setWindowTitle('Set measurements')
        # self.setWindowFlags(Qt.Window | Qt.WindowStaysOnTopHint)

        layout = QVBoxLayout()
        
        topLayout = QHBoxLayout()
        
        self.doNotAskAgainToggle = widgets.Toggle(
            label_text='Use the same selection for all following selected experiment folders'
        )
        self.doNotAskAgainToggle.setVisible(addDoNotAskAgainCheckbox)
        topLayout.addWidget(self.doNotAskAgainToggle)
        
        self.searchWidget = widgets.ButtonSearchWidget(loadingType=None)
        self.searchWidget.search_input.setPlaceholderText('Search measurements...')
        self.searchWidget.search_input.setToolTip(
            'Search measurement names and descriptions, including typos and '
            'synonyms. Choose a result with Up/Down and Enter, or click it, '
            'to reveal and highlight the measurement without checking it.'
        )
        self.searchWidget.search_input.setMinimumWidth(250)
        self.searchWidget.search_input.setMaximumWidth(16777215)
        topLayout.addStretch(5)
        topLayout.addWidget(self.searchWidget)
        topLayout.setStretch(0, 0)
        topLayout.setStretch(2, 3)
                
        mainScrollArea = widgets.ScrollArea()
        self.mainScrollArea = mainScrollArea
        mainScrollAreaWidget = QWidget()
        mainScrollArea.setWidget(mainScrollAreaWidget)
        
        groupsLayout = QGridLayout()
        self.groupsLayout = groupsLayout
        
        mainScrollAreaWidget.setLayout(groupsLayout)
        
        buttonsLayout = QHBoxLayout()

        self.chNameGroupboxes = []
        self.all_metrics = []

        col = 0
        for col, chName in enumerate(loadedChNames):
            if chName is None:
                continue
            channelGBox = widgets.channelMetricsQGBox(
                isZstack, chName, isSegm3D, favourite_funcs=favourite_funcs,
                posData=posData, is_concat=is_concat, add_custom_metrics=addCustomChannels
            )
            channelGBox.chName = chName
            groupsLayout.addWidget(channelGBox, 0, col, 3, 1)
            self.chNameGroupboxes.append(channelGBox)
            channelGBox.sigDelClicked.connect(self.delMixedChannelCombineMetric)
            channelGBox.sigCheckboxToggled.connect(self.channelCheckboxToggled)
            channelGBox.toggled.connect(self.channelGroupboxToggled)
            groupsLayout.setColumnStretch(col, 5)
            self.all_metrics.extend([c.text() for c in channelGBox.checkBoxes])

        current_col = col+1
        for col, chName in enumerate(notLoadedChNames):
            if chName is None:
                continue
            channelGBox = widgets.channelMetricsQGBox(
                isZstack, chName, isSegm3D, favourite_funcs=favourite_funcs,
                posData=posData, is_concat=is_concat, add_custom_metrics=addCustomChannels
            )
            channelGBox.setChecked(False)
            channelGBox.chName = chName
            groupsLayout.addWidget(channelGBox, 0, current_col, 3, 1)
            self.chNameGroupboxes.append(channelGBox)
            groupsLayout.setColumnStretch(current_col, 5)
            channelGBox.sigDelClicked.connect(self.delMixedChannelCombineMetric)
            channelGBox.sigCheckboxToggled.connect(self.channelCheckboxToggled)
            channelGBox.toggled.connect(self.channelGroupboxToggled)
            current_col += 1
            self.all_metrics.extend([c.text() for c in channelGBox.checkBoxes])

        current_col += 1

        # Add custom channels button if enabled
        if addCustomChannels:
            self.addCustomChannelsButton = widgets.addPushButton(
                'Add input'
            )
            self.addCustomChannelsButton.clicked.connect(self._addCustomChannelWidget)
            # Add button as a new column in the groupsLayout
            self.groupsLayout.addWidget(
                self.addCustomChannelsButton, 1, current_col, alignment=Qt.AlignTop
            )
            self.groupsLayout.setColumnStretch(current_col, 1)

        if posData is None:
            isTimelapse = False
        else:
            isTimelapse = posData.SizeT>1
        size_metrics_desc = measurements.get_size_metrics_desc(
            isSegm3D, isTimelapse
        )
        if not isSegm3D:
            size_metrics_desc = {
                key:val for key,val in size_metrics_desc.items()
                if not key.endswith('_3D')
            }
        
        row = 0
        sizeMetricsQGBox = widgets._metricsQGBox(
            size_metrics_desc, 'Physical measurements',
            favourite_funcs=favourite_funcs, isZstack=isZstack,
            addCalcForEachZsliceToggle=isSegm3D,
            doesWarnOnUncheck=True
        )
        self.all_metrics.extend([c.text() for c in sizeMetricsQGBox.checkBoxes])
        self.sizeMetricsQGBox = sizeMetricsQGBox
        for sizeCheckbox in sizeMetricsQGBox.checkBoxes:
            sizeCheckbox.toggled.connect(self.sizeMetricToggled)
        groupsLayout.addWidget(sizeMetricsQGBox, row, current_col)
        groupsLayout.setRowStretch(0, 1)
        groupsLayout.setColumnStretch(current_col, 3)
        row += 1

        props_info_txt_mapper = measurements.get_props_info_txt_mapper(
            isSegm3D=isSegm3D
        )
        rp_desc = props_info_txt_mapper
        regionPropsQGBox = widgets._metricsQGBox(
            rp_desc, 'Morphological properties',
            favourite_funcs=favourite_funcs, isZstack=isZstack
        )
        self.regionPropsQGBox = regionPropsQGBox
        for rpCheckbox in regionPropsQGBox.checkBoxes:
            rpCheckbox.toggled.connect(self.rpMetricToggled)
        groupsLayout.addWidget(regionPropsQGBox, row, current_col)
        groupsLayout.setRowStretch(1, 2)
        self.all_metrics.extend([c.text() for c in regionPropsQGBox.checkBoxes])
        row += 1
        
        # Custom metrics that are channel indipendent
        self.chIndipendCustomeMetricsQGBox = None
        out = measurements.ch_indipend_custom_metrics_desc(
            isZstack, isSegm3D=isSegm3D,
        )
        ch_indipend_custom_metrics_desc = out
        if ch_indipend_custom_metrics_desc:
            self.chIndipendCustomeMetricsQGBox = widgets._metricsQGBox(
                ch_indipend_custom_metrics_desc, 
                'Channel indipendent custom measurements',
                favourite_funcs=favourite_funcs, isZstack=isZstack,
                parent=self
            )
            groupsLayout.addWidget(
                self.chIndipendCustomeMetricsQGBox, row, current_col
            )
            groupsLayout.setRowStretch(1, 1)
            row += 1

        desc, equations = measurements.combine_mixed_channels_desc(
            isSegm3D=isSegm3D, posData=posData, available_cols=self.all_metrics
        )
        self.mixedChannelsCombineMetricsQGBox = None
        if desc:
            self.mixedChannelsCombineMetricsQGBox = widgets._metricsQGBox(
                desc, 'Mixed channels combined measurements',
                favourite_funcs=favourite_funcs, isZstack=isZstack,
                equations=equations, addDelButton=True
            )
            self.mixedChannelsCombineMetricsQGBox.sigDelClicked.connect(
                self.delMixedChannelCombineMetric
            )
            groupsLayout.addWidget(
                self.mixedChannelsCombineMetricsQGBox, row, current_col
            )
            groupsLayout.setRowStretch(1, 1)
            if not self.is_concat:
                self.setDisabledMetricsRequestedForCombined(False)
                self.mixedChannelsCombineMetricsQGBox.toggled.connect(
                    self.setDisabledMetricsRequestedForCombined
                )
                for combCheckbox in self.mixedChannelsCombineMetricsQGBox.checkBoxes:
                    combCheckbox.toggled.connect(
                        self.setDisabledMetricsRequestedForCombined
                    )
            else:
                for combCheckbox in self.mixedChannelsCombineMetricsQGBox.checkBoxes:
                    combCheckbox.toggled.connect(
                        self.mixedChannelsMetricToggled
                    )
            row += 1

        if addCustomChannels:
            # Keep the add-input button at the right side of the metrics column.
            self.groupsLayout.removeWidget(self.addCustomChannelsButton)
            self.groupsLayout.addWidget(
                self.addCustomChannelsButton, 1, current_col + 1,
                alignment=Qt.AlignTop
            )
            self.groupsLayout.setColumnStretch(current_col + 1, 1)

        self.last_row = row
        self.last_col = current_col

        okButton = widgets.okPushButton('   Ok   ')
        self.okButton = okButton
        cancelButton = widgets.cancelPushButton('Cancel')
        self.cancelButton = cancelButton
        if addCombineMetricCallback is not None:
            addCombineMetricButton = widgets.addPushButton(
                'Add combined measurement...'
            )
            addCombineMetricButton.clicked.connect(addCombineMetricCallback)
        self.okButton = okButton

        loadLastSelButton = widgets.reloadPushButton('Load last selection...')
        self.loadLastSelButton = loadLastSelButton
        self.selectAllButton = widgets.selectAllPushButton()

        buttonsLayout.addStretch(1)
        buttonsLayout.addWidget(cancelButton)
        buttonsLayout.addSpacing(20)
        if isSegm3D:
            selectAll3DButton = widgets.selectAllPushButton(
                suffix_text_select='only 3D metrics',
                suffix_text_deselect='all 3D metrics'
            )
            selectAll3DButton.sigClicked.connect(self.checkAll3D)
            self.selectAll3DButton = selectAll3DButton
            buttonsLayout.addWidget(selectAll3DButton)
        buttonsLayout.addWidget(self.selectAllButton)
        buttonsLayout.addSpacing(20)
        
        if addCombineMetricCallback is not None:
            buttonsLayout.addWidget(addCombineMetricButton)
            buttonsLayout.addSpacing(20)
        
        saveCurrentSelectionButton = widgets.savePushButton(
            'Save current selection...'
        )
        self.saveCurrentSelectionButton = saveCurrentSelectionButton
        saveCurrentSelectionButton.clicked.connect(
            self.saveCurrentSelectionClicked
        )
        
        
        buttonsLayout.addWidget(saveCurrentSelectionButton)
        
        loadSavedSelectionButton = widgets.OpenFilePushButton(
            'Load saved selection...'
        )
        self.loadSavedSelectionButton = loadSavedSelectionButton
        loadSavedSelectionButton.clicked.connect(self.loadSavedSelectionClicked)
        buttonsLayout.addWidget(loadSavedSelectionButton)
        
        buttonsLayout.addWidget(loadLastSelButton)
        
        buttonsLayout.addSpacing(20)
        buttonsLayout.addWidget(okButton)

        self.okButton = okButton

        layout.addLayout(topLayout)
        layout.addSpacing(10)
        # layout.addLayout(groupsLayout)
        layout.addWidget(mainScrollArea)
        layout.addLayout(buttonsLayout)

        self.setLayout(layout)
        
        if state is not None:
            self.setState(state)

        self.searchWidget.search_input.textChanged.connect(self.searchAndHighlight)
        self.searchWidget.sigTriggerBlink.connect(self.highlightSearchMeasurement)
        self.updateMeasurementSearchRecords()
        self.selectAllButton.sigClicked.connect(self.selectAll)
        okButton.clicked.connect(self.ok_cb)
        cancelButton.clicked.connect(self.close)
        loadLastSelButton.clicked.connect(self.loadLastSelection)
        
        self.addCheckboxesToGroup()

        self.updateRequiredSizeMetrics()
    
    def allMetricsDict(self):
        all_metrics = {
            'standard': {}, 
            'regionprop': [],
            'size': [],
            'mixed_channels': []
        }
        for chNameGroupbox in self.chNameGroupboxes:
            channel_name = chNameGroupbox.chName
            for checkBox in chNameGroupbox.checkBoxes:
                if channel_name not in all_metrics['standard']:
                    all_metrics['standard'][channel_name] = []
                all_metrics['standard'][channel_name].append(checkBox.text())
        
        for checkBox in self.regionPropsQGBox.checkBoxes:
            all_metrics['regionprop'].append(checkBox.text())
        
        for checkBox in self.sizeMetricsQGBox.checkBoxes:
            all_metrics['size'].append(checkBox.text())
        
        if self.chIndipendCustomeMetricsQGBox is not None:
            checkBoxes = self.chIndipendCustomeMetricsQGBox.checkBoxes
            for checkBox in checkBoxes:
                all_metrics['ch_indipend_custom_metric'].append(checkBox.text())
        
        if self.mixedChannelsCombineMetricsQGBox is None:
            return
        
        checkBoxes = self.mixedChannelsCombineMetricsQGBox.checkBoxes
        for checkBox in checkBoxes:
            all_metrics['mixed_channels'].append(checkBox.text())
        
        return all_metrics
    
    
    def _addCustomChannelWidget(self, custom_channel_name=None):
        """Add a single custom channel metric box widget to the dialog."""
        self.custom_channels_added += 1
        ch_name = custom_channel_name or f'Input {self.custom_channels_added}'
        
        channelGBox = widgets.channelMetricsQGBox(
            self.isZstack, ch_name, self.isSegm3D,
            favourite_funcs=self.favourite_funcs,
            posData=self.posData, is_concat=self.is_concat,
            add_custom_metrics=self.addCustomChannels
        )
        
        channelGBox.chName = ch_name
        channelGBox.isCustomChannel = True
        
        button_idx = self.groupsLayout.indexOf(self.addCustomChannelsButton)
        if button_idx < 0:
            next_col = self.groupsLayout.columnCount()
        else:
            _, next_col, _, _ = self.groupsLayout.getItemPosition(button_idx)
        self.groupsLayout.addWidget(channelGBox, 0, next_col, 3, 1)
        self.chNameGroupboxes.append(channelGBox)
        for checkBox in channelGBox.checkBoxes:
            self.checkBoxedGroup.addButton(checkBox)
            self._connectSelectedMetricsChangedSignal(checkBox)
        
        channelGBox.sigDelClicked.connect(self.delMixedChannelCombineMetric)
        channelGBox.sigCheckboxToggled.connect(self.channelCheckboxToggled)
        channelGBox.toggled.connect(self.channelGroupboxToggled)
        
        self.groupsLayout.setColumnStretch(next_col, 5)
        self.all_metrics.extend([c.text() for c in channelGBox.checkBoxes])
        removeButton = widgets.cancelPushButton(f'Remove {ch_name}')
        removeButton.clicked.connect(partial(self._removeCustomChannelWidget, ch_name))
        channelGBox._removeButton = removeButton
        self.groupsLayout.addWidget(removeButton, 3, next_col, alignment=Qt.AlignTop)
        self._reflowCustomChannels()
        self._emitCustomChannelsChangedSignals()
            
    def _removeCustomChannelWidget(self, chName):
        gbox = next((c for c in self.chNameGroupboxes if c.chName == chName), None)
        if gbox is None:
            return
        gbox_metrics = {c.text() for c in gbox.checkBoxes}
        self.all_metrics = [m for m in self.all_metrics if m not in gbox_metrics]
        self.groupsLayout.removeWidget(gbox)
        gbox.hide()
        gbox.deleteLater()
        if hasattr(gbox, '_removeButton'):
            self.groupsLayout.removeWidget(gbox._removeButton)
            gbox._removeButton.hide()
            gbox._removeButton.deleteLater()
        self.chNameGroupboxes.remove(gbox)

        self._reflowCustomChannels()
        self._emitCustomChannelsChangedSignals()

    def _emitCustomChannelsChangedSignals(self):
        if getattr(self, '_suspend_custom_channel_signals', False):
            return
        self.sigNumberChannelsRequested.emit(len(self.chNameGroupboxes))
        self.sigSelectedMetricsChanged.emit()

    def _reflowCustomChannels(self):
        if not hasattr(self, 'addCustomChannelsButton'):
            return

        custom_widgets = []
        for gbox in self.chNameGroupboxes:
            if not getattr(gbox, 'isCustomChannel', False):
                continue
            idx = self.groupsLayout.indexOf(gbox)
            if idx < 0:
                continue
            _, col, _, _ = self.groupsLayout.getItemPosition(idx)
            custom_widgets.append((col, gbox))

        if not custom_widgets:
            self.custom_channels_added = 0
            self.groupsLayout.invalidate()
            self.groupsLayout.update()
            return

        custom_widgets.sort(key=lambda item: item[0])
        start_col = custom_widgets[0][0]

        button_idx = self.groupsLayout.indexOf(self.addCustomChannelsButton)
        old_button_col = None
        if button_idx >= 0:
            _, old_button_col, _, _ = self.groupsLayout.getItemPosition(button_idx)

        old_custom_cols = [col for col, _ in custom_widgets]

        for i, (_, gbox) in enumerate(custom_widgets):
            new_name = f'Input {i + 1}'
            gbox.chName = new_name
            gbox.setTitle(new_name)
            if hasattr(gbox, '_removeButton'):
                btn = gbox._removeButton
                btn.setText(f'Remove {new_name}')
                try:
                    btn.clicked.disconnect()
                except TypeError:
                    pass
                btn.clicked.connect(
                    partial(self._removeCustomChannelWidget, new_name)
                )

            target_col = start_col + i
            self.groupsLayout.removeWidget(gbox)
            self.groupsLayout.addWidget(gbox, 0, target_col, 3, 1)
            if hasattr(gbox, '_removeButton'):
                btn = gbox._removeButton
                self.groupsLayout.removeWidget(btn)
                self.groupsLayout.addWidget(btn, 3, target_col, alignment=Qt.AlignTop)
            self.groupsLayout.setColumnStretch(target_col, 5)

        button_col = start_col + len(custom_widgets)
        self.groupsLayout.removeWidget(self.addCustomChannelsButton)
        self.groupsLayout.addWidget(
            self.addCustomChannelsButton, 1, button_col, alignment=Qt.AlignTop
        )
        self.groupsLayout.setColumnStretch(button_col, 1)

        reset_candidates = set(old_custom_cols)
        if old_button_col is not None:
            reset_candidates.add(old_button_col)

        used_cols = set(range(start_col, button_col + 1))
        for col in reset_candidates:
            if col in used_cols:
                continue
            self.groupsLayout.setColumnStretch(col, 0)

        self.custom_channels_added = len(custom_widgets)
        self.groupsLayout.invalidate()
        self.groupsLayout.update()
    
    def measurementSearchGroups(
        self,
    ) -> 'Generator[Tuple[widgets._metricsQGBox, str], None, None]':
        for chNameGroupbox in self.chNameGroupboxes:
            for groupbox in chNameGroupbox.groupboxes:
                yield groupbox, chNameGroupbox.chName
            customGroupbox = getattr(
                chNameGroupbox, 'customMetricsQGBox', None
            )
            if customGroupbox is not None:
                yield customGroupbox, chNameGroupbox.chName
        yield self.regionPropsQGBox, ''
        yield self.sizeMetricsQGBox, ''
        if self.chIndipendCustomeMetricsQGBox is not None:
            yield self.chIndipendCustomeMetricsQGBox, ''
        if self.mixedChannelsCombineMetricsQGBox is not None:
            yield self.mixedChannelsCombineMetricsQGBox, ''

    def updateMeasurementSearchRecords(self):
        records = {}
        for groupbox, channel in self.measurementSearchGroups():
            context = f'{channel}: {groupbox.title()}' if channel else groupbox.title()
            for checkbox in groupbox.checkBoxes:
                if checkbox.isHidden():
                    continue
                name = checkbox.text()
                display = f'{name} ({context})'
                records[display] = {
                    'display': display,
                    'search_name': display,
                    'synonyms': self.searchWidget._synonymsForName(name),
                    'tooltip': html_utils.to_plain_text(
                        groupbox.metricDescriptions.get(name, '')
                    ),
                    'target': checkbox,
                }
        self.searchWidget.setSearchRecords(records)

    def stopMeasurementSearchBlink(self):
        for blinker in self.findChildren(qutils.QControlBlink):
            blinker.stop()

    def searchAndHighlight(self, text):
        self.stopMeasurementSearchBlink()
        for groupbox, _ in self.measurementSearchGroups():
            groupbox.highlightCheckboxesFromSearchText(text)

    def highlightSearchMeasurement(self, checkbox):
        """Reveal and blink a popup result without changing its checked state."""
        self.stopMeasurementSearchBlink()
        checkbox.scrollArea.ensureWidgetVisible(checkbox)
        self.mainScrollArea.ensureWidgetVisible(checkbox.scrollArea)
        blinker = qutils.QControlBlink(checkbox, qparent=self)
        blinker.start()
    
    def selectedMetricNameAndGroup(self):
        for chNameGroupbox in self.chNameGroupboxes:
            for checkBox in chNameGroupbox.checkBoxes:
                if checkBox.isChecked():
                    return checkBox.text(), {'standard': chNameGroupbox.chName}
        
        for checkBox in self.regionPropsQGBox.checkBoxes:
            if checkBox.isChecked():
                return checkBox.text(), 'regionprop'
        
        for checkBox in self.sizeMetricsQGBox.checkBoxes:
            if checkBox.isChecked():
                return checkBox.text(), 'size'
        
        if self.chIndipendCustomeMetricsQGBox is not None:
            checkBoxes = self.chIndipendCustomeMetricsQGBox.checkBoxes
            for checkBox in checkBoxes:
                if checkBox.isChecked():
                    return checkBox.text(), 'ch_indipend_custom_metric'
        
        if self.mixedChannelsCombineMetricsQGBox is None:
            return
        
        checkBoxes = self.mixedChannelsCombineMetricsQGBox.checkBoxes
        for checkBox in checkBoxes:
            if checkBox.isChecked():
                return checkBox.text(), 'mixed_channels'
    
    def selectedMetricGroup(self):
        for chNameGroupbox in self.chNameGroupboxes:
             for checkBox in chNameGroupbox.checkBoxes:
                if checkBox.isChecked():
                    return checkBox.text()
        
        for checkBox in self.regionPropsQGBox.checkBoxes:
            if checkBox.isChecked():
                return checkBox.text()
        
        for checkBox in self.sizeMetricsQGBox.checkBoxes:
            if checkBox.isChecked():
                return checkBox.text()
        
        if self.chIndipendCustomeMetricsQGBox is not None:
            checkBoxes = self.chIndipendCustomeMetricsQGBox.checkBoxes
            for checkBox in checkBoxes:
                if checkBox.isChecked():
                    return checkBox.text()
        
        if self.mixedChannelsCombineMetricsQGBox is None:
            return
        
        checkBoxes = self.mixedChannelsCombineMetricsQGBox.checkBoxes
        for checkBox in checkBoxes:
            if checkBox.isChecked():
                return checkBox.text()
    
    def addCheckboxesToGroup(self):
        for chNameGroupbox in self.chNameGroupboxes:
            for checkBox in chNameGroupbox.checkBoxes:
                self.checkBoxedGroup.addButton(checkBox)
                self._connectSelectedMetricsChangedSignal(checkBox)
        
        for checkBox in self.regionPropsQGBox.checkBoxes:
            self.checkBoxedGroup.addButton(checkBox)
            self._connectSelectedMetricsChangedSignal(checkBox)
        
        for checkBox in self.sizeMetricsQGBox.checkBoxes:
            self.checkBoxedGroup.addButton(checkBox)
            self._connectSelectedMetricsChangedSignal(checkBox)
        
        if self.chIndipendCustomeMetricsQGBox is not None:
            checkBoxes = self.chIndipendCustomeMetricsQGBox.checkBoxes
            for checkBox in checkBoxes:
                self.checkBoxedGroup.addButton(checkBox)
                self._connectSelectedMetricsChangedSignal(checkBox)
        
        if self.mixedChannelsCombineMetricsQGBox is None:
            return
        
        checkBoxes = self.mixedChannelsCombineMetricsQGBox.checkBoxes
        for checkBox in checkBoxes:
            self.checkBoxedGroup.addButton(checkBox)
            self._connectSelectedMetricsChangedSignal(checkBox)

    def _selectedMetricToggled(self, checked=False):
        self.sigSelectedMetricsChanged.emit()

    def _connectSelectedMetricsChangedSignal(self, checkbox):
        if getattr(checkbox, '_selected_metrics_signal_connected', False):
            return
        checkbox.toggled.connect(self._selectedMetricToggled)
        checkbox._selected_metrics_signal_connected = True
            
    def channelCheckboxToggled(self, checkbox):
        # Make sure to automatically check the requested cell_vol metric for
        # concentration metrics
        if checkbox.text().find('concentration_') == -1:
            return

        self.updateRequiredSizeMetrics()

    def channelGroupboxToggled(self, checked):
        # Concentration metrics of an unchecked channel do not require the
        # cell volume anymore
        self.updateRequiredSizeMetrics()

    def updateRequiredSizeMetrics(self):
        """Check the cell volume metrics required by the selected
        concentration metrics (they cannot be unchecked, see
        `sizeMetricToggled`) and release the ones not required anymore.
        """
        if self.is_concat:
            # When this dialogue is used in concatenate pos utility we do not
            # need to check that certain metrics are present
            return

        pattern = r'.+_from_vol_([a-z]+)(_3D)?(_?[A-Za-z0-9]*)'
        repl = r'cell_vol_\1\2'
        required = set()
        for channelGBox in self.chNameGroupboxes:
            for colname in channelGBox.selectedMetrics():
                if colname.find('concentration_') == -1:
                    continue
                required.add(re.sub(pattern, repl, colname))

        for sizeCheckbox in self.sizeMetricsQGBox.checkBoxes:
            isRequired = sizeCheckbox.text() in required
            sizeCheckbox.isRequired = isRequired
            if isRequired and not sizeCheckbox.isChecked():
                sizeCheckbox.setChecked(True)
    
    def rpMetricToggled(self, checked):
        pass
    
    def mixedChannelsMetricToggled(self, checked):
        pass
    
    def sizeMetricToggled(self, checked):
        """Method called when a checkbox of a size metric is toggled.
        Check if the size value is required and explain why it cannot be 
        unchecked.

        Parameters
        ----------
        checked : bool
            State of the checkbox toggled
        """        
        if self.is_concat:
            # When this dialogue is used in concatenate pos utility we do not 
            # need to check that certain metrics are present
            return

        checkbox = self.sender()
        if not hasattr(checkbox, 'isRequired'):
            return
        
        if not checkbox.isRequired:
            return
        
        if checkbox.isChecked():
            return
        
        checkbox.setChecked(True)
        if self.doNotWarn:
            return

        linked_autoBkgr_metric = checkbox.text().replace('cell', '_autoBkgr_from')
        linked_dataPrepBkgr_metric = checkbox.text().replace(
            'cell', '_dataPrepBkgr_from'
        )
        txt = html_utils.paragraph(f"""
            <b>This physical measurement cannot be unchecked</b> 
            because it is required 
            by the <code>{linked_autoBkgr_metric}</code> and 
            <code>{linked_dataPrepBkgr_metric}</code> measurements 
            that you requested to save.<br><br>

            Thank you for you patience!
        """)
        msg = widgets.myMessageBox(showCentered=False)
        msg.warning(self, 'Physical measurement required', txt)

    def checkAll3D(self, button, checked):
        for chNameGroupbox in self.chNameGroupboxes:
            for gb in chNameGroupbox.groupboxes:
                if not gb.isChecked():
                    continue
                gb.selectAll3DButton.setChecked(checked)
                gb.checkAll3D(None, checked)
            cgb = getattr(chNameGroupbox, 'customMetricsQGBox', None)
            if cgb is not None and cgb.isChecked():
                cgb.selectAll3DButton.setChecked(checked)
                cgb.checkAll3D(None, checked)

    def selectAll(self, button, checked):
        self.doNotWarn = True
        if self.mixedChannelsCombineMetricsQGBox is not None and not checked:
            # First release the measurements forced by combined measurements,
            # else they would be restored after being deselected
            self.mixedChannelsCombineMetricsQGBox.checkAll(None, checked)
        for chNameGroupbox in self.chNameGroupboxes:
            for gb in chNameGroupbox.groupboxes:
                gb.checkAll(None, checked)
            cgb = getattr(chNameGroupbox, 'customMetricsQGBox', None)
            if cgb is not None:
                cgb.checkAll(None, checked)
        
        self.sizeMetricsQGBox.checkAll(None, checked)
        self.regionPropsQGBox.checkAll(None, checked)
        if self.chIndipendCustomeMetricsQGBox is not None:
            self.chIndipendCustomeMetricsQGBox.checkAll(None, checked)
            
        if self.mixedChannelsCombineMetricsQGBox is not None:
            self.mixedChannelsCombineMetricsQGBox.checkAll(None, checked)
        self.doNotWarn = False
    
    def delMixedChannelCombineMetric(self, colname_to_del, hlayout):
        cp = measurements.read_saved_user_combine_config()
        for section in cp.sections():
            cp.remove_option(section, colname_to_del)
        measurements.save_common_combine_metrics(cp)

        for i in range(hlayout.count()):
            item = hlayout.itemAt(i)
            w = item.widget()
            if w is None:
                continue
            w.hide()

        self.updateMeasurementSearchRecords()
               
        if self.allPosData is not None:
            for posData in self.allPosData:
                _config = posData.combineMetricsConfig
                for section in _config.sections():
                    _config.remove_option(section, colname_to_del)
                posData.saveCombineMetrics()
    
    def _metricsGroupboxes(self):
        """Groups whose `selectedMetrics()` give the selected measurements, 
        except the channel groups."""
        groupboxes = [self.sizeMetricsQGBox, self.regionPropsQGBox]
        if self.chIndipendCustomeMetricsQGBox is not None:
            groupboxes.append(self.chIndipendCustomeMetricsQGBox)
        if self.mixedChannelsCombineMetricsQGBox is not None:
            groupboxes.append(self.mixedChannelsCombineMetricsQGBox)
        return groupboxes
    
    def _stateGroupboxes(self):
        """(group, state key, mapper key) of every group of measurements"""
        groups = [
            (gb, gb.title(), gb.chName) for gb in self.chNameGroupboxes
        ]
        groups.extend(
            (gb, gb.title(), gb.title()) for gb in self._metricsGroupboxes()
        )
        return groups
    
    def mixedChannelsSelectedMetrics(self):
        groupbox = self.mixedChannelsCombineMetricsQGBox
        if groupbox is None:
            return []
        
        return [
            checkBox.text() for checkBox in groupbox.checkBoxes
            if groupbox.isChecked() and checkBox.isChecked() 
            and not checkBox.isHidden()
        ]
    
    def _groupSelectedMetrics(self, groupbox):
        if groupbox is self.mixedChannelsCombineMetricsQGBox:
            return self.mixedChannelsSelectedMetrics()
        
        return groupbox.selectedMetrics()
    
    def selectedMeasurements(self):
        """Names of all the selected measurements (what the measurements 
        kernel will compute, see 
        `cli.ComputeMeasurementsKernel.set_metrics_from_set_measurements_dialog`)
        """
        selected = []
        for groupbox, _, _ in self._stateGroupboxes():
            selected.extend(self._groupSelectedMetrics(groupbox))
        return selected
    
    def offeredMeasurements(self):
        """Names of all the measurements that can be selected"""
        offered = []
        for groupbox, _, _ in self._stateGroupboxes():
            offered.extend(checkBox.text() for checkBox in groupbox.checkBoxes)
        return offered
    
    def _setSelection(self, selection, missing_unchecked=False):
        """Set the selection from `{key: {colname: checked}}` where `key` is
        the state key (`state`) or the mapper key
        (`currentSelectionMapper`) of each group.

        A group missing from `selection` keeps its current state (e.g. a
        group created after the selection was saved) and a group with an
        empty entry is unchecked. Measurements missing from a group entry
        are unchecked if `missing_unchecked` (mappers list only the selected
        ones), else they keep their current state (e.g. a combined
        measurement added after `state` was saved).
        """
        self.doNotWarn = True
        self._isSettingSelection = True
        for chNameGroupbox in self.chNameGroupboxes:
            chNameGroupbox.doNotWarn = True
        # Measurements forced by combined measurements get the state of the
        # selection (re-forced at the end if still required)
        for checkBox in self._forcedByCombinedCheckboxes():
            checkBox.forcedByCombined = False
            checkBox.setDisabled(False)
            checkBox.setToolTip('')
        try:
            for groupbox, key, alt_key in selection.pop('_groups'):
                if key not in selection:
                    continue
                
                groupSelection = selection[key]
                if not groupSelection:
                    groupbox.setChecked(False)
                    continue
                
                groupbox.setChecked(True)
                subGroupboxes = getattr(groupbox, 'subGroupboxes', None)
                if subGroupboxes is not None:
                    for subGroupbox in subGroupboxes():
                        subGroupbox.setChecked(True)
                for checkBox in groupbox.checkBoxes:
                    colname = checkBox.text()
                    if colname not in groupSelection:
                        if missing_unchecked:
                            checkBox.setChecked(False)
                        continue
                    checkBox.setChecked(bool(groupSelection[colname]))
        finally:
            self.doNotWarn = False
            self._isSettingSelection = False
            for chNameGroupbox in self.chNameGroupboxes:
                chNameGroupbox.doNotWarn = False
        
        self.updateRequiredSizeMetrics()
        self.setDisabledMetricsRequestedForCombined()
    
    def setState(self, state):
        """Restore a selection returned by `state`"""
        groups = self._stateGroupboxes()
        selection = {key: state[key] for _, key, _ in groups if key in state}
        selection['_groups'] = groups
        self._setSelection(selection)
            
    def state(self):
        """Current selection as `{group title: {colname: selected}}`. 

        Unchecked groups have an empty dictionary. Measurements left checked 
        in an unchecked sub-group are not selected (see `selectedMetrics`).
        """
        state = {}
        for groupbox, key, _ in self._stateGroupboxes():
            selected = set(self._groupSelectedMetrics(groupbox))
            if not selected and not groupbox.isChecked():
                state[key] = {}
                continue
            
            state[key] = {
                checkBox.text(): checkBox.text() in selected
                for checkBox in groupbox.checkBoxes
            }
        
        return state
    
    def restoreState(self, state):
        self.setState(state)
    
    def currentSelectionMapper(self):
        current_selected_meas = defaultdict(dict)
        for groupbox, _, key in self._stateGroupboxes():
            for colname in self._groupSelectedMetrics(groupbox):
                current_selected_meas[key][colname] = 'Yes'
        
        return current_selected_meas
    
    def saveCurrentSelectionClicked(self):
        current_selection_mapper = self.currentSelectionMapper()
        defaultEntry = '_and_'.join(current_selection_mapper.keys())
        defaultEntry = defaultEntry.replace(' ', '_').lower()
        saved_selections = io.get_saved_measurements_selections()
        win = filenameDialog(
            basename='',
            ext='',
            hintText='Insert a <b>name</b> for the current selection:',
            existingNames=saved_selections,
            allowEmpty=False,
            defaultEntry=defaultEntry
        )
        win.exec_()
        if win.cancel:
            return
        
        filename = win.filename
        ini_filepath = io.save_measurements_selections(
            filename, current_selection_mapper)
        
        msg = widgets.myMessageBox(wrapText=False, showCentered=False)
        txt = html_utils.paragraph(f"""
            Done!<br><br>
            Current selection saved with name <code>{filename}</code> at 
            the following path:
        """)
        msg.information(
            self, 'Selection saved', txt, 
            commands=(ini_filepath,),
            path_to_browse=os.path.dirname(ini_filepath),
        )
    
    def loadSavedSelectionClicked(self):
        self.doNotWarn = True
        
        saved_selections = io.get_saved_measurements_selections()
        
        selectNameWin = widgets.QDialogListbox(
            'Choose selection to load',
            'Choose selection to load:\n',
            saved_selections,
            multiSelection=False,
            parent=self,
            allowEmptySelection=False
        )
        selectNameWin.exec_()
        if selectNameWin.cancel:
            return
        
        selection_mapper = (
            io.read_measurements_selections(selectNameWin.selectedItemsText[0])
        )
        
        self.setCurrentSelectionFromMapper(selection_mapper)
        
        self.doNotWarn = False
    
    def saveLastSelection(self):
        last_selected_meas = self.currentSelectionMapper()        
        load.write_last_selected_set_measurements(last_selected_meas)
    
    def setCurrentSelectionFromMapper(self, selection_mapper):
        """Set the selection saved by `currentSelectionMapper` (groups 
        missing from the mapper are unchecked)."""
        # add channel name groupboxes for missing channels if self.addCustomChannels is True
        if self.addCustomChannels:
            existing_channel_names = {gbox.chName for gbox in self.chNameGroupboxes}
            non_channel_sections = {
                'DEFAULT',
                self.sizeMetricsQGBox.title(),
                self.regionPropsQGBox.title(),
            }
            if self.chIndipendCustomeMetricsQGBox is not None:
                non_channel_sections.add(self.chIndipendCustomeMetricsQGBox.title())
            if self.mixedChannelsCombineMetricsQGBox is not None:
                non_channel_sections.add(self.mixedChannelsCombineMetricsQGBox.title())

            for chName in selection_mapper.keys():
                if chName in non_channel_sections:
                    continue
                if chName not in existing_channel_names:
                    self._addCustomChannelWidget(custom_channel_name=chName)
                    existing_channel_names.add(chName)
                    
            # Delete only extra custom input groupboxes not present in mapper.
            custom_channel_names = {
                gbox.chName
                for gbox in self.chNameGroupboxes
                if getattr(gbox, 'isCustomChannel', False)
            }
            for chName in custom_channel_names:
                if chName not in selection_mapper:
                    self._removeCustomChannelWidget(chName)
        groups = [
            (groupbox, mapper_key, state_key) 
            for groupbox, state_key, mapper_key in self._stateGroupboxes()
        ]
        selection = {
            mapper_key: selection_mapper.get(mapper_key) or {}
            for _, mapper_key, _ in groups
        }
        selection['_groups'] = groups
        self._setSelection(selection, missing_unchecked=True)

    def loadLastSelection(self):
        self.doNotWarn = True
        last_selected_meas = load.read_last_selected_set_measurements()
        last_selected_meas = dict(last_selected_meas)
        
        self.setCurrentSelectionFromMapper(last_selected_meas)
        
        self.doNotWarn = False
    
    def _forcedByCombinedCheckboxes(self):
        allCheckboxes = []
        for chNameGroupbox in self.chNameGroupboxes:
            allCheckboxes.extend(chNameGroupbox.checkBoxes)
        allCheckboxes.extend(self.sizeMetricsQGBox.checkBoxes)
        allCheckboxes.extend(self.regionPropsQGBox.checkBoxes)
        return [
            cb for cb in allCheckboxes
            if getattr(cb, 'forcedByCombined', False)
        ]

    def setDisabledMetricsRequestedForCombined(self, checked=None):
        """Check and disable the measurements used by the checked mixed 
        channels combined measurements and restore the previous state of 
        the ones not used anymore."""
        if self.is_concat:
            # When this dialogue is used in concatenate pos utility we do not 
            # need to check that certain metrics are present
            return
        
        if self.mixedChannelsCombineMetricsQGBox is None:
            return

        if getattr(self, '_isSettingSelection', False):
            # Called once at the end of `_setSelection`
            return

        requiredBy = {}
        for combCheckbox in self.mixedChannelsCombineMetricsQGBox.checkBoxes:
            if combCheckbox.isHidden():
                continue
            if combCheckbox.text() not in self.mixedChannelsSelectedMetrics():
                continue
            equation = getattr(combCheckbox, 'equation', '')
            for name, _, _ in measurements.equation_variable_spans(equation):
                requiredBy.setdefault(name, combCheckbox.text())
        
        allCheckboxes = []
        for chNameGroupbox in self.chNameGroupboxes:
            allCheckboxes.extend(chNameGroupbox.checkBoxes)
        allCheckboxes.extend(self.sizeMetricsQGBox.checkBoxes)
        allCheckboxes.extend(self.regionPropsQGBox.checkBoxes)
        
        for cb in allCheckboxes:
            combinedName = requiredBy.get(cb.text())
            wasForced = getattr(cb, 'forcedByCombined', False)
            if combinedName is not None:
                if not wasForced:
                    cb.checkedBeforeForced = cb.isChecked()
                cb.forcedByCombined = True
                cb.setChecked(True)
                cb.setDisabled(True)
                cb.setToolTip(
                    'This metric cannot be removed because it is required '
                    f'by the combined measurement "{combinedName}"'
                )
            elif wasForced:
                cb.forcedByCombined = False
                cb.setDisabled(False)
                cb.setToolTip('')
                cb.setChecked(getattr(cb, 'checkedBeforeForced', True))

    def keyPressEvent(self, a0: QKeyEvent) -> None:
        state = self.state()
        return super().keyPressEvent(a0)
    
    def closeEvent(self, event):
        self._closedWhileAsking = True
        if self.cancel:
            self.sigCancel.emit()
        super().closeEvent(event)

    def restart(self):
        self.cancel = False
        self.close()
        self.sigRestart.emit()
    
    def setDisabledNotExistingMeasurements(self, existing_colnames):
        self.existing_colnames = existing_colnames
        for chNameGroupbox in self.chNameGroupboxes:
            for checkBox in chNameGroupbox.checkBoxes:
                colname = checkBox.text()
                if colname in existing_colnames:
                    checkBox.setChecked(True)
                    continue
                
                checkBox.setChecked(False)
                checkBox.setDisabled(True)
                self.setNotExistingMeasurementTooltip(checkBox)
        
        for checkBox in self.sizeMetricsQGBox.checkBoxes:
            colname = checkBox.text()
            if colname in existing_colnames:
                checkBox.setChecked(True)
                continue
            checkBox.setChecked(False)
            checkBox.setDisabled(True)
            self.setNotExistingMeasurementTooltip(checkBox)
        
        for checkBox in self.regionPropsQGBox.checkBoxes:
            prop_name = checkBox.text()
            for existing_col in existing_colnames:
                if prop_name == existing_col:
                    checkBox.setChecked(True)
                    break
                m = re.match(fr'{prop_name}-\d', existing_col)
                if m is not None:
                    checkBox.setChecked(True)
                    break
            else:
                checkBox.setChecked(False)
                checkBox.setDisabled(True)
                self.setNotExistingMeasurementTooltip(checkBox)
        
        if self.mixedChannelsCombineMetricsQGBox is None:
            return
        
        for combCheckbox in self.mixedChannelsCombineMetricsQGBox.checkBoxes:
            colname = combCheckbox.text()
            if colname in existing_colnames:
                combCheckbox.setChecked(True)
                continue
            combCheckbox.setChecked(False)
            combCheckbox.setDisabled(True)
            self.setNotExistingMeasurementTooltip(combCheckbox)
        
    def addNonMeasurementColumns(self, colnames):
        additionalCols = measurements.get_non_measurements_cols(
            colnames, self.all_metrics
        )
        if not additionalCols:
            return
        self.nonMeasurementsGroupbox = widgets.CheckboxesGroupBox(
            additionalCols, title='Additional columns', checkable=True
        )
        self.groupsLayout.addWidget(
            self.nonMeasurementsGroupbox, 0, self.last_col+1, self.last_row+1, 1
        )
            
    
    def setNotExistingMeasurementTooltip(self, checkBox):
        checkBox.setToolTip(
            'Measurement is disabled because it is not present in selected '
            'acdc_output tables, hence it cannot be addded to concatenated '
            'table. '
        )

    def _updateCalcForEachZsliceRequested(self):
        for chNameGroupbox in self.chNameGroupboxes:
            chNameGroupbox.calcForEachZsliceRequested = (
                chNameGroupbox.isCalcForEachZsliceRequested()
            )

        self.sizeMetricsQGBox.calcForEachZsliceRequested = (
            self.sizeMetricsQGBox.isCalcForEachZsliceRequested()
        )

    def ok_cb(self):
        self._updateCalcForEachZsliceRequested()
                
        if self.allPos_acdc_df_cols is None:
            self.saveLastSelection()
            self.cancel = False
            self.doNotAskAgain = self.doNotAskAgainToggle.isChecked()
            self.close()
            self.sigClosed.emit()
            return

        self.okClicked = True
        unchecked_existing_colnames = self.uncheckedExistingMeasurements()
        self.existingUncheckedColnames = unchecked_existing_colnames
        # Kept for compatibility: regionprops columns (also the 
        # `<prop>-<i>` ones) are listed in `existingUncheckedColnames`
        self.existingUncheckedRps = []
        self.delExistingCols = False
        self.uncheckedExistingAsked = False
        if unchecked_existing_colnames:
            # The question is not modal --> no OK/Cancel meanwhile
            self._closedWhileAsking = False
            self.setDisabled(True)
            try:
                cancel, self.delExistingCols = (
                    self.warnUncheckedExistingMeasurements(
                        unchecked_existing_colnames, []
                    )
                )
            finally:
                self.setDisabled(False)
            if cancel or self._closedWhileAsking:
                return
            self.uncheckedExistingAsked = True
        
        self.saveLastSelection()
        self.cancel = False  
        self.doNotAskAgain = self.doNotAskAgainToggle.isChecked()
        self.close()
        self.sigClosed.emit()
    
    def measurementChannels(self):
        channels = [gb.chName for gb in self.chNameGroupboxes]
        for posData in (self.allPosData or []):
            for channel in (getattr(posData, 'chNames', None) or []):
                if channel not in channels:
                    channels.append(channel)
        return channels
    
    def selectionKernel(self):
        """Measurements kernel set with the current selection, as the one
        that computes and saves the measurements
        (`cli.ComputeMeasurementsKernel.set_metrics_from_set_measurements_dialog`).
        """
        from . import cli
        self._updateCalcForEachZsliceRequested()
        kernel = cli.ComputeMeasurementsKernel(None, '', False)
        kernel.init_args(self.measurementChannels(), '')
        kernel.isSegm3D = bool(self._isSegm3D)
        kernel.set_metrics_from_set_measurements_dialog(self)
        return kernel

    def _existingTablesSources(self, existing_colnames=None):
        """`[(posData, columns)]` of the existing tables to check"""
        if existing_colnames is not None:
            return [(self._posData, existing_colnames)]

        perPos = self.allPos_acdc_df_cols_per_pos
        allPosData = self.allPosData or []
        if perPos is not None and len(perPos) == len(allPosData):
            return list(zip(allPosData, perPos))

        return [(self._posData, self.allPos_acdc_df_cols or [])]

    def uncheckedExistingMeasurements(self, existing_colnames=None):
        """Measurement columns of the existing tables that the current
        selection would not save, as classified by the measurements kernel
        (`cli.ComputeMeasurementsKernel.unselected_existing_measurements`,
        each table with the combined measurements of its Position). Sets
        `existingUncheckedLocations` (`{colname: [Position folder names]}`).
        """
        kernel = self.selectionKernel()
        unchecked = []
        locations = {}
        for posData, colnames in self._existingTablesSources(existing_colnames):
            if posData is None:
                posData = SimpleNamespace(
                    chNames=self.measurementChannels(),
                    combineMetricsConfig=None
                )
            pos_foldername = getattr(posData, 'pos_foldername', None)
            unselected = kernel.unselected_existing_measurements(
                colnames, posData
            )
            for colname in unselected:
                if colname not in locations:
                    locations[colname] = []
                    unchecked.append(colname)
                if pos_foldername not in locations[colname]:
                    locations[colname].append(pos_foldername)
        self.existingUncheckedLocations = locations
        return unchecked

    def warnUncheckedExistingMeasurements(
            self, unchecked_existing_colnames, unchecked_existing_rps
        ):
        items = [*unchecked_existing_colnames, *unchecked_existing_rps]
        sources = self._existingTablesSources()
        exp_path = getattr(self._posData, 'exp_path', None)
        return askDeleteUncheckedExistingMeasurements(
            self, items, acdc_df_path=self.acdc_df_path,
            locations=self.existingUncheckedLocations,
            num_positions=len(sources),
            exp_foldername=os.path.basename(exp_path) if exp_path else None
        )

    def show(self, block=False):
        super().show(block=False)
        self.selectAllButton.setMinimumHeight(self.okButton.height())
        screenWidth = self.screen().size().width()
        screenHeight = self.screen().size().height()
        screenLeft = self.screen().geometry().x()
        screenTop = self.screen().geometry().y()
        h = screenHeight-200
        minColWith = screenWidth/5

        # Compute width from currently occupied columns (custom inputs can
        # add/remove columns after initialization).
        max_col = self.last_col
        for i in range(self.groupsLayout.count()):
            _, col, _, col_span = self.groupsLayout.getItemPosition(i)
            max_col = max(max_col, col + col_span - 1)

        w = minColWith*(max_col+1)
        xLeft = int((screenWidth-w)/2)
        if w > screenWidth:
            self.move(screenLeft+10, screenTop+50)
            self.resize(screenWidth-20, h)
        else:
            self.move(screenLeft+xLeft, screenTop+50)
            self.resize(int(w), h)
        super().show(block=block)

class QDialogMetadataXML(QDialog):
    def __init__(
            self, title='Metadata',
            LensNA=1.0, rawFilename='test', SizeT=1, SizeZ=1, SizeC=1, SizeS=1,
            TimeIncrement=1.0, TimeIncrementUnit='s',
            PhysicalSizeX=1.0, PhysicalSizeY=1.0, PhysicalSizeZ=1.0,
            PhysicalSizeUnit='μm', ImageName='', chNames=None, emWavelens=None,
            parent=None, rawDataStruct=None, sampleImgData=None,
            rawFilePath=None
        ):
        self.cancel = True
        self.trust = False
        self.overWrite = False
        rawFilename = os.path.splitext(rawFilename)[0]
        self.rawFilename = self.removeInvalidCharacters(rawFilename)
        self.rawFilePath = rawFilePath
        self.sampleImgData = sampleImgData
        self.ImageName = ImageName
        self.rawDataStruct = rawDataStruct
        self.readSampleImgDataAgain = False
        self.requestedReadingSampleImageDataAgain = False
        self.imageViewer = None
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setFont(fonts.font)

        mainLayout = QVBoxLayout()
        entriesLayout = QGridLayout()
        self.channelNameLayouts = (
            QVBoxLayout(), QVBoxLayout(), QVBoxLayout(), QVBoxLayout()
        )
        self.channelEmWLayouts = (
            QVBoxLayout(), QVBoxLayout(), QVBoxLayout(), QVBoxLayout()
        )
        buttonsLayout = QGridLayout()

        infoLabel = QLabel()
        infoTxt = (
            '<b>Confirm/Edit</b> the <b>metadata</b> below.'
        )
        infoLabel.setText(infoTxt)
        # padding: top, left, bottom, right
        infoLabel.setStyleSheet("font-size:12pt; padding:0px 0px 5px 0px;")
        mainLayout.addWidget(infoLabel, alignment=Qt.AlignCenter)

        noteLabel = QLabel()
        noteLabel.setText(
            f'NOTE: If you are not sure about some of the entries '
            'you can try to click "Ok".\n'
            'If they are wrong you will get '
            'an error message later when trying to read the data.'
        )
        noteLabel.setAlignment(Qt.AlignCenter)
        mainLayout.addWidget(noteLabel, alignment=Qt.AlignCenter)

        row = 0
        to_tif_radiobutton = QRadioButton(".tif")
        to_tif_radiobutton.setChecked(True)
        to_h5_radiobutton = QRadioButton(".h5")
        to_h5_radiobutton.setToolTip(
            '.h5 is highly recommended for big datasets to avoid memory issues.\n'
            'As a rule of thumb, if the single position, single channel file\n'
            'is larger than 1/5 of the available RAM we recommend using .h5 format'
        )
        self.to_h5_radiobutton = to_h5_radiobutton
        txt = 'File format:  '
        label = QLabel(txt)
        fileFormatLayout = QHBoxLayout()
        fileFormatLayout.addStretch(1)
        fileFormatLayout.addWidget(to_tif_radiobutton)
        fileFormatLayout.addStretch(1)
        fileFormatLayout.addWidget(to_h5_radiobutton)
        fileFormatLayout.addStretch(1)
        entriesLayout.addWidget(label, row, 0, alignment=Qt.AlignRight)
        entriesLayout.addLayout(fileFormatLayout, row, 1)
        to_h5_radiobutton.toggled.connect(self.updateFileFormat)

        row += 1
        self.SizeS_SB = QSpinBox()
        self.SizeS_SB.setAlignment(Qt.AlignCenter)
        self.SizeS_SB.setMinimum(1)
        self.SizeS_SB.setMaximum(2147483647)
        self.SizeS_SB.setValue(SizeS)
        txt = 'Number of positions (SizeS):  '
        label = QLabel(txt)
        entriesLayout.addWidget(label, row, 0, alignment=Qt.AlignRight)
        entriesLayout.addWidget(self.SizeS_SB, row, 1)
    
        if rawDataStruct == 0:
            row += 1
            # self.SizeS_SB.setValue(1)
            self.SizeS_SB.setDisabled(True)
            self.posSelector = widgets.ExpandableListBox()
            positions = ['All positions']
            positions.extend([f'Position_{i+1}' for i in range(SizeS)])
            self.posSelector.addItems(positions)
            txt = 'Positions to save:  '
            label = QLabel(txt)
            entriesLayout.addWidget(label, row, 0, alignment=Qt.AlignRight)
            entriesLayout.addWidget(self.posSelector, row, 1)
            self.SizeS_SB.valueChanged.connect(self.SizeSvalueChanged)

        row += 1
        self.LensNA_DSB = QDoubleSpinBox()
        self.LensNA_DSB.setAlignment(Qt.AlignCenter)
        self.LensNA_DSB.setSingleStep(0.1)
        self.LensNA_DSB.setValue(LensNA)
        txt = 'Numerical Aperture Objective Lens:  '
        label = QLabel(txt)
        entriesLayout.addWidget(label, row, 0, alignment=Qt.AlignRight)
        entriesLayout.addWidget(self.LensNA_DSB, row, 1)
        
        row += 1
        self.SizeT_SB = QSpinBox()
        self.SizeT_SB.setAlignment(Qt.AlignCenter)
        self.SizeT_SB.setMinimum(1)
        self.SizeT_SB.setMaximum(2147483647)
        self.SizeT_SB.setValue(SizeT)
        txt = 'Number of frames (SizeT):  '
        label = QLabel(txt)
        entriesLayout.addWidget(label, row, 0, alignment=Qt.AlignRight)
        entriesLayout.addWidget(self.SizeT_SB, row, 1)
        self.SizeT_SB.valueChanged.connect(self.hideShowTimeIncrement)
        
        row += 1
        self.timeRangeToSaveWidget = widgets.RangeSelector(integers=True)
        self.timeRangeToSaveWidget.setRange(1, SizeT)
        txt = 'Time range to save:  '
        label = QLabel(txt)
        self.timeRangeToSaveWidget.label = label
        entriesLayout.addWidget(label, row, 0, alignment=Qt.AlignRight)
        entriesLayout.addWidget(self.timeRangeToSaveWidget, row, 1)

        row += 1
        self.SizeZ_SB = QSpinBox()
        self.SizeZ_SB.setAlignment(Qt.AlignCenter)
        self.SizeZ_SB.setMinimum(1)
        self.SizeZ_SB.setMaximum(2147483647)
        self.SizeZ_SB.setValue(SizeZ)
        txt = 'Number of z-slices in the z-stack (SizeZ):  '
        label = QLabel(txt)
        entriesLayout.addWidget(label, row, 0, alignment=Qt.AlignRight)
        entriesLayout.addWidget(self.SizeZ_SB, row, 1)
        self.SizeZ_SB.valueChanged.connect(self.hideShowPhysicalSizeZ)

        row += 1
        self.TimeIncrement_DSB = widgets.FloatLineEdit(
            allowNegative=False, warningValues={1.0}
        )
        self.TimeIncrement_DSB.setValue(TimeIncrement)
        self.TimeIncrement_DSB.setMinimum(0.0)
        txt = 'Frame interval:  '
        label = QLabel(txt)
        self.TimeIncrement_Label = label
        entriesLayout.addWidget(label, row, 0, alignment=Qt.AlignRight)
        entriesLayout.addWidget(self.TimeIncrement_DSB, row, 1)

        self.TimeIncrementUnit_CB = QComboBox()
        unitItems = [
            'ms', 'seconds', 'minutes', 'hours'
        ]
        currentTxt = [unit for unit in unitItems
                      if unit.startswith(TimeIncrementUnit)]
        self.TimeIncrementUnit_CB.addItems(unitItems)
        if currentTxt:
            self.TimeIncrementUnit_CB.setCurrentText(currentTxt[0])
        entriesLayout.addWidget(
            self.TimeIncrementUnit_CB, row, 2, alignment=Qt.AlignLeft
        )

        row += 1
        self.PhysicalSizeX_DSB = QDoubleSpinBox()
        self.PhysicalSizeX_DSB.setAlignment(Qt.AlignCenter)
        self.PhysicalSizeX_DSB.setMaximum(2147483647.0)
        self.PhysicalSizeX_DSB.setSingleStep(0.001)
        self.PhysicalSizeX_DSB.setDecimals(7)
        self.PhysicalSizeX_DSB.setValue(PhysicalSizeX)
        txt = 'Pixel width (X):  '
        label = QLabel(txt)
        entriesLayout.addWidget(label, row, 0, alignment=Qt.AlignRight)
        entriesLayout.addWidget(self.PhysicalSizeX_DSB, row, 1)

        self.PhysicalSizeUnit_CB = QComboBox()
        unitItems = [
            'nm', 'μm', 'mm', 'cm'
        ]
        currentTxt = [unit for unit in unitItems
                      if unit.startswith(PhysicalSizeUnit)]
        self.PhysicalSizeUnit_CB.addItems(unitItems)
        if currentTxt:
            self.PhysicalSizeUnit_CB.setCurrentText(currentTxt[0])
        else:
            self.PhysicalSizeUnit_CB.setCurrentText(unitItems[1])
        entriesLayout.addWidget(
            self.PhysicalSizeUnit_CB, row, 2, alignment=Qt.AlignLeft
        )
        self.PhysicalSizeUnit_CB.currentTextChanged.connect(self.updatePSUnit)

        row += 1
        self.PhysicalSizeY_DSB = QDoubleSpinBox()
        self.PhysicalSizeY_DSB.setAlignment(Qt.AlignCenter)
        self.PhysicalSizeY_DSB.setMaximum(2147483647.0)
        self.PhysicalSizeY_DSB.setSingleStep(0.001)
        self.PhysicalSizeY_DSB.setDecimals(7)
        self.PhysicalSizeY_DSB.setValue(PhysicalSizeY)
        txt = 'Pixel height (Y):  '
        label = QLabel(txt)
        entriesLayout.addWidget(label, row, 0, alignment=Qt.AlignRight)
        entriesLayout.addWidget(self.PhysicalSizeY_DSB, row, 1)

        self.PhysicalSizeYUnit_Label = QLabel()
        self.PhysicalSizeYUnit_Label.setStyleSheet(
            'font-size:13px; padding:5px 0px 2px 0px;'
        )
        unit = self.PhysicalSizeUnit_CB.currentText()
        self.PhysicalSizeYUnit_Label.setText(unit)
        entriesLayout.addWidget(self.PhysicalSizeYUnit_Label, row, 2)

        row += 1
        self.PhysicalSizeZ_DSB = QDoubleSpinBox()
        self.PhysicalSizeZ_DSB.setAlignment(Qt.AlignCenter)
        self.PhysicalSizeZ_DSB.setMaximum(2147483647.0)
        self.PhysicalSizeZ_DSB.setSingleStep(0.001)
        self.PhysicalSizeZ_DSB.setDecimals(7)
        self.PhysicalSizeZ_DSB.setValue(PhysicalSizeZ)
        txt = 'Voxel depth (Z):  '
        self.PSZlabel = QLabel(txt)
        entriesLayout.addWidget(self.PSZlabel, row, 0, alignment=Qt.AlignRight)
        entriesLayout.addWidget(self.PhysicalSizeZ_DSB, row, 1)

        self.PhysicalSizeZUnit_Label = QLabel()
        # padding: top, left, bottom, right
        self.PhysicalSizeZUnit_Label.setStyleSheet(
            'font-size:13px; padding:5px 0px 2px 0px;'
        )
        unit = self.PhysicalSizeUnit_CB.currentText()
        self.PhysicalSizeZUnit_Label.setText(unit)
        entriesLayout.addWidget(self.PhysicalSizeZUnit_Label, row, 2)

        if SizeZ == 1:
            self.PSZlabel.hide()
            self.PhysicalSizeZ_DSB.hide()
            self.PhysicalSizeZUnit_Label.hide()

        row += 1
        self.SizeC_SB = QSpinBox()
        self.SizeC_SB.setAlignment(Qt.AlignCenter)
        self.SizeC_SB.setMinimum(1)
        self.SizeC_SB.setMaximum(2147483647)
        self.SizeC_SB.setValue(SizeC)
        txt = 'Number of channels (SizeC):  '
        label = QLabel(txt)
        entriesLayout.addWidget(label, row, 0, alignment=Qt.AlignRight)
        entriesLayout.addWidget(self.SizeC_SB, row, 1)
        self.SizeC_SB.valueChanged.connect(self.addRemoveChannels)

        row += 1
        for j, layout in enumerate(self.channelNameLayouts):
            entriesLayout.addLayout(layout, row, j)

        self.chNames_QLEs = []
        self.saveChannels_QCBs = []
        self.filename_QLabels = []
        self.showChannelDataButtons = []

        ext = 'h5' if self.to_h5_radiobutton.isChecked() else 'tif'
        for c in range(SizeC):
            chName_QLE = QLineEdit()
            chName_QLE.setStyleSheet('')
            chName_QLE.setAlignment(Qt.AlignCenter)
            chName_QLE.textChanged.connect(self.checkChNames)
            if chNames is not None:
                chName_QLE.setText(chNames[c])
            else:
                chName_QLE.setText(f'channel_{c}')
                filename = f''

            txt = f'Channel {c} name:  '
            label = QLabel(txt)

            filenameDescLabel = QLabel(f'<i>e.g., filename for channel {c}:  </i>')

            chName = chName_QLE.text()
            chName = self.removeInvalidCharacters(chName)
            rawFilename = self.elidedRawFilename()
            filenameLabel = QLabel(f"""
                <p style=font-size:10px>{rawFilename}_{chName}.{ext}</p>
            """)
            filenameLabel.setToolTip(f'{self.rawFilename}_{chName}.{ext}')

            checkBox = QCheckBox('Save this channel')
            checkBox.setChecked(True)
            checkBox.stateChanged.connect(self.saveCh_checkBox_cb)

            self.channelNameLayouts[0].addWidget(label, alignment=Qt.AlignRight)
            self.channelNameLayouts[0].addWidget(
                filenameDescLabel, alignment=Qt.AlignRight
            )
            self.channelNameLayouts[1].addWidget(chName_QLE)
            self.channelNameLayouts[1].addWidget(
                filenameLabel, alignment=Qt.AlignCenter
            )

            self.channelNameLayouts[2].addWidget(checkBox)
            if c == 0 and ImageName:
                addImageName_QCB = QCheckBox('Include image name')
                addImageName_QCB.stateChanged.connect(self.addImageName_cb)
                self.addImageName_QCB = addImageName_QCB
                self.channelNameLayouts[2].addWidget(addImageName_QCB)
            else:
                self.addImageName_QCB = QCheckBox('dummy')
                self.addImageName_QCB.hide()
                self.channelNameLayouts[2].addWidget(QLabel())

            showChannelDataButton = QPushButton()
            showChannelDataButton.setIcon(QIcon(":eye-plus.svg"))
            showChannelDataButton.clicked.connect(self.showChannelData)
            self.channelNameLayouts[3].addWidget(showChannelDataButton)
            if self.sampleImgData is None:
                showChannelDataButton.setDisabled(True)

            self.chNames_QLEs.append(chName_QLE)
            self.saveChannels_QCBs.append(checkBox)
            self.filename_QLabels.append(filenameLabel)
            self.showChannelDataButtons.append(showChannelDataButton)

        self.checkChNames()

        row += 1
        for j, layout in enumerate(self.channelEmWLayouts):
            entriesLayout.addLayout(layout, row, j)

        self.emWavelens_DSBs = []
        for c in range(SizeC):
            row += 1
            emWavelen_DSB = QDoubleSpinBox()
            emWavelen_DSB.setAlignment(Qt.AlignCenter)
            emWavelen_DSB.setMaximum(2147483647.0)
            emWavelen_DSB.setSingleStep(0.001)
            emWavelen_DSB.setDecimals(2)
            if emWavelens is not None:
                emWavelen_DSB.setValue(emWavelens[c])
            else:
                emWavelen_DSB.setValue(500.0)

            txt = f'Channel {c} emission wavelength:  '
            label = QLabel(txt)
            self.channelEmWLayouts[0].addWidget(label, alignment=Qt.AlignRight)
            self.channelEmWLayouts[1].addWidget(emWavelen_DSB)
            self.emWavelens_DSBs.append(emWavelen_DSB)

            unit = QLabel('nm')
            unit.setStyleSheet('font-size:13px; padding:5px 0px 2px 0px;')
            self.channelEmWLayouts[2].addWidget(unit)

        entriesLayout.setContentsMargins(0, 15, 0, 0)

        if rawDataStruct is None or rawDataStruct!=-1:
            okButton = widgets.okPushButton(' Ok ')
        elif rawDataStruct==1:
            okButton = QPushButton(' Load next position ')
        buttonsLayout.addWidget(okButton, 0, 1)

        self.trustButton = None
        self.overWriteButton = None
        if rawDataStruct==1:
            trustButton = QPushButton(
                ' Trust metadata reader\n for all next positions ')
            trustButton.setToolTip(
                "If you didn't have to manually modify metadata entries\n"
                "it is very likely that metadata from the metadata reader\n"
                "will be correct also for all the next positions.\n\n"
                "Click this button to stop showing this dialog and use\n"
                "the metadata from the reader for all the next files.\n"
                "(except for channel names, I will use the manually entered)"
            )
            buttonsLayout.addWidget(trustButton, 1, 1)
            self.trustButton = trustButton

            overWriteButton = QPushButton(
                ' Use the above metadata\n for all the next positions ')
            overWriteButton.setToolTip(
                "If you had to manually modify metadata entries\n"
                "AND you know they will be the same for all next positions\n"
                "you can click this button to stop showing this dialog\n"
                "and use the same metadata for all the next positions."
            )
            buttonsLayout.addWidget(overWriteButton, 1, 2)
            self.overWriteButton = overWriteButton

            trustButton.clicked.connect(self.ok_cb)
            overWriteButton.clicked.connect(self.ok_cb)

        cancelButton = widgets.cancelPushButton('Cancel')
        buttonsLayout.addWidget(cancelButton, 0, 2)
        buttonsLayout.setColumnStretch(0, 1)
        buttonsLayout.setColumnStretch(3, 1)
        buttonsLayout.setContentsMargins(0, 10, 0, 0)

        mainLayout.addLayout(entriesLayout)
        mainLayout.addLayout(buttonsLayout)
        mainLayout.addStretch(1)

        okButton.clicked.connect(self.ok_cb)
        cancelButton.clicked.connect(self.cancel_cb)
        
        self.hideShowTimeIncrement(SizeT)
        self.readSampleImgDataAgain = False

        self.setLayout(mainLayout)
        # self.setModal(True)

    def saveCh_checkBox_cb(self, state):
        self.checkChNames()
        idx = self.saveChannels_QCBs.index(self.sender())
        LE = self.chNames_QLEs[idx]
        idx *= 2
        LE.setDisabled(state==0)
        label = self.channelNameLayouts[0].itemAt(idx).widget()
        if state == 0:
            label.setStyleSheet('color: gray; font-size: 10pt')
        else:
            label.setStyleSheet('color: black; font-size: 10pt')

        label = self.channelNameLayouts[0].itemAt(idx+1).widget()
        if state == 0:
            label.setStyleSheet('color: gray; font-size: 10pt')
        else:
            label.setStyleSheet('color: black; font-size: 10pt')

        label = self.channelNameLayouts[1].itemAt(idx+1).widget()
        if state == 0:
            label.setStyleSheet('color: gray; font-size: 10pt')
        else:
            label.setStyleSheet('color: black; font-size: 10pt')

    def addImageName_cb(self, state):
        for idx in range(self.SizeC_SB.value()):
            self.updateFilename(idx)

    def setInvalidChName_StyleSheet(self, LE):
        LE.setStyleSheet(
            'border-radius: 4px;'
            'border: 1.5px solid red;'
            'padding: 1px 0px 1px 0px'
        )

    def removeInvalidCharacters(self, chName):
        # Remove invalid charachters
        chName = "".join(
            c if c.isalnum() or c=='_' or c=='' else '_' for c in chName
        )
        trim_ = chName.endswith('_')
        while trim_:
            chName = chName[:-1]
            trim_ = chName.endswith('_')
        return chName

    def updateFileFormat(self, is_h5):
        for idx in range(len(self.chNames_QLEs)):
            self.updateFilename(idx)
    
    def SizeSvalueChanged(self, SizeS):
        positions = ['All positions']
        positions.extend([f'Position_{i+1}' for i in range(SizeS)])
        self.posSelector.setItems(positions)
    
    def elidedRawFilename(self):
        n = 31
        idx = int((n-3)/2)
        if len(self.rawFilename) > 21:
            elidedText = f'{self.rawFilename[:idx]}...{self.rawFilename[-idx:]}'
        else:
            elidedText = self.rawFilename
        return elidedText

    def updateFilename(self, idx):
        chName = self.chNames_QLEs[idx].text()
        chName = self.removeInvalidCharacters(chName)
        if self.rawDataStruct == 2:
            rawFilename = f'{self.rawFilename}_s{idx+1}'
        else:
            rawFilename = self.rawFilename

        ext = 'h5' if self.to_h5_radiobutton.isChecked() else 'tif'

        rawFilename = self.elidedRawFilename()

        filenameLabel = self.filename_QLabels[idx]
        if self.addImageName_QCB.isChecked():
            self.ImageName = self.removeInvalidCharacters(self.ImageName)
            filename = (f"""
                <p style=font-size:10px>
                    {rawFilename}_{self.ImageName}_{chName}.{ext}
                </p>
            """)
            fullFilename = f'{self.rawFilename}_{self.ImageName}_{chName}.{ext}'
        else:
            filename = (f"""
                <p style=font-size:10px>
                    {rawFilename}_{chName}.{ext}
                </p>
            """)
            fullFilename = f'{self.rawFilename}_{chName}.{ext}'
        filenameLabel.setToolTip(fullFilename)
        filenameLabel.setText(filename)

    def checkChNames(self, text=''):
        if self.sender() in self.chNames_QLEs:
            idx = self.chNames_QLEs.index(self.sender())
            self.updateFilename(idx)
        elif self.sender() in self.saveChannels_QCBs:
            idx = self.saveChannels_QCBs.index(self.sender())
            self.updateFilename(idx)


        areChNamesValid = True
        if len(self.chNames_QLEs) == 1:
            LE1 = self.chNames_QLEs[0]
            saveCh = self.saveChannels_QCBs[0].isChecked()
            if not saveCh:
                LE1.setStyleSheet('')
                return areChNamesValid

            s1 = LE1.text()
            if not s1:
                self.setInvalidChName_StyleSheet(LE1)
                areChNamesValid = False
            else:
                LE1.setStyleSheet('')
            return areChNamesValid

        for LE1, LE2 in combinations(self.chNames_QLEs, 2):
            s1 = LE1.text()
            s2 = LE2.text()
            LE1_idx = self.chNames_QLEs.index(LE1)
            LE2_idx = self.chNames_QLEs.index(LE2)
            saveCh1 = self.saveChannels_QCBs[LE1_idx].isChecked()
            saveCh2 = self.saveChannels_QCBs[LE2_idx].isChecked()
            if not s1 or not s2 or s1==s2:
                if not s1 and saveCh1:
                    self.setInvalidChName_StyleSheet(LE1)
                    areChNamesValid = False
                else:
                    LE1.setStyleSheet('')
                if not s2 and saveCh2:
                    self.setInvalidChName_StyleSheet(LE2)
                    areChNamesValid = False
                else:
                    LE2.setStyleSheet('')
                if s1 == s2 and saveCh1 and saveCh2:
                    self.setInvalidChName_StyleSheet(LE1)
                    self.setInvalidChName_StyleSheet(LE2)
                    areChNamesValid = False
            else:
                LE1.setStyleSheet('')
                LE2.setStyleSheet('')
        return areChNamesValid

    def hideShowTimeIncrement(self, value):
        if self.TimeIncrement_DSB.isVisible() and value == 1:
            self.readSampleImgDataAgain = True
        
        if not self.TimeIncrement_DSB.isVisible() and value > 1:
            self.readSampleImgDataAgain = True
            
        if value > 1:
            self.TimeIncrement_DSB.show()
            self.TimeIncrementUnit_CB.show()
            self.TimeIncrement_Label.show()
            self.timeRangeToSaveWidget.show()
            self.timeRangeToSaveWidget.label.show()
            self.timeRangeToSaveWidget.setRange(1, value)
        else:
            self.TimeIncrement_DSB.hide()
            self.TimeIncrementUnit_CB.hide()
            self.TimeIncrement_Label.hide()
            self.timeRangeToSaveWidget.hide()
            self.timeRangeToSaveWidget.label.hide()

    def hideShowPhysicalSizeZ(self, value):
        if value > 1:
            self.PSZlabel.show()
            self.PhysicalSizeZ_DSB.show()
            self.PhysicalSizeZUnit_Label.show()
        else:
            self.PSZlabel.hide()
            self.PhysicalSizeZ_DSB.hide()
            self.PhysicalSizeZUnit_Label.hide()
        self.readSampleImgDataAgain = True

    def updatePSUnit(self, unit):
        self.PhysicalSizeYUnit_Label.setText(unit)
        self.PhysicalSizeZUnit_Label.setText(unit)
    
    def warnRestart(self):
        msg = widgets.myMessageBox(showCentered=False, wrapText=False)
        txt = html_utils.paragraph("""
            Since you manually changed some of the metadata, this dialogue will now restart<br>
            because it <b>needs to read the image data again</b>.<br><br>
            Thank you for your patience.
        """)
        msg.warning(self, 'Restart required', txt)

    def showChannelData(self, checked=False, idx=None):
        if self.readSampleImgDataAgain:
            # User changed SizeZ, SizeT, or SizeC --> we need to read sample 
            # image again
            del self.sampleImgData
            self.requestedReadingSampleImageDataAgain = True
            self.sampleImgData = None
            self.warnRestart()
            self.getValues()
            self.cancel = False
            self.close()
            return
        
        if idx is None:
            idx = self.showChannelDataButtons.index(self.sender())
        dimsOrder = 'ctz'
        imgData = self.sampleImgData[dimsOrder][idx]
        posData = myutils.utilClass()
        posData.frame_i = 0
        sampleSizeT = 4 if self.SizeT_SB.value() >= 4 else self.SizeT_SB.value()
        posData.SizeT = sampleSizeT
        SizeZ = self.SizeZ_SB.value()
        posData.SizeZ = 20 if SizeZ>20 else SizeZ
        posData.filename = f'{self.rawFilename}_C={idx}'
        posData.segmInfo_df = pd.DataFrame({
            'filename': [posData.filename]*sampleSizeT,
            'frame_i': range(sampleSizeT),
            'which_z_proj_gui': ['single z-slice']*sampleSizeT,
            'z_slice_used_gui': [int(posData.SizeZ/2)]*sampleSizeT
        }).set_index(['filename', 'frame_i'])
        path_li = os.path.normpath(self.rawFilePath).split(os.sep)
        posData.relPath = f'{f"{os.sep}".join(path_li[-3:1])}'
        posData.relPath = f'{posData.relPath}{os.sep}{posData.filename}'
        if sampleSizeT == 1:
            posData.img_data = [imgData] # single frame data
        else:
            posData.img_data = imgData

        if self.imageViewer is not None:
            self.imageViewer.close()
        
        self.imageViewer = imageViewer(
            posData=posData, isSigleFrame=False, enableOverlay=False
        )
        self.imageViewer.channelIndex = idx
        self.imageViewer.update_img()
        self.imageViewer.sigClosed.connect(self.imageViewerClosed)
        self.imageViewer.show()
    
    def imageViewerClosed(self):
        self.imageViewer = None

    def addRemoveChannels(self, value):
        self.readSampleImgDataAgain = True
        currentSizeC = len(self.chNames_QLEs)
        DeltaChannels = abs(value-currentSizeC)
        ext = 'h5' if self.to_h5_radiobutton.isChecked() else 'tif'
        if value > currentSizeC:
            for c in range(currentSizeC, currentSizeC+DeltaChannels):
                chName_QLE = QLineEdit()
                chName_QLE.setStyleSheet('')
                chName_QLE.setAlignment(Qt.AlignCenter)
                chName_QLE.setText(f'channel_{c}')
                chName_QLE.textChanged.connect(self.checkChNames)

                txt = f'Channel {c} name:  '
                label = QLabel(txt)

                filenameDescLabel = QLabel(
                    f'<i>e.g., filename for channel {c}:  </i>'
                )

                chName = chName_QLE.text()
                rawFilename = self.elidedRawFilename()
                filenameLabel = QLabel(f"""
                    <p style=font-size:10px>{rawFilename}_{chName}.{ext}</p>
                """)
                filenameLabel.setToolTip(f'{self.rawFilename}_{chName}.{ext}')

                checkBox = QCheckBox('Save this channel')
                checkBox.setChecked(True)
                checkBox.stateChanged.connect(self.saveCh_checkBox_cb)

                self.channelNameLayouts[0].addWidget(label, alignment=Qt.AlignRight)
                self.channelNameLayouts[0].addWidget(
                    filenameDescLabel, alignment=Qt.AlignRight
                )
                self.channelNameLayouts[1].addWidget(chName_QLE)
                self.channelNameLayouts[1].addWidget(
                    filenameLabel, alignment=Qt.AlignCenter
                )

                self.channelNameLayouts[2].addWidget(checkBox)
                self.channelNameLayouts[2].addWidget(QLabel())

                showChannelDataButton = QPushButton()
                showChannelDataButton.setIcon(QIcon(":eye-plus.svg"))
                showChannelDataButton.clicked.connect(self.showChannelData)
                self.channelNameLayouts[3].addWidget(showChannelDataButton)
                if self.sampleImgData is None:
                    showChannelDataButton.setDisabled(True)

                self.chNames_QLEs.append(chName_QLE)
                self.saveChannels_QCBs.append(checkBox)
                self.filename_QLabels.append(filenameLabel)
                self.showChannelDataButtons.append(showChannelDataButton)

                emWavelen_DSB = QDoubleSpinBox()
                emWavelen_DSB.setAlignment(Qt.AlignCenter)
                emWavelen_DSB.setMaximum(2147483647.0)
                emWavelen_DSB.setSingleStep(0.001)
                emWavelen_DSB.setDecimals(2)
                emWavelen_DSB.setValue(500.0)
                unit = QLabel('nm')
                unit.setStyleSheet('font-size:13px; padding:5px 0px 2px 0px;')

                txt = f'Channel {c} emission wavelength:  '
                label = QLabel(txt)
                self.channelEmWLayouts[0].addWidget(label, alignment=Qt.AlignRight)
                self.channelEmWLayouts[1].addWidget(emWavelen_DSB)
                self.channelEmWLayouts[2].addWidget(unit)
                self.emWavelens_DSBs.append(emWavelen_DSB)
        else:
            for c in range(currentSizeC, currentSizeC+DeltaChannels):
                idx = (c-1)*2
                label1 = self.channelNameLayouts[0].itemAt(idx).widget()
                label2 = self.channelNameLayouts[0].itemAt(idx+1).widget()
                chName_QLE = self.channelNameLayouts[1].itemAt(idx).widget()
                filename_L = self.channelNameLayouts[1].itemAt(idx+1).widget()
                checkBox = self.channelNameLayouts[2].itemAt(idx).widget()
                dummyLabel = self.channelNameLayouts[2].itemAt(idx+1).widget()
                showButton = self.showChannelDataButtons[-1]
                showButton.clicked.disconnect()

                self.channelNameLayouts[0].removeWidget(label1)
                self.channelNameLayouts[0].removeWidget(label2)
                self.channelNameLayouts[1].removeWidget(chName_QLE)
                self.channelNameLayouts[1].removeWidget(filename_L)
                self.channelNameLayouts[2].removeWidget(checkBox)
                self.channelNameLayouts[2].removeWidget(dummyLabel)
                self.channelNameLayouts[3].removeWidget(showButton)

                self.chNames_QLEs.pop(-1)
                self.saveChannels_QCBs.pop(-1)
                self.filename_QLabels.pop(-1)
                self.showChannelDataButtons.pop(-1)

                label = self.channelEmWLayouts[0].itemAt(c-1).widget()
                emWavelen_DSB = self.channelEmWLayouts[1].itemAt(c-1).widget()
                unit = self.channelEmWLayouts[2].itemAt(c-1).widget()
                self.channelEmWLayouts[0].removeWidget(label)
                self.channelEmWLayouts[1].removeWidget(emWavelen_DSB)
                self.channelEmWLayouts[2].removeWidget(unit)
                self.emWavelens_DSBs.pop(-1)

                self.adjustSize()
    
    def ok_cb(self, event):
        areChNamesValid = self.checkChNames()
        if not areChNamesValid:
            err_msg = html_utils.paragraph(
                'Channel names <b>cannot be empty</b> or equal to each other.'
                '<br><br>'
                'Insert a unique text for each channel name.'
            )
            msg = widgets.myMessageBox()
            msg.critical(
               self, 'Invalid channel names', err_msg
            )
            return
        
        self.getValues()
        self.convertUnits()

        if self.sender() == self.trustButton:
            self.trust = True
        elif self.sender() == self.overWriteButton:
            self.overWrite = True

        self.cancel = False
        self.close()

    def getValues(self):
        self.LensNA = self.LensNA_DSB.value()
        self.SizeT = self.SizeT_SB.value()
        self.SizeZ = self.SizeZ_SB.value()
        self.SizeC = self.SizeC_SB.value()
        self.SizeS = self.SizeS_SB.value()
        self.timeRangeToSave = self.timeRangeToSaveWidget.range()
        self.TimeIncrement = self.TimeIncrement_DSB.value()
        self.PhysicalSizeX = self.PhysicalSizeX_DSB.value()
        self.PhysicalSizeY = self.PhysicalSizeY_DSB.value()
        self.PhysicalSizeZ = self.PhysicalSizeZ_DSB.value()
        self.to_h5 = self.to_h5_radiobutton.isChecked()
        if hasattr(self, 'posSelector'):
            self.selectedPos = self.posSelector.selectedItemsText()
        else:
            self.selectedPos = ['All Positions']
        self.chNames = []
        if hasattr(self, 'addImageName_QCB'):
            self.addImageName = self.addImageName_QCB.isChecked()
        else:
            self.addImageName = False
        self.saveChannels = []
        for LE, QCB in zip(self.chNames_QLEs, self.saveChannels_QCBs):
            s = LE.text()
            s = "".join(c if c.isalnum() or c=='_' or c=='' else '_' for c in s)
            trim_ = s.endswith('_')
            while trim_:
                s = s[:-1]
                trim_ = s.endswith('_')
            self.chNames.append(s)
            self.saveChannels.append(QCB.isChecked())
        self.emWavelens = [DSB.value() for DSB in self.emWavelens_DSBs]

    def convertUnits(self):
        timeUnit = self.TimeIncrementUnit_CB.currentText()
        if timeUnit == 'ms':
            self.TimeIncrement /= 1000
        elif timeUnit == 'minutes':
            self.TimeIncrement *= 60
        elif timeUnit == 'hours':
            self.TimeIncrement *= 3600

        PhysicalSizeUnit = self.PhysicalSizeUnit_CB.currentText()
        if timeUnit == 'nm':
            self.PhysicalSizeX /= 1000
            self.PhysicalSizeY /= 1000
            self.PhysicalSizeZ /= 1000
        elif timeUnit == 'mm':
            self.PhysicalSizeX *= 1000
            self.PhysicalSizeY *= 1000
            self.PhysicalSizeZ *= 1000
        elif timeUnit == 'cm':
            self.PhysicalSizeX *= 1e4
            self.PhysicalSizeY *= 1e4
            self.PhysicalSizeZ *= 1e4

    def cancel_cb(self, event):
        self.cancel = True
        self.close()

    def exec_(self):
        self.show(block=True)
    
    def setSize(self):
        h = self.SizeS_SB.height()
        self.TimeIncrement_DSB.setMinimumHeight(h)

    def show(self, block=False):
        _window_stacking.set_window_flags_on_top(self, Qt.Window)
        super().show()
        self.setSize()
        if block:
            self.loop = QEventLoop()
            self.loop.exec_()

    def closeEvent(self, event):
        if hasattr(self, 'loop'):
            self.loop.exit()

class CellACDCTrackerParamsWin(QDialog):
    def __init__(self, parent=None):
        self.cancel = True
        super().__init__(parent)

        _window_stacking.set_window_flags_on_top(self, Qt.Window)
        self.setWindowTitle('Cell-ACDC tracker parameters')

        paramsLayout = QGridLayout()
        paramsBox = QGroupBox()

        row = 0
        label = QLabel(html_utils.paragraph(
            'Minimum overlap between objects'
        ))
        paramsLayout.addWidget(label, row, 0)
        maxOverlapSpinbox = QDoubleSpinBox()
        maxOverlapSpinbox.setAlignment(Qt.AlignCenter)
        maxOverlapSpinbox.setMinimum(0)
        maxOverlapSpinbox.setMaximum(1)
        maxOverlapSpinbox.setSingleStep(0.1)
        maxOverlapSpinbox.setValue(0.4)
        self.maxOverlapSpinbox = maxOverlapSpinbox
        paramsLayout.addWidget(maxOverlapSpinbox, row, 1)
        infoButton = widgets.infoPushButton()
        infoButton.clicked.connect(self.showInfo)
        paramsLayout.addWidget(infoButton, row, 2)
        paramsLayout.setColumnStretch(0, 0)
        paramsLayout.setColumnStretch(1, 1)
        paramsLayout.setColumnStretch(2, 0)

        cancelButton = widgets.cancelPushButton('Cancel')
        okButton = widgets.okPushButton(' Ok ')
        cancelButton.clicked.connect(self.cancel_cb)
        okButton.clicked.connect(self.ok_cb)

        buttonsLayout = QHBoxLayout()
        buttonsLayout.addStretch(1)
        buttonsLayout.addWidget(cancelButton)
        buttonsLayout.addSpacing(20)
        buttonsLayout.addWidget(okButton)

        layout = QVBoxLayout()
        infoText = html_utils.paragraph('<b>Cell-ACDC tracker parameters</b>')
        infoLabel = QLabel(infoText)
        layout.addWidget(infoLabel, alignment=Qt.AlignCenter)
        layout.addSpacing(10)
        paramsBox.setLayout(paramsLayout)
        layout.addWidget(paramsBox)
        layout.addSpacing(20)
        layout.addLayout(buttonsLayout)
        layout.addStretch(1)
        self.setLayout(layout)
        self.setFont(fonts.font)

    def showInfo(self):
        msg = widgets.myMessageBox(wrapText=False)
        txt = html_utils.paragraph(
            'Cell-ACDC tracker computes the percentage of overlap between '
            'all the objects<br> at frame <code>n</code> and all the '
            'objects in previous frame <code>n-1</code>.<br><br>'
            'All objects with <b>overlap less than</b> '
            '<code>Minimum overlap between objects</code><br>are considered '
            '<b>new objects</b>.<br><br>'
            'Set this value to 0 if you want to force tracking of ALL the '
            'objects<br> in the previous frame (e.g., if cells move a lot '
            'between frames)'
        )
        msg.information(self, 'Cell-ACDC tracker info', txt)

    def ok_cb(self, checked=False):
        self.cancel = False
        self.params = {'IoA_thresh': self.maxOverlapSpinbox.value()}
        self.close()

    def cancel_cb(self, event):
        self.cancel = True
        self.close()

    def exec_(self):
        self.show(block=True)

    def show(self, block=False):
        super().show()
        self.resize(int(self.width()*1.3), self.height())
        if block:
            self.loop = QEventLoop()
            self.loop.exec_()

    def closeEvent(self, event):
        if hasattr(self, 'loop'):
            self.loop.exit()

class BayesianTrackerParamsWin(QDialog):
    def __init__(
            self, segmShape, parent=None, channels=None, 
            currentChannelName=None
        ):
        self.cancel = True
        super().__init__(parent)

        self.channels = channels
        self.currentChannelName = currentChannelName

        _window_stacking.set_window_flags_on_top(self, Qt.Window)
        self.setWindowTitle('Bayesian tracker parameters')

        paramsLayout = QGridLayout()
        paramsBox = QGroupBox()

        row = 0
        this_path = os.path.dirname(os.path.abspath(__file__))
        default_model_path = os.path.join(
            this_path, 'trackers', 'BayesianTracker',
            'model', 'cell_config.json'
        )
        label = QLabel(html_utils.paragraph('Model path'))
        paramsLayout.addWidget(label, row, 0)
        modelPathLineEdit = QLineEdit()
        start_dir = ''
        if os.path.exists(default_model_path):
            start_dir = os.path.dirname(default_model_path)
            modelPathLineEdit.setText(default_model_path)
        self.modelPathLineEdit = modelPathLineEdit
        paramsLayout.addWidget(modelPathLineEdit, row, 1)
        browseButton = widgets.browseFileButton(
            title='Select Bayesian Tracker model file',
            ext={'JSON Config': ('.json',)},
            start_dir=start_dir
        )
        browseButton.sigPathSelected.connect(self.onPathSelected)
        paramsLayout.addWidget(browseButton, row, 2, alignment=Qt.AlignLeft)

        if self.channels is not None:
            row += 1
            label = QLabel(html_utils.paragraph('Intensity image channel:  '))
            paramsLayout.addWidget(label, row, 0)
            items = ['None', *self.channels]
            self.channelCombobox = widgets.QCenteredComboBox()
            self.channelCombobox.addItems(items)
            paramsLayout.addWidget(self.channelCombobox, row, 1)
            if self.currentChannelName is not None:
                self.channelCombobox.setCurrentText(self.currentChannelName)

        row += 1
        label = QLabel(html_utils.paragraph('Features'))
        paramsLayout.addWidget(label, row, 0)
        selectFeaturesButton = widgets.setPushButton('Select features')
        paramsLayout.addWidget(selectFeaturesButton, row, 1)
        self.features = []
        selectFeaturesButton.clicked.connect(self.selectFeatures)

        row += 1
        label = QLabel(html_utils.paragraph('Verbose'))
        paramsLayout.addWidget(label, row, 0)
        verboseToggle = widgets.Toggle()
        verboseToggle.setChecked(True)
        self.verboseToggle = verboseToggle
        paramsLayout.addWidget(verboseToggle, row, 1, alignment=Qt.AlignCenter)

        row += 1
        label = QLabel(html_utils.paragraph('Run optimizer'))
        paramsLayout.addWidget(label, row, 0)
        optimizeToggle = widgets.Toggle()
        optimizeToggle.setChecked(True)
        self.optimizeToggle = optimizeToggle
        paramsLayout.addWidget(optimizeToggle, row, 1, alignment=Qt.AlignCenter)

        row += 1
        label = QLabel(html_utils.paragraph('Max search radius'))
        paramsLayout.addWidget(label, row, 0)
        maxSearchRadiusSpinbox = QSpinBox()
        maxSearchRadiusSpinbox.setAlignment(Qt.AlignCenter)
        maxSearchRadiusSpinbox.setMinimum(1)
        maxSearchRadiusSpinbox.setMaximum(2147483647)
        maxSearchRadiusSpinbox.setValue(50)
        self.maxSearchRadiusSpinbox = maxSearchRadiusSpinbox
        self.maxSearchRadiusSpinbox.setDisabled(True)
        paramsLayout.addWidget(maxSearchRadiusSpinbox, row, 1)

        row += 1
        Z, Y, X = segmShape
        label = QLabel(html_utils.paragraph('Tracking volume'))
        paramsLayout.addWidget(label, row, 0)
        volumeLineEdit = QLineEdit()
        defaultVol = f'  (0, {X}), (0, {Y})  '
        if Z > 1:
            defaultVol = f'{defaultVol}, (0, {Z})  '
        volumeLineEdit.setText(defaultVol)
        volumeLineEdit.setAlignment(Qt.AlignCenter)
        self.volumeLineEdit = volumeLineEdit
        paramsLayout.addWidget(volumeLineEdit, row, 1)

        row += 1
        label = QLabel(html_utils.paragraph('Interactive mode step size'))
        paramsLayout.addWidget(label, row, 0)
        stepSizeSpinbox = QSpinBox()
        stepSizeSpinbox.setAlignment(Qt.AlignCenter)
        stepSizeSpinbox.setMinimum(1)
        stepSizeSpinbox.setMaximum(2147483647)
        stepSizeSpinbox.setValue(100)
        self.stepSizeSpinbox = stepSizeSpinbox
        paramsLayout.addWidget(stepSizeSpinbox, row, 1)

        row += 1
        label = QLabel(html_utils.paragraph('Update method'))
        paramsLayout.addWidget(label, row, 0)
        updateMethodCombobox = QComboBox()
        updateMethodCombobox.addItems(['EXACT', 'APPROXIMATE'])
        self.updateMethodCombobox = updateMethodCombobox
        self.updateMethodCombobox.currentTextChanged.connect(self.methodChanged)
        paramsLayout.addWidget(updateMethodCombobox, row, 1)

        cancelButton = widgets.cancelPushButton('Cancel')
        okButton = widgets.okPushButton(' Ok ')
        cancelButton.clicked.connect(self.cancel_cb)
        okButton.clicked.connect(self.ok_cb)

        buttonsLayout = QHBoxLayout()
        buttonsLayout.addStretch(1)
        buttonsLayout.addWidget(cancelButton)
        buttonsLayout.addSpacing(20)
        buttonsLayout.addWidget(okButton)

        layout = QVBoxLayout()
        infoText = html_utils.paragraph('<b>Bayesian Tracker parameters</b>')
        infoLabel = QLabel(infoText)
        layout.addWidget(infoLabel, alignment=Qt.AlignCenter)
        layout.addSpacing(10)
        paramsBox.setLayout(paramsLayout)
        layout.addWidget(paramsBox)

        url = 'https://btrack.readthedocs.io/en/latest/index.html'
        moreInfoText = html_utils.paragraph(
            '<i>Find more info on the Bayesian Tracker\'s '
            f'<a href="{url}">home page</a></i>'
        )
        moreInfoLabel = QLabel(moreInfoText)
        moreInfoLabel.setOpenExternalLinks(True)
        layout.addWidget(moreInfoLabel, alignment=Qt.AlignCenter)

        layout.addSpacing(20)
        layout.addLayout(buttonsLayout)
        layout.addStretch(1)
        self.setLayout(layout)
        self.setFont(fonts.font)
    
    def selectFeatures(self):
        features = measurements.get_btrack_features()
        selectWin = widgets.QDialogListbox(
            'Select features',
            'Select features to use for tracking:\n',
            features, multiSelection=True, parent=self, 
            includeSelectionHelp=True
        )
        for i in range(selectWin.listBox.count()):
            item = selectWin.listBox.item(i)
            if item.text() in self.features:
                item.setSelected(True)
        selectWin.exec_()
        if selectWin.cancel:
            return
        self.features = selectWin.selectedItemsText

    def methodChanged(self, method):
        if method == 'APPROXIMATE':
            self.maxSearchRadiusSpinbox.setDisabled(False)
        else:
            self.maxSearchRadiusSpinbox.setDisabled(True)

    def onPathSelected(self, path):
        self.modelPathLineEdit.setText(path)

    def ok_cb(self, checked=False):
        self.cancel = False
        try:
            m = re.findall(r'\((\d+), *(\d+)\)', self.volumeLineEdit.text())
            if len(m) < 2:
                raise
            self.volume = tuple([(int(start), int(end)) for start, end in m])
            if len(self.volume) == 2:
                self.volume = (self.volume[0], self.volume[1], (-1e5, 1e5))
        except Exception as e:
            self.warnNotAcceptedVolume()
            return

        if not os.path.exists(self.modelPathLineEdit.text()):
            self.warnNotValidPath()
            return

        self.intensityImageChannel = None
        self.verbose = self.verboseToggle.isChecked()
        self.max_search_radius = self.maxSearchRadiusSpinbox.value()
        self.update_method = self.updateMethodCombobox.currentText()
        self.model_path = os.path.normpath(self.modelPathLineEdit.text())
        self.params = {
            'model_path': self.model_path,
            'verbose': self.verbose,
            'volume': self.volume,
            'max_search_radius': self.max_search_radius,
            'update_method': self.update_method,
            'step_size': self.stepSizeSpinbox.value(),
            'optimize': self.optimizeToggle.isChecked(),
            'features': self.features
        }
        if self.channels is not None:
            if self.channelCombobox.currentText() != 'None':
                self.intensityImageChannel = self.channelCombobox.currentText()
        self.close()

    def warnNotValidPath(self):
        url = 'https://github.com/lowe-lab-ucl/segment-classify-track/tree/main/models'
        msg = widgets.myMessageBox(wrapText=False)
        txt = html_utils.paragraph(
            'The model configuration file path<br><br>'
            f'{self.modelPathLineEdit.text()}<br><br> '
            'does <b>not exist.</b><br><br>'
            'You can find some <b>pre-configured models</b> '
            f'<a href="{url}">here</a>.'
        )
        msg.critical(
            self, 'Invalid volume', txt
        )

    def warnNotAcceptedVolume(self):
        msg = widgets.myMessageBox(wrapText=False)
        txt = html_utils.paragraph(
            f'{self.volumeLineEdit.text()} is <b>not a valid volume!</b><br><br>'
            'Valid volume is for example (0, 2048), (0, 2048)<br>'
            'for 2D segmentation or (0, 2048), (0, 2048), (0, 2048)<br>'
            'for 3D segmentation.'
        )
        msg.critical(
            self, 'Invalid volume', txt
        )

    def cancel_cb(self, event):
        self.cancel = True
        self.close()

    def exec_(self):
        self.show(block=True)

    def show(self, block=False):
        super().show()
        self.resize(int(self.width()*1.3), self.height())
        if block:
            self.loop = QEventLoop()
            self.loop.exec_()

    def closeEvent(self, event):
        if hasattr(self, 'loop'):
            self.loop.exit()

class DeltaTrackerParamsWin(QDialog):

    def __init__(self, posData=None, parent=None):
        self.cancel = True
        super().__init__(parent)

        _window_stacking.set_window_flags_on_top(self, Qt.Dialog)
        self.setWindowTitle('Delta tracker parameters')

        paramsLayout = QGridLayout()
        paramsBox = QGroupBox()

        row = 0
        this_path = os.path.dirname(os.path.abspath(__file__))
        default_model_path = this_path

        label = QLabel(html_utils.paragraph('Original Images path'))
        paramsLayout.addWidget(label, row, 0)
        modelPathLineEdit = QLineEdit()
        start_dir = ''
        if os.path.exists(default_model_path):
            start_dir = os.path.dirname(default_model_path)
            modelPathLineEdit.setText(default_model_path)
        self.modelPathLineEdit = modelPathLineEdit
        paramsLayout.addWidget(modelPathLineEdit, row, 1)
        browseButton = widgets.browseFileButton(
            title='Select Original Images',
            ext={'TIFF': ('.tif',)},
            start_dir=start_dir
        )
        if posData is not None:
            modelPathLineEdit.setText(posData.imgPath)
        browseButton.sigPathSelected.connect(self.onPathSelected)
        paramsLayout.addWidget(browseButton, row, 2, alignment=Qt.AlignLeft)

        row += 1
        label = QLabel(html_utils.paragraph('Model Type'))
        paramsLayout.addWidget(label, row, 0)
        updateMethodCombobox = QComboBox()
        updateMethodCombobox.addItems(['2D', 'mothermachine'])
        self.model_type = '2D'
        self.updateMethodCombobox = updateMethodCombobox
        self.updateMethodCombobox.currentTextChanged.connect(self.methodChanged)
        paramsLayout.addWidget(updateMethodCombobox, row, 1)

        row += 1
        label = QLabel(html_utils.paragraph('Single Mother Machine Chamber?'))
        paramsLayout.addWidget(label, row, 0)
        chamberToggle = widgets.Toggle()
        chamberToggle.setChecked(True)
        self.chamberToggle = chamberToggle
        paramsLayout.addWidget(chamberToggle, row, 1, alignment=Qt.AlignCenter)

        row += 1
        label = QLabel(html_utils.paragraph('Verbose'))
        paramsLayout.addWidget(label, row, 0)
        verboseToggle = widgets.Toggle()
        verboseToggle.setChecked(True)
        self.verboseToggle = verboseToggle
        paramsLayout.addWidget(verboseToggle, row, 1, alignment=Qt.AlignCenter)

        row += 1
        label = QLabel(html_utils.paragraph('Legacy Save (.mat)'))
        paramsLayout.addWidget(label, row, 0)
        legacyToggle = widgets.Toggle()
        legacyToggle.setChecked(False)
        self.legacyToggle = legacyToggle
        paramsLayout.addWidget(legacyToggle, row, 1, alignment=Qt.AlignCenter)

        row += 1
        label = QLabel(html_utils.paragraph('Pickle (.pkl)'))
        paramsLayout.addWidget(label, row, 0)
        pickleToggle = widgets.Toggle()
        pickleToggle.setChecked(False)
        self.pickleToggle = pickleToggle
        paramsLayout.addWidget(pickleToggle, row, 1, alignment=Qt.AlignCenter)

        row += 1
        label = QLabel(html_utils.paragraph('Movie (.mp4) *only for 2D images'))
        paramsLayout.addWidget(label, row, 0)
        movieToggle = widgets.Toggle()
        movieToggle.setChecked(False)
        self.movieToggle = movieToggle
        paramsLayout.addWidget(movieToggle, row, 1, alignment=Qt.AlignCenter)

        cancelButton = widgets.cancelPushButton('Cancel')
        okButton = widgets.okPushButton(' Ok ')
        cancelButton.clicked.connect(self.cancel_cb)
        okButton.clicked.connect(self.ok_cb)

        buttonsLayout = QHBoxLayout()
        buttonsLayout.addStretch(1)
        buttonsLayout.addWidget(cancelButton)
        buttonsLayout.addSpacing(20)
        buttonsLayout.addWidget(okButton)

        layout = QVBoxLayout()
        infoText = html_utils.paragraph('<b>Delta Tracker parameters</b>')
        infoLabel = QLabel(infoText)
        layout.addWidget(infoLabel, alignment=Qt.AlignCenter)
        layout.addSpacing(10)
        paramsBox.setLayout(paramsLayout)
        layout.addWidget(paramsBox)

        url = 'https://delta.readthedocs.io/en/latest/'
        moreInfoText = html_utils.paragraph(
            '<i>Find more info on Delta Tracker\'s '
            f'<a href="{url}">home page</a></i>'
        )
        moreInfoLabel = QLabel(moreInfoText)
        moreInfoLabel.setOpenExternalLinks(True)
        layout.addWidget(moreInfoLabel, alignment=Qt.AlignCenter)

        layout.addSpacing(20)
        layout.addLayout(buttonsLayout)
        layout.addStretch(1)
        self.setLayout(layout)
        self.setFont(fonts.font)

    def methodChanged(self, method):
        if method == 'mothermachine':
            self.model_type = 'mothermachine'

    def onPathSelected(self, path):
        self.modelPathLineEdit.setText(path)

    def ok_cb(self, checked=False):
        self.cancel = False

        if not os.path.exists(self.modelPathLineEdit.text()):
            self.warnNotValidPath()
            return

        self.verbose = self.verboseToggle.isChecked()
        self.legacy = self.legacyToggle.isChecked()
        self.pickle = self.pickleToggle.isChecked()
        self.movie = self.movieToggle.isChecked()
        self.chamber = self.chamberToggle.isChecked()
        self.model_path = os.path.normpath(self.modelPathLineEdit.text())
        self.params = {
            'original_images_path': self.model_path,
            'verbose': self.verbose,
            'legacy': self.legacy,
            'pickle': self.pickle,
            'movie': self.movie,
            'model_type': self.model_type,
            'single mothermachine chamber': self.chamber
        }
        self.close()

    def cancel_cb(self, event):
        self.cancel = True
        self.close()

    def exec_(self):
        self.show(block=True)

    def show(self, block=False):
        super().show()
        self.resize(int(self.width()*1.3), self.height())
        if block:
            self.loop = QEventLoop()
            self.loop.exec_()

    def closeEvent(self, event):
        if hasattr(self, 'loop'):
            self.loop.exit()

class QDialogWorkerProgress(QDialog):
    sigClosed = Signal(bool)

    def __init__(
            self, title='Progress', infoTxt='',
            showInnerPbar=False, pbarDesc='',
            parent=None
        ):
        self.workerFinished = False
        self.aborted = False
        self.clickCount = 0
        super().__init__(parent)

        abort_text = 'Option+Command+C' if is_mac else 'Ctrl+Alt+C'
        self.abort_text = abort_text

        self.setWindowTitle(f'{title} ({abort_text} to cancel process)')
        self.setWindowFlags(Qt.Window)

        mainLayout = QVBoxLayout()
        pBarLayout = QGridLayout()

        if infoTxt:
            infoLabel = QLabel(infoTxt)
            mainLayout.addWidget(infoLabel, alignment=Qt.AlignCenter)

        self.progressLabel = QLabel(pbarDesc)

        self.mainPbar = widgets.ProgressBarWithETA(self)
        self.mainPbar.setValue(0)
        pBarLayout.addWidget(self.mainPbar, 0, 0)
        pBarLayout.addWidget(self.mainPbar.ETA_label, 0, 1)

        self.innerPbar = widgets.ProgressBarWithETA(self)
        self.innerPbar.setValue(0)
        pBarLayout.addWidget(self.innerPbar, 1, 0)
        pBarLayout.addWidget(self.innerPbar.ETA_label, 1, 1)
        if showInnerPbar:
            self.innerPbar.show()
        else:
            self.innerPbar.hide()

        self.logConsole = widgets.QLogConsole()

        mainLayout.addWidget(self.progressLabel)
        mainLayout.addLayout(pBarLayout)
        mainLayout.addWidget(self.logConsole)

        self.setLayout(mainLayout)
        # self.setModal(True)

    def keyPressEvent(self, event):
        isCtrlAlt = event.modifiers() == (Qt.ControlModifier | Qt.AltModifier)
        if isCtrlAlt and event.key() == Qt.Key_C:
            doAbort = self.askAbort()
            if doAbort:
                self.aborted = True
                self.workerFinished = True
                self.close()

    def askAbort(self):
        msg = widgets.myMessageBox()
        txt = html_utils.paragraph(f"""
            Aborting with <code>{self.abort_text}</code> to abort is 
            <b>not safe</b>.<br><br>
            The system status cannot be predicted and
            it will <b>require a restart</b>.<br><br>
            Are you sure you want to abort?
        """)
        yesButton, noButton = msg.critical(
            self, 'Are you sure you want to abort?', txt,
            buttonsTexts=('Yes', 'No')
        )
        return msg.clickedButton == yesButton

    def closeEvent(self, event):
        if not self.workerFinished:
            event.ignore()
            return

        self.sigClosed.emit(self.aborted)
    
    def log(self, text):
        self.logConsole.append(text)

    def show(self, app):
        _window_stacking.set_window_flags_on_top(self, Qt.Window)
        QDialog.show(self)
        screen = app.primaryScreen()
        screenWidth = screen.size().width()
        screenHeight = screen.size().height()
        parentGeometry = self.parent().geometry()
        mainWinLeft, mainWinWidth = parentGeometry.left(), parentGeometry.width()
        mainWinTop, mainWinHeight = parentGeometry.top(), parentGeometry.height()
        mainWinCenterX = int(mainWinLeft+mainWinWidth/2)
        mainWinCenterY = int(mainWinTop+mainWinHeight/2)

        width = int(screenWidth/3)
        width = width if self.width() < width else self.width()
        height = int(screenHeight/3)
        left = int(mainWinCenterX - width/2)
        left = left if left >= 0 else 0
        top = int(mainWinCenterY - height/2)

        self.setGeometry(left, top, width, height)

class QDialogCombobox(QDialog):
    def __init__(
            self, title, ComboBoxItems, informativeText,
            CbLabel='Select value:  ', parent=None,
            defaultChannelName=None, iconPixmap=None, centeredCombobox=False
        ):
        self.cancel = True
        self.selectedItemText = ''
        self.selectedItemIdx = None
        super().__init__(parent=parent)
        self.setWindowTitle(title)

        mainLayout = QVBoxLayout()
        infoLayout = QHBoxLayout()
        topLayout = QHBoxLayout()
        bottomLayout = QHBoxLayout()

        self.mainLayout = mainLayout

        if iconPixmap is not None:
            label = QLabel()
            # padding: top, left, bottom, right
            # label.setStyleSheet("padding:5px 0px 12px 0px;")
            label.setPixmap(iconPixmap)
            infoLayout.addWidget(label)

        if informativeText:
            infoLabel = QLabel(informativeText)
            infoLayout.addWidget(infoLabel, alignment=Qt.AlignCenter)

        if CbLabel:
            label = QLabel(CbLabel)
            topLayout.addWidget(label, alignment=Qt.AlignRight)

        if centeredCombobox:
            combobox = widgets.QCenteredComboBox()
        else:
            combobox = QComboBox()
        combobox.addItems(ComboBoxItems)
        if defaultChannelName is not None and defaultChannelName in ComboBoxItems:
            combobox.setCurrentText(defaultChannelName)
        self.ComboBox = combobox
        topLayout.addWidget(combobox)
        topLayout.setContentsMargins(0, 10, 0, 0)

        okButton = widgets.okPushButton('Ok')

        cancelButton = widgets.cancelPushButton('Cancel')

        bottomLayout.addStretch(1)
        bottomLayout.addWidget(cancelButton)
        bottomLayout.addSpacing(20)
        bottomLayout.addWidget(okButton)
        bottomLayout.setContentsMargins(0, 10, 0, 0)

        mainLayout.addLayout(infoLayout)
        mainLayout.addLayout(topLayout)
        mainLayout.addSpacing(20)
        mainLayout.addLayout(bottomLayout)
        self.setLayout(mainLayout)

        # self.setModal(True)

        # Connect events
        okButton.clicked.connect(self.ok_cb)
        cancelButton.clicked.connect(self.close)
        self.loop = None

        _window_stacking.set_window_flags_on_top(self, Qt.Window)
        self.setFont(fonts.font)

    def ok_cb(self, checked=False):
        self.cancel = False
        self.selectedItemText = self.ComboBox.currentText()
        self.selectedItemIdx = self.ComboBox.currentIndex()
        self.close()

    def exec_(self):
        self.show(block=True)

    def show(self, block=False):
        _window_stacking.set_window_flags_on_top(self, Qt.Window)
        QDialog.show(self)
        if block:
            self.loop = QEventLoop()
            self.loop.exec_()

    def closeEvent(self, event):
        if hasattr(self, 'loop'):
            self.loop.exit()

class OrderableListWidgetDialog(QBaseDialog):
    def __init__(
            self, items, title='Select items', infoTxt='', helpText='', 
            parent=None
        ):
        super().__init__(parent)

        self.selectedItemsText = []

        self.cancel = True
        self.setWindowTitle(title)

        mainLayout = QVBoxLayout()
        self.helpText = helpText

        if infoTxt:
            mainLayout.addWidget(QLabel(html_utils.paragraph(infoTxt)))

        self.listWidget = widgets.OrderableList()
        self.listWidget.addItems(items)

        buttonsLayout = widgets.CancelOkButtonsLayout()
        if helpText:
            helpButton = widgets.helpPushButton('Help...')
            buttonsLayout.insertWidget(3, helpButton)
            helpButton.clicked.connect(self.showHelp)

        buttonsLayout.okButton.clicked.connect(self.ok_cb)
        buttonsLayout.cancelButton.clicked.connect(self.close)

        mainLayout.addWidget(self.listWidget)
        mainLayout.addSpacing(10)
        mainLayout.addLayout(buttonsLayout)

        self.setLayout(mainLayout)
    
    def showHelp(self):
        msg = widgets.myMessageBox(showCentered=False, wrapText=False)
        txt = html_utils.paragraph(self.helpText)
        msg.information(self, 'Select tables help', txt)
    
    def ok_cb(self):
        self.cancel = False
        self.selectedItemsText = [None]*len(self.listWidget.selectedItems())
        for itemW in self.listWidget.selectedItems():
            idx = int(itemW._nrWidget.currentText()) - 1
            if idx >= len(self.selectedItemsText):
                idx = len(self.selectedItemsText) - 1
            self.selectedItemsText[idx] = itemW._text
        self.close()


class QDialogAutomaticThresholding(QBaseDialog):
    def __init__(self, parent=None, isSegm3D=True, hide_on_close=False):
        super().__init__(parent)

        self.cancel = True
        
        self.hide_on_close = hide_on_close

        self.setWindowTitle('Automatic thresholding parameters')

        layout = QVBoxLayout()
        formLayout = QGridLayout()
        buttonsLayout = QHBoxLayout()
        row = 0
        self.sigmaGaussSpinbox = QDoubleSpinBox()
        self.sigmaGaussSpinbox.setValue(1)
        self.sigmaGaussSpinbox.setMaximum(2**31)
        self.sigmaGaussSpinbox.setAlignment(Qt.AlignCenter)
        formLayout.addWidget(
            QLabel('Gaussian filter sigma (0 to ignore): '), row, 0,
            alignment=Qt.AlignRight
        )
        formLayout.addWidget(self.sigmaGaussSpinbox, row, 1, 1, 2)

        row += 1
        self.threshMethodCombobox = QComboBox()
        self.threshMethodCombobox.addItems([
            'Isodata', 'Li', 'Mean', 'Minimum', 'Otsu', 'Triangle', 'Yen'
        ])
        formLayout.addWidget(
            QLabel('Thresholding algorithm: '), row, 0,
            alignment=Qt.AlignRight
        )
        formLayout.addWidget(self.threshMethodCombobox, row, 1, 1, 2)

        self.segment3Dcheckbox = None
        self.segmentSliceBySliceCheckbox = None
        if isSegm3D:
            row += 1
            formLayout.addWidget(
                QLabel('Segment 3D volume: '), row, 0, alignment=Qt.AlignRight
            )
            group = QButtonGroup()
            group.setExclusive(True)
            self.segment3Dcheckbox = QRadioButton('Yes')
            self.segmentSliceBySliceCheckbox = QRadioButton(
                'No, segment slice-by-slice'
            )
            group.addButton(self.segment3Dcheckbox)
            group.addButton(self.segmentSliceBySliceCheckbox)
            formLayout.addWidget(self.segment3Dcheckbox, row, 1)
            formLayout.addWidget(self.segmentSliceBySliceCheckbox, row, 2)
            self.segment3Dcheckbox.setChecked(True)

        okButton = widgets.okPushButton('Ok')
        cancelButton = widgets.cancelPushButton('Cancel')
        helpButton = widgets.helpPushButton('Help...')

        buttonsLayout.addStretch(1)
        buttonsLayout.addWidget(cancelButton)
        buttonsLayout.addSpacing(20)
        buttonsLayout.addWidget(helpButton)
        buttonsLayout.addWidget(okButton)

        layout.addLayout(formLayout)
        layout.addSpacing(20)
        layout.addLayout(buttonsLayout)

        okButton.clicked.connect(self.ok_cb)
        helpButton.clicked.connect(self.help_cb)
        cancelButton.clicked.connect(self.close)
        self.okButton = okButton
        self.cancelButton = cancelButton

        self.setLayout(layout)
        self.setFont(fonts.font)

        self.configPars = self.loadLastSelection()
        self._set3DCheckboxEnabled(isSegm3D)

    
    def help_cb(self):
        import webbrowser
        url = 'https://scikit-image.org/docs/stable/auto_examples/applications/plot_thresholding.html'
        webbrowser.open(url)

    def ok_cb(self):
        self.cancel = False
        self.getContent()
        if self.hide_on_close:
            self.hide()
            return
        self.close()
        
    def getContent(self):
        self.gaussSigma = self.sigmaGaussSpinbox.value()
        threshMethod = self.threshMethodCombobox.currentText().lower()
        self.threshMethod = f'threshold_{threshMethod}'
        self.segment_kwargs = {
            'gauss_sigma': self.gaussSigma,
            'threshold_method': self.threshMethod,
            'segment_3D_volume': False
        }
        self.reduceMemoryUsage = False
        if self.segment3Dcheckbox is not None:
            doSegm3D = self.segment3Dcheckbox.isChecked()
            self.segment_kwargs['segment_3D_volume'] = doSegm3D
            
        return self.segment_kwargs

    def _set3DCheckboxEnabled(self, is_input_3d):
        if self.segment3Dcheckbox is None:
            return

        self.segment3Dcheckbox.setEnabled(is_input_3d)
        if not is_input_3d and self.segmentSliceBySliceCheckbox is not None:
            self.segmentSliceBySliceCheckbox.setChecked(True)
    
    def loadLastSelection(self):
        self.ini_path = os.path.join(
            settings_folderpath, 'last_params_segm_models.ini'
        )
        if not os.path.exists(self.ini_path):
            return

        configPars = config.ConfigParser()
        configPars.read(self.ini_path)

        if 'thresholding.segment' not in configPars.sections():
            return

        section = configPars['thresholding.segment']
        self.sigmaGaussSpinbox.setValue(float(section['gauss_sigma']))

        threshold_method = section['threshold_method']
        method = threshold_method[10:].capitalize()
        self.threshMethodCombobox.setCurrentText(method)
        if self.segment3Dcheckbox is None:
            return
        self.segment3Dcheckbox.setChecked(section.getboolean('segment_3D_volume'))

class GenerateMotherBudTotalTableSelectColumnsDialog(QBaseDialog):
    def __init__(self, df: pd.DataFrame, parent=None):
        super().__init__(parent)

        self.setWindowTitle('Select columns to combine into the output table')
        
        self.cancel = True
        
        self.columns = core.natsort_acdc_columns(df.columns)
        self.operations = (
            'Sum mother and bud', 
            'Copy column from mother',
        )
        
        self.mainLayout = QVBoxLayout()
        
        instructionsText = html_utils.paragraph("""
            <b>Select which columns</b> and <b>how</b> you want to combine them 
            into the output table.<br>
        """)
        self.mainLayout.addWidget(QLabel(instructionsText))
        
        settingsLayout = QGridLayout()    
        
        row = 0
        settingsLayout.addWidget(widgets.QHLine(), row, 0, 1, 2)  
        
        row += 1
        settingsLayout.addWidget(
            QLabel('Copy all non-selected columns from mother cell'), row, 0
        )
        self.copyAllColsToggle = widgets.Toggle()
        settingsLayout.addWidget(
            self.copyAllColsToggle, row, 1, alignment=Qt.AlignLeft
        )
        
        row += 1
        settingsLayout.addWidget(widgets.QHLine(), row, 0, 1, 2) 
        
        self.mainLayout.addLayout(settingsLayout)
        
        scrollArea = widgets.ScrollArea()
        scrollArea.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOn)
        scrollWidget = QWidget()
        scrollArea.setWidget(scrollWidget)
        self.centralLayout = QGridLayout()
        scrollWidget.setLayout(self.centralLayout)
        
        self.centralLayout.addWidget(QLabel('Grouping columns'), 0, 0)
        self.centralLayout.addWidget(QLabel('Column'), 0, 1)
        self.centralLayout.addWidget(QLabel('Operation'), 0, 2)
        self.centralLayout.setRowStretch(0, 0)
        
        self.groupingColsListWidget = widgets.listWidget(
            isMultipleSelection=True, 
        )
        self.groupingColsListWidget.addItems(self.columns)
        self.centralLayout.addWidget(self.groupingColsListWidget, 1, 0, 2, 1)
        
        selector = widgets.ComboBox(self)
        selector.addItems(self.columns)
        operationCombobox = widgets.ComboBox(self)
        operationCombobox.addItems(self.operations)
        self.addSelectorButton = widgets.addPushButton()
        
        dummyButton = widgets.delPushButton()
        dummyButton.setRetainSizeWhenHidden(True)
        dummyButton.hide()
        self.centralLayout.addWidget(dummyButton, 1, 4)
        
        self.centralLayout.addWidget(selector, 1, 1)
        self.centralLayout.addWidget(operationCombobox, 1, 2)
        self.centralLayout.addWidget(self.addSelectorButton, 1, 3)
        
        self.centralLayout.setRowStretch(1, 1)
        self.centralLayout.setRowStretch(2, 1)
        
        self.selectors = {1: (selector, operationCombobox)}
        
        buttonsLayout = widgets.CancelOkButtonsLayout()

        saveSelectionButton = widgets.savePushButton(
            'Save current selection'
        )
        buttonsLayout.insertWidget(3, saveSelectionButton)
        
        loadDefaultColsButton = widgets.reloadPushButton(
            'Load default summable columns'
        )
        buttonsLayout.insertWidget(4, loadDefaultColsButton)
        
        loadPreviousSelButton = widgets.OpenFilePushButton(
            'Load previous selection'
        )
        buttonsLayout.insertWidget(5, loadPreviousSelButton)
        
        saveSelectionButton.clicked.connect(self.saveSelection)
        loadDefaultColsButton.clicked.connect(self.loadDefaultCols)
        loadPreviousSelButton.clicked.connect(self.loadPreviousSelection)
        buttonsLayout.okButton.clicked.connect(self.ok_cb)
        buttonsLayout.cancelButton.clicked.connect(self.close)
        
        self.mainLayout.addWidget(scrollArea)
        self.mainLayout.addSpacing(20)
        self.mainLayout.addLayout(buttonsLayout)
        
        self.addSelectorButton.clicked.connect(self.addSelector)
        selector.currentTextChanged.connect(
            self.selectorTextChanged
        )

        self.setLayout(self.mainLayout)
        self.setFont(fonts.font)
    
    def saveSelection(self):
        saved_selections = io.get_saved_moth_bud_tot_selections()
        existing_names = set(saved_selections.keys())
        win = filenameDialog(
            basename='',
            ext='',
            hintText='Insert a <b>name</b> for the current selection:',
            existingNames=existing_names,
            allowEmpty=False,
            defaultEntry='mother_bud_total_columns_selection'
        )
        win.exec_()
        if win.cancel:
            return
        
        name = win.filename
        saved_selections[name] = self.selectedOptions()
        io.save_moth_bud_tot_selected_options(saved_selections)
        
        msg = widgets.myMessageBox(wrapText=False, showCentered=False)
        txt = html_utils.paragraph(f"""
            Current selection saved with name <code>{name}</code>.
        """)
        msg.information(self, 'Selection saved', txt)

    def loadDefaultCols(self):
        from . import single_pos_index_cols
        
        grouping_cols = [
            col for col in single_pos_index_cols if col in self.columns
        ]
        self.groupingColsListWidget.setSelectedItems(grouping_cols)
        
        column_operation_mapper = {
            col: 'Sum mother and bud' 
            for col in cca_functions.default_summable_columns
        }
        column_operation_mapper = {
            col: op for col, op in column_operation_mapper.items()
            if col in self.columns and op in self.operations
        }
        self.addSelectors(
            len(column_operation_mapper), 
            callback_on_finished=partial(
                self.setSelectorValues, column_operation_mapper
            )
        )

    def loadPreviousSelection(self):
        saved_selections = io.get_saved_moth_bud_tot_selections()
        if not saved_selections:
            msg = widgets.myMessageBox(wrapText=False, showCentered=False)
            txt = html_utils.paragraph("""
                There are no saved selections.
            """)
            msg.warning(self, 'No saved selections', txt)
            return
        
        existing_names = natsorted(saved_selections.keys(), key=str.casefold)
        
        selectNameWin = widgets.QDialogListbox(
            'Choose selection to load',
            'Choose selection to load:\n',
            existing_names,
            multiSelection=False,
            parent=self,
            allowEmptySelection=False
        )
        selectNameWin.exec_()
        if selectNameWin.cancel:
            return
        
        self.loadOptions(saved_selections[selectNameWin.selectedItemsText[0]])
    
    def resetSelectors(self, callback_on_finished=None):
        self.callback_on_finished = callback_on_finished
        QTimer.singleShot(1, self._removeLastSelector)
    
    def _removeLastSelector(self):
        if len(self.selectors) == 1:
            if self.callback_on_finished is not None:
                self.callback_on_finished()
            return
        
        lastRow = max(self.selectors.keys())
        lastSelector, _ = self.selectors[lastRow]
        self.removeSelector(sender=lastSelector.delButton)
        QTimer.singleShot(1, self._removeLastSelector)
    
    def addSelectors(self, number, callback_on_finished=None):
        self.callback_on_finished = callback_on_finished
        QTimer.singleShot(1, partial(self._addSelectorRecursive, number))
    
    def _addSelectorRecursive(self, number):
        if len(self.selectors) == number:
            if self.callback_on_finished is not None:
                self.callback_on_finished()
            return

        self.addSelector()
        QTimer.singleShot(1, partial(self._addSelectorRecursive, number))
    
    def loadOptions(self, options: dict):
        if len(self.selectors) > 1:
            self.resetSelectors(
                callback_on_finished=partial(self.loadOptions, options)
            )
            return
        
        self.copyAllColsToggle.setChecked(
            options.get('do_copy_all_nonselected_columns', False)
        )
        self.groupingColsListWidget.setSelectedItems(
            options.get('grouping_columns', [])
        )
        column_operation_mapper = options.get('column_operation_mapper', {})
        column_operation_mapper = {
            col: op for col, op in column_operation_mapper.items()
            if col in self.columns and op in self.operations
        }
        if len(column_operation_mapper) > 1:
            self.addSelectors(
                len(column_operation_mapper), 
                callback_on_finished=partial(
                    self.setSelectorValues, column_operation_mapper
                )
            )
            return
        
        self.setSelectorValues(column_operation_mapper)
    
    def setSelectorValues(self, column_operation_mapper):
        for i, (col, op) in enumerate(column_operation_mapper.items()):
            selector, operationCombobox = self.selectors[i+1]
            selector.setCurrentText(col)
            operationCombobox.setCurrentText(op)                
    
    def resetSelectorsStyles(self):
        for selector, _ in self.selectors.values():
            selector.setStyleSheet('')
    
    def selectorTextChanged(self, text):
        self.resetSelectorsStyles()
        selector = self.sender()
        for other_selector, _ in self.selectors.values():
            if other_selector == selector:
                continue
            
            if selector.currentText() != other_selector.currentText():
                continue
            
            self.setWarningStyleSelector(selector)
            self.setWarningStyleSelector(other_selector)
            
    def addSelector(self):
        row = len(self.selectors) + 1
        
        selector = widgets.ComboBox(self)
        selector.addItems(self.columns)
        selector.setCurrentIndex(len(self.selectors))
        operationCombobox = widgets.ComboBox(self)
        operationCombobox.addItems(self.operations)
        delButton = widgets.delPushButton()
        selector.delButton = delButton
        delButton._row = row
        
        self.selectors[row] = (selector, operationCombobox)
        
        self.centralLayout.addWidget(selector, row, 1)
        self.centralLayout.addWidget(operationCombobox, row, 2)
        self.centralLayout.addWidget(delButton, row, 3)
        
        self.centralLayout.removeWidget(self.addSelectorButton)
        self.centralLayout.addWidget(self.addSelectorButton, row, 4)
        
        delButton.clicked.connect(self.removeSelector)
        
        self.centralLayout.removeWidget(self.groupingColsListWidget)
        rowSpan = self.centralLayout.rowCount()
        self.centralLayout.addWidget(
            self.groupingColsListWidget, 1, 0, rowSpan, 1
        )
        self.centralLayout.setRowStretch(rowSpan, 1)
        
        selector.currentTextChanged.connect(
            self.selectorTextChanged
        )
    
    def removeSelector(self, checked=False, sender=None):
        if sender is None:
            delButton = self.sender()
        else:
            delButton = sender
            
        selector, operationCombobox = self.selectors.pop(delButton._row)
        
        self.centralLayout.removeWidget(selector)
        self.centralLayout.removeWidget(operationCombobox)
        self.centralLayout.removeWidget(delButton)
        
        resorted_selectors = {}
        for i, (row, (sel, op)) in enumerate(self.selectors.items()):
            if i == 0:
                resorted_selectors[i+1] = (sel, op)
                continue
            
            delButton = sel.delButton
            delButton._row = i+1
            self.centralLayout.removeWidget(sel)
            self.centralLayout.removeWidget(op)
            self.centralLayout.removeWidget(delButton)
            self.centralLayout.addWidget(sel, i+1, 1)
            self.centralLayout.addWidget(op, i+1, 2)
            self.centralLayout.addWidget(delButton, i+1, 3)
            
            resorted_selectors[i+1] = (sel, op)
        
        last_row = i+1
        col = 4 if last_row > 1 else 3
        self.centralLayout.removeWidget(self.addSelectorButton)
        self.centralLayout.addWidget(self.addSelectorButton, i+1, col)
        
        self.selectors = resorted_selectors
    
    def sizeHint(self):
        width = super().sizeHint().width()
        height = super().sizeHint().height()
        groupingColsWidth = widgets.get_min_width_for_no_scrollbar(
            self.groupingColsListWidget
        )
        width += groupingColsWidth
        return QSize(width, height)
    
    def checkDuplicatedSelectedColumns(self):
        for selector, _ in self.selectors.values():
            selector.setStyleSheet('background-color: none')
            for other_selector, _ in self.selectors.values():
                if other_selector == selector:
                    continue
                
                if other_selector.currentText() != selector.currentText():
                    continue
                
                self.warnDuplicatedSelectedColumns(selector, other_selector)
                return False
        
        return True
    
    def setWarningStyleSelector(self, selector):
        popup = selector.view()
        palette = popup.palette()
        text_color = palette.color(palette.ColorRole.Text)
        warningStyleSheet = (f"""
            QComboBox {{
                color: black;
                background-color: orange;  /* main area */
            }}
            QComboBox QAbstractItemView {{
                background-color: {text_color.name()};
            }}
        """)
        selector.setStyleSheet(warningStyleSheet)
    
    def warnDuplicatedSelectedColumns(self, selector1, selector2):
        self.setWarningStyleSelector(selector1)
        self.setWarningStyleSelector(selector2)
        
        msg = widgets.myMessageBox(wrapText=False, showCentered=False)
        txt = html_utils.paragraph(f"""
            The following column has been selected more than once 
            (highlighted in orange).<br><br>
            <code>{selector1.currentText()}</code><br><br>
            Please, select each column only once.<br><br>
            Thank you for your patience!
        """)
        msg.warning(self, 'Duplicated selection', txt)
    
    
    def checkGroupingColumnsNotSelected(self):
        if self.groupingColsListWidget.selectedItems():
            return True
        
        return self.warnGroupingColumnsNotSelected()
    
    def warnGroupingColumnsNotSelected(self):
        msg = widgets.myMessageBox(wrapText=False, showCentered=False)
        txt = html_utils.paragraph(f"""
            Are you sure you do not want to select any grouping column?<br><br>
            Grouping columns are those needed to identify each unique 
            Position folder.
        """)
        _, noButton, yesButton = msg.question(
            self, 'No grouping columns selected?', txt,
            buttonsTexts=(
                'Cancel', 
                'No, let me select grouping columns', 
                'Yes, I do not need grouping columns'
            )
        )
        return msg.clickedButton == yesButton
    
    def selectedOptions(self):
        selected_options = {
            'grouping_columns': self.groupingColsListWidget.selectedItemsText(),
            'column_operation_mapper': {
                selector.currentText(): operationCombobox.currentText()
                for selector, operationCombobox in self.selectors.values()
            },
            'do_copy_all_nonselected_columns': self.copyAllColsToggle.isChecked()
        }
        return selected_options
    
    def ok_cb(self):
        proceed = self.checkDuplicatedSelectedColumns()
        if not proceed:
            return
        
        proceed = self.checkGroupingColumnsNotSelected()
        if not proceed:
            return
        
        self.selected_options = self.selectedOptions()
        
        self.cancel = False
        self.close()

class ApplyTrackTableSelectColumnsDialog(QBaseDialog):
    def __init__(self, df, parent=None):
        super().__init__(parent)

        self.setWindowTitle('Select columns containing tracking info')
        
        self.cancel = True
        self.mainLayout = QVBoxLayout()

        options = (
            '"Frame index", "Tracked IDs" and "Segmentation mask IDs"<br>',
            '"Frame index", "Tracked IDs", "X coord. centroid", and "Y coord. centroid"'
        )
        self.instructionsText = html_utils.paragraph(
            f"""
            <b>Select which columns</b> contain the tracking information.<br><br>
            You must choose one of the following combinations:<br> 
            {html_utils.to_list(options)}
            Optionally, you can provide the column name containing the parent ID.<br>
            This will allow you to load lineage information into Cell-ACDC. 
            """
        )
        self.mainLayout.addWidget(QLabel(self.instructionsText))

        formLayout = QFormLayout()

        self.frameIndexCombobox = widgets.QCenteredComboBox()
        self.frameIndexCombobox.addItems(df.columns)
        self.frameIndexCheckbox = QCheckBox('1st frame is index 1')
        frameIndexLayout = QHBoxLayout()
        frameIndexLayout.addWidget(self.frameIndexCombobox)
        frameIndexLayout.addWidget(self.frameIndexCheckbox)
        frameIndexLayout.setStretch(0, 2)
        frameIndexLayout.setStretch(1, 0)
        formLayout.addRow(
            'Frame index: ', frameIndexLayout
        )

        self.trackedIDsCombobox = widgets.QCenteredComboBox()
        self.trackedIDsCombobox.addItems(df.columns)
        formLayout.addRow('Tracked IDs: ', self.trackedIDsCombobox)

        items = df.columns.to_list()
        items.insert(0, 'None')
        self.maskIDsCombobox = widgets.QCenteredComboBox()
        self.maskIDsCombobox.addItems(items)
        formLayout.addRow('Segmentation mask IDs: ', self.maskIDsCombobox)

        self.xCentroidCombobox = widgets.QCenteredComboBox()
        self.xCentroidCombobox.addItems(items)
        formLayout.addRow('X coord. centroid: ', self.xCentroidCombobox)

        self.yCentroidCombobox = widgets.QCenteredComboBox()
        self.yCentroidCombobox.addItems(items)
        formLayout.addRow('Y coord. centroid: ', self.yCentroidCombobox)

        self.parentIDcombobox = widgets.QCenteredComboBox()
        self.parentIDcombobox.addItems(items)
        formLayout.addRow('Parent ID (optional): ', self.parentIDcombobox)

        deleteUntrackedLayout = QHBoxLayout()
        self.deleteUntrackedIDsToggle = widgets.Toggle()
        deleteUntrackedLayout.addStretch(1)
        deleteUntrackedLayout.addWidget(self.deleteUntrackedIDsToggle)
        deleteUntrackedLayout.addStretch(1)
        formLayout.addRow('Delete untracked IDs: ', deleteUntrackedLayout)
        
        buttonsLayout = widgets.CancelOkButtonsLayout()

        buttonsLayout.okButton.clicked.connect(self.ok_cb)
        buttonsLayout.cancelButton.clicked.connect(self.close)

        self.mainLayout.addSpacing(30)
        self.mainLayout.addLayout(formLayout)
        self.mainLayout.addSpacing(20)
        self.mainLayout.addLayout(buttonsLayout)

        self.setLayout(self.mainLayout)
        self.setFont(fonts.font)
    
    def ok_cb(self):
        self.cancel = False
        self.frameIndexCol = self.frameIndexCombobox.currentText()
        self.trackedIDsCol = self.trackedIDsCombobox.currentText()
        self.maskIDsCol = self.maskIDsCombobox.currentText()
        self.xCentroidCol = self.xCentroidCombobox.currentText()
        self.yCentroidCol = self.yCentroidCombobox.currentText()
        self.deleteUntrackedIDs = self.deleteUntrackedIDsToggle.isChecked()
        if self.maskIDsCol == 'None':
            if self.xCentroidCol == 'None' or self.yCentroidCol == 'None':
                self.warnInvalidSelection()
                return
        else:
            self.xCentroidCol = 'None'
            self.yCentroidCol = 'None'
        self.parentIDcol = self.parentIDcombobox.currentText()
        self.isFirstFrameOne = self.frameIndexCheckbox.isChecked()
        self.close()
    
    def warnInvalidSelection(self):
        msg = widgets.myMessageBox(showCentered=False, wrapText=False)
        msg.warning(
            self, 'Invalid selection', html_utils.paragraph(
                f'<b>Invalid selection</b><br> {self.instructionsText}'
            )
        )


class SelectPromptableModelDialog(QBaseDialog):
    def __init__(self, parent=None):
        self.cancel = True
        super().__init__(parent)
        
        self.setWindowTitle('Select model for segmentation')
        
        mainLayout = QVBoxLayout()
        
        label = QLabel(html_utils.paragraph(
            'Select model to use for segmentation: '
        ))
        mainLayout.addWidget(label, alignment=Qt.AlignCenter)
        
        listBox = widgets.listWidget()
        models = myutils.get_list_of_promptable_models()
        listBox.addItems(models)
        listBox.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        listBox.setCurrentRow(0)
        listBox.itemDoubleClicked.connect(self.ok_cb)
        
        self.listBox = listBox
        
        mainLayout.addWidget(listBox)
        
        buttonsLayout = widgets.CancelOkButtonsLayout()

        buttonsLayout.okButton.clicked.connect(self.ok_cb)
        buttonsLayout.cancelButton.clicked.connect(self.close)
        
        mainLayout.addSpacing(20)
        mainLayout.addLayout(buttonsLayout)

        self.setLayout(mainLayout)
    
    def ok_cb(self):
        self.cancel = False
        self.model_name = self.listBox.currentItem().text()
        self.close()

class LoadSavedPromptableModelDialog(QBaseDialog):
    """Select a trained promptable model (e.g., ConvPaint) to load.

    Lists the models saved in the Cell-ACDC settings folder (see
    `promptable_models.saved_models`). "Browse..." selects a model file in
    a custom location to be loaded.

    After `exec_`, `cancel` is False if a model was selected and
    `selectedModel` is the selected `saved_models.SavedModel`. If
    `isNewLink` is True, the model file was selected with "Browse..." and
    it is not in the list yet: the caller adds it as a link (the file is not
    copied) with `saved_models.add_link` once the model loaded successfully.
    """
    # Folder of the last model file selected with "Browse..."
    _lastBrowseFolderpath = ''

    def __init__(self, model_name, ext, start_dir='', parent=None):
        from .promptable_models import saved_models

        self.cancel = True
        self.selectedModel = None
        self.isNewLink = False
        super().__init__(parent)

        self._saved_models = saved_models
        self.model_name = model_name
        self.ext = ext
        self.start_dir = start_dir
        self._models = {}

        self.setWindowTitle(f'Load trained {model_name} model')

        mainLayout = QVBoxLayout()

        label = QLabel(html_utils.paragraph(
            f'Select the trained <b>{model_name} model</b> to load:'
        ))
        mainLayout.addWidget(label)

        self.listBox = widgets.listWidget()
        self.listBox.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        self.listBox.itemDoubleClicked.connect(self.ok_cb)
        self.listBox.currentItemChanged.connect(self.updateSelection)
        mainLayout.addWidget(self.listBox)

        self.pathLabel = QLabel()
        self.pathLabel.setWordWrap(True)
        self.pathLabel.setTextInteractionFlags(Qt.TextSelectableByMouse)
        mainLayout.addWidget(self.pathLabel)

        folderpath = saved_models.get_folderpath(model_name)
        noteLabel = QLabel(html_utils.paragraph(
            'Models saved from Cell-ACDC are stored in the folder '
            f'<code>{html.escape(folderpath)}</code><br><br>'
            'Click on "<b>Browse...</b>" to load a model file saved somewhere '
            f'else (e.g., trained in napari).<br>'
            'The file is <b>not copied</b>: it is added to the list as a '
            'link to its location.',
            font_size='11px'
        ))
        noteLabel.setWordWrap(True)
        noteLabel.setTextInteractionFlags(Qt.TextSelectableByMouse)
        mainLayout.addSpacing(5)
        mainLayout.addWidget(noteLabel)

        buttonsLayout = QHBoxLayout()
        browseButton = widgets.OpenFilePushButton('Browse...')
        self.removeButton = widgets.delPushButton('Remove from list')
        cancelButton = widgets.cancelPushButton('Cancel')
        self.okButton = widgets.okPushButton(' Load ')

        buttonsLayout.addWidget(browseButton)
        buttonsLayout.addWidget(self.removeButton)
        buttonsLayout.addStretch(1)
        buttonsLayout.addWidget(cancelButton)
        buttonsLayout.addSpacing(20)
        buttonsLayout.addWidget(self.okButton)

        browseButton.clicked.connect(self.browse_cb)
        self.removeButton.clicked.connect(self.remove_cb)
        cancelButton.clicked.connect(self.close)
        self.okButton.clicked.connect(self.ok_cb)

        mainLayout.addSpacing(20)
        mainLayout.addLayout(buttonsLayout)

        self.setLayout(mainLayout)
        self.setFont(fonts.font)

        self.populate()

    def populate(self, selectName=None):
        self._models = {
            model.name: model
            for model in self._saved_models.list_saved_models(
                self.model_name, self.ext
            )
        }
        self.listBox.clear()
        if not self._models:
            item = QListWidgetItem(
                'No saved models yet. Click on "Browse..." to load a model '
                'file.'
            )
            item.setFlags(Qt.ItemFlag.NoItemFlags)
            self.listBox.addItem(item)
            self.updateSelection()
            return

        selectRow = 0
        for row, (name, model) in enumerate(self._models.items()):
            text = name
            if model.is_link:
                text = f'{text}  (linked)'
            if not model.exists:
                text = f'{text}  (file not found)'
            item = QListWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, name)
            item.setToolTip(model.filepath)
            if not model.exists:
                item.setForeground(QColor(128, 128, 128))
            self.listBox.addItem(item)
            if selectName is not None and name.casefold() == (
                    selectName.casefold()
                ):
                selectRow = row
        self.listBox.setCurrentRow(selectRow)
        self.updateSelection()

    def currentModel(self):
        item = self.listBox.currentItem()
        if item is None:
            return None
        name = item.data(Qt.ItemDataRole.UserRole)
        return self._models.get(name)

    def updateSelection(self, *args):
        model = self.currentModel()
        self.okButton.setDisabled(model is None)
        self.removeButton.setDisabled(model is None)
        if model is None:
            self.pathLabel.setText('')
            return

        kind = 'Linked file' if model.is_link else 'File'
        self.pathLabel.setText(html_utils.paragraph(
            f'{kind}: <code>{html.escape(model.filepath)}</code>',
            font_size='11px'
        ))

    def browse_cb(self):
        start_dir = (
            LoadSavedPromptableModelDialog._lastBrowseFolderpath
            or self.start_dir
        )
        filepath = QFileDialog.getOpenFileName(
            self, f'Select {self.model_name} model file', start_dir,
            f'{self.model_name} model (*{self.ext});;All Files (*)'
        )[0]
        if not filepath:
            return

        LoadSavedPromptableModelDialog._lastBrowseFolderpath = (
            os.path.dirname(filepath)
        )
        if not filepath.lower().endswith(self.ext.lower()):
            msg = widgets.myMessageBox(wrapText=False)
            txt = html_utils.paragraph(
                f'{self.model_name} models are loaded from '
                f'<code>{self.ext}</code> files, while the selected file '
                f'is<br><br><code>{html.escape(filepath)}</code>'
            )
            msg.critical(self, 'Invalid model file', txt)
            return

        # Already in the list (saved or linked) --> load that entry
        existing = self._saved_models.find_by_filepath(
            self.model_name, filepath, self.ext
        )
        if existing is not None:
            self.populate(selectName=existing.name)
            if self.currentModel() == existing:
                self.ok_cb()
                return

        # The link is added by the caller only if loading the model
        # succeeds (see `isNewLink`), so that files that cannot be loaded
        # are not added to the list
        self.selectedModel = self._saved_models.SavedModel(
            self._saved_models.get_unique_name(
                self.model_name,
                self._saved_models.get_link_name(filepath, self.ext),
                self.ext
            ),
            os.path.abspath(filepath),
            True
        )
        self.isNewLink = True
        self.cancel = False
        self.close()

    def remove_cb(self):
        model = self.currentModel()
        if model is None:
            return

        msg = widgets.myMessageBox(wrapText=False)
        name = html.escape(model.name)
        path = html.escape(model.filepath)
        if model.is_link:
            txt = html_utils.paragraph(
                f'Do you want to remove the model <b>{name}</b> from the '
                'list?<br><br>'
                f'The linked model file<br><br><code>{path}</code><br><br>'
                'will <b>not</b> be deleted.'
            )
            buttonsTexts = ('Cancel', 'Remove from list')
        else:
            txt = html_utils.paragraph(
                f'Do you want to <b>delete</b> the saved model '
                f'<b>{name}</b>?<br><br>'
                f'The model file<br><br><code>{path}</code><br><br>'
                '(and the other files of this model in the same folder) '
                'will be <b>permanently deleted</b>.'
            )
            buttonsTexts = ('Cancel', 'Delete model')
        _, removeButton = msg.warning(
            self, 'Remove saved model?', txt, buttonsTexts=buttonsTexts
        )
        if msg.clickedButton != removeButton:
            return

        try:
            self._saved_models.remove_saved_model(self.model_name, model.name)
        except Exception as err:
            msg = widgets.myMessageBox(wrapText=False)
            txt = html_utils.paragraph(
                f'The model <b>{name}</b> could not be removed.<br><br>'
                f'Error: <code>{html.escape(str(err))}</code>'
            )
            msg.critical(self, 'Error removing model', txt)
        self.populate()

    def ok_cb(self, *args):
        model = self.currentModel()
        if model is None:
            return

        if not model.exists:
            msg = widgets.myMessageBox(wrapText=False)
            txt = html_utils.paragraph(
                f'The file of the model <b>{html.escape(model.name)}</b> '
                'does not exist anymore:<br><br>'
                f'<code>{html.escape(model.filepath)}</code><br><br>'
                'If the file was moved, remove the model from the list and '
                'add it again with "Browse...".'
            )
            msg.critical(self, 'Model file not found', txt)
            return

        self.selectedModel = model
        self.cancel = False
        self.close()

class QDialogSelectModel(QDialog):
    sigCancelClicked = Signal()
    sigOkClicked = Signal(str)
    def __init__(
            self, parent=None, addSkipSegmButton=False, customFirst='',
            allowMultiSelection=False, lastSelection=None,
            addSelectLastSelectionButton=False,
            addSelectLastRecipeButton=False,
            addSelectSavedRecipeButton=False,
            add_save_func=False,
            recipes_path='',
            recipe_prefix='',
            recipe_ext_label=None,
            recipe_ext=None,
            custom_title=None,
            info_label='',
            hide_on_closing=False
        ):
        self.cancel = True
        self.hide_on_closing = hide_on_closing
        self.loadLastRecipe = False
        self.loadSavedRecipe = False
        self.selectedRecipeFilepath = None
        self.selectionSaveName = ''
        self.selectionSaveNameFormatted = ''
        super().__init__(parent)
        self.setWindowTitle('Select model')
        self.info_label = info_label
        self.recipes_path = recipes_path
        self.recipe_prefix = recipe_prefix
        self.recipe_ext_label = recipe_ext_label
        self.recipe_ext = recipe_ext

        self.allowMultiSelection = allowMultiSelection
        self.lastSelection = []
        for m in (lastSelection or []):
            if not isinstance(m, str):
                continue
            if m == 'thresholding':
                m = 'Automatic thresholding'
            self.lastSelection.append(m)

        mainLayout = QVBoxLayout()
        self.mainLayout = mainLayout

        title = custom_title or 'Select model to use for segmentation: '

        titleContainer = QWidget(self)
        titleLayout = QGridLayout(titleContainer)
        titleLayout.setContentsMargins(0, 0, 0, 0)
        titleLayout.setSpacing(0)
        label = QLabel(html_utils.paragraph(
            title
        ))
        label.setStyleSheet("padding:0px 0px 3px 0px;")
        titleLayout.addWidget(label, 0, 0, Qt.AlignCenter)
        if info_label:
            moreInfoButton = widgets.infoPushButton()
            moreInfoButton.clicked.connect(self.showInfoLabel)
            moreInfoButton.setSizePolicy(
                QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed
            )
            titleLayout.addWidget(moreInfoButton, 0, 0, Qt.AlignTop | Qt.AlignRight)
        mainLayout.addWidget(titleContainer)

        self.modelSelector = widgets.ModelSelectionWidget(
            parent=self,
            customFirst=customFirst,
            allowMultiSelection=allowMultiSelection,
        )
        # Convenience aliases kept for backward compatibility
        self.listBox = self.modelSelector.listBox
        mainLayout.addWidget(self.modelSelector)

        self.add_save_func = add_save_func
        if add_save_func:
            saveLayout = QGridLayout()

            saveNameLabel = QLabel('Save recipe as (optional):')
            self.saveSelectionNameLineEdit = widgets.alphaNumericLineEdit(
                onlyWarn=True, formatter=self.formattedSaveSelectionName,
                ignore_file_ext=f".{recipe_ext}"
            )
            self.saveSelectionNameLineEdit.setAlignment(Qt.AlignCenter)
            self.saveSelectionNameLineEdit.textChanged.connect(
                self.updateSaveSelectionPreview
            )
            self.saveSelectionNameLineEdit.sigInvalidCharactersEntered.connect(
                self.warnInvalidSaveNameChars
            )

            self.saveSelectionPreviewLabel = QLabel('')
            self.saveSelectionPreviewLabel.setTextFormat(Qt.RichText)
            self.saveSelectionPreviewLabel.setStyleSheet('font-size: 11px;')

            saveLayout.addWidget(saveNameLabel, 0, 0)
            saveLayout.addWidget(self.saveSelectionNameLineEdit, 0, 1)
            saveLayout.addWidget(self.saveSelectionPreviewLabel, 1, 0, 1, 2)
            saveLayout.setColumnStretch(1, 1)

            mainLayout.addSpacing(6)
            mainLayout.addLayout(saveLayout)
            self.updateSaveSelectionPreview('')

        if not allowMultiSelection:
            self.listBox.itemDoubleClicked.connect(self.ok_cb)

        bottomLayout = QHBoxLayout()
        cancelButton = widgets.cancelPushButton('Cancel')
        okButton = widgets.okPushButton(' Ok ')
        okButton.setShortcut(Qt.Key_Enter)

        bottomLayout.addStretch(1)
        bottomLayout.addWidget(cancelButton)
        bottomLayout.addSpacing(20)
        if addSkipSegmButton:
            skipSegmButton = widgets.SkipPushButton('Skip segmentation')
            bottomLayout.addWidget(skipSegmButton)
            skipSegmButton.clicked.connect(self.skipSegm)
        if addSelectLastSelectionButton:
            selectLastSelButton = widgets.reloadPushButton('Load last selection...')
            selectLastSelButton.clicked.connect(self.selectLastSelection)
            selectLastSelButton.setEnabled(bool(self.lastSelection))
            bottomLayout.addWidget(selectLastSelButton)
        if addSelectLastRecipeButton:
            selectLastRecipeButton = widgets.reloadPushButton('Load last recipe...')
            selectLastRecipeButton.clicked.connect(self.selectLastRecipe)
            selectLastRecipeButton.setEnabled(bool(self.lastSelection))
            bottomLayout.addWidget(selectLastRecipeButton)
        if addSelectSavedRecipeButton:
            selectSavedRecipeButton = widgets.OpenFilePushButton(
                'Choose from saved recipes...'
            )
            selectSavedRecipeButton.clicked.connect(self.selectSavedRecipe)
            bottomLayout.addWidget(selectSavedRecipeButton)
        if allowMultiSelection:
            addCustomModelButton = widgets.addPushButton('Add custom model...')
            addCustomModelButton.clicked.connect(self.addCustomModel)
            bottomLayout.addWidget(addCustomModelButton)
        bottomLayout.addWidget(okButton)
        bottomLayout.setContentsMargins(0, 10, 0, 0)

        mainLayout.addLayout(bottomLayout)
        self.setLayout(mainLayout)

        okButton.clicked.connect(self.ok_cb)
        cancelButton.clicked.connect(self.cancel_cb)


    @property
    def selectionSequence(self):
        return self.modelSelector.selectionSequence

    @property
    def modelItemsMap(self):
        return self.modelSelector.modelItemsMap

    def skipSegm(self):
        self.cancel = False
        self.selectedModel = 'skip_segmentation'
        self.close()

    def selectLastSelection(self):
        if not self.lastSelection:
            return
        self.modelSelector.setSelectionFromList(self.lastSelection)

    def selectLastRecipe(self):
        if not self.lastSelection:
            return
        self.selectLastSelection()
        self.cancel = False
        self.loadLastRecipe = True
        self.selectedModel = self.lastSelection.copy()
        self.close()

    def recipeIniFileSelected(
            self, ini_filepath, selectRecipeWin=None, sender=None
        ):
        selectRecipeWin.clickedButton = sender
        selectRecipeWin.selectedIniFilepath = ini_filepath
        selectRecipeWin.cancel = False
        selectRecipeWin.close()

    def selectRecipeFilepath(self, recipes_path, recipe_prefix, ext_label, ext):
        availableRecipes = []
        displayNameToFilenameMapper = {}
        ext = ext.lstrip('.')
        if os.path.exists(recipes_path):
            for file in myutils.listdir(recipes_path):
                if not file.startswith(recipe_prefix):
                    continue

                if not file.lower().endswith(f'.{ext.lower()}'):
                    continue

                parts = file.split(f'{recipe_prefix}_', 1)
                if len(parts) != 2:
                    continue

                endname = parts[1]
                filepath = os.path.join(recipes_path, file)
                modified_on = datetime.datetime.fromtimestamp(
                    os.path.getmtime(filepath)
                ).strftime(r'%Y/%m/%d %H:%M')
                availableRecipes.append((endname, modified_on))
                displayNameToFilenameMapper[endname] = file

        if not availableRecipes:
            import qtpy.compat
            filepath = qtpy.compat.getopenfilename(
                parent=self,
                caption=f'Select {ext_label} file to load recipe',
                filters=f'{ext_label} (*.{ext});;All Files (*)'
            )[0]
            return filepath or None

        browseButton = widgets.browseFileButton(
            f'Select {ext_label} file...',
            title=f'Select {ext_label} file to load recipe',
            openFolder=False,
            start_dir=myutils.getMostRecentPath(),
            ext={ext_label: f'.{ext}'}
        )
        selectRecipeWin = QTreeDialog(
            availableRecipes,
            headerLabels=['Name', 'Date Modified'],
            title='Select recipe',
            infoText='Select recipe to load:<br>',
            parent=self,
            path_to_browse=recipes_path,
            additional_buttons=(browseButton,)
        )
        browseButton.sigPathSelected.connect(
            partial(
                self.recipeIniFileSelected,
                selectRecipeWin=selectRecipeWin,
                sender=browseButton
            )
        )
        selectRecipeWin.exec_()
        if selectRecipeWin.cancel:
            return None

        if selectRecipeWin.clickedButton == browseButton:
            return selectRecipeWin.selectedIniFilepath

        selected_endname = selectRecipeWin.selectedText
        filename = displayNameToFilenameMapper.get(selected_endname)
        if filename is None:
            return None

        return os.path.join(recipes_path, filename)

    def selectSavedRecipe(self):
        if not self.recipes_path:
            return

        filepath = self.selectRecipeFilepath(
            self.recipes_path,
            self.recipe_prefix,
            self.recipe_ext_label,
            self.recipe_ext,
        )
        if filepath is None:
            return

        self.cancel = False
        self.loadSavedRecipe = True
        self.selectedRecipeFilepath = filepath
        self.close()

    def _runAddCustomModelWorkflow(self):
        modelFilePath = addCustomModelMessages(self)
        if modelFilePath is None:
            return None

        myutils.store_custom_model_path(modelFilePath)
        modelName = os.path.basename(os.path.dirname(modelFilePath))
        self.modelSelector.registerCustomModel(modelName)
        return modelName

    def addCustomModel(self):
        modelName = self._runAddCustomModelWorkflow()
        if modelName is None:
            return

        if self.allowMultiSelection:
            self.modelSelector.addModelSelection(modelName)
        else:
            item = QListWidgetItem(modelName)
            self.listBox.addItem(item)
            self.listBox.setCurrentItem(item)

    def showInfoLabel(self):
        if not self.info_label:
            return
        msg = widgets.myMessageBox(showCentered=False, wrapText=False)
        txt = html_utils.paragraph(self.info_label)
        msg.information(self, 'More info', txt)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key_Escape:
            event.ignore()
            return
        super().keyPressEvent(event)

    def askSelectedModelsOrder(self, selected_models):
        dialog = QDialog(self)
        dialog.setWindowTitle('Order selected models')
        _window_stacking.set_window_flags_on_top(dialog, Qt.Window)

        layout = QVBoxLayout(dialog)
        infoTxt = html_utils.paragraph(
            'Drag and drop to change the order of the selected models.<br>'
            'The top model will run first.'
        )
        layout.addWidget(QLabel(infoTxt))

        modelOrderView = widgets.ReorderableListView(
            selected_models, parent=dialog, isSingleSelection=True
        )
        layout.addWidget(modelOrderView)

        buttonsLayout = QHBoxLayout()
        cancelButton = widgets.cancelPushButton('Cancel')
        okButton = widgets.okPushButton('Ok')
        buttonsLayout.addStretch(1)
        buttonsLayout.addWidget(cancelButton)
        buttonsLayout.addSpacing(20)
        buttonsLayout.addWidget(okButton)
        layout.addLayout(buttonsLayout)

        cancelButton.clicked.connect(dialog.reject)
        okButton.clicked.connect(dialog.accept)

        if dialog.exec_() != QDialog.Accepted:
            return None

        return modelOrderView.items()

    def saveSelectionName(self):
        if not self.add_save_func:
            return ''

        return self.saveSelectionNameLineEdit.text().strip()

    def formattedSaveSelectionName(self, raw_name=None):
        if raw_name is None:
            raw_name = self.saveSelectionName()
        if not raw_name:
            return ''

        formatted = FilenameEntryFormatter.format_entry_text(raw_name)
        formatted = self.recipe_prefix + "_" + formatted + f".{self.recipe_ext}"
        return formatted

    def warnInvalidSaveNameChars(self, characters: set[str]):
        if not self.add_save_func:
            return

        warning_text = FilenameEntryFormatter.invalid_chars_warning_text(
            characters
        )
        self.saveSelectionPreviewLabel.setText(warning_text)
        self.saveSelectionPreviewLabel.setStyleSheet('font-size: 11px; color: red;')
        self.saveSelectionNameLineEdit.setStyleSheet('border: 2px solid red;')
        
    def warnIfInvalidSaveName(self):
        if not self.add_save_func:
            return
        
        if not self.formattedSaveSelectionName():
            self.saveSelectionPreviewLabel.setStyleSheet('font-size: 11px;')
            self.saveSelectionNameLineEdit.setStyleSheet('')
            return
        
        path = os.path.join(self.recipes_path, self.formattedSaveSelectionName())
        if not os.path.exists(path):
            self.saveSelectionPreviewLabel.setStyleSheet('font-size: 11px;')
            self.saveSelectionNameLineEdit.setStyleSheet('')
            return
        
        warning_text = html_utils.paragraph(
            '<span style="color: yellow;">Save name already exists!</span>'
        )
        self.saveSelectionPreviewLabel.setText(warning_text)
        self.saveSelectionPreviewLabel.setStyleSheet('font-size: 11px; color: yellow;')
        self.saveSelectionNameLineEdit.setStyleSheet('border: 2px solid yellow;')

    def updateSaveSelectionPreview(self, text):
        if not self.add_save_func:
            return

        if self.saveSelectionNameLineEdit.invalidCharacters():
            self.saveSelectionNameLineEdit.setStyleSheet('border: 2px solid red;')
            return

        self.saveSelectionNameLineEdit.setStyleSheet('')
        self.saveSelectionPreviewLabel.setStyleSheet('font-size: 11px;')

        formatted = self.formattedSaveSelectionName()
        if not text.strip():
            preview_text = html_utils.paragraph(
                '<i>Leave empty to skip saving this selection.</i>'
            )
        elif not FilenameEntryFormatter.is_valid_name(formatted):
            preview_text = html_utils.paragraph(
                '<span style="color: red;">Invalid save name.</span>'
            )
            self.saveSelectionNameLineEdit.setStyleSheet('border: 2px solid red;')
        else:
            preview_text = html_utils.paragraph(
                f'Formatted save name preview: <code>{formatted}</code>'
            )

        self.saveSelectionPreviewLabel.setText(preview_text)
        
        self.warnIfInvalidSaveName()

    def checkSaveSelectionName(self):
        if not self.add_save_func:
            self.selectionSaveName = ''
            self.selectionSaveNameFormatted = ''
            return True

        if self.saveSelectionNameLineEdit.invalidCharacters():
            return False

        save_name = self.saveSelectionName()
        if not save_name:
            self.selectionSaveName = ''
            self.selectionSaveNameFormatted = ''
            return True

        formatted = self.formattedSaveSelectionName()
        if not FilenameEntryFormatter.is_valid_name(formatted):
            self.saveSelectionNameLineEdit.setStyleSheet('border: 2px solid red;')
            return False

        self.selectionSaveName = save_name
        self.selectionSaveNameFormatted = formatted
        return True

    def ok_cb(self, event=None):
        self.clickedButton = self.sender()

        valid_save_name = self.checkSaveSelectionName()
        if not valid_save_name:
            return

        if self.allowMultiSelection:
            if not self.selectionSequence:
                return

            selected_models = list(self.selectionSequence)
            if len(selected_models) > 1:
                ordered_models = self.askSelectedModelsOrder(selected_models)
                if ordered_models is None:
                    return
                selected_models = ordered_models

            self.selectedModel = selected_models
            self.cancel = False
            self.close()
            return

        selected_items = self.listBox.selectedItems()
        if not selected_items:
            return

        selected_models = [item.text() for item in selected_items]
        if len(selected_models) > 1:
            ordered_models = self.askSelectedModelsOrder(selected_models)
            if ordered_models is None:
                return
            self.selectedModel = ordered_models
            self.cancel = False
            self.close()
            return

        item = selected_items[0]
        model = item.text()
        if model == 'Add custom model...':
            modelName = self._runAddCustomModelWorkflow()
            if modelName is None:
                return
            item = QListWidgetItem(modelName)
            self.listBox.addItem(item)
            self.listBox.setCurrentItem(item)
        elif model == 'Automatic thresholding':
            self.selectedModel = model
            self.cancel = False
            self.sigOkClicked.emit(self.selectedModel)
            self.close()
        else:
            self.selectedModel = model
            self.cancel = False
            self.sigOkClicked.emit(self.selectedModel)
            self.close()

    def cancel_cb(self, event=None):
        self.cancel = True
        self.selectedModel = None
        self.sigCancelClicked.emit()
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
        if self.hide_on_closing:
            event.ignore()
            self.hide()
            if hasattr(self, 'loop'):
                self.loop.exit()
            return

        if hasattr(self, 'loop'):
            self.loop.exit()

class ViewTextDialog(QBaseDialog):
    def __init__(self, text, parent=None):
        super().__init__(parent)

        mainLayout = QVBoxLayout()

        textViewWidget = QTextEdit()
        textViewWidget.setReadOnly(True)

        textViewWidget.setText(text)

        buttonsLayout = QHBoxLayout()
        okButton = widgets.okPushButton('Ok')

        okButton.clicked.connect(self.close)
        buttonsLayout.addStretch(1)
        buttonsLayout.addWidget(okButton)

        mainLayout.addWidget(textViewWidget)
        mainLayout.addSpacing(20)
        mainLayout.addLayout(buttonsLayout)

        self.setLayout(mainLayout)
        self.setFont(fonts.font)

class startStopFramesDialog(QBaseDialog):
    def __init__(
            self, SizeT, currentFrameNum=0, parent=None,
            windowTitle='Select frame range to segment'
        ):
        super().__init__(parent=parent)

        self.setWindowTitle(windowTitle)

        self.cancel = True

        layout = QVBoxLayout()
        buttonsLayout = QHBoxLayout()

        self.selectFramesGroupbox = widgets.selectStartStopFrames(
            SizeT, currentFrameNum=currentFrameNum, parent=parent
        )

        okButton = widgets.okPushButton('Ok')
        cancelButton = widgets.cancelPushButton('Cancel')

        buttonsLayout.addStretch(1)
        buttonsLayout.addWidget(cancelButton)
        buttonsLayout.addSpacing(20)
        buttonsLayout.addWidget(okButton)

        layout.addWidget(self.selectFramesGroupbox)
        layout.addLayout(buttonsLayout)
        self.setLayout(layout)

        okButton.clicked.connect(self.ok_cb)
        cancelButton.clicked.connect(self.close)

        self.setFont(fonts.font)

    def ok_cb(self):
        if self.selectFramesGroupbox.warningLabel.text():
            return
        else:
            self.startFrame = self.selectFramesGroupbox.startFrame_SB.value()
            self.stopFrame = self.selectFramesGroupbox.stopFrame_SB.value()
            self.cancel = False
            self.close()
    
    def show(self, block=False):
        super().show(block=False)

        self.resize(int(self.width()*1.5), self.height())

        if block:
            super().show(block=True)

class QDialogAppendTextFilename(QDialog):
    def __init__(self, filename, ext, parent=None, font=None):
        super().__init__(parent)
        self.cancel = True
        filenameNOext, _ = os.path.splitext(filename)
        self.filenameNOext = filenameNOext
        if ext.find('.') == -1:
            ext = f'.{ext}'
        self.ext = ext

        self.setWindowTitle('Append text to file name')

        mainLayout = QVBoxLayout()
        formLayout = QFormLayout()
        buttonsLayout = QHBoxLayout()

        if font is not None:
            self.setFont(font)

        self.LE = QLineEdit()
        self.LE.setAlignment(Qt.AlignCenter)
        formLayout.addRow('Appended text', self.LE)
        self.LE.textChanged.connect(self.updateFinalFilename)

        self.finalName_label = QLabel(
            f'Final file name: "{filenameNOext}_{ext}"'
        )
        # padding: top, left, bottom, right
        self.finalName_label.setStyleSheet(
            'font-size:13px; padding:5px 0px 0px 0px;'
        )

        okButton = widgets.okPushButton('Ok')
        okButton.setShortcut(Qt.Key_Enter)

        cancelButton = widgets.cancelPushButton('Cancel')

        buttonsLayout.addStretch(1)
        buttonsLayout.addWidget(cancelButton)
        buttonsLayout.addSpacing(20)
        buttonsLayout.addWidget(okButton)

        buttonsLayout.setContentsMargins(0, 10, 0, 0)

        mainLayout.addLayout(formLayout)
        mainLayout.addWidget(self.finalName_label, alignment=Qt.AlignCenter)
        mainLayout.addLayout(buttonsLayout)

        okButton.clicked.connect(self.ok_cb)
        cancelButton.clicked.connect(self.close)

        self.formLayout = formLayout

        self.setLayout(mainLayout)
        # self.setModal(True)

    def updateFinalFilename(self, text):
        finalFilename = f'{self.filenameNOext}_{text}{self.ext}'
        self.finalName_label.setText(f'Final file name: "{finalFilename}"')

    def ok_cb(self, event):
        if not self.LE.text():
            err_msg = (
                'Appended name cannot be empty!'
            )
            msg = QMessageBox()
            msg.critical(
               self, 'Empty name', err_msg, msg.Ok
            )
            return
        self.cancel = False
        self.close()

    def exec_(self):
        self.show(block=True)

    def show(self, block=False):
        _window_stacking.set_window_flags_on_top(self, Qt.Window)
        super().show()
        if block:
            self.loop = QEventLoop()
            self.loop.exec_()

    def closeEvent(self, event):
        if hasattr(self, 'loop'):
            self.loop.exit()

class QDialogEntriesWidget(QDialog):
    def __init__(self, entriesLabels, defaultTxts, winTitle='Input',
                 parent=None, font=None):
        self.cancel = True
        self.entriesTxt = []
        self.entriesLabels = entriesLabels
        self.QLEs = []
        super().__init__(parent)
        self.setWindowTitle(winTitle)

        mainLayout = QVBoxLayout()
        formLayout = QFormLayout()
        buttonsLayout = QHBoxLayout()

        if font is not None:
            self.setFont(font)

        for label, txt in zip(entriesLabels, defaultTxts):
            LE = QLineEdit()
            LE.setAlignment(Qt.AlignCenter)
            LE.setText(txt)
            formLayout.addRow(label, LE)
            self.QLEs.append(LE)

        okButton = widgets.okPushButton('Ok')
        okButton.setShortcut(Qt.Key_Enter)

        cancelButton = widgets.cancelPushButton('Cancel')

        buttonsLayout.addStretch(1)
        buttonsLayout.addWidget(cancelButton)
        buttonsLayout.addSpacing(20)
        buttonsLayout.addWidget(okButton)

        buttonsLayout.setContentsMargins(0, 10, 0, 0)

        mainLayout.addLayout(formLayout)
        mainLayout.addLayout(buttonsLayout)

        okButton.clicked.connect(self.ok_cb)
        cancelButton.clicked.connect(self.close)

        self.formLayout = formLayout

        self.setLayout(mainLayout)
        # self.setModal(True)

    def ok_cb(self, event):
        self.cancel = False
        self.entriesTxt = [self.formLayout.itemAt(i, 1).widget().text()
                           for i in range(len(self.entriesLabels))]
        self.close()

    def exec_(self):
        self.show(block=True)

    def show(self, block=False):
        _window_stacking.set_window_flags_on_top(self, Qt.Window)
        super().show()
        if block:
            self.loop = QEventLoop()
            self.loop.exec_()

    def closeEvent(self, event):
        if hasattr(self, 'loop'):
            self.loop.exit()

class QDialogMetadata(QDialog):
    def __init__(
            self, SizeT, SizeZ, TimeIncrement,
            PhysicalSizeZ, PhysicalSizeY, PhysicalSizeX,
            ask_SizeT, ask_TimeIncrement, ask_PhysicalSizes,
            parent=None, font=None, imgDataShape=None, posData=None,
            singlePos=False, askSegm3D=True, additionalValues=None,
            forceEnableAskSegm3D=False, SizeT_metadata=None, 
            SizeZ_metadata=None, basename=''
        ):
        self.cancel = True
        self.ask_TimeIncrement = ask_TimeIncrement
        self.ask_PhysicalSizes = ask_PhysicalSizes
        self.askSegm3D = askSegm3D
        self.imgDataShape = imgDataShape
        self.posData = posData
        self._additionalValues = additionalValues
        self.SizeT_metadata = SizeT_metadata
        self.SizeZ_metadata = SizeZ_metadata
        super().__init__(parent)
        self.setWindowTitle('Image properties')

        mainLayout = QVBoxLayout()
        gridLayout = QGridLayout()
        # formLayout = QFormLayout()
        buttonsLayout = QGridLayout()

        if imgDataShape is not None:
            label = QLabel(
                html_utils.paragraph(
                    f'<i>Image data shape</i> = <b>{imgDataShape}</b><br>'
                )
            )
            mainLayout.addWidget(label, alignment=Qt.AlignCenter)

        row = 0
        self.basenameLineEdit = None
        if basename:
            gridLayout.addWidget(
                QLabel('Basename (read-only)'), row, 0, alignment=Qt.AlignRight
            )
            self.basenameLineEdit = QLineEdit()
            self.basenameLineEdit.setReadOnly(True)
            self.basenameLineEdit.setText(basename)
            minWidth = (
                self.basenameLineEdit.fontMetrics()
                .boundingRect(basename).width() + 10
            )
            self.basenameLineEdit.setMinimumWidth(minWidth)
            self.basenameLineEdit.setAlignment(Qt.AlignCenter)
            gridLayout.addWidget(self.basenameLineEdit, row, 1)
            row += 1
        
        gridLayout.addWidget(
            QLabel('Number of frames (SizeT)'), row, 0, alignment=Qt.AlignRight
        )
        self.SizeT_SpinBox = QSpinBox()
        self.SizeT_SpinBox.setMinimum(1)
        self.SizeT_SpinBox.setMaximum(2147483647)
        SizeTinfoButton = widgets.infoPushButton()
        self.allowEditSizeTcheckbox = QCheckBox('Let me edit it')
        if ask_SizeT:
            self.SizeT_SpinBox.setValue(SizeT)
            SizeTinfoButton.hide()
            self.allowEditSizeTcheckbox.hide()
        else:
            self.SizeT_SpinBox.setValue(1)
            self.SizeT_SpinBox.setDisabled(True)
            SizeTinfoButton.show()
            SizeTinfoButton.clicked.connect(self.showWhySizeTisGrayed)
            self.allowEditSizeTcheckbox.show()
            self.allowEditSizeTcheckbox.toggled.connect(self.allowEditSizeT)
        self.SizeT_SpinBox.setAlignment(Qt.AlignCenter)
        self.SizeT_SpinBox.valueChanged.connect(self.TimeIncrementShowHide)
        gridLayout.addWidget(self.SizeT_SpinBox, row, 1)
        gridLayout.addWidget(SizeTinfoButton, row, 2)
        gridLayout.setColumnStretch(2,0)
        gridLayout.addWidget(self.allowEditSizeTcheckbox, row, 3)
        gridLayout.setColumnStretch(3,0)

        row += 1
        gridLayout.addWidget(
            QLabel('Number of z-slices (SizeZ)'), row, 0, alignment=Qt.AlignRight
        )
        self.SizeZ_SpinBox = QSpinBox()
        self.SizeZ_SpinBox.setMinimum(1)
        self.SizeZ_SpinBox.setMaximum(2147483647)
        self.SizeZ_SpinBox.setValue(SizeZ)
        self.SizeZ_SpinBox.setAlignment(Qt.AlignCenter)
        self.SizeZ_SpinBox.valueChanged.connect(self.SizeZvalueChanged)
        gridLayout.addWidget(self.SizeZ_SpinBox, row, 1)

        row += 1
        self.TimeIncrementLabel = QLabel('Time interval (s)')
        gridLayout.addWidget(
            self.TimeIncrementLabel, row, 0, alignment=Qt.AlignRight
        )
        self.TimeIncrementSpinBox = widgets.FloatLineEdit()
        self.TimeIncrementSpinBox.setValue(TimeIncrement)
        gridLayout.addWidget(self.TimeIncrementSpinBox, row, 1)

        if SizeT == 1 or not ask_TimeIncrement:
            self.TimeIncrementSpinBox.hide()
            self.TimeIncrementLabel.hide()

        row += 1
        self.PhysicalSizeZLabel = QLabel('Physical Size Z (um/pixel)')
        gridLayout.addWidget(
            self.PhysicalSizeZLabel, row, 0, alignment=Qt.AlignRight
        )
        self.PhysicalSizeZSpinBox = widgets.FloatLineEdit()
        self.PhysicalSizeZSpinBox.setValue(PhysicalSizeZ)
        gridLayout.addWidget(self.PhysicalSizeZSpinBox, row, 1)

        if SizeZ==1 or not ask_PhysicalSizes:
            self.PhysicalSizeZSpinBox.hide()
            self.PhysicalSizeZLabel.hide()

        row += 1
        self.PhysicalSizeYLabel = QLabel('Physical Size Y (um/pixel)')
        gridLayout.addWidget(
            self.PhysicalSizeYLabel, row, 0, alignment=Qt.AlignRight
        )
        self.PhysicalSizeYSpinBox = widgets.FloatLineEdit()
        self.PhysicalSizeYSpinBox.setValue(PhysicalSizeY)
        gridLayout.addWidget(self.PhysicalSizeYSpinBox, row, 1)

        if not ask_PhysicalSizes:
            self.PhysicalSizeYSpinBox.hide()
            self.PhysicalSizeYLabel.hide()

        row += 1
        self.PhysicalSizeXLabel = QLabel('Physical Size X (um/pixel)')
        gridLayout.addWidget(
            self.PhysicalSizeXLabel, row, 0, alignment=Qt.AlignRight
        )
        self.PhysicalSizeXSpinBox = widgets.FloatLineEdit()
        self.PhysicalSizeXSpinBox.setValue(PhysicalSizeX)
        gridLayout.addWidget(self.PhysicalSizeXSpinBox, row, 1)

        if not ask_PhysicalSizes:
            self.PhysicalSizeXSpinBox.hide()
            self.PhysicalSizeXLabel.hide()

        row += 1
        self.isSegm3Dtoggle = widgets.Toggle()
        if posData is not None:
            self.isSegm3Dtoggle.setChecked(posData.getIsSegm3D())
            disableToggle = (
                # Disable toggle if not force enable and if
                # segm data was found (we cannot change the shape of
                # loaded segmentation in the GUI)
                posData.segmFound is not None
                and posData.segmFound
                and not forceEnableAskSegm3D
            )
            if disableToggle:
                self.isSegm3Dtoggle.setDisabled(True)
        self.isSegm3DLabel = QLabel('Work with 3D segmentation masks (z-stack)')
        gridLayout.addWidget(
            self.isSegm3DLabel, row, 0, alignment=Qt.AlignRight
        )
        gridLayout.addWidget(
            self.isSegm3Dtoggle, row, 1, alignment=Qt.AlignCenter
        )
        self.infoButtonSegm3D = QPushButton(self)
        self.infoButtonSegm3D.setCursor(Qt.WhatsThisCursor)
        self.infoButtonSegm3D.setIcon(QIcon(":info.svg"))
        gridLayout.addWidget(
            self.infoButtonSegm3D, row, 2, alignment=Qt.AlignLeft
        )
        self.infoButtonSegm3D.clicked.connect(self.infoSegm3D)
        if SizeZ == 1 or not askSegm3D:
            self.isSegm3DLabel.hide()
            self.isSegm3Dtoggle.hide()
            self.infoButtonSegm3D.hide()

        self.SizeZvalueChanged(SizeZ)

        self.additionalFieldsWidgets = []
        addFieldButton = widgets.addPushButton('Add custom field')
        addFieldInfoButton = widgets.infoPushButton()
        addFieldInfoButton.clicked.connect(self.showAddFieldInfo)
        addFieldButton.clicked.connect(self.addField)
        addFieldLayout = QHBoxLayout()
        addFieldLayout.addStretch(1)
        addFieldLayout.addWidget(addFieldButton)
        addFieldLayout.addWidget(addFieldInfoButton)
        addFieldLayout.addStretch(1)

        if singlePos:
            okTxt = 'Apply only to this Position'
        else:
            okTxt = 'Ok for loaded Positions'
        okButton = widgets.okPushButton(okTxt)
        okButton.setToolTip(
            'Save metadata only for current positionh'
        )
        okButton.setShortcut(Qt.Key_Enter)
        self.okButton = okButton

        if ask_TimeIncrement or ask_PhysicalSizes:
            okAllButton = QPushButton('Apply to ALL Positions')
            okAllButton.setToolTip(
                'Update existing Physical Sizes, Time '
                'interval, cell volume (fl), cell\n'
                'area (um^2), and time (s) for all the '
                'positions in the experiment folder.'
            )
            self.okAllButton = okAllButton

            selectButton = QPushButton('Select the Positions to be updated')
            selectButton.setToolTip(
                'Ask to select positions then update existing Physical Sizes, '
                'Time interval,\n'
                'cell volume (fl), cell area (um^2), and time (s) for selected '
                'positions.'
            )
            self.selectButton = selectButton
        else:
            self.okAllButton = None
            self.selectButton = None
            okButton.setText('Ok')

        cancelButton = widgets.cancelPushButton('Cancel')

        buttonsLayout.setColumnStretch(0, 1)
        buttonsLayout.addWidget(okButton, 0, 1)
        if ask_TimeIncrement or ask_PhysicalSizes:
            buttonsLayout.addWidget(okAllButton, 0, 2)
            buttonsLayout.addWidget(selectButton, 1, 1)
            buttonsLayout.addWidget(cancelButton, 1, 2)
        else:
            buttonsLayout.addWidget(cancelButton, 0, 2)
        buttonsLayout.setColumnStretch(3, 1)

        gridLayout.setColumnMinimumWidth(1, 100)
        mainLayout.addLayout(gridLayout)
        mainLayout.addSpacing(10)
        mainLayout.addLayout(addFieldLayout)
        # mainLayout.addLayout(formLayout)
        mainLayout.addSpacing(20)
        mainLayout.addStretch(1)
        mainLayout.addLayout(buttonsLayout)
        self.mainLayout = mainLayout

        okButton.clicked.connect(self.ok_cb)
        if ask_TimeIncrement or ask_PhysicalSizes:
            okAllButton.clicked.connect(self.ok_cb)
            selectButton.clicked.connect(self.ok_cb)
        cancelButton.clicked.connect(self.cancel_cb)

        self.addAdditionalValues(additionalValues)

        self.setLayout(mainLayout)
        if font is not None:
            self.setFont(font)
        # self.setModal(True)
    
    def showWhySizeTisGrayed(self):
        txt = html_utils.paragraph(f"""
            The "Number of frames" field is grayed-out because you loaded multiple Positions.<br><br>
            Cell-ACDC <b>cannot load multiple time-lapse Positions</b>, 
            so it is assuming you are loading NON time-lapse data.<br><br>
            To load time-lapse data, load <b>one Position at a time</b>.<br><br>
            Note that you can still edit the number of frames if you need to correct it.<br>
            However, <b>you can only edit the metadata</b>, then the loading process will be stopped.
        """)
        msg = widgets.myMessageBox(wrapText=False, showCentered=False)
        msg.information(
            self, 'Why is the number of frames grayed out?', txt
        )

    def addAdditionalValues(self, values):
        if values is None:
            return

        for i, (name, value) in enumerate(values.items()):
            self.addField()
            nameWidget = self.additionalFieldsWidgets[i]['nameWidget']
            valueWidget = self.additionalFieldsWidgets[i]['valueWidget']
            nameWidget.setText(str(name).strip('__'))
            valueWidget.setText(str(value))

    def addField(self):
        nameWidget = QLineEdit()
        nameWidget.setAlignment(Qt.AlignCenter)
        valueWidget = QLineEdit()
        valueWidget.setAlignment(Qt.AlignCenter)
        removeButton = widgets.delPushButton()

        fieldLayout = QGridLayout()
        fieldLayout.addWidget(QLabel('Name'), 0, 0)
        fieldLayout.addWidget(nameWidget, 1, 0)
        fieldLayout.addWidget(QLabel('Value'), 0, 1)
        fieldLayout.addWidget(valueWidget, 1, 1)
        fieldLayout.addWidget(removeButton, 1, 2)

        self.additionalFieldsWidgets.append({
            'nameWidget': nameWidget,
            'valueWidget': valueWidget,
            'removeButton': removeButton,
            'layout': fieldLayout
        })

        idx = len(self.additionalFieldsWidgets)-1
        removeButton.clicked.connect(partial(self.removeField, idx))

        row = self.mainLayout.count()-3
        self.mainLayout.insertLayout(row, fieldLayout)

    def removeField(self, idx):
        widgets = self.additionalFieldsWidgets[idx]

        layoutToRemove = widgets['layout']
        for row in range(layoutToRemove.rowCount()):
            for col in range(layoutToRemove.columnCount()):
                item = layoutToRemove.itemAtPosition(row, col)
                if item is not None:
                    widget = item.widget()
                    layoutToRemove.removeWidget(widget)

        self.additionalFieldsWidgets.pop(idx)

        self.mainLayout.removeItem(layoutToRemove)

    def showAddFieldInfo(self):
        msg = widgets.myMessageBox()
        txt = html_utils.paragraph("""
            Add a <b>field (name and value)</b> that will be saved to the
            <code>metadata.csv</code> file and as a column in the
            <code>acdc_output.csv</code> table.<br><br>
            Example: a strain name or the replicate number.
        """)
        msg.information(self, 'Add field info', txt)

    def infoSegm3D(self):
        txt = (
            'Cell-ACDC supports both <b>2D and 3D segmentation</b>. If your data '
            'also have a time dimension, then you can choose to segment '
            'a specific z-slice (2D segmentation mask per frame) or all of them '
            '(3D segmentation mask per frame)<br><br>'
            'In any case, if you choose to activate <b>3D segmentation</b> then the '
            'segmentation mask will have the <b>same number of z-slices '
            'of the image data</b>.<br><br>'
            'Additionally, in the model parameters window, you will be able '
            'to choose if you want to segment the <b>entire 3D volume at once</b> '
            'or use the <b>2D model on each z-slice</b>, one by one.<br><br>'
            '<i>NOTE: if the toggle is disabled it means you already '
            'loaded segmentation data and the shape cannot be changed now.<br>'
            'if you need to start with a blank segmentation, '
            'use the "Create a new segmentation file" button instead of the '
            '"Load folder" button.'
            '</i>'
        )
        msg = widgets.myMessageBox()
        msg.setIcon()
        msg.setWindowTitle(f'3D segmentation info')
        msg.addText(html_utils.paragraph(txt))
        msg.addButton('   Ok   ')
        msg.exec_()

    def SizeZvalueChanged(self, val):
        if self.imgDataShape is not None and len(self.imgDataShape) < 3:
            return
        
        if val > 1 and self.imgDataShape is not None:
            maxSizeZ = self.imgDataShape[-3]
            self.SizeZ_SpinBox.setMaximum(maxSizeZ)
        else:
            self.SizeZ_SpinBox.setMaximum(2147483647)

        if val > 1:
            if self.ask_PhysicalSizes:
                self.PhysicalSizeZSpinBox.show()
                self.PhysicalSizeZLabel.show()
            if self.askSegm3D:
                self.isSegm3DLabel.show()
                self.isSegm3Dtoggle.show()
                self.infoButtonSegm3D.show()
        else:
            self.PhysicalSizeZSpinBox.hide()
            self.PhysicalSizeZLabel.hide()
            self.isSegm3DLabel.hide()
            self.isSegm3Dtoggle.hide()
            self.infoButtonSegm3D.hide()
        
        self.checkSegmDataShape()
    
    def checkSegmDataShape(self):
        if self.posData is None:
            return
        
        if self.isSegm3Dtoggle.isEnabled():
            return
        
        SizeT = self.SizeT_SpinBox.value()
        SizeZ = self.SizeZ_SpinBox.value()
        segm_data_ndim = self.posData.segm_data.ndim
        isSegm3D = False
        if segm_data_ndim == 4:
            # Segm data is 4D so it must be 3D over time
            isSegm3D = True
        elif segm_data_ndim == 3 and SizeZ > 1 and SizeT == 1:
            # Segm data is 3D while SizeT == 1 and SizeZ > 1 
            # --> also segm is 3D z-stack
            isSegm3D = True
        
        self.isSegm3Dtoggle.setDisabled(False)
        self.isSegm3Dtoggle.setChecked(isSegm3D)
        self.isSegm3Dtoggle.setDisabled(True)

    def TimeIncrementShowHide(self, val):
        self.checkSegmDataShape()
        if not self.ask_TimeIncrement:
            return
        
        if val > 1:
            self.TimeIncrementSpinBox.show()
            self.TimeIncrementLabel.show()
        else:
            self.TimeIncrementSpinBox.hide()
            self.TimeIncrementLabel.hide()
    
    def allowEditSizeT(self, checked):
        if checked:
            self.SizeT_SpinBox.setDisabled(False)
            if self.SizeT_metadata is not None:
                self.SizeT_SpinBox.setValue(self.SizeT_metadata)
        else:
            self.SizeT_SpinBox.setDisabled(True)
            self.SizeT_SpinBox.setValue(1)
    
    def warnEditingMetadata(self, Size, Size_metadata, which_dim):
        txt = html_utils.paragraph(f"""
            The <b>number of {which_dim} in the saved metadata is {Size_metadata}</b>,  
            but you are requesting to <b>change it to {Size}</b>.<br><br>
            Are you <b>sure you want to proceed</b>?
        """)
        msg = widgets.myMessageBox(wrapText=False, showCentered=False)
        _, noButton, yesButton = msg.warning(
            self, 'WARNING: Edinting saved metadata', txt, 
            buttonsTexts=('Cancel', 'No', 'Yes, edit the metadata')
        )
        return msg.clickedButton == yesButton

    def ok_cb(self, checked=False):
        self.cancel = False
        self.SizeT = self.SizeT_SpinBox.value()
        self.SizeZ = self.SizeZ_SpinBox.value()

        if self.SizeT_metadata is not None:
            if self.SizeT != self.SizeT_metadata:
                proceed = self.warnEditingMetadata(
                    self.SizeT, self.SizeT_metadata, 'frames'
                )
                if not proceed:
                    return
        
        if self.SizeZ_metadata is not None:
            if self.SizeZ != self.SizeZ_metadata:
                proceed = self.warnEditingMetadata(
                    self.SizeZ, self.SizeZ_metadata, 'z-slices'
                )
                if not proceed:
                    return


        self.isSegm3D = self.isSegm3Dtoggle.isChecked()

        self.TimeIncrement = self.TimeIncrementSpinBox.value()
        self.PhysicalSizeX = self.PhysicalSizeXSpinBox.value()
        self.PhysicalSizeY = self.PhysicalSizeYSpinBox.value()
        self.PhysicalSizeZ = self.PhysicalSizeZSpinBox.value()
        self._additionalValues = {
            f"__{field['nameWidget'].text()}":field['valueWidget'].text()
            for field in self.additionalFieldsWidgets
        }
        proceed = self.checkShapeMismatchMetadata()
        if not proceed:
            return 

        if self.posData is not None and self.sender() != self.okButton:
            exp_path = self.posData.exp_path
            pos_foldernames = myutils.get_pos_foldernames(exp_path)
            if self.sender() == self.selectButton:
                select_folder = load.select_exp_folder()
                select_folder.pos_foldernames = pos_foldernames
                select_folder.QtPrompt(
                    self, pos_foldernames, allow_cancel=False, toggleMulti=True
                )
                pos_foldernames = select_folder.selected_pos
            for pos in pos_foldernames:
                images_path = os.path.join(exp_path, pos, 'Images')
                ls = myutils.listdir(images_path)
                search = [file for file in ls if file.find('metadata.csv')!=-1]
                metadata_df = None
                if search:
                    fileName = search[0]
                    metadata_csv_path = os.path.join(images_path, fileName)
                    metadata_df = pd.read_csv(
                        metadata_csv_path
                        ).set_index('Description')
                if metadata_df is not None:
                    metadata_df.at['TimeIncrement', 'values'] = self.TimeIncrement
                    metadata_df.at['PhysicalSizeZ', 'values'] = self.PhysicalSizeZ
                    metadata_df.at['PhysicalSizeY', 'values'] = self.PhysicalSizeY
                    metadata_df.at['PhysicalSizeX', 'values'] = self.PhysicalSizeX
                    metadata_df.to_csv(metadata_csv_path)

                search = [file for file in ls if file.find('acdc_output.csv')!=-1]
                acdc_df = None
                if search:
                    fileName = search[0]
                    acdc_df_path = os.path.join(images_path, fileName)
                    acdc_df = pd.read_csv(acdc_df_path)
                    yx_pxl_to_um2 = self.PhysicalSizeY*self.PhysicalSizeX
                    vox_to_fl = self.PhysicalSizeY*(self.PhysicalSizeX**2)
                    if 'cell_vol_fl' not in acdc_df.columns:
                        continue
                    acdc_df['cell_vol_fl'] = acdc_df['cell_vol_vox']*vox_to_fl
                    acdc_df['cell_area_um2'] = acdc_df['cell_area_pxl']*yx_pxl_to_um2
                    acdc_df['time_seconds'] = acdc_df['frame_i']*self.TimeIncrement
                    try:
                        acdc_df.to_csv(acdc_df_path, index=False)
                    except PermissionError:
                        err_msg = html_utils.paragraph(
                            'The below file is open in another app '
                            '(Excel maybe?).<br><br>'
                            f'<code>{acdc_df_path}</code><br><br>'
                            'Close file and then press "Ok".'
                        )
                        msg = widgets.myMessageBox()
                        msg.critical(self, 'Permission denied', err_msg)
                        acdc_df.to_csv(acdc_df_path, index=False)

        elif self.sender() == self.selectButton:
            pass

        self.close()

    def checkShapeMismatchMetadata(self):
        valid4D = True
        valid3D = True
        valid2D = True
        if self.imgDataShape is None:
            self.close()
        elif len(self.imgDataShape) == 4:
            T, Z, Y, X = self.imgDataShape
            valid4D = self.SizeT == T and self.SizeZ == Z
        elif len(self.imgDataShape) == 3:
            TorZ, Y, X = self.imgDataShape
            valid3D = self.SizeT == TorZ or self.SizeZ == TorZ
        elif len(self.imgDataShape) == 2:
            valid2D = self.SizeT == 1 and self.SizeZ == 1
            
        valid = all([valid4D, valid3D, valid2D])
        if valid:
            return True
        
        if not valid4D:
            txt = (f"""
                You loaded <b>4D data</b>, hence the number of frames MUST be
                <b>{T}</b><br> and the number of z-slices MUST be <b>{Z}</b>.<br><br>
                What do you want to do?
            """)
        if not valid3D:
            txt = (f"""
                You loaded <b>3D data</b>, hence either the number of frames or 
                the number of z-slices is <b>{TorZ}</b>.<br><br>
                However, if the number of frames is greater than 1 then the<br>
                number of z-slices MUST be 1, and vice-versa.<br><br>
                What do you want to do?
            """)

        if not valid2D:
            txt = (f"""
                You loaded <b>2D data</b>, hence the number of frames MUST be <b>1</b>
                and the number of z-slices MUST be <b>1</b>.<br><br>
                What do you want to do?
            """)
        
        msg = widgets.myMessageBox(wrapText=False)
        txt = html_utils.paragraph(txt)
        
        continueButton = widgets.okPushButton('Continue anyway')
        correctButton = widgets.editPushButton('Let me correct')
        
        msg.warning(
            self, 'Shape-metadata mismatch', txt,
            buttonsTexts=(continueButton, correctButton)
        )
        if msg.cancel or msg.clickedButton == correctButton:
            return False
        
        return True
    
    def cancel_cb(self, event):
        self.cancel = True
        self.close()

    def exec_(self):
        self.show(block=True)

    def show(self, block=False):
        _window_stacking.set_window_flags_on_top(self, Qt.Window)
        super().show()
        if block:
            self.loop = QEventLoop()
            self.loop.exec_()

    def closeEvent(self, event):
        if hasattr(self, 'loop'):
            self.loop.exit()

class QCropZtool(QBaseDialog):
    sigClose = Signal()
    sigZvalueChanged = Signal(str, int)
    sigReset = Signal()
    sigCrop = Signal(int, int)

    def __init__(
            self, SizeZ, cropButtonText='Apply crop', parent=None, 
            addDoNotShowAgain=False, title='Select z-slices'
        ):
        super().__init__(parent)

        self.cancel = True

        _window_stacking.set_window_flags_on_top(self, Qt.Tool)

        self.SizeZ = SizeZ
        self.numDigits = len(str(self.SizeZ))

        self.setWindowTitle(title)

        layout = QGridLayout()
        buttonsLayout = QHBoxLayout()

        self.lowerZscrollbar = widgets.ScrollBarWithNumericControl()
        self.lowerZscrollbar.setMaximum(SizeZ)
        self.lowerZscrollbar.setMinimum(1)
        self.lowerZscrollbar.setValue(1)

        self.upperZscrollbar = widgets.ScrollBarWithNumericControl()
        self.upperZscrollbar.setMaximum(SizeZ)
        self.upperZscrollbar.setValue(SizeZ)

        cancelButton = widgets.cancelPushButton('Cancel')
        cropButton = widgets.okPushButton(cropButtonText)
        buttonsLayout.addWidget(cropButton)
        buttonsLayout.addWidget(cancelButton)

        row = 0
        layout.addWidget(
            QLabel('Lower z-slice '), row, 0, alignment=Qt.AlignRight
        )
        layout.addWidget(self.lowerZscrollbar, row, 1)

        row += 1
        layout.setRowStretch(row, 5)

        row += 1
        layout.addWidget(
            QLabel('Upper z-slice '), row, 0, alignment=Qt.AlignRight
        )
        layout.addWidget(self.upperZscrollbar, row, 1)

        row += 1
        if addDoNotShowAgain:
            self.doNotShowAgainCheckbox = QCheckBox('Do not ask again')
            layout.addWidget(
                self.doNotShowAgainCheckbox, row, 1, alignment=Qt.AlignLeft
            )
            row += 1

        layout.addLayout(buttonsLayout, row, 1, alignment=Qt.AlignRight)

        layout.setColumnStretch(0, 0)
        layout.setColumnStretch(1, 10)

        self.setLayout(layout)

        # resetButton.clicked.connect(self.emitReset)
        cropButton.clicked.connect(self.emitCrop)
        cancelButton.clicked.connect(self.close)
        self.lowerZscrollbar.sigValueChanged.connect(self.ZvalueChanged)
        self.upperZscrollbar.sigValueChanged.connect(self.ZvalueChanged)

    def emitReset(self):
        self.sigReset.emit()

    def emitCrop(self):
        self.cancel = False
        low_z = self.lowerZscrollbar.value() - 1
        high_z = self.upperZscrollbar.value() - 1
        self.sigCrop.emit(low_z, high_z)
        self.close()

    def updateScrollbars(self, lower_z, upper_z):
        self.lowerZscrollbar.setValue(lower_z+1)
        self.upperZscrollbar.setValue(upper_z+1)

    def ZvalueChanged(self, value):
        which = 'lower' if self.sender() == self.lowerZscrollbar else 'upper'
        if which == 'lower' and value > self.upperZscrollbar.value()-1:
            self.lowerZscrollbar.setValue(self.upperZscrollbar.value()-1)
            return
        if which == 'upper' and value < self.lowerZscrollbar.value()+1:
            self.upperZscrollbar.setValue(self.lowerZscrollbar.value()+1)
            return

        z_slice_n = value - 1
        self.sigZvalueChanged.emit(which, z_slice_n)

    def showEvent(self, event):
        self.resize(int(self.width()*1.5), self.height())

    def closeEvent(self, event):
        super().closeEvent(event)
        self.sigClose.emit()

class randomWalkerDialog(QDialog):
    def __init__(self, mainWindow):
        super().__init__(mainWindow)
        self.cancel = True
        self.mainWindow = mainWindow

        if mainWindow is not None:
            posData = self.mainWindow.data[self.mainWindow.pos_i]
            items = [posData.filename]
        else:
            items = ['test']
        try:
            posData = self.mainWindow.data[self.mainWindow.pos_i]
            items.extend(list(posData.ol_data_dict.keys()))
        except Exception as e:
            pass

        self.keys = items

        self.setWindowTitle('Random walker segmentation')

        self.colors = [self.mainWindow.RWbkgrColor,
                       self.mainWindow.RWforegrColor]

        mainLayout = QVBoxLayout()
        paramsLayout = QGridLayout()
        buttonsLayout = QHBoxLayout()

        self.mainWindow.clearAllItems()

        row = 0
        paramsLayout.addWidget(QLabel('Background threshold:'), row, 0)
        row += 1
        self.bkgrThreshValLabel = QLabel('0.05')
        paramsLayout.addWidget(self.bkgrThreshValLabel, row, 1)
        self.bkgrThreshSlider = QSlider(Qt.Horizontal)
        self.bkgrThreshSlider.setMinimum(1)
        self.bkgrThreshSlider.setMaximum(100)
        self.bkgrThreshSlider.setValue(5)
        self.bkgrThreshSlider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.bkgrThreshSlider.setTickInterval(10)
        paramsLayout.addWidget(self.bkgrThreshSlider, row, 0)

        row += 1
        foregrQSLabel = QLabel('Foreground threshold:')
        # padding: top, left, bottom, right
        foregrQSLabel.setStyleSheet("font-size:13px; padding:5px 0px 0px 0px;")
        paramsLayout.addWidget(foregrQSLabel, row, 0)
        row += 1
        self.foregrThreshValLabel = QLabel('0.95')
        paramsLayout.addWidget(self.foregrThreshValLabel, row, 1)
        self.foregrThreshSlider = QSlider(Qt.Horizontal)
        self.foregrThreshSlider.setMinimum(1)
        self.foregrThreshSlider.setMaximum(100)
        self.foregrThreshSlider.setValue(95)
        self.foregrThreshSlider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.foregrThreshSlider.setTickInterval(10)
        paramsLayout.addWidget(self.foregrThreshSlider, row, 0)

        # Parameters link label
        row += 1
        url1 = 'https://scikit-image.org/docs/dev/auto_examples/segmentation/plot_random_walker_segmentation.html'
        url2 = 'https://scikit-image.org/docs/dev/api/skimage.segmentation.html#skimage.segmentation.random_walker'
        htmlTxt1 = f'<a href=\"{url1}">here</a>'
        htmlTxt2 = f'<a href=\"{url2}">here</a>'
        seeHereLabel = QLabel()
        seeHereLabel.setText(f'See {htmlTxt1} and {htmlTxt2} for details '
                              'about Random walker segmentation.')
        seeHereLabel.setTextFormat(Qt.RichText)
        seeHereLabel.setTextInteractionFlags(Qt.TextBrowserInteraction)
        seeHereLabel.setOpenExternalLinks(True)
        seeHereLabel.setFont(fonts.font)
        seeHereLabel.setStyleSheet("padding:12px 0px 0px 0px;")
        paramsLayout.addWidget(seeHereLabel, row, 0, 1, 2)

        computeButton = QPushButton('Compute segmentation')
        closeButton = QPushButton('Close')

        buttonsLayout.addWidget(computeButton, alignment=Qt.AlignRight)
        buttonsLayout.addWidget(closeButton, alignment=Qt.AlignLeft)

        paramsLayout.setContentsMargins(0, 10, 0, 0)
        buttonsLayout.setContentsMargins(0, 10, 0, 0)

        mainLayout.addLayout(paramsLayout)
        mainLayout.addLayout(buttonsLayout)

        self.bkgrThreshSlider.sliderMoved.connect(self.bkgrSliderMoved)
        self.foregrThreshSlider.sliderMoved.connect(self.foregrSliderMoved)
        computeButton.clicked.connect(self.computeSegmAndPlot)
        closeButton.clicked.connect(self.close)

        self.setLayout(mainLayout)

        self.getImage()
        self.plotMarkers()

    def getImage(self):
        img = self.mainWindow.getDisplayedImg1()
        self.img = img/img.max()
        self.imgRGB = (skimage.color.gray2rgb(self.img)*255).astype(np.uint8)

    def setSize(self):
        x = self.pos().x()
        y = self.pos().y()
        h = self.size().height()
        w = self.size().width()
        if w < 400:
            w = 400
        self.setGeometry(x, y, w, h)

    def plotMarkers(self):
        imgMin, imgMax = self.computeMarkers()

        img = self.img

        imgRGB = self.imgRGB.copy()
        R, G, B = self.colors[0]
        imgRGB[:, :, 0][img < imgMin] = R
        imgRGB[:, :, 1][img < imgMin] = G
        imgRGB[:, :, 2][img < imgMin] = B
        R, G, B = self.colors[1]
        imgRGB[:, :, 0][img > imgMax] = R
        imgRGB[:, :, 1][img > imgMax] = G
        imgRGB[:, :, 2][img > imgMax] = B

        self.mainWindow.img1.setImage(imgRGB)

    def computeMarkers(self):
        bkgrThresh = self.bkgrThreshSlider.sliderPosition()/100
        foregrThresh = self.foregrThreshSlider.sliderPosition()/100
        img = self.img
        self.markers = np.zeros(img.shape, np.uint8)
        imgRange = img.max() - img.min()
        imgMin = img.min() + imgRange*bkgrThresh
        imgMax = img.min() + imgRange*foregrThresh
        self.markers[img < imgMin] = 1
        self.markers[img > imgMax] = 2
        return imgMin, imgMax

    def computeSegm(self, checked=True):
        self.mainWindow.storeUndoRedoStates(False)
        self.mainWindow.titleLabel.setText(
            'Randomly walking around... ', color='w')
        img = self.img
        img = skimage.exposure.rescale_intensity(img)
        t0 = time.time()
        lab = skimage.segmentation.random_walker(img, self.markers, mode='bf')
        lab = skimage.measure.label(lab>1)
        t1 = time.time()
        if len(np.unique(lab)) > 2:
            lab = skimage.morphology.remove_small_objects(lab, min_size=5)
        posData = self.mainWindow.data[self.mainWindow.pos_i]
        posData.lab = lab
        return t1-t0

    def computeSegmAndPlot(self):
        deltaT = self.computeSegm()

        posData = self.mainWindow.data[self.mainWindow.pos_i]

        self.mainWindow.update_rp()
        self.mainWindow.tracking(enforce=True)
        self.mainWindow.updateAllImages()
        self.mainWindow.warnEditingWithCca_df('Random Walker segmentation')
        txt = f'Random Walker segmentation computed in {deltaT:.3f} s'
        print('-----------------')
        print(txt)
        print('=================')
        # self.mainWindow.titleLabel.setText(txt, color='g')

    def bkgrSliderMoved(self, intVal):
        self.bkgrThreshValLabel.setText(f'{intVal/100:.2f}')
        self.plotMarkers()

    def foregrSliderMoved(self, intVal):
        self.foregrThreshValLabel.setText(f'{intVal/100:.2f}')
        self.plotMarkers()

    def closeEvent(self, event):
        self.mainWindow.segmModel = ''
        self.mainWindow.updateAllImages()

class FutureFramesAction_QDialog(QDialog):
    def __init__(
            self, frame_i, last_tracked_i, change_txt,
            applyTrackingB=False, parent=None, 
            addApplyAllButton=False
        ):
        self.decision = None
        self.last_tracked_i = last_tracked_i
        super().__init__(parent)
        self.setWindowTitle('Future frames action?')

        mainLayout = QVBoxLayout()
        txtLayout = QVBoxLayout()
        doNotShowLayout = QVBoxLayout()
        buttonsLayout = QVBoxLayout()

        txt = html_utils.paragraph(
            'You already visited/checked future frames '
            f'{frame_i+1}-{last_tracked_i+1}.<br><br>'
            f'The requested <b>"{change_txt}"</b> change might result in<br>'
            '<b>NON-correct segmentation/tracking</b> for those frames.<br>'
        )

        txtLabel = QLabel(txt)
        txtLabel.setAlignment(Qt.AlignCenter)
        txtLayout.addWidget(txtLabel, alignment=Qt.AlignCenter)

        options = [
            f'Apply the "{change_txt}" <b>only to current frame and re-initialize</b><br>'
            'the future frames to the segmentation file present<br>'
            'on the hard drive.',
            'Apply <b>only to this frame and keep the future frames</b> as they are.',
            'Apply the change to <b>ALL visited/checked future frames</b>.'
        ]
        if addApplyAllButton:
            options.append('Apply to <b>ALL future frames including unvisited ones</b>.')
        if applyTrackingB:
            options.append('Repeat ONLY tracking for all future frames (RECOMMENDED)')

        infoTxt = html_utils.paragraph(
           f'Choose <b>one of the following options:</b>'
           f'{html_utils.to_list(options, ordered=True)}'
        )

        infotxtLabel = QLabel(infoTxt)
        txtLayout.addWidget(infotxtLabel, alignment=Qt.AlignCenter)

        noteLayout = QHBoxLayout()
        noteTxt = html_utils.paragraph(
            'Only changes applied to current frame can be undone.<br>'
            'Changes applied to <b>future frames CANNOT be UNDONE</b><br>'
        )
        noteLayout.addWidget(
            QLabel(html_utils.paragraph('NOTE:')), alignment=Qt.AlignTop
        )
        noteTxtLabel = QLabel(noteTxt)
        noteLayout.addWidget(noteTxtLabel)
        noteLayout.addStretch(1)
        txtLayout.addSpacing(10)
        txtLayout.addLayout(noteLayout)

        # Do not show this message again checkbox
        doNotShowCheckbox = QCheckBox(
            'Remember my choice and do not show this message again')
        doNotShowLayout.addWidget(doNotShowCheckbox)
        doNotShowLayout.setContentsMargins(50, 0, 0, 10)
        self.doNotShowCheckbox = doNotShowCheckbox

        apply_and_reinit_b = widgets.reloadPushButton(
            ' 1. Apply only to this frame and re-initialize future frames'
        )

        self.apply_and_reinit_b = apply_and_reinit_b
        buttonsLayout.addWidget(apply_and_reinit_b)

        apply_and_NOTreinit_b = widgets.currentPushButton(
            ' 2. Apply only to this frame and keep future frames as they are'
        )
        self.apply_and_NOTreinit_b = apply_and_NOTreinit_b
        buttonsLayout.addWidget(apply_and_NOTreinit_b)

        apply_to_all_visited_b = widgets.futurePushButton(
            ' 3. Apply to all future VISITED frames'
        )
        self.apply_to_all_visited_b = apply_to_all_visited_b
        buttonsLayout.addWidget(apply_to_all_visited_b)

        
        if addApplyAllButton:
            apply_to_all_b = QPushButton(
                ' 4. Apply to ALL future frames (including unvisted)'
            )
            apply_to_all_b.setIcon(QIcon(':arrow_future_all.svg'))
            self.apply_to_all_b = apply_to_all_b
            buttonsLayout.addWidget(apply_to_all_b)

        self.applyTrackingButton = None
        if applyTrackingB:
            n = '5' if addApplyAllButton else '4'
            applyTrackingButton = QPushButton(
                f' {n}. Repeat ONLY tracking for all future frames'
            )
            applyTrackingButton.setIcon(QIcon(':repeat-tracking.svg'))
            self.applyTrackingButton = applyTrackingButton
            buttonsLayout.addWidget(applyTrackingButton)

        buttonsLayout.setContentsMargins(20, 0, 20, 0)

        self.formLayout = QFormLayout()

        ButtonsGroup = QButtonGroup(self)
        ButtonsGroup.addButton(apply_and_reinit_b)
        ButtonsGroup.addButton(apply_and_NOTreinit_b)
        ButtonsGroup.addButton(apply_to_all_visited_b)
        if addApplyAllButton:
            ButtonsGroup.addButton(apply_to_all_b)
        if applyTrackingB:
            ButtonsGroup.addButton(applyTrackingButton)
        
        mainLayout.addLayout(txtLayout)
        mainLayout.addLayout(doNotShowLayout)
        mainLayout.addLayout(buttonsLayout)
        mainLayout.addLayout(self.formLayout)
        mainLayout.addStretch(1)
        self.mainLayout = mainLayout
        self.setLayout(mainLayout)

        # Connect events
        ButtonsGroup.buttonClicked.connect(self.buttonClicked)
        self.ButtonsGroup = ButtonsGroup

        # self.setModal(True)

    def buttonClicked(self, button):
        if button == self.apply_and_reinit_b:
            self.decision = 'apply_and_reinit'
            self.endFrame_i = None
        elif button == self.apply_and_NOTreinit_b:
            self.decision = 'apply_and_NOTreinit'
            self.endFrame_i = None
        elif button == self.apply_to_all_visited_b:
            self.decision = 'apply_to_all_visited'
            self.endFrame_i = self.last_tracked_i
        elif button == self.applyTrackingButton:
            self.decision = 'only_tracking'
            self.endFrame_i = self.last_tracked_i
        elif button == self.apply_to_all_b:
            self.decision = 'apply_to_all'
            self.endFrame_i = self.last_tracked_i
        self.close()

    def exec_(self):
        self.show(block=True)

    def show(self, block=False):
        _window_stacking.set_window_flags_on_top(self, Qt.Window)
        super().show()
        for button in self.ButtonsGroup.buttons():
            button.setMinimumHeight(int(button.height()*1.2))
        if hasattr(self, 'apply_to_all_b'):
            iconHeight = self.apply_to_all_b.iconSize().height()
            self.apply_to_all_b.setIconSize(QSize(iconHeight*2, iconHeight))
        if block:
            self.loop = QEventLoop()
            self.loop.exec_()

    def closeEvent(self, event):
        if hasattr(self, 'loop'):
            self.loop.exit()

class ComputeMetricsErrorsDialog(QBaseDialog):
    def __init__(
            self, errorsDict, log_path='', parent=None, 
            log_type='custom_metrics'
        ):
        super().__init__(parent)

        self.errorsDict = errorsDict

        layout = QGridLayout()

        self.setWindowTitle('Errors summary')
        
        label = QLabel(self)
        standardIcon = getattr(QStyle, 'SP_MessageBoxWarning')
        icon = self.style().standardIcon(standardIcon)
        pixmap = icon.pixmap(60, 60)
        label.setPixmap(pixmap)
        layout.addWidget(label, 0, 0, alignment=Qt.AlignTop)

        if log_type == 'custom_metrics':
            infoText = ("""
                When computing <b>custom metrics</b> the following metrics 
                were <b>ignored</b> because they raised an <b>error</b>.<br><br>
            """)
        elif log_type == 'standard_metrics':
            infoText = ("""
                Some or all of the <b>standard metrics</b> were <b>NOT saved</b> 
                because Cell-ACDC encoutered the following errors.<br><br>
            """)
        elif log_type == 'region_props':
            rp_url = 'https://scikit-image.org/docs/0.18.x/api/skimage.measure.html#skimage.measure.regionprops'
            rp_href = f'<a href="{rp_url}">skimage.measure.regionprops</a>'
            infoText = (f"""
                <b>Region properties</b> were <b>NOT saved</b> because Cell-ACDC 
                encoutered the following errors.<br>
                Region properties are calculated using the <code>scikit-image</code> 
                function called <code>{rp_href}</code>.<br><br>
            """)
        elif log_type == 'missing_annot':
            infoText = ("""
                The following Positions were <b>SKIPPED</b> because they did 
                <b>not have cell cycle annotations</b>.<br><br>
                To add lineage tree information you first need to <b>do the 
                cell cycle analysis</b> in the GUI (launcher button
                "Correction: launch GUI...").<br><br>
            """)
        else:
            infoText = ("""
                Process raised the errors listed below.<br><br>
            """)

        github_issues_href = f'<a href={issues_url}>here</a>'   
        noteText = (f"""
            NOTE: If you <b>need help</b> understanding these errors you can 
            <b>open an issue</b> on our github page {github_issues_href}.
        """)
   
        infoLabel = QLabel(html_utils.paragraph(f'{infoText}{noteText}'))
        infoLabel.setOpenExternalLinks(True)
        layout.addWidget(infoLabel, 0, 1)

        scrollArea = QScrollArea()
        scrollAreaWidget = QWidget()  
        textLayout = QVBoxLayout()
        for func_name, traceback_format in errorsDict.items():
            nameLabel = QLabel(f'<b>{func_name}</b>: ')
            errorMessage = f'\n{traceback_format}'
            errorLabel = QLabel(errorMessage)
            errorLabel.setTextInteractionFlags(
                Qt.TextSelectableByMouse | Qt.TextSelectableByKeyboard
            )
            # errorLabel.setStyleSheet("background-color: white")
            errorLabel.setFrameShape(QFrame.Shape.Panel)
            errorLabel.setFrameShadow(QFrame.Shadow.Sunken)
            textLayout.addWidget(nameLabel)
            textLayout.addWidget(errorLabel)
            textLayout.addStretch(1)
        
        scrollAreaWidget.setLayout(textLayout)
        scrollArea.setWidget(scrollAreaWidget)
        
        layout.addWidget(scrollArea, 1, 1)

        buttonsLayout = QHBoxLayout()
        showLogButton = widgets.showInFileManagerButton('Show log file...')
        buttonsLayout.addStretch(1)
        buttonsLayout.addWidget(showLogButton)

        copyButton = widgets.copyPushButton('Copy error message')
        copyButton.clicked.connect(self.copyErrorMessage)
        buttonsLayout.addWidget(copyButton)
        self.copyButton = copyButton
        self.copyButton.text = 'Copy error message'
        self.copyButton.icon = self.copyButton.icon()
        
        okButton = widgets.okPushButton(' Ok ')
        buttonsLayout.addSpacing(20)
        buttonsLayout.addWidget(okButton)

        showLogButton.clicked.connect(partial(myutils.showInExplorer, log_path))
        okButton.clicked.connect(self.close)
        layout.setVerticalSpacing(10)
        layout.addLayout(buttonsLayout, 2, 1)

        self.setLayout(layout)
        self.setFont(fonts.font)
    
    def copyErrorMessage(self):
        cb = QApplication.clipboard()
        cb.clear(mode=cb.Clipboard)
        copiedText = ''
        for _, traceback_format in self.errorsDict.items():
            errorBlock = f'{"="*30}\n{traceback_format}{"*"*30}'
            copiedText = f'{copiedText}{errorBlock}'
        cb.setText(copiedText, mode=cb.Clipboard)
        print('Error message copied.')
        self.copyButton.setIcon(QIcon(':okButton.svg'))
        self.copyButton.setText(' Copied to clipboard!')
        QTimer.singleShot(2000, self.restoreCopyButton)
    
    def restoreCopyButton(self):
        self.copyButton.setText(self.copyButton.text)
        self.copyButton.setIcon(self.copyButton.icon)
    
    def showEvent(self, a0) -> None:
        self.copyButton.setFixedWidth(self.copyButton.width())
        return super().showEvent(a0)

class PostProcessSegmParams(QGroupBox):
    valueChanged = Signal(object)
    editingFinished = Signal()
    sigNumberChannelsRequested = Signal(int)

    def __init__(
            self, title, posData, 
            useSliders=False, 
            parent=None, 
            maxSize=None, 
            force_postprocess_2D=False,
            addCustomChannels=False,
            external_metrics=None
        ):
        QGroupBox.__init__(self, title, parent)
        SizeZ = posData.SizeZ
        self.isSegm3D = posData.isSegm3D
        self.channelName = posData.user_ch_name
        self.useSliders = useSliders
        self.force_postprocess_2D = force_postprocess_2D
        if maxSize is None:
            maxSize=2147483647

        layout = QGridLayout()

        self.controlWidgets = []

        row = 0
        label = QLabel("Minimum area (pixels) ")
        layout.addWidget(label, row, 0, alignment=Qt.AlignRight)

        minSize_SB = widgets.PostProcessSegmWidget(
            1, 1000, 10, useSliders, label=label
        )
        
        txt = (
            '<b>Area</b> is the total number of pixels in the segmented object.'
        )

        layout.addWidget(minSize_SB, row, 1)
        infoButton = widgets.infoPushButton()
        infoButton.clicked.connect(self.showInfo)
        infoButton.tooltip = txt
        infoButton.name = 'area'
        infoButton.desc = f'less than "{label.text()}"'
        layout.addWidget(infoButton, row, 2)
        self.minSize_SB = minSize_SB
        self.controlWidgets.append(minSize_SB)

        # minSize_SB.disableThisCheckbox = QCheckBox('Disable this filter')
        # layout.addWidget(minSize_SB.disableThisCheckbox, row, 3)

        row += 1
        label = QLabel("Minimum solidity (0-1) ")
        layout.addWidget(label, row, 0, alignment=Qt.AlignRight)
        minSolidity_DSB = widgets.PostProcessSegmWidget(
            0, 1.0, 0.5, useSliders, isFloat=True, normalize=True,
            label=label
        )
        minSolidity_DSB.setValue(0.5)
        minSolidity_DSB.setSingleStep(0.1)
        self.controlWidgets.append(minSolidity_DSB)

        txt = (
            '<b>Solidity</b> is a measure of convexity. A solidity of 1 means '
            'that the shape is fully convex (i.e., equal to the convex hull). '
            'As solidity approaches 0 the object is more concave.<br>'
            'Write 0 for ignoring this parameter.'
        )

        layout.addWidget(minSolidity_DSB, row, 1)
        infoButton = widgets.infoPushButton()
        infoButton.clicked.connect(self.showInfo)
        infoButton.tooltip = txt
        infoButton.name = 'solidity'
        infoButton.desc = f'less than "{label.text()}"'
        layout.addWidget(infoButton, row, 2)
        self.minSolidity_DSB = minSolidity_DSB

        row += 1
        label = QLabel("Max elongation (1=circle) ")
        layout.addWidget(label, row, 0, alignment=Qt.AlignRight)
        maxElongation_DSB = widgets.PostProcessSegmWidget(
            0, 100, 3, useSliders, isFloat=True, normalize=False,
            label=label
        )
        maxElongation_DSB.setDecimals(1)
        maxElongation_DSB.setSingleStep(1.0)

        txt = (
            '<b>Elongation</b> is the ratio between major and minor axis lengths. '
            'An elongation of 1 is like a circle.<br>'
            'Write 0 for ignoring this parameter.'
        )

        layout.addWidget(maxElongation_DSB, row, 1)
        infoButton = widgets.infoPushButton()
        infoButton.clicked.connect(self.showInfo)
        infoButton.tooltip = txt
        infoButton.name = 'elongation'
        infoButton.desc = f'greater than "{label.text()}"'
        layout.addWidget(infoButton, row, 2)
        self.maxElongation_DSB = maxElongation_DSB
        self.controlWidgets.append(maxElongation_DSB)

        if self.isSegm3D:
            row += 1
            label = QLabel("Minimum number of z-slices ")
            layout.addWidget(label, row, 0, alignment=Qt.AlignRight)
            minObjSizeZ_SB = widgets.PostProcessSegmWidget(
                0, SizeZ, 3, useSliders, isFloat=False, normalize=False,
                label=label
            )

            txt = (
                '<b>Minimum number of z-slices</b> per object.'
            )

            layout.addWidget(minObjSizeZ_SB, row, 1)
            infoButton = widgets.infoPushButton()
            infoButton.clicked.connect(self.showInfo)
            infoButton.tooltip = txt
            infoButton.name = 'number of z-slices'
            infoButton.desc = f'less than "{label.text()}"'
            layout.addWidget(infoButton, row, 2)
            self.minObjSizeZ_SB = minObjSizeZ_SB
            self.controlWidgets.append(minObjSizeZ_SB)
        else:
            self.minObjSizeZ_SB = widgets.NoneWidget()

        row += 1
        addCustomFeatureLayout = QHBoxLayout()
        self.addCustomFeaturesButton = widgets.setPushButton(
            'Select custom features for post-processing...',
        )
        addCustomFeatureLayout.addWidget(self.addCustomFeaturesButton)
        addCustomFeatureLayout.addStretch(1)
        self.selectedFeaturesDialog = SelectFeaturesRangeDialog(
            posData=posData, parent=self, 
            force_postprocess_2D=force_postprocess_2D,
            addCustomChannels=addCustomChannels,
            external_metrics=external_metrics,
        )
        self.selectedFeaturesDialog.hide()
        self.addCustomFeaturesButton.clicked.connect(
            self.selectedFeaturesDialog.show
        )
        if addCustomChannels:
            self.selectedFeaturesDialog.sigNumberChannelsRequested.connect(
                self.sigNumberChannelsRequested
            )
        self.selectedFeaturesDialog.sigValueChanged.connect(self.onValueChanged)
        
        layout.addLayout(addCustomFeatureLayout, row, 0, 1, 2)
        
        layout.setColumnStretch(1, 2)
        # layout.setRowStretch(row+1, 1)

        self.setLayout(layout)

        for widget in self.controlWidgets:
            widget.valueChanged.connect(self.onValueChanged)
            widget.editingFinished.connect(self.onEditingFinished)
    
    def selectedFeaturesRange(self):
        return self.selectedFeaturesDialog.groupbox.selectedFeaturesRange()

    def groupedFeatures(self):
        return self.selectedFeaturesDialog.groupbox.groupedFeatures()

    def updateExternalMetrics(self, external_metrics):
        self.selectedFeaturesDialog.updateExternalMetrics(external_metrics)
    
    def restoreDefault(self):
        self.minSolidity_DSB.setValue(0.5)
        self.minSize_SB.setValue(10)
        self.maxElongation_DSB.setValue(3)
        self.minObjSizeZ_SB.setValue(3)
        self.selectedFeaturesDialog.groupbox.resetFields()
    
    def restoreFromKwargs(self, kwargs):
        for name, value in kwargs.items():
            if name == 'min_solidity':
                self.minSolidity_DSB.setValue(value)
            elif name == 'min_area':
                self.minSize_SB.setValue(value)
            elif name == 'max_elongation':
                self.maxElongation_DSB.setValue(value)
            elif name == 'min_obj_no_zslices':
                self.minObjSizeZ_SB.setValue(value)
    
    def kwargs(self):
        kwargs = {
            'min_solidity': self.minSolidity_DSB.value(),
            'min_area': self.minSize_SB.value(),
            'max_elongation': self.maxElongation_DSB.value(),
            'min_obj_no_zslices': self.minObjSizeZ_SB.value()
        }
        return kwargs
    
    def onValueChanged(self, value):
        self.valueChanged.emit(value)
    
    def onEditingFinished(self):
        self.editingFinished.emit()
    
    def showInfo(self):
        title = f'{self.sender().text()} info'
        tooltip = self.sender().tooltip
        name = self.sender().name
        desc = self.sender().desc
        txt = (f"""
            The post-processing step is applied to the output of the 
            segmentation model.<br><br>
            During this step, Cell-ACDC will remove all the objects with {name}
            <b>{desc}</b>.<br><br>
            {tooltip}    
        """)
        if self.isCheckable():
            note = f""""
                You can deactivate this step by un-checking the checkbox 
                called "Post-processing parameters".
            """
            txt = f'{txt}{note}'
        msg = widgets.myMessageBox(showCentered=False)
        msg.information(self, title, html_utils.paragraph(txt))

class PostProcessSegmDialog(QBaseDialog):
    sigClosed = Signal()
    sigValueChanged = Signal(object, object)
    sigEditingFinished = Signal()
    sigApplyToAllFutureFrames = Signal(object, object, object)

    def __init__(
            self, posData, 
            mainWin=None, 
            useSliders=True, 
            maxSize=None,
            parent=None
        ):
        if mainWin is not None and parent is not None:
            raise ValueError('You cannot specify both mainWin and parent.')
        super().__init__(mainWin if mainWin is not None else parent)
        self.cancel = True
        self.mainWin = mainWin
        self.isTimelapse = False
        self.isMultiPos = False
        if mainWin is not None:
            self.isMultiPos = len(self.mainWin.data) > 1
            self.isTimelapse = self.mainWin.data[self.mainWin.pos_i].SizeT > 1

        self.setWindowTitle('Post-processing segmentation parameters')
        _window_stacking.set_window_flags_on_top(self, Qt.Tool)

        mainLayout = QVBoxLayout()
        buttonsLayout = QHBoxLayout()

        self.postProcessGroupbox = PostProcessSegmParams(
            'Post-processing parameters', posData,
            useSliders=useSliders, 
            maxSize=maxSize,
            parent=mainWin
        )

        self.postProcessGroupbox.valueChanged.connect(self.valueChanged)
        self.postProcessGroupbox.editingFinished.connect(self.onEditingFinished)

        if self.isTimelapse:
            applyAllButton = widgets.futurePushButton(
                'Apply to all frames...'
            )
            applyAllButton.clicked.connect(self.applyAll_cb)
            applyButton = widgets.okPushButton(
                'Apply', isDefault=False
            )
            applyButton.clicked.connect(self.apply_cb)
        elif self.isMultiPos:
            applyAllButton = widgets.futurePushButton(
                'Apply to all Positions...'
            )
            applyAllButton.clicked.connect(self.applyAll_cb)
            applyButton = widgets.okPushButton('Apply', isDefault=False)
            applyButton.clicked.connect(self.apply_cb)
        else:
            applyAllButton = widgets.okPushButton('Apply', isDefault=False)
            applyAllButton.clicked.connect(self.ok_cb)
            applyButton = None

        cancelButton = widgets.cancelPushButton('Cancel')

        buttonsLayout.addStretch(1)
        buttonsLayout.addWidget(cancelButton)
        buttonsLayout.addSpacing(20)
        if applyButton is not None:
            buttonsLayout.addWidget(applyButton)
        buttonsLayout.addWidget(applyAllButton)
        
        emitEditingFinishedButton = widgets.okPushButton()
        buttonsLayout.addWidget(emitEditingFinishedButton)
        emitEditingFinishedButton.hide()
        buttonsLayout.setContentsMargins(0,10,0,0)

        mainLayout.addWidget(self.postProcessGroupbox)
        mainLayout.addLayout(buttonsLayout)

        self.setLayout(mainLayout)

        cancelButton.clicked.connect(self.cancel_cb)

        if mainWin is not None:
            self.setPosData()
    
    def keyPressEvent(self, event) -> None:
        return super().keyPressEvent(event)

    def setPosData(self):
        if self.mainWin is None:
            return

        self.mainWin.storeUndoRedoStates(False)
        self.posData = self.mainWin.data[self.mainWin.pos_i]
        # self.img.setCurrentPosIndex(self.pos_i)
        # self.img.minMaxValuesMapper = self.mainWin.img1.minMaxValuesMapper
        self.origLab = self.posData.lab.copy()
        self.origRp = skimage.measure.regionprops(self.origLab) # why seperate rp here?
        self.origObjs = {obj.label:obj for obj in self.origRp}

    def valueChanged(self, value):
        lab, delObjs = self.apply()
        self.sigValueChanged.emit(lab, delObjs)
        
    def apply(self, origLab=None):
        self.mainWin.warnEditingWithCca_df(
            'post-processing segmentation mask', update_images=False
        )
        ccaAnnotRemoved = self.mainWin.removeCcaAnnotationsCurrentFrame()
        if ccaAnnotRemoved:
            self.mainWin.updateAllImages()

        if origLab is None:
            origLab = self.origLab.copy()

        lab, delIDs = core.post_process_segm(
            origLab, return_delIDs=True, **self.postProcessGroupbox.kwargs()
        )
        
        if self.postProcessGroupbox.selectedFeaturesRange():
            lab, custom_delIDs = features.custom_post_process_segm(
                self.posData, 
                self.postProcessGroupbox.groupedFeatures(), 
                lab, 
                self.posData.img_data[self.posData.frame_i], 
                self.posData.frame_i, 
                self.posData.filename, 
                self.posData.user_ch_name,
                self.postProcessGroupbox.selectedFeaturesRange(), 
                return_delIDs=True
            )
            delIDs.extend(custom_delIDs)
        
        delObjs = {delID:self.origObjs[delID] for delID in delIDs}
        return lab, delObjs

    def onEditingFinished(self):
        self.sigEditingFinished.emit()

    def ok_cb(self):
        self.cancel = False
        self.apply()
        self.onEditingFinished()
        self.close()

    def apply_cb(self):
        self.cancel = False
        self.apply()
        self.onEditingFinished()

    def applyAll_cb(self):
        self.cancel = False
        self.sigApplyToAllFutureFrames.emit(
            self.postProcessGroupbox.kwargs(),
            self.postProcessGroupbox.groupedFeatures(),
            self.postProcessGroupbox.selectedFeaturesRange()
        )
        self.close()

    def cancel_cb(self):
        self.cancel = True
        self.close()
    
    def undoChanges(self):
        if self.mainWin is not None:
            self.posData.lab = self.origLab
            self.mainWin.update_rp()
            self.mainWin.updateAllImages()

        # Undo if changes were applied to all future frames
        if hasattr(self, 'origSegmData'):
            if self.isTimelapse:
                current_frame_i = self.posData.frame_i
                for frame_i in range(self.posData.segmSizeT):
                    self.posData.frame_i = frame_i
                    origLab = self.origSegmData[frame_i]
                    lab = self.posData.allData_li[frame_i]['labels']
                    if lab is None:
                        # Non-visited frame modify segm_data
                        self.posData.segm_data[frame_i] = origLab
                    else:
                        self.posData.allData_li[frame_i]['labels'] = origLab.copy()
                        self.posData.lab = origLab.copy()
                        self.mainWin.update_rp()
                        # Get the rest of the stored metadata based on the new lab
                        self.mainWin.get_data()
                        self.mainWin.store_data()
                # Back to current frame
                self.posData.frame_i = current_frame_i
                self.mainWin.get_data()
                self.mainWin.updateAllImages()
            elif self.isMultiPos:
                current_pos_i = self.mainWin.pos_i
                # Apply to all future frames or future positions
                for pos_i, posData in enumerate(self.mainWin.data):
                    self.mainWin.pos_i = pos_i
                    origLab = self.origSegmData[pos_i]
                    self.posData.allData_li[0]['labels'] = lab.copy()
                    # Get the rest of the stored metadata based on the new lab
                    self.mainWin.get_data()
                    self.mainWin.store_data()
                # Back to current pos and current frame
                self.mainWin.pos_i = current_pos_i
                self.mainWin.get_data()
                self.mainWin.updateAllImages()

    def show(self, block=False):
        # self.setWindowFlags(Qt.Window | Qt.WindowStaysOnTopHint)
        super().show(block=False)
        self.resize(int(self.width()*1.5), self.height())
        super().show(block=block)

    def closeEvent(self, event):
        self.sigClosed.emit()
        if self.cancel:
            self.undoChanges()
        super().closeEvent(event)

class imageViewer(QMainWindow):
    """Main Window."""
    sigClosed = Signal()
    sigHoveringImage = Signal(object, object)

    def __init__(
            self, parent=None, posData=None, button_toUncheck=None,
            spinBox=None, linkWindow=None, enableOverlay=False,
            isSigleFrame=False, enableMirroredCursor=False
        ):
        self.button_toUncheck = button_toUncheck
        self.parent = parent
        self.posData = posData
        self.spinBox = spinBox
        self.linkWindow = linkWindow
        self.enableMirroredCursor = enableMirroredCursor
        self.isSigleFrame = isSigleFrame
        self.minMaxValuesMapper = None
        """Initializer."""
        super().__init__(parent)

        if posData is None:
            posData = self.parent.data[self.parent.pos_i]
        self.posData = posData
        self.enableOverlay = enableOverlay

        self.gui_createActions()
        self.gui_createMenuBar()
        self.gui_createToolBars()

        self.gui_createStatusBar()

        self.gui_createGraphics()

        self.gui_connectImgActions()

        self.gui_createImgWidgets()
        self.gui_connectActions()

        self.gui_setSingleFrameMode(self.isSigleFrame)
        
        self.setupMirroredCursor()

        mainContainer = QWidget()
        self.setCentralWidget(mainContainer)

        mainLayout = QGridLayout()
        mainLayout.addWidget(self.graphLayout, 0, 0, 1, 1)
        mainLayout.addLayout(self.img_Widglayout, 1, 0)

        mainContainer.setLayout(mainLayout)

        self.frame_i = posData.frame_i
        self.num_frames = posData.SizeT
        
        version = myutils.read_version()
        self.setWindowTitle(f"Cell-ACDC v{version} - {posData.relPath}")

    def gui_createActions(self):
        # File actions
        self.exitAction = QAction("&Exit", self)

        # Toolbar actions
        self.prevAction = QAction("Previous frame", self)
        self.nextAction = QAction("Next Frame", self)
        self.jumpForwardAction = QAction("Jump to 10 frames ahead", self)
        self.jumpBackwardAction = QAction("Jump to 10 frames back", self)
        self.prevAction.setShortcut("left")
        self.nextAction.setShortcut("right")
        self.jumpForwardAction.setShortcut("up")
        self.jumpBackwardAction.setShortcut("down")
        self.addAction(self.nextAction)
        self.addAction(self.prevAction)
        self.addAction(self.jumpBackwardAction)
        self.addAction(self.jumpForwardAction)
        if self.enableOverlay:
            self.overlayButton = widgets.rightClickToolButton(parent=self)
            self.overlayButton.setIcon(QIcon(":overlay.svg"))
            self.overlayButton.setCheckable(True)

    def gui_createMenuBar(self):
        menuBar = self.menuBar()
        # File menu
        fileMenu = QMenu("&File", self)
        menuBar.addMenu(fileMenu)
        # fileMenu.addAction(self.newAction)
        fileMenu.addAction(self.exitAction)

    def gui_createToolBars(self):
        toolbarSize = 30

        editToolBar = QToolBar("Edit", self)
        editToolBar.setIconSize(QSize(toolbarSize, toolbarSize))
        self.addToolBar(editToolBar)

        self.editToolBar = editToolBar

        if self.enableOverlay:
            editToolBar.addWidget(self.overlayButton)

        if self.linkWindow:
            # Insert a spacing
            editToolBar.addWidget(QLabel('  '))
            self.linkWindowCheckbox = QCheckBox("Link to main GUI")
            self.linkWindowCheckbox.setChecked(True)
            editToolBar.addWidget(self.linkWindowCheckbox)
        
        if self.enableMirroredCursor:
            self.showMirroredCursorCheckbox = QCheckBox(
                'Show mirrored cursor from main window'
            )
            self.showMirroredCursorCheckbox.setChecked(True)
            editToolBar.addWidget(self.showMirroredCursorCheckbox)

    def setupMirroredCursor(self):
        self.cursor = pg.ScatterPlotItem(
            symbol='+', pxMode=True, pen=pg.mkPen('k', width=1),
            brush=pg.mkBrush('w'), size=16, tip=None
        )
        self.Plot.addItem(self.cursor)
    
    def gui_connectActions(self):
        self.exitAction.triggered.connect(self.close)
        self.prevAction.triggered.connect(self.prev_frame)
        self.nextAction.triggered.connect(self.next_frame)
        self.jumpForwardAction.triggered.connect(self.skip10ahead_frames)
        self.jumpBackwardAction.triggered.connect(self.skip10back_frames)
        if self.enableOverlay:
            self.overlayButton.toggled.connect(self.overlay_cb)
            self.overlayButton.sigRightClick.connect(self.showOverlayContextMenu)
    
    def gui_setSingleFrameMode(self, isSingleFrame: bool):
        if not isSingleFrame:
            return

        self.framesScrollBar.setDisabled(True)
        self.framesScrollBar.setVisible(False)
        self.frameLabel.hide()
        self.t_label.hide()
        self.prevAction.triggered.disconnect()
        self.nextAction.triggered.disconnect()
        self.jumpForwardAction.triggered.disconnect()
        self.jumpBackwardAction.triggered.disconnect()
        self.editToolBar.setVisible(False)

    def showOverlayContextMenu(self, event):
        if not self.overlayButton.isChecked():
            return

        if self.parent is not None:
            self.overlayContextMenu.exec_(QCursor.pos())

    def gui_createStatusBar(self):
        self.statusbar = self.statusBar()
        # Temporary message
        self.statusbar.showMessage("Ready", 3000)
        # Permanent widget
        self.wcLabel = QLabel(f"")
        self.statusbar.addPermanentWidget(self.wcLabel)

    def gui_createGraphics(self):
        self.graphLayout = pg.GraphicsLayoutWidget()

        # Plot Item container for image
        self.Plot = pg.PlotItem()
        self.Plot.invertY(True)
        self.Plot.setAspectLocked(True)
        self.Plot.hideAxis('bottom')
        self.Plot.hideAxis('left')
        self.graphLayout.addItem(self.Plot, row=1, col=1)

        # Image Item
        self.img = widgets.BaseImageItem()
        self.img.setEnableAutoLevels(True)
        self.Plot.addItem(self.img)

        #Image histogram
        self.imgGrad = widgets.myHistogramLUTitem(isViewer=True)
        self.imgGrad.gradient.showMenu = self.showLutItemOverlayContextMenu 
        self.imgGrad.vb.raiseContextMenu = lambda x: None
        self.imgGrad.setImageItem(self.img)
        self.graphLayout.addItem(self.imgGrad, row=1, col=0)

        # Current frame text
        self.frameLabel = pg.LabelItem(justify='center', color='w', size='14pt')
        self.frameLabel.setText(' ')
        self.graphLayout.addItem(self.frameLabel, row=2, col=0, colspan=2)

        if not self.enableOverlay:
            return
    
    def gui_createOverlayItems(self):
        self.createOverlayChannelsActions()
        self.overlayLayersItems = {}
        for ch in self.posData.chNames:
            if ch == self.parent.user_ch_name:
                continue
            overlayItems = self.getOverlayItems(ch) 
            imageItem, lutItem, alphaScrollbar = overlayItems
            lutItem.vb.raiseContextMenu = lambda x: None
            lutItem.gradient.showMenu = self.showLutItemOverlayContextMenu    
            lutItem.overlayColorButton.sigColorChanging.connect(
                self.updateOlColors
            )
            self.addAlphaScrollbar(ch, imageItem, alphaScrollbar)
            self.overlayLayersItems[ch] = overlayItems
            self.Plot.addItem(imageItem)
    
    def createOverlayChannelsActions(self):
        self.overlayLutItemAdditionalActions = []
        separator = QAction(self)
        separator.setSeparator(True)
        self.overlayLutItemAdditionalActions.append(separator)
        section = self.imgGrad.gradient.menu.addSection(
            'Select channel to adjust: '
        )
        self.overlayLutItemAdditionalActions.append(section)
        self.imgGrad.gradient.menu.removeAction(section)
        
        self.overlayChNamesActionGroup = QActionGroup(self)
        self.overlayChNamesActionGroup.setExclusive(True)
        for chName in self.posData.chNames:
            action = QAction(chName, self)
            action.setCheckable(True)
            if chName == self.parent.user_ch_name:
                action.setChecked(True)
            self.overlayChNamesActionGroup.addAction(action)
        self.overlayChNamesActionGroup.triggered.connect(
            self.chNameGradientActionClicked
        )
    
    def chNameGradientActionClicked(self, action):
        # Action triggered from lutItem
        self.checkedOverlayChName = action.text()
        if action.text() == self.posData.user_ch_name:
            self.setOverlayItemsVisible('', False)
        else:
            self.setOverlayItemsVisible(action.text(), True)

    def showLutItemOverlayContextMenu(self, event):
        lutItem = self.currentLutItem
        
        for action in self.overlayLutItemAdditionalActions:
            try:
                lutItem.gradient.menu.removeAction(action)
            except Exception as e:
                pass

        for action in self.overlayChNamesActionGroup.actions():
            try:
                lutItem.gradient.menu.removeAction(action)
            except Exception as e:
                pass
        
        if self.overlayButton.isChecked():        
            for action in self.overlayLutItemAdditionalActions:
                lutItem.gradient.menu.addAction(action)
            
            for action in self.overlayChNamesActionGroup.actions():
                if action.text() == self.posData.user_ch_name:
                    lutItem.gradient.menu.addAction(action)
                    continue
                for filename in self.posData.ol_data:
                    if filename.endswith(action.text()):
                        lutItem.gradient.menu.addAction(action)
                        break
                    if filename.endswith(f'{action.text()}_aligned'):
                        lutItem.gradient.menu.addAction(action)
                        break

        try:
            # Convert QPointF to QPoint
            lutItem.gradient.menu.popup(event.screenPos().toPoint())
        except AttributeError:
            lutItem.gradient.menu.popup(event.screenPos())
        

    def gui_connectImgActions(self):
        self.img.hoverEvent = self.gui_hoverEventImg

    def gui_createImgWidgets(self):
        if self.posData is None:
            posData = self.parent.data[self.parent.pos_i]
        else:
            posData = self.posData
        self.img_Widglayout = QGridLayout()

        # Frames scrollbar
        self.framesScrollBar = QScrollBar(Qt.Horizontal)
        # self.framesScrollBar.setFixedHeight(20)
        self.framesScrollBar.setMinimum(1)
        self.framesScrollBar.setMaximum(posData.SizeT)
        t_label = QLabel('frame  ')
        _font = QFont()
        _font.setPixelSize(12)
        t_label.setFont(_font)
        self.img_Widglayout.addWidget(
                t_label, 0, 0, alignment=Qt.AlignRight)
        self.img_Widglayout.addWidget(
                self.framesScrollBar, 0, 1, 1, 20)
        self.t_label = t_label
        self.framesScrollBar.valueChanged.connect(self.framesScrollBarMoved)

        # z-slice scrollbar
        self.zSliceScrollBar = QScrollBar(Qt.Horizontal)
        # self.zSliceScrollBar.setFixedHeight(20)
        self.zSliceScrollBar.setMaximum(self.posData.SizeZ-1)
        _z_label = QLabel('z-slice  ')
        _font = QFont()
        _font.setPixelSize(12)
        _z_label.setFont(_font)
        self.z_label = _z_label
        self.img_Widglayout.addWidget(_z_label, 1, 0, alignment=Qt.AlignCenter)
        self.img_Widglayout.addWidget(self.zSliceScrollBar, 1, 1, 1, 20)

        if self.posData.SizeZ == 1:
            self.zSliceScrollBar.setDisabled(True)
            self.zSliceScrollBar.setVisible(False)
            _z_label.setVisible(False)
        
        self.img_Widglayout.setContentsMargins(100, 0, 50, 0)
        self.zSliceScrollBar.valueChanged.connect(self.update_z_slice)

        if self.enableOverlay:
            self.setOverlayColors()
            self.gui_createOverlayItems()
            self.createOverlayContextMenu()

            self.img.alphaScrollbar = self.addAlphaScrollbar(
                self.parent.user_ch_name, self.img
            )
    
    def getOverlayItems(self, channelName):
        imageItem = pg.ImageItem()
        imageItem.setOpacity(0.5)

        lutItem = widgets.myHistogramLUTitem(isViewer=True)
        
        lutItem.setImageItem(imageItem)
        lutItem.vb.raiseContextMenu = lambda x: None
        initColor = self.overlayRGBs.pop(0)
        self.parent.initColormapOverlayLayerItem(initColor, lutItem)
        lutItem.addOverlayColorButton(initColor, channelName)
        lutItem.initColor = initColor
        lutItem.hide()

        alphaScrollBar = self.addAlphaScrollbar(channelName, imageItem)
        return imageItem, lutItem, alphaScrollBar
    
    def setMirroredCursorPos(self, x, y):
        if not self.enableMirroredCursor:
            return
        
        if not self.showMirroredCursorCheckbox.isChecked():
            return

        self.cursor.setData([x], [y])
        
    def setOverlayColors(self):
        self.overlayRGBs = [
            (255, 255, 0),
            (252, 72, 254),
            (49, 222, 134),
            (22, 108, 27)
        ]
        cmap = matplotlib.colormaps['gist_rainbow']
        self.overlayRGBs.extend(
            [tuple([round(c*255) for c in cmap(i)][:3]) 
            for i in np.linspace(0,1,8)]
        )

    def setOpacityOverlayLayersItems(self, value, imageItem=None):
        if imageItem is None:
            imageItem = self.sender().imageItem
            alpha = value/self.sender().maximum()
        else:
            alpha = value
        imageItem.setOpacity(alpha)
    
    def overlay_cb(self, checked):
        if checked:
            if self.posData.ol_data is None:
                selectedChannels = self.askSelectOverlayChannel()
                if selectedChannels is None:
                    self.overlayButton.toggled.disconnect()
                    self.overlayButton.setChecked(False)
                    self.overlayButton.toggled.connect(self.overlay_cb)
                    return
                success = self.parent.loadOverlayData(selectedChannels)         
                if not success:
                    return False
                lastChannel = selectedChannels[-1]
                self.checkedOverlayChName = lastChannel
                imageItem = self.overlayLayersItems[lastChannel][0]
                self.setOpacityOverlayLayersItems(0.5, imageItem=imageItem)
                self.img.setOpacity(0.5)
                self.setCheckedOverlayContextMenusActions(selectedChannels)
            else:
                self.checkedOverlayChName = (
                    self.parent.imgGrad.checkedChannelname
                )
                selectedChannels = self.parent.checkedOverlayChannels
                self.setCheckedOverlayContextMenusActions(selectedChannels)
            self.setOverlayItemsVisible(self.checkedOverlayChName, True)
        else:
            self.img.setOpacity(1.0)
            self.setOverlayItemsVisible('', False)
            for items in self.overlayLayersItems.values():
                imageItem = items[0]
                imageItem.clear()
        self.update_img()
    
    def createOverlayContextMenu(self):
        ch_names = [
            ch for ch in self.posData.chNames 
            if ch != self.posData.user_ch_name
        ]
        self.overlayContextMenu = QMenu()
        self.overlayContextMenu.addSeparator()
        self.checkedOverlayChannels = set()
        for chName in ch_names:
            action = QAction(chName, self.overlayContextMenu)
            action.setCheckable(True)
            action.toggled.connect(self.overlayChannelToggled)
            self.overlayContextMenu.addAction(action)
    
    def setCheckedOverlayContextMenusActions(self, channelNames):
        for action in self.overlayContextMenu.actions():
            if action.text() not in channelNames:
                continue
            action.setChecked(True)
            self.checkedOverlayChannels.add(action.text())

    def overlayChannelToggled(self, checked):
        # Action toggled from overlayButton context menu
        channelName = self.sender().text()
        if checked:
            posData = self.posData
            if channelName not in posData.loadedFluoChannels:
                self.parent.loadOverlayData([channelName], addToExisting=True)
            self.setOverlayItemsVisible(channelName, True)
            self.checkedOverlayChannels.add(channelName)    
            self.updateOlColors(None)
        else:
            self.checkedOverlayChannels.remove(channelName)
            imageItem = self.overlayLayersItems[channelName][0]
            imageItem.clear()
            try:
                channelToShow = next(iter(self.checkedOverlayChannels))
                self.setOverlayItemsVisible(channelToShow, True)
            except StopIteration:
                self.setOverlayItemsVisible('', False)
        self.update_img()
    
    def updateOlColors(self, button):
        lutItem = self.overlayLayersItems[self.checkedOverlayChName][1]
        rgb = lutItem.overlayColorButton.color().getRgb()[:3]
        self.parent.initColormapOverlayLayerItem(rgb, lutItem)
        lutItem.overlayColorButton.setColor(rgb)
    
    def addAlphaScrollbar(self, channelName, imageItem, alphaScrollBar=None):
        if alphaScrollBar is None:
            alphaScrollBar = QScrollBar(Qt.Horizontal)
        label = QLabel(f'Alpha {channelName}')
        label.setFont(fonts.font)
        label.hide()
        alphaScrollBar.imageItem = imageItem
        alphaScrollBar.label = label
        alphaScrollBar.setFixedHeight(self.parent.h)
        alphaScrollBar.hide()
        alphaScrollBar.setMinimum(0)
        alphaScrollBar.setMaximum(40)
        alphaScrollBar.setValue(20)
        alphaScrollBar.setToolTip(
            f'Control the alpha value of the overlaid channel {channelName}.\n'
            'alpha=0 results in NO overlay,\n'
            'alpha=1 results in only fluorescence data visible'
        )
        self.img_Widglayout.addWidget(
            alphaScrollBar.label, 2, 0, alignment=Qt.AlignRight
        )
        self.img_Widglayout.addWidget(alphaScrollBar, 2, 1, 1, 20)
        sp = alphaScrollBar.label.sizePolicy()
        sp.setRetainSizeWhenHidden(True)
        alphaScrollBar.label.setSizePolicy(sp)
        
        sp = alphaScrollBar.sizePolicy()
        sp.setRetainSizeWhenHidden(True)
        alphaScrollBar.setSizePolicy(sp)

        alphaScrollBar.valueChanged.connect(self.setOpacityOverlayLayersItems)
        return alphaScrollBar
    
    def setOverlayItemsVisible(self, channelName, visible):
        if visible:
            self.imgGrad.hide()
            self.img.alphaScrollbar.hide()
            self.img.alphaScrollbar.label.hide()
            try:
                self.graphLayout.removeItem(self.imgGrad)
            except Exception as e:
                pass
            itemsToShow = None
            for name, items in self.overlayLayersItems.items():
                _, lutItem, alphaSB = items
                if name == channelName:
                    itemsToShow = items
                else:
                    lutItem.hide()
                    alphaSB.hide()
                    alphaSB.label.hide()
                    try:
                        self.graphLayout.removeItem(lutItem)
                    except Exception as e:
                        pass
            
            if itemsToShow is None:
                self.graphLayout.addItem(self.imgGrad, row=1, col=0)
                self.imgGrad.show()
                self.currentLutItem = self.imgGrad
                self.img.alphaScrollbar.show()
                self.img.alphaScrollbar.label.show()
            else:
                _, lutItem, alphaSB = itemsToShow
                lutItem.show()
                alphaSB.show()
                alphaSB.label.show()
                self.currentLutItem = lutItem
                self.graphLayout.addItem(lutItem, row=1, col=0)
        else:
            if self.overlayButton.isChecked():
                self.img.alphaScrollbar.show()
                self.img.alphaScrollbar.label.show()
            else:
                self.img.alphaScrollbar.hide()
                self.img.alphaScrollbar.label.hide()
            for name, items in self.overlayLayersItems.items():
                _, lutItem, alphaSB = items
                lutItem.hide()
                alphaSB.hide()
                alphaSB.label.hide()
                try:
                    self.graphLayout.removeItem(lutItem)
                except Exception as e:
                    pass
            self.graphLayout.addItem(self.imgGrad, row=1, col=0)
            self.imgGrad.show()
            self.currentLutItem = self.imgGrad

    def framesScrollBarMoved(self, frame_n):
        self.frame_i = frame_n-1
        self.t_label.setText(
            f'frame n. {self.frame_i+1}/{self.num_frames}'
        )
        if self.spinBox is not None:
            self.spinBox.setValue(frame_n)
        self.update_img()

    def gui_hoverEventImg(self, event):
        # Update x, y, value label bottom right
        try:
            x, y = event.pos()
            xdata, ydata = int(x), int(y)
            _img = self.img.image
            Y, X = _img.shape
            if xdata >= 0 and xdata < X and ydata >= 0 and ydata < Y:
                val = _img[ydata, xdata]
                self.wcLabel.setText(f'(x={x:.2f}, y={y:.2f}, value={val:.2f})')
            else:
                self.wcLabel.setText(f'')
        except Exception as e:
            self.wcLabel.setText(f'')
        
        emitHovering = (
            self.enableMirroredCursor and 
            self.showMirroredCursorCheckbox.isChecked()
        )
        if emitHovering:
            if event.isExit():
                x, y = None, None
            else:
                x, y = event.pos()
            self.sigHoveringImage.emit(x, y)
            self.cursor.setData([], [])

    def next_frame(self):
        if self.frame_i < self.num_frames-1:
            self.frame_i += 1
        else:
            self.frame_i = 0
        self.update_img()

    def prev_frame(self):
        if self.frame_i > 0:
            self.frame_i -= 1
        else:
            self.frame_i = self.num_frames-1
        self.update_img()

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

    def update_z_slice(self, z):
        if self.posData is None:
            posData = self.parent.data[self.parent.pos_i]
        else:
            posData = self.posData
            idx = (posData.filename, posData.frame_i)
            posData.segmInfo_df.at[idx, 'z_slice_used_gui'] = z
        
        self.z_label.setText(f'z-slice  {z+1:02}/{posData.SizeZ}')
        self.img.setCurrentZsliceIndex(z)
        self.update_img()

    def getImage(self):
        posData = self.posData
        frame_i = self.frame_i
        if posData.SizeZ > 1:
            idx = (posData.filename, frame_i)
            z = posData.segmInfo_df.at[idx, 'z_slice_used_gui']
            zProjHow = posData.segmInfo_df.at[idx, 'which_z_proj_gui']
            img = posData.img_data[frame_i]
            if zProjHow == 'single z-slice':
                self.zSliceScrollBar.setSliderPosition(z)
                self.z_label.setText(f'z-slice  {z+1:02}/{posData.SizeZ}')
                img = img[z].copy()
            elif zProjHow == 'max z-projection':
                img = img.max(axis=0).copy()
            elif zProjHow == 'mean z-projection':
                img = img.mean(axis=0).copy()
            elif zProjHow == 'median z-proj.':
                img = np.median(img, axis=0).copy()
        else:
            img = posData.img_data[frame_i].copy()
        return img

    def update_img(self):
        self.frameLabel.setText(
            f'Current frame = {self.frame_i+1}/{self.num_frames}'
        )
        if self.parent is None:
            img = self.getImage()
        else:
            img = self.parent.getImage(frame_i=self.frame_i, raw=True)
        
        self.img.setCurrentFrameIndex(self.frame_i)
        self.img.setImage(img)
        self.framesScrollBar.setSliderPosition(self.frame_i+1)
        
        if not self.enableOverlay:
            return

        if not self.overlayButton.isChecked():
            return
        
        self.setOverlayImages(frame_i=self.frame_i)
    
    def askSelectOverlayChannel(self):
        ch_names = [
            ch for ch in self.posData.chNames 
            if ch != self.posData.user_ch_name
        ]
        if not ch_names:
            msg = widgets.myMessageBox(wrapText=False)
            msg.information(
                self, 'No channels to overlay', html_utils.paragraph(
                    'There are no other channels to overlay.'
                )
            )
            return
        # Not empty: `loadOverlayData` needs at least one channel
        selectFluo = widgets.QDialogListbox(
            'Select channel',
            'Select channel names to overlay:\n',
            ch_names, multiSelection=True, parent=self,
            allowEmptySelection=False
        )
        selectFluo.exec_()
        if selectFluo.cancel:
            return

        return selectFluo.selectedItemsText
    
    def setOverlayImages(self, frame_i=None):
        posData = self.posData
        for filename in posData.ol_data:
            chName = myutils.get_chname_from_basename(
                filename, posData.basename, remove_ext=False
            )
            if chName not in self.checkedOverlayChannels:
                continue
            
            imageItem = self.overlayLayersItems[chName][0]
            ol_img = self.parent.getOlImg(filename, frame_i=frame_i)
            imageItem.setImage(ol_img)

    def closeEvent(self, event):
        if self.button_toUncheck is not None:
            self.button_toUncheck.setChecked(False)
        self.sigClosed.emit()

    def show(self, left=None, top=None):
        _window_stacking.set_window_flags_on_top(self, Qt.Window)
        QMainWindow.show(self)
        try:
            self.framesScrollBar.setFixedHeight(self.parent.h)
        except Exception as e:
            pass
        try:
            self.zSliceScrollBar.setFixedHeight(self.parent.h)
        except Exception as e:
            pass
        
        try:
            self.img.alphaScrollbar.setFixedHeight(self.parent.h)
        except Exception as e:
            pass
        if left is not None and top is not None:
            self.setGeometry(left, top, 850, 800)

class TreeSelectorDialog(QBaseDialog):
    sigItemDoubleClicked = Signal(object)

    def __init__(
            self, title='Tree selector', infoTxt='', parent=None,
            multiSelection=True, widthFactor=None, heightFactor=None,
            expandOnDoubleClick=False, isTopLevelSelectable=True,
            allItemsExpanded=True, allowNoSelection=True
        ):
        super().__init__(parent)

        self.setWindowTitle(title)
        
        self.cancel = True
        self.widthFactor = widthFactor
        self.heightFactor = heightFactor
        self.allItemsExpanded = allItemsExpanded
        self.mainLayout = QVBoxLayout()
        self._isTopLevelSelectable = isTopLevelSelectable
        self.allowNoSelection = allowNoSelection

        if infoTxt:
            self.mainLayout.addWidget(QLabel(html_utils.paragraph(infoTxt)))
        
        self.treeWidget = widgets.TreeWidget(multiSelection=multiSelection)
        self.treeWidget.setExpandsOnDoubleClick(expandOnDoubleClick)
        self.treeWidget.setHeaderHidden(True)
        self.mainLayout.addWidget(self.treeWidget)

        buttonsLayout = widgets.CancelOkButtonsLayout()

        buttonsLayout.okButton.clicked.connect(self.ok_cb)
        buttonsLayout.cancelButton.clicked.connect(self.close)

        self.mainLayout.addSpacing(20)
        self.mainLayout.addLayout(buttonsLayout)

        self.buttonsLayout = buttonsLayout

        self.setLayout(self.mainLayout)

        self.treeWidget.itemClicked.connect(self.onItemClicked)
        self.treeWidget.itemDoubleClicked.connect(self.onItemDoubleClicked)
    
    def onItemDoubleClicked(self, item):
        self.sigItemDoubleClicked.emit(item)
    
    def onItemClicked(self, item):
        if self._isTopLevelSelectable:
            return
        if item.parent() is None:
            item.setSelected(False)
        
    def addTree(self, tree: dict):
        for topLevel, children in tree.items():
            topLevelItem = widgets.TreeWidgetItem(self.treeWidget)
            topLevelItem.setText(0, topLevel)
            self.treeWidget.addTopLevelItem(topLevelItem)
            childrenItems = [widgets.TreeWidgetItem([c]) for c in children]
            topLevelItem.addChildren(childrenItems)
            if not self.allItemsExpanded:
                continue
            topLevelItem.setExpanded(True)
    
    def resizeVertical(self):
        if not self.isVisible():
            self.show()

        currentTreeWidgetHeight = self.treeWidget.height()
        treeWidgetHeight = 0
        for i in range(self.treeWidget.topLevelItemCount()):
            topLevelItem = self.treeWidget.topLevelItem(i)
            rect = self.treeWidget.visualItemRect(topLevelItem)
            treeWidgetHeight += rect.height()
            for j in range(topLevelItem.childCount()):
                childItem = topLevelItem.child(j)
                rect = self.treeWidget.visualItemRect(childItem)
                treeWidgetHeight += rect.height()
        
        deltaHeight = treeWidgetHeight - currentTreeWidgetHeight + 10
        self.resize(self.width(), self.height() + deltaHeight)
        self.move(self.x(), 20)
    
    def setCurrentItem(self, itemText: dict):
        if not itemText:
            return
        for i in range(self.treeWidget.topLevelItemCount()):
            topLevelItem = self.treeWidget.topLevelItem(i)
            topLevelName = topLevelItem.text(0)
            childText = itemText.get(topLevelName)
            if childText is None:
                continue
            for j in range(topLevelItem.childCount()):
                childItem = topLevelItem.child(j)
                childItemText = childItem.text(0)
                if childItemText == childText:
                    childItem.setSelected(True)
                    topLevelItem.setExpanded(True)
                    self.treeWidget.scrollToItem(topLevelItem)
                    break
    
    def selectedItems(self):
        self._selectedItems = {}
        for i in range(self.treeWidget.topLevelItemCount()):
            topLevelItem = self.treeWidget.topLevelItem(i)
            topLevelName = topLevelItem.text(0)
            for j in range(topLevelItem.childCount()):
                childItem = topLevelItem.child(j)
                if not childItem.isSelected():
                    continue
                if topLevelName not in self._selectedItems:
                    self._selectedItems[topLevelName] = [childItem.text(0)]
                else:
                    self._selectedItems[topLevelName].append(childItem.text(0))
        return self._selectedItems

    def warnSelectionIsEmpty(self):
        txt = html_utils.paragraph("""
            You did not select anything :(.<br><br>
            Please press <code>Cancel</code> to exit without selecting items. 
            Thanks! 
        """)
        msg = widgets.myMessageBox(wrapText=False)
        msg.warning(self, 'Selection is empty', txt)
    
    def ok_cb(self):
        if not self.allowNoSelection and not self.selectedItems():
            self.warnSelectionIsEmpty()
            return
        self.cancel = False
        self.close()
    
    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self.widthFactor is not None:
            self.resize(int(self.width()*self.widthFactor), self.height())
        if self.heightFactor is not None:
            self.resize(self.width(), int(self.height()*self.heightFactor))

class TreesSelectorDialog(QBaseDialog):
    def __init__(
            self, trees, groupsDescr=None, title='Trees selector', 
            infoTxt='', parent=None
        ):
        super().__init__(parent)

        self.setWindowTitle(title)
        
        self.cancel = True
        self.mainLayout = QVBoxLayout()

        if infoTxt:
            self.mainLayout.addWidget(QLabel(html_utils.paragraph(infoTxt)))

        self.treeWidgets = {}
        self.setLayout(self.mainLayout)
    
        createdGroupLayouts = {}
        for treeName, tree in trees.items():
            if groupsDescr is None:
                groupName = ''
            else:
                groupName = groupsDescr.get(treeName, 'Group info missing')
            groupLayout = createdGroupLayouts.get(groupName, None)
            if groupLayout is None:
                self.mainLayout.addWidget(QLabel(html_utils.paragraph(groupName)))
                groupBox = QGroupBox()
                self.mainLayout.addWidget(groupBox)
                groupLayout = QVBoxLayout()
                groupBox.setLayout(groupLayout)
                createdGroupLayouts[groupName] = groupLayout
            else:
                groupLayout.addSpacing(10)
            groupLayout.addWidget(QLabel(html_utils.paragraph(treeName)))
            treeWidget = widgets.TreeWidget(multiSelection=True)
            treeWidget.setHeaderHidden(True)
            for topLevel, children in tree.items():
                topLevelItem = widgets.TreeWidgetItem(treeWidget)
                topLevelItem.setText(0, topLevel)
                treeWidget.addTopLevelItem(topLevelItem)
                childrenItems = [widgets.TreeWidgetItem([c]) for c in children]
                topLevelItem.addChildren(childrenItems)
                topLevelItem.setExpanded(True)
            self.treeWidgets[treeName] = treeWidget
            groupLayout.addWidget(treeWidget)
            self.mainLayout.addSpacing(20)
        
        buttonsLayout = widgets.CancelOkButtonsLayout()

        buttonsLayout.okButton.clicked.connect(self.ok_cb)
        buttonsLayout.cancelButton.clicked.connect(self.close)

        self.mainLayout.addSpacing(10)
        self.mainLayout.addLayout(buttonsLayout)
    
    def ok_cb(self):
        self.cancel = False
        self.selectedItems = {}
        for treeName, treeWidget in self.treeWidgets.items():
            for i in range(treeWidget.topLevelItemCount()):
                topLevelItem = treeWidget.topLevelItem(i)
                for j in range(topLevelItem.childCount()):
                    childItem = topLevelItem.child(j)
                    if not childItem.isSelected():
                        continue
                    if treeName not in self.selectedItems:
                        self.selectedItems[treeName] = [childItem.text(0)]
                    else:
                        self.selectedItems[treeName].append(childItem.text(0))
        self.close()


class MultiListSelector(QBaseDialog):
    def __init__(
            self, lists: dict, groupsDescr: dict=None, 
            title='Lists selector', infoTxt='', parent=None
        ):
        super().__init__(parent)

        self.setWindowTitle(title)
        
        self.cancel = True
        mainLayout = QVBoxLayout()

        if infoTxt:
            mainLayout.addWidget(QLabel(html_utils.paragraph(infoTxt)))

        self.listWidgets = {}
        createdGroupLayouts = {}
        for listName, listItems in lists.items():
            if groupsDescr is None:
                groupName = ''
            else:
                groupName = groupsDescr.get(listName, 'Group info missing')
            groupLayout = createdGroupLayouts.get(listName, None)
            if groupLayout is None:
                mainLayout.addWidget(QLabel(html_utils.paragraph(groupName)))
                groupBox = QGroupBox()
                mainLayout.addWidget(groupBox)
                groupLayout = QVBoxLayout()
                groupBox.setLayout(groupLayout)
                createdGroupLayouts[groupName] = groupLayout
            else:
                groupLayout.addSpacing(10)
            groupLayout.addWidget(QLabel(html_utils.paragraph(listName)))
            listWidget = widgets.listWidget()
            listWidget.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
            listWidget.addItems(listItems)
            groupLayout.addWidget(listWidget)
            mainLayout.addSpacing(20)
            self.listWidgets[listName] = listWidget
        
        buttonsLayout = widgets.CancelOkButtonsLayout()

        buttonsLayout.okButton.clicked.connect(self.ok_cb)
        buttonsLayout.cancelButton.clicked.connect(self.close)

        mainLayout.addSpacing(10)
        mainLayout.addLayout(buttonsLayout)

        self.setLayout(mainLayout)
    
    def ok_cb(self):
        self.cancel = False
        self.selectedItems = {}
        for listName, listWidget in self.listWidgets.items():
            if not listWidget.selectedItems():
                continue
            self.selectedItems[listName] = [
                item.text() for item in listWidget.selectedItems()
            ]
        self.close()

class selectPositionsMultiExp(QBaseDialog):
    def __init__(self, expPaths: dict, infoPaths: dict=None, parent=None):
        super().__init__(parent=parent)

        self.expPaths = expPaths
        self.cancel = True

        mainLayout = QVBoxLayout()

        self.setWindowTitle('Select Positions to process')

        infoTxt = html_utils.paragraph(
            'Select one or more Positions to process<br><br>'
            '<code>Click</code> on experiment path <i>to select all positions</i><br>'
            '<code>Ctrl+Click</code> <i>to select multiple items</i><br>'
            '<code>Shift+Click</code> <i>to select a range of items</i><br>',
            center=True
        )
        infoLabel = QLabel(infoTxt)

        self.treeWidget = QTreeWidget()
        self.treeWidget.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection
        )
        self.treeWidget.setHeaderHidden(True)
        self.treeWidget.setFont(fonts.font)
        for exp_path, positions in expPaths.items():
            pathLevels = exp_path.split(os.sep)
            posFoldersInfo = None
            if infoPaths is not None:
                posFoldersInfo = infoPaths.get(exp_path)
            if len(pathLevels) > 4:
                itemText = os.path.join(*pathLevels[-4:])
                itemText = f'...{itemText}'
            else:
                itemText = exp_path
            exp_path_item = QTreeWidgetItem([itemText])
            exp_path_item.setToolTip(0, exp_path)
            exp_path_item.full_path = exp_path
            self.treeWidget.addTopLevelItem(exp_path_item)
            postions_items = []
            for pos in positions:
                if posFoldersInfo is not None:
                    status = posFoldersInfo.get(pos, '')
                else:
                    status = ''
                pos_item_text = f'{pos}{status}'
                pos_item = QTreeWidgetItem(exp_path_item, [pos_item_text])
                pos_item.posFoldername = pos
                postions_items.append(pos_item)
            exp_path_item.addChildren(postions_items)
            exp_path_item.setExpanded(True)

        self.treeWidget.itemClicked.connect(self.selectAllChildren)

        buttonsLayout = QHBoxLayout()
        cancelButton = widgets.cancelPushButton('Cancel')
        okButton = widgets.okPushButton(' Ok ')

        buttonsLayout.addStretch(1)
        buttonsLayout.addWidget(cancelButton)
        buttonsLayout.addSpacing(20)
        buttonsLayout.addWidget(okButton)

        okButton.clicked.connect(self.ok_cb)
        cancelButton.clicked.connect(self.close)

        mainLayout.addWidget(infoLabel, alignment=Qt.AlignCenter)
        mainLayout.addWidget(self.treeWidget)
        mainLayout.addSpacing(20)
        mainLayout.addLayout(buttonsLayout)

        self.setLayout(mainLayout)

        self.setStyleSheet(TREEWIDGET_STYLESHEET)

    def selectAllChildren(self, item, col):
        if item.parent() is not None:
            return

        for i in range(item.childCount()):
            item.child(i).setSelected(True)

    def ok_cb(self):
        if not self.treeWidget.selectedItems():
            msg = widgets.myMessageBox(wrapText=False)
            txt = 'You did not select any experiment/Position folder!'
            msg.warning(self, 'Empty selection!', html_utils.paragraph(txt))
            return

        self.cancel = False
        self.selectedPaths = {}
        for item in self.treeWidget.selectedItems():
            if item.parent() is None:
                continue
            parent = item.parent()
            exp_path = parent.full_path
            pos_folder = item.posFoldername
            if exp_path not in self.selectedPaths:
                self.selectedPaths[exp_path] = []
            self.selectedPaths[exp_path].append(pos_folder)

        self.close()

    def showEvent(self, event):
        self.resize(int(self.width()*2), self.height())


class editCcaTableWidget(QDialog):
    sigApplyChangesFutureFrames = Signal(object, int)
    
    def __init__(
            self, cca_df, SizeT, title='Edit cell cycle annotations', 
            parent=None, current_frame_i=0
        ):
        self.inputCca_df = cca_df
        self.cancel = True
        self.SizeT = SizeT
        self.cca_df = None
        self.current_frame_i = current_frame_i

        super().__init__(parent)
        self.setWindowTitle(title)

        _window_stacking.set_window_flags_on_top(self, Qt.Window)

        # Layouts
        mainLayout = QVBoxLayout()
        headerLayout = QGridLayout()
        tableLayout = QGridLayout()
        buttonsLayout = QHBoxLayout()
        self.scrollArea = QScrollArea()
        self.viewBox = QWidget()

        # Header labels
        col = 0
        row = 0
        IDsLabel = QLabel('Cell ID')
        AC = Qt.AlignCenter
        IDsLabel.setAlignment(AC)
        headerLayout.addWidget(IDsLabel, 0, col, alignment=AC)

        col += 1
        ccsLabel = QLabel('Cell cycle stage')
        ccsLabel.setAlignment(Qt.AlignCenter)
        headerLayout.addWidget(ccsLabel, 0, col, alignment=AC)

        col += 1
        relIDLabel = QLabel('Relative ID')
        relIDLabel.setAlignment(Qt.AlignCenter)
        headerLayout.addWidget(relIDLabel, 0, col, alignment=AC)

        col += 1
        genNumLabel = QLabel('Generation number')
        genNumLabel.setAlignment(Qt.AlignCenter)
        headerLayout.addWidget(genNumLabel, 0, col, alignment=AC)
        genNumColWidth = genNumLabel.sizeHint().width()

        col += 1
        relationshipLabel = QLabel('Relationship')
        relationshipLabel.setAlignment(Qt.AlignCenter)
        headerLayout.addWidget(relationshipLabel, 0, col, alignment=AC)

        col += 1
        emergFrameLabel = QLabel('Emerging frame num.')
        emergFrameLabel.setAlignment(Qt.AlignCenter)
        headerLayout.addWidget(emergFrameLabel, 0, col, alignment=AC)

        col += 1
        divitionFrameLabel = QLabel('Division frame num.')
        divitionFrameLabel.setAlignment(Qt.AlignCenter)
        headerLayout.addWidget(divitionFrameLabel, 0, col, alignment=AC)

        col += 1
        historyKnownLabel = QLabel('Is history known?')
        historyKnownLabel.setAlignment(Qt.AlignCenter)
        headerLayout.addWidget(historyKnownLabel, 0, col, alignment=AC)
        
        self.headerLayout = headerLayout

        tableLayout.setHorizontalSpacing(20)
        self.tableLayout = tableLayout

        # Add buttons
        cancelButton = widgets.cancelPushButton('Cancel')
        moreInfoButton = widgets.helpPushButton('More info...')
        moreInfoButton.setIcon(QIcon(':info.svg'))
        applyToFutureFramesbutton = widgets.futurePushButton(
            'Apply changes to future frames...'
        )
        okButton = widgets.okPushButton('Ok')

        buttonsLayout.addStretch(1)
        buttonsLayout.addWidget(cancelButton)
        buttonsLayout.addSpacing(20)
        buttonsLayout.addWidget(moreInfoButton)
        buttonsLayout.addWidget(applyToFutureFramesbutton)
        buttonsLayout.addWidget(okButton)

        # Scroll area properties
        self.scrollArea.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.scrollArea.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.scrollArea.setFrameStyle(QFrame.Shape.NoFrame)
        self.scrollArea.setWidgetResizable(True)

        # Add layouts
        self.viewBox.setLayout(tableLayout)
        self.scrollArea.setWidget(self.viewBox)
        mainLayout.addLayout(headerLayout)
        mainLayout.addWidget(self.scrollArea)
        mainLayout.addSpacing(20)
        mainLayout.addLayout(buttonsLayout)

        # Populate table Layout
        IDs = cca_df.index
        self.IDs = IDs.to_list()
        relIDsOptions = [str(ID) for ID in IDs]
        relIDsOptions.insert(0, '-1')
        self.IDlabels = []
        self.ccsComboBoxes = []
        self.genNumSpinBoxes = []
        self.relIDComboBoxes = []
        self.relationshipComboBoxes = []
        self.emergFrameSpinBoxes = []
        self.divisFrameSpinBoxes = []
        self.emergFrameSpinPrevValues = []
        self.divisFrameSpinPrevValues = []
        self.historyKnownCheckBoxes = []
        for row, ID in enumerate(IDs):
            col = 0
            IDlabel = QLabel(f'{ID}')
            IDlabel.setAlignment(Qt.AlignCenter)
            tableLayout.addWidget(IDlabel, row+1, col, alignment=AC)
            self.IDlabels.append(IDlabel)

            col += 1
            ccsComboBox = QComboBox()
            ccsComboBox.setFocusPolicy(Qt.StrongFocus)
            ccsComboBox.installEventFilter(self)
            ccsComboBox.addItems(['G1', 'S/G2/M'])
            ccsValue = cca_df.at[ID, 'cell_cycle_stage']
            if ccsValue == 'S':
                ccsValue = 'S/G2/M'
            
            try:
                ccsComboBox.setCurrentText(ccsValue)
            except Exception as err:
                printl(ccsValue)
                printl(cca_df)
                raise err
            tableLayout.addWidget(ccsComboBox, row+1, col, alignment=AC)
            self.ccsComboBoxes.append(ccsComboBox)
            ccsComboBox.activated.connect(self.clearComboboxFocus)

            col += 1
            relIDComboBox = QComboBox()
            relIDComboBox.setFocusPolicy(Qt.StrongFocus)
            relIDComboBox.installEventFilter(self)
            relIDComboBox.addItems(relIDsOptions)
            relIDComboBox.setCurrentText(str(cca_df.at[ID, 'relative_ID']))
            tableLayout.addWidget(relIDComboBox, row+1, col)
            self.relIDComboBoxes.append(relIDComboBox)
            relIDComboBox.currentIndexChanged.connect(self.setRelID)
            relIDComboBox.activated.connect(self.clearComboboxFocus)

            col += 1
            genNumSpinBox = widgets.SpinBox()
            genNumSpinBox.setFocusPolicy(Qt.StrongFocus)
            genNumSpinBox.installEventFilter(self)
            genNumSpinBox.setValue(2)
            genNumSpinBox.setMaximum(2147483647)
            genNumSpinBox.setAlignment(Qt.AlignCenter)
            genNumSpinBox.setFixedWidth(int(genNumColWidth*2/3))
            genNumSpinBox.setValue(int(cca_df.at[ID, 'generation_num']))
            tableLayout.addWidget(genNumSpinBox, row+1, col, alignment=AC)
            self.genNumSpinBoxes.append(genNumSpinBox)

            col += 1
            relationshipComboBox = QComboBox()
            relationshipComboBox.setFocusPolicy(Qt.StrongFocus)
            relationshipComboBox.installEventFilter(self)
            relationshipComboBox.addItems(['mother', 'bud'])
            relationshipComboBox.setCurrentText(
                str(cca_df.at[ID, 'relationship'])
            )
            tableLayout.addWidget(relationshipComboBox, row+1, col)
            self.relationshipComboBoxes.append(relationshipComboBox)
            relationshipComboBox.currentIndexChanged.connect(
                                                self.relationshipChanged_cb)
            relationshipComboBox.activated.connect(self.clearComboboxFocus)

            col += 1
            emergFrameSpinBox = widgets.SpinBox()
            emergFrameSpinBox.setFocusPolicy(Qt.StrongFocus)
            emergFrameSpinBox.installEventFilter(self)
            emergFrameSpinBox.setMaximum(SizeT)
            emergFrameSpinBox.setMinimum(-1)
            emergFrameSpinBox.setValue(-1)
            emergFrameSpinBox.setAlignment(Qt.AlignCenter)
            emergFrameSpinBox.setFixedWidth(int(genNumColWidth*2/3))
            emergFrame_i = cca_df.at[ID, 'emerg_frame_i']
            val = emergFrame_i+1 if emergFrame_i>=0 else -1
            emergFrameSpinBox.setValue(val)
            tableLayout.addWidget(emergFrameSpinBox, row+1, col, alignment=AC)
            self.emergFrameSpinBoxes.append(emergFrameSpinBox)
            self.emergFrameSpinPrevValues.append(emergFrameSpinBox.value())
            emergFrameSpinBox.valueChanged.connect(self.skip0emergFrame)


            col += 1
            divisFrameSpinBox = widgets.SpinBox()
            divisFrameSpinBox.setFocusPolicy(Qt.StrongFocus)
            divisFrameSpinBox.installEventFilter(self)
            divisFrameSpinBox.setMinimum(-1)
            divisFrameSpinBox.setMaximum(SizeT)
            divisFrameSpinBox.setValue(-1)
            divisFrameSpinBox.setAlignment(Qt.AlignCenter)
            divisFrameSpinBox.setFixedWidth(int(genNumColWidth*2/3))
            divisFrame_i = int(cca_df.at[ID, 'division_frame_i'])
            val = divisFrame_i+1 if divisFrame_i>=0 else -1
            divisFrameSpinBox.setValue(val)
            tableLayout.addWidget(divisFrameSpinBox, row+1, col, alignment=AC)
            self.divisFrameSpinBoxes.append(divisFrameSpinBox)
            self.divisFrameSpinPrevValues.append(divisFrameSpinBox.value())
            divisFrameSpinBox.valueChanged.connect(self.skip0divisFrame)

            col += 1
            HistoryCheckBox = QCheckBox()
            HistoryCheckBox.setChecked(bool(cca_df.at[ID, 'is_history_known']))
            tableLayout.addWidget(HistoryCheckBox, row+1, col, alignment=AC)
            self.historyKnownCheckBoxes.append(HistoryCheckBox)

        self.setLayout(mainLayout)

        # Connect to events
        okButton.clicked.connect(self.ok_cb)
        cancelButton.clicked.connect(self.cancel_cb)
        moreInfoButton.clicked.connect(self.moreInfo)
        applyToFutureFramesbutton.clicked.connect(self.applyToFutureFrames)

        # self.setModal(True)
    
    def getChanges(self):
        newCcaDf = self.getCca_df()
        changes = {}
        for row in newCcaDf.itertuples():
            ID = row.Index
            for col in newCcaDf.columns:
                inputValue = self.inputCca_df.at[ID, col]
                newValue = getattr(row, col)
                if newValue == inputValue:
                    continue
                
                if ID not in changes:
                    changes[ID] = {col: (inputValue, newValue)}
                else:
                    changes[ID][col] = (inputValue, newValue)
        return changes

    def applyToFutureFrames(self):        
        txt = 'Enter <b>up to which frame number</b> you want to apply the changes<br>'
        win = NumericEntryDialog(
            title='Stop frame', 
            instructions=txt, 
            parent=self, 
            minValue=1, 
            maxValue=self.SizeT, 
            currentValue=self.current_frame_i+1
        )
        win.exec_()
        if win.cancel:
            return
        
        stop_frame_n = win.value
        changes = self.getChanges()
        changes_format = myutils.format_cca_manual_changes(changes)
        detailsText = (
            f'Changes that will be applied from frame n. {self.current_frame_i+1}'
            f' to frame n. {stop_frame_n}:\n\n{changes_format}'
        )
        txt = html_utils.paragraph("""
Use this feature with <b>caution</b>!<br><br>
Before propagating to future frames <b>carefully inspect what changes</b> 
will be applied (see below).<br><br>
""")
        msg = widgets.myMessageBox(wrapText=False)
        msg.setDetailedText(detailsText, visible=True)
        msg.warning(
            self, 'Caution!', txt, buttonsTexts=('Yes, I am sure', 'Cancel')
        )
        if msg.cancel:
            return
        
        self.sigApplyChangesFutureFrames.emit(changes, stop_frame_n)     
    
    def moreInfo(self, checked=True):
        desc = myutils.get_cca_colname_desc()
        msg = widgets.myMessageBox(parent=self)
        msg.setWindowTitle('Cell cycle annotations info')
        msg.setWidth(400)
        msg.setIcon()
        for col, txt in desc.items():
            msg.addText(html_utils.paragraph(f'<b>{col}</b>: {txt}'))
        msg.addButton('  Ok  ')
        msg.exec_()

    def setRelID(self, itemIndex):
        idx = self.relIDComboBoxes.index(self.sender())
        relID = self.sender().currentText()
        IDofRelID = self.IDs[idx]
        relIDidx = self.IDs.index(int(relID))
        relIDComboBox = self.relIDComboBoxes[relIDidx]
        relIDComboBox.setCurrentText(str(IDofRelID))

    def skip0emergFrame(self, value):
        idx = self.emergFrameSpinBoxes.index(self.sender())
        prevVal = self.emergFrameSpinPrevValues[idx]
        if value == 0 and value > prevVal:
            self.sender().setValue(1)
            self.emergFrameSpinPrevValues[idx] = 1
        elif value == 0 and value < prevVal:
            self.sender().setValue(-1)
            self.emergFrameSpinPrevValues[idx] = -1

    def skip0divisFrame(self, value):
        idx = self.divisFrameSpinBoxes.index(self.sender())
        prevVal = self.divisFrameSpinPrevValues[idx]
        if value == 0 and value > prevVal:
            self.sender().setValue(1)
            self.divisFrameSpinPrevValues[idx] = 1
        elif value == 0 and value < prevVal:
            self.sender().setValue(-1)
            self.divisFrameSpinPrevValues[idx] = -1

    def relationshipChanged_cb(self, itemIndex):
        idx = self.relationshipComboBoxes.index(self.sender())
        ccs = self.sender().currentText()
        if ccs == 'bud':
            self.ccsComboBoxes[idx].setCurrentText('S/G2/M')
            self.genNumSpinBoxes[idx].setValue(0)

    def getCca_df(self):
        ccsValues = [var.currentText() for var in self.ccsComboBoxes]
        ccsValues = [val if val=='G1' else 'S' for val in ccsValues]
        genNumValues = [var.value() for var in self.genNumSpinBoxes]
        relIDValues = [int(var.currentText()) for var in self.relIDComboBoxes]
        relatValues = [var.currentText() for var in self.relationshipComboBoxes]
        emergFrameValues = [
            var.value()-1 if var.value()>0 else -1
            for var in self.emergFrameSpinBoxes
        ]
        divisFrameValues = [
            var.value()-1 if var.value()>0 else -1
            for var in self.divisFrameSpinBoxes
        ]
        historyValues = [
            var.isChecked() for var in self.historyKnownCheckBoxes
        ]
        check_rel = [ID == relID for ID, relID in zip(self.IDs, relIDValues)]
        
        # Buds in S phase must have 0 as number of cycles
        check_buds_S = [
            ccs=='S' and rel_ship=='bud' and not numc==0
            for ccs, rel_ship, numc
            in zip(ccsValues, relatValues, genNumValues)
        ]
        
        # Mother cells must have at least 1 as number of cycles if history known
        check_mothers = [
            rel_ship=='mother' and not numc>=1
            if is_history_known else False
            for rel_ship, numc, is_history_known
            in zip(relatValues, genNumValues, historyValues)
        ]
        
        # Buds cannot be in G1
        check_buds_G1 = [
            ccs=='G1' and rel_ship=='bud' for ccs, rel_ship
            in zip(ccsValues, relatValues)
        ]
        
        # The number of cells in S phase must be half mothers and half buds
        num_moth_S = len([
            0 for ccs, rel_ship in zip(ccsValues, relatValues)
            if ccs=='S' and rel_ship=='mother'
        ])
        num_bud_S = len([
            0 for ccs, rel_ship in zip(ccsValues, relatValues)
            if ccs=='S' and rel_ship=='bud'
        ])
        
        # Cells in S phase cannot have -1 as relative's ID
        check_relID_S = [
            ccs=='S' and relID==-1
            for ccs, relID in zip(ccsValues, relIDValues)
        ]
        
        # Mother cells with unknown history at emergence is recommended to have
        # generation number = 2 (easier downstream analysis)
        check_unknown_mothers = [
            rel_ship=='mother' and not is_history_known and gen_num!=2
            and (emerg_frame_i == self.current_frame_i or self.current_frame_i==0)
            for rel_ship, is_history_known, gen_num, emerg_frame_i
            in zip(relatValues, historyValues, genNumValues, emergFrameValues)
        ]
        
        if any(check_rel):
            msg = widgets.myMessageBox(wrapText=False)
            txt = html_utils.paragraph(""" 
                Some cells are mother or bud of itself!<br><br>
                Make sure that the relative ID is different from the Cell ID.
            """)
            msg.critical(self, 'Some IDs are equal to relative ID', txt)
            return None
        elif any(check_unknown_mothers):
            txt = html_utils.paragraph("""
                We recommend to set <b>generation number to 2 for mother cells 
                with unknown history<br>
                that just appeared</b> (i.e., first cell cycle in the video).<br><br>
                While it is allowed to insert any number, knowing that these 
                cells start at generation number 2<br>
                <b>makes downstream analysis easier</b>.<br><br>
                What do you want to do?
            """)
            correctButton = widgets.editPushButton(' Fine, let me correct. ')
            keepButton = widgets.WarningButton(
                ' Keep the generation number that I chose. '
            )
            buttonsTexts = (correctButton, keepButton)
            msg = widgets.myMessageBox(wrapText=False, showCentered=False)
            msg.warning(self, 'Recommendation', txt, buttonsTexts=buttonsTexts)
            if msg.cancel or msg.clickedButton == correctButton:
                return None
        elif any(check_buds_S):
            msg = widgets.myMessageBox(wrapText=False)
            title = (
                'Bud in S/G2/M not in 0 Generation number'
            )
            txt = html_utils.paragraph(
                'Some buds '
                'in S phase do not have 0 as Generation number!<br>'
                'Buds in S phase must have 0 as "Generation number"'
            )
            msg.critical(self, title, txt)
            return None
        elif any(check_mothers):
            msg = widgets.myMessageBox(wrapText=False)
            title = (
                'Mother not in >=1 Generation number'
            )
            txt = html_utils.paragraph(
                'Some mother cells do not have >=1 as "Generation number"!<br>'
                'Mothers MUST have >1 "Generation number"'
            )
            msg.critical(self, title, txt)
            return None
        elif any(check_buds_G1):
            msg = widgets.myMessageBox(wrapText=False)
            title = (
                'Buds in G1!'
            )
            txt = html_utils.paragraph(
                'Some buds are in G1 phase!<br><br>'
                'Buds MUST be in S/G2/M phase'
            )
            msg.critical(self, title, txt)
            return None
        elif num_moth_S != num_bud_S:
            msg = widgets.myMessageBox(wrapText=False)
            title = (
                'Number of mothers-buds mismatch!'
            )
            txt = html_utils.paragraph(
                f'There are {num_moth_S} mother cells in "S/G2/M" phase,'
                f'but there are {num_bud_S} bud cells.<br><br>'
                'The number of mothers and buds in "S/G2/M" '
                'phase must be equal!'
            )
            msg.critical(self, title, txt)
            return None
        elif any(check_relID_S):
            msg = widgets.myMessageBox(wrapText=False)
            title = (
                'Relative\'s ID of cells in S/G2/M = -1'
            )
            txt = html_utils.paragraph(
                'Some cells are in "S/G2/M" phase but have -1 as Relative\'s ID!<br>'
                'Cells in "S/G2/M" phase must have an existing '
                'ID as Relative\'s ID!'
            )
            msg.critical(self, title, txt)
            return None
        
        corrected_on_frame_i = self.inputCca_df['corrected_on_frame_i']
        cca_df = pd.DataFrame({
            'cell_cycle_stage': ccsValues,
            'generation_num': genNumValues,
            'relative_ID': relIDValues,
            'relationship': relatValues,
            'emerg_frame_i': emergFrameValues,
            'division_frame_i': divisFrameValues,
            'is_history_known': historyValues,
            'corrected_on_frame_i': corrected_on_frame_i,
            'will_divide': self.inputCca_df['will_divide'],
            }, index=self.IDs
        )
        cca_df.index.name = 'Cell_ID'
        
        # Add missing columns
        for column, default in base_cca_dict.items():
            if column in cca_df.columns:
                continue
            
            value = self.inputCca_df.get(column, default=default)
            cca_df[column] = value
            
        # Check that every pair of cells in S are relative of each other
        proceed = self.check_ID_rel_ID_mismatches(cca_df)
        if not proceed:
            return None
            
        d = dict.fromkeys(cca_df.select_dtypes(np.int64).columns, np.int32)
        cca_df = cca_df.astype(d)
        return cca_df

    def check_ID_rel_ID_mismatches(self, cca_df):
        ID_rel_ID_mismatches = []
        for row in cca_df.itertuples():
            if row.cell_cycle_stage == 'G1':
                continue
            
            ID = row.Index
            relID = row.relative_ID
            relID_of_relID = cca_df.at[relID, 'relative_ID']
            
            if relID_of_relID != ID:
                ID_rel_ID_mismatches.append((ID, relID, relID_of_relID))
        
        if not ID_rel_ID_mismatches:
            return True
        
        items = [
            f'Cell ID {ID} has relative ID = {relID}, '
            f'while cell ID {relID} has relative ID = {relID_of_relID}'
            for ID, relID, relID_of_relID in ID_rel_ID_mismatches
        ]
        title = '`ID-relative_ID` mismatches'
        txt = html_utils.paragraph(
            f'`ID-relative_ID` mismatches:'
            f'{html_utils.to_list(items)}'
        )
        msg = widgets.myMessageBox(wrapText=False)
        msg.critical(self, title, txt)
        return False
    
    def ok_cb(self, checked):
        cca_df = self.getCca_df()
        if cca_df is None:
            return
        self.cca_df = cca_df
        self.cancel = False
        self.close()

    def cancel_cb(self, checked):
        self.cancel = True
        self.close()

    def exec_(self):
        self.show(block=True)

    def show(self, block=False):
        _window_stacking.set_window_flags_on_top(self, Qt.Window)
        super().show()
        ncols = self.tableLayout.columnCount()
        maxLabelWidth = max([
            self.headerLayout.itemAt(j).widget().sizeHint().width()
            for j in range(ncols)
        ])
        minWidth = (maxLabelWidth+5)*ncols
        self.setMinimumWidth(minWidth)
        if block:
            self.loop = QEventLoop()
            self.loop.exec_()

    def eventFilter(self, object, event):
        # Disable wheel scroll on widgets to allow scroll only on scrollarea
        if event.type() == QEvent.Type.Wheel:
            event.ignore()
            return True
        return False

    def clearComboboxFocus(self):
        self.sender().clearFocus()

    def closeEvent(self, event):
        if hasattr(self, 'loop'):
            self.loop.exit()
       
class askStopFrameSegm(QDialog):
    def __init__(
            self, user_ch_file_paths, user_ch_name, parent=None
        ):
        self.parent = parent
        self.cancel = True

        super().__init__(parent)
        self.setWindowTitle('Enter stop frame')

        self.visualizeWindows = []

        mainLayout = QVBoxLayout()
        buttonsLayout = QHBoxLayout()

        # Message
        infoTxt = html_utils.paragraph("""
            Enter a <b>stop frame number</b> when to stop 
            segmentation for each Position loaded:
        """)
        infoLabel = QLabel(infoTxt, self)
        infoLabel.setAlignment(Qt.AlignCenter)
        # padding: top, left, bottom, right
        infoLabel.setStyleSheet("padding:0px 0px 8px 0px;")

        self.dataDict = {}

        exp_path_pos_mapper = path.get_exp_path_pos_foldernames_mapper(
            user_ch_file_paths
        )

        columnsLayout = QHBoxLayout()
        mainScrollArea = widgets.ScrollArea()
        mainScrollAreaWidget = QWidget()
        mainScrollAreaWidget.setLayout(columnsLayout)
        mainScrollArea.setWidget(mainScrollAreaWidget)
        self.mainScrollArea = mainScrollArea

        # Form layout widget
        self.spinBoxes = []
        self.tab_idx = 0
        iter_items = exp_path_pos_mapper.items()
        self.groupboxScrollAreas = []
        
        for col, (exp_path, pos_folders_files) in enumerate(iter_items):
            groupboxScrollArea = widgets.ScrollArea()
            self.groupboxScrollAreas.append(groupboxScrollArea)
            groupbox = QGroupBox()
            groupbox.setCheckable(False)
            groupbox.setToolTip(exp_path)
            groupboxLayout = QFormLayout()
            groupbox.setLayout(groupboxLayout)
            groupboxScrollArea.setWidget(groupbox)
            columnsLayout.addWidget(groupboxScrollArea)
            pos_folders = pos_folders_files['pos_foldernames']
            filenames = pos_folders_files['filenames']
            for i, pos_foldername in enumerate(pos_folders):
                img_filename = filenames[i]
                images_path = os.path.join(exp_path, pos_foldername, 'Images')
                img_path = os.path.join(images_path, img_filename)
                spinBox = widgets.SpinBox()
                spinBox.sigTabEvent.connect(self.keyTabEventSpinbox)
                posData = load.loadData(img_path, user_ch_name, QParent=parent)
                posData.getBasenameAndChNames(qparent=self)
                posData.buildPaths()
                posData.loadOtherFiles(
                    load_segm_data=False,
                    load_metadata=True,
                    loadSegmInfo=True,
                )
                spinBox.setMaximum(posData.SizeT)
                stopFrameNum = posData.readLastUsedStopFrameNumber()
                if stopFrameNum is None:
                    spinBox.setValue(posData.SizeT)
                else:
                    spinBox.setValue(stopFrameNum)
                spinBox.setAlignment(Qt.AlignCenter)
                visualizeButton = widgets.viewPushButton('Visualize')
                visualizeButton.clicked.connect(self.visualize_cb)
                formLabel = QLabel(html_utils.paragraph(f'{pos_foldername}  '))
                layout = QHBoxLayout()
                layout.addWidget(formLabel, alignment=Qt.AlignRight)
                layout.addWidget(spinBox)
                layout.addWidget(visualizeButton)
                self.dataDict[visualizeButton] = (spinBox, posData)
                groupboxLayout.addRow(layout)
                spinBox.idx = i
                self.spinBoxes.append(spinBox)
            
            fm = QFontMetrics(self.font())
            elidedTitle = fm.elidedText(
                exp_path, Qt.ElideLeft, groupbox.sizeHint().width()
            )
            groupbox.setTitle(elidedTitle)

        mainLayout.addWidget(infoLabel, alignment=Qt.AlignCenter)
        mainLayout.addWidget(mainScrollArea)

        okButton = widgets.okPushButton('Ok')
        okButton.setShortcut(Qt.Key_Enter)

        cancelButton = widgets.cancelPushButton('Cancel')

        buttonsLayout.addStretch(1)    
        buttonsLayout.addWidget(cancelButton)
        buttonsLayout.addSpacing(20)
        buttonsLayout.addWidget(okButton)

        okButton.clicked.connect(self.ok_cb)
        cancelButton.clicked.connect(self.close)

        mainLayout.addSpacing(20)
        mainLayout.addLayout(buttonsLayout)

        self.setLayout(mainLayout)

        # # self.setModal(True)

    def keyTabEventSpinbox(self, event, sender):
        self.tab_idx += 1      
        if self.tab_idx >= len(self.spinBoxes):
            self.tab_idx = 0
        focusSpinbox = self.spinBoxes[self.tab_idx]
        focusSpinbox.setFocus()

    def saveStopFrameNumbers(self):
        for spinBox, posData in self.dataDict.values():
            posData.metadata_df.at['stop_frame_num', 'values'] = spinBox.value()
            posData.metadataToCsv()

    def ok_cb(self, event):
        self.cancel = False
        try:
            self.saveStopFrameNumbers()
        except Exception as err:
            printl(traceback.format_exc())
        self.stopFrames = [
            spinBox.value() for spinBox, posData in self.dataDict.values()
        ]
        self.close()
    
    def closeEvent(self, event):
        for window in self.visualizeWindows:
            window.close()

    def visualize_cb(self, checked=True):
        self.setDisabled(True)
        spinBox, posData = self.dataDict[self.sender()]
        print('Loading image data...')
        posData.loadImgData()
        posData.frame_i = spinBox.value()-1
        win = plot.imshow(
            posData.img_data, 
            lut='gray',
            figure_title=posData.relPath,
            block=False
        )
        self.visualizeWindows.append(win)
        self.setDisabled(False)

    def exec_(self):
        self.show(block=True)

    def show(self, block=False):
        screenSize = self.screen().size()
        maxWidth = screenSize.width() - 50
        maxHeight = screenSize.height() - 100
        width, height = 0, 0
        for scrollArea in self.groupboxScrollAreas:
            width += scrollArea.minimumWidthNoScrollbar()
            scrollAreaHeight = scrollArea.minimumHeightNoScrollbar()
            if scrollAreaHeight > height:
                height = scrollAreaHeight
        
        width += 70
        height += (
            self.sizeHint().height() 
            - self.mainScrollArea.sizeHint().height()
        )

        if width > maxWidth:
            width = maxWidth
        
        if height > maxHeight:
            height = maxHeight

        _window_stacking.set_window_flags_on_top(self, Qt.Window)
        super().show()
        self.resize(width, height)
        self.move(25, 50)
        if block:
            self.loop = QEventLoop()
            self.loop.exec_()

    def closeEvent(self, event):
        if hasattr(self, 'loop'):
            self.loop.exit()

class QLineEditDialog(QDialog):
    def __init__(
            self, title='Entry messagebox', msg='Entry value',
            defaultTxt='', parent=None, allowedValues=None,
            warnLastFrame=False, isInteger=False, isFloat=False,
            stretchEntry=True, allowEmpty=True, allowedTextEntries=None, 
            allowText=False, lastVisitedFrame=None, allowList=False
        ):
        QDialog.__init__(self, parent)

        self.loop = None
        self.cancel = True
        self.assignNewID = False
        self.allowedValues = allowedValues
        self.warnLastFrame = warnLastFrame
        self.isFloat = isFloat
        self.allowEmpty = allowEmpty
        self.isInteger = isInteger
        self.allowedTextEntries = allowedTextEntries
        self.allowText = allowText
        self.lastVisitedFrame = lastVisitedFrame
        if allowedValues and warnLastFrame:
            self.maxValue = max(allowedValues)

        self.setWindowTitle(title)

        # Layouts
        mainLayout = QVBoxLayout()
        LineEditLayout = QVBoxLayout()
        buttonsLayout = QHBoxLayout()

        # Widgets
        if not msg.startswith('<p'):
            msg = html_utils.paragraph(msg, center=True)
        msg = QLabel(msg)
        msg.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
            | Qt.TextInteractionFlag.LinksAccessibleByMouse
        )
        msg.setOpenExternalLinks(True)
        msg.setStyleSheet("padding:0px 0px 3px 0px;")
        
        if isFloat:
            self._type = float
        elif isInteger:
            self._type = int
        else:
            self._type = str
        
        self.allowList = allowList

        if isFloat and not allowList:
            entryWidget = QDoubleSpinBox()
            if allowedValues is not None:
                _min, _max = min(allowedValues), max(allowedValues)
                entryWidget.setMinimum(_min)
                entryWidget.setMaximum(_max)
            else:
                entryWidget.setMaximum(2147483647)
            if defaultTxt:
                entryWidget.setValue(float(defaultTxt))

        elif isInteger and not allowList:
            entryWidget = QSpinBox()
            if allowedValues is not None:
                _min, _max = min(allowedValues), max(allowedValues)
                entryWidget.setMinimum(_min)
                entryWidget.setMaximum(_max)
            else:
                entryWidget.setMaximum(2147483647)
            if defaultTxt:
                entryWidget.setValue(int(defaultTxt))
        else:
            entryWidget = QLineEdit()
            entryWidget.setText(defaultTxt)
            if not self.allowText:
                entryWidget.textChanged[str].connect(self.onTextChanged)
        entryWidget.setFont(fonts.font)
        entryWidget.setAlignment(Qt.AlignCenter)

        self.entryWidget = entryWidget

        if allowedValues is not None:
            notValidLabel = QLabel()
            notValidLabel.setStyleSheet('color: red')
            notValidLabel.setFont(fonts.font)
            notValidLabel.setAlignment(Qt.AlignCenter)
            self.notValidLabel = notValidLabel

        okButton = widgets.okPushButton('Ok')
        okButton.setShortcut(Qt.Key_Enter)

        cancelButton = widgets.cancelPushButton('Cancel')

        # Events
        okButton.clicked.connect(self.ok_cb)
        cancelButton.clicked.connect(self.cancel_cb)

        # Contents margins
        buttonsLayout.setContentsMargins(0,10,0,0)

        # Add widgets to layouts
        LineEditLayout.addWidget(msg, alignment=Qt.AlignCenter)
        if stretchEntry:
            LineEditLayout.addWidget(entryWidget)
        else:
            entryLayout = QHBoxLayout()
            entryLayout.addStretch(1)
            entryLayout.addWidget(entryWidget)
            entryLayout.addStretch(1)
            entryLayout.setStretch(1,1)
            LineEditLayout.addLayout(entryLayout)
        if allowedValues is not None:
            LineEditLayout.addWidget(notValidLabel, alignment=Qt.AlignCenter)
        buttonsLayout.addStretch(1)
        buttonsLayout.addWidget(cancelButton)
        buttonsLayout.addSpacing(20)
        buttonsLayout.addWidget(okButton)
        
        self.okButton = okButton
        self.buttonsLayout = buttonsLayout

        # Add layouts
        mainLayout.addLayout(LineEditLayout)
        mainLayout.addSpacing(20)
        mainLayout.addLayout(buttonsLayout)

        self.setLayout(mainLayout)

        # self.setModal(True)
    
    def value(self):
        if self._type == str:
            return self.entryWidget.text()
        
        if (self.isFloat or self.isInteger) and not self.allowList:
            val = self.entryWidget.value()
        elif not self.allowList:
            val = int(self.entryWidget.text())
        elif self.allowList:
            caster = int if self.isInteger else float
            text = self.entryWidget.text()
            m = re.findall(POSITIVE_FLOAT_REGEX, text)
            val = [caster(val) for val in m]
        return val

    def onTextChanged(self, text):
        # Get inserted char
        idx = self.entryWidget.cursorPosition()
        if idx == 0:
            return

        newChar = text[idx-1]
        if self.allowList and (newChar==',' or newChar == ' '):
            return

        if self._type == str:
            self.entryWidget.setText(text)
            return
        
        # Allow only integers
        try:
            val = int(newChar)
            if val > np.iinfo(np.uint32).max:
                self.entryWidget.setText(str(np.iinfo(np.uint32).max))
        except Exception as e:
            text = text.replace(newChar, '')
            self.entryWidget.setText(text)
            return
        
        if self.allowedValues is not None:
            currentVal = self.value()
            if self.allowList:
                currentVal = currentVal[-1]
            if currentVal not in self.allowedValues:
                self.notValidLabel.setText(f'{currentVal} not existing!')
            else:
                self.notValidLabel.setText('')

    def warnValLessLastFrame(self, val):
        msg = widgets.myMessageBox()
        warn_txt = html_utils.paragraph(f"""
            WARNING: saving until a frame number below the last visited
            frame ({self.lastVisitedFrame}) will result in <b>LOSS of information</b>
            about any <b>edit or annotation</b> you did <b>on frames
            {val+1}-{self.lastVisitedFrame}.</b><br><br>
            Are you sure you want to proceed?
        """)
        msg.warning(
           self, 'WARNING: Potential loss of information', warn_txt, 
           buttonsTexts=('Cancel', 'Yes, I am sure.')
        )
        return msg.cancel

    def warnValMoreLastVisitedFrame(self, val):
        msg = widgets.myMessageBox()
        warn_txt = html_utils.paragraph(f"""
            The <b>last visited/validated frame is {self.lastVisitedFrame}</b>
            .<br><br>
            Are you sure you want to save until frame n. {val}?<br>
        """)
        msg.warning(
           self, 'Saving past last visited frame', warn_txt, 
           buttonsTexts=('Cancel', 'Yes, I am sure.')
        )
        return msg.cancel
    
    def ok_cb(self, event):
        if not self.allowEmpty and not self.entryWidget.text():
            msg = widgets.myMessageBox(showCentered=False, wrapText=False)
            msg.critical(
                self, 'Empty text', 
                html_utils.paragraph('Text entry field <b>cannot be empty</b>')
            )
            return
        if self.allowedTextEntries is not None:
            if self.entryWidget.text() not in self.allowedTextEntries:
                msg = widgets.myMessageBox(showCentered=False, wrapText=False)
                txt = html_utils.paragraph(
                    f'"{self.entryWidget.text()}" is not a valid entry.<br><br>'
                    'Valid entries are:<br>'
                    f'{html_utils.to_list(self.allowedTextEntries)}'
                )
                msg.critical(self, 'Not a valid entry', txt)
                return
        
        if self.allowedValues:
            if self.notValidLabel.text():
                return

        val = self.value()
        
        if self.warnLastFrame and self.lastVisitedFrame is not None:
            if val < self.lastVisitedFrame:
                cancel = self.warnValLessLastFrame(val)
                if cancel:
                    return

        if self.lastVisitedFrame is not None:
            if val > self.lastVisitedFrame:
                cancel = self.warnValMoreLastVisitedFrame(val)
                if cancel:
                    return

        self.cancel = False
        try:
            self.EntryID = int(val)
        except Exception as err:
            self.EntryID = val
            
        self.enteredValue = val
        self.close()

    def cancel_cb(self, event):
        self.cancel = True
        self.close()

    def exec_(self):
        self.show(block=True)

    def show(self, block=False):
        _window_stacking.set_window_flags_on_top(self, Qt.Window)
        super().show()
        QTimer.singleShot(10, self.entryWidget.selectAll)
        if block:
            self.loop = QEventLoop()
            self.loop.exec_()

    def closeEvent(self, event):
        if hasattr(self, 'loop'):
            self.loop.exit()

class FindIDDialog(QLineEditDialog):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        
        self.okButton.setIcon(QIcon(':magnGlass.svg'))
        self.okButton.setText(' Find ')

class NumericEntryDialog(QBaseDialog):
    def __init__(
            self, title='Entry a value', currentValue=0,
            instructions='Entry value', parent=None, 
            maxValue=None, minValue=None, stretch=False
        ):
        super().__init__(parent=parent)
        self.setWindowTitle(title)
        self.cancel = True
        mainLayout = QVBoxLayout()
        entryLayout = QHBoxLayout()
        cancelOkLayout = widgets.CancelOkButtonsLayout()
        cancelOkLayout.okButton.clicked.connect(self.ok_cb)
        cancelOkLayout.cancelButton.clicked.connect(self.close)
        
        instructionsLabel = QLabel(html_utils.paragraph(instructions))
        mainLayout.addWidget(instructionsLabel)
        
        if type(currentValue) == int:
            self.entryWidget = widgets.SpinBox()
            self.entryWidget.setValue(currentValue)
            self.valueGetter = 'value'
            if maxValue is not None:
                self.entryWidget.setMaximum(maxValue)
            if minValue is not None:
                self.entryWidget.setMinimum(minValue)
        
        if stretch:
            entryLayout.addWidget(self.entryWidget)
        else:
            entryLayout.addStretch(1)
            entryLayout.addWidget(self.entryWidget)
            entryLayout.addStretch(1)
            entryLayout.setStretch(0, 1)
            entryLayout.setStretch(1, 1)
            entryLayout.setStretch(2, 1)
        
        mainLayout.addLayout(entryLayout)
        mainLayout.addSpacing(20)
        mainLayout.addLayout(cancelOkLayout)
        
        self.setLayout(mainLayout)
    
    def ok_cb(self):
        self.cancel = False
        self.value = getattr(self.entryWidget, self.valueGetter)()
        self.close()

class EditIDDialog(QDialog):
    def __init__(
            self, clickedID, IDs, 
            entryID=None, 
            doNotShowAgain=False, 
            parent=None, 
            nextUniqueID=1, 
            allIDs=None,
            addPropagateCheckbox=False,
            isSegm3D=False,
            currentZslice=1,
            SizeZ=None,
            zSliceStartValue=None
        ):
        self.assignNewID = False
        self.IDs = IDs
        self.clickedID = clickedID
        self.cancel = True
        self.how = None
        self.mergeWithExistingID = False
        self.doNotAskAgainExistingID = doNotShowAgain
        self.doPropagateFutureFrames = False
        self.howToPropagateZslices = None
        self.allIDs = allIDs
        self.isSegm3D = isSegm3D
        if allIDs is None:
            self.allIDs = set(self.IDs)
        self.nextUniqueID = nextUniqueID

        super().__init__(parent)
        self.setWindowTitle("Edit ID")
        mainLayout = QVBoxLayout()

        VBoxLayout = QVBoxLayout()
        msg = QLabel(f'Replace ID {clickedID} with:')
        _font = QFont()
        _font.setPixelSize(12)
        msg.setFont(_font)
        # padding: top, left, bottom, right
        msg.setStyleSheet("padding:0px 0px 3px 0px;")
        VBoxLayout.addWidget(msg, alignment=Qt.AlignCenter)

        entryWidget = QLineEdit()
        entryWidget.setFont(_font)
        entryWidget.setAlignment(Qt.AlignCenter)
        self.entryWidget = entryWidget
        VBoxLayout.addWidget(entryWidget)
        if entryID is not None:
            entryWidget.setText(str(entryID))
            entryWidget.selectAll()

        VBoxLayout.addWidget(
            QLabel(f'Next unique ID = {nextUniqueID}'), alignment=Qt.AlignCenter
        )
        
        VBoxLayout.addWidget(widgets.QHLine())
        
        self.warnExistingIDLabel = QLabel()
        self.warnExistingIDLabel.setStyleSheet('color: red')
        VBoxLayout.addWidget(
            self.warnExistingIDLabel, alignment=Qt.AlignCenter
        )
        
        note = QLabel(
            'NOTE: To replace multiple IDs at once\n'
            'write "(old ID, new ID), (old ID, new ID)" etc.'
        )
        note.setFont(_font)
        note.setAlignment(Qt.AlignCenter)
        # padding: top, left, bottom, right
        note.setStyleSheet("padding:12px 0px 0px 0px;")
        VBoxLayout.addWidget(note, alignment=Qt.AlignCenter)
        mainLayout.addLayout(VBoxLayout)

        if isSegm3D:
            howToPropagateGroupbox = self.addHowToPropagateZslicesOptions(
                currentZslice, SizeZ, zSliceStartValue
            )
            mainLayout.addWidget(widgets.QHLine())
            mainLayout.addSpacing(10)
            mainLayout.addWidget(howToPropagateGroupbox)
        
        self.propagateCheckbox = None
        if addPropagateCheckbox:
            mainLayout.addSpacing(10)
            self.propagateCheckbox = QCheckBox('Apply to future frames')
            mainLayout.addWidget(self.propagateCheckbox)

        buttonsLayout = QHBoxLayout()
        okButton = widgets.okPushButton('Ok')
        cancelButton = widgets.cancelPushButton('Cancel')
        applyNewIDButton = widgets.AssignNewIDButton('Assign new, unique ID')

        buttonsLayout.addStretch(1)
        buttonsLayout.addWidget(cancelButton)
        buttonsLayout.addSpacing(20)
        buttonsLayout.addWidget(applyNewIDButton)
        buttonsLayout.addWidget(okButton)

        mainLayout.addSpacing(20)
        mainLayout.addLayout(buttonsLayout)

        self.setLayout(mainLayout)

        # Connect events
        self.prevText = ''
        entryWidget.textChanged[str].connect(self.onTextChanged)
        okButton.clicked.connect(self.ok_cb)
        cancelButton.clicked.connect(self.cancel_cb)
        applyNewIDButton.clicked.connect(self.assignNewIDclicked)
        
        # self.setModal(True)
    
    def addHowToPropagateZslicesOptions(
            self, currentZslice, SizeZ, zSliceStartValue
        ):
        howToPropagateGroupbox = QGroupBox('Apply ID change to')
        howToPropagateLayout = QGridLayout()
        self.howToPropagateButtonsGroup = QButtonGroup()
        howToPropagateGroupbox.setLayout(howToPropagateLayout)
        self.howToPropagateRadioCurrent = QRadioButton(
            'Current z-slice'
        )
        self.howToPropagateRadioCurrent.setChecked(True)
        self.howToPropagateRadioCurrent.setToolTip(
            'Change the object ID only in the current z-slice'
        )
        self.howToPropagateRadioEntireObj = QRadioButton(
            'Entire object'
        )
        self.howToPropagateRadioEntireObj.setToolTip(
            'Change the object ID in the entire object'
        )
        self.howToPropagateRadioToEnd = QRadioButton(
            'From current to last z-slice')
        self.howToPropagateRadioToEnd.setToolTip(
            'Change the object ID from the current Z-slice to the last '
            "Z-slice of the object's bounding box (inclusive)."
        )
        self.howToPropagateRadioToStart = QRadioButton(
            'From current to first z-slice'
        )
        self.howToPropagateRadioToStart.setToolTip(
            'Change the object ID from the first Z-slice of the '
            "object's bounding box to the current Z-slice (inclusive)."
        )

        self.howToPropagateRadioRange = QRadioButton('Custom range')
        self.howToPropagateRadioRange.setToolTip(
            'Change the object ID within a defined range of Z-slices (last included).'
        )

        self.howToPropagateRangeStartZSpinbox = widgets.SpinBox()
        self.howToPropagateRangeStartZSpinbox.setMinimum(0)
        self.howToPropagateRangeStartZSpinbox.setStartValue(1)
        self.howToPropagateRangeStartZSpinbox.setValue(currentZslice)
        self.howToPropagateRangeStartZSpinbox.setDisabled(True)
        if SizeZ is not None:
            self.howToPropagateRangeStartZSpinbox.setMaximum(SizeZ)

        self.howToPropagateRangeEndZSpinbox = widgets.SpinBox()
        self.howToPropagateRangeEndZSpinbox.setMinimum(0)
        self.howToPropagateRangeEndZSpinbox.setStartValue(1)
        self.howToPropagateRangeEndZSpinbox.setValue(currentZslice)
        if SizeZ is not None:
            self.howToPropagateRangeEndZSpinbox.setMaximum(SizeZ-1)
        self.howToPropagateRangeEndZSpinbox.setDisabled(True)

        howToPropagateLayout.addWidget(self.howToPropagateRadioEntireObj, 0, 0)
        howToPropagateLayout.addWidget(self.howToPropagateRadioCurrent, 1, 0)
        howToPropagateLayout.addWidget(self.howToPropagateRadioToEnd, 2, 0)
        howToPropagateLayout.addWidget(self.howToPropagateRadioToStart, 3, 0)
        howToPropagateLayout.addWidget(self.howToPropagateRadioRange, 4, 0)

        self.howToPropagateButtonsGroup.addButton(
            self.howToPropagateRadioCurrent
        )
        self.howToPropagateButtonsGroup.addButton(
            self.howToPropagateRadioEntireObj
        )
        self.howToPropagateButtonsGroup.addButton(
            self.howToPropagateRadioToEnd
        )
        self.howToPropagateButtonsGroup.addButton(
            self.howToPropagateRadioToStart
        )
        self.howToPropagateButtonsGroup.addButton(
            self.howToPropagateRadioRange
        )

        self.howToPropagateRangeStartZSpinbox.setStartValue(zSliceStartValue)
        self.howToPropagateRangeEndZSpinbox.setStartValue(zSliceStartValue)

        howToPropagateLayout.addWidget(QLabel('From z-slice'), 4, 1)
        howToPropagateLayout.addWidget(QLabel('To z-slice'), 4, 2)
        howToPropagateLayout.addWidget(
            self.howToPropagateRangeStartZSpinbox, 5, 1
        )
        howToPropagateLayout.addWidget(
            self.howToPropagateRangeEndZSpinbox, 5, 2
        )
        howToPropagateLayout.addWidget(self.howToPropagateRadioRange, 5, 0)

        self.howToPropagateRadioRange.toggled.connect(
            self.howToPropagateRadioRangeToggled
        )
        self.howToPropagateRangeStartZSpinbox.sigValueChanged.connect(
            self.howToPropagateRangeStartZSpinboxValueChanged
        )

        return howToPropagateGroupbox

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

    def onTextChanged(self, text):
        self.warnExistingIDLabel.setText('')
        try:
            ID = int(text)
            if ID in self.allIDs:
                self.warnExistingIDLabel.setText(
                    f'WARNING: ID {ID} was already used'
                )
        except Exception as err:
            pass
        
        # Get inserted char
        idx = self.entryWidget.cursorPosition()
        if idx == 0:
            return

        newChar = text[idx-1]

        # Do nothing if user is deleting text
        if idx == 0 or len(text)<len(self.prevText):
            self.prevText = text
            return

        # Do not allow chars except for "(", ")", "int", ","
        m = re.search(r'\(|\)|\d|,', newChar)
        if m is None:
            self.prevText = text
            text = text.replace(newChar, '')
            self.entryWidget.setText(text)
            return

        # Cast integers greater than uint32 machine limit
        m_iter = re.finditer(r'\d+', self.entryWidget.text())
        for m in m_iter:
            val = int(m.group())
            uint32_max = np.iinfo(np.uint32).max
            if val > uint32_max:
                text = self.entryWidget.text()
                text = f'{text[:m.start()]}{uint32_max}{text[m.end():]}'
                self.entryWidget.setText(text)

        # Automatically close ( bracket
        if newChar == '(':
            text += ')'
            self.entryWidget.setText(text)
        self.prevText = text
    
    def _warnExistingID(self, existingID, newID):
        warn_msg = html_utils.paragraph(f"""
            ID {existingID} is <b>already existing</b>.<br><br>
            How do you want to proceed?<br>
        """)
        msg = widgets.myMessageBox()
        doNotAskAgainCheckbox = QCheckBox('Remember my choice and do not ask again')
        swapButton = widgets.reloadPushButton(f'Swap {newID} with {existingID}')
        mergeButton = widgets.mergePushButton(f'Merge {newID} with {existingID}')
        msg.warning(
            self, 'Existing ID', warn_msg, 
            buttonsTexts=('Cancel', mergeButton, swapButton),
            widgets=doNotAskAgainCheckbox
        )
        if msg.cancel:
            return False
        self.doNotAskAgainExistingID = doNotAskAgainCheckbox.isChecked()
        if msg.clickedButton == swapButton:
            self.mergeWithExistingID = False
        else:
            self.mergeWithExistingID = True
        return True

    def assignNewIDclicked(self):
        self.cancel = False
        self.how = None
        self.assignNewID = True
        self.howToPropagateZslices = self.getHowToPropagateZslices()
        self.close()
    
    def ok_cb(self, event):
        txt = self.entryWidget.text()
        valid = False

        # Check validity of inserted text
        try:
            ID = int(txt)
            how = [(self.clickedID, ID)]
            if ID in self.IDs and not self.doNotAskAgainExistingID:
                proceed = self._warnExistingID(self.clickedID, ID)
                if not proceed:
                    return
                if not self.mergeWithExistingID:
                    how.append((ID, self.clickedID))
                valid = True
            else:
                valid = True
        except ValueError:
            pattern = r'\((\d+),\s*(\d+)\)'
            fa = re.findall(pattern, txt)
            if fa:
                how = [(int(g[0]), int(g[1])) for g in fa]
                valid = True
            else:
                valid = False

        if not valid:
            err_msg = html_utils.paragraph(
                'You entered invalid text. Valid text is either a single integer'
                f' ID that will be used to replace ID {self.clickedID} '
                'or a list of elements enclosed in parenthesis separated by a comma<br>'
                'such as (5, 10), (8, 27) to replace ID 5 with ID 10 and ID 8 with ID 27'
            )
            msg = widgets.myMessageBox()
            msg.warning(
                self, 'Invalid entry', err_msg
            )
            return
        
        self.cancel = False
        self.how = how
        self.doPropagateFutureFrames = False
        if self.propagateCheckbox is not None:
            self.doPropagateFutureFrames = self.propagateCheckbox.isChecked()
        
        self.howToPropagateZslices = self.getHowToPropagateZslices()
        self.close()
    
    def setHowToPropagateZslices(self, how: str, z_range):
        z_start, z_end = z_range
        self.howToPropagateRangeStartZSpinbox.setValue(z_start)
        self.howToPropagateRangeEndZSpinbox.setValue(z_end)
        for button in self.howToPropagateButtonsGroup.buttons():
            if button.text() != how:
                continue
            
            button.setChecked(True)
            break

    def getHowToPropagateZslices(self):
        if not self.isSegm3D:
            return
        
        how = self.howToPropagateButtonsGroup.checkedButton().text()
        z_range = (
            self.howToPropagateRangeStartZSpinbox.value(), 
            self.howToPropagateRangeEndZSpinbox.value()
        )
        return how, z_range

    def cancel_cb(self, event):
        self.cancel = True
        self.close()

    def exec_(self):
        self.show(block=True)

    def show(self, block=False):
        _window_stacking.set_window_flags_on_top(self, Qt.Window)
        super().show()
        if block:
            self.loop = QEventLoop()
            self.loop.exec_()

    def closeEvent(self, event):
        if hasattr(self, 'loop'):
            self.loop.exit()

class SelectPositionFoldersDialogue(QDialog):
    def __init__(
            self, title, items, informativeText,
            CbLabel='Select value:  ', parent=None,
            showInFileManagerPath=None,
            addSelectByInfoCheckboxes=False, 
            allowMultiSelection=True
        ):
        self.cancel = True
        self.selectedItemsText = ''
        self.selectedItemsIdx = None
        self.showInFileManagerPath = showInFileManagerPath
        self.items = items
        self.allowMultiSelection = allowMultiSelection
        super().__init__(parent)
        self.setWindowTitle(title)

        mainLayout = QVBoxLayout()
        topLayout = QHBoxLayout()
        self.topLayout = topLayout
        bottomLayout = QHBoxLayout()

        if informativeText:
            infoLabel = QLabel(informativeText)
            mainLayout.addWidget(infoLabel, alignment=Qt.AlignCenter)

        label = QLabel(CbLabel)
        topLayout.addWidget(label, alignment=Qt.AlignRight)

        okButton = widgets.okPushButton('Ok')
        self.okButton = okButton
        cancelButton = widgets.cancelPushButton('Cancel')
        if showInFileManagerPath is not None:
            txt = myutils.get_open_filemaneger_os_string()
            showInFileManagerButton = widgets.showInFileManagerButton(txt)

        bottomLayout.addStretch(1)
        bottomLayout.addWidget(cancelButton)
        bottomLayout.addSpacing(20)
        if showInFileManagerPath is not None:
            bottomLayout.addWidget(showInFileManagerButton)
        bottomLayout.addWidget(okButton)
        
        self.buttonsLayout = bottomLayout

        self.selectByInfoCheckboxes = []
        selectByInfoLayout = None
        if addSelectByInfoCheckboxes and allowMultiSelection:
            selectByInfoLayout = self._createSelectByInfoCheckboxes(items)

        listBox = widgets.listWidget()
        listBox.addItems(items)
        if allowMultiSelection:
            selectionMode = QAbstractItemView.SelectionMode.ExtendedSelection
        else:
            selectionMode = QAbstractItemView.SelectionMode.SingleSelection
        listBox.setSelectionMode(selectionMode)
        listBox.setFont(fonts.font)
        listBox.setFocusPolicy(Qt.StrongFocus)
        topLayout.addWidget(listBox)
        self.ListBox = listBox
        self._setListBoxMinimumHeight()

        self.numSelectedLabel = None
        if addSelectByInfoCheckboxes:
            self.numSelectedLabel = QLabel()

        mainLayout.addLayout(topLayout)
        if selectByInfoLayout is not None:
            mainLayout.addSpacing(10)
            mainLayout.addLayout(selectByInfoLayout)
        if self.numSelectedLabel is not None:
            mainLayout.addSpacing(10)
            mainLayout.addWidget(
                self.numSelectedLabel, alignment=Qt.AlignRight
            )
        mainLayout.addSpacing(20)
        mainLayout.addLayout(bottomLayout)
        mainLayout.setStretchFactor(topLayout, 2)

        self.setLayout(mainLayout)
        self.mainLayout = mainLayout
        self.topLayout = topLayout

        # self.setModal(True)

        # Connect events
        okButton.clicked.connect(self.ok_cb)
        cancelButton.clicked.connect(self.close)
        listBox.itemSelectionChanged.connect(self.onSelectionChanged)
        if showInFileManagerPath is not None:
            showInFileManagerButton.clicked.connect(self.showInFileManager)

        self.setFont(fonts.font)
        
        # Select the first item by default
        listBox.setCurrentRow(0)
        self.onSelectionChanged()
    
    def _setListBoxMinimumHeight(self):
        # Show up to 10 items without scrolling
        n = min(self.ListBox.count(), 10)
        h = sum([self.ListBox.sizeHintForRow(i) for i in range(n)])
        self.ListBox.setMinimumHeight(h+5)
    
    def onSelectionChanged(self):
        numSelected = len(self.ListBox.selectedItems())
        self.okButton.setDisabled(numSelected == 0)
        self.updateNumSelectedLabel()

    def updateNumSelectedLabel(self, *args):
        if self.numSelectedLabel is None:
            return

        numSelected = len(self.ListBox.selectedItems())
        numTotal = self.ListBox.count()
        self.numSelectedLabel.setText(
            f'<i>Number of selected Positions</i>: <b>{numSelected}/{numTotal}</b>'
        )

    # (regex pattern searched in the item text, checkbox text)
    # The info text is added to the Position folder names by methods like
    # `load.select_exp_folder.get_values_acdc_and_spotmax`,
    # `load.select_exp_folder.get_values_segmGUI`, and
    # `load.select_exp_folder.get_values_dataprep`
    SELECT_BY_INFO_RULES = (
        (
            r'last tracked frame',
            'Select all Positions with at least one tracked frame'
        ),
        (
            r'last (cc )?annotated frame',
            'Select all Positions with cell cycle annotations'
        ),
        (
            r'SpotMAX output exists',
            'Select all Positions with SpotMAX output'
        ),
        (
            r'z-slices selected',
            'Select all Positions with z-slices selected'
        ),
        (
            r'\baligned\b',
            'Select all aligned Positions'
        ),
        (
            r'(?<!bkgr )ROI info present',
            'Select all Positions with ROI info'
        ),
        (
            r'bkgr ROI info present',
            'Select all Positions with background ROI info'
        ),
        (
            r'\bcropped\b',
            'Select all cropped Positions'
        ),
    )

    def _createSelectByInfoCheckboxes(self, items):
        """Add one checkbox for each type of info found in the items text
        (e.g., 'last tracked frame' or 'SpotMAX output exists'). Every time
        a checkbox is toggled, the selection is set to the items that match
        ALL the checked checkboxes (AND). If no checkbox is checked, all
        the items are deselected.
        """
        if len(items) < 2:
            return

        layout = QGridLayout()
        n_cols = 2
        for pattern, checkboxText in self.SELECT_BY_INFO_RULES:
            regex = re.compile(pattern, flags=re.IGNORECASE)
            isMatch = [
                regex.search(self._getItemInfoText(item)) is not None
                for item in items
            ]
            if not any(isMatch):
                continue

            checkbox = QCheckBox(checkboxText)
            checkbox.isMatch = isMatch
            checkbox.toggled.connect(
                partial(self.selectItemsByInfoToggled, checkbox)
            )
            idx = len(self.selectByInfoCheckboxes)
            row, col = divmod(idx, n_cols)
            layout.addWidget(checkbox, row, col)
            self.selectByInfoCheckboxes.append(checkbox)

        if not self.selectByInfoCheckboxes:
            return

        hLayout = QHBoxLayout()
        hLayout.addStretch(1)
        hLayout.addLayout(layout)

        return hLayout

    def _getItemInfoText(self, item):
        # Search only in the info part (after the Position folder name)
        idx = item.find('(')
        if idx == -1:
            return ''
        return item[idx:]

    def selectItemsByInfoToggled(self, checkbox, checked):
        # Select only the items that match ALL the checked checkboxes
        checkedCheckboxes = [
            cb for cb in self.selectByInfoCheckboxes if cb.isChecked()
        ]
        firstSelectedItem = None
        for i in range(self.ListBox.count()):
            item = self.ListBox.item(i)
            isSelected = (
                len(checkedCheckboxes) > 0
                and all(cb.isMatch[i] for cb in checkedCheckboxes)
            )
            item.setSelected(isSelected)
            if isSelected and firstSelectedItem is None:
                firstSelectedItem = item

        if firstSelectedItem is not None:
            self.ListBox.scrollToItem(firstSelectedItem)

    def setAllSelected(self, selected: bool):
        for i in range(self.ListBox.count()):
            item = self.ListBox.item(i)
            item.setSelected(selected)

    def keyPressEvent(self, event):
        if event.matches(QKeySequence.StandardKey.SelectAll):
            self.selectAllItems()
            event.accept()
            return
        super().keyPressEvent(event)

    def selectAllItems(self):
        if not self.allowMultiSelection:
            return
        self.setAllSelected(True)

    def setSelectedItems(self, selectedItemsText):
        self.ListBox.clearSelection()
        firstSelectedItem = None
        for i in range(self.ListBox.count()):
            item = self.ListBox.item(i)
            if item.text() not in selectedItemsText:
                continue
            item.setSelected(True)
            if firstSelectedItem is None:
                firstSelectedItem = item
            if not self.allowMultiSelection:
                break

        if firstSelectedItem is not None:
            self.ListBox.scrollToItem(firstSelectedItem)

    def showInFileManager(self):
        selectedTexts, _ = self.getSelectedItems()
        showPath = self.showInFileManagerPath
        if selectedTexts:
            folder = selectedTexts[0].split('(')[0].strip()
            path = os.path.join(self.showInFileManagerPath, folder)
            if os.path.exists(path) and os.path.isdir(path):
                showPath = path
        myutils.showInExplorer(showPath)

    def getSelectedItems(self):
        selectedItems = self.ListBox.selectedItems()
        selectedItemsText = [item.text() for item in selectedItems]
        selectedItemsText = natsorted(selectedItemsText)
        selectedItemsIdx = [
            self.items.index(txt) for txt in selectedItemsText
        ]
        return selectedItemsText, selectedItemsIdx

    def ok_cb(self, event):
        self.cancel = False
        self.selectedItemsText, self.selectedItemsIdx = self.getSelectedItems()
        self.close()

    def exec_(self):
        self.show(block=True)

    def show(self, block=False):
        _window_stacking.set_window_flags_on_top(self, Qt.Window)
        super().show()
        self.ListBox.setFocus()
        if block:
            self.loop = QEventLoop()
            self.loop.exec_()

    def closeEvent(self, event):
        if hasattr(self, 'loop'):
            self.loop.exit()


class manualSeparateGui(QMainWindow):
    def __init__(
            self, lab, ID, img, fontSize='12pt', IDcolor=[255, 255, 0],
            parent=None, loop=None, drawMode='threepoints_arc', start_slice=None,
            mouseBindings=None, labelsLut=None, labelsAlpha=0.3, rp=None,
            img_lut_df=None,
        ):
        super().__init__(parent)
        self.setAttribute(Qt.WA_DeleteOnClose, False)
        self.loop = loop
        self._parent = parent
        self.setSessionData(
            lab, ID, img, fontSize, IDcolor, drawMode, start_slice,
            mouseBindings, labelsLut, labelsAlpha, rp=rp, img_lut_df=img_lut_df
        )
        self.setWindowTitle("Split object")
        # self.setGeometry(Left, Top, 850, 800)

        self.gui_createActions()
        self.gui_createMenuBar()
        self.gui_createToolBars()

        self.gui_createStatusBar()

        self.img_lut_df = img_lut_df
        self.gui_createGraphics()
        self.gui_connectImgActions()

        self.gui_createImgWidgets()
        self.gui_connectActions()

        self.updateImg()
        self.zoomToObj()

        mainContainer = QWidget()
        self.setCentralWidget(mainContainer)

        mainLayout = QGridLayout()
        mainLayout.addWidget(self.graphLayout, 0, 0, 1, 1)
        mainLayout.addLayout(self.img_Widglayout, 1, 0)

        mainContainer.setLayout(mainLayout)

        self.setWindowModality(Qt.WindowModal)

        if self.img_lut_df is not None:
            self.imgGrad.restoreState(self.img_lut_df)
            
    def setSessionData(
            self, lab, ID, img, fontSize='12pt', IDcolor=[255, 255, 0],
            drawMode='threepoints_arc', start_slice=None, mouseBindings=None,
            labelsLut=None, labelsAlpha=0.3, rp=None, img_lut_df=None
        ):

        self.is_3D_mode = lab.ndim == 3
        if rp is None:
            from . import regionprops
            rp = regionprops.acdcRegionprops(self.lab, precache_centroids=False)
        obj = rp.get_obj_from_ID(ID)

        self.lab = np.zeros_like(lab)
        self.lab[obj.slice][obj.image] = ID

        if self.is_3D_mode:
            # skimage regionprops bbox for 3D object is (min_z, min_row, min_col, max_z, max_row, max_col)
            min_row, min_col, max_row, max_col = obj.bbox[1:3] + obj.bbox[4:6]
        else:
            min_row, min_col, max_row, max_col = obj.bbox

        self.objectBBox = (min_row, min_col, max_row, max_col)

        self.ID = ID
        self.img = img
        self.IDcolor = IDcolor
        self.fontSize = fontSize
        self.drawMode = drawMode
        self.mouseBindings = mouseBindings or {}
        self.labelsLut = labelsLut
        self.labelsAlpha = labelsAlpha
        self.start_slice = start_slice if start_slice is not None else 0
        self.current_slice = self.start_slice
        self.cancel = True
        self.countClicks = 0
        self.prevLabs = []
        self.prevAllCutsCoords = []
        self.undoIdx = 0
        self.sliceCutsCoords = {}
        self.AllCutsCoords = self.sliceCutsCoords.setdefault(
            self.current_slice, []
        )

        if not hasattr(self, 'imgItem'):
            self.labelItemsIDs = []
            return
        
        self.img_lut_df = img_lut_df
        if self.img_lut_df is not None:
            self.imgGrad.restoreState(self.img_lut_df)

        self.undoAction.setEnabled(False)
        self.threePointsArcAction.setChecked(
            drawMode == 'threepoints_arc'
        )
        self.freeHandAction.setChecked(drawMode == 'freehand')
        self.use2DsepAction.setEnabled(self.is_3D_mode)
        self.use2DsepAction.setVisible(self.is_3D_mode)
        self.warnLabel.setText(
            html_utils.paragraph(
                'Hold "Ctrl" to apply separation on all slices',
            ) if self.is_3D_mode else ''
        )
        self.labelsLayer.setOpacity(labelsAlpha)
        self.alphaScrollBar.setValue(round(labelsAlpha*40))
        self.alphaScrollBar.setVisible(self.overlayButton.isChecked())
        self.alphaScrollBar_label.setVisible(self.overlayButton.isChecked())
        self.zSliceScrollBar.blockSignals(True)
        self.zSliceScrollBar.setMaximum(
            self.lab.shape[0] - 1 if self.is_3D_mode else 0
        )
        self.zSliceScrollBar.setValue(self.current_slice)
        self.zSliceScrollBar.blockSignals(False)
        self.zSliceScrollBar.setVisible(self.is_3D_mode)
        self.zSliceLabel.setVisible(self.is_3D_mode)
        self._clearDrawing()
        self.updateImg()
        self.zoomToObj()

    def _clearDrawing(self):
        self.curvHoverPlotItem.setData([], [])
        self.lineHoverPlotItem.setData([], [])
        self.curvAnchors.setData([], [])
        self.freeHandItem.setData([], [])

    def centerWindow(self):
        parent = self._parent
        if parent is not None:
            # Center the window on main window
            mainWinGeometry = parent.geometry()
            mainWinLeft = mainWinGeometry.left()
            mainWinTop = mainWinGeometry.top()
            mainWinWidth = mainWinGeometry.width()
            mainWinHeight = mainWinGeometry.height()
            mainWinCenterX = int(mainWinLeft + mainWinWidth/2)
            mainWinCenterY = int(mainWinTop + mainWinHeight/2)
            winGeometry = self.geometry()
            winWidth = winGeometry.width()
            winHeight = winGeometry.height()
            winLeft = int(mainWinCenterX - winWidth/2)
            winRight = int(mainWinCenterY - winHeight/2)
            self.move(winLeft, winRight)

    def gui_createActions(self):
        # File actions
        self.exitAction = QAction("&Exit", self)
        self.helpAction = QAction('Help', self)
        self.undoAction = QAction(QIcon(":undo.svg"), "Undo (Ctrl+Z)", self)
        self.undoAction.setEnabled(False)
        self.undoAction.setShortcut("Ctrl+Z")

        self.okAction = QAction(QIcon(":applyCrop.svg"), "Happy with that", self)
        self.cancelAction = QAction(QIcon(":cancel.svg"), "Cancel", self)

        self.drawModesActionGroup = QActionGroup(self)

        self.threePointsArcAction = QAction(
            QIcon(":threepoints_arc.svg"), 'Separate with three-points arc', 
            self
        )
        self.threePointsArcAction.setCheckable(True)
        self.threePointsArcAction.drawMode = 'threepoints_arc'
        self.drawModesActionGroup.addAction(self.threePointsArcAction)

        self.freeHandAction = QAction(
            QIcon(":freehand.svg"), 'Separate with freehand line', self
        )
        self.freeHandAction.setCheckable(True)
        self.freeHandAction.drawMode = 'freehand'
        self.drawModesActionGroup.addAction(self.freeHandAction)

        if self.drawMode == 'threepoints_arc':
            self.threePointsArcAction.setChecked(True)
        elif self.drawMode == 'freehand':
            self.freeHandAction.setChecked(True)
            
        self.swapIDsAction = QAction(
            QIcon(":reload.svg"), "Swap IDs", self
        )
        self.swapIDsAction.setToolTip(
            'Swap IDs of the two largest objects\n\n'
            'Shortcut: "S"'
        )
        self.swapIDsAction.setShortcut('S')

        self.nextAction = QAction('Next z-slice', self)
        self.nextAction.setShortcut(Qt.Key_Right)
        self.prevAction = QAction('Previous z-slice', self)
        self.prevAction.setShortcut(Qt.Key_Left)
        self.addAction(self.nextAction)
        self.addAction(self.prevAction)
        self.widgetsWithShortcut = {
            'Next': self.nextAction,
            'Previous': self.prevAction
        }
    
    def state(self):
        return {
            'is_overlay_active': self.overlayButton.isChecked(),
            'is_three_points_active': self.threePointsArcAction.isChecked(),
            'is_free_hand_active': self.freeHandAction.isChecked()
        }
    
    def show(self, block=False):
        super().show()
        if not block:
            return
        self.loop = QEventLoop(self)
        self.loop.exec_()
    
    def setState(self, state):
        if state is None:
            return
        self.overlayButton.setChecked(state.get('is_overlay_active', False))
        self.threePointsArcAction.setChecked(
            state.get('is_three_points_active', True)
        )
        self.freeHandAction.setChecked(state.get('is_free_hand_active', False))
        
    def gui_storeDrawMode(self):
        self.drawMode = self.sender().drawMode
        
    def gui_createMenuBar(self):
        menuBar = self.menuBar()
        # style = "QMenuBar::item:selected { background: white; }"
        # menuBar.setStyleSheet(style)
        # File menu
        fileMenu = QMenu("&File", self)
        menuBar.addMenu(fileMenu)

        menuBar.addAction(self.helpAction)
        fileMenu.addAction(self.exitAction)

    def gui_createToolBars(self):
        toolbarSize = 30

        editToolBar = QToolBar("Edit", self)
        editToolBar.setIconSize(QSize(toolbarSize, toolbarSize))
        self.addToolBar(editToolBar)

        editToolBar.addAction(self.okAction)
        editToolBar.addAction(self.cancelAction)

        editToolBar.addAction(self.undoAction)

        self.overlayButton = QToolButton(self)
        self.overlayButton.setIcon(QIcon(":overlay.svg"))
        self.overlayButton.setCheckable(True)
        self.overlayButton.setToolTip(
            'Overlay channel\'s image'
        )
        editToolBar.addWidget(self.overlayButton)

        editToolBar.addAction(self.threePointsArcAction)
        editToolBar.addAction(self.freeHandAction)
        
        editToolBar.addAction(self.swapIDsAction)
        
        self.use2DsepAction = QToolButton(self)
        self.use2DsepAction.setIcon(QIcon(":separate-bud-2D.svg"))
        self.use2DsepAction.setToolTip(
            'Use 2D automatic separation on the current slice\n\n'
            'Shortcut: A'
        )
        editToolBar.addWidget(self.use2DsepAction)
        
        if not self.is_3D_mode:
            self.use2DsepAction.setEnabled(False)
            self.use2DsepAction.hide()
            
        self.use2DsepAction.setShortcut('A')
        
        self.warnLabel = QLabel()
        editToolBar.addWidget(self.warnLabel)
        
        if self.is_3D_mode:
            self.warnLabel.setText(
                html_utils.paragraph(
                    'Hold "Ctrl" to apply separation on all slices',
                )
            )

    def gui_connectActions(self):
        self.exitAction.triggered.connect(self.close)
        self.helpAction.triggered.connect(self.help)
        self.okAction.triggered.connect(self.ok_cb)
        self.cancelAction.triggered.connect(self.close)
        self.undoAction.triggered.connect(self.undo)
        self.overlayButton.toggled.connect(self.toggleOverlay)
        self.imgGrad.sigLookupTableChanged.connect(self.histLUT_cb)
        self.swapIDsAction.triggered.connect(self.swapIDs)
        self.nextAction.triggered.connect(self.nextSlice)
        self.prevAction.triggered.connect(self.previousSlice)
        self.use2DsepAction.clicked.connect(self.use2Dsep)

    def use2Dsep(self):
        lab = self.currentLab()
        if not np.any(lab == self.ID):
            self.warnLabel.setText(
                html_utils.paragraph(
                    'The selected object is not present on this z-slice',
                    font_color='red'
                )
            )
            return

        max_ID = int(self.lab.max())
        if self._parent is not None:
            posData = self._parent.data[self._parent.pos_i]
            max_ID = max(max_ID, max(posData.IDs, default=1))

        result, success, _ = core_split_IDs.split_along_convexity_defects(
            self.ID, lab, max_ID
        )
        if not success:
            self.warnLabel.setText(
                html_utils.paragraph(
                    'Automatic separation was not successful',
                    font_color='red'
                )
            )
            return

        self.storeUndoState()
        lab[:] = result
        self.warnLabel.setText('')
        self.updateImg()

    def gui_createStatusBar(self):
        self.statusbar = self.statusBar()
        # Temporary message
        self.statusbar.showMessage("Ready", 3000)
        # Permanent widget
        self.wcLabel = QLabel(f"")
        self.statusbar.addPermanentWidget(self.wcLabel)

    def gui_createGraphics(self):
        self.graphLayout = pg.GraphicsLayoutWidget()

        # Plot Item container for image
        self.ax = pg.PlotItem()
        self.ax.invertY(True)
        self.ax.setAspectLocked(True)
        self.ax.hideAxis('bottom')
        self.ax.hideAxis('left')
        self.graphLayout.addItem(self.ax, row=1, col=1)

        # Image Item
        self.imgItem = pg.ImageItem(np.zeros((512,512)))
        self.ax.addItem(self.imgItem)

        self.labelsLayer = widgets.BaseLabelsImageItem()
        self.labelsLayer.setOpacity(self.labelsAlpha)
        self.ax.addItem(self.labelsLayer)

        #Image histogram
        self.imgGrad = widgets.myHistogramLUTitem()
        self.imgGrad.setImageItem(self.imgItem)
        
        if self.img_lut_df is not None:
            self.imgGrad.restoreState(self.img_lut_df)
            
        # Curvature items
        self.hoverLinSpace = np.linspace(0, 1, 1000)
        self.hoverLinePen = pg.mkPen(color=(200, 0, 0, 255*0.5),
                                     width=2, style=Qt.DashLine)
        self.hoverCurvePen = pg.mkPen(color=(200, 0, 0, 255*0.5), width=3)
        self.lineHoverPlotItem = pg.PlotDataItem(pen=self.hoverLinePen)
        self.curvHoverPlotItem = pg.PlotDataItem(pen=self.hoverCurvePen)
        self.curvAnchors = pg.ScatterPlotItem(
            symbol='o', size=9,
            brush=pg.mkBrush((255,0,0,50)),
            pen=pg.mkPen((255,0,0), width=2),
            hoverable=True, hoverPen=pg.mkPen((255,0,0), width=3),
            hoverBrush=pg.mkBrush((255,0,0))
        )
        self.ax.addItem(self.curvAnchors)
        self.ax.addItem(self.curvHoverPlotItem)
        self.ax.addItem(self.lineHoverPlotItem)

        self.freeHandItem = widgets.PlotCurveItem(
            pen=pg.mkPen(color='r', width=2)
        )
        self.ax.addItem(self.freeHandItem)

    def gui_createImgWidgets(self):
        self.img_Widglayout = QGridLayout()
        self.img_Widglayout.setContentsMargins(50, 0, 50, 0)

        alphaScrollBar_label = QLabel('Overlay alpha  ')
        alphaScrollBar = QScrollBar(Qt.Horizontal)
        alphaScrollBar.setFixedHeight(20)
        alphaScrollBar.setMinimum(0)
        alphaScrollBar.setMaximum(40)
        alphaScrollBar.setValue(round(self.labelsAlpha*40))
        alphaScrollBar.setToolTip(
            'Control the alpha value of the overlay.\n'
            'alpha=0 results in NO overlay,\n'
            'alpha=1 results in only labels visible'
        )
        alphaScrollBar.sliderMoved.connect(self.alphaScrollBarMoved)
        self.alphaScrollBar = alphaScrollBar
        self.alphaScrollBar_label = alphaScrollBar_label
        self.img_Widglayout.addWidget(
            alphaScrollBar_label, 0, 0, alignment=Qt.AlignCenter
        )
        self.img_Widglayout.addWidget(alphaScrollBar, 0, 1, 1, 20)
        self.alphaScrollBar.hide()
        self.alphaScrollBar_label.hide()

        self.zSliceScrollBar = QScrollBar(Qt.Horizontal)
        self.zSliceScrollBar.setMinimum(0)
        self.zSliceScrollBar.setMaximum(self.lab.shape[0]-1)
        self.zSliceScrollBar.setFixedHeight(20)
        self.zSliceScrollBar.setValue(self.current_slice)
        self.zSliceScrollBar.setToolTip('Navigate z-slices')
        self.zSliceScrollBar.valueChanged.connect(self.update_z_slice)
        self.zSliceLabel = QLabel()
        self.img_Widglayout.addWidget(
            self.zSliceLabel, 1, 0, alignment=Qt.AlignCenter
        )
        self.img_Widglayout.addWidget(self.zSliceScrollBar, 1, 1, 1, 20)
        if not self.is_3D_mode:
            self.zSliceLabel.hide()
            self.zSliceScrollBar.hide()

    def currentLab(self):
        if self.is_3D_mode:
            return self.lab[self.current_slice]
        return self.lab

    def currentImg(self):
        if self.is_3D_mode and self.img.ndim == 3:
            return self.img[self.current_slice]
        return self.img

    def update_z_slice(self, z):
        self.current_slice = z
        self.AllCutsCoords = self.sliceCutsCoords.setdefault(z, [])
        self.countClicks = 0
        self.curvHoverPlotItem.setData([], [])
        self.lineHoverPlotItem.setData([], [])
        self.curvAnchors.setData([], [])
        self.freeHandItem.setData([], [])
        self.zSliceLabel.setText(f'z-slice {z+1}/{self.lab.shape[0]}')
        self.updateImg()

    def nextSlice(self):
        if self.is_3D_mode:
            self.zSliceScrollBar.triggerAction(
                QAbstractSlider.SliderAction.SliderSingleStepAdd
            )

    def previousSlice(self):
        if self.is_3D_mode:
            self.zSliceScrollBar.triggerAction(
                QAbstractSlider.SliderAction.SliderSingleStepSub
            )

    def mousePressEvent(self, event):
        for name, button in self.mouseBindings.items():
            if button != event.button() or name not in self.widgetsWithShortcut:
                continue
            self.widgetsWithShortcut[name].trigger()
            event.accept()
            return True
        super().mousePressEvent(event)

    def gui_connectImgActions(self):
        self.imgItem.hoverEvent = self.gui_hoverEventImg
        self.imgItem.mousePressEvent = self.gui_mousePressEventImg
        self.imgItem.mouseMoveEvent = self.gui_mouseDragEventImg
        self.imgItem.mouseReleaseEvent = self.gui_mouseReleaseEventImg

    def gui_hoverEventImg(self, event):
        # Update x, y, value label bottom right
        try:
            x, y = event.pos()
            xdata, ydata = int(x), int(y)
            _img = self.currentLab()
            Y, X = _img.shape
            if xdata >= 0 and xdata < X and ydata >= 0 and ydata < Y:
                val = _img[ydata, xdata]
                self.wcLabel.setText(f'(x={x:.2f}, y={y:.2f}, ID={val:.0f})')
            else:
                self.wcLabel.setText(f'')
        except Exception as e:
            self.wcLabel.setText(f'')

        if event.isExit():
            return

        self.drawHoverEvent(*event.pos())

    def gui_mousePressEventImg(self, event):
        right_click = event.button() == Qt.MouseButton.RightButton
        left_click = event.button() == Qt.MouseButton.LeftButton

        if not right_click and not left_click:
            self.mousePressEvent(event)
            return

        dragImg = (left_click)

        if dragImg:
            pg.ImageItem.mousePressEvent(self.imgItem, event)
        
        if not right_click:
            return

        self.drawPressEvent(event)
    
    def gui_mouseDragEventImg(self, event):
        pass

    def gui_mouseReleaseEventImg(self, event):
        if self.countClicks == 0:
            return
        if self.freeHandAction.isChecked():
            self.countClicks = 0
            xx, yy = self.freeHandItem.getData()
            self.applySplitCurve(xx, yy)
            self.freeHandItem.setData([], [])
            self.curvAnchors.setData([], [])
    
    def getSpline(self, xx, yy):
        tck, u = scipy.interpolate.splprep([xx, yy], s=0, k=2)
        xi, yi = scipy.interpolate.splev(self.hoverLinSpace, tck)
        return xi, yi

    def drawPressEvent(self, event):
        if self.freeHandAction.isChecked():
            self.countClicks = 1
            x, y = event.pos().x(), event.pos().y()
            self.curvAnchors.addPoints([x], [y])
        elif self.threePointsArcAction.isChecked():
            self.threePointsArcPressEvent(event)
    
    def drawHoverEvent(self, x, y):
        if self.freeHandAction.isChecked():
            self.freeHandHoverEvent(x, y)
        elif self.threePointsArcAction.isChecked():
            self.threePointsArcHoverEvent(x, y)
        
    def freeHandHoverEvent(self, x, y):
        if self.countClicks == 0:
            return
        self.freeHandItem.addPoint(int(x), int(y))
        _xx, _yy = self.freeHandItem.getData()
        xx = [_xx[0], x]
        yy = [_yy[0], y]
        self.curvAnchors.setData(xx, yy)

    def threePointsArcHoverEvent(self, x, y):
        if self.countClicks == 1:
            self.lineHoverPlotItem.setData([self.x0, x], [self.y0, y])
        elif self.countClicks == 2:
            xx = [self.x0, x, self.x1]
            yy = [self.y0, y, self.y1]
            xi, yi = self.getSpline(xx, yy)
            self.curvHoverPlotItem.setData(xi, yi)
        elif self.countClicks == 0:
            self.curvHoverPlotItem.setData([], [])
            self.lineHoverPlotItem.setData([], [])
            self.curvAnchors.setData([], [])
    
    def threePointsArcPressEvent(self, event):
        if self.countClicks == 0:
            x, y = event.pos().x(), event.pos().y()
            xdata, ydata = int(x), int(y)
            self.x0, self.y0 = xdata, ydata
            self.curvAnchors.addPoints([xdata], [ydata])
            self.countClicks = 1
        elif self.countClicks == 1:
            x, y = event.pos().x(), event.pos().y()
            xdata, ydata = int(x), int(y)
            self.x1, self.y1 = xdata, ydata
            self.curvAnchors.addPoints([xdata], [ydata])
            self.countClicks = 2
        elif self.countClicks == 2:
            self.countClicks = 0
            x, y = event.pos().x(), event.pos().y()
            xdata, ydata = int(x), int(y)
            xx = [self.x0, xdata, self.x1]
            yy = [self.y0, ydata, self.y1]
            xi, yi = self.getSpline(xx, yy)
            yy, xx = np.round(yi).astype(int), np.round(xi).astype(int)
            self.applySplitCurve(xx, yy)

    def applySplitCurve(self, xx, yy):
        cut_all_slices = (
            self.is_3D_mode
            and QApplication.keyboardModifiers()
            & Qt.ControlModifier
        )
        self.storeUndoState()
        if not cut_all_slices:
            previous_lab = self.currentLab().copy()
            cut_coords = self.applyCutCurve(xx, yy)
            if cut_coords is not None:
                self.splitObjectAlongCurve(
                    previous_lab, cut_coords, xx, yy
                )
            return

        current_slice = self.current_slice
        split_IDs = []
        self.AllCutsCoords = self.sliceCutsCoords.setdefault(current_slice, [])
        previous_lab = self.currentLab().copy()
        cut_coords = self.applyCutCurve(xx, yy)
        if cut_coords is not None:
            split_IDs = self.splitObjectAlongCurve(
                previous_lab, cut_coords, xx, yy
            )

        directions = (
            range(current_slice + 1, self.lab.shape[0]),
            range(current_slice - 1, -1, -1),
        )
        for slices in directions:
            for z in slices:
                self.current_slice = z
                self.AllCutsCoords = self.sliceCutsCoords.setdefault(z, [])
                previous_lab = self.currentLab().copy()
                cut_coords = self.applyCutCurve(xx, yy)
                if cut_coords is None:
                    continue
                new_split_IDs = self.splitObjectAlongCurve(
                    previous_lab, cut_coords, xx, yy,
                    split_IDs=split_IDs,
                )
                split_IDs.extend(
                    ID for ID in new_split_IDs if ID not in split_IDs
                )
        self.current_slice = current_slice
        self.AllCutsCoords = self.sliceCutsCoords.setdefault(current_slice, [])
        self.updateImg()
    
    def applyCutCurve(self, xx, yy):
        lab = self.currentLab()
        xxCurve, yyCurve = [], []
        for i, (r0, c0) in enumerate(zip(yy, xx)):
            if i == len(yy)-1:
                break
            r1 = yy[i+1]
            c1 = xx[i+1]
            rr, cc, _ = skimage.draw.line_aa(r0, c0, r1, c1)
            # rr, cc = skimage.draw.line(r0, c0, r1, c1)
            valid = (
                (rr > 0) & (rr < lab.shape[0] - 1)
                & (cc > 0) & (cc < lab.shape[1] - 1)
            )
            rr, cc = rr[valid], cc[valid]
            nonzeroMask = lab[rr, cc]>0
            xxCurve.extend(cc[nonzeroMask])
            yyCurve.extend(rr[nonzeroMask])
        if not xxCurve:
            return None
        self.AllCutsCoords.append((yyCurve, xxCurve))
        return yyCurve, xxCurve

    def histLUT_cb(self, LUTitem):
        if self.overlayButton.isChecked():
            self.imgItem.setImage(self.currentImg())
        elif hasattr(self, 'lut'):
            self.imgItem.setLookupTable(self.lut)

    def swapIDs(self, checked=False):
        IDs, areas = np.unique(self.lab[self.lab > 0], return_counts=True)
        if len(IDs) < 2:
            self.warnLabel.setText(
                html_utils.paragraph(
                    'WARNING: At least two objects must be present to swap IDs',
                    font_color='red'
                )
            )
            return
        
        self.warnLabel.setText('')

        largest = np.argsort(areas, kind='stable')[-2:]
        obj1_ID, obj2_ID = IDs[largest]
        obj1_mask = self.lab == obj1_ID
        obj2_mask = self.lab == obj2_ID
        
        self.lab[obj1_mask] = obj2_ID
        self.lab[obj2_mask] = obj1_ID
        
        self.updateImg()
    
    def updateImg(self):
        from . import regionprops as acdc_regionprops

        self.updateLookuptable()
        lab = self.currentLab()
        rp = acdc_regionprops.acdcRegionprops(lab)
        self.rp = rp

        if self.overlayButton.isChecked():
            self.applyImgGradLut()
            self.imgItem.setImage(self.currentImg())
            self.labelsLayer.show()
        else:
            self.imgItem.setLookupTable(self.lut)
            self.imgItem.setImage(lab)
            self.labelsLayer.hide()
        self.labelsLayer.setImage(lab)

        # Draw ID on centroid of each label
        for labelItemID in self.labelItemsIDs:
            self.ax.removeItem(labelItemID)
        self.labelItemsIDs = []
        for obj in rp:
            labelItemID = widgets.myLabelItem()
            labelItemID.setText(
                f'{obj.label}', color='r', size=f'{self.fontSize}px'
            )
            y, x = obj.centroid
            w, h = labelItemID.rect().right(), labelItemID.rect().bottom()
            labelItemID.setPos(x-w/2, y-h/2)
            self.labelItemsIDs.append(labelItemID)
            self.ax.addItem(labelItemID)

    def zoomToObj(self):
        # Zoom to object
        (min_row, min_col, max_row, max_col) = self.objectBBox

        xRange = min_col-10, max_col+10
        yRange = max_row+10, min_row-10
        self.ax.setRange(xRange=xRange, yRange=yRange)

    def storeUndoState(self):
        self.prevLabs.append(self.lab.copy())
        self.prevAllCutsCoords.append({
            z: cuts.copy() for z, cuts in self.sliceCutsCoords.items()
        })
        self.undoIdx += 1
        self.undoAction.setEnabled(True)

    def undo(self):
        self.undoIdx -= 1
        if self.undoIdx < 0:
            self.undoIdx = 0
            return
        self.lab = self.prevLabs[self.undoIdx]
        self.sliceCutsCoords = self.prevAllCutsCoords[self.undoIdx]
        self.AllCutsCoords = self.sliceCutsCoords.setdefault(
            self.current_slice, []
        )
        self.updateImg()
        if self.undoIdx == 0:
            self.undoAction.setEnabled(False)
            self.prevLabs = []
            self.prevAllCutsCoords = []

    def splitObjectAlongCurve(
            self, previous_lab, cut_coords, curve_x, curve_y,
            split_IDs=None
        ):
        lab = self.currentLab()

        if self._parent is not None:
            self._parent.setBrushID()
            posData = self._parent.data[self._parent.pos_i]
            max_ID = max(int(posData.brushID) - 1, int(self.lab.max()))
        else:
            max_ID = int(self.lab.max())

        lab, max_ID, new_IDs = core_split_IDs.split_cut_components(
            previous_lab, lab, cut_coords, curve_y, curve_x, max_ID,
            split_IDs=split_IDs,
            bbox=self.objectBBox
        )
        if self._parent is not None:
            posData.brushID = max(posData.brushID, max_ID)

        if not self.is_3D_mode:
            self.cutLab = lab
            self.updateImg()
            return new_IDs

        neighboring_labs = [
            self.lab[z]
            for z in (self.current_slice - 1, self.current_slice + 1)
            if 0 <= z < self.lab.shape[0]
        ]
        tracked_lab, _ = core_split_IDs.track_split_slice(
            lab,
            neighboring_labs,
            unique_ID=max_ID + 1,
        )
        lab[:] = tracked_lab
        if self._parent is not None:
            posData.brushID = max(posData.brushID, int(lab.max()))

        self.cutLab = lab
        self.updateImg()
        return [
            int(ID) for ID in np.unique(lab)
            if ID not in (0, self.ID)
        ]

    def updateLookuptable(self):
        # Lookup table
        lab = self.currentLab()
        self.cmap = colors.getFromMatplotlib('viridis')
        self.lut = self.cmap.getLookupTable(0,1,self.lab.max()+1)
        self.lut[0] = [25,25,25]
        self.lut[self.ID] = self.IDcolor
        if self.labelsLut is None or len(self.labelsLut) <= lab.max():
            labelsLut = np.zeros((len(self.lut), 4), dtype=np.uint8)
            labelsLut[:, :3] = self.lut
            labelsLut[:, 3] = 255
            labelsLut[0] = [0, 0, 0, 0]
        else:
            labelsLut = self.labelsLut
        self.labelsLayer.setLevels([0, len(labelsLut)])
        self.labelsLayer.setLookupTable(labelsLut)
        if self.overlayButton.isChecked():
            self.applyImgGradLut()
        else:
            self.imgItem.setLookupTable(self.lut)

    def applyImgGradLut(self):
        if self.imgGrad.gradient.isLookupTrivial():
            self.imgItem.setLookupTable(None)
        else:
            self.imgItem.setLookupTable(self.imgGrad.getLookupTable)

    def keyPressEvent(self, ev):
        if ev.key() == Qt.Key_Escape:
            self.countClicks = 0
            self.curvHoverPlotItem.setData([], [])
            self.lineHoverPlotItem.setData([], [])
            self.curvAnchors.setData([], [])
            self.freeHandItem.setData([], [])
        elif ev.key() == Qt.Key_Enter or ev.key() == Qt.Key_Return:
            self.ok_cb(True)

    def alphaScrollBarMoved(self, alpha_int):
        self.labelsLayer.setOpacity(
            alpha_int/self.alphaScrollBar.maximum()
        )

    def toggleOverlay(self, checked):
        if checked:
            self.graphLayout.addItem(self.imgGrad, row=1, col=0)
            self.alphaScrollBar.show()
            self.alphaScrollBar_label.show()
        else:
            self.graphLayout.removeItem(self.imgGrad)
            self.alphaScrollBar.hide()
            self.alphaScrollBar_label.hide()
        self.updateImg()

    def help(self):
        msg = QMessageBox()
        msg.information(self, 'Help',
            'Separate object along a curved line.\n\n'
            'To draw a curved line you will need 3 right-clicks:\n\n'
            '1. Right-click outside of the object --> a line appears.\n'
            '2. Right-click to end the line and a curve going through the '
            'mouse cursor will appear.\n'
            '3. Once you are happy with the cutting curve right-click again '
            'and the object will be separated along the curve.\n\n'
            'Note that you can separate as many times as you want.\n\n'
            'Once happy click on the green tick on top-right or '
            'cancel the process with the "X" button')

    def ok_cb(self, checked):
        self.cancel = False
        self.close()

    def closeEvent(self, event):
        if self.loop is not None:
            self.loop.exit()

class DataFrameModel(QtCore.QAbstractTableModel):
    # https://stackoverflow.com/questions/44603119/how-to-display-a-pandas-data-frame-with-pyqt5-pyside2
    DtypeRole = QtCore.Qt.UserRole + 1000
    ValueRole = QtCore.Qt.UserRole + 1001

    def __init__(self, df=pd.DataFrame(), parent=None):
        super(DataFrameModel, self).__init__(parent)
        self._dataframe = df

    def setDataFrame(self, dataframe):
        self.beginResetModel()
        self._dataframe = dataframe.copy()
        self.endResetModel()

    def dataFrame(self):
        return self._dataframe

    dataFrame = QtCore.Property(pd.DataFrame, fget=dataFrame,
                                    fset=setDataFrame)

    @QtCore.Slot(int, QtCore.Qt.Orientation, result=str)
    def headerData(self, section: int,
                   orientation: QtCore.Qt.Orientation,
                   role: int = QtCore.Qt.DisplayRole):
        if role == QtCore.Qt.DisplayRole:
            if orientation == QtCore.Qt.Horizontal:
                return self._dataframe.columns[section]
            else:
                return str(self._dataframe.index[section])
        return QtCore.QVariant()

    def rowCount(self, parent=QtCore.QModelIndex()):
        if parent.isValid():
            return 0
        return len(self._dataframe.index)

    def columnCount(self, parent=QtCore.QModelIndex()):
        if parent.isValid():
            return 0
        return self._dataframe.columns.size

    def data(self, index, role=QtCore.Qt.DisplayRole):
        if not index.isValid() or not (0 <= index.row() < self.rowCount() \
            and 0 <= index.column() < self.columnCount()):
            return QtCore.QVariant()
        row = self._dataframe.index[index.row()]
        col = self._dataframe.columns[index.column()]
        dt = self._dataframe[col].dtype

        if role == Qt.TextAlignmentRole:
            return Qt.AlignCenter

        val = self._dataframe.iloc[row][col]
        if role == QtCore.Qt.DisplayRole:
            return str(val)
        elif role == DataFrameModel.ValueRole:
            return val
        if role == DataFrameModel.DtypeRole:
            return dt
        return QtCore.QVariant()

    def roleNames(self):
        roles = {
            QtCore.Qt.DisplayRole: b'display',
            DataFrameModel.DtypeRole: b'dtype',
            DataFrameModel.ValueRole: b'value'
        }
        return roles

class pdDataFrameWidget(QMainWindow):
    def __init__(self, df, parent=None):
        super().__init__(parent)
        self.parent = parent
        self.setWindowTitle('Cell cycle annotations')

        _window_stacking.set_window_flags_on_top(self, Qt.Window)

        mainContainer = QWidget()
        self.setCentralWidget(mainContainer)

        layout = QVBoxLayout()
        self._layout = layout

        self.tableView = QTableView(self)
        layout.addWidget(self.tableView)
        model = DataFrameModel(df)
        self.tableView.setModel(model)
        for i in range(len(df.columns)):
            self.tableView.resizeColumnToContents(i)
        # layout.addWidget(QPushButton('Ok', self))
        mainContainer.setLayout(layout)

    def updateTable(self, df, IDs=None):
        if df is None:
            df = self.parent.getBaseCca_df()
        
        if IDs is not None:
            df = df.loc[IDs]
            
        df = df.reset_index()
        model = DataFrameModel(df)
        self.tableView.setModel(model)
        for i in range(len(df.columns)):
            self.tableView.resizeColumnToContents(i)

    def setGeometryWindow(self, maxWidth=1024):
        width = self.tableView.verticalHeader().width() + 4
        for j in range(self.tableView.model().columnCount()):
            width += self.tableView.columnWidth(j) + 4
        height = self.tableView.horizontalHeader().height() + 4
        h = height + (self.tableView.rowHeight(0) + 4)*10
        w = width if width<maxWidth else maxWidth
        self.setGeometry(100, 100, w, h)

        # Center window
        parent = self.parent
        if parent is not None:
            # Center the window on main window
            mainWinGeometry = parent.geometry()
            mainWinLeft = mainWinGeometry.left()
            mainWinTop = mainWinGeometry.top()
            mainWinWidth = mainWinGeometry.width()
            mainWinHeight = mainWinGeometry.height()
            mainWinCenterX = int(mainWinLeft + mainWinWidth/2)
            mainWinCenterY = int(mainWinTop + mainWinHeight/2)
            winGeometry = self.geometry()
            winWidth = winGeometry.width()
            winHeight = winGeometry.height()
            winLeft = int(mainWinCenterX - winWidth/2)
            winRight = int(mainWinCenterY - winHeight/2)
            self.move(winLeft, winRight)

    def closeEvent(self, event):
        self.parent.ccaTableWin = None

class QDialogZsliceAbsent(QDialog):
    def __init__(self, filename, SizeZ, filenamesWithInfo, parent=None):
        self.runDataPrep = False
        self.useMiddleSlice = False
        self.useSameAsCh = False

        self.cancel = True

        super().__init__(parent)
        self.setWindowTitle('Reference z-slice info absent')

        mainLayout = QVBoxLayout()
        buttonsLayout = QGridLayout()

        txt = html_utils.paragraph(f"""
            You loaded the fluorescent file called<br><br>
            <code>{filename}</code><br><br>
            however you <b>never selected which z-slice</b><br> you want to use
            when calculating metrics<br> (e.g., mean, median, amount...etc.)<br><br>
            Choose one of following options:
        """, center=True
        )
        infoLabel = QLabel(txt)
        mainLayout.addWidget(infoLabel, alignment=Qt.AlignCenter)

        runDataPrepButton = QPushButton(
            '   Visualize the data now and select a z-slice    '
        )
        buttonsLayout.addWidget(runDataPrepButton, 0, 1, 1, 2)
        runDataPrepButton.clicked.connect(self.runDataPrep_cb)

        useMiddleSliceButton = QPushButton(
            f'  Use the middle z-slice ({int(SizeZ/2)+1})  '
        )
        buttonsLayout.addWidget(useMiddleSliceButton, 1, 1, 1, 2)
        useMiddleSliceButton.clicked.connect(self.useMiddleSlice_cb)

        useSameAsChButton = QPushButton(
            '  Use the same z-slice used for the channel: '
        )
        useSameAsChButton.clicked.connect(self.useSameAsCh_cb)

        chNameComboBox = QComboBox()
        chNameComboBox.addItems(filenamesWithInfo)
        # chNameComboBox.setEditable(True)
        # chNameComboBox.lineEdit().setAlignment(Qt.AlignCenter)
        # chNameComboBox.lineEdit().setReadOnly(True)
        self.chNameComboBox = chNameComboBox
        buttonsLayout.addWidget(useSameAsChButton, 2, 1)
        buttonsLayout.addWidget(chNameComboBox, 2, 2)

        

        buttonsLayout.setColumnStretch(0, 1)
        buttonsLayout.setColumnStretch(3, 1)
        buttonsLayout.setContentsMargins(10, 0, 10, 0)

        

        cancelButtonLayout = QHBoxLayout()
        cancelButton = widgets.cancelPushButton('Cancel')
        cancelButtonLayout.addStretch(1)
        cancelButtonLayout.addWidget(cancelButton)
        cancelButtonLayout.addStretch(1)
        cancelButtonLayout.setStretch(1,1)
        cancelButton.clicked.connect(self.close)

        mainLayout.addLayout(buttonsLayout)
        mainLayout.addSpacing(20)
        mainLayout.addLayout(cancelButtonLayout)
        mainLayout.addStretch(1)

        self.setLayout(mainLayout)

        self.setFont(fonts.font)

        # self.setModal(True)
    
    def ok_cb(self, checked=True):
        self.cancel = False
        self.close()

    def useSameAsCh_cb(self, checked):
        self.useSameAsCh = True
        self.selectedChannel = self.chNameComboBox.currentText()
        self.ok_cb()

    def useMiddleSlice_cb(self, checked):
        self.useMiddleSlice = True
        self.ok_cb()

    def runDataPrep_cb(self, checked):
        self.runDataPrep = True
        self.ok_cb()

    def exec_(self):
        self.show(block=True)

    def show(self, block=False):
        _window_stacking.set_window_flags_on_top(self, Qt.Window)
        super().show()
        if block:
            self.loop = QEventLoop()
            self.loop.exec_()

    def closeEvent(self, event):
        if hasattr(self, 'loop'):
            self.loop.exit()

class SelectSegmFileDialog(QDialog):
    def __init__(
            self, images_ls, parent_path, parent=None, 
            addNewFileButton=False, basename='', infoText=None, 
            fileType='segmentation', allowMultipleSelection=False,
            custom_first=None
        ):
        self.cancel = True
        self.selectedItemText = ''
        self.selectedItemIdx = None
        self.removeOthers = False
        self.okAllPos = False
        self.newSegmEndName = None
        self.allowMultipleSelection = allowMultipleSelection
        self.basename = basename
        images_ls = sorted(images_ls, key=len)
        if custom_first is not None:
            images_ls.remove(custom_first)
            images_ls.insert(0, custom_first)

        # Remove the 'segm_' part to allow filenameDialog to check if
        # a new file is existing (since we only ask for the part after
        # 'segm_')
        self.existingEndNames = [
            n.replace('segm', '', 1).replace('_', '', 1) for n in images_ls
        ]

        self.images_ls = images_ls
        self.parent_path = parent_path
        super().__init__(parent)

        informativeText = html_utils.paragraph(f"""
            The loaded Position folders already contains
            <b>{len(self.existingEndNames)} {fileType} masks</b><br>
        """)

        self.setWindowTitle(f'{fileType.capitalize()} files detected')
        is_win = sys.platform.startswith("win")

        mainLayout = QVBoxLayout()
        infoLayout = QHBoxLayout()
        selectionLayout = QGridLayout()
        buttonsLayout = QHBoxLayout()

        # Standard Qt Question icon
        label = QLabel()
        standardIcon = getattr(QStyle, 'SP_MessageBoxQuestion')
        icon = self.style().standardIcon(standardIcon)
        pixmap = icon.pixmap(60, 60)
        label.setPixmap(pixmap)
        infoLayout.addWidget(label)

        infoLabel = QLabel(informativeText)
        infoLayout.addWidget(infoLabel)
        infoLayout.addStretch(1)
        mainLayout.addLayout(infoLayout)

        if infoText is None:
            infoText = f'Select which {fileType} file to load:'

        questionText = html_utils.paragraph(infoText)
        label = QLabel(questionText)
        listWidget = widgets.listWidget()
        listWidget.addItems(images_ls)
        listWidget.setCurrentRow(0)
        listWidget.itemDoubleClicked.connect(self.listDoubleClicked)
        if allowMultipleSelection:
            listWidget.setSelectionMode(
                QAbstractItemView.SelectionMode.ExtendedSelection
            )
        self.items = list(images_ls)
        self.listWidget = listWidget

        okButton = widgets.okPushButton(' Load selected ')
        txt = 'Reveal in Finder...' if is_mac else 'Show in Explorer...'
        showInFileManagerButton = widgets.showInFileManagerButton(txt)
        cancelButton = widgets.cancelPushButton(' Cancel ')

        if addNewFileButton:
            newFileButton = widgets.newFilePushButton('New file...')

        buttonsLayout.addStretch(1)
        buttonsLayout.addWidget(cancelButton)
        buttonsLayout.addWidget(showInFileManagerButton)
        buttonsLayout.addSpacing(20)
        if addNewFileButton:
            buttonsLayout.addWidget(newFileButton)
        buttonsLayout.addWidget(okButton)

        buttonsLayout.setContentsMargins(0, 10, 0, 10)

        selectionLayout.addWidget(label, 0, 1, alignment=Qt.AlignLeft)
        selectionLayout.addWidget(listWidget, 1, 1)
        selectionLayout.setColumnStretch(0, 0)
        selectionLayout.setColumnStretch(1, 1)
        selectionLayout.setColumnStretch(2, 0)
        selectionLayout.addLayout(buttonsLayout, 2, 1)

        mainLayout.addLayout(selectionLayout)
        self.setLayout(mainLayout)

        self.okButton = okButton

        # Connect events
        okButton.clicked.connect(self.ok_cb)
        if addNewFileButton:
            newFileButton.clicked.connect(self.newFile_cb)
        cancelButton.clicked.connect(self.close)
        showInFileManagerButton.clicked.connect(self.showInFileManager)
    
    def listDoubleClicked(self, item):
        self.ok_cb()

    def showInFileManager(self, checked=True):
        myutils.showInExplorer(self.parent_path)
    
    def newFile_cb(self):
        win = filenameDialog(
            basename=f'{self.basename}segm',
            hintText='Insert a <b>filename</b> for the segmentation file:',
            existingNames=self.existingEndNames
        )
        win.exec_()
        if win.cancel:
            return
        self.cancel = False
        self.newSegmEndName = win.entryText
        self.close()
    
    def setSelectedItemFromText(self, itemText):
        for i in range(self.listWidget.count()):
            if self.listWidget.item(i).text() == itemText:
                self.listWidget.setCurrentRow(i)
                break

    def ok_cb(self, event=None):
        self.cancel = False
        try:
            self.selectedItemText = self.listWidget.selectedItems()[0].text()
        except IndexError:
            self.cancel = True
            self.close()
            return
        self.selectedItemIdx = self.items.index(self.selectedItemText)
        self.selectedItemTexts = [
            selectedItem.text() 
            for selectedItem in self.listWidget.selectedItems()
        ]
        self.close()

    def exec_(self):
        self.show(block=True)

    def show(self, block=False):
        _window_stacking.set_window_flags_on_top(self, Qt.Window)
        super().show()
        if block:
            self.loop = QEventLoop()
            self.loop.exec_()

    def closeEvent(self, event):
        if hasattr(self, 'loop'):
            self.loop.exit()

class QDialogPbar(QDialog):
    def __init__(self, title='Progress', infoTxt='', parent=None):
        self.workerFinished = False
        self.aborted = False
        self.clickCount = 0
        super().__init__(parent)

        abort_text = 'Option+Command+C' if is_mac else 'Ctrl+Alt+C'
        self.abort_text = abort_text

        self.setWindowTitle(f'{title} ({abort_text} to cancel process)')
        self.setWindowFlags(Qt.Window)

        mainLayout = QVBoxLayout()
        pBarLayout = QGridLayout()

        if infoTxt:
            infoLabel = QLabel(infoTxt)
            mainLayout.addWidget(infoLabel, alignment=Qt.AlignCenter)

        self.progressLabel = QLabel()

        self.QPbar = widgets.ProgressBar(self)
        pBarLayout.addWidget(self.QPbar, 0, 0)
        self.ETA_label = QLabel('NDh:NDm:NDs')
        pBarLayout.addWidget(self.ETA_label, 0, 1)

        self.metricsQPbar = widgets.ProgressBar(self)
        self.metricsQPbar.setValue(0)
        pBarLayout.addWidget(self.metricsQPbar, 1, 0)

        #pBarLayout.setColumnStretch(2, 1)

        mainLayout.addWidget(self.progressLabel)
        mainLayout.addLayout(pBarLayout)

        self.setLayout(mainLayout)
        # self.setModal(True)

    def keyPressEvent(self, event):
        isCtrlAlt = event.modifiers() == (Qt.ControlModifier | Qt.AltModifier)
        if isCtrlAlt and event.key() == Qt.Key_C:
            doAbort = self.askAbort()
            if doAbort:
                self.aborted = True
                self.workerFinished = True
                self.close()

    def askAbort(self):
        msg = widgets.myMessageBox()
        txt = html_utils.paragraph(f"""
            Aborting with <code>{self.abort_text}</code> to abort 
            is <b>not safe</b>.<br><br>
            The system status cannot be predicted and
            it will <b>require a restart</b>.<br><br>
            Are you sure you want to abort?
        """)
        yesButton, noButton = msg.critical(
            self, 'Are you sure you want to abort?', txt,
            buttonsTexts=('Yes', 'No')
        )
        return msg.clickedButton == yesButton


    def abort(self):
        self.clickCount += 1
        self.aborted = True
        if self.clickCount > 3:
            self.workerFinished = True
            self.close()

    def closeEvent(self, event):
        if not self.workerFinished:
            event.ignore()

class FunctionParamsDialog(QBaseDialog):
    sigValuesChanged = Signal(dict)
    
    def __init__(
            self, params_argspecs, 
            function_name='Function', 
            df_metadata=None,
            parent=None,
            addApplyButton=False
        ):
        self.cancel = True
        self.df_metadata = df_metadata
        
        super().__init__(parent)
        
        self.setWindowTitle(f'{function_name} parameters')
        
        self.mainLayout = QVBoxLayout()
        
        widgetsLayout, self.argsWidgets = self.getWidgetsLayout(params_argspecs)
        
        buttonsLayout = widgets.CancelOkButtonsLayout()

        self.buttonsLayout = buttonsLayout
        buttonsLayout.okButton.clicked.connect(self.ok_cb)
        buttonsLayout.cancelButton.clicked.connect(self.cancel_cb)
        
        if addApplyButton:
            applyButton = widgets.viewPushButton('Apply')
            applyButton.clicked.connect(self.emitValuesChanged)
            buttonsLayout.insertWidget(3, applyButton)
            self.applyButton = applyButton
        
        self.mainLayout.addLayout(widgetsLayout)
        self.mainLayout.addSpacing(20)
        self.mainLayout.addLayout(buttonsLayout)

        self.setLayout(self.mainLayout)
        
        # original value for cancel
        self.original_function_kwargs = self.functionKwargs()

    def cancel_cb(self):
        # Edits are emitted live (`sigValuesChanged`): the caller restores
        # `original_function_kwargs` on cancel (see
        # `widgets.PreProcessingSelector.askSetParams`)
        self.cancel = True
        self.function_kwargs = self.original_function_kwargs
        self.close()
    
    def emitValuesChanged(self, *args, **kwargs):
        self.sigValuesChanged.emit(self.functionKwargs())
    
    def functionKwargs(self):        
        function_kwargs = {
            argWidget.name:argWidget.valueGetter(argWidget.widget)
            for argWidget in self.argsWidgets
        }
        return function_kwargs
    
    def kwargWidgetMapper(self) -> Dict[str, tuple]:
        kwarg_widget_mapper = {
            argWidget.name:(argWidget.widget, argWidget.valueSetter)
            for argWidget in self.argsWidgets
        }
        return kwarg_widget_mapper
    
    def ok_cb(self):
        self.cancel = False
        
        self.function_kwargs = self.functionKwargs()
        
        self.close()
    
    def getValueFromMetadata(self, name):
        try:
            value = self.df_metadata.at[name, 'values']
        except Exception as e:
            # traceback.print_exc()
            value = None
        return value
    
    def getWidgetsLayout(self, params_argspecs):
        widgetsLayout = QGridLayout()
        ArgsWidgets_list = []
        
        for row, ArgSpec in enumerate(params_argspecs):
            if _types.is_widget_not_required(ArgSpec):
                continue
            
            arg_name = ArgSpec.name         
            var_name = arg_name.replace('_', ' ')
            var_name = f'{var_name[0].upper()}{var_name[1:]}'
            label = QLabel(f'{var_name}:  ')
            metadata_val = self.getValueFromMetadata(ArgSpec.name)
            widgetsLayout.addWidget(label, row, 0, alignment=Qt.AlignLeft)
            try:
                values = ArgSpec.type().values
                isCustomListType = True
            except Exception as err:
                isCustomListType = False
            
            isVectorEntry = False
            try:
                if isinstance(ArgSpec.type(), _types.Vector):
                    isVectorEntry = True
            except Exception as err:
                pass
            
            isFolderPath = False
            try:
                if isinstance(ArgSpec.type(), _types.FolderPath):
                    isFolderPath = True
            except Exception as err:
                pass
            
            isCustomWidget = hasattr(ArgSpec.type, 'isWidget')
            
            if isCustomWidget:
                widget = ArgSpec.type().widget
                self.checkIfTypeCLassHasCastDtype(widget)
                defaultVal = ArgSpec.default
                valueSetter = widget.setValue
                valueGetter = widget.value
                widgetsLayout.addWidget(widget, row, 1, 1, 2)
                try:
                    widget.sigValueChanged.connect(self.emitValuesChanged)
                except Exception as err:
                    pass
            elif isVectorEntry:
                vectorLineEdit = widgets.VectorLineEdit()
                self.checkIfTypeCLassHasCastDtype(ArgSpec.type)
                vectorLineEdit.setValue(ArgSpec.default)
                defaultVal = ArgSpec.default
                valueSetter = widgets.VectorLineEdit.setValue
                valueGetter = widgets.VectorLineEdit.value
                widget = vectorLineEdit
                widgetsLayout.addWidget(vectorLineEdit, row, 1, 1, 2)
                widget.valueChangeFinished.connect(self.emitValuesChanged)
            elif isFolderPath:
                folderPathControl = widgets.FolderPathControl()
                self.checkIfTypeCLassHasCastDtype(ArgSpec.type)
                folderPathControl.setText(str(ArgSpec.default))
                widget = folderPathControl
                defaultVal = str(ArgSpec.default)
                valueSetter = widgets.FolderPathControl.setText
                valueGetter = widgets.FolderPathControl.path
                widgetsLayout.addWidget(folderPathControl, row, 1, 1, 2)
                widget.sigValueChanged.connect(self.emitValuesChanged)
            elif ArgSpec.type == bool:
                booleanGroup = QButtonGroup()
                booleanGroup.setExclusive(True)
                checkBox = widgets.Toggle()
                checkBox.setChecked(ArgSpec.default)
                defaultVal = ArgSpec.default
                valueSetter = widgets.Toggle.setChecked
                valueGetter = widgets.Toggle.isChecked
                widget = checkBox
                widgetsLayout.addWidget(
                    checkBox, row, 1, 1, 2, alignment=Qt.AlignCenter
                )
                widget.toggled.connect(self.emitValuesChanged)
            elif ArgSpec.type == int:
                spinBox = widgets.SpinBox()
                if metadata_val is None:
                    spinBox.setValue(ArgSpec.default)
                else:
                    spinBox.setValue(int(metadata_val))
                    spinBox.isMetadataValue = True
                defaultVal = ArgSpec.default
                valueSetter = QSpinBox.setValue
                valueGetter = QSpinBox.value
                widget = spinBox
                widgetsLayout.addWidget(spinBox, row, 1, 1, 2)
                widget.sigValueChanged.connect(self.emitValuesChanged)
            elif ArgSpec.type == float:
                doubleSpinBox = widgets.FloatLineEdit()
                if metadata_val is None:
                    doubleSpinBox.setValue(ArgSpec.default)
                else:
                    doubleSpinBox.setValue(float(metadata_val))
                    doubleSpinBox.isMetadataValue = True
                widget = doubleSpinBox
                defaultVal = ArgSpec.default
                valueSetter = widgets.FloatLineEdit.setValue
                valueGetter = widgets.FloatLineEdit.value
                widgetsLayout.addWidget(doubleSpinBox, row, 1, 1, 2)
                widget.valueChanged.connect(self.emitValuesChanged)
            elif ArgSpec.type == os.PathLike:
                filePathControl = widgets.filePathControl()
                filePathControl.setText(str(ArgSpec.default))
                widget = filePathControl
                defaultVal = str(ArgSpec.default)
                valueSetter = widgets.filePathControl.setText
                valueGetter = widgets.filePathControl.path
                widgetsLayout.addWidget(filePathControl, row, 1, 1, 2)
                widget.sigValueChanged.connect(self.emitValuesChanged)
            elif isCustomListType:
                items = ArgSpec.type().values
                ArgSpec.type.cast_dtype = _types.to_str
                defaultVal = str(ArgSpec.default)
                combobox = widgets.AlphaNumericComboBox()
                combobox.addItems(items)
                combobox.setCurrentValue(defaultVal)
                valueSetter = widgets.AlphaNumericComboBox.setCurrentValue
                valueGetter = widgets.AlphaNumericComboBox.currentValue
                widget = combobox
                widgetsLayout.addWidget(combobox, row, 1, 1, 2)
                widget.currentTextChanged.connect(self.emitValuesChanged)
            else:
                lineEdit = QLineEdit()
                lineEdit.setText(str(ArgSpec.default))
                lineEdit.setAlignment(Qt.AlignCenter)
                widget = lineEdit
                defaultVal = str(ArgSpec.default)
                valueSetter = QLineEdit.setText
                valueGetter = QLineEdit.text
                widgetsLayout.addWidget(lineEdit, row, 1, 1, 2)
                widget.editingFinished.connect(self.emitValuesChanged)
            
            if ArgSpec.desc:
                infoButton = self.getInfoButton(ArgSpec.name, ArgSpec.desc)
                widgetsLayout.addWidget(infoButton, row, 3)
            
            argsInfo = ArgWidget(
                name=ArgSpec.name,
                type=ArgSpec.type,
                widget=widget,
                defaultVal=defaultVal,
                valueSetter=valueSetter,
                valueGetter=valueGetter
            )
            ArgsWidgets_list.append(argsInfo)
        
        widgetsLayout.setColumnStretch(0, 0)
        widgetsLayout.setColumnStretch(1, 1)
        widgetsLayout.setColumnStretch(3, 0)

        return widgetsLayout, ArgsWidgets_list

    def checkIfTypeCLassHasCastDtype(self, cls):
        cast_dtype = getattr(cls, 'cast_dtype', None)
        if callable(cast_dtype):
            return
        
        raise AttributeError(
            'The custom type or widget does not have the `cast_dtype` method. '
            'Please, implement it. The method should cast the value to the '
            'correct type.'
        )
    
    def getInfoButton(self, param_name, infoText):
        infoButton = widgets.infoPushButton()
        infoButton.param_name = param_name
        infoButton.setToolTip(
            f'Click to get more info about `{param_name}` parameter...'
        )
        infoButton.infoText = infoText
        infoButton.clicked.connect(self.showInfoParam)
        return infoButton
    
    def showInfoParam(self):
        text = self.sender().infoText
        text = html_utils.rst_urls_to_html(text)
        text = html_utils.rst_to_html(text)
        text = html_utils.paragraph(text)
        param_name = self.sender().param_name
        msg = widgets.myMessageBox(wrapText=False)
        msg.information(self, f'Info about `{param_name}` parameter', text)
        
class QDialogModelParams(QDialog):
    sigSecondChannelToggled = Signal(bool)
    def __init__(
            self, 
            init_params, 
            segment_params, 
            model_name, 
            is_tracker=False,
            url=None, 
            parent=None, 
            initLastParams=True, 
            posData=None, 
            channels=None, 
            currentChannelName=None, 
            segmFileEndnames=None,
            df_metadata=None, 
            force_postprocess_2D=False, 
            model_module=None,
            action_type='', 
            addPreProcessParams=True, 
            addPostProcessParams=True,
            extraParams=None, 
            extraParamsTitle=None, 
            ini_filename=None,
            add_additional_segm_params=False,
            hideOnClosing=False,
            useInput2AsSecondChannelToggle=False,
        ):
        self.cancel = True
        super().__init__(parent)
        self.hideOnClosing = hideOnClosing
        self.useInput2AsSecondChannelToggle = useInput2AsSecondChannelToggle
        self.channels = channels
        self.is_tracker = is_tracker
        self.currentChannelName = currentChannelName
        self.channelCombobox = None
        self.segmFileEndnames = segmFileEndnames
        self.df_metadata = df_metadata
        self.force_postprocess_2D = force_postprocess_2D

        self.skipSegmentation = False
        if len(segment_params) > 0:
            if segment_params[0].name.lower().find('skip_segmentation') != -1:
                self.skipSegmentation = True
                addPreProcessParams = False
            else:
                self.skipSegmentation = False
        if ini_filename is not None:
            self.ini_filename = ini_filename
        elif is_tracker:
            self.ini_filename = 'last_params_trackers.ini'
            addPreProcessParams = False
            addPostProcessParams = False
        else:
            self.ini_filename = 'last_params_segm_models.ini'

        self.addPreProcessParams = addPreProcessParams
        
        self.model_name = model_name

        self.setWindowTitle(f'{model_name} parameters')

        # Create main vertical layout and horizontal layout for two columns
        mainLayout = QVBoxLayout()
        
        gridLayout = QGridLayout()
        self.gridLayout = gridLayout
        
        loadFunc = self.loadLastSelection
        
        self.paramsGroupPosMapper = {}
        
        # LEFT COLUMN: Preprocessing params
        row, col = 0, 0
        preProcessLayout = None
        self.preProcessParamsWidget = None
        if addPreProcessParams:
            preProcessLayout = QVBoxLayout()
            self.preProcessParamsWidget = PreProcessParamsWidget(
                parent=self, addApplyButton=False
            )
            self.preProcessParamsWidget.setChecked(False)
            preProcessLayout.addWidget(self.preProcessParamsWidget)
            self.preProcessParamsWidget.sigLoadRecipe.connect(
                self.loadPreprocRecipe
            )
            gridLayout.addLayout(preProcessLayout, row, col, 1, 2)
            self.paramsGroupPosMapper[self.preProcessParamsWidget] = (row, col)
            gridLayout.addItem(QSpacerItem(10, 5), 0, col+1)
            # gridLayout.setColumnMinimumWidth(col+1, 15)
            col += 2 
        
        # Center COLUMN: Init, Segmentation/Eval
        row = 0
        self.secondColLayout = QVBoxLayout()
        self.initParamsScrollArea = widgets.ScrollArea()
        initParamsScrollAreaLayout = QVBoxLayout()
        self.initParamsScrollArea.setVerticalLayout(initParamsScrollAreaLayout)
        
        initGroupBox, self.init_argsWidgets = self.createGroupParams(
            init_params, 'Parameters for model initialization'
        )
        self.init_params = init_params
        initDefaultButton = widgets.reloadPushButton('Restore default')
        initLoadLastSelButton = widgets.OpenFilePushButton(
            'Load last parameters'
        )
        initLoadLastSelButton.setIcon(QIcon(':folder-open.svg'))
        initButtonsLayout = QHBoxLayout()
        initButtonsLayout.addStretch(1)
        initButtonsLayout.addWidget(initDefaultButton)
        initButtonsLayout.addWidget(initLoadLastSelButton)
        initDefaultButton.clicked.connect(self.restoreDefaultInit)
        initLoadLastSelButton.clicked.connect(
            partial(loadFunc, f'{self.model_name}.init', self.init_argsWidgets)
        )
        
        initParamsScrollAreaLayout.addWidget(initGroupBox)
        
        initParamsLayout = QVBoxLayout()
        initParamsLayout.addWidget(QLabel(f'<b>{initGroupBox.title()}</b>'))
        initGroupBox.setTitle('')
        initParamsLayout.addWidget(self.initParamsScrollArea)
        initParamsLayout.addLayout(initButtonsLayout)
        self.secondColLayout.addLayout(initParamsLayout)
        self.paramsGroupPosMapper[self.initParamsScrollArea] = (0, col)

        self.segmentParamsScrollArea = None
        if not self.skipSegmentation:
            self.segmentParamsScrollArea = widgets.ScrollArea()
            segmentParamsScrollAreaLayout = QVBoxLayout()
            self.segmentParamsScrollArea.setVerticalLayout(
                segmentParamsScrollAreaLayout
            )
            if action_type:
                runGroupboxTitle = f'Parameters for {action_type}'
            elif is_tracker:
                runGroupboxTitle = 'Parameters for tracking'
            else:
                runGroupboxTitle = 'Parameters for segmentation'
            
            segmentGroupBox, self.argsWidgets = self.createGroupParams(
                segment_params, runGroupboxTitle, 
                addChannelSelector=True
            ) 
            self.segment_params = segment_params
            self.segmentGroupBox = segmentGroupBox
            segmentDefaultButton = widgets.reloadPushButton('Restore default')
            segmentLoadLastSelButton = widgets.OpenFilePushButton(
                'Load last parameters'
            )
            segmentButtonsLayout = QHBoxLayout()
            segmentButtonsLayout.addStretch(1)
            segmentButtonsLayout.addWidget(segmentDefaultButton)
            segmentButtonsLayout.addWidget(segmentLoadLastSelButton)
            segmentDefaultButton.clicked.connect(self.restoreDefaultSegment)
            section = f'{self.model_name}.segment'
            segmentLoadLastSelButton.clicked.connect(
                partial(loadFunc, section, self.argsWidgets)
            )
            segmentParamsScrollAreaLayout.addWidget(segmentGroupBox)
            
            segmentParamsLayout = QVBoxLayout()
            segmentParamsLayout.addWidget(
                QLabel(f'<b>{segmentGroupBox.title()}</b>')
            )
            segmentGroupBox.setTitle('')
            segmentParamsLayout.addWidget(self.segmentParamsScrollArea)
            segmentParamsLayout.addLayout(segmentButtonsLayout)
            self.secondColLayout.addLayout(segmentParamsLayout)
            self.paramsGroupPosMapper[self.segmentParamsScrollArea] = (1, col)

        gridLayout.addLayout(self.secondColLayout, row, col)
        
        gridLayout.addItem(QSpacerItem(10, 5), 0, col+1)
        col += 2 
        
        # Buttons layout (spans both columns)
        buttonsLayout = QHBoxLayout()
        cancelButton = widgets.cancelPushButton(' Cancel ')
        okButton = widgets.okPushButton(' Ok ')
        
        enableLoadingSavingRecipe = (
            not is_tracker and (addPreProcessParams or addPostProcessParams)
        )
        
        buttonsLayout.addStretch(1)
        buttonsLayout.addWidget(cancelButton)
        buttonsLayout.addSpacing(20)
        if enableLoadingSavingRecipe:
            loadEntireRecipeButton = widgets.OpenFilePushButton(
                'Load saved recipe...'
            )
            saveEntireRecipeButton = widgets.savePushButton(
                'Save all parameters to recipe file...'
            )
            buttonsLayout.addWidget(loadEntireRecipeButton)
            buttonsLayout.addWidget(saveEntireRecipeButton)
            loadEntireRecipeButton.clicked.connect(self.loadEntireRecipe)
            saveEntireRecipeButton.clicked.connect(self.saveEntireRecipe)
            
        buttonsLayout.addWidget(okButton)

        buttonsLayout.setContentsMargins(0, 10, 0, 10)

        okButton.clicked.connect(self.ok_cb)
        cancelButton.clicked.connect(self.close)

        self.okButton = okButton            
        
        # Extra params in right column
        row = 0
        self.extraArgsWidgets = None
        self.extraParamsScrollArea = None
        if extraParams is not None:
            self.extraParamsScrollArea = widgets.ScrollArea()
            extraParamsScrollAreaLayout = QVBoxLayout()
            self.extraParamsScrollArea.setVerticalLayout(
                extraParamsScrollAreaLayout
            )
            if extraParamsTitle is None:
                extraParamsTitle = 'Additional parameters'

            self.extraGroupBox, self.extraArgsWidgets = self.createGroupParams(
                extraParams, extraParamsTitle
            )

            extraDefaultButton = widgets.reloadPushButton('Restore default')
            extraLoadLastSelButton = widgets.OpenFilePushButton(
                'Load last parameters'
            )
            extraButtonsLayout = QHBoxLayout()
            extraButtonsLayout.addStretch(1)
            extraButtonsLayout.addWidget(extraDefaultButton)
            extraButtonsLayout.addWidget(extraLoadLastSelButton)
            extraDefaultButton.clicked.connect(self.restoreDefaultExtra)
            section = f'{self.model_name}.extra'
            extraLoadLastSelButton.clicked.connect(
                partial(loadFunc, section, self.extraArgsWidgets)
            )

            extraParamsScrollAreaLayout.addWidget(self.extraGroupBox)
            
            extraParamsLayout = QVBoxLayout()
            extraParamsLayout.addWidget(QLabel(f'<b>{self.extraGroupBox.title()}</b>'))
            self.extraGroupBox.setTitle('')
            extraParamsLayout.addWidget(self.extraParamsScrollArea)
            extraParamsLayout.addLayout(extraButtonsLayout)
            self.paramsGroupPosMapper[self.extraParamsScrollArea] = (row, col)
            gridLayout.addLayout(extraParamsLayout, row, col)
            row += 1

        # Post-processing in right-most column
        self.postProcessGroupbox = None
        self.seeHereLabel = None
        thirdColumnLayout = QVBoxLayout()
        if addPostProcessParams:            
            # Add minimum size spinbox which is valid for all models
            postProcessGroupbox = PostProcessSegmParams(
                'Post-processing segmentation parameters', posData,
                force_postprocess_2D=force_postprocess_2D
            )
            postProcessGroupbox.setCheckable(True)
            postProcessGroupbox.setChecked(False)
            self.postProcessGroupbox = postProcessGroupbox

            thirdColumnLayout.addWidget(postProcessGroupbox)

            postProcDefaultButton = widgets.reloadPushButton('Restore default')
            postProcLoadLastSelButton = widgets.OpenFilePushButton(
                'Load last parameters'
            )
            postProcButtonsLayout = QHBoxLayout()
            postProcButtonsLayout.addStretch(1)
            postProcButtonsLayout.addWidget(postProcDefaultButton)
            postProcButtonsLayout.addWidget(postProcLoadLastSelButton)
            postProcDefaultButton.clicked.connect(self.restoreDefaultPostprocess)
            postProcLoadLastSelButton.clicked.connect(
                self.loadLastSelectionPostProcess
            )
            thirdColumnLayout.addLayout(postProcButtonsLayout)
            thirdColumnLayout.addSpacing(15)

            if url is not None:
                self.seeHereLabel = self.createSeeHereLabel(url)
                thirdColumnLayout.addWidget(
                    self.seeHereLabel, alignment=Qt.AlignCenter
                )
            
            self.paramsGroupPosMapper[self.preProcessParamsWidget] = (row, col)

        # Additional segmentation params in right column
        self.additionalSegmGroupbox = None
        if add_additional_segm_params:
            thirdColumnLayout.addWidget(widgets.QHLine())
            additionalSegmGroupbox = self.getAdditionalSegmParams()
            thirdColumnLayout.addWidget(additionalSegmGroupbox)
            self.additionalSegmGroupbox = additionalSegmGroupbox
            self.paramsGroupPosMapper[self.additionalSegmGroupbox] = (row, col)
        
        thirdColumnLayout.addStretch(1)
        gridLayout.addLayout(thirdColumnLayout, row, col)
        row += 1
        
        # Add everything to main layout
        mainLayout.addLayout(gridLayout)
        mainLayout.addSpacing(20)
        mainLayout.addLayout(buttonsLayout)

        self.configPars = self.readLastSelection()
        if self.configPars is None:
            initLoadLastSelButton.setDisabled(True)
            segmentLoadLastSelButton.setDisabled(True)
            if self.postProcessGroupbox is not None:
                postProcLoadLastSelButton.setDisabled(True)

        if initLastParams:
            initLoadLastSelButton.click()
            if not self.skipSegmentation:
                segmentLoadLastSelButton.click()
            
            if self.extraArgsWidgets is not None:
                extraLoadLastSelButton.click()
        
            if self.postProcessGroupbox is not None:
                postProcLoadLastSelButton.click()

        try:
            self.connectCustomSignals(model_module)
        except Exception as e:
            printl(traceback.format_exc())
        
        self.setLayout(mainLayout)
        self.setFont(fonts.font)
        # self.setModal(True)
        
    def _exit_local_loop_if_running(self):
        if not hasattr(self, 'loop'):
            return
        try:
            if self.loop.isRunning():
                self.loop.exit()
        except Exception:
            pass
    
    def warningNoSegmRecipes(self):
        msg = widgets.myMessageBox(wrapText=False)
        txt = html_utils.paragraph(
            'No segmentation recipes found!<br><br>'
            'To create a segmentation recipe you need click on '
            '<code>Save all parameters to recipe file...</code> '
            'button.'
        )
        msg.warning(self, 'No segmentation recipes found!', txt)
    
    def selectIniFileToLoadEntireRecipe(self):
        import qtpy.compat
        recipe_filepath = qtpy.compat.getopenfilename(
            parent=self, 
            caption='Select INI file to load entire recipe', 
            filters='INI (*.ini);;All Files (*)'
        )[0]
        if not recipe_filepath:
            return
        
        self.loadRecipeFromFilepath(recipe_filepath)
        
        txt = html_utils.paragraph(
            'Done!<br><br>'
            'Segmentation recipe loaded from:'
        )
        msg = widgets.myMessageBox()
        msg.information(
            self, 'Segmentation recipe loaded!', txt, 
            commands=(recipe_filepath,),
            path_to_browse=os.path.dirname(recipe_filepath)
        )
        
        print('Done. Segmentation recipe loaded from:', recipe_filepath)

    def loadEntireRecipe(self):
        segm_recipes_path_model = os.path.join(
            segm_recipes_path, self.model_name
        )

        if not os.path.exists(segm_recipes_path_model):
            # self.warningNoSegmRecipes()
            self.selectIniFileToLoadEntireRecipe()
            return
    
        recipe_files = os.listdir(segm_recipes_path_model)

        if not recipe_files:
            # self.warningNoSegmRecipes()
            self.selectIniFileToLoadEntireRecipe()
            return
        
        headerLabels = ['Name', 'Date Created']
        items = []
        for recipe_file in recipe_files:
            cp = config.ConfigParser()
            cp.read(os.path.join(segm_recipes_path_model, recipe_file))
            date_created = cp['info']['created_on']
            items.append((recipe_file, date_created))

        browseButton = widgets.browseFileButton(
            'Select INI file...',
            title='Select INI file to load entire recipe',
            openFolder=False,
            start_dir=myutils.getMostRecentPath(),
            ext={'INI': '.ini'}
        )
        win = QTreeDialog(
            items,
            headerLabels=headerLabels,
            title='Select a segmentation recipe to load',
            infoText='Select a segmentation recipe to load:<br>',
            path_to_browse=segm_recipes_path_model,
            additional_buttons=(browseButton, )
        )
        browseButton.sigPathSelected.connect(
            partial(
                self.entireRecipeIniFileSelected, 
                selectRecipeWin=win, 
                sender=browseButton
            )
        )
        win.exec_()
        if win.cancel or not hasattr(win, 'selectedText'):
            print('Loading segmentation recipe cancelled.')
            return
        
        if win.clickedButton == browseButton:
            recipe_filepath = win.selectedIniFilepath
        else:
            recipe_filename = win.selectedText
            recipe_filepath = os.path.join(
                segm_recipes_path_model, recipe_filename
            )
        
        self.loadRecipeFromFilepath(recipe_filepath)
        
        txt = html_utils.paragraph(
            'Done!<br><br>'
            'Segmentation recipe loaded from:'
        )
        msg = widgets.myMessageBox()
        msg.information(
            self, 'Segmentation recipe laoded!', txt, 
            commands=(recipe_filepath,),
            path_to_browse=os.path.dirname(recipe_filepath)
        )
        
        print('Done. Segmentation recipe loaded from:', recipe_filepath)
    
    def entireRecipeIniFileSelected(
            self, recipe_filepath, selectRecipeWin=None, sender=None
        ):
        selectRecipeWin.selectedText = 'None'
        selectRecipeWin.clickedButton = sender
        selectRecipeWin.selectedIniFilepath = recipe_filepath
        selectRecipeWin.cancel = False
        selectRecipeWin.close()

    def loadRecipeFromFilepath(self, recipe_filepath):
        cp = config.ConfigParser()
        cp.read(recipe_filepath)
        
        self.loadPreprocRecipe(configPars=cp)
        self.loadLastSelection(
            f'{self.model_name}.init', self.init_argsWidgets, configPars=cp
        )
        self.loadLastSelection(
            f'{self.model_name}.segment', self.argsWidgets, configPars=cp
        )
        if self.extraArgsWidgets:
            self.loadLastSelection(
                f'{self.model_name}.extra', self.extraArgsWidgets, configPars=cp
            )
        self.loadLastSelectionPostProcess(configPars=cp)
    
    def saveEntireRecipe(self):
        segm_recipes_path_model = os.path.join(
            segm_recipes_path, self.model_name
        )
        try:
            existingNames=os.listdir(segm_recipes_path_model)
        except FileNotFoundError:
            existingNames = []

        win = filenameDialog(
            title='Filename for segmentation recipe',
            basename='segmentation_recipe',
            ext='.ini',
            hintText='Insert a <b>filename</b> for the segmentation recipe:',
            allowEmpty=False,
            parent=self,
            existingNames=existingNames
        )
        win.exec_()
        if win.cancel:
            return
        
        ini_filename = win.filename
        os.makedirs(segm_recipes_path, exist_ok=True)
        os.makedirs(segm_recipes_path_model, exist_ok=True)
        ini_filepath = os.path.join(segm_recipes_path_model, ini_filename)
        
        configPars = self.getConfigPars(create_new=True)

        if hasattr(self, 'reduceMemUsageToggle'):
            configPars[f'{self.model_name}.additional_segm_params'] = {}
            reduceMemoryUsage = self.reduceMemUsageToggle.isChecked()
            option = self.reduceMemUsageToggle.label
            configPars[f'{self.model_name}.additional_segm_params'][option] = (
                str(reduceMemoryUsage)
            )
        
        configPars['info'] = {}
        configPars['info']['created_on'] = datetime.datetime.now().strftime(
            r'%Y/%m/%d %H:%M'
        )
        
        with open(ini_filepath, 'w') as configfile:
            configPars.write(configfile)
        
        txt = html_utils.paragraph(
            'Done!<br><br>'
            'Segmentation recipe saved to:'
        )
        msg = widgets.myMessageBox()
        msg.information(
            self, 'Segmnentation recipe saved!', txt, 
            commands=(ini_filepath,),
            path_to_browse=os.path.dirname(ini_filepath)
        )
        
        print('Done. Segmentation recipe saved to:', ini_filepath)
    
    def getAdditionalSegmParams(self):
        additionalSegmGroupbox = QGroupBox('Additional segmentation parameters')
        local_row = 0
        additionalSegmLayout = QGridLayout()
        option = 'Reduce memory usage'
        additionalSegmLayout.addWidget(
            QLabel(f'{option}:  '), local_row, 0, 
            alignment=Qt.AlignRight
        )
        self.reduceMemUsageToggle = widgets.Toggle()
        additionalSegmLayout.addWidget(
            self.reduceMemUsageToggle, local_row, 1, 1, 2, 
            alignment=Qt.AlignCenter
        )
        self.reduceMemUsageToggle.label = option
        reduceMemUsageInfoButton = widgets.infoPushButton()
        additionalSegmLayout.addWidget(reduceMemUsageInfoButton, local_row, 3)
        reduceMemUsageInfoButton.clicked.connect(
            self.showInfoReduceMemUsage
        )
        additionalSegmLayout.setColumnStretch(0, 0)
        additionalSegmLayout.setColumnStretch(1, 1)
        additionalSegmLayout.setColumnStretch(3, 0)
        additionalSegmGroupbox.setLayout(additionalSegmLayout)
        return additionalSegmGroupbox
    
    def showInfoReduceMemUsage(self):
        infoText = html_utils.paragraph(f"""
            If you are experiencing memory issues, you can try reducing the 
            memory usage by toggling this option.<br><br>
            This will reduce the memory usage by segmenting timelapse data 
            frame-by-frame instead of all frames at once.
        """)
        msg = widgets.myMessageBox(wrapText=False)
        msg.information(
            self, 'Reduce memory usage', infoText
        )
        
    def loadPreprocRecipe(self, configPars=None):
        if self.configPars is None and configPars is None:
            return
        
        if configPars is None:
            configPars = self.configPars
        
        preprocConfigPars = {}
        for section in configPars.sections():
            if not section.startswith(f'{self.model_name}.preprocess'):
                continue      
            
            preprocConfigPars[section] = configPars[section]
        
        if not preprocConfigPars:
            return
        
        self.preProcessParamsWidget.loadRecipe(preprocConfigPars)
    
    def connectCustomSignals(self, model_module):
        if model_module is None:
            return

        if not hasattr(model_module, 'CustomSignals'):
            return
        
        customSignals = model_module.CustomSignals()
        for slot_info in customSignals.slots_info:
            group = slot_info['group']
            widget_name = slot_info['widget_name']
            if group == 'init':
                ArgsWidgets_list = self.init_argsWidgets
            else:
                ArgsWidgets_list = self.argsWidgets
            for argwidget in ArgsWidgets_list:
                if argwidget.name == widget_name:
                    signal = getattr(argwidget.widget, slot_info['signal'])
                    signal.connect(partial(slot_info['slot'], self))
                    break
    
    def selectedFeaturesRange(self):
        if self.postProcessGroupbox is None:
            return {}
        return self.postProcessGroupbox.selectedFeaturesRange()

    def groupedFeatures(self):
        if self.postProcessGroupbox is None:
            return {}
        return self.postProcessGroupbox.groupedFeatures()
    
    def setChannelNames(self, chNames):
        if not hasattr(self, 'channelsCombobox'):
            return
        
        items = ['None']
        items.extend(chNames)
        self.channelsCombobox.addItems(items)
    
    def getValueFromMetadata(self, name):
        try:
            value = self.df_metadata.at[name, 'values']
        except Exception as e:
            # traceback.print_exc()
            value = None
        return value

    def criticalSegmFileRequiredButNoneAvailable(self):
        model_name = f'{self.model_name} model'
        action_txt = (
            'Please, segment the correct channel before using '
            f'{self.model_name}.'
        )
        if self.model_name == 'skip_segmentation':
            model_name = 'Skipping the segmentation'
            action_txt = (
                'To be able to skip the segmentation step, you need '
                'create at least one segmentation file.'
            )
        txt = html_utils.paragraph(f"""
            <b>{model_name}</b> 
            <b>requires an additional segmentation file</b> 
            but there are none available!<br><br>
            {action_txt}
            <br><br>Thank you for you patience!
        """)
        msg = widgets.myMessageBox(wrapText=False)
        msg.warning(self, 'Segmentation file required', txt)
        raise FileNotFoundError(
            'Model requires segmentation file but none are available.'
        )
    
    
    def checkAddSegmEndnameCombobox(self, ArgSpec, groupBoxLayout, row):
        if ArgSpec.name != 'Auxiliary segmentation file':
            return False
        
        if self.segmFileEndnames is None or not self.segmFileEndnames:
            self.criticalSegmFileRequiredButNoneAvailable()
        
        label = QLabel(f'{ArgSpec.name}:  ')
        groupBoxLayout.addWidget(
            label, row, 0, alignment=Qt.AlignRight
        )
        items = self.segmFileEndnames
        self.segmEndnameCombobox = widgets.QCenteredComboBox()
        self.segmEndnameCombobox.addItems(items)
        groupBoxLayout.addWidget(self.segmEndnameCombobox, row, 1, 1, 2)
        return True
        
    
    def createGroupParams(self, ArgSpecs_list, groupName, addChannelSelector=False):
        ArgsWidgets_list = []
        groupBox = QGroupBox(groupName)
        groupBoxLayout = QGridLayout()

        start_row = 0
        if self.is_tracker and self.channels is not None and addChannelSelector:
            label = QLabel(f'Input image:  ')
            groupBoxLayout.addWidget(
                label, start_row, 0, alignment=Qt.AlignRight
            )
            items = ['None', *self.channels]
            self.channelCombobox = widgets.QCenteredComboBox()
            self.channelCombobox.addItems(items)
            groupBoxLayout.addWidget(self.channelCombobox, start_row, 1, 1, 2)
            if self.currentChannelName is not None:
                self.channelCombobox.setCurrentText(self.currentChannelName)
            infoText = (
                'Some trackers require the intensity image as input.<br><br>'
                'If this one does not require it, leave the selected value '
                'to `None`.'
            )
            infoButton = self.getInfoButton('Input image', infoText)
            groupBoxLayout.addWidget(infoButton, start_row, 3)
            start_row += 1
        
        addSecondChannelSelector = addChannelSelector
        if len(ArgSpecs_list) > 0:
            if addSecondChannelSelector and ArgSpecs_list[0].docstring is not None:
                isSingleChannel = ArgSpecs_list[0].docstring.lower().find(
                    'single channel only'
                ) != -1
                if isSingleChannel:
                    addSecondChannelSelector = False
        
        isDualChannelModel = (
            self.model_name.find('cellpose') != -1 
            or any([
                _types.is_second_channel_type(ArgSpec.type) 
                for ArgSpec in ArgSpecs_list
            ])
        )
        askSecondChannel = isDualChannelModel and addSecondChannelSelector
        
        if askSecondChannel:
            label = QLabel('Second channel (optional):  ')
            groupBoxLayout.addWidget(label, start_row, 0, alignment=Qt.AlignRight)
            infoText = (
                'Some models can merge two channels (e.g., cyto + '
                'nucleus) to obtain better perfomance.\n\n'
                'Select a channel as additional input to the model.'
            )
            if self.useInput2AsSecondChannelToggle:
                self.passInput2AsSecondChannelToggle = widgets.Toggle()
                groupBoxLayout.addWidget(
                    self.passInput2AsSecondChannelToggle,
                    start_row, 1, 1, 2, alignment=Qt.AlignCenter
                )
                infoText = (
                    'Enable this to pass workflow Input 2 as the model second '
                    'channel.\n\nIf disabled, no second channel is used.'
                )
                if hasattr(self, 'passInput2AsSecondChannelToggled_cb'):
                    self.passInput2AsSecondChannelToggle.toggled.connect(
                    self.passInput2AsSecondChannelToggled_cb
                )
            else:
                self.channelsCombobox = widgets.QCenteredComboBox()
                groupBoxLayout.addWidget(self.channelsCombobox, start_row, 1, 1, 2)
            infoButton = self.getInfoButton('Second channel', infoText)
            groupBoxLayout.addWidget(infoButton, start_row, 3)
            start_row += 1
        
        exclusive_withs = dict()
        default_exclusives = dict()
        row_mapper = dict()
        for row, ArgSpec in enumerate(ArgSpecs_list):
            if _types.is_second_channel_type(ArgSpec.type):
                continue
            
            if _types.is_widget_not_required(ArgSpec):
                continue
            
            row = row + start_row
            skip = self.checkAddSegmEndnameCombobox(
                ArgSpec, groupBoxLayout, row
            )
            if skip:
                continue
            
            arg_name = ArgSpec.name         
            var_name = arg_name.replace('_', ' ')
            var_name = f'{var_name[0].upper()}{var_name[1:]}'
            label = QLabel(f'{var_name}:  ')
            metadata_val = self.getValueFromMetadata(ArgSpec.name)
            groupBoxLayout.addWidget(label, row, 0, alignment=Qt.AlignRight)
            try:
                values = ArgSpec.type().values
                isCustomListType = True
            except Exception as err:
                isCustomListType = False
            
            isVectorEntry = False
            try:
                if isinstance(ArgSpec.type(), _types.Vector):
                    isVectorEntry = True
            except Exception as err:
                pass
            
            isFolderPath = False
            try:
                if isinstance(ArgSpec.type(), _types.FolderPath):
                    isFolderPath = True
            except Exception as err:
                pass

            try:
                exclusive_with = ArgSpec.type().is_exclusive_with
            except Exception as err:
                exclusive_with = []
            
            try:
                default_exclusive = ArgSpec.type().default_exclusive
            except Exception as err:
                default_exclusive = ''

            exclusive_withs[arg_name] = exclusive_with
            default_exclusives[arg_name] = default_exclusive
            row_mapper[arg_name] = row
            
            isCustomWidget = hasattr(ArgSpec.type, 'isWidget')
            
            if isCustomWidget:
                widget = ArgSpec.type().widget
                defaultVal = ArgSpec.default
                valueSetter = widget.setValue
                valueGetter = widget.value
                changeSig = widget.sigValueChanged
                groupBoxLayout.addWidget(widget, row, 1, 1, 2)
            elif isVectorEntry:
                vectorLineEdit = widgets.VectorLineEdit()
                vectorLineEdit.setValue(ArgSpec.default)
                defaultVal = ArgSpec.default
                valueSetter = widgets.VectorLineEdit.setValue
                valueGetter = widgets.VectorLineEdit.value
                changeSig = vectorLineEdit.valueChanged
                widget = vectorLineEdit
                groupBoxLayout.addWidget(vectorLineEdit, row, 1, 1, 2)
            elif isFolderPath:
                folderPathControl = widgets.FolderPathControl()
                folderPathControl.setText(str(ArgSpec.default))
                widget = folderPathControl
                defaultVal = str(ArgSpec.default)
                valueSetter = widgets.FolderPathControl.setText
                valueGetter = widgets.FolderPathControl.path
                changeSig = widget.sigValueChanged
                groupBoxLayout.addWidget(folderPathControl, row, 1, 1, 2)
            elif ArgSpec.type == bool:
                booleanGroup = QButtonGroup()
                booleanGroup.setExclusive(True)
                checkBox = widgets.Toggle()
                checkBox.setChecked(ArgSpec.default)
                defaultVal = ArgSpec.default
                valueSetter = widgets.Toggle.setChecked
                valueGetter = widgets.Toggle.isChecked
                changeSig = checkBox.toggled
                widget = checkBox
                groupBoxLayout.addWidget(
                    checkBox, row, 1, 1, 2, alignment=Qt.AlignCenter
                )
            elif ArgSpec.type == int:
                spinBox = widgets.SpinBox()
                if metadata_val is None:
                    spinBox.setValue(ArgSpec.default)
                else:
                    spinBox.setValue(int(metadata_val))
                    spinBox.isMetadataValue = True
                defaultVal = ArgSpec.default
                valueSetter = QSpinBox.setValue
                valueGetter = QSpinBox.value
                changeSig = spinBox.sigValueChanged
                widget = spinBox
                groupBoxLayout.addWidget(spinBox, row, 1, 1, 2)
            elif ArgSpec.type == float:
                doubleSpinBox = widgets.FloatLineEdit()
                if metadata_val is None:
                    doubleSpinBox.setValue(ArgSpec.default)
                else:
                    doubleSpinBox.setValue(float(metadata_val))
                    doubleSpinBox.isMetadataValue = True
                widget = doubleSpinBox
                defaultVal = ArgSpec.default
                valueSetter = widgets.FloatLineEdit.setValue
                valueGetter = widgets.FloatLineEdit.value
                changeSig = doubleSpinBox.valueChanged
                groupBoxLayout.addWidget(doubleSpinBox, row, 1, 1, 2)
            elif ArgSpec.type == os.PathLike:
                filePathControl = widgets.filePathControl()
                filePathControl.setText(str(ArgSpec.default))
                widget = filePathControl
                defaultVal = str(ArgSpec.default)
                valueSetter = widgets.filePathControl.setText
                valueGetter = widgets.filePathControl.path
                changeSig = filePathControl.sigValueChanged
                groupBoxLayout.addWidget(filePathControl, row, 1, 1, 2)
            elif isCustomListType:
                items = ArgSpec.type().values
                defaultVal = str(ArgSpec.default)
                combobox = widgets.AlphaNumericComboBox()
                combobox.addItems(items)
                combobox.setCurrentValue(defaultVal)
                valueSetter = widgets.AlphaNumericComboBox.setCurrentValue
                valueGetter = widgets.AlphaNumericComboBox.currentValue
                changeSig = combobox.currentTextChanged
                widget = combobox
                groupBoxLayout.addWidget(combobox, row, 1, 1, 2)
            else:
                lineEdit = QLineEdit()
                lineEdit.setText(str(ArgSpec.default))
                lineEdit.setAlignment(Qt.AlignCenter)
                widget = lineEdit
                defaultVal = str(ArgSpec.default)
                valueSetter = QLineEdit.setText
                valueGetter = QLineEdit.text
                changeSig = lineEdit.editingFinished
                groupBoxLayout.addWidget(lineEdit, row, 1, 1, 2)
            
            if ArgSpec.desc:
                infoButton = self.getInfoButton(ArgSpec.name, ArgSpec.desc)
                groupBoxLayout.addWidget(infoButton, row, 3)
            
            argsInfo = ArgWidget(
                name=ArgSpec.name,
                type=ArgSpec.type,
                widget=widget,
                defaultVal=defaultVal,
                valueSetter=valueSetter,
                valueGetter=valueGetter,
                changeSig=changeSig
            )
            ArgsWidgets_list.append(argsInfo)
        
        exclusive_group = core.connected_components_in_undirected_graph(
            exclusive_withs
        )

        for group in exclusive_group:
            if len(group) == 1:
                continue
            for arg_name in group:
                default_exclusive = default_exclusives[arg_name]
                row = row_mapper[arg_name]

                argsInfo = ArgsWidgets_list[row]
                valueSetter = argsInfo.valueSetter
                widget = argsInfo.widget
                valueGetter = argsInfo.valueGetter

                argsInfo.valueGetter = qutils.replace_certain_vals(
                    argsInfo.valueGetter, default_exclusive, None
                )

                for arg_name_other in group:
                    if arg_name == arg_name_other:
                        continue
                    row_other = row_mapper[arg_name_other]
                    argsInfo_other = ArgsWidgets_list[row_other]
                    changeSig_other = argsInfo_other.changeSig
                    changeSig_other.connect(
                        partial(qutils.set_exclusive_valueSetter, widget, 
                                valueSetter, default_exclusive)
                    )

        groupBoxLayout.setColumnStretch(0, 0)
        groupBoxLayout.setColumnStretch(1, 1)
        groupBoxLayout.setColumnStretch(3, 0)
        nrows = groupBoxLayout.rowCount()
        groupBoxLayout.setRowStretch(nrows, 1)
        
        groupBox.setLayout(groupBoxLayout)
        return groupBox, ArgsWidgets_list

    def getInfoButton(self, param_name, infoText):
        infoButton = widgets.infoPushButton()
        infoButton.param_name = param_name
        infoButton.setToolTip(
            f'Click to get more info about `{param_name}` parameter...'
        )
        infoButton.infoText = infoText
        infoButton.clicked.connect(self.showInfoParam)
        return infoButton
    
    def showInfoParam(self):
        text = self.sender().infoText
        text = text.replace('\n', '<br>')
        text = html_utils.rst_urls_to_html(text)
        text = html_utils.rst_to_html(text)
        text = html_utils.paragraph(text)
        param_name = self.sender().param_name
        msg = widgets.myMessageBox(wrapText=False)
        msg.information(self, f'Info about `{param_name}` parameter', text)
    
    def restoreDefaultInit(self):
        for argWidget in self.init_argsWidgets:
            defaultVal = argWidget.defaultVal
            widget = argWidget.widget
            valueSetter = argWidget.valueSetter
            qutils.set_exclusive_valueSetter(
                widget, valueSetter, defaultVal
            )

    def restoreDefaultSegment(self):
        for argWidget in self.argsWidgets:
            defaultVal = argWidget.defaultVal
            widget = argWidget.widget
            valueSetter = argWidget.valueSetter
            qutils.set_exclusive_valueSetter(
                widget, valueSetter, defaultVal
            )

    def restoreDefaultExtra(self):
        for argWidget in self.extraArgsWidgets:
            defaultVal = argWidget.defaultVal
            widget = argWidget.widget
            valueSetter = argWidget.valueSetter
            qutils.set_exclusive_valueSetter(
                widget, valueSetter, defaultVal
            )

    def restoreDefaultPostprocess(self):
        self.postProcessGroupbox.restoreDefault()

    def readLastSelection(self):
        self.ini_path = os.path.join(settings_folderpath, self.ini_filename)
        
        if not os.path.exists(self.ini_path):
            return None

        print(f'Reading last selected parameters from: {self.ini_path}')
        configPars = config.ConfigParser()
        configPars.read(self.ini_path)
        return configPars

    def setValuesFromParams(self, init_params, segment_params, extra_params=None):
        sections = {
            f'{self.model_name}.init': (init_params, self.init_argsWidgets),
            f'{self.model_name}.segment': (segment_params, self.argsWidgets),
        }
        if extra_params is not None:
            sections[f'{self.model_name}.extra'] = (
                extra_params, self.extraArgsWidgets
            )
            
        for section, values in sections.items():
            params, argWidgetList = values
            for argWidget in argWidgetList:
                val = params.get(argWidget.name)
                widget = argWidget.widget
                if val is None:
                    continue
                casters = [lambda x: x, int, float, str, bool]
                for caster in casters:
                    try:
                        argWidget.valueSetter(widget, caster(val))
                        break
                    except Exception as e:
                        continue
    
    def loadLastSelection(
            self, section, argWidgetList, checked=False, configPars=None
        ):        
        if self.configPars is None and configPars is None:
            return

        if configPars is None:
            configPars = self.configPars
        
        getters = ['getboolean', 'getint', 'getfloat', 'get']
        try:
            options = configPars.options(section)
        except Exception:
            return
        
        for argWidget in argWidgetList:
            option = argWidget.name
            val = None
            for getter in getters:
                try:
                    val = getattr(configPars, getter)(section, option)
                    break
                except Exception as err:
                    pass
            widget = argWidget.widget
            
            if hasattr(widget, 'isMetadataValue'):
                continue
            if val is None:
                continue
            
            casters = [lambda x: x, int, float, str, bool]
            for caster in casters:
                try:
                    val = caster(val)
                    valueSetter = argWidget.valueSetter
                    qutils.set_exclusive_valueSetter(
                        widget, valueSetter, val
                    )
                    break
                except Exception as e:
                    printl(traceback.format_exc())
                    continue

    def loadLastSelectionPostProcess(self, checked=False, configPars=None):
        if self.postProcessGroupbox is None:
            return
        
        postProcessSection = f'{self.model_name}.postprocess'

        if isinstance(configPars, bool):
            configPars = None

        if configPars is None:
            configPars = self.configPars

        if postProcessSection in configPars.sections():
            try:
                minSize = configPars.getint(
                    postProcessSection, 'minSize', fallback=10
                )
            except ValueError:
                minSize = 10

            try:
                minSolidity = configPars.getfloat(
                    postProcessSection, 'minSolidity', fallback=0.5
                )
            except ValueError:
                minSolidity = 0.5

            try: 
                maxElongation = configPars.getfloat(
                    postProcessSection, 'maxElongation', fallback=3
                )
            except ValueError:
                maxElongation = 3
            
            try:
                minObjSizeZ = configPars.getint(
                    postProcessSection, 'min_obj_no_zslices', fallback=3
                )
            except ValueError:
                minObjSizeZ = 3
            
            kwargs = {
                'min_solidity': minSolidity,
                'min_area': minSize,
                'max_elongation': maxElongation,
                'min_obj_no_zslices': minObjSizeZ
            }
            self.postProcessGroupbox.restoreFromKwargs(kwargs)

            applyPostProcessing = configPars.getboolean(
                postProcessSection, 'applyPostProcessing',
                fallback=configPars.getboolean(
                    postProcessSection, 'applied_postprocessing', fallback=False
                ),
            )
            self.postProcessGroupbox.setChecked(applyPostProcessing)

        customPostProcessSection = f'{self.model_name}.custom_postprocess'
        if customPostProcessSection not in configPars.sections():
            return
        
        selectFeaturesWidget = (
            self.postProcessGroupbox.selectedFeaturesDialog.groupbox
        )
        selectFeaturesWidget.resetFields()
        f = 0
        for col_name, value in configPars[customPostProcessSection].items():
            low, high = value.split(',')
            low = low.strip()
            high = high.strip()
            if f > 0:
                selectFeaturesWidget.addFeatureField()

            selector = selectFeaturesWidget.selectors[f]
            selector.selectButton.setText(col_name)
            selector.selectButton.setFlat(True)

            feature_group = measurements.get_metric_group_name(col_name)
            selector.featureGroup = feature_group

            if low != 'None':
                try:
                    low_val = int(low)
                except ValueError:
                    low_val = float(low)

                selector.lowRangeWidgets.checkbox.setChecked(True)
                selector.lowRangeWidgets.spinbox.setValue(low_val)

            if high != 'None':
                try:
                    high_val = int(high)
                except ValueError:
                    high_val = float(high)

                selector.highRangeWidgets.checkbox.setChecked(True)
                selector.highRangeWidgets.spinbox.setValue(high_val)

            f += 1

    def createSeeHereLabel(self, url):
        htmlTxt = f'<a href=\"{url}">here</a>'
        seeHereLabel = QLabel()
        seeHereLabel.setText(f"""
            <p style="font-size:13px">
                See {htmlTxt} for details on the parameters
            </p>
        """)
        seeHereLabel.setTextFormat(Qt.RichText)
        seeHereLabel.setTextInteractionFlags(Qt.TextBrowserInteraction)
        seeHereLabel.setOpenExternalLinks(True)
        seeHereLabel.setStyleSheet("padding:12px 0px 0px 0px;")
        return seeHereLabel

    def argsWidgets_to_kwargs(self, argsWidgets):
        kwargs_dict = {
            argWidget.name:argWidget.valueGetter(argWidget.widget)
            for argWidget in argsWidgets
        }
        return kwargs_dict

    def getInitKwargs(self):
        init_kwargs = self.argsWidgets_to_kwargs(self.init_argsWidgets)
        if hasattr(self, 'segmEndnameCombobox'):
            init_kwargs['segm_endname'] = (
                self.segmEndnameCombobox.currentText()
            )
        
        return init_kwargs
    
    def getModelKwargs(self):
        if self.skipSegmentation:
            return {}
        
        return self.argsWidgets_to_kwargs(self.argsWidgets)
    
    def getExtraKwargs(self):
        if self.extraArgsWidgets is None:
            return {}
        
        return self.argsWidgets_to_kwargs(self.extraArgsWidgets)
    
    def ok_cb(self, checked):
        self.cancel = False
        self.preproc_recipe = None
        if self.preProcessParamsWidget is not None:
            self.preproc_recipe = self.preProcessParamsWidget.recipe()
            if self.preproc_recipe is None:
                return
            
        self.init_kwargs = self.getInitKwargs()

        if self.extraArgsWidgets:
            self.extra_kwargs = self.getExtraKwargs()

        self.model_kwargs = self.getModelKwargs()
        self.segment_kwargs = self.model_kwargs

        if self.postProcessGroupbox is not None:
            self.applyPostProcessing = self.postProcessGroupbox.isChecked()
            self.standardPostProcessKwargs = self.postProcessGroupbox.kwargs()
        self.secondChannelName = None
        if hasattr(self, 'passInput2AsSecondChannelToggle'):
            if self.passInput2AsSecondChannelToggle.isChecked():
                self.secondChannelName = '__input_2__'
        elif hasattr(self, 'channelsCombobox'):
            self.secondChannelName = self.channelsCombobox.currentText()
        if self.secondChannelName == 'None':
            self.secondChannelName = None
        self.inputChannelName = 'None'
        if self.channelCombobox is not None:
            self.inputChannelName = self.channelCombobox.currentText()
        
        self.reduceMemoryUsage = False
        if hasattr(self, 'reduceMemUsageToggle'):
            self.reduceMemoryUsage = self.reduceMemUsageToggle.isChecked()
        self.customPostProcessFeatures = self.selectedFeaturesRange()
        self.customPostProcessGroupedFeatures = self.groupedFeatures()

        if self.hideOnClosing:
            self.hide()
            self._exit_local_loop_if_running()
            return

        self.saveLastSelection()

        self.freePosData()
        self.close()

    def freePosData(self):
        if hasattr(self, 'postProcessGroupbox'):
            try:
                for selector in self.postProcessGroupbox.selectedFeaturesDialog.groupbox.selectors:
                    qutils.hardDelete(selector)
            except AttributeError:
                pass
            try:
                qutils.hardDelete(self.postProcessGroupbox.selectedFeaturesDialog.groupbox)
            except AttributeError:
                pass
            try:
                qutils.hardDelete(self.postProcessGroupbox.selectedFeaturesDialog)
            except AttributeError:
                pass
            try:
                qutils.hardDelete(self.postProcessGroupbox)
            except AttributeError:
                pass

    def getConfigPars(self, create_new=False):
        if self.configPars is None or create_new:
            configPars = config.ConfigParser()
        else:
            configPars = self.configPars
        
        if self.preProcessParamsWidget is not None:
            preprocCp = self.preProcessParamsWidget.recipeConfigPars(
                self.model_name
            )
            for section in preprocCp.sections():
                configPars[section] = preprocCp[section]
        
        configPars[f'{self.model_name}.init'] = {}
        configPars[f'{self.model_name}.segment'] = {}
        configPars[f'{self.model_name}.extra'] = {}

        init_kwargs = self.getInitKwargs()
        model_kwargs = self.getModelKwargs()
        
        for key, val in init_kwargs.items():
            configPars[f'{self.model_name}.init'][key] = str(val)
        for key, val in model_kwargs.items():
            configPars[f'{self.model_name}.segment'][key] = str(val)
        if self.extraArgsWidgets:
            extra_kwargs = self.getExtraKwargs()
            for key, val in extra_kwargs.items():
                configPars[f'{self.model_name}.extra'][key] = str(val)

        configPars[f'{self.model_name}.postprocess'] = {}
        if self.postProcessGroupbox is not None:
            postProcKwargs = self.postProcessGroupbox.kwargs()
            postProcessConfig = configPars[f'{self.model_name}.postprocess']
            postProcessConfig['minSize'] = str(postProcKwargs['min_area'])
            postProcessConfig['minSolidity'] = str(postProcKwargs['min_solidity'])
            postProcessConfig['maxElongation'] = str(
                postProcKwargs['max_elongation']
            )
            postProcessConfig['min_obj_no_zslices'] = str(
                postProcKwargs['min_obj_no_zslices']
            )
            postProcessConfig['applyPostProcessing'] = str(
                self.postProcessGroupbox.isChecked()
            )
        
        custom_postproc_section = f'{self.model_name}.custom_postprocess'
        configPars[custom_postproc_section] = {}
        if self.postProcessGroupbox is not None:
            selectFeaturesWidget = (
                self.postProcessGroupbox.selectedFeaturesDialog.groupbox
            )
            for selector in selectFeaturesWidget.selectors:
                col_name = selector.selectButton.text()
                lowStr = 'None'
                highStr = 'None'
                if selector.lowRangeWidgets.checkbox.isChecked():
                    lowVal = selector.lowRangeWidgets.spinbox.value()
                    lowStr = str(lowVal)
                if selector.highRangeWidgets.checkbox.isChecked():
                    highVal = selector.highRangeWidgets.spinbox.value()
                    highStr = str(highVal)

                configPars[custom_postproc_section][col_name] = (
                    f'{lowStr}, {highStr}'
                )

        
        return configPars
    
    def saveLastSelection(self):
        self.configPars = self.getConfigPars()
        with open(self.ini_path, 'w') as configfile:
            self.configPars.write(configfile)

        mode = 'Segmentation' if not self.is_tracker else 'Tracking'
        
        print(f'{mode} parameters saved at "{self.ini_path}"')
        
    def exec_(self):
        self.show(block=True)

    def show(self, block=False):
        _window_stacking.set_window_flags_on_top(self, Qt.Window)
        super().show()
        if self.model_name == 'thresholding':
            self.segmentGroupBox.setDisabled(True)
        if block:
            self.loop = QEventLoop()
            self.loop.exec_()

    def closeEvent(self, event):
        if self.hideOnClosing:
            event.ignore()
            self.hide()
            self._exit_local_loop_if_running()
            return

        try:
            self.freePosData()
        except Exception as err:
            pass
        if hasattr(self, 'loop'):
            self.loop.exit()

    def cancel_cb(self, checked):
        self.cancel = True
        if self.hideOnClosing:
            self.hide()
            self._exit_local_loop_if_running()
            return
        self.freePosData()
    
    def showEvent(self, event) -> None:
        buttonHeight = self.okButton.minimumSizeHint().height()
        heightInitParams = (
            self.initParamsScrollArea.minimumHeightNoScrollbar()
        )
        self.initParamsScrollArea.setMinimumHeight(
            heightInitParams
        )
        heightLeft = 70 + buttonHeight
        heightCenter = heightInitParams
        heightRight = 0
        if self.segmentParamsScrollArea is not None:
            heightSegmentParams = (
                self.segmentParamsScrollArea.minimumHeightNoScrollbar()
            )
            heightCenter += (heightSegmentParams+ 70 + buttonHeight)
            
            rowInitParams, _ = self.paramsGroupPosMapper[self.initParamsScrollArea]
            rowSegmParams, _ = self.paramsGroupPosMapper[self.segmentParamsScrollArea]
            
            numInitParams = len(self.init_params)
            numSegmentParams = len(self.segment_params)
            
            try:
                segmentParamsStretch = max(1, round(numSegmentParams/numInitParams))
            except ZeroDivisionError as err:
                segmentParamsStretch = 1
            self.secondColLayout.setStretch(rowInitParams, 1)
            self.secondColLayout.setStretch(rowSegmParams, segmentParamsStretch)
            
        if self.extraParamsScrollArea is not None:
            heightRight += (
                self.extraParamsScrollArea.minimumHeightNoScrollbar()
                + 70 + buttonHeight
            )
            
        
        if self.additionalSegmGroupbox is not None:
            heightRight += self.additionalSegmGroupbox.minimumSizeHint().height()
            heightRight += buttonHeight
        if self.preProcessParamsWidget is not None:
            heightPreprocParams = (
                self.preProcessParamsWidget.minimumSizeHint().height()
            )
            heightLeft += heightPreprocParams
            heightLeft += buttonHeight
        if self.postProcessGroupbox is not None:
            heightRight += self.postProcessGroupbox.minimumSizeHint().height()
            heightRight += buttonHeight
        if self.seeHereLabel is not None:
            heightRight += self.seeHereLabel.minimumSizeHint().height()
        height = max(heightLeft, heightRight, heightCenter)
        screenHeight = self.screen().size().height()
        screenGeom = self.screen().geometry()
        screenLeft = screenGeom.left()
        screenRight = screenGeom.right()
        screenCenter = (screenLeft + screenRight) / 2
        width = self.sizeHint().width()
        windowLeft = int(screenCenter - width/2)
        self.move(windowLeft, 20)
        
        if height >= screenHeight - 150:
            height = screenHeight - 150
        self.resize(width, height)

class downloadModel:
    def __init__(self, model_name, parent=None):
        self.loop = None
        self.model_name = model_name
        self._parent = parent

    def download(self):
        model_url = myutils._model_url(self.model_name)
        if model_url is None:
            return
        
        _, model_path = myutils.get_model_path(
            self.model_name, create_temp_dir=False
        )
        model_name = self.model_name
        model_exists = myutils.check_model_exists(model_path, model_name)
        if not model_exists:
            self.warnDownloadModel(model_path, self.model_name)
        try:
            self._parent.logger.info(
                f'Downloading {self.model_name} model(s) to "{model_path}"'
            )
        except Exception as err:
            pass
        
        success = myutils.download_model(self.model_name)
        if not success:
            self.criticalDowloadFailed()
        
    def warnDownloadModel(self, model_path, model_name):
        txt = html_utils.paragraph(
            'Cell-ACDC needs to <b>download the model</b> '
            f'<code>{model_name}</code>.<br><br>'
            'The files will be dowloaded into the following folder:<br><br>'
            f'<code>{model_path}</code><br><br>'
            '<b>Progress</b> will be displayed in the <b>terminal</b>.<br>'
        )
        msg = widgets.myMessageBox()
        msg.information(self._parent, 'Download model', txt)

    def criticalDowloadFailed(self):
        import cellacdc
        model_name = self.model_name
        m = model_name.lower()
        weights_filenames = getattr(cellacdc, f'{m}_weights_filenames')
        url, alternative_url = myutils._model_url(
            model_name, return_alternative=True
        )
        url_href = f'<a href="{url}">this link</a>'
        alternative_url_href = f'<a href="{alternative_url}">this link</a>'
        _, model_path = myutils.get_model_path(model_name, create_temp_dir=False)
        txt = html_utils.paragraph(f"""
            Automatic download of {model_name} failed.<br><br>
            Please, <b>manually download</b> the model weights from {url_href} or
            {alternative_url_href}.<br><br>
            Next, unzip the content (or move the files if not a zip archive) 
            of the downloaded file into the following folder:<br><br>
            <code>{model_path}</code><br><br>
            <i>NOTE: if clicking on the link above does not work
            copy one of the links below and paste it into the browser</i><br><br>
            <code>{url}</code>
            <br><br>
            <code>{alternative_url}</code>
        """)
        weights_paths = [os.path.join(model_path, f) for f in weights_filenames]
        weights = '\n\n'.join(weights_paths)
        detailsText = (
            f'Files that {model_name} requires:\n\n'
            f'{weights}'
        )
        msg = widgets.myMessageBox()
        msg.critical(
            self._parent, f'Download of {model_name} failed', txt, 
            detailsText=detailsText
        )
        self.close_()

    def close_(self):
        return
        # self.hide()
        # self.close()
        # if self.loop is not None:
        #     self.loop.exit()

class _CombineMetricsDialog(QBaseDialog):
    # Rows of `acdc_df` used by "Test equation" for row-wise equations
    TEST_DATA_MAX_ROWS = 1000

    def __init__(
            self, allChNames, isZstack, isSegm3D, parent=None, debug=False,
            closeOnOk=True, acdcDfs=None, acdc_df=None,
            allowCellAggregations=False, limitToLoadedColumns=True
        ):
        super().__init__(parent)

        self.setWindowTitle('Add combined measurement')

        self.initAttributes()

        self.allChNames = allChNames
        self.acdcDfs = acdcDfs
        self.acdcDf = acdc_df
        # See `populateMeasurementCatalog`
        self.limitToLoadedColumns = limitToLoadedColumns
        self.allowCellAggregations = allowCellAggregations
        self.variableNames = []
        # Names added by `addTreeItems` (fast duplicate check)
        self._listedVariables = set()
        self.channelLessVariables = set()
        self.metricsTreeWidgets = []

        self.cancel = True
        self.closeOnOk = closeOnOk

        mainLayout = QVBoxLayout()
        equationLayout = QGridLayout()

        self.isZstack = isZstack
        self.isSegm3D = isSegm3D
        treesLayout = self.createMetricsTrees(isZstack, isSegm3D)
        self.measurementsSearchLineEdit = QLineEdit()
        self.measurementsSearchLineEdit.setPlaceholderText('Search measurement...')
        self.measurementsSearchLineEdit.setClearButtonEnabled(True)
        self.metricsSearchProxies = []
        self.metricsHighlightDelegates = []
        self._metricsSearchState = None
        for tree in self.metricsTreeWidgets:
            proxy = widgets.MeasurementTreeSearchProxy(self)
            proxy.setSourceModel(tree.model())
            self.metricsSearchProxies.append(proxy)
            delegate = widgets._ButtonSearchHighlightDelegate(tree)
            tree.setItemDelegate(delegate)
            self.metricsHighlightDelegates.append(delegate)
        self.measurementsSearchLineEdit.textChanged.connect(self.filterMeasurements)

        operatorsLayout = QHBoxLayout()
        operatorsLayout.addStretch(1)

        iconSize = 24
        self.operatorButtons = []
        self.operators = [
            ('add', '+'), ('subtract', '-'), ('multiply', '*'),
            ('divide', '/'), ('open_bracket', '('), ('close_bracket', ')'),
            ('square', '**2'), ('pow', '**'), ('ln', 'log('),
            ('log10', 'log10('),
        ]
        for name, text in self.operators:
            button = widgets.PushButton(icon=QIcon(f':{name}.svg'))
            button.setIconSize(QSize(iconSize, iconSize))
            button.setToolTip(text)
            button.clicked.connect(partial(self.insertEquationText, text))
            operatorsLayout.addWidget(button)
            self.operatorButtons.append(button)

        clearButton = widgets.PushButton(icon=QIcon(':clear.svg'))
        clearButton.setIconSize(QSize(iconSize, iconSize))
        clearEntryButton = widgets.PushButton(icon=QIcon(':backspace.svg'))
        clearEntryButton.setIconSize(QSize(iconSize, iconSize))
        operatorsLayout.addWidget(clearButton)
        operatorsLayout.addWidget(clearEntryButton)
        operatorsLayout.addStretch(1)

        categoricalOperatorsLayout = QHBoxLayout()
        categoricalOperatorsLayout.addWidget(QLabel('Comparisons / logic:'))
        self.categoricalOperatorButtons = []
        categoricalOperators = [
            ('==', ' == ', 'Equal to'),
            ('!=', ' != ', 'Not equal to'),
            ('<', ' < ', 'Less than (numerical or ordered inputs)'),
            ('<=', ' <= ', 'Less than or equal to (numerical or ordered inputs)'),
            ('>', ' > ', 'Greater than (numerical or ordered inputs)'),
            ('>=', ' >= ', 'Greater than or equal to (numerical or ordered inputs)'),
            ('AND', ' & ', 'Both conditions must be true: (condition1) & (condition2)'),
            ('OR', ' | ', 'Either condition must be true: (condition1) | (condition2)'),
            ('NOT', '~', 'Negate a condition: ~(condition)'),
            ('True', 'True', 'Boolean true'),
            ('False', 'False', 'Boolean false'),
        ]
        if self.allowCellAggregations:
            categoricalOperators.extend((
                ('ANY', 'any(', 'True on every frame if the condition is true in at least one frame of the cell'),
                ('ALL', 'all(', 'True on every frame only if the condition is true in every frame of the cell'),
            ))
        for label, text, tooltip in categoricalOperators:
            button = widgets.PushButton(label)
            button.setToolTip(tooltip)
            button.clicked.connect(partial(self.insertEquationText, text))
            categoricalOperatorsLayout.addWidget(button)
            self.categoricalOperatorButtons.append(button)
        categoricalOperatorsLayout.addStretch(1)

        nameAndEqualsWidget = QWidget()
        nameAndEqualsLayout = QHBoxLayout(nameAndEqualsWidget)
        nameAndEqualsLayout.setContentsMargins(0, 0, 0, 0)
        self.newColNameLineEdit = widgets.alphaNumericLineEdit()
        self.newColNameLineEdit.setAlignment(Qt.AlignCenter)
        nameAndEqualsLayout.addWidget(self.newColNameLineEdit)
        nameAndEqualsLayout.addWidget(QLabel(' = '))
        equationLayout.addWidget(QLabel('New measurement name:'), 0, 0)
        equationLayout.addWidget(nameAndEqualsWidget, 1, 0, Qt.AlignTop)

        equationLayout.addWidget(QLabel('Equation:'), 0, 1)
        self.formulaEditWidget = FormulaEditWidget(
            self.variableNames, parent=self, allow_empty=False,
            validator=self.validateEquation
        )
        self.formulaEditWidget._edit.setPlaceholderText(
            'e.g. area / 2 or cell_cycle_stage == "G1"'
        )
        self.equationDisplay = self.formulaEditWidget
        equationLayout.addWidget(self.formulaEditWidget, 1, 1, Qt.AlignTop)
        equationLayout.setColumnStretch(0, 1)
        equationLayout.setColumnStretch(1, 2)

        cellAggregationInstructions = (
            'Wrap a condition in <code>any(...)</code> or <code>all(...)</code> '
            'to check it across a cell\'s frames; the result is repeated on '
            'each frame of that cell.<br>'
            if self.allowCellAggregations else ''
        )
        instructions = html_utils.paragraph(f"""
            <b>Double-click</b> an available input to add it to the equation.
            Numerical inputs support arithmetic; categorical inputs support
            comparisons (e.g. <code>cell_cycle_stage == "G1"</code>).
            Combine conditions with <code>&amp;</code> or <code>|</code>.<br>
            {cellAggregationInstructions}
            The result is saved as a column with the new measurement name.
        """)
        buttonsLayout = QHBoxLayout()
        cancelButton = widgets.cancelPushButton('Cancel')
        helpButton = widgets.infoPushButton('  Help...')
        testButton = widgets.calcPushButton('Test equation')
        self.okButton = widgets.okPushButton(' Ok ')
        self.okButton.setDisabled(True)
        self.statusLabel = QLabel()
        buttonsLayout.addWidget(self.statusLabel)
        buttonsLayout.addStretch(1)
        if debug:
            debugButton = widgets.PushButton('Debug')
            debugButton.clicked.connect(self._debug)
            buttonsLayout.addWidget(debugButton)
        for button in (cancelButton, helpButton, testButton, self.okButton):
            buttonsLayout.addWidget(button)
        self.testOutputDisplay = QTextEdit()
        self.testOutputDisplay.setReadOnly(True)

        mainLayout.addWidget(QLabel(instructions))
        mainLayout.addWidget(self.measurementsSearchLineEdit)
        mainLayout.addLayout(treesLayout)
        mainLayout.addLayout(operatorsLayout)
        mainLayout.addLayout(categoricalOperatorsLayout)
        mainLayout.addLayout(equationLayout)
        mainLayout.addLayout(buttonsLayout)
        mainLayout.addWidget(self.testOutputDisplay)
        clearButton.clicked.connect(self.clearEquation)
        clearEntryButton.clicked.connect(self.formulaEditWidget.backspace)
        helpButton.clicked.connect(self.showHelp)
        self.okButton.clicked.connect(self.ok_cb)
        cancelButton.clicked.connect(self.close)
        testButton.clicked.connect(self.test_cb)
        self.formulaEditWidget.sigFormulaChanged.connect(self.equationChanged)
        self.newColNameLineEdit.textChanged.connect(self.equationChanged)
        self.setLayout(mainLayout)
        self.setFont(fonts.font)
        self.setStyleSheet(TREEWIDGET_STYLESHEET)

    def filterMeasurements(self, text):
        """Use the recipe selector's recursive fuzzy search on every table."""
        def treeItems(parent):
            for row in range(parent.childCount()):
                item = parent.child(row)
                yield item
                yield from treeItems(item)

        searching = bool(text.strip())
        if searching and self._metricsSearchState is None:
            self._metricsSearchState = [
                (item, item.isHidden(), item.isExpanded())
                for tree in self.metricsTreeWidgets
                for item in treeItems(tree.invisibleRootItem())
            ]
        for tree, proxy, delegate in zip(
                self.metricsTreeWidgets, self.metricsSearchProxies,
                self.metricsHighlightDelegates
            ):
            proxy.setFilterText(text)
            delegate.setFilterText(text)
            if searching:
                for item in treeItems(tree.invisibleRootItem()):
                    matches = proxy.mapFromSource(tree.indexFromItem(item)).isValid()
                    item.setHidden(not matches)
                    if matches and item.childCount():
                        item.setExpanded(True)
            tree.viewport().update()
        if not searching and self._metricsSearchState is not None:
            for item, hidden, expanded in self._metricsSearchState:
                item.setHidden(hidden)
                item.setExpanded(expanded)
            self._metricsSearchState = None

    def createMetricsTrees(self, isZstack, isSegm3D):
        layout = QHBoxLayout()
        if self.acdcDfs is not None:
            for index, (name, df) in enumerate(self.acdcDfs.items()):
                tree = self.createMetricsTree()
                numerical = QTreeWidgetItem(tree, ['Numerical inputs'])
                categorical = QTreeWidgetItem(tree, ['Categorical inputs'])
                self.populateDataframeTree(numerical, categorical, df, index)
                tree.expandToDepth(0)
                treeLayout = QVBoxLayout()
                treeLayout.addWidget(QLabel(f'{index+1}. {name} measurements'))
                treeLayout.addWidget(tree)
                layout.addLayout(treeLayout)
            return layout

        metricsTreeWidget = self.createMetricsTree()
        layout.addWidget(metricsTreeWidget)
        numerical = QTreeWidgetItem(metricsTreeWidget, ['Numerical inputs'])
        self.categoricalRoot = QTreeWidgetItem(
            metricsTreeWidget, ['Categorical inputs']
        )

        self.populateMeasurementCatalog(numerical, isZstack, isSegm3D)
        self.categoricalRoot.setHidden(self.categoricalRoot.childCount() == 0)
        metricsTreeWidget.expandToDepth(0)
        if getattr(self, 'includeOtherMeasurements', False):
            self.otherMeasurementColumns = {}
            mainTree = metricsTreeWidget
            otherTree = self.createMetricsTree()
            for index, label in enumerate((
                    'Numerical other-cell inputs',
                    'Categorical other-cell inputs'
                )):
                sourceRoot = mainTree.topLevelItem(index)
                otherRoot = QTreeWidgetItem(otherTree, [label])
                self.copyOtherMeasurementGroups(sourceRoot, otherRoot)
            otherTree.expandToDepth(0)
            otherTreeLayout = QVBoxLayout()
            otherTreeLayout.addWidget(QLabel('Other-cell measurements'))
            otherTreeLayout.addWidget(otherTree)
            layout.addLayout(otherTreeLayout)
            self.otherMeasurementsTreeWidget = otherTree
        return layout

    def copyOtherMeasurementGroups(self, sourceParent, otherParent):
        for row in range(sourceParent.childCount()):
            sourceItem = sourceParent.child(row)
            if getattr(sourceItem, 'isCol', False):
                sourceName = sourceItem.variableName
                otherName = f'{sourceName}_other'
                item = QTreeWidgetItem(otherParent, [otherName])
                item.isCol = True
                item.setData(
                    0, widgets.ButtonSearchCompleter.SEARCH_NAME_ROLE,
                    otherName
                )
                item.variableName = otherName
                self.variableNames.append(otherName)
                self.otherMeasurementColumns[otherName] = sourceName
            else:
                group = QTreeWidgetItem(otherParent, [sourceItem.text(0)])
                self.copyOtherMeasurementGroups(sourceItem, group)

    @staticmethod
    def isNumericalInput(dtype):
        return (
            pd.api.types.is_numeric_dtype(dtype)
            and not pd.api.types.is_bool_dtype(dtype)
        )

    def populateDataframeTree(self, numerical, categorical, df, index):
        nodes = {
            ('Numerical inputs',): numerical,
            ('Categorical inputs',): categorical,
        }
        for path, cols in measurements.measurement_column_groups(df, self.allChNames):
            for depth in range(2, len(path)+1):
                prefix = path[:depth]
                if prefix not in nodes:
                    nodes[prefix] = QTreeWidgetItem(
                        nodes[prefix[:-1]], [prefix[-1]]
                    )
            self.addTreeItems(nodes[path], cols, isCol=True, index=index)

    def createMetricsTree(self):
        metricsTreeWidget = QTreeWidget()
        metricsTreeWidget.setHeaderHidden(True)
        metricsTreeWidget.setFont(fonts.font)
        self.metricsTreeWidget = metricsTreeWidget
        self.metricsTreeWidgets.append(metricsTreeWidget)
        metricsTreeWidget.itemDoubleClicked.connect(self.addColname)
        return metricsTreeWidget

    def populateMeasurementCatalog(self, root, isZstack, isSegm3D):
        """Fill the measurement catalog, keeping its groups.

        With an ``acdc_df`` and ``limitToLoadedColumns=True`` (measurements
        viewer) only catalog entries that are columns of the loaded table
        are listed, so the channel-less "All channels measurements" groups
        stay empty. With ``limitToLoadedColumns=False`` (main GUI and
        compute utility, which define measurements computed later) the
        full catalog is listed, including channel-less entries and
        measurements not saved yet. In both cases the table's remaining
        columns are added under "Other" and non-numerical columns go to
        "Categorical inputs"; the table also provides the test rows.
        """
        for chName in self.allChNames:
            channelTreeItem = QTreeWidgetItem(root)
            channelTreeItem.setText(0, f'{chName} measurements')

            metrics_desc, bkgr_val_desc = measurements.standard_metrics_desc(
                isZstack, chName, isSegm3D=isSegm3D
            )
            custom_metrics_desc = measurements.custom_metrics_desc(
                isZstack, chName, isSegm3D=isSegm3D
            )

            foregrMetricsTreeItem = QTreeWidgetItem(channelTreeItem)
            foregrMetricsTreeItem.setText(0, 'Cell measurements')
            channelTreeItem.addChild(foregrMetricsTreeItem)

            bkgrMetricsTreeItem = QTreeWidgetItem(channelTreeItem)
            bkgrMetricsTreeItem.setText(0, 'Background values')
            channelTreeItem.addChild(bkgrMetricsTreeItem)

            if custom_metrics_desc:
                customMetricsTreeItem = QTreeWidgetItem(channelTreeItem)
                customMetricsTreeItem.setText(0, 'Custom measurements')
                channelTreeItem.addChild(customMetricsTreeItem)

            self.addTreeItems(
                foregrMetricsTreeItem, metrics_desc.keys(), isCol=True
            )
            self.addTreeItems(
                bkgrMetricsTreeItem, bkgr_val_desc.keys(), isCol=True
            )

            if custom_metrics_desc:
                self.addTreeItems(
                    customMetricsTreeItem, custom_metrics_desc.keys(),
                    isCol=True
                )

        self.addChannelLessItems(isZstack, isSegm3D=isSegm3D, root=root)

        sizeMetricsTreeItem = QTreeWidgetItem(root)
        sizeMetricsTreeItem.setText(0, 'Size measurements')

        size_metrics_desc = measurements.get_size_metrics_desc(
            isSegm3D, True
        )
        self.addTreeItems(
            sizeMetricsTreeItem, size_metrics_desc.keys(), isCol=True
        )

        propMetricsTreeItem = QTreeWidgetItem(root)
        propMetricsTreeItem.setText(0, 'Region properties')

        props_names = measurements.get_props_names()
        self.addTreeItems(
            propMetricsTreeItem, props_names, isCol=True
        )
        if self.acdcDf is not None:
            grouped = set(self.variableNames)
            for parent, numerical in (
                    (root, True), (self.categoricalRoot, False)
                ):
                remaining = [
                    col for col in self.acdcDf
                    if col not in grouped
                    and self.isNumericalInput(self.acdcDf[col].dtype) == numerical
                ]
                if remaining:
                    other = QTreeWidgetItem(parent, ['Other'])
                    self.addTreeItems(other, remaining, isCol=True)

    def addChannelLessItems(self, isZstack, isSegm3D=False, root=None):
        allChannelsTreeItem = QTreeWidgetItem(root)
        allChannelsTreeItem.setText(0, f'All channels measurements')
        metrics_desc, bkgr_val_desc = measurements.standard_metrics_desc(
            isZstack, '', isSegm3D=isSegm3D
        )
        custom_metrics_desc = measurements.custom_metrics_desc(
            isZstack, '', isSegm3D=isSegm3D
        )
        # With an empty channel name the catalog also returns every saved
        # per-channel equation (e.g. `GFP_ratio`), which is already listed
        # under its channel. Channel-less names are `_<name>` (inserted
        # after each channel name), so keep only those.
        metrics_desc, bkgr_val_desc, custom_metrics_desc = (
            [name for name in desc if name.startswith('_')]
            for desc in (metrics_desc, bkgr_val_desc, custom_metrics_desc)
        )

        foregrMetricsTreeItem = QTreeWidgetItem(allChannelsTreeItem)
        foregrMetricsTreeItem.setText(0, 'Cell signal measurements')
        allChannelsTreeItem.addChild(foregrMetricsTreeItem)

        bkgrMetricsTreeItem = QTreeWidgetItem(allChannelsTreeItem)
        bkgrMetricsTreeItem.setText(0, 'Background values')
        allChannelsTreeItem.addChild(bkgrMetricsTreeItem)

        if custom_metrics_desc:
            customMetricsTreeItem = QTreeWidgetItem(allChannelsTreeItem)
            customMetricsTreeItem.setText(0, 'Custom measurements')
            allChannelsTreeItem.addChild(customMetricsTreeItem)

        self.addTreeItems(
            foregrMetricsTreeItem, metrics_desc, isCol=True,
            isChannelLess=True
        )
        self.addTreeItems(
            bkgrMetricsTreeItem, bkgr_val_desc, isCol=True,
            isChannelLess=True
        )

        if custom_metrics_desc:
            self.addTreeItems(
                customMetricsTreeItem, custom_metrics_desc,
                isCol=True, isChannelLess=True
            )

    def insertEquationText(self, text, checked=False):
        self.formulaEditWidget.insert(text)

    def clearEquation(self):
        self.formulaEditWidget.setText('')

    def initAttributes(self):
        self.equationColNames = []
        self.channelLessColnames = []

    def clearEntryEquation(self):
        self.formulaEditWidget.backspace()

    def addTreeItems(
            self, parentItem, itemsText, isCol=False, isChannelLess=False,
            index=None
        ):
        for text in itemsText:
            parent = parentItem
            if (
                isCol and self.limitToLoadedColumns
                and self.acdcDfs is None and self.acdcDf is not None
                and text not in self.acdcDf
            ):
                continue
            if (
                self.acdcDfs is None and self.acdcDf is not None
                and text in self.acdcDf
                and not self.isNumericalInput(self.acdcDf[text].dtype)
                and parentItem.parent() is not self.categoricalRoot
            ):
                parent = self.categoricalRoot
            _item = QTreeWidgetItem(parent)
            _item.setText(0, text)
            if isCol:
                _item.isCol = True
                _item.setData(
                    0, widgets.ButtonSearchCompleter.SEARCH_NAME_ROLE, text
                )
                variable = text if index is None else f'{text}_table{index+1}'
                _item.variableName = variable
                # A name listed in more than one group is one variable;
                # a channel item always wins over a channel-less one.
                if variable not in self._listedVariables:
                    self._listedVariables.add(variable)
                    self.variableNames.append(variable)
                    if isChannelLess:
                        self.channelLessVariables.add(variable)
                elif not isChannelLess:
                    self.channelLessVariables.discard(variable)
            _item.isChannelLess = isChannelLess


    def addColname(self, item, column):
        if not hasattr(item, 'isCol'):
            return

        colName = item.variableName
        if not colName.isidentifier() or keyword.iskeyword(colName):
            colName = f'`{colName}`'
        self.insertEquationText(colName)

    def _debug(self):
        print(self.formulaEditWidget.text(), self.equationColNames)

    @timepoint_debug_trace
    def equationChanged(self, *args):
        self.okButton.setDisabled(True)
        self.statusLabel.clear()
        self.testOutputDisplay.clear()
        self.testOutputDisplay.setStyleSheet('')
        self.equationColNames = self.formulaEditWidget.referencedVariableNames()
        self.channelLessColnames = [
            name for name in self.equationColNames
            if name in self.channelLessVariables
        ]

    def getTestData(self, preview=False):
        if self.acdcDfs is not None:
            return pd.concat([
                (df.head(10) if preview else df).add_suffix(f'_table{i+1}')
                for i, df in enumerate(self.acdcDfs.values())
            ], axis=1)
        names = self.formulaEditWidget.referencedVariableNames()
        if self.acdcDf is None:
            sample = pd.DataFrame(index=[0])
        elif self.allowCellAggregations:
            # Per-cell functions need the whole table (all rows/columns)
            sample = (
                self.acdcDf.head(10) if preview else self.acdcDf
            ).copy()
        else:
            # Row-wise equations: copy only the referenced columns of a
            # limited number of rows (the test shows only 10 results and
            # the equation is evaluated again on the full table at save)
            nrows = 10 if preview else self.TEST_DATA_MAX_ROWS
            cols = [name for name in names if name in self.acdcDf.columns]
            sample = self.acdcDf[cols].head(nrows).copy()
        if not self.limitToLoadedColumns:
            # Main GUI / compute utility: yes/no columns as at save
            # (`cli.ComputeMeasurementsKernel._df_eval_equation`)
            sample = load.bool_cols_as_plain_bool(sample)
        for name in names:
            if name not in sample and name not in sample.index.names:
                sample[name] = np.random.uniform(1, 5, len(sample))
        if self.allowCellAggregations:
            return sample
        return sample[names]

    def validateEquation(self, formula):
        try:
            if not formula.strip():
                return False, 'Equation cannot be empty'
            if not self.formulaEditWidget.referencedVariableNames():
                return False, 'No measurement inputs used'
            result = self.evaluateEquation(
                self.getTestData(preview=True), formula
            )
            if not isinstance(result, pd.Series):
                return False, 'The equation must return one value per row'
        except Exception as err:
            return False, str(err)
        return True, formula

    @timepoint_debug_trace
    def evaluateEquation(
            self, df, formula, *, enforce_dtype_output=None, alternatives=None
        ):
        """Use downstream pandas/per-cell execution and optionally check dtype."""
        from . import timepoint_predictors
        if not self.allowCellAggregations:
            if re.search(r'\b(?:any|all)\s*\(', formula):
                raise ValueError(
                    'any(...) and all(...) are available only in the '
                    'Measurements viewer.'
                )
            result = df.eval(formula)
            if enforce_dtype_output is not None:
                result = timepoint_predictors.CellEquation.enforce_dtype(
                    result, enforce_dtype_output, len(df)
                )
            return result

        return self.evaluateCellEquation(
            df, formula, SizeT=getattr(self, 'SizeT', None),
            enforce_dtype_output=enforce_dtype_output, alternatives=alternatives
        )

    @staticmethod
    def isRowWiseFormula(formula):
        """See ``timepoint_predictors.CellEquation.is_row_wise``."""
        from . import timepoint_predictors
        return timepoint_predictors.CellEquation.is_row_wise(formula)

    @staticmethod
    def evaluateCellEquation(
            df, formula, *, SizeT=None, enforce_dtype_output=None,
            alternatives=None
        ):
        """Evaluate viewer equations without requiring an equation editor.

        Formulas with per-cell functions (``CELL_FUNCTIONS``) or other-cell
        ``alternatives`` are evaluated cell by cell (rows sorted by
        frame_i). Purely row-wise formulas give the same result evaluated
        once on the whole table, so they take a vectorised fast path.
        """
        from . import timepoint_predictors
        variables = {'SizeT': SizeT} if SizeT is not None else None
        flat = timepoint_predictors.CellTable.flatten(df)
        if 'Cell_ID' not in flat or flat.empty:
            return timepoint_predictors.CellEquation.evaluate(
                flat, formula, variables,
                enforce_dtype_output=enforce_dtype_output
            )
        if (
            not alternatives and not flat['Cell_ID'].isna().any()
            and _CombineMetricsDialog.isRowWiseFormula(formula)
        ):
            try:
                values = timepoint_predictors.CellEquation.evaluate(
                    flat, formula, variables,
                    enforce_dtype_output=enforce_dtype_output
                )
            except Exception as err:
                raise ValueError(
                    f'Evaluating the equation failed: {err}'
                ) from err
            # Same conversion as the per-cell path below
            result = pd.Series(
                np.broadcast_to(np.asarray(values), len(flat)).copy(),
                index=df.index
            )
            return result
        results = []
        for ID, cell in flat.groupby('Cell_ID', sort=False):
            if 'frame_i' in cell:
                cell = cell.sort_values('frame_i')
            try:
                values = (
                    timepoint_predictors.OtherCellMeasurements
                    .evaluate_with_alternatives(
                        cell.reset_index(drop=True), formula, alternatives,
                        variables, enforce_dtype_output=enforce_dtype_output
                    )
                )
                results.append(pd.Series(
                    np.broadcast_to(np.asarray(values), len(cell)),
                    index=cell.index
                ))
            except Exception as err:
                raise ValueError(
                    f'Evaluating the equation failed for Cell_ID {ID}: {err}'
                ) from err
        result = pd.concat(results).reindex(flat.index)
        result.index = df.index
        return result

    def test_cb(self):
        self.equationChanged()
        success, message = self.formulaEditWidget.checkValidity()
        if not success:
            self.statusLabel.setText(message)
            self.testOutputDisplay.setPlainText(message)
            self.testOutputDisplay.setStyleSheet('border: 2px solid red')
            return
        try:
            df = self.getTestData()
            result = self.evaluateEquation(
                df, self.formulaEditWidget.text()
            )
        except Exception as err:
            traceback.print_exc()
            self.statusLabel.setText(str(err))
            self.testOutputDisplay.setPlainText(str(err))
            self.testOutputDisplay.setStyleSheet('border: 2px solid red')
            return
        preview = df[self.equationColNames].head(10).copy()
        preview[self.newColNameLineEdit.text() or 'Result'] = result.head(10)
        self.testOutputDisplay.setHtml(preview.to_html())
        self.testOutputDisplay.setStyleSheet('border: 2px solid green')
        source = 'loaded tables' if self.acdcDfs is not None else 'random inputs'
        if self.acdcDf is not None:
            source = 'sampled table rows (random inputs for new measurements)'
        self.statusLabel.setText(f'Equation test with {source} was successful.')
        self.okButton.setEnabled(True)
        if hasattr(self, 'logger'):
            self.logger.info(self.statusLabel.text())

    def warnEmptyEquationName(self):
        msg = widgets.myMessageBox()
        msg.critical(
            self, 'Empty new measurement name',
            html_utils.paragraph('"New measurement name" field cannot be empty!')
        )

    def showHelp(self):
        txt = measurements.get_combine_metrics_help_txt()
        msg = widgets.myMessageBox(
            showCentered=False, wrapText=False,
            scrollableText=True, enlargeWidthFactor=1.7
        )
        msg.addShowInFileManagerButton(
            measurements.acdc_metrics_path, txt='Show saved file...'
        )
        msg.information(self, 'Combine measurements help', txt)


class CombineMetricsEquationDialog(_CombineMetricsDialog):
    sigOk = Signal(object)

    def __init__(
            self, allChNames, isZstack, isSegm3D, parent=None, debug=False,
            closeOnOk=True, acdc_df=None, *, saveToConfig=True,
            allowCellAggregations=False, limitToLoadedColumns=False
        ):
        self.saveToConfig = saveToConfig
        super().__init__(
            allChNames, isZstack, isSegm3D, parent=parent, debug=debug,
            closeOnOk=closeOnOk, acdc_df=acdc_df,
            allowCellAggregations=allowCellAggregations,
            limitToLoadedColumns=limitToLoadedColumns
        )

    def getEquationsDict(self):
        equation = self.equationDisplay.toPlainText()
        newColName = self.newColNameLineEdit.text()
        if not self.channelLessColnames:
            chNamesInTerms = set()
            for term in self.equationColNames:
                for chName in self.allChNames:
                    if term.startswith(f'{chName}_'):
                        chNamesInTerms.add(chName)
            if len(chNamesInTerms) == 1:
                # Equation uses metrics from a single channel --> append channel name
                chName = chNamesInTerms.pop()
                chColName = f'{chName}_{newColName}'
                isMixedChannels = False
                return {chColName:equation}, isMixedChannels
            else:
                # Equation doesn't use all channels metrics nor is single channel
                isMixedChannels = True
                return {newColName:equation}, isMixedChannels

        isMixedChannels = False
        equations = {}
        for chName in self.allChNames:
            replacements = {
                colName: f'{chName}{colName}'
                for colName in self.channelLessColnames
            }
            equations[f'{chName}_{newColName}'] = (
                self.formulaEditWidget.replaceVariableNames(replacements)
            )
        return equations, isMixedChannels

    def ok_cb(self):
        if not self.newColNameLineEdit.text():
            self.warnEmptyEquationName()
            return
        if not self.okButton.isEnabled():
            self.test_cb()
            return
        
        if self.saveToConfig:
            self.saveEquationsConfig()
        self.cancel = False
        self.sigOk.emit(self)

        if self.closeOnOk:
            self.close()

    def saveEquationsConfig(self):
        # Save equation to "<user_profile_path>/acdc-metrics/combine_metrics.ini" file
        config = measurements.read_saved_user_combine_config()

        equationsDict, isMixedChannels = self.getEquationsDict()
        for newColName, equation in equationsDict.items():
            config = measurements.add_user_combine_metrics(
                config, equation, newColName, isMixedChannels
            )

        isChannelLess = len(self.channelLessColnames) > 0
        if isChannelLess:
            channelLess_equation = self.equationDisplay.toPlainText()
            equation_name = self.newColNameLineEdit.text()
            config = measurements.add_channelLess_combine_metrics(
                config, channelLess_equation, equation_name,
                self.channelLessColnames
            )

        measurements.save_common_combine_metrics(config)










# class CellConstantEquationDialog(_CombineMetricsDialog):
#     """Shared formula editor with candidate and enquiring-cell input trees."""
#     def __init__(
#             self, constant, acdc_df=None, SizeT=None, condition=False,
#             parent=None
#         ):
#         from . import timepoint_predictors
#         self._predictors = timepoint_predictors
#         self.constant = dict(constant)
#         self.SizeT = SizeT
#         self.isCondition = condition
#         self.sourceDf = acdc_df
#         df = (
#             timepoint_predictors._flat_df(acdc_df)
#             if acdc_df is not None else pd.DataFrame(columns=['frame_i', 'Cell_ID'])
#         )
#         super().__init__(
#             [], False, False, parent=parent,
#             acdcDfs={'Candidate cell': df, 'Enquiring cell': df}
#         )
#         self.setWindowTitle('Cell filter formula' if condition else 'Constant formula')
#         self.newColNameLineEdit.setText(constant['name'])
#         self.newColNameLineEdit.setReadOnly(True)
#         self.equation = ''
#         functions = QHBoxLayout()
#         for name, (_, description) in timepoint_predictors.CELL_FUNCTIONS.items():
#             button = QPushButton(name)
#             button.setToolTip(description)
#             button.clicked.connect(partial(self.insertEquationText, f'{name}('))
#             functions.addWidget(button)
#         self.layout().insertLayout(self.layout().count()-3, functions)
#         infoLabel = QLabel(html_utils.paragraph(
#             'Left: candidate measurements. '
#             'Right: enquiring-cell measurements at the same frame, prefixed '
#             '<code>this_</code>. Double-click inputs to insert them.<br>'
#             + ('Return bool or 0/1, either a scalar or one value per overlapping '
#                'frame. Any/All selects cells; Only where true selects frames.'
#                if condition else
#                'Reduce the selected source rows to one value using MAX, MEAN, '
#                'FIRST, etc. Time scope determines whether this is per frame '
#                'over the entire video, or within a custom window around t.')
#         ))
#         infoLabel.setWordWrap(True)
#         self.layout().insertWidget(0, infoLabel)
#         self.formulaEditWidget.setText(
#             constant['condition' if condition else 'equation']
#         )

#     def addTreeItems(self, parentItem, itemsText, **kwargs):
#         start = parentItem.childCount()
#         super().addTreeItems(parentItem, itemsText, **kwargs)
#         for i in range(start, parentItem.childCount()):
#             item = parentItem.child(i)
#             if not getattr(item, 'isCol', False):
#                 continue
#             old = item.variableName
#             name = item.text(0)
#             item.variableName = f'this_{name}' if kwargs.get('index') == 1 else name
#             self.variableNames[self.variableNames.index(old)] = item.variableName

#     def getTestData(self, preview=False):
#         df = self.acdcDfs['Candidate cell'].head(10).reset_index(drop=True).copy()
#         for col in list(df.columns):
#             df[f'this_{col}'] = df[col]
#         return df

#     def validateEquation(self, formula):
#         try:
#             if not formula.strip():
#                 raise ValueError('Formula cannot be empty.')
#             result = self._predictors.eval_cell_equation(
#                 self.getTestData(), formula,
#                 {'SizeT': self.SizeT} if self.SizeT is not None else None
#             )
#             if self.isCondition:
#                 self._predictors.boolean_filter_values(result, len(self.getTestData()))
#         except Exception as err:
#             return False, str(err)
#         return True, formula

#     def test_cb(self):
#         formula = self.formulaEditWidget.text()
#         success, message = self.validateEquation(formula)
#         if success:
#             constant = dict(self.constant)
#             constant['condition' if self.isCondition else 'equation'] = formula
#             if self.isCondition:
#                 constant['condition_type'] = 'equation'
#                 # Show selected source-cell counts independently of the value formula.
#                 constant['equation'] = 'NUNIQUE(Cell_ID)'
#             try:
#                 values = self._predictors.compute_cell_constants(
#                     self.sourceDf, [constant], SizeT=self.SizeT
#                 )
#             except Exception as err:
#                 success, message = False, str(err)
#             else:
#                 if values and self.sourceDf is not None:
#                     preview = self._predictors.add_constants_columns(
#                         self.sourceDf, values
#                     ).reset_index()
#                     preview = preview[['frame_i', 'Cell_ID', constant['name']]]
#                     self.testOutputDisplay.setHtml(preview.head(20).to_html(index=False))
#                 else:
#                     self.testOutputDisplay.setPlainText('Formula is valid; no data to preview.')
#         self.statusLabel.setText('Formula is valid.' if success else message)
#         if not success:
#             self.testOutputDisplay.setPlainText(message)
#         self.testOutputDisplay.setStyleSheet(
#             f'border: 2px solid {"green" if success else "red"}'
#         )
#         self.okButton.setEnabled(success)

#     def ok_cb(self):
#         self.test_cb()
#         if not self.okButton.isEnabled():
#             return
#         self.equation = self.formulaEditWidget.text()
#         self.cancel = False
#         self.close()

#     def showHelp(self):
#         msg = widgets.myMessageBox(wrapText=False)
#         msg.information(self, 'Constant formulas', html_utils.paragraph(
#             'Candidate inputs have their measurement names. Enquiring-cell '
#             'inputs have the prefix <code>this_</code>, for example '
#             '<code>area &gt; this_area</code>. Functions such as MAX and MEAN '
#             'operate on the candidate/enquirer overlapping frames when filtering. '
#             'Custom ranges use inclusive integer bounds relative to t, '
#             'the frame receiving the result (e.g. t - 5 to t + 2). '
#             'SizeT is the total number of video frames.'
#         ))


class stopFrameDialog(QBaseDialog):
    def __init__(self, posDatas, parent=None):
        super().__init__(parent=parent)

        self.cancel = True

        self.setWindowTitle('Stop frame')

        mainLayout = QVBoxLayout()

        infoTxt = html_utils.paragraph(
            'Enter a <b>stop frame number</b> for each of the loaded Positions',
            center=True
        )
        exp_path = posDatas[0].exp_path
        exp_path = os.path.normpath(exp_path).split(os.sep)
        exp_path = f'...{f"{os.sep}".join(exp_path[-4:])}'
        subInfoTxt = html_utils.paragraph(
            f'Experiment folder: <code>{exp_path}<code>', font_size='12px',
            center=True
        )
        infoLabel = QLabel(f'{infoTxt}{subInfoTxt}')
        infoLabel.setToolTip(posDatas[0].exp_path)
        mainLayout.addWidget(infoLabel)
        mainLayout.addSpacing(20)

        self.posDatas = posDatas
        for posData in posDatas:
            _layout = QHBoxLayout()
            _layout.addStretch(1)
            _label = QLabel(html_utils.paragraph(f'{posData.pos_foldername}'))
            _layout.addWidget(_label)

            _spinBox = QSpinBox()
            _spinBox.setMaximum(214748364)
            _spinBox.setAlignment(Qt.AlignCenter)
            _spinBox.setFont(fonts.font)
            if posData.acdc_df is not None:
                _val = posData.acdc_df.index.get_level_values(0).max()+1
            else:
                _val = posData.readLastUsedStopFrameNumber()
            if _val is None:
                _val = posData.SizeT
            _spinBox.setValue(_val)

            posData.stopFrameSpinbox = _spinBox

            _layout.addWidget(_spinBox)

            viewButton = widgets.viewPushButton('Visualize...')
            viewButton.clicked.connect(
                partial(self.viewChannelData, posData, _spinBox)
            )
            _layout.addWidget(viewButton, alignment=Qt.AlignRight)

            _layout.addStretch(1)

            mainLayout.addLayout(_layout)

        buttonsLayout = QHBoxLayout()

        okButton = widgets.okPushButton(' Ok ')
        cancelButton = widgets.cancelPushButton(' Cancel ')

        buttonsLayout.addStretch(1)
        buttonsLayout.addWidget(cancelButton)
        buttonsLayout.addSpacing(20)
        buttonsLayout.addWidget(okButton)

        mainLayout.addSpacing(20)
        mainLayout.addLayout(buttonsLayout)

        okButton.clicked.connect(self.ok_cb)
        cancelButton.clicked.connect(self.close)

        self.setLayout(mainLayout)
    
    def viewChannelData(self, posData, spinBox):
        self.sender().setText('Loading...')
        QTimer.singleShot(
            200, partial(self._viewChannelData, posData, spinBox, self.sender())
        )

    def _viewChannelData(self, posData, spinBox, senderButton):      
        chNames = posData.chNames
        if len(chNames) > 1:
            ch_name_selector = prompts.select_channel_name(
                which_channel='segm', allow_abort=False
            )
            ch_name_selector.QtPrompt(
                self, chNames,'Select channel name to visualize: '
            )
            if ch_name_selector.was_aborted:
                return
            chName = ch_name_selector.channel_name
        else:
            chName = chNames[0]
        
        channel_file_path = load.get_filename_from_channel(
            posData.images_path, chName
        )
        posData.frame_i = 0
        posData.loadImgData(imgPath=channel_file_path)
        self.slideshowWin = imageViewer(
            posData=posData, spinBox=spinBox
        )
        self.slideshowWin.update_img()
        self.slideshowWin.show()
        senderButton.setText('Visualize...')

    def ok_cb(self):
        self.cancel = False
        for posData in self.posDatas:
            stopFrameNum = posData.stopFrameSpinbox.value()
            posData.stopFrameNum = stopFrameNum
        self.close()

class pgTestWindow(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)

        layout = QVBoxLayout()

        self.graphLayout = pg.GraphicsLayoutWidget()
        self.ax1 = pg.PlotItem()
        self.ax1.setAspectLocked(True)
        self.graphLayout.addItem(self.ax1)

        layout.addWidget(self.graphLayout)

        self.setLayout(layout)


class CombineMetricsMultiDfsDialog(_CombineMetricsDialog):
    sigOk = Signal(object, object)
    sigClose = Signal(bool)

    def __init__(self, acdcDfs, allChNames, parent=None, debug=False):
        super().__init__(
            allChNames, False, False, parent=parent, debug=debug,
            acdcDfs=acdcDfs
        )
    
    def setLogger(self, logger, logs_path, log_path):
        self.logger = logger
        self.logs_path = logs_path
        self.log_path = log_path
    
    def closeEvent(self, event):
        self.sigClose.emit(self.cancel)
        return super().closeEvent(event)
    
    def getCombinedDf(self):
        return self.getTestData()

    def ok_cb(self):
        if not self.newColNameLineEdit.text():
            self.warnEmptyEquationName()
            return
        if not self.okButton.isEnabled():
            self.test_cb()
            return

        self.expression = self.equationDisplay.toPlainText()
        self.newColname = self.newColNameLineEdit.text()
        self.cancel = False
        self.sigOk.emit(self.newColname, self.expression)
        self.close()
    
class CombineMetricsMultiDfsSummaryDialog(QBaseDialog):
    sigLoadAdditionalAcdcDf = Signal()

    def __init__(
            self, acdcDfs, allChNames, parent=None, debug=False
        ):
        super().__init__(parent)

        self.editedIndex = None
        self.cancel = True
        self.acdcDfs = acdcDfs
        self.allChNames = allChNames

        self.setWindowTitle('Combine measurements summary')
        
        mainLayout = QVBoxLayout()
        viewLayout = QGridLayout()
        buttonsLayout = QHBoxLayout()

        row = 0
        txt = html_utils.paragraph('Selected acdc_output tables:')
        viewLayout.addWidget(QLabel(txt), row, 0)

        row += 1
        items = [
            f'• <b>Table {i+1}</b>: <code>{e}</code>' 
            for i, e in enumerate(acdcDfs.keys())
        ]
        selectedAcdcDfsList = widgets.readOnlyQList()
        selectedAcdcDfsList.addItems(items)
        self.selectedAcdcDfsList = selectedAcdcDfsList

        tablesButtonsLayout = QVBoxLayout()
        loadAcdcDfButton = widgets.showInFileManagerButton('Load additional tables')
        tablesButtonsLayout.addWidget(loadAcdcDfButton)
        
        loadEquationsButton = widgets.reloadPushButton(
            'Load previously used equations'
        )
        tablesButtonsLayout.addWidget(loadEquationsButton)
        

        tablesButtonsLayout.addStretch(1)

        viewLayout.addWidget(selectedAcdcDfsList, row, 0)
        viewLayout.addLayout(tablesButtonsLayout, row, 1)
        viewLayout.setRowStretch(row, 1)

        row += 1
        txt = html_utils.paragraph('Equations:')
        viewLayout.addWidget(QLabel(txt), row, 0)

        row += 1
        self.equationsList = widgets.TreeWidget()
        self.equationsList.setFont(fonts.font)
        self.equationsList.setHeaderLabels(['Metric', 'Expression'])
        self.equationsList.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection)

        equationsButtonsLayout = QVBoxLayout()
        addEquationButton = widgets.addPushButton('Add metric')
        removeEquationButton = widgets.subtractPushButton('Remove metric(s)')
        editEquationButton = widgets.editPushButton('Edit metric')
        removeEquationButton.setDisabled(True)
        editEquationButton.setDisabled(True)
        self.removeEquationButton = removeEquationButton
        self.editEquationButton = editEquationButton

        equationsButtonsLayout.addWidget(addEquationButton)
        equationsButtonsLayout.addWidget(removeEquationButton)
        equationsButtonsLayout.addWidget(editEquationButton)
        equationsButtonsLayout.addStretch(1)
        
        viewLayout.addWidget(self.equationsList, row, 0)
        viewLayout.addLayout(equationsButtonsLayout, row, 1)
        viewLayout.setRowStretch(row, 2)

        cancelButton = widgets.cancelPushButton('Cancel')
        okButton = widgets.okPushButton('Ok')

        buttonsLayout.addStretch(1)
        buttonsLayout.addWidget(cancelButton)
        buttonsLayout.addSpacing(20)
        buttonsLayout.addWidget(okButton)

        viewLayout.setVerticalSpacing(10)
        mainLayout.addLayout(viewLayout)
        mainLayout.addSpacing(10)
        mainLayout.addLayout(buttonsLayout)

        okButton.clicked.connect(self.ok_cb)
        cancelButton.clicked.connect(self.close)
        addEquationButton.clicked.connect(self.addEquation_cb)
        loadAcdcDfButton.clicked.connect(self.loadButtonClicked)
        loadEquationsButton.clicked.connect(self.loadEquationsButtonClicked)
        removeEquationButton.clicked.connect(self.removeButtonClicked)
        editEquationButton.clicked.connect(self.editButtonClicked)
        self.equationsList.itemSelectionChanged.connect(
            self.onEquationItemSelectionChanged
        )

        self.setLayout(mainLayout)
    
    def setLogger(self, logger, logs_path, log_path):
        self.logger = logger
        self.logs_path = logs_path
        self.log_path = log_path
    
    def loadEquationsButtonClicked(self):
        MostRecentPath = myutils.getMostRecentPath()
        file_path = QFileDialog.getOpenFileName(
            self, 'Select equations file', MostRecentPath, "Config Files (*.ini)"
            ";;All Files (*)")[0]
        if file_path == '':
            return

        cp = config.ConfigParser()
        cp.read(file_path)
        sectionToMatch = [
            f'table{i+1}:{end}' for i, end in enumerate(self.acdcDfs)
        ]
        sectionToMatch = ';'.join(sectionToMatch)
        
        lists = {}
        nonMatchingLists = {}
        groupsDescr = {}
        
        for section in cp.sections():
            # Tag acdc_output names with <code> html and table(\d+) with html bold tag
            listName = ';'.join([
                re.sub(r'table(\d+):(.*)', r'<b>table\g<1></b>: <code>\g<2></code>', s) 
                for s in section.split(';')
            ])
            listName = listName.replace(';', ' ; ')
            children = [f'{opt} = {cp[section][opt]}' for opt in cp[section]]
            if section == sectionToMatch:
                groupsDescr[listName] = (
                    'Equations that were calculated from the <b>same '
                    'table names</b> you loaded'
                )
                lists[listName] = children
            else:
                groupsDescr[listName] = (
                    'Equations that were calculated from <b>table names that '
                    'you did not load</b> now'
                )
                nonMatchingLists[listName] = children
                # # Not implemented yet --> selecting from non matching table names
                # # would require an additional widget where the user sets 
                # # what df1 and df2 are.
                # trees[treeName] = children

        if not lists:
            msg = widgets.myMessageBox(wrapText=False, showCentered=False)
            txt = html_utils.paragraph("""
                <b>None of the equations</b> in the selected file used the <b>same 
                table names</b> that you loaded.<br><br>
                See below which table names and equations are present in the loaded file.
            """)
            with open(file_path) as iniFile:
                detailedText = iniFile.read()
            
            msg.warning(self, 'Not the same tables', txt, showDialog=False)
            msg.setDetailedText(detailedText, visible=True)
            msg.addShowInFileManagerButton(os.path.dirname(file_path))
            msg.exec_()
            return

        selectWindow = MultiListSelector(
            lists, groupsDescr=groupsDescr, title='Select equations to load',
            infoTxt='Select equations you want to load'
        )
        selectWindow.exec_()
        if selectWindow.cancel or not selectWindow.selectedItems:
            return

        for listName, equations in selectWindow.selectedItems.items():
            for equation in equations:
                metricName, expression = equation.split(' = ')
                self.addEquation(metricName, expression)
        

    def ok_cb(self):
        self.cancel = False
        self.equations = {}
        for i in range(self.equationsList.topLevelItemCount()):
            item = self.equationsList.topLevelItem(i)
            self.equations[item.text(0)] = item.text(1)

        self.close()
    
    def loadButtonClicked(self):
        self.sigLoadAdditionalAcdcDf.emit()
    
    def removeButtonClicked(self):
        for item in self.equationsList.selectedItems():
            self.equationsList.invisibleRootItem().removeChild(item)
        
    def editButtonClicked(self):
        self.editedItem = self.equationsList.selectedItems()[0]
        self.editedIndex = self.equationsList.indexOfTopLevelItem(self.editedItem)
        self.addEquation_cb()
    
    def onEquationItemSelectionChanged(self):
        selectedItems = self.equationsList.selectedItems()
        if len(selectedItems) == 1:
            self.editEquationButton.setDisabled(False)
            self.removeEquationButton.setDisabled(False)
        elif len(selectedItems) > 1:
            self.removeEquationButton.setDisabled(False)
            self.editEquationButton.setDisabled(True)
        else:
            self.removeEquationButton.setDisabled(True)
            self.editEquationButton.setDisabled(True)
    
    def addAcdcDfs(self, acdcDfsDict):
        self.acdcDfs = {**self.acdcDfs, **acdcDfsDict}
        items = [
            f'• <b>Table {i+1}</b>: <code>{e}</code>' 
            for i, e in enumerate(self.acdcDfs.keys())
        ]
        self.selectedAcdcDfsList.clear()
        self.selectedAcdcDfsList.addItems(items)

    def addEquation(self, newColname, expression):
        if self.editedIndex is not None:
            self.equationsList.invisibleRootItem().removeChild(self.editedItem)
        bkgrColor = QColor(*BACKGROUND_RGBA[:3], 200)
        item = widgets.TreeWidgetItem(
            self.equationsList, columnColors=[None, bkgrColor]
        )
        item.setText(0, newColname)
        item.setText(1, expression)
        if self.editedIndex is not None:
            self.equationsList.insertTopLevelItem(self.editedIndex, item)
        else:
            self.equationsList.addTopLevelItem(item)
        self.equationsList.resizeColumnToContents(0)
        self.equationsList.resizeColumnToContents(1)
        self.editedIndex = None
    
    def addEquation_cb(self):
        self.addEquationWin = CombineMetricsMultiDfsDialog(
            self.acdcDfs, self.allChNames, parent=self
        )
        if hasattr(self, 'logger'):
            self.addEquationWin.setLogger(
                self.logger, self.logs_path, self.log_path
            )
        if self.editedIndex is not None:
            editedMetricName = self.editedItem.text(0)
            self.addEquationWin.newColNameLineEdit.setText(editedMetricName)
            editedExpression = self.editedItem.text(1)
            self.addEquationWin.equationDisplay.setPlainText(editedExpression)
        self.addEquationWin.show()
        self.addEquationWin.sigOk.connect(self.addEquation)
        self.addEquationWin.sigClose.connect(self.addEquationClosed)
    
    def addEquationClosed(self, cancelled):
        if cancelled:
            self.editedIndex = None
    
    def showEvent(self, event) -> None:
        self.resize(int(self.width()*2), self.height())

class ShortcutEditorDialog(QBaseDialog):
    def __init__(
            self, 
            widgetsWithShortcut: dict, 
            delObjectKey='',
            delObjectButton: Literal['Middle click', 'Left click']='Middle click',
            zoomOutKeyValue: int=None,
            parent=None,
            mouseBindings: dict=None,
            hard_shortcuts: dict=None,
            highlighted_shortcut: str=None,
            show_delete_object_shortcut: bool=True
        ):
        # When show_delete_object_shortcut is False the "Delete object"
        # row is hidden and `delObjAction` stays None after Ok (callers
        # keep their own delete-object action)
        self.show_delete_object_shortcut = show_delete_object_shortcut
        self.delObjAction = None
        self.cancel = True
        super().__init__(parent)

        if hard_shortcuts is None:
            hard_shortcuts = {}
            
        self.new_hard_shortcuts = {}
        for shortcut, name in hard_shortcuts.items():
            shortcut = widgets.KeySequenceFromText(shortcut)
            shortcut_str = shortcut.toString()
            self.new_hard_shortcuts[name] = shortcut_str

        self.setWindowTitle('Customize keyboard shortcuts')

        mainLayout = QVBoxLayout()

        self.customShortcuts = {}
        self.shortcutLineEdits = {}

        scrollArea = widgets.ScrollArea(self)
        scrollArea.setWidgetResizable(True)
        self.scrollArea = scrollArea
        scrollAreaWidget = QWidget()
        entriesLayout = QGridLayout()
        
        conflict_prefix = 'Conflict with '
        all_names = (
            list(widgetsWithShortcut.keys()) 
            + list(self.new_hard_shortcuts.keys())
        )
        longest_name = max(all_names, key=len)
        self.conflict_text_formatter = (
            lambda name: (
                '<font color="red">'
                f'{conflict_prefix}'
                f'{name if not isinstance(name, tuple) else name[0]}'
                '</font>'
        ))
        longest_conflict_text = self.conflict_text_formatter(longest_name)

        doc = QTextDocument()
        warnConflictLabel = QLabel(longest_conflict_text)
        doc.setDefaultFont(warnConflictLabel.font())
        doc.setHtml(longest_conflict_text)
        max_warn_width = int(doc.idealWidth() + 10)
        
        row = 0
        
        if self.show_delete_object_shortcut:
            name = 'Delete object'
            button = widgets.PushButton(self, flat=True)
            button.setIcon(QIcon(":del_obj_click.svg"))
            self.delObjShortcutLineEdit = widgets.ShortcutLineEdit(
                allowModifiers=True, notAllowedModifier=Qt.AltModifier,
                allowMouseButtons=True
            )
            if delObjectKey is not None:
                self.delObjShortcutLineEdit.setText(delObjectKey)
            self.delObjButtonCombobox = QComboBox()
            self.delObjButtonCombobox.addItems(['Middle click', 'Left click'])
            self.delObjButtonCombobox.setCurrentText(delObjectButton)
            entriesLayout.addWidget(button, row, 0)
            entriesLayout.addWidget(QLabel('Delete object:'), row, 1)
            entriesLayout.addWidget(self.delObjShortcutLineEdit, row, 2)
            entriesLayout.addWidget(
                self.delObjButtonCombobox, row, 3, alignment=Qt.AlignLeft
            )
            warnConflictLabel = QLabel('')
            self.delObjShortcutLineEdit.warnConflictLabel = warnConflictLabel
            entriesLayout.addWidget(warnConflictLabel, row, 4)
            warnConflictLabel.setMinimumWidth(max_warn_width)
            self.delObjShortcutLineEdit.name = name
            self.shortcutLineEdits[name] = self.delObjShortcutLineEdit
            self.delObjShortcutLineEdit.textChanged.connect(self.shortcutChanged)
            self.delObjShortcutLineEdit.clicked.connect(self.setShortcutLineEditEventFilter)
            self.delObjShortcutLineEdit.editingFinished.connect(self.releaseShortcutLineEditEventFilter) 
            row += 1

        name = 'Zoom out'
        button = widgets.PushButton(self, flat=True)
        label = QLabel('Zoom out:')
        self.zoomShortcutLineEdit = widgets.ShortcutLineEdit(allowMouseButtons=True)
        if zoomOutKeyValue is not None:
            zoomOutKeySequence = widgets.KeySequenceFromText(zoomOutKeyValue)
            self.zoomShortcutLineEdit.setText(zoomOutKeySequence.toString())
            self.zoomShortcutLineEdit.key = zoomOutKeyValue
        self.zoomShortcutLineEdit.textChanged.connect(self.shortcutChanged)
        self.zoomShortcutLineEdit.clicked.connect(
            self.setShortcutLineEditEventFilter)
        self.zoomShortcutLineEdit.editingFinished.connect(
            self.releaseShortcutLineEditEventFilter)
        entriesLayout.addWidget(button, row, 0)
        entriesLayout.addWidget(label, row, 1)
        entriesLayout.addWidget(self.zoomShortcutLineEdit, row, 2)
        self.shortcutLineEdits[name] = self.zoomShortcutLineEdit
        self.zoomShortcutLineEdit.name = name
        warnConflictLabel = QLabel('')
        self.zoomShortcutLineEdit.warnConflictLabel = warnConflictLabel
        entriesLayout.addWidget(warnConflictLabel, row, 4)
        warnConflictLabel.setMinimumWidth(max_warn_width)
        
        row += 1
        
        # sort dicitonaries
        keep_at_beginning = ['Next', 'Previous']
        if highlighted_shortcut is not None:
            keep_at_beginning.insert(0, highlighted_shortcut)

        # used for organizing the shortcuts into groups based on their names
        grouped_keys = {
            'keep_at_beginning': [],
            'other': [],
            '(lineage tree)': [],
            '(cell cycle analysis)': [],
        }

        widgetsWithShortcut = self._groupAndSortShortcuts(
            widgetsWithShortcut, keep_at_beginning, grouped_keys
        )
        
        # based on name, only check uniquness within these groups
        # and the forbidden ones.
        exclusivity_groups = {
            '(lineage tree)': [],
            '(cell cycle analysis)': [],
            'other': [],
        }
        
        exclusivity_groups['other'] = grouped_keys['other'] + grouped_keys['keep_at_beginning']
        for key, value in grouped_keys.items():
            if key not in ['keep_at_beginning', 'other']:
                exclusivity_groups[key] = value
                
        self.exclusivity_groups_reverse = {
            name: group for group, names in exclusivity_groups.items() for name in names
        }

        grouped_keys = {
            'keep_at_beginning': [],
            'other': [],
        }
        self.new_hard_shortcuts = self._groupAndSortShortcuts(
            self.new_hard_shortcuts, keep_at_beginning, grouped_keys
        )
            
        for group, shortcuts in widgetsWithShortcut.items():
            if not shortcuts:
                continue
            title = group.strip('()').replace('_', ' ').capitalize()
            entriesLayout.addWidget(QLabel(f'<b>{title}</b>'), row, 0, 1, 5)
            row += 1
            for name, widget in shortcuts.items():
                button = widgets.PushButton(self, flat=True)
                try:
                    button.setIcon(widget.icon())
                except:
                    pass
                label = QLabel(f'{name}:')
                shortcutLineEdit = widgets.ShortcutLineEdit(
                    allowMouseButtons=True
                )
                if mouseBindings is not None and name in mouseBindings:
                    mouse_button = mouseBindings[name]
                    btn_name = QtScoped.mouse_button_name(mouse_button)
                    shortcutLineEdit.setText(f'Mouse {btn_name}')
                    isShortcutKeyPress = False
                    isShortcutMouseButton = True
                elif hasattr(widget, 'keyPressShortcut'):
                    shortcutLineEdit.key = widget.keyPressShortcut
                    shortcut = widgets.KeySequenceFromText(
                        widget.keyPressShortcut
                    )
                    isShortcutKeyPress = True
                    isShortcutMouseButton = False
                else:
                    shortcut = widget.shortcut()
                    isShortcutKeyPress = False
                    isShortcutMouseButton = False

                if isShortcutMouseButton:
                    mouse_button = mouseBindings[name]
                    btn_name = QtScoped.mouse_button_name(mouse_button)
                    shortcutLineEdit.setText(f'Mouse {btn_name}')
                else:
                    shortcutLineEdit.setText(shortcut.toString())

                shortcutLineEdit.textChanged.connect(self.shortcutChanged)
                shortcutLineEdit.isShortcutKeyPress = isShortcutKeyPress
                shortcutLineEdit.isShortcutMouseButton = isShortcutMouseButton
                shortcutLineEdit.clicked.connect(
                    self.setShortcutLineEditEventFilter
                )
                shortcutLineEdit.editingFinished.connect(
                    self.releaseShortcutLineEditEventFilter
                )

                entriesLayout.addWidget(button, row, 0)
                entriesLayout.addWidget(label, row, 1)
                entriesLayout.addWidget(shortcutLineEdit, row, 2)
                shortcutLineEdit.name = name
                self.shortcutLineEdits[name] = shortcutLineEdit

                warnConflictLabel = QLabel('')
                shortcutLineEdit.warnConflictLabel = warnConflictLabel
                entriesLayout.addWidget(warnConflictLabel, row, 4)
                warnConflictLabel.setMinimumWidth(max_warn_width)

                if (
                        highlighted_shortcut is not None
                        and name == highlighted_shortcut
                    ):
                    shortcutLineEdit.setStyleSheet(
                        LINEEDIT_WARNING_STYLESHEET
                    )
                row += 1

        for group, shortcuts in self.new_hard_shortcuts.items():
            if not shortcuts:
                continue
            title = group.strip('()').replace('_', ' ').capitalize()
            title = title + ' (not customizable)'
            entriesLayout.addWidget(QLabel(f'<b>{title}</b>'), row, 0, 1, 5)
            row += 1
            for what, shortcut in shortcuts.items():
                button = widgets.PushButton(self, flat=True)
                if isinstance(what, str):
                    label = QLabel(f'{what}:')
                else:
                    (name, widget) = what
                    try:
                        button.setIcon(widget.icon())
                    except:
                        pass
                    label = QLabel(f'{name}:')
                lineEditTxt = QLabel(shortcut)
                entriesLayout.addWidget(button, row, 0)
                entriesLayout.addWidget(label, row, 1)
                entriesLayout.addWidget(lineEditTxt, row, 2)
                row += 1
        
        entriesLayout.setColumnStretch(0, 0)
        entriesLayout.setColumnStretch(1, 0)
        entriesLayout.setColumnStretch(2, 1)
        entriesLayout.setColumnStretch(3, 0)
        entriesLayout.setColumnStretch(4, 0)

        scrollAreaWidget.setLayout(entriesLayout)
        scrollArea.setWidget(scrollAreaWidget)
        buttonsLayout = widgets.CancelOkButtonsLayout()

        buttonsLayout.okButton.clicked.connect(self.ok_cb)
        buttonsLayout.cancelButton.clicked.connect(self.close)

        mainLayout.addWidget(scrollArea)
        mainLayout.addSpacing(20)
        mainLayout.addLayout(buttonsLayout)

        self.setFont(fonts.font)
        self.setLayout(mainLayout)

    def _groupAndSortShortcuts(
            self, 
            shortcuts_dict, 
            keep_at_beginning, 
            grouped_keys
        ):
        for key in shortcuts_dict.keys():
            actual_key = key
            if isinstance(key, tuple):
                key = key[0]
            found = False
            if key in keep_at_beginning:
                grouped_keys['keep_at_beginning'].append(actual_key)
            else:
                for group_key in grouped_keys.keys():
                    if key.endswith(group_key) and group_key not in ['keep_at_beginning', 'other']:
                        grouped_keys[group_key].append(actual_key)
                        found = True
                        break
                if not found:
                    grouped_keys['other'].append(actual_key)

        grouped_shortcuts = {}
        for group, group_list in grouped_keys.items():
            sorted_keys = natsorted(
                group_list,
                key=lambda x: x[0] if isinstance(x, tuple) else x
            )
            grouped_shortcuts[group] = {
                k: shortcuts_dict[k]
                for k in sorted_keys
            }
        return grouped_shortcuts
        
    def setShortcutLineEditEventFilter(self):
        sender = self.sender()
        previous = getattr(self, '_activeShortcutLineEdit', None)
        if previous is not None and previous is not sender:
            QApplication.instance().removeEventFilter(previous)
            previous.isRecording = False

        QApplication.instance().installEventFilter(sender)
        sender.isRecording = True
        self._activeShortcutLineEdit = sender

    def releaseShortcutLineEditEventFilter(self):
        sender = self.sender()
        QApplication.instance().removeEventFilter(sender)
        sender.isRecording = False
        if getattr(self, '_activeShortcutLineEdit', None) is sender:
            self._activeShortcutLineEdit = None
        
    def shortcutChanged(self, text):
        sender = self.sender()
        self.checkDuplicateShortcuts(text, sender=sender)
        self.updateMouseBindings(text, sender=sender)
    
    def updateMouseBindings(self, text, sender=None):
        if sender is None:
            sender = self.sender()
        if text.startswith('Mouse '):
            sender.isShortcutMouseButton = True
        else:
            sender.isShortcutMouseButton = False
    
    def checkDuplicateShortcuts(self, text, sender=None):
        if sender is None:
            sender = self.sender()
            
        warnConflictLabel = getattr(sender, 'warnConflictLabel', None)
        if warnConflictLabel is not None:
            warnConflictLabel.setText('')
            
            
        if hasattr(sender, 'conflictWith'):
            conflictWith = getattr(sender, 'conflictWith')
            if conflictWith is not None:
                for name_other, shortcutLineEdit in self.shortcutLineEdits.items():
                    if name_other == conflictWith:
                        warnConflictLabel_other = getattr(shortcutLineEdit, 'warnConflictLabel', None)
                        if warnConflictLabel_other is not None:
                            warnConflictLabel_other.setText('')
                        shortcutLineEdit.conflictWith = None
                
        sender.conflictWith = None
            
        if text == '':
            return

        # `text` (textChanged) is the displayed text, which uses macOS key
        # names on macOS ('Command+O'), while ShortcutLineEdit.text() gives
        # the portable form ('Ctrl+O'): compare portable forms
        text = widgets.macShortcutToWindows(text)
        name = sender.name
        group_updated = self.exclusivity_groups_reverse.get(name, 'other')
        for name_other, shortcutLineEdit in self.shortcutLineEdits.items():
            group = self.exclusivity_groups_reverse.get(name_other, 'other')
            if group != group_updated:
                continue    
            if shortcutLineEdit == sender:
                continue
            if shortcutLineEdit.text() != text:
                continue
            # shortcutLineEdit.setText('')
            warnConflictLabel = getattr(shortcutLineEdit, 'warnConflictLabel', None)
            if warnConflictLabel is not None:
                warnConflictLabel.setText(
                    self.conflict_text_formatter(name)
                )
            warnConflictLabel_sender = getattr(sender, 'warnConflictLabel', None)
            if warnConflictLabel_sender is not None:
                warnConflictLabel_sender.setText(
                    self.conflict_text_formatter(name_other)
                )
            sender.conflictWith = name_other
            break
        for shortcuts in self.new_hard_shortcuts.values():
            for name_other, shortcut_txt in shortcuts.items():
                if widgets.macShortcutToWindows(shortcut_txt) == text:
                    warnConflictLabel = getattr(
                        sender, 'warnConflictLabel', None
                    )
                    if warnConflictLabel is not None:
                        warnConflictLabel.setText(
                            self.conflict_text_formatter(name_other)
                        )
                    return
    
    def warnInvalidKeySequenceDelObjWithLeftClick(self):
        txt = html_utils.paragraph(
            'The selected key sequence to delete objects with "Left click" '
            'is invalid.<br><br>'
            'Only "Middle click" can be used without pressing keys.<br><br>'
            'Thank you for your patience!'
        )
        msg = widgets.myMessageBox()
        msg.warning(self, 'Invalid key sequence to delete objects', txt)
    
    def ok_cb(self):
        if self.show_delete_object_shortcut:
            delObjButtonText = self.delObjButtonCombobox.currentText()
            delObjKeySequence = self.delObjShortcutLineEdit.keySequence
            if delObjButtonText == 'Left click' and delObjKeySequence is None:
                self.warnInvalidKeySequenceDelObjWithLeftClick()
                return
        
        self.shortcutLineEdits.pop('Zoom out', None)
        # 'Delete object' row is missing when show_delete_object_shortcut
        # is False
        self.shortcutLineEdits.pop('Delete object', None)
        self.cancel = False
        self.mouseBindings = dict()
        for name, shortcutLineEdit in self.shortcutLineEdits.items():
            text = shortcutLineEdit.text()
            if shortcutLineEdit.isShortcutMouseButton:
                button_name = text.split('Mouse ')[-1]
                button = getattr(Qt.MouseButton, button_name, None)
                if button is None:
                    printl(f'Warning: could not find mouse button for {button_name}')
                    continue
                self.mouseBindings[name] = button
                self.customShortcuts[name] = (text, button)
            elif shortcutLineEdit.isShortcutKeyPress:
                self.customShortcuts[name] = (text, shortcutLineEdit.key)
            else:
                self.customShortcuts[name] = (
                    text, shortcutLineEdit.keySequence
                )
        
        if self.show_delete_object_shortcut:
            delObjQtButton = (
                Qt.MouseButton.LeftButton if delObjButtonText == 'Left click'
                else Qt.MouseButton.MiddleButton
            )
            self.delObjAction = delObjKeySequence, delObjQtButton
        self.zoomOutKeyValue = self.zoomShortcutLineEdit.key
        
        self.close()
        
    def closeEvent(self, event):
        active = getattr(self, '_activeShortcutLineEdit', None)
        if active is not None:
            QApplication.instance().removeEventFilter(active)
            active.isRecording = False
            self._activeShortcutLineEdit = None
        super().closeEvent(event)
    
    def showEvent(self, event) -> None:
        minimumWidth = self.scrollArea.minimumWidthNoScrollbar()
        self.resize(int(minimumWidth * 1.1), self.height())
        self.move(self.x(), 100)

class SelectAcdcDfVersionToRestore(QBaseDialog):
    def __init__(self, posData, parent=None):
        super().__init__(parent=parent)
        
        self.cancel = True
        
        self.setWindowTitle('Select annotations table to restore')
        
        mainLayout = QVBoxLayout()
        
        acdc_df_filename = os.path.basename(posData.acdc_output_csv_path)
        instructionsLabel = html_utils.paragraph(
            f'Select an <b>older version</b> of the <code>{acdc_df_filename}</code> '
            'annotations table to load.<br><br>'
            'The datetime refers to the time you replaced the old version with '
            'a newer one.<br><br>'
        )
        mainLayout.addWidget(QLabel(instructionsLabel))
        
        self.savedListBox = None
        if os.path.exists(posData.acdc_output_backup_zip_path):
            zip_path = posData.acdc_output_backup_zip_path
            self.savedArchivefilepath = zip_path
            with zipfile.ZipFile(zip_path, mode='r') as zip:
                csv_names = natsorted(zip.namelist(), reverse=True)
            
            keys = [csv_name[:-4] for csv_name in csv_names]

            self.savedKeys = keys
            f = load.ISO_TIMESTAMP_FORMAT
            timestamps = [datetime.datetime.strptime(key, f) for key in keys]
            items = [date.strftime(r'%d %b %Y, %H:%M:%S') for date in timestamps]
            mainLayout.addWidget(QLabel('Saved annotations:'))
            self.savedListBox = widgets.listWidget()
            self.savedListBox.addItems(items)
            mainLayout.addWidget(self.savedListBox)
            self.savedListBox.itemSelectionChanged.connect(
                self.onItemSelectionChanged
            )
        
        recovery_folderpath = posData.recoveryFolderpath()
        unsaved_recovery_folderpath = os.path.join(
            recovery_folderpath, 'never_saved'
        )
        self.neverSavedFolderpath = unsaved_recovery_folderpath
        files = myutils.listdir(unsaved_recovery_folderpath)
        csv_files = [file for file in files if file.endswith('.csv')]
        self.neverSavedListBox = None
        if csv_files:
            csv_names = natsorted(csv_files, reverse=True)
            keys = [csv_name[:-4] for csv_name in csv_names]
            self.neverSavedKeys = keys
            f = load.ISO_TIMESTAMP_FORMAT
            timestamps = [
                datetime.datetime.strptime(key, f) for key in keys
            ]
            items = [date.strftime(r'%d %b %Y, %H:%M:%S') for date in timestamps]
            mainLayout.addWidget(QLabel('Never saved annotations:'))
            self.neverSavedListBox = widgets.listWidget()
            self.neverSavedListBox.addItems(items)
            mainLayout.addWidget(self.neverSavedListBox)
            self.neverSavedListBox.itemSelectionChanged.connect(
                self.onItemSelectionChanged
            )
                
        cancelOkLayout = widgets.CancelOkButtonsLayout()
        
        cancelOkLayout.okButton.clicked.connect(self.ok_cb)
        cancelOkLayout.cancelButton.clicked.connect(self.close)
        
        mainLayout.addSpacing(20)
        mainLayout.addLayout(cancelOkLayout)
        
        self.setLayout(mainLayout)
        
        self.setFont(fonts.font)
    
    def ok_cb(self):
        self.cancel = False
        try:
            for i in range(self.savedListBox.count()):
                item = self.savedListBox.item(i)
                if item.isSelected():
                    self.selectedTimestamp = item.text()
                    self.selectedKey = self.savedKeys[i]
                    self.archiveFilePath = self.savedArchivefilepath
                    break
        except Exception as e:
            pass
        
        try:
            for i in range(self.neverSavedListBox.count()):
                item = self.neverSavedListBox.item(i)
                if item.isSelected():
                    self.selectedTimestamp = item.text()
                    self.selectedKey = self.neverSavedKeys[i]
                    self.archiveFilePath = self.neverSavedFolderpath
                    break
        except Exception as e:
            pass
        self.close()
    
    def onItemSelectionChanged(self):
        otherListBox = (
            self.savedListBox if self.sender() == self.neverSavedListBox
            else self.neverSavedListBox
        )
        if otherListBox is None:
            return
        for i in range(otherListBox.count()):
            item = otherListBox.item(i)
            item.setSelected(False)

class ChangeUserProfileFolderPathDialog(QBaseDialog):
    def __init__(self, posData, parent=None):
        super().__init__(parent=parent)
        
        self.cancel = True
        
        self.setWindowTitle('Change user profile folder path')
        
        mainLayout = QVBoxLayout()
        
        acdc_folders = load.get_all_acdc_folders(user_profile_path)
        acdc_folders_format = [f'  - {folder}' for folder in acdc_folders]
        acdc_folders_format = '<br>'.join(acdc_folders_format)
        
        txt = (f"""
            Current user profile path:<br><br>
            <code>{user_profile_path}</code><br><br>
            The user profile contains the following Cell-ACDC folders:<br><br>
            {acdc_folders_format}<br><br>
            After clicking "Ok" you will be <b>asked to select the folder</b> where 
            you want to <b>migrate</b> the user profile data. 
        """)
        
        txt = html_utils.paragraph(txt)
        label = QLabel(txt)
        
        mainLayout.addWidget(label)
        
        buttonsLayout = widgets.CancelOkButtonsLayout()
        buttonsLayout.okButton.clicked.connect(self.ok_cb)
        buttonsLayout.cancelButton.clicked.connect(self.close)
        
        mainLayout.addSpacing(20)
        mainLayout.addLayout(buttonsLayout)
        mainLayout.addStretch()
        
        self.setLayout(mainLayout)
    
    def ok_cb(self):
        self.cancel = False
        self.close()
 
class SelectFeaturesRange:
    _externalMetricPlaceholder = 'Select external metric...'
    _invalidSelectionStyle = 'QComboBox { background-color: red; }'

    def __init__(
            self, 
            posData, 
            force_postprocess_2D=False, 
            qparent=None,
            sigValueChanged=None,
            sigNumberChannelsRequested=None,
            addCustomChannels=False,
            external_metrics=None,
        ) -> None:
        self.posData = posData
        self.qparent = qparent
        self.force_postprocess_2D = force_postprocess_2D
        self.sigValueChanged = sigValueChanged
        self.sigNumberChannelsRequested = sigNumberChannelsRequested
        self.addCustomChannels = addCustomChannels
        self.external_metrics = external_metrics
        self.featureGroup = 'external_metrics'
        self.lowRangeWidgets = widgets.CheckableSpinBoxWidgets()
        self.highRangeWidgets = widgets.CheckableSpinBoxWidgets()        
        
        if self.external_metrics is None:
            self.selectButton = widgets.FeatureSelectorButton(
                'Click to select feature...'
            )
            self.selectButton.setSizeLongestText(
                'Spotfit intens. metric, Foregr. integral gauss. peak'
            )
            self.selectButton.clicked.connect(self.selectFeature)
            self.selectButton.setCursor(Qt.PointingHandCursor)
        else:
            # Use a combo-box when features come from an external source.
            self.selectButton = QComboBox()
            self.selectButton.currentTextChanged.connect(
                self._onExternalMetricChanged
            )
            self.updateExternalMetrics(external_metrics)

        self.selectedFeatureGroups = {}
        self._selectionBlinker = None

        self.widgets = [
            {'pos': (0, 0), 'widget': self.lowRangeWidgets.checkbox}, 
            {'pos': (1, 0), 'widget': self.lowRangeWidgets.spinbox}, 
            {'pos': (1, 1), 'widget': widgets.LessThanPushButton(flat=True)},
            {'pos': (1, 2), 'widget': self.selectButton},
            {'pos': (1, 3), 'widget': widgets.LessThanPushButton(flat=True)},
            {'pos': (0, 4), 'widget': self.highRangeWidgets.checkbox},
            {'pos': (1, 4), 'widget': self.highRangeWidgets.spinbox}, 
            {'pos': (2, 0), 'widget': widgets.VerticalSpacerEmptyWidget(height=10)}
        ]
        self.columnsStretches = {0: 0, 1: 0, 2: 1, 3: 0, 4: 0}
        
    def _setSelectionInvalidState(self, is_invalid):
        if not isinstance(self.selectButton, QComboBox):
            return
        self.selectButton.setStyleSheet(
            self._invalidSelectionStyle if is_invalid else ''
        )

    def setText(self, text):
        if isinstance(self.selectButton, QComboBox):
            if text == '':
                self.selectButton.setCurrentIndex(0)
                self._setSelectionInvalidState(False)
                return

            idx = self.selectButton.findText(text)
            if idx == -1:
                self.selectButton.addItem(text)
                idx = self.selectButton.findText(text)
                self.selectButton.setItemData(idx, QColor('red'), Qt.ForegroundRole)
                self.selectButton.setCurrentIndex(idx)
                self._setSelectionInvalidState(True)
                return
            self.selectButton.setCurrentIndex(idx)
            has_stale_color = (
                self.selectButton.itemData(idx, Qt.ForegroundRole) is not None
            )
            self._setSelectionInvalidState(has_stale_color)
            return

        self.selectButton.setText(text)

    def text(self):
        if isinstance(self.selectButton, QComboBox):
            return self.selectButton.currentText()
        return self.selectButton.text()

    def hasValidSelection(self, blink_on_invalid=False):
        text = self.text()
        if not text:
            if blink_on_invalid:
                self._setSelectionInvalidState(True)
            return False
        if isinstance(self.selectButton, QComboBox):
            idx = self.selectButton.currentIndex()
            has_stale_color = (
                self.selectButton.itemData(idx, Qt.ForegroundRole) is not None
            )
            isValid = (
                text != self._externalMetricPlaceholder
                and not has_stale_color
            )
            if not isValid and blink_on_invalid:
                self._setSelectionInvalidState(True)
            elif isValid:
                self._setSelectionInvalidState(False)
            return isValid

        isValid = text.find('Click') == -1
        if not isValid and blink_on_invalid:
            self._setSelectionInvalidState(True)
        return isValid

    def hasInvalidExternalMetric(self, blink_on_invalid=False):
        """Return True when a stale (red) external metric is selected."""
        if not isinstance(self.selectButton, QComboBox):
            return False
        idx = self.selectButton.currentIndex()
        color = self.selectButton.itemData(idx, Qt.ForegroundRole)
        invalid = color is not None
        if invalid and blink_on_invalid:
            self._setSelectionInvalidState(True)
        elif not invalid:
            self._setSelectionInvalidState(False)
        return invalid

    def _onExternalMetricChanged(self, text):
        if isinstance(self.selectButton, QComboBox):
            is_placeholder = text == self._externalMetricPlaceholder
            idx = self.selectButton.currentIndex()
            has_stale_color = (
                self.selectButton.itemData(idx, Qt.ForegroundRole) is not None
            )
            self._setSelectionInvalidState(is_placeholder or has_stale_color)

        if self.sigValueChanged is None:
            return
        if text == self._externalMetricPlaceholder:
            return
        self.sigValueChanged(None)
    
    def selectFeature(self):
        loadedChNames = [self.posData.user_ch_name]
        notLoadedChNames = []
        isZstack = self.posData.SizeZ > 1 and not self.force_postprocess_2D
        isSegm3D = self.posData.isSegm3D and not self.force_postprocess_2D
        self.selectFeatureDialog = SetMeasurementsDialog(
            loadedChNames, notLoadedChNames, isZstack, isSegm3D,
            posData=self.posData, parent=self.qparent,
            isSingleSelection=True, is_concat=True,
            addCustomChannels=self.addCustomChannels
        )
        # self.selectFeatureDialog.resizeVertical()
        if self.sigNumberChannelsRequested is not None:
            self.selectFeatureDialog.sigNumberChannelsRequested.connect(
                self.sigNumberChannelsRequested
            )
        self.selectFeatureDialog.sigClosed.connect(self.setFeatureText)
        self.selectFeatureDialog.show()
    
    def setFeatureText(self):
        if self.selectFeatureDialog.cancel:
            return
        self.selectButton.setFlat(True)
        selectedMetricName, selectedMetricGroup = (
            self.selectFeatureDialog.selectedMetricNameAndGroup()
        )
        self.selectButton.setText(selectedMetricName)
        self.featureGroup = selectedMetricGroup
        
    def updateExternalMetrics(self, external_metrics):
        if not isinstance(self.selectButton, QComboBox):
            raise RuntimeError(
                'updateExternalMetrics can only be called for external-metrics '
                'selectors'
            )

        currentText = self.selectButton.currentText()
        if external_metrics is None:
            self.external_metrics = []
        elif isinstance(external_metrics, (list, tuple, set)):
            self.external_metrics = list(external_metrics)
        else:
            raise TypeError(
                'external_metrics must be None, list, tuple, or set of strings'
                'However, got type: ' + str(type(external_metrics)) + ' with value: ' + str(external_metrics)
            )

        if any(not isinstance(metric, str) for metric in self.external_metrics):
            raise TypeError('external_metrics values must be strings')

        self.selectButton.blockSignals(True)
        self.selectButton.clear()
        self.selectButton.addItem(self._externalMetricPlaceholder)
        self.selectButton.addItems(self.external_metrics)

        for i in range(1, self.selectButton.count()):
            self.selectButton.setItemData(i, None, Qt.ForegroundRole)

        if currentText and currentText != self._externalMetricPlaceholder:
            idx = self.selectButton.findText(currentText)
            if idx == -1:
                self.selectButton.addItem(currentText)
                idx = self.selectButton.findText(currentText)
                self.selectButton.setItemData(idx, QColor('red'), Qt.ForegroundRole)
            self.selectButton.setCurrentIndex(idx)
        else:
            self.selectButton.setCurrentIndex(0)

        self.selectButton.blockSignals(False)

        if self.sigValueChanged is not None:
            self.sigValueChanged(None)
        

class SelectFeaturesRangeDialog(QBaseDialog):
    sigValueChanged = Signal(object)
    sigNumberChannelsRequested = Signal(int)
    
    def __init__(self, posData=None, parent=None, force_postprocess_2D=False,
                 addCustomChannels=False, external_metrics=None):
        super().__init__(parent)
        
        self.force_postprocess_2D = force_postprocess_2D
        layout = QVBoxLayout()
        self.setWindowTitle('Custom features for post-processing')
        
        self.groupbox = SelectFeaturesRangeGroupbox(
            posData=posData, parent=parent, 
            force_postprocess_2D=force_postprocess_2D,
            addCustomChannels=addCustomChannels,
            external_metrics=external_metrics
        )
        self.groupbox.sigNumberChannelsRequested.connect(self.sigNumberChannelsRequested.emit)
        
        buttonsLayout = QHBoxLayout()
        okPushButton = widgets.okPushButton(' Ok ')
        
        buttonsLayout.addStretch(1)
        buttonsLayout.addWidget(okPushButton)
        
        okPushButton.clicked.connect(self.ok_cb)

        layout.addWidget(self.groupbox)
        layout.addSpacing(10)
        layout.addLayout(buttonsLayout)
        
        self.setLayout(layout)
    
    def ok_cb(self):
        if self.groupbox.selectedFeaturesRange():
            self.sigValueChanged.emit(None)
        self.hide()

    def updateExternalMetrics(self, external_metrics):
        self.groupbox.updateExternalMetrics(external_metrics)

    def showEvent(self, event):
        self.groupbox.hasInvalidExternalMetrics(blink_on_invalid=True)
        return super().showEvent(event)

class SelectFeaturesRangeGroupbox(QGroupBox):
    sigNumberChannelsRequested = Signal(int)
    def __init__(
            self, posData=None, parent=None, force_postprocess_2D=False,
            addCustomChannels=False,external_metrics=None
        ):
        super().__init__(parent)

        self.setTitle('Features and thresholds for filtering segmented objects')
        # self.setCheckable(True)

        self.posData = posData
        self.force_postprocess_2D = force_postprocess_2D
        self.addCustomChannels = addCustomChannels
        self.external_metrics = external_metrics
        
        self._layout = QGridLayout()
        self._layout.setVerticalSpacing(0)

        firstSelector = SelectFeaturesRange(
            posData, force_postprocess_2D=force_postprocess_2D,
            addCustomChannels=self.addCustomChannels,
            sigNumberChannelsRequested=self.sigNumberChannelsRequested.emit,
            external_metrics=external_metrics,
        )
        self.addButton = widgets.addPushButton('  Add feature    ')
        self.addButton.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        for col, widget in enumerate(firstSelector.widgets):
            row, col = widget['pos']
            self._layout.addWidget(widget['widget'], row, col)
        for col, stretch in firstSelector.columnsStretches.items():
            self._layout.setColumnStretch(col, stretch)
            
        lastCol = self._layout.columnCount()
        self._layout.addWidget(self.addButton, 0, lastCol+1, 2, 1)
        self.lastCol = lastCol+1
        self.selectors = [firstSelector]

        self.setLayout(self._layout)

        # self.setFont(fonts.font)

        self.addButton.clicked.connect(self.addFeatureField)

    def addFeatureField(self):
        row = self._layout.rowCount()
        selector = SelectFeaturesRange(
            self.posData, force_postprocess_2D=self.force_postprocess_2D,
            addCustomChannels=self.addCustomChannels,
            sigNumberChannelsRequested=self.sigNumberChannelsRequested.emit,
            external_metrics=self.external_metrics,
        )
        delButton = widgets.delPushButton('Remove feature')
        delButton.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        delButton.selector = selector
        selector.delButton = delButton
        for col, widget in enumerate(selector.widgets):
            relRow, col = widget['pos']
            self._layout.addWidget(widget['widget'], relRow+row, col)
        self._layout.addWidget(delButton, row, self.lastCol, 2, 1)
        self.selectors.append(selector)
        delButton.clicked.connect(self.removeFeatureField)
    
    def resetFields(self):
        while len(self.selectors) > 1:
            selector = self.selectors[-1]
            selector.delButton.click()
        firstSelector = self.selectors[0]
        firstSelector.setText('')
        firstSelector.lowRangeWidgets.checkbox.setChecked(False)
        firstSelector.highRangeWidgets.checkbox.setChecked(False)
    
    def removeFeatureField(self):
        delButton = self.sender()
        for widget in delButton.selector.widgets:
            self._layout.removeWidget(widget['widget'])
        self._layout.removeWidget(delButton)
        self.selectors.remove(delButton.selector)
    
    def selectedFeaturesRange(self):
        featuresRange = {}
        for selector in self.selectors:
            if not selector.hasValidSelection(blink_on_invalid=True):
                continue
            featuresRange[selector.text()] = (
                selector.lowRangeWidgets.value(), 
                selector.highRangeWidgets.value()
            )
        return featuresRange

    def selectedFeaturesGroup(self):
        featuresGroup = {}
        for selector in self.selectors:
            if not selector.hasValidSelection(blink_on_invalid=True):
                continue
            group = selector.featureGroup                
            featuresGroup[selector.text()] = group
        return featuresGroup

    def updateExternalMetrics(self, external_metrics):
        self.external_metrics = external_metrics
        for selector in self.selectors:
            selector.updateExternalMetrics(external_metrics)

    def hasInvalidExternalMetrics(self, blink_on_invalid=False):
        results = [s.hasInvalidExternalMetric(blink_on_invalid=blink_on_invalid) for s in self.selectors]
        return any(results)

    def groupedFeatures(self):
        featuresGroup = self.selectedFeaturesGroup()
        groupedFeatures = {}
        for feature, group in featuresGroup.items():
            group = featuresGroup[feature]
            if isinstance(group, str):
                key = group
                if key not in groupedFeatures:
                    groupedFeatures[key] = []
                groupedFeatures[key].append(feature)
            else:
                key, channel = list(group.items())[0]
                if key not in groupedFeatures:
                    groupedFeatures[key] = {}
                if channel not in groupedFeatures[key]:
                    groupedFeatures[key][channel] = []
                groupedFeatures[key][channel].append(feature)
        return groupedFeatures
    
    def setValue(self, value):
        pass

def get_existing_directory(allow_images_path=True, **kwargs):
    while True:
        folder_path = qtpy.compat.getexistingdirectory(**kwargs)
        if not folder_path:
            return
        
        if allow_images_path:
            return folder_path
        
        pos_folderpath = os.path.dirname(folder_path)
        is_images_folder = (
            folder_path.endswith('Images') 
            and os.path.basename(pos_folderpath).startswith('Position_')
            and os.path.isdir(folder_path)
        )
        if not is_images_folder:
            return folder_path
        
        txt = html_utils.paragraph(
            'You <b>cannot save</b> to the <code>Images</code> folder '
            'because it is reserved to files that start with the same '
            'basename.<br><br>Thank you for your patience!'
        )
        msg = widgets.myMessageBox()
        msg.warning(kwargs['parent'], 'Cannot save here', txt)

class ScaleBarPropertiesDialog(QBaseDialog):
    sigValueChanged = Signal(object)
    
    def __init__(
            self, maxLength, maxThickness, PhysicalSizeX, parent=None, 
            **properties
        ):
        super().__init__(parent=parent)
        
        self.cancel = True
        self.setWindowTitle('Scale bar properties')
        
        self.PhysicalSizeX = PhysicalSizeX
        
        mainLayout = QVBoxLayout()
        
        formLayout = widgets.FormLayout()
        formLayout.setVerticalSpacing(10)
        formLayout.setHorizontalSpacing(50)
        
        row = 0
        unitCombobox = QComboBox()
        unitFormWidget = widgets.formWidget(
            unitCombobox, labelTextLeft='Physical unit'
        )
        unitCombobox.addItems(
            ['nm', 'μm', 'mm', 'cm']
        )
        if properties.get('unit') is None:
            unitCombobox.setCurrentIndex(1)
        else:
            unitCombobox.setCurrentText(properties.get('unit'))
        formLayout.addFormWidget(
            unitFormWidget, row=row, 
            leftLabelAlignment=Qt.AlignLeft
        )       
        self.unitCombobox = unitCombobox
        
        row += 1
        lengthDoubleSpinbox = widgets.DoubleSpinBox()
        lengthDoubleSpinbox.setMaximum(maxLength)
        lengthDoubleSpinbox.setMinimum(PhysicalSizeX)
        lengthDoubleSpinbox.setDecimals(1)
        if properties.get('length_unit') is not None:
            lengthDoubleSpinbox.setValue(properties.get('length_unit'))
        else:
            deafultLength = np.ceil(PhysicalSizeX*15)
            lengthDoubleSpinbox.setValue(round(deafultLength))
        lengthFormWidget = widgets.formWidget(
            lengthDoubleSpinbox, labelTextLeft='Length (μm)'
        )
        self.lengthFormWidget = lengthFormWidget
        self.lengthDoubleSpinbox = lengthDoubleSpinbox
        formLayout.addFormWidget(
            lengthFormWidget, row=row, 
            leftLabelAlignment=Qt.AlignLeft
        )       
        
        row += 1
        thicknessSpinbox = widgets.DoubleSpinBox()
        thicknessSpinbox.setMaximum(maxThickness)
        thicknessSpinbox.setMinimum(1)
        if properties.get('thickness') is not None:
            thicknessSpinbox.setValue(properties.get('thickness'))
        else:
            thicknessSpinbox.setValue(round(4, 1))
        thicknessSpinbox.setDecimals(1)
        thicknessFormWidget = widgets.formWidget(
            thicknessSpinbox, labelTextLeft='Thickness (pixel)'
        )
        formLayout.addFormWidget(
            thicknessFormWidget, row=row, 
            leftLabelAlignment=Qt.AlignLeft
        )       
        self.thicknessSpinbox = thicknessSpinbox
        
        row += 1
        locCombobox = QComboBox()
        locFormWidget = widgets.formWidget(
            locCombobox, labelTextLeft='Location'
        )
        locCombobox.addItems(
            ['Bottom-right', 'Bottom-left', 'Top-left', 'Top-right', 'Custom']
        )
        loc = properties.get('loc')
        if isinstance(loc, str):
            locCombobox.setCurrentText(loc.capitalize())
        formLayout.addFormWidget(
            locFormWidget, row=row, 
            leftLabelAlignment=Qt.AlignLeft
        )       
        self.locCombobox = locCombobox
        
        row += 1
        self.colorButton = widgets.myColorButton(color=(255, 255, 255))
        if properties.get('color') is not None:
            self.colorButton.setColor(properties.get('color'))
        colorFormWidget = widgets.formWidget(
            self.colorButton, labelTextLeft='Color',
            widgetAlignment=Qt.AlignCenter, stretchWidget=False
        )
        formLayout.addFormWidget(
            colorFormWidget, row=row, 
            leftLabelAlignment=Qt.AlignLeft
        )  
        
        row += 1
        displayTextToggle = widgets.Toggle()
        if properties.get('is_text_visible') is not None:
            displayTextToggle.setChecked(properties.get('is_text_visible'))
        else:
            displayTextToggle.setChecked(True)
        displayTextFormWidget = widgets.formWidget(
            displayTextToggle, labelTextLeft='Display text',
            widgetAlignment=Qt.AlignCenter, stretchWidget=False
        )
        formLayout.addFormWidget(
            displayTextFormWidget, row=row, 
            leftLabelAlignment=Qt.AlignLeft
        )       
        self.displayTextToggle = displayTextToggle
        
        row += 1
        fontSizeSpinbox = widgets.SpinBox()
        if properties.get('font_size') is not None:
            fontSizeSpinbox.setValue(int(properties.get('font_size')))
        else:
            fontSizeSpinbox.setValue(12)
        fontSizeFormWidget = widgets.formWidget(
            fontSizeSpinbox, labelTextLeft='Font size (px)'
        )
        self.fontSizeSpinbox = fontSizeSpinbox
        formLayout.addFormWidget(
            fontSizeFormWidget, row=row, 
            leftLabelAlignment=Qt.AlignLeft
        ) 
        
        row += 1
        decimalsSpinbox = widgets.SpinBox()
        decimalsSpinbox.setMaximum(6)
        decimalsSpinbox.setMinimum(0)
        if properties.get('num_decimals') is not None:
            decimalsSpinbox.setValue(properties.get('num_decimals'))
        else:
            decimalsSpinbox.setValue(0)
        decimalsFormWidget = widgets.formWidget(
            decimalsSpinbox, labelTextLeft='Number of decimals'
        )
        formLayout.addFormWidget(
            decimalsFormWidget, row=row, 
            leftLabelAlignment=Qt.AlignLeft
        )       
        self.decimalsSpinbox = decimalsSpinbox
        
        row += 1
        moveWithZoomToggle = widgets.Toggle()
        moveWithZoomWidget = widgets.formWidget(
            moveWithZoomToggle, labelTextLeft='Move scale bar with zoom',
            widgetAlignment=Qt.AlignCenter, stretchWidget=False
        )
        formLayout.addFormWidget(
            moveWithZoomWidget, row=row, 
            leftLabelAlignment=Qt.AlignLeft
        )
        self.moveWithZoomToggle = moveWithZoomToggle
        
        mainLayout.addLayout(formLayout)
        
        buttonsLayout = widgets.CancelOkButtonsLayout()
        buttonsLayout.okButton.clicked.connect(self.ok_cb)
        buttonsLayout.cancelButton.clicked.connect(self.close)
        
        mainLayout.addSpacing(20)
        mainLayout.addLayout(buttonsLayout)
        mainLayout.addStretch()
        
        self.setLayout(mainLayout)
        self.setFont(fonts.font)
        
        self.unitCombobox.currentTextChanged.connect(self.updateLengthUnit)
        self.colorButton.clicked.disconnect()
        self.colorButton.clicked.connect(self.selectColor)
        
        self.colorButton.sigColorChanging.connect(self.onValueChanged)
        self.lengthDoubleSpinbox.valueChanged.connect(self.onValueChanged)
        self.thicknessSpinbox.valueChanged.connect(self.onValueChanged)
        self.locCombobox.currentTextChanged.connect(self.onValueChanged)
        self.displayTextToggle.toggled.connect(self.onValueChanged)
        self.fontSizeSpinbox.valueChanged.connect(self.onValueChanged)
        self.decimalsSpinbox.valueChanged.connect(self.onValueChanged)
        self.moveWithZoomToggle.toggled.connect(self.onValueChanged)
    
    def onValueChanged(self, *args, **kwargs):
        self.sigValueChanged.emit(self.kwargs())
    
    def selectColor(self):
        color = self.colorButton.color()
        self.colorButton.origColor = color
        self.colorButton.colorDialog.setCurrentColor(color)
        _window_stacking.set_window_flags_on_top(
            self.colorButton.colorDialog, Qt.Window, parent=self
        )
        self.colorButton.colorDialog.open()
        w = self.width()
        left = self.pos().x()
        colorDialogTop = self.colorButton.colorDialog.pos().y()
        self.colorButton.colorDialog.move(w+left+10, colorDialogTop)
    
    def updateLengthUnit(self, unit):
        newText = re.sub(
            r'\(.*\)', f'({unit})', 
            self.lengthFormWidget.labelLeft.text()
        )
        self.lengthFormWidget.labelLeft.setText(newText)
        self.onValueChanged(self)
    
    def kwargs(self):
        unit = self.unitCombobox.currentText()
        length_unit = self.lengthDoubleSpinbox.value()
        length_um = _core.convert_length(length_unit, unit, 'μm')
        length_pixel = length_um/self.PhysicalSizeX
        kwargs = {
            'thickness': self.thicknessSpinbox.value(),
            'length_pixel': length_pixel,
            'length_unit': length_unit,
            'is_text_visible': self.displayTextToggle.isChecked(),
            'color': self.colorButton.color(),
            'loc': self.locCombobox.currentText().lower(),
            'font_size': self.fontSizeSpinbox.value(),
            'unit': unit,
            'num_decimals': self.decimalsSpinbox.value(),
            'move_with_zoom': self.moveWithZoomToggle.isChecked()
        }
        return kwargs
    
    def ok_cb(self):
        self.cancel = False
        self.close()

class SetColumnNamesDialog(QBaseDialog):
    def __init__(
            self, columnNames, categories, 
            optionalCategories=None, parent=None
        ):
        super().__init__(parent)
        
        if not optionalCategories:
            optionalCategories = None
        
        self.cancel = True
        
        mainLayout = QVBoxLayout()
        
        mainLayout.addWidget(QLabel(html_utils.paragraph(
            'Assign a column to the following categories:<br>'
        )))
        
        self.categoriesWidgets = {}
        formLayout = QFormLayout()
        for row, category in enumerate(categories):
            combobox = widgets.ComboBox()
            combobox.addItems(columnNames)
            if optionalCategories is not None:
                text = f'* {category}'
            else:
                text = category
            formLayout.addRow(text, combobox)
            self.categoriesWidgets[category] = combobox
        
        if optionalCategories is not None:
            optionalItems = ['None', *columnNames]
            for row, category in enumerate(optionalCategories):
                combobox = widgets.ComboBox()
                combobox.addItems(optionalItems)
                formLayout.addRow(category, combobox)
                self.categoriesWidgets[category] = combobox
        
        mainLayout.addLayout(formLayout)
        if optionalCategories is not None:
            mainLayout.addSpacing(10)
            mainLayout.addWidget(QLabel(html_utils.paragraph(
                '* mandatory', font_size='11px'
            )))
        
        buttonsLayout = widgets.CancelOkButtonsLayout()

        buttonsLayout.okButton.clicked.connect(self.ok_cb)
        buttonsLayout.cancelButton.clicked.connect(self.close)
        
        
        mainLayout.addSpacing(20)
        mainLayout.addLayout(buttonsLayout)
        
        self.setLayout(mainLayout)

        self.setFont(fonts.font)
    
    def _warnNonUniqueCategories(self, category_1, category_2):
        txt = html_utils.paragraph(f"""
            The following categories have the same column assigned to it.<br><br>
            Columns assigned to categories <b>must be unique</b>.<br><br>
            Categories with the same column:
            {html_utils.to_list((category_1, category_2))}
        """)
        msg = widgets.myMessageBox(wrapText=False)
        msg.warning(self, 'Non-unique columns', txt)
    
    def _checkUniqueNames(self):
        self.textToCategoryMapper = {}
        for category, combobox in self.categoriesWidgets.items():
            if combobox.text() == 'None':
                continue
            
            if combobox.text() not in self.textToCategoryMapper:
                self.textToCategoryMapper[combobox.text()] = category
                continue
            
            sameCategory = self.textToCategoryMapper[combobox.text()]
            self._warnNonUniqueCategories(category, sameCategory)
            return False
        
        return True
    
    def ok_cb(self):
        proceed = self._checkUniqueNames()
        if not proceed:
            return
        
        self.selectedColumns = {
            category:combobox.text() 
            for category, combobox in self.categoriesWidgets.items() 
        }
        self.cancel = False
        self.close()

class CombineFeaturesCalculator(QBaseDialog):
    sigOk = Signal(object)
    
    def __init__(
            self, features_groups: dict, 
            group_name_to_col_mapper: dict=None,
            title='Combine features calculator',
            parent=None
        ):
        super().__init__(parent)
        
        self.cancel = True
        
        self.setWindowTitle(title)
        self.initAttributes()
        
        mainLayout = QVBoxLayout()
        equationLayout = QHBoxLayout()
        
        metricsTreeWidget = QTreeWidget()
        metricsTreeWidget.setHeaderHidden(True)
        metricsTreeWidget.setFont(fonts.font)
        self.metricsTreeWidget = metricsTreeWidget
        
        for groupName, features in features_groups.items():
            topLevelTreeWidgetItem = QTreeWidgetItem(metricsTreeWidget)
            topLevelTreeWidgetItem.setText(0, groupName)
            metricsTreeWidget.addTopLevelItem(topLevelTreeWidgetItem)
            self.addTreeItems(
                topLevelTreeWidgetItem, features, isCol=True, 
                name_to_col_mapper=group_name_to_col_mapper.get(groupName)
            )
            
        operatorsLayout = self.createOperatorsLayout()
        newFeatureNameLayout = self.createNewFeatureNameLayout()
        equationDisplayLayout = self.createEquationDisplayLayout()
        
        equationLayout.addLayout(newFeatureNameLayout)
        equationLayout.addWidget(QLabel(' = '))
        equationLayout.addLayout(equationDisplayLayout)
        equationLayout.setStretch(0,1)
        equationLayout.setStretch(1,0)
        equationLayout.setStretch(2,2)
        
        testOutputLayout = self.createTestOutputLayout()
        buttonsLayout = self.createButtonsOutputLayout()
        
        instructions = html_utils.paragraph("""
            <b>Double-click</b> on any of the <b>available measurements</b>
            to add it to the equation.<br><br>
            Before clicking the `Ok` button, check that the equation returns 
            the expected result by clicking the `Test output` button. 
        """)
        
        mainLayout.addWidget(QLabel(instructions))
        mainLayout.addWidget(QLabel('Available measurements:'))
        mainLayout.addWidget(metricsTreeWidget)
        mainLayout.addLayout(operatorsLayout)
        mainLayout.addLayout(equationLayout)
        mainLayout.addSpacing(20)
        mainLayout.addLayout(buttonsLayout)
        mainLayout.addLayout(testOutputLayout)

        
        metricsTreeWidget.itemDoubleClicked.connect(self.addFeatureName)
        self.setLayout(mainLayout)
        self.setFont(fonts.font)

        self.setStyleSheet(TREEWIDGET_STYLESHEET)
    
    def setExpandedAll(self, expanded):
        if expanded:
            self.expandAll()
        else:
            for i in range(self.metricsTreeWidget.topLevelItemCount()):
                topLevelItem = self.metricsTreeWidget.topLevelItem(i)
                topLevelItem.setExpanded(False)
    
    def expandAll(self):
        for i in range(self.metricsTreeWidget.topLevelItemCount()):
            topLevelItem = self.metricsTreeWidget.topLevelItem(i)
            topLevelItem.setExpanded(True)
    
    def addTreeItems(
            self, parentItem, itemsText, isCol=False, name_to_col_mapper=None
        ):
        for text in itemsText:
            _item = QTreeWidgetItem(parentItem)
            _item.setText(0, text)
            parentItem.addChild(_item)
            if isCol:
                _item.isCol = True
            _item.variable_name = text
            if name_to_col_mapper is None:
                continue
            
            col_name = name_to_col_mapper.get(text, None)
            if col_name is None:
                continue
            
            _item.variable_name = col_name
            
    
    def addFeatureName(self, item, column):
        if not hasattr(item, 'isCol'):
            return

        colName = item.variable_name
        text = f'{self.equationDisplay.toPlainText()}{colName}'
        self.equationDisplay.setPlainText(text)
        self.clearLenghts.append(len(colName))
        self.equationColNames.append(colName)
    
    def clearEquation(self):
        self.isOperatorMode = False
        self.equationDisplay.setPlainText('')
        self.initAttributes()
    
    def createButtonsOutputLayout(self):
        buttonsLayout = QHBoxLayout()

        cancelButton = widgets.cancelPushButton('Cancel')
        helpButton = widgets.infoPushButton('  Help...')
        testButton = widgets.calcPushButton('Test output')
        okButton = widgets.okPushButton(' Ok ')
        okButton.setDisabled(True)
        self.okButton = okButton
        okButton.setToolTip('Click "Test output" to check the equation and enable this button')

        buttonsLayout.addStretch(1)
        buttonsLayout.addWidget(cancelButton)
        buttonsLayout.addSpacing(20)
        buttonsLayout.addWidget(helpButton)
        buttonsLayout.addWidget(testButton)
        buttonsLayout.addWidget(okButton)
        
        helpButton.clicked.connect(self.showHelp)
        okButton.clicked.connect(self.ok_cb)
        cancelButton.clicked.connect(self.close)
        testButton.clicked.connect(self.test_cb)
        
        return buttonsLayout

    def ok_cb(self):
        if not self.newFeatureNameLineEdit.text():
            self.warnEmptyEquationName()
            return
        
        self.equation = self.equationDisplay.toPlainText()
        self.newFeatureName = self.newFeatureNameLineEdit.text()
        self.cancel = False
        self.close()
        self.sigOk.emit(self)
    
    def test_cb(self):
        # Evaluate equation with random inputs
        equation = self.equationDisplay.toPlainText()
        random_data = np.random.rand(1, len(self.equationColNames))*5
        df = pd.DataFrame(
            data=random_data,
            columns=self.equationColNames
        ).round(5)
        newColName = self.newFeatureNameLineEdit.text()
        try:
            df[newColName] = df.eval(equation)
        except Exception as e:
            traceback.print_exc()
            self.testOutputDisplay.setHtml(html_utils.paragraph(e))
            self.testOutputDisplay.setStyleSheet("border: 2px solid red")
            return

        self.testOutputDisplay.setStyleSheet("border: 2px solid green")
        self.okButton.setDisabled(False)

        result = df.round(5).iloc[0][newColName]

        # Substitute numbers into equation
        inputs = df.iloc[0]
        equation_numbers = equation
        for c, col in enumerate(self.equationColNames):
            equation_numbers = equation_numbers.replace(col, str(inputs[c]))

        # Format output into html text
        cols = self.equationColNames
        inputs_txt = [f'{col} = {input}' for col, input in zip(cols, inputs)]
        list_html = html_utils.to_list(inputs_txt)
        text = html_utils.paragraph(f"""
            By substituting the following random inputs:
            {list_html}
            we get the equation:<br><br>
            &nbsp;&nbsp;<code>{newColName} = {equation_numbers}</code><br><br>
            that <b>equals to</b>:<br><br>
            &nbsp;&nbsp;<code>{newColName} = {result}</code>
        """)
        self.testOutputDisplay.setHtml(text)
    
    def warnEmptyEquationName(self):
        msg = widgets.myMessageBox()
        txt = html_utils.paragraph("""
            "New measurement name" field <b>cannot be empty</b>!
        """)
        msg.critical(
            self, 'Empty new measurement name', txt
        )
    
    def showHelp(self):
        pass
    
    def createTestOutputLayout(self):
        testOutputLayout = QVBoxLayout()
        testOutputLayout.addWidget(QLabel('Result of test with random inputs:'))
        testOutputDisplay = QTextEdit()
        testOutputDisplay.setReadOnly(True)
        self.testOutputDisplay = testOutputDisplay
        testOutputLayout.addWidget(testOutputDisplay)
        testOutputLayout.setStretch(0,0)
        testOutputLayout.setStretch(1,1)
        
        return testOutputLayout
    
    def createEquationDisplayLayout(self):
        equationDisplayLayout = QVBoxLayout()
        equationDisplayLayout.addWidget(QLabel('Equation:'))
        equationDisplay = QPlainTextEdit()
        # equationDisplay.setReadOnly(True)
        self.equationDisplay = equationDisplay
        equationDisplayLayout.addWidget(equationDisplay)
        equationDisplayLayout.setStretch(0,0)
        equationDisplayLayout.setStretch(1,1)
        return equationDisplayLayout
    
    def createNewFeatureNameLayout(self):
        newFeatureNameLayout = QVBoxLayout()
        newFeatureNameLineEdit = widgets.alphaNumericLineEdit()
        newFeatureNameLineEdit.setAlignment(Qt.AlignCenter)
        self.newFeatureNameLineEdit = newFeatureNameLineEdit
        newFeatureNameLayout.addStretch(1)
        newFeatureNameLayout.addWidget(QLabel('New measurement name:'))
        newFeatureNameLayout.addWidget(newFeatureNameLineEdit)
        newFeatureNameLayout.addStretch(1)
        return newFeatureNameLayout
    
    def createOperatorsLayout(self):
        operatorsLayout = QHBoxLayout()
        operatorsLayout.addStretch(1)

        iconSize = 24

        self.operatorButtons = []
        self.operators = [
            ('add', '+'),
            ('subtract', '-'),
            ('multiply', '*'),
            ('divide', '/'),
            ('open_bracket', '('),
            ('close_bracket', ')'),
            ('square', '**2'),
            ('pow', '**'),
            ('ln', 'log('),
            ('log10', 'log10('),
        ]
        operatorFont = QFont()
        operatorFont.setPixelSize(16)
        for name, text in self.operators:
            button = QPushButton()
            button.setIcon(QIcon(f':{name}.svg'))
            button.setIconSize(QSize(iconSize,iconSize))
            button.text = text
            operatorsLayout.addWidget(button)
            self.operatorButtons.append(button)
            button.clicked.connect(self.addOperator)
            # button.setFont(operatorFont)

        clearButton = QPushButton()
        clearButton.setIcon(QIcon(':clear.svg'))
        clearButton.setIconSize(QSize(iconSize,iconSize))
        clearButton.setFont(operatorFont)

        clearEntryButton = QPushButton()
        clearEntryButton.setIcon(QIcon(':backspace.svg'))
        clearEntryButton.setFont(operatorFont)
        clearEntryButton.setIconSize(QSize(iconSize,iconSize))

        operatorsLayout.addWidget(clearButton)
        operatorsLayout.addWidget(clearEntryButton)
        operatorsLayout.addStretch(1)
        
        clearButton.clicked.connect(self.clearEquation)
        clearEntryButton.clicked.connect(self.clearEntryEquation)
        
        return operatorsLayout

    def addOperator(self):
        button = self.sender()
        text = f'{self.equationDisplay.toPlainText()}{button.text}'
        self.equationDisplay.setPlainText(text)
        self.clearLenghts.append(len(button.text))

    def clearEquation(self):
        self.isOperatorMode = False
        self.equationDisplay.setPlainText('')
        self.initAttributes()
    
    def initAttributes(self):
        self.clearLenghts = []
        self.equationColNames = []
        self.channelLessColnames = []
    
    def clearEntryEquation(self):
        if not self.clearLenghts:
            return

        text = self.equationDisplay.toPlainText()
        newText = text[:-self.clearLenghts[-1]]
        clearedText = text[-self.clearLenghts[-1]:]
        self.clearLenghts.pop(-1)
        self.equationDisplay.setPlainText(newText)
        if clearedText in self.equationColNames:
            self.equationColNames.remove(clearedText)
        if clearedText in self.channelLessColnames:
            self.channelLessColnames.remove(clearedText)

class QInput(QBaseDialog):
    def __init__(self, parent=None, title='Input'):
        self.cancel = True
        self.allowEmpty = True

        super().__init__(parent)

        self.setWindowTitle(title)

        self.mainLayout = QVBoxLayout()

        self.infoLabel = QLabel()
        self.mainLayout.addWidget(self.infoLabel)

        promptLayout = QHBoxLayout()
        self.promptLabel = QLabel()
        promptLayout.addWidget(self.promptLabel)
        self.lineEdit = QLineEdit()
        promptLayout.addWidget(self.lineEdit)

        buttonsLayout = widgets.CancelOkButtonsLayout()

        buttonsLayout.okButton.clicked.connect(self.ok_cb)
        buttonsLayout.cancelButton.clicked.connect(self.close)

        self.mainLayout.addLayout(promptLayout)
        self.mainLayout.addSpacing(20)
        self.mainLayout.addLayout(buttonsLayout)

        self.buttonsLayout = buttonsLayout

        self.setFont(fonts.font)
        self.setLayout(self.mainLayout)
    
    def askText(self, prompt, infoText='', allowEmpty=False):
        self.allowEmpty = allowEmpty
        if infoText:
            infoText = f'{infoText}<br>'
            self.infoLabel.setText(html_utils.paragraph(infoText))
        self.promptLabel.setText(prompt)
        self.exec_(resizeWidthFactor=1.5)

    def ok_cb(self):
        self.answer = self.lineEdit.text()
        if not self.allowEmpty and not self.answer:
            msg = widgets.myMessageBox(showCentered=False)
            msg.critical(self, 'Empty', 'Entry cannot be empty.')
            return
        self.cancel = False
        self.close()

class InstallPyTorchDialog(QBaseDialog):
    def __init__(
            self, parent=None, caller_name='Cell-ACDC',
            target_python=None, platform=None, found_cuda_version=None,
            possible_links=None, torch_version=None,
        ):
        """Dialog to choose how to install PyTorch.

        Parameters
        ----------
        possible_links : tuple, optional
            Precomputed result of `_torch_utils.get_torch_options`, i.e.
            (options, preferred_index). If None, it is fetched here
            (needs network access).
        torch_version : str, optional
            PyTorch release or PEP 440 constraint (e.g. '<2') required by the
            model. Pip resolves a compatible torchvision release.
        """
        super().__init__(parent=parent)

        self.cancel = True
        self.platform = None
        self.indexUrl = None
        self._targetPython = target_python
        self._torchVersion = torch_version

        mainLayout = QVBoxLayout()

        innerLayout = QGridLayout()

        iconLabel = QLabel(self)
        standardIcon = getattr(QStyle, 'SP_MessageBoxInformation')
        icon = self.style().standardIcon(standardIcon)
        pixmap = icon.pixmap(60, 60)
        iconLabel.setPixmap(pixmap)
        innerLayout.addWidget(iconLabel, 0, 0, alignment=Qt.AlignTop)

        if found_cuda_version is None:
            found_cuda_version = _torch_utils.get_driver_cuda_version()

        if possible_links is None:
            options_kwargs = {'driver_cuda_version': found_cuda_version}
            if target_python is not None:
                options_kwargs['exec_path'] = target_python
            if torch_version:
                options_kwargs['torch_version'] = torch_version
            possible_links = _torch_utils.get_torch_options_safe(**options_kwargs)
        self._options, self._preferred = possible_links
        self._detectedOnMac = sys.platform == 'darwin'

        href = html_utils.href_tag('How to install PyTorch', urls.install_pytorch)
        important = html_utils.to_admonition("""
            Should you choose to install PyTorch yourself, <b>make sure to 
            activate<br>
            the correct <code>acdc</code> environment first</b>.
        """, admonition_type='important')

        infoText = html_utils.paragraph(f"""
            {caller_name} needs to <b>install the package</b> <code>PyTorch</code>.<br><br>
            Select your preferences and click ok to install it now.<br>
            You can check the currently running `CUDA UMD Version` by running:""")
        if found_cuda_version is not False and found_cuda_version is not None:
            infoText += html_utils.paragraph(
                f'Current CUDA UMD Version: {found_cuda_version[0]}.{found_cuda_version[1]}'
            )

        self.commandWidgetSMI = widgets.CopiableCommandWidget(
            command='nvidia-smi'
        )
        infoText2 = html_utils.paragraph(f"""
            You will have to <b>confirm the installation in the terminal</b>.<br><br>
            Alternatively, you can close {caller_name} and run the command 
            yourself.<br><br>
            For more details see this guide: {href}<br>
            {important}
        """)
        innerLayout.addWidget(QLabel(infoText), 0, 1)
        innerLayout.addWidget(self.commandWidgetSMI, 1, 1)
        innerLayout.addWidget(QLabel(infoText2), 2, 1)
        innerLayout.addItem(QSpacerItem(10, 10), 3, 1)

        preferencesLayout = QGridLayout()

        row = 0
        if torch_version:
            preferencesLayout.addWidget(QLabel('PyTorch version'), row, 0)
            preferencesLayout.addWidget(QLabel(torch_version), row, 1)
            row += 1
        self.osCombobox = QComboBox()
        self.osCombobox.addItems(['Linux', 'Mac', 'Windows'])
        osLabel = QLabel('Your OS')
        preferencesLayout.addWidget(osLabel, row, 0)
        preferencesLayout.addWidget(self.osCombobox, row, 1)

        if not platform:
            if is_mac:
                self.osCombobox.setCurrentText('Mac')
            elif is_win:
                self.osCombobox.setCurrentText('Windows')
        else:
            if platform.startswith('linux'):
                platform = 'linux'
            if platform.startswith('darwin'):
                platform = 'mac'
            if platform.startswith("win"):
                platform = 'win'
            if platform == 'mac':
                self.osCombobox.setCurrentText('Mac')
            elif platform == 'win':
                self.osCombobox.setCurrentText('Windows')
            elif platform == 'linux':
                self.osCombobox.setCurrentText('Linux')

        row += 1
        self.pkgManagerCombobox = QComboBox()
        self.pkgManagerCombobox.addItems(['Pip'])
        if not is_conda_env():
            self.pkgManagerCombobox.setCurrentText('Pip')
            self.pkgManagerCombobox.setDisabled(True)

        pkgManagerLabel = QLabel('Package manager')
        preferencesLayout.addWidget(pkgManagerLabel, row, 0)
        preferencesLayout.addWidget(self.pkgManagerCombobox, row, 1)

        row += 1
        # Items are filled in populatePlatforms() below
        self.cmptPlatformCombobox = QComboBox()
        preferencesLayout.addWidget(QLabel('Compute Platform'), row, 0)
        preferencesLayout.addWidget(self.cmptPlatformCombobox, row, 1)

        row += 1
        _, pip_prefix = myutils.get_pip_conda_prefix(exec_path=target_python)
        self.commandWidget = widgets.CopiableCommandWidget(
            command=f'{pip_prefix} torch'
        )
        preferencesLayout.addWidget(QLabel('Run this command: '), row, 0)
        preferencesLayout.addWidget(self.commandWidget, row, 1, 1, 2)
        preferencesLayout.setColumnStretch(0, 0)
        preferencesLayout.setColumnStretch(1, 0)
        preferencesLayout.setColumnStretch(2, 1)

        innerLayout.addLayout(preferencesLayout, 4, 1)

        buttonsLayout = widgets.CancelOkButtonsLayout()

        buttonsLayout.okButton.clicked.connect(self.ok_cb)
        buttonsLayout.cancelButton.clicked.connect(self.close)

        mainLayout.addLayout(innerLayout)
        mainLayout.addSpacing(20)
        mainLayout.addLayout(buttonsLayout)

        self.setLayout(mainLayout)

        # Changing the OS changes the available platforms -> repopulate
        self.osCombobox.currentTextChanged.connect(self.populatePlatforms)
        self.pkgManagerCombobox.currentTextChanged.connect(self.updateCommand)
        self.cmptPlatformCombobox.currentTextChanged.connect(self.updateCommand)

        self.populatePlatforms()

    def _platformOptions(self, osText):
        """(options, preferred_index) for the selected OS."""
        if osText == 'Mac':
            return [('Default (CPU / Apple GPU)', None)], 0
        if self._detectedOnMac:
            # Options were detected on a Mac, so there is no CUDA info
            return [('CPU', f'{_torch_utils.BASE_PYTORCH_LINK}cpu')], 0
        return self._options, self._preferred

    def populatePlatforms(self, *args, **kwargs):
        options, preferred = self._platformOptions(
            self.osCombobox.currentText()
        )
        self._urls = dict(options)

        self.cmptPlatformCombobox.blockSignals(True)
        self.cmptPlatformCombobox.clear()
        self.cmptPlatformCombobox.addItems([label for label, _ in options])
        self.cmptPlatformCombobox.setCurrentIndex(preferred)
        self.cmptPlatformCombobox.blockSignals(False)

        self.updateCommand()

    def updateCommand(self, *args, **kwargs):
        indexUrl = self._urls.get(self.cmptPlatformCombobox.currentText())
        _, pip_prefix = myutils.get_pip_conda_prefix(
            exec_path=self._targetPython
            )
        torch_spec = torch_requirement(self._torchVersion, quoted=True)
        command = f'{pip_prefix} {torch_spec} torchvision'
        if indexUrl is not None:    # None -> default PyPI install (macOS)
            command += f' --index-url {indexUrl}'
        self.commandWidget.setCommand(command)

    def ok_cb(self):
        label = self.cmptPlatformCombobox.currentText()
        self.platform = label
        self.indexUrl = self._urls.get(label)
        self.command = self.commandWidget.command()
        self.cancel = False
        self.close()

class ExportToVideoParametersDialog(QBaseDialog):
    sigOk = Signal(dict)
    sigAddScaleBar = Signal(bool)
    sigAddTimestamp = Signal(bool)
    sigRescaleIntensLut = Signal(str, str)
    sigChangeStartTime = Signal(str)
    
    def __init__(
            self, channels, parent=None, startFolderpath='', startFilename='', 
            startFrameNum=1, SizeT=1, SizeZ=1, isTimelapseVideo=True, 
            isScaleBarPresent=False, isTimestampPresent=False, 
            rescaleIntensChannelHowMapper=None, 
            startTime=None
        ):
        self.cancel = True
        
        if rescaleIntensChannelHowMapper is None:
            rescaleIntensChannelHowMapper = {}
        
        super().__init__(parent=parent)
        
        self.setWindowTitle('Preferences for output video')
        
        mainLayout = QVBoxLayout()
        
        gridLayout = QGridLayout()
        
        navVar = 'frame number' if isTimelapseVideo else 'z-slice'
        maxNavVar = SizeT if isTimelapseVideo else SizeZ
        
        self.isTimelapseVideo = isTimelapseVideo
        
        row = 0
        gridLayout.addWidget(QLabel(f'Start {navVar}:'), row, 0)
        self.startNavVarNumberEntry = widgets.SpinBox()
        self.startNavVarNumberEntry.setMinimum(1)
        self.startNavVarNumberEntry.setMaximum(maxNavVar-1)
        self.startNavVarNumberEntry.setValue(startFrameNum)
        gridLayout.addWidget(self.startNavVarNumberEntry, row, 1)
        
        row += 1
        gridLayout.addWidget(QLabel(f'Stop {navVar}:'), row, 0)
        self.stopNavVarNumberEntry = widgets.SpinBox()
        self.stopNavVarNumberEntry.setMinimum(2)
        self.stopNavVarNumberEntry.setMaximum(maxNavVar)
        self.stopNavVarNumberEntry.setValue(maxNavVar)
        gridLayout.addWidget(self.stopNavVarNumberEntry, row, 1)
        
        row += 1
        gridLayout.addWidget(QLabel('File format:'), row, 0)
        self.fileFormatCombobox = QComboBox()
        self.fileFormatCombobox.addItems(['MP4', 'AVI'])
        gridLayout.addWidget(self.fileFormatCombobox, row, 1)
        
        row += 1
        gridLayout.addWidget(QLabel('Frame rate (FPS):'), row, 0)
        self.fpsWidget = widgets.FloatLineEdit(allowNegative=False)
        self.fpsWidget.setValue(10.0)
        gridLayout.addWidget(self.fpsWidget, row, 1)
        
        row += 1
        self.dpiWidget = widgets.IntLineEdit(allowNegative=False)
        self.dpiWidget.setValue(300)
        self.dpiWidget.label = QLabel('DPI')
        gridLayout.addWidget(self.dpiWidget.label, row, 0)
        gridLayout.addWidget(self.dpiWidget, row, 1)
        
        row += 1
        gridLayout.addWidget(QLabel('Folder path:'), row, 0)
        self.folderPathLineEdit = widgets.ElidingLineEdit(minWidth=240)
        self.folderPathLineEdit.setText(startFolderpath)
        gridLayout.addWidget(self.folderPathLineEdit, row, 1)
        self.browseButton = widgets.browseFileButton(
            start_dir=startFolderpath, openFolder=True
        )
        gridLayout.addWidget(self.browseButton, row, 2)
        
        row += 1
        gridLayout.addWidget(QLabel('Filename:'), row, 0)
        self.filenameLineEdit = widgets.alphaNumericLineEdit()
        self.filenameLineEdit.setAlignment(Qt.AlignCenter)
        self.filenameLineEdit.setText(startFilename)
        gridLayout.addWidget(self.filenameLineEdit, row, 1)
        self.fileFormatLabel = QLabel('.mp4')
        gridLayout.addWidget(self.fileFormatLabel, row, 2)
        
        row += 1
        gridLayout.addWidget(QLabel('Add Scale Bar:'), row, 0)
        self.addScaleBarToggle = widgets.Toggle()
        gridLayout.addWidget(
            self.addScaleBarToggle, row, 1, alignment=Qt.AlignCenter
        )
        self.addScaleBarToggle.setChecked(isScaleBarPresent)
        
        if isTimelapseVideo:
            row += 1
            gridLayout.addWidget(QLabel('Add timestamp:'), row, 0)
            self.addTimestampToggle = widgets.Toggle()
            gridLayout.addWidget(
                self.addTimestampToggle, row, 1, alignment=Qt.AlignCenter
            )
            self.addTimestampToggle.setChecked(isTimestampPresent)
        
        for channel in channels:
            row += 1
            labelText = f'Rescale intensities (LUT) <i>{channel}</i>:'
            gridLayout.addWidget(QLabel(labelText), row, 0)
            rescaleItems = ['Rescale each 2D image']
            if SizeZ > 1:
                rescaleItems.append('Rescale across z-stack')
            if isTimelapseVideo:
                rescaleItems.append('Rescale across time frames')
            rescaleItems.append('Choose custom levels...')
            rescaleItems.append('Do no rescale, display raw image')
            rescaleIntensCombobox = QComboBox()
            rescaleIntensCombobox.addItems(rescaleItems)
            rescaleIntensHow = rescaleIntensChannelHowMapper.get(channel)
            if rescaleIntensHow is not None:
                rescaleIntensCombobox.setCurrentText(rescaleIntensHow)
            gridLayout.addWidget(rescaleIntensCombobox, row, 1)
            rescaleIntensCombobox.textActivated.connect(
                partial(self.emitRescaleIntens, channel=channel)
            )
        
        row += 1
        gridLayout.addWidget(QLabel('Save a PNG for each frame:'), row, 0)
        self.saveFramesToggle = widgets.Toggle()
        gridLayout.addWidget(
            self.saveFramesToggle, row, 1, alignment=Qt.AlignCenter
        )
        
        if isTimelapseVideo:
            row += 1
            gridLayout.addWidget(QLabel('Video compression quality preset (crf)'), row, 0)
            self.crf_widget = widgets.IntLineEdit(allowNegative=False, initial=23, 
                                                minimum=0, maximum=51)
            gridLayout.addWidget(self.crf_widget, row, 1)
            info_txt = """
            The range of the Constant Rate Factor (CRF) scale is 0-51, where 0 is lossless, 23 is the default, and 51 is worst quality possible.
            <br><br> 
            A <b>lower value</b> generally leads to a <b>higher quality</b>, 
            and a subjectively sane range is 17-28.
            <br><br>
            Consider 17 or 18 to be 
            visually lossless or nearly so; it should look the same or nearly 
            the same as the input but it isn't technically lossless.
            <br><br>
            The range is exponential, so increasing the CRF value 
            +6 results in roughly half the bitrate / file size, while -6 leads 
            to roughly twice the bitrate.
            <br><br>
            Choose the highest CRF value that still provides an acceptable 
            quality. If the output looks good, but the video file size is too big for you, try a higher value. If it looks bad, choose a lower value.
            <br><br>
            For more information, see 
            <a href="https://trac.ffmpeg.org/wiki/Encode/H.264#crf">
            this page</a>.
            """
            infobutton = widgets.infoPushButton(
                info_text=info_txt, 
                info_title='Constant Rate Factor (CRF) information'
                )
            gridLayout.addWidget(infobutton, row, 2)
        else:
            self.crf_widget = None
        
        gridLayout.setColumnStretch(0, 0)
        gridLayout.setColumnStretch(1, 1)
        gridLayout.setColumnStretch(2, 0)
        
        self.fileFormatCombobox.currentTextChanged.connect(
            self.updateFileFormat
        )
        self.browseButton.sigPathSelected.connect(self.updateFolderPath)
        self.addScaleBarToggle.toggled.connect(self.addScaleBarToggled)
        if isTimelapseVideo:
            self.addTimestampToggle.toggled.connect(self.addTimestampToggled)
        
        buttonsLayout = widgets.CancelOkButtonsLayout()
        buttonsLayout.okButton.setText('Export')
        
        buttonsLayout.okButton.clicked.connect(self.ok_cb)
        buttonsLayout.cancelButton.clicked.connect(self.close)
        
        mainLayout.addLayout(gridLayout)
        mainLayout.addSpacing(20)
        mainLayout.addLayout(buttonsLayout)
        
        self.setLayout(mainLayout)
    
    def emitRescaleIntens(self, how, channel=''):
        self.sigRescaleIntensLut.emit(how, channel)
    
    def addScaleBarToggled(self, checked):
        self.sigAddScaleBar.emit(checked)
    
    def addTimestampToggled(self, checked):
        self.sigAddTimestamp.emit(checked)
    
    def updateFolderPath(self, folderPath):
        self.folderPathLineEdit.setText(folderPath)
        self.browseButton.setStartPath(folderPath)
    
    def updateFileFormat(self, fileFormat):
        self.fileFormatLabel.setText(f'.{fileFormat.lower()}')
    
    def validateFolderPath(self):
        folderPath = self.folderPathLineEdit.text()
        if os.path.exists(folderPath) and os.path.isdir(folderPath):
            return True
        
        text = html_utils.paragraph(
            'The selected folder path is not a valid folder or does not exist'
        )
        msg = widgets.myMessageBox(wrapText=False)
        msg.warning(self, 'Not a valid folder', text)
        return False
    
    def validateFilename(self):
        filename = self.filenameLineEdit.text()
        if filename:
            return True
        
        text = html_utils.paragraph(
            'The filename cannot be empty!'
        )
        msg = widgets.myMessageBox(wrapText=False)
        msg.warning(self, 'Not a valid folder', text)
        return False
    
    def validate(self):
        proceed = self.validateFolderPath()
        if not proceed:
            return False
        
        proceed = self.validateFilename()
        if not proceed:
            return False
        
        return True
    
    def preferences(self, makedirs=True):
        filename = f'{self.filenameLineEdit.text()}{self.fileFormatLabel.text()}'
        avi_filename = f'{self.filenameLineEdit.text()}.avi'
        avi_filepath = os.path.join(self.folderPathLineEdit.text(), avi_filename)
        png_foldername = (
            f'{self.filenameLineEdit.text()}_frames_PNG'
        )
        pngs_folderpath = os.path.join(
            self.folderPathLineEdit.text(), png_foldername
        )
        if makedirs:
            os.makedirs(pngs_folderpath, exist_ok=True)
        
        preferences = {
            'start_nav_var_num': self.startNavVarNumberEntry.value(),
            'stop_nav_var_num': self.stopNavVarNumberEntry.value(),
            'filepath': os.path.join(self.folderPathLineEdit.text(), filename), 
            'filename': self.filenameLineEdit.text(),
            'avi_filepath': avi_filepath,
            'pngs_folderpath': pngs_folderpath,
            'num_digits': len(str(self.stopNavVarNumberEntry.value())),
            'fps': self.fpsWidget.value(),
            'save_pngs':  self.saveFramesToggle.isChecked(),
            'is_timelapse': self.isTimelapseVideo,
            'dpi': self.dpiWidget.value(),
            'crf': self.crf_widget.value() if self.crf_widget is not None else None
        }
        return preferences
    
    def ok_cb(self):
        proceed = self.validate()
        if not proceed:
            return
        self.cancel = False
        self.sigOk.emit(self.preferences())
        self.selected_preferences = self.preferences()
        self.close()
    
class TimestampPropertiesDialog(QBaseDialog):
    sigValueChanged = Signal(object)
    
    def __init__(self, parent=None, **properties):
        super().__init__(parent=parent)
        
        self.cancel = True
        self.setWindowTitle('Timestamp preferences')
        
        mainLayout = QVBoxLayout()
        
        formLayout = widgets.FormLayout()
        formLayout.setVerticalSpacing(10)
        formLayout.setHorizontalSpacing(50)
        
        row = 0
        self.startTimeWidget = widgets.TimeWidget()
        if properties.get('start_timedelta') is not None:
            self.startTimeWidget.setValuesFromTimedelta(
                properties.get('start_timedelta')
            )
        startTimeFormWidget = widgets.formWidget(
            self.startTimeWidget, labelTextLeft='Start time',
        )
        formLayout.addFormWidget(
            startTimeFormWidget, row=row, 
            leftLabelAlignment=Qt.AlignLeft
        )
        
        row += 1
        self.colorButton = widgets.myColorButton(color=(255, 255, 255))
        if properties.get('color') is not None:
            self.colorButton.setColor(properties.get('color'))
        colorFormWidget = widgets.formWidget(
            self.colorButton, labelTextLeft='Color',
            widgetAlignment=Qt.AlignCenter, stretchWidget=False
        )
        formLayout.addFormWidget(
            colorFormWidget, row=row, 
            leftLabelAlignment=Qt.AlignLeft
        ) 
        
        row += 1
        fontSizeWidget = widgets.FontSizeWidget()
        if properties.get('font_size') is not None:
            fontSizeWidget.setValue(properties.get('font_size'))
        else:
            fontSizeWidget.setValue(12)
        fontSizeFormWidget = widgets.formWidget(
            fontSizeWidget, labelTextLeft='Font size (px)'
        )
        self.fontSizeWidget = fontSizeWidget
        formLayout.addFormWidget(
            fontSizeFormWidget, row=row, 
            leftLabelAlignment=Qt.AlignLeft
        )
        
        row += 1
        locCombobox = QComboBox()
        locFormWidget = widgets.formWidget(
            locCombobox, labelTextLeft='Location'
        )
        locCombobox.addItems(
            ['Top-left', 'Top-right', 'Bottom-left', 'Bottom-right', 'Custom']
        )
        loc = properties.get('loc')
        if isinstance(loc, str):
            locCombobox.setCurrentText(loc.capitalize())
        formLayout.addFormWidget(
            locFormWidget, row=row, 
            leftLabelAlignment=Qt.AlignLeft
        )       
        self.locCombobox = locCombobox
        
        row += 1
        moveWithZoomToggle = widgets.Toggle()
        moveWithZoomWidget = widgets.formWidget(
            moveWithZoomToggle, labelTextLeft='Move timestamp with zoom',
            widgetAlignment=Qt.AlignCenter, stretchWidget=False
        )
        formLayout.addFormWidget(
            moveWithZoomWidget, row=row, 
            leftLabelAlignment=Qt.AlignLeft
        )
        self.moveWithZoomToggle = moveWithZoomToggle
        
        mainLayout.addLayout(formLayout)
        
        buttonsLayout = widgets.CancelOkButtonsLayout()
        buttonsLayout.okButton.clicked.connect(self.ok_cb)
        buttonsLayout.cancelButton.clicked.connect(self.close)
        
        mainLayout.addSpacing(20)
        mainLayout.addLayout(buttonsLayout)
        mainLayout.addStretch()
        
        self.setLayout(mainLayout)
        self.setFont(fonts.font)
        
        self.colorButton.clicked.disconnect()
        self.colorButton.clicked.connect(self.selectColor)
        
        self.startTimeWidget.sigValueChanged.connect(self.onValueChanged)
        
        self.locCombobox.currentTextChanged.connect(self.onValueChanged)
        self.fontSizeWidget.sigTextChanged.connect(self.onValueChanged)
        self.moveWithZoomToggle.toggled.connect(self.onValueChanged)
    
    def onValueChanged(self, *args, **kwargs):
        self.sigValueChanged.emit(self.kwargs())
    
    def selectColor(self):
        color = self.colorButton.color()
        self.colorButton.origColor = color
        self.colorButton.colorDialog.setCurrentColor(color)
        _window_stacking.set_window_flags_on_top(
            self.colorButton.colorDialog, Qt.Window, parent=self
        )
        self.colorButton.colorDialog.open()
        w = self.width()
        left = self.pos().x()
        colorDialogTop = self.colorButton.colorDialog.pos().y()
        self.colorButton.colorDialog.move(w+left+10, colorDialogTop)
    
    def kwargs(self):
        kwargs = {
            'color': self.colorButton.color(),
            'start_timedelta': self.startTimeWidget.timedelta(),
            'loc': self.locCombobox.currentText().lower(),
            'font_size': self.fontSizeWidget.text(),
            'move_with_zoom': self.moveWithZoomToggle.isChecked()
        }
        return kwargs
    
    def ok_cb(self):
        self.cancel = False
        self.close()

class ExportToImageParametersDialog(QBaseDialog):
    sigOk = Signal(dict)
    sigAddScaleBar = Signal(bool)
    sigRangeChanged = Signal(object)
    
    def __init__(
            self, parent=None, startFolderpath='', startFilename='', 
            startViewRange=None, isScaleBarPresent=False
        ):
        self.cancel = True
        
        super().__init__(parent=parent)
        
        self.setWindowTitle('Preferences for output image')
        
        mainLayout = QVBoxLayout()
        
        gridLayout = QGridLayout()
        
        row = 0
        gridLayout.addWidget(QLabel('View range X axis:'), row, 0)
        self.xRangeSelector = widgets.RangeSelector(integers=True)
        if startViewRange is not None:
            xRange, yRange = startViewRange
            self.xRangeSelector.setRange(*xRange)
        gridLayout.addWidget(self.xRangeSelector, row, 1)
        
        row += 1
        gridLayout.addWidget(QLabel('View range Y axis:'), row, 0)
        self.yRangeSelector = widgets.RangeSelector(integers=True)
        if startViewRange is not None:
            xRange, yRange = startViewRange
            self.yRangeSelector.setRange(*yRange)
        gridLayout.addWidget(self.yRangeSelector, row, 1)
        
        row += 1
        gridLayout.addWidget(QLabel('Width and Height:'), row, 0)
        self.widthHeightSelector = widgets.RangeSelector(
            integers=True, ordered=False
        )
        if startViewRange is not None:
            xRange, yRange = startViewRange
            width = int(xRange[1] - xRange[0])
            height = int(yRange[1] - yRange[0])
            self.widthHeightSelector.setRange(width, height)
        gridLayout.addWidget(self.widthHeightSelector, row, 1)
        self.lockSizeButton = widgets.LockPushButton()
        self.lockSizeButton.setCheckable(True)
        self.lockSizeButton.setToolTip(
            'Lock width and height'
        )
        gridLayout.addWidget(self.lockSizeButton, row, 2)
        
        row += 1
        gridLayout.addWidget(QLabel('File format:'), row, 0)
        self.fileFormatCombobox = QComboBox()
        self.fileFormatCombobox.addItems(['SVG', 'PNG', 'TIFF', 'JPEG'])
        gridLayout.addWidget(self.fileFormatCombobox, row, 1)
        
        row += 1
        self.dpiWidget = widgets.IntLineEdit(allowNegative=False)
        self.dpiWidget.setValue(300)
        self.dpiWidget.label = QLabel('DPI')
        gridLayout.addWidget(self.dpiWidget.label, row, 0)
        gridLayout.addWidget(self.dpiWidget, row, 1)
        self.dpiWidget.hide()
        self.dpiWidget.label.hide()
        
        row += 1
        gridLayout.addWidget(QLabel('Folder path:'), row, 0)
        self.folderPathLineEdit = widgets.ElidingLineEdit(minWidth=240)
        self.folderPathLineEdit.setText(startFolderpath)
        gridLayout.addWidget(self.folderPathLineEdit, row, 1)
        self.browseButton = widgets.browseFileButton(
            start_dir=startFolderpath, openFolder=True
        )
        gridLayout.addWidget(self.browseButton, row, 2)
        
        row += 1
        gridLayout.addWidget(QLabel('Filename:'), row, 0)
        self.filenameLineEdit = widgets.alphaNumericLineEdit()
        self.filenameLineEdit.setAlignment(Qt.AlignCenter)
        self.filenameLineEdit.setText(startFilename)
        gridLayout.addWidget(self.filenameLineEdit, row, 1)
        self.fileFormatLabel = QLabel(
            f'.{self.fileFormatCombobox.currentText().lower()}'
        )
        gridLayout.addWidget(self.fileFormatLabel, row, 2)
        
        row += 1
        gridLayout.addWidget(QLabel('Add Scale Bar:'), row, 0)
        self.addScaleBarToggle = widgets.Toggle()
        gridLayout.addWidget(
            self.addScaleBarToggle, row, 1, alignment=Qt.AlignCenter
        )
        self.addScaleBarToggle.setChecked(isScaleBarPresent)
        
        self.fileFormatCombobox.currentTextChanged.connect(
            self.updateFileFormat
        )
        self.browseButton.sigPathSelected.connect(self.updateFolderPath)
        self.addScaleBarToggle.toggled.connect(self.addScaleBarToggled)
        self.xRangeSelector.sigLowValueChanged.connect(self.x0Changed)
        self.xRangeSelector.sigHighValueChanged.connect(self.x1Changed)
        self.yRangeSelector.sigLowValueChanged.connect(self.y0Changed)
        self.yRangeSelector.sigHighValueChanged.connect(self.y1Changed)
        self.widthHeightSelector.sigLowValueChanged.connect(self.widthChanged)
        self.widthHeightSelector.sigHighValueChanged.connect(self.heightChanged)
        self.widthHeightSelector.sigRangeManuallyChanged.connect(
            self.widthHeightManuallyChanged
        )
        
        buttonsLayout = widgets.CancelOkButtonsLayout()
        buttonsLayout.okButton.setText('Export')
        
        buttonsLayout.okButton.clicked.connect(self.ok_cb)
        buttonsLayout.cancelButton.clicked.connect(self.close)
        
        gridLayout.setColumnStretch(2, 0)
        
        mainLayout.addLayout(gridLayout)
        mainLayout.addSpacing(20)
        mainLayout.addLayout(buttonsLayout)
        
        self.setLayout(mainLayout)
    
    def widthHeightManuallyChanged(self, *args):
        self.lockSizeButton.setChecked(True)
    
    def x0Changed(self, *args):
        if self.lockSizeButton.isChecked():
            x0, _ = self.xRangeSelector.range()
            yRange = self.yRangeSelector.range()
            width, height = self.widthHeightSelector.range()
            x1 = x0 + width
            xRange = (x0, x1)
        else:
            xRange = self.xRangeSelector.range()
            yRange = self.yRangeSelector.range()
            _, height = self.widthHeightSelector.range()
            width = int(xRange[1] - xRange[0])
            
        self.xRangeSelector.setRangeNoEmit(*xRange)
        self.yRangeSelector.setRangeNoEmit(*yRange)
        self.widthHeightSelector.setRangeNoEmit(width, height)
        self.rangeChanged()
        
    def x1Changed(self, *args):
        if self.lockSizeButton.isChecked():
            _, x1 = self.xRangeSelector.range()
            yRange = self.yRangeSelector.range()
            width, height = self.widthHeightSelector.range()
            x0 = x1 - width
            xRange = (x0, x1)
        else:
            xRange = self.xRangeSelector.range()
            yRange = self.yRangeSelector.range()
            _, height = self.widthHeightSelector.range()
            width = int(xRange[1] - xRange[0])
            
        self.xRangeSelector.setRangeNoEmit(*xRange)
        self.yRangeSelector.setRangeNoEmit(*yRange)
        self.widthHeightSelector.setRangeNoEmit(width, height)
        
        self.rangeChanged()
        
    def y0Changed(self, *args):
        if self.lockSizeButton.isChecked():
            xRange = self.xRangeSelector.range()
            y0, _ = self.yRangeSelector.range()
            width, height = self.widthHeightSelector.range()
            y1 = y0 + height
            yRange = (y0, y1)
        else:
            xRange = self.xRangeSelector.range()
            yRange = self.yRangeSelector.range()
            width, _ = self.widthHeightSelector.range()
            height = int(yRange[1] - yRange[0])
            
        self.xRangeSelector.setRangeNoEmit(*xRange)
        self.yRangeSelector.setRangeNoEmit(*yRange)
        self.widthHeightSelector.setRangeNoEmit(width, height)
        
        self.rangeChanged()
    
    def y1Changed(self, *args):
        if self.lockSizeButton.isChecked():
            xRange = self.xRangeSelector.range()
            _, y1 = self.yRangeSelector.range()
            width, height = self.widthHeightSelector.range()
            y0 = y1 - height
            yRange = (y0, y1)
        else:
            xRange = self.xRangeSelector.range()
            yRange = self.yRangeSelector.range()
            width, _ = self.widthHeightSelector.range()
            height = int(yRange[1] - yRange[0])
            
        self.xRangeSelector.setRangeNoEmit(*xRange)
        self.yRangeSelector.setRangeNoEmit(*yRange)
        self.widthHeightSelector.setRangeNoEmit(width, height)
        
        self.rangeChanged()
        
    def widthChanged(self, *args):
        self.widthHeightChanged()
        self.rangeChanged()
        
    def heightChanged(self, *args):
        self.widthHeightChanged()
        self.rangeChanged()
    
    def updateViewRangeExportToImageDialog(self, viewBox, viewRange, changed):
        xRange, yRange = viewRange
        self.xRangeSelector.setRangeNoEmit(*xRange)
        self.yRangeSelector.setRangeNoEmit(*yRange)
    
    def widthHeightChanged(self, *args):
        x0, _ = self.xRangeSelector.range()
        y0, _ = self.yRangeSelector.range()
        width, height = self.widthHeightSelector.range()
        x1 = x0 + width
        y1 = y0 + height
        self.xRangeSelector.setRangeNoEmit(x0, x1)
        self.yRangeSelector.setRangeNoEmit(y0, y1)
        self.rangeChanged()
    
    def rangeChanged(self, *args):
        xRange = self.xRangeSelector.range()
        yRange = self.yRangeSelector.range()
        self.sigRangeChanged.emit((xRange, yRange))
    
    def addScaleBarToggled(self, checked):
        self.sigAddScaleBar.emit(checked)
    
    def updateFolderPath(self, folderPath):
        self.folderPathLineEdit.setText(folderPath)
        self.browseButton.setStartPath(folderPath)
    
    def updateFileFormat(self, fileFormat):
        if fileFormat == 'SVG':
            self.dpiWidget.hide()
            self.dpiWidget.label.hide()
        else:
            self.dpiWidget.show()
            self.dpiWidget.label.show()
            
        self.fileFormatLabel.setText(f'.{fileFormat.lower()}')
    
    def validateFolderPath(self):
        folderPath = self.folderPathLineEdit.text()
        if os.path.exists(folderPath) and os.path.isdir(folderPath):
            return True
        
        text = html_utils.paragraph(
            'The selected folder path is not a valid folder or does not exist'
        )
        msg = widgets.myMessageBox(wrapText=False)
        msg.warning(self, 'Not a valid folder', text)
        return False
    
    def validateFilename(self):
        filename = self.filenameLineEdit.text()
        if filename:
            return True
        
        text = html_utils.paragraph(
            'The filename cannot be empty!'
        )
        msg = widgets.myMessageBox(wrapText=False)
        msg.warning(self, 'Not a valid folder', text)
        return False
    
    def validate(self):
        proceed = self.validateFolderPath()
        if not proceed:
            return False
        
        proceed = self.validateFilename()
        if not proceed:
            return False
        
        return True
    
    def setViewRange(self, xRange, yRange, emitSignal=True):
        if self.lockSizeButton.isChecked():
            x0, _ = xRange
            y0, _ = yRange
            width, height = self.widthHeightSelector.range()
            x1 = x0 + width
            y1 = y0 + height
            xRange = (x0, x1)
            yRange = (y0, y1)
        else:
            width = int(xRange[1] - xRange[0])
            height = int(yRange[1] - yRange[0])
            
        self.xRangeSelector.setRangeNoEmit(*xRange)
        self.yRangeSelector.setRangeNoEmit(*yRange)
        self.widthHeightSelector.setRangeNoEmit(width, height)
        if not emitSignal:
            return
        
        self.rangeChanged()
    
    def viewRange(self):
        xRange = self.xRangeSelector.range()
        yRange = self.yRangeSelector.range()
        return (xRange, yRange)
    
    def preferences(self):
        filename = f'{self.filenameLineEdit.text()}{self.fileFormatLabel.text()}'
        preferences = {
            'view_range_x': self.xRangeSelector.range(),
            'view_range_y': self.yRangeSelector.range(),
            'filepath': os.path.join(self.folderPathLineEdit.text(), filename), 
            'filename': self.filenameLineEdit.text(),
            'dpi': self.dpiWidget.value(),
        }
        return preferences
    
    def ok_cb(self):
        proceed = self.validate()
        if not proceed:
            return
        self.cancel = False
        self.sigOk.emit(self.preferences())
        self.selected_preferences = self.preferences()
        self.close()
    
class DataPrepSubCropsPathsDialog(QBaseDialog):
    def __init__(self, cropPaths=None, parent=None):
        self.cancel = True
        
        super().__init__(parent=parent)
        
        mainLayout = QVBoxLayout()
        
        gridLayout = QGridLayout()        
        row = 0
        
        if cropPaths is None:
            cropPaths = {os.path.expanduser('~'): 1}
        
        if any([numCrops>1 for numCrops in cropPaths.values()]):
            row += 1
            gridLayout.addWidget(
                QLabel('Same folder for all crops:'), row, 0
            )
            self.sameFolderPathToggle = widgets.Toggle()
            gridLayout.addWidget(
                self.sameFolderPathToggle, row, 1, alignment=Qt.AlignCenter
            )
            self.sameFolderPathToggle.setChecked(True)
            self.sameFolderPathToggle.toggled.connect(self.setSameFolderPath)
        
        self.windowMinWidth = 0
        minWidth = int(self.screen().size().width()/3)
        self.folderPathLineEdits = defaultdict(list)
        for path, numCrops in cropPaths.items():
            row += 1
            gridLayout.addWidget(QLabel('Master Position:'), row, 0)
            masterPathLabel = QLabel(f'<code>{path}</code>')
            gridLayout.addWidget(masterPathLabel, row, 1)
            
            scrollArea = QScrollArea()
            scrollArea.setWidgetResizable(True)
            scrollAreaLayout = QGridLayout()
            for i in range(numCrops):
                label = QLabel(f'<b>Crop {i+1}</b> folder path:')
                scrollAreaLayout.addWidget(label, i, 0)
                folderPathLineEdit = widgets.ElidingLineEdit()
                folderPathLineEdit.label = label
                folderPathLineEdit.setText(path)
                scrollAreaLayout.addWidget(folderPathLineEdit, i, 1)
                browseButton = widgets.browseFileButton(
                    start_dir=path, openFolder=True
                )
                scrollAreaLayout.addWidget(browseButton, i, 2)
                browseButton.sigPathSelected.connect(
                    partial(self.updateFolderPath, lineEdit=folderPathLineEdit)
                )
                self.folderPathLineEdits[path].append(folderPathLineEdit)
                folderPathLineEdit.browseButton = browseButton
            
            scrollAreaLayout.setColumnStretch(0, 0)
            scrollAreaLayout.setColumnStretch(1, 1)
            scrollAreaLayout.setColumnStretch(2, 0)
            container = QWidget()
            container.setLayout(scrollAreaLayout)
            scrollArea.setWidget(container)
            
            row += 1
            gridLayout.addWidget(scrollArea, row, 0, 1, 2)
            noHorizontalScrollbarWidth = (
                container.sizeHint().width() 
                + scrollArea.verticalScrollBar().sizeHint().width() + 20
            )
            if noHorizontalScrollbarWidth > self.windowMinWidth:
                self.windowMinWidth = noHorizontalScrollbarWidth

            row += 1
            gridLayout.addWidget(widgets.QHLine(), row, 0, 1, 2)
            
            row += 1
            gridLayout.addItem(QSpacerItem(10, 10), row, 0, 1, 2)
            
            row += 1
            
        buttonsLayout = widgets.CancelOkButtonsLayout()
        
        buttonsLayout.okButton.clicked.connect(self.ok_cb)
        buttonsLayout.cancelButton.clicked.connect(self.close)
        
        mainLayout.addLayout(gridLayout)
        mainLayout.addSpacing(20)
        mainLayout.addLayout(buttonsLayout)
        
        self.setLayout(mainLayout)
    
    def show(self, block=False):
        self.resize(self.windowMinWidth, self.sizeHint().height())
        super().show(block=block)
    
    def setSameFolderPath(self, checked):
        for masterPath, lineEdits in self.folderPathLineEdits.items():
            referencePath = lineEdits[0].text()
            for lineEdit in lineEdits[1:]:
                if checked:
                    lineEdit.setText(referencePath)
                
                lineEdit.setDisabled(checked)
                lineEdit.browseButton.setDisabled(checked)
                lineEdit.label.setDisabled(checked)
                
    def updateFolderPath(self, path, lineEdit=None):
        lineEdit.setText(path)
        lineEdit.browseButton.setStartPath(path)
    
    def warnFolderPathNotValid(self, cropNum, masterPath, folderPath):
        text = html_utils.paragraph(
            f'The following folder path for crop number {cropNum} '
            'is <b>not a valid folder or does not exist</b>:'
        )
        msg = widgets.myMessageBox(wrapText=False)
        msg.warning(self, 'Not a valid folder', text, commands=(folderPath,))
    
    def askOverwritingPaths(self, overwritingPaths):
        text = html_utils.paragraph(
            'Data in the following paths will be <b>overwritten with '
            'cropped data.</b><br><br>'
            'Are you sure you want to continue?'
        )
        msg = widgets.myMessageBox(wrapText=False)
        _, yesButton = msg.warning(
            self, 'Not a valid folder', text, commands=overwritingPaths, 
            buttonsTexts=('No, let me edit paths', 'Yes, overwrite')
        )
        return msg.clickedButton == yesButton
    
    def validatePaths(self):
        for masterPath, lineEdits in self.folderPathLineEdits.items():
            for i, lineEdit in enumerate(lineEdits):
                path = lineEdit.text()
                if os.path.exists(path) and os.path.isdir(path):
                    continue
                
                self.warnFolderPathNotValid(i+1, masterPath, path)
                return False

        overwritingPaths = []
        for masterPath, lineEdits in self.folderPathLineEdits.items():
            masterPath = masterPath.replace('\\', '/')
            if not masterPath.endswith('Images'):
                continue
            
            for i, lineEdit in enumerate(lineEdits):
                path = lineEdit.text()
                path = path.replace('\\', '/')
                if path == masterPath:
                    overwritingPaths.append(masterPath)
        
        if not overwritingPaths:
            return True
        
        return self.askOverwritingPaths(overwritingPaths)
    
    def paths(self):
        selectedPaths = {}
        for masterPath, lineEdits in self.folderPathLineEdits.items():
            selectedPaths[masterPath] = [le.text() for le in lineEdits]
        return selectedPaths
    
    def ok_cb(self):
        proceed = self.validatePaths()
        if not proceed:
            return

        self.folderPaths = self.paths()
        self.cancel = False
        self.close()

class PreProcessParamsWidget(QWidget):
    sigLoadRecipe = Signal()
    sigLoadSavedRecipe = Signal()
    sigValuesChanged = Signal(list)
    recipesPath = preproc_recipes_path
    recipePrefix = 'preprocessing_recipe'
    
    def __init__(self, df_metadata=None, addApplyButton=False, parent=None):
        super().__init__(parent)
        
        mainLayout = QVBoxLayout()
        
        self.df_metadata = df_metadata
        self.addApplyButton = addApplyButton
        
        groupbox = QGroupBox()
        self.groupbox = groupbox
        
        groupbox.setTitle('Pre-processing')
        groupbox.setCheckable(True)
        
        self.gridLayout = QGridLayout()        
        self.row = -1
        self.stepsWidgets = {}
        
        self.gridLayout.setColumnStretch(0, 0)
        self.gridLayout.setColumnStretch(1, 1)
        self.gridLayout.setColumnStretch(2, 0)
        self.gridLayout.setColumnStretch(3, 0)
        self.gridLayout.setColumnStretch(4, 0)
        groupbox.setLayout(self.gridLayout)
        
        buttonsLayout = QGridLayout()
        row = 0
        col = 0
        buttonsLayout.setColumnStretch(col, 1)
        
        loadRecipeButton = widgets.OpenFilePushButton('Load saved recipe...')
        self.loadRecipeButton = loadRecipeButton
        buttonsLayout.addWidget(loadRecipeButton, row, col+2)
        
        saveRecipeButton = widgets.savePushButton('Save current recipe...')
        self.saveRecipeButton = saveRecipeButton
        buttonsLayout.addWidget(saveRecipeButton, row+1, col+2)
        
        loadLastRecipeButton = widgets.reloadPushButton('Load last parameters')
        self.loadLastRecipeButton = loadLastRecipeButton
        buttonsLayout.addWidget(loadLastRecipeButton, row, col+1)
        
        self.buttonsLayout = buttonsLayout
        
        loadLastRecipeButton.clicked.connect(self.emitLoadRecipe)
        saveRecipeButton.clicked.connect(self.saveRecipe)
        loadRecipeButton.clicked.connect(self.selectAndLoadRecipe)
        
        mainLayout.addWidget(groupbox)
        mainLayout.addSpacing(10)
        mainLayout.addLayout(buttonsLayout)
        
        self.addStep(is_first=True)
        
        mainLayout.setContentsMargins(0, 0, 0, 0)
        self.setLayout(mainLayout)
    
    def stepSizeHeightHint(self):
        stepWidgets = self.stepsWidgets[1]
        height = (
            stepWidgets['stepLabel'].minimumSizeHint().height()
            + stepWidgets['selector'].minimumSizeHint().height()
        )
        return height
    
    def setChecked(self, checked):
        self.groupbox.setChecked(checked)
    
    def emitLoadRecipe(self):
        self.sigLoadRecipe.emit()
    
    def loadRecipe(self, configPars: dict):
        for stepWidgets in list(self.stepsWidgets.values()):
            try:
                stepWidgets['delButton'].click()
            except Exception as err:
                pass
        
        configPars = self.sortStepsConfigPars(configPars)
        for s in range(1, len(configPars)):
            self.stepsWidgets[1]['addButton'].click()
        
        for i, (section, section_items) in enumerate(configPars.items()):
            step_n = i+1
            selector = self.stepsWidgets[step_n]['selector']
            kwarg_to_value_mapper = {}
            for option, value in section_items.items():
                if option == 'method':
                    selector.setCurrentText(value)
                    method = value
                else:
                    kwarg_to_value_mapper[option] = value
            selector.setParams(method, kwarg_to_value_mapper)
        
        self.setChecked(True)
    
    def sortStepsConfigPars(self, configPars: dict):
        sortedConfigPars = {}
        sortedKeys = sorted(
            configPars.keys(), 
            key=lambda key: int(re.findall(r'step(\d+)', key)[0])
        )
        for key in sortedKeys:
            sortedConfigPars[key] = configPars[key]
        return sortedConfigPars
    
    def saveRecipeUI(self, folder_path, ext, title, basename, hintText, 
                     default_text):# -> tuple[Literal[False], Literal['']] | tuple[Literal[True], Any]:        
        win = filenameDialog(
            title=title,
            basename=basename,
            ext=ext,
            hintText=hintText,
            allowEmpty=False,
            defaultEntry=default_text,
            parent=self,
        )
        win.exec_()
        if win.cancel:
            return False, ''
        
        self.cancel = False
        filepath = win.filename
        os.makedirs(folder_path, exist_ok=True)
        filepath = os.path.join(folder_path, filepath)
        
        if os.path.exists(filepath):
            proceed = self.warnExistingRecipeFile(filepath)
            if not proceed:
                return False, ''
        
        return True, filepath
    
    def saveRecipe(self):
        recipe = self.recipe()
        if recipe is None:
            return
        
        default_text = ''
        for step in recipe[:2]:
            method = step['method']
            selector = next(iter(self.stepsWidgets.values()))['selector']
            func_name = selector.preprocessMapper[method]['function_name']
            default_text = f'{default_text}-{func_name}'
        default_text = default_text.lstrip('-')
        
        proceed, ini_filepath = self.saveRecipeUI(self.recipesPath, '.ini',
                          'Filename for pre-processing recipe',
                          self.recipePrefix,
                          'Insert a <b>filename</b> for the pre-processing recipe:',
                          default_text
                          )
        if not proceed:
            return
        
        cp = self.recipeConfigPars('acdc')
        with open(ini_filepath, 'w') as configfile:
            cp.write(configfile)
        
        self.communicateSavingRecipeFinished(ini_filepath)
    
    def warnExistingRecipeFile(self, ini_filename):
        msg = widgets.myMessageBox(wrapText=False)
        txt = html_utils.paragraph(
            'A file with the following name<br><br>'
            f'<code>{ini_filename}</code><br><br>'
            '<b>already exists</b>.<br><br>'
            'Do you want to <b>overwrite</b> the existing file?'
        )
        noButton, yesButton = msg.warning(
            self, 'File name existing', txt, 
            buttonsTexts=(
                'No, stop saving process', 
                'Yes, overwrite existing file'
            )
        )
        return msg.clickedButton == yesButton

    def warnNoAvailableRecipesToLoad(self):
        text = html_utils.paragraph(
            'There are no recipes saved. Sorry about that :('
        )
        msg = widgets.myMessageBox(wrapText=False)
        msg.warning(self, 'No recipes saved', text)

    def selectRecipeFilepath(self, recipes_path, recipe_prefix, ext_label, ext):
        availableRecipes = []
        displayNameToFilenameMapper = {}
        ext = ext.lstrip('.')
        if os.path.exists(recipes_path):
            for file in myutils.listdir(recipes_path):
                if not file.startswith(recipe_prefix):
                    continue

                if not file.lower().endswith(f'.{ext.lower()}'):
                    continue

                parts = file.split(f'{recipe_prefix}_', 1)
                if len(parts) != 2:
                    continue

                endname = parts[1]
                filepath = os.path.join(recipes_path, file)
                modified_on = datetime.datetime.fromtimestamp(
                    os.path.getmtime(filepath)
                ).strftime(r'%Y/%m/%d %H:%M')
                availableRecipes.append((endname, modified_on))
                displayNameToFilenameMapper[endname] = file
        
        if not availableRecipes:
            import qtpy.compat
            filepath = qtpy.compat.getopenfilename(
                parent=self,
                caption=f'Select {ext_label} file to load recipe',
                filters=f'{ext_label} (*.{ext});;All Files (*)'
            )[0]
            return filepath or None
        
        browseButton = widgets.browseFileButton(
            f'Select {ext_label} file...',
            title=f'Select {ext_label} file to load recipe',
            openFolder=False,
            start_dir=myutils.getMostRecentPath(),
            ext={ext_label: f'.{ext}'}
        )
        selectRecipeWin = QTreeDialog(
            availableRecipes,
            headerLabels=['Name', 'Date Modified'],
            title='Select recipe',
            infoText='Select recipe to load:<br>',
            parent=self,
            path_to_browse=recipes_path,
            additional_buttons=(browseButton,)
        )
        browseButton.sigPathSelected.connect(
            partial(
                self.recipeIniFileSelected,
                selectRecipeWin=selectRecipeWin,
                sender=browseButton
            )
        )
        selectRecipeWin.exec_()
        if selectRecipeWin.cancel:
            return None

        if selectRecipeWin.clickedButton == browseButton:
            return selectRecipeWin.selectedIniFilepath

        selected_endname = selectRecipeWin.selectedText
        filename = displayNameToFilenameMapper.get(selected_endname)
        if filename is None:
            return None

        return os.path.join(recipes_path, filename)
    
    def selectAndLoadRecipe(self):
        filepath = self.selectRecipeFilepath(
            self.recipesPath, self.recipePrefix, 'INI', 'ini'
        )
        if filepath is None:
            return
        cp = config.ConfigParser()
        cp.read(filepath)
        preprocConfigPars = {
            s: cp[s] for s in cp.sections() 
            if s.startswith('acdc.preprocess')
        }
        if not preprocConfigPars:
            return
        self.loadRecipe(preprocConfigPars)
    
    def recipeIniFileSelected(
            self, ini_filepath, selectRecipeWin=None, sender=None
        ):
        selectRecipeWin.clickedButton = sender
        selectRecipeWin.selectedIniFilepath = ini_filepath
        selectRecipeWin.cancel = False
        selectRecipeWin.close()

    def communicateSavingRecipeFinished(self, ini_filepath):
        text = html_utils.paragraph(
            'Done!<br><br>'
            'Pre-processing recipe saved to:'
        )
        msg = widgets.myMessageBox(wrapText=False)
        msg.information(
            self, 'Pre-processing recipe saved!', text, 
            commands=(ini_filepath,),
            path_to_browse=os.path.dirname(ini_filepath)
        )
        
    def createSelector(self):
        return widgets.PreProcessingSelector()

    def addStep(self, is_first=False):
        stepWidgets = {}
        
        self.row += 1
        
        step_n = len(self.stepsWidgets)+1
        label = QLabel(f'Step {step_n}: ')
        self.gridLayout.addWidget(label, self.row, 0)
        stepWidgets['stepLabel'] = label
        
        selector = self.createSelector()
        self.gridLayout.addWidget(selector, self.row, 1)
        stepWidgets['selector'] = selector
        
        setParamsButton = widgets.setPushButton()
        setParamsButton.setToolTip(
            'Set step parameters'
        )
        self.gridLayout.addWidget(setParamsButton, self.row, 2)
        setParamsButton.clicked.connect(
            partial(self.setParamsStep, selector=selector)
        )
        stepWidgets['setParamsButton'] = setParamsButton
        
        infoButton = widgets.infoPushButton()
        self.gridLayout.addWidget(infoButton, self.row, 3)
        infoButton.clicked.connect(partial(self.showInfo, selector=selector))
        stepWidgets['infoButton'] = infoButton
        
        if is_first:
            addButton = widgets.addPushButton()
            self.gridLayout.addWidget(addButton, self.row, 4)
            addButton.clicked.connect(self.addStep)
            stepWidgets['addButton'] = addButton
        else:
            delButton = widgets.delPushButton()
            self.gridLayout.addWidget(delButton, self.row, 4)
            delButton.clicked.connect(self.removeStep)
            delButton.step_n = step_n
            stepWidgets['delButton'] = delButton
        
        self.row += 1
        selector.row = self.row
        selector.step_n = step_n

        hline = widgets.QHLine()
        self.gridLayout.addWidget(hline, self.row, 0, 1, 6)
        stepWidgets['hline'] = hline
        self.row += 1
              
        self.stepsWidgets[step_n] = stepWidgets
        
        selector.sigValuesChanged.connect(self.emitValuesChanged)
        selector.currentTextChanged.connect(
            partial(self.clearInitKwargs, step_n=step_n)
        )
        
        self.resetStretch()
    
    def emitValuesChanged(self, functionKwargs, step_n):
        self.stepsWidgets[step_n]['step_kwargs'] = functionKwargs
        
        recipe = self.recipe(warn=False)
        if recipe is None:
            return
        
        self.sigValuesChanged.emit(recipe)
    
    def clearInitKwargs(self, selected_method, step_n=0):
        stepWidgets = self.stepsWidgets[step_n]
        stepWidgets.pop('step_kwargs', None)
    
    def resetStretch(self):
        for row in range(self.gridLayout.rowCount()):
            self.gridLayout.setRowStretch(row, 0)

        self.gridLayout.setRowStretch(self.gridLayout.rowCount(), 1)
        self.row = self.gridLayout.rowCount() - 1
        
    def showInfo(self, checked=False, selector=None):
        if selector is None:
            return
        
        htmlText = selector.htmlInfo()
        htmlText = html_utils.paragraph(htmlText)
        
        method = selector.currentText()
        msg = widgets.myMessageBox(wrapText=False)
        msg.information(self, f'Info about `{method}`', htmlText)
    
    def setParamsStep(
            self, checked=False, 
            selector: 'widgets.PreProcessingSelector'=None
        ):
        step_n = selector.step_n
        stepFunctionKwargs = selector.askSetParams(
            df_metadata=self.df_metadata, 
            addApplyButton=self.addApplyButton
        )
        if stepFunctionKwargs is None:
            return
        
        self.stepsWidgets[step_n]['step_kwargs'] = stepFunctionKwargs
        
    def removeStep(self, checked=False, step_n=None):        
        if step_n is None:
            step_n = self.sender().step_n
        
        stepWidgets = self.stepsWidgets[step_n]
        
        stepWidgets['stepLabel'].hide()
        self.gridLayout.removeWidget(stepWidgets['stepLabel'])
        
        stepWidgets['selector'].hide()
        self.gridLayout.removeWidget(stepWidgets['selector'])
        
        stepWidgets['infoButton'].hide()
        self.gridLayout.removeWidget(stepWidgets['infoButton'])
        
        # stepWidgets['addButton'].hide()
        # self.gridLayout.removeWidget(stepWidgets['addButton'])
        
        stepWidgets['setParamsButton'].hide()
        self.gridLayout.removeWidget(stepWidgets['setParamsButton'])
        
        stepWidgets['delButton'].hide()
        self.gridLayout.removeWidget(stepWidgets['delButton'])
        self.row -= 1
        
        stepWidgets['hline'].hide()
        self.gridLayout.removeWidget(stepWidgets['hline'])
        self.row -= 1

        self.stepsWidgets.pop(step_n)
        
        stepsWidgetsMapper = {1: self.stepsWidgets[1]}
        for i, stepWidgets in enumerate(self.stepsWidgets.values()):
            if i == 0:
                continue
            step_n = i + 1
            label = stepWidgets['stepLabel']
            label.setText(f'Step {step_n}: ')
            stepWidgets['delButton'].step_n = step_n
            stepWidgets['selector'].step_n = step_n
            stepsWidgetsMapper[step_n] = stepWidgets
        
        self.stepsWidgets = stepsWidgetsMapper
        
        self.resetStretch()

    def isChecked(self):
        return self.groupbox.isChecked()
    
    def warnStepNotInit(self, method):
        msg = widgets.myMessageBox(wrapText=False)
        txt = html_utils.paragraph(
            f'The parameters for the preprocessing step <b>{method}</b> '
            'were not initialized.<br><br>'
            'Please, click on the corresponding <code>Set step parameters</code> '
            'button to initialize this step (cog icon).<br><br>'
            'Thank you for your patience!'
        )
        msg.warning(self, 'Params not initialized!', txt)

    def recipe(self, warn=True):
        recipe = []
        if not self.groupbox.isChecked() and self.groupbox.isCheckable():
            return recipe
        
        for stepWidgets in self.stepsWidgets.values():
            method = stepWidgets['selector'].currentText()
            step_kwargs = stepWidgets.get('step_kwargs')
            if step_kwargs is None:
                if warn:
                    self.warnStepNotInit(method)
                return

            try:
                init_func = config.PREPROCESS_INIT_MAPPER[method]['function']
                init_func(**step_kwargs)
            except Exception as err:
                pass
            
            recipe.append({
                'method': method, 'kwargs': step_kwargs
            })
        
        return recipe
    
    def recipeConfigPars(self, model_name):
        cp = config.ConfigParser()
        if not self.groupbox.isChecked() and self.groupbox.isCheckable():
            return cp
        
        for s, step in enumerate(self.recipe()):
            section = f'{model_name}.preprocess.step{s+1}'
            cp[section] = {}
            cp[section]['method'] = step['method']
            for option, value in step['kwargs'].items():
                cp[section][option] = str(value)
        return cp

# class QComboBoxChangeColor(QComboBox):
#     def __init__(self, forbidden_items=None, parent=None):
#         super().__init__(parent)
#         self.forbiddenItems = forbidden_items or set()
#         self._defaultStyleSheet = self.styleSheet()
#         self.currentTextChanged.connect(self._updateColor)
    
#     def _updateColor(self, text=None):
#         if not hasattr(self, '_defaultStyleSheet'):
#             self._defaultStyleSheet = self.styleSheet()
#         if self.currentText() in self.forbiddenItems:
#             self.setStyleSheet(
#                 self._defaultStyleSheet + """
#                 /* Closed state */
#                 QComboBox {
#                     color: red;
#                 }

#                 /* Open state (popup visible) */
#                 QComboBox:on {
#                     color: white;
#                 }
#                 """
#             )
#         else:
#             self.setStyleSheet(self._defaultStyleSheet)

        
        
class CombineChannelsWidget(PreProcessParamsWidget):
    sigValuesChangedCombineChannels = Signal()
    sigNumStepsChanged = Signal(int)
    
    def __init__(self, channel_names:Iterable[str] | None, parent=None):
        self.channel_names = channel_names

        super().__init__(parent)

        self.parent = parent
        qutils.delete_widget(self.loadLastRecipeButton)
        qutils.delete_widget(self.saveRecipeButton)
        qutils.delete_widget(self.loadRecipeButton)

    def addStep(self, is_first=False):
        stepWidgets = {}
        
        self.row += 1
        if is_first:
            self.row += 1
        
        step_n = len(self.stepsWidgets)+1
        tooltip = (
            'Use this text in the formula'
        )
        if is_first:
            label = QLabel('Formula var')
            label.setToolTip(
                tooltip
            )
            self.gridLayout.addWidget(label, self.row-1, 1)
        name_edit = QLineEdit(text=f'img{step_n}')
        name_edit.setToolTip(
            tooltip
        )
        self.gridLayout.addWidget(name_edit, self.row, 1)
        stepWidgets['name_edit'] = name_edit
        name_edit.textChanged.connect(self.emitValuesChanged)

        if self.channel_names is not None:
            tooltip = (
                'Number corresponds to input'
            )
        else:
            tooltip = (
                'Select a channel or a segmentation mask'
            )
        if is_first:
            label = QLabel('Channel')
            label.setToolTip(
                tooltip
            )
            self.gridLayout.addWidget(label, self.row-1, 2)
        
        if self.channel_names is not None:
            ch_selector = QComboBox()
            ch_selector.addItems(self.channel_names)
            ch_selector.currentTextChanged.connect(self.setBinarizeCheckableAndNorm)
        else:
            ch_selector = QLabel(f'Input {step_n}')
        ch_selector.setToolTip(tooltip)
        self.gridLayout.addWidget(ch_selector, self.row, 2)
        stepWidgets['selector'] = ch_selector

        # add binarisaion spinbox
        tooltip = (
            'If binarize is selected, the channel will be binarized first, before applying offset and multiplier.\n'
            'If inverse binarize is selected, the channel will be binerized and '
            'then the logical NOT will be applied.'
        )
        if is_first:
            label = QLabel('Binarize')
            label.setToolTip(
                tooltip
            )
            self.gridLayout.addWidget(label, self.row-1, 5)
        options = ['No', 'binarize', 'inverse binarize']
        self.binarizeCombobox = QComboBox()
        self.binarizeCombobox.addItems(options)
        self.binarizeCombobox.setCurrentIndex(0)
        self.binarizeCombobox.setEnabled(False)
        self.binarizeCombobox.setToolTip(
            tooltip
        )
        self.binarizeCombobox.currentIndexChanged.connect(self.emitValuesChanged)
        self.gridLayout.addWidget(self.binarizeCombobox, self.row, 5)
        stepWidgets['binarize'] = self.binarizeCombobox
        
        tooltip = (
            'Min value of the channel to be normalized to.'
        )
        if is_first:
            label = QLabel('Min val')
            label.setToolTip(
                tooltip
            )
            self.gridLayout.addWidget(label, self.row-1, 6)
        self.minValueSpinbox = QDoubleSpinBox()
        self.minValueSpinbox.setRange(-np.inf, np.inf)
        self.minValueSpinbox.setSingleStep(0.1)
        self.minValueSpinbox.setValue(0)
        self.minValueSpinbox.setToolTip(
            tooltip
        )
        
        self.minValueSpinbox.valueChanged.connect(self.emitValuesChanged)
        self.gridLayout.addWidget(self.minValueSpinbox, self.row, 6)
        stepWidgets['minValueSpinbox'] = self.minValueSpinbox
        
        tooltip = (
            'Max value of the channel to be normalized to.'
        )
        if is_first:
            label = QLabel('Max val')
            label.setToolTip(
                tooltip
            )
            self.gridLayout.addWidget(label, self.row-1, 7)
        self.maxValueSpinbox = QDoubleSpinBox()
        self.maxValueSpinbox.setRange(-np.inf, np.inf)
        self.maxValueSpinbox.setSingleStep(0.1)
        self.maxValueSpinbox.setValue(1)
        self.maxValueSpinbox.setToolTip(
            tooltip
        )
        
        self.maxValueSpinbox.valueChanged.connect(self.emitValuesChanged)
        self.gridLayout.addWidget(self.maxValueSpinbox, self.row, 7)
        stepWidgets['maxValueSpinbox'] = self.maxValueSpinbox

        if is_first:
            addButton = widgets.addPushButton()
            self.gridLayout.addWidget(addButton, self.row, 8)
            addButton.clicked.connect(self.addStep)
            stepWidgets['addButton'] = addButton
            
        else:
            delButton = widgets.delPushButton()
            self.gridLayout.addWidget(delButton, self.row, 8)
            delButton.clicked.connect(self.removeStep)
            delButton.step_n = step_n
            stepWidgets['delButton'] = delButton
        
        self.row += 1
        ch_selector.row = self.row
        ch_selector.step_n = step_n

        hline = widgets.QHLine()
        self.gridLayout.addWidget(hline, self.row, 0, 1, 8)
        stepWidgets['hline'] = hline
        self.row += 1
              
        self.stepsWidgets[step_n] = stepWidgets
                
        self.resetStretch()
        self.sigValuesChangedCombineChannels.emit()
        self.setBinarizeCheckableAndNorm()
        
        self.sigNumStepsChanged.emit(len(self.stepsWidgets))
    
    def emitValuesChanged(self, *args):
        self.sigValuesChangedCombineChannels.emit()
        
    def setBinarizeCheckableAndNorm(self):
        for step_n, stepWidgets in self.stepsWidgets.items():
            binarizeSelector = stepWidgets['binarize']
            segm = False
            is_none = False
            if self.channel_names is None:
                idx = step_n - 1
                if hasattr(self.parent, 'curr_input_types') and idx in self.parent.curr_input_types:
                    segm = isinstance(self.parent.curr_input_types[idx], WfSegmDC)
                    is_none = self.parent.curr_input_types[idx] is None
            else:
                channel = stepWidgets['selector'].currentText()
                segm = True if 'segm' in channel.lower() else False
            if is_none: # allow everything
                binarizeSelector.setEnabled(True)
                stepWidgets['minValueSpinbox'].setEnabled(True)
                stepWidgets['maxValueSpinbox'].setEnabled(True)
            elif segm:
                binarizeSelector.setEnabled(True)
                # set min and max to 0 and 1 and disable
                stepWidgets['minValueSpinbox'].setValue(0)
                stepWidgets['maxValueSpinbox'].setValue(1)
                stepWidgets['minValueSpinbox'].setEnabled(False)
                stepWidgets['maxValueSpinbox'].setEnabled(False)
            else:
                binarizeSelector.setEnabled(False)
                binarizeSelector.setCurrentIndex(0)
                # set min and max to 0 and 1 and enable
                stepWidgets['minValueSpinbox'].setEnabled(True)
                stepWidgets['maxValueSpinbox'].setEnabled(True)
        
        self.emitValuesChanged()

    def removeStep(self, checked=False, step_n=None):        
        if step_n is None:
            step_n = self.sender().step_n
        
        stepWidgets = self.stepsWidgets[step_n]
        
        stepWidgets['name_edit'].hide()
        self.gridLayout.removeWidget(stepWidgets['name_edit'])
        
        stepWidgets['selector'].hide()
        self.gridLayout.removeWidget(stepWidgets['selector'])
        
        stepWidgets['binarize'].hide()
        self.gridLayout.removeWidget(stepWidgets['binarize'])
        
        stepWidgets['minValueSpinbox'].hide()
        self.gridLayout.removeWidget(stepWidgets['minValueSpinbox'])
        
        stepWidgets['maxValueSpinbox'].hide()
        self.gridLayout.removeWidget(stepWidgets['maxValueSpinbox'])
        
        stepWidgets['delButton'].hide()
        self.gridLayout.removeWidget(stepWidgets['delButton'])
        
        self.row -= 1
        
        stepWidgets['hline'].hide()
        self.gridLayout.removeWidget(stepWidgets['hline'])
        self.row -= 1

        self.stepsWidgets.pop(step_n)
        
        stepsWidgetsMapper = {1: self.stepsWidgets[1]}
        for i, stepWidgets in enumerate(self.stepsWidgets.values()):
            if i == 0:
                continue
            step_n = i + 1
            stepWidgets['delButton'].step_n = step_n
            stepWidgets['selector'].step_n = step_n
            stepsWidgetsMapper[step_n] = stepWidgets
        
        self.stepsWidgets = stepsWidgetsMapper
        
        self.resetStretch()
        self.sigValuesChangedCombineChannels.emit()
        self.sigNumStepsChanged.emit(len(self.stepsWidgets))

    def steps(self):
        steps = {}
        if not self.groupbox.isChecked() and self.groupbox.isCheckable():
            return steps
        
        for step_number, stepWidgets in self.stepsWidgets.items():
            name = stepWidgets['name_edit'].text()
            if self.channel_names is None:
                channel =  stepWidgets['selector'].text()
            else:
                channel = stepWidgets['selector'].currentText()
            binarize = stepWidgets['binarize'].currentText()
            min_val = stepWidgets['minValueSpinbox'].value()
            max_val = stepWidgets['maxValueSpinbox'].value()
            steps[step_number] = {
                'name': name,
                'channel': channel,
                'binarize': binarize,
                'min_val': min_val,
                'max_val': max_val,
            }

        steps = dict(sorted(steps.items()))
        return steps
    
class FormulaEditWidget(QWidget):
    sigFormulaChanged = Signal(str, bool)  # formula_str, is_valid

    def __init__(
            self, variable_names=None, parent=None, *,
            validator=None, allow_empty=True
        ):
        super().__init__(parent)
        self._variable_names = variable_names or []
        self._validator = validator
        self._allow_empty = allow_empty
        self._live_validation = True

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        self._edit = QLineEdit()
        self._edit.setPlaceholderText('e.g. img1 + img2 * 0.5')
        layout.addWidget(self._edit)

        self._status_label = QLabel()
        self._status_label.setWordWrap(True)
        self._status_label.setStyleSheet('font-size: 11px;')
        layout.addWidget(self._status_label)

        self._edit.textChanged.connect(self._onTextChanged)
        self._clearStatus()
        
    def setVariableNames(self, variable_names):
        """Allows setting the variables.

        Parameters
        ----------
        variable_names : list
            list of variable names (strings)
        """
        
        self._variable_names = variable_names
        self._onTextChanged(self._edit.text())

    def text(self):
        """Returns the current formula text."""
        return self._edit.text()

    def setText(self, text):
        """Sets the formula text."""
        self._edit.setText(text)

    def setLiveValidation(self, enabled):
        """Enable or disable running the equation validator while typing."""
        self._live_validation = bool(enabled)
        if not self._live_validation:
            self._clearStatus()

    def toPlainText(self):
        return self.text()

    def setPlainText(self, text):
        self.setText(text)

    def insert(self, text):
        self._edit.insert(text)

    def backspace(self):
        self._edit.backspace()

    def referencedVariableNames(self):
        """Return known input names, excluding names inside string literals."""
        names = {
            name for name, _, _ in measurements.equation_variable_spans(self.text())
        }
        return [name for name in self._variable_names if name in names]

    def replaceVariableNames(self, replacements):
        return measurements.replace_equation_variables(self.text(), replacements)

    def _clearStatus(self):
        self._status_label.setText('')
        self._status_label.setStyleSheet('font-size: 11px;')

    @timepoint_debug_trace
    def _onTextChanged(self, text):
        if not self._live_validation:
            self._clearStatus()
            self.sigFormulaChanged.emit(text, False)
            return
        if not text.strip():
            self._clearStatus()

        success, reconstructed_str = self.checkValidity(self._variable_names)

        if success:
            self._status_label.setText(f'→ {reconstructed_str}')
            self._status_label.setStyleSheet(
                'font-size: 11px; color: green;'
            )
        else:
            self._status_label.setText(reconstructed_str)
            self._status_label.setStyleSheet(
                'font-size: 11px; color: red;'
            )

        self.sigFormulaChanged.emit(text, success)

    def checkValidity(self, variable_names=None):
        """Use a custom evaluator, or SymPy for numerical image formulas."""
        if not self.text().strip() and not self._allow_empty:
            return False, 'Equation cannot be empty'
        if self._validator is not None:
            return self._validator(self.text())
        return self.checkSymbolicValidity(variable_names)

    def checkSymbolicValidity(self, variable_names=None):
        if variable_names is None:
            variable_names = self._variable_names
        formula_str = self._edit.text()
        arrays = {name: 1 for name in variable_names}
        success = False
        reconstructed_str = 'ERROR'
        if not formula_str.strip():
            if self._allow_empty:
                return True, 'First channel is returned/applied'
            return False, 'Equation cannot be empty'
        try:
            symbols = {name: sp.Symbol(name) for name in arrays}
            expr = sp.sympify(formula_str, locals=symbols)
            missing = {str(s) for s in expr.free_symbols} - arrays.keys()
            if missing:
                reconstructed_str = f'Missing variables: {missing}'
                return False, reconstructed_str

            # filter out expressions that have no variables
            if not any(s.is_Symbol for s in expr.free_symbols):
                reconstructed_str = 'No variables used'
                return False, reconstructed_str
            
            reconstructed_str = str(expr)
            success = True
        except Exception as e:
            if 'syntax' in str(e):
                reconstructed_str = f'Syntax error'
            else:
                reconstructed_str = str(e)
            success = False
        return success, reconstructed_str

class InitFijiMacroDialog(QBaseDialog):
    def __init__(self, parent=None):
        self.cancel = True
        
        super().__init__(parent=parent)
        
        mainLayout = QVBoxLayout()
        
        infoLabel = QLabel(html_utils.paragraph(
            """ 
            Place all the <b>raw microscopy files in a folder without any other 
            file</b><br>
            and provide the following information:
            """
        ))
        mainLayout.addWidget(infoLabel)
        
        gridLayout = QGridLayout()       
         
        row = 0
        label = QLabel('Files internal structure: ')
        gridLayout.addWidget(label, row, 0)
        self.filesStructureCombobox = QComboBox()
        self.filesStructureCombobox.addItems([
            'Positions (aka "series") embedded in the file',
            'Positions (aka "series") separated, one for each file',
            'Positions (aka "series") and channels separated, one for each file'
        ])
        gridLayout.addWidget(self.filesStructureCombobox, row, 1)
        self.filesStructureCombobox.currentTextChanged.connect(
            self.fileStructureChanged
        )
        infoButton = widgets.infoPushButton()
        gridLayout.addWidget(infoButton, row, 2)
        infoButton.clicked.connect(self.showInfoFileStructure)
        
        row += 1
        label = QLabel('Folder with raw microscopy files: ')
        gridLayout.addWidget(label, row, 0)
        self.folderPathLineEdit = widgets.ElidingLineEdit()
        gridLayout.addWidget(self.folderPathLineEdit, row, 1)
        browseButton = widgets.browseFileButton(openFolder=True)
        gridLayout.addWidget(browseButton, row, 2)
        browseButton.sigPathSelected.connect(
            partial(self.updateFolderPath, lineEdit=self.folderPathLineEdit)
        )
        self.folderPathLineEdit.textChanged.connect(self.srcFolderPathChanged)
        
        row += 1
        label = QLabel('Destination folder: ')
        gridLayout.addWidget(label, row, 0)
        self.dstfolderPathLineEdit = widgets.ElidingLineEdit()
        gridLayout.addWidget(self.dstfolderPathLineEdit, row, 1)
        browseButton = widgets.browseFileButton(openFolder=True)
        gridLayout.addWidget(browseButton, row, 2)
        browseButton.sigPathSelected.connect(self.dstfolderPathLineEdit.setText)
        
        row += 1
        label = QLabel('Channel(s) name: ')
        gridLayout.addWidget(label, row, 0)
        self.channelNamesLineEdit = widgets.alphaNumericLineEdit(
            additionalChars=' ,'
        )
        gridLayout.addWidget(self.channelNamesLineEdit, row, 1)
        checkButton = widgets.TestPushButton('Check')
        gridLayout.addWidget(checkButton, row, 3)
        checkButton.clicked.connect(self.checkChannelNames)
        checkButton.setDisabled(True)
        self.checkButton = checkButton
        infoButton = widgets.infoPushButton()
        gridLayout.addWidget(infoButton, row, 2)
        infoButton.clicked.connect(self.showInfoChannelName)
        
        buttonsLayout = widgets.CancelOkButtonsLayout()
        
        buttonsLayout.okButton.clicked.connect(self.ok_cb)
        buttonsLayout.cancelButton.clicked.connect(self.close)
        
        gridLayout.setColumnStretch(0, 0)
        gridLayout.setColumnStretch(1, 1)
        gridLayout.setColumnStretch(2, 0)
        gridLayout.setColumnStretch(3, 0)

        mainLayout.addLayout(gridLayout)
        mainLayout.addSpacing(20)
        mainLayout.addLayout(buttonsLayout)
        
        self.setLayout(mainLayout)
    
    def fileStructureChanged(self, text):
        self.checkButton.setDisabled(not 'channels separated' in text)
    
    def checkChannelNames(self, checked=False):
        proceed = self.validate()
        if not proceed:
            return
        
        src_folderpath = self.folderPath()
        channel_names = self.channelNames()
        extension = os.listdir(src_folderpath)[0].split('.')[-1]
        basenames = io.move_separate_channels_tiffs_to_pos_folders(
            src_folderpath, channel_names, get_only_basenames=True,
            extension=extension
        )
        pos_folders_texts = []
        for p, basename in enumerate(basenames):
            pos_folders_texts.append(f'Position_{p+1}: <code>{basename}</code>')

        pos_folders_html_list = html_utils.to_list(
            pos_folders_texts, ordered=True
        )
        text = html_utils.paragraph(
            'The following Position folders will be created based on the provided channel names:<br>'
            f'{pos_folders_html_list}'
        )
        msg = widgets.myMessageBox(wrapText=False)
        msg.information(self, 'Position folders', text)

    def srcFolderPathChanged(self, text):
        if self.dstfolderPathLineEdit.text():
            return
        
        folderPath = self.folderPathLineEdit.text()
        self.dstfolderPathLineEdit.setText(folderPath)
    
    def showInfoFileStructure(self):
        txt = html_utils.paragraph("""
            Select whether the microscopy files contains multiple "series".<br><br>
            This typically depends on how you acquired the images at the 
            microscope, i.e., you generated multiple microscopy files 
            (e.g., snapshots), or you setup automatic acquisition of multiple 
            positions.
        """)
        msg = widgets.myMessageBox(wrapText=False)
        msg.information(self, 'Files structure info', txt)
    
    def showInfoChannelName(self):
        txt = html_utils.paragraph("""
            Enter the channels name. Separate multiple channels with a comma.<br><br>
            The channel names will be used to name the individual TIFF files 
            (one for each channel).<br><br>
            If multiple channels are embedded in the microscopy file, make sure that you write the <b>channels in the right order</b>.<br> 
            If you are unsure, open the file in Fiji first
            and check the order of channels.<br><br>
            If the channels are already separated, make sure to write the 
            full channel name as it appears in the file, including capitalization and spaces.<br>
            For example, if the files are named "pos1_ch1.tif", "pos1_ch2.tif", etc., the channels names should be "ch1, ch2".<br><br>
            After providing the channel names, you can check that they are correct by clicking on the "Check" button next to the channel names field.<br>
            The number of Positions that will be created will be displayed alongside the basename.
        """)
        msg = widgets.myMessageBox(wrapText=False)
        msg.information(self, 'Files structure info', txt)
    
    def updateFolderPath(self, path, lineEdit=''):
        for file in os.listdir(path):
            if not is_alphanumeric_filename(file):
                msg = widgets.myMessageBox(wrapText=False)
                txt = html_utils.paragraph(
                    f"""
                    The filename <b>{file}</b> contains <b>invalid 
                    characters</b>.<br><br>
                    Valid characters are letters, numbers, spaces, underscores 
                    and dashes.<br><br>
                    Please rename the file and try again.<br><br>
                    Thank you for your patience!
                    """
                )
                msg.critical(
                    self, 'Invalid filename', txt, path_to_browse=path
                )
                lineEdit.setText('')
                return
            
        lineEdit.setText(path)

    def warnPathEmpty(self, path_name):
        txt = html_utils.paragraph(f"""
            {path_name} <b>cannot be empty</b>.
        """)
        msg = widgets.myMessageBox(wrapText=False)
        msg.warning(self, 'Empty folder path', txt)
    
    def warnSelectedPathDoesNotExist(self, path):
        txt = html_utils.paragraph("""
            The selected path <b>does not exist</b>.<br><br>
            Selected path:
        """)
        msg = widgets.myMessageBox(wrapText=False)
        msg.warning(self, 'Folder path does not exist', txt, commands=(path,))
    
    def warnSelectedPathNotAFolder(self, path):
        txt = html_utils.paragraph("""
            The selected path is <b>not a folder</b>.<br><br>
            Selected path:
        """)
        msg = widgets.myMessageBox(wrapText=False)
        msg.warning(self, 'Selected path not a folder', txt, commands=(path,))
    
    def warnMultipleExtensionsPresent(self, path, extensions):
        txt = html_utils.paragraph(f"""
            The selected path <b>contains files with different extensions</b>.
            <br><br>
            Extensions present: <code>{extensions}</code><br><br>
            Please, make sure that all the files in the folder have the same 
            extension before proceeding.<br><br>
            Selected path:
        """)
        msg = widgets.myMessageBox(wrapText=False)
        msg.warning(
            self, 'Multiple file extensions detected', txt, commands=(path,)
        )
    
    def warnChannelNamesEmpty(self):
        txt = html_utils.paragraph("""
            Channel(s) name <b>cannot be empty</b>.
        """)
        msg = widgets.myMessageBox(wrapText=False)
        msg.warning(self, 'Empty channel name', txt)
    
    def validate(self):
        path = self.folderPath()
        dst_path = self.dstfolderPathLineEdit.text()
        paths = {
            'Source folder': path,
            'Destination folder': dst_path,
        }
        for _path_name, _path in paths.items():
            if not _path:
                self.warnPathEmpty(_path_name)
                return False
            
            if not os.path.exists(_path):
                self.warnSelectedPathDoesNotExist(_path)
                return False
            
            if not os.path.isdir(_path):
                self.warnSelectedPathNotAFolder(_path)
                return False
        
        files = myutils.listdir(path)
        extensions = set([os.path.splitext(file)[1] for file in files])
        if len(extensions) > 1:
            self.warnMultipleExtensionsPresent(path, extensions)
            return False

        if not self.channelNamesLineEdit.text():
            self.warnChannelNamesEmpty()
            return False
        
        return True
    
    def folderPath(self):
        return self.folderPathLineEdit.text()
    
    def channelNames(self):
        channel_names = self.channelNamesLineEdit.text().split(',')
        channel_names = [ch.strip() for ch in channel_names]
        return channel_names
    
    def ok_cb(self):
        proceed = self.validate()
        if not proceed:
            return
        
        self.selectedFolderPath = self.folderPath()
        self.filesStructure = self.filesStructureCombobox.currentText()
        is_multiple_files = self.filesStructure.find('separated') != -1
        is_separate_channels = 'channels separated' in self.filesStructure
        dst_folderpath = self.dstfolderPathLineEdit.text()
        self.init_macro_args = (
            self.folderPath(), 
            is_multiple_files, 
            is_separate_channels,
            dst_folderpath,
            self.channelNames(),
        )
        self.cancel = False
        self.close()
    
class ImageJRoisToSegmManager(QBaseDialog):
    def __init__(
            self, rois_filepath, TZYX_shape, 
            addUseSamePropsForNextPosButton=False, parent=None
        ):
        import roifile
        
        self.cancel = True
        super().__init__(parent)
        
        self.setWindowTitle('ROI Manager')
        
        mainLayout = QVBoxLayout()
        
        rois = roifile.roiread(rois_filepath)
        if not isinstance(rois, list):
            rois = [rois]
        self.rois = {roi.name: roi for roi in rois}
        
        roisNamesTreeWidget = widgets.TreeWidget()
        roisNamesTreeWidget.setHeaderLabels(['ROI name', 'Cell_ID'])
        roisNamesTreeWidget.header().setSectionResizeMode(
            QHeaderView.ResizeToContents
        )
        # roisNamesTreeWidget.header().setStretchLastSection(False)
        for r, roi in enumerate(rois):
            item = widgets.TreeWidgetItem()
            item.setText(0, roi.name)
            item.setText(1, str(r+1))
            roisNamesTreeWidget.addTopLevelItem(item)
        roisNamesTreeWidget.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection
        )
        roisNamesTreeWidget.selectAll()
        mainLayout.addWidget(QLabel('Select ROIs to convert'))
        mainLayout.addWidget(roisNamesTreeWidget)
        self.roisNamesTreeWidget = roisNamesTreeWidget
        mainLayout.addSpacing(10)
        mainLayout.addWidget(widgets.QHLine())
        mainLayout.addSpacing(5)
        
        self.repeatRoiZstackGroupbox = None
        
        SizeT, SizeZ, SizeY, SizeX = TZYX_shape
        if SizeZ > 1:
            self.repeatRoiZstackGroupbox = QGroupBox()
            repeatRoiZstackLayout = QGridLayout()
            self.repeatRoiZstackGroupbox.setCheckable(True)
            self.repeatRoiZstackGroupbox.setTitle(
                'ROI is 2D'
            )
            self.repeatRoiZstackGroupbox.setChecked(False)
            self.repeatRoiZstackGroupbox.setLayout(repeatRoiZstackLayout)
            self.lowZspinbox = widgets.SpinBox()
            self.lowZspinbox.setMinimum(0)
            self.lowZspinbox.setMaximum(SizeZ-1)
            
            self.highZspinbox = widgets.SpinBox()
            self.highZspinbox.setMinimum(0)
            self.highZspinbox.setMaximum(SizeZ-1)
            self.highZspinbox.setValue(SizeZ-1)
            
            repeatRoiZstackLayout.addWidget(
                QLabel('Repeat 2D ROIs over z-range: '), 1, 0)
            
            repeatRoiZstackLayout.addWidget(QLabel('Start z-slice'), 0, 1)
            repeatRoiZstackLayout.addWidget(self.lowZspinbox, 1, 1)
            
            repeatRoiZstackLayout.addWidget(QLabel('Stop z-slice'), 0, 2)
            repeatRoiZstackLayout.addWidget(self.highZspinbox, 1, 2)
        
        if self.repeatRoiZstackGroupbox is not None:
            mainLayout.addWidget(self.repeatRoiZstackGroupbox)
            mainLayout.addSpacing(5)
            mainLayout.addWidget(widgets.QHLine())
            mainLayout.addSpacing(10)
        
        self.rescaleRoisGroupbox = widgets.RescaleImageJroisGroupbox(TZYX_shape)
        self.rescaleRoisGroupbox.setChecked(False)
        mainLayout.addWidget(self.rescaleRoisGroupbox)
        
        buttonsLayout = widgets.CancelOkButtonsLayout()
        
        self.useSamePropsForNextPos = False
        if addUseSamePropsForNextPosButton:
            useSamePropsForNextPosButton = widgets.reloadPushButton(
                'Keep the same preferences for all next Positions'
            )
            buttonsLayout.insertWidget(3, useSamePropsForNextPosButton)
            useSamePropsForNextPosButton.clicked.connect(
                self.useSamePropsForNextPosClicked
            )

        buttonsLayout.okButton.clicked.connect(self.ok_cb)
        buttonsLayout.cancelButton.clicked.connect(self.close)
        
        mainLayout.addSpacing(20)
        mainLayout.addLayout(buttonsLayout)
        
        self.setLayout(mainLayout)
    
    def useSamePropsForNextPosClicked(self):
        self.useSamePropsForNextPos = True
        self.ok_cb()
    
    def warnRoiSelectionEmpty(self):
        txt = html_utils.paragraph(f"""
            You did not select any ROI.<br><br>
            <b>ROIs selection cannot be empty</b>. Thank you for your patience! 
        """)
        msg = widgets.myMessageBox(wrapText=False)
        msg.warning(self, 'ROIs selection empty', txt)
    
    def ok_cb(self):
        selectedRois = self.roisNamesTreeWidget.selectedItems()
        if not selectedRois:
            self.useSamePropsForNextPos = False
            self.warnRoiSelectionEmpty()
            return
        
        self.IDsToRoisMapper = {}
        for item in selectedRois:
            roiName = item.text(0)
            ID = int(item.text(1))
            self.IDsToRoisMapper[ID] = self.rois[roiName]
        
        numRois = self.roisNamesTreeWidget.topLevelItemCount()
        self.areAllRoisSelected = len(self.IDsToRoisMapper) == numRois
        
        self.rescaleSizes = self.rescaleRoisGroupbox.inputOutputSizes()
        self.repeatRoisZslicesRange = None
        if self.repeatRoiZstackGroupbox is not None:
            if self.repeatRoiZstackGroupbox.isChecked():
                self.repeatRoisZslicesRange = (
                    self.lowZspinbox.value(), 
                    self.highZspinbox.value()+1
                )
        
        self.cancel = False
        self.close()

class ResizeUtilProps(QBaseDialog):
    def __init__(self, input_path='', parent=None):        
        self.cancel = True
        super().__init__(parent)
        
        self.setWindowTitle('Resize Data Properties')
        
        mainLayout = QVBoxLayout()
        
        paramsLayout = QGridLayout()
        
        self._input_path = input_path
        
        row = 0
        paramsLayout.addWidget(QLabel('Overwrite raw data: '), row, 0)
        self.overwriteToggle = widgets.Toggle()
        self.overwriteToggle.setChecked(True)
        paramsLayout.addWidget(
            self.overwriteToggle, row, 1, 1, 2, alignment=Qt.AlignCenter
        )
        
        row += 1
        paramsLayout.addWidget(
            QLabel('Folder path for resized images: '), row, 0
        )
        self.folderPathOutControl = widgets.filePathControl(
            browseFolder=True, 
            fileManagerTitle='Select folder where to save resized data', 
            elide=True, 
            startFolder=myutils.getMostRecentPath()
        )
        self.folderPathOutControl.setDisabled(True)
        paramsLayout.addWidget(self.folderPathOutControl, row, 1, 1, 2)
        
        row += 1
        paramsLayout.addWidget(QLabel('Text to append to files: '), row, 0)
        self.textToAppendLineEdit = widgets.alphaNumericLineEdit()
        self.textToAppendLineEdit.setAlignment(Qt.AlignCenter)
        self.textToAppendLineEdit.setDisabled(True)
        paramsLayout.addWidget(self.textToAppendLineEdit, row, 1, 1, 2)
        
        row += 1
        paramsLayout.addWidget(QLabel('Resize mode: '), row, 0)
        self.downScaleRadioButton = QRadioButton('Downscale')
        self.upScaleRadioButton = QRadioButton('Upscale')
        self.downScaleRadioButton.setChecked(True)
        paramsLayout.addWidget(
            self.downScaleRadioButton, row, 1, alignment=Qt.AlignCenter
        )
        paramsLayout.addWidget(
            self.upScaleRadioButton, row, 2, alignment=Qt.AlignCenter
        )
        
        row += 1
        paramsLayout.addWidget(QLabel('Resize factor: '), row, 0)
        self.factorSpinbox = widgets.FloatLineEdit(allowNegative=False)
        self.factorSpinbox.setMinimum(1.0)
        self.factorSpinbox.setValue(2.0)
        paramsLayout.addWidget(self.factorSpinbox, row, 1, 1, 2)
        
        paramsLayout.setColumnStretch(0, 0)
        paramsLayout.setVerticalSpacing(10)
        
        self.overwriteToggle.toggled.connect(self.overwriteToggled)
        
        buttonsLayout = widgets.CancelOkButtonsLayout()
        
        buttonsLayout.okButton.clicked.connect(self.ok_cb)
        buttonsLayout.cancelButton.clicked.connect(self.close)
        
        mainLayout.addLayout(paramsLayout)
        mainLayout.addSpacing(20)
        mainLayout.addLayout(buttonsLayout)
        mainLayout.addStretch(1)
        
        # self.textToAppendLineEdit.setText(self._getDefaultTextToAppend())
        
        self.setLayout(mainLayout)
    
    def _getDefaultTextToAppend(self):
        rescale_mode = 'up' if self.upScaleRadioButton.isChecked() else 'down'
        factor = self.factorSpinbox.value()
        text = f'{rescale_mode}scaled_factor_{factor}'
        return text
    
    def overwriteToggled(self, checked):
        self.folderPathOutControl.setDisabled(checked)
        self.textToAppendLineEdit.setDisabled(checked)
        if checked:
            text = ''
        else:
            text = self._getDefaultTextToAppend()
        self.textToAppendLineEdit.setText(text)
    
    def warnFolderPathEmpty(self):
        txt = html_utils.paragraph("""
            To prevent overwriting raw data the <code>Folder path for 
            resized images</code> <b>cannot be empty</b>.
        """)
        msg = widgets.myMessageBox(wrapText=False)
        msg.warning(self, 'Empty folder path', txt)
    
    def warnTextToAppendEmpty(self):
        txt = html_utils.paragraph("""
            To prevent overwriting raw data the <b>text to append 
            cannot be empty</b>.
        """)
        msg = widgets.myMessageBox(wrapText=False)
        msg.warning(self, 'Empty text to append', txt)
    
    def ok_cb(self):
        self.expFolderpathOut = self.folderPathOutControl.path()
        self.textToAppend = self.textToAppendLineEdit.text()
        isAccidentalOverwrite = (
            not self.overwriteToggle.isChecked()
            and self.expFolderpathOut == self._input_path
            and not self.textToAppend
        )
        if isAccidentalOverwrite:
            self.warnTextToAppendEmpty()
            return
        
        if self.textToAppend and not self.textToAppend.startswith('_'):
            self.textToAppend = f'_{self.textToAppend}'
            
        if self.overwriteToggle.isChecked():
            self.expFolderpathOut = None
        
        factor = self.factorSpinbox.value()
        self.resizeFactor = (
            factor if self.upScaleRadioButton.isChecked() else 1/factor
        )
        
        self.cancel = False
        self.close()

class LogoDialog(QDialog):
    def __init__(self, logo_path, icon_path, parent=None):
        super().__init__(parent)
        
        layout = QVBoxLayout()
        
        self.setWindowFlags(Qt.FramelessWindowHint)
        # self.setWindowFlags(Qt.WindowStaysOnTopHint | Qt.FramelessWindowHint)
        # self.setAttribute(Qt.WA_TranslucentBackground)
        # self.setWindowIcon(QIcon(icon_path))
        
        labelLogo = QLabel()
        pixmapLogo = QPixmap(logo_path)
        labelLogo.setPixmap(pixmapLogo)
        
        layout.addWidget(labelLogo)
    
        self.setLayout(layout)

class SetCustomLevelsLut(QBaseDialog):
    sigLevelsChanged = Signal(object)
    
    def __init__(
            self, 
            init_min_value=None, 
            init_max_value=None, 
            minimum_min_value=0,
            maximum_max_value=None, 
            parent=None
        ):
        super().__init__(parent=parent)
        
        self.cancel = True
        
        self.setWindowTitle('Custom LUT levels')
        
        layout = QVBoxLayout()
        
        self.minLevelSlider = widgets.sliderWithSpinBox(
            title='Minimum', 
            title_loc='top', 
        )
        self.minLevelSlider.setMinimum(minimum_min_value)
            
        if init_min_value is not None:
            self.minLevelSlider.setValue(init_min_value)
        
        layout.addWidget(self.minLevelSlider)
        
        self.maxLevelSlider = widgets.sliderWithSpinBox(
            title='Maximum', 
            title_loc='top', 
        )
        self.maxLevelSlider.setMinimum(minimum_min_value)
        if init_max_value is not None:
            self.maxLevelSlider.setValue(init_max_value)
        
        if maximum_max_value is not None:
            self.maxLevelSlider.setMaximum(maximum_max_value)
            self.minLevelSlider.setMaximum(maximum_max_value)
            
        layout.addWidget(self.maxLevelSlider)
        
        self.minLevelSlider.sigValueChange.connect(self.emitLevelsChanged)
        self.maxLevelSlider.sigValueChange.connect(self.emitLevelsChanged)
        
        buttonsLayout = widgets.CancelOkButtonsLayout()
        buttonsLayout.okButton.clicked.connect(self.ok_cb)
        buttonsLayout.cancelButton.clicked.connect(self.close)
        
        layout.addSpacing(20)
        layout.addLayout(buttonsLayout)
        
        self.setLayout(layout)
    
    def sizeHint(self):
        heightHint = super().sizeHint().height()
        widthHint = super().sizeHint().width()*2
        return QSize(widthHint, heightHint)
        
    
    def levels(self):
        levels = (self.minLevelSlider.value(), self.maxLevelSlider.value())
        return levels
    
    def emitLevelsChanged(self, value):
        self.sigLevelsChanged.emit(self.levels())
    
    def ok_cb(self):
        self.cancel = False
        self.selectedLevels = self.levels()
        self.close()

class FucciPreprocessDialog(FunctionParamsDialog):
    def __init__(
            self, channel_names,
            df_metadata=None,
            parent=None,
        ):
        
        from cellacdc.preprocess import fucci_filter
        params_argspecs = myutils.get_function_argspec(fucci_filter)
        
        super().__init__(
            params_argspecs, 
            function_name='FUCCI pre-processing', 
            df_metadata=df_metadata,
            parent=parent,
        )
        
        channelNamesLayout = QGridLayout()
        
        row = 0
        label = QLabel('First channel name:  ')
        channelNamesLayout.addWidget(label, row, 0, alignment=Qt.AlignLeft)
        self.firstChNameWidget = QComboBox()
        self.firstChNameWidget.addItems(channel_names)
        channelNamesLayout.addWidget(self.firstChNameWidget, row, 1)
        
        row += 1
        label = QLabel('Second channel name:  ')
        channelNamesLayout.addWidget(label, row, 0, alignment=Qt.AlignLeft)
        self.secondChNameWidget = QComboBox()
        self.secondChNameWidget.addItems(channel_names)
        self.secondChNameWidget.setCurrentText(list(channel_names)[1])
        channelNamesLayout.addWidget(self.secondChNameWidget, row, 1)
        
        channelNamesLayout.setColumnStretch(0, 0)
        channelNamesLayout.setColumnStretch(1, 1)
        
        self.mainLayout.insertLayout(0, channelNamesLayout)
        self.mainLayout.insertWidget(1, widgets.QHLine())
    
    def ok_cb(self):
        self.firstChannelName = self.firstChNameWidget.currentText()
        self.secondChannelName = self.secondChNameWidget.currentText()
        super().ok_cb()


class BackgroundValuesParamsDialog(QBaseDialog):
    """Parameters of the "Compute background intensity" utility.

    After `exec_`, `cancel` is False when the user pressed Ok and `params`
    holds the keys documented in `workers.ComputeBackgroundValuesWorker`.

    `findExistingFile(name)` returns the name of an existing file that the
    background table `<basename><name>.csv` would collide with, or None.

    `presetParams` (any subset of the `params` keys) prefill the widgets:
    with `channels`, only these channels are checked. `presetNote` is shown
    on top (e.g. why the values are preset).
    """
    def __init__(
            self, channelNames, findExistingFile=None, parent=None,
            presetParams=None, presetNote=''
        ):
        super().__init__(parent=parent)
        self.setWindowTitle('Compute background intensity')
        self.cancel = True
        self.params = None
        self.findExistingFile = findExistingFile

        mainLayout = QVBoxLayout()
        if presetNote:
            noteLabel = QLabel(html_utils.paragraph(presetNote))
            noteLabel.setWordWrap(True)
            mainLayout.addWidget(noteLabel)
        mainLayout.addWidget(QLabel(html_utils.paragraph(
            'For every frame, the background of each selected channel is the '
            '<b>intensity of the pixels outside of the segmented '
            'objects</b>.<br>'
            'You will select the segmentation file next: use one where '
            '<b>(nearly) all cells are segmented</b>.'
        )))

        mainLayout.addWidget(QLabel(html_utils.paragraph(
            '<b>Channels</b>:'
        )))
        self.channelsListWidget = QListWidget()
        for channel in channelNames:
            item = QListWidgetItem(channel)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked)
            self.channelsListWidget.addItem(item)
        self.channelsListWidget.setMaximumHeight(
            max(60, min(160, 24*len(channelNames) + 8))
        )
        mainLayout.addWidget(self.channelsListWidget)

        gridLayout = QGridLayout()
        row = 0
        gridLayout.addWidget(
            QLabel('Background statistic subtracted from cells:'), row, 0
        )
        self.statisticCombobox = QComboBox()
        self.statisticCombobox.addItems(['mean', 'median'])
        gridLayout.addWidget(self.statisticCombobox, row, 1)
        gridLayout.addWidget(widgets.infoPushButton(
            info_title='Background statistic',
            info_text=html_utils.paragraph(
                'Both the mean and the median of the background pixels are '
                'saved for every frame. This statistic is the one subtracted '
                'from the mean intensity of the cells and used for the '
                'normalization constants.'
            )
        ), row, 2)

        row += 1
        self.excludeZeroCheckbox = QCheckBox(
            'Ignore pixels with intensity 0 (e.g., padding from alignment)'
        )
        self.excludeZeroCheckbox.setChecked(True)
        gridLayout.addWidget(self.excludeZeroCheckbox, row, 0, 1, 3)

        row += 1
        gridLayout.addWidget(QLabel('Name of the background table:'), row, 0)
        self.outputNameLineEdit = widgets.alphaNumericLineEdit()
        self.outputNameLineEdit.setText('background_values')
        gridLayout.addWidget(self.outputNameLineEdit, row, 1)
        gridLayout.addWidget(widgets.infoPushButton(
            info_title='Background table',
            info_text=html_utils.paragraph(
                'The per-frame background values of each Position are saved '
                'in the Images folder as '
                '<code>&lt;basename&gt;&lt;name&gt;.csv</code>, the pooled '
                'summary in each experiment folder as '
                '<code>&lt;name&gt;_summary.csv</code>. Existing files are '
                'overwritten.'
            )
        ), row, 2)
        gridLayout.setColumnStretch(1, 1)
        mainLayout.addLayout(gridLayout)

        self.normalizationGroupbox = QGroupBox(
            'Compute normalization constants from an acdc_output table'
        )
        self.normalizationGroupbox.setCheckable(True)
        self.normalizationGroupbox.setChecked(True)
        groupLayout = QGridLayout()
        groupLayout.addWidget(QLabel(html_utils.paragraph(
            'Reads <code>&lt;channel&gt;_mean</code> of the cells from the '
            'selected acdc_output table (the table is not modified).<br>'
            'The percentiles below of these values minus the constant '
            'background, pooled over all cells,<br>'
            'frames and Positions, are the min/max values of the "Min-max '
            'normalization" measurement processing.'
        )), 0, 0, 1, 2)
        groupLayout.addWidget(QLabel('Percentile mapped to 0:'), 1, 0)
        self.lowPercentileSpinbox = widgets.DoubleSpinBox()
        self.lowPercentileSpinbox.setMinimum(0)
        self.lowPercentileSpinbox.setMaximum(100)
        self.lowPercentileSpinbox.setValue(5)
        groupLayout.addWidget(self.lowPercentileSpinbox, 1, 1)
        groupLayout.addWidget(QLabel('Percentile mapped to 1:'), 2, 0)
        self.highPercentileSpinbox = widgets.DoubleSpinBox()
        self.highPercentileSpinbox.setMinimum(0)
        self.highPercentileSpinbox.setMaximum(100)
        self.highPercentileSpinbox.setValue(95)
        groupLayout.addWidget(self.highPercentileSpinbox, 2, 1)
        self.normalizationGroupbox.setLayout(groupLayout)
        mainLayout.addWidget(self.normalizationGroupbox)

        buttonsLayout = widgets.CancelOkButtonsLayout()
        buttonsLayout.okButton.clicked.connect(self.ok_cb)
        buttonsLayout.cancelButton.clicked.connect(self.close)
        mainLayout.addSpacing(10)
        mainLayout.addLayout(buttonsLayout)

        self.setLayout(mainLayout)
        if presetParams:
            self.setParams(presetParams)

    def setParams(self, params):
        """Prefill the widgets with `params` (any subset of the keys of
        `self.params`)."""
        if 'channels' in params:
            selected = set(params['channels'])
            for i in range(self.channelsListWidget.count()):
                item = self.channelsListWidget.item(i)
                checked = item.text() in selected
                item.setCheckState(Qt.Checked if checked else Qt.Unchecked)
        if params.get('statistic') in ('mean', 'median'):
            self.statisticCombobox.setCurrentText(params['statistic'])
        if 'exclude_zero_pixels' in params:
            self.excludeZeroCheckbox.setChecked(
                bool(params['exclude_zero_pixels'])
            )
        if params.get('output_name'):
            self.outputNameLineEdit.setText(params['output_name'])
        if 'use_acdc_output' in params:
            self.normalizationGroupbox.setChecked(
                bool(params['use_acdc_output'])
            )
        if 'low_percentile' in params:
            self.lowPercentileSpinbox.setValue(params['low_percentile'])
        if 'high_percentile' in params:
            self.highPercentileSpinbox.setValue(params['high_percentile'])

    def selectedChannels(self):
        channels = []
        for i in range(self.channelsListWidget.count()):
            item = self.channelsListWidget.item(i)
            if item.checkState() == Qt.Checked:
                channels.append(item.text())
        return channels

    def _warn(self, text):
        msg = widgets.myMessageBox(wrapText=False)
        msg.warning(self, 'Invalid parameters', html_utils.paragraph(text))

    def ok_cb(self):
        channels = self.selectedChannels()
        if not channels:
            self._warn('Select at least one channel.')
            return
        outputName = self.outputNameLineEdit.text().strip()
        if not outputName:
            self._warn('The name of the background table cannot be empty.')
            return
        existingFile = None
        if self.findExistingFile is not None:
            existingFile = self.findExistingFile(outputName)
        if existingFile is not None:
            self._warn(
                f'The name "{outputName}" is already used by the file '
                f'<code>{existingFile}</code>.<br><br>'
                'Please choose a different name for the background table.'
            )
            return
        low = self.lowPercentileSpinbox.value()
        high = self.highPercentileSpinbox.value()
        useAcdcOutput = self.normalizationGroupbox.isChecked()
        if low >= high:
            self._warn(
                'The percentile mapped to 0 must be lower than the percentile '
                'mapped to 1.'
            )
            return
        self.params = {
            'channels': channels,
            'statistic': self.statisticCombobox.currentText(),
            'exclude_zero_pixels': self.excludeZeroCheckbox.isChecked(),
            'output_name': outputName,
            'use_acdc_output': useAcdcOutput,
            'low_percentile': low,
            'high_percentile': high,
        }
        self.cancel = False
        self.close()

class ViewCcaTableWindow(pdDataFrameWidget):
    sigUpdateCcaTable = Signal(object)
    
    def __init__(self, df, parent=None):
        super().__init__(df, parent=parent)
        
        updateTableButton = widgets.reloadPushButton(
            'Update table with visible IDs...'
        )
        buttonsLayout = QHBoxLayout()
        buttonsLayout.addStretch(1)
        buttonsLayout.addWidget(updateTableButton)
        
        self._layout.insertLayout(0, buttonsLayout)
        
        updateTableButton.clicked.connect(self.emitUpdateCcaTable)
    
    def emitUpdateCcaTable(self):
        self.sigUpdateCcaTable.emit(self)
        
        
class ObjectCountDialog(QBaseDialog):
    sigShowEvent = Signal()
    sigUpdateCounts = Signal()
    sigClose = Signal(object)
    
    def __init__(
            self, 
            categoryCountMapper: dict,
            parent=None,
            data: list['load.loadData'] | None=None
        ):
        super().__init__(parent=parent)
        self.setWindowTitle('Object count')
        
        self.cancel = False
        mainLayout = QVBoxLayout()

        cancelOkLayout = widgets.CancelOkButtonsLayout()
        cancelOkLayout.okButton.clicked.connect(self.ok_cb)
        cancelOkLayout.cancelButton.clicked.connect(self.close)
        
        self.data = data
        if data is not None:
            saveCountsButton = widgets.savePushButton(
                'Export counts to CSV table'
            )
            saveCountsButton.clicked.connect(self.saveCounts)
            cancelOkLayout.insertWidget(3, saveCountsButton)
        
        updateCountsButton = widgets.reloadPushButton('Update counts')
        cancelOkLayout.insertWidget(3, updateCountsButton)
        updateCountsButton.clicked.connect(self.emitUpdateCounts)
        
        mainLayout.addWidget(
            QLabel(html_utils.paragraph('Object count<br>', font_size='18px')), 
            alignment=Qt.AlignLeft
        )
        self.showHideButtons = []
        self.categoryLabelMapper = {}
        for category, count in categoryCountMapper.items():
            categoryLayout = QHBoxLayout()
            categoryLayout.addSpacing(10)
            catText = html_utils.paragraph(
                f'<br>{category}<br>', font_size='13px'
            )
            catLabel = QLabel(catText)
            categoryLayout.addWidget(catLabel)
            categoryLayout.addStretch(1)
            
            countText = html_utils.paragraph(
                f'<br>{count}<br>', font_size='13px'
            )
            countLabel = QLabel(countText)
            categoryLayout.addWidget(countLabel)
            
            self.categoryLabelMapper[category] = countLabel
            
            showHideButton = widgets.showDetailsButton(txt='')
            showHideButton.setChecked(True)
            showHideButton.sigToggled.connect(
                partial(self.showHideCount, labels=(catLabel, countLabel))
            )
            showHideButton.setToolTip(f'Show/hide "{category}" count')
            categoryLayout.addSpacing(10)
            categoryLayout.addWidget(showHideButton)
            showHideButton.category = category
            
            self.showHideButtons.append(showHideButton)
            
            categoryLayout.setStretch(0, 0)
            categoryLayout.setStretch(1, 0)
            categoryLayout.setStretch(3, 0)
            
            mainLayout.addLayout(categoryLayout)
            mainLayout.addWidget(widgets.QHLine())
        
        mainLayout.addSpacing(10)
        
        infoLayout = QHBoxLayout()
        self.livePreviewCheckbox = QCheckBox('Live preview')
        self.livePreviewCheckbox.setChecked(True)
        infoLayout.addWidget(self.livePreviewCheckbox)
        infoLayout.addStretch(1)
        self.warnLabel = QLabel('')
        infoLayout.addWidget(self.warnLabel)
        self.livePreviewCheckbox.toggled.connect(self.updateWarnLabel)
        mainLayout.addLayout(infoLayout)
        
        mainLayout.addSpacing(30)
        mainLayout.addStretch(1)
        mainLayout.addLayout(cancelOkLayout)
        
        self.setLayout(mainLayout)
    
    def saveCounts(self, checked=False):
        categories = self.activeCategories()
        for posData in self.data:
            countMapper, numObjsPerFrame = (
                posData.countObjectsInSegm(categories)
            )
            countMapper.pop('In current frame', None)
            df_count_endname = posData.saveObjCounts(
                countMapper, numObjsPerFrame
            )
        
        txt = html_utils.paragraph(f"""
            Done!<br><br>
            Objects count table saved in every loaded Position folder<br> 
            as a <b>CSV file ending with</b> <code>{df_count_endname}</code>
        """)
        msg = widgets.myMessageBox(wrapText=False)
        msg.information(self, 'Objects count saved', txt)
    
    def updateWarnLabel(self, checked):
        if not checked:
            self.warnLabel.setText(
                html_utils.paragraph(
                    'WARNING: without live preview, counts are not updated', 
                    font_color='red'
                )
            )
        else:
            self.warnLabel.setText('')
    
    def emitUpdateCounts(self):
        self.sigUpdateCounts.emit()
    
    def activeCategories(self) -> List[str]:
        activeCategories = []
        for showHideButton in self.showHideButtons:
            if not showHideButton.isChecked():
                continue
            activeCategories.append(showHideButton.category)
        
        return activeCategories
    
    def showHideCount(self, checked, labels):
        for label in labels:
            label.setVisible(checked)
        
        QTimer.singleShot(100, self.resizeToHeightHint)

    def updateCounts(self, categoryCountMapper):
        for category, count in categoryCountMapper.items():
            countLabel = self.categoryLabelMapper[category]
            countText = html_utils.paragraph(
                f'<br>{count}<br>', font_size='13px'
            )
            countLabel.setText(countText)
                
    
    def resizeToHeightHint(self):
        heightHint = self.sizeHint().height()
        self.resize(self.width(), heightHint)
        
    def showEvent(self, event):
        widthHint = self.sizeHint().width()
        self.resize(int(widthHint*1.5), self.height())
        self.sigShowEvent.emit()
    
    def ok_cb(self):
        self.cancel = False
        self.close()
    
    def closeEvent(self, event):
        self.sigClose.emit(event)

class PreProcessRecipeDialog(QBaseDialog):
    sigApplyImage = Signal(object)
    sigApplyZstack = Signal(object)
    sigApplyAllFrames = Signal(object)
    sigApplyAllPos = Signal(object)
    sigPreviewToggled = Signal(bool)
    sigValuesChanged = Signal(list)
    sigSavePreprocData = Signal(object)
    sigClose = Signal(object)
    paramsWidgetClass = PreProcessParamsWidget
    
    def __init__(
            self, 
            isTimelapse=False, 
            isZstack=False, 
            isMultiPos=False, 
            df_metadata=None,
            addApplyButton=False,
            parent=None,
            hideOnClosing=False,
        ):
        super().__init__(parent=parent)
        
        self.setWindowTitle('Pre-processing recipe')
        
        self.cancel = True
        self.hideOnClosing = hideOnClosing
        
        mainLayout = QVBoxLayout()
        
        keepInputDataTypeLayout = QHBoxLayout()
        self.keepInputDataTypeToggle = widgets.Toggle()
        self.keepInputDataTypeToggle.setChecked(True)
        self.keepInputDataTypeToggle.toggled.connect(self.emitValuesChanged)

        keepInputDataTypeLayout.addStretch(1)
        keepInputDataTypeLayout.addWidget(QLabel('Keep input data type: '))
        keepInputDataTypeLayout.addWidget(self.keepInputDataTypeToggle)
        keepInputDataTypeInfoButton = widgets.infoPushButton()
        keepInputDataTypeLayout.addWidget(keepInputDataTypeInfoButton)
        keepInputDataTypeInfoButton.clicked.connect(
            self.showInfoKeepInputDataType
        )
        self.keepInputDataTypeLayout = keepInputDataTypeLayout
        
        self.preProcessParamsWidget = self.paramsWidgetClass(
            df_metadata=df_metadata, 
            addApplyButton=addApplyButton, 
            parent=self
        )
        self.preProcessParamsWidget.groupbox.setCheckable(False)
        
        buttonsLayout = QGridLayout() # self.preProcessParamsWidget.buttonsLayout
        self.buttonsLayout = buttonsLayout
        self.previewCheckbox = QCheckBox('Preview')
        buttonsLayout.addWidget(self.previewCheckbox, 0, 0)
        
        # Relocate buttons of PreProcessParamsWidget to this dialog
        pPPWBL = self.preProcessParamsWidget.buttonsLayout
        loadRecipeButtIdx = pPPWBL.indexOf(
            self.preProcessParamsWidget.loadRecipeButton
        )
        self.loadRecipeButton = pPPWBL.takeAt(loadRecipeButtIdx).widget()
        buttonsLayout.addWidget(self.loadRecipeButton, 0, 1)
        
        saveRecipeButtIdx = pPPWBL.indexOf(
            self.preProcessParamsWidget.saveRecipeButton
        )
        self.saveRecipeButton = pPPWBL.takeAt(saveRecipeButtIdx).widget()
        buttonsLayout.addWidget(self.saveRecipeButton, 1, 1)
        
        loadLastRecipeButtIdx = pPPWBL.indexOf(
            self.preProcessParamsWidget.loadLastRecipeButton
        )
        self.loadLastRecipeButton = pPPWBL.takeAt(loadLastRecipeButtIdx).widget()
        buttonsLayout.addWidget(self.loadLastRecipeButton, 1, 0)
        
        self.loadLastRecipeButton.hide()
        
        # self.cancelButton = widgets.cancelPushButton('Cancel')
        # buttonsLayout.insertWidget(2, self.cancelButton)
        # buttonsLayout.insertSpacing(3, 20)
        
        self.allButtons = [
            self.previewCheckbox,
            self.loadRecipeButton,
            self.saveRecipeButton,
        ]
        col = 3
        row = 0
        self.applyCurrentFrameButton = widgets.okPushButton(
            'Apply to displayed image'
        )
        buttonsLayout.addWidget(self.applyCurrentFrameButton, row, col)
        self.applyCurrentFrameButton.clicked.connect(
            partial(self.apply, signal=self.sigApplyImage)
        )
        self.allButtons.append(self.applyCurrentFrameButton)
        
        infoLayout = QHBoxLayout()
        buttonsHeight = self.applyCurrentFrameButton.sizeHint().height()
        self.loadingCircle = widgets.LoadingCircleAnimation(
            size=buttonsHeight
        )
        sp = self.loadingCircle.sizePolicy()
        sp.setRetainSizeWhenHidden(True)
        self.loadingCircle.setSizePolicy(sp)
        self.loadingCircle.setVisible(False)
        infoLayout.addWidget(self.loadingCircle)
        
        self.infoLabel = QLabel(
            "<i>(Feel free to use Cell-ACDC while waiting)</i>"
        )
        sp = self.infoLabel.sizePolicy()
        sp.setRetainSizeWhenHidden(True)
        self.infoLabel.setSizePolicy(sp)
        self.infoLabel.hide()
        infoLayout.addWidget(self.infoLabel)
        
        buttonsLayout.addLayout(
            infoLayout, row+1, 0, 3, 2, 
            alignment=Qt.AlignBottom | Qt.AlignLeft
        )

        if isZstack:
            row += 1
            self.applyAllZslicesButton = widgets.threeDPushButton(
                'Apply to all z-slices of current image'
            )
            buttonsLayout.addWidget(self.applyAllZslicesButton, row, col)
            self.applyAllZslicesButton.clicked.connect(self.applyAllZslices)
            self.allButtons.append(self.applyAllZslicesButton)
        if isTimelapse:
            row += 1
            self.applyAllFramesButton = widgets.futurePushButton(
                'Apply to all frames'
            )
            buttonsLayout.addWidget(self.applyAllFramesButton, row, col)
            self.applyAllFramesButton.clicked.connect(self.applyAllFrames)
            self.allButtons.append(self.applyAllFramesButton)
        if isMultiPos:
            row += 1
            self.applyAllPosButton = widgets.futurePushButton(
                'Apply to all Positions'
            )
            buttonsLayout.addWidget(self.applyAllPosButton, row, col)
            self.applyAllPosButton.clicked.connect(
                partial(self.apply, signal=self.sigApplyAllPos)
            )
            self.allButtons.append(self.applyAllPosButton)

        row += 1
        self.savePreprocButton = widgets.savePushButton(
            'Save pre-processed data...'
        )
        buttonsLayout.addWidget(self.savePreprocButton, row, col)

        self.allButtons.append(self.savePreprocButton)
        self.savePreprocButton.clicked.connect(self.emitSignalSavePreprocData)
        
        self.previewCheckbox.toggled.connect(self.emitSigPreviewToggled)
        self.preProcessParamsWidget.sigValuesChanged.connect(
            self.emitValuesChanged
        )
        
        # self.cancelButton.clicked.connect(self.close)
        
        mainLayout.addLayout(keepInputDataTypeLayout)
        mainLayout.addSpacing(20)
        mainLayout.addWidget(self.preProcessParamsWidget)
        mainLayout.addLayout(buttonsLayout)
        self.mainLayout = mainLayout
        
        self.setLayout(mainLayout)

    def applyAllZslices(self, checked=False):
        # Preview needs to be turned off because we are computing on every 
        # z-slice 
        self.previewCheckbox.setChecked(False)
        self.apply(signal=self.sigApplyZstack)
    
    def applyAllFrames(self, checked=False):
        # Preview needs to be turned off because we are computing on all frames
        self.previewCheckbox.setChecked(False)
        self.apply(signal=self.sigApplyAllFrames)
    
    def emitSigPreviewToggled(self):
        self.sigPreviewToggled.emit(self.previewCheckbox.isChecked())

    def showInfoKeepInputDataType(self):
        txt = html_utils.paragraph("""
            If checked, the data type of the pre-processed data will be 
            the same as the input data type.<br><br>
            This is useful to avoid saving the pre-processed data as 
            floating-point numbers (e.g., 32-bit float) which might 
            increase the file size.<br><br>
            We <b>recommend keeping this option checked</b>.
        """)
        msg = widgets.myMessageBox(wrapText=False)
        msg.information(self, 'Keep input data type', txt)

    def emitSignalSavePreprocData(self):
        self.sigSavePreprocData.emit(self)
           
    def emitValuesChanged(self):
        recipe = self.recipe(warn=False)
        if recipe is None:
            return
        
        self.sigValuesChanged.emit(recipe)
    
    def setDisabled(self, disabled: bool):
        self.preProcessParamsWidget.setDisabled(disabled)
        self.loadingCircle.setVisible(disabled)
        self.infoLabel.setVisible(disabled)
        for button in self.allButtons:
            try:
                button.setDisabled(disabled)
            except RuntimeError as e:
                printl(traceback.format_exc())
                printl(f'Error: {e}')
                printl(f'Button: {button}')
    
    def apply(self, checked=False, signal: Signal=None):
        recipe = self.recipe()
        if recipe is None:
            return
        
        if signal is not None:
            signal.emit(recipe)
            
        if self.hideOnClosing:
            self.setDisabled(True)
            self.infoLabel.setText(
                f"{self.sender().text().replace('Apply', 'Applying')}...<br>"
                "<i>(Feel free to use Cell-ACDC while waiting)</i>"
            )
        else:
            self.ok_cb()
    
    def appliedFinished(self):
        self.setDisabled(False)
    
    def recipe(self, warn=True):
        recipe = self.preProcessParamsWidget.recipe(warn=warn)
        if recipe is None:
            return
        
        for step in recipe:
            step['keep_input_data_type'] = (
                self.keepInputDataTypeToggle.isChecked()
            )
        return recipe
    
    def recipeConfigPars(self):
        return self.preProcessParamsWidget.recipeConfigPars('acdc')

    def ok_cb(self):
        if self.hideOnClosing:
            self.hide()
            return

        self.cancel = False
        self.close()
    
    def close(self):
        super().close()
        self.sigClose.emit(self)

class PreProcessRecipeDialogUtil(PreProcessRecipeDialog):
    selectionLabel = 'Select channel(s) to pre-process:'

    def __init__(
            self,
            channel_names: Iterable[str],
            df_metadata=None,
            parent=None,
        ):
        self.cancel = True
        
        super().__init__(
            isTimelapse=False, 
            isZstack=False, 
            isMultiPos=False, 
            addApplyButton=False,
            df_metadata=df_metadata,
            parent=parent,
            hideOnClosing=False
        )
                
        self.listSelector = self.createListSelector(channel_names)
        
        self.mainLayout.insertWidget(0, self.listSelector)
        self.mainLayout.insertWidget(
            0, QLabel(self.selectionLabel)
        )
        self.mainLayout.insertSpacing(2, 10)
        self.mainLayout.insertWidget(2, widgets.QHLine())
        
        self.savePreprocButton.hide()
        self.previewCheckbox.hide()
        self.applyCurrentFrameButton.setText('Ok')
        
        buttonsLayout = self.preProcessParamsWidget.buttonsLayout
        
        saveRecipeButtonIndex = buttonsLayout.indexOf(
            self.preProcessParamsWidget.saveRecipeButton
        )        
        
        if saveRecipeButtonIndex == -1:
            return
        
        saveRecipeButtonItem = buttonsLayout.takeAt(saveRecipeButtonIndex)
        
        buttonsLayout.addItem(saveRecipeButtonItem, 0, 2)
    
    def createListSelector(self, names):
        selector = widgets.listWidget(
            isMultipleSelection=True, minimizeHeight=True
        )
        selector.addItems(names)
        selector.setCurrentRow(0)
        return selector

    def warnChannelSelectionEmpty(self):
        txt = html_utils.paragraph("""
            You did <b>not select any channel</b>.<br><br>
            <b>Channel selection cannot be empty</b>.<br><br>
            Thank you for your patience!
        """)
        msg = widgets.myMessageBox(wrapText=False)
        msg.warning(self, 'No channel selected', txt)
    
    def ok_cb(self):
        selectedChannelItems = self.listSelector.selectedIndexes()
        if not selectedChannelItems:
            self.warnChannelSelectionEmpty()
            return
        
        recipe = self.recipe()
        if recipe is None:
            return
        
        self.selectedRecipe = recipe
        self.selectedChannels = [item.data() for item in selectedChannelItems]
        
        self.cancel = False
        self.close()






# class ComboDelegate(QStyledItemDelegate):
#     def __init__(self, bad_values, parent=None):
#         super().__init__(parent)
#         self.bad_values = bad_values

#     def paint(self, painter, option, index):
#         text = index.data()
#         if text in self.bad_values:
#             option.palette.setColor(option.palette.Text, QColor("red"))
#         super().paint(painter, option, index)
        
class CombineChannelsSetupDialog(PreProcessRecipeDialog):
    sigApplyImage = Signal(dict, bool, str)
    sigApplyZstack = Signal(dict, bool, str)
    sigApplyAllFrames = Signal(dict, bool, str)
    sigApplyAllPos = Signal(dict, bool, str)
    sigValuesChanged = Signal()
    sigSaveAsSegmCheckboxToggled = Signal(bool)
    sigNumStepsChanged = Signal(int)

    
    # sigApplyAllZslices = Signal(dict, bool, str)
    # sigApplyAllFramesZslices = Signal(dict, bool, str)

    def __init__(
            self,
            channel_names,
            df_metadata=None,
            parent=None,
            hideOnClosing=False,
            isTimelapse=False,
            isZstack=False,
            isMultiPos=False,
            ):
        
        self.combineChannelsWidget = CombineChannelsWidget(channel_names, parent=self)
        self.warnExistingRecipeFile = self.combineChannelsWidget.warnExistingRecipeFile
        self.communicateSavingRecipeFinished = self.combineChannelsWidget.communicateSavingRecipeFinished
        self.saveRecipeUI = self.combineChannelsWidget.saveRecipeUI
        self.selectRecipeFilepath = self.combineChannelsWidget.selectRecipeFilepath
        
        super().__init__(
            isTimelapse=isTimelapse,
            isZstack=isZstack,
            isMultiPos=isMultiPos,
            df_metadata=df_metadata,
            parent=parent,
            hideOnClosing=hideOnClosing,
        )
        self.channel_names = channel_names
        self.combineChannelsWidget.sigValuesChangedCombineChannels.connect(
            self.emitValuesChangedSteps
        )
        self.combineChannelsWidget.sigNumStepsChanged.connect(
            self.emitNumStepsChanged
        )

        self.segm_blinked = False
        self.validFormula = True # allow empty formula
        self.forbiddenChannels = set() # channels that cannot be combined

        self.mainLayout.setSpacing(4)
    
        self.mainLayout.insertWidget(2, self.combineChannelsWidget)
        self.combineChannelsWidget.groupbox.setCheckable(False)
        self.combineChannelsWidget.groupbox.setTitle('Combine and manipulate channels and/or segmentation files')
        
        self.formulaEditWidget = FormulaEditWidget(
            parent=self, validator=self._validateFormula
        )
        self._updateFormulaVariableNames()
        self.formulaEditWidget.sigFormulaChanged.connect(self.formulaChanged)
        self.formulaEditWidget.setToolTip(
            'Enter a formula to combine the channels. For example '
            '"img1 + img2 * 0.5"'
        )
        self.mainLayout.insertWidget(3, self.formulaEditWidget)
        
        buttonsLayoutSaveGroup = QGridLayout()
        self.buttonsLayoutSaveGroup = buttonsLayoutSaveGroup
        
        row = 0
        col = 0
        loadRecipeButton = widgets.OpenFilePushButton('Load saved recipe')
        self.loadRecipeButtonComb = loadRecipeButton
        buttonsLayoutSaveGroup.addWidget(loadRecipeButton, row, col)
        self.loadRecipeButtonComb.clicked.connect(self.selectAndLoadRecipe)
        
        col += 1
        saveRecipeButton = widgets.savePushButton('Save current recipe')
        self.saveRecipeButtonComb = saveRecipeButton
        buttonsLayoutSaveGroup.addWidget(saveRecipeButton, row, col)
        saveRecipeButton.clicked.connect(self.saveRecipe)
        saveRecipeButton.setToolTip(
            'Save the current recipe to a file\n'
            f'Location: <b>{combine_channels_recipes_path}</b>'
        )
        
        col += 1
        loadLastRecipeButton = widgets.reloadPushButton('Load last recipe')
        self.loadLastRecipeButtonComb = loadLastRecipeButton
        buttonsLayoutSaveGroup.addWidget(loadLastRecipeButton, row, col)        
        self.mainLayout.addLayout(buttonsLayoutSaveGroup)
        loadLastRecipeButton.clicked.connect(self.loadLastRecipe)
        self.setLoadLastRecipe()
        
        loadLastRecipeButton.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        loadLastRecipeButton.customContextMenuRequested.connect(
            self._showLoadRecipeContextMenu
        )

        self.cancel = True

        self.setWindowTitle('Combine and manipulate channels and/or segmentation files')
        self.preProcessParamsWidget.hide()
        self.mainLayout.removeWidget(self.preProcessParamsWidget)

        self.savePreprocButton.setText('Save combined data...')
        
        
        tooltip = (
            'Save as a segmentation file, for example '
            'when combining a binary mask with a segmentation mask.'
            )
        label = QLabel('Save as segmentation:')
        self.saveAsSegmlabel = label
        label.setToolTip(tooltip)
        self.saveAsSegmCheckbox = widgets.Toggle()
        self.saveAsSegmCheckbox.setToolTip(tooltip)
        self.saveAsSegmCheckbox.setChecked(False)
        self.saveAsSegmCheckbox.setEnabled(False)
        self.saveAsSegmCheckbox.toggled.connect(self.emitSaveAsSegmCheckboxToggled)
        
        self.keepInputDataTypeLayout.insertWidget(0, label)
        self.keepInputDataTypeLayout.insertWidget(1, self.saveAsSegmCheckbox)

    def emitNumStepsChanged(self, numSteps):
        self.sigNumStepsChanged.emit(numSteps)

    def _validateFormula(self, formula):
        channels = {
            step['selector'].currentText()
            for step in self.combineChannelsWidget.stepsWidgets.values()
        }
        if self.forbiddenChannels.intersection(channels):
            return False, (
                'Channels that are forbidden are not allowed to be used!:\n'
                f'{self.forbiddenChannels}'
            )
        return self.formulaEditWidget.checkSymbolicValidity()

    def setLoadLastRecipe(self):
        filepath = self._lastRecipePath()
        if not os.path.exists(filepath):
            self.loadLastRecipeButtonComb.setEnabled(False)

    def returLoadSecondLastRecipe(self):
        filepath = self._secondLastRecipePath()
        if not os.path.exists(filepath):
            return False
        return True

    def _showLoadRecipeContextMenu(self, pos):
        menu = QMenu(self)
        action = menu.addAction('Load recipe from before the last one')
        action.triggered.connect(self.loadPreviousRecipe)
        action.setEnabled(self.returLoadSecondLastRecipe())
        menu.exec(self.loadLastRecipeButtonComb.mapToGlobal(pos))

    def loadPreviousRecipe(self):
        filepath = self._secondLastRecipePath()
        if not os.path.exists(filepath):
            return

        self.loadRecipe(filepath)

    def loadLastRecipe(self):
        filepath = self._lastRecipePath()
        if not os.path.exists(filepath):
            return
            
        self.loadRecipe(filepath)
        
    def saveLastRecipe(self):
        os.makedirs(combine_channels_recipes_path, exist_ok=True)
        filepath = self._lastRecipePath()

        same = False
        if os.path.exists(filepath):
            steps_curr = self._getSaveRecipyDict()
            with open(filepath, 'r') as f:
                steps_prev = json.load(f)
            same = self._recipesMatch(steps_curr, steps_prev)

        if same:
            return

        if os.path.exists(filepath):
            new_filename = self._secondLastRecipePath()
            if os.path.exists(new_filename):
                os.remove(new_filename)
            os.rename(filepath, new_filename)
        self.saveRecipe(filepath=filepath)


    def _recipesMatch(self, steps_curr, steps_prev):
        # Normalize current dict to strings for comparison with JSON-loaded dict
        def normalize(d):
            return {str(k): str(v) for k, v in d.items()}

        for raw_key in steps_curr:
            key = str(raw_key)
            if key not in steps_prev:
                return False
            if key in ('formula', 'keep_input_data_type', 'save_as_segm'):
                if str(steps_curr[raw_key]) != str(steps_prev[key]):
                    return False
            else:
                step_dict = normalize(steps_curr[raw_key])
                step_dict_prev = steps_prev[key]
                for key2, val2 in step_dict.items():
                    if key2 not in step_dict_prev:
                        return False
                    if val2 != str(step_dict_prev[key2]):
                        return False
        return True
        
    def _lastRecipePath(self):
        return os.path.join(combine_channels_recipes_path, '.last_combine_channels_recipe.json')
    
    def _secondLastRecipePath(self):
        return os.path.join(combine_channels_recipes_path, '.previous_combine_channels_recipe.json')
    
    def _getSaveRecipyDict(self):
        steps = self.combineChannelsWidget.steps() # already returns a copy
        formula = self.formulaEditWidget.text()
        steps['formula'] = formula
        steps['keep_input_data_type'] = self.keepInputDataTypeToggle.isChecked()
        steps['save_as_segm'] = self.saveAsSegmCheckbox.isChecked()
        return steps

    def getContent(self):
        """Return current dialog content as an in-memory recipe mapping."""
        return self._getSaveRecipyDict()

    def setContent(self, content):
        """Set dialog content from an in-memory recipe mapping."""
        self.keepInputDataTypeToggle.setChecked(
            bool(content['keep_input_data_type'])
        )
        self.saveAsSegmCheckbox.setChecked(bool(content['save_as_segm']))

        step_entries = []
        for key, value in content.items():
            if str(key) in ('formula', 'keep_input_data_type', 'save_as_segm'):
                continue
            step_n = int(key)
            step_entries.append((step_n, value))

        step_entries.sort(key=lambda x: x[0])
        keys_used = set()

        for step_n, step_data in step_entries:
            while step_n > len(self.combineChannelsWidget.stepsWidgets):
                self.combineChannelsWidget.addStep()

            step_widgets = self.combineChannelsWidget.stepsWidgets[step_n]

            channel = step_data['channel']
            if self.channel_names is not None:
                idx = step_widgets['selector'].findText(channel)
                if idx == -1:
                    step_widgets['selector'].addItem(channel)
                    blinker = qutils.QControlBlink(
                        step_widgets['selector'],
                        qparent=self
                    )
                    blinker.start()
                    step_widgets['selector'].blinker = blinker
                    self.forbiddenChannels.add(channel)

                step_widgets['selector'].setCurrentText(channel)

            step_widgets['name_edit'].setText(str(step_data['name']))
            step_widgets['binarize'].setCurrentText(str(step_data['binarize']))
            step_widgets['minValueSpinbox'].setValue(float(step_data['min_val']))
            step_widgets['maxValueSpinbox'].setValue(float(step_data['max_val']))
            keys_used.add(step_n)

        keys_present = set(range(1, len(self.combineChannelsWidget.stepsWidgets) + 1))
        extra_keys = sorted(keys_present - keys_used, reverse=True)
        for step_n in extra_keys:
            self.combineChannelsWidget.removeStep(step_n=step_n)

        self.formulaEditWidget.setText(str(content['formula']))

        if self.channel_names is not None:
            for step_widgets in self.combineChannelsWidget.stepsWidgets.values():
                combo = step_widgets['selector']
                for i in range(combo.count()):
                    item = combo.itemText(i)
                    if item in self.forbiddenChannels:
                        combo.setItemData(i, QColor('red'), Qt.ForegroundRole)
        
    def saveRecipe(self, dummy=None, filepath=None):
        os.makedirs(combine_channels_recipes_path, exist_ok=True)
        
        filepath_provided = filepath is not None
        if not filepath_provided:
            folder_content = myutils.listdir(combine_channels_recipes_path)
            num_recipes = len(folder_content)
            default_text = f'{num_recipes + 1}'
            proceed, filepath = self.saveRecipeUI(
                combine_channels_recipes_path, 
                '.json', 
                'Save recipe', 
                'combine_channels_recipe',
                'Insert a <b>filename</b> for the recipe:',
                default_text
            )
        
            if not proceed:
                return
            
        steps = self._getSaveRecipyDict()
        
        with open(filepath, 'w') as f:
            json.dump(steps, f, indent=2)
        
        if not filepath_provided:
            self.communicateSavingRecipeFinished(filepath)
    
    def selectAndLoadRecipe(self):
        filepath = self.selectRecipeFilepath(
            combine_channels_recipes_path, 
            'combine_channels_recipe', 'JSON', 'json'
        )
        if filepath is None:
            return

        self.loadRecipe(filepath)
        
    def loadRecipe(self, filepath):
        with open(filepath, 'r') as f:
            recipe = json.load(f)
        self.setContent(recipe)
        
    def _updateFormulaVariableNames(self):
        names = [
            stepWidgets['name_edit'].text()
            for stepWidgets in self.combineChannelsWidget.stepsWidgets.values()
        ]
        self.formulaEditWidget.setVariableNames(names)

    def formulaChanged(self, formula_str, is_valid):
        self.setButtonsEnabled(is_valid)
        self.validFormula = is_valid
        if is_valid:
            self.sigValuesChanged.emit()
    
    def setButtonsEnabled(self, enabled):
        for i in range(self.buttonsLayout.count()):
            item = self.buttonsLayout.itemAt(i)
            widget = item.widget()
            if widget is None:
                continue
            if isinstance(widget, QPushButton):
                label = widget.text().lower().rstrip().lstrip()
                if 'apply' in label or 'save' in label or 'ok' in label:
                    if enabled:
                        try:
                            widget.setEnabled(True)
                        except:
                            pass
                    else:
                        try:
                            widget.setDisabled(True)
                        except:
                            pass
                    
    
    def saveAsSegm(self):
        return self.saveAsSegmCheckbox.isChecked()
    
    def emitSaveAsSegmCheckboxToggled(self):
        if self.validFormula:
            self.sigSaveAsSegmCheckboxToggled.emit(self.saveAsSegm())
    
    def autoCheckSaveAsSegmCheckbox(self, dummy=None, return_bool=False):
        any_not_seg = False
        for step_n, step in self.combineChannelsWidget.steps().items():
            if self.channel_names is None and hasattr(self, 'curr_input_types'):
                idx = step_n - 1
                is_none = self.curr_input_types.get(idx, None) is None
                if is_none:
                    continue

                segm = isinstance(self.curr_input_types[idx], WfSegmDC)
                if not segm:
                    any_not_seg = True
                    break
                                
            else:
                channel = step['channel']
                if 'segm' not in channel:
                    any_not_seg = True
                    break
           
        if any_not_seg:
            self.saveAsSegmCheckbox.setChecked(False)
            self.saveAsSegmCheckbox.setEnabled(False)
        else:
            self.saveAsSegmCheckbox.setEnabled(True)
            if not self.segm_blinked:
                self.blinker = qutils.QControlBlink(
                    self.saveAsSegmCheckbox, 
                    qparent=self
                )
                self.blinker.start()
                self.segm_blinked = True
        
        if return_bool:
            return not any_not_seg

    def apply(self, checked=False, signal: Signal=None):
        steps = self.combineChannelsWidget.steps()
        formula = self.formulaEditWidget.text()
        keep_input_dtype = self.keepInputDataTypeToggle.isChecked()
        if not steps or not self.validFormula:
            return
        
        if signal is not None:
            try:
                signal.emit(steps, formula)
            except TypeError as err:
                signal.emit(steps, keep_input_dtype, formula)
            

        self.saveLastRecipe()
        if self.hideOnClosing:
            self.setDisabled(True)
            self.infoLabel.setText(
                f"{self.sender().text().replace('Apply', 'Applying')}...<br>"
                "<i>(Feel free to use Cell-ACDC while waiting)</i>"
            )
        else:
            self.ok_cb(saveLastRecipe=False)
    # Not needed anymore since now we funnel all changes to the formulaEditWidget, which then verifies the formula and
    # emits a signal via  formulaChangeda
    # def emitValuesChanged(self):
    #     if not self.validFormula:
    #         return
    #     self.sigValuesChanged.emit()
        
    def emitValuesChangedSteps(self):
        self.autoCheckSaveAsSegmCheckbox()
        self._updateFormulaVariableNames()

    def ok_cb(self, dummy=None, saveLastRecipe=True):
        if not self.validFormula:
            return
        
        if saveLastRecipe:
            self.saveLastRecipe()
            
        self.keepInputDataType = self.keepInputDataTypeToggle.isChecked()
        self.selectedSteps = self.combineChannelsWidget.steps()
        self.formula = self.formulaEditWidget.text()
        self.cancel = False
        if self.hideOnClosing:
            self.hide()
        else:
            self.close()

class CombineChannelsSetupDialogUtil(CombineChannelsSetupDialog):
    def __init__(
            self,
            channel_names,
            df_metadata=None,
            parent=None,
        ):

        super().__init__(
            channel_names,
            parent=parent,
            df_metadata=df_metadata
            )
        
        # add int input for number of workers

        
        self.mainLayout.addSpacing(20)

        qutils.hide_and_delete_layout(self.buttonsLayout)
        buttonsLayout = widgets.CancelOkButtonsLayout()
        self.buttonsLayout = buttonsLayout
        buttonsLayout.okButton.clicked.connect(self.ok_cb)
        buttonsLayout.cancelButton.clicked.connect(self.close)

        self.mainLayout.addLayout(buttonsLayout)
        
        self.nThreadsSpinBox = QSpinBox()
        self.nThreadsSpinBox.setMinimum(1)
        self.nThreadsSpinBox.setValue(4)
        self.nThreadsSpinBox.setToolTip("Number of threads to use for processing")
        self.mainLayout.addWidget(QLabel("Number of threads:"))
        self.mainLayout.addWidget(self.nThreadsSpinBox)

class CombineChannelsSetupDialogGUI(CombineChannelsSetupDialog):
    def __init__(
            self,
            channel_names: Iterable[str],
            df_metadata=None,
            isTimelapse=False,
            isZstack=False,
            isMultiPos=False,
            parent=None,
            hideOnClosing=False
        ):        
        super().__init__(
            channel_names,
            df_metadata=df_metadata,
            isTimelapse=isTimelapse, 
            isZstack=isZstack, 
            isMultiPos=isMultiPos, 
            parent=parent,
            hideOnClosing=hideOnClosing,
        )

        # remove the preprocess buttons, we use the comb version of them
        qutils.delete_widget(self.loadLastRecipeButton)
        qutils.delete_widget(self.saveRecipeButton)
        qutils.delete_widget(self.loadRecipeButton)

        # self.allButtons.remove(self.loadLastRecipeButton)
        self.allButtons.remove(self.saveRecipeButton)
        self.allButtons.remove(self.loadRecipeButton)

        self.previewCheckbox.setChecked(True)
        self.saveAsSegmlabel.setText('Save and view as segmentation')
    
    def steps(self, return_keepInputDataType=False):
        steps = self.combineChannelsWidget.steps()
        formula = self.formulaEditWidget.text()
        # if not return_keepInputDataType:
        #     return steps, formula
        
        keep_input_dtype = self.keepInputDataTypeToggle.isChecked()
        return steps, keep_input_dtype, formula

class QCropTrangeTool(QBaseDialog):
    sigClose = Signal()
    sigTvalueChanged = Signal(int)
    sigReset = Signal()
    sigCrop = Signal(int, int)

    def __init__(
            self, SizeT, 
            cropButtonText='Apply crop', 
            parent=None, 
            addDoNotShowAgain=False, 
            title='Select frames range'
        ):
        super().__init__(parent)

        self.cancel = True

        _window_stacking.set_window_flags_on_top(self, Qt.Tool)

        self.SizeT = SizeT
        self.numDigits = len(str(self.SizeT))

        self.setWindowTitle(title)

        layout = QGridLayout()
        buttonsLayout = QHBoxLayout()

        self.startFrameScrollbar = widgets.sliderWithSpinBox(
            spinbox_loc='left', 
            maximum_on_label=SizeT
        )
        self.startFrameScrollbar.setMaximum(SizeT, including_spinbox=True)
        self.startFrameScrollbar.setMinimum(1, including_spinbox=True)

        self.endFrameScrollbar = widgets.sliderWithSpinBox(
            spinbox_loc='left', 
            maximum_on_label=SizeT
        )
        self.endFrameScrollbar.setMaximum(SizeT, including_spinbox=True)
        self.endFrameScrollbar.setMinimum(1, including_spinbox=True)
        self.endFrameScrollbar.setValue(SizeT)

        cancelButton = widgets.cancelPushButton('Cancel')
        cropButton = widgets.okPushButton(cropButtonText)
        buttonsLayout.addWidget(cropButton)
        buttonsLayout.addWidget(cancelButton)

        row = 0
        layout.addWidget(
            QLabel('Start frame n.  '), row, 0, alignment=Qt.AlignRight
        )
        layout.addWidget(self.startFrameScrollbar, row, 2)

        row += 1
        layout.setRowStretch(row, 5)
        layout.addItem(QSpacerItem(10, 10), row, 0)

        row += 1
        layout.addWidget(
            QLabel('Stop frame n. '), row, 0, alignment=Qt.AlignRight
        )
        layout.addWidget(self.endFrameScrollbar, row, 2)

        row += 1
        if addDoNotShowAgain:
            self.doNotShowAgainCheckbox = QCheckBox('Do not ask again')
            layout.addWidget(
                self.doNotShowAgainCheckbox, row, 2, alignment=Qt.AlignLeft
            )
            row += 1

        layout.addItem(QSpacerItem(10, 20), row, 0)
        layout.addLayout(buttonsLayout, row+1, 2, alignment=Qt.AlignRight)

        layout.setColumnStretch(0, 0)
        layout.setColumnStretch(1, 0)
        layout.setColumnStretch(2, 10)

        self.setLayout(layout)

        # resetButton.clicked.connect(self.emitReset)
        cropButton.clicked.connect(self.emitCrop)
        cancelButton.clicked.connect(self.close)
        self.startFrameScrollbar.sigValueChange.connect(self.TvalueChanged)
        self.endFrameScrollbar.sigValueChange.connect(self.TvalueChanged)

    def emitReset(self):
        self.sigReset.emit()

    def emitCrop(self):
        self.cancel = False
        low_z = self.startFrameScrollbar.value() - 1
        high_z = self.endFrameScrollbar.value() - 1
        self.sigCrop.emit(low_z, high_z)
        self.close()

    def updateScrollbars(self, start_frame_i, lower_frame_i):
        self.startFrameScrollbar.setValue(start_frame_i + 1)
        self.endFrameScrollbar.setValue(lower_frame_i + 1)

    def TvalueChanged(self, value):
        frame_i = value - 1
        self.sigTvalueChanged.emit(frame_i)

    def showEvent(self, event):
        self.resize(int(self.width()*2.0), self.height())

    def closeEvent(self, event):
        super().closeEvent(event)
        self.sigClose.emit()

class QTreeDialog(QBaseDialog):
    def __init__(
            self, 
            items: List[Tuple[str]], 
            headerLabels: List[str]=None,
            parent=None, 
            infoText='Select item',
            title='Select item',
            path_to_browse=None,
            additional_buttons=None,
            cancelButtonText=None,
        ):
        self.cancel = True
        super().__init__(parent)
        
        self.setWindowTitle(title)
        
        mainLayout = QVBoxLayout()
        
        infoLabel = QLabel(html_utils.paragraph(infoText))
        
        self.treeWidget = widgets.TreeWidget()
        if headerLabels is not None:
            self.treeWidget.setHeaderLabels(headerLabels)
        else:
            self.treeWidget.setHeaderHidden(True)
        
        for row, texts in enumerate(items):
            item = widgets.TreeWidgetItem(self.treeWidget)
            for i, text in enumerate(texts):
                item.setText(i, text)
            self.treeWidget.addTopLevelItem(item)
        
        self.treeWidget.resizeColumnToContents(0)
        self.treeWidget.resizeColumnToContents(1)
        
        # self.treeWidget.header().setStretchLastSection(False)
        
        buttonsLayout = widgets.CancelOkButtonsLayout()
        if cancelButtonText is not None:
            buttonsLayout.cancelButton.setText(cancelButtonText)
        buttonsLayout.okButton.setEnabled(
            self.treeWidget.currentItem() is not None
        )
        self.treeWidget.currentItemChanged.connect(
            lambda current, previous: buttonsLayout.okButton.setEnabled(
                current is not None
            )
        )
        
        if path_to_browse is not None:
            browseButton = widgets.showInFileManagerButton(
                setDefaultText=True
            )
            browseButton.setPathToBrowse(path_to_browse)
            buttonsLayout.insertWidget(3, browseButton)

        if additional_buttons is not None:
            for btn in additional_buttons:
                buttonsLayout.insertWidget(3, btn)

        buttonsLayout.okButton.clicked.connect(self.ok_cb)
        buttonsLayout.cancelButton.clicked.connect(self.close)
        
        mainLayout.addWidget(infoLabel)
        mainLayout.addWidget(self.treeWidget)
        mainLayout.addSpacing(20)
        mainLayout.addLayout(buttonsLayout)
        
        self.setLayout(mainLayout)
    
    def show(self, block=False):
        w = self.sizeHint().width()
        h = self.sizeHint().height()
        self.resize(int(w*1.3), h)
        super().show(block=block)
    
    def ok_cb(self):
        self.clickedButton = self.sender()
        self.cancel = False
        self.selectedItem = self.treeWidget.currentItem()
        self.selectedText = self.selectedItem.text(0)
        self.close()

MODULES_TYPES = Literal['Dataprep', 'Segm&Track', 'GUI', 'Utility']

class SelectFoldersToAnalyse(QBaseDialog):
    def __init__(
            self, parent=None, 
            preSelectedPaths=None, 
            onlyExpPaths=False, 
            scanFolderTree=True,
            instructionsText='Select experiment folders to analyse',
            askSelectPosFolders=False,
            title='Select experiments to analyse',
            callingModule: MODULES_TYPES='Segm&Track',
        ):
        super().__init__(parent)
        
        self.cancel = True
        self.onlyExpPaths = onlyExpPaths
        self.setWindowTitle(title)
        self.scanTree = scanFolderTree
        self.askSelectPosFolders = askSelectPosFolders
        self.callingModule = callingModule
        
        mainLayout = QVBoxLayout()
        
        instructionsText = html_utils.paragraph(
            f'{instructionsText}<br><br>'
            'Drag and drop folders or click on <code>Add folder</code> button to '
            '<b>add</b> as many <b>folders</b> '
            'as needed.<br>', font_size='14px'
        )
        instructionsLabel = QLabel(instructionsText)
        instructionsLabel.setAlignment(Qt.AlignCenter)
        
        infoText = html_utils.paragraph(            
            'A <b>valid folder</b> is either a <b>Position</b> folder, '
            'or an <b>experiment folder</b> (containing Position_n folders),<br>'
            'or any folder that contains <b>multiple experiment folders</b>.<br><br>'
            
            'In the last case, Cell-ACDC will automatically scan the entire tree of '
            'sub-directories<br>'
            'and will add all experiments having the right folder structure.<br>',
            font_size='12px'
        )
        infoLabel = QLabel(infoText)
        infoLabel.setAlignment(Qt.AlignCenter)
        
        self.listWidget = widgets.listWidget()
        self.listWidget.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection
        )
        if preSelectedPaths is not None:
            self.listWidget.addItems(preSelectedPaths)
        
        buttonsLayout = widgets.CancelOkButtonsLayout()

        delButton = widgets.delPushButton('Remove selected path(s)')
        browseButton = widgets.browseFileButton(
            'Add folder...', openFolder=True, 
            start_dir=myutils.getMostRecentPath()
        )
        recentPathsButton = widgets.PushButton('Add from recent paths...')
        recentPathsButton.setIcon(QIcon(':open_file.svg'))
        recentPathsButton.setToolTip(
            'Select one or more existing folders from recent paths.'
        )
        buttonsLayout.insertWidget(3, recentPathsButton)
        buttonsLayout.insertWidget(4, delButton)
        buttonsLayout.insertWidget(5, browseButton)
        
        buttonsLayout.okButton.clicked.connect(self.ok_cb)
        browseButton.sigPathSelected.connect(self.addFolderPath)
        recentPathsButton.clicked.connect(self.addFromRecentPaths)
        delButton.clicked.connect(self.removePaths)
        buttonsLayout.cancelButton.clicked.connect(self.close)
        
        mainLayout.addWidget(instructionsLabel)
        mainLayout.addWidget(infoLabel)
        mainLayout.addWidget(self.listWidget)
        
        mainLayout.addSpacing(20)
        mainLayout.addLayout(buttonsLayout)
        mainLayout.setStretch(0, 0)
        mainLayout.setStretch(1, 0)
        mainLayout.setStretch(2, 1)
        mainLayout.setStretch(3, 0)
        
        self.setLayout(mainLayout)
        
        self.setAcceptDrops(True)
        
        self.setFont(fonts.font)
    
    def dragEnterEvent(self, event):
        event.acceptProposedAction()
    
    def dropEvent(self, event):
        event.setDropAction(Qt.CopyAction)
        for url in event.mimeData().urls():
            dropped_path = url.toLocalFile()
            if os.path.isfile(dropped_path):
                dropped_path = os.path.dirname(dropped_path)
            
            QTimer.singleShot(50, partial(self.addFolderPath, dropped_path))
    
    def pathsList(self):
        return [
            self.listWidget.item(i).text().replace('\\', '/') 
            for i in range(self.listWidget.count())
        ]
    
    def expFolderToPosFoldernamesMapper(self):
        expPathsPosFoldernamesMapper = defaultdict(set)
        for selectedPath in self.pathsList():
            pos_foldernames = myutils.get_pos_foldernames(
                selectedPath, check_if_is_sub_folder=True
            )
            if not pos_foldernames: 
                images_path = myutils.get_images_folderpath(selectedPath)
                expPathsPosFoldernamesMapper[selectedPath].add('')
            else:
                expPath = load.get_exp_path(selectedPath)
                expPathsPosFoldernamesMapper[expPath].update(pos_foldernames)
        
        expPathsPosFoldernamesMapper = {
            expPath: natsorted(pos_foldernames) 
            for expPath, pos_foldernames in expPathsPosFoldernamesMapper.items()
        }
        return expPathsPosFoldernamesMapper
    
    def ok_cb(self):
        #verify all selected folders have Images folder:
        faultyFolders = []
        for path, selected_pos in self.expFolderToPosFoldernamesMapper().items():
            if selected_pos == ['']:
                images_path = myutils.get_images_folderpath(path)
                if images_path is None or not os.path.exists(images_path):
                    faultyFolders.append(path)
                    
            else:
                for pos in selected_pos:
                    pos_path = os.path.join(path, pos)
                    images_path = myutils.get_images_folderpath(pos_path)
                    if images_path is None or not os.path.exists(images_path):
                        faultyFolders.append(pos_path)
        
        if faultyFolders:
            self.warnNoAllValid(faultyFolders)
            return
            
        self.paths = self.pathsList()
        self.selectedExpFolderToPosFoldernamesMapper = (
            self.expFolderToPosFoldernamesMapper()
        )
        if not self.selectedExpFolderToPosFoldernamesMapper:
            self.warnEmptySelection()
            return
        self.cancel = False
        self.close()
        
    def warnNoAllValid(self, faultyFolders=None):
        msg = widgets.myMessageBox(wrapText=False)
        txt = html_utils.paragraph(f"""
            Some of the selected folders (see below) do not contain an Images folder.<br><br>
            Please, make sure to select Position folders, the Images folder inside Position folders, or any folder containing Position folders as sub-directories.<br><br>
            Thank you for your patience!<br><br>
            Selected folders:
            <ul>
                {''.join(f'<li>{folder}</li>' for folder in faultyFolders)}
            </ul>
        """)
        msg.warning(
            self, 'Some folders are not valid', txt
        )
    
    def warnEmptySelection(self):
        msg = widgets.myMessageBox(wrapText=False)
        txt = html_utils.paragraph("""
            No folder was selected.<br><br>
            """)
        msg.warning(
            self, 'No folder selected', txt
        )
    
    def warnNoValidPathsFound(self, selected_path):
        msg = widgets.myMessageBox(wrapText=False)
        txt = html_utils.paragraph("""
            The selected path (see below) <b>does not contain any valid folder.</b><br><br>
            Please, make sure to select a Position folder, the Images folder 
            inside a Position folder, or any folder containing a Position folder 
            as a sub-directory.<br><br>
            Thank you for your patience!<br><br>
            Selected path:
        """)
        msg.warning(
            self, 'Training workflow generated', txt, 
            commands=(f'{selected_path}',),
            path_to_browse=selected_path
        )
    
    def warnNoValidExpPaths(self, selected_path):
        msg = widgets.myMessageBox(wrapText=False)
        txt = html_utils.paragraph("""
            The selected folder does 
            <b>not contain any valid experiment folders</b>.
        """)
        command = selected_path.replace('\\', os.sep)
        command = selected_path.replace('/', os.sep)
        msg.warning(
            self, 'No valid folders found', txt,
            commands=(command,), 
            path_to_browse=selected_path
        )
    
    def parse_select_from_exp_paths(
            self, exp_paths: dict[os.PathLike, Iterable[str]]
        ):
        if not self.askSelectPosFolders:
            return list(exp_paths.keys())
        
        paths = []
        doNotAskAgain = False
        for exp_path, pos_foldernames in exp_paths.items():
            if len(pos_foldernames) == 1:
                paths.append(exp_path)
                continue
            
            if doNotAskAgain:
                for pos in pos_foldernames:
                    paths.append(os.path.join(exp_path, pos))
                continue
            
            informativeText = html_utils.paragraph(
                'The following experiment folder<br><br>'
                f'<code>{exp_path}</code><br><br>'
                'contains multiple Position folders.<br><br>'
                'Please, select which Position folder(s) you want to analyse:<br>'
            )
            select_folder = load.select_exp_folder()
            if self.callingModule == 'Utility':
                values = select_folder.get_values_acdc_and_spotmax(exp_path)
            else:
                values = select_folder.get_values_dataprep(exp_path)
            select_folder.QtPrompt(
                self, values, toggleMulti=True, 
                informativeText=informativeText,
                selectedValues=values, 
                addDoNotAskAgain=True
            )
            if select_folder.cancel:
                return
            
            if select_folder.doNotAskAgain:
                doNotAskAgain = True
                for pos in pos_foldernames:
                    paths.append(os.path.join(exp_path, pos))
                continue
            
            for pos in select_folder.selected_pos:
                paths.append(os.path.join(exp_path, pos))
                
        return paths
    
    def addFolderPath(self, selected_path):
        myutils.addToRecentPaths(selected_path)
        
        folder_type = myutils.determine_folder_type(selected_path)     
        is_pos_folder, is_images_folder, folder_path = folder_type
        if is_pos_folder:
            paths = [selected_path]
        elif is_images_folder:
            paths = [os.path.dirname(selected_path) if selected_path.endswith('Images') else selected_path]
        elif self.scanTree:
            print(f'Scanning selected folder "{selected_path}"...')
            exp_paths = path.get_posfolderpaths_walk(selected_path)
            if not exp_paths:
                self.warnNoValidExpPaths(selected_path)
                return
            
            paths = self.parse_select_from_exp_paths(exp_paths)
            if paths is None:
                return
        else:
            paths = [selected_path]
        
        if not paths:
            self.warnNoValidPathsFound(selected_path)
        
        for selectedPath in paths:
            if self.onlyExpPaths:
                selectedPath = load.get_exp_path(selectedPath)
            
            selectedPath = selectedPath.replace('\\', '/')
            if selectedPath in self.pathsList():
                print(
                    f'[WARNING]: The following path was already selected: '
                    f'"{selectedPath}"'
                )
                continue
                
            self.listWidget.addItem(selectedPath)

    def addFromRecentPaths(self):
        """Open a multi-select dialog containing existing recent folders."""
        recent_paths, dates = myutils.get_recent_paths()
        if not recent_paths:
            return
        
        self.recentPathsDialog = SearchableListboxDialog(
            recent_paths,
            title='Add from recent paths',
            searchLineEditText='Search recent paths (Ctrl+click to select multiple)...',
            parent=self,
            multiSelection=True,
            dates=dates,
        )
        self.recentPathsDialog.sigOk.connect(
            self.addRecentFolderPaths
        )
        self.recentPathsDialog.show()

    def addRecentFolderPaths(self, selected_paths):
        """Add selected recent folders through the standard validation path."""
        for selected_path in selected_paths:
            self.addFolderPath(selected_path)
    
    def removePaths(self):
        for item in self.listWidget.selectedItems():
            row = self.listWidget.row(item)
            self.listWidget.takeItem(row)

class OverlayLabelsAppearanceDialog(QBaseDialog):
    sigValuesChanged = Signal(object)
    
    def __init__(self, scatterPlotItem: pg.ScatterPlotItem=None, parent=None):
        super().__init__(parent)
        
        self.cancel = True
        
        self.setWindowTitle('Overlay contours appearance properties')

        mainLayout = QVBoxLayout()
        
        formLayout = widgets.FormLayout()
        
        row = -1
        
        row += 1
        self.colorButton = widgets.myColorButton(color=(255, 0, 0))
        self.colorButton.clicked.disconnect()
        self.colorButton.clicked.connect(self.selectColor)
        self.colorButton.setCursor(Qt.PointingHandCursor)
        self.colorWidget = widgets.formWidget(
            self.colorButton, addInfoButton=False, stretchWidget=False,
            labelTextLeft='Symbol color: ', parent=self, 
            widgetAlignment='left'
        )
        if scatterPlotItem is not None:
            pen = scatterPlotItem.opts['pen']
            color = pen.color()
            self.colorButton.setColor(color)
        formLayout.addFormWidget(self.colorWidget, row=row)
        
        row += 1
        self.penWidthSpinBox = widgets.SpinBox()
        self.penWidthSpinBox.setMinimum(0)
        self.penWidthSpinBox.setValue(2)

        self.penWidthWidget = widgets.formWidget(
            self.penWidthSpinBox, addInfoButton=False, stretchWidget=False,
            labelTextLeft='Symbol weight: ', parent=self, 
            widgetAlignment='left'
        )
        if scatterPlotItem is not None:
            pen = scatterPlotItem.opts['pen']
            width = pen.width()
            self.penWidthSpinBox.setValue(width)
        formLayout.addFormWidget(self.penWidthWidget, row=row)
        
        row += 1
        self.opacitySlider = widgets.sliderWithSpinBox(
            isFloat=True, normalize=True
        )
        self.opacitySlider.setMinimum(0)
        self.opacitySlider.setMaximum(100)
        self.opacitySlider.setValue(0.8)

        self.opacityWidget = widgets.formWidget(
            self.opacitySlider, addInfoButton=False, stretchWidget=True,
            labelTextLeft='Symbol opacity: ', parent=self
        )
        if scatterPlotItem is not None:
            brush = scatterPlotItem.opts['brush']
            alpha = brush.color().alpha()
            opacity = alpha/255
            self.opacitySlider.setValue(opacity)
        formLayout.addFormWidget(self.opacityWidget, row=row)
        
        buttonsLayout = widgets.CancelOkButtonsLayout()
        
        buttonsLayout.okButton.clicked.connect(self.ok_cb)
        buttonsLayout.cancelButton.clicked.connect(self.close)
        
        mainLayout.addLayout(formLayout)
        mainLayout.addSpacing(20)
        mainLayout.addLayout(buttonsLayout)
        
        self.setLayout(mainLayout)
    
    def selectColor(self):
        color = self.colorButton.color()
        self.colorButton.origColor = color
        self.colorButton.colorDialog.setCurrentColor(color)
        _window_stacking.set_window_flags_on_top(
            self.colorButton.colorDialog, Qt.Window, parent=self
        )
        self.colorButton.colorDialog.open()
        w = self.width()
        left = self.pos().x()
        colorDialogTop = self.colorButton.colorDialog.pos().y()
        self.colorButton.colorDialog.move(w+left+10, colorDialogTop)
    
    def getBrush(self):
        r, g, b, _ = self.colorButton.color().getRgb()
        alpha = round(self.opacitySlider.value()*255)
        brushColor = (r, g, b, alpha)
        brush = pg.mkBrush(brushColor)
        return brush
    
    def getPen(self):
        color = self.colorButton.color()
        penWidth = self.penWidthSpinBox.value()
        if penWidth == 0:
            return
        
        pen = pg.mkPen(color, width=penWidth)
        return pen
    
    def ok_cb(self):
        self.cancel = False
        self.properties = {
            'brush': self.getBrush(),
            'pen': self.getPen()
        }
        self.close()

class AutoSaveIntervalDialog(QBaseDialog):
    sigValueChanged = Signal(float, str)
    
    def __init__(self, parent=None):
        super().__init__(parent)
        
        self.cancel = True
        
        self.setWindowTitle('Change autosave interval')

        mainLayout = QVBoxLayout()
        
        self.autoSaveIntervalWidget = (
            widgets.AutoSaveIntervalWidget(parent=self)
        )
        
        mainLayout.addWidget(QLabel('Autosave interval:'))
        mainLayout.addWidget(self.autoSaveIntervalWidget)
        
        buttonsLayout = widgets.CancelOkButtonsLayout()
        
        buttonsLayout.okButton.clicked.connect(self.ok_cb)
        buttonsLayout.cancelButton.clicked.connect(self.close)
        
        mainLayout.addSpacing(20)
        mainLayout.addLayout(buttonsLayout)
        
        self.setLayout(mainLayout)
    
    def setValues(self, autoSaveIntevalValue, autoSaveIntervalUnit):
        self.autoSaveIntervalWidget.spinbox.setValue(autoSaveIntevalValue)
        self.autoSaveIntervalWidget.unitCombobox.setCurrentText(
            autoSaveIntervalUnit
        )
    
    def sizeHint(self):
        defaultWidth = super().sizeHint().width()
        defaultHeight = super().sizeHint().height()
        return QSize(defaultWidth*2, defaultHeight)
    
    def ok_cb(self):
        self.cancel = False
        self.sigValueChanged.emit(
            self.autoSaveIntervalWidget.spinbox.value(), 
            self.autoSaveIntervalWidget.unitCombobox.currentText()
        )
        self.close()

class TestSegmModelInitalDialog(QBaseDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        
        self.cancel = True
        
        mainLayout = QVBoxLayout()
        entriesLayout = widgets.FormLayout()
        
        row = 0
        self.startFrameNumberSpinbox = widgets.SpinBox()
        self.startFrameNumberSpinbox.setMinimum(1)
        
        self.startFrameNumberFormWidget = widgets.formWidget(
            self.startFrameNumberSpinbox, 
            labelTextLeft='Start frame number',
            addActivateCheckbox=True
        )
        entriesLayout.addFormWidget(self.startFrameNumberFormWidget, row=row)
        
        row += 1
        self.stopFrameNumberSpinbox = widgets.SpinBox()
        self.stopFrameNumberSpinbox.setMinimum(1)
        
        self.stopFrameNumberFormWidget = widgets.formWidget(
            self.stopFrameNumberSpinbox, 
            labelTextLeft='Stop frame number',
            addActivateCheckbox=True
        )
        entriesLayout.addFormWidget(self.stopFrameNumberFormWidget, row=row)
        
        row += 1
        self.startZsliceNumberSpinbox = widgets.SpinBox()
        self.startZsliceNumberSpinbox.setMinimum(1)
        
        self.startZsliceNumberFormWidget = widgets.formWidget(
            self.startZsliceNumberSpinbox, 
            labelTextLeft='Start z-slice number',
            addActivateCheckbox=True
        )
        entriesLayout.addFormWidget(self.startZsliceNumberFormWidget, row=row)
        
        row += 1
        self.stopZsliceNumberSpinbox = widgets.SpinBox()
        self.stopZsliceNumberSpinbox.setMinimum(1)
        
        self.stopZsliceNumberFormWidget = widgets.formWidget(
            self.stopZsliceNumberSpinbox, 
            labelTextLeft='Stop z-slice number',
            addActivateCheckbox=True
        )
        entriesLayout.addFormWidget(self.stopZsliceNumberFormWidget, row=row)
        
        row += 1
        
        self.isTimelapseToggleFormWidget = widgets.formWidget(
            widgets.Toggle(), 
            labelTextLeft='Is timelapse?',
            stretchWidget=False,
            valueGetterName='isChecked'
        )
        entriesLayout.addFormWidget(self.isTimelapseToggleFormWidget, row=row)
        
        
        # self.stopFrameNumberSpinbox
        # self.startZsliceNumberSpinbox
        # self.stopZsliceNumberSpinbox
        # self.isTimelapseToggle
        
        buttonsLayout = widgets.CancelOkButtonsLayout()

        buttonsLayout.okButton.clicked.connect(self.ok_cb)
        buttonsLayout.cancelButton.clicked.connect(self.close)
        
        mainLayout.addLayout(entriesLayout)
        mainLayout.addSpacing(20)
        mainLayout.addLayout(buttonsLayout)
        
        self.setLayout(mainLayout)
    
    def ok_cb(self):
        self.cancel = False
        
        self.start_frame_n = self.startFrameNumberFormWidget.value()
        self.stop_frame_n = self.stopFrameNumberFormWidget.value()
        self.start_z_slice_n = self.startZsliceNumberFormWidget.value()
        self.stop_z_slice_n = self.stopZsliceNumberFormWidget.value()
        self.is_timelapse = self.isTimelapseToggleFormWidget.value()
        
        self.close()
        
        
class AnnotateObjTrackSettingsDialog(QBaseDialog):
    sigValuesChanged = Signal(dict)
    
    def __init__(self, settings: dict, parent=None):
        super().__init__(parent)
        self.cancel = True

        self.setWindowTitle('Annotate object track settings')

        mainLayout = QVBoxLayout()
        formLayout = widgets.FormLayout()

        row = 0
        lengthInfoTxt = html_utils.paragraph(
            'Number of past frames to include when drawing each cell track. '
            'Higher values show longer history and can add visual clutter.'
        )
        self.lengthSpinBox = widgets.SpinBox()
        self.lengthSpinBox.setMinimum(1)
        self.lengthSpinBox.setMaximum(999)
        self.lengthWidget = widgets.formWidget(
            self.lengthSpinBox,
            labelTextLeft='Track length (frames): ',
            parent=self,
            stretchWidget=False,
            addInfoButton=True,
            infoTxt=lengthInfoTxt,
        )
        formLayout.addFormWidget(self.lengthWidget, row=row)

        row += 1
        colorInfoTxt = html_utils.paragraph(
            'RGB color used for cell movement tracks. '
            'This affects both line color and fade rendering.'
        )
        self.colorButton = widgets.myColorButton(color=tuple(settings['color']))
        try:
            self.colorButton.clicked.disconnect()
        except TypeError:
            pass
        self.colorButton.clicked.connect(self.selectColor)
        self.colorWidget = widgets.formWidget(
            self.colorButton,
            labelTextLeft='Track color: ',
            parent=self,
            stretchWidget=False,
            addInfoButton=True,
            infoTxt=colorInfoTxt,
        )
        formLayout.addFormWidget(self.colorWidget, row=row)

        row += 1
        fadeInfoTxt = html_utils.paragraph(
            'Number of track segments over which fading out is applied. '
            'Lower values create a longer "full boldness" trail.'
        )
        self.nFadeSpinBox = widgets.SpinBox()
        self.nFadeSpinBox.setMinimum(1)
        self.nFadeSpinBox.setMaximum(999)
        self.nFadeWidget = widgets.formWidget(
            self.nFadeSpinBox,
            labelTextLeft='Full boldness trail (segments): ',
            parent=self,
            stretchWidget=False,
            addInfoButton=True,
            infoTxt=fadeInfoTxt,
        )
        formLayout.addFormWidget(self.nFadeWidget, row=row)

        row += 1
        maxWidthInfoTxt = html_utils.paragraph(
            'Maximum line width for the newest part of each track. '
            'Must be greater than or equal to "Min line width".'
        )
        self.maxWidthSpinBox = widgets.SpinBox()
        self.maxWidthSpinBox.setMinimum(1)
        self.maxWidthSpinBox.setMaximum(100)
        self.maxWidthWidget = widgets.formWidget(
            self.maxWidthSpinBox,
            labelTextLeft='Max line width: ',
            parent=self,
            stretchWidget=False,
            addInfoButton=True,
            infoTxt=maxWidthInfoTxt,
        )
        formLayout.addFormWidget(self.maxWidthWidget, row=row)

        row += 1
        minWidthInfoTxt = html_utils.paragraph(
            'Minimum line width for the oldest visible track segments. '
            'Automatically constrained to stay below or equal to "Max line width".'
        )
        self.minWidthSpinBox = widgets.SpinBox()
        self.minWidthSpinBox.setMinimum(1)
        self.minWidthSpinBox.setMaximum(100)
        self.minWidthWidget = widgets.formWidget(
            self.minWidthSpinBox,
            labelTextLeft='Min line width: ',
            parent=self,
            stretchWidget=False,
            addInfoButton=True,
            infoTxt=minWidthInfoTxt,
        )
        formLayout.addFormWidget(self.minWidthWidget, row=row)

        row += 1
        maxAlphaInfoTxt = html_utils.paragraph(
            'Opacity of the newest track segments, in percent (0-100). '
            '100 is fully opaque, 0 is fully transparent.'
        )
        self.maxAlphaSpinBox = widgets.SpinBox()
        self.maxAlphaSpinBox.setRange(0, 100)
        self.maxAlphaWidget = widgets.formWidget(
            self.maxAlphaSpinBox,
            labelTextLeft='Max alpha (%): ',
            parent=self,
            stretchWidget=False,
            addInfoButton=True,
            infoTxt=maxAlphaInfoTxt,
        )
        formLayout.addFormWidget(self.maxAlphaWidget, row=row)

        row += 1
        minAlphaInfoTxt = html_utils.paragraph(
            'Opacity of the oldest visible track segments, in percent (0-100). '
            'Automatically constrained to stay below or equal to "Max alpha".'
        )
        self.minAlphaSpinBox = widgets.SpinBox()
        self.minAlphaSpinBox.setRange(0, 100)
        self.minAlphaWidget = widgets.formWidget(
            self.minAlphaSpinBox,
            labelTextLeft='Min alpha (%): ',
            parent=self,
            stretchWidget=False,
            addInfoButton=True,
            infoTxt=minAlphaInfoTxt,
        )
        formLayout.addFormWidget(self.minAlphaWidget, row=row)
        row += 1
        showOnlyVisible3DInfoTxt = html_utils.paragraph(
            'Show only visible objects in 3D view.'
        )
        self.showOnlyVisible3DCheckBox = widgets.Toggle()
        self.showOnlyVisible3DCheckBox.setChecked(
            settings['3D_show_only_visible']
        )
        self.showOnlyVisible3DWidget = widgets.formWidget(
            self.showOnlyVisible3DCheckBox,
            labelTextLeft='3D show only visible: ',
            parent=self,
            stretchWidget=False,
            addInfoButton=True,
            infoTxt=showOnlyVisible3DInfoTxt,
        )
        formLayout.addFormWidget(self.showOnlyVisible3DWidget, row=row)
        
        row += 1
        againstPrevInfoTxt = html_utils.paragraph(
            'When enabled, each object is linked only to its position in the '
            'immediately previous frame. '
            'When disabled, the full track history up to "Track length" is drawn. '
            'Is mutually exclusive with all other options!'
        )
        self.againstPrevToggle = widgets.Toggle()
        self.againstPrevWidget = widgets.formWidget(
            self.againstPrevToggle,
            labelTextLeft='Only against previous frame: ',
            parent=self,
            stretchWidget=False,
            valueGetterName='isChecked',
            addInfoButton=True,
            infoTxt=againstPrevInfoTxt,
        )
        formLayout.addFormWidget(self.againstPrevWidget, row=row)

        row += 1
        againstPrevLineColorInfoTxt = html_utils.paragraph(
            'RGB color of the line connecting each object to its previous-frame '
            'position when "Only against previous frame" is enabled.'
        )
        self.againstPrevLineColorButton = widgets.myColorButton(
            color=tuple(settings['against_prev_line_color'])
        )
        try:
            self.againstPrevLineColorButton.clicked.disconnect()
        except TypeError:
            pass
        self.againstPrevLineColorButton.clicked.connect(
            lambda: self.selectColor(self.againstPrevLineColorButton)
        )
        self.againstPrevLineColorWidget = widgets.formWidget(
            self.againstPrevLineColorButton,
            labelTextLeft='Against-prev line color: ',
            parent=self,
            stretchWidget=False,
            addInfoButton=True,
            infoTxt=againstPrevLineColorInfoTxt,
        )
        formLayout.addFormWidget(self.againstPrevLineColorWidget, row=row)

        row += 1
        againstPrevLineWidthInfoTxt = html_utils.paragraph(
            'Thickness of the line connecting each object to its previous-frame '
            'position when "Only against previous frame" is enabled.'
        )
        self.againstPrevLineWidthSpinBox = widgets.SpinBox()
        self.againstPrevLineWidthSpinBox.setMinimum(1)
        self.againstPrevLineWidthSpinBox.setMaximum(100)
        self.againstPrevLineWidthWidget = widgets.formWidget(
            self.againstPrevLineWidthSpinBox,
            labelTextLeft='Against-prev line thickness: ',
            parent=self,
            stretchWidget=False,
            addInfoButton=True,
            infoTxt=againstPrevLineWidthInfoTxt,
        )
        formLayout.addFormWidget(self.againstPrevLineWidthWidget, row=row)

        row += 1
        againstPrevContourColorInfoTxt = html_utils.paragraph(
            'RGB color of previous-frame contours when "Only against previous '
            'frame" is enabled.'
        )
        self.againstPrevContourColorButton = widgets.myColorButton(
            color=tuple(settings['against_prev_contour_color'])
        )
        try:
            self.againstPrevContourColorButton.clicked.disconnect()
        except TypeError:
            pass
        self.againstPrevContourColorButton.clicked.connect(
            lambda: self.selectColor(self.againstPrevContourColorButton)
        )
        self.againstPrevContourColorWidget = widgets.formWidget(
            self.againstPrevContourColorButton,
            labelTextLeft='Against-prev contour color: ',
            parent=self,
            stretchWidget=False,
            addInfoButton=True,
            infoTxt=againstPrevContourColorInfoTxt,
        )
        formLayout.addFormWidget(self.againstPrevContourColorWidget, row=row)

        row += 1
        againstPrevContourWidthInfoTxt = html_utils.paragraph(
            'Thickness of previous-frame contours when "Only against previous '
            'frame" is enabled.'
        )
        self.againstPrevContourWidthSpinBox = widgets.SpinBox()
        self.againstPrevContourWidthSpinBox.setMinimum(1)
        self.againstPrevContourWidthSpinBox.setMaximum(100)
        self.againstPrevContourWidthWidget = widgets.formWidget(
            self.againstPrevContourWidthSpinBox,
            labelTextLeft='Against-prev contour thickness: ',
            parent=self,
            stretchWidget=False,
            addInfoButton=True,
            infoTxt=againstPrevContourWidthInfoTxt,
        )
        formLayout.addFormWidget(self.againstPrevContourWidthWidget, row=row)
        row += 1

        buttonsLayout = widgets.CancelOkButtonsLayout()
        buttonsLayout.okButton.clicked.connect(self.ok_cb)
        buttonsLayout.cancelButton.clicked.connect(self.close)

        mainLayout.addLayout(formLayout)
        mainLayout.addSpacing(20)
        mainLayout.addLayout(buttonsLayout)
        self.setLayout(mainLayout)

        self.lengthSpinBox.valueChanged.connect(self.emitValuesChanged)
        self.againstPrevToggle.toggled.connect(self._againstPrevToggled)
        self.nFadeSpinBox.valueChanged.connect(self.emitValuesChanged)
        self.maxWidthSpinBox.valueChanged.connect(self._maxWidthChanged)
        self.minWidthSpinBox.valueChanged.connect(self._minWidthChanged)
        self.maxAlphaSpinBox.valueChanged.connect(self._maxAlphaChanged)
        self.minAlphaSpinBox.valueChanged.connect(self._minAlphaChanged)
        self.colorButton.sigColorChanging.connect(self.emitValuesChanged)
        self.againstPrevLineColorButton.sigColorChanging.connect(self.emitValuesChanged)
        self.againstPrevLineWidthSpinBox.valueChanged.connect(self.emitValuesChanged)
        self.againstPrevContourColorButton.sigColorChanging.connect(self.emitValuesChanged)
        self.againstPrevContourWidthSpinBox.valueChanged.connect(self.emitValuesChanged)
        self.showOnlyVisible3DCheckBox.toggled.connect(self.emitValuesChanged)

        self._historyTrackWidgets = (
            self.lengthWidget,
            self.colorWidget,
            self.nFadeWidget,
            self.maxWidthWidget,
            self.minWidthWidget,
            self.maxAlphaWidget,
            self.minAlphaWidget,
            self.showOnlyVisible3DWidget,
        )
        self._againstPrevOnlyWidgets = (
            self.againstPrevLineColorWidget,
            self.againstPrevLineWidthWidget,
            self.againstPrevContourColorWidget,
            self.againstPrevContourWidthWidget,
        )

        self._isSyncing = False
        self.setValues(settings)

    def setValues(self, settings: dict):
        settings = dict(settings)

        self.lengthSpinBox.setValue(int(settings['length']))
        self.againstPrevToggle.setChecked(bool(settings['against_prev']))
        self.colorButton.setColor(tuple(settings['color']))
        self.nFadeSpinBox.setValue(int(settings['n_fade']))
        self.maxWidthSpinBox.setValue(int(settings['max_width']))
        self.minWidthSpinBox.setValue(int(settings['min_width']))
        self.maxAlphaSpinBox.setValue(int(settings['max_alpha_perc']))
        self.minAlphaSpinBox.setValue(int(settings['min_alpha_perc']))
        self.againstPrevLineColorButton.setColor(
            tuple(settings['against_prev_line_color'])
        )
        self.againstPrevLineWidthSpinBox.setValue(
            int(settings['against_prev_line_width'])
        )
        self.againstPrevContourColorButton.setColor(
            tuple(settings['against_prev_contour_color'])
        )
        self.againstPrevContourWidthSpinBox.setValue(
            int(settings['against_prev_contour_width'])
        )
        self.showOnlyVisible3DCheckBox.setChecked(
            bool(settings.get('3D_show_only_visible', False))
        )
        self._syncRanges()
        self._updateRelevantOptionsState()

    def values(self):
        r, g, b, _ = self.colorButton.color().getRgb()
        line_r, line_g, line_b, _ = self.againstPrevLineColorButton.color().getRgb()
        cont_r, cont_g, cont_b, _ = (
            self.againstPrevContourColorButton.color().getRgb()
        )
        return {
            'length': int(self.lengthSpinBox.value()),
            'against_prev': bool(self.againstPrevToggle.isChecked()),
            'color': (int(r), int(g), int(b)),
            'n_fade': int(self.nFadeSpinBox.value()),
            'max_width': int(self.maxWidthSpinBox.value()),
            'min_width': int(self.minWidthSpinBox.value()),
            'max_alpha_perc': int(self.maxAlphaSpinBox.value()),
            'min_alpha_perc': int(self.minAlphaSpinBox.value()),
            'against_prev_line_color': (
                int(line_r), int(line_g), int(line_b)
            ),
            'against_prev_line_width': int(self.againstPrevLineWidthSpinBox.value()),
            'against_prev_contour_color': (
                int(cont_r), int(cont_g), int(cont_b)
            ),
            'against_prev_contour_width': (
                int(self.againstPrevContourWidthSpinBox.value())
            ),
            '3D_show_only_visible': bool(self.showOnlyVisible3DCheckBox.isChecked()),
        }

    def _againstPrevToggled(self, checked):
        self._updateRelevantOptionsState()
        self.emitValuesChanged()

    def _updateRelevantOptionsState(self):
        is_against_prev = self.againstPrevToggle.isChecked()

        def _set_row_disabled(form_widget, disabled):
            form_widget.setDisabled(disabled)
            # `formWidget.setDisabled` may not disable the inner control when the
            # control is wrapped in a layout (stretchWidget=False).
            try:
                form_widget.widget.setDisabled(disabled)
            except Exception:
                pass

        for widget in self._historyTrackWidgets:
            _set_row_disabled(widget, is_against_prev)
        for widget in self._againstPrevOnlyWidgets:
            _set_row_disabled(widget, not is_against_prev)

    def _syncRanges(self):
        if self._isSyncing:
            return
        self._isSyncing = True

        if self.minWidthSpinBox.value() > self.maxWidthSpinBox.value():
            self.minWidthSpinBox.setValue(self.maxWidthSpinBox.value())

        if self.minAlphaSpinBox.value() > self.maxAlphaSpinBox.value():
            self.minAlphaSpinBox.setValue(self.maxAlphaSpinBox.value())

        self._isSyncing = False

    def _maxWidthChanged(self, value):
        self._syncRanges()
        self.emitValuesChanged()

    def _minWidthChanged(self, value):
        self._syncRanges()
        self.emitValuesChanged()

    def _maxAlphaChanged(self, value):
        self._syncRanges()
        self.emitValuesChanged()

    def _minAlphaChanged(self, value):
        self._syncRanges()
        self.emitValuesChanged()

    def emitValuesChanged(self, *args):
        self.sigValuesChanged.emit(self.values())

    def selectColor(self, colorButton=None):
        colorButton = self.colorButton if colorButton is None else colorButton
        color = colorButton.color()
        colorButton.origColor = color
        colorButton.colorDialog.setCurrentColor(color)
        _window_stacking.set_window_flags_on_top(
            colorButton.colorDialog, Qt.Window, parent=self
        )
        colorButton.colorDialog.open()
        w = self.width()
        left = self.pos().x()
        colorDialogTop = colorButton.colorDialog.pos().y()
        colorButton.colorDialog.move(w+left+10, colorDialogTop)

    def ok_cb(self):
        self.cancel = False
        self.settings = self.values()
        self.sigValuesChanged.emit(self.settings)
        self.close()

class DataStructureSetupDialogue(QBaseDialog):
    def __init__(self, logger_func=print, parent=None):
        super().__init__(parent)
        
        self.logger_func = logger_func
        self.cancel = True
        self.selectedOptions = None
        self.actionsPosFoldersExisting = {
            'overwrite': False,
            'add_files': False,
            'create_new': False,
            'start_pos_n': 1
        }
        self.actionsFilesSourceFolder = {
            'files': [],
            'moveOtherFiles': False,
            'copyOtherFiles': False
        }
        
        mainLayout = QVBoxLayout()
        entriesLayout = widgets.FormLayout()

        headerText = ("""
<b>Data conversion setup</b><br><br>
<i>Choose your data structure, input and output folders, and conversion settings.</i>                     
""")
        headerLabel = QLabel(html_utils.paragraph(headerText))

        gh_href = html_utils.href_tag('GitHub page', urls.issues_url)

        row = 0
        self.howRawDataStructCombobox = widgets.ComboBox()
        options = [
            'Single microscopy file with multiple positions',
            'One or more microscopy files, one for each position',
            'One or more microscopy files, one for each channel',
            'NONE of the above'
        ]
        self.howRawDataStructCombobox.addItems(options)
        infoOptions = [
            'one file contains all positions/fields of view',
            'each file contains a separate position/field of view',
            'each file contains a separate imaging channel',
            'Your data layout is not currently supported. '
            f'Please report your setup on our {gh_href} '
            'so we can add support for it',
        ]
        listTexts = [f'<b>{o}</b>: {i}.' for o, i in zip(options, infoOptions)]
        infoText = html_utils.paragraph(f"""
Select how your raw microscopy data is organized.<br><br>
Typically, some microscopes (for example, Zeiss and Nikon systems) save an automated acquisition of multiple fields of view<br>
as a single file containing multiple positions. If fields of view were acquired manually, each position is typically saved as a separate file.<br>
{html_utils.to_list(listTexts)}
""")
        
        self.howRawDataStructFormWidget = widgets.formWidget(
            self.howRawDataStructCombobox, 
            labelTextLeft='Raw data structure',
            addInfoButton=True,
            infoTxt=infoText,
            wrapInfoTxt=False,
            labelLeftSuffix=': '
        )
        entriesLayout.addFormWidget(self.howRawDataStructFormWidget, row=row)
        self.howRawDataStructCombobox.currentTextChanged.connect(
            self.howRawDataStructChanged
        )

        row += 1
        self.sourceFolderPathControl = widgets.FolderPathControl(
            add_browse_recent=True
        )

        noteText = ("""
Microscopy files are those files that are typically generated 
by the microscope,<br>for example '.czi' (Zeiss), '.nd2' (Nikon), 
'.lif' (Leica), etc.
""")
        infoText = html_utils.paragraph(f"""
Select the folder containing the raw microscopy files to convert.<br><br>
Please make sure this folder contains <b>only microscopy files</b> and no other files or folders.<br><br>{html_utils.to_admonition(noteText)}                            
""")
        
        self.sourceFolderPathFormWidget = widgets.formWidget(
            self.sourceFolderPathControl, 
            labelTextLeft='Source folder with raw files',
            addInfoButton=True,
            addCogButton=True,
            infoTxt=infoText,
            wrapInfoTxt=False,
            labelLeftSuffix=': '
        )
        entriesLayout.addFormWidget(self.sourceFolderPathFormWidget, row=row)
        myutils.setRetainSizePolicy(self.sourceFolderPathFormWidget.cogButton)
        self.sourceFolderPathFormWidget.cogButton.hide()
        self.sourceFolderPathFormWidget.sigCogButtonClicked.connect(
            self.setupActionFilesSourceFolder
        )
        self.sourceFolderPathControl.sigValueChanged.connect(
            self.srcFolderPathSelected
        )

        row += 1
        self.dstFolderPathControl = widgets.FolderPathControl(
            add_browse_recent=True
        )

        data_structure_url_href = html_utils.href_tag(
            'documentation page', urls.data_structure_docs_url)

        infoText = html_utils.paragraph(f"""
Select the destination folder where Cell-ACDC will create the converted dataset.<br><br>
The folder will contain one folder per position (called `Position_n`, where `n` is the position number), TIFF files, and the folder/file structure required by Cell-ACDC.<br><br>
You can find more information about Cell-ACDC folder structure on our {data_structure_url_href}.                            
""")
        
        self.dstFolderPathFormWidget = widgets.formWidget(
            self.dstFolderPathControl, 
            labelTextLeft='Destination folder',
            addInfoButton=True,
            addCogButton=True,
            infoTxt=infoText,
            wrapInfoTxt=False,
            labelLeftSuffix=': '
        )
        entriesLayout.addFormWidget(self.dstFolderPathFormWidget, row=row)
        myutils.setRetainSizePolicy(self.dstFolderPathFormWidget.cogButton)
        self.dstFolderPathFormWidget.cogButton.hide()
        self.dstFolderPathFormWidget.sigCogButtonClicked.connect(
            self.setupActionPosFoldersExisting
        )
        self.dstFolderPathControl.sigValueChanged.connect(
            self.dstFolderPathSelected
        )
        
        row += 1

        infoText = html_utils.paragraph(f"""
Choose whether to load the entire position/field of view into RAM at once.<br><br>
Loading the entire position into RAM is much faster, but it requires more memory.<br><br>
Keep an eye on the ram usage and, if Cell-ACDC crashes or RAM is 
full, you can re-start<br>
the process and deactivate this option.
""")
        
        self.loadEntirePosInRamFormWidget = widgets.formWidget(
            widgets.Toggle(), 
            labelTextLeft='Load entire field of view in RAM at once',
            stretchWidget=False,
            valueGetterName='isChecked',
            addInfoButton=True,
            infoTxt=infoText,
            labelLeftSuffix=': '
        )
        entriesLayout.addFormWidget(self.loadEntirePosInRamFormWidget, row=row)

        row += 1

        important_text = ("""
            If you choose to use symbolic links, the source data file(s) cannot 
            be moved from their current location, otherwise the link will 
            be broken.
        """)
        important_admon = html_utils.to_admonition(
            important_text, admonition_type='important'
        )
        infoText = html_utils.paragraph(f"""
Choose whether to use symbolic links or not.<br><br>
Cell-ACDC can either copy the image data to TIFF or H5 files, or use 
symbolic links to the source image data.<br><br>
A symbolic link is a special type of file that acts as a pointer or alias, 
referring to another file by its path rather than its content.<br><br>
With symbolic links, <b>no image data will be copied</b> and only files 
you will generate later (e.g., segmentation data)<br>
will be created in the respective Position folders.<br>
{important_admon}<br>
""")
        
        self.useSymbolicLinksFormWidget = widgets.formWidget(
            widgets.Toggle(), 
            labelTextLeft='Use symbolic links',
            stretchWidget=False,
            valueGetterName='isChecked',
            addInfoButton=True,
            infoTxt=infoText,
            labelLeftSuffix=': '
        )
        entriesLayout.addFormWidget(self.useSymbolicLinksFormWidget, row=row)

        row += 1

        infoText = html_utils.paragraph(f"""
Choose whether to move raw microscopy files to a <code>raw_microscopy_files</code> sub-folder or not.<br><br>
If you activate this option, before the conversion process, Cell-ACDC will automatically move the raw microscopy files<br>
into a folder called <code>raw_microscopy_files</code> inside the destination folder.
""")
        
        self.moveRawMicroscopyFilesFormWidget = widgets.formWidget(
            widgets.Toggle(), 
            labelTextLeft='Move raw microscopy files',
            stretchWidget=False,
            valueGetterName='isChecked',
            addInfoButton=True,
            infoTxt=infoText,
            labelLeftSuffix=': '
        )
        entriesLayout.addFormWidget(self.moveRawMicroscopyFilesFormWidget, row=row)

        buttonsLayout = widgets.CancelOkButtonsLayout()

        buttonsLayout.okButton.clicked.connect(self.ok_cb)
        buttonsLayout.cancelButton.clicked.connect(self.close)

        mainLayout.addWidget(headerLabel)
        mainLayout.addSpacing(20)
        mainLayout.addLayout(entriesLayout)
        mainLayout.addSpacing(20)
        mainLayout.addLayout(buttonsLayout)
        
        self.setLayout(mainLayout)
    
    def howRawDataStructChanged(self, *args):
        srcFolderPath = self.sourceFolderPathControl.path()
        if not srcFolderPath:
            return
            
        self.srcFolderPathSelected(srcFolderPath)

    @exception_handler
    def srcFolderPathSelected(self, srcFolderPath):
        self.actionsFilesSourceFolder = {
            'files': [],
            'moveOtherFiles': False,
            'copyOtherFiles': False,
        }
        if not os.path.isdir(srcFolderPath):
            self.sourceFolderPathControl.setInvalid(True)
            self.warnSourceFolderNotSetupCorrectly()
            return
        
        ls = natsorted(myutils.listdir(srcFolderPath))
        files = [
            filename for filename in ls
            if os.path.isfile(os.path.join(srcFolderPath, filename))
        ]
        if not files:
            self.sourceFolderPathControl.setInvalid(True)
            self.warnSelectedPathEmpty(srcFolderPath)
            return
        
        self.sourceFolderPathControl.setInvalid(False)
        myutils.addToRecentPaths(srcFolderPath)

        all_ext = [
            os.path.splitext(filename)[1] for filename in ls
            if os.path.isfile(os.path.join(srcFolderPath, filename))
        ]
        counter = Counter(all_ext)
        unique_ext = list(counter.keys())
        is_ext_unique = len(unique_ext) == 1
        most_common_ext, _ = counter.most_common(1)[0]

        if is_ext_unique:
            rawDataStruct = self.howRawDataStructCombobox.currentIndex()
            if rawDataStruct == 0 and len(files) > 1:
                files = self.warnMultipleFiles(files)
                if not files: 
                    return
            
            files = self.checkFileNames(files, srcFolderPath)
            if not files:
                return
            
            if not self.checkFilesExtensions(files):
                return
            
            self.actionsFilesSourceFolder['files'] = files
            return
        
        files = self.warnMultipleFileExtensions(
            srcFolderPath, 
            files,
            most_common_ext, 
            unique_ext
        )
        if not files: 
            return

        if self.howRawDataStructCombobox.currentIndex() == 0 and len(files) > 1:
            files = self.warnMultipleFiles(files)
            if not files:
                return
        
        files = self.checkFileNames(files, srcFolderPath)
        if not files: 
            return
        
        proceed = self.checkFilesExtensions(files)
        if not proceed:
            return

        self.actionsFilesSourceFolder['files'] = files

    def checkFileNames(self, raw_filenames, raw_src_path):
        allowed = (
            '.ome.tif',
        )
        for file in raw_filenames:
            if is_alphanumeric_filename(file, allowed=allowed):
                continue

            msg = widgets.myMessageBox(wrapText=False)
            txt = html_utils.paragraph(
                f"""
                The filename <code>{file}</code> contains <b>invalid 
                characters</b>.<br><br>
                Valid characters are letters, numbers, spaces, underscores 
                and dashes.<br><br>
                Please stop the process, <b>rename the file</b>, 
                and try again, or choose one of the options below.<br><br>
                Thank you for your patience!
                """
            )
            renameWithUnderscoresButton = widgets.editPushButton(
                'Rename file (replace invalid characters with "_")'
            )
            renameWithDashesButton = widgets.editPushButton(
                'Rename file (replace invalid characters with "-")'
            )
            msg.warning(
                self, 'Invalid filename', txt, 
                path_to_browse=raw_src_path,
                buttonsTexts=(
                    'Let me rename files myself', 
                    renameWithUnderscoresButton, 
                    renameWithDashesButton
                )
            )
            if msg.cancel:
                return []
            
            if msg.clickedButton == renameWithUnderscoresButton:
                self.logger_func(
                    'Renaming files to replace invalid characters with "_"...'
                )
                renamed_filenames = io.rename_files_replace_invalid_chars(
                    raw_filenames, raw_src_path, replacement_char='_'
                )
                return renamed_filenames
            elif msg.clickedButton == renameWithDashesButton:
                self.logger_func(
                    'Renaming files to replace invalid characters with "-"...'
                )
                renamed_filenames = io.rename_files_replace_invalid_chars(
                    raw_filenames, raw_src_path, replacement_char='-'
                )
                return renamed_filenames
            else:
                return []
            
        return raw_filenames

    def checkFilesExtensions(self, raw_filenames):
        from cellacdc.acdc_bioio_bioformats._utils import (
            get_supported_image_extensions
        )
        extensions = get_supported_image_extensions()
        not_supported_files = []
        for filename in raw_filenames:
            _, ext = os.path.splitext(filename)

            if ext not in extensions:
                not_supported_files.append(filename)
        
        if not_supported_files:
            self.warnExtensionNotSupported(filename)
            return False
        
        return True

    def warnExtensionNotSupported(self, not_supported_files):
        txt = html_utils.paragraph(f"""
            The selected source folder contains files not supported by 
            <code>bioio</code>.<br><br>
            Please, select another folder or remove these files (see below).<br><br>
            Thank you for your patience!<br><br>
            Not supported files:
        """)
        detailsText = '<br>'.join(not_supported_files)
        msg = widgets.myMessageBox(wrapText=False)
        msg.warning(
            self, 'File not supported', txt,
            detailsText=detailsText
        )

    def warnMultipleFileExtensions(
            self, 
            srcFolderPath,
            files,
            most_common_ext, 
            unique_ext,
        ):
        if not most_common_ext:
            most_common_ext_msg = '<empty>'
        else:
            most_common_ext_msg = most_common_ext
        
        msg = widgets.myMessageBox(showCentered=False)
        txt = html_utils.paragraph(f"""
            The following folder<br>

            <copiable>{srcFolderPath}</copiable>

            contains files with different file extensions 
            (extensions detected: {unique_ext})<br><br>
            However, the most common extension is 
            <b>{most_common_ext_msg}</b>,
            do you want to proceed with
            loading only files with extension <b>{most_common_ext_msg}</b>?
            <br>
        """)
        _, yesButton, noButton = msg.warning(
            self, 'Multiple extensions detected', txt, 
            buttonsTexts=(
                'Cancel', 'Yes, load only most common', 
                'No, load all files'
            )
        )
        if msg.cancel:
            return []
        
        if msg.clickedButton == yesButton:
            files = [
                filename for filename in files
                if os.path.splitext(filename)[1] == most_common_ext
            ]
            otherExt = [
                ext for ext in unique_ext if ext != most_common_ext]
            files = self.askActionWithOtherFiles(files, otherExt)

        return files

    def askActionWithOtherFiles(self, files, otherExt):
        txt = html_utils.paragraph(f"""
            What should I do with the other files (ext: {otherExt})
            in the folder?<br><br>
            <i>NOTE: Only the files with the same basename and position number
            as the raw files will be moved or copied.</i>
        """)
        msg = widgets.myMessageBox(wrapText=False)
        leaveButton = widgets.currentPushButton('Leave them where they are')
        moveButton = widgets.movePushButton(
            'Attempt MOVING to their Position folder'
        )
        copyButton = widgets.copyPushButton(
            'Attempt COPYING to their Position folder'
        )
        msg.question(
            self, 'Action with the other files?', txt,
            buttonsTexts=(
                'Cancel', leaveButton, moveButton, copyButton
            )
        )
        if msg.cancel:
            return []
        
        self.actionsFilesSourceFolder['moveOtherFiles'] = (
            msg.clickedButton == moveButton
        )
        self.actionsFilesSourceFolder['copyOtherFiles'] = (
            msg.clickedButton == copyButton
        )

        return files

    def warnMultipleFiles(self, files):
        infoText = html_utils.paragraph(
            'You selected "Single microscopy file", '
            'but the <b>folder contains multiple files</b>.<br>'
        )
        win = QDialogCombobox(
            'Multiple microscopy files detected!', files, infoText,
            CbLabel='Select which file to load: ', parent=self,
            iconPixmap=QPixmap(':warning.svg')
        )
        win.exec_()
        if win.cancel:
            return []
        else:
            files = [win.selectedItemText]
            return files

    def warnSelectedPathEmpty(self, srcFolderPath):
        msg = widgets.myMessageBox(wrapText=False)
        txt = html_utils.paragraph(
            f"""
            The selected folder (see below) is either <b>empty</b> 
            or does not contain any files.<br><br>
            Please select a folder that contains raw microscopy files.<br><br>
            Thank you for your patience!
            """
        )
        self.sourceFolderPathControl.le.setToolTip(
            'Selected folder does not contain any files.\n\n'
            'Please select a folder that contains raw microscopy files.'
        )
        msg.warning(
            self, 'Empty folder', txt, 
            commands=(srcFolderPath, ),
            path_to_browse=srcFolderPath
        )

    def setupActionFilesSourceFolder(self):
        # Not needed for now since the user can simply select the 
        # folder again to trigger validation steps in srcFolderPathSelected
        pass

    def dstFolderPathSelected(self, dstFolderPath):
        pos_foldernames = myutils.get_pos_foldernames(dstFolderPath)
        if not pos_foldernames:
            self.actionsPosFoldersExisting = {
                'overwrite': False,
                'add_files': False,
                'create_new': False,
                'start_pos_n': 1,
            }
            self.dstFolderPathFormWidget.cogButton.hide()
            return
        
        self.dstFolderPathFormWidget.cogButton.show()
        self.setupActionPosFoldersExisting()

        self.blinker = qutils.QControlBlink(
            self.dstFolderPathFormWidget.cogButton, qparent=self
        )
        self.blinker.start()


    def setupActionPosFoldersExisting(self, *args):
        dstFolderPath = self.dstFolderPathControl.path()
        pos_foldernames = myutils.get_pos_foldernames(dstFolderPath)
        msg = widgets.myMessageBox(wrapText=False)
        txt = html_utils.paragraph(
            'The selected destination folder <b>already contains Position folders</b>.<br><br>'
            'Do you want to <b>overwrite</b> all of its content, '
            '<b>add files</b> to the existing Position folders,<br>'
            'or <b>create new</b> Position folders?'
        )
        _, overwriteButton, addFilesButton, createNewButton = msg.warning(
           self, 'Warning: existing Position folders detected!', txt,
           buttonsTexts=(
               'Cancel', 
               'Overwrite', 
               'Add image files to existing Positions', 
               widgets.newFilePushButton('Create new Position folders'),
            ),
           path_to_browse=dstFolderPath
        )
        self.actionsPosFoldersExisting = {
            'overwrite': False,
            'add_files': False,
            'create_new': False,
            'start_pos_n': 1
        }
        if msg.cancel:
            return 
        
        overwrite = overwriteButton == msg.clickedButton
        add_files = addFilesButton == msg.clickedButton
        create_new = createNewButton == msg.clickedButton
        
        start_pos_n = 1
        if create_new:
            pos_ns = [int(pos.split('_')[-1]) for pos in pos_foldernames]
            start_pos_n = max(pos_ns) + 1
        
        self.actionsPosFoldersExisting['overwrite'] = overwrite
        self.actionsPosFoldersExisting['add_files'] = add_files
        self.actionsPosFoldersExisting['create_new'] = create_new
        self.actionsPosFoldersExisting['start_pos_n'] = start_pos_n

    def warnSourceFolderNotSetupCorrectly(self):
        txt = html_utils.paragraph(f"""
            The source folder path is not valid.<br><br>
            Please select a source folder to go through the setup process.<br><br>
            Thank you for your patience!
        """)

        msg = widgets.myMessageBox(wrapText=False)
        msg.warning(self, 'Invalid source folder', txt)
    
    def warnDstFolderPathNotSelected(self):
        txt = html_utils.paragraph(f"""
            The destination folder path is not valid.<br><br>
            Please select a destination folder to go through the setup process.<br><br>
            Thank you for your patience!
        """)

        msg = widgets.myMessageBox(wrapText=False)
        msg.warning(self, 'Invalid destination folder', txt)

    def ok_cb(self):
        if self.howRawDataStructFormWidget.widget.currentIndex() != 3:
            if not self.actionsFilesSourceFolder['files']:
                self.warnSourceFolderNotSetupCorrectly()
                return
            
            if not self.dstFolderPathFormWidget.widget.path():
                self.warnDstFolderPathNotSelected()
                return
        
        self.cancel = False
        self.selectedOptions = {
            self.howRawDataStructFormWidget.labelTextLeft:
                self.howRawDataStructFormWidget.widget.currentIndex(),
            self.sourceFolderPathFormWidget.labelTextLeft:
                self.sourceFolderPathFormWidget.widget.path(),
            self.dstFolderPathFormWidget.labelTextLeft:
                self.dstFolderPathFormWidget.widget.path(),
            self.loadEntirePosInRamFormWidget.labelTextLeft:
                self.loadEntirePosInRamFormWidget.widget.isChecked(),
            self.useSymbolicLinksFormWidget.labelTextLeft:
                self.useSymbolicLinksFormWidget.widget.isChecked(),
            self.moveRawMicroscopyFilesFormWidget.labelTextLeft:
                self.moveRawMicroscopyFilesFormWidget.widget.isChecked(),
        }
        
        self.close()

class SearchableListboxDialog(QBaseDialog):
    """Search and select one or more items from a recency-ordered list.

    Search ignores punctuation and separators, so paths can be searched with
    spaces in place of slashes or underscores. Results are ranked by match
    quality when the match-sorting checkbox is checked, with the original
    item order used to break ties. Otherwise, results stay in their original
    order.

    The ``fuzzyThreshold`` argument sets the minimum similarity ratio for
    fuzzy matches (0.0-1.0, default 0.5). Existing filesystem paths also show
    their modification date in a separate column.

    Args:
        items: Display strings in their initial, usually most-recent-first,
            order. Selected values are emitted unchanged by :attr:`sigOk`.
        title: Dialog window title.
        searchLineEditText: Initial prompt shown by the search field.
        parent: Optional parent widget.
        fuzzyThreshold: Initial minimum ratio accepted for fuzzy matches,
            from 0.0 (least strict) to 1.0 (most strict).
        multiSelection: Allow selecting multiple rows and emit their values
            as a list. When false, preserve the single-string result.
    """

    sigOk = Signal(object)

    def __init__(
            self, 
            items: list[str],
            dates: list[str] | None = None,
            title='Search items',
            searchLineEditText='Search...',
            parent=None,
            fuzzyThreshold: float = 0.5,
            multiSelection: bool = False,
        ):
        super().__init__(parent=parent)

        self.fuzzyThreshold = float(fuzzyThreshold)
        if not math.isfinite(self.fuzzyThreshold) or not (
                0 <= self.fuzzyThreshold <= 1
            ):
            raise ValueError('fuzzyThreshold must be between 0 and 1.')

        self.cancel = True
        self.allItems = items
        self.dates = dates
        self.multiSelection = multiSelection

        self.searchModel = widgets.QStandardItemModel()
        searchRoles = (widgets.ButtonSearchCompleter.SEARCH_NAME_ROLE,)
        self.searchProxyModel = widgets._RecentItemsSearchCompleter(
            searchRoles=searchRoles,
            tooltipRole=None,
        )
        self.searchProxyModel.FUZZY_THRESHOLD = self.fuzzyThreshold
        self.searchProxyModel.setSourceModel(self.searchModel)
        self.searchProxyModel.setDynamicSortFilter(True)
        self.searchProxyModel.sort(0, Qt.AscendingOrder)
        self.searchProxyModel.setAlwaysRecency(True)

        # add all items to the search model
        for item_text in self.allItems:
            model_item = widgets.StandardItem(item_text)
            model_item.setData(
                self._normalizeSearchText(item_text),
                widgets.ButtonSearchCompleter.SEARCH_NAME_ROLE,
            )
            last_edited_item = widgets.QStandardItem('')
            last_edited, last_edited_tooltip = self._lastEditedDate(
                item_text
            )
            last_edited_item.setText(last_edited)
            if last_edited_tooltip:
                last_edited_item.setToolTip(last_edited_tooltip)
            self.searchModel.appendRow([model_item, last_edited_item])

        self.setWindowTitle(title)

        mainLayout = QVBoxLayout()

        self.searchLineEdit = widgets.SearchLineEdit(
            text=searchLineEditText
        )

        self.searchLineEdit.textEdited.connect(self.searchItems)

        self.sortByGoodnessCheckBox = QCheckBox(
            'Sort by goodness of match'
        )
        self.sortByGoodnessCheckBox.toggled.connect(
            self._onSortByGoodnessChanged
        )

        self.sortByGoodnessCheckBox.setToolTip(
            'When enabled, better matches appear '
            'first, with recency used to break ties.\n'
            'When disabled, matching items stay in the original recent-first order.'
        )

        self.listWidget = QTreeWidget()
        self.listWidget.setHeaderLabels(['Item', 'Last edited'])
        self.listWidget.setRootIsDecorated(False)
        self.listWidget.setItemsExpandable(False)
        self.listWidget.setSortingEnabled(False)
        self.listWidget.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection
            if self.multiSelection
            else QAbstractItemView.SelectionMode.SingleSelection
        )
        self.listWidget.header().setStretchLastSection(False)
        self.listWidget.header().setSectionResizeMode(
            0, QHeaderView.Stretch
        )
        self.listWidget.header().setSectionResizeMode(1, QHeaderView.Fixed)
        self.listWidget.setColumnWidth(1, 135)
        self.listWidget.headerItem().setToolTip(
            1, 'Filesystem modification date and time.'
        )
        self.searchItems(self.searchLineEdit.text())

        buttonsLayout = widgets.CancelOkButtonsLayout()

        is_any_item_path = any([os.path.exists(item) for item in items])
        if is_any_item_path:
            showInFileManagerButton = widgets.showInFileManagerButton(
                myutils.get_open_filemaneger_os_string()
            )
            buttonsLayout.insertWidget(3, showInFileManagerButton)
            showInFileManagerButton.clicked.connect(self.showInFileManager)

        buttonsLayout.okButton.clicked.connect(self.ok_cb)
        buttonsLayout.cancelButton.clicked.connect(self.close)
        if not self.multiSelection:
            self.listWidget.itemDoubleClicked.connect(
                lambda *_: self.ok_cb()
            )

        mainLayout.addWidget(self.searchLineEdit)
        mainLayout.addWidget(self.sortByGoodnessCheckBox)
        mainLayout.addWidget(self.listWidget)
        mainLayout.addSpacing(20)
        mainLayout.addLayout(buttonsLayout)

        self.setLayout(mainLayout)

        self.setFont(fonts.font)
    
    def showInFileManager(self):
        selected_items = self.listWidget.selectedItems()
        selected_texts = [
            item.data(0, Qt.UserRole) or item.text(0)
            for item in selected_items
        ]
        valid_paths = [
            text for text in selected_texts if os.path.exists(text)
        ]
        if not valid_paths:
            print('WARNING: None of the selected items is a valid path')
            msg = widgets.myMessageBox(wrapText=False, showCentered=False)
            txt = html_utils.paragraph(
                'None of the selected items is a valid path :(.'
            )
            msg.warning(self, 'Not a valid path', txt)
            return
        
        first_valid_path = valid_paths[0]
        myutils.showInExplorer(first_valid_path)

    def _lastEditedDate(self, item_text):
        """Return a display date and tooltip for an item's modification time.

        Nonexistent paths have no date; filesystem errors are reported in the
        returned tooltip instead of being silently discarded.
        """
        if self.dates is not None:
            index = self.allItems.index(item_text) if item_text in self.allItems else None
            if index is not None:
                date = pd.to_datetime(self.dates[index], errors='coerce')
                # format the date for display
                if not pd.isna(date):
                    date = date.strftime('%d.%m.%Y %H:%M')
                    return date, ''
        
        if not os.path.exists(item_text):
            return '', ''

        try:
            modified_time = os.path.getmtime(item_text)
        except OSError as err:
            return (
                'Unavailable',
                qutils.wrap_tooltip(
                    f'Could not read filesystem modification time: {err}'
                ),
            )

        return (
            datetime.datetime.fromtimestamp(
                modified_time
            ).strftime('%d.%m.%Y %H:%M'),
            '',
        )

    def _populateListWidget(self):
        """Rebuild visible rows in the order supplied by the search proxy."""
        self.listWidget.clear()
        for row in range(self.searchProxyModel.rowCount()):
            proxy_index = self.searchProxyModel.index(row, 0)
            source_index = self.searchProxyModel.mapToSource(proxy_index)
            source_item = self.searchModel.item(source_index.row(), 0)
            item_text = source_item.text()
            last_edited = self.searchModel.item(
                source_index.row(), 1
            ).text()
            if os.path.exists(item_text):
                tree_item = widgets.PathTreeWidgetItem(item_text, [last_edited])
            else:
                tree_item = QTreeWidgetItem([item_text, last_edited])
            tree_item.setToolTip(
                1,
                self.searchModel.item(
                    source_index.row(), 1
                ).toolTip(),
            )
            self.listWidget.addTopLevelItem(tree_item)

    def _onSortByGoodnessChanged(self, sortByGoodness):
        """Switch between match-quality and original-order result ranking."""
        self.searchProxyModel.setAlwaysRecency(not sortByGoodness)
        self.searchItems(self.searchLineEdit.text())
    
    def searchItems(self, text):
        """Filter, rank, and highlight results for the current query."""
        from ._palettes import get_color_scheme
        scheme = get_color_scheme()
        if scheme == 'dark':
            highlight_color = '#4DA3FF'
        else:
            highlight_color = '#0067C5'
        query = text.strip()
        # Match against separator-free text so spaces, underscores, and path
        # separators are interchangeable without changing displayed names.
        normalized_query = self._normalizeSearchText(query)
        self.searchProxyModel.setFilterText(normalized_query)
        self._populateListWidget()
        for row in range(self.listWidget.topLevelItemCount()):
            tree_item = self.listWidget.topLevelItem(row)
            item = tree_item.text(0)
            # The proxy provides the ranking; highlight ranges are mapped back
            # onto the original display string.
            ranges = widgets._searchHighlightRanges(
                normalized_query,
                item,
                self.searchProxyModel.FUZZY_THRESHOLD,
            )

            if ranges:
                highlighted_text = widgets._highlightSearchText(
                    item, ranges, highlight_color
                )
                label = QLabel()
                label.setTextFormat(Qt.RichText)
                label.setAttribute(Qt.WA_TransparentForMouseEvents)
                label.setSizePolicy(
                    QSizePolicy.Expanding, QSizePolicy.Preferred
                )
                label.setStyleSheet('background: transparent;')
                label.setToolTip(item)
                label.setText(highlighted_text)
                tree_item.setData(0, Qt.UserRole, item)
                tree_item.setText(0, '')
                self.listWidget.setItemWidget(tree_item, 0, label)

    @staticmethod
    def _normalizeSearchText(text):
        """Case-fold text and remove non-alphanumeric search separators."""
        return widgets._normalizeSearchText(text)

    def warnSelectionEmpty(self):
        """Explain that a row must be selected before confirming."""
        msg = widgets.myMessageBox(wrapText=False, showCentered=False)
        txt = html_utils.paragraph(
            'You need to <b>select at least one item</b> before pressing "Ok".<br><br>'
            'Otherwise, you can cancel any time with the Cancel button.<br><br>'
            'Thank you for your patience!'
        )
        msg.warning(self, 'Selection cannot be empty', txt)

    def ok_cb(self, *args, **kwargs):
        """Emit selected original strings and close the dialog.

        Single-selection mode emits a string for backwards compatibility;
        multi-selection mode emits a list of strings in displayed order.
        """
        selected_items = self.listWidget.selectedItems()
        if not selected_items:
            self.warnSelectionEmpty()
            return

        self.cancel = False
        selected_texts = [
            item.data(0, Qt.UserRole) or item.text(0)
            for item in selected_items
        ]
        if self.multiSelection:
            self.selectedItemTexts = selected_texts
            result = selected_texts
        else:
            self.selectedItemText = selected_texts[0]
            result = self.selectedItemText
        self.close()
        self.sigOk.emit(result)
    
    def show(self, block=False):
        super().show(block=False)
        desiredWidthFractionOfScreen = 1/2
        screenGeometry = self.screen().geometry()
        x0, y0 = screenGeometry.left(), screenGeometry.top()
        screenWidth = screenGeometry.width()
        screenHeight = screenGeometry.height()
        screenXCenter = x0 + screenWidth/2
        screenYCenter = y0 + screenHeight/2
        windowLeft = round(
            screenXCenter 
            - screenWidth*desiredWidthFractionOfScreen/2
        )
        windowWidth = round(screenWidth*desiredWidthFractionOfScreen)
        windowHeight = round(screenHeight/2)
        windowTop = y0
        self.resize(windowWidth, windowHeight)
        self.move(windowLeft, windowTop)
        self.raise_()
        self.activateWindow()
        super().show(block=block)
        
class SetupSplitVideoIntoTiffsDialog(QBaseDialog):
    def __init__(self, video_filepath, logger_func=print, parent=None):
        super().__init__(parent)

        self.setWindowTitle('Split video into single-frame TIFFs setup')

        self.logger_func = logger_func
        self.cancel = True

        mainLayout = QVBoxLayout()
        entriesLayout = widgets.FormLayout()

        headerText = ("""
<b>Split video into single-frame TIFFs setup</b><br><br>
<i>Choose destination folder and conversion settings.</i>                     
""")
        headerLabel = QLabel(html_utils.paragraph(headerText))
        self._headerLabel = headerLabel
        self._headerText = headerText

        row = 0
        self.dstFolderPathControl = widgets.FolderPathControl()
        self.dstFolderPathFormWidget = widgets.formWidget(
            self.dstFolderPathControl, 
            labelTextLeft='Destination folder: ',
        )
        entriesLayout.addFormWidget(self.dstFolderPathFormWidget, row=row)

        row += 1
        self.prefixLineEdit = widgets.PrefixFilenameLineEdit('000.tif')
        self.prefixLineEdit.setAlignment(Qt.AlignCenter)
        self.prefixFormWidget = widgets.formWidget(
            self.prefixLineEdit, 
            labelTextLeft='Prefix for output TIFF files: ',
        )
        entriesLayout.addFormWidget(self.prefixFormWidget, row=row)

        row += 1
        dtypes = (
            'uint8',
            'uint16',
            'uint32',
            'float32',
            'float64'
        )
        _, ext = os.path.splitext(video_filepath)
        image_data = load.load_image_file(video_filepath)
        self._SizeT = len(image_data)
        self.dtypeCombobox = widgets.ComboBox()
        self.dtypeCombobox.addItems(dtypes)
        if ext != '.npz':
            dtype = str(image_data.dtype)
            if dtype not in dtypes:
                self.dtypeCombobox.setCurrentText('float64')
            else:
                self.dtypeCombobox.setCurrentText(dtype)
        else:
            dtype = 'uint16'
            self.dtypeCombobox.setCurrentText(dtype)
        
        self.dtypeFormWidget = widgets.formWidget(
            self.dtypeCombobox, 
            stretchWidget=False,
            labelTextLeft='Data type of output TIFF files: ',
        )
        entriesLayout.addFormWidget(self.dtypeFormWidget, row=row)
        
        row += 1
        infoText = html_utils.paragraph(f"""
Choose whether to stop until the last frame that has been tracked.<br><br>
The last tracked frame is the maximum `frame_i` present in the selected 
`acdc_output.csv` file (see parameter below).
""")
        self.onlyUntilTrackedFormWidget = widgets.formWidget(
            widgets.Toggle(), 
            labelTextLeft='Only until tracked: ',
            stretchWidget=False,
            valueGetterName='isChecked',
            addInfoButton=True,
            infoTxt=infoText
        )
        entriesLayout.addFormWidget(self.onlyUntilTrackedFormWidget, row=row)
        self.onlyUntilTrackedFormWidget.widget.toggled.connect(
            self.onlyUntilTrackedToggled
        )

        row += 1
        infoText = html_utils.paragraph(f"""
Choose whether to stop until the last frame where the cell cycle/lineage has been annotated.<br><br>
The last annotated frame is the maximum `frame_i` present in the "cell_cycle_stage" column in the selected 
`acdc_output.csv` file (see parameter below).
""")
        self.onlyUntilAnnotatedFormWidget = widgets.formWidget(
            widgets.Toggle(), 
            labelTextLeft='Only until lineage annotated: ',
            stretchWidget=False,
            valueGetterName='isChecked',
            addInfoButton=True,
            infoTxt=infoText
        )
        entriesLayout.addFormWidget(self.onlyUntilAnnotatedFormWidget, row=row)
        self.onlyUntilAnnotatedFormWidget.widget.toggled.connect(
            self.onlyUntilTrackedToggled
        )

        row += 1
        images_path = os.path.dirname(video_filepath)
        self._images_path = images_path
        acdcOutputFiles = load.get_acdc_output_files(images_path)
        basename, chNames = myutils.getBasenameAndChNames(images_path)
        acdcOutputEndnames = [f[len(basename):] for f in acdcOutputFiles]
        self.acdcOutputEndnamesCombobox = widgets.ComboBox()
        self.acdcOutputEndnamesCombobox.addItems(acdcOutputEndnames)
        self.acdcOutputEndnamesFormWidget = widgets.formWidget(
            self.acdcOutputEndnamesCombobox, 
            stretchWidget=False,
            labelTextLeft='`acdc_output` file with tracking/lineage info: ',
        )
        self.acdcOutputEndnamesFormWidget.setDisabled(True)
        entriesLayout.addFormWidget(self.acdcOutputEndnamesFormWidget, row=row)
        self.dtypeCombobox.setFixedWidth(
            self.acdcOutputEndnamesCombobox.sizeHint().width()
        )
        self.acdcOutputEndnamesCombobox.currentTextChanged.connect(
            self.acdcOutputEndnameChanged
        )

        row += 1
        infoText = html_utils.paragraph(f"""
            Enter number of frames to split.<br><br>
            This number will overwrite the number of frames calculated with 
            "Only until tracked" and "Only until annotated" options.
        """)
        self.untilFrameNumberFormWidget = widgets.formWidget(
            widgets.SpinBox(), 
            labelTextLeft='Number of frames to save: ',
            addInfoButton=True,
            infoTxt=infoText,
            addActivateCheckbox=True,
        )
        self.untilFrameNumberFormWidget.widget.setMinimum(1)
        self.untilFrameNumberFormWidget.widget.setMaximum(self._SizeT)
        self.untilFrameNumberFormWidget.widget.setValue(self._SizeT)
        entriesLayout.addFormWidget(self.untilFrameNumberFormWidget, row=row)

        buttonsLayout = widgets.CancelOkButtonsLayout()

        buttonsLayout.okButton.clicked.connect(self.ok_cb)
        buttonsLayout.cancelButton.clicked.connect(self.close)

        mainLayout.addWidget(headerLabel)
        mainLayout.addSpacing(20)
        mainLayout.addLayout(entriesLayout)
        mainLayout.addSpacing(20)
        mainLayout.addLayout(buttonsLayout)
        
        self.setLayout(mainLayout)
    
    def onlyUntilTrackedToggled(self, checked):
        disabled = (
            not self.onlyUntilTrackedFormWidget.widget.isChecked()
            and not self.onlyUntilAnnotatedFormWidget.widget.isChecked()
        )
        self.acdcOutputEndnamesFormWidget.setDisabled(disabled)
        if disabled:
            self.untilFrameNumberFormWidget.widget.setValue(self._SizeT)
            return

        self.acdcOutputEndnameChanged(
            self.acdcOutputEndnamesCombobox.currentText()
        )

    def acdcOutputEndnameChanged(self, acdcOutputEndname):
        acdcOutputEndname = self.acdcOutputEndnamesCombobox.currentText()
        acdc_df = load.load_acdc_df_file(
            self._images_path, 
            end_name_acdc_df_file=acdcOutputEndname
        )
        if self.onlyUntilTrackedFormWidget.widget.isChecked():
            numFrames = acdc_df['frame_i'].max() + 1
        else:
            try:
                ccs = acdc_df[['cell_cycle_stage']]
            except KeyError:
                ccs = acdc_df[['generation_num_tree']]
            last_index_cca_df = ccs.last_valid_index()
            numFrames = (
                acdc_df.loc[:last_index_cca_df, 'frame_i'].max() + 1
            )

        self.untilFrameNumberFormWidget.widget.setValue(numFrames)

    def sizeHint(self):
        height = super().sizeHint().height()
        width = super().sizeHint().width()
        return QSize(round(width*1.5), height)

    def warnDstFolderPathNotSelected(self):
        txt = html_utils.paragraph(f"""
            The destination folder path is empty.<br><br>
            Please select a destination folder for the output files.<br><br>
            Thank you for your patience!
        """)

        msg = widgets.myMessageBox(wrapText=False)
        msg.warning(self, 'Invalid destination folder', txt)

    def ok_cb(self):
        if not self.dstFolderPathFormWidget.widget.path():
            self.warnDstFolderPathNotSelected()
            return
        
        self.dstFolderPath = self.dstFolderPathFormWidget.widget.path()
        self.prefixText = self.prefixLineEdit.prefix()
        self.dtypeOut = self.dtypeCombobox.currentText()
        self.onlyUntilTracked = (
            self.onlyUntilTrackedFormWidget.widget.isChecked()
        )
        self.onlyUntilAnnotated = (
            self.onlyUntilAnnotatedFormWidget.widget.isChecked()
        )
        self.acdcOutputEndname = self.acdcOutputEndnamesCombobox.currentText()
        numFramesSpinbox = self.untilFrameNumberFormWidget.widget
        self.numFramesToSplit = (
            numFramesSpinbox.value()
            if self.untilFrameNumberFormWidget.activateCheckbox.isChecked()
            else None
        )
        
        self.cancel = False
        self.close()

class SetupCreateTrackastraInputDataDialog(SetupSplitVideoIntoTiffsDialog):
    def __init__(self, video_filepath, logger_func=print, parent=None):
        super().__init__(
            video_filepath, 
            logger_func=logger_func, 
            parent=parent
        )

        self.prefixLineEdit.setText('t')
        self.prefixLineEdit.setDisabled(True)

        self.onlyUntilTrackedFormWidget.widget.setChecked(False)
        self.onlyUntilAnnotatedFormWidget.widget.setChecked(True)

        self.onlyUntilAnnotatedFormWidget.setDisabled(True)
        self.onlyUntilTrackedFormWidget.setDisabled(True)

        self._headerLabel.setText(html_utils.paragraph(
            self._headerText.replace(
                'Split video into single-frame TIFFs setup',
                'Generate Trackastra training data setup'
            )
        ))

        self.setWindowTitle('Generate Trackastra training data setup')

class askZPlaneView(QDialog):
    def __init__(
            self, user_ch_file_paths, user_ch_name, 
            mainWin, version, parent=None, logger_func=print
        ):
        self._parent = parent
        self.cancel = True
        self._user_ch_name = user_ch_name
        self._mainWin = mainWin
        self._version = version
        self._logger_func = logger_func

        super().__init__(parent)
        self.setWindowTitle('Select z-plane view')

        self.visualizeWindows = []

        mainLayout = QVBoxLayout()
        buttonsLayout = QHBoxLayout()

        # Message
        infoTxt = html_utils.paragraph("""
            Enter a <b>z-slice</b> or <b>projection mode</b> to segment for each Position loaded.<br><br>
            <i>NOTE: for more complex selection launch the data prep module</i>
        """)
        infoLabel = QLabel(infoTxt, self)
        infoLabel.setAlignment(Qt.AlignCenter)
        # padding: top, left, bottom, right
        infoLabel.setStyleSheet("padding:0px 0px 8px 0px;")

        self.dataDict = {}

        exp_path_pos_mapper = path.get_exp_path_pos_foldernames_mapper(
            user_ch_file_paths
        )

        columnsLayout = QHBoxLayout()
        mainScrollArea = widgets.ScrollArea()
        mainScrollAreaWidget = QWidget()
        mainScrollAreaWidget.setLayout(columnsLayout)
        mainScrollArea.setWidget(mainScrollAreaWidget)
        self.mainScrollArea = mainScrollArea

        # Form layout widget
        self.spinBoxes = []
        self.tab_idx = 0
        iter_items = exp_path_pos_mapper.items()
        self.groupboxScrollAreas = []
        
        for col, (exp_path, pos_folders_files) in enumerate(iter_items):
            groupboxScrollArea = widgets.ScrollArea()
            self.groupboxScrollAreas.append(groupboxScrollArea)
            groupbox = QGroupBox()
            groupbox.setCheckable(False)
            groupbox.setToolTip(exp_path)
            groupboxLayout = QFormLayout()
            groupbox.setLayout(groupboxLayout)
            groupboxScrollArea.setWidget(groupbox)
            columnsLayout.addWidget(groupboxScrollArea)
            pos_folders = pos_folders_files['pos_foldernames']
            filenames = pos_folders_files['filenames']
            for i, pos_foldername in enumerate(pos_folders):
                img_filename = filenames[i]
                images_path = os.path.join(exp_path, pos_foldername, 'Images')
                img_path = os.path.join(images_path, img_filename)
                spinBox = widgets.SpinBox()
                spinBox.sigTabEvent.connect(self.keyTabEventSpinbox)
                posData = load.loadData(img_path, user_ch_name, QParent=parent)
                posData.getBasenameAndChNames(qparent=self)
                posData.buildPaths()
                posData.loadOtherFiles(
                    load_segm_data=False,
                    load_metadata=True,
                    loadSegmInfo=True,
                )
                spinBox.setMaximum(posData.SizeZ)
                zProjComboBox = QComboBox()
                zProjComboBox.addItems([
                    'single z-slice',
                    'max z-projection',
                    'mean z-projection',
                    'median z-proj.'
                ])

                spinBox.setValue(round(posData.SizeZ/2))
                
                visualizeButton = widgets.viewPushButton(' View')
                visualizeButton.clicked.connect(
                    partial(self.visualize_cb, images_path=images_path)
                )

                dataPrepButton = widgets.dataPrepButton('Launch data prep...')
                dataPrepButton.clicked.connect(
                    partial(self.launch_dataprep, images_path=images_path)
                )

                formLabel = QLabel(html_utils.paragraph(f'{pos_foldername}  '))
                layout = QHBoxLayout()
                layout.addWidget(formLabel, alignment=Qt.AlignRight)
                layout.addWidget(spinBox)
                layout.addWidget(zProjComboBox)
                layout.addWidget(visualizeButton)
                layout.addWidget(dataPrepButton)
                self.dataDict[images_path] = (
                    spinBox, zProjComboBox, posData
                )
                groupboxLayout.addRow(layout)
                self.spinBoxes.append(spinBox)
            
            fm = QFontMetrics(self.font())
            elidedTitle = fm.elidedText(
                exp_path, Qt.ElideLeft, groupbox.sizeHint().width()
            )
            groupbox.setTitle(elidedTitle)

        self.disableControlsDataPreppedPos()

        mainLayout.addWidget(infoLabel, alignment=Qt.AlignCenter)
        mainLayout.addWidget(mainScrollArea)

        okButton = widgets.okPushButton('Ok')
        okButton.setShortcut(Qt.Key_Enter)

        cancelButton = widgets.cancelPushButton('Cancel')

        buttonsLayout.addStretch(1)    
        buttonsLayout.addWidget(cancelButton)
        buttonsLayout.addSpacing(20)

        if posData.SizeT == 1:
            launchDataPrepButton = widgets.dataPrepButton(
                'Launch data prep with all Positions...'
            )
            buttonsLayout.addWidget(launchDataPrepButton)
            launchDataPrepButton.clicked.connect(self.launch_dataprep)

        buttonsLayout.addWidget(okButton)

        okButton.clicked.connect(self.ok_cb)
        cancelButton.clicked.connect(self.close)

        mainLayout.addSpacing(20)
        mainLayout.addLayout(buttonsLayout)

        self.setLayout(mainLayout)

    def disableControlsDataPreppedPos(self):
        for images_path, values in self.dataDict.items():
            posData = values[-1]
            posData.loadOtherFiles(
                load_segm_data=False,
                loadSegmInfo=True,
            )
            disabled = False
            if posData.segmInfo_df is not None:
                segmInfofilenames = (
                    posData.segmInfo_df.index.get_level_values(0).unique()
                )
                for _filename in segmInfofilenames:
                    if _filename.endswith(self._user_ch_name):
                        disabled = True
                        break
            spinBox, zProjComboBox = values[:2]
            if disabled:
                tooltip = (
                    'Disabled because already selected in data prep.\n\n'
                    'Launch data prep if you need to modify it.'
                )
                spinBox.setToolTip(tooltip)
                zProjComboBox.setToolTip(tooltip)
            
            spinBox.setDisabled(disabled)
            zProjComboBox.setDisabled(disabled)

    def keyTabEventSpinbox(self, event, sender):
        self.tab_idx += 1      
        if self.tab_idx >= len(self.spinBoxes):
            self.tab_idx = 0
        focusSpinbox = self.spinBoxes[self.tab_idx]
        focusSpinbox.setFocus()

    def ok_cb(self, event):
        self.cancel = False
        for spinBox, zProjComboBox, posData in self.dataDict.values():
            if not spinBox.isEnabled():
                continue
            
            filename = posData.filename
            if posData.segmInfo_df is None:
                df = myutils.getDefault_SegmInfo_df(posData, filename)
                posData.segmInfo_df = df
            
            if filename not in posData.segmInfo_df.index:
                df = myutils.getDefault_SegmInfo_df(posData, filename)
                posData.segmInfo_df = pd.concat([df, posData.segmInfo_df])
            
            posData.segmInfo_df.loc[filename, 'z_slice_used_dataPrep'] = (
                spinBox.value()
            )
            posData.segmInfo_df.loc[filename, 'which_z_proj'] = (
                zProjComboBox.currentText()
            )
            posData.segmInfo_df.loc[filename, 'is_from_dataPrep'] = (
                False
            )
            posData.segmInfo_df.to_csv(posData.segmInfo_df_csv_path)

        self.close()
    
    def closeEvent(self, event):
        for window in self.visualizeWindows:
            window.close()

    @disableWindow
    def visualize_cb(self, checked=True, images_path=None):
        if images_path is None:
            return

        spinBox, zProjComboBox, posData = self.dataDict[images_path]
        print('Loading image data...')
        posData.loadImgData()
        posData.frame_i = spinBox.value()-1
        win = plot.imshow(
            posData.img_data, 
            lut='gray',
            figure_title=posData.relPath,
            block=False,
            parent=self
        )
        self.visualizeWindows.append(win)

    def launch_dataprep(self, checked=True, images_path=None):
        if images_path is not None:
            exp_path = os.path.dirname(images_path)
            posData = self.dataDict[images_path][-1]
            user_ch_file_paths = [posData.imgPath]
        else:
            user_ch_file_paths = []
            for images_path, values in self.dataDict.items():
                posData = values[-1]
                user_ch_file_paths.append(posData.imgPath)
        
        self._launch_dataprep(exp_path, user_ch_file_paths)

    @disableWindow
    def _launch_dataprep(self, exp_path, user_ch_file_paths):
        from cellacdc.dataPrep import launchDataPrepSelectZPlane

        cancel = launchDataPrepSelectZPlane(
            exp_path, 
            user_ch_file_paths, 
            self._user_ch_name, 
            mainWin=self._mainWin, 
            version=self._version,
            logger_func=self._logger_func,
            parent=self._parent
        )
        if not cancel:
            self.disableControlsDataPreppedPos()

    def exec_(self):
        self.show(block=True)

    def show(self, block=False):
        screenSize = self.screen().size()
        maxWidth = screenSize.width() - 50
        maxHeight = screenSize.height() - 100
        width, height = 0, 0
        for scrollArea in self.groupboxScrollAreas:
            width += scrollArea.minimumWidthNoScrollbar()
            scrollAreaHeight = scrollArea.minimumHeightNoScrollbar()
            if scrollAreaHeight > height:
                height = scrollAreaHeight
        
        width += 70
        height += (
            self.sizeHint().height() 
            - self.mainScrollArea.sizeHint().height()
        )

        if width > maxWidth:
            width = maxWidth
        
        if height > maxHeight:
            height = maxHeight

        _window_stacking.set_window_flags_on_top(self, Qt.Window)
        super().show()
        self.resize(width, height)
        self.move(25, 50)
        if block:
            self.loop = QEventLoop()
            self.loop.exec_()

    def closeEvent(self, event):
        if hasattr(self, 'loop'):
            self.loop.exit()


class ReStructTiffDataStructureSetupDialogue(QBaseDialog):
    DIMENSIONS = (
        ('channels', 'Channels', 'One file per channel', 'e.g. C or S'),
        ('timepoints', 'Timepoints', 'One file per timepoint', 'e.g. T'),
        ('z_slices', 'Z-slices', 'One file per z-slice', 'e.g. Z'),
    )

    def __init__(self, parent=None):
        super().__init__(parent)

        self.setWindowTitle('Loose TIFF data structure setup')
        self.cancel = True
        self.selectedOptions = {}
        self.dimensionControls = {}
        self.channelEntries = []

        mainLayout = QVBoxLayout()

        infoText = html_utils.paragraph("""
            Select the source and destination folders, then specify how each
            dimension is represented in your TIFF files.<br><br>
            
            Choose <b>One file per ...</b> when that dimension is encoded in
            filenames, and enter the filename marker that comes before its
            index
            <br>(for example, <code>_z</code> in 
            <code>tile_x001_y001_z001.tif</code>).<br><br>
            
            Choose <b>In file</b> when
            the dimension is stored in the TIFF and enter its axis index<br>
            (for example, if the shape of the image is 
            <code>(T, Z, Y, X)</code>, the 
            axis index for <code>T</code> is 0, and for <code>Z</code> 
            it's 1).
            <br>
        """)
        mainLayout.addWidget(QLabel(infoText))

        pathsForm = QFormLayout()

        self.sourceFolderPathControl = widgets.FolderPathControl(
            add_browse_recent=True,
            add_open_in_file_manager=True
        )
        pathsForm.addRow('Source folder:', self.sourceFolderPathControl)

        self.dstFolderPathControl = widgets.FolderPathControl(
            add_browse_recent=True,
            add_open_in_file_manager=True
        )
        pathsForm.addRow('Destination folder:', self.dstFolderPathControl)

        self.segmFolderPathControl = widgets.FolderPathControl(
            add_browse_recent=True,
            add_open_in_file_manager=True
        )
        pathsForm.addRow('Segmentation mask folder (optional):',
                         self.segmFolderPathControl)

        self.baseNameLE = widgets.alphaNumericLineEdit()
        self.baseNameLE.setPlaceholderText('Optional')
        pathsForm.addRow('Basename (optional):', self.baseNameLE)

        pathsForm.addItem(QSpacerItem(20, 20))

        self.positionNameLE = widgets.ReadOnlyLineEdit()
        self.positionNameLE.setPlaceholderText(
            'After set up, here you can preview first position identifier'
        )
        pathsForm.addRow('Position identifier preview:', self.positionNameLE)

        self.shapeLE = widgets.ReadOnlyLineEdit()
        self.shapeLE.setPlaceholderText(
            'After set up, here you can see the shape of the first TIFF file'
        )
        pathsForm.addRow('Shape of first TIFF file:', self.shapeLE)

        mainLayout.addLayout(pathsForm)
        mainLayout.addSpacing(20)

        self.numberChannelsSpinBox = QSpinBox()
        self.numberChannelsSpinBox.setRange(1, 64)
        self.numberChannelsSpinBox.setValue(1)
        self.numberChannelsSpinBox.valueChanged.connect(
            self._rebuild_channel_rows
        )
        self.channelRowsLayout = QVBoxLayout()

        for key, title, perFileText, axisPlaceholder in self.DIMENSIONS:
            group = self._make_dimension_group(
                key, title, perFileText, axisPlaceholder
            )
            mainLayout.addWidget(group)

        mainLayout.addWidget(self._make_metadata_group())

        mainLayout.addStretch()

        self.sourceFolderPathControl.sigValueChanged.connect(
            self.srcFolderPathSelected
        )
        self.dstFolderPathControl.sigValueChanged.connect(
            self.dstFolderPathSelected
        )

        buttonsLayout = widgets.CancelOkButtonsLayout()

        loadRecipeButton = widgets.OpenFilePushButton('Load saved recipe...')
        self.loadRecipeButton = loadRecipeButton
        buttonsLayout.insertWidget(3, loadRecipeButton)
        
        saveRecipeButton = widgets.savePushButton('Save current recipe...')
        self.saveRecipeButton = saveRecipeButton
        buttonsLayout.insertWidget(3, saveRecipeButton)
        
        loadLastParametersButton = widgets.reloadPushButton(
            'Load last parameters'
        )
        self.loadLastParametersButton = loadLastParametersButton
        buttonsLayout.insertWidget(3, loadLastParametersButton)

        viewFirstImageButton = widgets.viewPushButton('View first image...')
        buttonsLayout.insertWidget(3, viewFirstImageButton)

        loadLastParametersButton.clicked.connect(self.loadLastParameters)
        loadRecipeButton.clicked.connect(self.loadRecipe)
        saveRecipeButton.clicked.connect(self.saveRecipe)
        viewFirstImageButton.clicked.connect(self.viewFirstImage)

        buttonsLayout.okButton.clicked.connect(self.ok_cb)
        buttonsLayout.cancelButton.clicked.connect(self.close)
        mainLayout.addSpacing(20)
        mainLayout.addLayout(buttonsLayout)

        self.setLayout(mainLayout)

    def _make_dimension_group(
            self, key, title, perFileText, axisPlaceholder
        ):
        groupBox = QGroupBox(title)
        groupLayout = QVBoxLayout(groupBox)

        radioLayout = QHBoxLayout()
        buttonGroup = QButtonGroup(groupBox)
        buttons = {}

        options = (
            ('not_present', 'Not present'),
            ('per_file', perFileText),
            ('in_file', 'In file'),
        )

        for mode, text in options:
            button = QRadioButton(text)
            buttonGroup.addButton(button)
            radioLayout.addWidget(button)
            buttons[mode] = button
            button.setChecked(mode == 'not_present')

        groupLayout.addLayout(radioLayout)

        detailRow = QWidget(groupBox)
        detailLayout = QHBoxLayout(detailRow)
        detailLayout.setContentsMargins(0, 0, 0, 0)

        detailLabel = QLabel()
        detailLE = QLineEdit()
        detailLayout.addWidget(detailLabel)
        detailLayout.addWidget(detailLE, stretch=1)
        groupLayout.addWidget(detailRow)

        controls = {
            'buttons': buttons,
            'detailRow': detailRow,
            'detailLabel': detailLabel,
            'detailLE': detailLE,
        }
        self.dimensionControls[key] = controls

        if key == 'channels':
            countLayout = QHBoxLayout()
            countLayout.addWidget(QLabel('Number of channels:'))
            countLayout.addWidget(self.numberChannelsSpinBox)
            countLayout.addStretch()
            groupLayout.addSpacing(10)
            groupLayout.addLayout(countLayout)
            groupLayout.addSpacing(10)

            groupLayout.addWidget(
                QLabel('Channel names (and filename identifiers, if split):')
            )
            groupLayout.addLayout(self.channelRowsLayout)

        for mode, button in buttons.items():
            button.toggled.connect(
                lambda checked, k=key, m=mode:
                    self._update_dimension_control(k, m) if checked else None
            )

        detailLE.textChanged.connect(self.updatePositionNamePreview)
        self._update_dimension_control(key, 'not_present')
        return groupBox

    def _make_metadata_group(self):
        groupBox = QGroupBox('Metadata')
        groupLayout = QGridLayout(groupBox)

        row = 0
        self.PhysicalSizeX_DSB = QDoubleSpinBox()
        self.PhysicalSizeX_DSB.setAlignment(Qt.AlignCenter)
        self.PhysicalSizeX_DSB.setMaximum(2147483647.0)
        self.PhysicalSizeX_DSB.setSingleStep(0.001)
        self.PhysicalSizeX_DSB.setDecimals(7)
        self.PhysicalSizeX_DSB.setValue(1.0)
        groupLayout.addWidget(
            QLabel('Pixel width (X):  '), row, 0, alignment=Qt.AlignRight
        )
        groupLayout.addWidget(self.PhysicalSizeX_DSB, row, 1)
        groupLayout.addWidget(QLabel('μm'), row, 2)

        row += 1
        self.PhysicalSizeY_DSB = QDoubleSpinBox()
        self.PhysicalSizeY_DSB.setAlignment(Qt.AlignCenter)
        self.PhysicalSizeY_DSB.setMaximum(2147483647.0)
        self.PhysicalSizeY_DSB.setSingleStep(0.001)
        self.PhysicalSizeY_DSB.setDecimals(7)
        self.PhysicalSizeY_DSB.setValue(1.0)
        groupLayout.addWidget(
            QLabel('Pixel height (Y):  '), row, 0, alignment=Qt.AlignRight
        )
        groupLayout.addWidget(self.PhysicalSizeY_DSB, row, 1)
        groupLayout.addWidget(QLabel('μm'), row, 2)

        row += 1
        self.PhysicalSizeZ_DSB = QDoubleSpinBox()
        self.PhysicalSizeZ_DSB.setAlignment(Qt.AlignCenter)
        self.PhysicalSizeZ_DSB.setMaximum(2147483647.0)
        self.PhysicalSizeZ_DSB.setSingleStep(0.001)
        self.PhysicalSizeZ_DSB.setDecimals(7)
        self.PhysicalSizeZ_DSB.setValue(1.0)
        groupLayout.addWidget(
            QLabel('Voxel depth (Z):  '), row, 0, alignment=Qt.AlignRight
        )
        groupLayout.addWidget(self.PhysicalSizeZ_DSB, row, 1)
        groupLayout.addWidget(QLabel('μm'), row, 2)

        row += 1
        self.TimeIncrement_DSB = widgets.FloatLineEdit(
            allowNegative=False, warningValues={1.0}
        )
        self.TimeIncrement_DSB.setValue(1.0)
        self.TimeIncrement_DSB.setMinimum(0.0)
        groupLayout.addWidget(
            QLabel('Frame interval:  '), row, 0, alignment=Qt.AlignRight
        )
        groupLayout.addWidget(self.TimeIncrement_DSB, row, 1)

        self.TimeIncrementUnit_CB = QComboBox()
        self.TimeIncrementUnit_CB.addItems(
            ['ms', 'seconds', 'minutes', 'hours']
        )
        self.TimeIncrementUnit_CB.setCurrentText('seconds')
        groupLayout.addWidget(
            self.TimeIncrementUnit_CB, row, 2, alignment=Qt.AlignLeft
        )

        groupLayout.setColumnStretch(1, 1)
        return groupBox

    def metadata(self):
        """Return the metadata entered by the user.

        Physical sizes are in μm, while the time increment is in the unit
        returned in `TimeIncrementUnit`.
        """
        return {
            'PhysicalSizeX': self.PhysicalSizeX_DSB.value(),
            'PhysicalSizeY': self.PhysicalSizeY_DSB.value(),
            'PhysicalSizeZ': self.PhysicalSizeZ_DSB.value(),
            'TimeIncrement': self.TimeIncrement_DSB.value(),
            'TimeIncrementUnit': self.TimeIncrementUnit_CB.currentText(),
        }

    def setMetadata(self, metadata):
        if not metadata:
            return

        for key in ('PhysicalSizeX', 'PhysicalSizeY', 'PhysicalSizeZ'):
            value = metadata.get(key)
            if value is not None:
                getattr(self, f'{key}_DSB').setValue(float(value))

        TimeIncrement = metadata.get('TimeIncrement')
        if TimeIncrement is not None:
            self.TimeIncrement_DSB.setValue(float(TimeIncrement))

        TimeIncrementUnit = metadata.get('TimeIncrementUnit')
        if TimeIncrementUnit is not None:
            self.TimeIncrementUnit_CB.setCurrentText(TimeIncrementUnit)

    def metadataDataFrame(self):
        """Return the metadata as a Cell-ACDC metadata DataFrame.

        The DataFrame has index named 'Description' and a single column
        'values', like the `metadata.csv` files saved by Cell-ACDC.
        `TimeIncrement` is converted to seconds (Cell-ACDC convention).
        """
        metadata = self.metadata()
        TimeIncrementUnit = metadata['TimeIncrementUnit']
        toSecondsFactor = {
            'ms': 1e-3, 'seconds': 1.0, 'minutes': 60.0, 'hours': 3600.0
        }[TimeIncrementUnit]
        TimeIncrement = metadata['TimeIncrement']*toSecondsFactor

        values = {
            'TimeIncrement': TimeIncrement,
            'PhysicalSizeZ': metadata['PhysicalSizeZ'],
            'PhysicalSizeY': metadata['PhysicalSizeY'],
            'PhysicalSizeX': metadata['PhysicalSizeX'],
        }
        for c, (nameLE, _) in enumerate(self.channelEntries):
            values[f'channel_{c}_name'] = nameLE.text().strip()

        df = pd.DataFrame({
            'Description': list(values.keys()),
            'values': list(values.values())
        }).set_index('Description')

        return df

    def _get_dimension_mode(self, key):
        controls = self.dimensionControls[key]
        for mode, button in controls['buttons'].items():
            if button.isChecked():
                return mode
        return 'not_present'

    def _update_dimension_control(self, key, mode):
        controls = self.dimensionControls[key]
        detailRow = controls['detailRow']
        detailLabel = controls['detailLabel']
        detailLE = controls['detailLE']

        showDetail = (
            mode != 'not_present'
            and not (key == 'channels' and mode == 'per_file')
        )
        detailRow.setVisible(showDetail)
        detailLE.setEnabled(showDetail)
        detailLabel.setEnabled(showDetail)

        if mode == 'per_file':
            detailLabel.setText('Filename marker:')
            detailLE.setPlaceholderText(
                'e.g. _z; the slice/frame index follows the marker'
            )
            detailLE.setValidator(None)
        elif mode == 'in_file':
            detailLabel.setText('Axis index in TIFF:')
            validPattern = '[0-4]'
            regExpr = QRegularExpression(validPattern)
            detailLE.setValidator(QRegularExpressionValidator(regExpr))
            if key == 'channels':
                shape_eg = '(C, T, Y, X)'
                eg_text = 'C is 0, and for T it is 1'
            elif key == 'timepoints':
                shape_eg = '(C, T, Y, X)'
                eg_text = 'T is 1, and for C it is 0'
            else:
                shape_eg = '(T, Z, Y, X)'
                eg_text = 'T is 0, and for Z it is 1'
            detailLE.setPlaceholderText(
                f'e.g., if the shape is {shape_eg}, the axis index for '
                f'{eg_text}'
            )
            if key == 'channels':
                detailLE.textChanged.connect(self.updateNumberOfChannels)

        if key == 'channels':
            self.numberChannelsSpinBox.setReadOnly(mode == 'in_file')
            channelsPresent = mode != 'not_present'
            self.numberChannelsSpinBox.setEnabled(channelsPresent)
            if not channelsPresent:
                self.numberChannelsSpinBox.setValue(1)
            self._rebuild_channel_rows()
        
        self.updatePositionNamePreview()

    def _rebuild_channel_rows(self, *args):
        previousValues = [
            (nameLE.text(), tokenLE.text())
            for nameLE, tokenLE in self.channelEntries
        ]

        while self.channelRowsLayout.count():
            item = self.channelRowsLayout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

        self.channelEntries = []
        mode = self._get_dimension_mode('channels')
        count = self.numberChannelsSpinBox.value()

        for index in range(count):
            rowWidget = QWidget()
            rowLayout = QHBoxLayout(rowWidget)
            rowLayout.setContentsMargins(0, 0, 0, 0)

            rowLayout.addWidget(QLabel(f'{index + 1}.'))

            nameLE = widgets.alphaNumericLineEdit()
            nameLE.setPlaceholderText(f'Channel {index + 1} name')
            if index < len(previousValues) and previousValues[index][0]:
                nameLE.setText(previousValues[index][0])
            else:
                nameLE.setText(f'Channel_{index + 1}')
            rowLayout.addWidget(nameLE, stretch=2)

            tokenLE = QLineEdit()
            tokenLE.setPlaceholderText(
                'Filename identifier, e.g. GFP'
            )
            if index < len(previousValues):
                tokenLE.setText(previousValues[index][1])
            tokenLE.setVisible(mode == 'per_file')
            rowLayout.addWidget(tokenLE, stretch=1)

            self.channelRowsLayout.addWidget(rowWidget)
            self.channelEntries.append((nameLE, tokenLE))

            tokenLE.textChanged.connect(self.updatePositionNamePreview)

    def updatePositionNamePreview(self, *args):
        folder = self.sourceFolderPathControl.path()
        if not folder or not os.path.isdir(folder):
            self.positionNameLE.clear()
            return

        tiffFiles = [
            name for name in myutils.listdir(folder)
            if os.path.isfile(os.path.join(folder, name))
            and name.lower().endswith(('.tif', '.tiff'))
        ]
        if not tiffFiles:
            self.positionNameLE.clear()
            return

        # Use the first TIFF in natural filename order as the preview example.
        filename = natsorted(tiffFiles)[0]
        stem = filename
        for suffix in ('.ome.tiff', '.ome.tif', '.tiff', '.tif'):
            if stem.lower().endswith(suffix):
                stem = stem[:-len(suffix)]
                break

        def removeMarker(text, marker):
            if not marker:
                return None

            matches = list(re.finditer(
                re.escape(marker) + r'\d+',
                text,
                flags=re.IGNORECASE,
            ))
            if len(matches) != 1:
                return None

            match = matches[0]
            return text[:match.start()] + text[match.end():]

        # Remove timepoint and z identifiers when those dimensions are per-file.
        for key in ('timepoints', 'z_slices'):
            if self._get_dimension_mode(key) != 'per_file':
                continue

            marker = self.dimensionControls[key]['detailLE'].text().strip()
            stem = removeMarker(stem, marker)
            if stem is None:
                self.positionNameLE.clear()
                self.positionNameLE.setToolTip(
                    f'Could not find exactly one numeric {key} marker '
                    f'in {filename!r}.'
                )
                return

        # For per-file channels, remove the matching channel filename identifier.
        if self._get_dimension_mode('channels') == 'per_file':
            matches = []
            for _, tokenLE in self.channelEntries:
                token = tokenLE.text().strip()
                if not token:
                    continue
                found = list(re.finditer(
                    re.escape(token), stem, flags=re.IGNORECASE
                ))
                if len(found) == 1:
                    matches.append(found[0])

            if len(matches) != 1:
                self.positionNameLE.clear()
                self.positionNameLE.setToolTip(
                    f'Could not identify exactly one channel token in '
                    f'{filename!r}.'
                )
                return

            match = matches[0]
            stem = stem[:match.start()] + stem[match.end():]

        positionName = re.sub(r'[_\-. ]{2,}', '_', stem).strip('_-. ')
        self.positionNameLE.setText(positionName or 'Position')
        self.positionNameLE.setToolTip(f'Preview from {filename}')

    def _warn(self, message):
        msg = widgets.myMessageBox(wrapText=False)
        msg.warning(
            self,
            'Incomplete setup',
            html_utils.paragraph(message),
        )
    
    def warnSourceFolderNotSetupCorrectly(self):
        txt = html_utils.paragraph(f"""
            The source folder path is not valid.<br><br>
            Please select a source folder to go through the setup process.<br><br>
            Thank you for your patience!
        """)

        msg = widgets.myMessageBox(wrapText=False)
        msg.warning(self, 'Invalid source folder', txt)

    def ok_cb(self):
        sourceFolder = self.sourceFolderPathControl.path()
        destinationFolder = self.dstFolderPathControl.path()

        if not sourceFolder:
            self._warn('Select a source folder.')
            return
        if not destinationFolder:
            self._warn('Select a destination folder.')
            return
        
        if self.selectedOptions.get('files') is None:
            self.warnSourceFolderNotSetupCorrectly()
            return

        dimensionOptions = self.dimensionOptions()
        if dimensionOptions is None:
            return
        self.saveLastParameters(dimensionOptions)

        self.selectedOptions['source_folder'] = sourceFolder
        self.selectedOptions['destination_folder'] = destinationFolder
        self.selectedOptions['segmentation_mask_folder'] = (
            self.segmFolderPathControl.path()
        )
        self.selectedOptions['basename'] = (
            self.baseNameLE.text().strip() or None
        )
        self.selectedOptions['dimensions'] = dimensionOptions
        self.selectedOptions['metadata'] = self.metadata()
        self.selectedOptions['metadata_df'] = self.metadataDataFrame()

        self.cancel = False
        self.close()
    
    @exception_handler
    def srcFolderPathSelected(self, srcFolderPath):
        self.selectedOptions['files'] = None
        self.shapeLE.setText('')

        ls = natsorted(myutils.listdir(srcFolderPath))
        files = [
            filename for filename in ls
            if os.path.isfile(os.path.join(srcFolderPath, filename))
        ]
        if not files:
            msg = widgets.myMessageBox(wrapText=False)
            txt = html_utils.paragraph(
                'The following folder<br><br>'
                f'<code>{srcFolderPath}</code><br><br>'
                '<b>does not contain any file!</b><br>'
            )
            msg.addShowInFileManagerButton(srcFolderPath)
            msg.critical(
                self, 'Multiple extensions detected', txt
            )
            return []
        all_ext = [
            os.path.splitext(filename)[1] for filename in ls
            if os.path.isfile(os.path.join(srcFolderPath, filename))
        ]
        counter = Counter(all_ext)
        unique_ext = list(counter.keys())
        is_ext_unique = len(unique_ext) == 1
        most_common_ext, _ = counter.most_common(1)[0]
        if not is_ext_unique:
            msg = widgets.myMessageBox(wrapText=False)
            txt = html_utils.paragraph(
                'The following folder<br><br>'
                f'<code>{srcFolderPath}</code><br><br>'
                'contains <b>files with different file extensions</b> '
                f'(extensions detected: {unique_ext})<br><br>'
                f'However, the most common extension is <b>{most_common_ext}</b>, '
                'do you want to proceed with<br>'
                f'loading only files with extension <b>{most_common_ext}</b>?'
            )
            _, proceedWithMostCommon = msg.warning(
                self, 'Multiple extensions detected', txt,
                buttonsTexts=('Cancel', 'Yes')
            )
            if proceedWithMostCommon == msg.clickedButton:
                files = [
                    filename for filename in files
                    if os.path.splitext(filename)[1] == most_common_ext
                ]
                otherExt = [ext for ext in unique_ext if ext != most_common_ext]
            else:
                return []

        self.selectedOptions['files'] = files

        myutils.addToRecentPaths(srcFolderPath)

        self.updatePositionNamePreview()
        self.updateShapePreview()
    
    def updateShapePreview(self):
        first_file = self.selectedOptions['files'][0]
        first_tiff_filepath = os.path.join(
            self.sourceFolderPathControl.path(), first_file
        )

        with tifffile.TiffFile(first_tiff_filepath) as tif:
            if not tif.series:
                raise ValueError(f'No image series found in {path.name}.')
            series = tif.series[0]
            shape = tuple(series.shape)
        
        self.shapeLE.setText(str(shape))

        if self._get_dimension_mode('channels') == 'in_file':
            axis_text = self.dimensionControls['channels']['detailLE'].text()
            try:
                channel_axis = int(axis_text)
            except ValueError:
                return
            if 0 <= channel_axis < len(shape):
                self.updateNumberOfChannels(axis_text)
    
    def dstFolderPathSelected(self, dstFolderPath):
        self.selectedOptions['overwrite_destination'] = False
        self.selectedOptions['create_new_position_destination'] = False

        pos_foldernames = myutils.get_pos_foldernames(dstFolderPath)

        if not pos_foldernames:
            return
        
        msg = widgets.myMessageBox(wrapText=False)
        txt = html_utils.paragraph(
            'The selected destination folder <b>already contains Position folders</b>.<br><br>'
            'Do you want to <b>overwrite</b> all of its content, '
            'or <b>create new</b> Position folders?'
        )
        _, overwriteButton, createNewButton = msg.warning(
           self, 'Warning: existing Position folders detected!', txt,
           buttonsTexts=(
               'Cancel', 
               'Overwrite', 
               widgets.newFilePushButton('Create new Position folders'),
            ),
           path_to_browse=dstFolderPath
        )

        overwrite = overwriteButton == msg.clickedButton
        create_new = createNewButton == msg.clickedButton

        self.selectedOptions['overwrite_destination'] = overwrite
        self.selectedOptions['create_new_position_destination'] = create_new
    
    def viewFirstImage(self):
        if self.selectedOptions.get('files') is None:
            self.warnSourceFolderNotSetupCorrectly()
            return
        
        first_file = self.selectedOptions['files'][0]
        first_tiff_filepath = os.path.join(
            self.sourceFolderPathControl.path(), first_file
        )

        with tifffile.TiffFile(first_tiff_filepath) as tif:
            image = tif.series[0].asarray()
        
        from cellacdc import plot
        plot.imshow(image, axis_titles=[first_file])
    
    def updateNumberOfChannels(self, axis_index_str):
        if not axis_index_str:
            return
            
        axis_index = int(axis_index_str)
        shape_str = self.shapeLE.text()
        try:
            shape = ast.literal_eval(shape_str)
        except Exception as err:
            return 

        if not 0 <= axis_index < len(shape):
            return

        num_channels = shape[axis_index]
        self.numberChannelsSpinBox.setValue(num_channels)
    
    def saveRecipe(self):
        os.makedirs(restruct_files_recipes_path, exist_ok=True)
        folder_content = myutils.listdir(restruct_files_recipes_path)
        num_recipes = len(folder_content)
        default_text = f'{num_recipes + 1}'

        win = filenameDialog(
            title='Save recipe',
            basename='datastruct_restructure_recipe',
            ext='.json',
            allowEmpty=False,
            defaultEntry=default_text,
            hintText='Insert a <b>filename</b> for the current recipe:',
            parent=self,
        )
        win.exec_()
        if win.cancel:
            return 

        json_filepath = os.path.join(restruct_files_recipes_path, win.filename)
        dimensionOptions = self.dimensionOptions()
        if dimensionOptions is None:
            return

        recipe = {**dimensionOptions, 'metadata': self.metadata()}
        with open(json_filepath, 'w') as f:
            json.dump(recipe, f, indent=2)
        
        self.saveRecipeButton.confirmAction()
    
    def warnNoRecipesAvailable(self):
        message = (
            'There are no recipes available.<br><br>'
            'You can save recipes by clicking on the '
            '<code>Save current recipe...</code> button.'
        )
        msg = widgets.myMessageBox(wrapText=False)
        msg.warning(
            self,
            'No recipes available',
            html_utils.paragraph(message),
        )

    def selectRecipeFilepath(self):
        if not os.path.exists(restruct_files_recipes_path):
            self.warnNoRecipesAvailable()
            return

        availableRecipes = []
        displayNameToFilenameMapper = {}
        for file in myutils.listdir(restruct_files_recipes_path):
            if not file.startswith('datastruct_restructure_recipe'):
                continue

            if not file.lower().endswith('.json'):
                continue

            parts = file.split(f'datastruct_restructure_recipe_', 1)
            if len(parts) != 2:
                continue

            endname = parts[1]
            filepath = os.path.join(restruct_files_recipes_path, file)
            modified_on = datetime.datetime.fromtimestamp(
                os.path.getmtime(filepath)
            ).strftime(r'%Y/%m/%d %H:%M')
            availableRecipes.append((endname, modified_on))
            displayNameToFilenameMapper[endname] = file
        
        if not availableRecipes:
            self.warnNoRecipesAvailable()
            return

        selectRecipeWin = QTreeDialog(
            availableRecipes,
            headerLabels=['Name', 'Date Modified'],
            title='Select recipe',
            infoText='Select recipe to load:<br>',
            parent=self,
            path_to_browse=restruct_files_recipes_path,
        )
        selectRecipeWin.exec_()
        if selectRecipeWin.cancel:
            return
        
        selected_endname = selectRecipeWin.selectedText
        filename = displayNameToFilenameMapper.get(selected_endname)

        return os.path.join(restruct_files_recipes_path, filename)

    def loadRecipe(self):
        filepath = self.selectRecipeFilepath()
        if filepath is None:
            return

        with open(filepath, 'r') as f:
            savedOptions  = json.load(f)
        
        self.setDimensionOptions(savedOptions)

        self.loadRecipeButton.confirmAction()
    
    def loadLastParameters(self):
        if not os.path.exists(restruct_files_recipes_path):
            self.warnNoRecipesAvailable()
            return

        if not myutils.listdir(restruct_files_recipes_path):
            self.warnNoRecipesAvailable()
            return
        
        for file in myutils.listdir(restruct_files_recipes_path):
            if file.startswith('_last_setup'):
                break
        else:
            self.warnNoRecipesAvailable()
            return
        
        filepath = os.path.join(restruct_files_recipes_path, file)
        with open(filepath, 'r') as f:
            savedOptions  = json.load(f)
        
        self.setDimensionOptions(savedOptions)

        self.loadLastParametersButton.confirmAction()
    
    def saveLastParameters(self, dimensionOptions):
        os.makedirs(restruct_files_recipes_path, exist_ok=True)
        filepath = os.path.join(restruct_files_recipes_path, '_last_setup.json')
        recipe = {**dimensionOptions, 'metadata': self.metadata()}
        with open(filepath, 'w') as f:
            json.dump(recipe, f, indent=2)

    def dimensionOptions(self):
        dimensionOptions = {}
        for key, _, _, _ in self.DIMENSIONS:
            mode = self._get_dimension_mode(key)
            controls = self.dimensionControls[key]
            detail = controls['detailLE'].text().strip()

            if mode == 'in_file' and not detail:
                self._warn(f'Enter the TIFF axis label for {key}.')
                return
            if mode == 'per_file' and key != 'channels' and not detail:
                self._warn(f'Enter the filename marker for {key}.')
                return

            dimensionOptions[key] = {'mode': mode}
            if mode == 'in_file':
                dimensionOptions[key]['axis'] = detail
            elif mode == 'per_file' and key != 'channels':
                dimensionOptions[key]['filename_marker'] = detail

        channelNames = [
            nameLE.text().strip()
            for nameLE, _ in self.channelEntries
        ]
        if any(not name for name in channelNames):
            self._warn('Enter a name for every channel.')
            return
        if len({name.casefold() for name in channelNames}) != len(channelNames):
            self._warn('Channel names must be unique.')
            return

        channelsMode = dimensionOptions['channels']['mode']
        channelOptions = []
        for nameLE, tokenLE in self.channelEntries:
            channel = {'name': nameLE.text().strip()}
            if channelsMode == 'per_file':
                token = tokenLE.text().strip()
                if not token:
                    self._warn(
                        'Enter a filename identifier for every channel.'
                    )
                    return
                channel['filename_identifier'] = token
            channelOptions.append(channel)

        dimensionOptions['channels']['count'] = len(channelOptions)
        dimensionOptions['channels']['names'] = channelOptions

        return dimensionOptions
    
    def setDimensionOptions(self, options):
        for key, _, _, _ in self.DIMENSIONS:
            dimension = options.get(key, {'mode': 'not_present'})
            mode = dimension.get('mode', 'not_present')

            controls = self.dimensionControls[key]
            button = controls['buttons'].get(mode)
            if button is None:
                raise ValueError(f'Unknown mode {mode!r} for {key}')

            button.setChecked(True)
            self._update_dimension_control(key, mode)

            if mode == 'in_file':
                value = dimension.get(
                    'axis_index',
                    dimension.get('axis', ''),
                )
            elif mode == 'per_file' and key != 'channels':
                value = dimension.get('filename_marker', '')
            else:
                value = ''

            controls['detailLE'].setText(
                '' if value is None else str(value)
            )

        channels = options.get('channels', {})
        channelOptions = channels.get('names', [])
        channelCount = channels.get('count', len(channelOptions) or 1)

        if (
            self._get_dimension_mode('channels') == 'not_present'
            and channelCount != 1
        ):
            raise ValueError(
                'A channel configuration marked "Not present" must have '
                'exactly one channel.'
            )

        self.numberChannelsSpinBox.setValue(channelCount)
        self._rebuild_channel_rows()

        for (nameLE, tokenLE), channel in zip(
                self.channelEntries, channelOptions
            ):
            nameLE.setText(channel.get('name', ''))
            tokenLE.setText(channel.get('filename_identifier', ''))

        self.setMetadata(options.get('metadata'))

        self.updatePositionNamePreview()