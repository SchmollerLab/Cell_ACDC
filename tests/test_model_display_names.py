"""Model lists and menus show display names (`model_modules.MODEL_DISPLAY_NAMES`,
e.g. "Cellpose-SAM (v4)" for `cellpose_v4`), while the folder name stays the
model's ID everywhere else (environments, saved parameters, workflow files):
`get_list_of_models` returns folder names and `QDialogSelectModel` returns the
folder names of the shown items (issue #1262)."""
import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from qtpy.QtCore import Qt
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QApplication, QPushButton

from cellacdc import cellacdc_path
from cellacdc.gui.main_window import segmentation as gui_segmentation
from cellacdc.myutils import model_modules, segm_models
from cellacdc.shared.dialogs import model_selection as dialogs_model_selection
from cellacdc.shared.widgets import item_views as widgets_item_views

pytestmark = pytest.mark.gui


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def test_display_names_belong_to_model_folders():
    for folder_name, display_name in model_modules.MODEL_DISPLAY_NAMES.items():
        # Not `config.segm_model_names`: it leaves out the models of the
        # main environment (thresholding)
        assert os.path.isfile(os.path.join(
            cellacdc_path, 'models', folder_name, 'acdcSegment.py'
        ))
        assert model_modules.model_display_name(folder_name) == display_name
        assert model_modules.model_folder_name(display_name) == folder_name
    assert model_modules.model_display_name('custom') == 'custom'
    assert model_modules.model_folder_name('custom') == 'custom'


def test_list_of_models_has_folder_names_in_display_order():
    # Custom models named like a built-in folder are the same entry
    with open(segm_models.models_list_file_path, 'w') as file:
        file.write('[thresholding]\npath = x\n[MyModel]\npath = y\n')

    models = segm_models.get_list_of_models()

    assert {'thresholding', 'cellpose_v4', 'MyModel'} <= set(models)
    assert models.count('thresholding') == 1
    assert 'Automatic thresholding' not in models
    shown = [model_modules.model_display_name(m).casefold() for m in models]
    assert shown == sorted(shown)


def test_auto_segmentation_stores_the_folder_name(monkeypatch):
    shown = {}

    class FakeListbox:
        def __init__(self, title, text, items, **kwargs):
            shown['items'] = items
            self.cancel = False
            self.selectedItemsText = ['Cellpose-SAM (v4)']

        def exec_(self):
            pass

    monkeypatch.setattr(widgets_item_views, 'QDialogListbox', FakeListbox)
    host = SimpleNamespace(
        storeUndoRedoStates=Mock(), updateAllImages=Mock(), computeSegm=Mock()
    )

    gui_segmentation.SegmentationGuiElements.autoSegm_cb(host, True)

    assert 'Cellpose-SAM (v4)' in shown['items']
    assert 'cellpose_v4' not in shown['items']
    assert host.segmModelName == 'cellpose_v4'
    host.computeSegm.assert_called_once()


def _click_ok(dialog):
    okButton = next(
        button for button in dialog.findChildren(QPushButton)
        if button.text().strip() == 'Ok'
    )
    QTest.mouseClick(okButton, Qt.MouseButton.LeftButton)


def test_select_model_dialog_returns_the_folder_name(app):
    dialog = dialogs_model_selection.QDialogSelectModel()
    texts = [
        dialog.listBox.item(row).text() for row in range(dialog.listBox.count())
    ]
    assert 'Cellpose-SAM (v4)' in texts
    assert 'Automatic thresholding' in texts
    assert 'cellpose_v4' not in texts

    row = texts.index('Cellpose-SAM (v4)')
    dialog.listBox.setCurrentRow(row)
    _click_ok(dialog)

    assert not dialog.cancel
    assert dialog.selectedModel == 'cellpose_v4'


def test_multi_selection_restores_old_and_new_saved_names(app):
    # The lost IDs settings row held shown names ('Automatic thresholding'),
    # it now holds folder names
    dialog = dialogs_model_selection.QDialogSelectModel(
        allowMultiSelection=True,
        lastSelection=['cellpose_v4', 'Automatic thresholding', 'thresholding'],
    )
    dialog.askSelectedModelsOrder = lambda models: models

    dialog.selectLastSelection()
    assert dialog.selectionSequence == [
        'Cellpose-SAM (v4)', 'Automatic thresholding', 'Automatic thresholding'
    ]
    _click_ok(dialog)

    assert dialog.selectedModel == ['cellpose_v4', 'thresholding', 'thresholding']


def test_custom_model_named_like_a_built_in_is_the_same_item(
        app, monkeypatch, tmp_path
    ):
    modelFilePath = str(tmp_path / 'cellpose_v4' / 'acdcSegment.py')
    monkeypatch.setattr(
        dialogs_model_selection, 'addCustomModelMessages',
        lambda parent: modelFilePath
    )
    dialog = dialogs_model_selection.QDialogSelectModel(
        allowMultiSelection=True
    )
    numItems = dialog.listBox.count()

    dialog.addCustomModel()

    assert dialog.listBox.count() == numItems
    assert dialog.selectionSequence == ['Cellpose-SAM (v4)']
    _click_ok(dialog)
    assert dialog.selectedModel == ['cellpose_v4']
