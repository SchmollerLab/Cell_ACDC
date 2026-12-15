"""Pre-processing recipes read from INI files, where every value is text:
`config.cast_recipe_value` casts them to the types of the step functions
for `acdc -p` (`config.preprocess_ini_items_to_recipe`) and for the
parameters dialog of a loaded recipe (`PreProcessingSelector.askSetParams`
of `shared/widgets/combo_boxes.py`), and "Load saved recipe..."
(`PreProcessParamsWidget.selectAndLoadRecipe`) reads only the step
sections (issue #1435, items 2 and 3)."""
import pytest
from qtpy.QtWidgets import QApplication

from cellacdc import config
from cellacdc.shared.dialogs import preprocessing as dialogs_preprocessing

pytestmark = pytest.mark.gui

# As `config.preprocess_recipe_to_ini_items` writes them
INI_ITEMS = {
    'preprocess.step1': {
        'method': 'Gaussian Filter', 'sigma': '(1.0, 2.0)', 'use_gpu': 'False',
    },
    'preprocess.step2': {
        'method': 'Rescale Intensities', 'in_range_how': 'percentage',
        'in_range_low': '0.1',
    },
}


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def test_ini_recipe_values_get_the_types_of_the_step_parameters():
    recipe = config.preprocess_ini_items_to_recipe(INI_ITEMS)
    assert recipe == [
        {
            'method': 'Gaussian Filter',
            'kwargs': {'sigma': (1.0, 2.0), 'use_gpu': False},
        },
        {
            'method': 'Rescale Intensities',
            'kwargs': {'in_range_how': 'percentage', 'in_range_low': 0.1},
        },
    ]
    assert recipe[0]['kwargs']['use_gpu'] is False
    with pytest.raises(ValueError, match='use_gpu'):
        config.cast_preprocess_kwargs('Gaussian Filter', {'use_gpu': 'maybe'})


def test_loaded_recipe_shows_its_saved_parameters(app, monkeypatch):
    """The parameters dialog of a loaded step shows the saved False (it
    showed True) and the saved choice (it raised TypeError)."""
    widget = dialogs_preprocessing.PreProcessParamsWidget()
    widget.loadRecipe(
        {f'acdc.{section}': items for section, items in INI_ITEMS.items()}
    )
    shown = {}

    def readAndCancel(dialog):
        for control in dialog.argsWidgets:
            shown[control.name] = control.valueGetter(control.widget)
        dialog.buttonsLayout.cancelButton.click()

    monkeypatch.setattr(
        dialogs_preprocessing.FunctionParamsDialog, 'exec_', readAndCancel
    )
    for stepWidgets in widget.stepsWidgets.values():
        stepWidgets['selector'].askSetParams()
    assert shown['use_gpu'] is False
    assert shown['in_range_how'] == 'percentage'
    assert shown['in_range_low'] == 0.1
    widget.deleteLater()


def test_recipe_file_of_a_workflow_card_loads_its_steps(
        app, tmp_path, monkeypatch
    ):
    """The options section of a workflow card's recipe file is not a step
    (it raised IndexError)."""
    ini_path = tmp_path / 'preprocess_card.ini'
    ini_path.write_text(
        '[acdc.preprocess.step1]\nmethod = Gaussian Filter\nsigma = 2.0\n\n'
        '[acdc.preprocess.metadata]\nkeep_input_data_type = True\n'
    )
    widget = dialogs_preprocessing.PreProcessParamsWidget()
    monkeypatch.setattr(
        widget, 'selectRecipeFilepath', lambda *args: str(ini_path)
    )
    widget.selectAndLoadRecipe()
    assert [
        stepWidgets['selector'].currentText()
        for stepWidgets in widget.stepsWidgets.values()
    ] == ['Gaussian Filter']
    widget.deleteLater()
