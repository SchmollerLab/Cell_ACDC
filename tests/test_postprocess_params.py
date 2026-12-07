"""Post-processing parameters of the segmentation model dialog (#972)."""
from configparser import ConfigParser
from types import SimpleNamespace

import pytest
from qtpy.QtWidgets import QApplication

from cellacdc.shared.dialogs import model_params as dialogs_model_params

pytestmark = pytest.mark.gui


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


@pytest.mark.parametrize('isSegm3D', [False, True])
def test_last_parameters_restore_disabled_filters(app, isSegm3D):
    posData = SimpleNamespace(
        SizeZ=5 if isSegm3D else 1, isSegm3D=isSegm3D, user_ch_name='ch'
    )
    box = dialogs_model_params.PostProcessSegmParams('Post', posData)
    box.minSize_SB.checkbox.setChecked(True)
    box.maxElongation_DSB.setValue(7)
    if isSegm3D:
        box.minObjSizeZ_SB.checkbox.setChecked(True)
    saved = box.kwargs()

    # Saved as `QDialogModelParams.getConfigPars` does
    cp = ConfigParser()
    cp['m.postprocess'] = {
        'minSize': str(saved['min_area']),
        'minSolidity': str(saved['min_solidity']),
        'maxElongation': str(saved['max_elongation']),
        'min_obj_no_zslices': str(saved['min_obj_no_zslices']),
        'applyPostProcessing': 'True',
    }

    box.restoreDefault()
    assert box.kwargs()['min_area'] == 10
    assert box.kwargs()['max_elongation'] == 3

    dialog = SimpleNamespace(postProcessGroupbox=box, model_name='m')
    dialogs_model_params.QDialogModelParams.loadLastSelectionPostProcess(
        dialog, configPars=cp
    )
    assert box.minSize_SB.checkbox.isChecked()
    assert box.kwargs() == saved
