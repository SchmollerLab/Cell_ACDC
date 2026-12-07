"""Post-processing parameters of the segmentation model dialog (#972)."""
from types import SimpleNamespace

import pytest
from qtpy.QtWidgets import QApplication

from cellacdc.shared.dialogs import model_params as dialogs_model_params

pytestmark = pytest.mark.gui

QDialogModelParams = dialogs_model_params.QDialogModelParams


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def _postprocess_box(isSegm3D):
    posData = SimpleNamespace(
        SizeZ=5 if isSegm3D else 1, isSegm3D=isSegm3D, user_ch_name='ch'
    )
    return dialogs_model_params.PostProcessSegmParams('Post', posData)


def _dialog(box):
    """Stub host for the `QDialogModelParams` save/load methods"""
    return SimpleNamespace(
        postProcessGroupbox=box, model_name='m', configPars=None,
        preProcessParamsWidget=None, extraArgsWidgets=None,
        getInitKwargs=dict, getModelKwargs=dict,
    )


@pytest.mark.parametrize('isSegm3D', [False, True])
def test_last_parameters_restore_disabled_filters(app, isSegm3D):
    box = _postprocess_box(isSegm3D)
    box.minSize_SB.checkbox.setChecked(True)
    box.maxElongation_DSB.setValue(7)
    if isSegm3D:
        box.minObjSizeZ_SB.checkbox.setChecked(True)
    saved = box.kwargs()
    dialog = _dialog(box)
    cp = QDialogModelParams.getConfigPars(dialog)

    box.restoreDefault()
    assert box.kwargs()['min_area'] == 10
    assert box.kwargs()['max_elongation'] == 3
    assert not box.minSize_SB.checkbox.isChecked()
    if isSegm3D:
        assert not box.minObjSizeZ_SB.checkbox.isChecked()
        assert box.kwargs()['min_obj_no_zslices'] == 3

    QDialogModelParams.loadLastSelectionPostProcess(dialog, configPars=cp)
    assert box.minSize_SB.checkbox.isChecked()
    assert box.kwargs() == saved


def test_2D_parameters_keep_z_slice_filter_enabled_on_3D_data(app):
    # Last parameters are shared by 2D and 3D data of the same model
    cp = QDialogModelParams.getConfigPars(_dialog(_postprocess_box(False)))

    box = _postprocess_box(True)
    box.minObjSizeZ_SB.setValue(4)
    QDialogModelParams.loadLastSelectionPostProcess(
        _dialog(box), configPars=cp
    )
    assert not box.minObjSizeZ_SB.checkbox.isChecked()
    assert box.kwargs()['min_obj_no_zslices'] == 3
