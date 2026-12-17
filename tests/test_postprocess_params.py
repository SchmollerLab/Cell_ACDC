"""Parameters of the segmentation model dialog: post-processing (#972) and
the models' "Segment 3D volume" tied to the segmentation masks (#1361)."""
import configparser
import importlib.util
import os
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from qtpy.QtWidgets import QApplication

import cellacdc
from cellacdc.models.thresholding import acdcSegment as thresholding_segment
from cellacdc.myutils import segm_models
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
        isSegment3DVolumeForcedOff=False,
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
    # Last parameters and recipes are shared by 2D and 3D data of a model
    cp = QDialogModelParams.getConfigPars(_dialog(_postprocess_box(False)))
    # Older versions saved 'None' from 2D data (no z-slice filter there)
    old_cp = QDialogModelParams.getConfigPars(_dialog(_postprocess_box(False)))
    old_cp['m.postprocess']['min_obj_no_zslices'] = 'None'

    for configPars in (cp, old_cp):
        box = _postprocess_box(True)
        box.minObjSizeZ_SB.setValue(4)
        QDialogModelParams.loadLastSelectionPostProcess(
            _dialog(box), configPars=configPars
        )
        assert not box.minObjSizeZ_SB.checkbox.isChecked()
        assert box.kwargs()['min_obj_no_zslices'] == 3


def _model_dialog(isSegm3D, SizeZ=5):
    """Real dialog of a model with `segment_3D_volume` (as cellpose)"""
    posData = SimpleNamespace(isSegm3D=isSegm3D, SizeZ=SizeZ)
    segment_params = [
        segm_models.ArgSpec('diameter', 0.0, float, '', ''),
        segm_models.ArgSpec('segment_3D_volume', False, bool, '', ''),
    ]
    return QDialogModelParams(
        [], segment_params, 'model3D', posData=posData,
        addPreProcessParams=False, addPostProcessParams=False,
    )


def _segment_3D_volume_widget(dialog):
    for argWidget in dialog.argsWidgets:
        if argWidget.name == 'segment_3D_volume':
            return argWidget.widget


def _saved_segment_params(model_name='model3D'):
    ini_path = os.path.join(
        dialogs_model_params.settings_folderpath, 'last_params_segm_models.ini'
    )
    cp = configparser.ConfigParser()
    cp.read(ini_path)
    return cp[f'{model_name}.segment']


@pytest.mark.parametrize('SizeZ', [5, 1])
def test_2D_masks_cannot_segment_the_3D_volume(app, SizeZ):
    # Saved with 3D masks: last parameters cannot turn it on with 2D masks
    win = _model_dialog(isSegm3D=True)
    _segment_3D_volume_widget(win).setChecked(True)
    win.ok_cb(False)

    win = _model_dialog(isSegm3D=False, SizeZ=SizeZ)
    widget = _segment_3D_volume_widget(win)
    assert not widget.isEnabled()
    assert not widget.isChecked()
    if SizeZ > 1:
        assert 'Work with 3D segmentation' in widget.toolTip()
    win.restoreDefaultSegment()
    win.loadLastSelection('model3D.segment', win.argsWidgets)
    assert not widget.isChecked()

    win.ok_cb(False)
    assert win.model_kwargs['segment_3D_volume'] is False
    # Not the user's choice: the choice made with 3D masks stays saved
    assert _saved_segment_params()['segment_3D_volume'] == 'True'
    win = _model_dialog(isSegm3D=True)
    assert _segment_3D_volume_widget(win).isChecked()


def _stardist_params(monkeypatch):
    """StarDist's real parameters, without stardist and tensorflow"""
    for name in ('stardist', 'stardist.models', 'csbdeep', 'csbdeep.utils'):
        monkeypatch.setitem(sys.modules, name, MagicMock())
    # The file only: the package's `__init__` installs tensorflow
    path = os.path.join(
        os.path.dirname(cellacdc.__file__), 'models', 'StarDist',
        'acdcSegment.py'
    )
    spec = importlib.util.spec_from_file_location('_stardist_segment', path)
    acdcSegment = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(acdcSegment)
    return segm_models.getModelArgSpec(acdcSegment)


def test_3D_masks_keep_the_model_default(app, monkeypatch):
    # StarDist's default model is 2D: it cannot segment the 3D volume
    init_params, segment_params = _stardist_params(monkeypatch)
    posData = SimpleNamespace(isSegm3D=True, SizeZ=5)
    win = QDialogModelParams(
        init_params, segment_params, 'StarDist', posData=posData,
        addPreProcessParams=False, addPostProcessParams=False,
    )
    widget = _segment_3D_volume_widget(win)
    assert widget.isEnabled()
    assert not widget.isChecked()

    # The choice is kept, "Restore default" goes back to the model's default
    widget.setChecked(True)
    win.ok_cb(False)
    assert win.model_kwargs['segment_3D_volume'] is True
    assert _saved_segment_params('StarDist')['segment_3D_volume'] == 'True'
    win = QDialogModelParams(
        init_params, segment_params, 'StarDist', posData=posData,
        addPreProcessParams=False, addPostProcessParams=False,
    )
    assert _segment_3D_volume_widget(win).isChecked()
    win.restoreDefaultSegment()
    assert not _segment_3D_volume_widget(win).isChecked()


def test_automatic_thresholding_opens_with_3D_masks_after_a_2D_run(app):
    # A 2D run saves no `segment_3D_volume` for thresholding (#1361)
    init_params, segment_params = segm_models.getModelArgSpec(
        thresholding_segment
    )
    posData = SimpleNamespace(isSegm3D=False, SizeZ=1)
    win = QDialogModelParams(
        init_params, segment_params, 'thresholding', posData=posData,
        addPreProcessParams=False, addPostProcessParams=False,
    )
    win.ok_cb(False)
    assert 'segment_3D_volume' not in _saved_segment_params('thresholding')

    win = dialogs_model_params.QDialogAutomaticThresholding(isSegm3D=True)
    assert win.segment3Dcheckbox.isChecked()


def test_automatic_thresholding_ignores_the_saved_3D_choice(app):
    # For thresholding, QDialogModelParams saves the model's default (False),
    # never the choice of this dialog: restoring it preselected
    # "slice-by-slice" after every run
    init_params, segment_params = segm_models.getModelArgSpec(
        thresholding_segment
    )
    posData = SimpleNamespace(isSegm3D=True, SizeZ=5)
    win = QDialogModelParams(
        init_params, segment_params, 'thresholding', posData=posData,
        addPreProcessParams=False, addPostProcessParams=False,
    )
    win.ok_cb(False)
    assert _saved_segment_params('thresholding')['segment_3D_volume'] == 'False'

    win = dialogs_model_params.QDialogAutomaticThresholding(isSegm3D=True)
    win.ok_cb()
    assert win.segment_kwargs['segment_3D_volume'] is True
