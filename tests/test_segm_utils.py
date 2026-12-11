import types
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from qtpy.QtWidgets import QApplication, QToolButton, QWidget
from skimage.measure import regionprops
from types import SimpleNamespace

from cellacdc import features
from cellacdc.regionprops import acdcRegionprops
from cellacdc.gui.workers.segmentation_tracking import SegForLostIDsWorker
from cellacdc.gui.main_window.segmentation import SegForLostIDsGuiElements
from cellacdc.gui.main_window.tracking import TrackingGuiElements
from cellacdc.shared.dialogs import generic as dialogs_generic

from cellacdc.models.thresholding.acdcSegment import Model as ThresholdingModel
from cellacdc.core.segmentation import get_best_overlapping_label, single_cell_seg

pytestmark = pytest.mark.models


def test_get_best_overlapping_label_uses_majority_overlap_with_allowed_labels():
    label_img = np.zeros((8, 8), dtype=np.uint16)
    label_img[2:6, 2:4] = 4
    label_img[3:7, 4:6] = 7

    obj = types.SimpleNamespace(
        slice=(slice(2, 7), slice(2, 6)),
        image=np.array(
            [
                [False, False, False, False],
                [True, True, False, False],
                [True, True, True, True],
                [True, True, True, True],
                [False, False, True, True],
            ]
        ),
    )

    assert get_best_overlapping_label(label_img, obj, {4, 7}) == 4


def test_get_best_overlapping_label_returns_none_without_allowed_overlap():
    label_img = np.zeros((6, 6), dtype=np.uint16)
    label_img[1:3, 1:3] = 2

    obj = types.SimpleNamespace(
        slice=(slice(1, 4), slice(1, 4)),
        image=np.array(
            [
                [False, True, False],
                [True, True, True],
                [False, True, False],
            ]
        ),
    )

    assert get_best_overlapping_label(label_img, obj, {5}) is None


def test_thresholding_model_object_can_be_mapped_back_to_missing_id():
    prev_lab = np.zeros((10, 10), dtype=np.uint16)
    prev_lab[3:7, 3:7] = 5

    image = np.zeros((10, 10), dtype=np.float32)
    image[3:7, 3:7] = 10.0

    model = ThresholdingModel()
    model_lab = model.segment(
        image,
        gauss_sigma=0,
        threshold_method='threshold_otsu',
    )

    rp_model = regionprops(model_lab)
    assert len(rp_model) == 1

    recovered_id = get_best_overlapping_label(prev_lab, rp_model[0], {5})

    assert recovered_id == 5


class _DummyLogger:
    def info(self, message):
        pass

    def warning(self, message):
        pass

    def error(self, message):
        pass


class _DummySignal:
    def emit(self, *args, **kwargs):
        pass


class _DummySignals:
    def __init__(self):
        self.progress = _DummySignal()
        self.finished = _DummySignal()
        self.initProgressBar = _DummySignal()
        self.progressBar = _DummySignal()
        self.critical = _DummySignal()


def test_seg_for_lost_ids_worker_thresholding_relabels_recovered_object(monkeypatch):
    prev_lab = np.zeros((10, 10), dtype=np.uint16)
    prev_lab[3:7, 3:7] = 5

    curr_lab = np.zeros((10, 10), dtype=np.uint16)
    curr_img = np.zeros((10, 10), dtype=np.float32)
    curr_img[3:7, 3:7] = 10.0

    prev_rp = acdcRegionprops(prev_lab)
    curr_rp = acdcRegionprops(curr_lab)

    posData = SimpleNamespace(
        frame_i=1,
        lab=curr_lab.copy(),
        rp=curr_rp,
        allData_li=[
            {'labels': prev_lab, 'regionprops': prev_rp},
            {'labels': curr_lab, 'regionprops': curr_rp},
        ],
    )

    guiWin = SimpleNamespace(
        data=[posData],
        pos_i=0,
        SegForLostIDsSettings={
            'models_settings': [
                {
                    'base_model_name': 'thresholding',
                    'init_kwargs_new': {},
                    'args_new': {
                        'distance_filler_growth': 1.0,
                        'overlap_threshold': 0.5,
                            'padding': 1.0,
                        'size_perc_diff': 1.0,
                        'allow_only_tracked_cells': True,
                        'fill_other_cells_with_background': False,
                    },
                    'init_kwargs': {},
                    'model_kwargs': {
                        'gauss_sigma': 0,
                        'threshold_method': 'threshold_otsu',
                    },
                    'preproc_recipe': None,
                    'applyPostProcessing': False,
                    'standardPostProcessKwargs': {},
                    'customPostProcessFeatures': None,
                    'customPostProcessGroupedFeatures': None,
                }
            ]
        },
        getDisplayedImg1=lambda: curr_img,
        get_2Dlab=lambda lab: lab,
        getTrackedLostIDs=lambda: [],
        setBrushID=lambda useCurrentLab=True, return_val=True: 5,
        logger=_DummyLogger(),
    )

    worker = SegForLostIDsWorker(guiWin, mutex=SimpleNamespace(lock=lambda: None, unlock=lambda: None), waitCond=SimpleNamespace(wait=lambda mutex: None))
    worker.signals = _DummySignals()
    worker.logger = _DummyLogger()
    worker.gpu_go = True
    worker.dont_force_cpu = True

    monkeypatch.setattr(worker, 'emitSigAskInit', lambda: None)
    monkeypatch.setattr(worker, 'emitSigAskInstallGPU', lambda base_model_name, use_gpu: None)
    monkeypatch.setattr(worker, 'emitSigUpdateRP', lambda wl_update=True, wl_track_og_curr=False: None)
    monkeypatch.setattr(worker, 'emitSigStoreData', lambda autosave=True: None)
    monkeypatch.setattr(worker, 'emitTrackManuallyAddedObject', lambda *args, **kwargs: None)
    monkeypatch.setattr(worker, 'emitSigInitModel', lambda model_idx, base_model_name, init_kwargs: (ThresholdingModel(), None))

    monkeypatch.setattr(worker, 'emitGetSegForLostIDsInputImg', lambda image_channel_name: curr_img)
    worker.run()

    assert posData.lab[3:7, 3:7].min() == 5
    assert posData.lab[3:7, 3:7].max() == 5


def test_seg_for_lost_ids_worker_does_not_replay_inherited_labels_from_later_model(monkeypatch):
    prev_lab = np.zeros((12, 12), dtype=np.uint16)
    prev_lab[3:7, 3:7] = 5

    curr_lab = np.zeros((12, 12), dtype=np.uint16)
    curr_img = np.zeros((12, 12), dtype=np.float32)

    prev_rp = acdcRegionprops(prev_lab)
    curr_rp = acdcRegionprops(curr_lab)

    posData = SimpleNamespace(
        frame_i=1,
        lab=curr_lab.copy(),
        rp=curr_rp,
        allData_li=[
            {'labels': prev_lab, 'regionprops': prev_rp},
            {'labels': curr_lab, 'regionprops': curr_rp},
        ],
    )

    guiWin = SimpleNamespace(
        data=[posData],
        pos_i=0,
        SegForLostIDsSettings={
            'models_settings': [
                {
                    'base_model_name': 'thresholding',
                    'init_kwargs_new': {},
                    'args_new': {
                        'distance_filler_growth': 1.0,
                        'overlap_threshold': 0.5,
                        'padding': 1.0,
                        'size_perc_diff': 10.0,
                        'allow_only_tracked_cells': False,
                        'fill_other_cells_with_background': False,
                    },
                    'init_kwargs': {},
                    'model_kwargs': {
                        'gauss_sigma': 0,
                        'threshold_method': 'threshold_otsu',
                    },
                    'preproc_recipe': None,
                    'applyPostProcessing': False,
                    'standardPostProcessKwargs': {},
                    'customPostProcessFeatures': None,
                    'customPostProcessGroupedFeatures': None,
                },
                {
                    'base_model_name': 'thresholding',
                    'init_kwargs_new': {},
                    'args_new': {
                        'distance_filler_growth': 1.0,
                        'overlap_threshold': 0.5,
                        'padding': 1.0,
                        'size_perc_diff': 10.0,
                        'allow_only_tracked_cells': False,
                        'fill_other_cells_with_background': False,
                    },
                    'init_kwargs': {},
                    'model_kwargs': {
                        'gauss_sigma': 0,
                        'threshold_method': 'threshold_otsu',
                    },
                    'preproc_recipe': None,
                    'applyPostProcessing': False,
                    'standardPostProcessKwargs': {},
                    'customPostProcessFeatures': None,
                    'customPostProcessGroupedFeatures': None,
                },
            ]
        },
        getDisplayedImg1=lambda: curr_img,
        get_2Dlab=lambda lab: lab,
        getTrackedLostIDs=lambda: [],
        setBrushID=lambda useCurrentLab=True, return_val=True: 10,
        logger=_DummyLogger(),
    )

    worker = SegForLostIDsWorker(guiWin, mutex=SimpleNamespace(lock=lambda: None, unlock=lambda: None), waitCond=SimpleNamespace(wait=lambda mutex: None))
    worker.signals = _DummySignals()
    worker.logger = _DummyLogger()
    worker.gpu_go = True
    worker.dont_force_cpu = True

    monkeypatch.setattr(worker, 'emitSigAskInit', lambda: None)
    monkeypatch.setattr(worker, 'emitSigAskInstallGPU', lambda base_model_name, use_gpu: None)
    monkeypatch.setattr(worker, 'emitSigUpdateRP', lambda wl_update=True, wl_track_og_curr=False: None)
    monkeypatch.setattr(worker, 'emitSigStoreData', lambda autosave=True: None)
    monkeypatch.setattr(worker, 'emitTrackManuallyAddedObject', lambda *args, **kwargs: None)
    monkeypatch.setattr(worker, 'emitGetSegForLostIDsInputImg', lambda image_channel_name: curr_img)
    monkeypatch.setattr(worker, 'emitSigInitModel', lambda model_idx, base_model_name, init_kwargs: (ThresholdingModel(), None))


    call_counter = {'n': 0}

    def fake_single_cell_seg(model, prev_lab, curr_lab, curr_img, IDs, new_unique_ID, posData, **kwargs):
        debug = kwargs.get('debug', False)
        out_lab = np.zeros_like(curr_lab)
        if call_counter['n'] == 0:
            out_lab[4:6, 4:6] = 10
            call_counter['n'] += 1
            if debug:
                return out_lab, [10], [[5]], [(2, 10, 2, 10)], {}
            else:
                return out_lab, [10], [[5]], [(2, 10, 2, 10)]

        out_lab[3:9, 3:9] = 10
        out_lab[7:9, 7:9] = 11
        call_counter['n'] += 1
        if debug:
            return out_lab, [11], [[5]], [(1, 11, 1, 11)], {}
        else:
            return out_lab, [11], [[5]], [(1, 11, 1, 11)]

    monkeypatch.setattr('cellacdc.core.segmentation.single_cell_seg', fake_single_cell_seg)

    worker.run()

    assert posData.lab[3, 3] == 0
    assert posData.lab[4:6, 4:6].min() == 10
    assert posData.lab[4:6, 4:6].max() == 10
    assert posData.lab[7:9, 7:9].min() == 11
    assert posData.lab[7:9, 7:9].max() == 11

@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


class _LostIDsHost(QWidget):
    segForLostIDsButtonClicked = (
        SegForLostIDsGuiElements.segForLostIDsButtonClicked
    )
    SegForLostIDsWorkerFinished = (
        SegForLostIDsGuiElements.SegForLostIDsWorkerFinished
    )


def test_seg_for_lost_ids_cannot_be_started_again_while_running(
        app, monkeypatch
    ):
    # Issue #1335: a second start replaced the running QThread (hard crash)
    monkeypatch.setattr(dialogs_generic, 'QDialogWorkerProgress', Mock())
    prev_lab = np.zeros((10, 10), dtype=np.uint16)
    prev_lab[3:7, 3:7] = 5
    posData = SimpleNamespace(
        frame_i=1,
        rp=acdcRegionprops(np.zeros_like(prev_lab)),
        allData_li=[{'regionprops': acdcRegionprops(prev_lab)}],
    )
    host = _LostIDsHost()
    host.data, host.pos_i, host.app, host.progressWin = [posData], 0, app, None
    for name in (
            'setFrameNavigationDisabled', 'storeUndoRedoStates',
            'startSegForLostIDsWorker', 'updateAllImages', 'update_rp',
            'store_data'
        ):
        setattr(host, name, Mock())
    host.getTrackedLostIDs = Mock(return_value=[])
    button = QToolButton(host)
    button.clicked.connect(host.segForLostIDsButtonClicked)

    button.click()
    button.click()

    assert host.startSegForLostIDsWorker.call_count == 1
    assert not host.isEnabled()

    host.SegForLostIDsWorkerFinished()

    assert host.isEnabled()


def test_seg_for_lost_ids_does_not_cut_cells_where_cutouts_overlap(monkeypatch):
    # Issue #1335: the box of lost ID 3 overlaps those of IDs 1 and 2, which do
    # not overlap each other. One merging pass left two overlapping cutouts:
    # the cell was segmented cut at the edge of the first one and accepted
    # (cut) by the second one, which contains that edge.
    prev_lab = np.zeros((22, 15), dtype=np.uint16)
    prev_lab[12:20, 0:10] = 1
    prev_lab[19, 12] = 1
    prev_lab[0:10, 0:10] = 2
    prev_lab[0, 12] = 2
    prev_lab[5:15, 11] = 3

    curr_lab = np.zeros_like(prev_lab)
    curr_img = np.zeros(prev_lab.shape, dtype=np.float32)
    curr_img[2:8, 2:8] = 10.0

    posData = SimpleNamespace(
        frame_i=1,
        lab=curr_lab.copy(),
        rp=acdcRegionprops(curr_lab),
        allData_li=[
            {'labels': prev_lab, 'regionprops': acdcRegionprops(prev_lab)},
            {'labels': curr_lab, 'regionprops': acdcRegionprops(curr_lab)},
        ],
    )
    model_settings = {
        'base_model_name': 'thresholding',
        'init_kwargs_new': {},
        'args_new': {
            'distance_filler_growth': 1.0,
            'overlap_threshold': 0.3,
            'padding': 0,
            'size_perc_diff': 10.0,
            'allow_only_tracked_cells': False,
            'fill_other_cells_with_background': False,
        },
        'model_kwargs': {'gauss_sigma': 0, 'threshold_method': 'threshold_otsu'},
    }
    guiWin = SimpleNamespace(
        data=[posData],
        pos_i=0,
        SegForLostIDsSettings={'models_settings': [model_settings]},
        get_2Dlab=lambda lab: lab,
        getTrackedLostIDs=lambda: [],
        setBrushID=lambda useCurrentLab=True, return_val=True: 10,
    )
    worker = SegForLostIDsWorker(guiWin, mutex=None, waitCond=None)
    worker.signals = _DummySignals()
    worker.logger = _DummyLogger()
    worker.gpu_go = True
    worker.dont_force_cpu = True
    monkeypatch.setattr(worker, 'emitSigAskInstallGPU', lambda *args: None)
    monkeypatch.setattr(worker, 'emitSigUpdateRP', lambda **kwargs: None)
    monkeypatch.setattr(worker, 'emitSigStoreData', lambda **kwargs: None)
    monkeypatch.setattr(worker, 'emitTrackManuallyAddedObject', lambda *args: None)
    monkeypatch.setattr(worker, 'emitSigInitModel', lambda *args: (ThresholdingModel(), None))
    monkeypatch.setattr(worker, 'emitGetSegForLostIDsInputImg', lambda ch: curr_img)

    worker.run()

    expected = np.zeros_like(prev_lab)
    expected[2:8, 2:8] = 10
    assert (posData.lab == expected).all()


def _old_features_range_query(features_range, df):
    # The `query` that filter_acdc_df_by_features_range used before #1333
    queries = []
    for name, (low, high) in features_range.items():
        if low is not None:
            queries.append(f'({name} > {low})')
        if high is not None:
            queries.append(f'({name} < {high})')
    return df.query(' & '.join(queries)) if queries else df


@pytest.mark.parametrize('features_range', [
    {},
    {'cell_area_pxl': (10, None)},
    {'cell_area_pxl': (None, 30.5)},
    {'cell_area_pxl': (10, 30), 'GFP_mean': (0.5, None)},
    {'cell_area_pxl': (None, None), 'GFP_mean': (None, 1.5)},
])
def test_post_processing_feature_ranges_select_the_rows_of_the_old_query(
        features_range
    ):
    df = pd.DataFrame(
        {
            'cell_area_pxl': [5., 10., 20., 30., np.nan, 25.],
            'GFP_mean': [1., np.nan, 0.6, 0.2, 2., 0.5],
        },
        index=pd.Index([1, 2, 3, 4, 5, 6], name='Cell_ID')
    )
    filtered = features.filter_acdc_df_by_features_range(features_range, df)
    pd.testing.assert_frame_equal(
        filtered, _old_features_range_query(features_range, df)
    )
    # Unknown features are skipped (before, the whole filter failed)
    unknown = features.filter_acdc_df_by_features_range(
        {**features_range, 'not_measured': (0, 1)}, df
    )
    pd.testing.assert_frame_equal(unknown, filtered)


def test_post_processing_feature_names_are_not_evaluated():
    # Workflow ini files (`acdc -p`) name the features: never code (#1350)
    name = '@acdc_df.insert(0, "pwned", 1)'
    df = pd.DataFrame({name: [1., 20.], 'area': [1., 2.]})
    filtered = features.filter_acdc_df_by_features_range({name: (10, None)}, df)
    assert df.columns.tolist() == [name, 'area']
    assert filtered.index.tolist() == [1]


def test_new_ID_is_not_tracked_to_an_ID_pending_for_another_added_object():
    # Segmentation for lost IDs adds 10 and 11; tracking against the previous
    # frame gave 11 the lost ID 3, 10 is new and is tracked against the next
    # frame, where it overlaps the object 3: 10 must not become 3 as well
    # (merged masks, duplicated rp labels, then "cannot reindex on an axis
    # with duplicate labels" in store_data)
    lab = np.zeros((10, 20), np.uint32)
    lab[1:5, 1:5] = 10
    lab[1:5, 10:14] = 11
    next_lab = np.zeros_like(lab)
    next_lab[1:5, 1:5] = 3
    posData = SimpleNamespace(
        frame_i=1, lab=lab, rp=acdcRegionprops(lab, precache_centroids=False),
        allData_li=[{}, {}, {
            'labels': next_lab,
            'regionprops': acdcRegionprops(next_lab, precache_centroids=False),
        }],
    )
    host = SimpleNamespace(
        data=[posData], pos_i=0,
        trackFrame=lambda *args, **kwargs: {10: 3},
    )
    obj = posData.rp.get_obj_from_ID(10)

    trackedID, assignments = TrackingGuiElements.trackNewIDtoNewIDsFutureFrame(
        host, 10, obj, {11: 3}
    )

    assert trackedID is None
    assert assignments == {11: 3}
    assert sorted(o.label for o in posData.rp) == [10, 11]


class _NoSizeModel:
    # Like Cellpose 4 in-process: no size model, so diameter 0 is refused
    def __init__(self):
        self.diameters = []

    def segment(self, image, diameter=0.0, **kwargs):
        if diameter == 0.0:
            raise TypeError('Diameter is 0.0 but this model has no size model')
        self.diameters.append(diameter)
        return np.zeros(image.shape, np.uint16)


def test_single_cell_seg_does_not_pass_diameter_0_of_one_pixel_objects():
    # A one-pixel previous object has axis_major_length 0: passing its
    # "diameter" made models without a size model fail. None = no rescaling
    prev_lab = np.zeros((12, 12), np.uint16)
    prev_lab[5, 5] = 3
    curr_lab = np.zeros_like(prev_lab)
    curr_img = np.random.default_rng(0).random(prev_lab.shape)
    posData = SimpleNamespace(allData_li=[], frame_i=1)
    model = _NoSizeModel()

    single_cell_seg(
        model, prev_lab, curr_lab, curr_img, [3], 10, posData,
        model_kwargs={'diameter': 20.0},
    )

    assert model.diameters == [None]
