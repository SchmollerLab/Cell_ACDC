"""Trackers in isolated environments (#1321): `TRACKER_ENVS` (and
`SEGMENTATION_MODEL_ENVS`) of `cellacdc/model_environments.py`, the tracker
worker (`--model-kind tracker`, `TrackerClient`) and where `ModelExecution`
runs a tracker or a segmentation model of the main environment.

No real tracker package is imported here: the trackers with extra
dependencies install them at import. The worker side uses fake trackers.
"""
import json
import os
import types
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from cellacdc import cli, model_environments
from cellacdc.core import segmentation as core_segmentation
from cellacdc.myutils import model_modules, segm_models
from cellacdc.service import (
    environment, model_execution, worker, worker_output,
)
from cellacdc.service.client import TrackerClient

pytestmark = pytest.mark.models

MAIN_ENV_TRACKERS = {
    'CellACDC', 'CellACDC_2steps', 'CellACDC_normal_division', 'YeaZ',
}


def test_every_tracker_is_listed_with_its_environment():
    config = model_environments
    trackers = set(segm_models.get_list_of_trackers())

    assert trackers == set(config.TRACKER_ENVS)
    in_main = {
        name for name in trackers if environment.tracker_env_name(name) is None
    }
    # Explicitly: YeaZ must not run in the YeaZ model's TensorFlow env
    assert in_main == MAIN_ENV_TRACKERS
    assert config.TRACKER_ENVS['YeaZ'] == config.MAIN_ENV
    for name in trackers - in_main:
        assert environment.tracker_env_name(name) in config.MODEL_ENVS
    # Trackers sharing the environment of the model with their dependencies
    for name in ('BABY', 'DeepSea', 'delta'):
        assert environment.tracker_env_name(name) == name
    # Unlisted (custom) trackers get their own environment, like models
    assert environment.tracker_env_name('MyTracker') == 'MyTracker'


def test_real_time_trackers_run_in_the_main_environment(monkeypatch):
    assert segm_models.get_list_of_real_time_trackers() == [
        'Cell-ACDC 2 steps', 'Cell-ACDC symmetric division',
    ]
    monkeypatch.setattr(
        environment, 'tracker_env_name',
        lambda name: 'env' if name == 'CellACDC_2steps' else None,
    )
    assert segm_models.get_list_of_real_time_trackers() == [
        'Cell-ACDC symmetric division',
    ]


class _FakeTracker:
    def __init__(self, step=1):
        self.step = step

    def track(self, segm_video, signals=None, export_to=None):
        return segm_video + self.step


def _patch_execution(monkeypatch, module, backend=None):
    mocks = dict(
        get_or_create_model_env=Mock(return_value='env-python'),
        LocalBackend=Mock(return_value=backend),
        model_installed_in_main_env=Mock(return_value=False),
        ensure_required_env=Mock(return_value=True),
    )
    for name, mock in mocks.items():
        monkeypatch.setattr(model_execution, name, mock)
    mocks['import_tracker_module'] = Mock(return_value=module)
    monkeypatch.setattr(
        segm_models, 'import_tracker_module', mocks['import_tracker_module']
    )
    return mocks


def test_main_environment_trackers_never_start_a_worker(monkeypatch):
    module = types.SimpleNamespace(tracker=_FakeTracker)
    mocks = _patch_execution(monkeypatch, module)
    execution = model_execution.ModelExecution(
        'YeaZ', model_kind='tracker', log_func=Mock()
    )

    init_params, track_params, url, requires_image = execution.prepare()
    tracker = execution.init_model({'step': 2})

    assert [param.name for param in init_params] == ['step']
    assert [param.name for param in track_params] == []
    assert url is None and requires_image is False
    assert isinstance(tracker, _FakeTracker) and tracker.step == 2
    assert execution.backend_type == 'in_process'
    mocks['import_tracker_module'].assert_called_once_with('YeaZ')
    for name in (
            'get_or_create_model_env', 'LocalBackend',
            'model_installed_in_main_env', 'ensure_required_env',
        ):
        mocks[name].assert_not_called()


def test_isolated_tracker_uses_the_environment_it_shares(monkeypatch):
    backend = Mock(url='worker-url')
    spec = (['init'], ['track'], 'help', True)
    backend.prepare.return_value = spec
    client = object()
    backend.start.return_value = client
    mocks = _patch_execution(monkeypatch, None, backend)
    execution = model_execution.ModelExecution(
        'BABY', model_kind='tracker', log_func=Mock()
    )

    assert execution.prepare() == spec
    assert execution.init_model({'model_name': 'x'}) is client

    # The BABY model's environment, a tracker worker for the BABY tracker
    mocks['get_or_create_model_env'].assert_called_once_with('BABY')
    mocks['model_installed_in_main_env'].assert_called_once_with('BABY')
    assert mocks['LocalBackend'].call_args.kwargs['model_kind'] == 'tracker'
    assert mocks['LocalBackend'].call_args.kwargs['model_name'] == 'BABY'
    mocks['import_tracker_module'].assert_not_called()
    # A segmentation execution of the BABY model has its own workers
    model = model_execution.ModelExecution('BABY', log_func=Mock())
    assert model._workers == [] and model.model_kind == 'segmentation'


def test_isolated_tracker_is_new_for_every_init(monkeypatch):
    """In-process, every tracking run creates a new tracker, and trackers
    may keep state between `track` calls (BABY's crawler): a worker's
    tracker is re-created (`POST /init`) even with the same parameters, and
    never shared."""
    backends = []

    def new_backend(**kwargs):
        backend = Mock(url=f'url-{len(backends)}')
        backend.prepare.return_value = (['init'], ['track'], None, True)
        backend.start.return_value = object()
        backends.append(backend)
        return backend

    mocks = _patch_execution(monkeypatch, None)
    mocks['LocalBackend'].side_effect = new_backend
    execution = model_execution.ModelExecution(
        'BABY', model_kind='tracker', log_func=Mock()
    )
    execution.prepare()
    kwargs = {'model_type': 'x'}

    first = execution.init_model(kwargs)
    # As repeat tracking: the previous tracker is released first
    execution.release(first)
    second = execution.init_model(kwargs)

    assert second is first and len(backends) == 1
    backends[0].reinitialize.assert_called_once_with(kwargs)
    # Not shared while in use: another worker
    third = execution.init_model(kwargs)
    assert third is not first and len(backends) == 2
    execution.stop()


def test_main_environment_segmentation_models_never_start_a_worker(
        monkeypatch
    ):
    in_main = {
        name for name in model_environments.SEGMENTATION_MODEL_ENVS
        if environment.model_env_name(name) is None
    }
    # Only the models that need nothing beyond Cell-ACDC
    assert in_main == {'thresholding', 'skip_segmentation'}
    # Only the main environment: the setup flags set up a model's own
    assert set(model_environments.SEGMENTATION_MODEL_ENVS.values()) == {
        model_environments.MAIN_ENV
    }
    for name in in_main:
        assert os.path.isfile(
            os.path.join(segm_models.models_path, name, 'acdcSegment.py')
        )
    assert not in_main & set(model_environments.MODEL_ENVS)
    assert environment.model_env_name('cellpose_v3') == 'cellpose_v3'
    # Only segmentation models: a promptable model of the same name would
    # share the environment of that name
    assert environment.model_env_name('thresholding', 'promptable') == (
        'thresholding'
    )

    class Model:
        def __init__(self, threshold=0.5):
            self.threshold = threshold

        def segment(self, image):
            return image > self.threshold

    module = types.SimpleNamespace(Model=Model)
    mocks = _patch_execution(monkeypatch, None)
    import_segment = Mock(return_value=module)
    monkeypatch.setattr(segm_models, 'import_segment_module', import_segment)
    execution = model_execution.ModelExecution('thresholding', log_func=Mock())

    init_params, segment_params, _ = execution.prepare()
    model = execution.init_model({'threshold': 0.2})

    assert [param.name for param in init_params] == ['threshold']
    assert isinstance(model, Model) and model.threshold == 0.2
    assert execution.backend_type == 'in_process'
    assert execution.env_name is None
    import_segment.assert_called_once_with('thresholding')
    for name in (
            'get_or_create_model_env', 'LocalBackend',
            'model_installed_in_main_env', 'ensure_required_env',
        ):
        mocks[name].assert_not_called()


def test_isolated_tracker_params_are_read_from_its_worker(monkeypatch):
    """`init_tracker` creates the tracker of an execution without importing
    the tracker module in the main environment."""
    from cellacdc.shared.dialogs import (
        model_params as dialogs_model_params,
        model_selection as dialogs_model_selection,
    )

    import_tracker = Mock()
    monkeypatch.setattr(segm_models, 'import_tracker_module', import_tracker)
    monkeypatch.setattr(dialogs_model_selection, 'downloadModel', Mock())
    win = Mock(
        cancel=False, init_kwargs={'step': 3}, model_kwargs={'size': 2},
        inputChannelName='None',
    )
    paramsWin = Mock(return_value=win)
    monkeypatch.setattr(dialogs_model_params, 'QDialogModelParams', paramsWin)
    execution = Mock()
    execution.prepare.return_value = (['init'], ['track'], 'help', False)
    posData = types.SimpleNamespace(chNames=['GFP'], user_ch_name='GFP')

    tracker, track_params, init_params = segm_models.init_tracker(
        posData, 'Trackastra', return_init_params=True, execution=execution
    )

    import_tracker.assert_not_called()
    assert paramsWin.call_args.args[:3] == (['init'], ['track'], 'Trackastra')
    assert paramsWin.call_args.kwargs['url'] == 'help'
    execution.init_model.assert_called_once_with({'step': 3})
    assert tracker is execution.init_model.return_value
    assert (track_params, init_params) == ({'size': 2}, {'step': 3})

    # Cancelled before the dialog (environment prompt)
    execution.prepare.return_value = None
    assert segm_models.init_tracker(
        posData, 'Trackastra', execution=execution
    ) == (None, None)


def test_tracker_track_sends_worker_trackers_one_request():
    tracker = Mock(is_worker_tracker=True)
    video, image = np.zeros((2, 3, 3)), np.ones((2, 3, 3))

    out = core_segmentation.tracker_track(
        video, tracker, {'signals': 'sig', 'size': 2}, intensity_img=image
    )

    assert out is tracker.track.return_value
    tracker.track.assert_called_once_with(
        video, intensity_img=image, signals='sig', size=2
    )


def test_worker_signals_keep_the_callers_values():
    without = worker_output.WorkerSignals()
    assert not hasattr(without, 'innerPbar_available')
    with_value = worker_output.WorkerSignals(innerPbar_available=False)
    assert with_value.innerPbar_available is False
    # Without the caller's names (`segment3DT`), every name is a signal
    assert hasattr(without.progressBar, 'emit')
    signals = types.SimpleNamespace(innerPbar_available=True, progress=Mock())
    assert worker_output.describe_signals(signals) == {
        'names': ['progress'], 'values': {'innerPbar_available': True},
    }
    assert worker_output.describe_signals(object()) == {
        'names': [], 'values': {},
    }


def test_worker_signals_have_only_the_callers_signals():
    """A tracker's `hasattr` checks give the answers of the Cell-ACDC
    process: `acdc -p` has no `initProgressBar` (trackpy checks it)."""
    signals = cli.KernelCliSignals(print)
    signals.innerPbar_available = False
    caller = worker_output.describe_signals(signals)
    stand_in = worker_output.WorkerSignals(
        caller['names'], **caller['values']
    )

    for name in ('progress', 'progressBar', 'innerProgressBar', 'sigStep'):
        assert hasattr(stand_in, name) and hasattr(signals, name)
    for name in ('initProgressBar', 'sigInitInnerPbar'):
        assert not hasattr(stand_in, name) and not hasattr(signals, name)
    assert stand_in.innerPbar_available is False


def _cca_df():
    return pd.DataFrame(
        {'cell_cycle_stage': ['G1', 'S'], 'generation_num': [2, 0],
         'is_history_known': [True, False]},
        index=pd.Index([1, 2], name='Cell_ID'),
    )


class _Sizes:
    # Choices of numpy values, like TAPIR's `SizesToResize`
    values = np.arange(256, 1025, 128)


class _CcaTracker:
    """Fake tracker that needs the intensity image and sets the outputs
    of the Cell-ACDC trackers (only when `annotate`, like Trackastra's
    `cca_dfs`: the outputs of a previous call are never removed)."""

    def __init__(self, offset=0):
        self.offset = offset

    def track(
            self, segm_video, image, annotate=True, size: _Sizes = 256,
            export_to=None
        ):
        if export_to is not None:
            with open(export_to, 'w') as file:
                file.write('exported')
        if not annotate:
            return segm_video
        self.cca_dfs = [_cca_df() for _ in segm_video]
        # Lists, as `CellACDC_normal_division` (saved as JSON)
        self.tracked_lost_centroids = {1: [(3, 4)], 0: []}
        return segm_video + image.astype(segm_video.dtype) + self.offset

    def validate_input(self, segm_video):
        return f'{len(segm_video)} frames'


@pytest.mark.slow
def test_tracker_worker_round_trip(monkeypatch, tmp_path):
    """A fake tracker served by the real worker app over HTTP, called with
    `TrackerClient`: spec, init, outputs (types and `hasattr`), files written
    by the worker, `validate_input`."""
    from cellacdc.service import client as service_client
    from tests.test_model_server import _serve_app

    monkeypatch.setattr(
        model_modules, 'import_tracker_module',
        lambda name: types.SimpleNamespace(tracker=_CcaTracker),
    )
    url, stop = _serve_app(
        worker.create_app('fake', defer_init=True, model_kind='tracker')
    )
    try:
        init_params, track_params, _, requires_image = (
            service_client.get_model_spec(url)
        )
        assert [param.name for param in init_params] == ['offset']
        assert [param.name for param in track_params] == ['annotate', 'size']
        assert track_params[1].type.values == [256, 384, 512, 640, 768, 896, 1024]
        assert requires_image is True

        service_client.post_init(url, {'offset': 10})
        tracker = TrackerClient(url)
        video = np.zeros((2, 3, 3), dtype=np.uint32)
        image = np.ones((2, 3, 3), dtype=np.uint16)
        export_to = tmp_path / 'tracks.csv'
        export_to.write_text('old')

        tracked = core_segmentation.tracker_track(
            video, tracker, {'export_to': str(export_to), 'signals': None},
            intensity_img=image,
        )

        np.testing.assert_array_equal(tracked, video + 11)
        # Written by the worker itself, not into an uploaded copy
        assert export_to.read_text() == 'exported'
        assert len(tracker.cca_dfs) == 2
        pd.testing.assert_frame_equal(tracker.cca_dfs[1], _cca_df())
        assert tracker.tracked_lost_centroids == {1: [(3, 4)], 0: []}
        json.dumps(tracker.tracked_lost_centroids)
        assert not hasattr(tracker, 'cca_dfs_auto')
        assert tracker.validate_input(video) == '2 frames'
    finally:
        stop()


def test_tracker_outputs_set_to_none_are_not_sent():
    # The client would have the attribute (`hasattr`), and the table concat
    # of `fromTrackerToAcdcDf` would fail on None
    tracker = types.SimpleNamespace(
        cca_dfs=None, tracked_lost_centroids={2: {(1.0, 2.0)}}
    )
    assert worker._tracker_outputs(tracker) == {
        'tracked_lost_centroids': {2: [(1.0, 2.0)]}
    }


@pytest.mark.slow
def test_tracker_client_drops_outputs_of_the_previous_call(monkeypatch):
    from cellacdc.service import client as service_client
    from tests.test_model_server import _serve_app

    class Tracker(_CcaTracker):
        def track(self, segm_video, annotate=True):
            return super().track(segm_video, segm_video, annotate=annotate)

    monkeypatch.setattr(
        model_modules, 'import_tracker_module',
        lambda name: types.SimpleNamespace(tracker=Tracker),
    )
    url, stop = _serve_app(
        worker.create_app('fake', defer_init=True, model_kind='tracker')
    )
    try:
        service_client.post_init(url, {})
        tracker = TrackerClient(url)
        video = np.zeros((1, 2, 2), dtype=np.uint32)
        tracker.track(video)
        assert hasattr(tracker, 'cca_dfs')

        # The same worker tracker called again (not through `init_model`)
        tracker.track(video, annotate=False)

        assert not hasattr(tracker, 'cca_dfs')
        assert not hasattr(tracker, 'tracked_lost_centroids')
    finally:
        stop()


@pytest.mark.slow
def test_worker_tracker_sees_the_callers_signals(monkeypatch):
    """`/track` gives the tracker the caller's signals (`hasattr`, values),
    as `TrackerClient.track` describes them with `RELAY_KWARG`."""
    from cellacdc.service import client as service_client
    from tests.test_model_server import _serve_app

    class Tracker:
        def track(self, segm_video, signals=None):
            return segm_video + (
                1 * hasattr(signals, 'progressBar')
                + 2 * hasattr(signals, 'initProgressBar')
                + 4 * getattr(signals, 'innerPbar_available', False)
            )

    monkeypatch.setattr(
        model_modules, 'import_tracker_module',
        lambda name: types.SimpleNamespace(tracker=Tracker),
    )
    url, stop = _serve_app(
        worker.create_app('fake', defer_init=True, model_kind='tracker')
    )
    try:
        service_client.post_init(url, {})
        tracker = TrackerClient(url)
        video = np.zeros((1, 2, 2), dtype=np.uint32)
        signals = cli.KernelCliSignals(print)
        signals.innerPbar_available = True
        relay = {
            worker_output.RELAY_KWARG: worker_output.describe_signals(signals)
        }

        tracked = tracker.track(video, **relay)

        # `progressBar` and the value, no `initProgressBar` (as in-process)
        np.testing.assert_array_equal(tracked, video + 5)
    finally:
        stop()


def test_numpy_choices_are_sent_as_json():
    data = model_modules._serialize_model_param_type(_Sizes)
    assert json.loads(json.dumps(data))['values'][:2] == [256, 384]


def test_tracker_init_kwargs_are_never_uploaded(monkeypatch, tmp_path):
    """A tracker's worker runs on this computer: its init paths are sent as
    text (delta writes its outputs next to the images), files of models are
    uploaded."""
    from cellacdc.service import client as service_client
    from cellacdc.service import payload

    images_path = tmp_path / 'images.tif'
    images_path.write_bytes(b'image')
    sent = []

    def post(url, files=None, **kwargs):
        sent.append(payload.decode(files['kwargs'][1])['images'])
        return Mock(ok=True)

    monkeypatch.setattr(service_client.requests, 'post', post)
    for model_kind in ('tracker', 'segmentation'):
        backend = service_client.LocalBackend(
            'fake', model_kind=model_kind,
            init_model_kwargs={'images': str(images_path)},
        )
        backend._initialize([], timeout=10)
    backend = service_client.LocalBackend('fake', model_kind='tracker')
    backend.proc, backend.client = Mock(**{'poll.return_value': None}), Mock()
    backend.reinitialize({'images': str(images_path)})

    tracker_init, model_init, tracker_reinit = sent
    assert tracker_init == tracker_reinit == str(images_path)
    assert isinstance(model_init, payload.ModelFile)
