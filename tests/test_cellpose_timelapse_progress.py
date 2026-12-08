"""The cellpose wrappers segment a time-lapse frame by frame and report each
frame through the signals `cli.SegmKernel` passes to `segment3DT`. In a
model worker they also print cellpose's logs."""

import importlib
import logging
import sys
import types

import numpy as np
import pytest

# Imported before the fixture stubs torch: importing scipy (through seaborn)
# with the stand-in fails (scipy checks for `torch.Tensor`)
import cellacdc

pytestmark = pytest.mark.models


@pytest.fixture
def cellpose_base(monkeypatch):
    """The module imports torch at the top, only to pick a device, so a
    stand-in is enough for the import. Also where torch is installed: on
    Windows, a torch that can't load after Qt (WinError 1114) made every
    test of the file fail."""
    name = 'cellacdc.models._cellpose_base.acdcSegment'
    if name in sys.modules:
        # Imported by another test with the real torch
        yield sys.modules[name]
        return
    monkeypatch.setitem(sys.modules, 'torch', types.ModuleType('torch'))
    yield importlib.import_module(name)
    del sys.modules[name]


class _Signal:
    def __init__(self, name, calls):
        self.name = name
        self.calls = calls

    def emit(self, *args):
        self.calls.append((self.name, *args))


class _Signals:
    def __init__(self):
        self.calls = []
        for name in ('create_tqdm', 'progress_tqdm', 'signal_close_tqdm',
                     'progressBar', 'innerProgressBar'):
            setattr(self, name, _Signal(name, self.calls))


def _model(cellpose_base, frames_seen, fail_at=None, cp_version=4):
    """A wrapper whose `_eval` labels every pixel with the frame number."""
    model = cellpose_base.Model.__new__(cellpose_base.Model)
    model.cp_version = cp_version
    model.is_rgb = False
    model.img_shape = None
    model.z_axis = None
    model.channel_axis = None

    def _eval(image, **kwargs):
        frames_seen.append((image.shape, image.dtype))
        model.eval_kwargs_seen.append(kwargs)
        if len(frames_seen) == fail_at:
            raise RuntimeError('cellpose failed')
        return np.full(image.shape, len(frames_seen), dtype=np.uint16)

    model._eval = _eval
    model.eval_kwargs_seen = []
    return model


def _video(is_zstack):
    shape = (3, 2, 4, 4) if is_zstack else (3, 4, 4)
    return np.random.default_rng(0).random(shape).astype(np.float32)


@pytest.mark.parametrize('inner_pbar', [False, True])
def test_2D_frames_are_segmented_and_reported_one_by_one(
        cellpose_base, inner_pbar
    ):
    frames_seen = []
    model = _model(cellpose_base, frames_seen)
    model.isZstack = False
    signals = _Signals()

    labels = model.segment3DT_eval(
        _video(False), {'channels': [0, 0]}, signals=(signals, inner_pbar),
        segment_3D_volume=False,
    )

    assert frames_seen == [((4, 4), np.float32)] * 3
    assert labels.shape == (3, 4, 4) and labels.dtype == np.uint16
    assert [frame.max() for frame in labels] == [1, 2, 3]
    bar = 'innerProgressBar' if inner_pbar else 'progressBar'
    assert signals.calls == [
        ('create_tqdm', 3),
        *[('progress_tqdm', 1), (bar, 1)] * 3,
        ('signal_close_tqdm',),
    ]


def test_zstack_frames_are_reported_one_by_one(cellpose_base):
    frames_seen = []
    model = _model(cellpose_base, frames_seen)
    model.isZstack = True
    signals = _Signals()

    labels = model.segment3DT_eval(
        _video(True), {'channels': [0, 0]}, signals=(signals, False),
        segment_3D_volume=False,
    )

    # One `_eval` per z-slice, one report per frame
    assert len(frames_seen) == 6
    assert labels.shape == (3, 2, 4, 4)
    assert signals.calls.count(('progressBar', 1)) == 3
    assert signals.calls[-1] == ('signal_close_tqdm',)


def test_the_bar_is_closed_when_a_frame_fails(cellpose_base):
    model = _model(cellpose_base, [], fail_at=2)
    model.isZstack = False
    signals = _Signals()

    with pytest.raises(RuntimeError, match='cellpose failed'):
        model.segment3DT_eval(
            _video(False), {'channels': [0, 0]}, signals=(signals, False),
            segment_3D_volume=False,
        )

    assert signals.calls == [
        ('create_tqdm', 3), ('progress_tqdm', 1), ('progressBar', 1),
        ('signal_close_tqdm',),
    ]


def test_without_signals_the_frames_are_segmented_one_by_one(cellpose_base):
    frames_seen = []
    model = _model(cellpose_base, frames_seen)
    model.isZstack = False

    labels = model.segment3DT_eval(
        _video(False), {'channels': [0, 0]}, segment_3D_volume=False,
    )

    assert len(frames_seen) == 3
    assert labels.shape == (3, 4, 4)


def test_rejected_eval_kwargs_are_reported_once(cellpose_base, capsys):
    model = cellpose_base.Model.__new__(cellpose_base.Model)
    model.batch_size = None
    model.cp_version = 3
    model.channel_axis = None
    model.z_axis = None
    model.printed_model_params = True
    model.rejected_eval_kwargs = set()
    calls = []

    def eval(image, diameter=30.0, channels=None, channel_axis=None,
             z_axis=None):
        calls.append(diameter)
        return np.zeros(image.shape, np.uint16), None, None

    model.model = types.SimpleNamespace(eval=eval)
    for _ in range(3):
        model._eval(np.zeros((4, 4)), diameter=20.0, invert=False)

    assert calls == [20.0] * 3
    assert capsys.readouterr().out.count('could not be used') == 1


@pytest.fixture
def cellpose_logger():
    logger = logging.getLogger('cellpose')
    level = logger.level
    handlers = logger.handlers[:]
    yield logger
    for handler in logger.handlers[:]:
        if handler not in handlers:
            logger.removeHandler(handler)
    logger.setLevel(level)


def _init_wrapper(cellpose_base, monkeypatch, in_worker):
    monkeypatch.setattr(cellacdc, 'RUNNING_AS_SERVER', in_worker)
    monkeypatch.setattr(
        cellpose_base.model_installs, 'get_cellpose_major_version',
        lambda: 4
    )
    cellpose_base.Model.__new__(cellpose_base.Model).initConstants()


def test_worker_prints_cellpose_logs_once(
        cellpose_base, cellpose_logger, monkeypatch, capsys
    ):
    _init_wrapper(cellpose_base, monkeypatch, in_worker=True)
    _init_wrapper(cellpose_base, monkeypatch, in_worker=True)

    logging.getLogger('cellpose.core').info('>>>> using GPU (CUDA)')

    out = capsys.readouterr().out
    assert out == 'cellpose.core: >>>> using GPU (CUDA)\n'


def test_in_process_cellpose_logs_are_not_printed(
        cellpose_base, cellpose_logger, monkeypatch, capsys
    ):
    _init_wrapper(cellpose_base, monkeypatch, in_worker=False)

    logging.getLogger('cellpose.core').info('>>>> using GPU (CUDA)')

    assert capsys.readouterr().out == ''


@pytest.mark.parametrize('cp_version', [2, 3])
def test_cellpose_2_keeps_the_weights_of_the_first_frame(
        cellpose_base, cp_version
    ):
    model = _model(cellpose_base, [], cp_version=cp_version)
    model.isZstack = False

    model.segment3DT_eval(
        _video(False), {'channels': [0, 0]}, segment_3D_volume=False,
    )

    loaded = [kwargs.get('model_loaded') for kwargs in model.eval_kwargs_seen]
    if cp_version == 2:
        assert loaded == [None, True, True]
    else:
        assert loaded == [None] * 3


def test_worker_prints_cellpose_info_logs_of_the_first_frame_only(
        cellpose_base, cellpose_logger, monkeypatch, capsys
    ):
    _init_wrapper(cellpose_base, monkeypatch, in_worker=True)
    log = logging.getLogger('cellpose.models')
    frames_seen = []
    model = _model(cellpose_base, frames_seen)
    model.isZstack = False
    eval_frame = model._eval

    def _eval(image, **kwargs):
        log.info(f'>>>> TOTAL TIME of frame {len(frames_seen) + 1}')
        if len(frames_seen) == 2:
            log.warning('frame 3 looks odd')
        return eval_frame(image, **kwargs)

    model._eval = _eval
    model.segment3DT_eval(
        _video(False), {'channels': [0, 0]}, segment_3D_volume=False,
    )
    log.info('loading another model')

    assert capsys.readouterr().out.splitlines() == [
        'cellpose.models: >>>> TOTAL TIME of frame 1',
        'cellpose.models: frame 3 looks odd',
        'cellpose.models: loading another model',
    ]
