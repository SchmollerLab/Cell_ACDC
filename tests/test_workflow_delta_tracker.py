"""The delta tracker (`trackers/delta/delta_tracker.py`) in workflows: the
Track card (`TrackRunner` of `workflow_gui/execution/segmentation.py`) gives
it the image of its input 2 in memory (`track(original_video=)`) instead of
the original images file, and it saves none of its files. delta2 is not
installed in the test environment: a fake `delta` package stands in."""
import os
import sys
import types

import numpy as np
import pytest
import skimage.measure
import tifffile
from qtpy.QtWidgets import QApplication

from cellacdc.myutils import segm_models
from cellacdc.workflow_gui.dialogs import segmentation as workflow_dialogs_segmentation
from cellacdc.workflow_gui.execution import data as execution_data
from cellacdc.workflow_gui.execution import engine as execution_engine
from cellacdc.workflow_gui.execution import segmentation as segmentation_runners
from tests.test_workflow_execution import (
    BASENAME, CROP, POSITION, _load_segm, _untracked_video, run_workflow,
    write_position, write_workflow,
)

pytestmark = pytest.mark.core

CONTENT = {
    'model_type': '2D', 'single_mothermachine_chamber': True, 'verbose': True,
}
# Imported with the fake `delta`, dropped after each test
DELTA_MODULES = (
    'cellacdc.models.delta', 'cellacdc.trackers.delta',
    'cellacdc.trackers.delta.delta_tracker',
)


def _rangescale(frame, rescale):
    frame = frame.astype(np.float32)
    return (frame - frame.min()) / np.ptp(frame) * np.ptp(rescale) + rescale[0]


class FakeDelta:
    """Fake `delta` package: `pipeline.Position` reads the reference frame
    from the tracker's reader (as delta's `preprocess` does) and "tracks"
    by labelling the masks of each frame (IDs in raster order)."""

    def __init__(self):
        self.positions = []
        self.presets = []

    def modules(self):
        fake = self

        class Position:
            def __init__(self, position_nb, reader, models,
                         drift_correction, crop_windows):
                self.reader = reader
                self.models = models
                self.rois = [types.SimpleNamespace()]
                fake.positions.append(self)

            def preprocess(self, rotation_correction):
                self.reference = self.reader.getframes(
                    positions=0, frames=0, channels=0, rescale=(0, 1),
                    squeeze_dimensions=True,
                )

            def track(self, frames):
                self.tracked_frames = frames

            def features(self, frames):
                roi = self.rois[0]
                roi.label_stack = [
                    skimage.measure.label(roi.seg_stack[f]) for f in frames
                ]

        utilities = types.ModuleType('delta.utilities')
        utilities.rangescale = _rangescale
        utilities.CroppingBox = dict
        utilities.cropbox = lambda img, box: img[
            box['ytl']:box['ybr'], box['xtl']:box['xbr']
        ]
        utilities.loadmodels = lambda: {'segmentation': None, 'tracking': None}
        config = types.ModuleType('delta.config')
        # As the 2D presets: the masks are not resized
        config.crop_windows = True
        config.load_config = lambda presets: fake.presets.append(presets)
        assets = types.ModuleType('delta.assets')
        assets.download_assets = None
        pipeline = types.ModuleType('delta.pipeline')
        pipeline.Position = Position
        delta = types.ModuleType('delta')
        delta.utilities, delta.config = utilities, config
        delta.assets, delta.pipeline = assets, pipeline
        return {
            'delta': delta, 'delta.utilities': utilities,
            'delta.config': config, 'delta.assets': assets,
            'delta.pipeline': pipeline,
        }


@pytest.fixture
def fake_delta(monkeypatch):
    fake = FakeDelta()
    for name, module in fake.modules().items():
        monkeypatch.setitem(sys.modules, name, module)
    for name in DELTA_MODULES:
        monkeypatch.delitem(sys.modules, name, raising=False)
    yield fake
    for name in DELTA_MODULES:
        sys.modules.pop(name, None)


@pytest.fixture(scope='module')
def qapp():
    return QApplication.instance() or QApplication([])


def _image():
    rng = np.random.default_rng(0)
    return rng.integers(0, 1000, (3, 1, 12, 14)).astype(np.uint16)


def _track_card(inputs=None):
    return execution_engine.CardSpec(
        '1', 'track', 'Track', dict(CONTENT), 'delta',
        {0: ('0', 0), 1: ('2', 0)} if inputs is None else inputs,
    )


def test_delta_card_content_is_cast_to_the_tracker_parameters(
        qapp, fake_delta
    ):
    """The card's window hides the original images path (its input 2) and
    the files the tracker would save next to it, and offers only the 2D
    model; the runner passes no path, turns the files off and refuses the
    mothermachine model (it resizes the uint32 segmentation, which OpenCV
    refuses)."""
    dialog = workflow_dialogs_segmentation.DeltaTrackerDialogWorkflow()
    for widget in (dialog.modelPathLineEdit, dialog.legacyToggle,
                   dialog.pickleToggle, dialog.movieToggle):
        assert widget.isHidden()
    assert not dialog.updateMethodCombobox.isEnabled()
    dialog.chamberToggle.setChecked(False)
    dialog.verboseToggle.setChecked(False)
    content = dialog.getContent()
    dialog.deleteLater()
    assert content == {
        'model_type': '2D', 'single_mothermachine_chamber': False,
        'verbose': False,
    }

    card = _track_card()
    card.content = content
    runner = segmentation_runners.TrackRunner()
    context = execution_engine.RunContext()
    assert runner.prepare(card, context)
    resource = context.resources['1']
    assert resource.init_kwargs == {
        'model_type': '2D', 'single mothermachine chamber': False,
        'verbose': False, 'original_images_path': None,
        'legacy': False, 'pickle': False, 'movie': False,
    }
    assert resource.track_kwargs == {}

    # E.g. a workflow saved before
    card.content = {**content, 'model_type': 'mothermachine'}
    with pytest.raises(execution_data.WorkflowError, match='only the 2D model'):
        runner.prepare(card, execution_engine.RunContext())


def test_delta_tracks_the_image_of_input_2_in_memory(fake_delta):
    """delta reads input 2 itself (no copy, no file), the tracked labels
    keep the input's crop, delta makes no table; tracking asks every frame
    of both inputs; input 2 is required, both inputs 2D."""
    runner = segmentation_runners.TrackRunner()
    context = execution_engine.RunContext(logger_func=lambda text: None)
    card = _track_card()
    assert runner.prepare(card, context)
    segm = execution_data.WorkflowData(
        'segm', _untracked_video().reshape((3, 1, 12, 14)), crop=CROP
    )
    image = execution_data.WorkflowData('img', _image(), crop=CROP)

    out = runner.run(card, {0: segm, 1: image}, POSITION, context)[0]

    [position] = fake_delta.positions
    assert fake_delta.presets == ['2D']
    assert np.shares_memory(position.reader.original_video, image.data)
    assert np.array_equal(
        position.reference, _rangescale(image.data[0, 0], (0, 1))
    )
    for frame_i, img in enumerate(position.rois[0].img_stack):
        assert np.array_equal(img, _rangescale(image.data[frame_i, 0], (0, 1)))
    assert position.tracked_frames == [0, 1, 2]
    assert out.data.shape == (3, 1, 12, 14) and out.data.dtype == np.uint32
    # Input frame 1 has the IDs swapped
    assert (out.data[:, 0, 4, 4] == 1).all() and (out.data[:, 0, 8, 10] == 2).all()
    assert out.table is None and out.crop == CROP

    metas = dict.fromkeys((0, 1), execution_data.Meta('segm', 3, 1))
    assert runner.input_regions(
        card, execution_data.Region((1,)), metas, POSITION
    ) == {0: execution_data.Region.ALL, 1: execution_data.Region.ALL}

    with pytest.raises(execution_data.WorkflowError, match=r'\(input 2\)'):
        runner.run(_track_card({0: ('0', 0)}), {0: segm}, POSITION, context)
    zstack = execution_data.WorkflowData(
        'img', np.repeat(image.data, 2, axis=1), crop=CROP
    )
    with pytest.raises(execution_data.WorkflowError, match='2D'):
        runner.run(card, {0: segm, 1: zstack}, POSITION, context)
    segm3D = execution_data.WorkflowData(
        'segm', np.repeat(segm.data, 2, axis=1), crop=CROP
    )
    with pytest.raises(execution_data.WorkflowError, match='2D'):
        runner.run(card, {0: segm3D, 1: image}, POSITION, context)
    runner.release(card, context)


def test_delta_workflow_writes_only_the_save_card_files(tmp_path, fake_delta):
    """A saved workflow (JSON content of the card) tracks the segmentation
    with the image of input 2; the run writes only the saved segmentation
    (no table: delta makes none)."""
    exp_path = str(tmp_path / 'exp')
    images_path = write_position(
        exp_path, SizeT=3, channels={'phase': _image()[:, 0]},
        segms={'segm': _untracked_video()},
    )
    files_before = set(os.listdir(images_path))
    save_dir = write_workflow(
        str(tmp_path / 'workflow'),
        {
            0: ('input_image', {'selected_value': 'phase', 'metadata_state': {}}),
            1: ('input_segmentation', {'selected_value': 'segm', 'metadata_state': {}}),
            2: ('track', CONTENT, 'delta'),
            3: ('save_segmentation', {'end_name': 'tracked'}),
        },
        [((1, 0), (2, 0)), ((0, 0), (2, 1)), ((2, 0), (3, 0))],
        {exp_path: ['Position_1']},
    )
    run_workflow(save_dir)

    assert set(os.listdir(images_path)) - files_before == {
        f'{BASENAME}segm_tracked.npz'
    }
    tracked = _load_segm(images_path, 'tracked')
    assert (tracked[:, 4, 4] == 1).all() and (tracked[:, 8, 10] == 2).all()
    [position] = fake_delta.positions
    assert np.array_equal(position.reader.original_video, _image()[:, 0])


def test_delta_tracker_reads_the_original_images_file_without_a_video(
        tmp_path, fake_delta
    ):
    """Callers outside workflows (segmentation module, GUI) pass no video:
    the tracker reads it from the original images path."""
    path = str(tmp_path / 'phase.tif')
    video = _image()[:, 0]
    # One page per frame (delta reads them with PIL)
    tifffile.imwrite(path, video, photometric='minisblack')
    module = segm_models.import_tracker_module('delta')
    tracker = module.tracker(**{
        'model_type': '2D', 'single mothermachine chamber': True,
        'verbose': True, 'original_images_path': path,
        'legacy': False, 'pickle': False, 'movie': False,
    })
    tracked = tracker.track(_untracked_video())
    assert tracked.shape == (3, 12, 14)
    [position] = fake_delta.positions
    assert np.array_equal(position.reader.original_video, video)
