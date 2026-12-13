"""nnInteractive promptable model wrapper (points, boxes, scribbles and lasso
prompts), tested with a fake `nnInteractive` package.

nnInteractive, torch and huggingface_hub are not needed: fake modules that
record the calls are registered in `sys.modules`. The fake session checks
the arguments like nnInteractive 2.7 (4D (c, x, y, z) image, 3D target
buffer, `interaction_bbox` of the masks) and writes predictable masks into
the target buffer:

* positive point --> 3x3 square around the point on its z-slice (negative
  point: the square is cleared)
* box --> the box on all the z-slices (a 3D object from a 2D box)
* scribble and lasso --> the mask (negative: the mask is cleared)
"""
import importlib.util
import os
import sys
import types

import numpy as np
import pytest

import cellacdc
from cellacdc.promptable_models import micro_sam_base

pytestmark = pytest.mark.models

MODULE_PATH = os.path.join(
    os.path.dirname(cellacdc.__file__), 'promptable_models', 'nnInteractive',
    'acdcPromptSegment.py'
)


def _load_module():
    """Load `acdcPromptSegment.py` by path (importing the package would run
    `model_installs.check_install_nnInteractive`)."""
    spec = importlib.util.spec_from_file_location(
        '_acdc_test_nninteractive_prompt_segment', MODULE_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeSession:
    """Fake `nnInteractiveInferenceSession` (nnInteractive >= 2.7.1)."""

    instances = []

    def __init__(
            self, device=None, use_torch_compile=False, verbose=False,
            torch_n_threads=8, do_autozoom=True, interactions_storage='auto',
            enable_undo=True
        ):
        self.init_kwargs = dict(
            device=device, use_torch_compile=use_torch_compile,
            verbose=verbose, torch_n_threads=torch_n_threads,
            do_autozoom=do_autozoom, enable_undo=enable_undo
        )
        self.calls = []
        self.image = None
        self.target = None
        self.fail_set_image = False
        # nnInteractive preprocesses the image in background: its errors
        # are raised by every interaction until the next `set_image`
        self.fail_preprocessing = False
        self.preprocessing_error = None
        FakeSession.instances.append(self)

    def initialize_from_trained_model_folder(self, model_path):
        self.calls.append(('initialize', model_path))

    def set_image(self, image, image_properties=None):
        assert image.ndim == 4 and image.shape[0] == 1
        self.calls.append(('set_image', image.shape))
        if self.fail_set_image:
            raise RuntimeError('set_image failed')
        self.preprocessing_error = None
        if self.fail_preprocessing:
            self.preprocessing_error = MemoryError('preprocessing failed')
        self.image = np.array(image)
        self.target = None

    def set_target_buffer(self, target_buffer):
        assert target_buffer.ndim == 3
        assert target_buffer.shape == self.image.shape[1:]
        self.calls.append(('set_target_buffer', target_buffer.shape))
        self.target = target_buffer

    def reset_interactions(self):
        self.calls.append(('reset',))
        if self.target is not None:
            self.target.fill(0)

    def _check_prediction(self, run_prediction):
        if self.preprocessing_error is not None:
            raise self.preprocessing_error
        assert run_prediction is True
        assert self.image is not None and self.target is not None

    def add_point_interaction(
            self, coordinates, include_interaction, run_prediction=True,
            override_capability_checks=False
        ):
        self._check_prediction(run_prediction)
        x, y, z = coordinates
        assert all(isinstance(c, int) for c in coordinates)
        self.calls.append(('point', (x, y, z), include_interaction))
        square = (
            slice(max(x-1, 0), x+2), slice(max(y-1, 0), y+2), slice(z, z+1)
        )
        self.target[square] = 1 if include_interaction else 0

    def add_bbox_interaction(
            self, bbox_coords, include_interaction, run_prediction=True,
            override_capability_checks=False
        ):
        self._check_prediction(run_prediction)
        (x0, x1), (y0, y1), (z0, z1) = bbox_coords
        # Pre-trained nnInteractive models accept only 2D boxes
        assert z1 - z0 == 1
        assert 0 <= x0 < x1 <= self.target.shape[0]
        assert 0 <= y0 < y1 <= self.target.shape[1]
        self.calls.append(('bbox', bbox_coords, include_interaction))
        self.target[x0:x1, y0:y1, :] = 1 if include_interaction else 0

    def _full_mask(self, mask, interaction_bbox):
        """(X, Y, Z) boolean mask of a scribble or lasso, checked like
        nnInteractive `_add_image_interaction`."""
        image_shape = self.image.shape[1:]
        if interaction_bbox is None:
            assert mask.shape == image_shape
            return mask != 0
        assert len(interaction_bbox) == 3
        bbox_size = [ub - lb for lb, ub in interaction_bbox]
        assert all(s > 0 for s in bbox_size)
        assert list(mask.shape) == bbox_size
        assert all(
            lb >= 0 and ub <= dim
            for (lb, ub), dim in zip(interaction_bbox, image_shape)
        )
        full = np.zeros(image_shape, dtype=bool)
        full[tuple(slice(lb, ub) for lb, ub in interaction_bbox)] = mask != 0
        return full

    def _add_mask_interaction(
            self, kind, mask, include_interaction, run_prediction,
            interaction_bbox
        ):
        self._check_prediction(run_prediction)
        assert mask.dtype == np.uint8
        full = self._full_mask(mask, interaction_bbox)
        # nnInteractive scribbles and lassos live on one slice
        assert np.count_nonzero(full.any(axis=(0, 1))) == 1
        bbox = None if interaction_bbox is None else [
            list(dim) for dim in interaction_bbox
        ]
        self.calls.append((kind, include_interaction, bbox, full))
        self.target[full] = 1 if include_interaction else 0

    def add_scribble_interaction(
            self, scribble_image, include_interaction, run_prediction=True,
            override_capability_checks=False, interaction_bbox=None
        ):
        self._add_mask_interaction(
            'scribble', scribble_image, include_interaction, run_prediction,
            interaction_bbox
        )

    def add_lasso_interaction(
            self, lasso_image, include_interaction, run_prediction=True,
            override_capability_checks=False, interaction_bbox=None
        ):
        self._add_mask_interaction(
            'lasso', lasso_image, include_interaction, run_prediction,
            interaction_bbox
        )


class LegacyFakeSession(FakeSession):
    """Older nnInteractive: masks are entire (X, Y, Z) volumes (no
    `interaction_bbox`)."""

    def add_scribble_interaction(
            self, scribble_image, include_interaction, run_prediction=True
        ):
        self._add_mask_interaction(
            'scribble', scribble_image, include_interaction, run_prediction,
            None
        )

    def add_lasso_interaction(
            self, lasso_image, include_interaction, run_prediction=True
        ):
        self._add_mask_interaction(
            'lasso', lasso_image, include_interaction, run_prediction, None
        )


def _install_fakes(monkeypatch, session_cls=FakeSession):
    downloads = []

    def snapshot_download(**kwargs):
        downloads.append(kwargs)
        return kwargs['local_dir']

    hub = types.ModuleType('huggingface_hub')
    hub.snapshot_download = snapshot_download
    package = types.ModuleType('nnInteractive')
    inference = types.ModuleType('nnInteractive.inference')
    session_module = types.ModuleType(
        'nnInteractive.inference.inference_session'
    )
    session_module.nnInteractiveInferenceSession = session_cls
    package.inference = inference
    inference.inference_session = session_module
    for name, module in {
            'huggingface_hub': hub, 'nnInteractive': package,
            'nnInteractive.inference': inference,
            'nnInteractive.inference.inference_session': session_module,
        }.items():
        monkeypatch.setitem(sys.modules, name, module)
    return downloads


def _make_model(monkeypatch, tmp_path, session_cls=FakeSession, **kwargs):
    from cellacdc.myutils import torch_utils

    downloads = _install_fakes(monkeypatch, session_cls)
    gpu_requests = []

    def get_torch_device(gpu=False):
        gpu_requests.append(gpu)
        return 'fake-device'

    monkeypatch.setattr(torch_utils, 'get_torch_device', get_torch_device)
    module = _load_module()
    monkeypatch.setattr(module, 'user_profile_path', str(tmp_path))
    model = module.Model(**kwargs)
    session = model.model
    session.calls.clear()
    return module, model, session, downloads, gpu_requests


def _calls(session, *kinds):
    return [call for call in session.calls if call[0] in kinds]


def _interactions(session):
    return _calls(session, 'point', 'bbox', 'scribble', 'lasso')


def test_model_arg_spec_exposes_gui_params():
    from cellacdc.myutils import model_modules

    loaded_before = {
        name: name in sys.modules
        for name in ('torch', 'nnInteractive', 'huggingface_hub')
    }
    module = _load_module()
    init_params, segment_params = model_modules.getModelArgSpec(module)
    # Reading the parameters imports none of the model dependencies
    for name, was_loaded in loaded_before.items():
        assert (name in sys.modules) == was_loaded

    assert module.Model.prompt_types == ('point', 'box', 'scribble', 'lasso')
    assert issubclass(module.Model, micro_sam_base.MicroSamPromptsModel)
    assert [(p.name, p.default) for p in init_params] == [
        ('model_name', 'nnInteractive_v1.0'), ('run_on', 'cpu'),
        ('device', 'None'), ('verbose', False),
        ('torch_number_of_threads', os.cpu_count()),
    ]
    assert [(p.name, p.default) for p in segment_params] == [
        ('lab', None), ('treat_other_objects_as_background', True),
    ]
    kinds = {
        p.name: model_modules._serialize_model_param_type(p.type)
        for p in init_params + segment_params
    }
    assert kinds['lab'] == {'kind': 'hidden'}
    assert kinds['device'] == {'kind': 'str'}
    assert kinds['run_on']['values'] == ['gpu', 'cpu']
    assert kinds['model_name']['values'] == ['nnInteractive_v1.0']
    assert kinds['treat_other_objects_as_background'] == {'kind': 'bool'}


def test_init_creates_session_and_downloads_weights(monkeypatch, tmp_path):
    _, model, session, downloads, gpu_requests = _make_model(
        monkeypatch, tmp_path, run_on='gpu', verbose=True,
        torch_number_of_threads=3
    )
    assert gpu_requests == [True]
    assert session.init_kwargs == dict(
        device='fake-device', use_torch_compile=False, verbose=True,
        torch_n_threads=3, do_autozoom=True, enable_undo=False
    )
    download_dir = os.path.join(str(tmp_path), 'acdc-nnInteractive')
    assert downloads == [dict(
        repo_id='nnInteractive/nnInteractive',
        allow_patterns=['nnInteractive_v1.0/*'], local_dir=download_dir
    )]
    assert os.path.isdir(download_dir)
    assert FakeSession.instances[-1] is session


def test_explicit_device_overrides_run_on(monkeypatch, tmp_path):
    class FakeTorchDevice:
        def __init__(self, kind, index=None):
            self.kind, self.index = kind, index

    torch = types.ModuleType('torch')
    torch.device = FakeTorchDevice
    monkeypatch.setitem(sys.modules, 'torch', torch)

    module = _load_module()
    device = module.Model._get_device('cuda:1', 'cpu')
    assert (device.kind, device.index) == ('cuda:1', None)
    device = module.Model._get_device('2', 'cpu')
    assert (device.kind, device.index) == ('cuda', 2)
    existing = FakeTorchDevice('cpu')
    assert module.Model._get_device(existing, 'gpu') is existing

    _, _, session, _, gpu_requests = _make_model(
        monkeypatch, tmp_path, device=' None '
    )
    assert gpu_requests == [False]
    assert session.init_kwargs['device'] == 'fake-device'


def test_point_prompts_are_passed_in_xyz_order(monkeypatch, tmp_path):
    _, model, session, _, _ = _make_model(monkeypatch, tmp_path)
    image = np.zeros((3, 5, 7), dtype=np.uint16)
    model.add_prompt((1, 2.2, 4.8), 4)

    lab = model.segment(image)

    assert _calls(session, 'set_image') == [('set_image', (1, 7, 5, 3))]
    assert _calls(session, 'set_target_buffer') == [
        ('set_target_buffer', (7, 5, 3))
    ]
    # The pixel (row, col) covers [row, row+1) x [col, col+1)
    assert _interactions(session) == [('point', (4, 2, 1), True)]
    expected = np.zeros(image.shape, dtype=np.uint32)
    expected[1, 1:4, 3:6] = 4
    assert lab.dtype == np.uint32
    assert np.array_equal(lab, expected)


def test_box_prompts_are_2D_boxes_on_their_z_slice(monkeypatch, tmp_path):
    _, model, session, _, _ = _make_model(monkeypatch, tmp_path)
    image = np.zeros((3, 6, 9))
    model.add_prompt((2, 1, 2, 4, 7), 3, prompt_type='box')
    # Clipped to the image (rounded like nnInteractive)
    model.add_prompt((0, -2.4, 6.6, 3, 12), 5, prompt_type='box')
    # z-slice outside of the z-stack: the object has no prompt in the image
    model.add_prompt((5, 1, 1, 3, 3), 8, prompt_type='box')

    lab = model.segment(image)

    assert _interactions(session) == [
        ('bbox', [[2, 7], [1, 4], [2, 3]], True),
        ('bbox', [[7, 9], [0, 3], [0, 1]], True),
    ]
    expected = np.zeros(image.shape, dtype=np.uint32)
    expected[:, 1:4, 2:7] = 3
    # Smaller object on top
    expected[:, 0:3, 7:9] = 5
    assert np.array_equal(lab, expected)
    assert 8 not in lab


def test_box_prompts_require_an_object(monkeypatch, tmp_path):
    _, model, _, _, _ = _make_model(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match='must belong to an object'):
        model.add_prompt((0, 1, 1, 3, 3), 0, prompt_type='box')
    with pytest.raises(ValueError, match='not supported by nnInteractive'):
        model.add_prompt(np.ones((3, 3)), 1, prompt_type='brush_stroke')


def test_scribble_and_lasso_masks_become_one_interaction_per_z_slice(
        monkeypatch, tmp_path
    ):
    _, model, session, _, _ = _make_model(monkeypatch, tmp_path)
    image = np.zeros((4, 6, 9))
    scribble = np.zeros(image.shape, dtype=np.uint8)
    scribble[0, 1, 2:6] = 1
    scribble[2, 3:5, 7] = 255
    lasso = np.zeros(image.shape, dtype=bool)
    lasso[1, 2:5, 1:4] = True
    model.add_prompt(scribble, 2, prompt_type='scribble')
    model.add_prompt(lasso, 2, prompt_type='lasso')

    lab = model.segment(image)

    calls = _interactions(session)
    assert [(c[0], c[1], c[2]) for c in calls] == [
        ('lasso', True, [[1, 4], [2, 5], [1, 2]]),
        ('scribble', True, [[2, 6], [1, 2], [0, 1]]),
        ('scribble', True, [[7, 8], [3, 5], [2, 3]]),
    ]
    # Back to (Z, Y, X), the masks are the prompts
    to_zyx = [np.moveaxis(c[3], (0, 1, 2), (2, 1, 0)) for c in calls]
    assert np.array_equal(to_zyx[0], lasso)
    assert np.array_equal(to_zyx[1] | to_zyx[2], scribble > 0)
    assert np.array_equal(lab > 0, lasso | (scribble > 0))
    assert set(np.unique(lab)) == {0, 2}


def test_masks_are_entire_volumes_with_older_nninteractive(
        monkeypatch, tmp_path
    ):
    _, model, session, _, _ = _make_model(
        monkeypatch, tmp_path, session_cls=LegacyFakeSession
    )
    image = np.zeros((2, 5, 8))
    scribble = np.zeros(image.shape, dtype=bool)
    scribble[1, 2, 3:7] = True
    lasso = np.zeros(image.shape, dtype=np.int64)
    lasso[0, 1:3, 0:2] = 7
    model.add_prompt(scribble, 1, prompt_type='scribble')
    model.add_prompt(lasso, 0, prompt_type='lasso')

    model.segment(image)

    calls = _interactions(session)
    assert [(c[0], c[1], c[2]) for c in calls] == [
        ('scribble', True, None), ('lasso', False, None),
    ]
    assert np.array_equal(
        np.moveaxis(calls[0][3], (0, 1, 2), (2, 1, 0)), scribble
    )
    assert np.array_equal(
        np.moveaxis(calls[1][3], (0, 1, 2), (2, 1, 0)), lasso > 0
    )


def test_interactions_order_positive_first_then_negative(
        monkeypatch, tmp_path
    ):
    _, model, session, _, _ = _make_model(monkeypatch, tmp_path)
    image = np.zeros((2, 10, 12))
    scribble = np.zeros(image.shape, dtype=bool)
    scribble[0, 4, 2:5] = True
    neg_scribble = np.zeros(image.shape, dtype=bool)
    neg_scribble[0, 8, 8:10] = True
    lasso = np.zeros(image.shape, dtype=bool)
    lasso[1, 1:3, 1:3] = True
    neg_lasso = np.zeros(image.shape, dtype=bool)
    neg_lasso[1, 7:9, 1:3] = True

    # Added in another order than the interactions
    model.add_prompt((0, 9, 9), 0)
    model.add_prompt((1, 5, 5), 6)
    model.add_prompt(neg_scribble, 0, prompt_type='scribble')
    model.add_prompt(scribble, 6, prompt_type='scribble')
    model.add_prompt(neg_lasso, 0, prompt_type='lasso', parent_obj_id=6)
    model.add_prompt(lasso, 6, prompt_type='lasso')
    model.add_prompt((0, 0, 0, 9, 11), 6, prompt_type='box')

    model.segment(image)

    assert [(c[0], c[-1] if c[0] in ('point', 'bbox') else c[1])
            for c in _interactions(session)] == [
        ('bbox', True), ('lasso', True), ('scribble', True),
        ('point', True), ('lasso', False), ('scribble', False),
        ('point', False),
    ]
    # Interactions reset after the object (the image is kept)
    assert session.calls[-1] == ('reset',)


def test_negative_prompts_for_all_objects_or_one_object(
        monkeypatch, tmp_path
    ):
    _, model, session, _, _ = _make_model(monkeypatch, tmp_path)
    image = np.zeros((1, 12, 12))
    model.add_prompt((0, 2, 2), 1)
    model.add_prompt((0, 8, 8), 2)
    # Background of all the objects
    model.add_prompt((0, 5, 5), 0)
    # Only for object 2
    model.add_prompt((0, 9, 9), 0, parent_obj_id=2)
    only_object_1 = np.zeros(image.shape, dtype=bool)
    only_object_1[0, 0, 0:3] = True
    model.add_prompt(
        only_object_1, 0, prompt_type='scribble', parent_obj_id=1
    )

    model.segment(image, treat_other_objects_as_background=False)

    objects = []
    for call in session.calls:
        if call[0] == 'set_target_buffer':
            objects.append([])
        elif call[0] in ('point', 'scribble'):
            objects[-1].append(
                (call[0], call[1] if call[0] == 'point' else None,
                 call[2] if call[0] == 'point' else call[1])
            )
    assert objects == [
        [('point', (2, 2, 0), True), ('scribble', None, False),
         ('point', (5, 5, 0), False)],
        [('point', (8, 8, 0), True), ('point', (5, 5, 0), False),
         ('point', (9, 9, 0), False)],
    ]


def test_other_objects_prompts_are_negative_only_where_the_mask_leaks(
        monkeypatch, tmp_path
    ):
    image = np.zeros((3, 8, 12))
    inside_scribble = np.zeros(image.shape, dtype=bool)
    inside_scribble[1, 4, 1:3] = True
    outside_scribble = np.zeros(image.shape, dtype=bool)
    outside_scribble[1, 7, 8:11] = True

    def add_prompts(model):
        model.add_prompt((1, 0, 0, 5, 6), 1, prompt_type='box')
        # Object 2: a point and a scribble inside the box of object 1, a
        # point and a scribble outside of it
        model.add_prompt((1, 2, 3), 2)
        model.add_prompt((1, 6, 10), 2)
        model.add_prompt(inside_scribble, 2, prompt_type='scribble')
        model.add_prompt(outside_scribble, 2, prompt_type='scribble')
        # The boxes of the other objects are never used as negatives
        model.add_prompt((1, 0, 0, 8, 12), 2, prompt_type='box')

    _, model, session, _, _ = _make_model(monkeypatch, tmp_path)
    add_prompts(model)
    model.segment(image)
    object_1_calls = _interactions(session)[:3]
    assert [(c[0], c[-1] if c[0] != 'scribble' else c[1])
            for c in object_1_calls] == [
        ('bbox', True), ('scribble', False), ('point', False),
    ]
    assert object_1_calls[2][1] == (3, 2, 1)
    assert np.array_equal(
        np.moveaxis(object_1_calls[1][3], (0, 1, 2), (2, 1, 0)),
        inside_scribble
    )
    # Object 2 (box, 2 scribbles, 2 points) has no other prompts to use
    assert all(c[-1] is True or c[1] is True
               for c in _interactions(session)[3:])

    session.calls.clear()
    add_prompts(model)
    model.segment(image, treat_other_objects_as_background=False)
    assert [c[0] for c in _interactions(session)[:2]] == ['bbox', 'bbox']


def test_image_is_set_once_and_kept_until_another_image(
        monkeypatch, tmp_path
    ):
    _, model, session, _, _ = _make_model(monkeypatch, tmp_path)
    image = np.arange(2*5*6, dtype=np.uint8).reshape(2, 5, 6)
    for _ in range(2):
        model.add_prompt((0, 1, 1), 1)
        model.add_prompt((1, 3, 4), 2)
        model.segment(image)
    assert len(_calls(session, 'set_image')) == 1
    assert len(_calls(session, 'set_target_buffer')) == 4
    assert len(_calls(session, 'reset')) == 4
    assert np.array_equal(
        session.image[0], np.moveaxis(image, (0, 1, 2), (2, 1, 0))
    )

    other_image = image + 1
    model.add_prompt((0, 1, 1), 1)
    model.segment(other_image)
    assert len(_calls(session, 'set_image')) == 2

    # A failed `set_image` is repeated next time
    session.fail_set_image = True
    model.add_prompt((0, 1, 1), 1)
    with pytest.raises(RuntimeError, match='set_image failed'):
        model.segment(image)
    session.fail_set_image = False
    model.add_prompt((0, 1, 1), 1)
    model.segment(image)
    assert len(_calls(session, 'set_image')) == 4

    # A failed preprocessing (raised by the first interaction) too
    session.fail_preprocessing = True
    model.add_prompt((0, 1, 1), 1)
    with pytest.raises(MemoryError, match='preprocessing failed'):
        model.segment(other_image)
    session.fail_preprocessing = False
    model.add_prompt((0, 1, 1), 1)
    lab = model.segment(other_image)
    assert len(_calls(session, 'set_image')) == 6
    assert lab.any()


def test_2D_images_are_single_slice_volumes(monkeypatch, tmp_path):
    _, model, session, _, _ = _make_model(monkeypatch, tmp_path)
    image = np.zeros((5, 7))
    model.add_prompt((np.nan, 3, 5), 1)
    scribble = np.zeros(image.shape, dtype=bool)
    scribble[0, 0:2] = True
    model.add_prompt(scribble, 1, prompt_type='scribble')
    model.add_prompt((None, 0, 4, 2, 7), 2, prompt_type='box')

    lab = model.segment(image, lab=np.zeros(image.shape, dtype=np.uint32))

    assert _calls(session, 'set_image') == [('set_image', (1, 7, 5, 1))]
    assert [c[:3] if c[0] != 'scribble' else (c[0], c[1], c[2])
            for c in _interactions(session)] == [
        ('scribble', True, [[0, 2], [0, 1], [0, 1]]),
        ('point', (5, 3, 0), True),
        ('bbox', [[4, 7], [0, 2], [0, 1]], True),
    ]
    assert lab.shape == image.shape
    expected = np.zeros(image.shape, dtype=np.uint32)
    expected[2:5, 4:7] = 1
    expected[0, 0:2] = 1
    expected[0:2, 4:7] = 2
    assert np.array_equal(lab, expected)


def test_only_single_channel_images(monkeypatch, tmp_path):
    _, model, session, _, _ = _make_model(monkeypatch, tmp_path)
    model.add_prompt((0, 1, 1), 1)
    with pytest.raises(ValueError, match='single-channel'):
        model.segment(np.zeros((5, 7, 3)), lab=np.zeros((5, 7)))
    assert _calls(session, 'set_image') == []
    # Prompts reset after errors too
    assert not model.prompt_ids_image_mapper and not model.points


def test_mask_prompts_are_checked(monkeypatch, tmp_path):
    _, model, session, _, _ = _make_model(monkeypatch, tmp_path)
    image = np.zeros((2, 5, 7))
    with pytest.raises(ValueError, match='empty'):
        model.add_prompt(np.zeros(image.shape), 1, prompt_type='lasso')
    with pytest.raises(ValueError, match='spatial shape'):
        model.add_prompt(np.ones(7), 1, prompt_type='scribble')
    with pytest.raises(ValueError, match='different from the shape .* of its image'):
        model.add_prompt(
            np.ones((2, 4, 7)), 1, prompt_type='scribble', image=image
        )
    assert not model.prompt_ids_image_mapper and not model.mask_prompts

    model.add_prompt((0, 1, 1), 1)
    model.add_prompt(np.ones((2, 4, 7)), 0, prompt_type='scribble')
    with pytest.raises(ValueError, match=r'\(2, 4, 7\).*\(2, 5, 7\)'):
        model.segment(image)
    # Checked before running the model, prompts reset afterwards
    assert _calls(session, 'set_image') == []
    assert not model.negative_mask_prompts and not model.points


def test_prompts_are_reset_after_segment(monkeypatch, tmp_path):
    _, model, _, _, _ = _make_model(monkeypatch, tmp_path)
    image = np.zeros((2, 5, 7))
    scribble = np.zeros(image.shape, dtype=bool)
    scribble[0, 1, 1] = True
    model.add_prompt((0, 1, 1), 1)
    model.add_prompt(scribble, 1, prompt_type='scribble')
    model.add_prompt(scribble, 0, prompt_type='lasso')
    model.add_prompt((0, 0, 0, 2, 2), 1, prompt_type='box')
    assert model.segment(image).any()

    assert not model.prompt_ids_image_mapper
    assert not model.points and not model.boxes
    assert not model.mask_prompts and not model.negative_mask_prompts
    # Nothing left to segment
    assert not model.segment(image).any()


def test_2D_masks_of_z_stacks_are_projected(monkeypatch, tmp_path):
    _, model, _, _, _ = _make_model(monkeypatch, tmp_path)
    image = np.zeros((3, 5, 7))
    model.add_prompt((1, 1, 2, 4, 5), 9, prompt_type='box')
    lab = model.segment(image, lab=np.zeros((5, 7), dtype=np.uint32))
    expected = np.zeros((5, 7), dtype=np.uint32)
    expected[1:4, 2:5] = 9
    assert np.array_equal(lab, expected)


def test_prompts_of_a_crop_are_inserted_at_its_origin(monkeypatch, tmp_path):
    _, model, session, _, _ = _make_model(monkeypatch, tmp_path)
    image = np.zeros((2, 8, 10))
    crop = image[:, 3:7, 4:9]
    lasso = np.zeros(crop.shape, dtype=bool)
    lasso[1, 1:3, 1:4] = True
    model.add_prompt(
        lasso, 4, prompt_type='lasso', image=crop, image_origin=(0, 3, 4)
    )

    lab = model.segment(image)

    assert _calls(session, 'set_image') == [('set_image', (1, 5, 4, 2))]
    expected = np.zeros(image.shape, dtype=np.uint32)
    expected[1, 4:6, 5:8] = 4
    assert np.array_equal(lab, expected)
