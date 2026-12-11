"""nnInteractive as a Cell-ACDC promptable model.

nnInteractive (https://github.com/MIC-DKFZ/nnInteractive) segments one object
of a 3D image from a sequence of interactions (points, boxes, scribbles and
lassos, each positive or negative): after each interaction the model refines
the previous prediction. 2D images are segmented as single-slice volumes.

Prompts are added with `add_prompt` and grouped by object (`prompt_id`), as
for micro-sam (`cellacdc/promptable_models/micro_sam_base.py`):

* 'point': `(z, y, x)` coordinates (same as micro-sam). `prompt_id = 0` adds a
  negative point (background), shared by all the objects or, if
  `parent_obj_id` is not 0, only by the object `parent_obj_id`.
* 'box': `(z, y_min, x_min, y_max, x_max)` coordinates, maximum coordinates
  excluded (same as micro-sam), on the z-slice `z` (nnInteractive models
  accept only 2D boxes). Boxes must belong to an object (`prompt_id > 0`).
* 'scribble' and 'lasso': masks with the spatial shape of the prompt image,
  (Y, X) for 2D images and (Z, Y, X) for z-stacks (the same shape as the
  brush strokes of ConvPaint), whose nonzero pixels are the scribble or the
  filled region of the lasso (the GUI fills the closed contour). As for the
  points, `prompt_id > 0` is a positive prompt of that object and
  `prompt_id = 0` a negative prompt for all the objects (or for the object
  `parent_obj_id` only). Empty masks are refused. nnInteractive scribbles and
  lassos live on one slice: a mask with pixels on several z-slices becomes
  one interaction per z-slice. The masks are stored cropped to their
  bounding box on each z-slice.

`z` is ignored for 2D images (e.g., None or NaN). Only single-channel images
are supported (e.g., RGB images are refused).

`segment` segments each object with a new target buffer, adding its
interactions in this order, each followed by a prediction (nnInteractive is
trained to refine its previous prediction after each interaction):

1. its boxes, lassos, scribbles and points (positive)
2. the negative lassos, scribbles and points of all the objects and of this
   object (`parent_obj_id`)
3. if `treat_other_objects_as_background` is True, the lassos, scribbles and
   points of the other objects as negative interactions, but only those that
   overlap the current mask of the object (a leak into another object),
   because one prediction per prompt of every other object would take
   (number of objects)^2 predictions. The boxes of the other objects are
   never used (they contain background too).

Objects without positive prompts inside the image are not segmented. Points
outside the image are skipped and boxes are clipped to the image.

The labels returned have the IDs of the prompts (smaller objects on top of
larger ones) and the spatial shape of the image, or of `lab` if given (2D
masks of z-stack data: the masks are projected).

The image is set once (nnInteractive preprocesses it) and kept until another
image is segmented, also across `segment` calls (e.g., after adding more
prompts). After each object the interactions are reset.

The prompts are passed to nnInteractive in its axis order (x, y, z): the
image as (1, X, Y, Z), points as (x, y, z), boxes as
`[[x0, x1], [y0, y1], [z, z + 1]]`, masks as (X, Y, Z) volumes, or, with
nnInteractive versions that accept `interaction_bbox`, as the (x, y, z) crop
of the slice with its bounding box.

nnInteractive, torch and huggingface_hub are imported only when the model is
initialized, so that the parameters of this module can be read without them.
"""
import inspect
import os
from collections import defaultdict
from typing import NamedTuple

import numpy as np

from cellacdc import user_profile_path
from cellacdc.promptable_models.micro_sam_base import (
    MicroSamPromptsModel, NotParam, bbox_slices, is_missing
)

MASK_PROMPT_TYPES = ('scribble', 'lasso')

class AvailableModels:
    values = ['nnInteractive_v1.0']

class GPUorCPU:
    values = ['gpu', 'cpu']

class MaskPrompt(NamedTuple):
    """Scribble or lasso on one z-slice, cropped to its bounding box."""
    prompt_type: str
    # z-slice (0 for 2D images)
    z: int
    # Top-left corner of the crop
    y0: int
    x0: int
    # (height, width) boolean mask of the crop
    mask: np.ndarray
    # Spatial shape of the mask given to `add_prompt`
    shape: tuple

class ObjectPrompts(NamedTuple):
    """Prompts used to segment one object (see `Model._object_prompts`)."""
    # Points (z, y, x) of the object
    positive: list
    # Negative points of all the objects and of this object
    negative: list
    # Boxes (z, y_min, x_min, y_max, x_max) of the object
    boxes: list
    # `MaskPrompt`s of the object
    masks: list
    # Negative `MaskPrompt`s of all the objects and of this object
    negative_masks: list
    # Points and `MaskPrompt`s of the other objects (empty if the other
    # objects are not treated as background)
    other_points: list
    other_masks: list

class Model(MicroSamPromptsModel):
    prompt_types = ('point', 'box', 'scribble', 'lasso')
    display_name = 'nnInteractive'

    def __init__(
            self,
            model_name: AvailableModels = 'nnInteractive_v1.0',
            run_on: GPUorCPU = 'cpu',
            device: str = 'None',
            verbose: bool = False,
            torch_number_of_threads: int = os.cpu_count(),
            **kwargs
        ):
        """Initialize nnInteractive (the weights are downloaded the first
        time)

        Parameters
        ----------
        model_name : AvailableModels, optional
            nnInterative model to use. Default is 'nnInteractive_v1.0'
        run_on : {'cpu', 'gpu'}, optional
            Whether to run on CPU or first GPU available. Default is 'cpu'
        device : str, optional
            If not 'None', this is the device used for running the model
            (e.g., 'cuda', 'cuda:1', 'cpu', or the index of the GPU).
            It overrides `run_on`, recommended if you want to use a specific
            GPU (e.g. 'cuda:1'). Default is 'None'
        verbose : bool, optional
            If True, more information will be displayed in the terminal.
            Default is False
        torch_number_of_threads : int, optional
            Number of CPU threads to use for the computation.
            Default is `os.cpu_count()`, i.e., the maximum available CPU cores.
        """
        from nnInteractive.inference.inference_session import (
            nnInteractiveInferenceSession
        )
        from huggingface_hub import snapshot_download

        device = self._get_device(device, run_on)

        self.model = nnInteractiveInferenceSession(
            device=device,  # Set inference device
            use_torch_compile=False,  # Experimental: Not tested yet
            verbose=verbose,
            torch_n_threads=torch_number_of_threads,  # Use available CPU cores
            do_autozoom=True,  # Enables AutoZoom for better patching
            enable_undo=False,  # we have our own undo
        )

        download_dir = os.path.join(user_profile_path, 'acdc-nnInteractive')
        os.makedirs(download_dir, exist_ok=True)

        snapshot_download(
            repo_id='nnInteractive/nnInteractive',
            allow_patterns=[f"{model_name}/*"],
            local_dir=download_dir
        )

        model_path = os.path.join(download_dir, model_name)

        self.model.initialize_from_trained_model_folder(model_path)

        self.verbose = verbose
        # {method name: whether it accepts `interaction_bbox`}
        self._interaction_bbox_support = {}
        self._init_prompts()

    @staticmethod
    def _get_device(device, run_on):
        """torch device of the `device` and `run_on` parameters."""
        isDeviceMissing = (
            is_missing(device)
            or (isinstance(device, str) and device.strip() in ('', 'None'))
        )
        if isDeviceMissing:
            from cellacdc.myutils import torch_utils
            return torch_utils.get_torch_device(gpu=run_on == 'gpu')

        import torch
        if isinstance(device, torch.device):
            return device
        if isinstance(device, int) or str(device).strip().isdigit():
            return torch.device('cuda', int(device))
        return torch.device(str(device).strip())

    def _reset_prompts(self):
        super()._reset_prompts()
        # {prompt_id: [MaskPrompt, ...]}
        self.mask_prompts = defaultdict(list)
        # {parent_obj_id (0 = all objects): [MaskPrompt, ...]}
        self.negative_mask_prompts = defaultdict(list)

    def _split_mask_prompt(self, prompt, prompt_type, image):
        """`MaskPrompt`s of the mask `prompt`, one per z-slice."""
        mask = np.asarray(prompt)
        if mask.ndim not in (2, 3):
            raise ValueError(
                f'{prompt_type.capitalize()} prompts must be masks with the '
                'spatial shape of the image, (Y, X) for 2D images or '
                f'(Z, Y, X) for z-stacks, not with shape {mask.shape}.'
            )

        if image is not None:
            image_shape = np.asarray(image).shape
            if image_shape != mask.shape:
                raise ValueError(
                    f'The {prompt_type} prompt has shape {mask.shape}, which '
                    f'is different from the shape {image_shape} of its image.'
                )

        mask = mask != 0
        if not mask.any():
            raise ValueError(
                f'The {prompt_type} prompt is empty (it has no nonzero '
                'pixels).'
            )

        mask3D = mask if mask.ndim == 3 else mask[np.newaxis]
        mask_prompts = []
        for z in np.flatnonzero(mask3D.any(axis=(1, 2))):
            slice_mask = mask3D[z]
            y_slice, x_slice = bbox_slices(slice_mask)
            mask_prompts.append(MaskPrompt(
                prompt_type, int(z), y_slice.start, x_slice.start,
                slice_mask[y_slice, x_slice].copy(), mask.shape
            ))
        return mask_prompts

    def _add_other_prompt(
            self, prompt, prompt_id, parent_obj_id, prompt_type, image
        ):
        if prompt_type not in MASK_PROMPT_TYPES:
            return super()._add_other_prompt(
                prompt, prompt_id, parent_obj_id, prompt_type, image
            )

        mask_prompts = self._split_mask_prompt(prompt, prompt_type, image)
        if prompt_id == 0:
            self.negative_mask_prompts[parent_obj_id].extend(mask_prompts)
            return False

        self.mask_prompts[prompt_id].extend(mask_prompts)
        return True

    def add_prompt(
            self,
            prompt,
            prompt_id: int,
            *args,
            image=None,
            image_origin=(0, 0, 0),
            parent_obj_id=0,
            prompt_type='point',
            **kwargs
        ):
        """Add a prompt to the model

        Parameters
        ----------
        prompt : sequence of floats or np.ndarray
            Point prompt (z, y, x), box prompt (z, y_min, x_min, y_max,
            x_max) with maximum coordinates excluded, or, for 'scribble' and
            'lasso' prompts, a mask with the spatial shape of the image,
            (Y, X) for 2D images and (Z, Y, X) for z-stacks (like the brush
            strokes of ConvPaint), whose nonzero pixels are the scribble or
            the filled region of the lasso. `z` is ignored for 2D images (it
            can be None).
        prompt_id : int
            ID of the object. If 0, the point, scribble or lasso prompt is a
            negative prompt (background). Box prompts require
            `prompt_id > 0`.
        image : np.ndarray, optional
            Image the prompt refers to (e.g., a crop of the image passed to
            `segment`, see `image_origin`). If None, the image passed to
            `segment` is used. Default is None
        image_origin : tuple of (z0, y0, x0) coordinates, optional
            Origin of `image` in the image passed to `segment`. Default is
            (0, 0, 0)
        parent_obj_id : int, optional
            If not 0, a negative prompt (`prompt_id = 0`) is used only for
            the object `parent_obj_id`. Default is 0
        prompt_type : {'point', 'box', 'scribble', 'lasso'}, optional
            Type of the prompt. Default is 'point'
        """
        super().add_prompt(
            prompt, prompt_id, *args, image=image, image_origin=image_origin,
            parent_obj_id=parent_obj_id, prompt_type=prompt_type, **kwargs
        )

    def _object_prompts(self, prompt_id, treat_other_objects_as_background):
        """`ObjectPrompts` of object `prompt_id`."""
        positive = list(self.points.get(prompt_id, []))
        negative = list(self.negative_points.get(0, []))
        negative.extend(self.negative_points.get(prompt_id, []))
        boxes = list(self.boxes.get(prompt_id, []))
        masks = list(self.mask_prompts.get(prompt_id, []))
        negative_masks = list(self.negative_mask_prompts.get(0, []))
        negative_masks.extend(self.negative_mask_prompts.get(prompt_id, []))
        other_points, other_masks = [], []
        if treat_other_objects_as_background:
            for other_id, points in self.points.items():
                if other_id != prompt_id:
                    other_points.extend(points)
            for other_id, mask_prompts in self.mask_prompts.items():
                if other_id != prompt_id:
                    other_masks.extend(mask_prompts)
        return ObjectPrompts(
            positive, negative, boxes, masks, negative_masks, other_points,
            other_masks
        )

    @staticmethod
    def _prompt_volume(prompt_image, is_zstack):
        """`prompt_image` as a (Z, Y, X) volume (Z = 1 for 2D images)."""
        expected_ndim = 3 if is_zstack else 2
        if prompt_image.ndim != expected_ndim:
            raise ValueError(
                'nnInteractive requires single-channel (grayscale) images, '
                '(Y, X) 2D images or (Z, Y, X) z-stacks, not an image with '
                f'shape {prompt_image.shape} (e.g., RGB or multi-channel '
                'images are not supported).'
            )
        if is_zstack:
            return prompt_image
        return prompt_image[np.newaxis]

    @staticmethod
    def _check_mask_shapes(objects, spatial_shape):
        for prompts in objects.values():
            for mask_prompt in (*prompts.masks, *prompts.negative_masks):
                if tuple(mask_prompt.shape) == tuple(spatial_shape):
                    continue
                raise ValueError(
                    f'The {mask_prompt.prompt_type} prompt has shape '
                    f'{mask_prompt.shape}, which is different from the shape '
                    f'{spatial_shape} of the image of the prompts.'
                )

    def _set_image(self, volume, image_key):
        """Set the (Z, Y, X) `volume` in the nnInteractive session, unless
        it is the image set last (its preprocessing is kept)."""
        if image_key == self._embeddings_image_key:
            return
        # Not valid anymore if `set_image` fails
        self._embeddings_image_key = None
        # nnInteractive requires (c, x, y, z) images
        image_xyz = np.moveaxis(volume, (0, 1, 2), (2, 1, 0))[np.newaxis]
        self.model.set_image(image_xyz)
        self._embeddings_image_key = image_key

    def _accepts_interaction_bbox(self, method):
        """True if the session `method` accepts `interaction_bbox` (newer
        nnInteractive versions), otherwise the masks are passed as entire
        volumes."""
        name = getattr(method, '__name__', str(method))
        isSupported = self._interaction_bbox_support.get(name)
        if isSupported is None:
            try:
                params = inspect.signature(method).parameters
            except (TypeError, ValueError):
                params = {}
            isSupported = 'interaction_bbox' in params
            self._interaction_bbox_support[name] = isSupported
        return isSupported

    @staticmethod
    def _point_xyz(point, shape):
        """(x, y, z) integer coordinates of the (z, y, x) `point` or None if
        it is outside of the (Z, Y, X) `shape`."""
        z, y, x = point
        Z, Y, X = shape
        # The pixel (row, col) covers [row, row+1) x [col, col+1)
        y, x = int(np.floor(y)), int(np.floor(x))
        if not (0 <= z < Z and 0 <= y < Y and 0 <= x < X):
            return
        return x, y, int(z)

    @staticmethod
    def _box_xyz(box, shape):
        """nnInteractive bounding box `[[x0, x1], [y0, y1], [z, z+1]]` of
        the `(z, y_min, x_min, y_max, x_max)` box clipped to the (Z, Y, X)
        `shape`, or None if it is outside."""
        z, y0, x0, y1, x1 = box
        Z, Y, X = shape
        if not 0 <= z < Z:
            return
        y0, y1 = max(int(round(y0)), 0), min(int(round(y1)), Y)
        x0, x1 = max(int(round(x0)), 0), min(int(round(x1)), X)
        if y1 <= y0 or x1 <= x0:
            return
        return [[x0, x1], [y0, y1], [int(z), int(z) + 1]]

    def _add_point(self, point, shape, include):
        point_xyz = self._point_xyz(point, shape)
        if point_xyz is None:
            return False
        self.model.add_point_interaction(
            point_xyz, include_interaction=include, run_prediction=True
        )
        return True

    def _add_box(self, box, shape):
        bbox = self._box_xyz(box, shape)
        if bbox is None:
            return False
        self.model.add_bbox_interaction(
            bbox, include_interaction=True, run_prediction=True
        )
        return True

    def _add_mask(self, mask_prompt, shape, include):
        if mask_prompt.prompt_type == 'lasso':
            method = self.model.add_lasso_interaction
        else:
            method = self.model.add_scribble_interaction

        Z, Y, X = shape
        z, y0, x0 = mask_prompt.z, mask_prompt.y0, mask_prompt.x0
        # (height, width) --> (x, y, z) crop
        crop_xyz = mask_prompt.mask.T[:, :, np.newaxis].astype(np.uint8)
        w, h = crop_xyz.shape[:2]
        if self._accepts_interaction_bbox(method):
            method(
                crop_xyz, include_interaction=include, run_prediction=True,
                interaction_bbox=[[x0, x0 + w], [y0, y0 + h], [z, z + 1]]
            )
        else:
            volume_xyz = np.zeros((X, Y, Z), dtype=np.uint8)
            volume_xyz[x0:x0 + w, y0:y0 + h, z:z + 1] = crop_xyz
            method(
                volume_xyz, include_interaction=include, run_prediction=True
            )
        return True

    @staticmethod
    def _overlaps(target_xyz, prompt, shape):
        """True if the point or `MaskPrompt` `prompt` overlaps the current
        mask in the (X, Y, Z) target buffer."""
        if isinstance(prompt, MaskPrompt):
            local_mask = prompt.mask.T
            w, h = local_mask.shape
            target = target_xyz[
                prompt.x0:prompt.x0 + w, prompt.y0:prompt.y0 + h, prompt.z
            ]
            return bool(target[local_mask].any())

        point_xyz = Model._point_xyz(prompt, shape)
        if point_xyz is None:
            return False
        return bool(target_xyz[point_xyz] > 0)

    @staticmethod
    def _masks_of_type(mask_prompts, prompt_type, shape=None):
        return [
            mask_prompt for mask_prompt in mask_prompts
            if mask_prompt.prompt_type == prompt_type
            and (shape is None or tuple(mask_prompt.shape) == tuple(shape))
        ]

    def _segment_object(self, volume, prompts, spatial_shape):
        """(Z, Y, X) boolean mask of one object (None if it has no positive
        prompts inside the image)."""
        shape = volume.shape
        Z, Y, X = shape
        target_xyz = np.zeros((X, Y, Z), dtype=np.uint8)
        self.model.set_target_buffer(target_xyz)
        try:
            num_positive = 0
            for box in prompts.boxes:
                num_positive += self._add_box(box, shape)
            for prompt_type in ('lasso', 'scribble'):
                for mask_prompt in self._masks_of_type(
                        prompts.masks, prompt_type):
                    num_positive += self._add_mask(mask_prompt, shape, True)
            for point in prompts.positive:
                num_positive += self._add_point(point, shape, True)

            if num_positive == 0:
                return

            for prompt_type in ('lasso', 'scribble'):
                for mask_prompt in self._masks_of_type(
                        prompts.negative_masks, prompt_type):
                    self._add_mask(mask_prompt, shape, False)
            for point in prompts.negative:
                self._add_point(point, shape, False)

            # Other objects: only where the mask leaked into them. Masks of
            # other prompt images (other shape) are skipped
            other_prompts = [
                *self._masks_of_type(
                    prompts.other_masks, 'lasso', spatial_shape
                ),
                *self._masks_of_type(
                    prompts.other_masks, 'scribble', spatial_shape
                ),
                *prompts.other_points,
            ]
            for other_prompt in other_prompts:
                if not self._overlaps(target_xyz, other_prompt, shape):
                    continue
                if isinstance(other_prompt, MaskPrompt):
                    self._add_mask(other_prompt, shape, False)
                else:
                    self._add_point(other_prompt, shape, False)

            # Back to (Z, Y, X)
            return np.moveaxis(target_xyz, (0, 1, 2), (2, 1, 0)) > 0
        except BaseException:
            # nnInteractive raises the errors of the preprocessing of
            # `set_image` (done in background) at the first interaction and
            # keeps raising them: set the image again next time
            self._embeddings_image_key = None
            raise
        finally:
            try:
                self.model.reset_interactions()
            except Exception:
                # Set the image again next time (it resets the session)
                self._embeddings_image_key = None

    def _segment_image_objects(
            self, prompt_image, image_key, objects, is_zstack,
            segment_entire_z_stack, **kwargs
        ):
        volume = self._prompt_volume(prompt_image, is_zstack)
        spatial_shape = volume.shape if is_zstack else volume.shape[1:]
        # Check all the prompts before running the model
        self._check_mask_shapes(objects, spatial_shape)
        self._set_image(volume, image_key)
        for prompt_id, prompts in objects.items():
            obj_mask = self._segment_object(volume, prompts, spatial_shape)
            if obj_mask is not None and not is_zstack:
                obj_mask = obj_mask[0]
            yield prompt_id, obj_mask

    def segment(
            self,
            image,
            lab: NotParam = None,
            treat_other_objects_as_background: bool = True,
            *args,
            **kwargs
        ):
        """Segment the objects using the prompts added (then reset)

        Parameters
        ----------
        image : (Y, X) or (Z, Y, X) np.ndarray
            Single-channel 2D image or z-stack to segment.
        lab : np.ndarray, optional
            Current segmentation masks. Used only to determine the shape of
            the output (e.g., 2D masks of z-stack data, where the 3D masks
            of the objects are projected). Default is None
        treat_other_objects_as_background : bool, optional
            If True, the points, scribbles and lassos of the other objects
            are used as negative prompts for each object where its mask
            overlaps them (e.g., to separate touching objects).
            Default is True

        Returns
        -------
        np.ndarray of uint32
            Labels of the segmented objects (IDs are the prompt IDs) with
            the spatial shape of `image` (or of `lab` if given). Smaller
            objects are on top of larger ones.

        Raises
        ------
        ValueError
            If the image is not single-channel or if the shape of a
            scribble or lasso prompt is not the shape of its image.
        """
        return self._segment(
            image, lab, treat_other_objects_as_background, True
        )

def url_help():
    return 'https://github.com/MIC-DKFZ/nnInteractive'
