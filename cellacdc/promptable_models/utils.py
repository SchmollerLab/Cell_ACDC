from typing import List, Literal

import numpy as np

import scipy.ndimage
import skimage.draw
import skimage.measure
import skimage.morphology

from cellacdc import printl

BRUSH_STROKES_ZPROJ_FUNCS = {
    'max z-projection': lambda img: img.max(axis=0),
    'mean z-projection': lambda img: img.mean(axis=0),
    'median z-proj.': lambda img: np.median(img, axis=0),
}

def _get_segm_info_value(segmInfo_df, idx, col):
    """Return `segmInfo_df.at[idx, col]` handling duplicated index (first
    value is returned) and missing entries (None is returned)."""
    if segmInfo_df is None:
        return

    try:
        value = segmInfo_df.at[idx, col]
    except ValueError:
        try:
            value = segmInfo_df.loc[idx, col].iloc[0]
        except Exception as err:
            return
    except Exception as err:
        return

    if hasattr(value, 'iloc'):
        if len(value) == 0:
            return
        value = value.iloc[0]

    return value

def get_brush_strokes_image_source(posData, frame_i, annot_ndim):
    """Get the source of the image corresponding to 2D brush strokes of
    z-stack data at frame `frame_i`, i.e., the z-projection or the z-slice
    used in the GUI (columns 'which_z_proj_gui' and 'z_slice_used_gui' of
    `posData.segmInfo_df`).

    Parameters
    ----------
    posData : cellacdc.load.loadData
        Position data (see `get_brush_strokes_image`).
    frame_i : int
        Frame index.
    annot_ndim : int
        Number of dimensions of the annotation array (2 for (Y, X) and 3 for
        (Z, Y, X)).

    Returns
    -------
    str, int, or None
        Name of the z-projection (key of `BRUSH_STROKES_ZPROJ_FUNCS`) or
        index of the z-slice. None if the image does not depend on the
        z-slice or z-projection used in the GUI (3D annotations or 2D data).
    """
    SizeZ = getattr(posData, 'SizeZ', 1)
    if annot_ndim == 3 or SizeZ == 1:
        return

    img = posData.img_data[frame_i]
    if img.ndim != 3:
        return

    segmInfo_df = getattr(posData, 'segmInfo_df', None)
    idx = (getattr(posData, 'filename', None), frame_i)
    zProjHow = _get_segm_info_value(segmInfo_df, idx, 'which_z_proj_gui')
    if zProjHow in BRUSH_STROKES_ZPROJ_FUNCS:
        return zProjHow

    z = _get_segm_info_value(segmInfo_df, idx, 'z_slice_used_gui')
    try:
        z = int(z)
    except Exception as err:
        z = len(img)//2
    return min(max(z, 0), len(img)-1)

def get_brush_strokes_image(posData, frame_i, annot_ndim, source=None):
    """Get the image corresponding to the brush strokes annotation of
    frame `frame_i`, i.e., the image the promptable model sees.

    Parameters
    ----------
    posData : cellacdc.load.loadData
        Position data. Required attributes are `img_data`, `SizeZ`, and,
        for 2D annotations of z-stack data, `segmInfo_df` and `filename`.
    frame_i : int
        Frame index.
    annot_ndim : int
        Number of dimensions of the annotation array (2 for (Y, X) and 3 for
        (Z, Y, X)).
    source : str or int, optional
        Source of the image of 2D annotations of z-stack data (name of the
        z-projection or index of the z-slice, see
        `get_brush_strokes_image_source`), e.g., the one displayed when the
        brush strokes were painted. If None, the source used in the GUI at
        frame `frame_i` is used. Ignored with 3D annotations or 2D data.
        Default is None

    Returns
    -------
    np.ndarray
        Image with `annot_ndim` dimensions. With 2D annotations of z-stack
        data, this is the z-slice or the z-projection `source` (default is
        the one used in the GUI at frame `frame_i`, i.e., columns
        'z_slice_used_gui' and 'which_z_proj_gui' of `posData.segmInfo_df`).

    Raises
    ------
    ValueError
        If the number of dimensions of the image is different from
        `annot_ndim` (e.g., RGB images).
    """
    img = posData.img_data[frame_i]
    SizeZ = getattr(posData, 'SizeZ', 1)
    if annot_ndim == 3 or SizeZ == 1 or img.ndim != 3:
        image = img
    else:
        # 2D annotations of z-stack data --> use the z-slice or projection
        # `source` (default is the one used in the GUI)
        if source is None:
            source = get_brush_strokes_image_source(
                posData, frame_i, annot_ndim
            )
        zproj_func = BRUSH_STROKES_ZPROJ_FUNCS.get(source)
        if zproj_func is not None:
            image = zproj_func(img)
        else:
            z = min(max(int(source), 0), len(img)-1)
            image = img[z]

    if image.ndim != annot_ndim:
        raise ValueError(
            f'The image of frame n. {frame_i+1} has shape {image.shape} '
            f'which is not compatible with {annot_ndim}D brush strokes. '
            'Brush strokes require single-channel (grayscale) 2D or 3D '
            'images (e.g., RGB images are not supported).'
        )

    return image

def train_model_on_brush_strokes(model, prompts_data, logger_func=print):
    """Add brush strokes prompts to a promptable model and train it.

    Parameters
    ----------
    model : promptable model
        Either an in-process `acdcPromptSegment.Model` or a service
        `ModelClient`. Must have `add_prompt` and `train` methods.
    prompts_data : list of tuples
        Each item is (pos_i, frame_i, annot, image) where `annot` is the
        brush strokes annotation (0 = unlabelled, 1 = background,
        2 = foreground) with the same shape as `image`.
    logger_func : callable, optional
        Function used to log progress. Default is `print`

    Returns
    -------
    dict or None
        Training summary returned by `model.train()`.
    """
    for pos_i, frame_i, annot, image in prompts_data:
        logger_func(
            f'Adding brush strokes of frame n. {frame_i+1} '
            f'(position n. {pos_i+1})...'
        )
        model.add_prompt(
            prompt=annot,
            prompt_id=0,
            image=image,
            prompt_type='brush_stroke',
            frame_i=int(frame_i),
            pos_i=int(pos_i)
        )

    logger_func('Training model on brush strokes...')
    return model.train()

def get_brush_disk_mask(radius):
    """Boolean disk mask with shape (2*radius+1, 2*radius+1)"""
    radius = max(int(radius), 0)
    return skimage.morphology.disk(radius, dtype=bool)

def stamp_brush_disk(annot2D, yc, xc, disk_mask, value):
    """Set `annot2D` to `value` inside `disk_mask` centered at (yc, xc),
    clipped at all image borders.

    Parameters
    ----------
    annot2D : np.ndarray
        2D (Y, X) annotation array modified in-place.
    yc, xc : float
        Center of the disk in pixel coordinates (floored to integers).
    disk_mask : np.ndarray
        Boolean disk mask with odd shape (e.g., from `get_brush_disk_mask`).
    value : int
        Value to paint.

    Returns
    -------
    bool
        True if at least part of the disk is inside the image.
    """
    Y, X = annot2D.shape[-2:]
    dh, dw = disk_mask.shape
    ry, rx = dh//2, dw//2
    yc, xc = int(np.floor(yc)), int(np.floor(xc))
    y0, y1 = yc - ry, yc + ry + 1
    x0, x1 = xc - rx, xc + rx + 1
    y0c, y1c = max(y0, 0), min(y1, Y)
    x0c, x1c = max(x0, 0), min(x1, X)
    if y0c >= y1c or x0c >= x1c:
        return False

    local_mask = disk_mask[y0c-y0:dh-(y1-y1c), x0c-x0:dw-(x1-x1c)]
    annot2D[y0c:y1c, x0c:x1c][local_mask] = value
    return True

def paint_brush_stroke(
        annot2D, y, x, value, radius, last_yx=None, disk_mask=None
    ):
    """Paint a brush stroke with a disk of radius `radius` at (y, x) and,
    if `last_yx` is not None, along the segment from `last_yx` to (y, x)
    (stamping disks every `max(radius/2, 1)` pixels to avoid gaps between
    consecutive mouse positions).

    Parameters
    ----------
    annot2D : np.ndarray
        2D (Y, X) annotation array modified in-place.
    y, x : float
        Current position in pixel coordinates.
    value : int
        Value to paint (e.g., 0 = erase, 1 = background, 2 = foreground).
    radius : int
        Radius of the brush in pixels.
    last_yx : tuple of floats, optional
        Previous position of the stroke. Default is None
    disk_mask : np.ndarray, optional
        Precomputed disk mask (see `get_brush_disk_mask`). Default is None
    """
    if disk_mask is None:
        disk_mask = get_brush_disk_mask(radius)

    if last_yx is None:
        stamp_brush_disk(annot2D, y, x, disk_mask, value)
        return

    y0, x0 = last_yx
    dist = float(np.hypot(y - y0, x - x0))
    step = max(radius/2, 1)
    num_steps = int(np.ceil(dist/step))
    if num_steps == 0:
        stamp_brush_disk(annot2D, y, x, disk_mask, value)
        return

    for t in np.linspace(0, 1, num_steps+1)[1:]:
        yc = y0 + t*(y - y0)
        xc = x0 + t*(x - x0)
        stamp_brush_disk(annot2D, yc, xc, disk_mask, value)

def lasso_mask(yy, xx, shape):
    """Boolean mask of the region enclosed by the closed freehand contour
    (lasso) with vertices (`yy`, `xx`), including the contour itself.

    Parameters
    ----------
    yy, xx : sequences of floats
        Coordinates of the vertices of the contour (the contour is closed
        from the last vertex to the first one). Vertices outside the image
        are clipped.
    shape : tuple of 2 ints
        Shape (Y, X) of the image.

    Returns
    -------
    (Y, X) np.ndarray of bool
        Filled lasso (empty if the contour encloses less than one pixel,
        e.g., with fewer than 3 vertices).
    """
    mask = np.zeros(shape, dtype=bool)
    if len(yy) < 3 or len(xx) < 3:
        return mask

    Y, X = shape
    # The pixel (row, col) covers [row, row+1) x [col, col+1) in the GUI
    # coordinates (its center is at row + 0.5, col + 0.5)
    yy = np.clip(np.asarray(yy, dtype=float), 0, Y - 1e-3)
    xx = np.clip(np.asarray(xx, dtype=float), 0, X - 1e-3)
    rr, cc = skimage.draw.polygon(yy - 0.5, xx - 0.5, shape=shape)
    mask[rr, cc] = True
    contour = skimage.draw.polygon_perimeter(
        np.floor(yy).astype(int), np.floor(xx).astype(int), shape=shape
    )
    # Shoelace formula: no lasso without area (e.g., a click with jitter or
    # a straight drag). The signed areas of the lobes of a self-intersecting
    # contour (e.g., a figure eight) cancel out: keep it if a pixel inside is
    # not next to the contour (which can miss pixels that the curve crosses)
    area = 0.5*abs(np.dot(xx, np.roll(yy, 1)) - np.dot(yy, np.roll(xx, 1)))
    if area < 1:
        near_contour = np.zeros(shape, dtype=bool)
        near_contour[contour] = True
        near_contour = scipy.ndimage.binary_dilation(
            near_contour, np.ones((3, 3))
        )
        if not (mask & ~near_contour).any():
            return np.zeros(shape, dtype=bool)
    mask[contour] = True
    return mask

def crop_mask(mask):
    """Crop the boolean 2D `mask` to the bounding box of its True values.

    Returns
    -------
    tuple or None
        `(y0, x0, local_mask)` where (y0, x0) is the top-left corner of the
        crop in `mask` and `local_mask` a copy of the crop. None if `mask`
        is empty.
    """
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return None

    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    x0, x1 = int(cols[0]), int(cols[-1]) + 1
    return y0, x0, mask[y0:y1, x0:x1].copy()

def mask_prompt_to_array(prompt, shape):
    """Full-size mask of a scribble or lasso prompt of the GUI.

    Parameters
    ----------
    prompt : dict
        Scribble or lasso prompt with the keys 'z' (None for 2D data),
        'y0', 'x0' (top-left corner of 'mask') and 'mask' (boolean 2D
        crop).
    shape : tuple of ints
        Spatial shape of the image the prompt is given for: (Y, X) for 2D
        images or (Z, Y, X) for z-stacks.

    Returns
    -------
    np.ndarray of bool or None
        Mask with shape `shape`, where only z-slice 'z' of z-stacks has
        True values. The parts of the prompt outside the image are dropped.
        None if nothing is left (or if 'z' is outside the z-stack).
    """
    out = np.zeros(shape, dtype=bool)
    if len(shape) == 3:
        z = prompt.get('z')
        z = 0 if z is None else int(z)
        if not 0 <= z < shape[0]:
            return None
        plane = out[z]
    else:
        plane = out

    local_mask = np.asarray(prompt['mask'], dtype=bool)
    Y, X = plane.shape
    y0, x0 = int(prompt['y0']), int(prompt['x0'])
    h, w = local_mask.shape
    y0c, x0c = max(y0, 0), max(x0, 0)
    y1c, x1c = min(y0 + h, Y), min(x0 + w, X)
    if y0c >= y1c or x0c >= x1c:
        return None

    plane[y0c:y1c, x0c:x1c] = local_mask[y0c-y0:y1c-y0, x0c-x0:x1c-x0]
    if not plane.any():
        return None
    return out

def clip_mask_prompts_to_zoom(prompts, ymin, xmin, ymax, xmax):
    """Scribble and lasso prompts of the GUI (see `mask_prompt_to_array`)
    cropped to the zoomed area (ymin:ymax, xmin:xmax), in the coordinates
    of the zoomed area. The prompts are not modified, the ones without
    pixels in the zoomed area are dropped."""
    clipped = []
    for prompt in prompts:
        local_mask = np.asarray(prompt['mask'], dtype=bool)
        h, w = local_mask.shape
        y0, x0 = int(prompt['y0']), int(prompt['x0'])
        y0c, x0c = max(y0, ymin), max(x0, xmin)
        y1c, x1c = min(y0 + h, ymax), min(x0 + w, xmax)
        if y0c >= y1c or x0c >= x1c:
            continue
        cropped = crop_mask(local_mask[y0c-y0:y1c-y0, x0c-x0:x1c-x0])
        if cropped is None:
            continue
        cy0, cx0, cropped_mask = cropped
        clipped.append({
            **prompt,
            'y0': y0c - ymin + cy0, 'x0': x0c - xmin + cx0,
            'mask': cropped_mask
        })
    return clipped

def render_mask_prompts(
        prompts, shape, colors, z=None, scribble_alpha=230, lasso_alpha=90
    ):
    """RGBA image of the scribble and lasso prompts of the GUI (see
    `mask_prompt_to_array`) for display.

    Parameters
    ----------
    prompts : list of dicts
        Prompts with the keys 'type' ('scribble' or 'lasso'), 'id', 'z',
        'y0', 'x0' and 'mask'.
    shape : tuple of 2 ints
        Shape (Y, X) of the displayed image.
    colors : dict
        RGB colour (0-255) of each prompt ID.
    z : int, optional
        If not None, only the prompts on z-slice `z` (or without z-slice)
        are drawn. Default is None (all the prompts, e.g., z-projections)
    scribble_alpha, lasso_alpha : int, optional
        Opacity (0-255) of the scribbles and of the inside of the lassos
        (the contour of the lassos is opaque).

    Returns
    -------
    (Y, X, 4) np.ndarray of uint8
        Lassos are drawn first, so that scribbles are on top of them.
    """
    import skimage.segmentation

    rgba = np.zeros((*shape, 4), dtype=np.uint8)
    Y, X = shape
    ordered = sorted(prompts, key=lambda prompt: prompt['type'] != 'lasso')
    for prompt in ordered:
        if z is not None and prompt['z'] is not None and prompt['z'] != z:
            continue
        local_mask = np.asarray(prompt['mask'], dtype=bool)
        y0, x0 = int(prompt['y0']), int(prompt['x0'])
        h, w = local_mask.shape
        y0c, x0c = max(y0, 0), max(x0, 0)
        y1c, x1c = min(y0 + h, Y), min(x0 + w, X)
        if y0c >= y1c or x0c >= x1c:
            continue
        local_mask = local_mask[y0c-y0:y1c-y0, x0c-x0:x1c-x0]
        region = rgba[y0c:y1c, x0c:x1c]
        rgb = tuple(colors[prompt['id']])[:3]
        if prompt['type'] == 'lasso':
            region[local_mask] = (*rgb, lasso_alpha)
            contour = skimage.segmentation.find_boundaries(
                np.pad(local_mask, 1), mode='inner'
            )[1:-1, 1:-1]
            region[contour] = (*rgb, 255)
        else:
            region[local_mask] = (*rgb, scribble_alpha)
    return rgba

def mask_prompt_at(prompts, y, x, z=None):
    """The scribble or lasso prompt shown on top at pixel (`y`, `x`) by
    `render_mask_prompts` (lassos first, each type in drawing order; the
    inside of the lassos counts), or None. `z` as in `render_mask_prompts`.
    """
    ordered = sorted(prompts, key=lambda prompt: prompt['type'] != 'lasso')
    for prompt in reversed(ordered):
        if z is not None and prompt['z'] is not None and prompt['z'] != z:
            continue
        mask = np.asarray(prompt['mask'], dtype=bool)
        row, col = int(y) - int(prompt['y0']), int(x) - int(prompt['x0'])
        h, w = mask.shape
        if 0 <= row < h and 0 <= col < w and mask[row, col]:
            return prompt
    return None

def add_objects_to_brush_strokes(annot, lab, foreground_ids):
    """Add segmentation masks to the brush strokes annotation (in-place):
    the objects of `lab` with IDs in `foreground_ids` become foreground
    (value 2) and the background of `lab` (value 0) becomes background
    (value 1). The other objects are left not annotated.

    Only the pixels that are not annotated yet (value 0 in `annot`) are
    modified, i.e., the existing brush strokes are kept.

    Parameters
    ----------
    annot : np.ndarray
        Brush strokes annotation (0 = not annotated, 1 = background,
        2 = foreground) modified in-place. It can be a view (e.g., a
        z-slice or a cutout) of a larger annotation array.
    lab : np.ndarray
        Segmentation masks (labels) with the same shape as `annot`.
    foreground_ids : iterable of int
        IDs of the objects of `lab` used as foreground. IDs that are not
        in `lab` are ignored.

    Returns
    -------
    tuple of ints
        Number of foreground and background pixels added.

    Raises
    ------
    ValueError
        If `annot` and `lab` do not have the same shape.
    """
    if annot.shape != lab.shape:
        raise ValueError(
            f'The brush strokes shape {annot.shape} is different from the '
            f'segmentation masks shape {lab.shape}.'
        )

    foreground_ids = np.asarray(list(foreground_ids), dtype=np.int64)
    not_annotated_mask = annot == 0
    foreground_mask = (
        np.isin(lab, foreground_ids) & (lab > 0) & not_annotated_mask
    )
    background_mask = (lab == 0) & not_annotated_mask
    annot[foreground_mask] = 2
    annot[background_mask] = 1
    num_foreground = int(np.count_nonzero(foreground_mask))
    num_background = int(np.count_nonzero(background_mask))
    return num_foreground, num_background


def log_mask_selection(prompt_id, masks, scores, mask_idx, z_slice=None):
    """Log mask sizes and scores for debugging prompt segmentation."""
    z_info = f" z={z_slice}" if z_slice is not None else ""
    printl(f"[DEBUG] Prompt ID {prompt_id}{z_info}:")
    for i, (mask, score) in enumerate(zip(masks, scores)):
        selected = " <-- selected" if i == mask_idx else ""
        printl(f"  mask[{i}]: {int(mask.sum()):7} px, score={score:.6f}{selected}")


def build_combined_mask(model_out):
    """Build a single labeled mask from model output, sorted by area (largest first)."""
    rp_model_out = skimage.measure.regionprops(model_out)
    # Sort by area descending so smaller objects paint on top
    rp_model_out = sorted(rp_model_out, key=lambda x: x.area, reverse=True)

    combined = np.zeros(model_out.shape, dtype=model_out.dtype)
    for obj in rp_model_out:
        combined[obj.slice][obj.image] = obj.label
    return combined


def _in_segmented_z_slices(mask, segmented_mask):
    """`mask` limited to the z-slices where `segmented_mask` has pixels,
    with 3D (z-stack) masks: the promptable models segment only the
    z-slices with prompts (or those they propagate to), so the old objects
    stay on the other z-slices. 2D masks: `mask` (the whole image)."""
    if mask.ndim != 3:
        return mask
    return mask & segmented_mask.any(axis=(1, 2))[:, None, None]


def _apply_overlap_rule(
        lab_old,
        lab_new,
        mode: Literal['union', 'intersection']
    ):
    """
    Apply overlap rules between old and new label masks.

    For each overlapping pair (old ID p, new ID q):
    - union: p OR q region → all become p (old absorbs new). The old
      objects keep all their pixels: if q overlaps several old objects,
      its pixels outside of them go to the one it overlaps most
    - intersection: only p AND q → p; p XOR q → 0 (deleted). With 3D
      masks, only on the z-slices where the new masks overlapping p have
      pixels (p is kept on the other z-slices)

    Non-overlapping regions:
    - Old-only IDs: preserved in all modes
    - New-only IDs: added in 'union', deleted in 'intersection'
    """
    result = np.array(lab_old, copy=True)
    if mode == 'union':
        for q in set(np.unique(lab_new)) - {0}:
            q_mask = lab_new == q
            overlap = lab_old[q_mask]
            overlap = overlap[overlap > 0]
            if not overlap.size:
                result[q_mask] = q
                continue
            ids, counts = np.unique(overlap, return_counts=True)
            result[q_mask & (lab_old == 0)] = ids[counts.argmax()]
        return result

    # Intersection: cut each old object to its overlap with the new masks
    # it overlaps (non-overlapping new IDs are not added)
    for p in set(np.unique(lab_old)) - {0}:
        p_mask = lab_old == p
        overlapping_q_ids = np.unique(lab_new[p_mask])
        overlapping_q_ids = overlapping_q_ids[overlapping_q_ids > 0]
        if not overlapping_q_ids.size:
            continue
        in_q = np.isin(lab_new, overlapping_q_ids)
        result[_in_segmented_z_slices(p_mask & ~in_q, in_q)] = 0

    return result


def _replace_objects(lab_old, lab_new):
    """Old labels where the new masks replace the old objects with the same
    IDs (removed entirely, also where the new masks do not reach; with 3D
    masks only on the z-slices where the new mask of the ID has pixels)
    and are painted on top of the other old objects."""
    result = np.array(lab_old, copy=True)
    new_mask = lab_new > 0
    for q in np.unique(lab_new[new_mask]):
        result[_in_segmented_z_slices(lab_old == q, lab_new == q)] = 0
    result[new_mask] = lab_new[new_mask]
    return result


def changed_area_slice(lab, results, area_slice):
    """(y, x) slices of the bounding box of `area_slice` (e.g., the zoom)
    and of the pixels that any of the `results` changes in `lab` (on any
    z-slice of 3D masks)."""
    Y, X = lab.shape[-2:]
    changed = np.zeros((Y, X), dtype=bool)
    changed[area_slice] = True
    for result in results:
        diff = np.asarray(result) != lab
        changed |= diff.reshape(-1, Y, X).any(axis=0)
    rows = np.flatnonzero(changed.any(axis=1))
    cols = np.flatnonzero(changed.any(axis=0))
    if not rows.size:
        return area_slice
    return (
        slice(int(rows[0]), int(rows[-1])+1),
        slice(int(cols[0]), int(cols[-1])+1)
    )


def insert_model_output_into_labels(
        lab,
        model_out,
        edited_IDs: int | List[int] = 0,
    ):
    """
    Combine model output with existing labels using three strategies.

    Every result is the complete labels to use instead of `lab` (also
    the pixels set to 0), so the caller writes the whole array.

    Parameters
    ----------
    lab : np.ndarray
        Existing label mask
    model_out : np.ndarray
        New label mask from model
    edited_IDs : int or List[int]
        Deprecated, kept for API compatibility. No longer used.

    Returns
    -------
    lab_new, lab_union, lab_intersection : tuple of np.ndarray
        - lab_new: the new masks replace the old objects with the same IDs
          (the old ones are removed entirely, with 3D masks on the
          z-slices where the new masks have pixels), other old objects are
          kept where the new masks do not cover them
        - lab_union: old absorbs new in overlap regions
        - lab_intersection: only overlap regions kept
    """
    # Build combined new mask from model output (sorted by area, smallest on top)
    lab_new = build_combined_mask(model_out)

    # Apply overlap rules for union and intersection
    lab_union = _apply_overlap_rule(lab, lab_new, mode='union')
    lab_intersection = _apply_overlap_rule(lab, lab_new, mode='intersection')
    lab_new = _replace_objects(lab, lab_new)

    return lab_new, lab_union, lab_intersection
