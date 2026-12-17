"""Running segmentation models and trackers outside the windows
(segm_model_segment, tracker_track, the Cellpose 3 denoising),
post-processing their masks, filtering objects by table coordinates and
the single-cell re-segmentation of the main GUI (single_cell_seg and its
overlap helpers, from segm_utils.py).
"""
import inspect
import numpy as np
import skimage.exposure
import skimage.measure
import skimage.morphology
import skimage.draw
import skimage.registration
import skimage.color
import skimage.filters
import skimage.segmentation
from itertools import product
import skimage
from cellacdc.features import custom_post_process_segm
from cellacdc import io
import os # for dbug
import json # for dbug
from . import preprocessing as core_preprocessing


def post_process_segm(labels, return_delIDs=False, **kwargs):
    min_solidity = kwargs.get('min_solidity')
    min_area = kwargs.get('min_area')
    max_elongation = kwargs.get('max_elongation')
    min_obj_no_zslices = kwargs.get('min_obj_no_zslices')
    if labels.ndim == 3:
        delIDs = set()
        if min_obj_no_zslices is not None:
            for obj in skimage.measure.regionprops(labels):
                obj_no_zslices = np.sum(
                    np.count_nonzero(obj.image, axis=(1, 2)).astype(bool)
                )
                if obj_no_zslices < min_obj_no_zslices:
                    labels[obj.slice][obj.image] = 0
                    delIDs.add(obj.label)
        
        for z, lab in enumerate(labels):
            _result = post_process_segm_lab2D(
                lab, min_solidity, min_area, max_elongation,
                return_delIDs=return_delIDs
            )
            if return_delIDs:
                lab, _delIDs = _result
                delIDs.update(_delIDs)
            else:
                lab = _result
            labels[z] = lab
        if return_delIDs:
            result = labels, delIDs
        else:
            result = labels
    else:
        result = post_process_segm_lab2D(
            labels, min_solidity, min_area, max_elongation,
            return_delIDs=return_delIDs
        )

    if return_delIDs:
        labels, delIDs = result
        return labels, delIDs
    else:
        labels = result
        return labels

def post_process_segm_lab2D(
        lab, min_solidity=None, min_area=None, max_elongation=None,
        return_delIDs=False
    ):
    """
    function to remove cells with area<min_area or solidity<min_solidity
    or elongation>max_elongation
    """
    rp = skimage.measure.regionprops(lab.astype(int))
    if return_delIDs:
        delIDs = []
    for obj in rp:
        if min_area is not None:
            if obj.area < min_area:
                lab[obj.slice][obj.image] = 0
                if return_delIDs:
                    delIDs.append(obj.label)
                continue

        if min_solidity is not None:
            if obj.solidity < min_solidity:
                lab[obj.slice][obj.image] = 0
                if return_delIDs:
                    delIDs.append(obj.label)
                continue

        if max_elongation is not None:
            # NOTE: single pixel horizontal or vertical lines minor_axis_length=0
            minor_axis_length = max(1, obj.minor_axis_length)
            elongation = obj.major_axis_length/minor_axis_length
            if elongation > max_elongation:
                lab[obj.slice][obj.image] = 0
                if return_delIDs:
                    delIDs.append(obj.label)

    if return_delIDs:
        return lab, delIDs
    else:
        return lab


def pop_signals_kwarg_if_not_needed(func, kwargs):
    args = inspect.getfullargspec(func).args
    if 'signals' in args:
        return kwargs
    
    kwargs.pop('signals', None)
    return kwargs


def segm_model_segment(
        model, image, model_kwargs, frame_i=None, preproc_recipe=None, 
        is_timelapse_model_and_data=False, posData=None, start_z_slice=0,
    ):
    # Empty recipe = no pre-processing. The GUI parameters dialogs return
    # `[]` when pre-processing is unchecked (the CLI gets None), and copying
    # the time-lapse for no step made the GUI send a float64 copy of the
    # whole video to the model
    if preproc_recipe:
        if is_timelapse_model_and_data:
            image = core_preprocessing.preprocess_frames_from_recipe(image, preproc_recipe)
        else:
            image = core_preprocessing.preprocess_image_from_recipe(image, preproc_recipe)
    
    if is_timelapse_model_and_data:
        model_kwargs = pop_signals_kwarg_if_not_needed(
            model.segment3DT, model_kwargs
        )
        segm_data = model.segment3DT(image, **model_kwargs)
        return segm_data             
    
    model_kwargs = pop_signals_kwarg_if_not_needed(
        model.segment, model_kwargs
    )

    # Some models have `start_z_slice` kwarg
    try:
        lab = model.segment(
            image, 
            frame_i=frame_i, 
            posData=posData, 
            start_z_slice=start_z_slice, 
            **model_kwargs
        )
        return lab
    except TypeError as err:
        if str(err).find('unexpected keyword argument') == -1:
            # Raise error since it's not about the missing posData kwarg
            raise err
    
    # Some models have posData as kwarg and frame_i as second arg
    try:
        lab = model.segment(
            image, 
            frame_i=frame_i, 
            posData=posData, 
            **model_kwargs
        )
        return lab
    except TypeError as err:
        if str(err).find('unexpected keyword argument') == -1:
            # Raise error since it's not about the missing posData kwarg
            raise err
    
    # Some models have frame_i as second arg
    try:
        lab = model.segment(
            image, 
            frame_i=frame_i, 
            **model_kwargs
        )
        return lab
    except TypeError as err:
        pass
    
    lab = model.segment(image, **model_kwargs)
    return lab

def filter_segm_objs_from_table_coords(lab, df):
    cols = []
    if lab.ndim == 3:
        cols = ['z']
    cols.extend(('y', 'x'))
    coords = df[cols].values.T
    IDs_to_keep = lab[tuple(coords)]
    mask_to_keep = np.isin(lab, IDs_to_keep)
    filtered_lab = lab.copy()
    filtered_lab[~mask_to_keep] = 0
    return filtered_lab

def tracker_track(
        segm_data, tracker, track_params, intensity_img=None,
        logger_func=print
    ):
    if getattr(tracker, 'is_worker_tracker', False):
        # `service.client.TrackerClient`: its worker runs this function with
        # the tracker itself
        return tracker.track(
            segm_data, intensity_img=intensity_img, **track_params
        )
    if intensity_img is not None:
        args_to_try = (tuple(), (intensity_img,))
    else:
        args_to_try = (tuple(),)

    kwargs_to_remove = ('', 'signals')
    for args, kwarg_to_remove in product(args_to_try, kwargs_to_remove):
        kwargs = track_params.copy()
        kwargs.pop(kwarg_to_remove, None)
        try:
            tracked_video = tracker.track(segm_data, *args, **kwargs)
            return tracked_video
        except Exception as err:
            is_unexpected_kwarg = (str(err).find(
                "got an unexpected keyword argument 'signals'"
            ) != -1)
            is_missing_arg = (str(err).find(
                "missing 1 required positional argument:"
            ) != -1)
            if is_unexpected_kwarg or is_missing_arg:
                continue
            else:
                raise err


def cellpose_v3_run_denoise(
        image,
        run_params,
        denoise_model=None, 
        init_params=None,
        timelapse=False,
        isZstack=False
    ):
    if denoise_model is None:
        from cellacdc.models.cellpose_v3 import _denoise
        denoise_model = _denoise.CellposeDenoiseModel(**init_params)
    
    denoised_img = denoise_model.run(image, timelapse=timelapse,isZstack=isZstack, **run_params)# may have to give rgb stuff too!
    return denoised_img


def find_overlap(lab_1, lab_2):
    """
    Function to find the overlap between two labeled images.
    Args:
        lab_1: first labeled image
        lab_2: second labeled image
    Returns:
        ID_overlap: list of tuples with the ID of the object in lab_1 and the percentage of overlap with lab_2
    """
    overlap_mask = np.logical_and(lab_1 > 0, lab_2 > 0)

    rp_1 = skimage.measure.regionprops(lab_1)
    ID_overlap = []

    for obj in rp_1:
        label = obj.label
        region_lab_1 = lab_1 == label
        overlap_area = np.sum(np.logical_and(region_lab_1, overlap_mask))
        if overlap_area == 0:
            continue

        total_area = obj.area
        overlap_perc = overlap_area / total_area
        ID_overlap.append((label, overlap_perc))

    return ID_overlap

def get_best_overlapping_label(label_img, obj, allowed_labels):
    allowed_labels = set(allowed_labels)
    if len(allowed_labels) == 0:
        return None

    overlapping_labels = label_img[obj.slice][obj.image]
    if overlapping_labels.size == 0:
        return None

    overlapping_labels = overlapping_labels[np.isin(overlapping_labels, tuple(allowed_labels))]
    if overlapping_labels.size == 0:
        return None

    labels, counts = np.unique(overlapping_labels, return_counts=True)
    return labels[np.argmax(counts)]

def get_obj_from_rps(rps, ID):
    for obj in rps:
        if obj.label == ID:
            return obj
    return None

def get_box_coords(rps, prev_lab_shape, ID, padding):
    """
    Calculate the coordinates of a bounding box around a given ID in a labeled image,
    with optional padding.
    Parameters:
    rps (list): A list of regionprops objects for the labeled image.
    prev_lab_shape (tuple): The shape of the labeled image.
    ID (int): The ID of the object for which to calculate the bounding box.
    padding (float): The fraction of the object's size to use as padding around the bounding box.
    Returns:
    tuple: A tuple containing the coordinates of the bounding box (box_x_min, box_x_max, box_y_min, box_y_max).
    """

    obj = get_obj_from_rps(rps, ID)
    box_x_min, box_y_min, box_x_max, box_y_max = obj.bbox

    size_x = box_x_max - box_x_min
    size_y = box_y_max - box_y_min

    padding_x = int(size_x * padding)
    padding_y = int(size_y * padding)

    box_x_min = max(0, box_x_min - padding_x)
    box_x_max = min(prev_lab_shape[0], box_x_max + padding_x)
    box_y_min = max(0, box_y_min - padding_y)
    box_y_max = min(prev_lab_shape[1], box_y_max + padding_y)

    return box_x_min, box_x_max, box_y_min, box_y_max

def find_overlapping_bboxs(IDs, bboxs):
    """
    Merges overlapping bounding boxes until no two boxes overlap.

    A merged box can overlap a box checked before it, so passes are repeated
    until one merges nothing. Overlapping cutouts cut cells (issue #1335).
    
    Parameters:
    - IDs: List of IDs corresponding to the bounding boxes.
    - bboxs: List of bounding boxes (x_min, x_max, y_min, y_max).
    
    Returns:
    - new_bboxs: List of merged bounding boxes.
    """

    def boxes_overlap(bbox1, bbox2):
        """Helper function to check if two bounding boxes overlap."""
        x_min1, x_max1, y_min1, y_max1 = bbox1
        x_min2, x_max2, y_min2, y_max2 = bbox2

        # Check if there's no overlap
        if (x_max1 <= x_min2 or 
            x_max2 <= x_min1 or 
            y_max1 <= y_min2 or 
            y_max2 <= y_min1
            ):
            return False
        else:
            return True
        
    IDs =  [[ID] for ID in IDs]

    while True:
        merged = [False] * len(bboxs)  # Keep track of whether a box has been merged
        new_bboxs = []
        new_IDs = []

        for i, bbox in enumerate(bboxs):
            if merged[i]:  # Skip already merged boxes
                continue

            # Start with the current bbox as the base for merging
            current_merged_bbox = bbox
            merged[i] = True  # Mark this box as merged
            IDs_merged = IDs[i] # Keep track of the IDs that have been merged

            # Try to merge it with all other boxes
            for j, other_bbox in enumerate(bboxs):
                if i == j or merged[j]:
                    continue

                if boxes_overlap(current_merged_bbox, other_bbox):
                    # Merge the two boxes into one
                    x_min1, x_max1, y_min1, y_max1 = current_merged_bbox
                    x_min2, x_max2, y_min2, y_max2 = other_bbox

                    current_merged_bbox = (
                        min(x_min1, x_min2),
                        max(x_max1, x_max2),
                        min(y_min1, y_min2),
                        max(y_max1, y_max2)
                    )

                    merged[j] = True  # Mark the other box as merged
                    IDs_merged.extend(IDs[j])  # Add the IDs of the other box to the merged IDs

            # Add the merged bbox to the new list
            new_bboxs.append(current_merged_bbox)
            new_IDs.append(IDs_merged)


        # If no changes occur, break the loop early
        if len(new_bboxs) == len(bboxs):
            break

        # Update the list of bounding boxes
        bboxs = new_bboxs
        IDs = new_IDs

    return IDs, bboxs

# def fast_border_touching_labels(label_img):
#     # Get unique labels from the four borders
#     border_labels = np.r_[
#         label_img[0, :],        # Top row
#         label_img[-1, :],       # Bottom row
#         label_img[:, 0],        # Left column
#         label_img[:, -1]        # Right column
#     ]
#     # Use np.unique once on the combined array
#     return np.unique(border_labels[border_labels != 0])

def single_cell_seg(model, prev_lab, curr_lab, curr_img, 
                    IDs, new_unique_ID,
                    posData, distance_filler_growth=1,
                    overlap_threshold=0.5, padding=0.4,
                    export_bbox_for_training=False,
                    fill_other_cells_with_background=True,
                    model_kwargs=None,
                    preproc_recipe=None,
                    applyPostProcessing=False,
                    standardPostProcessKwargs=None,
                    customPostProcessFeatures=None,
                    customPostProcessGroupedFeatures=None,
                    debug=False,
                    sigShowImageFunc=None
                    ):
    """
    Function to segment single cells in the current frame using the previous frame segmentation as a reference. 
    IDs is from the previous frame segmentation, and the current frame should have already been tracked so the IDs match!
    Args:
        model: eval function used to segment the cells
        prev_lab: previous frame segmentation
        curr_lab: current frame segmentation
        curr_img: current frame image
        IDs: list of IDs of the cells to segment
        new_unique_ID: ID to start labeling new cells
        posData: position data (see rest of acdc)
        distance_filler_growth: distance to grow the other IDs to fill the background
        overlap_threshold: minimum overlap percentage to consider a cell already segmented
        padding: padding around the cell to segment
        export_bbox_for_training: if True, export bounding boxes for training model
        model_kwargs: keyword arguments to pass to the segmentation model
        preproc_recipe: preprocessing recipe to apply before segmentation
        applyPostProcessing: if True, apply post-processing to the segmentation
        standardPostProcessKwargs: keyword arguments for standard post-processing
        customPostProcessFeatures: custom features for post-processing segmentation
        customPostProcessGroupedFeatures: custom grouped features for post-processing

    Returns:
        curr_lab: current frame segmentation with the segmented cells
        assigned_IDs: list of IDs assigned to the newly segmented cells
    """
    from cellacdc import regionprops

    if export_bbox_for_training:
        bboxs_for_debug = []

    if model_kwargs is None:
        model_kwargs = {}
    if standardPostProcessKwargs is None:
        standardPostProcessKwargs = {}

    try:
        prev_rp = posData.allData_li[posData.frame_i-1]['regionprops']
    except:
        prev_rp = None
    if prev_rp is None:
        prev_rp = regionprops.acdcRegionprops(prev_lab, precache_centroids=False)
    prev_lab_shape = prev_lab.shape

    bboxs = [get_box_coords(prev_rp, prev_lab_shape, ID, padding) for ID in IDs if ID in prev_rp.IDs]
    IDs = [ID for ID in IDs if ID in prev_rp.IDs]
    IDs_bboxs, bboxs = find_overlapping_bboxs(IDs, bboxs)
    
    assigned_IDs = []

    uses_diameter = inspect.signature(model.segment).parameters.get('diameter', None) is not None
    
    if debug:
        imgs_to_show = {
            i: [] for i in range(len(bboxs))
        }
    for i, (IDs, bbox) in enumerate(zip(IDs_bboxs, bboxs)):
        box_x_min, box_x_max, box_y_min, box_y_max = bbox

        box_curr_img = curr_img[box_x_min:box_x_max, box_y_min:box_y_max].copy()
        box_curr_lab = curr_lab[box_x_min:box_x_max, box_y_min:box_y_max]
        
        if debug:
            imgs_to_show[i].append(box_curr_img.copy())
            imgs_to_show[i].append(box_curr_lab.copy())

        box_curr_lab_other_IDs = box_curr_lab.copy()
        IDs = np.array(IDs)
        # box_curr_lab_other_IDs[np.isin(box_curr_lab_other_IDs, IDs)] = 0

        box_curr_lab_other_IDs_grown = skimage.segmentation.expand_labels(box_curr_lab_other_IDs, distance=distance_filler_growth)
        if debug:
            imgs_to_show[i].append(box_curr_lab_other_IDs_grown.copy())

        # Fill other IDs with random samples from the background
        if fill_other_cells_with_background:
            indices_to_fill = np.where(box_curr_lab_other_IDs_grown != 0)
            box_background = box_curr_img[box_curr_lab_other_IDs_grown==0]
            if box_background.size != 0:
                random_samples = np.random.choice(box_background, size=indices_to_fill[0].shape, replace=True)
                box_curr_img[indices_to_fill] = random_samples
        
        if debug:
            imgs_to_show[i].append(box_curr_img.copy())
 
        # Run model, give it the diameter of cell if possible
        if uses_diameter:
            diameters = []
            for ID in IDs:
                obj = get_obj_from_rps(prev_rp, ID)
                diameters.append(obj.axis_major_length)
            
            if len(diameters) == 0:
                diameter = None
            else:
                # One-pixel objects measure 0 (= estimate with a size model,
                # Cellpose 4 has none) --> None, no rescaling
                diameter = float(np.mean(diameters)) or None

            model_kwargs['diameter'] = diameter
            
        box_model_lab = segm_model_segment(
            model, box_curr_img, model_kwargs,
            preproc_recipe=preproc_recipe,
            posData=posData,
        )
        if debug:
            imgs_to_show[i].append(box_model_lab.copy())

        if export_bbox_for_training:
            bboxs_for_debug.append([IDs, bbox, box_model_lab.copy(), box_curr_lab.copy()])

        # Post-processing        
        if applyPostProcessing:
            box_model_lab = post_process_segm(
                box_model_lab, **standardPostProcessKwargs
            )
            if customPostProcessFeatures:
                box_model_lab = custom_post_process_segm(
                    posData, 
                    customPostProcessGroupedFeatures, 
                    box_model_lab, box_curr_img, posData.frame_i, 
                    posData.filename, 
                    posData.user_ch_name, 
                    customPostProcessFeatures
                )

            ### maybe add roi extension if cells are deleted...

        overlaps = find_overlap(box_model_lab, box_curr_lab)
        # Set overlapping regions to 0, so already segmented cells are not overwritten
        IDs_to_filter = [ID for ID, overlap_perc in overlaps if overlap_perc >= overlap_threshold]
        if IDs_to_filter:
            box_model_lab[np.isin(box_model_lab, IDs_to_filter)] = 0
        rp_model_lab = regionprops.acdcRegionprops(
            box_model_lab,
            precache_centroids=False
        )
        for obj in rp_model_lab:
            box_curr_lab_other_IDs[obj.slice][obj.image] = new_unique_ID
            assigned_IDs.append(new_unique_ID)
            new_unique_ID += 1
        positive_mask = box_curr_lab_other_IDs > 0
        curr_lab[box_x_min:box_x_max, box_y_min:box_y_max][positive_mask] = box_curr_lab_other_IDs[positive_mask]
        if export_bbox_for_training:
            bboxs_for_debug[-1].append(box_curr_lab_other_IDs.copy())
    if export_bbox_for_training:
        frame_i = posData.frame_i

        os.makedirs(os.path.join(posData.images_path, ".train_box_data", posData.filename), exist_ok=True)

        npz_filepath = os.path.join(posData.images_path, ".train_box_data", posData.filename)
        json_filepath = os.path.join(posData.images_path, ".train_box_data", posData.filename, 'info.json')

        try:
            with open(json_filepath, 'r') as f:
                loaded_dict = json.load(f)
        except FileNotFoundError:
            loaded_dict = {}

        try:
            bboxs_info = loaded_dict[frame_i]
        except KeyError:
            bboxs_info = []

        start_i = len(bboxs_info)
        end_i = start_i + len(bboxs_for_debug)

        for i in range(start_i, end_i):
            IDs, bbox, box_model_lab, box_prev_lab, box_final_lab = bboxs_for_debug[i - start_i]
            npz_path = os.path.join(npz_filepath, f"{frame_i}_{i}.npz")
            io.savez_compressed(npz_path, box_model_lab=box_model_lab, box_prev_lab=box_prev_lab, box_final_lab=box_final_lab)
            bboxs_info.append([IDs, bbox, npz_path])
            
        loaded_dict[frame_i] = bboxs_info

        with open(json_filepath, 'w') as f:
            json.dump(loaded_dict, f, indent=4)

    if debug:
        return curr_lab, assigned_IDs, IDs_bboxs, bboxs, imgs_to_show
    return curr_lab, assigned_IDs, IDs_bboxs, bboxs
