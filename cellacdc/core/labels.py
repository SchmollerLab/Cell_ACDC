"""Operations on label arrays (segmentation masks): replacing, relabelling
and inserting object IDs, nearest objects and points, distances between
objects (`object_distances`), contours and dashed lines, filling holes,
convex hulls, z-slice interpolation, stacking 2D masks to 3D and groups of
touching objects.
"""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import numpy as np
import cv2
from collections import defaultdict
import skimage.exposure
import skimage.measure
import skimage.morphology
import skimage.draw
import skimage.registration
import skimage.color
import skimage.filters
import skimage.segmentation
import scipy.ndimage.morphology
import pandas as pd
from tqdm import tqdm


def get_indices_dash_pattern(arr, line_length, gap):
    n = len(arr)
    sampling_rate = (line_length+gap)
    n_lines = n // sampling_rate
    tot_len = n_lines*sampling_rate
    indices_2D = np.arange(tot_len).reshape((n_lines,sampling_rate))
    indices = (indices_2D[:, :line_length]).flatten()
    return indices

def get_line(r0, c0, r1, c1, dashed=True):
    x1, x2 = sorted((c0, c1))
    Dc = (c0-c1)
    Dr = (r0-r1)
    dist = np.ceil(np.sqrt(np.square(Dr)+np.square(Dc)))
    
    if Dc == 0:
        xx = np.array([c0]*int(dist))
        y1, y2 = sorted((r0, r1))
        yy = np.linspace(y1, y2, len(xx))
    else:
        xx = np.linspace(x1, x2, int(dist))
        m = Dr/Dc
        q = (c0*r1 - c1*r0)/Dc
        yy = xx*m+q
    if dashed:
        indices = get_indices_dash_pattern(xx, 4, 3)
        xx = xx[indices]
        yy = yy[indices]
    return xx, yy

def np_replace_values(arr, old_values, new_values):
    # See method_jdehesa https://stackoverflow.com/questions/45735230/how-to-replace-a-list-of-values-in-a-numpy-array
    old_values = np.asarray(old_values)
    new_values = np.asarray(new_values)
    n_min, n_max = arr.min(), arr.max()
    replacer = np.arange(n_min, n_max + 1)
    # Mask replacements out of range
    mask = (old_values >= n_min) & (old_values <= n_max)
    replacer[old_values[mask] - n_min] = new_values[mask]
    arr = replacer[arr - n_min]
    return arr

def nearest_nonzero_2D(a, y, x, max_dist=None, return_coords=False):
    value = a[round(y), round(x)]
    if value > 0:
        if return_coords:
            return value, round(y), round(x)
        else:
            return value
    r, c = np.nonzero(a)
    dist = ((r - y)**2 + (c - x)**2)
    if dist.size == 0:
        if return_coords:
            return 0, 0, 0
        else:
            return 0
    if max_dist is not None:
        # `dist` is squared
        if dist.min() > max_dist**2:
            if return_coords:
                return 0, 0, 0
            else:
                return 0
    min_idx = dist.argmin()
    y_nearest, x_nearest = r[min_idx], c[min_idx]
    if return_coords:
        return a[y_nearest, x_nearest], y_nearest, x_nearest
    else:
        return a[y_nearest, x_nearest]

def nearest_nonzero_1D(arr, x, return_index=False):
    if arr[x] > 0:
        if return_index:
            return arr[x], x
        else:
            return arr[x]
    nonzero_idxs, = np.nonzero(arr)
    dist = (nonzero_idxs - x)**2
    min_idx = dist.argmin()
    nearest_nonzero_idx = nonzero_idxs[min_idx]
    val = arr[nearest_nonzero_idx]
    
    if return_index:
        return val, nearest_nonzero_idx
    else:
        return val

def nearest_nonzero_z_idx_from_z_centroid(obj, current_z=-1):
    zc = obj.local_centroid[0]
    z_obj_local = int(zc)
    is_obj_slice_not_empty = np.any(obj.image[z_obj_local])
    z_obj_global = z_obj_local + obj.bbox[0]
    if current_z == z_obj_global and is_obj_slice_not_empty:
        return current_z
    
    zslices_not_empty_arr = np.any(obj.image, axis=(1,2)).astype(np.uint8)
    _, nearest_nonzero_z_local = nearest_nonzero_1D(
        zslices_not_empty_arr, z_obj_local, return_index=True
    )
    nearest_nonzero_z_global = nearest_nonzero_z_local + obj.bbox[0]
    return nearest_nonzero_z_global


def nearest_points_objects(objs_arr: np.ndarray, other_obj: np.ndarray):
    """Find the nearest points between all objects in objs_arr and other_obj

    Parameters
    ----------
    objs_arr : (N, P, 2) np.ndarray of floats 
        Array with N pages (one for each object), P rows (number of points) 
        and 2 columns for y, x coordinates
    other_obj : (P1, 2) np.ndarray
        Array with P1 rows (number of points) and 2 columns for y, x coordinates

    Returns
    -------
    (N,) np.ndarray
        Array with N elements where the ith element is the minimum distance 
        between object objs_arr[i] and other_obj
    """    
    # diff[l, k, i] = objs_arr[l][k] - other_obj[i]
    diff = objs_arr[:, :, np.newaxis] - other_obj
    
    # dist[l, i, j] = math.dist(objs_arr[l][i], other_obj[j])
    dist = np.linalg.norm(diff, axis=3)
    
    # min_dist[l] = min_dist(objs_arr[l], other_obj)
    min_dist = np.nanmin(dist, axis=(1, 2))
    
    return min_dist

def nearest_point_2Dyx(points, all_others):
    """
    Given 2D array of [y, x] coordinates points and all_others return the
    [y, x] coordinates of the two points (one from points and one from all_others)
    that have the absolute minimum distance
    """
    # Compute 3D array where each ith row of each kth page is the element-wise
    # difference between kth row of points and ith row in all_others array.
    # (i.e. diff[k,i] = points[k] - all_others[i])
    diff = points[:, np.newaxis] - all_others
    # Compute 2D array of distances where
    # dist[i, j] = euclidean_dist(points[i],all_others[j])
    dist = np.linalg.norm(diff, axis=2)
    # Compute i, j indexes of the absolute minimum distance
    i, j = np.unravel_index(dist.argmin(), dist.shape)
    nearest_point = all_others[j]
    point = points[i]
    min_dist = np.min(dist)
    return min_dist, nearest_point

def object_distances(row_objs, col_objs, metric='centroid', spacing=None):
    """Distances between two groups of objects, labelled by their IDs.

    Parameters
    ----------
    row_objs, col_objs : iterable of regionprops objects
        Objects of the rows and of the columns, from the same frame or from
        two frames. Their IDs are read from `obj.label` only.
    metric : {'centroid', 'contour'}, optional
        'centroid': Euclidean distance between the centroids
        (`obj.centroid`), 2D or 3D. 'contour': minimum Euclidean distance
        between the longest external contours (`get_obj_contours`), 2D
        only. Default is 'centroid'
    spacing : sequence of floats, optional
        Pixel or voxel size, (y, x) or (z, y, x), that multiplies the
        differences of the centroids ('centroid' only). None for pixels.
        Default is None

    Returns
    -------
    pandas.DataFrame
        Distances, index = row IDs and columns = column IDs, in the order of
        the objects. Map the rows and columns of e.g.
        `scipy.optimize.linear_sum_assignment(dist.to_numpy())` back to IDs
        through `dist.index` and `dist.columns`, never through another list
        (#1416).

    Raises
    ------
    ValueError
        If an ID is repeated within one group, `metric` is unknown,
        `metric='contour'` gets 3D objects or a `spacing`.
    """
    row_objs, col_objs = list(row_objs), list(col_objs)
    row_IDs = [obj.label for obj in row_objs]
    col_IDs = [obj.label for obj in col_objs]
    for IDs in (row_IDs, col_IDs):
        if len(set(IDs)) < len(IDs):
            raise ValueError(f'Repeated object IDs: {IDs}')

    if metric not in ('centroid', 'contour'):
        raise ValueError(f'Unknown metric "{metric}"')
    if metric == 'contour' and spacing is not None:
        raise ValueError("`spacing` is not supported by metric='contour'")

    if not row_objs or not col_objs:
        dist = np.zeros((len(row_objs), len(col_objs)))
    elif metric == 'centroid':
        row_coords = np.array([obj.centroid for obj in row_objs], dtype=float)
        col_coords = np.array([obj.centroid for obj in col_objs], dtype=float)
        diff = row_coords[:, np.newaxis] - col_coords
        if spacing is not None:
            diff = diff * spacing
        dist = np.linalg.norm(diff, axis=2)
    else:
        if any(len(obj.bbox) != 4 for obj in row_objs + col_objs):
            raise ValueError("metric='contour' supports only 2D objects")
        col_contours = [get_obj_contours(obj) for obj in col_objs]
        dist = np.array([
            [nearest_point_2Dyx(row_contour, col_contour)[0]
             for col_contour in col_contours]
            for row_contour in map(get_obj_contours, row_objs)
        ])

    return pd.DataFrame(dist, index=row_IDs, columns=col_IDs)

def lab_replace_values(lab, rp, oldIDs, newIDs, in_place=True):
    if not in_place:
        lab = lab.copy()
    for obj in rp:
        try:
            idx = oldIDs.index(obj.label)
        except ValueError:
            continue

        if obj.label == newIDs[idx]:
            # Skip assigning ID to same ID
            continue

        try:
            lab[obj.slice][obj.image] = newIDs[idx]
        except OverflowError:
            # it should be uint32 already but sometimes it was not
            lab = lab.astype(np.uint32) 
            lab[obj.slice][obj.image] = newIDs[idx]
    return lab


def connect_3Dlab_zboundaries(lab):
    connected_lab = np.zeros_like(lab)
    rp = skimage.measure.regionprops(lab)
    for obj in rp:
        if len(obj.image) == 1:
            lab[obj.slice][obj.image] = obj.label
            continue
        
        # Take the center non-zero z-area as reference object
        z_areas = [np.count_nonzero(z_img) for z_img in obj.image]
        nonzero_z_areas = [z_area for z_area in z_areas if z_area > 0]
        nonzero_center_idx = int(len(nonzero_z_areas)/2)
        nonzero_center_z_area = nonzero_z_areas[nonzero_center_idx]
        center_idx = z_areas.index(nonzero_center_z_area)
        max_obj_image = obj.image[center_idx]
        num_zslices = len(obj.image)
        
        for z in range(num_zslices):
            connected_lab[obj.slice][z][max_obj_image] = obj.label
        
    return connected_lab

def stack_2Dlab_to_3D(lab, SizeZ):
    return np.tile(lab, (SizeZ, 1, 1))


def label_3d_segm(labels):
    """Label objects in 3D array that is the result of applying
    2D segmentation model on each z-slice.

    Parameters
    ----------
    labels : Numpy array
        Array of labels with shape (Z, Y, X).

    Returns
    -------
    Numpy array
        Labelled array with shape (Z, Y, X).

    """
    rp_split_lab = skimage.measure.regionprops(labels)
    merge_lab = skimage.measure.label(labels)
    rp_merge_lab = skimage.measure.regionprops(merge_lab)
    for obj in rp_split_lab:
        pass

    return labels

def get_obj_contours(
        obj=None, 
        obj_image=None, 
        obj_bbox=None, 
        all_external=False, 
        all=False, 
        only_longest_contour=True, 
        local=False,
    ):
    if obj is not None and obj_image is None and not local:
        if all_external and not all:
            obj_image = np.ascontiguousarray(obj.image, dtype=np.uint8)
            contours, _ = cv2.findContours(
                obj_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
            )
            min_y, min_x, _, _ = obj.bbox
            return [np.squeeze(cont, axis=1)+[min_x, min_y] for cont in contours]
        if all and hasattr(obj, 'contour_all'):
            return obj.contour_all
        if only_longest_contour and hasattr(obj, 'contour'):
            return obj.contour

    if all:
        retrieveMode = cv2.RETR_CCOMP
    else:
        retrieveMode = cv2.RETR_EXTERNAL
    
    if obj_image is None:
        obj_image = obj.image
    
    obj_image = obj_image.astype(np.uint8)
    
    if obj_bbox is None and not local:
        obj_bbox = obj.bbox
    
    contours, _ = cv2.findContours(
        obj_image, retrieveMode, cv2.CHAIN_APPROX_NONE
    )
    if all or all_external:
        if local:
            return [np.squeeze(cont, axis=1) for cont in contours]
        else:
            min_y, min_x, _, _ = obj_bbox
            return [np.squeeze(cont, axis=1)+[min_x, min_y] for cont in contours]
    
    if len(contours) > 1 and only_longest_contour:
        contours_len = [len(c) for c in contours]
        max_len_idx = contours_len.index(max(contours_len))
        contour = contours[max_len_idx]
    else:
        contour = contours[0]
    contour = np.squeeze(contour, axis=1)
    contour = np.vstack((contour, contour[0]))
    if not local:
        min_y, min_x, _, _ = obj_bbox
        contour += [min_x, min_y]
    return contour

def smooth_contours(lab, radius=2):
    sigma = 2*radius + 1
    smooth_lab = np.zeros_like(lab)
    for obj in skimage.measure.regionprops(lab):
        cont = get_obj_contours(obj)
        x = cont[:,0]
        y = cont[:,1]
        x = np.append(x, x[0:sigma])
        y = np.append(y, y[0:sigma])
        x = np.round(skimage.filters.gaussian(x, sigma=sigma,
                                              preserve_range=True)).astype(int)
        y = np.round(skimage.filters.gaussian(y, sigma=sigma,
                                              preserve_range=True)).astype(int)
        temp_mask = np.zeros(lab.shape, bool)
        temp_mask[y, x] = True
        temp_mask = scipy.ndimage.morphology.binary_fill_holes(temp_mask)
        smooth_lab[temp_mask] = obj.label
    return smooth_lab


def _relabel_sequential(segm_data):
    relabelled, fw, inv = skimage.segmentation.relabel_sequential(segm_data)
    newIDs = list(inv.in_values)
    oldIDs = list(inv.out_values)
    newIDs.append(-1)
    oldIDs.append(-1)
    return relabelled, oldIDs, newIDs

def _relabel_sequential_timelapse(segm_data):
    """Relabel IDs sequentially frame-by-frame

    Parameters
    ----------
    segm_data : (T, Z, Y, X) or (T, Y, X) numpy.ndarray of ints
        Timelapse segmentation data to relabel.

    Returns
    -------
    3-tuple of (numpy.ndarray, list, list)
        First element is the relabelled segmentation data. 
        Second element is the list of the old IDs.
        Third element is the list of the new IDs.
    """    
    mapper_old_to_new_IDs = {-1: -1}
    relabelled = np.zeros_like(segm_data)
    lastID = 0
    pbar = tqdm(total=len(segm_data), ncols=100, unit=' frame')
    for frame_i, lab in enumerate(segm_data):
        if frame_i == 0:
            relab, oldIDs_i, newIDs_i = _relabel_sequential(lab)
            mapper_old_to_new_IDs = dict(zip(oldIDs_i, newIDs_i))
            lastID = max(newIDs_i)
            relabelled[frame_i] = relab
            continue
        
        rp = skimage.measure.regionprops(lab)
        for obj in rp:
            newID = mapper_old_to_new_IDs.get(obj.label)
            if newID is not None:
                # ID was already mapped in prev iter --> use it
                relabelled[frame_i][obj.slice][obj.image] = newID
            else:
                newID = lastID + 1
                mapper_old_to_new_IDs[obj.label] = newID
                lastID += 1
            relabelled[frame_i][obj.slice][obj.image] = newID
        pbar.update()
    pbar.close()
    oldIDs = list(mapper_old_to_new_IDs.keys())
    newIDs = list(mapper_old_to_new_IDs.values())
    return relabelled, oldIDs, newIDs

def relabel_sequential(segm_data, is_timelapse=False):
    if is_timelapse:
        relabelled, oldIDs, newIDs = _relabel_sequential_timelapse(segm_data)
    else:
        relabelled, oldIDs, newIDs = _relabel_sequential(segm_data)
    return relabelled, oldIDs, newIDs


def _compute_obj_to_all_objs_contour_dist_pairs(
        input, all_objs_contours_arr=None, all_contours=None, pbar=None
    ):
    j, other_obj = input
    other_obj_contours = all_contours[(other_obj.label, 'None', False, False)]
    min_distances_to_other = nearest_points_objects(
        all_objs_contours_arr, other_obj_contours
    )       
    return other_obj.label, min_distances_to_other

def _compute_all_obj_to_obj_contour_dist_pairs(
        all_contours: dict, rp, prev_rp=None, restrict_search=True
    ):
    if prev_rp is not None:
        prev_IDs = set([obj.label for obj in prev_rp])
        new_IDs = set([obj.label for obj in rp if obj.label not in prev_IDs])
        current_rp = [obj for obj in rp if obj.label not in new_IDs]
        other_rp = [obj for obj in rp if obj.label not in prev_IDs]
        num_cols = len(new_IDs)
    else:
        current_rp = rp
        other_rp = rp
        num_cols = len(current_rp)
    
    max_distance = np.inf
    if restrict_search:
        max_distance = 3*np.max([obj.major_axis_length for obj in rp])
    
    calculated_pairs = {}
    num_rows = len(current_rp)
    num_objs = len(rp)
    IDs = [obj.label for obj in rp]
    dist_matrix_df = pd.DataFrame(
        index=IDs, 
        columns=IDs, 
        data=np.full((num_objs, num_objs), np.inf)
    )
    len_longest_contour = np.max(
        [len(contours) for contours in all_contours.values()]
    )
    all_objs_contours_arr = np.full((num_rows, len_longest_contour, 2), np.nan)
    current_rp_mapper = {}
    for o, obj in enumerate(current_rp):
        obj_contours = all_contours[(obj.label, 'None', False, False)]
        all_objs_contours_arr[o, :len(obj_contours)] = obj_contours
        current_rp_mapper[o] = obj
    
    pbar = tqdm(total=num_rows*num_cols, ncols=100, leave=False)
    with ThreadPoolExecutor() as executor:
        iterable = enumerate(other_rp)
        
        func = partial(
            _compute_obj_to_all_objs_contour_dist_pairs, 
            all_objs_contours_arr=all_objs_contours_arr,
            all_contours=all_contours,
            pbar=pbar,
        )
        result = executor.map(func, iterable)
        for j, min_distances_to_other in result:
            for o, min_dist in enumerate(min_distances_to_other):
                i = current_rp_mapper[o].label
                dist_matrix_df.loc[i, j] = min_dist

    return dist_matrix_df


def insert_missing_object(lab_dst, obj, all_dst_IDs, assignments_mapper):
    added_ID = assignments_mapper.get(obj.label)
    if obj.label not in all_dst_IDs:
        # First time we insert the missing ID and not existing in dst
        # --> safe to assign the same ID
        lab_dst[obj.slice][obj.image] = obj.label
        all_dst_IDs.add(obj.label)
    elif added_ID is None:
        # First time we insert the missing ID but already existing in dst
        # --> need to assign a new unique ID
        new_unique_ID = max(all_dst_IDs) + 1
        lab_dst[obj.slice][obj.image] = new_unique_ID
        assignments_mapper[obj.label] = new_unique_ID
        all_dst_IDs.add(new_unique_ID)
    else:
        # Already inserted the missing ID and already existing in dst
        # --> need to assign the same ID as before
        lab_dst[obj.slice][obj.image] = added_ID
        all_dst_IDs.add(added_ID)
    
    return lab_dst, assignments_mapper, all_dst_IDs

def insert_missing_objects(
        segm_dst, segm_src, is_timelapse=True, display_pbar=True
    ):
    if not is_timelapse:
        segm_dst = segm_dst[np.newaxis]
        segm_src = segm_src[np.newaxis]
    
    all_dst_IDs = set()
    for lab_dst in segm_dst:
        rp = skimage.measure.regionprops(lab_dst)
        all_dst_IDs.update([obj.label for obj in rp])
    
    if display_pbar:
        pbar = tqdm(total=len(segm_src), ncols=100, leave=False)
    
    assignments_mapper = {}
    for frame_i, (lab_src, lab_dst) in enumerate(zip(segm_src, segm_dst)):
        rp = skimage.measure.regionprops(lab_src)
        rp_dst = skimage.measure.regionprops(lab_dst)
        rp_dst_mapper = {obj.label: obj for obj in rp_dst}
        for obj in rp:
            obj_dst_values = lab_dst[obj.slice][obj.image]
            obj_dst_ID = obj_dst_values[0]
            is_missing = obj_dst_ID == 0
            if is_missing:
                out = insert_missing_object(
                    lab_dst, obj, all_dst_IDs, assignments_mapper
                )
                lab_dst, assignments_mapper, all_dst_IDs = out
                segm_dst[frame_i] = lab_dst
                continue
            
            # Check if merged --> the masks do not coincide
            obj_dst = rp_dst_mapper[obj_dst_ID]
            is_merged = not (
                len(obj_dst.coords) == len(obj.coords)
                and np.all(obj_dst.coords == obj.coords)
            )
            
            if not is_merged:
                continue
            
            lab_dst, assignments_mapper, all_dst_IDs = insert_missing_object(
                lab_dst, obj, all_dst_IDs, assignments_mapper
            )
            segm_dst[frame_i] = lab_dst
            
        if display_pbar:
            pbar.update()
    
    if display_pbar:
        pbar.close()
        
    return segm_dst


def connected_components_in_undirected_graph(undirected_graph:dict):
    # Build undirected graph
    graph = defaultdict(set)
    for key, val in undirected_graph.items():
        for other in val:
            graph[key].add(other)
            graph[other].add(key)  # Make it bidirectional
    
    visited = set()
    groups = []

    def dfs(node, group):
        visited.add(node)
        group.append(node)
        for neighbor in graph[node]:
            if neighbor not in visited:
                dfs(neighbor, group) # recursive call to visit neighbors

    for key in graph:
        if key not in visited:
            group = []
            dfs(key, group)
            groups.append(group)
    
    return groups


def fill_holes_in_segmentation(labels):
    filled = np.zeros_like(labels)
    for obj in skimage.measure.regionprops(labels):
        label_id = obj.label
        mask_filled = scipy.ndimage.binary_fill_holes(obj.image)
        
        region = filled[obj.slice]
        # Only fill where mask_filled is True and region is still background
        fill_mask = mask_filled & (region == 0)
        region[fill_mask] = label_id
        filled[obj.slice] = region

    return filled


def linear_fit_3d(xx, yy, zz):
    points = np.column_stack((xx, yy, zz))
    centroid = points.mean(axis=0)

    _, _, vh = np.linalg.svd(points - centroid)
    d = vh[0]

    return centroid, d

def binary_fill_holes(mask, slice_by_slice=True):
    if not slice_by_slice:
        mask = scipy.ndimage.binary_fill_holes(mask)
        return mask
    
    if mask.ndim == 2:
        mask = scipy.ndimage.binary_fill_holes(mask)
        return mask
    
    for z, mask_z in enumerate(mask):
        if not np.any(mask_z):
            continue
        
        mask[z] = scipy.ndimage.binary_fill_holes(mask_z)
    
    return mask

def convex_hull_mask(mask: np.ndarray, slice_by_slice=True):
    if not slice_by_slice:
        mask = skimage.morphology.convex_hull_image(mask)
        return mask
    
    if mask.ndim == 2:
        mask = skimage.morphology.convex_hull_image(mask)
        return mask
    
    mask_rp = skimage.measure.regionprops(mask.astype(np.uint8))
    if len(mask_rp) == 0:
        return mask
    
    mask_obj = mask_rp[0]
    for z, mask_obj_img_z in enumerate(mask_obj.image):
        if not np.any(mask_obj_img_z):
            continue
        
        mask_obj_hull_z = skimage.morphology.convex_hull_image(mask_obj_img_z)
        mask[mask_obj.slice][z] = mask_obj_hull_z
    
    return mask

def smooth_mask_plane(mask_plane):
    """Smooth a 2D mask plane with a weighted 3x3 neighborhood.

    The center pixel has weight 1.0, edge neighbors have weight 0.5,
    and corner neighbors have weight 1 / (1 + sqrt(2)). Values outside
    the plane are treated as zero.

    Args:
        mask_plane: A 2D array representing one mask plane.

    Returns:
        A float32 array containing the smoothed plane.
    """
    axial_weight = 0.5
    diagonal_weight = 1.0 / (1.0 + np.sqrt(2.0))
    center_weight = 1.0

    padded = np.pad(
        np.asarray(mask_plane, dtype=np.float32),
        pad_width=1,
        mode="constant",
    )

    smoothed = (
        diagonal_weight * padded[:-2, :-2]
        + axial_weight * padded[:-2, 1:-1]
        + diagonal_weight * padded[:-2, 2:]
        + axial_weight * padded[1:-1, :-2]
        + center_weight * padded[1:-1, 1:-1]
        + axial_weight * padded[1:-1, 2:]
        + diagonal_weight * padded[2:, :-2]
        + axial_weight * padded[2:, 1:-1]
        + diagonal_weight * padded[2:, 2:]
    )

    weight_sum = center_weight + 4 * axial_weight + 4 * diagonal_weight
    return smoothed / weight_sum

def interpolate_unlabelled_z_slices(mask_volume, labelled_z_slices):
    """Fill unlabeled z-slices between sparsely labeled mask planes.

    Each missing plane is estimated from its nearest labeled planes below
    and above. Those planes are spatially smoothed, weighted by the missing
    plane's relative z-position, combined, and thresholded at 0.33.

    The input volume is modified in place. Only gaps between the first and
    last labeled slices are filled; slices outside that range are unchanged.

    Parameters
    ----------
    mask_volume : (Z, Y, X) numpy.ndarray of booleans
        A 3D boolean array with shape (z, y, x).
    labelled_z_slices : (N,) numpy.ndarray of ints
        A 1D array of labeled slice indices into ``mask_volume``.

    Returns
    -------
    mask_volume : (Z, Y, X) numpy.ndarray of booleans
        Modified mask volume.
    filled_z_slices : (M,) numpy.ndarray of ints
        1D array of z-indices that were filled.

    Raises
    ------
    ValueError: 
        If the volume is not 3D, or if the labeled slice indices 
        are empty, duplicated, or out of bounds.
    """
    if mask_volume.ndim != 3:
        raise ValueError("mask_volume must have shape (z, y, x)")

    labelled_z_slices = np.asarray(labelled_z_slices, dtype=np.intp)

    if labelled_z_slices.ndim != 1 or labelled_z_slices.size == 0:
        raise ValueError("labelled_z_slices must be a non-empty 1D array")

    if np.any(labelled_z_slices < 0) or np.any(
        labelled_z_slices >= mask_volume.shape[0]
    ):
        raise ValueError("labelled z-slice indices are out of bounds")

    labelled_z_slices = np.unique(labelled_z_slices)

    first_labelled_z = labelled_z_slices[0]
    last_labelled_z = labelled_z_slices[-1]
    filled_z_slices = np.arange(
        first_labelled_z + 1,
        last_labelled_z,
        dtype=np.intp,
    )
    filled_z_slices = filled_z_slices[
        ~np.isin(filled_z_slices, labelled_z_slices)
    ]

    for z_index in filled_z_slices:
        upper_position = np.searchsorted(labelled_z_slices, z_index)
        lower_z = labelled_z_slices[upper_position - 1]
        upper_z = labelled_z_slices[upper_position]

        fraction = (z_index - lower_z) / (upper_z - lower_z)
        lower_plane = smooth_mask_plane(mask_volume[lower_z])
        upper_plane = smooth_mask_plane(mask_volume[upper_z])

        interpolated_plane = (
            lower_plane * (1.0 - fraction)
            + upper_plane * fraction
        )
        mask_volume[z_index] = interpolated_plane > 0.33

    return mask_volume, filled_z_slices
