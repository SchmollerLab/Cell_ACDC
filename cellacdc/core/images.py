"""Whole-image operations: aligning frames and reverting the alignment,
applying a function to every image of a stack in threads or processes,
normalizing model input images (_initialize_single_image, from _core.py:
keep this module free of torch, process pools pickle it by its qualified
name), z-projections (`z_project`) and optics helpers (Airy radius, resolution-limited volume,
Brownian motion).
"""
import numpy as np
from typing import List, Callable
import time
from concurrent.futures import (
    ThreadPoolExecutor, ProcessPoolExecutor, as_completed
)
import skimage.exposure
import skimage.measure
import skimage.morphology
import skimage.draw
import skimage.registration
import skimage.color
import skimage.filters
import skimage.segmentation
from math import sqrt
from scipy.stats import norm
from tqdm import tqdm
from cellacdc.myutils import image_utils
from cellacdc import printl


def _initialize_single_image(image, is_rgb=False, isZstack=False, img_shape=None, # in use, pylint cant detect it
                             timelapse=False, img_ndim=None, frame_index_out=None, # assumes that the order of dimesions is t, z, c, h, w
                             add_rgb=True, ): # for some reason doesnt move axis....
    # See cellpose.gui.io._initialize_images
    if img_shape is None:
        img_shape = image.shape
    if img_ndim is None:
        img_ndim = len(img_shape)


    if is_rgb: # enforce 3 channels if RGB, assuming rgb is last axis
        # move channel axis to the end if it is not already
        # image = np.moveaxis(image, input_channel_axis, -1)
        # img_shape = list(image)
        # del img_shape[input_channel_axis]  # remove channel axis from shape
        # img_shape.append(3)  # add 3 channels at the end
        if img_shape[-1] == 3:
            pass
        elif img_shape[-1] < 3:
            shape_to_concat = (img_shape[0], img_shape[1], 3-img_shape[-1])
            to_concat = np.zeros(shape_to_concat,dtype=type(image[0,0,0]))
            image = np.concatenate((image, to_concat), axis=-1)
        elif img_shape[-1]<5 and img_shape[-1]>2:
            image = image[:,:,:3]
    
    image = image.astype(np.float32)

    if is_rgb:
        # Compute min and max per channel (last axis)
        img_min = image.min(axis=tuple(range(image.ndim-1)), keepdims=True)
        img_max = image.max(axis=tuple(range(image.ndim-1)), keepdims=True)
    else:
        # Compute min and max over all channels
        img_min = image.min()
        img_max = image.max()

    image -= img_min
    scale = img_max - img_min
    # Avoid division by zero
    image /= np.where(scale > 1e-3, scale, 1)
    image *= 255

    # format output, rearranging dimensions if necessary, only adding RGB channels if needed
    if not is_rgb and add_rgb:
        shape_to_concat = img_shape + (2,)  # add 2 channels
        to_concat = np.zeros(shape_to_concat, dtype=type(image[0, 0, 0]))
        image = image[..., np.newaxis]  # add a new axis for channels
        image = np.concatenate([image, to_concat], axis=-1)
    
    if is_rgb or add_rgb:
        axis_for_channels = -3
        image = np.moveaxis(image, -1, axis_for_channels)

        # t x z x W x H x c -> t x z x c x W x H
        # t x W x H x c -> t x c x W x H
        # z x W x H x c -> z x c x W x H
        # W x H x c -> c x W x H
    image = image.astype(np.float32)
    return frame_index_out, image


Z_PROJECTIONS = (
    'single z-slice', 'max z-projection', 'mean z-projection', 'median z-proj.'
)


def z_project(zstack, how, z=None):
    """The 2D image of the z-stack `zstack` (z on axis 0): the z-slice `z`
    (0-based) if `how` is 'single z-slice', else its 'max z-projection',
    'mean z-projection' or 'median z-proj.' (`Z_PROJECTIONS`, the
    `which_z_proj` values of segmInfo.csv and the GUI's z-projection
    names). Mean and median give floats."""
    if how == 'single z-slice':
        return zstack[z]
    if how == 'max z-projection':
        return zstack.max(axis=0)
    if how == 'mean z-projection':
        return zstack.mean(axis=0)
    if how == 'median z-proj.':
        return np.median(zstack, axis=0)
    raise ValueError(f'Unknown z-projection "{how}" (one of {Z_PROJECTIONS}).')


def _calc_airy_radius(wavelen, NA):
    airy_radius_nm = (1.22 * wavelen)/(2*NA)
    airy_radius_um = airy_radius_nm*1E-3 #convert nm to µm
    return airy_radius_nm, airy_radius_um

def calc_resolution_limited_vol(
        wavelen, NA, yx_resolution_multi, zyx_vox_dim, z_resolution_limit
    ):
    airy_radius_nm, airy_radius_um = _calc_airy_radius(wavelen, NA)
    yx_resolution = airy_radius_um*yx_resolution_multi
    zyx_resolution = np.asarray(
        [z_resolution_limit, yx_resolution, yx_resolution]
    )
    zyx_resolution_pxl = zyx_resolution/np.asarray(zyx_vox_dim)
    return zyx_resolution, zyx_resolution_pxl, airy_radius_nm

def align_frames_3D(data, slices=None, user_shifts=None, sigPyqt=None):
    registered_shifts = np.zeros((len(data),2), int)
    data_aligned = np.copy(data)
    for frame_i, frame_V in enumerate(data):
        if frame_i == 0:
            # skip first frame
            continue   
        if user_shifts is None:
            slice = slices[frame_i]
            curr_frame_img = frame_V[slice]
            prev_frame_img = data_aligned[frame_i-1, slice] 
            shifts = skimage.registration.phase_cross_correlation(
                prev_frame_img, curr_frame_img
                )[0]
        else:
            shifts = user_shifts[frame_i]
        
        shifts = shifts.astype(int)
        aligned_frame_V = np.copy(frame_V)
        aligned_frame_V = np.roll(aligned_frame_V, tuple(shifts), axis=(1,2))
        # Pad rolled sides with 0s
        y, x = shifts
        if y>0:
            aligned_frame_V[:, :y] = 0
        elif y<0:
            aligned_frame_V[:, y:] = 0
        if x>0:
            aligned_frame_V[:, :, :x] = 0
        elif x<0:
            aligned_frame_V[:, :, x:] = 0
        data_aligned[frame_i] = aligned_frame_V
        registered_shifts[frame_i] = shifts
        if sigPyqt is not None:
            sigPyqt.emit(1)
        # fig, ax = plt.subplots(1, 2)
        # ax[0].imshow(z_proj_max(frame_V))
        # ax[1].imshow(z_proj_max(aligned_frame_V))
        # plt.show()
    return data_aligned, registered_shifts

def revert_alignment(saved_shifts, img_data, sigPyqt=None):
    shifts = -saved_shifts
    reverted_data = np.zeros_like(img_data)
    for frame_i, shift in enumerate(saved_shifts):
        if frame_i >= len(img_data):
            break
        img = img_data[frame_i]
        axis = tuple(range(img.ndim))[-2:]
        reverted_img = np.roll(img, tuple(shift), axis=axis)
        reverted_data[frame_i] = reverted_img
        if sigPyqt is not None:
            sigPyqt.emit(1)
    return reverted_data

def align_frames_2D(
        data, slices=None, register=True, user_shifts=None, pbar=False,
        sigPyqt=None
    ):
    registered_shifts = np.zeros((len(data),2), int)
    data_aligned = np.copy(data)
    for frame_i, frame_V in enumerate(tqdm(data, ncols=100)):
        if frame_i == 0:
            # skip first frame
            continue 
        
        curr_frame_img = frame_V
        prev_frame_img = data_aligned[frame_i-1] #previously aligned frame, slice
        if user_shifts is None:
            shifts = skimage.registration.phase_cross_correlation(
                prev_frame_img, curr_frame_img
                )[0]
        else:
            shifts = user_shifts[frame_i]
        shifts = shifts.astype(int)
        aligned_frame_V = np.copy(frame_V)
        aligned_frame_V = np.roll(aligned_frame_V, tuple(shifts), axis=(0,1))
        y, x = shifts
        if y>0:
            aligned_frame_V[:y] = 0
        elif y<0:
            aligned_frame_V[y:] = 0
        if x>0:
            aligned_frame_V[:, :x] = 0
        elif x<0:
            aligned_frame_V[:, x:] = 0
        data_aligned[frame_i] = aligned_frame_V
        registered_shifts[frame_i] = shifts
        if sigPyqt is not None:
            sigPyqt.emit(1)
        # fig, ax = plt.subplots(1, 2)
        # ax[0].imshow(z_proj_max(frame_V))
        # ax[1].imshow(z_proj_max(aligned_frame_V))
        # plt.show()
    return data_aligned, registered_shifts


def brownian(x0, n, dt, delta, out=None):
    """
    Generate an instance of Brownian motion (i.e. the Wiener process):

        X(t) = X(0) + N(0, delta**2 * t; 0, t)

    where N(a,b; t0, t1) is a normally distributed random variable with mean a and
    variance b.  The parameters t0 and t1 make explicit the statistical
    independence of N on different time intervals; that is, if [t0, t1) and
    [t2, t3) are disjoint intervals, then N(a, b; t0, t1) and N(a, b; t2, t3)
    are independent.
    
    Written as an iteration scheme,

        X(t + dt) = X(t) + N(0, delta**2 * dt; t, t+dt)


    If `x0` is an array (or array-like), each value in `x0` is treated as
    an initial condition, and the value returned is a numpy array with one
    more dimension than `x0`.

    Arguments
    ---------
    x0 : float or numpy array (or something that can be converted to a numpy array
         using numpy.asarray(x0)).
        The initial condition(s) (i.e. position(s)) of the Brownian motion.
    n : int
        The number of steps to take.
    dt : float
        The time step.
    delta : float
        delta determines the "speed" of the Brownian motion.  The random variable
        of the position at time t, X(t), has a normal distribution whose mean is
        the position at time t=0 and whose variance is delta**2*t.
    out : numpy array or None
        If `out` is not None, it specifies the array in which to put the
        result.  If `out` is None, a new numpy array is created and returned.

    Returns
    -------
    A numpy array of floats with shape `x0.shape + (n,)`.
    
    Note that the initial value `x0` is not included in the returned array.
    """

    x0 = np.asarray(x0)

    # For each element of x0, generate a sample of n numbers from a
    # normal distribution.
    r = norm.rvs(size=x0.shape + (n,), scale=delta*sqrt(dt))

    # If `out` was not given, create an output array.
    if out is None:
        out = np.empty(r.shape)

    # This computes the Brownian motion by forming the cumulative sum of
    # the random samples. 
    np.cumsum(r, axis=-1, out=out)

    # Add the initial condition.
    out += np.expand_dims(x0, axis=-1)

    return out


def apply_func_to_imgs(image:np.ndarray, 
                       func: Callable, 
                       *args,
                       workers: int = 10,
                       iter_axis:List[int]|int= None, 
                       target_shape:List[int] = None,
                       target_type: type = None,
                       target_axis_iter: List[int]|int = None,
                       parallel: bool = True,
                       benchmark: bool = False,
                       processpool: bool = False,
                       **kwargs):        
    """Apply a function to each image. This is done along the iter_axis (can also be a single int).
    Then the processed image is put in the target_axis_iter (can also be a single int).
    (If target_axis_iter, target_shape or target_type are None, 
    they are taken from the input image).
    Example of iter_axis: [0, 1] and target_axis_iter: [1, 0] means that the function is applied to each
    [0, 1, ...] slice of the input and the processed image is put in the [1, 0, ...] slice of the output image.

    THe function should follow the signature:
    frame_index_out, image_out = func(image, *args, frame_index_out=None, **kwargs)

    Parameters
    ----------
    image : np.ndarray
        Image to be processed
        
    func : Callable
        Function to be applied to each image. First argument
        should be the image itself, one kwarg should be `frame_index_out`,
        should `return processed_image, frame_index_out`. `frame_index_out` just needs to 
        be passed along, no need to slice the image in `func`.
    *args : tuple
        Additional arguments to be passed to the function
    workers : int, optional
        Number of workers to use, by default 10
    iter_axis : List[int]|int, optional
        Axis along which to iterate, by default None
        If None, the function is applied to the entire image.
    target_shape : List[int], optional
        Shape of the output image, by default None
        If None, the shape of the input image is used.
    target_type : type, optional
        Type of the output image, by default None
        If None, the type of the input image is used.
    target_axis_iter : List[int]|int, optional
        Axis along to which to put the processed image
        Must be same length as `iter_axis`, by default None
        If None, the processed image is put in the same axis as the input image.
    parallel : bool, optional
        Whether to use parallel processing, by default True
        If False, the function is applied to each image sequentially.
    benchmark : bool, optional
        Whether to benchmark the function, by default False
        If True, prints the execution time of the function.
    processpool : bool, optional
        Whether to use process pool, by default False
        If True, uses process pool instead of thread pool.
    **kwargs : dict
        Additional keyword arguments to be passed to the function

    Returns
    -------
    np.ndarray
        Processed image
    """
    if benchmark:
        t0 = time.perf_counter()
    image_shape = image.shape
    if iter_axis is None:
        out = func(image, *args, **kwargs, frame_index_out=None)[1]
        if benchmark:
            t1 = time.perf_counter()
            printl(f"Processing time: {(t1 - t0)*1000:.2f} ms, no parallel since iter_axis is None")
        return out 
    
    if isinstance(iter_axis, int):
        iter_axis = [iter_axis]
    
    if isinstance(target_axis_iter, int):
        iter_axis = [target_axis_iter]
    
    if target_axis_iter is None:
        target_axis_iter = iter_axis
    
    if target_shape is None:
        target_shape = image_shape
    
    if target_type is None:
        target_type = type(image.flat[0])
    

    image_out = np.empty(
        target_shape, dtype=target_type
    )

    input_output_mapper = image_utils.get_input_output_mapper(
        image_shape, iter_axis, target_shape, target_axis_iter
    )

    if parallel:
        if processpool:
            executor_func = ProcessPoolExecutor
        else:
            executor_func = ThreadPoolExecutor
        with executor_func() as executor:
            futures = {
                executor.submit(func, image[i_in], *args, frame_index_out=i_out, **kwargs)
                for i_in, i_out in input_output_mapper
            }

            for future in tqdm(
                    as_completed(futures), 
                    total=len(futures), 
                    desc="Processing frames"
                ):
                i, processed = future.result()
                image_out[i] = processed
    else:
        for i_in, i_out in tqdm(input_output_mapper, desc="Processing frames"):
            processed = func(image[i_in], *args, frame_index_out=i_out, **kwargs)[1]
            image_out[i_out] = processed
    
    if benchmark:
        t1 = time.perf_counter()
        printl(f"Processing time: {(t1 - t0)*1000:.2f} ms")

    return image_out
