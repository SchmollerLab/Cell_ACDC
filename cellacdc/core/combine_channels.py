"""Combining channels: weighted sums and sympy equations of the channel
images of Positions, per frame and in threads.
"""
from typing import List, Dict, Any, Tuple, Callable, Union
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import numpy as np
import skimage.exposure
import skimage.measure
import skimage.morphology
import skimage.draw
import skimage.registration
import skimage.color
import skimage.filters
import skimage.segmentation
import pathlib
import sympy as sp
from copy import deepcopy
from tqdm import tqdm
from cellacdc import load
from cellacdc.myutils import filesystem, image_utils
from cellacdc import printl
from cellacdc import io


def combine_channels_multithread(
        inputs_info: Dict[str, Dict[str, Any]],
        formula: str,
        images_paths: List[str],
        keep_input_data_type: bool,
        save_filepaths: List[str]=None,
        n_threads: int=None,
        signals=None,
        logger_func: Callable=None,
        output_as_segm: bool = False,
    ):
    with ThreadPoolExecutor(max_workers=n_threads) as executor:
        if signals:
            signals.initProgressBar.emit(len(images_paths))
        else:
            pbar = tqdm(
                total=len(images_paths), ncols=100, desc='Combining channels'
            )
        
        inputs_info_copies = [deepcopy(inputs_info) for _ in images_paths]
        
        func = partial(
            combine_channels_executor_map,
            keep_input_data_type=keep_input_data_type,
            return_img=False,
            logger_func=logger_func,
            output_as_segm=output_as_segm,
            formula=formula,
        )
        iterable = zip(images_paths, save_filepaths, inputs_info_copies)        
        result = executor.map(func, iterable)
        for res in result:
            if signals:
                signals.progressBar.emit(1)
            else:
                pbar.update()

def combine_channels_multithread_return_imgs(
        steps: Dict[str, Dict[str, Any]],
        data: list['load.loadData'],
        keep_input_data_type: bool,
        keys: List[Tuple[Union[int, None], Union[int, None], Union[int, None]]],
        n_threads: int=None,
        signals=None,
        logger_func: Callable=None,
        output_as_segm: bool = False,
        formula: str = None,
    ):
    # NOTE: `steps` is the same as `inputs_info` in 
    # `combine_channels_multithread`. It's called steps only because it would 
    # be harder to rename. `inputs_info` would be a better name
    total = len(keys)
    
    output_imgs = [None] * total
    keys_out = [0] * total
    res_i = 0
    txts = set()

    with ThreadPoolExecutor(max_workers=n_threads) as executor:
        if signals:
            signals.initProgressBar.emit(total)
        else:
            pbar = tqdm(total=len(total), ncols=100, desc='Combining channels')
        func = partial(
            combine_channels_executor_map_return_img,
            data=data,
            keep_input_data_type=keep_input_data_type,
            return_img=True,
            logger_func=logger_func,
            output_as_segm=output_as_segm,
            formula=formula,
            steps=steps,
        )
        iterable = keys
        result = executor.map(func, iterable)
        for res in result:
            output_img, key, txt = res
            output_imgs[res_i] = output_img
            keys_out[res_i] = key
            res_i += 1
            txts.add(txt)

            if signals:
                signals.progressBar.emit(1)
            else:
                pbar.update()

    if not logger_func:
        for txt in txts:
            print(txt)
    else:
        for txt in txts:
            try:
                logger_func(txt)
            except Exception as err:
                print(txt)

    return output_imgs, keys_out

def combine_channels_executor_map(args, **kwargs):
    images_path, save_filepath, inputs_info = args
    kwargs['save_filepath'] = save_filepath
    kwargs['images_path'] = images_path
    kwargs['inputs_info'] = inputs_info
    return combine_channels_func(**kwargs)

def combine_channels_executor_map_return_img(args, **kwargs):
    key = args
    kwargs['key'] = key
    return combine_channels_func(**kwargs)

def _combine_channels_multiplier_apply(binarize, input_img):
    if binarize == 'binarize':
        input_img = (input_img > 0)
    elif binarize == 'inverse binarize':
        input_img = ~(input_img > 0)
    return input_img

def _get_img_from_data_key(data, key, num_dim, seg=False):
    n_dim_data = data.ndim - 1 # - 1 dim for x y
    n_dim_key = len(key)
    if seg and n_dim_key == n_dim_data + 1:
        # here a 2D segmentation is used for 3D image
        return data[key[1]]
    if num_dim == 3: # t x y
        return data[key[1]]
    elif num_dim == 4: # t z x y
        return data[key[1]][key[2]]
    elif num_dim == 2: # z x y, but t is always there
        return data[0]
    else:
        raise ValueError(
            f'Invalid number of dimensions in img_data. {num_dim}'
        )

def _log_printl_fallback(txt, logger_func):
    if logger_func is not None:
        try:
            logger_func(txt)
        except:
            printl(txt)
            pass
    else:
        printl(txt)

def _add_missing_dims(segm, target_shape, use_broadcast=False):
    """
    Expand segmentation by replicating existing data along missing dims.

    Parameters
    ----------
    segm : np.ndarray
    target_shape : tuple
        Desired output shape (e.g. (Z, Y, X) or (T, Z, Y, X))
    use_broadcast : bool
        If True, uses zero-copy broadcast (read-only view)

    Returns
    -------
    segm_expanded : np.ndarray
    text : str
    """
    text = ''

    if segm.shape == target_shape:
        return segm, text

    # 2D -> 3D (Y,X -> Z,Y,X)
    if segm.ndim == 2 and len(target_shape) == 3:
        text = (
            'The segmentation mask is 2D but the image data is 3D. '
            'Replicating mask across Z.'
        )
        y, x = segm.shape
        z = target_shape[0]

        segm = segm[np.newaxis, ...]  # (1, Y, X)

        if use_broadcast:
            segm_expanded = np.broadcast_to(segm, (z, y, x))
        else:
            segm_expanded = np.repeat(segm, z, axis=0)

        return segm_expanded, text

    # 3D -> 4D (T,Y,X -> T,Z,Y,X)
    if segm.ndim == 3 and len(target_shape) == 4:
        text = (
            'The segmentation mask is 2Dt but the image data is 3Dt. '
            'Replicating mask across Z.'
        )
        t, y, x = segm.shape
        z = target_shape[1]

        segm = segm[:, np.newaxis, ...]  # (T,1,Y,X)

        if use_broadcast:
            segm_expanded = np.broadcast_to(segm, (t, z, y, x))
        else:
            segm_expanded = np.repeat(segm, z, axis=1)

        return segm_expanded, text

    raise ValueError(
        f'Invalid shape. segm: {segm.shape}, target: {target_shape}'
    )

def _verify_shape_ndim(img_data, target_dims, target_shape, is_segm=False):
    def _shape_mismatch_error(indices, img_data, target_shape):
        mismatches = [
            f'  axis {i}: got {img_data.shape[idx]}, expected {target_shape[i]}'
            for idx, i in indices
            if img_data.shape[idx] != target_shape[i]
        ]
        if mismatches:
            raise ValueError(
                f'Shape mismatch:\n' + '\n'.join(mismatches) + '\n'
                f'img shape={img_data.shape}, target shape={target_shape}'
            )

    if img_data.ndim == target_dims:
        # Check all axes directly
        _shape_mismatch_error([(i, i) for i in range(target_dims)], img_data, target_shape)

    elif is_segm and img_data.ndim + 1 == target_dims:
        if target_dims == 3:
            # 2D segm on 3D image: check Y, X (axes 1, 2)
            _shape_mismatch_error([(1, 1), (2, 2)], img_data, target_shape)
        elif target_dims == 4:
            # 2D+t segm (T, Y, X) on 3D+t image (T, Z, Y, X): check T, Y, X
            _shape_mismatch_error([(0, 0), (1, 2), (2, 3)], img_data, target_shape)
        else:
            raise ValueError(
                f'Invalid segmentation mask dimensions: '
                f'got {img_data.ndim}D mask for {target_dims}D target.'
            )
    else:
        raise ValueError(
            f'Invalid image dimensions: '
            f'got {img_data.ndim}D data, expected {target_dims}D.'
        )

def _update_target_shape_target_dims(target_dims, target_shape, img_data):
    if target_dims < img_data.ndim:
        target_dims_old = target_dims
        target_dims = img_data.ndim

    img_shape = list(img_data.shape)
    if img_data.ndim == 2:
        img_shape = [0, 0] + img_shape
    elif img_data.ndim == 3:
        img_shape = img_shape[:1] + [0] + img_shape[1:]
    
    try:
        for i in range(len(target_shape)):
            if target_shape[i] < img_shape[i]:
                target_shape[i] = img_shape[i]
    except Exception as err:
        printl(target_shape, img_shape)
        raise err

    return target_dims, target_shape


def combine_channels_func(
        inputs_info: Dict[str, Dict[str, Any]],
        keep_input_data_type: bool,
        save_filepath: str=None,
        return_img: bool=False,
        logger_func: Callable=None,
        images_path: str = None,
        key: str = None,
        data = None,
        output_as_segm: bool = False,
        formula: str = None,
    ):# -> tuple[Any | ndarray, str, str | Any] | None:
    if not save_filepath and not return_img:
        raise ValueError('Either save_filepath must be provided or return_img must be true')
    
    provided = sum(x is not None for x in (data, key))
    provided += return_img
    if provided not in (0, 3):
        raise ValueError('return_img, data, and key must all be provided together or not at all')
    
    fluo_ch_data_list = dict()
    segm_ch_data_list = dict()
    
    channel_names = [step['channel'] for step in inputs_info.values()]
    channel_keys = inputs_info.keys()
    segm_channels, fluo_channel_names, current_segm = (
        filesystem.separate_fluo_segment_channels(channel_names)
    )
    original_dtype = None
    
    target_dims = 0
    target_shape = [0, 0, 0, 0]

    if data is None:
        for channel in fluo_channel_names:
            ch_filepath = load.get_filepath_from_endname(
                images_path, channel
            )
            ch_image_data = load.load_image_file(ch_filepath)
            if original_dtype is None:
                original_dtype = ch_image_data.dtype
            
            ch_image_data = image_utils.img_to_float(ch_image_data)
            target_dims, target_shape = _update_target_shape_target_dims(
                 target_dims, target_shape, ch_image_data
            )
            fluo_ch_data_list[channel] = ch_image_data
            
        for segm_channel in segm_channels:
            ch_filepath = load.get_filepath_from_endname(
                images_path, segm_channel
            )
            ch_image_data = load.load_image_file(ch_filepath)
            if original_dtype is None:
                original_dtype = ch_image_data.dtype

            ch_image_data = ch_image_data.astype(np.uint32)
            target_dims, target_shape = _update_target_shape_target_dims(
                 target_dims, target_shape, ch_image_data
            )
            segm_ch_data_list[segm_channel] = ch_image_data
    else:
        posData = data[key[0]]
        n_dim = 4
        if posData.SizeZ == 1:
            n_dim -= 1
        # if posData.SizeT == 1: # actually t is always there, we only need to subtract for curr. segm
        #     n_dim -= 1
        is_2D_segm_on_3D = posData.SizeZ != 1 and posData.allData_li[0]['labels'].ndim == 2
        fluo_data_dict = posData.fluo_data_dict
        segm_data_dict = posData.ol_labels_data
        imgs_path = posData.images_path

        for channel in fluo_channel_names:
            channel_path = load.get_filename_from_channel(
                imgs_path, channel, basename=posData.basename
            )
            channel_full_name = pathlib.Path(channel_path).stem
            # remove the file extension
            
            channel_img_data = _get_img_from_data_key(
                fluo_data_dict[channel_full_name], key, n_dim)
            if original_dtype is None:
                original_dtype = channel_img_data.dtype
            channel_img_data_float = image_utils.img_to_float(channel_img_data)
            target_dims, target_shape = _update_target_shape_target_dims(
                target_dims, target_shape, channel_img_data_float
            )
            fluo_ch_data_list[channel] = channel_img_data_float
        for channel in segm_channels:
            channel_img_data = _get_img_from_data_key(segm_data_dict[channel], key, n_dim, seg=True)
            if original_dtype is None:
                original_dtype = channel_img_data.dtype
            channel_img_data_int = channel_img_data.astype(np.uint32)
            target_dims, target_shape = _update_target_shape_target_dims(
                target_dims, target_shape, channel_img_data_int
            )
            segm_ch_data_list[channel] = channel_img_data_int
        if current_segm: # here we dont need to get/appply target dim, as we already ignore z slice key if segm is 2D and image 3D (time is always treated differently!)
            if posData.SizeT == 1: # actually t is always there, we only need to subtract for curr. segm
                n_dim -= 1
            if posData.frame_i != key[1]:
                if n_dim == 4 and not is_2D_segm_on_3D:
                    channel_img_data = posData.allData_li[key[1]]['labels'][key[2]]
                elif n_dim == 4 and is_2D_segm_on_3D:
                    channel_img_data = posData.allData_li[key[1]]['labels']
                elif n_dim == 3 and posData.SizeZ == 1:
                    channel_img_data = posData.allData_li[key[1]]['labels']
                elif n_dim == 3 and posData.SizeT == 1 and not is_2D_segm_on_3D:
                    channel_img_data = posData.allData_li[0]['labels'][key[2]]
                elif n_dim == 3 and posData.SizeT == 1 and is_2D_segm_on_3D:
                    channel_img_data = posData.allData_li[0]['labels']
                else:
                    channel_img_data = posData.allData_li[0]['labels']
            else:
                if n_dim == 4 and not is_2D_segm_on_3D:
                    channel_img_data = posData.lab[key[2]]
                elif n_dim == 4 and is_2D_segm_on_3D:
                    channel_img_data = posData.lab
                elif n_dim == 3 and posData.SizeZ != 1 and not is_2D_segm_on_3D:
                    channel_img_data = posData.lab[key[2]]
                else:
                    channel_img_data = posData.lab
            if original_dtype is None:
                original_dtype = channel_img_data.dtype
            channel_img_data_int = channel_img_data.astype(np.uint32)
            target_dims, target_shape = _update_target_shape_target_dims(
                target_dims, target_shape, channel_img_data_int
            )
            segm_ch_data_list['current segm.'] = channel_img_data_int
    
    target_shape_new = []
    for dim in target_shape:
        if dim == 0:
            continue
        target_shape_new.append(dim)
        
    target_shape = tuple(target_shape_new)
    # _log_printl_fallback(f'target shape: {target_shape}', logger_func)
    for i, ch in zip(channel_keys, channel_names):
        if ch in fluo_ch_data_list:
            ch_image_data = fluo_ch_data_list[ch]
            _verify_shape_ndim(
                ch_image_data, target_dims, target_shape, is_segm=False)

        elif ch in segm_ch_data_list:
            ch_image_data = segm_ch_data_list[ch]
            ch_image_data, text = _add_missing_dims(ch_image_data, target_shape)
            if text:
                _log_printl_fallback(text, logger_func)
            _verify_shape_ndim(
                ch_image_data, target_dims, target_shape, is_segm=False) # false since we already expanded
            segm_ch_data_list[ch] = ch_image_data
        else:
            raise ValueError(f'Channel "{ch}" not found.')
        if inputs_info[i]['channel'] != ch:
            raise ValueError(f'Channel "{ch}" not found.')        
        inputs_info[i]['channel_data'] = ch_image_data
    
    for i, step_info in inputs_info.items():
        binarize = step_info['binarize']
        inputs_info[i]['channel_data'] = _combine_channels_multiplier_apply(
            binarize, step_info['channel_data']
        )
        norm_min, norm_max = step_info['min_val'], step_info['max_val']
        # use rescale_intensity to normalize
        if norm_min == 0 and norm_max == 1:
            continue # cases where either the fields where disabled/reset or default, where we already normalized
        inputs_info[i]['channel_data'] = skimage.exposure.rescale_intensity(
            inputs_info[i]['channel_data'], 
            out_range=(norm_min, norm_max)
        )
    
    if formula != '':
        input_img_data = {step['name']: step['channel_data'] for step in inputs_info.values()}
        
        symbols = {name: sp.Symbol(name) for name in input_img_data}
        expr = sp.sympify(formula, locals=symbols)

        used_vars = sorted(str(s) for s in expr.free_symbols)
        func = sp.lambdify(
            [symbols[v] for v in used_vars],  # fixed order!
            expr,
            modules="numpy"
        )

        args = [input_img_data[v] for v in used_vars]
        output_img = func(*args)
    else:
        key0 = list(inputs_info.keys())[0]
        output_img = inputs_info[key0]['channel_data']

    if not output_as_segm:
        output_img = skimage.exposure.rescale_intensity(
            output_img, out_range=(0, 1)
        )
    
    txt = ''
    if keep_input_data_type and not output_as_segm:
        try:
            output_img = image_utils.convert_to_dtype(
                output_img, original_dtype
            )
            method = 'cellacdc.myutils.image_utils.convert_to_dtype'
            warning = 'safe'
            prefix = ''
        except Exception as err:
            dtype_info = np.iinfo(original_dtype)
            dtype_max = dtype_info.max
            dtype_min = dtype_info.min
            is_in_bounds = (
                output_img.max() <= dtype_max
                and output_img.min() >= dtype_min
            )
            if is_in_bounds:
                output_img = output_img.astype(original_dtype)
                method = 'output_img.astype(original_dtype)'
                warning = 'safe' # if weights were set correctly'
                prefix = '[WARNING]: '
            else:
                output_img = skimage.exposure.rescale_intensity(
                    output_img, out_range=(dtype_min, dtype_max)
                )
                output_img = output_img.astype(original_dtype)
                method = (
                    'skimage.exposure.rescale_intensity '
                    '-> output_img.astype (original_dtype)'
                )
                warning = '!RESCALING! the image data'
                prefix = '[WARNING]: '

        txt = (
            f'{prefix}Converted output image to {original_dtype} '
            f'using {method}, which is {warning}'
        )

        if not return_img:
            _log_printl_fallback(txt, logger_func)
    elif output_as_segm:
        output_img[output_img<0] = 0
        output_img = output_img.astype(np.uint32)
    
    if return_img:
        return output_img, key, txt
    
    txt = (
        f'Saving combined {"segmentation" if output_as_segm else "image"} to '
        f'{save_filepath}'
    )
    _log_printl_fallback(txt, logger_func)    
    io.save_image_data( # handles saving img and segm
        save_filepath, output_img
    )
    return None

def get_selected_channels(steps):
    selected_channel = set()
    for step in steps.values():
        ch = step['channel']
        if ch == 'current segm.':
            continue
        selected_channel.add(ch)
    
    return selected_channel
