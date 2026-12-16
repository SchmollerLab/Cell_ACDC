"""Combining channels: weighted sums and sympy equations of the channel
images of Positions, per frame and in threads. `combine_arrays` combines
arrays already loaded (used by the loaders here and by the workflow GUI),
`parse_formula` checks and parses the formulas.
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
import ast
import pathlib
import sympy as sp
from copy import deepcopy
from tqdm import tqdm
from cellacdc import load
from cellacdc.myutils import filesystem, image_utils
from cellacdc import printl
from cellacdc import io, _equations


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


# Functions of the formulas: sympy functions and numpy functions (undefined
# for sympy, evaluated by numpy through `sympy.lambdify`); every one must
# run (test_every_formula_function_runs)
FORMULA_FUNCTIONS = frozenset({
    'sqrt', 'cbrt', 'root', 'exp', 'expm1', 'log', 'ln', 'log10', 'log1p',
    'abs', 'Abs', 'sign', 'Heaviside', 'Mod', 'floor', 'ceil', 'ceiling',
    'Min', 'Max', 'min', 'max',
    'sin', 'cos', 'tan', 'asin', 'acos', 'atan', 'atan2',
    'arcsin', 'arccos', 'arctan', 'arctan2',
    'sinh', 'cosh', 'tanh', 'asinh', 'acosh', 'atanh',
    'arcsinh', 'arccosh', 'arctanh',
    'log2', 'exp2', 'square', 'hypot', 'clip',
})
FORMULA_CONSTANTS = frozenset({'pi', 'E'})


def parse_formula(formula, names):
    """The sympy expression of the combine channels `formula` over the step
    variable `names`.

    `sympy.sympify` evaluates the text with Python's `eval`, so formulas
    read from files (recipes, workflows) could run programs: the formula
    may use only operators, numbers (no text: sympy functions sympify text
    arguments, e.g. `exp('...')`), the step names, the constants
    `FORMULA_CONSTANTS` and calls of `FORMULA_FUNCTIONS` (no attributes,
    indexing, names starting with "__").

    Raises:
        ValueError: If the formula is not allowed (`UnsafeEquationError`),
            invalid, or uses names other than `names`.
    """
    try:
        tree = ast.parse(formula.strip(), mode='eval')
    except SyntaxError as err:
        raise ValueError(f'The formula "{formula}" is invalid: {err.msg}.')
    for node in ast.walk(tree):
        if isinstance(node, (ast.Attribute, ast.Subscript)):
            reason = 'attribute access and indexing are not allowed'
        elif isinstance(node, ast.Name) and node.id.startswith('__'):
            reason = f'"{node.id}" starts with "__"'
        elif isinstance(node, ast.Call) and not (
                isinstance(node.func, ast.Name)
                and node.func.id in FORMULA_FUNCTIONS):
            reason = f'"{ast.unparse(node.func)}" is not a supported function'
        elif (isinstance(node, ast.Constant)
                and not isinstance(node.value, (int, float, complex))):
            reason = 'only numbers are allowed as constants'
        elif not isinstance(node, _equations._SAFE_NODES):
            reason = f'{type(node).__name__} expressions are not allowed'
        else:
            continue
        raise _equations.UnsafeEquationError(
            f'The formula "{formula}" is not allowed: {reason}.'
        )
    nodes = list(ast.walk(tree))
    called = {node.func.id for node in nodes if isinstance(node, ast.Call)}
    missing = {
        node.id for node in nodes if isinstance(node, ast.Name)
    } - set(names) - called - FORMULA_CONSTANTS
    if missing:
        raise ValueError(f'Missing variables: {missing}')
    symbols = {name: sp.Symbol(name) for name in names}
    return sp.sympify(formula, locals=symbols)


def combine_arrays(
        steps: Dict[Any, Dict[str, Any]],
        arrays: Dict[Any, np.ndarray],
        is_segm: Dict[Any, bool],
        formula: str,
        keep_input_data_type: bool,
        output_as_segm: bool = False,
    ):
    """Combine the arrays of the steps of a combine channels recipe.

    Images are converted to floats (`image_utils.img_to_float`),
    segmentations to int64; then each step is binarized (`binarize`:
    'No', 'binarize' or 'inverse binarize') and rescaled to its
    (`min_val`, `max_val`) over the whole array passed, unless that is
    (0, 1). The formula (`parse_formula`; empty: the first step) is
    evaluated on them; an image result is rescaled to (0, 1) and, if
    `keep_input_data_type`, converted to the dtype of the first image (else
    of the first segmentation); a segmentation result is cast to uint32
    (negatives set to 0).

    Args:
        steps (dict): {step key: {'name', 'binarize', 'min_val',
            'max_val'}} in step order (other keys are ignored).
        arrays (dict): {step key: array} (same shapes, or broadcastable);
            emptied (each array is dropped once converted).
        is_segm (dict): {step key: True for a segmentation}.
        formula (str): Formula over the steps' `name`s ('' for the first
            step).
        keep_input_data_type (bool): See above.
        output_as_segm (bool): Return a segmentation.

    Returns:
        tuple: (output array, text describing the dtype conversion, '' if
        none).
    """
    image_keys = [key for key in steps if not is_segm[key]]
    original_dtype = arrays[(image_keys or list(steps))[0]].dtype
    data = {}
    for key, step_info in steps.items():
        # Popped: the raw array is freed once converted
        if is_segm[key]:
            # Signed: a subtraction below 0 is set to 0, not wrapped
            channel_data = arrays.pop(key).astype(np.int64)
        else:
            channel_data = image_utils.img_to_float(arrays.pop(key))
        channel_data = _combine_channels_multiplier_apply(
            step_info['binarize'], channel_data
        )
        norm_min, norm_max = step_info['min_val'], step_info['max_val']
        # use rescale_intensity to normalize
        if not (norm_min == 0 and norm_max == 1):
            # Not the defaults (or fields disabled/reset), where the data
            # is already normalized
            channel_data = skimage.exposure.rescale_intensity(
                channel_data, out_range=(norm_min, norm_max)
            )
        data[key] = channel_data

    if formula != '':
        input_img_data = {
            step['name']: data[key] for key, step in steps.items()
        }
        expr = parse_formula(formula, list(input_img_data))

        used_vars = sorted(str(s) for s in expr.free_symbols)
        func = sp.lambdify(
            [sp.Symbol(v) for v in used_vars],  # fixed order!
            expr,
            modules="numpy"
        )

        args = [input_img_data[v] for v in used_vars]
        output_img = func(*args)
    else:
        output_img = data[list(steps)[0]]

    if not output_as_segm:
        output_img = skimage.exposure.rescale_intensity(
            output_img, out_range=(0, 1)
        )

    txt = ''
    if keep_input_data_type and not output_as_segm:
        # The output is in [0, 1]: scaled to the range of integer types
        output_img = image_utils.convert_to_dtype_or_cast(
            output_img, original_dtype
        )
        txt = (
            f'Converted output image to {original_dtype} '
            'using cellacdc.myutils.image_utils.convert_to_dtype_or_cast'
        )
    elif output_as_segm:
        output_img[output_img<0] = 0
        output_img = output_img.astype(np.uint32)
    return output_img, txt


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
    
    target_dims = 0
    target_shape = [0, 0, 0, 0]

    if data is None:
        for channel in fluo_channel_names:
            ch_filepath = load.get_filepath_from_endname(
                images_path, channel
            )
            ch_image_data = load.load_image_file(ch_filepath)
            target_dims, target_shape = _update_target_shape_target_dims(
                 target_dims, target_shape, ch_image_data
            )
            fluo_ch_data_list[channel] = ch_image_data
            
        for segm_channel in segm_channels:
            ch_filepath = load.get_filepath_from_endname(
                images_path, segm_channel
            )
            ch_image_data = load.load_image_file(ch_filepath)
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
            target_dims, target_shape = _update_target_shape_target_dims(
                target_dims, target_shape, channel_img_data
            )
            fluo_ch_data_list[channel] = channel_img_data
        for channel in segm_channels:
            channel_img_data = _get_img_from_data_key(segm_data_dict[channel], key, n_dim, seg=True)
            target_dims, target_shape = _update_target_shape_target_dims(
                target_dims, target_shape, channel_img_data
            )
            segm_ch_data_list[channel] = channel_img_data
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
            target_dims, target_shape = _update_target_shape_target_dims(
                target_dims, target_shape, channel_img_data
            )
            segm_ch_data_list['current segm.'] = channel_img_data
    
    target_shape_new = []
    for dim in target_shape:
        if dim == 0:
            continue
        target_shape_new.append(dim)
        
    target_shape = tuple(target_shape_new)
    # _log_printl_fallback(f'target shape: {target_shape}', logger_func)
    arrays, is_segm = {}, {}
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
        arrays[i] = ch_image_data
        is_segm[i] = ch not in fluo_ch_data_list
    # Only `arrays` keeps the raw data: combine_arrays frees each array
    del fluo_ch_data_list, segm_ch_data_list, ch_image_data

    output_img, txt = combine_arrays(
        inputs_info, arrays, is_segm, formula, keep_input_data_type,
        output_as_segm
    )
    if txt and not return_img:
        _log_printl_fallback(txt, logger_func)
    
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
