"""Runs preprocessing recipes (lists of the steps defined in the top-level
preprocess.py, looked up in config.PREPROCESS_MAPPER) on images,
z-stacks, videos and Positions, also in threads and process pools, and
validates multidimensional recipes, and reads the recipes of the workflow
GUI's pre-processing cards (`read_recipe_ini`). The steps themselves live
in preprocess.py.
"""
import ast
import inspect
import re
from typing import List, Dict, Any, Iterable, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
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
from tqdm import tqdm
from cellacdc import printl
from cellacdc import preprocess, config, _types
from cellacdc.config import PREPROCESS_MAPPER
from cellacdc.myutils import segm_models


def cast_step_kwargs(method, kwargs):
    """Parameters of the pre-processing step `method` read from an INI
    recipe (written as `str(value)`), cast to the function's types."""
    function = PREPROCESS_MAPPER[method]['function']
    argspecs = {
        argspec.name: argspec
        for argspec in segm_models.get_function_argspec(function)
    }
    typed_kwargs = {}
    for name, text in kwargs.items():
        _type = getattr(argspecs.get(name), 'type', str)
        if _type is bool:
            # bool('False') is True
            value = config.ConfigParser.BOOLEAN_STATES[text.lower()]
        elif _type in (int, float):
            value = _type(text)
        elif _type is _types.Vector:
            # A number or a tuple
            value = ast.literal_eval(text)
        else:
            # Text and choices (e.g. 'True' of BaSiCpy `timelapse`)
            value = text
        typed_kwargs[name] = value
    return typed_kwargs


def read_recipe_ini(ini_path):
    """Read the INI recipe of a pre-processing card of the workflow GUI
    (sections `acdc.preprocess.step<n>` with the step's `method` and
    parameters, and `acdc.preprocess.metadata`).

    Returns:
        dict: {'recipe': [{'method': str, 'kwargs': dict}, ...] (in step
        order, parameters cast with `cast_step_kwargs`),
        'keep_input_data_type': bool}.

    Raises:
        KeyError: For a step that this version does not have.
    """
    cp = config.ConfigParser()
    with open(ini_path, encoding='utf-8') as file:
        cp.read_file(file)
    sections = sorted(
        (
            section for section in cp.sections()
            if section.startswith('acdc.preprocess.step')
        ),
        key=lambda section: int(re.findall(r'step(\d+)', section)[0])
    )
    recipe = []
    for section in sections:
        kwargs = dict(cp[section])
        method = kwargs.pop('method')
        recipe.append({
            'method': method, 'kwargs': cast_step_kwargs(method, kwargs)
        })
    return {
        'recipe': recipe,
        'keep_input_data_type': cp.getboolean(
            'acdc.preprocess.metadata', 'keep_input_data_type', fallback=True,
        ),
    }


def preprocess_multi_pos_from_recipe(
        image_data: Iterable[np.ndarray], 
        recipe: List[Dict[str, Any]]
    ):
    pbar = tqdm(total=len(image_data), unit='Position', ncols=100)
    preprocessed_data = []
    for pos_i, image in enumerate(image_data):
        preprocessed_image = preprocess_zstack_from_recipe(
            image, recipe, pbar_pos=1
        )
        preprocessed_data.append(preprocessed_image)
        pbar.update()
    pbar.close()
    return preprocessed_data

def preprocess_video_from_recipe(
        image, recipe: List[Dict[str, Any]], pbar_pos=0
    ):
    if image.ndim < 3:
        raise TypeError(
            'Only 3D or 4D videos allowed. '
            f'Input image has {image.ndim} dimensions!'
        )

    preprocessed_image = image
    for step in recipe:
        method = step['method']
        func = PREPROCESS_MAPPER[method]['function']
        kwargs = step['kwargs']
        argspecs = inspect.getfullargspec(func)
        is_func_time_capable = False
        is_func_zstack_capable = False
        for arg in argspecs.args:
            if arg == 'apply_to_all_frames':
                is_func_time_capable = True
            elif arg == 'apply_to_all_zslices':
                is_func_zstack_capable = True
        
        if is_func_time_capable and is_func_zstack_capable:
            kwargs["apply_to_all_zslices"] = True
            kwargs["apply_to_all_frames"] = True
            preprocessed_image = func(
                preprocessed_image, 
                **kwargs
            )
        else:
            pbar = tqdm(
                total=len(preprocessed_image), unit='frame', ncols=100, 
                position=pbar_pos
            )
            for frame_i, frame_img in enumerate(preprocessed_image):
                if frame_img.ndim == 3:
                    preprocessed_img = preprocess_zstack_from_recipe(
                        frame_img, (step,), pbar_pos=pbar_pos+1
                    )
                    if preprocessed_img.dtype != preprocessed_image.dtype:
                        preprocessed_image = (
                            preprocessed_image.astype(preprocessed_img.dtype)
                        )
                    preprocessed_image[frame_i] = preprocessed_img
                else:
                    preprocessed_img = preprocess_image_from_recipe(
                        frame_img, (step,)
                    )
                    if preprocessed_img.dtype != preprocessed_image.dtype:
                        preprocessed_image = (
                            preprocessed_image.astype(preprocessed_img.dtype)
                        )
                    preprocessed_image[frame_i] = preprocessed_img
                pbar.update()
            pbar.close()
    
    return preprocessed_image

def preprocess_zstack_from_recipe(
        image, recipe: List[Dict[str, Any]], pbar_pos=0
    ):
    if image.ndim != 3:
        raise TypeError(
            'Only 3D z-stack images allowed. '
            f'Input image has {image.ndim} dimensions!'
        )
        
    preprocessed_image = image
    for step in recipe:
        method = step['method']
        func = PREPROCESS_MAPPER[method]['function']
        kwargs = step['kwargs']
        argspecs = inspect.getfullargspec(func)
        is_func_zstack_capable = False
        for arg in argspecs.args:
            if arg == 'apply_to_all_zslices':
                is_func_zstack_capable = True
                break
        
        if is_func_zstack_capable:
            kwargs['apply_to_all_zslices'] = True
            preprocessed_image = func(
                preprocessed_image, **kwargs
            )
        else:
            pbar = tqdm(
                total=len(preprocessed_image), unit='z-slice', ncols=100, 
                position=pbar_pos
            )
            for z_slice, img in enumerate(preprocessed_image):
                preprocessed_img = func(img, **kwargs)
                if preprocessed_img.dtype != preprocessed_image.dtype:
                    preprocessed_image = (
                        preprocessed_image.astype(preprocessed_img.dtype)
                    )
                preprocessed_image[z_slice] = preprocessed_img
                pbar.update()
            pbar.close()
    
    return preprocessed_image

all_kwargs_to_pop = (
    ('apply_to_all_zslices',), 
    ('apply_to_all_frames',), 
    ('apply_to_all_frames', 'apply_to_all_zslices'), 
)
def preprocess_image_from_recipe(image, recipe: List[Dict[str, Any]]):
    preprocessed_image = image
    for step in recipe:
        method = step['method']
        func = PREPROCESS_MAPPER[method]['function']
        kwargs = step['kwargs']
        for kwargs_to_pop in all_kwargs_to_pop:
            test_kwargs = kwargs.copy()
            try:
                preprocessed_image = func(preprocessed_image, **test_kwargs)
                break
            except TypeError as err:
                if not 'unexpected keyword argument' in str(err):
                    raise err
            
            for kwarg_to_pop in kwargs_to_pop:
                test_kwargs.pop(kwarg_to_pop, None)
        
    return preprocessed_image


def preprocess_frames_from_recipe(frames, recipe: List[Dict[str, Any]]):
    """Apply `recipe` to each frame of `frames` (first axis = time).

    The output has the dtype of the pre-processed frames, except that
    float64 becomes float32: a float64 copy of a whole time-lapse is 4 times
    the size of a uint16 one, and the whole array is sent at once to the
    model (to a model worker as well).
    """
    filtered_frames = None
    for i, img in enumerate(frames):
        img = preprocess_image_from_recipe(img, recipe)
        if filtered_frames is None:
            dtype = np.float32 if img.dtype == np.float64 else img.dtype
            filtered_frames = np.empty((len(frames), *img.shape), dtype=dtype)
        filtered_frames[i] = img

    if filtered_frames is None:
        return frames

    return filtered_frames


def fucci_pipeline_executor_map(input, **filter_kwargs):
    frame_i, (ch1_img, ch2_img) = input
    
    ch1_img = skimage.exposure.rescale_intensity(
        ch1_img, out_range=(0, 0.5)
    )
    ch2_img = skimage.exposure.rescale_intensity(
        ch2_img, out_range=(0, 0.5)
    )
    
    sum_img = ch1_img + ch2_img
    
    processed_img = preprocess.fucci_filter(sum_img, **filter_kwargs)
    
    return frame_i, processed_img

def preprocess_exceutor_map(
        input: Tuple[int, np.ndarray],
        recipe: List[Dict[str, Any]]=None,
    ):
    if recipe is None:
        return input
    
    frame_i, image = input
    if image.ndim == 3:
        preprocessed_image = preprocess_zstack_from_recipe(image, recipe)
    else:
        preprocessed_image = preprocess_image_from_recipe(image, recipe)
    
    return frame_i, preprocessed_image

def preprocess_image_from_recipe_multithread(
        image: np.ndarray, 
        recipe: List[Dict[str, Any]], 
        n_threads: int=None
    ):
    preprocessed_image = image
    for step in recipe:
        method = step['method']
        func = PREPROCESS_MAPPER[method]['function']
        kwargs = step['kwargs']
        argspecs = inspect.getfullargspec(func)
        is_func_time_capable = False
        for arg in argspecs.args:
            if arg == 'apply_to_all_frames':
                is_func_time_capable = True
                break

        if is_func_time_capable:
            preprocessed_image = preprocess_video_from_recipe(
                preprocessed_image, (step,)
            )
        else:
            num_frames = len(preprocessed_image)
            pbar = tqdm(total=num_frames, ncols=100)
            with ThreadPoolExecutor(max_workers=n_threads) as executor:
                iterable = enumerate(preprocessed_image)
                func = partial(
                    preprocess_exceutor_map,
                    recipe=(step,)
                )
                futures = {executor.submit(func, arg) for arg in iterable}
                for future in as_completed(futures):
                    try:
                        frame_i, processed_img = future.result()
                        preprocessed_image[frame_i] = processed_img
                        pbar.update()
                    except Exception as e:
                        printl(e)
                        raise e
            pbar.close()
    
    return preprocessed_image


def validate_multidimensional_recipe(
        recipe: List[Dict[str, Any]], 
        apply_to_all_zslices=False,
        apply_to_all_frames=False
    ):
    for step in recipe:
        method = step['method']
        func = PREPROCESS_MAPPER[method]['function']
        kwargs = step['kwargs']
        
        argspecs = inspect.getfullargspec(func)
        for arg in argspecs.args:
            if arg == 'apply_to_all_frames':
                kwargs['apply_to_all_frames'] = apply_to_all_frames
            if arg == 'apply_to_all_zslices':
                kwargs['apply_to_all_zslices'] = apply_to_all_zslices
    
    return recipe
