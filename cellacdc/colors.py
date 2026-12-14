import re
import traceback

import skimage.segmentation
import skimage.measure
import skimage

import cv2

from collections.abc import Callable, Sequence
from typing import Literal
import numpy as np

from . import GUI_INSTALLED, printl, debugutils

try:
    from cellacdc.precompiled.precompiled_functions import (
        combine_grayscale_images_with_alpha_cy,
    )
    _CYTHON_ALPHA_BLEND = True
except Exception:
    _CYTHON_ALPHA_BLEND = False
if GUI_INSTALLED:
    from pyqtgraph.colormap import ColorMap
    import matplotlib
    import colorsys
    import matplotlib.pyplot as plt
    import seaborn as sns

try:
    import networkx as nx
    NETWORKX_INSTALLED = True
except:
    NETWORKX_INSTALLED = False

__all__ = ['ColorMap']

CYAN_RGB = (0, 255, 255)
MAGENTA_RGB = (255, 0, 255)
YELLOW_RGB = (255, 255, 0)
GREEN_RGB = (0, 255, 0)

FLUO_CHANNELS_COLORS = {
    'mCardinal': MAGENTA_RGB,
    'mNeonGreen': CYAN_RGB,
    'NeonGreen': CYAN_RGB,
    'KaedeGreen': GREEN_RGB,
    'mNeon': CYAN_RGB,
    'mNG': CYAN_RGB, 
    'mScarlet': MAGENTA_RGB, 
    'mScarlet-I3': MAGENTA_RGB, 
    'mKate': MAGENTA_RGB, 
    'mKate2': MAGENTA_RGB,
    'GFP': CYAN_RGB,
    'EGFP': CYAN_RGB,
    'mCitrine': YELLOW_RGB
}

PltColorName = str
if GUI_INSTALLED:
    import matplotlib.colors as mcolors
    PltColorName = (
        Literal[tuple(mcolors.BASE_COLORS)]
        | Literal[tuple(mcolors.TABLEAU_COLORS)]
        | Literal[tuple(mcolors.CSS4_COLORS)]
    )

# Tuple of 3 or 4 uint8 values
RgbaColor = tuple[int]

AcdcPyQtGraphColorMapName = Literal[
    'hot', 
    'flame',
    'yellowy',
    'bipolar',
    'spectrum',
    'cyclic',
    'greyclip',
    'grey', 
    'viridis', 
    'inferno', 
    'plasma',
    'magma',
    'turbo',
    'cividis',
    'cool',
    'sunset'
]

AcdcColorMap = list[RgbaColor] | AcdcPyQtGraphColorMapName | list[PltColorName]

overlay_rgbs = [
    (255, 255, 0),
    (252, 72, 254),
    (49, 222, 134),
    (22, 108, 27)
]
if GUI_INSTALLED:
    overlay_default_plt_cmap = matplotlib.colormaps['hsv']
    overlay_rgbs.extend(
        [tuple([round(c*255) for c in overlay_default_plt_cmap(i)][:3]) 
        for i in np.linspace(0,1,8)]
    )

# See pg.HistogramLUTItem.saveState() and pg.HistogramLUTItem.restoreState()
LutItemState = dict[str, object]

rng = np.random.default_rng(42)

_mapCache = {}
def getFromMatplotlib(name):
    """
    Added to pyqtgraph 0.12 copied/pasted here to allow pyqtgraph <0.12. Link:
    https://pyqtgraph.readthedocs.io/en/latest/_modules/pyqtgraph/colormap.html#get
    Generates a ColorMap object from a Matplotlib definition.
    Same as ``colormap.get(name, source='matplotlib')``.
    """
    # inspired and informed by "mpl_cmaps_in_ImageItem.py", published by Sebastian Hoefer at
    # https://github.com/honkomonk/pyqtgraph_sandbox/blob/master/mpl_cmaps_in_ImageItem.py
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        return None
    cm = None
    col_map = plt.get_cmap(name)
    if hasattr(col_map, '_segmentdata'): # handle LinearSegmentedColormap
        data = col_map._segmentdata
        if ('red' in data) and isinstance(data['red'], (Sequence, np.ndarray)):
            positions = set() # super-set of handle positions in individual channels
            for key in ['red','green','blue']:
                for tup in data[key]:
                    positions.add(tup[0])
            col_data = np.zeros((len(positions),4 ))
            col_data[:,-1] = sorted(positions)
            for idx, key in enumerate(['red','green','blue']):
                positions = np.zeros( len(data[key] ) )
                comp_vals = np.zeros( len(data[key] ) )
                for idx2, tup in enumerate( data[key] ):
                    positions[idx2] = tup[0]
                    comp_vals[idx2] = tup[1] # these are sorted in the raw data
                col_data[:,idx] = np.interp(col_data[:,3], positions, comp_vals)
            cm = ColorMap(pos=col_data[:,-1], color=255*col_data[:,:3]+0.5)
        # some color maps (gnuplot in particular) are defined by RGB component functions:
        elif ('red' in data) and isinstance(data['red'], Callable):
            col_data = np.zeros((64, 4))
            col_data[:,-1] = np.linspace(0., 1., 64)
            for idx, key in enumerate(['red','green','blue']):
                col_data[:,idx] = np.clip( data[key](col_data[:,-1]), 0, 1)
            cm = ColorMap(pos=col_data[:,-1], color=255*col_data[:,:3]+0.5)
    elif hasattr(col_map, 'colors'): # handle ListedColormap
        col_data = np.array(col_map.colors)
        cm = ColorMap(pos=np.linspace(0.0, 1.0, col_data.shape[0]),
                      color=255*col_data[:,:3]+0.5 )
    if cm is not None:
        cm.name = name
        _mapCache[name] = cm
    return cm

def get_pg_gradient(colors):
    ticks_pos = np.linspace(0,1,len(colors))
    ticks = [(tick_pos, color) for tick_pos, color in zip(ticks_pos, colors)]
    # 'ticksVisible' explicit: without it `GradientEditorItem.restoreState`
    # hides the ticks (and blocks adding ticks) of a LUT item not shown
    gradient = {'ticks': ticks, 'mode': 'rgb', 'ticksVisible': True}
    return gradient

def _gradient_ticks_rgba(ticks):
    """Return the `ticks` of a pyqtgraph gradient state as a list of
    `(position, (r, g, b, a))` with float positions and int RGBA colors
    (alpha 255 when missing), sorted by position."""
    rgba_ticks = []
    for pos, color in ticks:
        rgba = tuple(int(round(float(c))) for c in color)
        if len(rgba) == 3:
            rgba = (*rgba, 255)
        rgba_ticks.append((float(pos), rgba))
    return sorted(rgba_ticks, key=lambda tick: tick[0])

def gradient_state_to_setting(state, bw_inverted=False):
    """Return the value saved in the channel display settings
    (`gui_navigation.read_channel_display_settings`) for the pyqtgraph
    gradient `state` (`GradientEditorItem.saveState()`) of the LUT of a
    channel (see `gui_navigation.LutGuiElements`).

    The value is a JSON-serializable dict with the color mode, the ticks
    (position and RGBA color), whether the ticks are visible and whether
    black and white were inverted (`bw_inverted`, menu `Invert
    black/white`) when the gradient was saved. Read it back with
    `gradient_state_from_setting`.
    """
    return {
        'mode': str(state.get('mode', 'rgb')),
        'ticks': [
            [pos, list(rgba)]
            for pos, rgba in _gradient_ticks_rgba(state['ticks'])
        ],
        'ticksVisible': bool(state.get('ticksVisible', True)),
        'bw_inverted': bool(bw_inverted),
    }

def gradient_state_from_setting(setting):
    """Read the value written by `gradient_state_to_setting`.

    Returns
    -------
    tuple of (dict, bool) or None
        The gradient state (for `GradientEditorItem.restoreState`) and
        whether black and white were inverted when it was saved, or None
        if `setting` is not a valid gradient (e.g., a corrupted setting).
    """
    if not isinstance(setting, dict):
        return None
    try:
        mode = setting.get('mode', 'rgb')
        if mode not in ('rgb', 'hsv'):
            return None
        ticks = _gradient_ticks_rgba(setting['ticks'])
        for pos, rgba in ticks:
            if not 0 <= pos <= 1 or len(rgba) != 4:
                return None
            if any(not 0 <= c <= 255 for c in rgba):
                return None
        if not ticks:
            return None
        state = {
            'mode': mode,
            'ticks': ticks,
            'ticksVisible': setting.get('ticksVisible', True) is not False,
        }
        return state, setting.get('bw_inverted', False) is True
    except Exception:
        return None

def are_gradients_equal(state, other_state, pos_tolerance=1e-6):
    """Whether two pyqtgraph gradient states have the same ticks (positions
    within `pos_tolerance`, same RGBA colors) and color mode."""
    if state.get('mode', 'rgb') != other_state.get('mode', 'rgb'):
        return False
    ticks = _gradient_ticks_rgba(state['ticks'])
    other_ticks = _gradient_ticks_rgba(other_state['ticks'])
    if len(ticks) != len(other_ticks):
        return False
    for (pos, rgba), (other_pos, other_rgba) in zip(ticks, other_ticks):
        if abs(pos - other_pos) > pos_tolerance or rgba != other_rgba:
            return False
    return True

def lighten_color(color, amount=0.3, hex=True):
    """
    Lightens the given color by multiplying (1-luminosity) by the given amount.
    Input can be matplotlib color string, hex string, or RGB tuple.

    Examples:
    >> lighten_color('g', 0.3)
    >> lighten_color('#F034A3', 0.6)
    >> lighten_color((.3,.55,.1), 0.5)
    """

    try:
        c = matplotlib.colors.cnames[color]
    except:
        c = color
    
    c = colorsys.rgb_to_hls(*matplotlib.colors.to_rgb(c))
    lightened_c = colorsys.hls_to_rgb(c[0], 1 - amount * (1 - c[1]), c[2])
    if hex:
        lightened_c = tuple([int(round(v*255)) for v in lightened_c])
        lightened_c = '#%02x%02x%02x' % lightened_c
    return lightened_c

def rgb_str_to_values(rgbString, errorRgb=(255,255,255)):
    try:
        r, g, b = re.findall(r'(\d+), (\d+), (\d+)', rgbString)[0]
        r, g, b = int(r), int(g), int(b)
    except TypeError:
        try:
            r, g, b = rgbString
        except Exception as e:
            print('======================')
            traceback.print_exc()
            print('======================')
            r, g, b = errorRgb
    return r, g, b

def rgba_str_to_values(rgbaString, errorRgb=(255,255,255,255)):
    try:
        m = re.findall(r'(\d+), *(\d+), *(\d+),* *(\d+)*', rgbaString)
        r, g, b, a = m[0]
        if a:
            r, g, b, a = int(r), int(g), int(b), int(a)
        else:
            a = 255
            r, g, b = int(r), int(g), int(b)
    except TypeError:
        try:
            r, g, b, a = rgbaString
        except Exception as e:
            r, g, b, a = errorRgb
    return r, g, b, a

# Unused (#1350 item 25): commented out, delete later
# def get_lut_from_colors(colors, name='mycmap', N=256, to_uint8=False):
#     cmap = LinearSegmentedColormap.from_list(name, colors, N=256)
#     lut = np.array([cmap(i)[:3] for i in np.linspace(0,1,256)])
#     if to_uint8:
#         lut = (lut*255).astype(np.uint8)
#     return lut

def plt_colormap_to_pg_lut(name: str, ncolors=256):
    cmap = plt.get_cmap(name)
    colors = [cmap(i) for i in np.linspace(0, 1, ncolors)]
    lut_float = np.array(colors)
    lut = np.round(lut_float * 255).astype(np.uint8)
    return lut

# Unused (#1350 item 25): commented out, delete later
# def invertRGB(rgb_img, max_val=1.0):
#     # see https://forum.image.sc/t/invert-rgb-image-without-changing-colors/33571
#     R = rgb_img[:, :, 0]
#     G = rgb_img[:, :, 1]
#     B = rgb_img[:, :, 2]
#     GB_mean = np.mean([G, B], axis=0)
#     RB_mean = np.mean([R, B], axis=0)
#     RG_mean = np.mean([R, G], axis=0)
#     rgb_img[:, :, 0] = max_val-GB_mean
#     rgb_img[:, :, 1] = max_val-RB_mean
#     rgb_img[:, :, 2] = max_val-RG_mean
#     return rgb_img

# Unused (#1350 item 25): commented out, delete later
# def rescale_RGB(rgb_img, saturation_val=1.0):
#     rescaled_rgb = rgb_img-rgb_img.min()
#     max_val = rescaled_rgb.max()
#     brightness = saturation_val/max_val
#     return rescaled_rgb*brightness
    

def get_greedy_lut(lab, lut, ids=None):    
    if ids is None:
        ids = [obj.label for obj in skimage.measure.regionprops(lab)]
    
    if len(ids) == 0:
        return lut
    
    if len(ids) == 1:
        greedy_lut = np.copy(lut)
        greedy_lut[:] = greedy_lut[-1]
        greedy_lut[0] = [0]*lut.shape[-1]
        return greedy_lut
    
    max_ID = max(ids, default=0)
    if max_ID + 1 > len(lut):
        # Repeat lut entries if not enough colors
        lut = np.concatenate([lut]*((max_ID // len(lut))+1), axis=0)
    
    if lab.ndim == 3:
        lab = lab.max(axis=0)
    
    expanded = skimage.segmentation.expand_labels(lab, distance=7)
    adj_M = np.zeros([expanded.max() + 1]*2, dtype=bool)
    
    # Taken from https://stackoverflow.com/questions/26486898/matrix-of-labels-to-adjacency-matrix
    adj_M[expanded[:, :-1], expanded[:, 1:]] = 1
    adj_M[expanded[:, 1:], expanded[:, :-1]] = 1
    adj_M[expanded[:-1, :], expanded[1:, :]] = 1
    adj_M[expanded[1:, :], expanded[:-1, :]] = 1
    adj_M[expanded[:, 1:], expanded[:, :-1]] = 1
    adj_M[expanded[1:, :], expanded[:-1, :]] = 1
    adj_M[expanded[:-1, :], expanded[1:, :]] = 1
    # adj_M = adj_M[1:, 1:]

    graph = nx.from_numpy_array(adj_M)
    color_ids = nx.coloring.greedy_color(
        graph, strategy='connected_sequential'
    )
    
    n_foregr_colors = len(lut)-1
    n_colors_greedy = max([color_id for color_id in color_ids.values()])
    color_idxs = {
        id:abs(int(n_foregr_colors * c/n_colors_greedy)-n_foregr_colors)
        for id, c in color_ids.items() if id!=0
    }

    greedy_lut = np.copy(lut)
    greedy_lut[list(color_idxs.keys())] = lut[list(color_idxs.values())]

    return greedy_lut

def rgb_uint_to_html_hex(rgb):
    r, g, b = rgb
    hex_color = f'#{r:02x}{g:02x}{b:02x}'
    return hex_color

def hex_to_rgb(hex):
    if hex.startswith('#'):
        hex = hex[1:]
        
    return tuple(int(hex[i:i+2], 16) for i in (0, 2, 4))

def hierarchical_weights(alphas):
    alphas = np.array([1.0, *alphas])
    if len(alphas) == 0:
        return alphas
    
    weights = []
    for i, a_ref in enumerate(alphas):        
        weight = np.prod(1-alphas[i+1:]) * a_ref
        weights.append(weight)
        
    return weights[::-1]

def hierarchical_blend(images, weights):
    if len(images) == 1:
        return images[0]
    
    # Stack all images and do weighted sum
    stacked = np.stack(images, axis=0)  # shape: (N, H, W)
    return np.tensordot(weights, stacked, axes=(0, 0))

# Unused (#1350 item 25): commented out, delete later
# def merge_two_grayscale_imgs(
#         img1, img2, rgb1, rgb2, alpha=0.5,
#         brightness1=1.0, brightness2=1.0, dtype=np.uint8,
#         inverted=False
#     ):
#     if img1.max() > 1.0:
#         img1 = skimage.exposure.rescale_intensity(img1, out_range=(0, 1.0))
#
#     if img2.max() > 1.0:
#         img2 = skimage.exposure.rescale_intensity(img2, out_range=(0, 1.0))
#
#     img1_bright = np.clip(img1*brightness1, 0, 1.0)
#     img2_bright = np.clip(img2*brightness1, 0, 1.0)
#
#     img1_rgb = (skimage.color.gray2rgb(img1_bright)*rgb1).astype(dtype)
#     img2_rgb = (skimage.color.gray2rgb(img2_bright)*rgb2).astype(dtype)
#
#     merge = (alpha*img1_rgb + (1-alpha)*img2_rgb).astype(dtype)
#
#     if inverted:
#         merge_inverted = merge.copy()
#         merge_inverted[..., 0] = 255-((merge[..., 1]+merge[..., 2])/2)
#         merge_inverted[..., 1] = 255-((merge[..., 0]+merge[..., 2])/2)
#         merge_inverted[..., 2] = 255-((merge[..., 1]+merge[..., 0])/2)
#         merge = merge_inverted
#
#     return merge

def pg_ticks_to_colormap(ticks):
    positions = []
    colors = []
    for pos, color in ticks:
        positions.append(pos)
        colors.append(color)
    
    cmap = ColorMap(positions, colors)
    return cmap

def color_palette(name='Okabe_lto', **sns_color_palette_kwargs):
    """Create seaborn color palette (default or custom ones).

    Parameters
    ----------
    name : str, optional
        Name of the color palette. Default 'Okabe_lto'.
    
    References
    ----------
    https://thenode.biologists.com/data-visualization-with-flying-colors/research/
    https://www.nature.com/articles/nmeth.1618
    """
    if name == 'Okabe_lto':
        colors = (
            '#0072B2', 
            '#F0E442', 
            '#009E73', 
            '#56B4E9', 
            '#E69F00', 
            '#000000', 
            '#CC79A7', 
            '#D55E00', 
        )
        return sns.color_palette(colors)
    elif name == 'Wong':
        colors = (
            (0, 0, 0), 
            (230, 159, 0), 
            (86, 180, 233), 
            (0, 158, 115), 
            (240, 228, 66), 
            (0, 114, 178), 
            (213, 94, 0), 
            (204, 121, 167), 
        )
        return sns.color_palette(colors)
    
    return sns.color_palette(**sns_color_palette_kwargs)

def grayscale_apply_lut(image, lut, input_range=None):
    """
    Map a grayscale image to RGBA using a lookup table.

    Parameters
    ----------
    image : ndarray, shape (H, W)
        Grayscale image with intensity values in [0, 1] or [0, 255].
    lut : ndarray, shape (N, 4)
        Lookup table of RGBA values (each channel in [0, 1] or [0, 255]).

    Returns
    -------
    rgba : ndarray, shape (H, W, 4)
        Colorized RGBA image.
    """
    # Normalize image to [0, N-1]
    N = lut.shape[0]
    if input_range is None or input_range != (0, 1):
        img = np.clip(image, 0, 1) if image.dtype.kind == 'f' else image / 255.0
    else:
        img = image
    indices = np.clip((img * (N - 1)).astype(int), 0, N - 1)
    rgba = lut[indices]
    return rgba

# def _normalize_grayscale_image(image):
#     return image
#     max_val, min_val = image.max(), image.min()
#     image = (image - min_val) / (max_val - min_val)
#     return image

# Unused (#1350 item 25): commented out, delete later
# def _rgb_to_uint8_float(rgb_img):
#     rgb_img = np.asarray(rgb_img)
#     rgb_img *= 255.0
#     return rgb_img.astype(np.uint8)
#     # return rgb_img.astype(np.uint8)
#     max_val, min_val = rgb_img.max(), rgb_img.min()
#     rgb_img = (rgb_img - min_val) / (max_val - min_val) * 255.0
#     return rgb_img.astype(np.uint8)

# Unused (#1350 item 25): commented out, delete later
# def _norm_alphas(alphas):
#     total = len(alphas)
#     for i, a in enumerate(alphas):
#         alphas[i] = a / total
#     return alphas

def _norm_hsv_style(rgb, alpha_scale=1.0, calc_alpha=True):
    max_val = np.max(rgb, axis=2, keepdims=True)
    max_val = np.clip(max_val, 1e-6, None)  # Avoid division by zero
    norm_rgb = rgb / max_val
    if not calc_alpha:
        return norm_rgb, None
    alpha = max_val * alpha_scale # normed to 0 1 when inputting
    return norm_rgb, alpha

def combine_grayscale_images_with_alpha(
    base_img, images, alphas, luts=None, base_lut=None):
    """Add functionality to have alpha-encoded
        Steps:
        - `Alpha scalings` (from GUI scale bars) are divided by the length to 
        fix the maximum alpha of the overlay to 1
        - `Images` are converted to RGBA; LUT is applied
        - Scaled to 255 (it is assumed that up until that point they are 
        normalized to 0-1)
        - For each fluo channel
            - `Alpha` is determined through HSV logic: for each pixel, the max 
            of each component of RGB per pixel, scaled with `alpha scaling` 
            and normed to 0 1 by dividing by 255
            - Colour is normalised through HSV logic: the max component of RGB 
            is determined for each pixel (recycled from alpha), then each 
            component is divided by this and finally multiplied by 255 to 
            restore the old norming
        - `Total alpha` of the overlay is calculated by summing the `alpha` of 
        the overlays; colour is determined by adding the colour of each fluos' 
        RGB weighted with alpha
        - Colour is again normed with HSV logic.
        - Final RGB image: base image (also scaled with lut, normed) is 
        combined with the composite RGB of the fluo channels based on 
        `total alpha`

    Parameters
    ----------
    base_img : array-like
        Underlying base image (e.g. brightfield or phase contrast) to which the 
        fluorescence channels will be added.
    images : list of array-like
        List of fluorescence channel images to be combined with the base image.
    alphas : list of float
        List of alpha scaling factors for each fluorescence channel.
    luts : list of array-like, optional
        List of lookup tables (LUTs) to apply to each fluorescence channel 
        image, by default None
    base_lut : array-like, optional
        Lookup table (LUT) to apply to the base image, by default None

    Returns
    -------
    np.ndarray
        Combined RGB image with alpha blending applied.
    """
    if _CYTHON_ALPHA_BLEND:
        return combine_grayscale_images_with_alpha_cy(
            base_img=base_img,
            images=images,
            alphas=alphas,
            luts=luts,
            base_lut=base_lut,
        )

    # Encode fluorescence intensity in alpha and keep RGB as hue-only.
    if not images:
        if base_lut is not None:
            base_img = grayscale_apply_lut(base_img, base_lut, input_range=(0, 1))
            base_img = base_img[..., :3]
        else:
            base_img = np.stack([base_img]*3, axis=-1)  # Convert to RGB if no LUT is provided
        return base_img
    
    # alphas = _norm_alphas(alphas)
    accumulated = np.zeros((*base_img.shape[:2], 3), dtype=np.float32)
    total_alpha = np.zeros(base_img.shape[:2], dtype=np.float32)
    for i, img in enumerate(images):
        # img = _normalize_grayscale_image(img)
        if luts is not None:
            lut = luts[i]
            rgba_img = grayscale_apply_lut(img, lut, input_range=(0, 1))
        else:
            rgb_img = np.stack([img]*3, axis=-1)  # Convert to RGB if no LUT is provided
            rgba_img = np.concatenate(
                [rgb_img, np.ones_like(rgb_img[..., :1])], axis=-1
            )
        
        # rgb = _rgb_to_uint8_float(rgba_img[..., :3])
        norm_rgb, alpha = _norm_hsv_style(rgba_img[..., :3], alpha_scale=alphas[i], calc_alpha=True)
        accumulated += alpha * norm_rgb
        # alpha has shape h, w, 1, but total_alpha has shape h, w. We need to sum over the last axis.
        total_alpha += alpha[..., 0]  # Sum over the last axis to get shape (h, w)

    if base_lut is not None:
        base_img = grayscale_apply_lut(base_img, base_lut, input_range=(0, 1))
        base_img = base_img[..., :3]
    else:
        base_img = np.stack([base_img]*3, axis=-1)  # Convert to RGB if no LUT is provided
        
    accumulated, _ = _norm_hsv_style(accumulated, alpha_scale=1.0, calc_alpha=False)
    total_alpha = np.clip(total_alpha, 0, 1)  # Ensure total_alpha is in [0, 1]
    result = base_img * (1 - total_alpha[..., None]) + accumulated * total_alpha[..., None]

    return result

# Unused (#1350 item 25): commented out, delete later
# def get_complementary_color(rgba_str: str) -> str:
#     r, g, b, a = rgba_str_to_values(rgba_str)
#     return f'rgba({255 - r}, {255 - g}, {255 - b}, {a})'

def pg_to_vispy_cmap(
        pg_cmap, n=256, debug=False, transparent_zero=False, shuffle=False
    ):
    """Convert PyQtGraph colormap to vispy

    Parameters
    ----------
    pg_cmap : pyqtgraph.colormap.ColorMap
        PyQtGraph Colormap. For example, it can be obtained with 
        `pyqtgraph.HistogramLUTItem.gradient.colorMap()`
    n : int, optional
        Number of colors, by default 256
    transparent_zero : bool, optional
        If `True`, zero value will be mapped to transparent RGBA

    Returns
    -------
    vispy.color.Colormap
        VisPy colormap
    """
    
    from vispy.color import Colormap as VisPyColormap
    
    # Sample the colormap
    colors = pg_cmap.getLookupTable(0.0, 1.0, n)
    
    # Normalize to 0–1 (VisPy expects floats)
    colors = np.array(colors) / 255.0
    if shuffle:
        rng.shuffle(colors)
    
    if transparent_zero:
        colors = replace_background_rgba_lut(colors)

    return VisPyColormap(colors)

def replace_background_rgba_lut(
        lut: np.ndarray, 
        background_rgba: tuple[int]=(0, 0, 0, 0)
    ) -> np.ndarray:
    """Replace the background color in a LUT with a new RGBA color.

    Parameters
    ----------
    lut : np.ndarray
        Lookup table of shape (N, 4) with RGBA values.
    background_rgba : tuple[int]
        New background color as an RGBA tuple. Default is (0, 0, 0, 0) 
        for transparent black.

    Returns
    -------
    np.ndarray
        Updated lookup table with the new background color.
    """
    updated_lut = lut.copy()
    if updated_lut.shape[-1] == 3:
        rgba_lut = np.ones((len(updated_lut), 4))
        rgba_lut[:, :3] = updated_lut
        updated_lut = rgba_lut
            
    updated_lut[0] = background_rgba
    return updated_lut

def get_auto_contrast_percentile(
        image_data: np.ndarray,
        low_pct=0.02,
        high_pct=99.98,
        vmin_raw: float | None=None,
        vmax_raw: float | None=None,
    ):
    """Return the (low, high) percentiles of `image_data` scaled to [0, 1]
    with the value range [`vmin_raw`, `vmax_raw`] (min and max of
    `image_data` if None).
    """
    # Subsample large volumes for speed (< 1 M samples is fast).
    if vmin_raw is None:
        vmin_raw = float(image_data.min())
    if vmax_raw is None:
        vmax_raw = float(image_data.max())
    flat = image_data.ravel()
    if flat.size > 1_000_000:
        step = flat.size // 1_000_000 + 1
        flat = flat[::step]
    p_lo = float(np.percentile(flat, low_pct))
    p_hi = float(np.percentile(flat, high_pct))
    span = vmax_raw - vmin_raw
    if span <= 0:
        return 0.0, 1.0
    
    lo = max(0.0, min(1.0, (p_lo - vmin_raw) / span))
    hi = max(0.0, min(1.0, (p_hi - vmin_raw) / span))
    if hi <= lo:
        lo, hi = 0.0, 1.0
    
    return lo, hi

def image_2d_rgb_or_rgba_to_uint8_grayscale(image: np.ndarray):
    if image.ndim != 3:
        raise TypeError(
            'Input image is not a 2D RGB or RGBA image. '
            'Only 2D images can be converted to grayscale'
        )
    
    is_rgb = image.shape[-1] == 3
    is_rgba = image.shape[-1] == 4
    
    if not is_rgb and not is_rgba:
        raise TypeError(
            f'Input image is not RGB nor RGBA. Current shape is {image.shape}'
        )
        
    if is_rgb:
        image_grayscale = skimage.color.rgb2gray(image)
    else:
        image_grayscale = cv2.cvtColor(image, cv2.COLOR_RGBA2GRAY)
        
    image_grayscale = skimage.img_as_ubyte(image_grayscale)
    return image_grayscale

def image_rgb_or_rgba_to_uint8_grayscale(image: np.ndarray):
    is_rgb = image.ndim >= 3 and image.shape[-1] in (3, 4)
    
    if not is_rgb:
        raise TypeError(
            f'Input image is not RGB nor RGBA. Current shape is {image.shape}'
        )
        
    if image.ndim == 3:
        return image_2d_rgb_or_rgba_to_uint8_grayscale(image)
    
    image_grayscale = np.zeros(image.shape[:-1], dtype=np.uint8)
    leading_shape = image.shape[:-3]
    for idx in np.ndindex(*leading_shape):
        img_rgb = image[idx]
        image_grayscale[idx] = image_2d_rgb_or_rgba_to_uint8_grayscale(img_rgb)
    
    return image_grayscale