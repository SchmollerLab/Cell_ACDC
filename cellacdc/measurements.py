from typing import Dict

import numpy as np
import pandas as pd
import pathlib
import re
import keyword
import sys
import os
import traceback
import shutil
from importlib import import_module
import skimage.measure
from tqdm import tqdm

from . import base_cca_dict, cca_df_colnames, html_utils, config, printl
from . import user_profile_path, cca_functions
from ._equations import equation_variable_spans

try:
    # Same function used internally by `pd.DataFrame.to_dict` to convert
    # numpy scalars to native Python types
    from pandas.core.dtypes.cast import maybe_box_native as _pd_maybe_box_native
except Exception as _err:
    _pd_maybe_box_native = None

skimage_rp_url = 'https://scikit-image.org/docs/0.18.x/api/skimage.measure.html#skimage.measure.regionprops'

import warnings
warnings.filterwarnings("ignore", message="Failed to get convex hull image.")
warnings.filterwarnings("ignore", message="divide by zero encountered in long_scalars")
warnings.filterwarnings("ignore", message="Mean of empty slice.")
warnings.filterwarnings("ignore", message="invalid value encountered in double_scalars")

acdc_metrics_path = os.path.join(user_profile_path, 'acdc-metrics')
if not os.path.exists(acdc_metrics_path):
    os.makedirs(acdc_metrics_path, exist_ok=True)
sys.path.append(acdc_metrics_path)

combine_metrics_ini_path = os.path.join(acdc_metrics_path, 'combine_metrics.ini')

cellacdc_path = os.path.dirname(os.path.abspath(__file__))
metrics_path = os.path.join(cellacdc_path, 'metrics')

HOW_3D_TO_2D_REGEX_PATTERN = r'zSlice|3D|maxProj|meanProj'

# Titles of the groups of measurements of `SetMeasurementsDialog`
# (`shared/dialogs/set_measurements.py`), also the sections of its saved
# selections (`currentSelectionMapper`) besides one section per channel
SIZE_METRICS_GROUP = 'Physical measurements'
REGIONPROPS_GROUP = 'Morphological properties'
CH_INDIPEND_CUSTOM_METRICS_GROUP = 'Channel indipendent custom measurements'
MIXED_CHANNELS_COMBINE_METRICS_GROUP = 'Mixed channels combined measurements'

# Copy metrics to acdc-metrics user path
for file in os.listdir(metrics_path):
    if not file.endswith('.py'):
        continue
    src = os.path.join(metrics_path, file)
    dst = os.path.join(acdc_metrics_path, file)
    shutil.copy(src, dst)

PROPS_DTYPES = {
    'label': int,
    'major_axis_length': float,
    'minor_axis_length': float,
    'eccentricity': float,
    'circularity': float,
    'roundness': float,
    'aspect_ratio': float,
    'inertia_tensor_eigvals': tuple,
    'equivalent_diameter': float,
    'moments': np.ndarray,
    'area': int,
    'solidity': float,
    'extent': float,
    'inertia_tensor': np.ndarray,
    'filled_area': int,
    'centroid': tuple,
    'bbox_area': int,
    'local_centroid': tuple,
    'convex_area': int,
    'euler_number': int,
    'moments_normalized': np.ndarray,
    'moments_central': np.ndarray,
    'bbox': tuple
}

def getMetricsFunc(posData):
    metrics_func, all_metrics_names = standard_metrics_func()
    total_metrics = len(metrics_func)
    custom_func_dict = get_custom_metrics_func()
    total_metrics += len(custom_func_dict)
    ch_indipend_custom_func_dict = get_channel_indipendent_custom_metrics_func()
    total_metrics += len(ch_indipend_custom_func_dict)

    # Here we simply update the total. The combineMetricsConfig is
    # defined in loadData.setCombineMetricsConfig method
    for key, section in posData.combineMetricsConfig.items():
        total_metrics += len(section)
        
    out = (
        metrics_func, all_metrics_names, custom_func_dict, total_metrics,
        ch_indipend_custom_func_dict
    )
    return out

def get_metric_group_name(col_name: str):
    size_metrics_names = set(get_size_metrics_desc(True, True).keys())
    if col_name in size_metrics_names:
        return 'size'
    
    props_names = get_props_names()
    if col_name in props_names:
        return 'regionprop'

    ch_indip_custom_metrics_names = _get_ch_indipendent_custom_metrics_names()
    if col_name in ch_indip_custom_metrics_names:
        return 'ch_indipend_custom_metric'
    
    ch_indip_custom_metrics_names = _get_ch_indipendent_custom_metrics_names()
    if col_name in ch_indip_custom_metrics_names:
        return 'mixed_channels'

    standard_metrics_names = set(_get_metrics_names().keys())
    for col in standard_metrics_names:
        if f'_{col_name}' in col:
            channel_name = col_name.split(f'_{col_name}')[0]
            return {'standard': channel_name}

def get_all_metrics_names(include_custom=True):
    all_metrics_names = []
    size_metrics_names = list(get_size_metrics_desc(True, True).keys())
    standard_metrics_names = list(_get_metrics_names().keys())
    bkgr_val_names = list(_get_bkgr_val_names().keys())
    props_names = get_props_names()
    if include_custom:
        custom_metrics_names = list(_get_custom_metrics_names().keys())
        all_metrics_names.extend(custom_metrics_names)
    all_metrics_names.extend(size_metrics_names)
    all_metrics_names.extend(standard_metrics_names)
    all_metrics_names.extend(bkgr_val_names)
    all_metrics_names.extend(props_names)
    return all_metrics_names

def get_all_acdc_df_colnames(include_custom=True):
    all_acdc_df_colnames = get_all_metrics_names(include_custom=include_custom)
    all_acdc_df_colnames.append('frame_i')
    all_acdc_df_colnames.append('time_seconds')
    all_acdc_df_colnames.append('Cell_ID')
    all_acdc_df_colnames.extend(cca_df_colnames)
    additional_colnames = [
        'is_cell_dead',
        'is_cell_excluded',
        'x_centroid',
        'y_centroid',
        'was_manually_edited'
    ]
    all_acdc_df_colnames.extend(additional_colnames)
    return all_acdc_df_colnames

def get_user_combine_metrics_equations(chName, isSegm3D=False):
    _, equations = channel_combine_metrics_desc(chName, isSegm3D=isSegm3D)
    return equations

def get_custom_metrics_func():
    scripts = os.listdir(acdc_metrics_path)
    custom_func_dict = {}
    for file in scripts:
        if file == '__init__.py':
            continue
        module_name, ext = os.path.splitext(file)
        if ext != '.py':
            # print(f'The file {file} is not a python file. Ignoring it.')
            continue
        if module_name == 'combine_metrics_example':
            # Ignore the example
            continue
        if module_name == 'channel_indipendent_metric_example':
            # Ignore the example
            continue
        try:
            module = import_module(module_name)
            if not getattr(module, 'CALCULATE_FOR_EACH_CHANNEL', True):
                continue
            
            func = getattr(module, module_name)
            custom_func_dict[module_name] = func
        except Exception:
            traceback.print_exc()
    return custom_func_dict

def get_channel_indipendent_custom_metrics_func():
    scripts = os.listdir(acdc_metrics_path)
    custom_func_dict = {}
    for file in scripts:
        if file == '__init__.py':
            continue
        module_name, ext = os.path.splitext(file)
        if ext != '.py':
            # print(f'The file {file} is not a python file. Ignoring it.')
            continue
        if module_name == 'combine_metrics_example':
            # Ignore the example
            continue
        if module_name == 'channel_indipendent_metric_example':
            # Ignore the example
            continue
        try:
            module = import_module(module_name)
            if getattr(module, 'CALCULATE_FOR_EACH_CHANNEL', True):
                continue
            
            func = getattr(module, module_name)
            custom_func_dict[module_name] = func
        except Exception:
            traceback.print_exc()
    return custom_func_dict

def read_saved_user_combine_config():
    configPars = _get_saved_user_combine_config()
    if configPars is None:
        configPars = config.ConfigParser()

    if 'equations' not in configPars:
        configPars['equations'] = {}

    if 'mixed_channels_equations' not in configPars:
        configPars['mixed_channels_equations'] = {}

    if 'channelLess_equations' not in configPars:
        configPars['channelLess_equations'] = {}

    return configPars


def _get_saved_user_combine_config():
    files = os.listdir(acdc_metrics_path)
    configPars = None
    for file in files:
        module_name, ext = os.path.splitext(file)
        if ext != '.ini':
            continue

        filePath = os.path.join(acdc_metrics_path, file)
        configPars = config.ConfigParser()
        configPars.read(filePath)
    return configPars

def add_user_combine_metrics(configPars, equation, colName, isMixedChannels):
    section = 'mixed_channels_equations' if isMixedChannels else 'equations'
    if section not in configPars:
        configPars[section] = {}
    configPars[section][colName] = equation
    return configPars

def replace_equation_variables(equation, replacements):
    for name, start, end in reversed(equation_variable_spans(equation)):
        if name not in replacements:
            continue
        replacement = replacements[name]
        if not replacement.isidentifier() or keyword.iskeyword(replacement):
            replacement = f'`{replacement}`'
        equation = equation[:start] + replacement + equation[end:]
    return equation

def add_channelLess_combine_metrics(configPars, equation, equation_name, terms):
    if 'channelLess_equations' not in configPars:
        configPars['channelLess_equations'] = {}
    terms = ','.join(terms)
    equation_terms = f'{equation};{terms}'
    configPars['channelLess_equations'][equation_name] = equation_terms
    return configPars

def save_common_combine_metrics(configPars):
    with open(combine_metrics_ini_path, 'w') as configfile:
        configPars.write(configfile)

def _get_custom_metrics_names():
    custom_func_dict = get_custom_metrics_func()
    keys = custom_func_dict.keys()
    custom_metrics_names = {func_name:func_name for func_name in keys}
    return custom_metrics_names

def _get_ch_indipendent_custom_metrics_names():
    custom_func_dict = get_channel_indipendent_custom_metrics_func()
    keys = custom_func_dict.keys()
    custom_metrics_names = {func_name:func_name for func_name in keys}
    return custom_metrics_names

def ch_indipend_custom_metrics_desc(isZstack, isSegm3D=False):
    how_3Dto2D, how_3Dto2D_desc = get_how_3Dto2D(isZstack, isSegm3D)
    custom_metrics_names = _get_ch_indipendent_custom_metrics_names()
    custom_metrics_desc = {}
    for how, how_desc in zip(how_3Dto2D, how_3Dto2D_desc):
        for func_name, func_desc in custom_metrics_names.items():
            metric_name = f'{func_name}{how}'
            if isZstack:
                note_txt = html_utils.paragraph(f"""
                    {_get_zStack_note(how_desc)}
                    Example: <code>{metric_name}</code> is the
                    <b>{func_desc.lower()}</b> of each channel signal after
                    converting 3D to 2D {how_desc}
                """)
            else:
                note_txt = ''

            desc = html_utils.paragraph(f"""
                <b>{func_desc}</b> is a custom defined measurement.<br><br>
                The code for this function is located at the following path:<br><br>
                <code>{os.path.join(acdc_metrics_path, func_desc)}.py</code><br><br>
                {note_txt}
            """)
            custom_metrics_desc[metric_name] = desc
    
    return custom_metrics_desc

def custom_metrics_desc(
        isZstack, chName, posData=None, isSegm3D=False, 
        return_combine=False
    ):
    how_3Dto2D, how_3Dto2D_desc = get_how_3Dto2D(isZstack, isSegm3D)
    custom_metrics_names = _get_custom_metrics_names()
    custom_metrics_desc = {}
    for how, how_desc in zip(how_3Dto2D, how_3Dto2D_desc):
        for func_name, func_desc in custom_metrics_names.items():
            metric_name = f'{chName}_{func_name}{how}'
            if isZstack:
                note_txt = html_utils.paragraph(f"""
                    {_get_zStack_note(how_desc)}
                    Example: <code>{metric_name}</code> is the
                    <b>{func_desc.lower()}</b> of the {chName} signal after
                    converting 3D to 2D {how_desc}
                """)
            else:
                note_txt = ''

            desc = html_utils.paragraph(f"""
                <b>{func_desc}</b> is a custom defined measurement.<br><br>
                The code for this function is located at the following path:<br><br>
                <code>{os.path.join(acdc_metrics_path, func_desc)}.py</code><br><br>
                {note_txt}
            """)
            custom_metrics_desc[metric_name] = desc

    combine_metrics_desc, _ = channel_combine_metrics_desc(
        chName, posData=posData, isSegm3D=isSegm3D
    )
    custom_metrics_desc = {**custom_metrics_desc, **combine_metrics_desc}

    if return_combine:
        return custom_metrics_desc, combine_metrics_desc
    else:
        return custom_metrics_desc

def channel_combine_metrics_desc(chName, posData=None, isSegm3D=False):
    combine_metrics_configPars = read_saved_user_combine_config()

    how_3Dto2D, how_3Dto2D_desc = get_how_3Dto2D(True, isSegm3D)
    combine_metrics = combine_metrics_configPars['equations']
    if posData is not None:
        posDataEquations = posData.combineMetricsConfig['equations']
        combine_metrics = {**combine_metrics, **posDataEquations}
    combine_metrics_desc = {}
    all_metrics_names = get_all_metrics_names()
    equations = {}
    for name, equation in combine_metrics.items():
        metric_name = name
        if chName not in metric_name:
            # Equation name is not specific to the requested channel --> Skip it
            continue

        how_3Dto2D_present = [how for how in how_3Dto2D if how in equation]
        isZstack = len(how_3Dto2D_present) > 0

        if isZstack:
            how_desc = how_3Dto2D_present[0]
            note_txt = html_utils.paragraph(f"""{_get_zStack_note(how_desc)}""")
        else:
            note_txt = ''

        desc = html_utils.paragraph(f"""
            <b>{metric_name}</b> is a custom combined measurement that is the
            <b>result of the following equation</b>:.<br><br>
            <code>{metric_name} = {equation}</code><br><br>
            {note_txt}
        """)
        combine_metrics_desc[metric_name] = desc
        equations[metric_name] = equation

    channelLess_combine_metrics = combine_metrics_configPars['channelLess_equations']
    for name, equation_terms in channelLess_combine_metrics.items():
        channelLess_equation, terms = equation_terms.split(';')
        _colNames = terms.split(',')
        metric_name = f'{chName}_{name}'
        equation = replace_equation_variables(
            channelLess_equation, {_col: f'{chName}{_col}' for _col in _colNames}
        )

        if not any([metric in equation for metric in all_metrics_names]):
            # Equation does not contain any of the available metrics --> Skip it
            continue

        how_3Dto2D_present = [how for how in how_3Dto2D if how in equation]
        isZstack = len(how_3Dto2D_present) > 0

        if isZstack:
            how_desc = how_3Dto2D_present[0]
            note_txt = html_utils.paragraph(f"""{_get_zStack_note(how_desc)}""")
        else:
            note_txt = ''

        desc = html_utils.paragraph(f"""
            <b>{metric_name}</b> is a custom combined measurement that is the
            <b>result of the following equation</b>:.<br><br>
            <code>{metric_name} = {equation}</code><br><br>
            {note_txt}
        """)
        combine_metrics_desc[metric_name] = desc
        equations[metric_name] = equation

    return combine_metrics_desc, equations

def get_user_combine_mixed_channels_equations(isSegm3D=False):
    _, equations = _combine_mixed_channels_desc(isSegm3D=isSegm3D)
    return equations

# Unused (#1350 item 25): commented out, delete later
# def get_combine_mixed_channels_desc(isSegm3D=False):
#     desc, _ = _combine_mixed_channels_desc(isSegm3D=isSegm3D)
#     return desc

def _combine_mixed_channels_desc(isSegm3D=False, configPars=None):
    if configPars is None:
        configPars = _get_saved_user_combine_config()
        if configPars is None:
            return {}, {}

    equations = {}
    mixed_channels_desc = {}
    how_3Dto2D, how_3Dto2D_desc = get_how_3Dto2D(True, isSegm3D)
    mixed_channels_combine_metrics = configPars['mixed_channels_equations']
    equations = {}
    for name, equation in mixed_channels_combine_metrics.items():
        metric_name = name

        how_3Dto2D_present = [how for how in how_3Dto2D if how in equation]
        isZstack = len(how_3Dto2D_present) > 0

        if isZstack:
            how_desc = how_3Dto2D_present[0]
            note_txt = html_utils.paragraph(f"""{_get_zStack_note(how_desc)}""")
        else:
            note_txt = ''

        desc = html_utils.paragraph(f"""
            <b>{metric_name}</b> is a custom combined measurement that is the
            <b>result of the following equation</b>:<br><br>
            <code>{metric_name} = {equation}</code><br><br>
            {note_txt}
        """)
        mixed_channels_desc[metric_name] = desc
        equations[metric_name] = equation
    return mixed_channels_desc, equations

def combine_mixed_channels_desc(posData=None, isSegm3D=False, available_cols=None):
    desc, equations = _combine_mixed_channels_desc(isSegm3D=isSegm3D)
    if posData is None:
        all_desc = desc
        all_equations = equations
    else:
        pos_desc, pos_equations = _combine_mixed_channels_desc(
            isSegm3D=isSegm3D, configPars=posData.combineMetricsConfig
        )
        all_desc = {**desc, **pos_desc}
        all_equations = {**equations, **pos_equations}
    
    if available_cols is not None:
        # Check that user folder combine metrics have the right columns
        available_desc = {}
        available_equations = {}
        for name, equation in all_equations.items():
            cols = [name for name, _, _ in equation_variable_spans(equation)]
            if all([col in available_cols for col in cols]):
                available_desc[name] = all_desc[name]
                available_equations[name] = equation
        return available_desc, available_equations
    else:
        return all_desc, all_equations

def _um3():
    return '<code>&micro;m<sup>3</sup></code>'

def _um2():
    return '<code>&micro;m<sup>2</sup></code>'

def _um():
    return '<code>&micro;</code>'

def _fl():
    return '<code>fl</code>'

def _get_zStack_note(how_desc):
    s = (f"""
        <i>NOTE: since you loaded <b>3D z-stacks</b>, Cell-ACDC needs
        to convert the z-stacks to 2D images {how_desc} for this metric.<br>
        This is specified in the name of the column.<br><br></i>
    """)
    return s

def get_size_metrics_desc(isSegm3D, is_timelapse):
    url = 'https://www.nature.com/articles/s41467-020-16764-x#Sec16'
    size_metrics = {
        'cell_area_pxl': html_utils.paragraph("""
            <b>Area of the segmented object</b> in pixels, i.e.,
            total number of pixels in the object.
        """),
        'cell_vol_vox': html_utils.paragraph(f"""
            <b>Estimated volume of the segmented object</b> in voxels.<br><br><br>
            To calculate object volume based on 2D masks, the object is first
            <b>aligned along its major axis</b>.<br><br>
            Next, it is divided into slices perpendicular to the
            major axis, where the height of each slice is one pixel
            (i.e., one row).<br><br>
            
            We then assume <b>rotational symmetry</b> of each slice around
            its middle axis parallel to the object's major axis.<br><br>
            For each slice Cell-ACDC calculates the volume of the resulting
            <b>cylinder</b> with one pixel height and diameter the width
            of the respective slice.<br><br>
            
            Finally, the volumes of each cylinder are added to obtain
            total object volume.<br><br>
            
            <i> Note that in <a href=\"{url}">this</a> publication we
            showed that this method strongly correlates with volume
            computed from a 3D segmentation mask.</i><br><br>
            
            This value might be <b>grayed out</b> because it is <b>required</b> 
            by the concentration metric that you requested to save 
            (see in the <code>Standard measurements</code> group) and <b>it 
            cannot be unchecked</b>.<br><br>
        """),
        'cell_area_um2': html_utils.paragraph(f"""
            <b>Area of the segmented object</b> in {_um2()}, i.e.,
            total number of pixels in the object.<br><br>
            Conversion from pixels to {_um2()} is perfomed using
            the provided pixel size.
        """),
        'cell_vol_fl': html_utils.paragraph(f"""
            <b>Estimated volume of the segmented object</b> in {_um3()}.<br><br><br>

            To calculate object volume based on 2D masks, the object is first
            <b>aligned along its major axis</b>.<br><br>

            Next, it is divided into slices perpendicular to the
            major axis, where the height of each slice is one pixel
            (i.e., one row).<br><br>

            We then assume <b>rotational symmetry</b> of each slice around
            its middle axis parallel to the object's major axis.<br><br>

            For each slice Cell-ACDC calculates the volume of the resulting
            <b>cylinder</b> with one pixel height and diameter the width
            of the respective slice.<br><br>

            Finally, the volumes of each cylinder are added and converted
            to {_fl()} (same as {_um3()}) using the provided pixel size
            to obtain total object volume.<br><br>

            <i> Note that in <a href=\"{url}">this</a> publication we
            showed that this method strongly correlates with volume
            computed from a 3D segmentation mask.</i><br><br>
            
            This value might be <b>grayed out</b> because it is <b>required</b> 
            by the concentration metric that you requested to save 
            (see in the <code>Standard measurements</code> group) and <b>it 
            cannot be unchecked</b>.<br><br>
        """)
    }
    if isSegm3D:
        size_metrics_3D = {
            'cell_vol_vox_3D': html_utils.paragraph(f"""
                <b>Volume</b> of the segmented object in <b>voxels</b>.<br><br>
                This is given by the total number of voxels inside the object.<br><br>
            
                This value might be <b>grayed out</b> because it is <b>required</b> 
                by the concentration metric that you requested to save 
                (see in the <code>Standard measurements</code> group) and <b>it 
                cannot be unchecked</b>.<br><br>
            """),
            'cell_vol_fl_3D': html_utils.paragraph(f"""
                <b>Volume</b> of the segmented object in <b>{_fl()}</b>.<br><br>
                This is given by the total number of voxels inside the object 
                multiplied by the voxel volume.<br><br>
                The voxel volume is given by:<br><br>
                <code>PhysicalSizeZ * PhysicalSizeY * PhysicalSizeX</code><br><br>
                where <code>PhysicalSizeZ</code> is the spacing between z-slices 
                (in {_um()}), while <code>PhysicalSizeY</code> and 
                <code>PhysicalSizeX</code> are the pixel height and pixel width, 
                respectively (in {_um()}).<br><br>
            
                This value might be <b>grayed out</b> because it is <b>required</b> 
                by the concentration metric that you requested to save 
                (see in the <code>Standard measurements</code> group) and <b>it 
                cannot be unchecked</b>.<br><br>
            """),
        }
        size_metrics = {**size_metrics, **size_metrics_3D}
    if is_timelapse:
        velocity_metrics = {
            'velocity_pixel': html_utils.paragraph(f"""
            Velocity in <code>[pixel/frame]</code> of the segmented object 
            between previous and current frame. 
        """),
        'velocity_um': html_utils.paragraph(f"""
            Velocity in <code>[{_um()}/frame]</code> of the segmented object 
            between previous and current frame. 
        """)
        }
        size_metrics = {**size_metrics, **velocity_metrics}
    return size_metrics

def get_how_3Dto2D(isZstack, isSegm3D):
    how_3Dto2D = ['_maxProj', '_meanProj', '_zSlice'] if isZstack else ['']
    if isSegm3D:
        how_3Dto2D.append('_3D')
    how_3Dto2D_desc = [
        'using a <b>max projection</b>',
        'using a <b>mean projection</b> (recommended for <b>confocal imaging</b>)',
        'using the <b>z-slice you used for segmentation</b> '
        '(recommended for <b>epifluorescence imaging</b>)'
        '<i>NOTE: if segmentation mask is <b>3D</b>, Cell-ACDC will use the '
        '<b>center z-slice</b> of each object.</i>',
        'using 3D data'
    ]
    return how_3Dto2D, how_3Dto2D_desc

def standard_metrics_desc(
        isZstack, chName, isManualBackgrPresent=False, isSegm3D=False
    ):
    how_3Dto2D, how_3Dto2D_desc = get_how_3Dto2D(isZstack, isSegm3D)
    metrics_names = _get_metrics_names(
        is_manual_bkgr_present=isManualBackgrPresent
    )
    bkgr_val_names = _get_bkgr_val_names(
        is_manual_bkgr_present=isManualBackgrPresent
    )
    metrics_desc = {}
    bkgr_val_desc = {}
    for how, how_desc in zip(how_3Dto2D, how_3Dto2D_desc):
        for func_name, func_desc in metrics_names.items():
            metric_name = f'{chName}_{func_name}{how}'
            if isZstack:
                note_txt = (f"""
                {_get_zStack_note(how_desc)}
                Example: <code>{metric_name}</code> is the
                <b>{func_desc.lower()}</b> of the {chName} signal after
                converting 3D to 2D {how_desc}
                """)
            else:
                note_txt = ''

            if func_desc == 'Amount':
                amount_formula = _get_amount_formula_str(func_name)
                amount_desc = (f"""
                    Amount is the <b>background corrected (subtracted) total
                    fluorescence intensity</b>, which is usually the best proxy
                    for the amount of the tagged molecule, e.g.,
                    <b>protein amount</b>.
                    <br><br>
                    The amount is calculated as follows:<br><br>
                    <code>{amount_formula}</code>
                    <br><br>
                    where <code>_obj</code> refers to the pixels inside the 
                    segmented object.
                    <br><br>
                """)
                main_desc = f'<b>{func_desc}</b> computed from'
            elif func_desc == 'Concentration':
                amount_desc = ("""
                    Concentration is given by <code>Amount/cell_volume</code>,
                    where amount is the <b>background corrected (subtracted) total
                    fluorescence intensity</b>. Amount is usually the best proxy
                    for the amount of the tagged molecule, e.g.,
                    <b>protein amount</b>.
                    <br><br>
                """)
                main_desc = f'<b>{func_desc}</b> computed from'
            else:
                amount_desc = ''
                main_desc = f'<b>{func_desc}</b> computed from'

            if func_name == 'amount_autoBkgr':
                bkgr_desc = ("""
                    <code>autoBkgr</code> means that the background value
                    used to correct the intensities is computed as the <b>median</b>
                    of ALL the pixels outside of the segmented objects
                    (i.e., pixels with ID 0 in the segmentation mask)
                    <br><br>
                """)
            elif func_name == 'amount_dataPrepBkgr':
                bkgr_desc = ("""
                    <code>dataPrepBkgr</code> means that the background value
                    used to correct the intensities is computed as the <b>median</b>
                    of the pixels from the pixels inside the rectangular
                    <b>background ROIs</b> that you selected in the
                    data prep module.<br><br>
                    Note that this metric is <b>grayed out</b> and it cannot be selected 
                    if the <b>selection of the background ROIs was not performed</b>.
                """)
            elif func_name.find('_manualBkgr') != -1:
                bkgr_desc = ("""
                    <code>manualBkgr</code> means that the background value
                    used to correct the intensities is computed as the <b>mean</b>
                    of the pixels from the pixels inside each 
                    <b>background objects</b> that you selected in the
                    GUI.<br><br>
                """)
            else:
                bkgr_desc = ''

            desc = html_utils.paragraph(f"""
                {main_desc} the pixels inside
                each segmented object.<br><br>
                {amount_desc}{bkgr_desc}{note_txt}
            """)
            metrics_desc[metric_name] = desc

        median_note = ("""
            Note that this value might be <b>grayed out</b> because it is <b>required</b> 
            by the corresponding amount metric that you requested to save 
            (see above in the <code>Standard measurements</code> group) and <b>it 
            cannot be unchecked</b>.<br><br>
        """)
        for bkgr_name, bkgr_desc in bkgr_val_names.items():
            bkgr_colname = f'{chName}_{bkgr_name}{how}'
            if isZstack:
                note_txt = (f"""
                {_get_zStack_note(how_desc)}
                Example: <code>{bkgr_colname}</code> is the
                <b>{bkgr_desc.lower()}</b> of the {chName} background after
                converting 3D to 2D {how_desc}
                """)
            else:
                note_txt = ''

            if bkgr_name.find('autoBkgr') != -1:
                bkgr_type_desc = ("""
                    <code>autoBkgr</code> means that the background value
                    is computed from ALL the pixels outside
                    of the segmented objects
                    (i.e., pixels with ID 0 in the segmentation mask)
                    <br><br>
                """)
            else:
                bkgr_type_desc = ("""
                    <code>dataPrepBkgr</code> means that the background value
                    is computed from the pixels inside the rectangular
                    <b>background ROIs</b> that you selected in the
                    data prep module.<br><br>
                    Note that this metric is <b>grayed out</b> and it cannot be selected 
                    if the <b>selection of the background ROIs was not performed</b>.
                    <br><br>
                """)
            if bkgr_name.find('bkgrVal_median') != -1:
                bkgr_type_desc = f'{bkgr_type_desc}{median_note}'

            bkgr_final_desc = html_utils.paragraph(f"""
                <b>{bkgr_desc}</b> of the background intensities.<br><br>
                {bkgr_type_desc}{note_txt}
            """)
            bkgr_val_desc[bkgr_colname] = bkgr_final_desc

    return metrics_desc, bkgr_val_desc

# Unused (#1350 item 25): commented out, delete later
# def get_conc_keys(amount_colname):
#     conc_key_vox = re.sub(
#         r'amount_([A-Za-z]+)',
#         r'concentration_\1_from_vol_vox',
#         amount_colname
#     )
#     conc_key_fl = conc_key_vox.replace('from_vol_vox', 'from_vol_fl')
#     return conc_key_vox, conc_key_fl

def classify_acdc_df_colnames(acdc_df, channels):
    standard_funcs = _get_metrics_names()
    size_metrics_desc = get_size_metrics_desc(True, True)
    props_names = get_props_names()

    foregr_metrics = {ch:[] for ch in channels}
    bkgr_metrics = {ch:[] for ch in channels}
    custom_metrics = {ch:[] for ch in channels}
    size_metrics = []
    props_metrics = []

    for col in acdc_df.columns:
        for ch in channels:
            if col.startswith(f'{ch}_'):
                # Channel specific metric
                if col.find('_bkgrVal_') != -1:
                    # Bkgr metric
                    bkgr_metrics[ch].append(col)
                else:
                    # Foregr metric
                    is_standard = any(
                        [col.find(f'_{f}') != -1 for f in standard_funcs]
                    )
                    if is_standard:
                        # Standard metric
                        foregr_metrics[ch].append(col)
                    else:
                        # Custom metric
                        custom_metrics[ch].append(col)
                break
        else:
            # Non-channel specific metric
            if col in size_metrics_desc:
                # Size metric
                size_metrics.append(col)
            elif col in props_names:
                # Regionprop metric
                props_metrics.append(col)
    
    metrics = {
        'foregr': foregr_metrics, 
        'bkgr': bkgr_metrics,
        'custom': custom_metrics, 
        'size': size_metrics,
        'props': props_metrics
    }

    return metrics

def measurement_column_groups(acdc_df, channels):
    """Return non-empty (tree path, columns) groups in measurement order."""
    numerical = [
        col for col in acdc_df
        if pd.api.types.is_numeric_dtype(acdc_df[col].dtype)
        and not pd.api.types.is_bool_dtype(acdc_df[col].dtype)
    ]
    classified = classify_acdc_df_colnames(acdc_df[numerical], channels)
    groups = []
    for channel in channels:
        for title, key in (
            ('Cell measurements', 'foregr'),
            ('Background values', 'bkgr'),
            ('Custom measurements', 'custom'),
        ):
            groups.append((
                ('Numerical inputs', f'{channel} measurements', title),
                classified[key][channel]
            ))
    groups.extend([
        (('Numerical inputs', 'Size measurements'), classified['size']),
        (('Numerical inputs', 'Region properties'), classified['props']),
    ])
    grouped = {col for _, cols in groups for col in cols}
    groups.extend([
        (('Numerical inputs', 'Other numerical inputs'), [
            col for col in numerical if col not in grouped
        ]),
        (('Categorical inputs',), [
            col for col in acdc_df if col not in numerical
        ]),
    ])
    return [(path, cols) for path, cols in groups if cols]


def _get_metrics_names(is_manual_bkgr_present=False):
    metrics_names = {
        'mean': 'Mean',
        'sum': 'Sum',
        'amount_autoBkgr': 'Amount',
        'amount_dataPrepBkgr': 'Amount',
        'amount_manualBkgr': 'Amount',
        'mean_manualBkgr': 'Mean',
        'concentration_autoBkgr_from_vol_vox': 'Concentration',
        'concentration_dataPrepBkgr_from_vol_vox': 'Concentration',
        'concentration_autoBkgr_from_vol_fl': 'Concentration',
        'concentration_dataPrepBkgr_from_vol_fl': 'Concentration',
        'median': 'Median',
        'min': 'Minimum',
        'max': 'Maximum',
        'q25': '25 percentile',
        'q75': '75 percentile',
        'q05': '5 percentile',
        'q95': '95 percentile',
    }
    return metrics_names

def _get_amount_formula_str(func_name):
    if func_name.find('manualBkgr') != -1:
        formula = 'amount = (mean_obj - mean_background)*area_obj'
    else:
        formula = 'amount = (mean_obj - median_background)*area_obj'
    return formula

def _get_bkgr_val_names(is_manual_bkgr_present=False):
    bkgr_val_names = {
        'autoBkgr_bkgrVal_median': 'Median',
        'autoBkgr_bkgrVal_mean': 'Mean',
        'autoBkgr_bkgrVal_q75': '75 percentile',
        'autoBkgr_bkgrVal_q25': '25 percentile',
        'autoBkgr_bkgrVal_q95': '95 percentile',
        'autoBkgr_bkgrVal_q05': '5 percentile',
        'dataPrepBkgr_bkgrVal_median': 'Median',
        'dataPrepBkgr_bkgrVal_mean': 'Mean',
        'dataPrepBkgr_bkgrVal_q75': '75 percentile',
        'dataPrepBkgr_bkgrVal_q25': '25 percentile',
        'dataPrepBkgr_bkgrVal_q95': '95 percentile',
        'dataPrepBkgr_bkgrVal_q05': '5 percentile',
    }
    if is_manual_bkgr_present:
        bkgr_val_names['manualBkgr_bkgrVal_median'] = 'Median'
        bkgr_val_names['manualBkgr_bkgrVal_mean'] = 'Mean'
        bkgr_val_names['manualBkgr_bkgrVal_q75'] = '75 percentile'
        bkgr_val_names['manualBkgr_bkgrVal_q25'] = '25 percentile'
        bkgr_val_names['manualBkgr_bkgrVal_q95'] = '95 percentile'
        bkgr_val_names['manualBkgr_bkgrVal_q05'] = '5 percentile'
    return bkgr_val_names

def _get_props_info_txt():
    txt = html_utils.paragraph(f"""
        Morphological properties are calculated using the function
        from the library <code>scikit-image</code> called
        <code>skimage.measure.regionprops</code>.<br><br>
        You can find more details about each one of the properties
        <a href=\"{skimage_rp_url}">scikit-image regionprops</a>.
    """)
    return txt

def _get_info_circularity():
    info_txt = html_utils.paragraph(f"""
        Circularity is defined as the ratio between 
        <code>4 * pi * area</code> and the perimeter squared.<br><br>
        This value is minimum 1 which is the circularity of a circle.<br><br>
        The area and the perimeter of the object are calculated using the function
        from the library <code>scikit-image</code> called
        <code>skimage.measure.regionprops</code>.<br><br>
        You can find more details about the area and the perimeter here 
        <a href=\"{skimage_rp_url}">scikit-image regionprops</a>.
    """)
    return info_txt

def _get_info_roundness():
    info_txt = html_utils.paragraph(f"""
        Roundness is defined as the ratio between 
        <code>4 * area / pi</code> and the major axis squared.<br><br>
        The major axis and the area are calculated using the function
        from the library <code>scikit-image</code> called
        <code>skimage.measure.regionprops</code>.<br><br>
        You can find more details about the major axis and the area here 
        <a href=\"{skimage_rp_url}">scikit-image regionprops</a>.
    """)
    
    return info_txt

def _get_info_aspect_ratio():
    
    info_txt = html_utils.paragraph(f"""
        Aspect ratio is defined as the ratio between the major and minor axis 
        of the object.<br><br>
        The major and minor axis are calculated using the function
        from the library <code>scikit-image</code> called
        <code>skimage.measure.regionprops</code>.<br><br>
        You can find more details about major and minor axis here 
        <a href=\"{skimage_rp_url}">scikit-image regionprops</a>.
    """)
    
    return info_txt

def get_props_info_txt_mapper(isSegm3D=False):
    skimage_desc = _get_props_info_txt()
    if isSegm3D:
        props_names = get_props_names_3D()
    else:
        props_names = get_props_names()
    mapper = {prop: skimage_desc for prop in props_names}
    
    mapper['circularity'] = _get_info_circularity()
    mapper['roundness'] = _get_info_roundness()
    mapper['aspect_ratio'] = _get_info_aspect_ratio()
    
    return mapper

# Unused (#1350 item 25): commented out, delete later
# def _is_numeric_dtype(dtype):
#     is_numeric = (
#         dtype is float or dtype is int
#     )
#     return is_numeric

def get_bkgrROI_mask(posData, isSegm3D):
    if posData.bkgrROIs:
        ROI_bkgrMask = np.zeros(posData.lab.shape, bool)
        if posData.bkgrROIs:
            for roi in posData.bkgrROIs:
                xl, yl = [int(round(c)) for c in roi.pos()]
                w, h = [int(round(c)) for c in roi.size()]
                if isSegm3D:
                    ROI_bkgrMask[:, yl:yl+h, xl:xl+w] = True
                else:
                    ROI_bkgrMask[yl:yl+h, xl:xl+w] = True
    else:
        ROI_bkgrMask = None
    return ROI_bkgrMask

def get_autoBkgr_mask(lab, isSegm3D, posData, frame_i):
    autoBkgr_mask = lab == 0
    autoBkgr_mask = _mask_0valued_pixels_from_alignment(
        autoBkgr_mask, frame_i, posData
    )
    if isSegm3D:
        autoBkgr_mask_proj = lab.max(axis=0) == 0
        autoBkgr_mask_proj = _mask_0valued_pixels_from_alignment(
            autoBkgr_mask_proj, frame_i, posData
        )
    else:
        autoBkgr_mask_proj = autoBkgr_mask
    
    return autoBkgr_mask, autoBkgr_mask_proj

def regionprops_table(labels, props, logger_func=None):
    rp = skimage.measure.regionprops(labels)
    if 'label' not in props:
        props = ('label', *props)
    
    empty_metric = [None]*len(rp)
    rp_table = {}
    error_ids = {}

    # Additional regionprops (circularity, roundness, aspect_ratio) do not
    # depend on `prop` --> compute them only once per object (they were
    # re-computed for every prop, which is expensive for 3D objects).
    # If they fail (e.g., minor axis 0 of one-pixel-high objects), only these
    # three props of that object fail, the others are still saved (#1157).
    additional_rp_errors = [None]*len(rp)
    for o, obj in enumerate(rp):
        try:
            calc_additional_regionprops(obj)
        except Exception as err:
            additional_rp_errors[o] = (err, err.__traceback__)

    pbar = tqdm(total=len(props), ncols=100, leave=False)
    for prop in props:
        pbar.set_description(f'Computing "{prop}"')
        if PROPS_DTYPES.get(prop) in (int, float):
            # NaN column also when every object fails (None would give an
            # object column), else the callers' zero pre-fill is saved
            rp_table[prop] = [np.nan]*len(rp)
        for o, obj in enumerate(rp):
            try:
                additional_rp_error = additional_rp_errors[o]
                is_additional_prop = (
                    prop in ('circularity', 'roundness', 'aspect_ratio')
                )
                if is_additional_prop and additional_rp_error is not None:
                    err, err_tb = additional_rp_error
                    raise err.with_traceback(err_tb)
                metric = getattr(obj, prop)
                _type = PROPS_DTYPES[prop]
                if _type == int or _type == float:
                    rp_table[prop][o] = metric
                elif _type == tuple:
                    for m, val in enumerate(metric):
                        prop_1d = f'{prop}-{m}'
                        if prop_1d not in rp_table:
                            rp_table[prop_1d] = empty_metric.copy()
                        rp_table[prop_1d][o] = val
                elif _type == np.ndarray:
                    for i, val in enumerate(metric.flatten()):
                        indices = np.unravel_index(i, metric.shape)
                        s = '-'.join([str(idx) for idx in indices])
                        prop_1d = f'{prop}-{s}'
                        if prop_1d not in rp_table:
                            rp_table[prop_1d] = empty_metric.copy()
                        rp_table[prop_1d][o] = val
            except Exception as e:
                format_exception = traceback.format_exc()
                if logger_func is None:
                    printl(format_exception)
                else:
                    logger_func(format_exception)
                
                if prop not in error_ids:
                    error_ids[prop] = {'ids': [obj.label], 'error': e}
                else:
                    error_ids[prop]['ids'].append(obj.label)
        pbar.update(1)
    return rp_table, error_ids

def get_btrack_features():
    features = (
        'area',
        'major_axis_length', 
        'minor_axis_length',
        'equivalent_diameter',
        'solidity',
        'extent',
        'filled_area',
        'bbox_area',
        'convex_area',
        'euler_number',
        'orientation'
    )
    return features

def get_non_measurements_cols(colnames, metrics_colnames):
    non_metrics_colnames = []
    for col in colnames:
        if col in metrics_colnames:
            continue
        non_metrics_colnames.append(col)
    
    non_metrics_non_rp_colnames = []
    props = get_props_names()
    # Remove composite regionprops
    for col in non_metrics_colnames:
        for prop in props:
            match = re.match(rf'{prop}-\d', col)
            if match is not None:
                break
            match = re.match(rf'{col}-\d-\d', col)
            if match is not None:
                break
        else:
            non_metrics_non_rp_colnames.append(col)
    return non_metrics_non_rp_colnames  
            
def get_props_names_3D():
    props_3D = list(PROPS_DTYPES.keys())
    props_3D.remove('solidity')
    props_3D.remove('eccentricity')
    return props_3D

def get_props_names():
    return list(PROPS_DTYPES.keys())

def _try_metric_func(func, *args):
    try:
        val = func(*args)
    except Exception as e:
        val = np.nan
    return val

def _quantile(arr, q):
    try:
        val = np.quantile(arr, q=q)
    except Exception as e:
        val = np.nan
    return val

def _make_quantile_func(q):
    def quantile_func(arr):
        return _quantile(arr, q)

    # Tag used to compute multiple quantiles of the same array at once
    # (see `_multi_quantile`)
    quantile_func.acdc_quantile_q = q
    return quantile_func

def _get_func_quantile_q(func):
    return getattr(func, 'acdc_quantile_q', None)

def _is_float64_dtype(dtype):
    """True only for the native float64 dtype. Note that `dtype == np.float64`
    is also True for longdouble where it is 64-bit (e.g., Windows)."""
    return (
        isinstance(dtype, np.dtype)
        and dtype == np.float64
        and dtype.char == 'd'
    )

def _has_longdouble_dtype(dtypes):
    """True if any of `dtypes` is longdouble or clongdouble."""
    return any(
        isinstance(dtype, np.dtype) and dtype.char in 'gG' for dtype in dtypes
    )

def _multi_quantile(arr, qs):
    """Compute `np.quantile(arr, q=q)` for each `q` in `qs` with a single
    call to `np.quantile` (i.e., a single partition of the array).

    The result is bitwise identical to calling `np.quantile` once per `q`
    only for:
        - unsigned integer arrays (with signed integers, overflows would
          raise with scalars but not with arrays if `np.errstate` is set
          to raise)
        - float64 arrays without NaNs and without -0.0 (-0.0 == 0.0 are
          ties for the partition and which one ends up in the k-th position
          depends on the set of k-th requested)
    For float32 arrays, an array of `q` promotes the result to float64.
    For any other array, or if `np.quantile` raises, return None and the
    caller must fall back to computing each quantile separately.

    Returns
    -------
    dict or None
        Mapping {q: quantile value}.
    """
    if len(qs) < 2:
        return None

    try:
        arr = np.asarray(arr)
        is_valid_dtype = (
            arr.dtype.kind == 'u' or _is_float64_dtype(arr.dtype)
        )
        if not is_valid_dtype or arr.ndim == 0:
            return None

        if _is_float64_dtype(arr.dtype):
            if np.isnan(arr).any():
                return None
            is_zero = arr == 0
            if is_zero.any() and np.signbit(arr[is_zero]).any():
                return None

        values = np.quantile(arr, q=np.array(qs, dtype=np.float64))
    except Exception as err:
        return None

    return {q: values[k] for k, q in enumerate(qs)}

def _is_float64_settable(value):
    """True if `df.at[ID, col] = value` on an existing float64 column
    stores `np.float64(value)` without changing the column dtype"""
    if value is None:
        # Stored as NaN
        return True

    # Note that np.timedelta64 is a subclass of np.integer
    if isinstance(value, (bool, np.bool_, np.timedelta64)):
        return False

    if isinstance(value, int) and not isinstance(value, np.integer):
        return abs(value) < 2**53

    return isinstance(
        value, (float, np.float64, np.float32, np.float16, np.integer)
    )

def _creates_float64_column(value):
    """True if `df.at[ID, new_col] = value` creates a float64 column
    (e.g., float32 values create a float32 column, None an object one)"""
    if value is None or isinstance(value, (bool, np.bool_, np.timedelta64)):
        return False

    if isinstance(value, int) and not isinstance(value, np.integer):
        return abs(value) < 2**53

    return isinstance(value, (float, np.integer))

def _can_assign_column_values(df, col, values):
    """True if assigning `values` one by one with `df.at` to column `col` 
    gives a float64 column with `np.float64(value)` values (i.e., the 
    assignment can be done with a single column assignment)."""
    if not values:
        return True
    
    if col not in df.columns:
        return (
            _creates_float64_column(values[0])
            and all([_is_float64_settable(value) for value in values])
        )
    
    return (
        _is_float64_dtype(df[col].dtype)
        and all([_is_float64_settable(value) for value in values])
    )

def _assign_column_values(df, col, rows, values):
    """Assign `values` at row positions `rows` of the float64 column `col` 
    (created if missing). Call only if `_can_assign_column_values` is True.
    """
    if not values:
        return
    
    if col not in df.columns:
        col_values = np.full(len(df.index), np.nan)
    else:
        col_values = df[col].to_numpy(dtype=np.float64, copy=True)
    
    values = np.asarray(values, dtype=np.float64)
    if len(set(rows)) == len(rows):
        col_values[rows] = values
    else:
        # Same row assigned multiple times --> last assignment wins
        for row, value in zip(rows, values):
            col_values[row] = value
    df[col] = col_values

def _set_column_values_at(df, col, IDs, rows, values):
    """Equivalent of `for ID, value in zip(IDs, values): df.at[ID, col] = value` 
    where `rows` are the positions of `IDs` in `df.index`.
    
    Values are assigned with a single column assignment when the result is 
    guaranteed to be the same (float64 column), otherwise we fall back to 
    assigning each value with `df.at`.
    """
    if _can_assign_column_values(df, col, values):
        _assign_column_values(df, col, rows, values)
        return
    
    for ID, value in zip(IDs, values):
        df.at[ID, col] = value

class _BatchedAtWriter:
    """Collect `df.at[ID, col] = value` assignments and apply them column 
    by column in `flush` (much faster than assigning single values).
    
    Columns are assigned in the order they were first assigned (i.e., new 
    columns are created in the same order) and only when the result is 
    guaranteed to be the same as assigning each value with `df.at` 
    (see `_can_assign_column_values`). Otherwise, all the assignments are 
    replayed with `df.at` in their original order.
    
    Valid only if `df` has unique index and columns, every ID is already 
    in the index (no new rows), and the assigned columns are not read 
    before calling `flush`. Use `create` to check the first two conditions.
    """
    def __init__(self, df, row_of_ID):
        self.df = df
        self._row_of_ID = row_of_ID
        self._pending = {}
        self._assignments = []
    
    @classmethod
    def create(cls, df, IDs):
        if not df.index.is_unique or not df.columns.is_unique:
            return
        
        row_of_ID = {ID: row for row, ID in enumerate(df.index)}
        for ID in IDs:
            if ID not in row_of_ID:
                # Assigning would add a new row
                return
        
        return cls(df, row_of_ID)
    
    def set(self, ID, col, value):
        pending = self._pending.get(col)
        if pending is None:
            pending = ([], [])
            self._pending[col] = pending
        
        rows, values = pending
        rows.append(self._row_of_ID[ID])
        values.append(value)
        self._assignments.append((ID, col, value))
    
    def flush(self):
        df = self.df
        pending = self._pending
        assignments = self._assignments
        self._pending = {}
        self._assignments = []
        
        can_assign_columns = all([
            _can_assign_column_values(df, col, values)
            for col, (rows, values) in pending.items()
        ])
        if not can_assign_columns:
            # Replay every assignment in the original order (same result 
            # also if one assignment raises an exception)
            for ID, col, value in assignments:
                df.at[ID, col] = value
            return
        
        for col, (rows, values) in pending.items():
            _assign_column_values(df, col, rows, values)
            

class _DataFrameAtReader:
    """Read-only fast equivalent of `df.at[ID, col]` that can be passed in
    place of `df` to functions that only read single values with `df.at`.

    Column arrays are cached --> call `invalidate` after modifying `df`.
    """
    def __init__(self, df):
        self._df = df
        self.invalidate()

    def invalidate(self, col=None):
        if col is not None:
            self._col_values.pop(col, None)
            return

        self._col_values = {}
        self._nrows = len(self._df.index)
        self._row_of_ID = None
        if self._df.index.is_unique and self._df.columns.is_unique:
            self._row_of_ID = {
                ID: row for row, ID in enumerate(self._df.index)
            }

    @property
    def at(self):
        return self

    def __getitem__(self, key):
        if self._row_of_ID is None or len(self._df.index) != self._nrows:
            return self._df.at[key]

        ID, col = key
        col_values = self._col_values.get(col)
        if col_values is None:
            series = self._df[col]
            dtype = series.dtype
            if isinstance(dtype, np.dtype) and dtype.kind in 'biufcO':
                col_values = series.to_numpy()
            else:
                col_values = False
            self._col_values[col] = col_values

        if col_values is False:
            return self._df.at[key]

        return col_values[self._row_of_ID[ID]]

def _amount(arr, bkgr, area):
    try:
        val = (np.mean(arr)-bkgr)*area
    except Exception as e:
        val = np.nan
    return val

def _mean_corrected(arr, bkgr):
    try:
        val = np.mean(arr)-bkgr
    except Exception as e:
        val = np.nan
    return val

def get_obj_size_metric(
        col_name, obj, isSegm3D, yx_pxl_to_um2, vox_to_fl_3D
    ):
    if col_name == 'cell_area_pxl':
        if isSegm3D:
            return np.count_nonzero(obj.image.max(axis=0))
        else:
            return obj.area
    elif col_name == 'cell_area_um2':
        if isSegm3D:
            return np.count_nonzero(obj.image.max(axis=0))*yx_pxl_to_um2
        else:
            return obj.area*yx_pxl_to_um2
    elif col_name == 'cell_vol_vox':
        if not hasattr(obj, 'vol_vox'):
            PhysicalSizeY = PhysicalSizeX = np.sqrt(yx_pxl_to_um2)
            vol_vox, vol_fl = cca_functions._calc_rot_vol(
                obj, PhysicalSizeY, PhysicalSizeX
            )
            obj.vol_vox, obj.vol_fl = vol_vox, vol_fl
        return obj.vol_vox
    elif col_name == 'cell_vol_fl':
        if not hasattr(obj, 'vol_fl'):
            PhysicalSizeY = PhysicalSizeX = np.sqrt(yx_pxl_to_um2)
            vol_vox, vol_fl = cca_functions._calc_rot_vol(
                obj, PhysicalSizeY, PhysicalSizeX
            )
            obj.vol_vox, obj.vol_fl = vol_vox, vol_fl
        return obj.vol_fl
    elif col_name == 'cell_vol_vox_3D':
        return obj.area
    elif col_name == 'cell_vol_fl_3D':
        return obj.area*vox_to_fl_3D

def get_zstack_projections(foregr_img):
    """Max and mean z-projections of a z-stack image. Pass the output as
    `projections` to `get_foregr_data` and `get_bkgr_data` to compute them
    only once per image."""
    projections = {
        'maxProj': foregr_img.max(axis=0),
        'meanProj': foregr_img.mean(axis=0)
    }
    return projections

def get_foregr_data(foregr_img, isSegm3D, z, projections=None):
    isZstack = foregr_img.ndim == 3
    foregr_data = {}
    if isSegm3D:
        foregr_data['3D'] = foregr_img

    if isZstack:
        if projections is None:
            projections = get_zstack_projections(foregr_img)
        foregr_data['maxProj'] = projections['maxProj']
        foregr_data['meanProj'] = projections['meanProj']
        foregr_data['zSlice'] = foregr_img[z]
    foregr_data[''] = foregr_img
    return foregr_data

def get_cell_volumes_areas(df):
    try:
        cell_vol_vox = df['cell_vol_vox'].to_list()
    except Exception as e:
        cell_vol_vox = [np.nan]*len(df)
    
    try:
        cell_vol_fl = df['cell_vol_fl'].to_list()
    except Exception as e:
        cell_vol_fl = [np.nan]*len(df)
    
    try:
        cell_vol_vox_3D = df['cell_vol_vox_3D'].to_list()
    except Exception as e:
        cell_vol_vox_3D = [np.nan]*len(df)
    
    try:
        cell_vol_fl_3D = df['cell_vol_fl_3D'].to_list()
    except Exception as e:
        cell_vol_fl_3D = [np.nan]*len(df)
    
    try:
        cell_area_pxl = df['cell_area_pxl'].to_list()
    except Exception as e:
        cell_area_pxl = [np.nan]*len(df)
    
    try:
        cell_area_um2 = df['cell_vol_fl_3D'].to_list()
    except Exception as e:
        cell_area_um2 = [np.nan]*len(df)
    
    items = (
        cell_vol_vox, cell_vol_fl, cell_vol_vox_3D, cell_vol_fl_3D,
        cell_area_pxl, cell_area_um2
    )
    return items

def _is_single_value_update_dtype(dtype):
    """True for numpy bool, integer and float16/32/64 dtypes (where
    `maybe_box_native(arr[i])` equals `arr.tolist()[i]`). Note that on
    Windows longdouble ('g') compares equal to float64 ('d')."""
    if not isinstance(dtype, np.dtype):
        return False

    if dtype.kind in 'biu':
        return True

    return dtype.kind == 'f' and dtype.char in 'efd'

# Columns read by `get_cell_volumes_areas`
_CELL_VOLUMES_AREAS_COLS = frozenset((
    'cell_vol_vox', 'cell_vol_fl', 'cell_vol_vox_3D', 'cell_vol_fl_3D',
    'cell_area_pxl', 'cell_area_um2'
))

class _MetricsValuesCache:
    """Keep up-to-date the output of `df.to_dict('list')` and of
    `get_cell_volumes_areas(df)` while `df` is modified only through
    `self.set_value` (i.e., `df.at[ID, col] = value`).

    Custom metrics need a snapshot of all the metrics of each object.
    Rebuilding the snapshot with `df.to_dict('list')` for every object
    and every custom metric scales quadratically with the number of
    objects and was the main bottleneck of the measurements.

    `df.to_dict('list')` converts each column independently, hence after
    writing a single value we only need to update that single value (or
    re-convert that single column if it is new or its dtype changed).
    The values returned by `get` are identical to calling
    `df.to_dict('list')` and `get_cell_volumes_areas(df)` at that moment.

    If the index or columns are not unique, or a new row is added,
    we fall back to rebuilding everything (same as the old behaviour).

    If `df` has longdouble (or clongdouble) columns, nothing is cached and
    every `get` calls `df.to_dict('list')` (same as the old behaviour).
    Where longdouble is 64-bit (e.g., Windows), pandas < 2 can merge
    (consolidate) longdouble and float64 columns in place when setting a
    value, changing the dtype of the columns that were not set.
    """
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self._built = False
        # Fast read-only `df.at` kept in sync by `set_value`
        self.df_reader = _DataFrameAtReader(df)
        if _has_longdouble_dtype(df.dtypes):
            self._disable_caching()

    def _disable_caching(self):
        self.df_reader = self.df
        self._built = True
        self._incremental = False

    def _build(self):
        df = self.df
        self._built = True
        if _has_longdouble_dtype(df.dtypes):
            self._disable_caching()
            return

        self._incremental = (
            _pd_maybe_box_native is not None
            and df.index.is_unique
            and df.columns.is_unique
        )
        if not self._incremental:
            return
        self._metrics_values = df.to_dict('list')
        self._volumes_areas = get_cell_volumes_areas(df)
        self._nrows = len(df.index)
        self._row_of_ID = {ID: row for row, ID in enumerate(df.index)}
        self._dtypes = df.dtypes.to_dict()

    def get(self):
        if not self._built:
            self._build()

        if not self._incremental:
            df = self.df
            return df.to_dict('list'), get_cell_volumes_areas(df)

        return self._metrics_values, self._volumes_areas

    def set_value(self, ID, col, value):
        df = self.df
        df.at[ID, col] = value
        if self.df_reader is df:
            # Caching is disabled
            return

        self.df_reader.invalidate(col)

        if not df.columns.is_unique:
            self._disable_caching()
            return

        col_dtype = df[col].dtype
        if _has_longdouble_dtype((col_dtype,)):
            self._disable_caching()
            return

        if not self._built or not self._incremental:
            return

        if len(df.index) != self._nrows:
            # New row was added --> rebuild everything
            self._build()
            return

        # Single values are updated only for bool, integer and float16/32/64
        # dtypes where the conversion done by `to_dict` is the same in every
        # pandas version (older versions use `Series.tolist`, which e.g.
        # does not convert complex and longdouble values). Other columns
        # (e.g., object) are always re-converted.
        is_single_value_update = (
            self._dtypes.get(col) is not None
            and self._dtypes[col] == col_dtype
            and _is_single_value_update_dtype(col_dtype)
        )
        if not is_single_value_update:
            # Convert only this column exactly like `df.to_dict('list')`.
            # Note that `df[[col]]` would consolidate `df` in place in
            # pandas < 2
            self._metrics_values[col] = (
                df[col].to_frame().to_dict('list')[col]
            )
            self._dtypes[col] = col_dtype
        else:
            row = self._row_of_ID[ID]
            self._metrics_values[col][row] = _pd_maybe_box_native(
                df[col].to_numpy()[row]
            )

        if col in _CELL_VOLUMES_AREAS_COLS:
            self._volumes_areas = get_cell_volumes_areas(df)

def get_bkgrVals(df, channel, how, ID, bkgr_type=None):
    try:
        if how:
            autoBkgr_col = f'{channel}_autoBkgr_bkgrVal_median_{how}'
        else:
            autoBkgr_col = f'{channel}_autoBkgr_bkgrVal_median'
        autoBkgrVal = df.at[ID, autoBkgr_col]
    except Exception as e:
        autoBkgrVal = np.nan
    
    try:
        if how:
            dataPrepBkgr_col = f'{channel}_dataPrepBkgr_bkgrVal_median_{how}'
        else:
            dataPrepBkgr_col = f'{channel}_dataPrepBkgr_bkgrVal_median'
        dataPrepBkgrVal = df.at[ID, dataPrepBkgr_col]
    except Exception as e:
        dataPrepBkgrVal = np.nan

    if bkgr_type is None:
        return autoBkgrVal, dataPrepBkgrVal
    
    if bkgr_type.find('dataPrep') != -1:
        return dataPrepBkgrVal
    else:
        return autoBkgrVal

def get_manualBkgr_bkgrVal(df, channel, how, ID):
    try:
        if how:
            bkgr_col = f'{channel}_manualBkgr_bkgrVal_mean_{how}'
        else:
            bkgr_col = f'{channel}_dataPrepBkgr_bkgrVal_mean'
        bkgrVal = df.at[ID, bkgr_col]
    except Exception as e:
        bkgrVal = np.nan
    return bkgrVal

def get_foregr_obj_array(foregr_arr, obj, isSegm3D, z_slice=None, how=None):
    if foregr_arr.ndim == 3 and isSegm3D:
        # 3D mask on 3D data
        return foregr_arr[obj.slice][obj.image], obj.area
    elif foregr_arr.ndim == 2 and isSegm3D:
        # 3D mask on 2D data
        use_proj = (
            z_slice is None or how is None or how != 'zSlice'
        )
        obj_slice = obj.slice[1:3]
        if use_proj:
            obj_image = obj.image.max(axis=0)
            obj_area = np.count_nonzero(obj_image)
            return foregr_arr[obj_slice][obj_image], obj_area
        else:
            min_z = obj.bbox[0]
            z_local = z_slice - min_z
            try:
                obj_image = obj.image[z_local]
                obj_area = np.count_nonzero(obj_image)
                return foregr_arr[obj_slice][obj_image], obj_area
            except Exception as err:
                return np.zeros(3), 0
    else:
        obj_foregr_values = foregr_arr[obj.slice][obj.image]
        return obj_foregr_values, obj.area

def _mask_0valued_pixels_from_alignment(bkgr_mask, frame_i, posData):
    if posData.loaded_shifts is None:
        # Not aligned --> there are no 0-valued pixels
        return bkgr_mask
    
    if posData.dataPrep_ROIcoords is not None:
        df_roi = posData.dataPrep_ROIcoords.loc[0]
        is_cropped = int(df_roi.at['cropped', 'value'])
        if is_cropped:
            # Do not mask 0valued pixels if image was cropped
            return bkgr_mask
    
    shifts = posData.loaded_shifts[frame_i]
    dy, dx = shifts
    if dy>0:
        bkgr_mask[..., :dy, :] = False
    elif dy<0:
        bkgr_mask[..., dy:, :] = False
    if dx>0:
        bkgr_mask[..., :dx] = False
    elif dx<0:
        bkgr_mask[..., dx:] = False
    
    return bkgr_mask

def _get_bkgr_archive_array(bkgr_archive, file, bkgr_archive_cache=None):
    """Return `bkgr_archive[file]`. Accessing a file of a `.npz` archive 
    reads and decompresses it every time --> if `bkgr_archive_cache` is 
    a dictionary, the loaded array is stored there and re-used (e.g., for 
    every frame of the same position)."""
    if bkgr_archive_cache is None:
        return bkgr_archive[file]
    
    key = (id(bkgr_archive), file)
    cached = bkgr_archive_cache.get(key)
    if cached is not None and cached[0] is bkgr_archive:
        return cached[1]
    
    bkgr_archive_data = bkgr_archive[file]
    bkgr_archive_cache[key] = (bkgr_archive, bkgr_archive_data)
    return bkgr_archive_data

def get_bkgr_data(
        foregr_img, posData, filename, frame_i, autoBkgr_mask, z,
        autoBkgr_mask_proj, dataPrepBkgrROI_mask, isSegm3D, lab,
        projections=None, bkgr_archive_cache=None, only_zslice=False
    ):
    """Get background data for each type of background and z-projection.

    Optional parameters (they do not change the output values)
    ----------------------------------------------------------
    projections : dict, optional
        Output of `get_zstack_projections(foregr_img)`. If None, the 
        projections are computed here.
    bkgr_archive_cache : dict, optional
        If not None, arrays loaded from the dataPrep background archive 
        are cached here (see `_get_bkgr_archive_array`).
    only_zslice : bool, optional
        If True, for z-stack data only the 'zSlice' entries are computed 
        (the others are left at their default values). Used when the 
        measurements are repeated for each z-slice.
    """
    isZstack = foregr_img.ndim == 3
    bkgr_data = {}
    
    if isZstack and projections is None and not only_zslice:
        projections = get_zstack_projections(foregr_img)

    """Auto Background"""
    bkgr_data['autoBkgr'] =  {
        '': 0, 'maxProj': 0, 'meanProj': 0, 'zSlice': 0, '3D': 0
    }
    if isZstack:
        if not only_zslice:
            if isSegm3D:
                autoBkr_3D = foregr_img[autoBkgr_mask]
                bkgr_data['autoBkgr']['3D'] = autoBkr_3D
            autoBkgr_maxP = projections['maxProj'][autoBkgr_mask_proj]
            autoBkgr_meanP = projections['meanProj'][autoBkgr_mask_proj]
            bkgr_data['autoBkgr']['maxProj'] = autoBkgr_maxP
            bkgr_data['autoBkgr']['meanProj'] = autoBkgr_meanP
        autoBkgr_zSlice = foregr_img[int(z)][autoBkgr_mask_proj]
        bkgr_data['autoBkgr']['zSlice'] = autoBkgr_zSlice
    else:
        autoBkgr_data = foregr_img[autoBkgr_mask]
        bkgr_data['autoBkgr'][''] = autoBkgr_data

    """DataPrep Background"""
    bkgr_archive = posData.fluo_bkgrData_dict[filename]
    bkgr_data['dataPrepBkgr'] =  {
        '': [], 'maxProj': [], 'meanProj': [], 'zSlice': [], '3D': []
    }
    dataPrepBkgr_present = False
    if bkgr_archive is not None:
        # Background data saved separately after cropping in dataprep
        for file in bkgr_archive.files:
            bkgrRoi_data = _get_bkgr_archive_array(
                bkgr_archive, file, bkgr_archive_cache=bkgr_archive_cache
            )
            if posData.SizeT > 1:
                bkgrRoi_data = bkgrRoi_data[frame_i]
            if isZstack:
                if not only_zslice:
                    bkgrRoi_maxP = bkgrRoi_data.max(axis=0)
                    bkgrRoi_meanP = bkgrRoi_data.mean(axis=0)
                bkgrRoi_zSlice = bkgrRoi_data[z]
                if isSegm3D:
                    bkgrRoi_3D = bkgrRoi_data
            else:
                bkgrRoi = bkgrRoi_data  
            dataPrepBkgr_present = True       
    elif dataPrepBkgrROI_mask is not None:
        # Get background data from the bkgr ROI mask
        dataPrepBkgrROI_mask = np.logical_and(dataPrepBkgrROI_mask, lab==0)
        if isZstack:
            if isSegm3D:
                if not only_zslice:
                    bkgrRoi_3D = foregr_img[dataPrepBkgrROI_mask]
                dataPrepBkgrROI_mask_2D = dataPrepBkgrROI_mask[0]
            else:
                dataPrepBkgrROI_mask_2D = dataPrepBkgrROI_mask
            if not only_zslice:
                bkgrRoi_maxP = projections['maxProj'][dataPrepBkgrROI_mask_2D]
                bkgrRoi_meanP = (
                    projections['meanProj'][dataPrepBkgrROI_mask_2D]
                )
            bkgrRoi_zSlice = foregr_img[z][dataPrepBkgrROI_mask_2D]      
        else:
            bkgrRoi = foregr_img[dataPrepBkgrROI_mask]
        dataPrepBkgr_present = True 
    
    if isZstack and dataPrepBkgr_present:
        # Note: we do not try to exclude 0-valued pixels, see issue #285
        if not only_zslice:
            bkgr_data['dataPrepBkgr']['maxProj'].extend(bkgrRoi_maxP)
            bkgr_data['dataPrepBkgr']['meanProj'].extend(bkgrRoi_meanP)
        bkgr_data['dataPrepBkgr']['zSlice'].extend(bkgrRoi_zSlice)
        if isSegm3D and not only_zslice:
            bkgr_data['dataPrepBkgr']['3D'].extend(bkgrRoi_3D)
    elif dataPrepBkgr_present:
        bkgr_data['dataPrepBkgr'][''].extend(bkgrRoi)
    
    return bkgr_data
            

def standard_metrics_func():
    metrics_func = {
        'sum': lambda arr: _try_metric_func(np.sum, arr),
        'amount_autoBkgr': lambda arr, bkgr, area: _amount(arr, bkgr, area),
        'amount_dataPrepBkgr': lambda arr, bkgr, area: _amount(arr, bkgr, area),
        'amount_manualBkgr': lambda arr, bkgr, area: _amount(arr, bkgr, area),
        'mean_manualBkgr': lambda arr, bkgr, area: _mean_corrected(arr, bkgr),
        'mean': lambda arr: _try_metric_func(np.mean, arr),
        'median': lambda arr: _try_metric_func(np.median, arr),
        'min': lambda arr: _try_metric_func(np.min, arr),
        'max': lambda arr: _try_metric_func(np.max, arr),
        'q25': _make_quantile_func(0.25),
        'q75': _make_quantile_func(0.75),
        'q05': _make_quantile_func(0.05),
        'q95': _make_quantile_func(0.95)
    }
    all_metrics_names = list(_get_metrics_names().keys())

    bkgr_val_names = tuple(_get_bkgr_val_names().keys())
    all_metrics_names.extend(bkgr_val_names)

    return metrics_func, all_metrics_names

def add_metrics_instructions():
    url = 'https://github.com/SchmollerLab/Cell_ACDC/issues'
    href = f'<a href="{url}">here</a>'
    rp_url = f'https://scikit-image.org/docs/stable/api/skimage.measure.html#skimage.measure.regionprops'
    rp_href = f'<a href="{rp_url}">skimage.measure.regionproperties</a>'
    def_sh = html_utils.def_sh
    CV_sh = html_utils.CV_sh
    open_par_sh = html_utils.open_par_sh
    close_par_sh = html_utils.close_par_sh
    if_sh = html_utils.if_sh
    elif_sh = html_utils.elif_sh
    equal_sh = html_utils.equal_sh
    np_mean_sh = html_utils.np_mean_sh
    np_std_sh = html_utils.np_std_sh
    return_sh = html_utils.return_sh
    is_not_sh = html_utils.is_not_sh
    args_sh = html_utils.span(
        'signal, autoBkgr, dataPrepBkgr, objectRp, correct_with_bkgr=False, '
        'which_bkgr="auto"', color=html_utils.kwargs_color
    )
    s = html_utils.paragraph(f"""
    To add custom metrics to the <code>acdc_output.csv</code>
    file you need to <b>create a python script and save it into the
    following folder</b>
    <code>{acdc_metrics_path}</code><br><br>
    Name the file with the name of the column you want to add. Inside the
    file, create a <b>function with the same name of the file</b>
    similar to the example below:<br><br>
    Pseudo-code:
    <pre><code>
    {def_sh} {CV_sh}{open_par_sh}{args_sh}{close_par_sh}:<br>
        {if_sh} correct_with_bkgr:<br>
            {if_sh} which_bkgr {equal_sh}{equal_sh} 'auto':<br>
                signal {equal_sh} signal - autoBkgr<br>
            {elif_sh} dataPrepBkgr {is_not_sh} None:<br>
                signal {equal_sh} signal - dataPrepBkgr<br>

        <i># Here goes your custom metric computation</i><br>
        CV = {np_std_sh}(signal)/{np_mean_sh}(signal)<br>

        {return_sh} CV
    </code></pre>
    where <code>signal</code> is a vector contaning the fluorescence intesities 
    from the segmented object, <code>autoBkgr</code> is the median of the 
    background intensities (all the pixels outside of the objects), 
    <code>dataPrepBkgr</code> is the median of the pixels inside the 
    background ROI drawn in the data prep step, and <code>objectRp</code> 
    are the region properties of the segmented object computed with 
    the function <code>{rp_href}</code>.<br><br>
    Have a look at the <code>combine_metrics_example.py</code> file (click on "Show example..." below)
    for a full example.<br><br>
    <i>If it doesn't work, please report the issue {href} with the
    code you wrote. Thanks.</i>
    """)
    return s

def _get_combine_metrics_examples_list():
    examples = [
        """
        <code>concentration = _amount_autoBkgr/cell_vol_fl</code><br><br>
        --> <b>for each channel</b> create a new column with the name
        <code>channel_name_concentration</code><br>
        with the result of the division between <code>_amount_autoBkgr</code> and
        <code>cell_vol_fl</code><br><br>.
        """,
        """
        <code>autofluo_corrected_mean = _mean-channel_1_mean</code><br><br>
        --> <b>for each channel</b> create a new column with the name
        <code>channel_autofluo_corrected_mean</code><br>
        with the result of the subtraction between each channel
        signal's mean and the channel_1 signal's mean<br><br>.
        """,
        """
        <code>amount = channel_1_mean-channel_1_autoBkgr_bkgrVal_median</code><br><br>
        --> Create a <b>single new column</b> with the name
        <code>channel_1_amount</code><br>
        with the result of the subtraction between the channel_1 signal's mean
        and the channel_1 background's intensities median<br><br>.
        """,
        """
        <code>ch1_minus_ch2_mean = channel_1_mean-channel_2_mean</code><br><br>
        --> Create a <b>single new column</b> with the name
        <code>ch1_minus_ch2_mean</code><br>
        with the result of the subtraction between the channel_1 signal's mean
        and the channel_2 signal's mean.
        """
    ]
    return examples

def get_combine_metrics_help_txt():
    pandas_eval_url = 'https://pandas.pydata.org/docs/reference/api/pandas.eval.html'
    examples = _get_combine_metrics_examples_list()
    txt = html_utils.paragraph(f"""
        This dialog allows you to write an equation that will be used to
        <b>combine multiple measurements</b>.<br><br>

        To <b>add a measurement</b> to the equation <b>double-click</b> on
        any of the available measurements in the list.<br><br>
        Use <b>Search measurement</b> to filter inputs with the same
        case-insensitive fuzzy search as measurement processing.
        Search applies to every displayed table, highlights matching names,
        and expands their parent groups. Clearing it restores the tree.<br><br>

        To <b>add a mathematical operator</b> click on any
        of the tool buttons.<br><br>

        <b>Write a name</b> for the resulting measurement in the
        "New measurement name" field.<br>
        This field <b>cannot be left empty</b>.<br><br>

        This name will be used as the <b>name of a new column</b>
        in the <code>acdc_output.csv</code> file.<br>
        This column will contain the resulting measurement.<br><br>

        Once you wrote the name and the equation you need to <b>test it</b> by
        clicking on the "Test equation" button.<br>
        This evaluates equations on loaded tables, or on sample rows when
        defining a reusable measurement.<br>
        Inputs for measurements not yet calculated are random numerical
        values. The preview shows the inputs and result below the button.<br>
        <b>Carefully inspect the output</b>, as it could contain an error.<br>
        If there is no error, <b>check that the result is as expected</b>.<br><br>

        Once you are happy with the test, click the "Ok" button.<br><br>

        If you need to calculate the <b>same measurement for each one of the
        channels</b><br>
        select the measurements from the "All channels measurements"
        item in the list.<br><br>

        You can add measurements specific for one channel or all channels
        measurements to the same equation<br>
        (e.g., if you need to divide a quantity of each channel
        with a specific channel measurement).<br><br>

        If you select any of the all channels measurement, Cell-ACDC will
        create <b>one column for each channel</b>.<br>
        The new columns will start with the channel name followed by the
        new measurement name.<br><br>

        Note that you can <b>manually edit the equation</b>, for example, if you
        need a mathematical operator<br>
        that is not available with the buttons.<br><br>

        Cell-ACDC uses the <b>Python package <code>pandas</code></b> to evaluate
        the expression.<br>
        The formula editor validates measurement expressions with pandas,
        rather than SymPy, so validation matches evaluation.<br><br>

        Inputs are grouped as <b>numerical</b> or <b>categorical</b>.
        Boolean, string and pandas category columns appear under categorical
        inputs when a table is available.<br>
        Numerical inputs support arithmetic, for example
        <code>GFP_mean / 2</code>.
        Categorical inputs support comparisons, for example
        <code>cell_cycle_stage == "G1"</code>.<br>
        Use the <b>Comparisons / logic</b> buttons to insert equality,
        inequality, ordered comparisons, AND, OR, NOT, or boolean values
        at the cursor. Enter text categories in quotes, for example
        <code>"G1"</code>. Ordered comparisons require numerical or
        ordered inputs.<br>
        Combine conditions with parentheses and <code>&amp;</code> (and)
        or <code>|</code> (or), for example
        <code>(cell_cycle_stage == "G1") &amp; (GFP_mean > 10)</code>.<br>
        In the Measurements viewer, the <code>any(...)</code> and
        <code>all(...)</code> functions reduce a condition across all rows for
        each cell and repeat the result on that cell's rows. Time point
        identifiers are available there as boolean
        <code>timepoint_&lt;name&gt;</code> inputs, true only on rows where
        that time point is marked and false elsewhere.<br>
        In the multi-table dialog, append the table suffix to input names,
        for example <code>cell_cycle_stage_table1 == "G1"</code>.<br>
        Names containing spaces or punctuation must be enclosed in backticks;
        double-clicking an input adds these automatically.<br>
        Edits to either the equation or its name require a new successful
        test before saving.<br><br>
        You can <b>read more</b> about it
        {html_utils.href_tag('here', pandas_eval_url)}<br><br>

        The equations will be <b>saved</b> to both the loaded
        </b>Position folder</b><br>
        (file that ends with <code>custom_combine_metrics.ini</code>)
        and the following path:<br><br>
        <code>{combine_metrics_ini_path}</code><br><br>

        Examples:
        {html_utils.to_list(examples)}
    """)
    return txt

def add_concentration_metrics(df, concentration_metrics_params):
    for col, (func_name, how) in concentration_metrics_params.items():
        idx = col.find('_from_vol_')
        amount_col = col[:idx]
        amount_col = amount_col.replace('concentration_', 'amount_')
        if how:
            amount_col = f'{amount_col}_{how}'

        if col.find('from_vol_vox') != -1:
            try:
                if how == '3D':
                    cell_vol_values = df['cell_vol_vox_3D']
                else:
                    cell_vol_values = df['cell_vol_vox']
                concentration_values = df[amount_col]/cell_vol_values
            except Exception as e:
                concentration_values = np.nan
            df[col] = concentration_values
        elif col.find('from_vol_fl') != -1:
            try:
                if how == '3D':
                    cell_vol_values = df['cell_vol_fl_3D']
                else:
                    cell_vol_values = df['cell_vol_fl']
                concentration_values = df[amount_col]/cell_vol_values
            except Exception as e:
                concentration_values = np.nan
            df[col] = concentration_values
    return df

def add_size_metrics(
        df, rp, size_metrics_to_save, isSegm3D, yx_pxl_to_um2, vox_to_fl_3D, 
        calc_size_for_each_zslice=False
    ):
    # Nothing reads `df` in this function --> assignments can be batched
    writer = _BatchedAtWriter.create(df, [obj.label for obj in rp])
    if writer is None:
        def set_value(ID, col, value):
            df.at[ID, col] = value
    else:
        set_value = writer.set

    # "Calculate for each z-slice" (3D objects): area of the selected units
    zslice_cols = []
    if calc_size_for_each_zslice and isSegm3D:
        zslice_cols = [
            col for col in ('cell_area_pxl', 'cell_area_um2')
            if col in size_metrics_to_save
        ]

    try:
        for o, obj in enumerate(tqdm(rp, ncols=100, leave=False)):
            for col in size_metrics_to_save:
                val = get_obj_size_metric(
                    col, obj, isSegm3D, yx_pxl_to_um2, vox_to_fl_3D
                )
                set_value(obj.label, col, val)

            if not zslice_cols:
                continue

            z0 = obj.bbox[0]
            for local_z, obj_img_z in enumerate(obj.image):
                z_slice = z0 + local_z
                area_pxl_z = np.count_nonzero(obj_img_z)
                if 'cell_area_pxl' in zslice_cols:
                    area_pxl_zslice_col = f'cell_area_pxl_zslice{z_slice}'
                    set_value(obj.label, area_pxl_zslice_col, area_pxl_z)

                if 'cell_area_um2' in zslice_cols:
                    area_um2_z = area_pxl_z*yx_pxl_to_um2
                    area_um2_zslice_col = f'cell_area_um2_zslice{z_slice}'
                    set_value(obj.label, area_um2_zslice_col, area_um2_z)
    finally:
        # Apply the assignments done so far also if an exception was raised
        if writer is not None:
            writer.flush()
    return df

def add_ch_indipend_custom_metrics(
        df: pd.DataFrame, 
        rp, all_channels_foregr_data, 
        ch_indipend_custom_func_params,
        isSegm3D, lab, all_channels_foregr_imgs, 
        all_channels_z_slices=None, 
        text_to_append_to_col='',
        customMetricsCritical=None
    ):
    if not ch_indipend_custom_func_params:
        return df

    metrics_values_cache = _MetricsValuesCache(df)
    for o, obj in enumerate(tqdm(rp, ncols=100, leave=False)):
        ID = obj.label
        for col, (custom_func, how) in ch_indipend_custom_func_params.items():
            all_channels_obj_intens = {}
            all_channels_autoBkgr = {}
            all_channels_dataPrepBkgr = {}
            for channel, foregr_data in all_channels_foregr_data.items():
                if all_channels_z_slices is not None:
                    z_slice = all_channels_z_slices[channel]
                else:
                    z_slice = None
                foregr_arr = foregr_data.get(how)
                if foregr_arr is None:
                    continue

                foregr_obj_arr, obj_area = get_foregr_obj_array(
                    foregr_arr, obj, isSegm3D, z_slice=z_slice, how=how
                )

                autoBkgrVal, dataPrepBkgrVal = get_bkgrVals(
                    metrics_values_cache.df_reader, channel, how, ID
                )

                all_channels_obj_intens[channel] = foregr_obj_arr
                all_channels_autoBkgr[channel] = autoBkgrVal
                all_channels_dataPrepBkgr[channel] = dataPrepBkgrVal

            metrics_values, items = metrics_values_cache.get()
            (cell_vols_vox, cell_vols_fl, cell_vols_vox_3D, cell_vols_fl_3D,
            cell_areas_pxl, cell_areas_um2) = items
            custom_error, custom_val, custom_col_name = (
                get_ch_indipend_custom_metric_value(
                    custom_func, 
                    all_channels_obj_intens, 
                    all_channels_autoBkgr, 
                    all_channels_dataPrepBkgr, 
                    obj, o, 
                    metrics_values, 
                    cell_vols_vox, cell_vols_fl, cell_areas_pxl, 
                    cell_areas_um2, 
                    all_channels_foregr_imgs, 
                    lab, 
                    isSegm3D, 
                    col,
                    cell_vols_vox_3D=cell_vols_vox_3D, 
                    cell_vols_fl_3D=cell_vols_fl_3D
                )
            )
            if custom_col_name is None:
                metrics_values_cache.set_value(
                    ID, f'{col}{text_to_append_to_col}', custom_val
                )
            else:
                for custom_col, value in zip(custom_col_name, custom_val):
                    metrics_values_cache.set_value(
                        ID, f'{custom_col}{text_to_append_to_col}', value
                    )

            if customMetricsCritical is not None and custom_error:
                customMetricsCritical.emit(custom_error, col)

    return df


def add_custom_metrics(
        df: pd.DataFrame, 
        rp, channel, foregr_data, custom_metrics_params,
        isSegm3D, lab, foregr_img, other_channels_foregr_imgs, 
        z_slice=None, text_to_append_to_col='',
        customMetricsCritical=None
    ):
    if not custom_metrics_params:
        return df

    metrics_values_cache = _MetricsValuesCache(df)
    for o, obj in enumerate(tqdm(rp, ncols=100, leave=False)):
        for col, (custom_func, how) in custom_metrics_params.items():
            foregr_arr = foregr_data.get(how)
            if foregr_arr is None:
                continue

            foregr_obj_arr, obj_area = get_foregr_obj_array(
                foregr_arr, obj, isSegm3D, z_slice=z_slice, how=how
            )
            ID = obj.label
            autoBkgrVal, dataPrepBkgrVal = get_bkgrVals(
                metrics_values_cache.df_reader, channel, how, ID
            )
            metrics_values, items = metrics_values_cache.get()
            (cell_vols_vox, cell_vols_fl, cell_vols_vox_3D, cell_vols_fl_3D,
            cell_areas_pxl, cell_areas_um2) = items
            custom_error, custom_val, custom_col_name = get_custom_metric_value(
                custom_func, foregr_obj_arr, autoBkgrVal, dataPrepBkgrVal, obj,
                o, metrics_values, cell_vols_vox, cell_vols_fl, cell_areas_pxl, 
                cell_areas_um2, foregr_img, lab, isSegm3D, 
                other_channels_foregr_imgs, col,
                cell_vols_vox_3D=cell_vols_vox_3D, 
                cell_vols_fl_3D=cell_vols_fl_3D
            )
            if custom_col_name is None:
                metrics_values_cache.set_value(
                    ID, f'{col}{text_to_append_to_col}', custom_val
                )
            else:
                for custom_col, value in zip(custom_col_name, custom_val):
                    metrics_values_cache.set_value(
                        ID, f'{custom_col}{text_to_append_to_col}', value
                    )
                    
            if customMetricsCritical is not None and custom_error:
                customMetricsCritical.emit(custom_error, col)
    
    return df

def add_foregr_standard_metrics(
        df, rp, channel, foregr_data, 
        foregr_metrics_params, 
        metrics_func, isSegm3D, 
        lab, foregr_img, 
        z_slice=None, 
        manualBackgrRp=None, 
        customMetricsCritical=None,
        text_to_append_to_col=''
    ):
    if manualBackgrRp is not None:
        manualBackgrRp = {obj.label for obj in manualBackgrRp}
    custom_errors = ''

    # The only columns read in the loop below are the background values
    # --> if they are not written in the loop we can batch the assignments
    # and read the background values with the faster `_DataFrameAtReader`
    read_cols = set()
    written_cols = set()
    quantiles_qs = {}
    for col, (func_name, how) in foregr_metrics_params.items():
        written_cols.add(f'{col}{text_to_append_to_col}')
        read_cols.update(_get_bkgr_vals_colnames(channel, how))
        q = _get_func_quantile_q(metrics_func.get(func_name))
        if q is not None:
            quantiles_qs.setdefault(how, []).append(q)

    writer = None
    if read_cols.isdisjoint(written_cols):
        writer = _BatchedAtWriter.create(df, [obj.label for obj in rp])

    if writer is None:
        df_reader = df
        def set_value(ID, col, value):
            df.at[ID, col] = value
    else:
        df_reader = _DataFrameAtReader(df)
        set_value = writer.set

    try:
        # Iterate objects and compute foreground metrics
        for o, obj in enumerate(tqdm(rp, ncols=100, leave=False)):
            # Object's intensities and quantiles are computed only once
            # per `how` instead of once per metric
            obj_arrays = {}
            obj_quantiles = {}
            for col, (func_name, how) in foregr_metrics_params.items():
                func_name, how = foregr_metrics_params[col]
                foregr_arr = foregr_data.get(how)
                if foregr_arr is None:
                    continue

                obj_array_area = obj_arrays.get(how)
                if obj_array_area is None:
                    obj_array_area = get_foregr_obj_array(
                        foregr_arr, obj, isSegm3D, z_slice=z_slice, how=how
                    )
                    obj_arrays[how] = obj_array_area
                foregr_obj_arr, obj_area = obj_array_area
                is_manual_bkgr_metric = func_name.find('manualBkgr') != -1
                is_amount_metric = func_name.find('amount_') != -1
                if is_amount_metric and not is_manual_bkgr_metric:
                    bkgr_type = func_name[len('amount_'):]
                    try:
                        bkgr_val = get_bkgrVals(
                            df_reader, channel, how, obj.label,
                            bkgr_type=bkgr_type
                        )
                        func = metrics_func[func_name]
                        val = func(foregr_obj_arr, bkgr_val, obj_area)
                    except Exception as e:
                        val = np.nan
                elif is_manual_bkgr_metric:
                    bkgr_val = get_manualBkgr_bkgrVal(
                        df_reader, channel, how, obj.label
                    )
                    func = metrics_func[func_name]
                    val = func(foregr_obj_arr, bkgr_val, obj_area)
                else:
                    func = metrics_func[func_name]
                    val = _call_metric_func_cached_quantiles(
                        func, foregr_obj_arr, how, obj_quantiles,
                        quantiles_qs
                    )
                set_value(obj.label, f'{col}{text_to_append_to_col}', val)
    finally:
        # Apply the assignments done so far also if an exception was raised
        if writer is not None:
            writer.flush()
    return df

def _get_bkgr_vals_colnames(channel, how):
    """Columns read by `get_bkgrVals` and `get_manualBkgr_bkgrVal`"""
    if how:
        return (
            f'{channel}_autoBkgr_bkgrVal_median_{how}',
            f'{channel}_dataPrepBkgr_bkgrVal_median_{how}',
            f'{channel}_manualBkgr_bkgrVal_mean_{how}'
        )
    else:
        return (
            f'{channel}_autoBkgr_bkgrVal_median',
            f'{channel}_dataPrepBkgr_bkgrVal_median',
            f'{channel}_dataPrepBkgr_bkgrVal_mean'
        )

def _call_metric_func_cached_quantiles(
        func, arr, cache_key, quantiles_cache, quantiles_qs
    ):
    """Return `func(arr)`. If `func` is a quantile function, all the
    quantiles in `quantiles_qs[cache_key]` are computed at once and
    stored in `quantiles_cache[cache_key]` (see `_multi_quantile`)
    """
    q = _get_func_quantile_q(func)
    if q is None:
        return func(arr)

    if cache_key not in quantiles_cache:
        quantiles_cache[cache_key] = _multi_quantile(
            arr, quantiles_qs.get(cache_key, [])
        )

    quantiles = quantiles_cache[cache_key]
    if quantiles is None or q not in quantiles:
        return func(arr)

    return quantiles[q]

def add_bkgr_values(
        df, bkgr_data, bkgr_metrics_params, metrics_func, 
        manualBackgrRp=None, foregr_data=None, 
        text_to_append_to_col=''
    ):
    # Quantiles of the same background array are computed at once
    quantiles_qs = {}
    for col, (bkgr_type, func_name, how) in bkgr_metrics_params.items():
        if bkgr_type == 'manualBkgr':
            continue
        q = _get_func_quantile_q(metrics_func.get(func_name))
        if q is not None:
            quantiles_qs.setdefault((bkgr_type, how), []).append(q)
    quantiles_cache = {}

    # Compute background values
    for col, (bkgr_type, func_name, how) in bkgr_metrics_params.items():
        bkgr_func = metrics_func[func_name]
        if bkgr_type == 'manualBkgr':
            add_manual_bkgr_values(
                manualBackgrRp, foregr_data, df, col, how, bkgr_func
            )
            continue
        bkgr_arr = bkgr_data[bkgr_type].get(how)
        if bkgr_arr is None:
            continue

        bkgr_val = _call_metric_func_cached_quantiles(
            bkgr_func, bkgr_arr, (bkgr_type, how), quantiles_cache,
            quantiles_qs
        )
        df[f'{col}{text_to_append_to_col}'] = bkgr_val
    return df

def add_manual_bkgr_values(manualBackgrRp, foregr_data, df, col, how, bkgr_func):
    if manualBackgrRp is None:
        return
    if foregr_data is None:
        return
    
    foregr_img = foregr_data.get(how)
    if foregr_img is None:
        return
    
    for obj in manualBackgrRp:
        bkgr_obj_arr = foregr_img[obj.slice][obj.image]
        bkgr_val = bkgr_func(bkgr_obj_arr)
        df.at[obj.label, col] = bkgr_val

def add_regionprops_metrics(df, lab, regionprops_to_save, logger_func=None):
    if not regionprops_to_save:
        return df, []

    if 'label' not in regionprops_to_save:
        regionprops_to_save = ('label', *regionprops_to_save)

    rp_table, rp_errors = regionprops_table(
        lab, regionprops_to_save, logger_func=logger_func
    )

    df_rp = pd.DataFrame(rp_table).set_index('label')
    df_rp.index.name = 'Cell_ID'

    # Drop regionprops that were already calculated in a prev session
    df = df.drop(columns=df_rp.columns, errors='ignore')
    # Multi-valued props are saved as '<prop>-<i>' columns --> drop the
    # placeholder column with the bare name (all zeros) of older tables
    expanded_props = [
        prop for prop in regionprops_to_save
        if prop not in df_rp.columns
        and any(col.startswith(f'{prop}-') for col in df_rp.columns)
    ]
    df = df.drop(columns=expanded_props, errors='ignore')
    df = df.join(df_rp)
    return df, rp_errors

def get_custom_metric_value(
        custom_func, foregr_obj_arr, autoBkgrVal, dataPrepBkgrVal, obj,
        i, metrics_values, cell_vols_vox, cell_vols_fl, cell_areas_pxl, 
        cell_areas_um2, foregr_img, lab, isSegm3D, 
        other_channels_foregr_imgs: Dict[str, np.ndarray], col_name,
        cell_vols_vox_3D=None, 
        cell_vols_fl_3D=None
    ):
    base_args = (foregr_obj_arr, autoBkgrVal, dataPrepBkgrVal)
    
    metrics_obj = {key:mm[i] for key, mm in metrics_values.items()}
    metrics_obj['cell_vol_vox'] = cell_vols_vox[i]
    metrics_obj['cell_vol_fl'] = cell_vols_fl[i]
    metrics_obj['cell_area_pxl'] = cell_areas_pxl[i]
    metrics_obj['cell_area_um2'] = cell_areas_um2[i]
    if isSegm3D and cell_vols_vox_3D is not None and cell_vols_fl_3D is not None:
        metrics_obj['cell_vol_vox_3D'] = cell_vols_vox_3D[i]
        metrics_obj['cell_vol_fl_3D'] = cell_vols_fl_3D[i]
    
    additional_args_kwargs = (
        ((), {}),
        ((obj,), {}), 
        ((obj, metrics_obj), {}),
        ((obj, metrics_obj, foregr_img, lab), {'isSegm3D': isSegm3D}),
    )    
    error = None
    for args, kwargs in additional_args_kwargs:
        try:
            custom_val = custom_func(*base_args, *args, **kwargs)
            return '', custom_val, None
        except TypeError as err:
            if 'required positional arguments' in str(err):
                continue
        except Exception as error:
            return traceback.format_exc(), np.nan, None
    
    # Test if custom metric function requires the other channels images
    custom_vals_vs_other_ch = []
    col_names = []
    for other_channel, other_ch_img in other_channels_foregr_imgs.items():
        other_channel_foregr_img = {other_channel: other_ch_img}
        try:
            custom_val = custom_func(
                *base_args, obj, metrics_obj, foregr_img, lab, 
                other_channel_foregr_img, isSegm3D=isSegm3D
            )
            custom_vals_vs_other_ch.append(custom_val)
            col_names.append(f'{col_name}_vs_{other_channel}')
        except Exception as error:
            return traceback.format_exc(), np.nan, None
    
    return '', custom_vals_vs_other_ch, col_names

def get_ch_indipend_custom_metric_value(
        custom_func, 
        all_channels_obj_intens, 
        all_channels_autoBkgr, 
        all_channels_dataPrepBkgr, 
        obj, i, 
        metrics_values, cell_vols_vox, cell_vols_fl, cell_areas_pxl, 
        cell_areas_um2, 
        all_channels_foregr_imgs, 
        lab, 
        isSegm3D, 
        col_name,
        cell_vols_vox_3D=None, 
        cell_vols_fl_3D=None
    ):
    base_args = (
        all_channels_obj_intens, 
        all_channels_autoBkgr, 
        all_channels_dataPrepBkgr
    )
    
    metrics_obj = {key:mm[i] for key, mm in metrics_values.items()}
    metrics_obj['cell_vol_vox'] = cell_vols_vox[i]
    metrics_obj['cell_vol_fl'] = cell_vols_fl[i]
    metrics_obj['cell_area_pxl'] = cell_areas_pxl[i]
    metrics_obj['cell_area_um2'] = cell_areas_um2[i]
    if isSegm3D and cell_vols_vox_3D is not None and cell_vols_fl_3D is not None:
        metrics_obj['cell_vol_vox_3D'] = cell_vols_vox_3D[i]
        metrics_obj['cell_vol_fl_3D'] = cell_vols_fl_3D[i]

    additional_args_kwargs = (
        ((), {}),
        ((obj,), {}), 
        ((obj, metrics_obj), {}),
        ((obj, metrics_obj, all_channels_foregr_imgs, lab), {'isSegm3D': isSegm3D}),
    )    
    traceback_text = None
    for args, kwargs in additional_args_kwargs:
        try:
            custom_val = custom_func(*base_args, *args, **kwargs)
            return '', custom_val, None
        except TypeError as err:
            if 'required positional arguments' in str(err):
                continue
        except Exception as error:
            traceback_text = traceback.format_exc()
    
    return traceback_text, np.nan, None

def get_channel_indipend_custom_metrics_params(
        ch_indipend_custom_func_dict, ch_indipend_custom_metric_cols
    ):
    custom_metrics_params = {}
    
    for col in ch_indipend_custom_metric_cols:
        for metric, custom_func in ch_indipend_custom_func_dict.items():
            custom_pattern = (
                rf'({metric})_?({HOW_3D_TO_2D_REGEX_PATTERN})?$'
            )
            m = re.findall(custom_pattern, col)
            if m:
                # Metric is a standard metric 
                func_name, how = m[0]
                custom_metrics_params[col] = (custom_func, how)
                break
    
    return custom_metrics_params

def get_metrics_params(all_channels_metrics, metrics_func, custom_func_dict):
    channel_names = list(all_channels_metrics.keys())
    bkgr_metrics_params = {ch:{} for ch in channel_names}
    foregr_metrics_params = {ch:{} for ch in channel_names}
    concentration_metrics_params = {}
    custom_metrics_params = {ch:{} for ch in channel_names}
    az = r'[A-Za-z0-9]'
    bkgrVal_pattern = fr'_({az}+)_bkgrVal_({az}+)_?({az}*)$'

    for channel_name, columns in all_channels_metrics.items():
        for col in columns:
            m = re.findall(bkgrVal_pattern, col)
            if m:
                # The metric is a bkgrVal metric
                bkgr_type, func_name, how = m[0]
                bkgr_metrics_params[channel_name][col] = (
                    bkgr_type, func_name, how
                )
                continue
            
            is_standard_foregr = False
            for metric in metrics_func:
                foregr_pattern = (
                    rf'{channel_name}_({metric})_?({HOW_3D_TO_2D_REGEX_PATTERN})?$'
                )
                m = re.findall(foregr_pattern, col)
                if m:
                    # Metric is a standard metric 
                    func_name, how = m[0]
                    foregr_metrics_params[channel_name][col] = (func_name, how)
                    is_standard_foregr = True
                    break
            
            if is_standard_foregr:
                continue

            # Metric is concentration
            conc_pattern = rf'concentration_{az}+_from_vol_[a-z]+'
            conc_metric_pattern = (
                rf'{channel_name}_({conc_pattern})_?({HOW_3D_TO_2D_REGEX_PATTERN})?$'
            )
            m = re.findall(conc_metric_pattern, col)
            if m:
                func_name, how = m[0]
                concentration_metrics_params[col] = (func_name, how)
                continue

            for metric, custom_func in custom_func_dict.items():
                custom_pattern = (
                    rf'^{re.escape(channel_name)}_({re.escape(metric)})'
                    rf'_?({HOW_3D_TO_2D_REGEX_PATTERN})?$'
                )
                m = re.findall(custom_pattern, col)
                if m:
                    # Metric is a standard metric 
                    func_name, how = m[0]
                    custom_metrics_params[channel_name][col] = (custom_func, how)
                    break
    
    params = (
        bkgr_metrics_params, foregr_metrics_params, 
        concentration_metrics_params, custom_metrics_params
    )
    return params

_HOW_3D_TO_2D_SUFFIXES = ('', '_maxProj', '_meanProj', '_zSlice', '_3D')
_CHANNEL_ZSLICE_COL_PATTERN = re.compile(r'^(.+_zSlice)\d+$')
_SIZE_ZSLICE_COL_PATTERN = re.compile(r'^(cell_area_(?:pxl|um2))_zslice\d+$')
_REGIONPROP_COL_PATTERN = re.compile(r'^(.+?)(?:-\d+)+$')

def unselected_measurement_columns(
        colnames, channels, selected_cols, other_measurement_cols=(),
        zslice_channels=(), calc_size_for_each_zslice=False
    ):
    """Return the measurement columns of `colnames` that are not selected.

    A column is a measurement if it is one of the measurements that can be
    selected in the "Set measurements" dialog (`dialogs_set_measurements.SetMeasurementsDialog`)
    or one of their expansions:

    * standard, background and custom (`acdc_metrics_path`) metrics of
      every channel in `channels` (with any 3D->2D suffix, any
      ``_vs_<channel>`` suffix of custom metrics and the z-slice index of
      "Calculate for each z-slice", e.g. ``GFP_mean_zSlice2``, also after
      the ``_vs_<channel>`` suffix, e.g. ``GFP_custom_zSlice_vs_mCherry2``)
    * size metrics (also ``cell_area_<pxl|um2>_zslice<N>``), region properties
      (also the ``<prop>-<i>-<j>`` columns of multi-valued properties) and
      channel independent custom metrics (with any 3D->2D suffix)
    * any name in `other_measurement_cols` (e.g. combined measurements)

    Every other column (cell cycle annotations, custom annotations, metadata,
    columns added by other tools) is never returned.

    Parameters
    ----------
    colnames : iterable of str
        Columns to check (e.g., the columns of an existing acdc_output table).
    channels : iterable of str
        All channel names that can appear in channel measurements.
    selected_cols : iterable of str
        Names of the selected measurements (as in the dialog).
    other_measurement_cols : iterable of str, optional
        Additional measurement names, e.g., combined measurements.
    zslice_channels : iterable of str, optional
        Channels with "Calculate for each z-slice" requested. Z-slice columns
        of the other channels are not selected.
    calc_size_for_each_zslice : bool, optional
        Whether "Calculate for each z-slice" of the size metrics is
        requested.

    Returns
    -------
    list of str
        Unselected measurement columns, in the order of `colnames`.
    """
    selected = set(selected_cols)
    channels = [ch for ch in channels if ch]
    zslice_channels = set(zslice_channels)
    func_names = [
        *_get_metrics_names(is_manual_bkgr_present=True),
        *_get_bkgr_val_names(is_manual_bkgr_present=True),
    ]
    custom_func_names = list(_get_custom_metrics_names())
    channel_metrics = {}
    custom_channel_metrics = set()
    for channel in channels:
        for how in _HOW_3D_TO_2D_SUFFIXES:
            for func_name in func_names:
                channel_metrics[f'{channel}_{func_name}{how}'] = channel
            for func_name in custom_func_names:
                col = f'{channel}_{func_name}{how}'
                channel_metrics[col] = channel
                custom_channel_metrics.add(col)

    measurements_names = {
        *other_measurement_cols,
        *get_size_metrics_desc(True, True),
        *get_props_names(),
    }
    for func_name in _get_ch_indipendent_custom_metrics_names():
        for how in _HOW_3D_TO_2D_SUFFIXES:
            measurements_names.add(f'{func_name}{how}')
    props_names = set(get_props_names())
    # Longest first: with channels 'ch1' and 'ch12', 'X_vs_ch12' is against
    # 'ch12' (not z-slice 2 against 'ch1')
    channels_by_length = sorted(channels, key=len, reverse=True)
    channels_set = set(channels)

    unselected = []
    for col in colnames:
        if not isinstance(col, str):
            continue

        if col in selected:
            continue

        base = col
        is_selected_variant = True
        if base in channel_metrics or base in measurements_names:
            pass
        elif (
                '_vs_' in base
                and base[:base.rfind('_vs_')] in custom_channel_metrics
            ):
            # Custom metric computed against another channel
            idx = base.rfind('_vs_')
            vs_base, other = base[:idx], base[idx+len('_vs_'):]
            if other in channels_set:
                base = vs_base
            else:
                # "Calculate for each z-slice": '<metric>_zSlice_vs_<ch><z>'
                zslice_channel = next((
                    ch for ch in channels_by_length
                    if other.startswith(ch) and other[len(ch):].isdigit()
                ), None)
                if zslice_channel is None or not vs_base.endswith('_zSlice'):
                    # Not a measurement
                    continue
                base = vs_base
                is_selected_variant = channel_metrics[base] in zslice_channels
        elif _CHANNEL_ZSLICE_COL_PATTERN.match(base) is not None:
            # Measurement of a single z-slice ("Calculate for each z-slice")
            base = _CHANNEL_ZSLICE_COL_PATTERN.match(base).group(1)
            if base not in channel_metrics:
                continue
            is_selected_variant = channel_metrics[base] in zslice_channels
        elif _SIZE_ZSLICE_COL_PATTERN.match(base) is not None:
            base = _SIZE_ZSLICE_COL_PATTERN.match(base).group(1)
            is_selected_variant = calc_size_for_each_zslice
        elif _REGIONPROP_COL_PATTERN.match(base) is not None:
            # Multi-valued region property, e.g. 'centroid-0'
            base = _REGIONPROP_COL_PATTERN.match(base).group(1)
            if base not in props_names:
                continue
        else:
            # Not a measurement
            continue

        if base in selected and is_selected_variant:
            continue

        unselected.append(col)

    return unselected

def get_regionprops_columns(existing_colnames, selected_props_names):
    selected_rp_cols = []
    for col in existing_colnames:
        for selected_prop in selected_props_names:
            if selected_prop == col:
                selected_rp_cols.append(col)
                continue
            m = re.match(fr'{selected_prop}-\d', col)
            if m is not None:
                selected_rp_cols.append(col)
    return selected_rp_cols

def _shape_ratio(numerator, denominator):
    """`numerator / denominator`, NaN when the denominator is 0: the shape
    metric is undefined for objects one pixel wide (no perimeter, major or
    minor axis), which raised ZeroDivisionError and failed every region
    property of the object, its `label` too."""
    if denominator == 0:
        return np.nan
    return numerator / denominator

def calc_circularity(obj):
    if obj.image.ndim == 3:
        raise TypeError(
            'Circularity can only be calculated for 2D objects.'
        )
    
    return _shape_ratio(4 * np.pi * obj.area, pow(obj.perimeter, 2))

def calc_roundness(obj):
    if obj.image.ndim == 3:
        raise TypeError(
            'Roundness can only be calculated for 2D objects.'
        )
    
    return _shape_ratio(4 * obj.area / np.pi, pow(obj.major_axis_length, 2))

def calc_aspect_ratio(obj):
    if obj.image.ndim == 3:
        raise TypeError(
            'Aspect ratio can only be calculated for 2D objects.'
        )
    
    return _shape_ratio(obj.major_axis_length, obj.minor_axis_length)

def calc_additional_regionprops(obj):
    if obj.image.ndim == 3:
        circularity_sum = 0
        roundness_sum = 0
        aspect_ratio_sum = 0
        for image_z in obj.image:
            rp_z = skimage.measure.regionprops(image_z.astype(np.uint8))
            if len(rp_z) == 0:
                continue
            obj_z = rp_z[0]
            circularity_sum += calc_circularity(obj_z)
            roundness_sum += calc_roundness(obj_z)
            aspect_ratio_sum += calc_aspect_ratio(obj_z)
        circularity = circularity_sum / len(obj.image)
        roundness = roundness_sum / len(obj.image)
        aspect_ratio = aspect_ratio_sum / len(obj.image)
    elif obj.image.ndim == 2:
        circularity = calc_circularity(obj)
        roundness = calc_roundness(obj)
        aspect_ratio = calc_aspect_ratio(obj)
    else:
        raise TypeError(
            'Additional regionprops can be calculated only for 2D or 3D objects.'
        )
    
    obj.circularity = circularity
    obj.roundness = roundness
    obj.aspect_ratio = aspect_ratio
    
    return obj