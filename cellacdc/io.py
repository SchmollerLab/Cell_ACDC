import os
import shutil
import sys
import re
import h5py
import json

from typing import Sequence

from natsort import natsorted

import pandas as pd
import numpy as np
import skimage.io

from . import load, printl
from cellacdc.myutils import filesystem, image_utils
from . import moth_bud_tot_selected_columns_filepath
from . import saved_measurements_selections_folderpath
from . import config

def get_saved_measurements_selections():
    if not os.path.exists(saved_measurements_selections_folderpath):
        return []
    
    return list(os.listdir(saved_measurements_selections_folderpath))

def save_measurements_selections(
        selected_measurements_filename, selected_measurements_dict
    ):
    os.makedirs(
        saved_measurements_selections_folderpath, exist_ok=True
    )
    
    configPars = config.ConfigParser()
    for section, values in selected_measurements_dict.items():
        configPars[section] = {}
        for option, value in values.items():
            configPars[section][option] = str(value)
    
    ini_filepath = os.path.join(
        saved_measurements_selections_folderpath, selected_measurements_filename
    )
    with open(ini_filepath, 'w') as configfile:
        configPars.write(configfile)
    
    return ini_filepath

def read_measurements_selections(selected_measurements_filename):
    ini_filepath = os.path.join(
        saved_measurements_selections_folderpath, selected_measurements_filename
    )
    
    cp = config.ConfigParser()
    cp.read(ini_filepath)
    
    return dict(cp)

def get_saved_moth_bud_tot_selections():
    if not os.path.exists(moth_bud_tot_selected_columns_filepath):
        return {}
    
    with open(moth_bud_tot_selected_columns_filepath) as file:
        json_data = json.load(file)
    
    return json_data

def save_moth_bud_tot_selected_options(selected_options):
    with open(moth_bud_tot_selected_columns_filepath, mode='w') as file:
        json.dump(selected_options, file, indent=2)

# Used by spotMAX (`spotmax/transformations.py`, `spotmax/gui.py`), not by
# Cell-ACDC: commenting it out broke spotMAX AI (ElpadoCan/SpotMAX#181)
def get_filepath_from_channel_name(images_path, channel_name):
    h5_aligned_path = ''
    h5_path = ''
    npz_aligned_path = ''
    img_path = ''
    is_segm_ch = channel_name.find('segm') != -1
    segm_npy_path = ''
    segm_npz_path = ''
    for file in filesystem.listdir(images_path):
        filepath = os.path.join(images_path, file)
        if file.endswith(channel_name):
            return filepath
        is_segm_npz_file = is_segm_ch and file.endswith(f'{channel_name}.npz')
        is_segm_npy_file = is_segm_ch and file.endswith(f'{channel_name}.npy')
        if is_segm_npz_file:
            segm_npz_path = filepath
        if is_segm_npy_file:
            segm_npy_path = filepath
        if file.endswith(f'{channel_name}_aligned.h5'):
            h5_aligned_path = filepath
        elif file.endswith(f'{channel_name}.h5'):
            h5_path = filepath
        elif file.endswith(f'{channel_name}_aligned.npz'):
            npz_aligned_path = filepath
        elif (
                file.endswith(f'{channel_name}.tif')
                or file.endswith(f'{channel_name}.npz')
            ):
            img_path = filepath

    if segm_npz_path:
        return segm_npz_path
    elif segm_npy_path:
        return segm_npy_path
    elif h5_aligned_path:
        return h5_aligned_path
    elif h5_path:
        return h5_path
    elif npz_aligned_path:
        return npz_aligned_path
    elif img_path:
        return img_path
    else:
        return ''

def _validate_filename(filename: str, is_path=False):
    if is_path:
        pattern = r'[A-Za-z0-9_\\\/\:\.\-]+'
    else:
        pattern = r'[A-Za-z0-9_\.\-]+'
    m = list(re.finditer(pattern, filename))

    invalid_matches = []
    for i, valid_chars in enumerate(m):
        start_idx, stop_idx = valid_chars.span()
        if i == len(m)-1:
            invalid_chars = filename[stop_idx:]
        else:
            next_valid_chars = m[i+1]
            start_next_idx = next_valid_chars.span()[0]
            invalid_chars = filename[stop_idx:start_next_idx]
        if invalid_chars:
            invalid_matches.append(invalid_chars)
    return set(invalid_matches)

# Used by spotMAX
def get_filename_cli(
        question='Insert a filename', logger_func=print, check_exists=False,
        is_path=False
    ):
    while True:
        filename = input(f'{question} (type "q" to cancel): ')
        if filename.lower() == 'q':
            return
        
        if not is_path:
            invalid = _validate_filename(filename, is_path=is_path)
            if invalid:
                logger_func(
                    f'[ERROR]: The filename contains invalid charachters: {invalid}'
                    'Valid charachters are letters, numbers, underscore, full stop, and hyphen.\n'
                )
                continue

        if check_exists and not os.path.exists(filename):
            logger_func(
                f'[ERROR] The provided path "{filename}" does not exist.'
            )
            continue

        return filename

def save_image_data(filepath, img_data):
    if filepath.endswith('.h5'):
        load.save_to_h5(filepath, img_data)
    elif filepath.endswith('.npz'):
        savez_compressed(filepath, img_data)
    elif filepath.endswith('.npy'):
        np.save(filepath, img_data)
    else:
        image_utils.to_tiff(filepath, img_data)
    return np.squeeze(img_data)

def savez_compressed(filepath, *args, safe=True, **kwargs):
    if not safe:
        np.savez_compressed(filepath, *args, **kwargs)
        return 
    
    if not os.path.exists(filepath):
        np.savez_compressed(filepath, *args, **kwargs)
        return
    
    # Write a temporary file first: the old file stays intact until
    # os.replace swaps them in one step
    temp_filepath = filepath.replace('.npz', '.new.npz')
    try:
        np.savez_compressed(temp_filepath, *args, **kwargs)
        os.replace(temp_filepath, filepath)
        return
    except PermissionError:
        # Windows refuses to replace a file open in another app
        pass
    finally:
        # A leftover .new.npz would be listed as a segmentation file
        if os.path.exists(temp_filepath):
            os.remove(temp_filepath)
    np.savez_compressed(filepath, *args, **kwargs)

def rename_files_replace_invalid_chars(files, src_path, replacement_char='_'):
    """Rename the ``files`` of ``src_path`` whose name has invalid
    characters (new names: ``acdc_datastruct.sources.planned_valid_filename``,
    the rule of main) and return the new names of ``files`` in order.

    The renames are planned with
    ``acdc_datastruct.sources.plan_invalid_name_renames``, which raises
    ``acdc_datastruct.errors.SourceError`` before anything is renamed when
    a new name would overwrite a file or two files would get the same name.
    """
    from .acdc_datastruct import sources

    files = list(files)
    renames = sources.plan_invalid_name_renames(
        src_path, files, replacement_char
    )
    for file, new_file in renames.items():
        src_filepath = os.path.join(src_path, file)
        dst_filepath = os.path.join(src_path, new_file)
        os.rename(src_filepath, dst_filepath)
    return [renames.get(file, file) for file in files]

def move_separate_channels_tiffs_to_pos_folders(
        tiffs_folderpath: os.PathLike,
        channel_names: Sequence[str],
        get_only_basenames=False,
        extension='.tif'
    ):
    basenames = set()
    for file in filesystem.listdir(tiffs_folderpath):
        if not file.endswith(extension):
            continue
        
        filename_no_ext = os.path.splitext(file)[0]
        for channel in channel_names:
            splits = filename_no_ext.split(channel)
            if len(splits) == 2:
                basename = splits[0]
                basenames.add(basename)
                break
    
    basenames = natsorted(basenames)    
    
    if get_only_basenames:
        return basenames
    
    for p, basename in enumerate(basenames):
        pos_folderpath = os.path.join(tiffs_folderpath, f'Position_{p+1}')
        images_path = os.path.join(pos_folderpath, 'Images')
        
        os.makedirs(images_path, exist_ok=True)
        for file in filesystem.listdir(tiffs_folderpath):
            if not file.startswith(basename):
                continue
            
            src_filepath = os.path.join(tiffs_folderpath, file)
            if file.endswith('.tif'):
                dst_filepath = os.path.join(images_path, file)
                shutil.move(src_filepath, dst_filepath)
            elif file.endswith('_metadata.csv'):
                dst_filename = f'{basename}metadata.csv'
                dst_filepath = os.path.join(images_path, dst_filename)
                df_metadata = pd.read_csv(src_filepath, index_col='Description')
                df_metadata.at['basename', 'values'] = basename
                df_metadata.to_csv(dst_filepath)
                try:
                    os.remove(src_filepath)
                except Exception as err:
                    pass
    return True

def move_raw_microscopy_file(
        src_filepath: os.PathLike,
        dst_folderpath: os.PathLike,
    ):
    if not os.path.exists(dst_folderpath):
        os.mkdir(dst_folderpath)

    src_folderpath = os.path.dirname(src_filepath)
    filename = os.path.basename(src_filepath)
    filename_noext, ext = os.path.splitext(filename)
    dst_filepath = os.path.join(dst_folderpath, filename)

    shutil.move(src_filepath, dst_filepath)

    src_related_folderpath = os.path.join(src_folderpath, f'_{filename_noext}_')

    if not os.path.exists(src_related_folderpath):
        return dst_filepath

    shutil.move(src_related_folderpath, dst_folderpath)

    return dst_filepath
    
def delete_folder_content(folder_path, not_exist_ok=True):
    if not os.path.exists(folder_path) and not not_exist_ok:
        return

    if not os.path.exists(folder_path):
        raise FileNotFoundError(
            f'The input path does not exist. "{folder_path}"'
        )

    if not os.path.isdir(folder_path):
        raise TypeError(
            f'The input path is not a folder. "{folder_path}"'
        )

    for item in os.listdir(folder_path):
        item_path = os.path.join(folder_path, item)
        if os.path.isdir(item_path):
            shutil.rmtree(item_path)
        else:
            os.remove(item_path)

def export_current_view_gui_cellpose(
        posData, 
        dst_folderpath,
        logger_func=print, 
        verbose=True
    ):
    images = [posData.img_data[posData.frame_i]]

    if posData.ol_data is not None:
        for channel_ol_data in posData.ol_data.values():
            images.append(channel_ol_data[posData.frame_i])
    
    tif_data = np.squeeze(np.asarray(images))
    lab = posData.lab
    if lab is None:
        lab = posData.segm_data[posData.frame_i]
    
    lab = lab.astype(
        np.uint16 if lab.max() < 2**16 - 1 else np.uint32,
        copy=False,
    )

    last_saved_num = 0
    for file in filesystem.listdir(dst_folderpath):
        end_num = re.findall(r'.+_(\d+)\.tif', file)
        if not end_num:
            continue

        num = int(end_num[0])
        if num > last_saved_num:
            last_saved_num = num

    new_num = last_saved_num + 1
    num_digits = max(len(str(last_saved_num)), len(str(new_num)), 3)
    new_num = str(new_num).zfill(num_digits)
    segm_filename = os.path.basename(posData.segm_npz_path)
    tif_filename = segm_filename.replace('.npz', f'_{new_num}.tif')
    seg_npy_filename = segm_filename.replace('.npz', f'_{new_num}_seg.npy')

    tif_filepath = os.path.join(dst_folderpath, tif_filename)
    seg_npy_filepath = os.path.join(dst_folderpath, seg_npy_filename)

    skimage.io.imsave(tif_filepath, tif_data)

    # Cellpose expects a dictionary with key "masks", see `cellpose.io.imread`
    segmentation = {"masks": lab}
    np.save(seg_npy_filepath, segmentation)

    if not verbose:
        return

    logger_func(
        '------------------------\n'
        'Files saved:\n\n'
        f'  - {tif_filepath}\n'
        f'  - {seg_npy_filepath}\n'
        '========================'
    )

def export_current_view(
        posData, 
        model_name: str, 
        dst_folderpath: os.PathLike,
        logger_func=print,
        verbose=False
    ):
    if model_name == 'Cellpose':
        export_current_view_gui_cellpose(
            posData, 
            dst_folderpath,
            logger_func=logger_func,
            verbose=verbose
        )

