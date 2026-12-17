import os

from tqdm import tqdm

import numpy as np
import skimage.measure

import qtpy.compat

from cellacdc import printl, load
from cellacdc.myutils import filesystem
from cellacdc.shared.dialogs import file_selection as dialogs_file_selection
from cellacdc.shared.widgets import item_views as widgets_item_views
from cellacdc._run import _setup_app
from cellacdc.utils.base import NewThreadMultipleExpBaseUtil
from cellacdc import io

DEBUG = False

def split_segm_masks_mother_bud_line(
        cells_segm_data, segm_data_to_split, acdc_df, 
        debug=False
    ):
    acdc_df = acdc_df.set_index(['frame_i', 'Cell_ID'])
    split_segm_away = np.zeros_like(segm_data_to_split)
    split_segm_close = np.zeros_like(segm_data_to_split)
    
    pbar = tqdm(total=len(cells_segm_data), ncols=100, position=1, leave=False)
    for frame_i, lab in enumerate(cells_segm_data):
        rp = skimage.measure.regionprops(lab)
        rp_mapper = {obj.label:obj for obj in rp}
        for obj in rp:
            try:
                ccs = acdc_df.at[(frame_i, obj.label), 'cell_cycle_stage']
            except Exception as err:
                continue
            
            if ccs != 'S':
                continue
            
            try:
                relationship = acdc_df.at[(frame_i, obj.label), 'relationship']
            except Exception as err:
                continue
            
            if relationship == 'bud':
                continue
            
            bud_ID = int(acdc_df.at[(frame_i, obj.label), 'relative_ID'])
            obj_bud = rp_mapper[bud_ID]
            
            moth_ID = obj.label
            yc_m, xc_m = obj.centroid
            yc_b, xc_b = obj_bud.centroid
            
            slope_mb = (yc_b - yc_m)/(xc_b - xc_m)
            if slope_mb != 0:
                slope_perp = -1/slope_mb
                interc_perp = yc_m - xc_m*slope_perp
            else:
                slope_perp = np.inf
                interc_perp = np.nan
            
            ref_p1, ref_p2 = get_split_line_ref_points_img(
                lab, slope_perp, interc_perp, xc_m, yc_m
            )
            
            if debug:
                from cellacdc import debugutils
                debugutils.split_segm_masks_mother_bud_line(
                    lab, obj, obj_bud, ref_p1, ref_p2
                )
            
            for z, lab_split in enumerate(segm_data_to_split[frame_i]):
                lab_split_yy, lab_split_xx = np.nonzero(lab_split==obj.label)
                if len(lab_split_yy) == 0:
                    continue
                
                query_points = np.column_stack((lab_split_xx, lab_split_yy))
                close_to_bud_mask = classify_points_plane_split_by_line(
                    ref_p1, ref_p2, query_points, (xc_b, yc_b)
                )
                
                split_close_yy = lab_split_yy[close_to_bud_mask]
                split_close_xx = lab_split_xx[close_to_bud_mask]
                
                split_segm_close[frame_i, z, split_close_yy, split_close_xx] = (
                    obj.label
                )
                
                split_away_yy = lab_split_yy[~close_to_bud_mask]
                split_away_xx = lab_split_xx[~close_to_bud_mask]
                
                split_segm_away[frame_i, z, split_away_yy, split_away_xx] = (
                    obj.label
                )
                
        pbar.update()
    pbar.close()  
    
    return split_segm_close, split_segm_away

def classify_points_plane_split_by_line(
        p1, p2, query_points: np.ndarray, relative_to_p
    ):
    """Classify points on plane crossed by a line connecting p1 and p2 relative
    to `relative_to_p` point

    Parameters
    ----------
    p1 : (x, y) of floats
        First point of the line
    p2 : (x, y) of floats
        Second point 
    query_points : (N, 2) np.ndarray
        (x, y) coordinates of the points to classify
    
    References
    ----------
    https://stackoverflow.com/questions/45766534/finding-cross-product-to-find-points-above-below-a-line-in-matplotlib
    """    
    relative_p_arr = np.array([relative_to_p])
    a = np.array(p1)
    b = np.array(p2)
    ab = b - a

    def cross_z(points):
        # z of the cross product (points - a) x (b - a): numpy >= 2.5
        # refuses 2D vectors in np.cross
        ap = points - a
        return ap[:, 0]*ab[1] - ap[:, 1]*ab[0]

    class_relative_p = (cross_z(relative_p_arr) <= 0).astype(int)[0]
    class_query_points = (cross_z(query_points) <= 0).astype(int)
    query_points_mask = class_query_points == class_relative_p
    
    return query_points_mask   


def get_split_line_ref_points_img(img, slope, interc, xc, yc):
    Y, X = img.shape
    if slope == np.inf:
        x_ref_0 = xc
        y_ref_0 = 0
        x_ref1 = xc
        y_ref1 = Y
    elif slope == 0:
        x_ref_0 = 0
        y_ref_0 = yc
        x_ref1 = X
        y_ref1 = yc
    else:
        y0 = 0
        x0 = y0 - interc/slope
    
        x1 = X
        y1 = slope*x1 + interc
        
        x2 = 0
        y2 = interc
        
        y3 = Y
        x3 = (y3 - interc)/slope
        
        if x0 < X:
            x_ref_0 = x0
            y_ref_0 = y0
        else:
            x_ref_0 = x1
            y_ref_0 = y1
        
        if x3 > 0:
            x_ref1 = x3
            y_ref1 = y3
        else:
            x_ref1 = x2
            y_ref1 = y2
    
    return (x_ref_0, y_ref_0), (x_ref1, y_ref1)

def ask_select_folder():
    selected_path = qtpy.compat.getexistingdirectory(
        caption='Select experiment folder to analyse', 
        basedir=filesystem.getMostRecentPath()
    )
    return selected_path

def get_exp_path_pos_foldernames(selected_path):
    folder_type = filesystem.determine_folder_type(selected_path)
    is_pos_folder, is_images_folder, exp_path = folder_type
    if is_pos_folder:
        exp_path = os.path.dirname(selected_path)
        pos_foldernames = [os.path.basename(selected_path)]
    elif is_images_folder:
        pos_path = os.path.dirname(selected_path)
        exp_path = os.path.dirname(pos_path)
        pos_foldernames = [os.path.basename(pos_path)]
    else:
        exp_path = selected_path
        pos_foldernames = filesystem.get_pos_foldernames(exp_path)
    
    return exp_path, pos_foldernames

def select_segm_masks(exp_path, pos_foldernames):
    infoText = 'Select which segmentation file <b>OF THE CELLS</b>:'
    existingEndNames = load.get_segm_endnames_from_exp_path(
        exp_path, pos_foldernames=pos_foldernames
    )
    win = dialogs_file_selection.SelectSegmFileDialog(
        existingEndNames, exp_path, 
        infoText=infoText, 
        fileType='segmentation'
    )
    win.exec_()
    if win.cancel:
        return
    
    cells_segm_endname = win.selectedItemText
    
    infoText = 'Select segmentation files <b>to SPLIT</b>:'
    existingEndNames.discard(cells_segm_endname)
    win = dialogs_file_selection.SelectSegmFileDialog(
        existingEndNames, exp_path, 
        infoText=infoText, 
        fileType='segmentation',
        allowMultipleSelection=True
    )
    win.exec_()
    if win.cancel:
        return
    
    list_segm_endnames_to_split = win.selectedItemTexts
    return cells_segm_endname, list_segm_endnames_to_split

def run():
    app, splashScreen = _setup_app(splashscreen=True)  
    splashScreen.close()
    
    selected_path = ask_select_folder()
    if not selected_path:
        exit('Execution cancelled')
    
    filesystem.addToRecentPaths(selected_path)
    exp_path, pos_foldernames = get_exp_path_pos_foldernames(selected_path)
    
    if len(pos_foldernames) > 1:
        selectPosWin = widgets_item_views.QDialogListbox(
            'Select Positions to analyse',
            'Select Positions to analyse:\n',
            pos_foldernames, 
            multiSelection=True, 
            parent=None
        )
        selectPosWin.exec_()
        if selectPosWin.cancel:
            print('Execution stopped by the user')
            return
        
        pos_foldernames = selectPosWin.selectedItemsText
    
    selected_segm_endnames = select_segm_masks(exp_path, pos_foldernames)
    if selected_segm_endnames is None:
        exit('Execution cancelled')
    
    cells_segm_endname, list_segm_endnames_to_split = selected_segm_endnames
    
    list_segm_endnames_to_split_str = [
        f'    {val}' for val in list_segm_endnames_to_split
    ]
    list_segm_endnames_to_split_str = '\n'.join(list_segm_endnames_to_split_str)
    print('='*100)
    print(
        f'  - Cells segmentation endname: {cells_segm_endname}',
        f'  - Segmentation files to split:',
        f'{list_segm_endnames_to_split_str}',
        sep='\n'
    )
    
    acdc_df_endname = cells_segm_endname.replace('segm', 'acdc_output')
    if not acdc_df_endname.endswith('.csv'):
        acdc_df_endname = f'{acdc_df_endname}.csv'
    
    print(f'  - Cell cycle annotations file: {acdc_df_endname}')
    pbar = tqdm(total=len(pos_foldernames), ncols=100)
    for pos in pos_foldernames:
        images_path = os.path.join(exp_path, pos, 'Images')
        cells_segm_data = load.load_segm_file(
            images_path, end_name_segm_file=cells_segm_endname
        )
        
        acdc_df = load.load_acdc_df_file(
            images_path, end_name_acdc_df_file=acdc_df_endname
        )
        if acdc_df is None:
            files_format = '\n'.join([
                f'  - {file}' for file in os.listdir(images_path)
            ])
            print('', '='*100, sep='\n')
            print(
                f'Files present in "{images_path}":\n\n{files_format}'
            )
            print(
                f'\n[WARNING]: Cell cycle annotations file "{acdc_df_endname}" '
                'not found in the following folder. Skipping it.\n\n'
                f'{images_path}'
            )
            print('='*100)
            continue
        
        pbar.set_description(pos)
        for segm_endname in list_segm_endnames_to_split:
            segm_data_to_split, segm_data_to_split_fp = load.load_segm_file(
                images_path, end_name_segm_file=segm_endname,
                return_path=True
            )
            out = split_segm_masks_mother_bud_line(
                cells_segm_data, segm_data_to_split, acdc_df, 
                debug=DEBUG
            )
            split_segm_close, split_segm_away = out
            
            segm_data_to_split_fn = os.path.basename(segm_data_to_split_fp)
            
            split_close_filename = segm_data_to_split_fn.replace(
                segm_endname, f'{segm_endname}_split_close.npz'
            ).replace('.npz.npz', '.npz')
            split_close_filepath = os.path.join(
                images_path, split_close_filename
            )
            
            io.savez_compressed(split_close_filepath, split_segm_close)
            
            
            split_away_filename = segm_data_to_split_fn.replace(
                segm_endname, f'{segm_endname}_split_away.npz'
            ).replace('.npz.npz', '.npz')
            split_away_filepath = os.path.join(
                images_path, split_away_filename
            )
            io.savez_compressed(split_away_filepath, split_segm_away)
        pbar.update()
    
    pbar.close()
    

if __name__ == '__main__':
    run()