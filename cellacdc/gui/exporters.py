"""Exporters of the main GUI (was exporters.py), used by
gui/main_window/exports.py: ImageExporter and SVGExporter (the pyqtgraph
exporters of the displayed image), VideoExporter (frames to a video file
with ffmpeg) and avi_to_mp4.
"""
import os
import tempfile
import shutil

import numpy as np
import cv2

import skimage.io
import skimage.color

from qtpy.QtSvg import QSvgRenderer
from qtpy.QtGui import QImage, QPainter

import pyqtgraph.exporters
import pyqtgraph as pg

from cellacdc import transformation, printl
from cellacdc.myutils import downloads
from cellacdc import is_mac, is_win
from cellacdc import acdc_ffmpeg_path

class ImageExporter(pyqtgraph.exporters.ImageExporter):
    def __init__(
            self, item, background=(0, 0, 0, 0), dpi=100,
            save_pngs=True, crop_outer_padding=True
        ):
        super().__init__(item)
        self._save_pngs = save_pngs
        self._crop_outer_padding = crop_outer_padding
        
        self._dpi = dpi
        
        # DPI using A4 width
        desired_width = 8.268 * dpi
        self.params['width'] = desired_width
    
        self.parameters()['background'] = (0, 0, 0, 0)
    
    def super_export(self, filepath):
        super().export(filepath)
    
    def svg_to_image(self, svg_filepath, image_filepath):
        width = self.params['width']
        height = self.params['height']
        
        renderer = QSvgRenderer(svg_filepath)
        img = QImage(width, height, QImage.Format_ARGB32)
        img.fill(0)

        p = QPainter(img)
        renderer.render(p)
        p.end()

        if image_filepath.endswith('.tiff'):
            png_filepath = image_filepath.replace('.tiff', '.png')
            img.save(png_filepath, quality=100)
            png_img = skimage.io.imread(png_filepath)
            skimage.io.imsave(image_filepath, png_img)
            try: 
                os.remove(png_filepath)
            except Exception:
                pass
        else:
            img.save(image_filepath)
    
    def crop_from_mask(self, img_rgba):
        if not hasattr(self.item, 'exportMaskImageItem'):
            return img_rgba
        
        crop_mask_rgba = self.item.exportMaskImageItem.image
        if crop_mask_rgba is None:
            return img_rgba
        
        alpha = crop_mask_rgba[..., 3]
        rows, cols = np.where(alpha == 0)
        top, bottom = rows.min(), rows.max() + 1
        left, right = cols.min(), cols.max() + 1
        
        pos = self.item.exportMaskImageItem.pos()
        x0, y0 = pos.x(), pos.y()
        
        view_range = self.item.viewRange()
        (x_min, x_max), (y_min, y_max) = view_range
        H, W = img_rgba.shape[:2]
        
        # x mapping
        left_px_f = (left - x_min) / (x_max - x_min) * W
        right_px_f = (right - x_min) / (x_max - x_min) * W
        
        # y mapping (PNG origin top-left)
        top_px_f = (y_max - top) / (y_max - y_min) * H
        bottom_px_f = (y_max - bottom) / (y_max - y_min) * H
        
        left_px   = int(np.floor(left_px_f))
        right_px  = int(np.ceil(right_px_f))

        bottom_px = int(np.floor(bottom_px_f))
        top_px    = int(np.ceil(top_px_f))
        
        if left_px < 0:
            left_px = 0
        
        if right_px > W:
            right_px = W
        
        if bottom_px < 0:
            bottom_px = 0
        
        if top_px > H:
            top_px = H
        
        return img_rgba[bottom_px:top_px, left_px:right_px]

    def export(self, filepath):     
        no_ext_filepath, ext = os.path.splitext(filepath)
        svg_filepath = f'{no_ext_filepath}.svg'    
        svg_exporter = SVGExporter(self.item)
        svg_exporter.export(svg_filepath)
        self.svg_to_image(svg_filepath, filepath)
        
        try: 
            os.remove(svg_filepath)
        except Exception as err:
            pass
        
        # Read image exported from SVG
        img_rgba = skimage.io.imread(filepath)    
        if img_rgba.shape[-1] == 3:
            # JPEG are RGB --> convert to RGBA
            img_rgba_new = np.zeros(
                (*img_rgba.shape[:2], 4), dtype=img_rgba.dtype
            )
            img_rgba_new[:, :, :3] = img_rgba
            img_rgba_new[:, :, 3] = 255
            img_rgba = img_rgba_new
        
         # Remove padding
        img_rgba = self.crop_from_mask(img_rgba)
        
        if self._crop_outer_padding:
            img_rgba = transformation.crop_outer_padding(
                img_rgba, value=(0, 0, 0, 255)
            )
            img_rgba = transformation.crop_outer_padding(
                img_rgba, value=(255, 255, 255, 255)
            )

        if self._save_pngs:
            img_to_save = img_rgba
            if filepath.endswith('.jpeg'):
                img_to_save = img_rgba[:, :, :3]
            skimage.io.imsave(filepath, img_to_save, check_contrast=False)

        img_bgr = cv2.cvtColor(img_rgba, cv2.COLOR_RGBA2BGR)
        
        return img_bgr

class SVGExporter(pyqtgraph.exporters.SVGExporter):
    def __init__(self, item):
        super().__init__(item)
        self.parameters()['background'] = (0, 0, 0, 0)

    def _current_view_zoom(self):
        if hasattr(self.item, 'viewPixelSize'):
            try:
                zoom = self.item.viewPixelSize()[0]
                return float(zoom)
            except Exception:
                pass

        if hasattr(self.item, 'getViewBox'):
            try:
                viewbox = self.item.getViewBox()
                if viewbox is not None:
                    zoom = viewbox.viewPixelSize()[0]
                    return float(zoom)
            except Exception:
                pass

        return None

    def _set_items_export_zoom(self, export_zoom):
        for item in self.getPaintItems():
            if hasattr(item, 'setExportZoom'):
                item.setExportZoom(export_zoom)

    def export(self, fileName=None, toBytes=False, copy=False):
        # Mirror pyqtgraph ImageExporter resolution semantics: when exporting
        # to a larger target than the on-screen view, reduce data-space zoom
        # used by text so rendered pixel size remains consistent.
        orig_target_rect = self.getTargetRect()
        orig_width = float(orig_target_rect.width()) if orig_target_rect.width() else 0.0
        requested_width = float(self.params['width'])
        resolution_scale = (requested_width / orig_width) if orig_width > 0 else 1.0
        current_zoom = self._current_view_zoom()

        export_zoom = None
        if current_zoom is not None and resolution_scale > 0:
            export_zoom = current_zoom / resolution_scale

        self._set_items_export_zoom(export_zoom)
        try:
            return super().export(fileName=fileName, toBytes=toBytes, copy=copy)
        finally:
            self._set_items_export_zoom(None)

class VideoExporter:
    def __init__(self, avi_filepath, fps):
        self.writer = None
        self._avi_filepath = avi_filepath
        self._fps = fps
        self._fourcc = cv2.VideoWriter_fourcc(*'XVID')
        self._frame_size = None

    def _pad_to_even_shape(self, img_bgr):
        height, width = img_bgr.shape[:-1]
        pad_right = width % 2
        pad_bottom = height % 2
        if pad_right == 0 and pad_bottom == 0:
            return img_bgr

        return cv2.copyMakeBorder(
            img_bgr,
            0,
            pad_bottom,
            0,
            pad_right,
            cv2.BORDER_CONSTANT,
            value=(0, 0, 0)
        )

    def _match_writer_frame_size(self, img_bgr):
        target_width, target_height = self._frame_size
        height, width = img_bgr.shape[:2]
        if (width, height) == (target_width, target_height):
            return img_bgr

        raise ValueError(
            'Exported frame size changed during video export after even-size '
            f'padding. Expected {(target_width, target_height)}, got '
            f'{(width, height)}. Video frames must keep a constant size.'
        )
    
    def add_frame(self, img_bgr):
        img_bgr = self._pad_to_even_shape(img_bgr)

        if self.writer is None:
            height, width = img_bgr.shape[:-1]
            self._frame_size = (width, height)
            self.writer = cv2.VideoWriter(
                self._avi_filepath, self._fourcc, self._fps, (width, height)
            )

        img_bgr = self._match_writer_frame_size(img_bgr)
        self.writer.write(img_bgr)
    
    def release(self):
        self.writer.release()
    
    def avi_to_mp4(self, crf=18):
        avi_to_mp4(self._avi_filepath, crf=crf)

def avi_to_mp4(in_filepath_avi, out_filepath_mp4=None, crf=18):
    ffmpeg_exec_path = downloads.download_ffmpeg()
    
    if out_filepath_mp4 is None:
        out_filepath_mp4 = in_filepath_avi.replace('.avi', '.mp4')
    
    ffmpeg_exec_path = ffmpeg_exec_path.replace('\\', '/')
    out_filepath_mp4 = out_filepath_mp4.replace('\\', '/')
    in_filepath_avi = in_filepath_avi.replace('\\', '/')
    
    args = [
        '-i', f'{in_filepath_avi}', '-c:v', 'libx264', 
        '-crf', str(crf), '-an', f'{out_filepath_mp4}'
    ]
    
    _run_ffmpeg(ffmpeg_exec_path, args)

def _run_ffmpeg(ffmpeg_exec_path, command_args):
    import subprocess, os
    
    full_command = ' '.join(command_args)
    full_command = f'{ffmpeg_exec_path} {full_command}'
    
    separator = '-'*100
    print(
        f'{separator}\n'
        f'Converting to MP4 with the following command:\n\n'
        f'`{full_command}`\n'
        f'{separator}'
    )
    if is_win:
        subprocess.check_call(full_command)
        return
    
    ffmpeg_exec_path = os.path.join(acdc_ffmpeg_path, 'ffmpeg')
    if is_mac:
        args_ffmpeg_executable = [f'chmod 755 {ffmpeg_exec_path}']
        subprocess.check_call(args_ffmpeg_executable, shell=True)

    command_args_no_quotes = [
        arg.replace('"', '').replace("'", '') for arg in command_args
    ]
    command_str = ' '.join(command_args)
    command_no_quotes_str = ' '.join(command_args_no_quotes)
    
    commands_to_try = (
        ['ffmpeg', *command_args], 
        ['ffmpeg', *command_args_no_quotes],
        f'ffmpeg {command_str}',
        f'ffmpeg {command_no_quotes_str}',
        [ffmpeg_exec_path, *command_args], 
        [ffmpeg_exec_path, *command_args_no_quotes],
        f'{ffmpeg_exec_path} {command_str}',
        f'{ffmpeg_exec_path} {command_no_quotes_str}',
    )
    for command in commands_to_try:
        print(
            f'{separator}\n'
            f'Attempting conversion to MP4 with the following command:\n\n'
            f'`{command}`\n'
            f'{separator}'
        )
        try:
            subprocess.check_call(command, shell=True)
            break
        except Exception as err:
            print(
                f'{separator}\n'
                f'[ERROR]: {err}\n'
                f'{separator}'
            )