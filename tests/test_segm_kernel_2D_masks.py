"""2D segmentation masks of z-stack data with "Pass all z-slices to the
model" (segmentation module, `use3DdataFor2Dsegm` of `acdc -p`): the kernel
refuses 3D masks returned by the model instead of saving them (#1361), and
the segmentation module shows that as a warning, not as a bug."""

import logging

import numpy as np
import pandas as pd
import pytest
import skimage.io

from cellacdc import cli
from cellacdc.segmentation_module import main_window
from cellacdc.shared.widgets import message_box

pytestmark = pytest.mark.models


class _Model:
    """Returns masks of the z-stack (as cellpose) or of a projection (as
    BABY, which takes the z-stack and returns 2D masks)."""
    def __init__(self, return_2D):
        self.return_2D = return_2D

    def segment(self, image, **kwargs):
        shape = image.shape[-2:] if self.return_2D else image.shape
        lab = np.zeros(shape, dtype=np.uint32)
        lab[..., 2:5, 2:5] = 1
        return lab


def _run_kernel(tmp_path, SizeT, model, kernel=None):
    images_path = tmp_path / 'exp' / 'Position_1' / 'Images'
    images_path.mkdir(parents=True)
    img_path = images_path / 's01_phase.tif'
    shape = (SizeT, 4, 16, 16) if SizeT > 1 else (4, 16, 16)
    skimage.io.imsave(
        img_path, np.zeros(shape, dtype=np.uint16), check_contrast=False
    )
    pd.DataFrame({
        'Description': ['SizeT', 'SizeZ', 'basename'],
        'values': [SizeT, 4, 's01_'],
    }).to_csv(images_path / 's01_metadata.csv', index=False)
    if kernel is None:
        kernel = cli.SegmKernel(None, None, is_cli=False)
    kernel.init_args(
        'phase', 'segm.npz', 'fake', False, False, True, None,
        {}, {}, {}, False, False, None, True, {}, {}, SizeT, 4,
        model=model, logger_func=lambda text: None,
    )
    kernel.run(str(img_path), SizeT)
    return images_path / 's01_segm.npz'


@pytest.mark.parametrize('SizeT', [1, 2])
def test_3D_masks_are_refused_with_2D_masks(tmp_path, SizeT):
    with pytest.raises(
            cli.MasksNot2DError, match='Work with 3D segmentation masks'
        ):
        _run_kernel(tmp_path, SizeT, _Model(return_2D=False))

    assert not (tmp_path / 'exp/Position_1/Images/s01_segm.npz').exists()


def test_2D_masks_from_all_z_slices_are_saved(tmp_path):
    segm_path = _run_kernel(tmp_path, 1, _Model(return_2D=True))

    assert np.load(segm_path)['arr_0'].shape == (16, 16)


class _StepsWidget:
    def __init__(self):
        self.failed = None

    def endRun(self, failed=False):
        self.failed = failed


class _Worker:
    class loop:
        @staticmethod
        def exit():
            pass


class _SegmWin:
    def __init__(self):
        self.stepsWidget = _StepsWidget()
        self.logger = logging.getLogger('test_segm_kernel_2D_masks')


def test_segmentation_module_warns_about_masks_not_2D(monkeypatch):
    warnings = []

    class _MessageBox:
        def __init__(self, *args, **kwargs):
            pass

        def warning(self, parent, title, text, **kwargs):
            warnings.append((parent, text))

    monkeypatch.setattr(message_box, 'myMessageBox', _MessageBox)
    # Without the error dialog of `exception_handler`
    workerCritical = main_window.segmWin.workerCritical.__wrapped__
    win = _SegmWin()
    error = cli.MasksNot2DError('Masks with shape (4, 16, 16)')
    workerCritical(win, (_Worker(), error))

    # Parented to the window, so it blocks it
    [(parent, text)] = warnings
    assert parent is win and 'shape (4, 16, 16)' in text
    assert win.stepsWidget.failed

    other = ValueError('a bug')
    with pytest.raises(ValueError, match='a bug'):
        workerCritical(_SegmWin(), (_Worker(), other))
    assert len(warnings) == 1


def test_headless_run_reports_masks_not_2D_without_bug_report(
        tmp_path, caplog
    ):
    kernel = cli.SegmKernel(
        logging.getLogger('test_masks_2D'), 'log.txt', is_cli=True
    )
    with caplog.at_level(logging.INFO, logger='test_masks_2D'):
        with pytest.raises(SystemExit):
            _run_kernel(tmp_path, 1, _Model(return_2D=False), kernel)
    assert 'Work with 3D segmentation masks' in caplog.text
    assert 'report this error' not in caplog.text
    assert 'Traceback' not in caplog.text
