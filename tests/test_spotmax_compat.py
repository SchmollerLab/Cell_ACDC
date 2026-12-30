"""spotMAX (https://github.com/ElpadoCan/SpotMAX) keeps working with
Cell-ACDC: it imports many Cell-ACDC functions, some without any caller in
Cell-ACDC."""
import pytest

from cellacdc import io

pytestmark = pytest.mark.core


@pytest.mark.parametrize('files, channel_name, expected', [
    (['exp_mid.tif', 'exp_other.tif'], 'mid', 'exp_mid.tif'),
    (['exp_mid.tif', 'exp_mid_aligned.npz'], 'mid', 'exp_mid_aligned.npz'),
    (['exp_mid_aligned.npz', 'exp_mid_aligned.h5'], 'mid',
     'exp_mid_aligned.h5'),
    (['exp_segm.npy', 'exp_segm.npz'], 'segm', 'exp_segm.npz'),
    (['exp_mid.tif', 'exp_mid.npz'], 'mid.tif', 'exp_mid.tif'),
    (['exp_other.tif'], 'mid', ''),
])
def test_get_filepath_from_channel_name(
        tmp_path, files, channel_name, expected
    ):
    # Called by spotMAX only (ElpadoCan/SpotMAX#181)
    for file in files:
        (tmp_path / file).touch()

    filepath = io.get_filepath_from_channel_name(str(tmp_path), channel_name)

    assert filepath == (str(tmp_path / expected) if expected else '')
