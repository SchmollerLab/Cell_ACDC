"""Tests of the propagation of whitelist changes to other frames
(`guiWin.whitelistPropagateIDs` -> `guiWin.whitelistUpdateLab`): the labels
of every changed frame are updated, the current frame is loaded again and
the images are redrawn only once at the end (redrawing after each frame
froze the GUI for seconds on Left after an ID edit behind the last visited
frame).

The `guiWin` methods are tested on fake `self` objects (no main window).
"""
from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from cellacdc.gui.main_window import window as gui_window
from cellacdc import whitelist
from cellacdc.gui.main_window import whitelist_ids  # noqa: F401 (related tests)

pytestmark = pytest.mark.gui

NUM_FRAMES = 8


def _bind(host, *names):
    for name in names:
        func = getattr(gui_window.guiWin, name)
        func = getattr(func, '__wrapped__', func)
        setattr(host, name, MethodType(func, host))


def _frame_lab():
    lab = np.zeros((6, 8), dtype=np.uint32)
    lab[0:2, 0:2] = 1
    lab[0:2, 4:6] = 2
    lab[4:6, 5:8] = 3
    return lab


class _FakeWhitelist:
    def __init__(self, update_frames):
        self._debug = False
        self._update_frames = update_frames
        self.originalLabs = [_frame_lab() for _ in range(NUM_FRAMES)]

    def propagateIDs(self, frame_i, allData_li, **kwargs):
        return list(self._update_frames)

    def get(self, frame_i, try_create_new_whitelists=False):
        return {1, 3}


def _make_host(current_frame_i, update_frames, fail_on_frame=None):
    allData_li = [
        {'labels': _frame_lab(), 'regionprops': None, 'acdc_df': None}
        for _ in range(NUM_FRAMES)
    ]
    posData = SimpleNamespace(
        frame_i=current_frame_i,
        allData_li=allData_li,
        whitelist=_FakeWhitelist(update_frames),
        segm_data=np.array([_frame_lab() for _ in range(NUM_FRAMES)]),
        lab=allData_li[current_frame_i]['labels'].copy(),
        rp=None,
        IDs=[1, 2, 3],
    )
    host = SimpleNamespace(
        data=[posData],
        pos_i=0,
        modeComboBox=SimpleNamespace(
            currentText=lambda: 'Segmentation and Tracking'
        ),
        loaded_frames=[],
        stored_frames=[],
    )

    def get_data(*args, **kwargs):
        frame_i = posData.frame_i
        if frame_i == fail_on_frame:
            raise RuntimeError('failed to load frame')
        host.loaded_frames.append(frame_i)
        posData.lab = allData_li[frame_i]['labels'].copy()
        posData.IDs = [int(ID) for ID in np.unique(posData.lab) if ID > 0]

    def store_data(*args, **kwargs):
        host.stored_frames.append(posData.frame_i)
        allData_li[posData.frame_i]['labels'] = posData.lab.copy()

    host.get_data = Mock(side_effect=get_data)
    host.store_data = Mock(side_effect=store_data)
    host.update_rp = Mock()
    host.updateAllImages = Mock()
    host.setAllTextAnnotations = Mock()
    host.whitelistInitNewFrames = Mock(return_value=(False, []))
    host.whitelistIDsUpdateText = Mock()
    host.whitelistSetViewOGIDsToggle = Mock()
    host.whitelistTrackOGCurr = Mock()
    host.whitelistCheckOriginalLabels = Mock(return_value=True)
    _bind(host, 'whitelistPropagateIDs', 'whitelistUpdateLab')
    return host, posData


def _IDs(lab):
    return {int(ID) for ID in np.unique(lab) if ID > 0}


def test_propagation_redraws_and_reloads_the_current_frame_once():
    current_frame_i = 1
    update_frames = [(i, set(), {2}, False) for i in range(2, NUM_FRAMES)]
    host, posData = _make_host(current_frame_i, update_frames)

    host.whitelistPropagateIDs(update_lab=True)

    for i in range(2, NUM_FRAMES):
        assert _IDs(posData.allData_li[i]['labels']) == {1, 3}
    # Frames not in the update list keep their objects
    assert _IDs(posData.allData_li[0]['labels']) == {1, 2, 3}
    assert _IDs(posData.allData_li[1]['labels']) == {1, 2, 3}

    assert posData.frame_i == current_frame_i
    assert _IDs(posData.lab) == {1, 2, 3}
    # Each changed frame is loaded once, the current frame once at the end
    assert host.loaded_frames == [*range(2, NUM_FRAMES), current_frame_i]
    assert host.updateAllImages.call_count == 1
    assert host.setAllTextAnnotations.call_count == 1


def test_propagation_updates_the_current_frame_in_the_list():
    current_frame_i = 3
    update_frames = [
        (3, set(), {2}, False), (5, set(), {2}, False),
        (5, set(), {2}, False),
    ]
    host, posData = _make_host(current_frame_i, update_frames)

    host.whitelistPropagateIDs(update_lab=True)

    assert posData.frame_i == current_frame_i
    assert _IDs(posData.lab) == {1, 3}
    assert _IDs(posData.allData_li[3]['labels']) == {1, 3}
    assert _IDs(posData.allData_li[5]['labels']) == {1, 3}
    assert host.updateAllImages.call_count == 1


def test_propagation_adds_IDs_from_the_original_labels():
    current_frame_i = 0
    host, posData = _make_host(current_frame_i, [])
    for i in (2, 3):
        posData.allData_li[i]['labels'][posData.allData_li[i]['labels'] == 2] = 0
    posData.whitelist._update_frames = [
        (2, {2}, set(), False), (3, {2}, set(), False)
    ]

    host.whitelistPropagateIDs(update_lab=True)

    for i in (2, 3):
        assert _IDs(posData.allData_li[i]['labels']) == {1, 2, 3}
    assert posData.frame_i == current_frame_i
    assert host.updateAllImages.call_count == 1


def test_nothing_to_propagate_does_not_redraw():
    host, posData = _make_host(2, [])

    host.whitelistPropagateIDs(update_lab=True)

    assert host.updateAllImages.call_count == 0
    assert host.loaded_frames == []
    assert posData.frame_i == 2


def test_frame_without_changes_does_not_stay_current_without_its_data():
    host, posData = _make_host(1, [])

    host.whitelistUpdateLab(
        frame_i=4, IDs_to_add=set(), IDs_to_remove=set(),
        restore_frame=False, redraw=False
    )

    # Its data was never loaded: the current frame must stay frame 1
    assert posData.frame_i == 1
    assert host.loaded_frames == []


def test_failed_frame_update_restores_the_current_frame():
    current_frame_i = 1
    update_frames = [(i, set(), {2}, False) for i in range(2, 6)]
    host, posData = _make_host(current_frame_i, update_frames, fail_on_frame=4)

    with pytest.raises(RuntimeError):
        host.whitelistPropagateIDs(update_lab=True)

    assert posData.frame_i == current_frame_i
    assert host.loaded_frames[-1] == current_frame_i


def test_single_frame_update_still_restores_and_redraws_by_default():
    host, posData = _make_host(1, [])

    host.whitelistUpdateLab(frame_i=4, IDs_to_remove={2})

    assert _IDs(posData.allData_li[4]['labels']) == {1, 3}
    assert posData.frame_i == 1
    assert host.loaded_frames == [4, 1]
    assert host.updateAllImages.call_count == 1


def _box_host(whitelistIDs):
    """Frame 1 shown, with objects 3 and 4."""
    wl = whitelist.Whitelist(total_frames=2)
    wl.whitelistIDs = {0: {2}, 1: set(whitelistIDs)}
    host = SimpleNamespace(
        whitelistIDsButton=SimpleNamespace(isChecked=lambda: True),
        data=[SimpleNamespace(whitelist=wl, frame_i=1, IDs=[3, 4])],
        pos_i=0, highlightLabelID=Mock(), removeHighlightLabelID=Mock(),
        whitelistUpdateTempLayer=Mock(), whitelistIDsToolbar=Mock(),
    )
    _bind(host, 'whitelistIDsChanged')
    return host, wl


def test_box_keeps_whitelisted_IDs_the_frame_does_not_have():
    """ID 2 is whitelisted but the frame has no object 2 (the tracker gave
    the cell a new ID): no "not existing" warning, and deleting it from
    the box removes it."""
    host, wl = _box_host({2})
    lineEdit = host.whitelistIDsToolbar.whitelistLineEdit

    host.whitelistIDsChanged({2, 3})

    assert wl.whitelistIDs[1] == {2, 3}
    lineEdit.warnNotExistingID.assert_not_called()
    host.highlightLabelID.assert_called_once_with(3)

    host.whitelistIDsChanged({3})

    assert wl.whitelistIDs[1] == {3}

    host.whitelistIDsChanged({3, 9})  # 9 exists nowhere: refused

    assert wl.whitelistIDs[1] == {3}
    lineEdit.warnNotExistingID.assert_called_once_with()
