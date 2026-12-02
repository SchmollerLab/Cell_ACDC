"""The times of the segmentation module's step list
(`segm_progress.SegmRunClock`), driven by a fake clock."""

import pytest

from cellacdc.myutils import segm_progress

pytestmark = pytest.mark.models


class _Time:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def _clock(keys=('load', 'segm', 'save'), frames=(3,)):
    now = _Time()
    clock = segm_progress.SegmRunClock(list(keys), list(frames), now=now)
    return clock, now


def _frames(clock, now, *seconds):
    for s in seconds:
        now.t += s
        clock.add_frames(1)


def _segmentation(clock, now):
    clock.start_step('load')
    now.t += 2
    clock.start_step('segm')


def test_step_keys_follow_the_kernel():
    keys = segm_progress.step_keys(
        postprocess=False, track=True, save=True, measurements=False
    )
    assert keys == ['load', 'segm', 'track', 'save']


def test_rate_is_the_bias_corrected_average():
    clock, now = _clock()
    _segmentation(clock, now)

    _frames(clock, now, 90, 90, 91)

    assert clock.rate('segm') == pytest.approx(90.46, abs=0.005)


def test_no_time_left_before_the_first_frame():
    clock, now = _clock()
    _segmentation(clock, now)
    now.t += 50

    assert clock.rate('segm') is None
    assert clock.time_left() is None


def test_time_left_counts_down():
    clock, now = _clock()
    _segmentation(clock, now)
    _frames(clock, now, 90)

    now.t += 41
    assert clock.time_left() == pytest.approx(49 + 90)
    now.t += 10
    assert clock.time_left() == pytest.approx(39 + 90)
    # Past the usual time, only the frame after the running one is left
    now.t += 60
    assert clock.time_left() == pytest.approx(90)

    # All frames done, the step still runs
    _frames(clock, now, 0, 90)
    now.t += 5
    assert clock.frame_elapsed() is None
    assert clock.time_left() == 0


def test_frame_is_slow_after_twice_the_usual_time():
    clock, now = _clock()
    _segmentation(clock, now)
    _frames(clock, now, 90)

    now.t += 179
    assert not clock.is_slow()
    now.t += 2
    assert clock.is_slow()


def test_fast_frames_are_slow_only_after_10_s():
    clock, now = _clock()
    _segmentation(clock, now)
    _frames(clock, now, 0.02, 0.02)

    now.t += 0.05
    assert not clock.is_slow()
    now.t += 9
    assert not clock.is_slow()
    now.t += 1
    assert clock.is_slow()


def test_a_positions_first_frame_is_never_slow():
    # It may carry the step's setup, e.g. writing the masks before tracking
    clock, now = _clock(frames=(3, 3))
    _segmentation(clock, now)
    _frames(clock, now, 90, 90, 90)
    clock.start_step('save')
    _segmentation(clock, now)

    now.t += 300
    assert not clock.is_slow()
    # The second frame is, past twice the rate with the first one in it
    clock.add_frames(1)
    now.t += 2*clock.rate('segm') + 1
    assert clock.is_slow()


def test_which_steps_count_their_frames():
    clock, now = _clock(keys=('load', 'segm', 'track', 'save'), frames=(3,))
    clock.start_step('load')
    assert not clock.shows_frames(clock.running)
    clock.start_step('segm')
    assert clock.shows_frames(clock.running)
    _frames(clock, now, 90, 90, 90)
    # A tracker only once it reported a frame
    clock.start_step('track')
    assert not clock.shows_frames(clock.running)
    assert clock.time_per_frame(clock.running) is None
    # Like the CellACDC tracker: frames 2 and 3, none for frame 1
    _frames(clock, now, 1, 1)
    assert clock.shows_frames(clock.running)
    assert clock.time_per_frame(clock.running) == pytest.approx(1)


def test_a_single_image_counts_no_frames_before_its_first():
    clock, now = _clock(frames=(1, 1))
    _segmentation(clock, now)
    assert not clock.shows_frames(clock.running)
    _frames(clock, now, 5)
    clock.start_step('save')

    _segmentation(clock, now)
    assert clock.shows_frames(clock.running)


def test_no_time_left_for_a_step_without_frames():
    clock, now = _clock(keys=('load', 'segm', 'track', 'save'))
    clock.start_step('load')
    now.t += 5
    assert clock.time_left() is None

    clock.start_step('segm')
    _frames(clock, now, 90, 90, 90)
    # A tracker that reports no frames
    clock.start_step('track')
    now.t += 20
    assert clock.time_left() is None
    assert not clock.is_slow()


def test_rate_carries_into_the_next_position():
    clock, now = _clock(frames=(3, 3))
    _segmentation(clock, now)
    _frames(clock, now, 90, 90, 90)
    clock.start_step('save')
    now.t += 1

    _segmentation(clock, now)

    assert clock.rate('segm') == pytest.approx(90)
    assert clock.time_left() == pytest.approx(3*90)


def test_total_time_left_from_the_end_of_the_first_position():
    clock, now = _clock(
        keys=('load', 'segm', 'track', 'save'), frames=(3, 3, 2)
    )
    _segmentation(clock, now)
    _frames(clock, now, 90, 90, 90)
    clock.start_step('track')
    now.t += 25
    clock.start_step('save')
    now.t += 1
    assert clock.total_left() is None

    clock.start_step('load')
    now.t += 1

    assert clock.position_time(0) == pytest.approx(2 + 3*90 + 25 + 1)
    # Position 2: 1 s of loading left, 3 frames, tracking and saving as
    # in Position 1. Position 3: the same with 2 frames
    rest_of_2 = 1 + 3*90 + 25 + 1
    position_3 = 2 + 2*90 + 25 + 1
    assert clock.total_left() == pytest.approx(rest_of_2 + position_3)
