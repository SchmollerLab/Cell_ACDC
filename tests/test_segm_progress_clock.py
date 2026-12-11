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
    # in Position 1. Position 3: the same loading, and the rest for 2 frames
    # of 3
    rest_of_2 = 1 + 3*90 + 25 + 1
    position_3 = 2 + 2*90 + (25 + 1)*2/3
    assert clock.total_left() == pytest.approx(rest_of_2 + position_3)


# The clock line and the record line

_NAMES = ['Position_1', 'Position_2', 'Position_3']


def _line(clock):
    return segm_progress.line_parts(clock, _NAMES)


def test_clock_line_while_loading():
    clock, now = _clock()
    clock.start_step('load')
    now.t += 8

    assert _line(clock) == ['Position_1', 'Loading data 0:08']


def test_clock_line_before_and_after_the_first_frame():
    clock, now = _clock()
    _segmentation(clock, now)
    now.t += 16
    # No time left before a frame is done
    assert _line(clock) == [
        'Position_1', 'Segmentation 0:16', '0% [----------] 0/3', 'frame 1: 0:16'
    ]

    now.t += 74
    clock.add_frames(1)
    now.t += 16
    assert _line(clock) == [
        'Position_1', 'Segmentation 1:46', '33% [###-------] 1/3', 'frame 2: 0:16',
        '2:44 left',
    ]


def test_frame_bar():
    texts = [
        segm_progress.bar_text(done, total)
        for done, total in ((0, 3), (1, 3), (2, 3), (3, 3), (1, 40), (4, 3))
    ]
    assert texts == [
        '0% [----------] 0/3', '33% [###-------] 1/3',
        '66% [######----] 2/3', '100% [##########] 3/3',
        '2% [----------] 1/40',
        # A step that reports more frames than the Position has
        '100% [##########] 3/3',
    ]


def test_clock_line_after_a_steps_last_frame():
    # The step goes on after its last frame (a tracker's table, say)
    clock, now = _clock(keys=('load', 'segm', 'track', 'save'))
    _segmentation(clock, now)
    _frames(clock, now, 90, 90, 90)
    now.t += 3

    assert _line(clock) == [
        'Position_1', 'Segmentation 4:33', '100% [##########] 3/3', '0:00 left'
    ]


def test_clock_line_shows_the_models_own_work():
    # A model that preprocesses and labels the frames on a bar of its own,
    # before and after the frames it reports
    clock, now = _clock(frames=(40,))
    _segmentation(clock, now)
    now.t += 12
    assert segm_progress.line_parts(clock, _NAMES, model_bar=(12, 40)) == [
        'Position_1', 'Segmentation 0:12', '30% [###-------] 12/40'
    ]

    _frames(clock, now, *[2]*40)
    assert segm_progress.line_parts(clock, _NAMES, model_bar=(5, 40)) == [
        'Position_1', 'Segmentation 1:32', '12% [#---------] 5/40'
    ]
    # A model bar that counts the step's frames
    assert segm_progress.line_parts(clock, _NAMES, model_bar=(40, 40)) == (
        _line(clock)
    )


def test_clock_line_after_the_tracker_returned():
    # Like the CellACDC tracker: frames 2 and 3, none for frame 1, then a
    # minute for its lineage table
    clock, now = _clock(keys=('load', 'segm', 'track', 'save'))
    _segmentation(clock, now)
    _frames(clock, now, 90, 90, 90)
    clock.start_step('track')
    _frames(clock, now, 1, 1)
    now.t += 60

    line = _line(clock)
    assert line[:3] == [
        'Position_1', 'Tracking 1:02', '100% [##########] 3/3'
    ]
    assert not any(part.startswith('frame ') for part in line)
    assert 'slower than usual' not in line


def test_clock_line_of_a_tracker_that_reports_no_frames():
    clock, now = _clock(keys=('load', 'segm', 'track', 'save'))
    _segmentation(clock, now)
    _frames(clock, now, 90, 90, 90)
    clock.start_step('track')
    now.t += 12

    assert _line(clock) == ['Position_1', 'Tracking 0:12']


def test_clock_line_with_several_positions():
    clock, now = _clock(frames=(3, 3, 3))
    _segmentation(clock, now)
    now.t += 5
    # No total before the first Position is done
    assert _line(clock) == [
        'Position_1 (1 of 3)', 'Segmentation 0:05', '0% [----------] 0/3',
        'frame 1: 0:05',
    ]

    now.t += 85
    _frames(clock, now, 0, 90, 90)
    clock.start_step('save')
    now.t += 1
    clock.start_step('load')
    now.t += 2
    # 2 s of loading, 3 frames and 1 s of saving, twice, less 2 s
    assert _line(clock) == [
        'Position_2 (2 of 3)', 'Loading data 0:02', '9:04 left in all'
    ]


def test_clock_line_says_when_a_frame_is_slow():
    clock, now = _clock()
    _segmentation(clock, now)
    _frames(clock, now, 90)
    now.t += 181

    assert _line(clock)[-1] == 'slower than usual'


def test_fit_drops_parts_from_the_right_then_cuts():
    parts = [
        'Position_2 (2 of 3)', 'Segmentation 7:41', '33% [###-------] 1/3',
        'frame 2: 0:16', '14:30 left', '37:20 left in all',
    ]
    full = ' | '.join(parts)

    assert segm_progress.fit(parts, len(full) + 1) == full
    # Never as wide as the terminal: a full row can wrap
    assert segm_progress.fit(parts, len(full)) == ' | '.join(parts[:5])
    assert segm_progress.fit(parts, 40) == (
        'Position_2 (2 of 3) | Segmentation 7:41'
    )
    assert segm_progress.fit(parts, 20) == 'Position_2 (2 of 3)'
    for width in range(0, len(full) + 2):
        assert len(segm_progress.fit(parts, width)) <= max(0, width - 1)


def test_record_line_of_a_position():
    clock, now = _clock(
        keys=('load', 'segm', 'track', 'save'), frames=(3, 3)
    )
    clock.start_step('load')
    now.t += 8
    clock.start_step('segm')
    _frames(clock, now, 441, 441, 441)
    now.t += 2
    clock.start_step('track')
    # Like the CellACDC tracker: frames 2 and 3, none for frame 1
    _frames(clock, now, 1, 1)
    clock.start_step('save')
    now.t += 1
    # The record is written before the next Position starts
    assert segm_progress.position_line(clock, 0, 'Position_1') == (
        'Position_1 done in 22:16: loading data 0:08, segmentation 22:05 '
        '(3 frames, 7:21 per frame), tracking 0:02 '
        '(3 frames, 1.0 s per frame), saving 0:01'
    )


def test_record_line_of_a_tracker_with_no_frames():
    clock, now = _clock(keys=('load', 'segm', 'track', 'save'), frames=(1,))
    _segmentation(clock, now)
    _frames(clock, now, 5)
    clock.start_step('track')
    now.t += 3
    clock.start_step('save')
    now.t += 1
    clock.end_run()

    assert segm_progress.position_line(clock, 0, 'Position_1') == (
        'Position_1 done in 0:11: loading data 0:02, segmentation 0:05 '
        '(1 frame, 5.0 s per frame), tracking 0:03, saving 0:01'
    )


def test_steps_without_frames_are_priced_by_the_frames():
    """Stop frames 10, 300 and 300: post-processing and saving of Position_1
    tell little about the 300 frames of the others, loading tells as much
    (it reads the whole file)."""
    clock, now = _clock(
        keys=('load', 'segm', 'postprocess', 'save'), frames=(10, 300, 300)
    )
    _segmentation(clock, now)
    _frames(clock, now, *[1]*10)
    clock.start_step('postprocess')
    now.t += 5
    clock.start_step('save')
    now.t += 2
    clock.start_step('load')

    # Position 2: loading as Position 1's, 300 frames of 1 s, and
    # post-processing and saving 30 times Position 1's
    position = 2 + 300 + 30*(5 + 2)
    assert clock.total_left() == pytest.approx(2*position)


def test_a_tracker_that_skips_the_first_frame_is_done_after_the_rest():
    """After the frames it reports, the tracker has returned: the time after
    it (e.g. the lineage table) is no frame, and never slow."""
    clock, now = _clock(keys=('load', 'segm', 'track', 'save'), frames=(3,))
    _segmentation(clock, now)
    _frames(clock, now, 90, 90, 90)
    clock.start_step('track')
    _frames(clock, now, 1, 1)
    now.t += 60

    assert clock.frame_elapsed() is None
    assert clock.time_left() == 0
    assert not clock.is_slow()


def test_an_error_ends_the_running_step_as_failed():
    clock, now = _clock()
    _segmentation(clock, now)
    now.t += 30

    clock.end_run(failed=True)
    clock.end_run()

    assert clock.failed is clock.step('segm')
    assert clock.running is None
    assert clock.elapsed(clock.failed) == 30
