"""Times of the steps and frames of a segmentation module run.

The window (`SegmStepsWidget` of `segmentation_module/widgets.py`) passes
on the kernel's events: a step starts (`SegmWorkerSignals.sigStep` of
`segmentation_module/main_window.py`) and frames are done (the bar
signals). It asks for the times it shows: each step's time, the time per
frame, the time left in the running step and, with several Positions, in
the whole run. No Qt here: `now` gives the time, so tests can drive it.

A step ends when the next one starts or when the run ends. A Position
starts with its first step and ends when the next Position starts or when
the run ends. A run that ends with an error ends its running step as
failed: that step and its Position are not done.

The texts are here too, for the window, the log window and the terminal
(`acdc -p` imports this module, so no Qt). While a step runs, the clock
line says where the run is, the same text in the log window and on the
terminal's last line (`terminal_line`):

    Position_2 (2 of 3) | Segmentation 7:41 | 33% [###-------] 1/3 | frame 2: 0:16

`line_parts` gives its parts, each only when it has a value; `fit` drops
them from the right to fit a terminal. When a Position is done, one record
line goes to the log (`position_line`):

    Position_1 done in 22:13: loading data 0:08, segmentation 22:03 (3
    frames, 7:21 per frame), tracking 0:01, saving 0:01
"""
import os
import time

# The steps of `cli.SegmKernel.run` and `SegmWorker.run_kernels`
# (`segmentation_module/main_window.py`), in their order
STEP_KEYS = ('load', 'segm', 'postprocess', 'track', 'save', 'measurements')
# The steps that report frames on the bar signals: segmentation every
# frame, a tracker some, all or none
FRAME_STEPS = ('segm', 'track')

# The steps in the clock line (capitalized) and the record line
STEP_WORDS = {
    'load': 'loading data',
    'segm': 'segmentation',
    'postprocess': 'post-processing',
    'track': 'tracking',
    'save': 'saving',
    'measurements': 'measurements',
}
# Between the parts of the clock line
SEPARATOR = ' | '
# Characters of the frame bar in the clock line
BAR_WIDTH = 10

# Weight of the newest frame in the average time per frame (as tqdm's)
SMOOTHING = 0.3
# A frame is slow past twice the usual time, and never before this
SLOW_MIN_SECONDS = 10


def clock_text(seconds):
    """`m:ss`, or `h:mm:ss` from one hour on."""
    seconds = max(0, round(seconds))
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    if hours:
        return f'{hours}:{minutes:02}:{seconds:02}'
    return f'{minutes}:{seconds:02}'


def frames_text(n):
    return f'{n} frame' if n == 1 else f'{n} frames'


def rate_text(seconds):
    """A time per frame: `0.05 s` under a second (two significant digits,
    `< 0.01 s` below), `8.4 s` under a minute, else as `clock_text`."""
    if seconds < 0.01:
        # Two frame events can reach the window in the same pass
        return '< 0.01 s'
    if seconds < 1:
        return f'{seconds:.2g} s'
    if seconds < 60:
        return f'{seconds:.1f} s'
    return clock_text(seconds)


def bar_text(done, total):
    """`33% [###-------] 1/3`: a bar of `done` out of `total`, at most
    full. No spaces in it: the log window wraps a long line at spaces."""
    done = min(done, total)
    filled = BAR_WIDTH*done // total
    bar = '#'*filled + '-'*(BAR_WIDTH - filled)
    return f'{100*done // total}% [{bar}] {done}/{total}'


def position_name(image_path):
    """The Position folder of an image file (`<Position>/Images/<file>`)."""
    return os.path.basename(os.path.dirname(os.path.dirname(image_path)))


def frames_to_report(key, frames):
    """The frames after which step `key` may be done. A tracker may not
    report the first frame, which needs no tracking, so it may be done one
    frame earlier: what runs after that (e.g. the lineage table) is not a
    frame."""
    return frames - 1 if key == 'track' else frames


def step_keys(postprocess, track, save, measurements):
    """The steps of each Position of a run, in the kernel's order."""
    skipped = {
        'postprocess': not postprocess,
        'track': not track,
        'save': not save,
        'measurements': not measurements,
    }
    return [key for key in STEP_KEYS if not skipped.get(key, False)]


class FrameRate:
    """Exponential weighted average of the time per frame, bias corrected.

    The formula of `tqdm.std.EMA`, which is not part of tqdm's public API.
    """
    def __init__(self):
        self.last = 0.0
        self.calls = 0

    def add(self, seconds):
        self.last = SMOOTHING*seconds + (1 - SMOOTHING)*self.last
        self.calls += 1

    def value(self):
        return self.last / (1 - (1 - SMOOTHING)**self.calls)


class Step:
    """One step of one Position. `frames` are the Position's frames, which
    count only for a step that reports frames."""
    def __init__(self, key, frames, start):
        self.key = key
        self.frames = frames
        self.start = start
        self.end = None
        self.frames_done = 0
        self.last_frame_end = start


class SegmRunClock:
    """The steps and frames of a run, and the times computed from them.

    Parameters
    ----------
    keys : list of str
        The steps of each Position (see `step_keys`).
    frames : list of int
        The frames of each Position.
    now : callable, optional
        Returns the time in seconds. Default is `time.monotonic`.
    """
    def __init__(self, keys, frames, now=time.monotonic):
        self.keys = keys
        self.frames = frames
        self.now = now
        # One dict per started Position, step key -> `Step`
        self.positions = []
        self.running = None
        # The step that was running when the run ended with an error
        self.failed = None
        self._rates = {}

    def start_step(self, key):
        t = self.now()
        self._end_running(t)
        if key == self.keys[0]:
            self.positions.append({})
        step = Step(key, self.frames[len(self.positions)-1], t)
        self.positions[-1][key] = step
        self.running = step

    def add_frames(self, n):
        """`n` frames of the running step are done, each in the same time."""
        t = self.now()
        step = self.running
        rate = self._rates.setdefault(step.key, FrameRate())
        rate.add((t - step.last_frame_end)/n)
        step.frames_done += n
        step.last_frame_end = t

    def end_run(self, failed=False):
        """End the run. With `failed` (an error), the running step failed."""
        if failed and self.running is not None:
            self.failed = self.running
        self._end_running(self.now())

    def _end_running(self, t):
        if self.running is not None:
            self.running.end = t
            self.running = None

    def step(self, key):
        """Step `key` of the last started Position, or None if it has not
        started."""
        if not self.positions:
            return None
        return self.positions[-1].get(key)

    def elapsed(self, step):
        end = self.now() if step.end is None else step.end
        return end - step.start

    def position_time(self, i):
        steps = list(self.positions[i].values())
        return sum(self.elapsed(step) for step in steps)

    def shows_frames(self, step):
        """Whether `step` counts its frames. Segmentation reports every
        frame; a tracker may report none, so it counts once it reported
        one in the run. A single frame has nothing to count before it."""
        if self.rate(step.key) is not None:
            return True
        return step.key == 'segm' and step.frames > 1

    def time_per_frame(self, step):
        """Seconds per frame that `step` reported, or None before its
        first."""
        if not step.frames_done:
            return None
        return (step.last_frame_end - step.start) / step.frames_done

    def rate(self, key):
        """Seconds per frame of the steps `key` so far (also of earlier
        Positions), or None before their first frame."""
        rate = self._rates.get(key)
        return None if rate is None else rate.value()

    def bar_frames(self, step):
        """The frames of `step` that a bar shows done: all of them once the
        step reported every frame it reports (`frames_to_report`)."""
        if step.frames_done >= frames_to_report(step.key, step.frames):
            return step.frames
        return step.frames_done

    def frame_elapsed(self):
        """Seconds since the running step's last frame, or None if all its
        frames are done."""
        step = self.running
        if step.frames_done >= frames_to_report(step.key, step.frames):
            return None
        return self.now() - step.last_frame_end

    def time_left(self):
        """Seconds left in the running step, or None before the step's
        first frame of the run and for a step that reports no frames."""
        step = self.running
        rate = self.rate(step.key)
        if rate is None:
            return None
        elapsed = self.frame_elapsed()
        if elapsed is None:
            return 0
        frames = frames_to_report(step.key, step.frames)
        frames_after = frames - step.frames_done - 1
        return max(0, rate - elapsed) + frames_after*rate

    def is_slow(self):
        """Whether the running frame takes more than twice the usual time
        and more than `SLOW_MIN_SECONDS`. Never before the step's first
        frame in the Position, which may carry the step's setup (writing
        the masks before tracking, preparing the whole stack)."""
        step = self.running
        rate = self.rate(step.key)
        elapsed = self.frame_elapsed()
        if rate is None or elapsed is None or not step.frames_done:
            return False
        return elapsed > max(2*rate, SLOW_MIN_SECONDS)

    def total_left(self):
        """Seconds left in the run, or None until the first Position is done.

        A step that reports frames is priced from its time per frame, any
        other from its time in the last finished Position, in proportion to
        the frames. Loading is not: it reads the whole file, whatever the
        stop frame.
        """
        if len(self.positions) < 2:
            return None
        last_done = self.positions[-2]
        last_frames = self.frames[len(self.positions)-2]

        def last_time(key, frames):
            step = last_done.get(key)
            if step is None:
                return 0
            if key == 'load':
                return self.elapsed(step)
            return self.elapsed(step)*frames/last_frames

        def price(key, frames):
            rate = self.rate(key)
            if rate is None:
                return last_time(key, frames)
            return frames_to_report(key, frames)*rate

        step = self.running
        i = len(self.positions) - 1
        left = self.time_left()
        if left is None:
            left = max(
                0, last_time(step.key, self.frames[i]) - self.elapsed(step)
            )
        for key in self.keys[self.keys.index(step.key)+1:]:
            left += price(key, self.frames[i])
        for frames in self.frames[i+1:]:
            left += sum(price(key, frames) for key in self.keys)
        return left


def frames_done_text(clock, step):
    """`3 frames, 7:21 per frame`: the Position's frames and the time per
    frame of those the step reported, or '' if it reported none. Some
    trackers don't report the first frame, which needs no tracking."""
    per_frame = clock.time_per_frame(step)
    if per_frame is None:
        return ''
    return f'{frames_text(step.frames)}, {rate_text(per_frame)} per frame'


def line_parts(clock, names, model_bar=None):
    """The parts of the clock line while a step of `clock` runs.

    Parameters
    ----------
    clock : SegmRunClock
        The run, with a running step.
    names : list of str
        The name of each Position (`position_name`).
    model_bar : tuple of int or None
        `(done, total)` of a bar the model opened for its own work
        (`cli.TerminalProgressBar.count`), such as preprocessing before its
        frames or labelling after them. While its count differs from the
        step's frames, the line shows it instead of them.

    Returns
    -------
    list of str
        The Position, the step and its time, then each only when it has a
        value: the bar of the step's frames (for a step that counts them)
        or of the model's own work, the running frame and its time, the
        time left in the step, the time left in all Positions and `slower
        than usual`.
    """
    step = clock.running
    i = len(clock.positions) - 1
    position = names[i]
    if len(clock.frames) > 1:
        position = f'{position} ({i + 1} of {len(clock.frames)})'
    word = STEP_WORDS[step.key].capitalize()
    parts = [position, f'{word} {clock_text(clock.elapsed(step))}']
    model_work = model_bar is not None and model_bar[0] != step.frames_done
    if model_work:
        # The step's running frame and time left don't cover this work
        parts.append(bar_text(*model_bar))
    elif clock.shows_frames(step):
        parts.append(bar_text(clock.bar_frames(step), step.frames))
        frame_elapsed = clock.frame_elapsed()
        if frame_elapsed is not None:
            parts.append(
                f'frame {step.frames_done + 1}: {clock_text(frame_elapsed)}'
            )
    left = None if model_work else clock.time_left()
    if left is not None:
        parts.append(f'{clock_text(left)} left')
    total = clock.total_left()
    if total is not None:
        parts.append(f'{clock_text(total)} left in all')
    if clock.is_slow():
        parts.append('slower than usual')
    return parts


def fit(parts, width):
    """The clock line in fewer than `width` characters: a line as wide as
    the terminal can wrap, and a carriage return can't clear a wrapped
    line. Parts go from the right, down to the Position and the step, then
    the text is cut."""
    limit = max(0, width - 1)
    parts = list(parts)
    text = SEPARATOR.join(parts)
    while len(text) > limit and len(parts) > 2:
        parts.pop()
        text = SEPARATOR.join(parts)
    return text[:limit]


def position_line(clock, i, name):
    """The record of Position `i`: its time, and each of its steps in order
    with its time (and its frames, for a step that reported some)."""
    steps = clock.positions[i]
    texts = []
    for key in clock.keys:
        step = steps.get(key)
        if step is None:
            continue
        text = f'{STEP_WORDS[key]} {clock_text(clock.elapsed(step))}'
        frames = frames_done_text(clock, step)
        if frames:
            text = f'{text} ({frames})'
        texts.append(text)
    total = clock_text(clock.position_time(i))
    return f'{name} done in {total}: {", ".join(texts)}'
