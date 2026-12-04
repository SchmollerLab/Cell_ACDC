"""Times of the steps and frames of a segmentation module run.

The window (`SegmStepsWidget` of `segmentation_module/widgets.py`) passes
on the kernel's events: a step starts (`SegmWorkerSignals.sigStep` of
`segmentation_module/main_window.py`) and frames are done (the bar
signals). It asks for the times it shows: each step's time, the time per
frame, the time left in the running step and, with several Positions, in
the whole run. No Qt here: `now` gives the time, so tests can drive it.

A step ends when the next one starts or when the run ends. A Position
starts with its first step and ends when the next Position starts or when
the run ends.
"""
import time

# The steps of `cli.SegmKernel.run` and `SegmWorker.run_kernels`
# (`segmentation_module/main_window.py`), in their order
STEP_KEYS = ('load', 'segm', 'postprocess', 'track', 'save', 'measurements')
# The steps that report frames on the bar signals: segmentation every
# frame, a tracker some, all or none
FRAME_STEPS = ('segm', 'track')

# Weight of the newest frame in the average time per frame (as tqdm's)
SMOOTHING = 0.3
# A frame is slow past twice the usual time, and never before this
SLOW_MIN_SECONDS = 10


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

    def end_run(self):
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

    def frame_elapsed(self):
        """Seconds since the running step's last frame, or None if all its
        frames are done."""
        step = self.running
        if step.frames_done >= step.frames:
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
        frames_after = step.frames - step.frames_done - 1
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
        other from its time in the last finished Position.
        """
        if len(self.positions) < 2:
            return None
        last_done = self.positions[-2]

        def last_time(key):
            step = last_done.get(key)
            return 0 if step is None else self.elapsed(step)

        def price(key, frames):
            rate = self.rate(key)
            return last_time(key) if rate is None else frames*rate

        step = self.running
        left = self.time_left()
        if left is None:
            left = max(0, last_time(step.key) - self.elapsed(step))
        i = len(self.positions) - 1
        for key in self.keys[self.keys.index(step.key)+1:]:
            left += price(key, self.frames[i])
        for frames in self.frames[i+1:]:
            left += sum(price(key, frames) for key in self.keys)
        return left
