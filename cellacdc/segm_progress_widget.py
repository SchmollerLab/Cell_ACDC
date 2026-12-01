"""The step list of the segmentation module's window (`segm.segmWin`).

Under the bars, one row per step of the running Position: a status dot,
the step's name with a detail line, and its time on the right. A finished
step keeps its time, a step with frames also its frames and time per
frame. Above the rows, the model's start and one line per finished
Position. The widget also writes the window's progress label and the time
left next to the bars.

A 1 s timer moves the running step's clock, and a step or frame event
redraws at once. The times come from `segm_progress.SegmRunClock`.

A step counts its frames as `SegmRunClock.shows_frames` says. A tracker
that has not reported a frame in the run shows only the time so far and
says it has reported no frames yet, or, after a Position whose tracking
reported none, that it reports no frames.

A finished step with frames shows the Position's frames and the time per
frame of those it reported: some trackers don't report the first frame,
which needs no tracking.

With more than 3 finished Positions, the first line counts the earlier
ones and only the last two get a line of their own.
"""
import os

from qtpy.QtCore import QTimer, Qt
from qtpy.QtGui import QFontDatabase
from qtpy.QtWidgets import QGridLayout, QLabel, QVBoxLayout, QWidget

from .segm_progress import FRAME_STEPS

# Rows of the kernel's steps (`segm.SegmWorkerSignals.sigStep`)
STEP_NAMES = {
    'load': 'Loading data',
    'segm': 'Segmentation with {model}',
    'postprocess': 'Post-processing',
    'track': 'Tracking with {tracker}',
    'save': 'Saving',
    'measurements': 'Measurements',
}
DOT_COLORS = {'done': '#2b7649', 'running': '#2d6bb3', 'slow': '#e08a00'}
WAITING_COLOR = '#8a94a1'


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


class StepRow(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.dot = QLabel()
        self.dot.setFixedSize(10, 10)
        self.name = QLabel()
        self.detail = QLabel()
        self.warning = QLabel()
        self.warning.setStyleSheet(f'color: {DOT_COLORS["slow"]};')
        self.time = QLabel()
        self.left = QLabel()
        fixedFont = QFontDatabase.systemFont(QFontDatabase.FixedFont)
        self.time.setFont(fixedFont)
        self.left.setFont(fixedFont)
        for label in (self.detail, self.left):
            label.setStyleSheet('color: gray;')

        layout = QGridLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setVerticalSpacing(0)
        layout.addWidget(self.dot, 0, 0)
        layout.addWidget(self.name, 0, 1)
        layout.addWidget(self.time, 0, 2, alignment=Qt.AlignRight)
        layout.addWidget(self.detail, 1, 1)
        layout.addWidget(self.left, 1, 2, alignment=Qt.AlignRight)
        layout.addWidget(self.warning, 2, 1)
        layout.setColumnStretch(1, 1)

    def setTexts(self, status, name, detail='', time='', left='', warning=''):
        """`status` is 'done', 'running', 'slow' or 'waiting'."""
        if status == 'waiting':
            dotStyle = f'border: 2px solid {WAITING_COLOR};'
        else:
            dotStyle = f'background: {DOT_COLORS[status]};'
        self.dot.setStyleSheet(f'{dotStyle} border-radius: 5px;')
        self.name.setEnabled(status != 'waiting')
        texts = (
            (self.name, name), (self.detail, detail), (self.time, time),
            (self.left, left), (self.warning, warning),
        )
        for label, text in texts:
            label.setText(text)
            label.setVisible(bool(text))


class SegmStepsWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.timer = QTimer(self)
        self.timer.setInterval(1000)
        self.timer.timeout.connect(self.redraw)
        # Until `startRun`
        self.clock = None
        self.modelRow = StepRow()
        self.modelRow.hide()
        self.positionsLabel = QLabel()
        self.positionsLabel.hide()
        self.rows = {}
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.addWidget(self.modelRow)
        self._layout.addWidget(self.positionsLabel)

    def setModelStart(self, modelName, seconds):
        self.modelName = modelName
        self.modelRow.setTexts(
            'done', f'Started {modelName}', time=clock_text(seconds)
        )
        self.modelRow.show()

    def startRun(
            self, clock, imagePaths, trackerName, progressLabel, etaLabel,
            innerEtaLabel=None
        ):
        """Show the steps of `clock`'s run and start the clocks.

        Parameters
        ----------
        clock : segm_progress.SegmRunClock
            The run's steps and frames, before its first step.
        imagePaths : list of str
            The image file of each Position (`<Position>/Images/<file>`).
        trackerName : str
            Name of the tracker, '' without tracking.
        progressLabel, etaLabel : QLabel
            The window's progress label and the label next to the main
            bar.
        innerEtaLabel : QLabel or None
            The label next to the inner bar (several Positions over time).
        """
        self.clock = clock
        self.names = [
            os.path.basename(os.path.dirname(os.path.dirname(path)))
            for path in imagePaths
        ]
        self.trackerName = trackerName
        self.progressLabel = progressLabel
        self.etaLabel = etaLabel
        self.innerEtaLabel = innerEtaLabel
        for key in clock.keys:
            self.rows[key] = StepRow()
            self._layout.addWidget(self.rows[key])
        self.redraw()
        self.timer.start()

    def setStep(self, key):
        self.clock.start_step(key)
        self.redraw()

    def addFrames(self, n):
        self.clock.add_frames(n)
        self.redraw()

    def endRun(self):
        self.timer.stop()
        if self.clock is None:
            return
        self.clock.end_run()
        self.redraw()
        for label in (self.etaLabel, self.innerEtaLabel):
            if label is not None:
                label.setText('')

    def stepName(self, key):
        return STEP_NAMES[key].format(
            model=self.modelName, tracker=self.trackerName
        )

    def redraw(self):
        clock = self.clock
        done = len(clock.positions)
        if clock.running is not None:
            done -= 1
        lines = []
        if len(clock.frames) > 1:
            lines = [
                f'{self.names[i]} done in '
                f'{clock_text(clock.position_time(i))}'
                for i in range(done)
            ]
        if len(lines) > 3:
            lines = [f'{done - 2} Positions done', *lines[-2:]]
        self.positionsLabel.setText('\n'.join(lines))
        self.positionsLabel.setVisible(bool(lines))
        for key, row in self.rows.items():
            self.drawRow(row, key)
        if clock.running is not None:
            self.drawLabels()

    def drawRow(self, row, key):
        clock = self.clock
        name = self.stepName(key)
        step = clock.step(key)
        if step is None:
            frames = clock.frames[max(0, len(clock.positions) - 1)]
            detail = frames_text(frames) if key in FRAME_STEPS else ''
            row.setTexts('waiting', name, detail)
            return

        time = clock_text(clock.elapsed(step))
        if step is not clock.running:
            row.setTexts('done', name, self.framesDoneText(step), time)
            return

        if not clock.shows_frames(step):
            detail = ''
            if key == 'track' and len(clock.positions) > 1:
                # A finished Position's tracking reported no frames
                detail = (
                    f'{self.trackerName} reports no frames, so only the '
                    'time so far'
                )
            elif key == 'track':
                detail = (
                    f'{self.trackerName} has reported no frames yet, so '
                    'only the time so far'
                )
            row.setTexts('running', name, detail, time)
            return

        rate = clock.rate(key)
        frameElapsed = clock.frame_elapsed()
        if frameElapsed is None:
            detail = self.framesDoneText(step)
        else:
            detail = (
                f'Frame {step.frames_done + 1} of {step.frames}: '
                f'{clock_text(frameElapsed)} so far'
            )
            if rate is not None:
                detail = f'{detail}, frames take about {rate_text(rate)}'
        if rate is None:
            left = 'time left after frame 1'
        else:
            left = f'about {clock_text(clock.time_left())} left'
        warning = ''
        if clock.is_slow():
            warning = (
                'Slower than usual: earlier frames took about '
                f'{rate_text(rate)}.'
            )
        status = 'slow' if warning else 'running'
        row.setTexts(status, name, detail, time, left, warning)

    def framesDoneText(self, step):
        perFrame = self.clock.time_per_frame(step)
        if perFrame is None:
            return ''
        frames = frames_text(step.frames)
        return f'{frames}, {rate_text(perFrame)} per frame'

    def stepLeftText(self):
        clock = self.clock
        step = clock.running
        if not clock.shows_frames(step):
            return f'{clock_text(clock.elapsed(step))} so far'
        if clock.rate(step.key) is None:
            return 'after frame 1'
        return f'{clock_text(clock.time_left())} left'

    def drawLabels(self):
        clock = self.clock
        i = len(clock.positions) - 1
        numPos = len(clock.frames)
        position = self.names[i]
        if numPos > 1:
            position = f'{position} ({i + 1} of {numPos})'
        stepName = self.stepName(clock.running.key)
        self.progressLabel.setText(f'{position}: {stepName}')
        if numPos == 1:
            self.etaLabel.setText(self.stepLeftText())
            return

        if self.innerEtaLabel is not None:
            self.innerEtaLabel.setText(self.stepLeftText())
        total = clock.total_left()
        if total is None:
            self.etaLabel.setText(f'all: after {self.names[0]}')
        else:
            self.etaLabel.setText(f'{clock_text(total)} left in all')
