"""The step list of the segmentation module's window (`segmWin`).

Under the bars, one row per step of the running Position: a status dot,
the step's name with a detail line, and its time on the right. A finished
step keeps its time, a step with frames also its frames and time per
frame; a waiting step shows only its name. The model's start is a
finished row above them. The widget also writes the window's progress
label and the time left next to the bars.

The window has little height, so finished things fold. From two finished
rows on (the model's start counts), they sit behind one line, `3 steps
done, 0:16`, that opens them on a click. With several Positions, one
finished Position gets a line, `Position_1 done in 6:09`; from two on,
one line, `12 Positions done, the last in 6:10`, opens a list of all of
them, at most `POSITIONS_LIST_ROWS` high, scrolled to the latest.

A 1 s timer moves the running step's clock, and a step or frame event
redraws at once. The times come from `segm_progress.SegmRunClock`.

A step counts its frames as `SegmRunClock.shows_frames` says. A tracker
that has not reported a frame in the run shows only the time so far and
says it has reported no frames yet, or, after a Position whose tracking
reported none, that it reports no frames.

A finished step with frames shows the Position's frames and the time per
frame of those it reported: some trackers don't report the first frame,
which needs no tracking.

While a step runs, the clock line (`segm_progress.line_parts`) is the
last line of the log window and, when the window was started from a
terminal, the terminal's last line (`terminal_line`). Both are redrawn
with the rows and go at the end of the run, on an error and when the
window closes.

When the run ends with an error, the step that was running gets a red
dot and stays in view, and its Position does not count as done.
"""
import sys

from qtpy.QtCore import QTimer, Qt
from qtpy.QtGui import QFontDatabase
from qtpy.QtWidgets import (
    QAbstractItemView, QGridLayout, QLabel, QListWidget, QToolButton,
    QVBoxLayout, QWidget
)

from cellacdc.myutils import segm_progress, terminal_line

# Rows of the kernel's steps (`main_window.SegmWorkerSignals.sigStep`)
STEP_NAMES = {
    'load': 'Loading data',
    'segm': 'Segmentation with {model}',
    'postprocess': 'Post-processing',
    'track': 'Tracking with {tracker}',
    'save': 'Saving',
    'measurements': 'Measurements',
}
DOT_COLORS = {
    'done': '#2b7649', 'running': '#2d6bb3', 'slow': '#e08a00',
    'failed': '#c0392b',
}
WAITING_COLOR = '#8a94a1'
# Rows of the opened list of finished Positions before it scrolls
POSITIONS_LIST_ROWS = 6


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
        """`status` is 'done', 'running', 'slow', 'failed' or 'waiting'."""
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


class FoldLine(QToolButton):
    """A line that opens and closes, on a click, what it sums up."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setCheckable(True)
        self.setAutoRaise(True)
        self.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.setArrowType(Qt.RightArrow)
        # A line like the rows, also when open (no pressed button look)
        self.setStyleSheet(
            'QToolButton { border: none; background: transparent; '
            'padding: 0px; }'
        )
        self.toggled.connect(self.setArrow)
        self.hide()

    def setArrow(self, isOpen):
        self.setArrowType(Qt.DownArrow if isOpen else Qt.RightArrow)


class SegmStepsWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.timer = QTimer(self)
        self.timer.setInterval(1000)
        self.timer.timeout.connect(self.redraw)
        # Until `startRun`
        self.clock = None
        self.logTerminal = None
        self.modelBar = None
        self.clockLineOn = False
        self.modelSeconds = None
        self.modelRow = StepRow()
        self.modelRow.hide()
        self.positionsLabel = QLabel()
        self.positionsLabel.hide()
        self.positionsFold = FoldLine()
        self.positionsList = QListWidget()
        self.positionsList.setSelectionMode(QAbstractItemView.NoSelection)
        self.positionsList.setFocusPolicy(Qt.NoFocus)
        self.positionsList.hide()
        self.stepsFold = FoldLine()
        self.rows = {}
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        for widget in (
                self.positionsLabel, self.positionsFold, self.positionsList,
                self.stepsFold, self.modelRow
            ):
            self._layout.addWidget(widget)
        for fold in (self.positionsFold, self.stepsFold):
            fold.toggled.connect(self.redraw)

    def setModelStart(self, modelName, seconds):
        self.modelName = modelName
        self.modelSeconds = seconds
        self.modelRow.setTexts(
            'done', f'Started {modelName}',
            time=segm_progress.clock_text(seconds)
        )
        self.modelRow.show()

    def startRun(
            self, clock, imagePaths, trackerName, progressLabel, etaLabel,
            logTerminal, modelBar, innerEtaLabel=None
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
        logTerminal : main_window.QTerminal
            The log window, whose last line is the clock line.
        modelBar : cli.TerminalProgressBar
            The model's own bar, whose count the clock line shows.
        innerEtaLabel : QLabel or None
            The label next to the inner bar (several Positions over time).
        """
        self.clock = clock
        self.names = [
            segm_progress.position_name(path) for path in imagePaths
        ]
        self.trackerName = trackerName
        self.progressLabel = progressLabel
        self.etaLabel = etaLabel
        self.innerEtaLabel = innerEtaLabel
        self.logTerminal = logTerminal
        self.modelBar = modelBar
        for key in clock.keys:
            self.rows[key] = StepRow()
            self._layout.addWidget(self.rows[key])
        self.clockLineOn = True
        terminal_line.start(sys.__stderr__)
        self.redraw()
        self.timer.start()

    def setStep(self, key):
        self.clock.start_step(key)
        self.redraw()

    def addFrames(self, n):
        self.clock.add_frames(n)
        self.redraw()

    def endRun(self, failed=False):
        """Stop the clocks. With `failed` (an error), the running step
        failed."""
        self.timer.stop()
        self.clearClockLine()
        if self.clock is None:
            return
        self.clock.end_run(failed)
        self.redraw()
        for label in (self.etaLabel, self.innerEtaLabel):
            if label is not None:
                label.setText('')

    def positionLine(self, i):
        """The record of the finished Position `i` (one line with the time
        of each step), or None if the run's clock didn't see it start."""
        clock = self.clock
        if clock is None or i >= len(clock.positions):
            return None
        return segm_progress.position_line(clock, i, self.names[i])

    def stepName(self, key):
        return STEP_NAMES[key].format(
            model=self.modelName, tracker=self.trackerName
        )

    def redraw(self):
        clock = self.clock
        if clock is None:
            # A fold line clicked before the run
            return
        self.drawPositions()
        for key, row in self.rows.items():
            self.drawRow(row, key)
        self.foldFinishedSteps()
        if clock.running is not None:
            self.drawLabels()
            self.drawClockLine()

    def drawClockLine(self):
        if not self.clockLineOn:
            return
        parts = segm_progress.line_parts(
            self.clock, self.names, self.modelBar.count()
        )
        self.logTerminal.setLiveLine(segm_progress.SEPARATOR.join(parts))
        terminal_line.draw(segm_progress.fit(parts, terminal_line.width()))

    def clearClockLine(self):
        """Take the clock line off the log window and the terminal, for the
        rest of the run: the worker may still send steps after a close."""
        if not self.clockLineOn:
            return
        self.clockLineOn = False
        self.logTerminal.clearLiveLine()
        terminal_line.stop()

    def drawPositions(self):
        clock = self.clock
        done = len(clock.positions)
        if clock.running is not None or clock.failed is not None:
            done -= 1
        if len(clock.frames) == 1:
            done = 0
        lines = [
            f'{self.names[i]} done in '
            f'{segm_progress.clock_text(clock.position_time(i))}'
            for i in range(done)
        ]
        self.positionsLabel.setText(lines[0] if done == 1 else '')
        self.positionsLabel.setVisible(done == 1)
        self.positionsFold.setVisible(done > 1)
        if done > 1:
            last = segm_progress.clock_text(clock.position_time(done - 1))
            self.positionsFold.setText(
                f'{done} Positions done, the last in {last}'
            )
        isOpen = done > 1 and self.positionsFold.isChecked()
        listWidget = self.positionsList
        # Finished Positions keep their times: rebuilt only for a new one,
        # so the timer doesn't undo the user's scrolling
        if isOpen and listWidget.count() != done:
            listWidget.clear()
            listWidget.addItems(lines)
            rows = min(done, POSITIONS_LIST_ROWS)
            listWidget.setFixedHeight(
                rows*listWidget.sizeHintForRow(0)
                + 2*listWidget.frameWidth()
            )
            listWidget.scrollToBottom()
        listWidget.setVisible(isOpen)

    def foldFinishedSteps(self):
        """From two finished rows on, show them only when the line that
        sums them up is open."""
        clock = self.clock
        finished = {}
        if self.modelSeconds is not None:
            finished[self.modelRow] = self.modelSeconds
        for key, row in self.rows.items():
            step = clock.step(key)
            if step not in (None, clock.running, clock.failed):
                finished[row] = clock.elapsed(step)
        fold = len(finished) > 1
        self.stepsFold.setVisible(fold)
        if fold:
            total = segm_progress.clock_text(sum(finished.values()))
            self.stepsFold.setText(f'{len(finished)} steps done, {total}')
        showFinished = not fold or self.stepsFold.isChecked()
        for row in (self.modelRow, *self.rows.values()):
            if row in finished:
                row.setVisible(showFinished)
            elif row is not self.modelRow:
                row.setVisible(True)

    def drawRow(self, row, key):
        clock = self.clock
        name = self.stepName(key)
        step = clock.step(key)
        if step is None:
            row.setTexts('waiting', name)
            return

        time = segm_progress.clock_text(clock.elapsed(step))
        if step is clock.failed:
            row.setTexts('failed', name, 'Stopped by an error', time)
            return

        if step is not clock.running:
            detail = segm_progress.frames_done_text(clock, step)
            row.setTexts('done', name, detail, time)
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
            detail = segm_progress.frames_done_text(clock, step)
        else:
            detail = (
                f'Frame {step.frames_done + 1} of {step.frames}: '
                f'{segm_progress.clock_text(frameElapsed)} so far'
            )
            if rate is not None:
                detail = (
                    f'{detail}, frames take about '
                    f'{segm_progress.rate_text(rate)}'
                )
        if rate is None:
            left = 'time left after frame 1'
        else:
            left = f'about {segm_progress.clock_text(clock.time_left())} left'
        warning = ''
        if clock.is_slow():
            warning = (
                'Slower than usual: earlier frames took about '
                f'{segm_progress.rate_text(rate)}.'
            )
        status = 'slow' if warning else 'running'
        row.setTexts(status, name, detail, time, left, warning)

    def stepLeftText(self):
        clock = self.clock
        step = clock.running
        if not clock.shows_frames(step):
            return f'{segm_progress.clock_text(clock.elapsed(step))} so far'
        if clock.rate(step.key) is None:
            return 'after frame 1'
        return f'{segm_progress.clock_text(clock.time_left())} left'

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
            self.etaLabel.setText(
                f'{segm_progress.clock_text(total)} left in all'
            )
