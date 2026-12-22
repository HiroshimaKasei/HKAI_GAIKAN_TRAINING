"""The Speed Test tab of the Results page: is the displayed model fast enough on this PC?

One question, two choices (target rate and test length), one button and one answer.  The model, its
test images and the processor are those of the displayed run, so there is nothing else to select.
The panel only displays: ``MainWindow`` runs the test in its own process and hands over the result.
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from app.core.speed_test import (
    DEFAULT_TARGET_FPS,
    DEFAULT_TEST_LENGTH,
    MAXIMUM_FPS,
    MINIMUM_FPS,
    TEST_LENGTHS,
    VERDICT_STABLE,
    VERDICT_TIGHT,
    VERDICT_TOO_SLOW,
    VERDICT_UNSTABLE,
    SpeedTestRequest,
    SpeedTestResult,
    format_milliseconds,
)
from app.ui.action_layout import ActionLayout
from app.ui.charts import SpeedTestChart
from app.ui.pages.dataset_page import StatTile

TEST_LENGTH_TITLES = {30: "30 seconds", 120: "2 minutes", 600: "10 minutes"}

# Verdict -> (banner state, sentence). The numbers are filled in after translation.
VERDICT_SENTENCES = {
    VERDICT_STABLE: ("ok", "✓ Fast enough. This PC keeps {target} FPS steadily: all {count} images were judged in time."),
    VERDICT_TIGHT: (
        "warning",
        "! Just fast enough. All {count} images were judged in time at {target} FPS, but with almost no reserve. "
        "Up to {steady} FPS is safe.",
    ),
    VERDICT_UNSTABLE: (
        "warning",
        "! Not steady. {missed} of {count} images were not judged in time at {target} FPS. "
        "Close other programs and test again, or use a lower rate.",
    ),
    VERDICT_TOO_SLOW: (
        "error",
        "✕ Too slow for {target} FPS. {missed} of {count} images were not judged in time. "
        "This model can keep about {steady} FPS on this PC. For more, try a faster model on Compare Models.",
    ),
}

NO_RUN = "Train a model first. Then its speed can be tested here."
RUN_FOLDER_MISSING = "The folder of this run was not found, so its speed cannot be tested."


def rate_text(fps: float) -> str:
    """Write a rate without needless decimals: 10, 7.5."""
    return f"{fps:.1f}".rstrip("0").rstrip(".")


class SpeedTestPanel(QWidget):
    """Choose a target rate, start the test, read the answer."""

    start_requested = Signal(object)  # SpeedTestRequest
    stop_requested = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._translate: Callable[[str], str] = lambda text: text
        self._run_key: str | None = None
        self._testable = False
        self._running = False
        self._result: SpeedTestResult | None = None
        self._current_gpu = ""
        # What the status line says: a kind and its values, rendered again when the language changes.
        self._status: tuple = ("",)

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(14)

        card = QFrame()
        card.setObjectName("Card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(18, 14, 18, 16)
        layout.setSpacing(10)
        title = QLabel("Is this model fast enough on this PC?")
        title.setObjectName("CardTitle")
        self.help_label = QLabel(
            "Enter how many images per second your line needs. Images are handed to the model at that rate, "
            "as a camera would, and the test counts how many are judged before the next one arrives."
        )
        self.help_label.setObjectName("CardText")
        self.help_label.setWordWrap(True)
        layout.addWidget(title)
        layout.addWidget(self.help_label)

        controls = ActionLayout()
        self.target_spin = QDoubleSpinBox()
        self.target_spin.setDecimals(1)
        self.target_spin.setRange(MINIMUM_FPS, MAXIMUM_FPS)
        self.target_spin.setSingleStep(1.0)
        self.target_spin.setSuffix(" FPS")
        # Typed, or changed with the arrow keys and the wheel; the small arrow buttons only add clutter.
        self.target_spin.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
        self.target_spin.setValue(DEFAULT_TARGET_FPS)
        self.target_spin.setMinimumWidth(120)
        self.target_spin.setAccessibleName("Target speed")
        self.period_label = QLabel("")
        self.period_label.setObjectName("CardText")
        self.length_combo = QComboBox()
        for seconds in TEST_LENGTHS:
            self.length_combo.addItem(TEST_LENGTH_TITLES[seconds], seconds)
        self.length_combo.setCurrentIndex(TEST_LENGTHS.index(DEFAULT_TEST_LENGTH))
        self.length_combo.setAccessibleName("Test length")
        self.start_button = QPushButton("Start Speed Test")
        self.start_button.setObjectName("PrimaryButton")
        self.stop_button = QPushButton("Stop Speed Test")
        self.stop_button.setVisible(False)
        controls.addWidget(self._field("Target speed", self.target_spin, self.period_label))
        controls.addWidget(self._field("Test length", self.length_combo))
        controls.addWidget(self.start_button)
        controls.addWidget(self.stop_button)
        layout.addLayout(controls)

        progress = QHBoxLayout()
        progress.setSpacing(10)
        self.progress_bar = QProgressBar()
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(8)
        self.progress_bar.setFixedWidth(180)
        self.progress_bar.setVisible(False)
        self.status_label = QLabel("")
        self.status_label.setObjectName("ViewerStatus")
        self.status_label.setWordWrap(True)
        self.status_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.status_label.setVisible(False)
        progress.addWidget(self.progress_bar)
        progress.addWidget(self.status_label, stretch=1)
        layout.addLayout(progress)
        root.addWidget(card)

        self.result_area = QWidget()
        result_layout = QVBoxLayout(self.result_area)
        result_layout.setContentsMargins(0, 0, 0, 0)
        result_layout.setSpacing(12)
        self.verdict_label = QLabel("")
        self.verdict_label.setObjectName("ResultSummary")
        self.verdict_label.setWordWrap(True)
        result_layout.addWidget(self.verdict_label)

        tiles = QGridLayout()
        tiles.setSpacing(10)
        self.tiles = {
            "typical": StatTile("Time per image (typical)"),
            "slowest": StatTile("Slowest image"),
            "in_time": StatTile("Judged in time"),
            "steady": StatTile("Highest steady speed (estimate)"),
        }
        for column, tile in enumerate(self.tiles.values()):
            tile.caption_label.setWordWrap(True)
            tiles.addWidget(tile, 0, column)
            tiles.setColumnStretch(column, 1)
        result_layout.addLayout(tiles)

        chart_card = QFrame()
        chart_card.setObjectName("Card")
        chart_layout = QVBoxLayout(chart_card)
        chart_layout.setContentsMargins(16, 12, 16, 10)
        chart_layout.setSpacing(6)
        heading = ActionLayout()
        chart_title = QLabel("Time needed for each image")
        chart_title.setObjectName("CardTitle")
        heading.addWidget(chart_title)
        for state, caption in (("in_time", "Judged in time"), ("missed", "Late or skipped")):
            heading.addWidget(self._legend_entry(state, caption))
        self.chart = SpeedTestChart()
        chart_layout.addLayout(heading)
        chart_layout.addWidget(self.chart, stretch=1)
        result_layout.addWidget(chart_card, stretch=1)

        self.source_label = QLabel("")
        self.source_label.setObjectName("CardText")
        self.source_label.setWordWrap(True)
        result_layout.addWidget(self.source_label)
        root.addWidget(self.result_area, stretch=1)
        self.result_area.setVisible(False)
        # Keeps the card at the top while there is no result to fill the page.
        self._filler = QWidget()
        self._filler.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        root.addWidget(self._filler, stretch=1)

        self.target_spin.valueChanged.connect(self._show_period)
        self.start_button.clicked.connect(lambda: self.start_requested.emit(self.request()))
        self.stop_button.clicked.connect(self.stop_requested)
        self.set_run(None)

    @staticmethod
    def _field(caption: str, *widgets: QWidget) -> QWidget:
        """Keep a caption and its input on one line when the row of controls wraps."""
        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 14, 0)
        row.setSpacing(8)
        for widget in (QLabel(caption), *widgets):
            row.addWidget(widget)
        return holder

    @staticmethod
    def _legend_entry(state: str, caption: str) -> QWidget:
        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(12, 0, 0, 0)
        row.setSpacing(6)
        swatch = QLabel()
        swatch.setObjectName("ChartSwatch")
        swatch.setProperty("series", state)
        swatch.setFixedSize(12, 12)
        row.addWidget(swatch, alignment=Qt.AlignmentFlag.AlignVCenter)
        row.addWidget(QLabel(caption))
        return holder

    # ------------------------------------------------------------ translation

    def set_translator(self, translate: Callable[[str], str]) -> None:
        self._translate = translate
        self.chart.set_translator(translate)
        self.retranslate()

    def retranslate(self) -> None:
        """Write again every text that contains numbers or names."""
        self._show_period()
        self._show_status()
        self._show_result()

    # ------------------------------------------------------------------ state

    def request(self) -> SpeedTestRequest:
        return SpeedTestRequest(round(self.target_spin.value(), 1), float(self.length_combo.currentData()))

    def result(self) -> SpeedTestResult | None:
        return self._result

    def is_running(self) -> bool:
        return self._running

    def status_text(self) -> str:
        return self.status_label.text()

    def set_run(self, run_key: str | None, result: SpeedTestResult | None = None, testable: bool = True) -> None:
        """Show the run of the page with its newest stored speed test, if it has one."""
        changed = run_key != self._run_key
        self._run_key = run_key
        self._testable = run_key is not None and testable
        if changed or result is not None:
            self._result = result
            # Start from the rate this run was last tested at, but never overwrite what is being typed.
            if changed and result is not None and not self._running:
                self.target_spin.setValue(result.target_fps)
        if not self._running:
            self._status = ("",) if self._testable else ("note", NO_RUN if run_key is None else RUN_FOLDER_MISSING)
        self._update_controls()
        self._show_status()
        self._show_result()

    def set_current_gpu(self, name: str) -> None:
        """Tell which usable GPU this PC has now, so that a result from other hardware is recognized."""
        self._current_gpu = name
        self._show_result()

    def begin(self) -> None:
        """A test was started."""
        self._running = True
        self._status = ("loading",)
        self.progress_bar.setRange(0, 0)
        self._update_controls()
        self._show_status()
        self._show_result()

    def set_progress(self, phase: str, current: float, total: float) -> None:
        if not self._running:
            return
        if phase == "loading" or total <= 0:
            self._status = ("loading",)
            self.progress_bar.setRange(0, 0)
        else:
            self.progress_bar.setRange(0, 1000)
            self.progress_bar.setValue(int(min(current / total, 1.0) * 1000))
            self._status = (phase, int(current), int(total))
        self._show_status()

    def finish(self, result: SpeedTestResult) -> None:
        self._running = False
        self._result = result
        self._status = ("",)
        self._update_controls()
        self._show_status()
        self._show_result()

    def fail(self, message: str) -> None:
        """The test ended without a result; an earlier result stays visible with its own date."""
        self._running = False
        self._status = ("failed", message.strip())
        self._update_controls()
        self._show_status()
        self._show_result()

    def finish_for_other_run(self) -> None:
        """The test of a run that is no longer displayed ended; its result waits with that run."""
        self._running = False
        self._status = ("",)
        self._update_controls()
        self._show_status()
        self._show_result()

    def stopped(self) -> None:
        self._running = False
        self._status = ("stopped",)
        self._update_controls()
        self._show_status()
        self._show_result()

    def show_blocked(self, english_reason: str) -> None:
        self._status = ("blocked", english_reason)
        self._show_status()

    # -------------------------------------------------------------- rendering

    def _update_controls(self) -> None:
        self.start_button.setEnabled(self._testable and not self._running)
        self.start_button.setVisible(not self._running)
        self.stop_button.setVisible(self._running)
        self.target_spin.setEnabled(self._testable and not self._running)
        self.length_combo.setEnabled(self._testable and not self._running)
        self.progress_bar.setVisible(self._running)

    def _show_period(self, *_args: object) -> None:
        milliseconds = 1000.0 / max(self.target_spin.value(), MINIMUM_FPS)
        self.period_label.setText(self._translate(f"= one image every {format_milliseconds(milliseconds)} ms"))

    def _show_status(self) -> None:
        text, kind, state = self._translate, self._status[0], ""
        if kind == "loading":
            message = text("Step 1 of 3: loading the model...")
        elif kind == "single":
            message = text("Step 2 of 3: measuring the time per image...")
        elif kind == "paced":
            message = text("Step 3 of 3: images arrive at the target speed ({done} of {total})").format(
                done=self._status[1], total=self._status[2]
            )
        elif kind == "stopped":
            message = text("Speed test stopped. Nothing was saved.")
        elif kind == "failed":
            message, state = f"{text('The speed test could not be run.')} {text(self._status[1])}".strip(), "error"
        elif kind == "blocked":
            message, state = text(self._status[1]), "warning"
        elif kind == "note":
            message = text(self._status[1])
        else:
            message = ""
        self.status_label.setText(message)
        self.status_label.setVisible(bool(message))
        self._set_state(self.status_label, state)

    @staticmethod
    def _set_state(widget: QWidget, state: str) -> None:
        if widget.property("state") != state:
            widget.setProperty("state", state)
            widget.style().unpolish(widget)
            widget.style().polish(widget)

    def _show_result(self) -> None:
        result, text = self._result, self._translate
        # Out of sight during a test, so that the earlier answer is never taken for the new one.
        visible = result is not None and not self._running
        self.result_area.setVisible(visible)
        self._filler.setVisible(not visible)
        self.chart.set_result(result)
        if result is None:
            return
        state, sentence = VERDICT_SENTENCES[result.verdict]
        self.verdict_label.setText(
            text(sentence).format(
                target=rate_text(result.target_fps),
                count=result.image_count,
                missed=result.missed,
                steady=rate_text(result.steady_fps),
            )
        )
        self._set_state(self.verdict_label, "" if state == "ok" else state)
        self.tiles["typical"].value_label.setText(f"{result.typical_ms:.1f} ms")
        self.tiles["slowest"].value_label.setText(f"{result.slowest_ms:.1f} ms")
        self.tiles["in_time"].value_label.setText(f"{result.in_time} / {result.image_count}")
        self.tiles["steady"].value_label.setText(f"{rate_text(result.steady_fps)} FPS")
        self._set_state(self.tiles["in_time"].value_label, "error" if result.missed else "")

        details = result.details
        size = details.get("image_size") or []
        parts = [
            f"{text('Tested on')} {details.get('processor', '-')}",
            str(details.get("model", "-")),
            f"{text('Image size')} {' x '.join(str(value) for value in size)}" if size else "",
            str(details.get("tested_at", ""))[:16].replace("T", " "),
        ]
        lines = ["  |  ".join(part for part in parts if part)]
        if self.measured_on_other_hardware():
            lines.insert(0, text("This result is from another graphics card than this PC has now. Test again."))
        lines.append(text("The images are already in memory: camera, PLC and saving files are not included."))
        self.source_label.setText("\n".join(lines))

    def measured_on_other_hardware(self) -> bool:
        """Return whether the shown result was measured on a GPU that is not the one in this PC."""
        details = self._result.details if self._result is not None else {}
        return (
            details.get("device") == "cuda"
            and bool(self._current_gpu)
            and self._current_gpu.casefold() != str(details.get("processor", "")).casefold()
        )
