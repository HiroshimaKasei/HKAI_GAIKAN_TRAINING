"""Loading page shown from the double-click until the main window is on screen.

It lists the start-up steps (update check, update, loading, opening) with a state for each, so an
operator can see that the application is starting and never needs to double-click again.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from PySide6.QtCore import QCoreApplication, QElapsedTimer, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QGuiApplication, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QFrame, QGridLayout, QHBoxLayout, QLabel, QProgressBar, QVBoxLayout, QWidget

from app.ui.localization import UiTranslator
from app.ui.styles import DARK_THEME, theme_colors
from app.version import APP_NAME, APP_VERSION

STEP_UPDATE = "update"
STEP_INSTALL = "install"
STEP_LOAD = "load"
STEP_OPEN = "open"

STEP_TITLES = {
    STEP_UPDATE: "Checking for updates",
    STEP_INSTALL: "Installing the update",
    STEP_LOAD: "Loading the application",
    STEP_OPEN: "Opening the screen",
}

PENDING = "pending"
RUNNING = "running"
DONE = "done"
WARNING = "warning"
FAILED = "failed"
SKIPPED = "skipped"
STATES = (PENDING, RUNNING, DONE, WARNING, FAILED, SKIPPED)
PAGE_WIDTH = 780


class StepIndicator(QWidget):
    """A small round state mark: empty ring, spinning arc, tick, exclamation mark, cross or dash."""

    def __init__(self, theme: str = DARK_THEME) -> None:
        super().__init__()
        self._state = PENDING
        self._angle = 0
        self._theme = theme
        self.setFixedSize(26, 26)

    @property
    def state(self) -> str:
        return self._state

    def set_state(self, state: str) -> None:
        self._state = state
        self.update()

    def advance(self) -> None:
        """Turn the running arc one step."""
        if self._state == RUNNING:
            self._angle = (self._angle + 24) % 360
            self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt naming
        colors = theme_colors(self._theme)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        circle = QRectF(3.0, 3.0, 20.0, 20.0)
        fills = {DONE: colors["ok"], WARNING: colors["warning"], FAILED: colors["error"]}
        if self._state in fills:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(fills[self._state]))
            painter.drawEllipse(circle)
            mark = {DONE: "✓", WARNING: "!", FAILED: "×"}[self._state]
            font = QFont(self.font())
            font.setBold(True)
            font.setPixelSize(14)
            painter.setFont(font)
            painter.setPen(QColor(colors["window"]))
            painter.drawText(circle, Qt.AlignmentFlag.AlignCenter, mark)
        elif self._state == RUNNING:
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(colors["grid"]), 3.0))
            painter.drawEllipse(circle)
            pen = QPen(QColor(colors["accent"]), 3.0)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            painter.drawArc(circle, -self._angle * 16, 100 * 16)
        else:
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(colors["subtle_border"]), 3.0))
            painter.drawEllipse(circle)
            if self._state == SKIPPED:
                painter.setPen(QPen(QColor(colors["muted_text"]), 2.0))
                painter.drawLine(9, 13, 17, 13)
        painter.end()


class LoadingPage(QWidget):
    """Frameless start-up window listing each start-up step and its state."""

    def __init__(
        self,
        steps: Sequence[str] = (STEP_LOAD, STEP_OPEN),
        translator: UiTranslator | None = None,
        theme: str = DARK_THEME,
    ) -> None:
        super().__init__(None, Qt.WindowType.FramelessWindowHint | Qt.WindowType.Window)
        self.setObjectName("LoadingPage")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setWindowTitle(APP_NAME)
        self.setCursor(Qt.CursorShape.BusyCursor)
        self._translator = translator or UiTranslator()
        self._theme = theme
        self._steps: dict[str, tuple[StepIndicator, QLabel, QLabel]] = {}
        self._details: dict[str, str] = {}
        self._failed = False

        root = QVBoxLayout(self)
        root.setContentsMargins(36, 30, 36, 26)
        root.setSpacing(18)

        header = QHBoxLayout()
        header.setSpacing(18)
        logo = QLabel()
        logo.setFixedSize(72, 72)
        logo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        pixmap = QPixmap(str(Path(__file__).resolve().parents[1] / "resources" / "icons" / "00_brand_logo.png"))
        if not pixmap.isNull():
            logo.setPixmap(
                pixmap.scaled(72, 72, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            )
        titles = QVBoxLayout()
        titles.setSpacing(4)
        self.title_label = QLabel(APP_NAME)
        self.title_label.setObjectName("LoadingTitle")
        self.subtitle_label = QLabel()
        self.subtitle_label.setObjectName("LoadingSubtitle")
        titles.addWidget(self.title_label)
        titles.addWidget(self.subtitle_label)
        header.addWidget(logo)
        header.addLayout(titles, stretch=1)
        root.addLayout(header)

        card = QFrame()
        card.setObjectName("LoadingCard")
        grid = QGridLayout(card)
        grid.setContentsMargins(22, 8, 22, 8)
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(0)
        grid.setColumnStretch(1, 1)
        for index, step in enumerate(steps):
            if index:
                divider = QFrame()
                divider.setObjectName("LoadingDivider")
                grid.addWidget(divider, index * 2 - 1, 0, 1, 3)
            indicator = StepIndicator(theme)
            name = QLabel(self._translator.text(STEP_TITLES[step]))
            name.setObjectName("LoadingStepName")
            name.setMinimumHeight(44)
            detail = QLabel()
            detail.setObjectName("LoadingStepDetail")
            detail.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            detail.setWordWrap(True)
            # Wide enough for the usual sentences on one line; longer ones wrap instead of clipping.
            detail.setMinimumWidth(220)
            grid.addWidget(indicator, index * 2, 0)
            grid.addWidget(name, index * 2, 1)
            grid.addWidget(detail, index * 2, 2)
            self._steps[step] = (indicator, name, detail)
            self._apply_state(step, PENDING, "")
        root.addWidget(card)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(6)
        root.addWidget(self.progress_bar)

        self.error_label = QLabel()
        self.error_label.setObjectName("LoadingError")
        self.error_label.setWordWrap(True)
        self.error_label.setVisible(False)
        root.addWidget(self.error_label)

        footer = QHBoxLayout()
        self.hint_label = QLabel(self._translator.text("Starting. You do not need to double-click again."))
        self.hint_label.setObjectName("LoadingHint")
        self.hint_label.setWordWrap(True)
        self.elapsed_label = QLabel()
        self.elapsed_label.setObjectName("LoadingElapsed")
        footer.addWidget(self.hint_label, stretch=1)
        footer.addWidget(self.elapsed_label)
        root.addLayout(footer)

        self._set_subtitle("Starting...")
        self._clock = QElapsedTimer()
        self._clock.start()
        self._spin_timer = QTimer(self)
        self._spin_timer.setInterval(45)
        self._spin_timer.timeout.connect(self._tick)
        self._spin_timer.start()
        self._update_elapsed()
        # Wider than the widest row needs with the application style sheet (about 740 px in English).
        self.setFixedWidth(PAGE_WIDTH)
        self.adjustSize()

    # ------------------------------------------------------------------ state

    def steps(self) -> tuple[str, ...]:
        """Return the step identifiers shown, in order."""
        return tuple(self._steps)

    def set_step(self, step: str, state: str, detail: str = "") -> None:
        """Show ``state`` and an optional explanation for ``step``; unknown steps are ignored."""
        if step not in self._steps or state not in STATES:
            return
        self._apply_state(step, state, detail)
        self.refresh()

    def translate(self, english: str) -> str:
        """Return ``english`` in the language the page is shown in."""
        return self._translator.text(english)

    def step_state(self, step: str) -> tuple[str, str]:
        """Return the state and the explanation shown for ``step``."""
        indicator, _name, _detail = self._steps[step]
        return indicator.state, self._details.get(step, "")

    def show_failure(self, title: str, message: str) -> None:
        """Replace the progress bar by an explanation of why the application could not start."""
        self._failed = True
        self._set_subtitle("Could not start")
        self.error_label.setText(f"{self._translator.text(title)}\n{message}".strip())
        self.error_label.setVisible(True)
        self.progress_bar.setVisible(False)
        self.hint_label.setVisible(False)
        self.setCursor(Qt.CursorShape.ArrowCursor)
        self.adjustSize()
        self.refresh()

    @property
    def failed(self) -> bool:
        return self._failed

    def show_centered(self) -> None:
        """Show the page in the middle of the primary screen."""
        self.adjustSize()
        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            available = screen.availableGeometry()
            self.move(
                available.x() + (available.width() - self.width()) // 2,
                available.y() + (available.height() - self.height()) // 2,
            )
        self.show()
        self.raise_()
        self.refresh()

    def finish(self, window: QWidget | None = None) -> None:
        """Close the page once the main window is visible."""
        self._spin_timer.stop()
        self.close()
        if window is not None:
            window.raise_()
            window.activateWindow()
        self.deleteLater()

    def refresh(self) -> None:
        """Let Qt paint the page; start-up work runs on the same thread between calls."""
        QCoreApplication.processEvents()

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt naming
        # A page that reports a failure has no window frame, so a click closes it.
        if self._failed:
            self.close()
        super().mousePressEvent(event)

    # ----------------------------------------------------------------- helpers

    def _apply_state(self, step: str, state: str, detail: str) -> None:
        indicator, name, detail_label = self._steps[step]
        indicator.set_state(state)
        self._details[step] = detail
        detail_label.setText(detail)
        for label in (name, detail_label):
            if label.property("state") != state:
                label.setProperty("state", state)
                label.style().unpolish(label)
                label.style().polish(label)

    def _set_subtitle(self, english: str) -> None:
        self.subtitle_label.setText(f"{self._translator.text(english)}    v{APP_VERSION}")

    def _tick(self) -> None:
        for indicator, _name, _detail in self._steps.values():
            indicator.advance()
        self._update_elapsed()

    def _update_elapsed(self) -> None:
        seconds = self._clock.elapsed() // 1000
        self.elapsed_label.setText(f"{seconds // 60}:{seconds % 60:02d}")
