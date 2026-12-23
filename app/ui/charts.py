"""Small theme-aware charts drawn with QPainter.

No chart library is involved: the widgets read their colours from the active theme
(``app/ui/styles.py``) every time they paint, so they follow the dark/light switch, and they take
plain numbers prepared by ``app/core/result_charts.py``.

Conventions shared by every chart here:

* marks (bars, lines, dots) carry the series colour; every word and number is drawn in a text colour;
* a threshold or reference is a dashed line in the secondary text colour, labelled with its name;
* hovering a mark shows its exact values in a tooltip;
* an empty chart says why it is empty instead of drawing a blank frame.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QApplication, QFrame, QGridLayout, QLabel, QSizePolicy, QToolTip, QVBoxLayout, QWidget

from app.core.result_charts import OutcomeCounts, ScoreHistogram, format_number, nice_ticks
from app.core.speed_test import SpeedTestResult, TimeBar, format_milliseconds, time_bars
from app.ui.styles import theme_colors
from app.ui.window_chrome import THEME_PROPERTY

MAX_BAR_THICKNESS = 24.0
BAR_GAP = 2.0
END_RADIUS = 4.0


def active_theme() -> str:
    """Return the theme the application currently shows."""
    application = QApplication.instance()
    theme = application.property(THEME_PROPERTY) if application is not None else None
    return str(theme) if theme else "dark"


class ChartWidget(QWidget):
    """Base class: translation hook, theme colours and the empty-state message."""

    def __init__(self) -> None:
        super().__init__()
        self._translate: Callable[[str], str] = lambda text: text
        self._empty_message = ""
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_translator(self, translate: Callable[[str], str]) -> None:
        """Use ``translate`` for every word the chart draws."""
        self._translate = translate
        self.update()

    def set_empty_message(self, message: str) -> None:
        """Set the English sentence shown when there is nothing to plot."""
        self._empty_message = message
        self.update()

    def empty_message(self) -> str:
        return self._empty_message

    def colors(self) -> dict[str, str]:
        return theme_colors(active_theme())

    def _text_font(self, pixel_size: int = 11, bold: bool = False) -> QFont:
        font = QFont(self.font())
        font.setPixelSize(pixel_size)
        font.setBold(bold)
        return font

    def _draw_empty(self, painter: QPainter) -> None:
        painter.setPen(QColor(self.colors()["muted_text"]))
        painter.setFont(self._text_font(12))
        painter.drawText(
            QRectF(self.rect()).adjusted(12, 12, -12, -12),
            int(Qt.AlignmentFlag.AlignCenter) | int(Qt.TextFlag.TextWordWrap),
            self._translate(self._empty_message),
        )


class ScoreBar(ChartWidget):
    """How close one score is to the limit: the limit is always in the middle, longer means less normal."""

    def __init__(self) -> None:
        super().__init__()
        self._score: float | None = None
        self._threshold = 0.0
        self.setMinimumSize(110, 18)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setAccessibleName("Score compared with the limit")

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt naming
        return QSize(220, 18)

    def set_score(self, score: float | None, threshold: float = 0.0) -> None:
        self._score, self._threshold = score, threshold
        self.update()

    def share(self) -> float:
        """Return the filled part of the bar (0..1); 0.5 is the limit."""
        if self._score is None or self._threshold <= 0:
            return 0.0
        return min(max(self._score / (2 * self._threshold), 0.0), 1.0)

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt naming
        colors = self.colors()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        track = QRectF(0, self.height() / 2 - 4, self.width(), 8)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(colors["grid"]))
        painter.drawRoundedRect(track, 4, 4)
        if self._score is not None and self._threshold > 0:
            filled = QRectF(track.left(), track.top(), track.width() * self.share(), track.height())
            painter.setBrush(QColor(colors["series_ng" if self._score >= self._threshold else "series_good"]))
            painter.drawRoundedRect(filled, 4, 4)
            painter.setPen(QPen(QColor(colors["strong_text"]), 2))
            painter.drawLine(QPointF(track.center().x(), 1), QPointF(track.center().x(), self.height() - 1))
        painter.end()


def _column_path(rect: QRectF, radius: float) -> QPainterPath:
    """A column with a rounded top (the data end) and a square foot on the baseline."""
    radius = min(radius, rect.width() / 2, rect.height())
    path = QPainterPath()
    path.moveTo(rect.left(), rect.bottom())
    path.lineTo(rect.left(), rect.top() + radius)
    path.quadTo(rect.left(), rect.top(), rect.left() + radius, rect.top())
    path.lineTo(rect.right() - radius, rect.top())
    path.quadTo(rect.right(), rect.top(), rect.right(), rect.top() + radius)
    path.lineTo(rect.right(), rect.bottom())
    path.closeSubpath()
    return path


def _bar_path(rect: QRectF, radius: float) -> QPainterPath:
    """A horizontal bar with a rounded right end and a square start on the baseline."""
    radius = min(radius, rect.height() / 2, rect.width())
    path = QPainterPath()
    path.moveTo(rect.left(), rect.top())
    path.lineTo(rect.right() - radius, rect.top())
    path.quadTo(rect.right(), rect.top(), rect.right(), rect.top() + radius)
    path.lineTo(rect.right(), rect.bottom() - radius)
    path.quadTo(rect.right(), rect.bottom(), rect.right() - radius, rect.bottom())
    path.lineTo(rect.left(), rect.bottom())
    path.closeSubpath()
    return path


def _reference_pen(color: str) -> QPen:
    pen = QPen(QColor(color), 1.5)
    pen.setDashPattern([4.0, 2.7])
    return pen


class ScoreHistogramChart(ChartWidget):
    """Anomaly scores of good and defect images, with the decision threshold between them."""

    def __init__(self) -> None:
        super().__init__()
        self._histogram: ScoreHistogram | None = None
        self._hover_bin = -1
        self.setMinimumSize(360, 240)
        self.set_empty_message("No final-test scores to show yet.")

    def set_histogram(self, histogram: ScoreHistogram | None) -> None:
        self._histogram = histogram
        self._hover_bin = -1
        self.update()

    def histogram(self) -> ScoreHistogram | None:
        return self._histogram

    def _plot_rect(self) -> QRectF:
        return QRectF(self.rect()).adjusted(46, 30, -16, -46)

    def bin_at(self, x: float) -> int:
        """Return the index of the bin drawn at widget x coordinate ``x``, or -1."""
        histogram = self._histogram
        plot = self._plot_rect()
        if histogram is None or histogram.bin_count == 0 or not plot.left() <= x <= plot.right():
            return -1
        return min(int((x - plot.left()) / (plot.width() / histogram.bin_count)), histogram.bin_count - 1)

    def tooltip_for_bin(self, index: int) -> str:
        """Return the tooltip of bin ``index`` in the active language."""
        histogram = self._histogram
        if histogram is None or not 0 <= index < histogram.bin_count:
            return ""
        low, high = histogram.edges[index], histogram.edges[index + 1]
        return (
            f"{self._translate('Anomaly score')}: {format_number(low)} – {format_number(high)}\n"
            f"{self._translate('Good images')}: {histogram.good[index]}\n"
            f"{self._translate('Defect images')}: {histogram.defect[index]}"
        )

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt naming
        index = self.bin_at(event.position().x())
        if index != self._hover_bin:
            self._hover_bin = index
            self.update()
        if index >= 0:
            QToolTip.showText(event.globalPosition().toPoint(), self.tooltip_for_bin(index), self)
        else:
            QToolTip.hideText()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802 - Qt naming
        self._hover_bin = -1
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt naming
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        histogram = self._histogram
        if histogram is None or histogram.bin_count == 0:
            self._draw_empty(painter)
            painter.end()
            return
        colors = self.colors()
        plot = self._plot_rect()
        count_ticks = [tick for tick in nice_ticks(0, max(histogram.highest_count, 1), 4) if float(tick).is_integer()]
        top_count = max(count_ticks[-1] if count_ticks else 1, histogram.highest_count, 1)
        low, high = histogram.edges[0], histogram.edges[-1]

        def x_of(score: float) -> float:
            return plot.left() + (score - low) / (high - low) * plot.width()

        def y_of(count: float) -> float:
            return plot.bottom() - count / top_count * plot.height()

        # Recessive grid and count axis.
        painter.setFont(self._text_font(11))
        metrics = QFontMetricsF(painter.font())
        for tick in count_ticks:
            y = y_of(tick)
            painter.setPen(QPen(QColor(colors["grid"]), 1.0))
            painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            painter.setPen(QColor(colors["muted_text"]))
            painter.drawText(
                QRectF(0, y - 9, plot.left() - 8, 18),
                int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
                str(int(tick)),
            )

        slot = plot.width() / histogram.bin_count
        if 0 <= self._hover_bin < histogram.bin_count:
            painter.fillRect(
                QRectF(plot.left() + self._hover_bin * slot, plot.top(), slot, plot.height()), QColor(colors["button"])
            )
        both = any(histogram.good) and any(histogram.defect)
        series = (("series_good", histogram.good), ("series_ng", histogram.defect))
        if not both:
            series = tuple(item for item in series if any(item[1])) or series[:1]
        thickness = max(min(MAX_BAR_THICKNESS, (slot - 2 * BAR_GAP - BAR_GAP * (len(series) - 1)) / len(series)), 1.5)
        group_width = thickness * len(series) + BAR_GAP * (len(series) - 1)
        painter.setPen(Qt.PenStyle.NoPen)
        for index in range(histogram.bin_count):
            left = plot.left() + index * slot + (slot - group_width) / 2
            for offset, (color_name, counts) in enumerate(series):
                if counts[index] <= 0:
                    continue
                top = min(y_of(counts[index]), plot.bottom() - 2.0)
                rect = QRectF(left + offset * (thickness + BAR_GAP), top, thickness, plot.bottom() - top)
                painter.fillPath(_column_path(rect, END_RADIUS), QColor(colors[color_name]))

        # Baseline and score axis.
        painter.setPen(QPen(QColor(colors["subtle_border"]), 1.0))
        painter.drawLine(QPointF(plot.left(), plot.bottom()), QPointF(plot.right(), plot.bottom()))
        painter.setPen(QColor(colors["muted_text"]))
        last_right = -1e9
        for tick in nice_ticks(low, high, 6):
            label = format_number(tick)
            width = metrics.horizontalAdvance(label)
            x = x_of(tick)
            if x - width / 2 < last_right + 8 or x + width / 2 > self.width():
                continue
            painter.drawText(QRectF(x - width / 2, plot.bottom() + 6, width + 1, 16), int(Qt.AlignmentFlag.AlignCenter), label)
            last_right = x + width / 2
        painter.drawText(
            QRectF(plot.left(), plot.bottom() + 24, plot.width(), 18),
            int(Qt.AlignmentFlag.AlignCenter),
            self._translate("Anomaly score"),
        )

        # The decision threshold: everything on its right is judged NG.
        if histogram.threshold is not None and low <= histogram.threshold <= high:
            x = x_of(histogram.threshold)
            painter.setPen(_reference_pen(colors["muted_text"]))
            painter.drawLine(QPointF(x, plot.top() - 4), QPointF(x, plot.bottom()))
            painter.setPen(QColor(colors["text"]))
            painter.setFont(self._text_font(11, bold=True))
            bold_metrics = QFontMetricsF(painter.font())
            label = f"{self._translate('Threshold')} {format_number(histogram.threshold)}"
            width = bold_metrics.horizontalAdvance(label) + 2
            label_left = min(max(x - width / 2, 2), self.width() - width - 2)
            painter.drawText(QRectF(label_left, 4, width, 18), int(Qt.AlignmentFlag.AlignCenter), label)
            painter.setFont(self._text_font(11))
            painter.setPen(QColor(colors["muted_text"]))
            ok_text = self._translate("judged OK")
            ng_text = self._translate("judged NG")
            if x - plot.left() > metrics.horizontalAdvance(ok_text) + width / 2 + 16:
                painter.drawText(
                    QRectF(plot.left(), 4, x - width / 2 - 8 - plot.left(), 18),
                    int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
                    ok_text,
                )
            if plot.right() - x > metrics.horizontalAdvance(ng_text) + width / 2 + 16:
                painter.drawText(
                    QRectF(x + width / 2 + 8, 4, plot.right() - x - width / 2 - 8, 18),
                    int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                    ng_text,
                )
        painter.end()


class SpeedTestChart(ChartWidget):
    """How long the model worked on each image of a speed test, against the time available for it."""

    BAR_SPACE = 4.0

    def __init__(self) -> None:
        super().__init__()
        self._result: SpeedTestResult | None = None
        self.setMinimumSize(360, 220)
        self.set_empty_message("No speed test yet.")

    def set_result(self, result: SpeedTestResult | None) -> None:
        self._result = result
        self.update()

    def result(self) -> SpeedTestResult | None:
        return self._result

    def _plot_rect(self) -> QRectF:
        return QRectF(self.rect()).adjusted(56, 28, -16, -42)

    def bars(self) -> list[TimeBar]:
        """Return the bars drawn at the current width; a bar stands for its slowest image."""
        if self._result is None:
            return []
        return time_bars(self._result, max(int(self._plot_rect().width() / self.BAR_SPACE), 1))

    def top_ms(self) -> float:
        """Return the highest time of the axis; far slower images are cut off at the top."""
        result = self._result
        if result is None:
            return 1.0
        return max(result.period_ms * 1.25, min(result.slowest_ms * 1.05, result.period_ms * 3))

    def tooltip_at(self, x: float) -> str:
        """Return the tooltip of the bar at widget x coordinate ``x``."""
        result, plot, bars = self._result, self._plot_rect(), self.bars()
        if result is None or not bars or not plot.left() <= x <= plot.right():
            return ""
        bar = bars[min(int((x - plot.left()) / (plot.width() / len(bars))), len(bars) - 1)]
        lines = [f"{format_number(bar.start)} {self._translate('s')}"]
        if bar.slowest_ms is None:
            lines.append(self._translate("Skipped: the model was still busy"))
        else:
            name = "Time per image" if bar.count == 1 else "Slowest image"
            lines.append(f"{self._translate(name)}: {bar.slowest_ms:.1f} ms")
            if bar.count == 1 and bar.missed and bar.slowest_ms <= result.period_ms:
                lines.append(self._translate("Late: it had to wait for the image before it"))
        if bar.count > 1:
            lines.append(f"{self._translate('Late or skipped')}: {bar.missed} / {bar.count}")
        return "\n".join(lines)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt naming
        tooltip = self.tooltip_at(event.position().x())
        if tooltip:
            QToolTip.showText(event.globalPosition().toPoint(), tooltip, self)
        else:
            QToolTip.hideText()
        super().mouseMoveEvent(event)

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt naming
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        result, bars = self._result, self.bars()
        if result is None or not bars:
            self._draw_empty(painter)
            painter.end()
            return
        colors, plot, top = self.colors(), self._plot_rect(), self.top_ms()

        def y_of(milliseconds: float) -> float:
            return plot.bottom() - min(milliseconds / top, 1.0) * plot.height()

        painter.setFont(self._text_font(11))
        metrics = QFontMetricsF(painter.font())
        for tick in nice_ticks(0, top, 4):
            y = y_of(tick)
            painter.setPen(QPen(QColor(colors["grid"]), 1.0))
            painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            painter.setPen(QColor(colors["muted_text"]))
            painter.drawText(
                QRectF(0, y - 9, plot.left() - 8, 18),
                int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
                f"{format_number(tick)} ms",
            )

        slot = plot.width() / len(bars)
        thickness = max(min(slot - 1.0, MAX_BAR_THICKNESS), 1.0)
        for index, bar in enumerate(bars):
            # A skipped image has no time of its own: its bar runs to the top.
            height_ms = top if bar.slowest_ms is None else bar.slowest_ms
            y = min(y_of(height_ms), plot.bottom() - 1.0)
            left = plot.left() + index * slot + (slot - thickness) / 2
            painter.fillRect(
                QRectF(left, y, thickness, plot.bottom() - y), QColor(colors["error" if bar.missed else "accent"])
            )

        painter.setPen(QPen(QColor(colors["subtle_border"]), 1.0))
        painter.drawLine(QPointF(plot.left(), plot.bottom()), QPointF(plot.right(), plot.bottom()))
        painter.setPen(QColor(colors["muted_text"]))
        end = bars[-1].end
        last_right = -1e9
        for tick in nice_ticks(0, end, 6):
            label = format_number(tick)
            width = metrics.horizontalAdvance(label)
            x = plot.left() + tick / end * plot.width()
            if x - width / 2 < last_right + 8 or x + width / 2 > self.width():
                continue
            painter.drawText(QRectF(x - width / 2, plot.bottom() + 5, width + 1, 16), int(Qt.AlignmentFlag.AlignCenter), label)
            last_right = x + width / 2
        painter.drawText(
            QRectF(plot.left(), plot.bottom() + 22, plot.width(), 18),
            int(Qt.AlignmentFlag.AlignCenter),
            self._translate("Test time (seconds)"),
        )

        # The deadline: an image whose bar crosses this line was not judged before the next one arrived.
        y = y_of(result.period_ms)
        painter.setPen(_reference_pen(colors["text"]))
        painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
        painter.setFont(self._text_font(11, bold=True))
        label = f"{self._translate('Time available')} {format_milliseconds(result.period_ms)} ms"
        width = QFontMetricsF(painter.font()).horizontalAdvance(label) + 12
        box = QRectF(plot.right() - width, y - 22, width, 18)
        # On a plate, so that it stays readable in front of bars that cross the line.
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(colors["surface"]))
        painter.drawRoundedRect(box, 3, 3)
        painter.setPen(QColor(colors["text"]))
        painter.drawText(box, int(Qt.AlignmentFlag.AlignCenter), label)
        painter.end()


class RocChart(ChartWidget):
    """Detection rate against false alarm rate over every possible threshold."""

    def __init__(self) -> None:
        super().__init__()
        self._points: list[tuple[float, float]] = []
        self._operating_point: tuple[float, float] | None = None
        self.setMinimumSize(240, 220)
        self.set_empty_message("This graph needs both good and defect images in the final test.")

    def set_curve(
        self,
        points: Sequence[tuple[float, float]] | None,
        operating_point: tuple[float, float] | None = None,
    ) -> None:
        self._points = list(points or [])
        self._operating_point = operating_point if self._points else None
        self.update()

    def points(self) -> list[tuple[float, float]]:
        return list(self._points)

    def operating_point(self) -> tuple[float, float] | None:
        return self._operating_point

    def _plot_rect(self) -> QRectF:
        area = QRectF(self.rect()).adjusted(50, 12, -16, -46)
        side = max(min(area.width(), area.height()), 10.0)
        # A square plot, centred in the space left of and above the axis labels.
        return QRectF(area.left() + (area.width() - side) / 2, area.bottom() - side, side, side)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt naming
        plot = self._plot_rect()
        position = event.position()
        if self._points and plot.adjusted(-8, -8, 8, 8).contains(position):
            x = (position.x() - plot.left()) / plot.width()
            nearest = min(self._points, key=lambda point: abs(point[0] - x))
            QToolTip.showText(
                event.globalPosition().toPoint(),
                f"{self._translate('False alarm rate')}: {nearest[0]:.1%}\n"
                f"{self._translate('Defect detection rate')}: {nearest[1]:.1%}",
                self,
            )
        else:
            QToolTip.hideText()
        super().mouseMoveEvent(event)

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt naming
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if not self._points:
            self._draw_empty(painter)
            painter.end()
            return
        colors = self.colors()
        plot = self._plot_rect()

        def point_of(rate_x: float, rate_y: float) -> QPointF:
            return QPointF(plot.left() + rate_x * plot.width(), plot.bottom() - rate_y * plot.height())

        painter.setFont(self._text_font(11))
        for tick in (0.0, 0.5, 1.0):
            painter.setPen(QPen(QColor(colors["grid"]), 1.0))
            painter.drawLine(point_of(0, tick), point_of(1, tick))
            painter.drawLine(point_of(tick, 0), point_of(tick, 1))
            painter.setPen(QColor(colors["muted_text"]))
            label = f"{tick:.0%}"
            painter.drawText(
                QRectF(0, point_of(0, tick).y() - 9, plot.left() - 8, 18),
                int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
                label,
            )
            painter.drawText(
                QRectF(point_of(tick, 0).x() - 24, plot.bottom() + 6, 48, 16), int(Qt.AlignmentFlag.AlignCenter), label
            )
        painter.setPen(QColor(colors["muted_text"]))
        painter.drawText(
            QRectF(plot.left() - 40, plot.bottom() + 24, plot.width() + 80, 18),
            int(Qt.AlignmentFlag.AlignCenter),
            self._translate("False alarm rate"),
        )
        # Chance level: a model that cannot tell good from defect follows this diagonal.
        painter.setPen(_reference_pen(colors["muted_text"]))
        painter.drawLine(point_of(0, 0), point_of(1, 1))

        path = QPainterPath()
        path.moveTo(point_of(*self._points[0]))
        for rate_x, rate_y in self._points[1:]:
            path.lineTo(point_of(rate_x, rate_y))
        pen = QPen(QColor(colors["series_good"]), 2.0)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)

        if self._operating_point is not None:
            center = point_of(*self._operating_point)
            painter.setPen(QPen(QColor(colors["surface"]), 2.0))
            painter.setBrush(QColor(colors["series_good"]))
            painter.drawEllipse(center, 5.5, 5.5)
        painter.end()


@dataclass(frozen=True, slots=True)
class BarRow:
    """One horizontal bar: a name, a value (``None`` = not measured) and the text shown at its end."""

    label: str
    value: float | None
    text: str
    highlighted: bool = False


class BarComparisonChart(ChartWidget):
    """One measurement compared across runs as horizontal bars on a shared axis."""

    ROW_HEIGHT = 34
    LABEL_WIDTH = 190

    def __init__(self) -> None:
        super().__init__()
        self._rows: list[BarRow] = []
        self._maximum: float | None = None
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.set_empty_message("Nothing to compare yet.")
        self._sync_height()

    def set_rows(self, rows: Sequence[BarRow], maximum: float | None = None) -> None:
        """Show ``rows``; ``maximum`` fixes the axis end (for example 1.0 for a rate)."""
        self._rows = list(rows)
        self._maximum = maximum
        self._sync_height()
        self.update()

    def rows(self) -> list[BarRow]:
        return list(self._rows)

    def _sync_height(self) -> None:
        self.setFixedHeight(max(len(self._rows), 1) * self.ROW_HEIGHT + 8)

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt naming
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if not self._rows:
            self._draw_empty(painter)
            painter.end()
            return
        colors = self.colors()
        painter.setFont(self._text_font(12))
        metrics = QFontMetricsF(painter.font())
        label_width = min(self.LABEL_WIDTH, self.width() * 0.4)
        value_width = max((metrics.horizontalAdvance(row.text) for row in self._rows), default=0.0) + 12
        left = label_width + 10
        available = max(self.width() - left - value_width - 4, 10.0)
        values = [row.value for row in self._rows if row.value is not None]
        top_value = self._maximum if self._maximum else max(values, default=0.0)
        top_value = top_value if top_value and top_value > 0 else 1.0
        thickness = min(MAX_BAR_THICKNESS - 6, self.ROW_HEIGHT - 14)
        painter.setPen(QPen(QColor(colors["subtle_border"]), 1.0))
        painter.drawLine(QPointF(left, 2), QPointF(left, self.height() - 2))
        for index, row in enumerate(self._rows):
            center = 4 + index * self.ROW_HEIGHT + self.ROW_HEIGHT / 2
            painter.setPen(QColor(colors["strong_text" if row.highlighted else "text"]))
            painter.setFont(self._text_font(12, bold=row.highlighted))
            name = QFontMetricsF(painter.font()).elidedText(row.label, Qt.TextElideMode.ElideMiddle, label_width)
            painter.drawText(
                QRectF(0, center - 10, label_width, 20),
                int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
                name,
            )
            painter.setFont(self._text_font(12))
            if row.value is None:
                painter.setPen(QColor(colors["muted_text"]))
                painter.drawText(
                    QRectF(left + 8, center - 10, available + value_width, 20),
                    int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                    self._translate(row.text),
                )
                continue
            length = max(min(row.value / top_value, 1.0) * available, 0.0)
            if length > 0.5:
                rect = QRectF(left, center - thickness / 2, max(length, 2.0), thickness)
                painter.fillPath(_bar_path(rect, END_RADIUS), QColor(colors["series_good"]))
            painter.setPen(QColor(colors["text"]))
            painter.drawText(
                QRectF(left + length + 8, center - 10, value_width + 40, 20),
                int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                row.text,
            )
        painter.end()


class OutcomeTiles(QWidget):
    """The four final-test outcomes as large numbers with plain-language captions."""

    TILES = (
        ("good_passed", "Good images passed", "ok", "✓"),
        ("defects_detected", "Defects detected", "ok", "✓"),
        ("false_alarms", "False alarms (good judged NG)", "error", "✕"),
        ("defects_missed", "Defects missed (NG judged OK)", "error", "✕"),
    )

    def __init__(self) -> None:
        super().__init__()
        layout = QGridLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        self.value_labels: dict[str, QLabel] = {}
        self.symbol_labels: dict[str, QLabel] = {}
        self.tiles: dict[str, QFrame] = {}
        for index, (key, caption, kind, symbol) in enumerate(self.TILES):
            tile = QFrame()
            tile.setObjectName("OutcomeTile")
            tile.setProperty("kind", kind)
            tile_layout = QVBoxLayout(tile)
            tile_layout.setContentsMargins(14, 10, 14, 10)
            tile_layout.setSpacing(2)
            value = QLabel("-")
            value.setObjectName("OutcomeValue")
            caption_label = QLabel(caption)
            caption_label.setObjectName("OutcomeCaption")
            caption_label.setWordWrap(True)
            symbol_label = QLabel("")
            symbol_label.setObjectName("OutcomeSymbol")
            row = QGridLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.addWidget(value, 0, 0)
            row.addWidget(symbol_label, 0, 1, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)
            row.setColumnStretch(0, 1)
            tile_layout.addLayout(row)
            tile_layout.addWidget(caption_label)
            layout.addWidget(tile, index // 2, index % 2)
            self.value_labels[key] = value
            self.symbol_labels[key] = symbol_label
            self.tiles[key] = tile

    def set_counts(self, counts: OutcomeCounts | None, defects_measured: bool = True) -> None:
        """Show ``counts``; defect tiles read "Not measured" when no defect image was tested."""
        for key, _caption, kind, _symbol in self.TILES:
            label = self.value_labels[key]
            measured = counts is not None and (defects_measured or not key.startswith("defects"))
            total = 0
            if measured:
                total = counts.defect_total if key.startswith("defects") else counts.good_total
                measured = total > 0
            count = getattr(counts, key) if measured else 0
            label.setText(f"{count} / {total}" if measured else "-")
            # A tick means this number is as good as it can be: every good image passed, every
            # defect found, no false alarm, no missed defect.  A cross marks anything else.
            good = measured and (count == 0 if kind == "error" else count == total)
            state = ("ok" if good else "error") if measured else ""
            symbol = self.symbol_labels[key]
            symbol.setText({"ok": "✓", "error": "✕"}.get(state, ""))
            tile = self.tiles[key]
            for widget, name, value in ((symbol, "kind", state), (tile, "state", state)):
                if widget.property(name) != value:
                    widget.setProperty(name, value)
                    widget.style().unpolish(widget)
                    widget.style().polish(widget)
