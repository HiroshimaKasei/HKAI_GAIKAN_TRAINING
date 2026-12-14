"""Sun and moon symbols for the theme switch, drawn in a colour taken from the active theme."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap

SUN = "sun"
MOON = "moon"

_CANVAS = 96  # drawn large and scaled down by Qt, so the symbol stays sharp at 150% display scale


def theme_symbol_pixmap(symbol: str, color: str, size: int = _CANVAS) -> QPixmap:
    """Return a transparent square pixmap holding the sun or moon symbol."""
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.scale(size / 24.0, size / 24.0)  # draw on a 24 x 24 grid
    ink = QColor(color)
    if symbol == MOON:
        _draw_moon(painter, ink)
    else:
        _draw_sun(painter, ink)
    painter.end()
    return pixmap


def theme_symbol_icon(symbol: str, color: str) -> QIcon:
    """Return the sun or moon symbol as an icon."""
    return QIcon(theme_symbol_pixmap(symbol, color))


def _draw_sun(painter: QPainter, ink: QColor) -> None:
    center = QPointF(12.0, 12.0)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(ink)
    painter.drawEllipse(center, 4.4, 4.4)
    pen = QPen(ink, 2.0)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    painter.setPen(pen)
    painter.translate(center)
    for _ray in range(8):
        painter.drawLine(QPointF(0.0, -7.4), QPointF(0.0, -10.0))
        painter.rotate(45.0)
    painter.resetTransform()


def _draw_moon(painter: QPainter, ink: QColor) -> None:
    disc = QPainterPath()
    disc.addEllipse(QRectF(3.5, 3.5, 17.0, 17.0))
    shadow = QPainterPath()
    shadow.addEllipse(QRectF(9.0, 1.2, 15.5, 15.5))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(ink)
    painter.drawPath(disc.subtracted(shadow))
