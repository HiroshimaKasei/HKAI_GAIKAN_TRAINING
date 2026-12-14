"""A label that shortens long text such as file paths and shows the full text as a tooltip."""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import QLabel, QSizePolicy, QStyle, QStyleOption


class ElidedLabel(QLabel):
    """Single-line label that never forces its parent wider than the space available."""

    def __init__(self, text: str = "", elide_mode: Qt.TextElideMode = Qt.TextElideMode.ElideMiddle) -> None:
        super().__init__(text)
        self._elide_mode = elide_mode
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.setToolTip(text)

    def setText(self, text: str) -> None:  # noqa: N802 - Qt naming
        super().setText(text)
        self.setToolTip(text if text not in {"", "-"} else "")
        self.update()

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt naming
        return QSize(40, super().minimumSizeHint().height())

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt naming
        hint = super().sizeHint()
        return QSize(min(hint.width(), 320), hint.height())

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt naming
        painter = QPainter(self)
        option = QStyleOption()
        option.initFrom(self)
        self.style().drawPrimitive(QStyle.PrimitiveElement.PE_Widget, option, painter, self)
        rectangle = self.contentsRect()
        shown = self.fontMetrics().elidedText(self.text(), self._elide_mode, rectangle.width())
        painter.setPen(self.palette().color(self.foregroundRole()))
        painter.drawText(rectangle, int(self.alignment() | Qt.AlignmentFlag.AlignVCenter), shown)
        painter.end()
